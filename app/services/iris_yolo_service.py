"""Server-side YOLO11s (round3, ONNX) iris detector + HVID/bw conversion + 2-flag QC + V index.

Research-only measurement support. The ResNet50 joint48 classifier stays the
screening classifier; this service only detects both irises and derives the
Total Binocular Index V (mm) with detection / measurement QC tiers.
"""
from __future__ import annotations

import hashlib
import logging
import math
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from app.services.eye_crop_geometry_service import detect_corneal_reflex

logger = logging.getLogger("remicare.iris_yolo")

APP_DIR = Path(__file__).resolve().parent.parent
MODEL_VERSION = "iris_yolo11s_round3_20261204"
WEIGHTS_PATH = APP_DIR / "hirschberg_runtime" / "models" / MODEL_VERSION / "best.onnx"
# SHA-256 of the deployed weights; load is refused if the file differs.
WEIGHTS_SHA256 = "5a84f100702fa40e835abef0ebbcc5ec5c6682e1cc6e3e987ada980f522a4cd7"

DEFAULT_HVID_MM = 11.7
DEFAULT_KAPPA_CENTER = -0.76
DEFAULT_HALF_BAND = 0.72
DEFAULT_CONF = 0.35
IMGSZ = 960
NMS_IOU = 0.45
MAX_DET = 6


class IrisYoloError(Exception):
    def __init__(self, code: str, message: str, status_code: int = 422):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


def select_two_irises(
    boxes_xyxy: np.ndarray, confs: np.ndarray
) -> Optional[Tuple[Tuple[np.ndarray, float], Tuple[np.ndarray, float]]]:
    """Return OD (viewer-left) and OS (viewer-right) boxes from the two best detections."""
    if len(boxes_xyxy) < 2:
        return None
    order = np.argsort(-confs)
    b0, c0 = boxes_xyxy[order[0]], float(confs[order[0]])
    b1, c1 = boxes_xyxy[order[1]], float(confs[order[1]])
    if (b0[0] + b0[2]) <= (b1[0] + b1[2]):
        return (b0, c0), (b1, c1)
    return (b1, c1), (b0, c0)


def evaluate_detection_qc(
    n_det: int, od_box: Optional[np.ndarray], os_box: Optional[np.ndarray], img_w: int
) -> Dict[str, Any]:
    if n_det < 2 or od_box is None or os_box is None:
        return {
            "detection_tier": "REJECT", "detection_ok": False,
            "measurement_geometry_ok": False, "reasons": [f"count={n_det}"],
            "od_hw": None, "os_hw": None, "w_ratio": None, "tilt_deg": None, "ied_over_w": None,
        }
    w1, h1 = float(od_box[2] - od_box[0]), float(od_box[3] - od_box[1])
    w2, h2 = float(os_box[2] - os_box[0]), float(os_box[3] - os_box[1])
    cx1, cy1 = float((od_box[0] + od_box[2]) / 2), float((od_box[1] + od_box[3]) / 2)
    cx2, cy2 = float((os_box[0] + os_box[2]) / 2), float((os_box[1] + os_box[3]) / 2)
    hw1, hw2 = h1 / max(1e-6, w1), h2 / max(1e-6, w2)
    w_ratio = w2 / max(1e-6, w1)
    tilt_deg = math.degrees(math.atan2(abs(cy2 - cy1), max(1e-6, cx2 - cx1)))
    ied_over_w = math.hypot(cx2 - cx1, cy2 - cy1) / max(1, img_w)
    wi1, wi2 = w1 / max(1, img_w), w2 / max(1, img_w)

    state = {"tier": "PASS"}
    reasons: List[str] = []

    def bump(level: str, msg: str) -> None:
        reasons.append(msg)
        if level == "REJECT":
            state["tier"] = "REJECT"
        elif level == "REVIEW" and state["tier"] == "PASS":
            state["tier"] = "REVIEW"

    if n_det > 2:
        bump("REVIEW", f"count={n_det}")
    if ied_over_w < 0.15:
        bump("REJECT", f"overlap(ied={ied_over_w:.3f})")
    for tag, hw in (("od_hw", hw1), ("os_hw", hw2)):
        if hw < 0.60 or hw > 1.15:
            bump("REJECT", f"{tag}={hw:.2f}")
        elif hw < 0.72 or hw > 1.06:
            bump("REVIEW", f"{tag}={hw:.2f}")
    if w_ratio < 0.78 or w_ratio > 1.25:
        bump("REJECT", f"w_ratio={w_ratio:.2f}")
    elif w_ratio < 0.88 or w_ratio > 1.14:
        bump("REVIEW", f"w_ratio={w_ratio:.2f}")
    if tilt_deg > 20.0:
        bump("REJECT", f"tilt={tilt_deg:.1f}")
    elif tilt_deg > 10.0:
        bump("REVIEW", f"tilt={tilt_deg:.1f}")
    for tag, wi in (("od_w/W", wi1), ("os_w/W", wi2)):
        if wi < 0.03 or wi > 0.30:
            bump("REJECT", f"{tag}={wi:.3f}")
        elif wi < 0.04 or wi > 0.20:
            bump("REVIEW", f"{tag}={wi:.3f}")

    tier = state["tier"]
    return {
        "detection_tier": tier,
        "detection_ok": tier != "REJECT",
        "measurement_geometry_ok": tier == "PASS" and 0.90 <= w_ratio <= 1.10 and tilt_deg <= 5.0,
        "reasons": reasons,
        "od_hw": round(hw1, 4), "os_hw": round(hw2, 4), "w_ratio": round(w_ratio, 4),
        "tilt_deg": round(tilt_deg, 3), "ied_over_w": round(ied_over_w, 4),
    }


def measure_eye_reflex_hvid(
    img_bgr: np.ndarray, box_xyxy: np.ndarray, hvid_mm: float = DEFAULT_HVID_MM
) -> Dict[str, Any]:
    h, w = img_bgr.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box_xyxy]
    bw, bh = max(4.0, x2 - x1), max(4.0, y2 - y1)
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    rad = bw / 2.0
    pad = max(12.0, bw * 0.6)
    cx1, cy1 = max(0, int(math.floor(x1 - pad))), max(0, int(math.floor(y1 - pad)))
    cx2, cy2 = min(w, int(math.ceil(x2 + pad))), min(h, int(math.ceil(y2 + pad)))
    crop = img_bgr[cy1:cy2, cx1:cx2]
    rx_l, ry_l, _, status = detect_corneal_reflex(crop, cx - cx1, cy - cy1, rad)

    base = {
        "box": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
        "iris_cx": round(cx, 2), "iris_cy": round(cy, 2),
        "bw_px": round(bw, 2), "bh_px": round(bh, 2),
    }
    if rx_l is None or ry_l is None:
        return {**base, "reflex_x": None, "reflex_y": None, "reflex_status": status,
                "reflex_r_ratio": None, "reflex_tier": "REJECT", "dx_mm": None, "dy_mm": None}

    rx, ry = rx_l + cx1, ry_l + cy1
    dx_px, dy_px = rx - cx, ry - cy
    mm_per_px = hvid_mm / bw
    r_ratio = math.hypot(dx_px, dy_px) / rad
    tier = "REJECT" if r_ratio > 1.0 else "REVIEW" if r_ratio > 0.8 else "PASS"
    return {**base, "reflex_x": round(rx, 2), "reflex_y": round(ry, 2), "reflex_status": status,
            "reflex_r_ratio": round(r_ratio, 4), "reflex_tier": tier,
            "dx_mm": round(dx_px * mm_per_px, 3), "dy_mm": round(dy_px * mm_per_px, 3)}


def classify_vergence_v(
    v_mm: Optional[float], detection_ok: bool, reflex_ok: bool,
    kappa_center: float = DEFAULT_KAPPA_CENTER, half_band: float = DEFAULT_HALF_BAND,
) -> str:
    if not detection_ok or not reflex_ok or v_mm is None:
        return "inconclusive"
    if v_mm > kappa_center + half_band:
        return "esotropia"
    if v_mm < kappa_center - half_band:
        return "exotropia"
    return "normal"


def compute_v_index(
    img_bgr: np.ndarray, boxes: np.ndarray, confs: np.ndarray,
    hvid_mm: float = DEFAULT_HVID_MM, kappa_center: float = DEFAULT_KAPPA_CENTER,
    half_band: float = DEFAULT_HALF_BAND,
) -> Dict[str, Any]:
    """Pure measurement from detections (testable without the YOLO model)."""
    img_w = img_bgr.shape[1]
    pair = select_two_irises(boxes, confs)
    od_box = pair[0][0] if pair else None
    os_box = pair[1][0] if pair else None
    qc = evaluate_detection_qc(len(boxes), od_box, os_box, img_w)
    if pair is None:
        return {
            "prediction": "inconclusive", "qc_tier": "REJECT", "detection_ok": False,
            "measurement_reliable": False, "qc_reasons": qc["reasons"], "v_mm": None,
            "od": None, "os": None, "qc": qc, "num_detections": int(len(boxes)),
        }
    od = measure_eye_reflex_hvid(img_bgr, od_box, hvid_mm)
    os_eye = measure_eye_reflex_hvid(img_bgr, os_box, hvid_mm)
    reasons = list(qc["reasons"])
    for tag, e in (("od", od), ("os", os_eye)):
        if e["reflex_tier"] != "PASS":
            reasons.append(f"{tag}_reflex={e['reflex_tier']}({e['reflex_r_ratio']})")
    reflex_ok = od["reflex_tier"] != "REJECT" and os_eye["reflex_tier"] != "REJECT"
    tier = qc["detection_tier"]
    if not reflex_ok:
        tier = "REJECT"
    elif tier == "PASS" and "REVIEW" in (od["reflex_tier"], os_eye["reflex_tier"]):
        tier = "REVIEW"
    v_mm = (
        round(os_eye["dx_mm"] - od["dx_mm"], 3)
        if od["dx_mm"] is not None and os_eye["dx_mm"] is not None else None
    )
    return {
        "prediction": classify_vergence_v(v_mm, qc["detection_ok"], reflex_ok, kappa_center, half_band),
        "qc_tier": tier, "detection_ok": qc["detection_ok"],
        "measurement_reliable": bool(qc["measurement_geometry_ok"] and reflex_ok),
        "qc_reasons": reasons, "v_mm": v_mm, "od": od, "os": os_eye, "qc": qc,
        "num_detections": int(len(boxes)),
    }


_session = None
_session_lock = threading.Lock()


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def get_session():
    global _session
    if _session is not None:
        return _session
    with _session_lock:
        if _session is not None:
            return _session
        if not WEIGHTS_PATH.is_file():
            raise IrisYoloError("IRIS_MODEL_MISSING", "Iris YOLO weights are not deployed.", 503)
        if _sha256(WEIGHTS_PATH) != WEIGHTS_SHA256:
            raise IrisYoloError("IRIS_MODEL_HASH_MISMATCH", "Iris YOLO weights failed SHA-256 check.", 503)
        from app.services.onnx_runtime import get_cpu_session

        _session = get_cpu_session(WEIGHTS_PATH)
        logger.info("Loaded %s", MODEL_VERSION)
    return _session


def letterbox(img_bgr: np.ndarray, size: int = IMGSZ) -> Tuple[np.ndarray, float, float, float]:
    """Resize keeping aspect ratio, pad with 114 (Ultralytics convention)."""
    h, w = img_bgr.shape[:2]
    r = min(size / h, size / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR) if (nw, nh) != (w, h) else img_bgr
    pad_w, pad_h = (size - nw) / 2.0, (size - nh) / 2.0
    top, bottom = int(round(pad_h - 0.1)), int(round(pad_h + 0.1))
    left, right = int(round(pad_w - 0.1)), int(round(pad_w + 0.1))
    out = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return out, r, float(left), float(top)


def decode_detections(
    raw: np.ndarray, ratio: float, pad_x: float, pad_y: float, img_w: int, img_h: int,
    conf: float = DEFAULT_CONF, iou: float = NMS_IOU, max_det: int = MAX_DET,
) -> Tuple[np.ndarray, np.ndarray]:
    """Decode YOLO11 head output (1, 4+nc, N) -> xyxy boxes in original pixels + scores."""
    pred = np.squeeze(raw, axis=0).T  # (N, 5)
    scores = pred[:, 4]
    keep = scores >= conf
    pred, scores = pred[keep], scores[keep]
    if len(pred) == 0:
        return np.empty((0, 4)), np.empty((0,))
    cx, cy, w, h = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3]
    x1 = np.clip((cx - w / 2 - pad_x) / ratio, 0, img_w)
    y1 = np.clip((cy - h / 2 - pad_y) / ratio, 0, img_h)
    x2 = np.clip((cx + w / 2 - pad_x) / ratio, 0, img_w)
    y2 = np.clip((cy + h / 2 - pad_y) / ratio, 0, img_h)
    boxes = np.stack([x1, y1, x2, y2], axis=1)
    xywh = np.stack([x1, y1, x2 - x1, y2 - y1], axis=1).tolist()
    idx = cv2.dnn.NMSBoxes(xywh, scores.tolist(), conf, iou)
    idx = np.array(idx).reshape(-1)[:max_det]
    return boxes[idx], scores[idx]


def measure_image_bytes(
    data: bytes, hvid_mm: float = DEFAULT_HVID_MM, conf: float = DEFAULT_CONF,
    kappa_center: float = DEFAULT_KAPPA_CENTER, half_band: float = DEFAULT_HALF_BAND,
) -> Dict[str, Any]:
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR) if arr.size else None
    if img is None:
        raise IrisYoloError("INVALID_IMAGE", "Image could not be decoded.", 400)
    session = get_session()
    boxed, ratio, pad_x, pad_y = letterbox(img)
    blob = np.ascontiguousarray(boxed[:, :, ::-1].transpose(2, 0, 1), dtype=np.float32)[None] / 255.0
    raw = session.run(None, {session.get_inputs()[0].name: blob})[0]
    boxes, confs = decode_detections(raw, ratio, pad_x, pad_y, img.shape[1], img.shape[0], conf)
    out = compute_v_index(img, boxes, confs, hvid_mm, kappa_center, half_band)
    out["model_version"] = MODEL_VERSION
    out["image_size"] = {"width": int(img.shape[1]), "height": int(img.shape[0])}
    out["research_only"] = True
    return out
