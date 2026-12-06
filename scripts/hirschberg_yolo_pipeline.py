"""Integrated YOLO11n Iris Detector + HVID/bw Conversion + 2-Flag QC + Total Index V.

Pipeline:
  1. YOLO11n iris detection -> select two horizontally separated iris boxes (OD, OS).
  2. Two-flag Quality Control (detection_ok + measurement_reliable) + reflex bounds:
       - detection_ok: count == 2 (or >2 with separated main boxes), ied >= 0.15*W,
         h/w in [0.60, 1.15], w_os/w_od in [0.78, 1.25], iris_w/W in [0.03, 0.30], tilt <= 20 deg.
       - measurement_reliable: detection_tier == PASS (h/w in [0.72, 1.06],
         w_os/w_od in [0.88, 1.14], tilt <= 10 deg) AND strict measurement bounds
         (w_os/w_od in [0.90, 1.10], tilt <= 5 deg) AND both reflexes <= 1.0 R.
  3. HVID / bw ruler conversion:
       mm_per_px = HVID_MM / bw_px  (per-eye horizontal visible iris diameter)
       dx_mm = (reflex_x - iris_cx) * mm_per_px
  4. Total Binocular Index V:
       V = os_dx_mm - od_dx_mm
       Centered around physiological angle kappa (default -0.76 mm, half_band 0.72 mm).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.services.eye_crop_geometry_service import detect_corneal_reflex

DEFAULT_WEIGHTS = ROOT / "research/iris_yolo/yolo11n_round2/weights/best.pt"
DEFAULT_SOURCE = ROOT / "data/curated/clear_images_20261010_strict"
DEFAULT_OUT = ROOT / "reports/yolo11n_hirschberg_qc_clear122_v2"
LABEL_MAP = {"eso": "esotropia", "exo": "exotropia", "nor": "normal"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
DEFAULT_HVID_MM = 11.7


def select_two_irises(
    boxes_xyxy: np.ndarray, confs: np.ndarray
) -> Optional[Tuple[Tuple[np.ndarray, float], Tuple[np.ndarray, float]]]:
    """Select OD (viewer-left) and OS (viewer-right) iris boxes from YOLO detections."""
    if len(boxes_xyxy) < 2:
        return None
    order = np.argsort(-confs)
    b0, c0 = boxes_xyxy[order[0]], float(confs[order[0]])
    b1, c1 = boxes_xyxy[order[1]], float(confs[order[1]])
    cx0 = (b0[0] + b0[2]) / 2.0
    cx1 = (b1[0] + b1[2]) / 2.0
    if cx0 <= cx1:
        return (b0, c0), (b1, c1)
    return (b1, c1), (b0, c0)


def evaluate_detection_qc(
    n_det: int,
    od_box: Optional[np.ndarray],
    os_box: Optional[np.ndarray],
    img_w: int,
) -> Dict[str, Any]:
    """Evaluate geometry QC for iris detection (PASS / REVIEW / REJECT) and measurement reliability."""
    if n_det < 2 or od_box is None or os_box is None:
        return {
            "detection_tier": "REJECT",
            "detection_ok": False,
            "measurement_geometry_ok": False,
            "reasons": [f"count={n_det}"],
            "od_hw": None,
            "os_hw": None,
            "w_ratio": None,
            "tilt_deg": None,
            "ied_over_w": None,
        }

    w1, h1 = float(od_box[2] - od_box[0]), float(od_box[3] - od_box[1])
    w2, h2 = float(os_box[2] - os_box[0]), float(os_box[3] - os_box[1])
    cx1, cy1 = float((od_box[0] + od_box[2]) / 2.0), float((od_box[1] + od_box[3]) / 2.0)
    cx2, cy2 = float((os_box[0] + os_box[2]) / 2.0), float((os_box[1] + os_box[3]) / 2.0)

    hw1 = h1 / max(1e-6, w1)
    hw2 = h2 / max(1e-6, w2)
    w_ratio = w2 / max(1e-6, w1)
    tilt_deg = math.degrees(math.atan2(abs(cy2 - cy1), max(1e-6, cx2 - cx1)))
    ied_over_w = math.hypot(cx2 - cx1, cy2 - cy1) / max(1, img_w)
    wi1, wi2 = w1 / max(1, img_w), w2 / max(1, img_w)

    tier = "PASS"
    reasons: List[str] = []

    def bump(level: str, msg: str) -> None:
        nonlocal tier
        reasons.append(msg)
        if level == "REJECT":
            tier = "REJECT"
        elif level == "REVIEW" and tier == "PASS":
            tier = "REVIEW"

    if n_det > 2:
        bump("REVIEW", f"count={n_det}")
    if ied_over_w < 0.15:
        bump("REJECT", f"overlap(ied={ied_over_w:.3f})")

    for tag, hw in [("od_hw", hw1), ("os_hw", hw2)]:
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

    for tag, wi in [("od_w/W", wi1), ("os_w/W", wi2)]:
        if wi < 0.03 or wi > 0.30:
            bump("REJECT", f"{tag}={wi:.3f}")
        elif wi < 0.04 or wi > 0.20:
            bump("REVIEW", f"{tag}={wi:.3f}")

    detection_ok = tier != "REJECT"
    measurement_geometry_ok = (
        tier == "PASS" and (0.90 <= w_ratio <= 1.10) and (tilt_deg <= 5.0)
    )
    return {
        "detection_tier": tier,
        "detection_ok": detection_ok,
        "measurement_geometry_ok": measurement_geometry_ok,
        "reasons": reasons,
        "od_hw": round(hw1, 4),
        "os_hw": round(hw2, 4),
        "w_ratio": round(w_ratio, 4),
        "tilt_deg": round(tilt_deg, 3),
        "ied_over_w": round(ied_over_w, 4),
    }


def measure_eye_reflex_hvid(
    img_bgr: np.ndarray, box_xyxy: np.ndarray, hvid_mm: float = DEFAULT_HVID_MM
) -> Dict[str, Any]:
    """Extract iris center & horizontal width bw (HVID), then detect corneal reflex."""
    h, w = img_bgr.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box_xyxy]
    bw = max(4.0, x2 - x1)
    bh = max(4.0, y2 - y1)
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    rad = bw / 2.0

    pad = max(12.0, bw * 0.6)
    cx1 = max(0, int(math.floor(x1 - pad)))
    cy1 = max(0, int(math.floor(y1 - pad)))
    cx2 = min(w, int(math.ceil(x2 + pad)))
    cy2 = min(h, int(math.ceil(y2 + pad)))

    crop = img_bgr[cy1:cy2, cx1:cx2]
    rx_local, ry_local, _, status = detect_corneal_reflex(crop, cx - cx1, cy - cy1, rad)
    rx = (rx_local + cx1) if rx_local is not None else None
    ry = (ry_local + cy1) if ry_local is not None else None

    if rx is None or ry is None:
        return {
            "box": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
            "iris_cx": round(cx, 2),
            "iris_cy": round(cy, 2),
            "bw_px": round(bw, 2),
            "bh_px": round(bh, 2),
            "reflex_x": None,
            "reflex_y": None,
            "reflex_status": status,
            "reflex_r_ratio": None,
            "reflex_tier": "REJECT",
            "dx_mm": None,
            "dy_mm": None,
        }

    dx_px = rx - cx
    dy_px = ry - cy
    mm_per_px = hvid_mm / bw
    dx_mm = dx_px * mm_per_px
    dy_mm = dy_px * mm_per_px
    r_ratio = math.hypot(dx_px, dy_px) / rad

    if r_ratio > 1.00:
        ref_tier = "REJECT"
    elif r_ratio > 0.80:
        ref_tier = "REVIEW"
    else:
        ref_tier = "PASS"

    return {
        "box": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
        "iris_cx": round(cx, 2),
        "iris_cy": round(cy, 2),
        "bw_px": round(bw, 2),
        "bh_px": round(bh, 2),
        "reflex_x": round(rx, 2),
        "reflex_y": round(ry, 2),
        "reflex_status": status,
        "reflex_r_ratio": round(r_ratio, 4),
        "reflex_tier": ref_tier,
        "dx_mm": round(dx_mm, 3),
        "dy_mm": round(dy_mm, 3),
    }


def classify_vergence_v(
    v_mm: Optional[float],
    detection_ok: bool,
    reflex_ok: bool,
    kappa_center: float = -0.76,
    half_band: float = 0.72,
) -> str:
    """Classify esotropia / exotropia / normal / inconclusive from total index V (mm)."""
    if not detection_ok or not reflex_ok or v_mm is None:
        return "inconclusive"
    if v_mm > kappa_center + half_band:
        return "esotropia"
    if v_mm < kappa_center - half_band:
        return "exotropia"
    return "normal"


def draw_overlay(
    img_bgr: np.ndarray,
    od: Optional[Dict[str, Any]],
    os_eye: Optional[Dict[str, Any]],
    true_lbl: str,
    pred_lbl: str,
    v_mm: Optional[float],
    qc_tier: str,
    meas_rel: bool,
) -> np.ndarray:
    vis = img_bgr.copy()
    if od and os_eye:
        for eye_name, data, color in [("OD", od, (0, 255, 0)), ("OS", os_eye, (255, 200, 0))]:
            x1, y1, x2, y2 = [int(round(v)) for v in data["box"]]
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
            cx, cy = int(round(data["iris_cx"])), int(round(data["iris_cy"]))
            cv2.drawMarker(vis, (cx, cy), color, cv2.MARKER_CROSS, 10, 1)
            if data["reflex_x"] is not None:
                rx, ry = int(round(data["reflex_x"])), int(round(data["reflex_y"]))
                cv2.circle(vis, (rx, ry), 3, (0, 0, 255), -1)
            dx_txt = f"{data['dx_mm']:+.2f}mm" if data["dx_mm"] is not None else "NA"
            cv2.putText(vis, f"{eye_name} {dx_txt}", (x1, max(15, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1)
    v_txt = f"{v_mm:+.2f}mm" if v_mm is not None else "NA"
    header = f"GT:{true_lbl} | Pred:{pred_lbl} | V={v_txt} | QC={qc_tier} rel={meas_rel}"
    cv2.putText(vis, header, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    return vis


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--hvid-mm", type=float, default=DEFAULT_HVID_MM)
    parser.add_argument("--kappa-center", type=float, default=-0.76)
    parser.add_argument("--half-band", type=float, default=0.72)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "overlays").mkdir(parents=True, exist_ok=True)

    # Support either eso/exo/nor subfolders OR flat folder of images
    items: List[Tuple[Path, str]] = []
    has_class_dirs = any((args.source / k).is_dir() for k in LABEL_MAP)
    if has_class_dirs:
        for folder_name, cls_name in LABEL_MAP.items():
            sub = args.source / folder_name
            if not sub.exists():
                continue
            for p in sorted(sub.iterdir()):
                if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                    items.append((p, cls_name))
    else:
        for p in sorted(args.source.iterdir()):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                items.append((p, "unknown"))

    model = YOLO(str(args.weights))
    device = 0 if torch.cuda.is_available() else "cpu"

    records: List[Dict[str, Any]] = []
    for img_path, true_lbl in items:
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            continue
        H, W = img_bgr.shape[:2]
        res = model.predict(source=img_bgr, imgsz=640, conf=args.conf, iou=0.45, max_det=6, device=device, verbose=False)[0]
        boxes = res.boxes.xyxy.cpu().numpy() if len(res.boxes) else np.empty((0, 4))
        confs = res.boxes.conf.cpu().numpy() if len(res.boxes) else np.empty((0,))

        pair = select_two_irises(boxes, confs)
        od_box = pair[0][0] if pair else None
        os_box = pair[1][0] if pair else None
        qc = evaluate_detection_qc(len(boxes), od_box, os_box, W)

        if pair is None:
            records.append({
                "file": img_path.relative_to(args.source).as_posix(),
                "true": true_lbl,
                "pred": "inconclusive",
                "detection_ok": False,
                "measurement_reliable": False,
                "qc_tier": "REJECT",
                "qc_reasons": ";".join(qc["reasons"]),
                "od_dx_mm": None,
                "os_dx_mm": None,
                "V_mm": None,
                "od_reflex_r": None,
                "os_reflex_r": None,
                "w_ratio": None,
                "tilt_deg": None,
            })
            continue

        od = measure_eye_reflex_hvid(img_bgr, od_box, hvid_mm=args.hvid_mm)
        os_eye = measure_eye_reflex_hvid(img_bgr, os_box, hvid_mm=args.hvid_mm)

        reflex_reasons = list(qc["reasons"])
        if od["reflex_tier"] != "PASS":
            reflex_reasons.append(f"od_reflex={od['reflex_tier']}({od['reflex_r_ratio']})")
        if os_eye["reflex_tier"] != "PASS":
            reflex_reasons.append(f"os_reflex={os_eye['reflex_tier']}({os_eye['reflex_r_ratio']})")

        reflex_ok = (od["reflex_tier"] != "REJECT") and (os_eye["reflex_tier"] != "REJECT")
        overall_tier = qc["detection_tier"]
        if not reflex_ok:
            overall_tier = "REJECT"
        elif overall_tier == "PASS" and ("REVIEW" in (od["reflex_tier"], os_eye["reflex_tier"])):
            overall_tier = "REVIEW"

        measurement_reliable = qc["measurement_geometry_ok"] and reflex_ok
        v_mm = (
            round(os_eye["dx_mm"] - od["dx_mm"], 3)
            if (od["dx_mm"] is not None and os_eye["dx_mm"] is not None)
            else None
        )
        pred_lbl = classify_vergence_v(
            v_mm, qc["detection_ok"], reflex_ok, kappa_center=args.kappa_center, half_band=args.half_band
        )

        records.append({
            "file": img_path.relative_to(args.source).as_posix(),
            "true": true_lbl,
            "pred": pred_lbl,
            "detection_ok": qc["detection_ok"],
            "measurement_reliable": measurement_reliable,
            "qc_tier": overall_tier,
            "qc_reasons": ";".join(reflex_reasons),
            "od_dx_mm": od["dx_mm"],
            "os_dx_mm": os_eye["dx_mm"],
            "V_mm": v_mm,
            "od_reflex_r": od["reflex_r_ratio"],
            "os_reflex_r": os_eye["reflex_r_ratio"],
            "w_ratio": qc["w_ratio"],
            "tilt_deg": qc["tilt_deg"],
        })
        vis = draw_overlay(img_bgr, od, os_eye, true_lbl, pred_lbl, v_mm, overall_tier, measurement_reliable)
        cv2.imwrite(str(args.out / "overlays" / f"{true_lbl}_{img_path.name}"), vis)

    total = len(records)
    det_ok_cnt = sum(1 for r in records if r["detection_ok"])
    meas_rel_cnt = sum(1 for r in records if r["measurement_reliable"])
    qc_counts = dict(Counter(r["qc_tier"] for r in records))
    pred_counts = dict(Counter(r["pred"] for r in records))

    summary: Dict[str, Any] = {
        "total_images": total,
        "hvid_mm": args.hvid_mm,
        "kappa_center_mm": args.kappa_center,
        "half_band_mm": args.half_band,
        "detection_ok_count": det_ok_cnt,
        "detection_ok_rate": round(det_ok_cnt / total, 4) if total else 0.0,
        "measurement_reliable_count": meas_rel_cnt,
        "measurement_reliable_rate": round(meas_rel_cnt / total, 4) if total else 0.0,
        "qc_tier_counts": qc_counts,
        "pred_counts": pred_counts,
    }

    if has_class_dirs:
        scored = [r for r in records if r["pred"] != "inconclusive"]
        reliable_scored = [r for r in records if r["measurement_reliable"] and r["pred"] != "inconclusive"]
        per_cls = {}
        for cls_name in ["normal", "esotropia", "exotropia"]:
            sub = [r for r in records if r["true"] == cls_name]
            sub_sc = [r for r in sub if r["pred"] != "inconclusive"]
            vs = [r["V_mm"] for r in sub_sc if r["V_mm"] is not None]
            per_cls[cls_name] = {
                "total": len(sub),
                "scored": len(sub_sc),
                "correct": sum(1 for r in sub_sc if r["pred"] == cls_name),
                "recall_on_scored": round(sum(1 for r in sub_sc if r["pred"] == cls_name) / len(sub_sc), 4) if sub_sc else 0.0,
                "V_mean_mm": round(float(np.mean(vs)), 3) if vs else None,
                "V_median_mm": round(float(np.median(vs)), 3) if vs else None,
                "V_std_mm": round(float(np.std(vs)), 3) if vs else None,
                "pred_counts": dict(Counter(r["pred"] for r in sub)),
            }
        summary["accuracy_on_scored"] = round(sum(1 for r in scored if r["pred"] == r["true"]) / len(scored), 4) if scored else 0.0
        summary["accuracy_on_reliable"] = round(sum(1 for r in reliable_scored if r["pred"] == r["true"]) / len(reliable_scored), 4) if reliable_scored else 0.0
        summary["end_to_end_accuracy"] = round(sum(1 for r in scored if r["pred"] == r["true"]) / total, 4) if total else 0.0
        summary["per_class"] = per_cls

    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    with (args.out / "predictions.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        w.writeheader()
        w.writerows(records)

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
