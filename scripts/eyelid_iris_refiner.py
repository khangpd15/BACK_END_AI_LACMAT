"""Eyelid-assisted iris candidate validation, bilateral selection, and reflex masking.

Uses EyelidCurveUNet strictly as an anatomical constraint to validate and select
true iris boxes inside palpebral fissures and mask corneal reflex detection
inside the exposed eye interior (no MRD1/MRD2 or ptosis measurements).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from app.services.eye_crop_geometry_service import detect_corneal_reflex
from scripts.eyelid_curve_infer import (
    EyelidCurveUNet,
    EyelidSegmentationResult,
    infer_eyelid_curve,
)


@dataclass
class EyelidIrisCandidate:
    box_xyxy: np.ndarray
    yolo_conf: float
    roi_box: Tuple[int, int, int, int]
    eyelid: EyelidSegmentationResult
    box_in_mask_ratio: float
    center_in_mask: bool
    fissure_w_px: float
    fissure_h_at_cx: float
    bw_over_fissure_w: float
    bh_over_fissure_h: float
    lid_upper_y_at_cx: float
    lid_lower_y_at_cx: float
    eyelid_valid: bool
    anatomy_score: float


def compute_candidate_eyelid_roi(
    box_xyxy: np.ndarray,
    img_w: int,
    img_h: int,
) -> Tuple[int, int, int, int]:
    """Build a generous periocular crop around a candidate iris box."""
    x1, y1, x2, y2 = [float(v) for v in box_xyxy]
    bw = max(8.0, x2 - x1)
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    rx0 = max(0, int(math.floor(cx - 1.55 * bw)))
    rx1 = min(img_w, int(math.ceil(cx + 1.55 * bw)))
    ry0 = max(0, int(math.floor(cy - 1.05 * bw)))
    ry1 = min(img_h, int(math.ceil(cy + 0.95 * bw)))
    if rx1 <= rx0 + 8:
        rx0, rx1 = max(0, int(x1)), min(img_w, int(x2))
    if ry1 <= ry0 + 8:
        ry0, ry1 = max(0, int(y1)), min(img_h, int(y2))
    return (rx0, ry0, rx1, ry1)


def _score_box_on_eyelid(
    box_xyxy: np.ndarray,
    yolo_conf: float,
    roi: Tuple[int, int, int, int],
    lid: EyelidSegmentationResult,
) -> Optional[EyelidIrisCandidate]:
    """Score a candidate iris box against an already-computed EyelidSegmentationResult."""
    x1, y1, x2, y2 = [float(v) for v in box_xyxy]
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)

    rx0, ry0, rx1, ry1 = roi
    mask = lid.binary_mask
    mh, mw = mask.shape[:2]
    if mh <= 0 or mw <= 0:
        return None

    bx0 = max(0, int(math.floor(x1)) - rx0)
    by0 = max(0, int(math.floor(y1)) - ry0)
    bx1 = min(mw, int(math.ceil(x2)) - rx0)
    by1 = min(mh, int(math.ceil(y2)) - ry0)
    if bx1 <= bx0 or by1 <= by0:
        return None

    sub_mask = mask[by0:by1, bx0:bx1]
    box_in_mask_ratio = float(np.mean(sub_mask > 0))

    lcx = int(np.clip(round(cx - rx0), 0, mw - 1))
    lcy = int(np.clip(round(cy - ry0), 0, mh - 1))
    nb = mask[max(0, lcy - 1) : min(mh, lcy + 2), max(0, lcx - 1) : min(mw, lcx + 2)]
    center_in_mask = bool(np.any(nb > 0))

    active_cols = np.where(mask.sum(axis=0) > 0)[0]
    fissure_w_px = float(active_cols[-1] - active_cols[0] + 1) if len(active_cols) >= 2 else float(mw)
    up_xs = [p[0] for p in lid.upper_eyelid_contour]
    up_ys = [p[1] for p in lid.upper_eyelid_contour]
    low_xs = [p[0] for p in lid.lower_eyelid_contour]
    low_ys = [p[1] for p in lid.lower_eyelid_contour]
    lid_upper_y = float(np.interp(cx, up_xs, up_ys)) if up_xs else float(lid.margin_point[1])
    lid_lower_y = float(np.interp(cx, low_xs, low_ys)) if low_xs else float(lid.lower_margin_point[1])
    fissure_h_at_cx = max(1.0, lid_lower_y - lid_upper_y)

    bw_over_fissure_w = bw / max(fissure_w_px, 1.0)
    bh_over_fissure_h = bh / fissure_h_at_cx

    # True iris sits inside the palpebral fissure, spans ~25-85% of fissure width,
    # and fills at least 55% of the vertical fissure height (narrow-aperture eyes can have bh > fissure_h).
    eyelid_valid = (
        center_in_mask
        and (box_in_mask_ratio >= 0.38)
        and (0.26 <= bw_over_fissure_w <= 0.85)
        and (0.55 <= bh_over_fissure_h <= 2.60)
    )

    # Smooth anatomical preference score centered on normal iris/fissure proportions
    w_fit = math.exp(-0.5 * ((bw_over_fissure_w - 0.46) / 0.16) ** 2)
    h_fit = 1.0 if (0.80 <= bh_over_fissure_h <= 2.20) else math.exp(-0.5 * ((bh_over_fissure_h - 1.00) / 0.35) ** 2)
    anatomy_score = (
        (1.0 if eyelid_valid else 0.10)
        * (0.45 + 0.55 * float(yolo_conf))
        * (0.35 + 0.65 * box_in_mask_ratio)
        * (0.5 + 0.5 * w_fit)
        * (0.5 + 0.5 * h_fit)
    )

    return EyelidIrisCandidate(
        box_xyxy=box_xyxy,
        yolo_conf=float(yolo_conf),
        roi_box=roi,
        eyelid=lid,
        box_in_mask_ratio=round(box_in_mask_ratio, 4),
        center_in_mask=center_in_mask,
        fissure_w_px=round(fissure_w_px, 2),
        fissure_h_at_cx=round(fissure_h_at_cx, 2),
        bw_over_fissure_w=round(bw_over_fissure_w, 4),
        bh_over_fissure_h=round(bh_over_fissure_h, 4),
        lid_upper_y_at_cx=round(lid_upper_y, 2),
        lid_lower_y_at_cx=round(lid_lower_y, 2),
        eyelid_valid=eyelid_valid,
        anatomy_score=round(anatomy_score, 4),
    )


def _overlap_on_smaller(box_a: np.ndarray, box_b: np.ndarray) -> float:
    x1 = max(float(box_a[0]), float(box_b[0]))
    y1 = max(float(box_a[1]), float(box_b[1]))
    x2 = min(float(box_a[2]), float(box_b[2]))
    y2 = min(float(box_a[3]), float(box_b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(1e-6, float(box_a[2] - box_a[0])) * max(1e-6, float(box_a[3] - box_a[1]))
    area_b = max(1e-6, float(box_b[2] - box_b[0])) * max(1e-6, float(box_b[3] - box_b[1]))
    return inter / min(area_a, area_b)


def evaluate_candidate_against_eyelid(
    img_bgr: np.ndarray,
    box_xyxy: np.ndarray,
    yolo_conf: float,
    eyelid_model: EyelidCurveUNet,
    device: str = "cpu",
) -> Optional[EyelidIrisCandidate]:
    """Run EyelidCurveUNet around a candidate iris box and score anatomical fit."""
    img_h, img_w = img_bgr.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box_xyxy]
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)

    roi = compute_candidate_eyelid_roi(box_xyxy, img_w, img_h)
    eye_side = "OD" if cx < (0.5 * img_w) else "OS"
    lid = infer_eyelid_curve(
        eyelid_model,
        img_bgr,
        roi,
        x_ref=cx,
        y_ref=cy,
        eye_side=eye_side,
        device=device,
    )
    if lid is None or not lid.is_valid:
        return None
    return _score_box_on_eyelid(box_xyxy, yolo_conf, roi, lid)


def select_two_irises_with_eyelid(
    img_bgr: np.ndarray,
    boxes_xyxy: np.ndarray,
    confs: np.ndarray,
    eyelid_model: EyelidCurveUNet,
    device: str = "cpu",
) -> Optional[Tuple[EyelidIrisCandidate, EyelidIrisCandidate]]:
    """Evaluate YOLO candidate boxes with EyelidCurveUNet and pick the best OD/OS pair."""
    if len(boxes_xyxy) < 2:
        return None

    # Take top 8 candidates by conf, then evaluate largest-first so nested pupil boxes
    # share the full-eye eyelid segmentation from their enclosing iris candidate.
    order = np.argsort(-confs)[:8]
    areas = np.array([
        max(1.0, float(boxes_xyxy[i][2] - boxes_xyxy[i][0])) * max(1.0, float(boxes_xyxy[i][3] - boxes_xyxy[i][1]))
        for i in order
    ])
    size_sorted_idxs = order[np.argsort(-areas)]

    evaluated_anchors: List[Tuple[np.ndarray, Tuple[int, int, int, int], EyelidSegmentationResult]] = []
    cands: List[EyelidIrisCandidate] = []
    for idx in size_sorted_idxs:
        box = boxes_xyxy[idx]
        conf = float(confs[idx])
        shared = None
        for anchor_box, anchor_roi, anchor_lid in evaluated_anchors:
            if _overlap_on_smaller(anchor_box, box) >= 0.50:
                shared = (anchor_roi, anchor_lid)
                break
        if shared is not None:
            cand = _score_box_on_eyelid(box, conf, shared[0], shared[1])
        else:
            cand = evaluate_candidate_against_eyelid(img_bgr, box, conf, eyelid_model, device=device)
            if cand is not None:
                evaluated_anchors.append((box, cand.roi_box, cand.eyelid))
        if cand is not None:
            cands.append(cand)

    if len(cands) < 2:
        return None

    # Prefer eyelid_valid candidates if at least two exist from distinct eyes
    valid_cands = [c for c in cands if c.eyelid_valid]
    pool = valid_cands if len(valid_cands) >= 2 else cands

    best_pair: Optional[Tuple[EyelidIrisCandidate, EyelidIrisCandidate]] = None
    best_pair_score = -1e9

    for i in range(len(pool)):
        for j in range(i + 1, len(pool)):
            a, b = pool[i], pool[j]
            acx = 0.5 * (float(a.box_xyxy[0]) + float(a.box_xyxy[2]))
            bcx = 0.5 * (float(b.box_xyxy[0]) + float(b.box_xyxy[2]))
            od, os_c = (a, b) if acx <= bcx else (b, a)

            od_bw = max(1.0, float(od.box_xyxy[2] - od.box_xyxy[0]))
            os_bw = max(1.0, float(os_c.box_xyxy[2] - os_c.box_xyxy[0]))
            ied_x = abs(bcx - acx)

            # Reject nested/same-eye duplicates (e.g. pupil box + iris box on one eye)
            if ied_x < max(od_bw, os_bw) * 1.25:
                continue

            w_ratio = min(od_bw, os_bw) / max(od_bw, os_bw)
            valid_bonus = (1.0 if od.eyelid_valid else 0.0) + (1.0 if os_c.eyelid_valid else 0.0)
            pair_score = valid_bonus * 2.0 + od.anatomy_score + os_c.anatomy_score + 0.6 * w_ratio
            if pair_score > best_pair_score:
                best_pair_score = pair_score
                best_pair = (od, os_c)

    return best_pair


def build_masked_crop_for_reflex(
    img_bgr: np.ndarray,
    cand: EyelidIrisCandidate,
    erode_px: int = 1,
) -> Tuple[np.ndarray, int, int]:
    """Suppress pixels outside the eroded palpebral fissure mask before reflex detection."""
    h, w = img_bgr.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in cand.box_xyxy]
    bw = max(4.0, x2 - x1)
    pad = max(12.0, bw * 0.6)
    cx1 = max(0, int(math.floor(x1 - pad)))
    cy1 = max(0, int(math.floor(y1 - pad)))
    cx2 = min(w, int(math.ceil(x2 + pad)))
    cy2 = min(h, int(math.ceil(y2 + pad)))

    crop = img_bgr[cy1:cy2, cx1:cx2].copy()
    mask_global = np.zeros((h, w), dtype=np.uint8)
    rx0, ry0, rx1, ry1 = cand.roi_box
    lm = cand.eyelid.binary_mask
    if (ry1 - ry0) == lm.shape[0] and (rx1 - rx0) == lm.shape[1]:
        mask_global[ry0:ry1, rx0:rx1] = (lm > 0).astype(np.uint8) * 255
        if erode_px > 0:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode_px + 1, 2 * erode_px + 1))
            mask_global = cv2.erode(mask_global, k)
        sub_mask = mask_global[cy1:cy2, cx1:cx2]
        if int(np.count_nonzero(sub_mask)) > 16:
            crop[sub_mask == 0] = 0
    return crop, cx1, cy1


def measure_eye_reflex_with_eyelid(
    img_bgr: np.ndarray,
    cand: EyelidIrisCandidate,
    hvid_mm: float = 11.7,
    mask_reflex_with_eyelid: bool = True,
) -> Dict[str, Any]:
    """Measure iris geometry + corneal reflex constrained inside the palpebral fissure."""
    x1, y1, x2, y2 = [float(v) for v in cand.box_xyxy]
    bw = max(4.0, x2 - x1)
    bh = max(4.0, y2 - y1)
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    rad = 0.5 * bw

    if mask_reflex_with_eyelid:
        crop, cx1, cy1 = build_masked_crop_for_reflex(img_bgr, cand, erode_px=1)
    else:
        h, w = img_bgr.shape[:2]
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
            "eyelid_valid": cand.eyelid_valid,
            "box_in_mask_ratio": cand.box_in_mask_ratio,
            "bw_over_fissure_w": cand.bw_over_fissure_w,
            "bh_over_fissure_h": cand.bh_over_fissure_h,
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
        "eyelid_valid": cand.eyelid_valid,
        "box_in_mask_ratio": cand.box_in_mask_ratio,
        "bw_over_fissure_w": cand.bw_over_fissure_w,
        "bh_over_fissure_h": cand.bh_over_fissure_h,
    }
