"""Local integration test: YOLO11n iris + EyelidCurveUNet + detect_corneal_reflex."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.eyelid_curve_infer import (
    EyelidSegmentationResult,
    infer_eyelid_curve,
    load_eyelid_curve_model,
)
from scripts.hirschberg_yolo_pipeline import (
    DEFAULT_HVID_MM,
    IMAGE_EXTS,
    LABEL_MAP,
    classify_vergence_v,
    evaluate_detection_qc,
    measure_eye_reflex_hvid,
    select_two_irises,
)

DEFAULT_YOLO_WEIGHTS = REPO_ROOT / "research" / "iris_yolo" / "yolo11n_round2" / "weights" / "best.pt"
DEFAULT_EYELID_WEIGHTS = REPO_ROOT / "model_eyelid_byHan" / "eyelid_convnextv2_v2.pt"
DEFAULT_SOURCE = REPO_ROOT / "data" / "curated" / "clear_images_20261010_strict"
DEFAULT_OUT = REPO_ROOT / "reports" / "yolo_eyelid_reflex_clear122_v1"


def build_eye_roi_box(
    box_xyxy: np.ndarray,
    partner_box_xyxy: Optional[np.ndarray],
    img_w: int,
    img_h: int,
) -> Tuple[int, int, int, int]:
    """Expand an iris box into a full palpebral-fissure ROI without crossing into the partner eye."""
    x1, y1, x2, y2 = [float(v) for v in box_xyxy]
    bw = max(4.0, x2 - x1)
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)

    half_w = 1.35 * bw
    if partner_box_xyxy is not None:
        pcx = 0.5 * (float(partner_box_xyxy[0]) + float(partner_box_xyxy[2]))
        ied = abs(pcx - cx)
        if ied > 1.0:
            half_w = min(half_w, 0.48 * ied)

    top_h = 0.95 * bw
    bot_h = 0.85 * bw

    rx0 = max(0, int(math.floor(cx - half_w)))
    rx1 = min(img_w, int(math.ceil(cx + half_w)))
    ry0 = max(0, int(math.floor(cy - top_h)))
    ry1 = min(img_h, int(math.ceil(cy + bot_h)))
    if rx1 <= rx0 + 4:
        rx0, rx1 = max(0, int(x1)), min(img_w, int(x2))
    if ry1 <= ry0 + 4:
        ry0, ry1 = max(0, int(y1)), min(img_h, int(y2))
    return (rx0, ry0, rx1, ry1)


def compute_eyelid_metrics(
    eyelid_res: Optional[EyelidSegmentationResult],
    y_ref: float,
    bw_px: float,
    hvid_mm: float = DEFAULT_HVID_MM,
) -> Dict[str, Any]:
    if eyelid_res is None or not eyelid_res.is_valid:
        return {
            "eyelid_ok": False,
            "pfh_px": None,
            "pfh_mm": None,
            "mrd1_px": None,
            "mrd1_mm": None,
            "mrd2_px": None,
            "mrd2_mm": None,
            "eyelid_conf": None,
            "eyelid_flags": "NO_MASK",
        }

    mm_per_px = hvid_mm / max(bw_px, 1e-6)
    y_margin = float(eyelid_res.margin_point[1])
    y_lower = float(eyelid_res.lower_margin_point[1])
    pfh_px = float(eyelid_res.pfh_px)
    mrd1_px = y_ref - y_margin
    mrd2_px = y_lower - y_ref

    return {
        "eyelid_ok": True,
        "pfh_px": round(pfh_px, 2),
        "pfh_mm": round(pfh_px * mm_per_px, 2),
        "mrd1_px": round(mrd1_px, 2),
        "mrd1_mm": round(mrd1_px * mm_per_px, 2),
        "mrd2_px": round(mrd2_px, 2),
        "mrd2_mm": round(mrd2_px * mm_per_px, 2),
        "eyelid_conf": round(float(eyelid_res.confidence_score), 3),
        "eyelid_flags": ";".join(eyelid_res.warning_flags),
    }


def draw_combined_overlay(
    img_bgr: np.ndarray,
    od_data: Optional[Dict[str, Any]],
    os_data: Optional[Dict[str, Any]],
    od_roi: Optional[Tuple[int, int, int, int]],
    os_roi: Optional[Tuple[int, int, int, int]],
    od_lid: Optional[EyelidSegmentationResult],
    os_lid: Optional[EyelidSegmentationResult],
    od_metrics: Optional[Dict[str, Any]],
    os_metrics: Optional[Dict[str, Any]],
    true_lbl: str,
    pred_lbl: str,
    v_mm: Optional[float],
    qc_tier: str,
) -> np.ndarray:
    vis = img_bgr.copy()
    mask_tint = np.zeros_like(vis)
    has_tint = False

    eye_items = [
        ("OD", od_data, od_roi, od_lid, od_metrics, (80, 255, 80)),
        ("OS", os_data, os_roi, os_lid, os_metrics, (255, 200, 60)),
    ]

    for eye_name, data, roi, lid, met, box_color in eye_items:
        if lid is not None and roi is not None:
            rx0, ry0, rx1, ry1 = roi
            m = lid.binary_mask
            mh, mw = m.shape[:2]
            if (ry1 - ry0) == mh and (rx1 - rx0) == mw:
                mask_tint[ry0:ry1, rx0:rx1][m > 0] = (0, 220, 180)
                has_tint = True

    if has_tint:
        vis = cv2.addWeighted(vis, 1.0, mask_tint, 0.22, 0.0)

    for eye_name, data, roi, lid, met, box_color in eye_items:
        if data is None:
            continue
        x1, y1, x2, y2 = [int(round(v)) for v in data["box"]]
        cv2.rectangle(vis, (x1, y1), (x2, y2), box_color, 1)

        if roi is not None:
            rx0, ry0, rx1, ry1 = roi
            cv2.rectangle(vis, (rx0, ry0), (rx1, ry1), (140, 140, 140), 1)

        cx, cy = int(round(data["iris_cx"])), int(round(data["iris_cy"]))
        cv2.drawMarker(vis, (cx, cy), box_color, cv2.MARKER_CROSS, 8, 1)

        if data["reflex_x"] is not None:
            rx, ry = int(round(data["reflex_x"])), int(round(data["reflex_y"]))
            cv2.circle(vis, (rx, ry), 3, (0, 0, 255), -1)

        if lid is not None and lid.is_valid:
            up_pts = np.round(np.asarray(lid.upper_eyelid_contour, dtype=np.float32)).astype(np.int32)
            low_pts = np.round(np.asarray(lid.lower_eyelid_contour, dtype=np.float32)).astype(np.int32)
            if len(up_pts) >= 2:
                cv2.polylines(vis, [up_pts], False, (0, 255, 255), 2, cv2.LINE_AA)
            if len(low_pts) >= 2:
                cv2.polylines(vis, [low_pts], False, (255, 100, 255), 2, cv2.LINE_AA)

            mx, my = int(round(lid.margin_point[0])), int(round(lid.margin_point[1]))
            lx, ly = int(round(lid.lower_margin_point[0])), int(round(lid.lower_margin_point[1]))
            cv2.line(vis, (mx, my), (lx, ly), (255, 255, 255), 1, cv2.LINE_AA)
            cv2.circle(vis, (mx, my), 3, (0, 255, 255), -1)
            cv2.circle(vis, (lx, ly), 3, (255, 100, 255), -1)

        label_parts = [eye_name]
        if data["dx_mm"] is not None:
            label_parts.append(f"dx={data['dx_mm']:+.2f}")
        if met and met["eyelid_ok"]:
            label_parts.append(f"PFH={met['pfh_mm']:.1f}")
            label_parts.append(f"M1={met['mrd1_mm']:.1f}")
        txt = " ".join(label_parts)
        ty = max(14, (roi[1] - 4) if roi is not None else (y1 - 4))
        tx = max(4, (roi[0]) if roi is not None else x1)
        cv2.putText(vis, txt, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(vis, txt, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.38, box_color, 1, cv2.LINE_AA)

    v_txt = f"{v_mm:+.2f}mm" if v_mm is not None else "NA"
    header = f"GT:{true_lbl} | Pred:{pred_lbl} V={v_txt} | QC={qc_tier}"
    cv2.putText(vis, header, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(vis, header, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
    return vis


def build_contact_sheet(
    image_paths: List[Path],
    out_path: Path,
    cols: int = 3,
    tile_w: int = 560,
    tile_h: int = 300,
) -> None:
    if not image_paths:
        return
    rows = math.ceil(len(image_paths) / cols)
    canvas = np.full((rows * tile_h, cols * tile_w, 3), 24, dtype=np.uint8)
    for idx, p in enumerate(image_paths):
        im = cv2.imread(str(p))
        if im is None:
            continue
        r, c = divmod(idx, cols)
        h, w = im.shape[:2]
        scale = min((tile_w - 8) / max(w, 1), (tile_h - 26) / max(h, 1))
        nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        resized = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        x0 = c * tile_w + (tile_w - nw) // 2
        y0 = r * tile_h + 22 + (tile_h - 26 - nh) // 2
        canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
        cv2.putText(
            canvas,
            p.name,
            (c * tile_w + 6, r * tile_h + 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (220, 220, 220),
            1,
            cv2.LINE_AA,
        )
    cv2.imwrite(str(out_path), canvas)


def safe_stats(vals: List[float]) -> Dict[str, Any]:
    if not vals:
        return {"n": 0}
    return {
        "n": len(vals),
        "mean": round(statistics.mean(vals), 3),
        "median": round(statistics.median(vals), 3),
        "std": round(statistics.pstdev(vals), 3),
        "min": round(min(vals), 3),
        "max": round(max(vals), 3),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--yolo-weights", type=Path, default=DEFAULT_YOLO_WEIGHTS)
    parser.add_argument("--eyelid-weights", type=Path, default=DEFAULT_EYELID_WEIGHTS)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--conf", type=float, default=0.35)
    parser.add_argument("--hvid-mm", type=float, default=DEFAULT_HVID_MM)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    overlays_dir = args.out / "overlays"
    overlays_dir.mkdir(parents=True, exist_ok=True)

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

    device_str = "cuda:0" if torch.cuda.is_available() else "cpu"
    yolo_device = 0 if torch.cuda.is_available() else "cpu"

    yolo_model = YOLO(str(args.yolo_weights))
    eyelid_model = load_eyelid_curve_model(args.eyelid_weights, device=device_str)

    records: List[Dict[str, Any]] = []
    saved_by_class: Dict[str, List[Path]] = {"esotropia": [], "exotropia": [], "normal": [], "unknown": []}
    special_overlays: List[Path] = []
    t_total_start = time.perf_counter()

    for img_path, true_lbl in items:
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            continue
        H, W = img_bgr.shape[:2]

        res = yolo_model.predict(
            source=img_bgr, imgsz=640, conf=args.conf, iou=0.45, max_det=6, device=yolo_device, verbose=False
        )[0]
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
                "od_dx_mm": None,
                "os_dx_mm": None,
                "V_mm": None,
                "od_eyelid_ok": False,
                "os_eyelid_ok": False,
                "od_pfh_mm": None,
                "os_pfh_mm": None,
                "od_mrd1_mm": None,
                "os_mrd1_mm": None,
                "od_mrd2_mm": None,
                "os_mrd2_mm": None,
                "od_eyelid_conf": None,
                "os_eyelid_conf": None,
                "od_eyelid_flags": "NO_IRIS_PAIR",
                "os_eyelid_flags": "NO_IRIS_PAIR",
            })
            continue

        od_data = measure_eye_reflex_hvid(img_bgr, od_box, hvid_mm=args.hvid_mm)
        os_data = measure_eye_reflex_hvid(img_bgr, os_box, hvid_mm=args.hvid_mm)

        reflex_ok = (od_data["reflex_tier"] != "REJECT") and (os_data["reflex_tier"] != "REJECT")
        overall_tier = qc["detection_tier"]
        if not reflex_ok:
            overall_tier = "REJECT"
        elif overall_tier == "PASS" and ("REVIEW" in (od_data["reflex_tier"], os_data["reflex_tier"])):
            overall_tier = "REVIEW"

        measurement_reliable = qc["measurement_geometry_ok"] and reflex_ok
        v_mm = (
            round(os_data["dx_mm"] - od_data["dx_mm"], 3)
            if (od_data["dx_mm"] is not None and os_data["dx_mm"] is not None)
            else None
        )
        pred_lbl = classify_vergence_v(v_mm, qc["detection_ok"], reflex_ok)

        od_roi = build_eye_roi_box(od_box, os_box, W, H)
        os_roi = build_eye_roi_box(os_box, od_box, W, H)

        od_xref = od_data["reflex_x"] if od_data["reflex_x"] is not None else od_data["iris_cx"]
        od_yref = od_data["reflex_y"] if od_data["reflex_y"] is not None else od_data["iris_cy"]
        os_xref = os_data["reflex_x"] if os_data["reflex_x"] is not None else os_data["iris_cx"]
        os_yref = os_data["reflex_y"] if os_data["reflex_y"] is not None else os_data["iris_cy"]

        od_lid = infer_eyelid_curve(
            eyelid_model, img_bgr, od_roi, x_ref=float(od_xref), y_ref=float(od_yref), eye_side="OD", device=device_str
        )
        os_lid = infer_eyelid_curve(
            eyelid_model, img_bgr, os_roi, x_ref=float(os_xref), y_ref=float(os_yref), eye_side="OS", device=device_str
        )

        od_met = compute_eyelid_metrics(od_lid, float(od_yref), float(od_data["bw_px"]), hvid_mm=args.hvid_mm)
        os_met = compute_eyelid_metrics(os_lid, float(os_yref), float(os_data["bw_px"]), hvid_mm=args.hvid_mm)

        records.append({
            "file": img_path.relative_to(args.source).as_posix(),
            "true": true_lbl,
            "pred": pred_lbl,
            "detection_ok": qc["detection_ok"],
            "measurement_reliable": measurement_reliable,
            "qc_tier": overall_tier,
            "od_dx_mm": od_data["dx_mm"],
            "os_dx_mm": os_data["dx_mm"],
            "V_mm": v_mm,
            "od_eyelid_ok": od_met["eyelid_ok"],
            "os_eyelid_ok": os_met["eyelid_ok"],
            "od_pfh_mm": od_met["pfh_mm"],
            "os_pfh_mm": os_met["pfh_mm"],
            "od_mrd1_mm": od_met["mrd1_mm"],
            "os_mrd1_mm": os_met["mrd1_mm"],
            "od_mrd2_mm": od_met["mrd2_mm"],
            "os_mrd2_mm": os_met["mrd2_mm"],
            "od_eyelid_conf": od_met["eyelid_conf"],
            "os_eyelid_conf": os_met["eyelid_conf"],
            "od_eyelid_flags": od_met["eyelid_flags"],
            "os_eyelid_flags": os_met["eyelid_flags"],
        })

        vis = draw_combined_overlay(
            img_bgr,
            od_data,
            os_data,
            od_roi,
            os_roi,
            od_lid,
            os_lid,
            od_met,
            os_met,
            true_lbl,
            pred_lbl,
            v_mm,
            overall_tier,
        )
        out_name = img_path.relative_to(args.source).as_posix().replace("/", "__")
        out_path = overlays_dir / out_name
        cv2.imwrite(str(out_path), vis)
        saved_by_class.setdefault(true_lbl, []).append(out_path)
        if img_path.name in ("esotropia_029.jpg", "normal_043.jpg", "exotropia_001.jpg", "normal_001.jpg"):
            special_overlays.append(out_path)

    elapsed_s = round(time.perf_counter() - t_total_start, 2)

    csv_path = args.out / "results.csv"
    if records:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
            writer.writeheader()
            writer.writerows(records)

    n_total = len(records)
    both_eyelid_ok = [r for r in records if r["od_eyelid_ok"] and r["os_eyelid_ok"]]
    od_ok = [r for r in records if r["od_eyelid_ok"]]
    os_ok = [r for r in records if r["os_eyelid_ok"]]
    reliable_both = [r for r in both_eyelid_ok if r["measurement_reliable"]]

    pfh_all = [r["od_pfh_mm"] for r in reliable_both if r["od_pfh_mm"] is not None] + [
        r["os_pfh_mm"] for r in reliable_both if r["os_pfh_mm"] is not None
    ]
    mrd1_all = [r["od_mrd1_mm"] for r in reliable_both if r["od_mrd1_mm"] is not None] + [
        r["os_mrd1_mm"] for r in reliable_both if r["os_mrd1_mm"] is not None
    ]
    mrd2_all = [r["od_mrd2_mm"] for r in reliable_both if r["mrd2_mm"] is not None] if False else [
        r["od_mrd2_mm"] for r in reliable_both if r["od_mrd2_mm"] is not None
    ] + [r["os_mrd2_mm"] for r in reliable_both if r["os_mrd2_mm"] is not None]
    pfh_asym = [
        abs(r["od_pfh_mm"] - r["os_pfh_mm"])
        for r in reliable_both
        if r["od_pfh_mm"] is not None and r["os_pfh_mm"] is not None
    ]
    droop_flags = [
        r["file"]
        for r in records
        if ("SEVERE_DROOP" in (r["od_eyelid_flags"] or "")) or ("SEVERE_DROOP" in (r["os_eyelid_flags"] or ""))
    ]

    summary = {
        "n_total": n_total,
        "device": device_str,
        "elapsed_s": elapsed_s,
        "ms_per_image": round(1000.0 * elapsed_s / max(n_total, 1), 1),
        "od_eyelid_ok_count": len(od_ok),
        "os_eyelid_ok_count": len(os_ok),
        "both_eyelid_ok_count": len(both_eyelid_ok),
        "reliable_both_count": len(reliable_both),
        "reliable_pfh_mm": safe_stats(pfh_all),
        "reliable_mrd1_mm": safe_stats(mrd1_all),
        "reliable_mrd2_mm": safe_stats(mrd2_all),
        "reliable_pfh_asymmetry_mm": safe_stats(pfh_asym),
        "severe_droop_flagged_files": droop_flags,
    }

    summary_path = args.out / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Build curated contact sheet (mix of special cases + eso + exo + normal + unknown)
    sheet_items: List[Path] = []
    seen = set()
    for p in special_overlays:
        if p not in seen:
            sheet_items.append(p)
            seen.add(p)
    for cls_key in ("esotropia", "exotropia", "normal", "unknown"):
        cand = saved_by_class.get(cls_key, [])
        step = max(1, len(cand) // 3)
        for p in cand[::step][:3]:
            if p not in seen:
                sheet_items.append(p)
                seen.add(p)
    build_contact_sheet(sheet_items[:12], args.out / "contact_sheet_sample12.jpg", cols=3)

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
