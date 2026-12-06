"""Benchmark Baseline YOLO vs YOLO + Eyelid-Assisted Iris Validation & Selection."""

from __future__ import annotations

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

from scripts.eyelid_curve_infer import load_eyelid_curve_model
from scripts.eyelid_iris_refiner import (
    EyelidIrisCandidate,
    measure_eye_reflex_with_eyelid,
    select_two_irises_with_eyelid,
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

YOLO_WEIGHTS = REPO_ROOT / "research" / "iris_yolo" / "yolo11n_round2" / "weights" / "best.pt"
EYELID_WEIGHTS = REPO_ROOT / "model_eyelid_byHan" / "eyelid_convnextv2_v2.pt"
UNIQUE165_DIR = Path(r"D:\IMAGE_REAL_STRABISMUS\finetune_detact_iris\yolo_test_unique165_eval")
CLEAR122_DIR = REPO_ROOT / "data" / "curated" / "clear_images_20261010_strict"
OUT_DIR = REPO_ROOT / "reports" / "eyelid_iris_ablation_v1"


def box_iou(a: np.ndarray, b: np.ndarray) -> float:
    x1 = max(float(a[0]), float(b[0]))
    y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2]))
    y2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, float(a[2] - a[0])) * max(0.0, float(a[3] - a[1]))
    area_b = max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))
    union = area_a + area_b - inter
    return inter / max(union, 1e-6)


def load_gt_boxes(label_path: Path, img_w: int, img_h: int) -> List[np.ndarray]:
    gt: List[np.ndarray] = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        _, cxn, cyn, wn, hn = [float(x) for x in parts]
        cx, cy = cxn * img_w, cyn * img_h
        w, h = wn * img_w, hn * img_h
        gt.append(np.array([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], dtype=np.float32))
    gt.sort(key=lambda b: float(b[0] + b[2]))
    return gt


def summarize_errors(vals: List[float]) -> Dict[str, Any]:
    if not vals:
        return {"n": 0}
    s = sorted(vals)
    p95 = s[min(len(s) - 1, int(0.95 * (len(s) - 1)))]
    return {
        "n": len(s),
        "mean": round(statistics.mean(s), 3),
        "median": round(statistics.median(s), 3),
        "p95": round(p95, 3),
        "max": round(max(s), 3),
    }


def eval_unique165(yolo_model: YOLO, eyelid_model: Any, device_str: str, yolo_device: Any) -> Dict[str, Any]:
    img_dir = UNIQUE165_DIR / "images"
    lbl_dir = UNIQUE165_DIR / "labels"
    img_paths = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)

    stats: Dict[str, Dict[str, Any]] = {
        "baseline_yolo_conf035": {"pairs": 0, "matched_gt": 0, "ious": [], "center_errs": [], "bw_errs": [], "missed": []},
        "eyelid_assisted_conf006": {"pairs": 0, "matched_gt": 0, "ious": [], "center_errs": [], "bw_errs": [], "missed": []},
    }

    for img_path in img_paths:
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            continue
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            continue
        H, W = img_bgr.shape[:2]
        gt_boxes = load_gt_boxes(lbl_path, W, H)
        if len(gt_boxes) != 2:
            continue

        # Run once at conf=0.06 and slice for conf=0.35
        res = yolo_model.predict(
            source=img_bgr, imgsz=640, conf=0.06, iou=0.45, max_det=10, device=yolo_device, verbose=False
        )[0]
        boxes_all = res.boxes.xyxy.cpu().numpy() if len(res.boxes) else np.empty((0, 4))
        confs_all = res.boxes.conf.cpu().numpy() if len(res.boxes) else np.empty((0,))

        keep35 = confs_all >= 0.35
        pair_base = select_two_irises(boxes_all[keep35], confs_all[keep35])
        pair_eye = select_two_irises_with_eyelid(img_bgr, boxes_all, confs_all, eyelid_model, device=device_str)

        preds = {
            "baseline_yolo_conf035": [pair_base[0][0], pair_base[1][0]] if pair_base else [],
            "eyelid_assisted_conf006": [pair_eye[0].box_xyxy, pair_eye[1].box_xyxy] if pair_eye else [],
        }

        for key, pred_boxes in preds.items():
            st = stats[key]
            if len(pred_boxes) == 2:
                st["pairs"] += 1
                # Optimal assignment between 2 GT boxes and 2 pred boxes
                d01 = box_iou(gt_boxes[0], pred_boxes[0]) + box_iou(gt_boxes[1], pred_boxes[1])
                d10 = box_iou(gt_boxes[0], pred_boxes[1]) + box_iou(gt_boxes[1], pred_boxes[0])
                assigned = [(gt_boxes[0], pred_boxes[0]), (gt_boxes[1], pred_boxes[1])] if d01 >= d10 else [
                    (gt_boxes[0], pred_boxes[1]),
                    (gt_boxes[1], pred_boxes[0]),
                ]
                for gb, pb in assigned:
                    iou = box_iou(gb, pb)
                    if iou >= 0.50:
                        st["matched_gt"] += 1
                    st["ious"].append(iou)
                    gcx, gcy = 0.5 * (float(gb[0]) + float(gb[2])), 0.5 * (float(gb[1]) + float(gb[3]))
                    pcx, pcy = 0.5 * (float(pb[0]) + float(pb[2])), 0.5 * (float(pb[1]) + float(pb[3]))
                    st["center_errs"].append(math.hypot(pcx - gcx, pcy - gcy))
                    st["bw_errs"].append(abs(float(pb[2] - pb[0]) - float(gb[2] - gb[0])))
            else:
                st["missed"].append(img_path.name)

    out: Dict[str, Any] = {"n_images": len(img_paths), "n_gt_irises": len(img_paths) * 2}
    for key, st in stats.items():
        out[key] = {
            "pairs_detected": st["pairs"],
            "matched_iou50": st["matched_gt"],
            "recall_iou50": round(st["matched_gt"] / max(1, len(img_paths) * 2), 4),
            "iou": summarize_errors(st["ious"]),
            "center_err_px": summarize_errors(st["center_errs"]),
            "bw_err_px": summarize_errors(st["bw_errs"]),
            "missed_files": st["missed"],
        }
    return out


def draw_iris_eyelid_overlay(
    img_bgr: np.ndarray,
    od_data: Optional[Dict[str, Any]],
    os_data: Optional[Dict[str, Any]],
    od_cand: Optional[EyelidIrisCandidate],
    os_cand: Optional[EyelidIrisCandidate],
    true_lbl: str,
    pred_lbl: str,
    v_mm: Optional[float],
    qc_tier: str,
    meas_rel: bool,
) -> np.ndarray:
    vis = img_bgr.copy()
    mask_tint = np.zeros_like(vis)
    has_tint = False

    for cand in (od_cand, os_cand):
        if cand is not None:
            rx0, ry0, rx1, ry1 = cand.roi_box
            lm = cand.eyelid.binary_mask
            if (ry1 - ry0) == lm.shape[0] and (rx1 - rx0) == lm.shape[1]:
                mask_tint[ry0:ry1, rx0:rx1][lm > 0] = (0, 210, 170)
                has_tint = True
    if has_tint:
        vis = cv2.addWeighted(vis, 1.0, mask_tint, 0.18, 0.0)

    for eye_name, data, cand, color in [
        ("OD", od_data, od_cand, (80, 255, 80)),
        ("OS", os_data, os_cand, (255, 200, 60)),
    ]:
        if data is None:
            continue
        if cand is not None:
            up_pts = np.round(np.asarray(cand.eyelid.upper_eyelid_contour, dtype=np.float32)).astype(np.int32)
            low_pts = np.round(np.asarray(cand.eyelid.lower_eyelid_contour, dtype=np.float32)).astype(np.int32)
            if len(up_pts) >= 2:
                cv2.polylines(vis, [up_pts], False, (0, 220, 220), 1, cv2.LINE_AA)
            if len(low_pts) >= 2:
                cv2.polylines(vis, [low_pts], False, (220, 120, 220), 1, cv2.LINE_AA)
        x1, y1, x2, y2 = [int(round(v)) for v in data["box"]]
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        cx, cy = int(round(data["iris_cx"])), int(round(data["iris_cy"]))
        cv2.drawMarker(vis, (cx, cy), color, cv2.MARKER_CROSS, 9, 1)
        if data["reflex_x"] is not None:
            rx, ry = int(round(data["reflex_x"])), int(round(data["reflex_y"]))
            cv2.circle(vis, (rx, ry), 3, (0, 0, 255), -1)
        dx_txt = f"{data['dx_mm']:+.2f}" if data["dx_mm"] is not None else "NA"
        bw_txt = f"bw={data['bw_px']:.0f}"
        cv2.putText(vis, f"{eye_name} dx={dx_txt} {bw_txt}", (x1, max(14, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 2)
        cv2.putText(vis, f"{eye_name} dx={dx_txt} {bw_txt}", (x1, max(14, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1)

    v_txt = f"{v_mm:+.2f}mm" if v_mm is not None else "NA"
    header = f"GT:{true_lbl} | Pred:{pred_lbl} V={v_txt} | QC={qc_tier} rel={meas_rel}"
    cv2.putText(vis, header, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(vis, header, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, cv2.LINE_AA)
    return vis


def eval_clear122(yolo_model: YOLO, eyelid_model: Any, device_str: str, yolo_device: Any) -> Dict[str, Any]:
    items: List[Tuple[Path, str]] = []
    for folder_name, cls_name in LABEL_MAP.items():
        sub = CLEAR122_DIR / folder_name
        if sub.exists():
            for p in sorted(sub.iterdir()):
                if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                    items.append((p, cls_name))

    overlays_dir = OUT_DIR / "overlays_clear122"
    overlays_dir.mkdir(parents=True, exist_ok=True)

    modes = ["baseline_yolo_conf035", "eyelid_assisted_conf006"]
    records_by_mode: Dict[str, List[Dict[str, Any]]] = {m: [] for m in modes}

    for img_path, true_lbl in items:
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            continue
        H, W = img_bgr.shape[:2]
        res = yolo_model.predict(
            source=img_bgr, imgsz=640, conf=0.06, iou=0.45, max_det=10, device=yolo_device, verbose=False
        )[0]
        boxes_all = res.boxes.xyxy.cpu().numpy() if len(res.boxes) else np.empty((0, 4))
        confs_all = res.boxes.conf.cpu().numpy() if len(res.boxes) else np.empty((0,))

        # 1) Baseline
        keep35 = confs_all >= 0.35
        pair_base = select_two_irises(boxes_all[keep35], confs_all[keep35])
        od_b = pair_base[0][0] if pair_base else None
        os_b = pair_base[1][0] if pair_base else None
        qc_b = evaluate_detection_qc(int(keep35.sum()), od_b, os_b, W)
        if pair_base is None:
            records_by_mode["baseline_yolo_conf035"].append({
                "file": img_path.relative_to(CLEAR122_DIR).as_posix(),
                "true": true_lbl,
                "pred": "inconclusive",
                "detection_ok": False,
                "measurement_reliable": False,
                "qc_tier": "REJECT",
                "V_mm": None,
            })
        else:
            od_m = measure_eye_reflex_hvid(img_bgr, od_b, hvid_mm=DEFAULT_HVID_MM)
            os_m = measure_eye_reflex_hvid(img_bgr, os_b, hvid_mm=DEFAULT_HVID_MM)
            ref_ok = (od_m["reflex_tier"] != "REJECT") and (os_m["reflex_tier"] != "REJECT")
            tier = "REJECT" if not ref_ok else (
                "REVIEW" if qc_b["detection_tier"] == "PASS" and ("REVIEW" in (od_m["reflex_tier"], os_m["reflex_tier"])) else qc_b["detection_tier"]
            )
            rel = qc_b["measurement_geometry_ok"] and ref_ok
            v_mm = round(os_m["dx_mm"] - od_m["dx_mm"], 3) if (od_m["dx_mm"] is not None and os_m["dx_mm"] is not None) else None
            pred = classify_vergence_v(v_mm, qc_b["detection_ok"], ref_ok)
            records_by_mode["baseline_yolo_conf035"].append({
                "file": img_path.relative_to(CLEAR122_DIR).as_posix(),
                "true": true_lbl,
                "pred": pred,
                "detection_ok": qc_b["detection_ok"],
                "measurement_reliable": rel,
                "qc_tier": tier,
                "V_mm": v_mm,
            })

        # 2) Eyelid-assisted iris selection + eyelid-masked reflex
        pair_eye = select_two_irises_with_eyelid(img_bgr, boxes_all, confs_all, eyelid_model, device=device_str)
        od_c = pair_eye[0] if pair_eye else None
        os_c = pair_eye[1] if pair_eye else None
        od_eb = od_c.box_xyxy if od_c else None
        os_eb = os_c.box_xyxy if os_c else None
        n_clean = 2 if (od_c is not None and os_c is not None and od_c.eyelid_valid and os_c.eyelid_valid) else len(boxes_all)
        qc_e = evaluate_detection_qc(n_clean, od_eb, os_eb, W)
        if pair_eye is None:
            records_by_mode["eyelid_assisted_conf006"].append({
                "file": img_path.relative_to(CLEAR122_DIR).as_posix(),
                "true": true_lbl,
                "pred": "inconclusive",
                "detection_ok": False,
                "measurement_reliable": False,
                "qc_tier": "REJECT",
                "V_mm": None,
                "eyelid_pair_valid": False,
            })
        else:
            od_m = measure_eye_reflex_with_eyelid(img_bgr, od_c, hvid_mm=DEFAULT_HVID_MM, mask_reflex_with_eyelid=True)
            os_m = measure_eye_reflex_with_eyelid(img_bgr, os_c, hvid_mm=DEFAULT_HVID_MM, mask_reflex_with_eyelid=True)
            eyelid_pair_valid = bool(od_c.eyelid_valid and os_c.eyelid_valid)
            ref_ok = (od_m["reflex_tier"] != "REJECT") and (os_m["reflex_tier"] != "REJECT")
            det_ok = qc_e["detection_ok"] and eyelid_pair_valid
            tier = "REJECT" if (not ref_ok or not det_ok) else (
                "REVIEW" if qc_e["detection_tier"] == "PASS" and ("REVIEW" in (od_m["reflex_tier"], os_m["reflex_tier"])) else qc_e["detection_tier"]
            )
            rel = qc_e["measurement_geometry_ok"] and ref_ok and eyelid_pair_valid
            v_mm = round(os_m["dx_mm"] - od_m["dx_mm"], 3) if (od_m["dx_mm"] is not None and os_m["dx_mm"] is not None) else None
            pred = classify_vergence_v(v_mm, det_ok, ref_ok)
            records_by_mode["eyelid_assisted_conf006"].append({
                "file": img_path.relative_to(CLEAR122_DIR).as_posix(),
                "true": true_lbl,
                "pred": pred,
                "detection_ok": det_ok,
                "measurement_reliable": rel,
                "qc_tier": tier,
                "V_mm": v_mm,
                "eyelid_pair_valid": eyelid_pair_valid,
            })
            if img_path.name in ("esotropia_019.jpg", "esotropia_026.jpg", "esotropia_041.jpg", "esotropia_042.png", "normal_049.jpg", "normal_055.jpg", "esotropia_029.jpg", "normal_043.jpg", "normal_001.jpg"):
                vis = draw_iris_eyelid_overlay(
                    img_bgr, od_m, os_m, od_c, os_c, true_lbl, pred, v_mm, tier, rel
                )
                out_name = img_path.relative_to(CLEAR122_DIR).as_posix().replace("/", "__")
                cv2.imwrite(str(overlays_dir / out_name), vis)

    summary: Dict[str, Any] = {"n_total": len(items)}
    for mode in modes:
        recs = records_by_mode[mode]
        scored = [r for r in recs if r["pred"] != "inconclusive"]
        acc_scored = sum(1 for r in scored if r["pred"] == r["true"]) / max(1, len(scored))
        rel = [r for r in scored if r["measurement_reliable"]]
        acc_rel = sum(1 for r in rel if r["pred"] == r["true"]) / max(1, len(rel))
        nor_v = [r["V_mm"] for r in rel if r["true"] == "normal" and r["V_mm"] is not None]
        eso_v = [r["V_mm"] for r in rel if r["true"] == "esotropia" and r["V_mm"] is not None]
        exo_v = [r["V_mm"] for r in rel if r["true"] == "exotropia" and r["V_mm"] is not None]
        summary[mode] = {
            "detection_ok_count": sum(1 for r in recs if r["detection_ok"]),
            "scored_count": len(scored),
            "reliable_count": len(rel),
            "accuracy_on_scored": round(acc_scored, 4),
            "accuracy_on_reliable": round(acc_rel, 4),
            "normal_V_mean": round(statistics.mean(nor_v), 3) if nor_v else None,
            "normal_V_std": round(statistics.pstdev(nor_v), 3) if nor_v else None,
            "eso_V_mean": round(statistics.mean(eso_v), 3) if eso_v else None,
            "exo_V_mean": round(statistics.mean(exo_v), 3) if exo_v else None,
            "reject_files": [r["file"] for r in recs if r["qc_tier"] == "REJECT"],
        }

    # Save CSV comparison
    csv_path = OUT_DIR / "clear122_comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "true", "base_pred", "base_qc", "base_V", "eye_pred", "eye_qc", "eye_V"])
        for rb, re in zip(records_by_mode["baseline_yolo_conf035"], records_by_mode["eyelid_assisted_conf006"]):
            writer.writerow([rb["file"], rb["true"], rb["pred"], rb["qc_tier"], rb["V_mm"], re["pred"], re["qc_tier"], re["V_mm"]])

    return summary


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device_str = "cuda:0" if torch.cuda.is_available() else "cpu"
    yolo_device = 0 if torch.cuda.is_available() else "cpu"

    yolo_model = YOLO(str(YOLO_WEIGHTS))
    eyelid_model = load_eyelid_curve_model(EYELID_WEIGHTS, device=device_str)

    t0 = time.perf_counter()
    res_165 = eval_unique165(yolo_model, eyelid_model, device_str, yolo_device)
    t1 = time.perf_counter()
    res_122 = eval_clear122(yolo_model, eyelid_model, device_str, yolo_device)
    t2 = time.perf_counter()

    report = {
        "timing_s": {"unique165": round(t1 - t0, 2), "clear122": round(t2 - t1, 2)},
        "unique165_gt_iris": res_165,
        "clear122_hirschberg": res_122,
    }
    (OUT_DIR / "ablation_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
