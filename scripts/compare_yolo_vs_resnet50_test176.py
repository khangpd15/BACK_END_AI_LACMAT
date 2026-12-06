"""Side-by-side comparison of:
  1. New Pipeline: YOLO11n (round 2) Iris Detector + Corneal Reflex (Hirschberg)
  2. Old Pipeline: ResNet50 + Geometry (resnet50_regularization_20261122_v1 + localizer_best.pt)
on D:\\IMAGE_REAL_STRABISMUS\\finetune_detact_iris\\test_detact_iris_img (176 images).

Outputs:
  - REPORT.md (Vietnamese summary & disagreement analysis)
  - comparison.csv (per-image predictions from both pipelines)
  - summary.json
  - index.html + overlays/ (visual review gallery)
"""

from __future__ import annotations

import csv
import html
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.prepare_hirschberg_602020 import CLASSES, sha
from scripts.hirschberg_localizer import prepare
from scripts.test_resnet50_folder import load_classifier
from research.hirschberg_training.models import make_localizer
from research.hirschberg_training.data import decode
from scripts.hirschberg_yolo_pipeline import select_two_irises, measure_eye_reflex

TEST_DIR = Path(r"D:\IMAGE_REAL_STRABISMUS\finetune_detact_iris\test_detact_iris_img")
YOLO_WEIGHTS = ROOT / "research/iris_yolo/yolo11n_round2/weights/best.pt"
RESNET_RUN = ROOT / "research/hirschberg_training/runs/resnet50_regularization_20261122_v1"
OUT_DIR = ROOT / "reports/compare_yolo_vs_resnet50_test176_v1"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def classify_yolo_kappa(od: Dict[str, Any], os_eye: Dict[str, Any], kappa_center: float = -0.82, half_band: float = 0.73) -> str:
    od_dx, os_dx = od.get("dx_mm"), os_eye.get("dx_mm")
    if od_dx is None or os_dx is None:
        return "inconclusive"
    v = os_dx - od_dx
    if v > kappa_center + half_band:
        return "esotropia"
    if v < kappa_center - half_band:
        return "exotropia"
    return "normal"


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "overlays").mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 1. Load New Pipeline (YOLO11n round 2)
    yolo = YOLO(str(YOLO_WEIGHTS))

    # 2. Load Old Pipeline (ResNet50 + tiny_unet localizer)
    bundle = json.loads((RESNET_RUN / "bundle.json").read_text(encoding="utf-8"))
    clf_path = RESNET_RUN / bundle["classifier"]["path"]
    loc_path = RESNET_RUN / bundle["localizer"]["path"]
    if not loc_path.is_file():
        loc_path = ROOT / bundle["localizer"]["path"]
    ck = torch.load(clf_path, map_location="cpu", weights_only=True)
    lc = torch.load(loc_path, map_location="cpu", weights_only=True)
    resnet = load_classifier(torch, ck, "resnet50").to(device)
    localizer = make_localizer(torch).to(device)
    localizer.load_state_dict(lc["state_dict"], strict=True)
    localizer.eval()

    imgs = sorted([p for p in TEST_DIR.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS])
    records: List[Dict[str, Any]] = []
    cards: List[str] = []

    with torch.inference_mode():
        for idx, img_path in enumerate(imgs, 1):
            img_bgr = cv2.imread(str(img_path))
            # --- New Pipeline ---
            res = yolo.predict(source=img_bgr, imgsz=640, conf=0.35, iou=0.45, max_det=6, device=0 if device == "cuda" else "cpu", verbose=False)[0]
            boxes = res.boxes.xyxy.cpu().numpy() if len(res.boxes) else np.empty((0, 4))
            confs = res.boxes.conf.cpu().numpy() if len(res.boxes) else np.empty((0,))
            pair = select_two_irises(boxes, confs)

            od_data, os_data = None, None
            if pair is None:
                new_pred = "inconclusive"
                new_reason = f"detected_{len(boxes)}_irises"
                vergence_mm = None
                od_dx_mm, os_dx_mm = None, None
            else:
                (od_b, _), (os_b, _) = pair
                od_data = measure_eye_reflex(img_bgr, od_b)
                os_data = measure_eye_reflex(img_bgr, os_b)
                new_pred = classify_yolo_kappa(od_data, os_data)
                new_reason = "ok" if new_pred != "inconclusive" else f"od={od_data['reflex_status']},os={os_data['reflex_status']}"
                od_dx_mm, os_dx_mm = od_data["dx_mm"], os_data["dx_mm"]
                vergence_mm = round(os_dx_mm - od_dx_mm, 3) if (od_dx_mm is not None and os_dx_mm is not None) else None

            # --- Old Pipeline (ResNet50 + Geometry) ---
            with Image.open(img_path) as im:
                im.load()
                exif = im.getexif().get(274, 1)
                pil_rgb = im.convert("RGB")
                w, h = pil_rgb.size

            old_pred = "inconclusive"
            old_scores = {c: None for c in CLASSES}
            old_reason = "ok"
            old_points = {}
            if exif != 1:
                old_reason = f"exif_{exif}"
            else:
                array, transform = prepare(pil_rgb, ck["size"])
                tensor = torch.tensor(array)[None].to(device)
                maps, _ = localizer(tensor)
                points, geometry = decode(
                    maps[0].cpu(),
                    {"row": {"width": w, "height": h, "orientation": "unmirrored"}, "transform": transform},
                )
                old_points = points
                norm_geom = ((geometry - ck["geometry_mean"]) / ck["geometry_std"])[None].to(device)
                probs = resnet(tensor, norm_geom).softmax(-1)[0].cpu().tolist()
                old_scores = dict(zip(CLASSES, [round(float(x), 4) for x in probs]))
                old_pred = CLASSES[max(range(3), key=lambda i: probs[i])]

            agree = (new_pred == old_pred)

            # --- Side-by-side overlay ---
            vis_new = img_bgr.copy()
            if od_data and os_data:
                for eye_name, d, color in [("OD", od_data, (0, 255, 0)), ("OS", os_data, (255, 200, 0))]:
                    x1, y1, x2, y2 = [int(round(v)) for v in d["box"]]
                    cv2.rectangle(vis_new, (x1, y1), (x2, y2), color, 2)
                    cv2.drawMarker(vis_new, (int(round(d["iris_cx"])), int(round(d["iris_cy"]))), color, cv2.MARKER_CROSS, 10, 1)
                    if d["reflex_x"] is not None:
                        cv2.circle(vis_new, (int(round(d["reflex_x"])), int(round(d["reflex_y"]))), 3, (0, 0, 255), -1)
            cv2.putText(vis_new, f"NEW(YOLO): {new_pred} (v={vergence_mm})", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

            vis_old = img_bgr.copy()
            for k, pt in old_points.items():
                if pt:
                    px, py = int(round(pt[0])), int(round(pt[1]))
                    col = (48, 224, 128) if "pupil" in k else ((85, 85, 255) if "reflex" in k else (255, 170, 85))
                    cv2.circle(vis_old, (px, py), 3, col, -1)
            cv2.putText(vis_old, f"OLD(ResNet50): {old_pred}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

            combined = np.vstack([vis_new, vis_old])
            overlay_name = f"{img_path.stem}.jpg"
            cv2.imwrite(str(OUT_DIR / "overlays" / overlay_name), combined)

            rec = {
                "file": img_path.name,
                "new_yolo_pred": new_pred,
                "new_reason": new_reason,
                "vergence_mm": vergence_mm,
                "od_dx_mm": od_dx_mm,
                "os_dx_mm": os_dx_mm,
                "old_resnet50_pred": old_pred,
                "old_reason": old_reason,
                "old_prob_normal": old_scores["normal"],
                "old_prob_esotropia": old_scores["esotropia"],
                "old_prob_exotropia": old_scores["exotropia"],
                "agree": agree,
            }
            records.append(rec)
            badge = "MATCH" if agree else "DIFF"
            cards.append(
                f'<article class="{badge.lower()}">'
                f'<p><b>{idx}. {html.escape(img_path.name)}</b> [{badge}]<br>'
                f'Mới (YOLO11n+Reflex): <b>{new_pred}</b> (v={vergence_mm}mm) | '
                f'Cũ (ResNet50): <b>{old_pred}</b> (N={old_scores["normal"]}, Eso={old_scores["esotropia"]}, Exo={old_scores["exotropia"]})</p>'
                f'<img loading="lazy" src="overlays/{overlay_name}">'
                f'</article>'
            )

    new_counts = dict(Counter(r["new_yolo_pred"] for r in records))
    old_counts = dict(Counter(r["old_resnet50_pred"] for r in records))
    agree_cnt = sum(1 for r in records if r["agree"])
    pair_matrix = Counter((r["new_yolo_pred"], r["old_resnet50_pred"]) for r in records)

    summary = {
        "total_images": len(records),
        "new_yolo_counts": new_counts,
        "old_resnet50_counts": old_counts,
        "agreement_count": agree_cnt,
        "agreement_rate": round(agree_cnt / len(records), 4) if records else 0.0,
        "cross_tab": {f"{k[0]} -> {k[1]}": v for k, v in sorted(pair_matrix.items())},
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    with (OUT_DIR / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        w.writeheader()
        w.writerows(records)

    (OUT_DIR / "index.html").write_text(
        "<!doctype html><meta charset='utf-8'><title>So sánh YOLO11n+Reflex vs ResNet50 (176 ảnh Test)</title>"
        "<style>body{font:14px system-ui;max-width:1360px;margin:20px auto;background:#111;color:#eee}"
        "article{display:inline-block;width:48%;vertical-align:top;margin:0.8%;padding:8px;background:#1b222c;border-radius:8px;border:1px solid #2e3846}"
        "article.diff{border-color:#f59e0b} img{max-width:100%;border-radius:4px}</style>"
        f"<h1>So sánh Pipeline Mới (YOLO11n+Reflex) vs Cũ (ResNet50+Geometry) — 176 ảnh Test</h1>"
        f"<p>Tổng: {len(records)} ảnh | Đồng thuận: {agree_cnt}/{len(records)} ({100*agree_cnt/len(records):.1f}%) | Khung viền cam = 2 pipeline dự đoán khác nhau.</p>"
        + "".join(cards),
        encoding="utf-8",
    )

    # Generate REPORT.md
    diff_rows = [r for r in records if not r["agree"]]
    lines = [
        "# Báo cáo so sánh Pipeline Mới (YOLO11n + Reflex) vs Pipeline Cũ (ResNet50 + Geometry)",
        "",
        f"- **Tập dữ liệu**: `{TEST_DIR}` (**{len(records)} ảnh**)",
        f"- **Pipeline mới**: `YOLO11n` vòng 2 (`research/iris_yolo/yolo11n_round2/weights/best.pt`) + `detect_corneal_reflex` (bù góc kappa `-0.82 mm`, ngưỡng `±0.73 mm`)",
        f"- **Pipeline cũ**: `ResNet50 + Geometry` (`resnet50_regularization_20261122_v1` + `shared_602020_20261122_v1/localizer_best.pt`)",
        "",
        "## 1. Thống kê phân loại tổng thể",
        "",
        "| Lớp | Pipeline Mới (YOLO11n + Reflex) | Pipeline Cũ (ResNet50 + Geometry) |",
        "|---|---:|---:|",
    ]
    for cls in ["normal", "esotropia", "exotropia", "inconclusive"]:
        lines.append(f"| **{cls}** | {new_counts.get(cls, 0)} | {old_counts.get(cls, 0)} |")

    lines += [
        "",
        f"- **Mức độ đồng thuận giữa 2 pipeline**: **{agree_cnt} / {len(records)} ảnh ({100*agree_cnt/len(records):.2f}%)**.",
        "",
        "## 2. Ma trận đối chiếu (Hàng: Mới → Cột: Cũ)",
        "",
        "| Mới \\ Cũ | normal | esotropia | exotropia | inconclusive |",
        "|---|---:|---:|---:|---:|",
    ]
    for c1 in ["normal", "esotropia", "exotropia", "inconclusive"]:
        row_vals = [str(pair_matrix.get((c1, c2), 0)) for c2 in ["normal", "esotropia", "exotropia", "inconclusive"]]
        lines.append(f"| **{c1}** | " + " | ".join(row_vals) + " |")

    lines += [
        "",
        f"## 3. Danh sách {len(diff_rows)} ảnh 2 pipeline dự đoán khác nhau (cần bạn review)",
        "",
        "| Ảnh | Mới (YOLO11n+Reflex) | `vergence_mm` | Cũ (ResNet50) | Prob (N / Eso / Exo) |",
        "|---|---|---:|---|---|",
    ]
    for r in diff_rows:
        probs = f"{r['old_prob_normal']} / {r['old_prob_esotropia']} / {r['old_prob_exotropia']}"
        lines.append(f"| {r['file']} | {r['new_yolo_pred']} | {r['vergence_mm']} | {r['old_resnet50_pred']} | {probs} |")

    lines += [
        "",
        "## 4. Kết quả từng ảnh đầy đủ",
        "- Bảng CSV đầy đủ 176 ảnh: `comparison.csv`",
        "- Gallery trực quan 2 pipeline trên từng ảnh: `index.html` và `overlays/`",
    ]
    (OUT_DIR / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
