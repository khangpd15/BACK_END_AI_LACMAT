"""Run the existing research Hirschberg inference on a folder and save visual diagnostics.

This wrapper does not train or alter the model/algorithm. It mirrors the current
service's no-landmark full-face path and saves intermediate eye crops, detector
overlays, scores, hashes, and a summary report for human review.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.workspace_paths import resolve_workspace_path

from app.services.hirschberg_ai_service import (  # noqa: E402
    MODEL_PATH,
    ONNX_PATH,
    _get_model_and_onnx,
    estimate_iris_center_in_crop,
    predict_hirschberg,
)
from app.services.research_measurement_service import (  # noqa: E402
    detect_pupil_in_roi,
    detect_reflexes_in_roi,
)
from scripts.visualize_hirschberg_iris_eyelid_landmarks import process_one as process_facemesh_landmarks  # noqa: E402

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")


def decode_image(path: Path) -> np.ndarray:
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot decode image: {path.name}")
    return image


def resized_panel(image: np.ndarray, width: int, height: int) -> np.ndarray:
    canvas = np.full((height, width, 3), 245, dtype=np.uint8)
    h, w = image.shape[:2]
    scale = min(width / w, height / h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    x, y = (width - nw) // 2, (height - nh) // 2
    canvas[y:y + nh, x:x + nw] = resized
    return canvas


def eye_diagnostic(crop_bgr: np.ndarray, title: str) -> tuple[np.ndarray, dict]:
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    h, w = crop_bgr.shape[:2]
    cx, cy, diameter = estimate_iris_center_in_crop(rgb)
    reflexes, reflex_status, reflex_tier = detect_reflexes_in_roi(rgb, cx, cy, diameter)
    pupil, pupil_diameter, pupil_status = detect_pupil_in_roi(rgb, cx, cy, diameter)
    reflex = min(reflexes, key=lambda c: (c["x"] - cx) ** 2 + (c["y"] - cy) ** 2) if reflexes else None

    overlay = crop_bgr.copy()
    cv2.circle(overlay, (round(cx), round(cy)), max(1, round(diameter / 2)), (255, 190, 0), 1)
    cv2.drawMarker(overlay, (round(cx), round(cy)), (255, 190, 0), cv2.MARKER_CROSS, 10, 1)
    if pupil is not None and pupil_status == "DETECTED":
        px, py = round(pupil["x"]), round(pupil["y"])
        cv2.circle(overlay, (px, py), max(3, round((pupil_diameter or 0) / 2)), (0, 220, 0), 1)
        cv2.drawMarker(overlay, (px, py), (0, 220, 0), cv2.MARKER_CROSS, 10, 2)
    if reflex is not None:
        rx, ry = round(reflex["x"]), round(reflex["y"])
        cv2.circle(overlay, (rx, ry), 4, (0, 0, 255), -1)
        cv2.drawMarker(overlay, (rx, ry), (255, 255, 255), cv2.MARKER_TILTED_CROSS, 12, 1)

    iris_dn = diameter / max(w, h)
    p_ok = pupil is not None and pupil_status == "DETECTED"
    r_ok = reflex is not None
    vec = None
    if p_ok and r_ok and diameter > 0:
        vec = [(float(reflex["x"]) - float(pupil["x"])) / diameter,
               (float(reflex["y"]) - float(pupil["y"])) / diameter]
    details = {
        "crop_size_px": [w, h],
        "estimated_iris": {"center_xy_px": [float(cx), float(cy)], "diameter_px": float(diameter),
                            "method": "current service HoughCircles with center fallback"},
        "pupil": {"status": pupil_status, "center_xy_px": ([float(pupil["x"]), float(pupil["y"])] if p_ok else None),
                  "diameter_px": (float(pupil_diameter) if p_ok and pupil_diameter is not None else None)},
        "reflex": {"status": reflex_status, "tier": reflex_tier,
                   "candidate_count": len(reflexes),
                   "selected_center_xy_px": ([float(reflex["x"]), float(reflex["y"])] if r_ok else None)},
        "hirschberg_feature_vector_reflex_minus_pupil_over_iris_diameter": vec,
        "scale_normalization": {"iris_diameter_px": float(diameter), "normalized_iris_diameter": float(iris_dn)},
        "visual_legend": {"cyan": "estimated iris center/boundary", "green": "detected pupil center/boundary",
                          "red": "selected reflex candidate"},
    }
    cv2.putText(overlay, title, (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(overlay, title, (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (20, 20, 20), 1, cv2.LINE_AA)
    cv2.putText(overlay, f"pupil:{pupil_status} reflex:{reflex_status}", (5, h - 7),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(overlay, f"pupil:{pupil_status} reflex:{reflex_status}", (5, h - 7),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (20, 20, 20), 1, cv2.LINE_AA)
    return overlay, details


def save_bgr(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower() or ".jpg"
    ok, encoded = cv2.imencode(ext, image)
    if not ok:
        raise RuntimeError(f"Cannot encode output image: {path}")
    encoded.tofile(str(path))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, default=resolve_workspace_path(ROOT / "data_test_real"))
    ap.add_argument("--output", type=Path, default=resolve_workspace_path(ROOT / "data_after_test_real"))
    args = ap.parse_args()
    source = args.input.resolve()
    output = args.output.resolve()
    if not source.is_dir():
        ap.error(f"Input folder does not exist: {source}")
    if output.exists() and any(output.iterdir()):
        ap.error(f"Output folder is not empty; refusing to overwrite: {output}")
    images = sorted(p for p in source.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    if not images:
        ap.error(f"No supported images found in {source}")

    output.mkdir(parents=True, exist_ok=True)
    originals = output / "original_images"
    crops_dir = output / "eye_crops_224"
    overlays_dir = output / "detector_overlays"
    panels_dir = output / "process_panels"
    per_image_dir = output / "per_image"
    facemesh_dir = output / "facemesh_landmarks"
    for folder in (originals, crops_dir, overlays_dir, panels_dir, per_image_dir,
                   facemesh_dir / "full_face_overlays", facemesh_dir / "eye_detail_crops"):
        folder.mkdir(parents=True, exist_ok=True)

    bundle, onnx_sess = _get_model_and_onnx()
    rows = []
    mesh = mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1,
        refine_landmarks=True, min_detection_confidence=0.3, min_tracking_confidence=0.5)
    try:
      for i, path in enumerate(images, start=1):
        record = {"image_id": f"real_{i:02d}", "source_name": path.name, "source_sha256": sha256(path)}
        try:
            image = decode_image(path)
            h, w = image.shape[:2]
            prediction = predict_hirschberg(image)
            record.update({"image_size_px": {"width": w, "height": h}, "prediction": prediction})
            record["landmark_diagnostics"] = process_facemesh_landmarks(path, mesh, facemesh_dir)
            record["landmark_diagnostics"]["affects_classifier_prediction"] = False
            record["landmark_diagnostics"]["threshold_context"] = (
                "Diagnostic visualization threshold 0.30; existing measurement service remains at 0.50."
            )
            shutil.copy2(path, originals / path.name)

            # Mirrors predict_hirschberg's current full-face/no-landmark crop path exactly.
            left_half, right_half = image[:, :w // 2], image[:, w // 2:]
            crop_left = cv2.resize(left_half, (224, 224))
            crop_right = cv2.resize(right_half, (224, 224))
            crop_data = []
            for side, crop in (("input_left_half", crop_left), ("input_right_half", crop_right)):
                crop_file = crops_dir / f"{record['image_id']}_{side}.jpg"
                save_bgr(crop_file, crop)
                overlay, details = eye_diagnostic(crop, side)
                overlay_file = overlays_dir / f"{record['image_id']}_{side}_overlay.jpg"
                save_bgr(overlay_file, overlay)
                # The 73 values are the existing runtime contract, not new model features.
                feature_count = None
                if onnx_sess is not None:
                    from app.services.hirschberg_ai_service import extract_features_from_crop
                    feature_count = len(extract_features_from_crop(crop, onnx_sess))
                crop_data.append({"side": side, "crop_file": str(crop_file.relative_to(output)),
                                  "overlay_file": str(overlay_file.relative_to(output)),
                                  "existing_runtime_feature_count": feature_count, **details})

            record["runtime"] = {
                "runtime_model_id": (bundle or {}).get("model_id"),
                "runtime_model_type": (bundle or {}).get("model_type"),
                "runtime_model_version": (bundle or {}).get("version"),
                "configured_model_path": str(MODEL_PATH),
                "configured_model_sha256": sha256(MODEL_PATH) if MODEL_PATH.is_file() else None,
                "onnx_path": str(ONNX_PATH), "onnx_sha256": sha256(ONNX_PATH) if ONNX_PATH.is_file() else None,
                "eye_crop_method": "split full image into left/right halves, resize each to 224x224; no face/iris landmarks supplied",
                "facemesh_landmarks_used_for_prediction": False,
                "torch_branch": "unavailable; inference service fell back to primary v0.5 when recorded",
            }
            record["eye_processing"] = crop_data
            record["limits"] = [
                "Research-only model output; not a diagnosis and not clinically validated screening performance.",
                "Current selected model reports esotropia/exotropia/normal only; it has no pseudostrabismus class.",
                "No clinical reference labels were provided, so this run is inference visualization, not an accuracy evaluation.",
                "The full-face path uses image halves when no MediaPipe landmarks are supplied; the two halves are not asserted to be anatomical OD/OS.",
                "Percentage values are model scores, not calibrated disease probabilities.",
            ]

            overview = resized_panel(image, 720, 520)
            cv2.putText(overview, "Original input (scaled for display only)", (12, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (10, 10, 10), 2, cv2.LINE_AA)
            left_panel = resized_panel(cv2.imread(str(overlays_dir / f"{record['image_id']}_input_left_half_overlay.jpg")), 720, 520)
            right_panel = resized_panel(cv2.imread(str(overlays_dir / f"{record['image_id']}_input_right_half_overlay.jpg")), 720, 520)
            summary = np.full((520, 720, 3), 248, dtype=np.uint8)
            pred = prediction or {}
            lines = [
                f"Input: {path.name}", f"Status: {pred.get('status')}",
                f"Model: {pred.get('modelId', 'unavailable')}",
                f"Score/confidence: {pred.get('confidence')}", f"Margin: {pred.get('margin')}",
                "Class scores (not calibrated clinical probabilities):",
            ]
            lines.extend(f"  {k}: {v}" for k, v in (pred.get("probabilities") or {}).items())
            lines.extend(["", "Detector colors: cyan=iris estimate; green=pupil; red=reflex",
                          "No ground-truth label supplied; no accuracy claim.",
                          "Current model has no pseudostrabismus class."])
            if pred.get("fallbackReason"):
                lines.extend(["", f"Fallback: {pred.get('fallbackFromModelId')} -> {pred.get('modelId')}",
                              f"Reason: {pred.get('fallbackReason')}"])
            y = 32
            for line in lines:
                cv2.putText(summary, line[:100], (18, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (25, 25, 25), 1, cv2.LINE_AA)
                y += 27
            top = np.hstack((overview, summary))
            bottom = np.hstack((left_panel, right_panel))
            panel = np.vstack((top, bottom))
            panel_path = panels_dir / f"{record['image_id']}_process.jpg"
            save_bgr(panel_path, panel)
            record["process_panel"] = str(panel_path.relative_to(output))
            write_json(per_image_dir / f"{record['image_id']}.json", record)
            rows.append(record)
        except Exception as exc:
            record.update({"run_error": f"{type(exc).__name__}: {exc}"})
            rows.append(record)
    finally:
        mesh.close()

    flattened = []
    for r in rows:
        p = r.get("prediction") or {}
        flat = {"image_id": r["image_id"], "source_name": r["source_name"], "source_sha256": r["source_sha256"],
                "status": p.get("status", "ERROR" if r.get("run_error") else "UNKNOWN"),
                "predicted_class": p.get("predictedClass"), "confidence_model_score": p.get("confidence"),
                "margin": p.get("margin"), "model_id": p.get("modelId"),
                "fallback_reason": p.get("fallbackReason"), "run_error": r.get("run_error")}
        for cls, score in (p.get("probabilities") or {}).items():
            flat[f"score_{cls}"] = score
        flattened.append(flat)
    columns = sorted({key for row in flattened for key in row})
    with (output / "screening_scores.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(flattened)
    write_json(output / "results.json", {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_folder": str(source), "image_count": len(images), "results": rows,
        "summary": {"successful_predictions": sum(bool((r.get("prediction") or {}).get("status") in {"PREDICTED", "INCONCLUSIVE"}) for r in rows),
                    "errors": sum("run_error" in r for r in rows)},
        "interpretation": "Model scores only; not clinical probabilities, diagnosis, or validated clinical screening performance.",
        "facemesh_diagnostics": {"threshold": 0.3, "diagnostic_only": True,
            "influences_predictions": False,
            "detected": sum((r.get("landmark_diagnostics") or {}).get("status") == "FACE_MESH_DETECTED" for r in rows),
            "not_detected": sum((r.get("landmark_diagnostics") or {}).get("status") == "NO_FACE_MESH_DETECTION" for r in rows)},
    })
    report = [
        "# Real-image Hirschberg screening run (research only)", "",
        f"- Images processed: {len(images)}", f"- Successful inference records: {sum(bool((r.get('prediction') or {}).get('status') in {'PREDICTED', 'INCONCLUSIVE'}) for r in rows)}",
        f"- Errors: {sum('run_error' in r for r in rows)}", "- Clinical reference labels: not provided; this is not an accuracy evaluation.",
        "- Scores are not calibrated disease probabilities. No diagnostic conclusion is made.",
        "- Current model class set lacks pseudostrabismus.", "- Full-face inference without landmarks uses image halves resized to 224x224.",
        "- Eye landmark overlays visualize the current classical feature detectors, not ground truth.",
        f"- FaceMesh eyelid/iris overlays detected on {sum((r.get('landmark_diagnostics') or {}).get('status') == 'FACE_MESH_DETECTED' for r in rows)}/{len(rows)} images (diagnostic threshold 0.30).",
        "- FaceMesh diagnostics are linked per image but do not change the model's prediction or score.",
        "- See `screening_scores.csv`, `results.json`, `eye_crops_224/`, `detector_overlays/`, `process_panels/`, and `facemesh_landmarks/`.", "",
        "## Per-image outcome", "", "| Image | Status | Class | Model score | Model |", "|---|---|---|---:|---|"
    ]
    for r in rows:
        p = r.get("prediction") or {}
        report.append(f"| {r['source_name']} | {p.get('status', 'ERROR')} | {p.get('predictedClass', '—')} | {p.get('confidence', '—')} | {p.get('modelId', '—')} |")
    (output / "REPORT.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "image_count": len(images),
                      "successful": sum(bool((r.get("prediction") or {}).get("status") in {"PREDICTED", "INCONCLUSIVE"}) for r in rows),
                      "errors": sum("run_error" in r for r in rows)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
