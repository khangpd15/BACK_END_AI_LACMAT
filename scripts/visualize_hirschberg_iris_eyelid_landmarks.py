"""Create separate MediaPipe FaceMesh eyelid/iris landmark visualizations.

Diagnostic only: does not change the Hirschberg classifier, its inputs, or the
existing screening run. The lower confidence option is explicitly recorded.
"""
from __future__ import annotations
from app.workspace_paths import resolve_workspace_path

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

RIGHT_EYE_EDGES = sorted(mp.solutions.face_mesh.FACEMESH_RIGHT_EYE)
LEFT_EYE_EDGES = sorted(mp.solutions.face_mesh.FACEMESH_LEFT_EYE)
RIGHT_IRIS_EDGES = sorted(mp.solutions.face_mesh.FACEMESH_RIGHT_IRIS)
LEFT_IRIS_EDGES = sorted(mp.solutions.face_mesh.FACEMESH_LEFT_IRIS)


def decode(path: Path) -> np.ndarray:
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot decode {path.name}")
    return image


def save_image(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, data = cv2.imencode(path.suffix or ".jpg", image)
    if not ok:
        raise RuntimeError(f"Cannot encode {path}")
    data.tofile(str(path))


def draw_connections(image: np.ndarray, points: np.ndarray, edges: list[tuple[int, int]], color: tuple[int, int, int]) -> None:
    for a, b in edges:
        cv2.line(image, tuple(points[a]), tuple(points[b]), color, 2, cv2.LINE_AA)
    for idx in sorted({i for edge in edges for i in edge}):
        cv2.circle(image, tuple(points[idx]), 3, (0, 0, 255), -1, cv2.LINE_AA)


def process_one(path: Path, mesh, output_dir: Path) -> dict:
    image = decode(path)
    h, w = image.shape[:2]
    result = mesh.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    record = {"source_image": path.name, "size_px": {"width": w, "height": h},
              "detector": "MediaPipe FaceMesh refine_landmarks=True",
              "min_detection_confidence": 0.3, "min_tracking_confidence": 0.5,
              "diagnostic_only": True,
              "note": "This is a separate visualization pass; not classifier inference or ground truth."}
    if not result.multi_face_landmarks:
        record.update({"status": "NO_FACE_MESH_DETECTION", "face_count": 0})
        return record

    lms = result.multi_face_landmarks[0].landmark
    pts = np.array([[int(round(p.x * (w - 1))), int(round(p.y * (h - 1)))] for p in lms], dtype=np.int32)
    overlay = image.copy()
    eyes = [
        ("mesh_right_eye", RIGHT_EYE_EDGES, RIGHT_IRIS_EDGES, 468),
        ("mesh_left_eye", LEFT_EYE_EDGES, LEFT_IRIS_EDGES, 473),
    ]
    eye_records = []
    for label, eye_edges, iris_edges, center_idx in eyes:
        draw_connections(overlay, pts, eye_edges, (0, 0, 255))  # red eyelid contour
        draw_connections(overlay, pts, iris_edges, (0, 210, 0))  # green iris boundary landmarks
        center = pts[center_idx]
        iris_indices = sorted({idx for edge in iris_edges for idx in edge})
        iris_points = pts[iris_indices]
        (circle_center, radius) = cv2.minEnclosingCircle(iris_points.astype(np.float32))
        # The paper-style circle is an estimate drawn from the four MediaPipe iris boundary points.
        cv2.circle(overlay, tuple(np.rint(circle_center).astype(int)), max(1, round(radius)), (255, 0, 0), 2, cv2.LINE_AA)
        cv2.circle(overlay, tuple(center), 4, (0, 255, 0), -1, cv2.LINE_AA)
        cv2.putText(overlay, label, (max(5, int(center[0]) - 60), max(20, int(center[1]) - round(radius) - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(overlay, label, (max(5, int(center[0]) - 60), max(20, int(center[1]) - round(radius) - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (30, 30, 30), 1, cv2.LINE_AA)

        contour_indices = sorted({idx for edge in eye_edges for idx in edge})
        eye_points = np.concatenate([pts[contour_indices], pts[iris_indices], center.reshape(1, 2)], axis=0)
        x1, y1 = eye_points.min(axis=0)
        x2, y2 = eye_points.max(axis=0)
        pad = max(12, int((x2 - x1 + y2 - y1) * 0.12))
        x1, y1 = max(0, int(x1) - pad), max(0, int(y1) - pad)
        x2, y2 = min(w, int(x2) + pad + 1), min(h, int(y2) + pad + 1)
        eye_crop = image[y1:y2, x1:x2].copy()
        local = pts.copy()
        local[:, 0] -= x1
        local[:, 1] -= y1
        draw_connections(eye_crop, local, eye_edges, (0, 0, 255))
        draw_connections(eye_crop, local, iris_edges, (0, 210, 0))
        local_center = local[center_idx]
        local_iris = local[iris_indices]
        (local_circle_center, local_radius) = cv2.minEnclosingCircle(local_iris.astype(np.float32))
        cv2.circle(eye_crop, tuple(np.rint(local_circle_center).astype(int)), max(1, round(local_radius)), (255, 0, 0), 2, cv2.LINE_AA)
        cv2.circle(eye_crop, tuple(local_center), 4, (0, 255, 0), -1, cv2.LINE_AA)
        crop_path = output_dir / "eye_detail_crops" / f"{path.stem}_{label}.jpg"
        save_image(crop_path, eye_crop)
        eye_records.append({"mesh_eye_label": label, "source_bbox_xyxy": [x1, y1, x2, y2],
                            "eye_contour_landmark_count": len(contour_indices),
                            "iris_boundary_landmark_count": len(iris_indices),
                            "iris_center_xy_px": [int(center[0]), int(center[1])],
                            "iris_circle_center_xy_px": [float(circle_center[0]), float(circle_center[1])],
                            "iris_circle_radius_px": float(radius),
                            "detail_crop": str(crop_path.relative_to(output_dir))})

    full_path = output_dir / "full_face_overlays" / f"{path.stem}_facemesh.jpg"
    save_image(full_path, overlay)
    record.update({"status": "FACE_MESH_DETECTED", "face_count": len(result.multi_face_landmarks),
                   "landmark_count": len(lms), "full_overlay": str(full_path.relative_to(output_dir)),
                   "legend": {"red": "MediaPipe eyelid contour connections/landmarks",
                              "green": "iris boundary landmarks and iris center", "blue": "iris circle fitted to boundary landmarks"},
                   "eyes": eye_records})
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=resolve_workspace_path(ROOT / "data_test_real"))
    parser.add_argument("--output", type=Path, default=resolve_workspace_path(ROOT / "data_after_test_real" / "facemesh_landmarks"))
    args = parser.parse_args()
    source, out = args.input.resolve(), args.output.resolve()
    if not source.is_dir():
        parser.error(f"Input folder not found: {source}")
    if out.exists() and any(out.iterdir()):
        parser.error(f"Output folder is not empty; refusing to overwrite: {out}")
    images = sorted(p for p in source.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    if not images:
        parser.error("No supported images found")
    out.mkdir(parents=True, exist_ok=True)
    (out / "full_face_overlays").mkdir(exist_ok=True)
    (out / "eye_detail_crops").mkdir(exist_ok=True)

    records = []
    with mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1,
            refine_landmarks=True, min_detection_confidence=0.3, min_tracking_confidence=0.5) as mesh:
        for path in images:
            try:
                records.append(process_one(path, mesh, out))
            except Exception as exc:
                records.append({"source_image": path.name, "status": "PROCESS_ERROR",
                                "error": f"{type(exc).__name__}: {exc}"})

    (out / "landmark_diagnostics.json").write_text(json.dumps({
        "images": len(images), "detected": sum(r["status"] == "FACE_MESH_DETECTED" for r in records),
        "not_detected": sum(r["status"] == "NO_FACE_MESH_DETECTION" for r in records),
        "confidence_note": "0.3 is a diagnostic-only lower detection threshold than the existing 0.5 service setting; do not treat these overlays as validated annotations.",
        "records": records,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (out / "landmark_status.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["source_image", "status", "face_count", "landmark_count", "min_detection_confidence"])
        writer.writeheader()
        for r in records:
            writer.writerow({k: r.get(k) for k in writer.fieldnames})
    summary = ["# MediaPipe eyelid/iris landmark visualization", "",
               f"Images processed: {len(images)}",
               f"FaceMesh detected: {sum(r['status'] == 'FACE_MESH_DETECTED' for r in records)}",
               f"No mesh: {sum(r['status'] == 'NO_FACE_MESH_DETECTION' for r in records)}",
               "Detection threshold: 0.30 for this diagnostic visualization; existing Hirschberg service remains at 0.50.",
               "Not ground truth. No training, model prediction, or algorithm integration was performed.",
               "Legend: red=eyelid contour, green=iris boundary points and iris center, blue=iris circle from boundary landmarks.",
               "Eye-side labels follow MediaPipe mesh naming; confirm image mirroring before interpreting anatomical laterality.", "",
               "| Source image | Status |", "|---|---|"]
    summary.extend(f"| {r['source_image']} | {r['status']} |" for r in records)
    (out / "README.md").write_text("\n".join(summary) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(out), "images": len(images),
                      "detected": sum(r["status"] == "FACE_MESH_DETECTED" for r in records),
                      "not_detected": sum(r["status"] == "NO_FACE_MESH_DETECTION" for r in records)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
