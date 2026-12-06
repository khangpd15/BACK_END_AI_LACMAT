"""Local web server for manual iris bounding-box annotation.

Saves labels directly to:
  - <data_dir>/labels/<image_stem>.txt  (YOLO format: class_id cx cy w h)
  - <data_dir>/annotations.json         (full pixel + normalized metadata)
  - <data_dir>/classes.txt              (class list)

Usage:
  python scripts/iris_hand_annotator.py
  python scripts/iris_hand_annotator.py --data-dir "D:\\path\\to\\images" --port 8765
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import os
import threading
import webbrowser
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List
from urllib.parse import unquote, urlparse

from PIL import Image

DEFAULT_DATA_DIR = Path(
    r"D:\IMAGE_REAL_STRABISMUS\finetune_detact_iris\train_detact_iris_img\detact_byHAND_iris"
)
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
HTML_PATH = Path(__file__).resolve().with_name("iris_hand_annotator.html")


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def atomic_write_json(path: Path, payload: Any) -> None:
    atomic_write_text(path, json.dumps(payload, indent=2, ensure_ascii=False))


class AnnotationStore:
    """Thread-safe manager for images, YOLO labels, and annotations.json."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir.resolve()
        self.labels_dir = self.data_dir / "labels"
        self.classes_path = self.data_dir / "classes.txt"
        self.annotations_path = self.data_dir / "annotations.json"
        self._lock = threading.Lock()

        self.labels_dir.mkdir(parents=True, exist_ok=True)
        self.classes = self._load_or_init_classes()
        self.images = self._scan_images()
        self.image_map = {img["name"]: img for img in self.images}
        self.annotations = self._load_annotations()

    def _load_or_init_classes(self) -> List[str]:
        if self.classes_path.exists():
            lines = [
                line.strip()
                for line in self.classes_path.read_text(encoding="utf-8-sig").splitlines()
                if line.strip()
            ]
            if lines:
                return lines
        classes = ["iris"]
        atomic_write_text(self.classes_path, "\n".join(classes) + "\n")
        return classes

    def _scan_images(self) -> List[Dict[str, Any]]:
        items: List[Dict[str, Any]] = []
        if not self.data_dir.exists():
            raise FileNotFoundError(f"Data directory not found: {self.data_dir}")
        for path in sorted(self.data_dir.iterdir()):
            if path.is_file() and path.suffix.lower() in IMAGE_EXTS:
                with Image.open(path) as im:
                    w, h = im.size
                items.append({"name": path.name, "stem": path.stem, "width": w, "height": h})
        return items

    def _import_yolo_txt(self, stem: str, width: int, height: int) -> List[Dict[str, Any]]:
        txt_path = self.labels_dir / f"{stem}.txt"
        if not txt_path.exists():
            return []
        boxes: List[Dict[str, Any]] = []
        for raw in txt_path.read_text(encoding="utf-8").splitlines():
            parts = raw.strip().split()
            if len(parts) < 5:
                continue
            try:
                cls_id = int(parts[0])
                cx, cy, bw, bh = (float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))
            except ValueError:
                continue
            x1 = max(0.0, (cx - bw / 2.0) * width)
            y1 = max(0.0, (cy - bh / 2.0) * height)
            x2 = min(float(width), (cx + bw / 2.0) * width)
            y2 = min(float(height), (cy + bh / 2.0) * height)
            cls_name = self.classes[cls_id] if 0 <= cls_id < len(self.classes) else f"class_{cls_id}"
            boxes.append(
                {
                    "class_id": cls_id,
                    "class_name": cls_name,
                    "x1": round(x1, 2),
                    "y1": round(y1, 2),
                    "x2": round(x2, 2),
                    "y2": round(y2, 2),
                }
            )
        return boxes

    def _load_annotations(self) -> Dict[str, Dict[str, Any]]:
        data: Dict[str, Dict[str, Any]] = {}
        if self.annotations_path.exists():
            try:
                loaded = json.loads(self.annotations_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict) and isinstance(loaded.get("images"), dict):
                    data = loaded["images"]
            except (json.JSONDecodeError, OSError):
                data = {}

        for img in self.images:
            name = img["name"]
            if name not in data:
                yolo_boxes = self._import_yolo_txt(img["stem"], img["width"], img["height"])
                data[name] = {
                    "width": img["width"],
                    "height": img["height"],
                    "status": "labeled" if yolo_boxes else "unlabeled",
                    "boxes": yolo_boxes,
                    "updated_at": None,
                }
        return data

    def _persist_master_json(self) -> None:
        labeled_count = sum(1 for v in self.annotations.values() if v.get("status") == "labeled")
        skipped_count = sum(1 for v in self.annotations.values() if v.get("status") == "skipped")
        payload = {
            "data_dir": str(self.data_dir),
            "classes": self.classes,
            "summary": {
                "total": len(self.images),
                "labeled": labeled_count,
                "skipped": skipped_count,
                "unlabeled": len(self.images) - labeled_count - skipped_count,
            },
            "images": self.annotations,
        }
        atomic_write_json(self.annotations_path, payload)

    def get_init_payload(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "data_dir": str(self.data_dir),
                "labels_dir": str(self.labels_dir),
                "classes": self.classes,
                "images": self.images,
                "annotations": self.annotations,
            }

    def save_image_annotation(
        self, image_name: str, raw_boxes: List[Dict[str, Any]], status: str
    ) -> Dict[str, Any]:
        with self._lock:
            if image_name not in self.image_map:
                raise KeyError(f"Unknown image: {image_name}")
            info = self.image_map[image_name]
            w, h = float(info["width"]), float(info["height"])

            clean_boxes: List[Dict[str, Any]] = []
            yolo_lines: List[str] = []
            for box in raw_boxes:
                cls_id = int(box.get("class_id", 0))
                if cls_id < 0 or cls_id >= len(self.classes):
                    cls_id = 0
                x1 = max(0.0, min(w, float(box["x1"])))
                y1 = max(0.0, min(h, float(box["y1"])))
                x2 = max(0.0, min(w, float(box["x2"])))
                y2 = max(0.0, min(h, float(box["y2"])))
                if x1 > x2:
                    x1, x2 = x2, x1
                if y1 > y2:
                    y1, y2 = y2, y1
                if (x2 - x1) < 2.0 or (y2 - y1) < 2.0:
                    continue

                cx = ((x1 + x2) / 2.0) / w
                cy = ((y1 + y2) / 2.0) / h
                bw = (x2 - x1) / w
                bh = (y2 - y1) / h

                clean_boxes.append(
                    {
                        "class_id": cls_id,
                        "class_name": self.classes[cls_id],
                        "x1": round(x1, 2),
                        "y1": round(y1, 2),
                        "x2": round(x2, 2),
                        "y2": round(y2, 2),
                        "yolo": [round(cx, 6), round(cy, 6), round(bw, 6), round(bh, 6)],
                    }
                )
                yolo_lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

            if status not in ("labeled", "skipped", "unlabeled"):
                status = "labeled" if clean_boxes else "unlabeled"
            if clean_boxes and status == "unlabeled":
                status = "labeled"

            txt_path = self.labels_dir / f"{info['stem']}.txt"
            if status == "unlabeled" and not yolo_lines:
                if txt_path.exists():
                    txt_path.unlink()
            else:
                content = ("\n".join(yolo_lines) + "\n") if yolo_lines else ""
                atomic_write_text(txt_path, content)

            now = datetime.now(timezone.utc).isoformat()
            self.annotations[image_name] = {
                "width": info["width"],
                "height": info["height"],
                "status": status,
                "boxes": clean_boxes,
                "updated_at": now,
            }
            self._persist_master_json()

            labeled_count = sum(1 for v in self.annotations.values() if v.get("status") == "labeled")
            return {
                "ok": True,
                "image": image_name,
                "status": status,
                "boxes": clean_boxes,
                "labeled_count": labeled_count,
                "total_count": len(self.images),
                "updated_at": now,
            }

    def update_classes(self, classes: List[str]) -> List[str]:
        with self._lock:
            cleaned = [c.strip() for c in classes if isinstance(c, str) and c.strip()]
            if not cleaned:
                raise ValueError("Class list cannot be empty")
            self.classes = cleaned
            atomic_write_text(self.classes_path, "\n".join(self.classes) + "\n")
            self._persist_master_json()
            return self.classes


def create_server(data_dir: Path, port: int = 8765) -> ThreadingHTTPServer:
    store = AnnotationStore(data_dir)
    html_bytes = HTML_PATH.read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def _reply(self, code: int, body: Any, content_type: str = "application/json; charset=utf-8") -> None:
            raw = json.dumps(body, ensure_ascii=False).encode("utf-8") if isinstance(body, (dict, list)) else body
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            route = parsed.path
            if route == "/":
                self._reply(200, html_bytes, "text/html; charset=utf-8")
                return
            if route == "/api/init":
                self._reply(200, store.get_init_payload())
                return
            if route.startswith("/images/"):
                name = unquote(route[len("/images/"):])
                if name in store.image_map:
                    img_path = (store.data_dir / name).resolve()
                    if img_path.parent == store.data_dir and img_path.is_file():
                        ctype = mimetypes.guess_type(str(img_path))[0] or "image/jpeg"
                        self._reply(200, img_path.read_bytes(), ctype)
                        return
                self._reply(404, {"error": "Image not found"})
                return
            self._reply(404, {"error": "Not found"})

        def do_POST(self) -> None:
            route = urlparse(self.path).path
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if size <= 0 or size > 5_000_000:
                    raise ValueError("Invalid payload size")
                payload = json.loads(self.rfile.read(size).decode("utf-8"))
                if route == "/api/save":
                    res = store.save_image_annotation(
                        payload["image"],
                        payload.get("boxes", []),
                        payload.get("status", "labeled"),
                    )
                    self._reply(200, res)
                    return
                if route == "/api/classes":
                    updated = store.update_classes(payload.get("classes", []))
                    self._reply(200, {"ok": True, "classes": updated})
                    return
                self._reply(404, {"error": "Not found"})
            except (KeyError, ValueError, TypeError, json.JSONDecodeError) as exc:
                self._reply(400, {"error": str(exc)})
            except OSError as exc:
                self._reply(500, {"error": str(exc)})

        def log_message(self, format: str, *args: Any) -> None:
            pass

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    server = create_server(args.data_dir, args.port)
    actual_port = server.server_address[1]
    url = f"http://127.0.0.1:{actual_port}"
    print(f"Iris Hand Annotator running at {url}")
    print(f"Dataset folder: {args.data_dir.resolve()}")
    print(f"Labels saved to: {(args.data_dir / 'labels').resolve()}")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

