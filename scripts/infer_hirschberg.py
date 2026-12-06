"""CLI wrapper for the existing Hirschberg inference algorithm."""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.services.hirschberg_ai_service import predict_hirschberg


def main():
    parser = argparse.ArgumentParser(description="Run existing Hirschberg inference on an eye image.")
    parser.add_argument("image", type=Path)
    parser.add_argument('--orientation', choices=('unknown','unmirrored','mirrored'), default='unknown')
    parser.add_argument('--fixation', choices=('unknown','confirmed','offaxis'), default='unknown')
    args = parser.parse_args()
    if not args.image.is_file():
        parser.error(f"Image does not exist: {args.image}")
    image = cv2.imdecode(np.fromfile(args.image, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        parser.error(f"Cannot decode image: {args.image}")
    print(json.dumps(predict_hirschberg(image, orientation=args.orientation, fixation=args.fixation), ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
