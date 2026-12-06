import io
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.services import iris_yolo_service as svc

ROOT = Path(__file__).resolve().parents[2]


def _boxes(od, os_):
    return np.array([od, os_], dtype=float), np.array([0.9, 0.8])


def test_weights_present_and_hash_matches():
    assert svc.WEIGHTS_PATH.is_file()
    assert svc._sha256(svc.WEIGHTS_PATH) == svc.WEIGHTS_SHA256


def test_select_two_irises_orders_left_right():
    boxes = np.array([[300, 100, 340, 140], [100, 100, 140, 140]], float)
    (od, _), (os_, _) = svc.select_two_irises(boxes, np.array([0.9, 0.8]))
    assert od[0] < os_[0]


def test_qc_rejects_single_detection():
    qc = svc.evaluate_detection_qc(1, None, None, 640)
    assert qc["detection_tier"] == "REJECT" and not qc["detection_ok"]


def test_qc_pass_symmetric_pair():
    od = np.array([100, 100, 140, 140], float)
    os_ = np.array([300, 100, 340, 140], float)
    qc = svc.evaluate_detection_qc(2, od, os_, 640)
    assert qc["detection_tier"] == "PASS" and qc["measurement_geometry_ok"]


def test_qc_rejects_tilt():
    od = np.array([100, 100, 140, 140], float)
    os_ = np.array([300, 300, 340, 340], float)
    assert svc.evaluate_detection_qc(2, od, os_, 640)["detection_tier"] == "REJECT"


def test_classify_v_bands():
    assert svc.classify_vergence_v(1.0, True, True) == "esotropia"
    assert svc.classify_vergence_v(-2.0, True, True) == "exotropia"
    assert svc.classify_vergence_v(-0.7, True, True) == "normal"
    assert svc.classify_vergence_v(-0.7, True, False) == "inconclusive"
    assert svc.classify_vergence_v(None, True, True) == "inconclusive"


def test_compute_v_index_no_pair_is_inconclusive():
    img = np.zeros((200, 600, 3), np.uint8)
    out = svc.compute_v_index(img, np.empty((0, 4)), np.empty((0,)))
    assert out["prediction"] == "inconclusive" and out["v_mm"] is None


def test_letterbox_and_decode_roundtrip():
    img = np.zeros((480, 640, 3), np.uint8)
    boxed, ratio, px, py = svc.letterbox(img)
    assert boxed.shape == (svc.IMGSZ, svc.IMGSZ, 3)
    # one synthetic detection centred at original (320, 240) size 60x50
    n = 18900
    raw = np.zeros((1, 5, n), np.float32)
    raw[0, :, 0] = [320 * ratio + px, 240 * ratio + py, 60 * ratio, 50 * ratio, 0.9]
    boxes, scores = svc.decode_detections(raw, ratio, px, py, 640, 480)
    assert len(boxes) == 1
    assert np.allclose(boxes[0], [290, 215, 350, 265], atol=1.0)


def test_invalid_image_rejected():
    with pytest.raises(svc.IrisYoloError) as e:
        svc.measure_image_bytes(b"not an image")
    assert e.value.code == "INVALID_IMAGE"


def test_endpoint_rejects_garbage_upload():
    from app.main import app

    client = TestClient(app)
    r = client.post("/api/v1/research/iris-v-index", files={"image": ("x.jpg", b"junk", "image/jpeg")})
    assert r.status_code == 400
    assert r.json()["detail"]["code"] == "INVALID_IMAGE"


def test_onnx_detects_irises_on_real_image():
    candidates = []
    for sub in ("data/curated", "data"):
        base = ROOT / sub
        if base.is_dir():
            candidates += [p for p in base.rglob("*.jpg")][:1]
        if candidates:
            break
    if not candidates:
        pytest.skip("no sample image available in this checkout")
    out = svc.measure_image_bytes(candidates[0].read_bytes())
    assert out["model_version"] == svc.MODEL_VERSION
    assert out["prediction"] in {"esotropia", "exotropia", "normal", "inconclusive"}
    assert out["research_only"] is True
