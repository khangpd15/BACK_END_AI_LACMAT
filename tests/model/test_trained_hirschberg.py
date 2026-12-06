import io
import json

import numpy as np
from PIL import Image
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.hirschberg import router
from app.services import trained_hirschberg_service as service


def test_real_checkpoints_load_and_reject_blank_image_without_persistence():
    before = set(service.ROOT.rglob('*'))
    image = io.BytesIO()
    Image.new('RGB', (320, 160), (128, 128, 128)).save(image, format='PNG')
    app = FastAPI()
    app.include_router(router)
    client = TestClient(app)
    response = client.post('/api/v1/hirschberg/predict', files={'image': ('blank.png', image.getvalue(), 'image/png')})
    assert response.status_code == 200
    result = response.json()
    assert result['status'] == 'INCONCLUSIVE'
    assert result['predictedClass'] == 'INCONCLUSIVE'
    assert result['qcTier'] == 'REJECT'
    assert result['detectionOk'] is False
    assert result['measurementReliable'] is False
    assert result['vIndexMm'] is None
    assert result['probabilities'] is None
    assert result['uncalibratedModelScores'] is None
    assert result['modelId'] == 'iris_yolo11s_round3_20261204'
    assert result['featureContract'] == 'hvid_bw_v_index_v1'
    assert result['clinicalDiagnosis'] is None
    assert client.get('/api/v1/hirschberg/health').json()['loaded'] is True
    # Python imports may create cache files; uploads and output assets must not be saved.
    added = set(service.ROOT.rglob('*')) - before
    assert all('__pycache__' in p.parts for p in added)


def test_tampered_artifact_fails_closed(monkeypatch, tmp_path):
    (tmp_path / 'bad.onnx').write_bytes(b'bad')
    (tmp_path / 'manifest.json').write_text(json.dumps({'modelId': service.MODEL_ID, 'files': [{'path': 'bad.onnx', 'sha256': 'wrong'}]}))
    monkeypatch.setattr(service, 'ROOT', tmp_path)
    monkeypatch.setattr(service, '_engine', None)
    monkeypatch.setattr(service, '_load_error', None)
    with pytest.raises(RuntimeError):
        service.load_trained_hirschberg()
    assert service.trained_hirschberg_status()['loaded'] is False
    assert 'hash mismatch' in service.trained_hirschberg_status()['error']


@pytest.mark.parametrize('raw,code', [(b'', 400), (b'not an image', 400), (b'x' * (10 * 1024 * 1024 + 1), 413)], ids=['empty', 'invalid', 'oversize'])
def test_upload_validation(raw, code):
    app = FastAPI()
    app.include_router(router)
    response = TestClient(app).post('/api/v1/hirschberg/predict', files={'image': ('bad.jpg', raw, 'image/jpeg')})
    assert response.status_code == code


def test_predict_maps_yolo_v_index_to_classification(monkeypatch):
    monkeypatch.setattr(service, 'load_trained_hirschberg', lambda: type('E', (), {'model_info': {'version': service.MODEL_ID}})())
    monkeypatch.setattr(
        service.yolo,
        'measure_image_bytes',
        lambda raw: {
            'prediction': 'esotropia',
            'qc_tier': 'PASS',
            'detection_ok': True,
            'measurement_reliable': True,
            'qc_reasons': [],
            'v_mm': 1.25,
            'od': {'dx_mm': -0.5},
            'os': {'dx_mm': 0.75},
            'qc': {'detection_tier': 'PASS'},
        },
    )
    res = service.predict_trained_hirschberg(b'img')
    assert res['status'] == 'ESOTROPIA'
    assert res['predictedClass'] == 'ESOTROPIA'
    assert res['vIndexMm'] == 1.25
    assert res['qcTier'] == 'PASS'
    assert res['measurementReliable'] is True
    assert res['failureCategory'] == 'none'
