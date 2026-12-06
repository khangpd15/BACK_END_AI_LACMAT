"""YOLO11s (round3, ONNX) Hirschberg V-index & 2-flag QC screening runtime."""
import hashlib
import json
import logging
from pathlib import Path
from threading import RLock
import time
from types import SimpleNamespace

from app.services import iris_yolo_service as yolo

ROOT = Path(__file__).resolve().parents[1] / "hirschberg_runtime"
MODEL_ID = yolo.MODEL_VERSION
FEATURE_CONTRACT = "hvid_bw_v_index_v1"
_lock = RLock()
_engine = None
_load_error = None
logger = logging.getLogger(__name__)


def screening_message(screening):
    from app.hirschberg_runtime.research.hirschberg_localization.screening_feedback import screening_feedback
    return screening_feedback(screening)["message"]


def _build_feedback(out: dict) -> dict:
    pred = out["prediction"]
    qc_tier = out["qc_tier"]
    v_mm = out["v_mm"]
    reasons = out["qc_reasons"]
    if pred == "inconclusive":
        msg = "Chưa thể phân loại do ảnh không đạt QC phát hiện mống mắt hoặc phản quang."
        if reasons:
            msg += f" ({'; '.join(reasons)})"
        return {
            "category": "localization_and_capture",
            "next_action": "retake_or_review_capture",
            "message": msg,
            "capture_issues": reasons,
        }
    v_txt = f"{v_mm:+.2f} mm" if v_mm is not None else "N/A"
    label_vi = {"esotropia": "Lác trong (Esotropia)", "exotropia": "Lác ngoài (Exotropia)", "normal": "Bình thường (Normal)"}.get(pred, pred)
    note = " Cần xem lại do cờ QC REVIEW." if qc_tier == "REVIEW" else ""
    return {
        "category": "none" if qc_tier == "PASS" else "quality_review",
        "next_action": "none" if qc_tier == "PASS" else "review_measurement",
        "message": f"{label_vi} | V = {v_txt} | QC = {qc_tier}.{note}",
        "capture_issues": reasons,
    }


def load_trained_hirschberg():
    global _engine, _load_error
    with _lock:
        if _engine is not None:
            return _engine
        try:
            manifest = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
            if manifest.get("modelId") != MODEL_ID:
                raise RuntimeError("Hirschberg service/manifest model version mismatch")
            for item in manifest["files"]:
                path = ROOT / item["path"]
                if not path.resolve().is_relative_to(ROOT.resolve()):
                    raise RuntimeError("Hirschberg artifact path escapes runtime")
                with path.open("rb") as stream:
                    actual_hash = hashlib.file_digest(stream, "sha256").hexdigest()
                if actual_hash != item["sha256"]:
                    raise RuntimeError(f'Hirschberg artifact hash mismatch: {item["path"]}')
            session = yolo.get_session()
            _engine = SimpleNamespace(
                session=session,
                model_info={
                    "version": MODEL_ID,
                    "feature_contract": FEATURE_CONTRACT,
                    "imgsz": yolo.IMGSZ,
                    "hvid_mm": yolo.DEFAULT_HVID_MM,
                    "kappa_center_mm": yolo.DEFAULT_KAPPA_CENTER,
                    "half_band_mm": yolo.DEFAULT_HALF_BAND,
                    "independent_evaluation": False,
                },
            )
            _load_error = None
        except Exception as exc:
            _load_error = str(exc)
            logger.exception("Trained Hirschberg runtime unavailable")
            raise RuntimeError("Trained Hirschberg runtime unavailable") from exc
        return _engine


def preload_trained_hirschberg():
    try:
        load_trained_hirschberg()
    except RuntimeError:
        pass


def trained_hirschberg_status():
    return {
        "loaded": _engine is not None,
        "configuredModelId": MODEL_ID,
        "researchOnly": True,
        "error": _load_error,
        "model": _engine.model_info if _engine is not None else None,
    }


def predict_trained_hirschberg(raw, filename="image.png", orientation="auto", kind="auto", fixation="unknown"):
    started = time.perf_counter()
    with _lock:
        engine = load_trained_hirschberg()
    try:
        out = yolo.measure_image_bytes(raw)
    except yolo.IrisYoloError as exc:
        if exc.status_code == 400:
            raise ValueError(exc.message) from exc
        raise RuntimeError(exc.message) from exc

    pred = out["prediction"]
    predicted_class = pred.upper()
    feedback = _build_feedback(out)
    screening = {
        "status": predicted_class,
        "class_proposal": pred,
        "v_mm": out["v_mm"],
        "qc_tier": out["qc_tier"],
        "detection_ok": out["detection_ok"],
        "measurement_reliable": out["measurement_reliable"],
        "reasons": out["qc_reasons"],
    }
    return {
        "status": predicted_class,
        "predictedClass": predicted_class,
        "reason": "; ".join(out["qc_reasons"]) if out["qc_reasons"] else None,
        "message": feedback["message"],
        "failureCategory": feedback["category"],
        "nextAction": feedback["next_action"],
        "feedback": feedback,
        "modelId": MODEL_ID,
        "modelVersion": MODEL_ID,
        "featureContract": FEATURE_CONTRACT,
        "researchOnly": True,
        "clinicalDiagnosis": None,
        "probabilities": None,
        "uncalibratedModelScores": None,
        "confidence": None,
        "vIndexMm": out["v_mm"],
        "qcTier": out["qc_tier"],
        "detectionOk": out["detection_ok"],
        "measurementReliable": out["measurement_reliable"],
        "qcReasons": out["qc_reasons"],
        "screening": screening,
        "model": engine.model_info,
        "measurements": {"od": out["od"], "os": out["os"]},
        "quality": out["qc"],
        "orientation": orientation,
        "inputKind": kind,
        "roiSource": "iris_yolo11s_round3",
        "inputContract": FEATURE_CONTRACT,
        "fixationSource": fixation,
        "latencyMs": round((time.perf_counter() - started) * 1000, 3),
        "nonClinicalDeclaration": "Sàng lọc nghiên cứu - Không thay thế chẩn đoán bác sĩ chuyên khoa.",
    }
