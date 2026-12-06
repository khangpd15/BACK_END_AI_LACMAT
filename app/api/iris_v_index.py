"""Research-only endpoint: YOLO iris detection -> V index + QC."""
import logging
from typing import Any, Dict

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from starlette.concurrency import run_in_threadpool

from app.config import ENABLE_RESEARCH_MEASUREMENT_API
from app.services import iris_yolo_service as svc

logger = logging.getLogger("remicare.api.iris_v_index")
router = APIRouter(prefix="/api/v1/research", tags=["Research Measurement"])
MAX_IMAGE_BYTES = 10 * 1024 * 1024


@router.post("/iris-v-index", summary="YOLO iris detection, V index and QC (research only)")
async def iris_v_index(
    image: UploadFile = File(...),
    hvid_mm: float = Form(svc.DEFAULT_HVID_MM, gt=8.0, lt=15.0),
    conf: float = Form(svc.DEFAULT_CONF, ge=0.05, le=0.95),
) -> Dict[str, Any]:
    if not ENABLE_RESEARCH_MEASUREMENT_API:
        raise HTTPException(403, detail={"code": "INVALID_REQUEST", "message": "Research measurement API is disabled."})
    data = await image.read(MAX_IMAGE_BYTES + 1)
    if len(data) > MAX_IMAGE_BYTES:
        raise HTTPException(413, detail={"code": "IMAGE_TOO_LARGE", "message": "Image exceeds 10 MB."})
    try:
        return await run_in_threadpool(svc.measure_image_bytes, data, hvid_mm, conf)
    except svc.IrisYoloError as exc:
        logger.info("[IrisVIndexRejected] code=%s", exc.code)
        raise HTTPException(exc.status_code, detail={"code": exc.code, "message": exc.message}) from exc
