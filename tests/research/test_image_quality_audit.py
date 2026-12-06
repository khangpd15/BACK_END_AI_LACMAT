import cv2
import numpy as np
from scripts.audit_image_quality import phash, quality


def test_phash_matches_resize_and_jpeg_recompression():
    image=np.full((180,360),110,np.uint8)
    cv2.ellipse(image,(110,90),(55,35),0,0,360,30,-1)
    cv2.circle(image,(110,90),15,4,-1)
    cv2.circle(image,(116,84),3,255,-1)
    cv2.ellipse(image,(265,90),(45,30),0,0,360,50,-1)
    small=cv2.resize(image,(240,120),interpolation=cv2.INTER_AREA)
    ok,jpeg=cv2.imencode('.jpg',small,[cv2.IMWRITE_JPEG_QUALITY,70])
    assert ok
    recompressed=cv2.imdecode(jpeg,cv2.IMREAD_GRAYSCALE)
    assert (phash(image)^phash(recompressed)).bit_count()<=6


def test_exposure_and_flat_image_metrics_are_finite():
    black=quality(np.zeros((100,100),np.uint8));white=quality(np.full((100,100),255,np.uint8))
    assert black['dark_fraction']==1 and white['bright_fraction']==1
    assert black['laplacian_variance']==0
    assert all(v is None or np.isfinite(v) for v in black.values())


def test_quality_does_not_upsample_or_modify_small_source():
    image=np.arange(400,dtype=np.uint8).reshape(20,20);before=image.copy()
    result=quality(image)
    assert result['metric_scale']==1
    assert np.array_equal(image,before)
