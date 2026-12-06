import pytest
from PIL import Image
from scripts.evaluate_hirschberg_fullface12_crops import adapter
from research.hirschberg_localization.eye_crops import to_crop,to_source


@pytest.mark.parametrize('policy',['detector_bilateral_half','detector_per_eye'])
@pytest.mark.parametrize('orientation',['unmirrored','mirrored'])
def test_source_roundtrip_and_orientation(policy,orientation):
    image=Image.new('RGB',(101,80));boxes=[[10,20,40,50],[60,25,90,55]]
    for eye in ('od','os'):
        crop,t=adapter(image,eye,orientation,boxes,policy)
        xy=[(t['bbox'][0]+t['bbox'][2]-1)/2,30]
        assert to_source(to_crop(xy,t),t)==xy
        assert t['horizontal_flip']==((eye=='os')==(orientation=='unmirrored'))
        assert crop.width==t['bbox'][2]-t['bbox'][0]


def test_no_missing_detector_fallback():
    with pytest.raises(ValueError,match='no fallback'):adapter(Image.new('RGB',(100,100)),'od','unmirrored',[],'detector_per_eye')
