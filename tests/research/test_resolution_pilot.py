import pytest
torch=pytest.importorskip('torch')
from PIL import Image
from scripts.hirschberg_resolution_finetune_pilot import prepared
from scripts.hirschberg_eye_localizer import eye_tensors


def test_192_targets_exactly_match_original_with_occlusion_and_flip():
    row={'orientation':'unmirrored','points':{'os_pupil':{'xy':[85,37],'visibility':'visible'},'os_reflex':{'xy':None,'visibility':'occluded'}}}
    image=Image.new('RGB',(121,81))
    assert all(torch.equal(a,b) for a,b in zip(prepared(row,'os',image,192,torch),eye_tensors(row,'os',image,192,torch)))


def test_256_targets_keep_mask_and_scaled_center():
    row={'orientation':'unmirrored','points':{'od_pupil':{'xy':[30,40],'visibility':'visible'},'od_reflex':{'xy':[30,40],'visibility':'visible'}}}
    _,heat,mask,flags=prepared(row,'od',Image.new('RGB',(120,80)),256,torch)
    assert heat.shape==(2,256,256) and mask.tolist()==[1,1] and flags.tolist()==[0,0]
    assert torch.equal(heat[0],heat[1])  # True zero vectors must not be separated artificially.
