import torch
from research.hirschberg_localization.pupil_translation import shifted,translate_batch


def test_translation_moves_target_mask_and_coordinate_together():
    x=torch.zeros(1,4,12,12);x[0,:,4,5]=1
    target=x[:,:1].clone();mask=target[:,0].bool()
    parts=[x,target,torch.ones(1,1),torch.tensor([0]),torch.tensor([[5.,4.]]),mask]
    out=translate_batch(parts,[(2,-1)],torch)
    assert out[4].tolist()==[[7.,3.]]
    assert out[0][0,0,3,7]==out[1][0,0,3,7]==out[5][0,3,7]==1
    assert out[0][0,0,4,5]==0


def test_translation_does_not_wrap_source_pixels():
    a=torch.zeros(8,8);a[0,0]=1;a[-1,-1]=2
    b=shifted(a,1,1,torch)
    assert b[1,1]==1 and b.sum()==1
    b=shifted(a,-1,-1,torch)
    assert b[-2,-2]==2 and b.sum()==2


def test_pupil_shifted_out_of_frame_has_no_coordinate_target():
    parts=[torch.zeros(1,4,8,8),torch.zeros(1,1,8,8),torch.ones(1,1),torch.tensor([0]),torch.tensor([[0.,0.]]),torch.ones(1,8,8,dtype=torch.bool)]
    out=translate_batch(parts,[(-2,0)],torch)
    assert out[2].item()==0 and out[3].item()==2
