import copy
import numpy as np
import torch
from research.hirschberg_localization.screening_eyelid_branch import opening_features,normalize_opening,ScreeningEyelidBranch

def eyes():
    return {s:{'pupil':[5,2],'eyelid_contour':[[0,0],[10,0],[10,4],[0,4]],'eyelid_prediction_metadata':{'touches_crop_edge':False}} for s in ('image_left','image_right')}

def test_features_are_translation_and_uniform_scale_invariant():
    e=eyes();a,_=opening_features(e)
    for v in e.values():
        v['pupil']=[x*3+12 for x in v['pupil']]
        v['eyelid_contour']=[[x*3+12 for x in p] for p in v['eyelid_contour']]
    b,_=opening_features(e);assert np.allclose(a,b,atol=1e-6)

def test_outside_pupil_and_truncated_mask_are_invalid():
    e=eyes();e['image_left']['pupil']=[20,20];e['image_right']['eyelid_prediction_metadata']['touches_crop_edge']=True
    f,_=opening_features(e);assert np.all(f[-2:]==0)
    z=normalize_opening(f,np.ones(8),np.ones(8));assert np.all(z==0)

class Base(torch.nn.Module):
    def forward(self,x,g):return torch.ones((len(x),3))

def test_initial_branch_preserves_logits_and_missing_masks_disable_residual():
    m=ScreeningEyelidBranch(Base());x=torch.zeros(2,3,1,1);g=torch.zeros(2,11);f=torch.ones(2,10)
    assert torch.equal(m(x,g,f),m.base(x,g))
    with torch.no_grad():m.opening[-1].bias.fill_(5)
    f[:,-1]=0;assert torch.equal(m(x,g,f),m.base(x,g))
