import pytest
from PIL import Image

torch = pytest.importorskip('torch')
from scripts.hirschberg_vector_loss import spatial_expectation, masked_vector_loss, vector_target


def peaks(pupil, reflex):
    logits=torch.full((1,2,9,11),-50.,dtype=torch.float64)
    for channel,(x,y) in enumerate((pupil,reflex)):logits[0,channel,y,x]=50.
    return logits


def test_signed_vector_and_common_translation():
    mask=torch.ones(1,2);target=torch.tensor([[2.,-1.]])
    matched=peaks((3,4),(5,3))
    translated=peaks((4,5),(6,4))
    assert masked_vector_loss(matched,target,mask,torch).item()==pytest.approx(0,abs=1e-12)
    assert masked_vector_loss(translated,target,mask,torch).item()==pytest.approx(0,abs=1e-12)
    assert masked_vector_loss(peaks((5,3),(3,4)),target,mask,torch).item()>0


def test_zero_vectors_remain_supervised():
    zero=torch.zeros(1,2);mask=torch.ones(1,2)
    assert masked_vector_loss(peaks((3,4),(3,4)),zero,mask,torch).item()==pytest.approx(0,abs=1e-12)
    assert masked_vector_loss(peaks((3,4),(6,4)),zero,mask,torch).item()>0


def test_hidden_eye_has_no_loss_or_gradient_even_with_nan_placeholders():
    logits=torch.zeros(2,2,5,7,dtype=torch.float64)
    logits[1]=float('nan');logits.requires_grad_()
    targets=torch.tensor([[1.,-1.],[float('nan'),float('nan')]],dtype=torch.float64)
    loss=masked_vector_loss(logits,targets,torch.tensor([[1.,1.],[1.,0.]]),torch)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(logits.grad).all()
    assert torch.count_nonzero(logits.grad[0])>0
    assert torch.count_nonzero(logits.grad[1])==0


def test_all_hidden_returns_differentiable_exact_zero():
    logits=torch.full((1,2,3,4),float('nan'),requires_grad=True)
    loss=masked_vector_loss(logits,torch.full((1,2),float('nan')),torch.zeros(1,2),torch)
    assert loss.item()==0
    loss.backward()
    assert torch.count_nonzero(logits.grad)==0


def test_vector_gradient_matches_finite_differences():
    torch.manual_seed(10)
    logits=torch.randn(1,2,3,4,dtype=torch.float64,requires_grad=True)
    targets=torch.tensor([[.5,-.3]],dtype=torch.float64);mask=torch.ones(1,2)
    assert torch.autograd.gradcheck(lambda x:masked_vector_loss(x,targets,mask,torch),(logits,))


def test_uniform_heatmap_uses_pixel_centers():
    centers=spatial_expectation(torch.zeros(2,2,7,11),torch)
    assert torch.allclose(centers,torch.tensor([5.,3.]).expand(2,2,2))


def test_exact_targets_retain_flip_sign_and_rounded_letterbox_scales():
    row={'orientation':'unmirrored','points':{
        'od_pupil':{'visibility':'visible','xy':[210.,120.]},
        'od_reflex':{'visibility':'visible','xy':[215.,117.]},
        'os_pupil':{'visibility':'visible','xy':[655.,120.]},
        'os_reflex':{'visibility':'visible','xy':[661.,118.]}}}
    image=Image.new('RGB',(855,235))
    assert vector_target(row,'od',image,192,torch).tolist()==pytest.approx([5*192/427,-3*106/235])
    assert vector_target(row,'os',image,192,torch).tolist()==pytest.approx([-6*192/428,-2*105/235])
    row['points']['os_reflex']={'visibility':'occluded','xy':None}
    assert vector_target(row,'os',image,192,torch).tolist()==[0,0]


def test_invalid_scale_and_temperature_rejected():
    logits=torch.zeros(1,2,3,4);target=torch.zeros(1,2);mask=torch.ones(1,2)
    for scale in (0,-1,float('nan'),float('inf')):
        with pytest.raises(ValueError):masked_vector_loss(logits,target,mask,torch,scale=scale)
    with pytest.raises(ValueError):spatial_expectation(logits,torch,temperature=0)
