import torch
import pytest
from scripts.hirschberg_paired_pupil_weight_pilot import weighted_loss
from scripts.hirschberg_localizer import localization_loss


def test_unit_weight_matches_original_with_hidden_targets():
    torch.manual_seed(5)
    logits=torch.randn(3,2,4,4);targets=torch.rand_like(logits)
    mask=torch.tensor([[1.,1.],[1.,0.],[0.,0.]])
    assert torch.equal(weighted_loss(logits,targets,mask,torch,1),localization_loss(logits,targets,mask,torch))


def test_only_paired_pupil_is_weighted_hidden_gradient_is_zero():
    logits=torch.zeros(2,2,2,2,requires_grad=True)
    targets=torch.zeros_like(logits);targets[:,:,0,0]=1
    mask=torch.tensor([[1.,1.],[1.,0.]])
    weighted_loss(logits,targets,mask,torch).backward()
    assert torch.allclose(logits.grad[0,0],2*logits.grad[0,1])
    assert torch.equal(logits.grad[1,0],logits.grad[0,1])
    assert torch.count_nonzero(logits.grad[1,1])==0


def test_all_hidden_safe_and_coincident_targets_not_modified():
    logits=torch.zeros(1,2,2,2,requires_grad=True);targets=torch.ones_like(logits);before=targets.clone()
    assert weighted_loss(logits,targets,torch.zeros(1,2),torch).item()==0
    weighted_loss(logits,targets,torch.ones(1,2),torch).backward()
    assert torch.equal(targets,before) and torch.isfinite(logits.grad).all()
    with pytest.raises(ValueError):weighted_loss(logits,targets,torch.ones(1,2),torch,0)
