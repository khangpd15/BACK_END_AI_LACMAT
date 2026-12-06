"""Tensor-level checks for the new CNN; source images are never modified."""
import pytest
from PIL import Image

torch = pytest.importorskip('torch')
from research.hirschberg_localization import data
from scripts.hirschberg_localizer import network, tensors, localization_loss


def test_cnn_forward_backward_shapes_and_finite_loss():
    model = network(torch)
    heat, flags = model(torch.zeros(2, 3, 33, 45))
    assert heat.shape == (2, 4, 33, 45)
    assert flags.shape == (2, 4, 3)
    loss = heat.square().mean()+flags.square().mean()
    loss.backward()
    assert torch.isfinite(loss)
    assert model.heat.weight.grad is not None


def test_visible_and_hidden_heatmap_targets(tmp_path, monkeypatch):
    monkeypatch.setattr(data, 'ROOT', tmp_path)
    Image.new('RGB', (80, 40)).save(tmp_path/'sample.png')
    points = {k: {'xy': [40, 20], 'visibility': 'visible'} for k in data.POINTS}
    points['od_reflex'] = {'xy': None, 'visibility': 'not_visible'}
    row = {'relative_path': 'sample.png', 'points': points}
    _, heat, mask, flags, _ = tensors(row, 40, torch)
    assert mask.tolist() == [1, 0, 1, 1]
    assert flags.tolist() == [0, 2, 0, 0]
    assert heat[1].sum().item() == 0
    assert heat[0].max().item() == 1


def test_spatial_loss_does_not_collapse_to_background_or_supervise_hidden():
    logits = torch.zeros(1, 4, 9, 9, requires_grad=True)
    target = torch.zeros_like(logits)
    target[0, 0, 4, 4] = 1
    mask = torch.tensor([[1., 0., 0., 0.]])
    loss = localization_loss(logits, target, mask, torch)
    loss.backward()
    assert logits.grad[0, 0, 4, 4] < 0
    assert torch.count_nonzero(logits.grad[0, 1:]) == 0
    peaked = logits.detach().clone()
    peaked[0, 0, 4, 4] = 5
    assert localization_loss(peaked, target, mask, torch) < loss


def test_v2_position_channels_forward_backward():
    model = network(torch, spatial_logits=True)
    logits, flags = model(torch.zeros(1, 3, 32, 40))
    assert logits.shape == (1, 4, 32, 40)
    assert flags.shape == (1, 4, 3)
    target = torch.zeros_like(logits)
    target[:, :, 16, 20] = 1
    loss = localization_loss(logits, target, torch.ones(1, 4), torch)
    loss.backward()
    assert torch.isfinite(loss)
    assert model.e1[0].weight.grad.shape[1] == 5
