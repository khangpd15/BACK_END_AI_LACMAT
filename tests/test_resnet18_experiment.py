import pytest
import torch

from research.hirschberg_training.models import make_classifier


def test_resnet18_uses_residual_backbone_and_preserves_geometry_branch():
    torch.set_num_threads(2)
    model = make_classifier(torch, backbone='resnet18').eval()
    assert len(model.image.layer1) == len(model.image.layer4) == 2
    assert sum(p.numel() for p in model.image.parameters()) == 11176512
    with torch.inference_mode():
        image = torch.rand(2, 3, 64, 64)
        a = model(image, torch.zeros(2, 48))
        b = model(image, torch.ones(2, 48))
    assert a.shape == (2, 3) and torch.isfinite(a).all()
    assert not torch.equal(a, b)
    restored = make_classifier(torch, backbone='resnet18')
    restored.load_state_dict(model.state_dict(), strict=True)


def test_original_cnn_state_dict_remains_compatible():
    model = make_classifier(torch)
    assert model.head[0].in_features == 160
    original = make_classifier(torch, backbone='cnn')
    original.load_state_dict(model.state_dict(), strict=True)
    with pytest.raises(ValueError):
        make_classifier(torch, backbone='unsupported')


def test_resnet50_bottleneck_embedding_and_training_gradient():
    torch.set_num_threads(2)
    model = make_classifier(torch, backbone='resnet50')
    assert [len(model.image.layer1), len(model.image.layer2), len(model.image.layer3), len(model.image.layer4)] == [3, 4, 6, 3]
    assert sum(p.numel() for p in model.image.parameters()) == 23508032
    assert model.head[0].in_features == 2080
    output = model(torch.rand(2, 3, 64, 64), torch.rand(2, 48))
    torch.nn.functional.cross_entropy(output, torch.tensor([0, 2])).backward()
    assert output.shape == (2, 3) and torch.isfinite(output).all()
    assert model.image.layer4[2].conv3.weight.grad is not None
    assert torch.isfinite(model.image.layer4[2].conv3.weight.grad).all()
