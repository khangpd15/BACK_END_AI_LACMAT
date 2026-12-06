from collections import Counter

import pytest
import torch

from research.hirschberg_training.resnet18_finetune_search import (
    build_model, optimizer_for, remove_generated_checkpoint, search_plan,
)


def test_search_plan_covers_proposed_axes_without_using_evaluation_results():
    plan = search_plan()
    assert plan == search_plan() and len(plan) == 27
    assert Counter(c['fine_tuning'] for c in plan) == {'frozen': 9, 'layer4': 9, 'layer3_4': 9}
    for key, values in [('weight_decay', {1e-4, .001, .01}), ('batch_size', {4, 8, 16}),
                        ('dropout', {0., .2, .3}), ('label_smoothing', {0., .05, .1})]:
        assert set(c[key] for c in plan) == values
        assert set(Counter(c[key] for c in plan).values()) == {9}
    assert all(1e-5 <= c['backbone_lr'] <= 1e-4 and 1e-4 <= c['head_lr'] <= .001 for c in plan)


@pytest.mark.parametrize('mode', ['frozen', 'layer4', 'layer3_4'])
def test_finetuning_updates_only_requested_layers_and_keeps_bn_statistics_fixed(mode):
    torch.set_num_threads(2)
    config = {'fine_tuning': mode, 'dropout': .2, 'backbone_lr': 1e-5, 'head_lr': 1e-4, 'weight_decay': .001}
    model = build_model(torch, config).train()
    assert not model.image.bn1.training and not model.image.layer4[0].bn1.training
    assert model.geometry[2].p == model.head[2].p == .2 and model.head[2].training
    tracked = model.image.layer4[0].bn1.num_batches_tracked.clone()
    for name, parameter in model.image.named_parameters():
        expected = mode != 'frozen' and (name.startswith('layer4.') or mode == 'layer3_4' and name.startswith('layer3.'))
        assert parameter.requires_grad == expected
    optimizer = optimizer_for(torch, model, config)
    lrs = {g['name']: g['lr'] for g in optimizer.param_groups}
    assert lrs['classification_heads'] == 1e-4
    assert ('backbone' in lrs) == (mode != 'frozen')
    if mode != 'frozen':
        assert lrs['backbone'] == 1e-5
    output = model(torch.rand(2, 3, 64, 64), torch.rand(2, 48))
    torch.nn.functional.cross_entropy(output, torch.tensor([0, 2])).backward()
    assert model.image.conv1.weight.grad is None
    if mode != 'frozen':
        assert model.image.layer4[0].conv1.weight.grad is not None
    assert torch.equal(tracked, model.image.layer4[0].bn1.num_batches_tracked)
    assert torch.isfinite(output).all()


def test_generated_checkpoint_cleanup_cannot_delete_baseline(tmp_path):
    baseline = tmp_path / 'classifier_best.pt'
    baseline.write_bytes(b'protected')
    with pytest.raises(ValueError):
        remove_generated_checkpoint(baseline, tmp_path)
    assert baseline.read_bytes() == b'protected'
    generated = tmp_path / 'trials/config_01_seed42/classifier_best.pt'
    generated.parent.mkdir(parents=True)
    generated.write_bytes(b'generated')
    remove_generated_checkpoint(generated, tmp_path)
    assert not generated.exists()
