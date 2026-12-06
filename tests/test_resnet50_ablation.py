import io
import pytest
import torch

from research.hirschberg_training.resnet50_ablation import study_plan,build_model,model_checks
from research.hirschberg_training.resnet50_finetune_search import build_model as build_full_model,optimizer_for


@pytest.fixture(autouse=True)
def small_thread_count():
    torch.set_num_threads(2)


def test_plan_feature_semantics_and_counts():
    configs=study_plan()
    assert [len(c['feature_indices']) for c in configs]==[48,0,48,16,24]
    assert configs[3]['feature_indices']==list(range(8))+list(range(24,32))
    assert configs[4]['feature_indices']==[i for i in range(48) if i%4<2]
    assert len(configs)*3==15


@pytest.mark.parametrize('arm',range(5))
def test_removed_features_are_ignored_and_checkpoint_reloads(arm):
    config=study_plan()[arm]
    model=build_model(torch,config).eval()
    image=torch.rand(2,3,64,64)
    geometry=torch.randn(2,48)
    with torch.inference_mode():
        expected=model(image,geometry)
        perturbed=geometry.clone()
        removed=[i for i in range(48) if i not in config['feature_indices']]
        perturbed[:,removed]=999
        assert torch.equal(expected,model(image,perturbed))
        if not config['use_image']:
            assert torch.equal(expected,model(image+100,geometry))
    buffer=io.BytesIO();torch.save(model.state_dict(),buffer);buffer.seek(0)
    clone=build_model(torch,config).eval()
    clone.load_state_dict(torch.load(buffer,weights_only=True),strict=True)
    with torch.inference_mode():assert torch.equal(expected,clone(image,geometry))
    model.train()
    assert not any(m.training for m in model.image.modules() if isinstance(m,torch.nn.BatchNorm2d))
    model(image,geometry).sum().backward()
    assert model.head[0].weight.grad is not None
    if config['use_image']:
        assert model.image.conv1.weight.grad is None
        assert model.image.layer3[0].conv1.weight.grad is not None
        assert model.image.layer4[0].conv1.weight.grad is not None
    else:
        assert sum(p.numel() for p in model.image.parameters())==0
    groups={g['name']:g['lr'] for g in optimizer_for(torch,model,config).param_groups}
    assert groups['classification_heads']==.000316
    assert ('backbone' in groups)==config['use_image']
    assert torch.allclose(model.imagenet_mean.flatten(),torch.tensor([.485,.456,.406]))


def test_control_and_ablation_preserve_shared_initialization_and_rng():
    torch.manual_seed(42)
    full=build_full_model(torch,study_plan()[0])
    expected_rng=torch.get_rng_state().clone()
    for config in study_plan():
        torch.manual_seed(42)
        model=build_model(torch,config)
        assert torch.equal(torch.get_rng_state(),expected_rng)
        if config['use_image']:
            assert torch.equal(model.image.layer4[0].conv1.weight,full.image.layer4[0].conv1.weight)
        if config['feature_indices']:
            assert torch.equal(model.geometry[0].weight,full.geometry[0].weight[:,config['feature_indices']])
        columns=(list(range(2048)) if config['use_image'] else [])+(list(range(2048,2080)) if config['feature_indices'] else [])
        assert torch.equal(model.head[0].weight,full.head[0].weight[:,columns])
        assert torch.equal(model.head[3].weight,full.head[3].weight)


def test_invalid_empty_model_rejected():
    config={**study_plan()[0],'use_image':False,'feature_indices':[]}
    with pytest.raises(ValueError,match='At least one'):
        build_model(torch,config)


def test_legacy_pretrained_bn_counter_is_zero_and_statistics_cannot_drift():
    config=study_plan()[0]
    model=build_model(torch,config)
    pretrained={k:v.clone() for k,v in model.image.state_dict().items() if not k.endswith('num_batches_tracked')}
    assert model_checks(torch,model,pretrained,config)['bn_buffers_verified']>0
    model.image.bn1.num_batches_tracked.add_(1)
    with pytest.raises(AssertionError,match='num_batches_tracked'):
        model_checks(torch,model,pretrained,config)
