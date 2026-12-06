import pytest,torch
from research.hirschberg_training.resnet50_finetune_search import search_plan,build_model,optimizer_for
from scripts.evaluate_resnet50_independent import validate_cohort

def test_plan_matches_27_modes_and_exact_rates():
    p=search_plan();assert len(p)==27
    assert {c['backbone_lr'] for c in p}=={1e-5,3.16e-5,1e-4}
    assert {c['head_lr'] for c in p}=={1e-4,3.16e-4,1e-3}
    assert sum(c['batchnorm']=='frozen' for c in p)==14

@pytest.mark.parametrize('mode',['frozen','layer4','layer3_4'])
@pytest.mark.parametrize('bn',['frozen','trainable'])
def test_bn_freeze_and_parameter_masks(mode,bn):
    torch.set_num_threads(2)
    c={'fine_tuning':mode,'batchnorm':bn,'dropout':.2,'backbone_lr':1e-5,'head_lr':1e-4,'weight_decay':.001}
    m=build_model(torch,c).train();assert sum(p.numel() for p in m.parameters())==23642979
    assert m.head[0].in_features==2080
    assert m.image.bn1.training==(bn=='trainable')
    for name,p in m.image.named_parameters():assert p.requires_grad==(mode!='frozen' and (name.startswith('layer4.') or mode=='layer3_4' and name.startswith('layer3.')))
    before=m.image.bn1.num_batches_tracked.clone()
    y=m(torch.rand(2,3,64,64),torch.rand(2,48));y.sum().backward()
    assert bool(m.image.bn1.num_batches_tracked>before)==(bn=='trainable')
    assert torch.isfinite(y).all() and m.image.conv1.weight.grad is None
    groups={g['name']:g['lr'] for g in optimizer_for(torch,m,c).param_groups};assert groups['classification_heads']==1e-4
    assert ('backbone' in groups)==(mode!='frozen')
    assert torch.allclose(m.imagenet_mean.flatten(),torch.tensor([.485,.456,.406]))

def test_independent_evaluation_requires_new_cohort():
    with pytest.raises(ValueError):validate_cohort({'records':[]},[])
    with pytest.raises(ValueError):validate_cohort({'cohort_role':'independent_test','independence_attested':True,'records':[{'subject_id':'old','image_sha256':'old'}]},[{'subject_id':'old','image_sha256':'old'}])

def test_macro_metrics_and_class_recall_use_all_three_reference_classes():
    from research.hirschberg_training.resnet50_reporting import assessment
    class Fixed(torch.nn.Module):
        def forward(self,image,geometry):return torch.tensor([[4.,0.,0.],[0.,4.,0.],[0.,4.,0.]])
    examples=[{'image':torch.zeros(3,16,16),'geometry':torch.zeros(48),'class':i,'row':{'relative_path':str(i),'subject_id':str(i)}} for i in range(3)]
    m,_=assessment(Fixed(),examples,torch.zeros(48),torch.ones(48),torch,'cpu',3)
    assert m['accuracy']==pytest.approx(2/3)
    assert m['macro_precision']==pytest.approx(.5)
    assert m['macro_recall']==pytest.approx(2/3)
    assert m['per_class_recall']=={'normal':1.,'esotropia':1.,'exotropia':0.}
