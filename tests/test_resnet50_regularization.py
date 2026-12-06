from collections import Counter
from research.hirschberg_training.resnet50_regularization import study_plan

def test_ofat_changes_exactly_one_requested_factor():
    configs=study_plan();base=configs[0];keys=('fine_tuning','backbone_lr','head_lr','weight_decay','batch_size','dropout','label_smoothing','batchnorm')
    assert len(configs)==23
    assert sum(c['study_kind']=='one_factor' for c in configs)==10
    for c in configs:
        assert c['batchnorm']=='frozen' and c['head_lr']==.000316 and c['label_smoothing']==.1
        if c['study_kind']=='one_factor':assert [k for k in keys if c[k]!=base[k]]==[c['changed_factor']]
    joint=[c for c in configs if c['study_kind']=='combined']
    assert len(joint)==12
    assert Counter(c['batch_size'] for c in joint)=={8:6,16:6}
    assert set(c['dropout'] for c in joint)=={.2,.3,.5}
    assert set(c['weight_decay'] for c in joint)=={.01,.03,.05}
    assert set(c['backbone_lr'] for c in joint)=={3e-5,5e-5}
    assert set(c['fine_tuning'] for c in joint)=={'layer4','layer3_4'}
    assert configs==study_plan()
