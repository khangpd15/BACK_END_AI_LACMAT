import copy
import pytest
import torch

from research.hirschberg_training.localizer_labels import supplement_train,apply_human_patch
from research.hirschberg_training.localizer_improvement import (
    visibility_class_weights,masked_visibility_loss,visibility_metrics,gate_geometry,load_local_examples,
)
from scripts.prepare_hirschberg_602020 import TARGETS,sha


def row(split='train'):
    return {'image_sha256':'abc','split':split,'subject_id':'person','relative_path':'image.png',
            'width':100,'height':100,'orientation':'unmirrored','class_label':'normal',
            'targets':{k:{'xy':None,'coordinate_valid':False,'visibility':'unknown',
                          'visibility_supervised':False,'label_source':'unannotated'} for k in TARGETS}}


def scale_review():
    return {'image_sha256':'abc','decision':'accepted','annotator':'reviewer','reviews_sha256':'trusted',
            'scale_method':'human_horizontal_iris_endpoints','coordinate_space':'stored_source_pixels',
            'scale_valid':{'od':True,'os':False},'iris_endpoints':{'od_iris_left':[20.,50.],'od_iris_right':[40.,50.]}}


def test_iris_enrichment_is_train_only_never_infers_visibility_or_top_bottom():
    original=row();enriched,audit=supplement_train([original],[('review.jsonl',[scale_review()])],'trusted')
    assert audit['added_coordinates']==2
    assert not original['targets']['od_iris_left']['coordinate_valid']
    assert enriched[0]['targets']['od_iris_left']['coordinate_valid']
    assert enriched[0]['targets']['od_iris_left']['visibility']=='unknown'
    assert not enriched[0]['targets']['od_iris_left']['visibility_supervised']
    assert not enriched[0]['targets']['od_iris_top']['coordinate_valid']
    for split in ('val','test'):
        heldout=row(split);unchanged,audit=supplement_train([heldout],[('review.jsonl',[scale_review()])],'trusted')
        assert unchanged==[heldout] and audit['added_coordinates']==0


def test_enrichment_rejects_untrusted_and_conflicting_coordinates():
    original=row()
    rejected,audit=supplement_train([original],[('review.jsonl',[scale_review()])],'wrong')
    assert rejected==[original] and audit['added_coordinates']==0
    r2=copy.deepcopy(scale_review());r2['iris_endpoints']['od_iris_left']=[21.,50.]
    enriched,audit=supplement_train([original],[('first',[scale_review()]),('second',[r2])],'trusted')
    assert not enriched[0]['targets']['od_iris_left']['coordinate_valid']
    assert audit['conflicts_not_overwritten']


def patch(visibility='visible',point=None):
    return {'schema':'localizer_train_review_v1','human_review_attested':True,'reviewer':'expert',
            'records':[{'image_sha256':'abc','subject_id':'person','coordinate_space':'stored_source_pixels',
                        'targets':{'od_iris_top':{'reviewed':True,'visibility':visibility,'xy':point}}}]}


def test_human_review_import_requires_attestation_and_train_identity():
    enriched,changes=apply_human_patch([row()],patch('visible',[30.,20.]))
    assert len(changes)==1 and enriched[0]['targets']['od_iris_top']['visibility_supervised']
    for split in ('val','test'):
        with pytest.raises(ValueError,match='TRAIN only'):apply_human_patch([row(split)],patch('visible',[30.,20.]))
    bad=patch('visible',[30.,20.]);bad['human_review_attested']=False
    with pytest.raises(ValueError,match='attestation'):apply_human_patch([row()],bad)
    bad=patch('visible',[30.,20.]);bad['records'][0]['subject_id']='different'
    with pytest.raises(ValueError,match='identity'):apply_human_patch([row()],bad)


@pytest.mark.parametrize('visibility,point',[('visible',None),('visible',[100.,20.]),('occluded',[30.,20.]),('unknown',None)])
def test_invalid_new_human_targets_are_rejected(visibility,point):
    with pytest.raises(ValueError):apply_human_patch([row()],patch(visibility,point))


def test_visibility_mask_ignores_unreviewed_iris_and_balances_present_classes_only():
    flags=torch.tensor([0]*9+[2]);mask=torch.ones(10)
    examples=[{'visibility':flags,'visibility_mask':mask}]
    counts,weights=visibility_class_weights(examples,torch)
    assert counts.tolist()==[9,0,1] and weights[1]==0
    assert weights[0]*counts[0]==pytest.approx(float(weights[2]*counts[2]))
    logits=torch.zeros(1,12,3,requires_grad=True);target=torch.tensor([[0]*4+[2]*8])
    supervision=torch.tensor([[1.]*4+[0.]*8])
    loss=masked_visibility_loss(logits,target,supervision,torch)
    loss.backward();assert torch.equal(logits.grad[0,4:],torch.zeros(8,3))
    assert logits.grad[0,:4].abs().sum()>0


def test_all_visible_predictions_expose_hidden_failure_and_gate_never_uses_iris_flags():
    metric=visibility_metrics([0,0,2],[[1.,0,0]]*3)
    assert metric['false_visible_on_hidden']==1 and metric['hidden_recall']==0
    assert metric['binary_balanced_accuracy']==.5
    geometry=torch.ones(48);probabilities=torch.tensor([[.1,.1,.8]]*12)
    gated=gate_geometry(geometry,probabilities,[0,1,6,7],torch)
    assert torch.equal(gated[:8],torch.zeros(8))
    assert torch.equal(gated[8:24],geometry[8:24])
    assert torch.equal(gated[32:48],geometry[32:48])
    assert torch.equal(geometry,torch.ones(48))


def test_higher_resolution_preserves_source_space_gaussian_width(tmp_path,monkeypatch):
    from PIL import Image
    import research.hirschberg_training.data as data
    monkeypatch.setattr(data,'WORKSPACE',tmp_path)
    path=tmp_path/'image.png';Image.new('RGB',(100,100)).save(path)
    r=row();r['image_sha256']=sha(path)
    r['targets']['od_pupil']={'xy':[50.,50.],'coordinate_valid':True,'visibility':'visible','visibility_supervised':True}
    a=load_local_examples([r],192,torch)[0];b=load_local_examples([r],256,torch)[0]
    assert a['heat'][0,96,99]==pytest.approx(float(b['heat'][0,128,132]),abs=1e-5)
    assert a['mask'].sum()==b['mask'].sum()==1
