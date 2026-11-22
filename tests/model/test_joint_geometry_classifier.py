import pytest
import torch
from PIL import Image

from research.resnet50_geometry_adapter import (
    circle_pupil_features,prepare_image,decode_features,JointGeometryClassifier,TARGETS,CLASSES,
)


def eye(point):
    return {'pupil':point,'raw_predictions':{'pupil':{'branch':'pupil_boundary','in_crop_and_source':True,
            'visibility_probabilities':[.8,.1,.1]}}}


def test_circle_changes_only_pupil_features_and_uses_canonical_anatomical_sides():
    original=torch.arange(48,dtype=torch.float32)
    record={'eyes':{'image_left':eye([20.,10.]),'image_right':eye([80.,15.])}}
    result=circle_pupil_features(original,record,100,50,'unmirrored')
    assert result[:4].tolist()==pytest.approx([.2,.2,.8,1.])
    assert result[24:28].tolist()==pytest.approx([.8,.3,.8,1.])
    assert torch.equal(result[4:24],original[4:24]) and torch.equal(result[28:],original[28:])
    mirrored={'eyes':{'image_left':eye([19.,15.]),'image_right':eye([79.,10.])}}
    assert torch.equal(result,circle_pupil_features(original,mirrored,100,50,'mirrored'))


def test_missing_circle_never_becomes_a_valid_fallback_point():
    result=circle_pupil_features(torch.ones(48),{'eyes':{}},100,50,'unmirrored')
    assert torch.equal(result[:4],torch.zeros(4)) and torch.equal(result[24:28],torch.zeros(4))
    assert torch.equal(result[4:24],torch.ones(20))


def test_letterbox_decoder_has_48_features_without_annotations():
    image=Image.new('RGB',(100,50));tensor,transform=prepare_image(image,16)
    assert tensor.shape==(3,16,16) and transform==(0.16,0.16,0,4)
    maps=torch.full((12,16,16),-80.);maps[:,8,8]=80.
    points,features=decode_features(maps,100,50,transform)
    assert features.shape==(48,) and torch.isfinite(features).all()
    assert points['od_pupil']==pytest.approx([50.,25.])
    assert features[:2].tolist()==pytest.approx([.5,.5])


@pytest.mark.parametrize('fault',['mean','std','classes','order','provenance'])
def test_checkpoint_contract_rejects_mismatched_normalization_or_localizer(fault):
    ck={'class_order':CLASSES,'size':192,'geometry_mean':torch.zeros(48),'geometry_std':torch.ones(48),
        'localizer_sha256':'expected','config':{}}
    lc={'size':192,'target_order':list(TARGETS)}
    if fault=='mean':ck['geometry_mean']=torch.zeros(11)
    if fault=='std':ck['geometry_std'][0]=0
    if fault=='classes':ck['class_order']=list(reversed(CLASSES))
    if fault=='order':lc['target_order']=list(reversed(TARGETS))
    with pytest.raises(ValueError):
        JointGeometryClassifier(ck,lc,localizer_sha256='wrong' if fault=='provenance' else 'expected')


def test_unknown_orientation_is_blocked_before_feature_extraction():
    with pytest.raises(ValueError,match='orientation'):
        JointGeometryClassifier.features(None,Image.new('RGB',(100,50)),{},'unknown')


def test_existing_joint_checkpoint_cannot_be_reinterpreted_as_circle_features():
    ck={'class_order':CLASSES,'size':192,'localizer_sha256':'expected','config':{}}
    lc={'size':192,'target_order':list(TARGETS)}
    with pytest.raises(ValueError,match='feature method'):
        JointGeometryClassifier(ck,lc,'joint48_circle_pupil_v1',localizer_sha256='expected')


def test_circle_checkpoint_requires_matching_pupil_and_roi_models():
    ck={'class_order':CLASSES,'size':192,'localizer_sha256':'expected',
        'config':{'feature_method':'joint48_circle_pupil_v1','circle_pupil_sha256':'pupil','eye_roi_sha256':'roi'}}
    lc={'size':192,'target_order':list(TARGETS)}
    with pytest.raises(ValueError,match='Pupil/ROI'):
        JointGeometryClassifier(ck,lc,'joint48_circle_pupil_v1',localizer_sha256='expected',
                                pupil_sha256='different',eye_roi_sha256='roi')
