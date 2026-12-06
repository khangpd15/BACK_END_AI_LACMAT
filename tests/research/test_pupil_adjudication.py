import pytest
from scripts.hirschberg_train_pupil_adjudication import proposal_record

ROW={'source_size':[200,80],'crop_transform':{'bbox':[0,0,100,80]},'eye':'od','orientation':'unmirrored',
     'needs_crop_adjudication':True,'needs_pupil_adjudication':True,'image':'train.png','subject_id':'one','image_sha256':'hash'}


def test_occluded_does_not_force_coordinates_or_apply_to_train():
    r=proposal_record(ROW,'keep_current',None,'occluded',[30.,20.],'reviewer','lid blocks pupil','queue')
    assert r['proposed_pupil_xy'] is None and not r['applied_to_training'] and not r['annotations_modified']


def test_proposals_require_valid_half_and_bbox_and_keep_existing_needs_no_guess():
    with pytest.raises(ValueError):proposal_record(ROW,'new_bbox',[0,0,0,40],'visible',[30.,20.],'r','bad','q')
    with pytest.raises(ValueError):proposal_record(ROW,'keep_current',None,'visible',[150.,20.],'r','bad','q')
    r=proposal_record(ROW,'new_bbox',[10,5,80,70],'keep_existing',None,'r','rechecked existing label','q')
    assert r['proposed_bbox_xyxy']==[10,5,80,70] and r['proposed_pupil_xy'] is None
