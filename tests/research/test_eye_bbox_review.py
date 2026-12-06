import pytest
from scripts.hirschberg_eye_bbox_review import view_bbox,bbox_errors,build_record,latest_eyes


def test_display_rectangle_maps_with_actual_anisotropic_scale_and_clamps():
    assert view_bbox((90,120),(30,40),1.5,2,100,100)==[20,20,60,60]
    assert view_bbox((-4,-2),(400,300),2,2,100,100)==[0,0,100,100]


def test_eye_side_orientation_and_empty_bboxes():
    assert bbox_errors([10,10,40,40],100,50,'od','unmirrored')==[]
    assert bbox_errors([10,10,40,40],100,50,'os','mirrored')==[]
    assert bbox_errors([60,10,90,40],100,50,'od','unmirrored')
    for bbox in ([1,1,1,20],[0,0,101,20],[0,0,float('nan'),20],[0,0,4,4]):
        assert bbox_errors(bbox,100,50,'od','unmirrored')


def row():
    return {'relative_path':'a.png','subject_id':'p1','split':'train','orientation':'unmirrored','image_sha256':'digest',
            'points':{'od_pupil':{'xy':[20,20],'visibility':'visible'},'od_reflex':{'xy':[23,21],'visibility':'visible'}}}


def test_gt_outside_does_not_move_or_reject_independent_human_bbox():
    source=row();bbox=[30,10,45,40]
    saved=build_record(source,'od',bbox,'needs_adjustment','reviewer','',100,50,[0,0,50,50])
    assert saved['bbox_xyxy']==bbox
    assert saved['gt_centers_inside_bbox']=={'pupil':False,'reflex':False}
    assert saved['gt_centers_displayed'] is False and saved['training_crop_modified'] is False
    assert source['points']['od_pupil']['xy']==[20,20]


def test_uncertain_can_be_saved_without_bbox_but_needs_reason():
    assert build_record(row(),'od',None,'uncertain','r','eye not clear',100,50,[0,0,50,50])['bbox_xyxy'] is None
    with pytest.raises(ValueError):build_record(row(),'od',None,'uncertain','r','',100,50,[0,0,50,50])


def test_latest_keeps_two_eyes_of_same_image(tmp_path):
    p=tmp_path/'reviews.jsonl'
    p.write_text('{"relative_path":"a.png","eye":"od","value":1}\n{"relative_path":"a.png","eye":"os","value":2}\n{"relative_path":"a.png","eye":"od","value":3}\n')
    out=latest_eyes(p)
    assert len(out)==2 and out['a.png','od']['value']==3 and out['a.png','os']['value']==2
