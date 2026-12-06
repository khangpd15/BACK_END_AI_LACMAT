import pytest
from scripts.verify_hirschberg_eye_bboxes import proposed_transform,centers_inside,center_diagnostics
from research.hirschberg_localization.eye_crops import to_crop,to_source


def row():
    return {'points':{'os_pupil':{'visibility':'visible','xy':[75.5,26.5]},'os_reflex':{'visibility':'visible','xy':[78,25]}}}


def test_bbox_transform_roundtrip_uses_width_minus_one_on_flipped_crop():
    t=proposed_transform([60,10,100,50],'os','unmirrored')
    assert t['horizontal_flip'] is True and to_crop([75.5,26.5],t)==[23.5,16.5]
    assert to_source(to_crop([75.5,26.5],t),t)==[75.5,26.5]
    assert proposed_transform([0,0,40,40],'os','mirrored')['horizontal_flip'] is False


def test_right_bottom_exclusive_and_hidden_gt_not_imputed():
    r=row();r['points']['os_reflex']['xy']=[100,25]
    assert centers_inside(r,'os',[60,10,100,50])=={'pupil':True,'reflex':False}
    r['points']['os_reflex']={'visibility':'occluded','xy':None}
    assert centers_inside(r,'os',[60,10,100,50])['reflex'] is None


def test_anisotropic_letterbox_keeps_source_centers_and_reports_margin():
    r=row();t=proposed_transform([60,10,100,50],'os','unmirrored')
    d=center_diagnostics(r,'os',t,(3.7,3.8,20,20))
    assert d['max_roundtrip_px']<1e-10
    assert d['separation_heat_px']==pytest.approx((2.5**2*3.7**2+1.5**2*3.8**2)**.5)
    assert d['min_gt_margin_heat_px']>2.5
