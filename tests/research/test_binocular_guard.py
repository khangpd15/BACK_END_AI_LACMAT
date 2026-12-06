import copy
import pytest
from research.hirschberg_localization.binocular_guard import compare_eyes,capture_guard


def record(a,b):
    return {'eyes':{side:{'pupil':[100,100],'reflex':[100+v[0]*10,100+v[1]*10],'iris_diameter_px':20}
                   for side,v in zip(('image_left','image_right'),(a,b))}}


def test_common_direction_is_not_mistaken_for_binocular_difference():
    c=compare_eyes(record([.4,.2],[.4,.2]),'unmirrored')
    assert c['common']==pytest.approx([.4,.2])
    assert c['difference_norm']==pytest.approx(0)
    assert c['same_half_plane']
    guarded=capture_guard({'status':'HUMAN_REVIEW','class_proposal':'normal'},c,'confirmed')
    assert guarded['status']=='INCONCLUSIVE' and guarded['class_proposal'] is None


def test_same_direction_can_still_have_relative_misalignment():
    c=compare_eyes(record([.8,0],[.1,0]),'unmirrored')
    assert c['same_half_plane'] and c['difference_norm']==pytest.approx(.7)


def test_common_shift_cancels_from_relative_difference():
    original=compare_eyes(record([.2,.1],[-.2,-.1]),'unmirrored')
    shifted=compare_eyes(record([.7,.4],[.3,.2]),'unmirrored')
    assert shifted['difference_od_minus_os']==pytest.approx(original['difference_od_minus_os'])


def test_mirror_mapping_preserves_canonical_camera_comparison():
    r=record([.4,.2],[-.1,.3]);mirror=copy.deepcopy(r)
    mirror['eyes']={'image_left':copy.deepcopy(r['eyes']['image_right']),'image_right':copy.deepcopy(r['eyes']['image_left'])}
    for eye in mirror['eyes'].values():
        for k in ('pupil','reflex'):eye[k][0]=300-eye[k][0]
    a=compare_eyes(r,'unmirrored');b=compare_eyes(mirror,'mirrored')
    assert b['common']==pytest.approx(a['common'])
    assert b['difference_od_minus_os']==pytest.approx(a['difference_od_minus_os'])


def test_unknown_fixation_or_missing_geometry_abstains():
    c=compare_eyes(record([.2,0],[-.2,0]),'unmirrored')
    assert capture_guard({'status':'HUMAN_REVIEW'},c,'unknown')['status']=='INCONCLUSIVE'
    assert capture_guard({'status':'HUMAN_REVIEW'},c,'offaxis')['status']=='INCONCLUSIVE'
    assert capture_guard({'status':'HUMAN_REVIEW'},c,'confirmed')['status']=='HUMAN_REVIEW'
    assert not compare_eyes({'eyes':{}},'unmirrored')['available']
    assert capture_guard({},compare_eyes({'eyes':{}},'unmirrored'),'confirmed')['status']=='INCONCLUSIVE'
