import pytest
from scripts.audit_hirschberg_localization_errors import paired_errors, nearest_grid_reference, heat_xy, point_error
from research.hirschberg_localization.eye_crops import to_source
from scripts.hirschberg_localizer import inverse


def test_shared_shift_cancels_and_opposite_shift_doubles_vector_error():
    shared=paired_errors([3,4],[5,4],[0,0],[2,0])
    assert shared['vector_error']==0 and shared['pupil_mse']==25 and shared['error_dot']==25
    opposite=paired_errors([3,4],[-1,-4],[0,0],[2,0])
    assert opposite['vector_error']==10 and opposite['error_dot']==-25


def test_zero_gt_not_mislabeled_zero_vector_failure():
    assert not paired_errors([1,1],[1,1],[2,2],[2,2])['zero_vector_nonzero_gt']
    assert paired_errors([1,1],[1,1],[2,2],[3,2])['zero_vector_nonzero_gt']


def test_flip_and_anisotropic_rounding_do_not_change_roundtrip():
    transform={'bbox':[101,0,203,131],'horizontal_flip':True,'crop_width':102}
    letterbox=(149/102,192/131,21,0)
    point=[160.25,65.125]
    mapped=heat_xy(point,transform,letterbox)
    assert to_source(inverse(mapped,letterbox),transform)==pytest.approx(point)
    assert nearest_grid_reference(point,point,transform,letterbox)==0


def test_hidden_gt_never_produces_localization_error():
    assert point_error([5,5],None,'not_visible') is None
    assert point_error([5,5],None,'occluded') is None
    assert point_error([3,4],[0,0],'visible')==5
