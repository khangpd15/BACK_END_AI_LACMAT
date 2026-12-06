import pytest
from scripts.benchmark_hirschberg_eye_crops import overlap,padded_box,assign_candidates


def test_containment_is_not_iou():
    result=overlap([0,0,20,20],[5,5,15,15])
    assert result=={'iou':.25,'reference_coverage':1.,'area_ratio':4.}
    assert overlap([20,0,30,10],[0,0,10,10])['iou']==0


def test_padding_clamps_source_and_rejects_empty():
    assert padded_box([2,3,12,13],15,15,.5)==[0,0,15,15]
    assert padded_box([5,5,5,5],10,10,.2) is None
    with pytest.raises(ValueError):overlap([0,0,0,1],[0,0,1,1])


def test_no_gt_selection_or_fallback_for_ambiguity():
    result=assign_candidates([[1,1,10,10],[12,2,20,9],[60,1,70,10]],100)
    assert result['left']['bbox'] is None and result['left']['status']=='ambiguous_multiple'
    assert result['right']['bbox']==[60,1,70,10]
    assert assign_candidates([],100)['left']['status']=='not_detected'
