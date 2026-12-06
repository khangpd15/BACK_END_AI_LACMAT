import copy
import pytest
from scripts.hirschberg_fullface12_bbox_scale_review import record


def inputs():
    row={'relative_path':'test.jpg','subject_id':'new_person','image_sha256':'hash','orientation':'unmirrored','split':'',
         'iris_endpoints':{'od_iris_left':[15,25],'od_iris_right':[35,25]},'points':{'immutable':'centers'}}
    return row,[10,10,45,40]


def test_scale_valid_preserves_inputs_and_pending_split():
    row,bbox=inputs();before=copy.deepcopy(row)
    r=record(row,'od',bbox,'accepted_proposal',[[15,25],[35,25]],'valid','reviewer','',100,80,bbox)
    assert r['iris_radius_px']==10 and r['scale_valid'] and r['split']==''
    assert row==before and r['center_annotations_modified'] is False


def test_invalid_does_not_promote_existing_endpoints():
    row,bbox=inputs();r=record(row,'od',bbox,'accepted_proposal',[[15,25],[35,25]],'invalid','reviewer','occluded',100,80,bbox)
    assert r['iris_radius_px'] is None and r['scale_valid'] is False


def test_changed_proposal_and_uncertainty_require_explicit_decisions():
    row,bbox=inputs()
    with pytest.raises(ValueError,match='adjusted'):record(row,'od',[11,10,45,40],'accepted_proposal',[[15,25],[35,25]],'valid','reviewer','',100,80,bbox)
    with pytest.raises(ValueError,match='Explain'):record(row,'od',bbox,'uncertain',[[15,25],[35,25]],'uncertain','reviewer','',100,80,bbox)
