import copy
import pytest
from scripts.hirschberg_added25_scale_review import select_added_batch


def cohort():
    return [{'relative_path':f'processed/eye{i}.png','source_relative_path':f'cropped_img/{i}.jpg',
             'subject_id':str(i),'split':'train','image_sha256':str(i),'orientation':'unmirrored',
             'points':{'od_pupil':{'xy':[1,2],'visibility':'visible'}}} for i in range(25)]


def test_unknown_class_kept_and_noncohort_test_excluded():
    frozen=cohort()
    rows=copy.deepcopy(frozen)+[{'relative_path':'unrelated/test.jpg','split':'test'}]
    for row in rows:row['class_label']=None
    assert len(select_added_batch(rows,frozen))==25
    assert all(row['split']=='train' for row in select_added_batch(rows,frozen))


def test_reviewed_rows_not_reintroduced_and_input_centers_not_changed():
    frozen=cohort();before=copy.deepcopy(frozen)
    selected=select_added_batch(frozen[3:],frozen)
    assert len(selected)==22 and frozen==before


def test_modified_center_or_identity_rejected():
    frozen=cohort()
    for key,value in [('points',{}),('subject_id','different'),('image_sha256','changed')]:
        rows=copy.deepcopy(frozen);rows[0][key]=value
        with pytest.raises(ValueError):select_added_batch(rows,frozen)


def test_wrong_subject_cohort_rejected():
    frozen=cohort();frozen[-1]['subject_id']='0'
    with pytest.raises(ValueError):select_added_batch(frozen,frozen)
