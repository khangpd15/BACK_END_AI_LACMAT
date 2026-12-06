import pytest
from scripts.hirschberg_pedseye_missing_scale_review import select_train_queue


def cohort():
    queue=[{'relative_path':f'dataset_by_pedseye_manifest/image{i}.jpg','verified_split':'train','sha256':str(i),'subject_id':str(i)} for i in range(9)]
    rows=[{'relative_path':q['relative_path'],'split':'train','image_sha256':q['sha256'],'subject_id':q['subject_id']} for q in queue]
    return rows,queue


def test_only_pending_queued_images_selected():
    rows,queue=cohort()
    assert select_train_queue(rows[1:]+[{'relative_path':'unrelated_test.jpg'}],queue)==rows[1:]


def test_test_queue_rejected_even_if_not_pending():
    rows,queue=cohort();queue[0]['verified_split']='test'
    with pytest.raises(ValueError,match='train'):select_train_queue(rows[1:],queue)


def test_changed_annotation_metadata_rejected():
    rows,queue=cohort();rows[0]['image_sha256']='changed'
    with pytest.raises(ValueError,match='mismatch'):select_train_queue(rows,queue)
