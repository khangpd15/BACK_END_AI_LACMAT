import pytest
from scripts.hirschberg_train_pupil_qc_review import build_record


def test_suspect_requires_notes_and_record_never_relabels():
    row={'image':'train.png','subject_id':'one','eye':'od','review_id':1,'image_sha256':'hash'}
    answers={'crop_qc':'ok','pupil_clarity':'clear','image_orientation':'rotated_or_unusual','pupil_label_qc':'uncertain'}
    with pytest.raises(ValueError):build_record(row,answers,'reviewer','','queuehash')
    r=build_record(row,answers,'reviewer','Cannot verify pupil center','queuehash')
    assert not r['annotations_modified'] and not r['training_crop_modified'] and r['split']=='train'
    assert 'points' not in r and 'bbox_xyxy' not in r
