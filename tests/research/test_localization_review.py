import copy
import json
from PIL import Image

from research.hirschberg_localization import data
from scripts.hirschberg_localizer import prepare, inverse
from scripts.hirschberg_review_tool import inventory


def record(root):
    image = root/'image.png'
    Image.new('RGB', (40, 20)).save(image)
    return {'relative_path': 'image.png', 'decision': 'accepted', 'subject_id': 'verified-person',
            'annotator': 'reviewer', 'timestamp': '2026-10-05T00:00:00Z', 'image_sha256': data.sha(image),
            'split': 'train', 'orientation': 'unmirrored',
            'points': {k: {'xy': [10, 10], 'visibility': 'visible'} for k in data.POINTS},
            'reflex_status': {'od': 'identified', 'os': 'identified'}}


def test_source_inverse_with_padding():
    image = Image.new('RGB', (855, 235))
    array, transform = prepare(image, 160)
    sx, sy, left, top = transform
    assert array.shape == (3, 160, 160)
    xy = inverse([500*sx+left, 90*sy+top], transform)
    assert abs(xy[0]-500) < 1e-9 and abs(xy[1]-90) < 1e-9


def test_hidden_target_not_forced_to_center(tmp_path, monkeypatch):
    monkeypatch.setattr(data, 'ROOT', tmp_path)
    row = record(tmp_path)
    row['points']['od_pupil'] = {'xy': None, 'visibility': 'occluded'}
    assert data.check_record(row) == []
    row['points']['od_pupil']['xy'] = [0, 0]
    assert data.check_record(row)


def test_ambiguous_primary_reflex_cannot_be_gold(tmp_path, monkeypatch):
    monkeypatch.setattr(data, 'ROOT', tmp_path)
    row = record(tmp_path)
    row['reflex_status']['od'] = 'ambiguous'
    assert any('not identified' in e for e in data.check_record(row))


def test_image_integrity_and_review_revision(tmp_path, monkeypatch):
    monkeypatch.setattr(data, 'ROOT', tmp_path)
    row = record(tmp_path)
    rejected = copy.deepcopy(row)
    rejected['decision'] = 'rejected'
    log = tmp_path/'reviews.jsonl'
    log.write_text(json.dumps(row)+'\n'+json.dumps(rejected)+'\n', encoding='utf-8')
    assert data.latest(log)['image.png']['decision'] == 'rejected'
    Image.new('RGB', (40, 20), 'white').save(tmp_path/'image.png')
    assert 'image changed' in data.check_record(row)


def test_subject_and_identical_image_cannot_cross_splits(tmp_path, monkeypatch):
    monkeypatch.setattr(data, 'ROOT', tmp_path)
    row = record(tmp_path)
    second = copy.deepcopy(row)
    second['relative_path'] = 'copy.png'
    second['split'] = 'test'
    (tmp_path/'copy.png').write_bytes((tmp_path/'image.png').read_bytes())
    log = tmp_path/'reviews.jsonl'
    log.write_text(json.dumps(row)+'\n'+json.dumps(second)+'\n', encoding='utf-8')
    _, report = data.readiness(log)
    assert not report['ready']
    assert any('crosses splits' in e for e in report['blockers'])


def test_inventory_contains_only_accepted_sources():
    images = inventory()
    assert len(images) == 203
    assert {label for _, label in images} == {'esotropia', 'exotropia', 'normal'}
    assert all('rejected' not in str(path) and 'debug' not in str(path) for path, _ in images)


def test_proposed_split_keeps_subjects_together_and_is_reproducible():
    from scripts.split_hirschberg_reviews import assign_subjects
    rows = [{'subject_id': f'person-{i//2}', 'class_label': ('esotropia', 'exotropia', 'normal')[i%3]}
            for i in range(60)]
    mapping = assign_subjects(rows)
    assert mapping == assign_subjects(list(reversed(rows)))
    assert set(mapping.values()) == {'train', 'val', 'test'}
    assert len(mapping) == 30


def test_unconfirmed_split_blocks_training(tmp_path, monkeypatch):
    monkeypatch.setattr(data, 'ROOT', tmp_path)
    row = record(tmp_path)
    row['subject_identity_status'] = 'pending_confirmation'
    log = tmp_path/'reviews.jsonl'
    log.write_text(json.dumps(row)+'\n', encoding='utf-8')
    _, report = data.readiness(log)
    assert not report['ready']
    assert any('require confirmation' in e for e in report['blockers'])


def test_roi_display_coordinates_remain_in_original_image():
    from scripts.hirschberg_review_tool import view_to_source
    assert view_to_source(100, 40, 2, 2, [300, 200, 700, 400]) == [350, 220]


def test_unknown_label_annotation_can_save_but_cannot_train(tmp_path, monkeypatch):
    from scripts.hirschberg_review_tool import annotation_errors
    monkeypatch.setattr(data, 'ROOT', tmp_path)
    row = record(tmp_path)
    row.update(split='', class_label=None, capture_view='frontal',
               bilateral_eye_roi_confirmed=True, eye_roi_source_xyxy=[0, 0, 40, 20])
    assert annotation_errors(row, pending=True) == []
    assert 'split missing' in data.check_record(row)
    row['eye_roi_source_xyxy'] = [20, 0, 40, 20]
    assert any('inside' in e for e in annotation_errors(row, pending=True))


def test_manifest_requires_matching_image_hash(tmp_path, monkeypatch):
    import csv
    from scripts.hirschberg_review_tool import manifest_inventory
    import pytest
    monkeypatch.setattr(data, 'ROOT', tmp_path)
    row = record(tmp_path)
    manifest = tmp_path/'manifest.csv'
    with manifest.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['relative_path', 'sha256', 'subject_id', 'class_label'])
        writer.writeheader()
        writer.writerow({'relative_path':'image.png', 'sha256': row['image_sha256'], 'subject_id':'person', 'class_label':''})
    images, metadata = manifest_inventory(manifest)
    assert images[0][1] is None
    assert metadata['image.png']['subject_id'] == 'person'
    Image.new('RGB', (40, 20), 'white').save(tmp_path/'image.png')
    with pytest.raises(ValueError, match='changed'):
        manifest_inventory(manifest)
