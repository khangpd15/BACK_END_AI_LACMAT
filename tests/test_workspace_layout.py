import pytest

from app.workspace_paths import WORKSPACE, canonical_relative, resolve_workspace_path
from scripts.split_hirschberg_reviews import assign_subjects


@pytest.mark.parametrize('old,new', [
    ('processed/a.jsonl', 'data/processed/a.jsonl'),
    ('ai\\hirschberg\\datasets\\harschberg_data_detect\\x.jpg', 'data/raw/harschberg_data_detect/x.jpg'),
    ('hirschberg_review_all_v1/reviews.jsonl', 'data/reviews/hirschberg_review_all_v1/reviews.jsonl'),
    ('real_screening_experiments/case/image.png', 'artifacts/screening_uploads/case/image.png'),
    ('ai/copy_inventory.json', 'archive/provenance/ai/copy_inventory.json'),
])
def test_legacy_metadata_resolves_without_filesystem_aliases(old, new):
    assert resolve_workspace_path(WORKSPACE / old) == WORKSPACE / new
    assert canonical_relative(new) == new


def test_external_fixture_paths_are_unchanged(tmp_path):
    assert resolve_workspace_path(tmp_path / 'processed/example.png') == tmp_path / 'processed/example.png'
    assert canonical_relative('processed_other/x.json') == 'processed_other/x.json'


def test_split_is_602020_and_duplicates_cannot_cross_subject_groups():
    rows = [{'subject_id': f'S{i}', 'image_sha256': f'hash{i}', 'class_label': ('normal', 'esotropia', 'exotropia')[i % 3]} for i in range(100)]
    assignment = assign_subjects(rows)
    assert {s: sum(v == s for v in assignment.values()) for s in ('train', 'val', 'test')} == {'train': 60, 'val': 20, 'test': 20}
    assert assignment == assign_subjects(list(reversed(rows)))
    rows[1]['image_sha256'] = rows[0]['image_sha256']
    assignment = assign_subjects(rows)
    assert assignment['S0'] == assignment['S1']


@pytest.mark.parametrize('ratios', [(0.7, .2, .2), (1, 0, 0), (.6, .2, float('nan'))])
def test_invalid_split_ratios_fail(ratios):
    with pytest.raises(ValueError):
        assign_subjects([{'subject_id': str(i), 'class_label': 'normal'} for i in range(10)], ratios=ratios)


def test_geometry_decoder_does_not_read_annotations_and_mirror_swaps_iris_edges():
    import torch
    from research.hirschberg_training.data import TARGETS, canonical_key, decode
    maps = torch.zeros(len(TARGETS), 8, 8)
    maps[:, 3, 2] = 10
    example = {'row': {'width': 8, 'height': 8, 'orientation': 'mirrored'}, 'transform': (1, 1, 0, 0)}
    points, features = decode(maps, example)
    assert features.shape == (48,)
    assert torch.isfinite(features).all()
    assert abs(points['od_pupil'][0] - 5) < .01
    assert canonical_key('od_iris_left', True) == 'od_iris_right'


def test_split_validator_rejects_test_exposure():
    from research.hirschberg_training.data import validate_split
    a = {'split': 'train', 'subject_id': 'S1', 'image_sha256': 'a', 'subject_identity_status': 'owner_confirmed'}
    b = {**a, 'split': 'test', 'subject_id': 'S2'}
    with pytest.raises(ValueError, match='crosses'):
        validate_split([a, b])
