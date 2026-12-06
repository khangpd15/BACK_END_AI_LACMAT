import pytest

from scripts.report_hirschberg_e0_control import clustered_interval


def test_subject_bootstrap_constant_difference_stays_constant():
    rows = [
        {'subject_id': subject, 'old_vector_error': 2.0,
         'new_vector_error': 3.5}
        for subject in ('a', 'b', 'c') for _ in range(2)
    ]
    result = clustered_interval(rows, 'vector_error', repetitions=100)
    assert result['new_minus_old_percentile_95'] == pytest.approx([1.5, 1.5])
    assert result['repetitions'] == 100


def test_subject_bootstrap_excludes_unmeasured_scale_and_is_reproducible():
    rows = [
        {'subject_id': 'a', 'old_normalized_vector_error': .2,
         'new_normalized_vector_error': .1},
        {'subject_id': 'a', 'old_normalized_vector_error': None,
         'new_normalized_vector_error': None},
        {'subject_id': 'b', 'old_normalized_vector_error': .2,
         'new_normalized_vector_error': .4},
    ]
    a = clustered_interval(rows, 'normalized_vector_error', repetitions=100)
    b = clustered_interval(rows, 'normalized_vector_error', repetitions=100)
    assert a == b
    assert a['new_minus_old_percentile_95'] == pytest.approx([-.1, .2])
