import pytest
from scripts.hirschberg_sampling_replication import source_plan, SEEDS, CASES
from scripts.report_hirschberg_sampling_replication import independent_exposure, seed_summary, METRICS


def test_independent_plans_match_both_seeds_and_samplers():
    # Non-contiguous source indices: do not infer source from names/order.
    added = list(range(0, 100, 2))
    for seed in SEEDS:
        for case in CASES:
            assert independent_exposure(case, added, seed) == source_plan(case, added, seed)[0]


def test_exploratory_seed_excluded_from_replication_summary():
    results = [{'seed': seed, 'deltas': {key: value for key in METRICS}}
               for seed, value in ((42, -100), (7, -2), (2026, 4))]
    output = seed_summary(results, SEEDS)
    for key in METRICS:
        assert output[key]['mean_delta'] == 1
        assert output[key]['improved_seeds'] == 1
        assert output[key]['sample_sd_delta'] == pytest.approx(18**.5)


def test_summary_rejects_missing_seed_or_duplicate_seed():
    results = [{'seed': 7, 'deltas': {key: 0 for key in METRICS}}]
    with pytest.raises(AssertionError):
        seed_summary(results, SEEDS)
    with pytest.raises(AssertionError):
        seed_summary(results, [7, 7])
