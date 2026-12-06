import hashlib
import json
from scripts.hirschberg_sampling_replication import source_plan, sampler, SEEDS, CASES


def test_prespecified_seeds_have_matched_budget_and_full_coverage():
    added = list(range(218, 268))
    for seed in SEEDS:
        for case in CASES:
            plan, states = source_plan(case, added, seed)
            assert sum(plan['counts']) == 8960
            assert min(plan['counts']) > 0
            assert states[1120]['seen'] == 8960
            assert plan['source_counts']['added'] == sum(plan['counts'][218:])
            if case == 'cap10':
                assert plan['source_counts'] == {'original': 8064, 'added': 896}


def test_all_milestone_states_reproduce_next_batches():
    added = list(range(218, 268))
    for seed in SEEDS:
        for case in CASES:
            _, states = source_plan(case, added, seed)
            reference = sampler(case, added, seed)
            for step in range(1, 1121):
                reference.take(8)
                if step in states:
                    restored = sampler(case, added, 0)
                    restored.restore(states[step])
                    other = sampler(case, added, 0)
                    other.restore(reference.state())
                    assert [restored.take(8) for _ in range(20)] == [other.take(8) for _ in range(20)]


def test_different_seeds_change_schedule_not_budget():
    added = list(range(218, 268))
    for case in CASES:
        plans = [source_plan(case, added, seed)[0] for seed in SEEDS]
        assert plans[0]['stream_sha256'] != plans[1]['stream_sha256']
        for seed, plan in zip(SEEDS, plans):
            reference = sampler(case, added, seed)
            digest = hashlib.sha256()
            for _ in range(1120):
                digest.update(json.dumps(reference.take(8)).encode())
            assert digest.hexdigest() == plan['stream_sha256']
