import json
import pytest
from scripts.hirschberg_label_only_pilot import freeze_changes,decision,QC,PRIOR


def test_final_candidate_has_exact_train_changes_and_keeps_jak_and_validation():
    old=json.loads((PRIOR/'development_snapshot.json').read_text());new=json.loads((QC/'candidate_development_snapshot.json').read_text(encoding='utf-8'))
    changes=freeze_changes(old,new)
    assert len(changes)==14 and all('unknow_jak.png' not in c['image'] for c in changes)
    new[0]['points']['od_reflex']={'xy':[1.,2.],'visibility':'visible'}
    with pytest.raises(AssertionError):freeze_changes(old,new)


def test_prespecified_CI_rule_does_not_promote_noisy_or_worse_estimates():
    assert decision({'mean_delta':-.01,'bootstrap95':[-.03,.01]})=='no_improvement_CI_contains_zero'
    assert decision({'mean_delta':.01,'bootstrap95':[.005,.02]})=='no_improvement_point_estimate_worse_or_equal'
    assert decision({'mean_delta':-.02,'bootstrap95':[-.03,-.01]})=='exploratory_improvement_no_promotion'
    assert decision({'mean_delta':-.01,'bootstrap95':[-.03,0.]})=='no_improvement_CI_contains_zero'
