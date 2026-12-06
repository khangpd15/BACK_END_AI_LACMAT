import pytest
from scripts.compare_screening_models import metrics


def test_abstention_is_separate_from_normal_and_accuracy_denominator():
    rows=[{'truth':'normal','B':{'class_proposal':None}},
          {'truth':'normal','B':{'class_proposal':'normal'}},
          {'truth':'esotropia','B':{'class_proposal':'normal'}}]
    m=metrics(rows,'B')
    assert m['total']==3 and m['classified']==2 and m['inconclusive']==1
    assert m['coverage']==pytest.approx(2/3)
    assert m['conditional_accuracy']==.5
    assert m['confusion_rows_true_columns_predicted_plus_abstain'][0]==[1,0,0,1]


def test_all_abstained_is_not_zero_error_accuracy():
    m=metrics([{'truth':'exotropia','A':{'class_proposal':None}}],'A')
    assert m['conditional_accuracy'] is None and m['macro_f1_classified'] is None
    assert m['coverage']==0 and m['inconclusive']==1
