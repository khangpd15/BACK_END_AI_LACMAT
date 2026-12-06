import math
import pytest
from scripts.validate_independent_cohort import validate_record, log_probabilities, hamming


def valid():
    return {'cohort_role':'calibration','image_path':'x.jpg','sha256':'a'*64,'subject_id':'S1',
            'capture':{'orientation':'unmirrored','fixation':'confirmed','captured_at':'2026-10-15T00:00:00Z','device_id':'D1'},
            'ground_truth':{'class_label':'normal','reviewer_id':'R1','reviewed_at':'2026-10-15T00:00:00Z','clinical_reference':'C1','label_source':'doctor'},
            'exposure_audit':{'performed_by':'A1','performed_at':'2026-10-15T00:00:00Z','compared_sources':['snapshot.json'],
                              'exact_hash_clear':True,'subject_clear':True,'near_duplicate_clear':True},
            'model_output':None}


def test_valid_record_and_gate_fail_score_contract():
    row=valid();assert validate_record(row,'calibration')==[]
    row['model_output']={'status':'INCONCLUSIVE','classifier_called':False,'scores':{'normal':1,'esotropia':0,'exotropia':0}}
    assert 'gate_fail_must_have_null_scores' in validate_record(row,'calibration')


def test_log_probability_handles_zero_without_calling_it_original_logits():
    values=log_probabilities({'normal':1.,'esotropia':0.,'exotropia':0.})
    assert all(math.isfinite(v) for v in values.values()) and values['normal']>values['esotropia']
    with pytest.raises(ValueError):log_probabilities({'normal':.8,'esotropia':.1,'exotropia':.2})


def test_hamming_distance():
    assert hamming('0','0')==0 and hamming('0','f')==4
