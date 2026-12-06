import copy
import pytest
from research.hirschberg_localization.input_contract import validate_input, anatomical_sides, human_review_only
from research.hirschberg_localization.validation_metrics import (
    classification_metrics, localization_errors, localization_summary,
    calibrated_evaluation, assert_independent, reliability)


def record():
    return {'width': 100, 'height': 50, 'orientation': 'unmirrored', 'eyes': {
        'image_left': {'bbox': [0, 0, 45, 50], 'pupil': [20, 20], 'reflex': [21, 20]},
        'image_right': {'bbox': [55, 0, 100, 50], 'pupil': [70, 20], 'reflex': [69, 20]}}}


def test_input_blocks_missing_occluded_nonfinite_and_exif():
    r = record()
    assert validate_input(r)['eligible']
    r['eyes']['image_left']['raw_predictions'] = {'pupil': {'visibility': 'occluded'}}
    assert not validate_input(r)['eligible']
    r = record(); r['eyes']['image_left']['bbox'] = None
    assert not validate_input(r)['eligible']
    r = record(); r['eyes']['image_left']['reflex'] = [float('nan'), 1]
    assert not validate_input(r)['eligible']
    r = record(); r['exif_orientation'] = 6
    assert not validate_input(r)['eligible']
    r = record(); r['detected_faces'] = 2
    assert not validate_input(r)['eligible']


def test_laterality_never_inferred_without_orientation():
    assert anatomical_sides('auto') == {'image_left': None, 'image_right': None}
    assert anatomical_sides('mirrored')['image_left'] == 'OS'
    r = record(); r['orientation'] = 'unknown'
    assert not validate_input(r)['eligible']
    r = record(); r['eyes']['image_left'], r['eyes']['image_right'] = r['eyes']['image_right'], r['eyes']['image_left']
    assert not validate_input(r)['eligible']


def test_human_review_cannot_become_diagnosis():
    r = human_review_only({'status': 'PREDICTED', 'clinical_diagnosis': 'normal'})
    assert r['status'] == 'HUMAN_REVIEW' and r['clinical_diagnosis'] is None
    assert human_review_only({'status': 'INCONCLUSIVE'})['status'] == 'INCONCLUSIVE'


def test_abstention_denominators_and_binary_sensitivity():
    rows = [{'truth': 'normal', 'prediction': 'normal'}, {'truth': 'normal', 'prediction': None},
            {'truth': 'esotropia', 'prediction': 'exotropia'}, {'truth': 'exotropia', 'prediction': None}]
    m = classification_metrics(rows)
    assert m['coverage'] == .5 and m['selective_accuracy'] == .5
    assert m['binary_strabismus']['sensitivity_classified'] == 1
    assert m['binary_strabismus']['detected_fraction_all_positive'] == .5
    assert m['binary_strabismus']['correct_normal_fraction_all_negative'] == .5
    assert classification_metrics([])['coverage'] is None


def test_localization_uses_reference_scale_and_counts_missing():
    gt = record()
    for eye in gt['eyes'].values():
        eye.update(iris_left=[0, 0], iris_right=[10, 0], visibility={'pupil': 'visible', 'reflex': 'visible'})
    pred = copy.deepcopy(gt)
    pred['eyes']['image_left']['pupil'] = [23, 24]
    pred['eyes']['image_left']['iris_right'] = [100, 0]
    pred['eyes']['image_right']['reflex'] = None
    rows = localization_errors(pred, gt, {'glasses': 'unknown'})
    first = rows[0]
    assert first['error_px'] == 5 and first['error_over_iris_diameter'] == .5
    summary = localization_summary(rows)['all']
    assert summary['missed_visible'] == 1 and summary['error_px']['n'] == 3


def cohort(prefix):
    classes = ('normal', 'esotropia', 'exotropia')
    return [{'sha256': prefix+str(i), 'subject_id': prefix+str(i), 'truth': c,
             'scores': {k: .8 if k == c else .1 for k in classes}, 'gate_passed': True,
             'training_exposed': False, 'exposure_audit_complete': True} for i, c in enumerate(classes)]


def test_calibration_rejects_training_and_subject_leakage():
    cal, test = cohort('cal'), cohort('test')
    with pytest.raises(ValueError): assert_independent(cal, test, ['cal0'], [])
    test[0]['subject_id'] = cal[0]['subject_id']
    with pytest.raises(ValueError): assert_independent(cal, test, [], [])
    test = cohort('test'); test[0]['training_exposed'] = None
    with pytest.raises(ValueError): assert_independent(cal, test, [], [])


def test_test_labels_cannot_change_temperature_and_gates_remain():
    cal, test = cohort('cal'), cohort('test')
    a = calibrated_evaluation(cal, test)
    test[0]['truth'] = 'exotropia'; test[1]['gate_passed'] = False
    b = calibrated_evaluation(cal, test)
    assert a['temperature'] == b['temperature']
    assert b['test']['inconclusive'] == 1
    assert b['runtime_promoted'] is False and b['output_policy'] == 'HUMAN_REVIEW'


def test_reliability_rejects_nonprobability_scores():
    rows = cohort('x'); rows[0]['scores']['normal'] = float('nan')
    with pytest.raises(ValueError): reliability(rows)
    assert reliability([])['nll'] is None


def test_runtime_input_rejection_never_calls_classifier():
    from scripts.hirschberg_real_screening_page import screen_with_guards
    r = record(); r['orientation'] = 'unknown'; r['input_contract'] = validate_input(r)
    def forbidden():
        raise AssertionError('Classifier must not run')
    result = screen_with_guards(forbidden, r, 'unknown', 'confirmed')
    assert result['status'] == 'INCONCLUSIVE' and result['classifier_called'] is False


def test_service_detected_pair_returns_review_only(monkeypatch):
    import numpy as np
    from app.services import hirschberg_ai_service as service
    from research.hirschberg_localization import automatic_upload
    class Faces:
        def empty(self): return False
        def detectMultiScale(self, *args, **kwargs): return []
    class Classifier:
        def predict_proba(self, features): return np.array([[.9, .05, .05]])
    monkeypatch.setattr(service.cv2, 'CascadeClassifier', lambda *args: Faces())
    monkeypatch.setattr(automatic_upload, 'paired_eye_rois', lambda image: (
        {'image_left': [0, 0, 40, 50], 'image_right': [60, 0, 100, 50]}, {}))
    monkeypatch.setattr(service, '_get_model_and_onnx', lambda: (
        {'pipeline': Classifier(), 'classes': ['normal', 'esotropia', 'exotropia']}, object()))
    monkeypatch.setattr(service, '_features_for_bundle', lambda *args: np.zeros((1, 73)))
    r = service.predict_hirschberg(np.zeros((50, 100, 3), dtype=np.uint8), orientation='unmirrored', fixation='confirmed')
    assert r['status'] == 'HUMAN_REVIEW' and r['clinical_diagnosis'] is None
    assert r['class_proposal'] == 'normal' and r['calibrated_probabilities'] is False


def test_service_unknown_fixation_does_not_load_model(monkeypatch):
    import numpy as np
    from app.services import hirschberg_ai_service as service
    def forbidden(): raise AssertionError('No model loading before capture validation')
    monkeypatch.setattr(service, '_get_model_and_onnx', forbidden)
    r = service.predict_hirschberg(np.zeros((50, 100, 3), dtype=np.uint8), orientation='unmirrored')
    assert r['reason'] == 'FIXATION_UNVERIFIED' and not r['classifier_called']
