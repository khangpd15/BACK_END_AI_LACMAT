"""Offline metrics. Abstentions remain in denominators and missingness is explicit."""
import math
from collections import defaultdict
import numpy as np

CLASSES = ('normal', 'esotropia', 'exotropia')


def ratio(a, b):
    return a / b if b else None


def classification_metrics(rows, field='prediction'):
    matrix = np.zeros((3, 4), dtype=int)
    for row in rows:
        predicted = row.get(field)
        matrix[CLASSES.index(row['truth']), CLASSES.index(predicted) if predicted in CLASSES else 3] += 1
    m = matrix[:, :3]
    accepted, total = int(m.sum()), int(matrix.sum())
    per_class = {}
    for i, name in enumerate(CLASSES):
        tp = int(m[i, i]); positives = int(matrix[i].sum())
        fp = int(m[:, i].sum()) - tp
        negative_accepted = accepted - int(m[i].sum())
        negatives = total - positives
        tn = negative_accepted - fp
        per_class[name] = {
            'sensitivity_classified': ratio(tp, int(m[i].sum())),
            'specificity_classified': ratio(tn, negative_accepted),
            'correct_positive_fraction_all': ratio(tp, positives),
            'correct_negative_fraction_all': ratio(tn, negatives),
            'abstention_rate': ratio(int(matrix[i, 3]), positives), 'support': positives}
    # Binary strabismus sensitivity counts eso<->exo confusion as detected disease.
    positive_accepted = int(m[1:, :].sum()); negative_accepted = int(m[0].sum())
    return {'n': total, 'classified': accepted, 'inconclusive': total-accepted,
            'coverage': ratio(accepted, total), 'abstention_rate': ratio(total-accepted, total),
            'selective_accuracy': ratio(int(np.trace(m)), accepted),
            'confusion_matrix': matrix.tolist(), 'rows': list(CLASSES), 'columns': [*CLASSES, 'INCONCLUSIVE'],
            'per_class': per_class,
            'binary_strabismus': {'sensitivity_classified': ratio(int(m[1:, 1:].sum()), positive_accepted),
                                  'specificity_classified': ratio(int(m[0, 0]), negative_accepted),
                                  'detected_fraction_all_positive': ratio(int(m[1:, 1:].sum()), int(matrix[1:].sum())),
                                  'correct_normal_fraction_all_negative': ratio(int(m[0, 0]), int(matrix[0].sum()))}}


def summarize(values):
    a = np.asarray(values, dtype=float)
    return {'n': len(a), 'mean': float(a.mean()) if len(a) else None,
            'median': float(np.median(a)) if len(a) else None,
            'p95': float(np.percentile(a, 95)) if len(a) else None}


def valid_point(p):
    return isinstance(p, (list, tuple)) and len(p) == 2 and all(isinstance(x, (int, float)) and math.isfinite(x) for x in p)


def localization_errors(predicted, reference, conditions=None):
    rows = []
    for side in ('image_left', 'image_right'):
        gt = reference.get('eyes', {}).get(side, {})
        pred = predicted.get('eyes', {}).get(side, {})
        scale = math.dist(gt['iris_left'], gt['iris_right']) if valid_point(gt.get('iris_left')) and valid_point(gt.get('iris_right')) else None
        for kind in ('pupil', 'reflex'):
            visibility = gt.get('visibility', {}).get(kind, 'unknown')
            target, point = gt.get(kind), pred.get(kind)
            eligible = visibility == 'visible' and valid_point(target)
            error = math.dist(target, point) if eligible and valid_point(point) else None
            rows.append({'side': side, 'point': kind, 'reference_visible': eligible,
                         'reference_visibility': visibility, 'prediction_available': valid_point(point),
                         'error_px': error, 'error_over_iris_diameter': error/scale if error is not None and scale and scale > 0 else None,
                         'conditions': conditions or {}})
    return rows


def localization_summary(rows):
    groups = defaultdict(list)
    for row in rows:
        groups['all'].append(row)
        groups[row['side'] + '/' + row['point']].append(row)
        for key, value in row['conditions'].items():
            groups[f'{key}={value}/{row["point"]}'].append(row)
    return {key: {'targets': len(items), 'visible_reference': sum(r['reference_visible'] for r in items),
                  'missed_visible': sum(r['reference_visible'] and not r['prediction_available'] for r in items),
                  'predicted_on_nonvisible_reference': sum(r['reference_visibility'] in ('occluded', 'not_visible') and r['prediction_available'] for r in items),
                  'error_px': summarize([r['error_px'] for r in items if r['error_px'] is not None]),
                  'error_over_iris_diameter': summarize([r['error_over_iris_diameter'] for r in items if r['error_over_iris_diameter'] is not None])}
            for key, items in groups.items()}


def probabilities(scores, temperature=1.):
    p = np.array([scores[c] for c in CLASSES], dtype=float)
    if not np.isfinite(p).all() or (p < 0).any() or not np.isclose(p.sum(), 1., atol=1e-4) or temperature <= 0:
        raise ValueError('Expected finite normalized class scores and positive temperature')
    z = np.log(np.clip(p, 1e-12, 1)) / temperature
    p = np.exp(z-z.max())
    return p / p.sum()


def reliability(rows, temperature=1.):
    eligible = [r for r in rows if r.get('scores') is not None]
    if not eligible:
        return {'n': 0, 'nll': None, 'brier': None, 'ece_10_bins': None}
    p = np.stack([probabilities(r['scores'], temperature) for r in eligible])
    y = np.array([CLASSES.index(r['truth']) for r in eligible])
    confidence = p.max(1); correct = p.argmax(1) == y
    bins = []
    for i in range(10):
        mask = (confidence >= i/10) & ((confidence < (i+1)/10) if i < 9 else (confidence <= 1))
        bins.append({'lower': i/10, 'upper': (i+1)/10, 'n': int(mask.sum()),
                     'confidence': float(confidence[mask].mean()) if mask.any() else None,
                     'accuracy': float(correct[mask].mean()) if mask.any() else None})
    return {'n': len(y), 'nll': float(-np.log(p[np.arange(len(y)), y].clip(1e-12)).mean()),
            'brier': float(((p-np.eye(3)[y])**2).sum(1).mean()),
            'ece_10_bins': sum(b['n']/len(y)*abs(b['confidence']-b['accuracy']) for b in bins if b['n']), 'bins': bins}


def assert_independent(calibration, test, training_hashes, training_subjects):
    """Require explicit exposure audit; a random split of old training data is invalid."""
    if not calibration or not test:
        raise ValueError('Independent calibration and test cohorts are required')
    for cohort in (calibration, test):
        if any(not r.get('subject_id') or r.get('exposure_audit_complete') is not True or r.get('training_exposed') is not False for r in cohort):
            raise ValueError('Missing subject identity or complete model exposure audit')
        hashes = [r['sha256'] for r in cohort]
        if len(set(hashes)) != len(hashes):
            raise ValueError('Duplicate images in cohort')
        if set(hashes) & set(training_hashes) or {r['subject_id'] for r in cohort} & set(training_subjects):
            raise ValueError('Training leakage')
    if {r['sha256'] for r in calibration} & {r['sha256'] for r in test} or {r['subject_id'] for r in calibration} & {r['subject_id'] for r in test}:
        raise ValueError('Calibration/test leakage')


def calibrated_evaluation(calibration, test, training_hashes=(), training_subjects=(), threshold=.7):
    assert_independent(calibration, test, training_hashes, training_subjects)
    if {r['truth'] for r in calibration if r.get('scores')} != set(CLASSES):
        raise ValueError('Calibration needs scored examples of every class')
    if not 0 <= threshold <= 1:
        raise ValueError('Threshold must be in [0,1]')
    # Fixed grid, selected only on calibration NLL; test never selects parameters.
    temperature = min(np.exp(np.linspace(np.log(.1), np.log(10), 201)), key=lambda t: reliability(calibration, t)['nll'])
    def at_threshold(cutoff):
        evaluated = []
        for row in test:
            p = probabilities(row['scores'], temperature) if row.get('scores') else None
            pred = CLASSES[int(p.argmax())] if p is not None and row.get('gate_passed') is True and p.max() >= cutoff else None
            evaluated.append({**row, 'prediction': pred})
        return classification_metrics(evaluated)
    return {'temperature': float(temperature), 'threshold': threshold, 'selection': 'calibration NLL only; threshold prespecified',
            'raw_reliability': reliability(test), 'calibrated_reliability': reliability(test, temperature),
            'test': at_threshold(threshold),
            'coverage_risk_curve_descriptive_only': [{'threshold': t, **at_threshold(t)} for t in (0., .5, .6, .7, .8, .9, .95)],
            'runtime_promoted': False, 'output_policy': 'HUMAN_REVIEW'}
