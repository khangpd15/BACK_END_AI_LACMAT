"""Audit doctor-confirmed clear images; optionally run frozen runtime and landmark ablation."""
import argparse
import copy
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.workspace_paths import resolve_workspace_path
from research.hirschberg_localization.validation_metrics import (
    classification_metrics, localization_errors, localization_summary,
    reliability, calibrated_evaluation)
from research.hirschberg_localization.validation_metrics import summarize

GROUPS = {'nor': 'normal', 'eso': 'esotropia', 'exo': 'exotropia'}


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inventory(root=ROOT):
    manifest = read(root/'hirschberg_review_all_v1/manifest.json')['items']
    by_sha = {r['sha256']: r for r in manifest}
    reviews = {r['image_id']: r for r in read(root/'hirschberg_review_all_v1/reviews.latest.json')}
    # Append-only review log is authoritative over the exported latest snapshot.
    for line in (root/'hirschberg_review_all_v1/reviews.jsonl').read_text(encoding='utf-8-sig').splitlines():
        if line.strip():
            r = json.loads(line); reviews[r['image_id']] = r
    runs = root/'research/hirschberg_localization/runs'
    cls_path = runs/'screening_eyelid_branch_20261011_v1/snapshot.json'
    cls_hashes = {r['sha256'] for r in read(cls_path)['records']}
    pupil_path = runs/'pupil_color_features_20261012_v1/snapshot.json'
    pupil_ids = {r['image_id'] for r in read(pupil_path)}
    exposed_ids = pupil_ids | {r['image_id'] for r in manifest if r['sha256'] in cls_hashes}
    exposed_subjects = {reviews[i]['subject_id'] for i in exposed_ids if i in reviews and reviews[i].get('subject_id')}
    rows, seen, duplicates = [], {}, []
    for group in ('nor', 'eso', 'exo', 'unk'):
        for path in sorted((root/'clear_images_20261010_strict'/group).rglob('*')):
            if not path.is_file() or path.suffix.lower() not in ('.png', '.jpg', '.jpeg', '.webp', '.bmp', '.tif', '.tiff'):
                continue
            digest = sha(path)
            if digest in seen:
                if seen[digest] != group:
                    raise ValueError('Conflicting ground-truth class for identical bytes: '+digest)
                duplicates.append(str(path.relative_to(root))); continue
            seen[digest] = group
            item = by_sha.get(digest, {})
            review = reviews.get(item.get('image_id'), {})
            if review.get('sha256') and review['sha256'] != digest:
                raise ValueError('Review SHA mismatch')
            subject = review.get('subject_id')
            evidence = []
            if digest in cls_hashes: evidence.append('classifier_train_sha256')
            if item.get('image_id') in pupil_ids: evidence.append('deployed_pupil_train_image_id')
            if subject and subject in exposed_subjects: evidence.append('train_subject_overlap')
            rows.append({'path': path.relative_to(root).as_posix(), 'sha256': digest,
                         'image_id': item.get('image_id'), 'truth': GROUPS.get(group), 'subject_id': subject,
                         'label_provenance': 'doctor_confirmed_dataset_per_owner_2026-10-15',
                         'review': review, 'training_exposed': True if evidence else None,
                         'exposure_evidence': evidence, 'exposure_audit_complete': False,
                         'independent_test_eligible': False})
    audit = {'unique_images': len(rows), 'duplicate_copies': duplicates,
             'class_counts': dict(Counter(r['truth'] or 'unknown' for r in rows)),
             'known_training_exposed': sum(r['training_exposed'] is True for r in rows),
             'exposure_unresolved': sum(r['training_exposed'] is None for r in rows),
             'independent_test_eligible': 0,
             'source_snapshots': {p.relative_to(root).as_posix(): sha(p) for p in (cls_path, pupil_path)},
             'calibration_status': 'BLOCKED_NO_VERIFIED_INDEPENDENT_CALIBRATION_AND_TEST',
             'reason': 'Known train exposure excludes independent test; absent overlap alone does not audit every upstream checkpoint or subject.',
             'ground_truth_scope': 'Class labels accepted from owner confirmation. Coordinate evaluation uses only reviewed visible points in stored source pixels; missing coordinates are not inferred.'}
    return rows, audit


def run_inference(rows, out, fixation='unknown', fixation_source=None):
    from PIL import Image, ImageStat
    from scripts import hirschberg_real_screening_page as page
    from research.hirschberg_localization.validation_metrics import valid_point
    page.STORE = out/'cases'; page.STORE.mkdir()
    engine = page.Engine()
    write(out/'model.json', engine.model_info)
    source_files = [Path(__file__), resolve_workspace_path(ROOT/'scripts/hirschberg_real_screening_page.py'),
                    resolve_workspace_path(ROOT/'research/hirschberg_localization/input_contract.py'),
                    resolve_workspace_path(ROOT/'research/hirschberg_localization/validation_metrics.py'),
                    resolve_workspace_path(ROOT/'data/reviews/hirschberg_review_all_v1/reviews.jsonl')]
    write(out/'protocol.json', {'source_sha256': {p.relative_to(ROOT).as_posix(): sha(p) for p in source_files},
                               'fixation': fixation,
                               'fixation_source': fixation_source,
                               'orientation': 'latest review when explicit; otherwise unknown',
                               'roi': 'runtime frozen SHA-matched detector crops where available; online detector otherwise',
                               'independent_evaluation': False, 'no_training': True,
                               'coordinate_reference': 'latest reviewed stored_source_pixels; visible targets only',
                               'ablation': 'replace only reviewed pupil/reflex; retain image, ROI, iris, eyelid and classifier; bypass capture/QC only in offline ablation'})
    metrics_rows, landmarks, ablations = [], [], []
    for index, row in enumerate(rows, 1):
        path = resolve_workspace_path(ROOT/row['path']); review = row['review']
        print(f'{index}/{len(rows)} {row["image_id"]}', flush=True)
        record = engine.process(path.read_bytes(), path.name, orientation=review.get('orientation', 'auto') if review.get('orientation') in ('mirrored', 'unmirrored') else 'auto',
                                kind='auto', fixation=fixation, fixation_source=fixation_source)
        result = {k: v for k, v in row.items() if k != 'review'}
        result.update(case_id=record['case_id'], prediction=record['screening'].get('class_proposal'),
                      gate_passed=record['screening']['status']=='HUMAN_REVIEW',
                      scores=record['screening'].get('uncalibrated_model_scores'),
                      input_reasons=record['input_contract']['reasons'],
                      reason=record['screening'].get('reason'))
        # Fixation comes from the explicit protocol argument, never from pixels or class labels.
        with Image.open(path) as raw:
            image = raw.convert('RGB')
            luminance = ImageStat.Stat(image.convert('L')).mean[0]
            conditions = {'input_kind': record['input_kind'], 'orientation': record['orientation'],
                          'brightness_bin': 'dark' if luminance < 70 else 'bright' if luminance > 180 else 'mid',
                          'glasses': review.get('glasses', 'unknown'), 'camera': review.get('camera', 'unknown'),
                          'fixation': fixation, 'fixation_source': fixation_source}
            reference_ok = review.get('decision') == 'reviewed' and review.get('coordinate_space') == 'stored_source_pixels'
            if reference_ok:
                errors = localization_errors(record, review, conditions)
                landmarks.extend({**e, 'sha256': row['sha256'], 'subject_id': row['subject_id']} for e in errors)
                eligible = all(review.get('eyes', {}).get(s, {}).get('visibility', {}).get(k) == 'visible'
                               and valid_point(review['eyes'][s].get(k)) for s in ('image_left', 'image_right') for k in ('pupil', 'reflex'))
                if eligible and all(record['eyes'][s].get('bbox') for s in ('image_left', 'image_right')) and row['truth']:
                    # Offline paired intervention only. Identical image/crops/iris/eyelid/model.
                    original = engine.classify(image, record)
                    oracle = copy.deepcopy(record)
                    for s in ('image_left', 'image_right'):
                        for k in ('pupil', 'reflex'):
                            oracle['eyes'][s][k] = review['eyes'][s][k]
                    corrected = engine.classify(image, oracle)
                    ablations.append({'sha256': row['sha256'], 'truth': row['truth'],
                                      'predicted_landmarks': original.get('class_proposal'),
                                      'reviewed_landmarks': corrected.get('class_proposal'),
                                      'original_scores': original.get('uncalibrated_model_scores'),
                                      'reviewed_scores': corrected.get('uncalibrated_model_scores'),
                                      'scope': 'offline_classifier_only_capture_QC_bypassed_both_arms_not_runtime'})
        metrics_rows.append(result)
        write(out/'predictions.json', metrics_rows)
        write(out/'landmark_errors.json', landmarks)
        write(out/'ablation_rows.json', ablations)
    summary = {'scope': 'development_audit_not_independent_performance',
               'operational': classification_metrics([r for r in metrics_rows if r['truth']]),
               'operational_reliability': reliability([r for r in metrics_rows if r['truth']]),
               'abstention_reasons': dict(Counter(r['reason'] for r in metrics_rows)),
               'localization': localization_summary(landmarks),
               'ablation': {'paired_n': len(ablations),
                            'predicted_landmarks': classification_metrics(ablations, 'predicted_landmarks'),
                            'reviewed_landmarks': classification_metrics(ablations, 'reviewed_landmarks'),
                            **ablation_effect(ablations),
                            'scope': 'isolates replacing pupil/reflex only; not total ROI/iris error; no runtime gates or clinical claim'},
               'fixation_attestation': {'status': fixation, 'source': fixation_source},
               'calibration_status': 'NOT_FITTED_TRAINING_EXPOSURE', 'runtime_promoted': False}
    write(out/'summary.json', summary)
    return summary


def ablation_effect(rows):
    gaps = [max(abs(r['original_scores'][k]-r['reviewed_scores'][k]) for k in r['original_scores'])
            for r in rows if r['original_scores'] and r['reviewed_scores']]
    return {'class_changed': sum(r['predicted_landmarks'] != r['reviewed_landmarks'] for r in rows),
            'max_absolute_score_change': summarize(gaps),
            'wrong_to_correct': sum(r['predicted_landmarks'] != r['truth'] and r['reviewed_landmarks'] == r['truth'] for r in rows),
            'correct_to_wrong': sum(r['predicted_landmarks'] == r['truth'] and r['reviewed_landmarks'] != r['truth'] for r in rows)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--run-inference', action='store_true')
    ap.add_argument('--calibration-json', type=Path)
    ap.add_argument('--test-json', type=Path)
    ap.add_argument('--threshold', type=float, default=.7)
    ap.add_argument('--fixation', choices=('unknown', 'confirmed', 'offaxis'), default='unknown')
    ap.add_argument('--fixation-source')
    args = ap.parse_args()
    if bool(args.calibration_json) != bool(args.test_json):
        ap.error('Supply both calibration and test JSON')
    if args.fixation == 'confirmed' and not args.fixation_source:
        ap.error('--fixation confirmed requires --fixation-source')
    out = args.output.resolve(); out.mkdir(parents=True, exist_ok=False)
    rows, audit = inventory()
    write(out/'ground_truth_manifest.json', rows); write(out/'audit.json', audit)
    summary = run_inference(rows, out, args.fixation, args.fixation_source) if args.run_inference else None
    if args.calibration_json:
        result = calibrated_evaluation(read(args.calibration_json), read(args.test_json),
                                       training_hashes=[r['sha256'] for r in rows if r['training_exposed']],
                                       training_subjects=[r['subject_id'] for r in rows if r['training_exposed'] and r['subject_id']],
                                       threshold=args.threshold)
        write(out/'calibration.json', result)
    unchanged = all(sha(resolve_workspace_path(ROOT/r['path'])) == r['sha256'] for r in rows)
    write(out/'completion.json', {'complete': True, 'source_images_unchanged': unchanged,
                                  'inference_run': bool(summary), 'runtime_promoted': False})
    if not unchanged:
        raise RuntimeError('Source images changed during audit')
    print(json.dumps(audit, ensure_ascii=True), flush=True)


if __name__ == '__main__':
    main()
