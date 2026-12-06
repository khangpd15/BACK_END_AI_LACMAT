"""Audit all 618 manifest records; never edit or delete source labels/images."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.workspace_paths import resolve_workspace_path
from research.hirschberg_localization.data_quality import QC, SIDES, audit_eye


def read(path): return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path, obj): Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')


def audit_legacy(manifest):
    """Audit retained older point schemas separately; never merge into current GT."""
    results=[]
    for item in manifest['items']:
        for index,old in enumerate(item.get('old_annotations', [])):
            record=dict(image_id=item['image_id'],legacy_index=index,eyes={},authoritative_for_training=False,
                        class_label=old.get('class_label'),coordinate_space=old.get('coordinate_space'))
            if old.get('coordinate_space')!='stored_source_pixels' or not isinstance(old.get('points'),dict):
                record['status']='UNSUPPORTED_SCHEMA_REVIEW';results.append(record);continue
            for side in ('od','os'):
                pupil=old['points'].get(side+'_pupil',{});reflex=old['points'].get(side+'_reflex',{})
                edges=old.get('iris_endpoints',{});left=edges.get(side+'_iris_left');right=edges.get(side+'_iris_right')
                from research.hirschberg_localization.data_quality import point
                center=[(left[0]+right[0])/2,(left[1]+right[1])/2] if point(left) and point(right) else None
                eye=dict(pupil=pupil.get('xy'),reflex=reflex.get('xy'),iris_center=center,iris_left=left,iris_right=right,
                    iris_radius_px=old.get('iris_radius_px',{}).get(side),
                    visibility=dict(pupil=pupil.get('visibility'),reflex=reflex.get('visibility')),
                    iris_scale_valid=old.get('scale_valid',{}).get(side),main_reflex_status=old.get('reflex_status',{}).get(side))
                record['eyes'][side]=audit_eye(eye,item['width'],item['height'])
            record['iris_center_source']='horizontal_endpoint_midpoint_if_available; not pupil'
            results.append(record)
    return results


def audit(manifest_path, reviews_path, output):
    manifest, reviews = read(manifest_path), read(reviews_path)
    items = manifest['items']
    if len({i['image_id'] for i in items}) != len(items): raise ValueError('Duplicate manifest IDs')
    if len({i['image_id'] for i in reviews}) != len(reviews): raise ValueError('Duplicate reviews: consolidate explicitly first')
    unknown = set(r['image_id'] for r in reviews) - set(i['image_id'] for i in items)
    if unknown: raise ValueError(f'Reviews missing from manifest: {unknown}')
    output.mkdir(parents=True, exist_ok=False)
    by_id = {r['image_id']: r for r in reviews}
    paths = {Path(manifest_path).resolve(), Path(reviews_path).resolve()}
    paths.update((resolve_workspace_path(ROOT/p)).resolve() for i in items for p in i['source_paths'] if (resolve_workspace_path(ROOT/p)).is_file())
    before = {str(p): digest(p) for p in sorted(paths)}
    write(output/'protected_before.json', before)
    write(output/'config.json', {**QC, 'radius_definition':'half horizontal iris endpoint distance',
          'outside_circle':'relative to iris_center, NOT pupil', 'deletion':False,
          'missing_aperture':'manual_review, never guessed', 'thresholds_are_unvalidated':True})
    records, usable = [], []
    for item in items:
        key = item['image_id']; review = by_id.get(key)
        rec = dict(image_id=key, class_label=review.get('group') if review else item.get('group'),
                   source_paths=item['source_paths'], subject_id=review.get('subject_id') if review else item.get('subject_id'),
                   flags=[], missing=[], eyes={}, source_sha256=item['sha256'])
        existing = [resolve_workspace_path(ROOT/p) for p in item['source_paths'] if (resolve_workspace_path(ROOT/p)).is_file()]
        if not existing: rec['missing'].append('source_missing')
        if len(existing) < len(item['source_paths']): rec['missing'].append('some_source_copies_missing')
        for p in existing:
            if before[str(p.resolve())] != item['sha256']: rec['flags'].append('source_hash_mismatch:' + str(p))
        width, height = item['width'], item['height']
        if existing:
            try:
                with Image.open(existing[0]) as im:
                    im.load()
                    if im.size != (width,height): rec['flags'].append('source_dimensions_mismatch')
            except (OSError, ValueError): rec['flags'].append('unreadable_source_image')
        if item.get('source_label_conflict'): rec['flags'].append('source_class_conflict_review')
        if review is None or review.get('decision') != 'reviewed':
            rec['missing'].append('no_completed_human_review')
            rec['legacy_annotation_count'] = len(item.get('old_annotations', []))
        else:
            if review.get('sha256') != item['sha256']: rec['flags'].append('review_source_hash_mismatch')
            if review.get('coordinate_space') != 'stored_source_pixels': rec['flags'].append('unsupported_coordinate_space')
            if review.get('orientation') not in ('mirrored','unmirrored'): rec['missing'].append('orientation_unverified')
            if not review.get('subject_id'): rec['missing'].append('subject_id_missing')
            if review.get('group') not in ('normal','eso','exo'): rec['missing'].append('unsupported_or_unknown_class')
            radii = []
            for side in SIDES:
                q = audit_eye(review.get('eyes', {}).get(side, {}), width, height)
                rec['eyes'][side] = q
                rec['flags'].extend(side+':'+f for f in q['flags'])
                rec['missing'].extend(side+':'+f for f in q['missing'])
                radii.append(q['measurements'].get('iris_radius_px'))
            if all(r is not None for r in radii):
                delta = abs(radii[0]-radii[1])/max(radii)
                rec['radius_asymmetry_over_max'] = delta
                if delta > QC['radius_asymmetry_limit']: rec['flags'].append('bilateral_radius_asymmetry_above_15pct')
        rec['status'] = 'FLAGGED_REVIEW' if rec['flags'] else 'INSUFFICIENT_QC' if rec['missing'] else 'QC_PASS_CANDIDATE'
        rec['classifier_candidate_eligible'] = rec['status'] == 'QC_PASS_CANDIDATE'
        if rec['classifier_candidate_eligible']:
            usable.append({**review, 'source_path':str(existing[0].relative_to(ROOT)),
                           'identity_verified':False, 'split':'UNASSIGNED', 'training_eligible':False})
        records.append(rec)
    write(output/'audit.json', records)
    write(output/'legacy_labels_audit.json', audit_legacy(manifest))
    write(output/'candidate_labels.json', usable)
    write(output/'review_queue.json', [r for r in records if not r['classifier_candidate_eligible']])
    # Original split metadata can be contaminated; never infer independent splits here.
    write(output/'split_plan_template.json', {'identity_verified':False, 'upstream_holdout_verified':False,
          'assignments':{r['image_id']:{'subject_id':r['subject_id'], 'split':'UNASSIGNED'} for r in usable}})
    after = {str(p): digest(p) if p.is_file() else None for p in sorted(paths)}
    write(output/'protected_after.json', after)
    changed = [p for p in before if before[p] != after[p]]
    counts = Counter(r['status'] for r in records)
    reasons = Counter(f for r in records for f in r['flags']+r['missing'])
    summary = dict(images=len(items), reviewed=len(reviews), statuses=dict(counts), reasons=dict(reasons),
                   protected_files=len(before), protected_changes=changed,
                   deleted=0, clinical_label_error_proven=False,
                   config_sha256=digest(output/'config.json'), candidate_sha256=digest(output/'candidate_labels.json'))
    write(output/'completion.json', summary)
    table = '\n'.join(f'| {reason} | {n} |' for reason,n in reasons.most_common())
    strata = Counter((r['class_label'],r['status']) for r in records)
    (output/'REPORT.md').write_text('# Hirschberg label audit\n\n'
        f'{len(items)} manifest images; {len(reviews)} current human reviews. Status counts: {dict(counts)}.\n\n'
        'Threshold violations are review flags, not proof of annotation error or absence of strabismus. '
        'No images, original annotations, or difficult cases were deleted. All failures remain in audit.json/review_queue.json. '
        'Only current reviewed labels are authoritative candidates; unreviewed legacy labels remain preserved and are not promoted. '
        'Missing eyelid contours cannot establish whether pupil touches eyelashes. Geometric circles do not prove visible iris segmentation.\n\n'
        '| Reason (non-exclusive) | Images |\n|---|---:|\n'+table+'\n\n'
        'Class/status counts: `'+str(dict(strata))+'`.\n\n'
        f'Protected files: {len(before)}; changed: {len(changed)}. '
        'Split template is deliberately unassigned: names are not verified identities and prior model training exposed some historic holdouts. '
        'QC_PASS is not automatic training authorization. No classifier was trained or deployed.\n', encoding='utf-8')
    if changed: raise RuntimeError('Protected files changed; see completion.json')
    print(json.dumps({k:v for k,v in summary.items() if k != 'reasons'}))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, default=resolve_workspace_path(ROOT/'data/reviews/hirschberg_review_all_v1/manifest.json'))
    p.add_argument('--reviews', type=Path, default=resolve_workspace_path(ROOT/'data/reviews/hirschberg_review_all_v1/reviews.latest.json'))
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args(); audit(a.manifest,a.reviews,a.out)
