"""Validate calibration/test manifests against known training exposure and each other."""
from app.workspace_paths import resolve_workspace_path
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
KNOWN_SNAPSHOTS=(
    resolve_workspace_path(ROOT/'research/hirschberg_localization/runs/pupil_color_features_20261012_v1/snapshot.json'),
    resolve_workspace_path(ROOT/'research/hirschberg_localization/runs/iris_four_reviewed_20261011_v1/snapshot.json'),
    resolve_workspace_path(ROOT/'research/hirschberg_localization/runs/screening_eyelid_branch_20261011_v1/snapshot.json'))
CLASSES=('normal','esotropia','exotropia')


def sha256(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def dhash(path):
    with Image.open(path) as image:
        gray=image.convert('L').resize((9,8),Image.Resampling.LANCZOS)
    pixels=list(gray.getdata());bits=0
    for y in range(8):
        for x in range(8):bits=(bits<<1)|int(pixels[y*9+x]>pixels[y*9+x+1])
    return f'{bits:016x}'


def hamming(a,b):return (int(a,16)^int(b,16)).bit_count()


def validate_record(row,role):
    errors=[]
    required=('cohort_role','image_path','sha256','subject_id','capture','ground_truth','exposure_audit')
    errors += [f'missing:{key}' for key in required if key not in row]
    if errors:return errors
    if row['cohort_role']!=role:errors.append('wrong_cohort_role')
    if not row['subject_id'] or not isinstance(row['subject_id'],str):errors.append('invalid_subject_id')
    capture=row['capture']
    if capture.get('orientation') not in ('unmirrored','mirrored'):errors.append('orientation_unverified')
    if capture.get('fixation')!='confirmed':errors.append('fixation_unverified')
    for key in ('captured_at','device_id'):
        if not capture.get(key):errors.append('capture_missing:'+key)
    truth=row['ground_truth']
    if truth.get('class_label') not in CLASSES:errors.append('invalid_class_label')
    if truth.get('label_source') not in ('doctor','orthoptist'):errors.append('invalid_label_source')
    for key in ('reviewer_id','reviewed_at','clinical_reference'):
        if not truth.get(key):errors.append('ground_truth_missing:'+key)
    audit=row['exposure_audit']
    for key in ('performed_by','performed_at','compared_sources'):
        if not audit.get(key):errors.append('exposure_audit_missing:'+key)
    for key in ('exact_hash_clear','subject_clear','near_duplicate_clear'):
        if audit.get(key) is not True:errors.append('exposure_audit_not_clear:'+key)
    output=row.get('model_output')
    if output is not None:
        status=output.get('status');called=output.get('classifier_called');scores=output.get('scores')
        if status not in ('HUMAN_REVIEW','INCONCLUSIVE'):errors.append('invalid_output_status')
        if called is False and scores is not None:errors.append('gate_fail_must_have_null_scores')
        if status=='HUMAN_REVIEW' and (called is not True or not isinstance(scores,dict)):errors.append('human_review_requires_called_classifier_and_scores')
        if isinstance(scores,dict):
            if set(scores)!=set(CLASSES):errors.append('score_classes_mismatch')
            elif not all(isinstance(scores[k],(int,float)) and math.isfinite(scores[k]) and scores[k]>=0 for k in CLASSES):errors.append('invalid_scores')
            elif not math.isclose(sum(scores.values()),1,abs_tol=1e-4):errors.append('scores_not_normalized')
    return errors


def log_probabilities(scores,epsilon=1e-12):
    """Stable log-probabilities; these are not recoverable pre-softmax logits."""
    if set(scores)!=set(CLASSES):raise ValueError('Three class probabilities required')
    values=[float(scores[c]) for c in CLASSES]
    if any(not math.isfinite(v) or v<0 for v in values) or not math.isclose(sum(values),1,abs_tol=1e-4):raise ValueError('Normalized probabilities required')
    logs=[math.log(max(epsilon,v)) for v in values]
    # Recenter for numerical convenience; additive logit constant is unidentified.
    mean=sum(logs)/len(logs)
    return dict(zip(CLASSES,(v-mean for v in logs)))


def known_training():
    rows=[]
    for snapshot in KNOWN_SNAPSHOTS:
        data=json.loads(snapshot.read_text(encoding='utf-8'))
        data=data.get('records',data) if isinstance(data,dict) else data
        for row in data:
            path=row.get('source_path') or row.get('resolved_source_path')
            digest=row.get('sha256') or row.get('source_sha256')
            rows.append({'source':snapshot.relative_to(ROOT).as_posix(),'path':path,'sha256':digest,'image_id':row.get('image_id')})
    reviews={}
    for line in (resolve_workspace_path(ROOT/'data/reviews/hirschberg_review_all_v1/reviews.jsonl')).read_text(encoding='utf-8-sig').splitlines():
        if line.strip():
            row=json.loads(line);reviews[row['image_id']]=row.get('subject_id')
    for row in rows:row['subject_id']=reviews.get(row['image_id'])
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--calibration',type=Path,required=True)
    parser.add_argument('--test',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--phash-distance',type=int,default=6)
    args=parser.parse_args();out=args.output.resolve()
    if out.exists():parser.error('Output must not exist')
    out.mkdir(parents=True)
    manifests={role:json.loads(path.read_text(encoding='utf-8-sig')) for role,path in [('calibration',args.calibration),('locked_test',args.test)]}
    errors=[];cohort=[]
    for role,rows in manifests.items():
        if not isinstance(rows,list) or not rows:errors.append(role+':manifest_empty_or_not_array');continue
        for index,row in enumerate(rows):
            errors += [f'{role}[{index}]:{e}' for e in validate_record(row,role)]
            path=(resolve_workspace_path(ROOT/row.get('image_path',''))).resolve()
            if not path.is_relative_to(ROOT) or not path.is_file():errors.append(f'{role}[{index}]:image_missing_or_outside_workspace');continue
            actual=sha256(path)
            if actual!=row.get('sha256'):errors.append(f'{role}[{index}]:sha256_mismatch')
            cohort.append({'role':role,'index':index,'path':path,'sha256':actual,'dhash':dhash(path),'subject_id':row.get('subject_id')})
    known=known_training();known_hashes={r['sha256'] for r in known if r['sha256']};known_subjects={r['subject_id'] for r in known if r['subject_id']}
    for row in cohort:
        if row['sha256'] in known_hashes:errors.append(f'{row["role"]}[{row["index"]}]:exact_training_overlap')
        if row['subject_id'] in known_subjects:errors.append(f'{row["role"]}[{row["index"]}]:subject_training_overlap')
    for i,a in enumerate(cohort):
        for b in cohort[i+1:]:
            if a['sha256']==b['sha256']:errors.append(f'exact_cohort_overlap:{a["role"]}[{a["index"]}]:{b["role"]}[{b["index"]}]')
            if a['subject_id']==b['subject_id'] and a['role']!=b['role']:errors.append(f'subject_calibration_test_overlap:{a["subject_id"]}')
            distance=hamming(a['dhash'],b['dhash'])
            if a['role']!=b['role'] and distance<=args.phash_distance:errors.append(f'near_duplicate_calibration_test:dhash={distance}:{a["index"]}:{b["index"]}')
    # Compare pHash to known training images whose paths still resolve.
    known_visual=[]
    for row in known:
        if not row['path']:continue
        path=(resolve_workspace_path(ROOT/row['path'])).resolve()
        if path.is_relative_to(ROOT) and path.is_file():known_visual.append((row,dhash(path)))
    near=[]
    for row in cohort:
        for known_row,known_hash in known_visual:
            distance=hamming(row['dhash'],known_hash)
            if distance<=args.phash_distance:
                near.append({'cohort_role':row['role'],'cohort_index':row['index'],'known_source':known_row['source'],
                             'known_path':known_row['path'],'dhash_distance':distance})
                errors.append(f'{row["role"]}[{row["index"]}]:near_training_duplicate')
    summary={'complete':not errors,'errors':sorted(set(errors)),'calibration_n':len(manifests.get('calibration',[])),
             'locked_test_n':len(manifests.get('locked_test',[])),'known_training_records':len(known),
             'near_training_duplicates':near,'phash_algorithm':'64-bit dHash grayscale 9x8','phash_distance':args.phash_distance,
             'coverage_denominator':'all cohort records','classified_n_definition':'status HUMAN_REVIEW with classifier_called=true and scores present',
             'gate_fail_definition':'INCONCLUSIVE, classifier_called=false, scores=null; remains in coverage denominator',
             'model_abstention_definition':'INCONCLUSIVE after classifier; remains in coverage denominator and must retain reason',
             'human_review_definition':'class proposal requiring human review; never clinical diagnosis',
             'score_transform':'For temperature scaling use clipped log-probabilities log(max(p,1e-12)); these are not original pre-softmax logits. Zero is clipped and disclosed.'}
    (out/'report.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=True),flush=True)
    if errors:raise SystemExit(2)


if __name__=='__main__':main()
