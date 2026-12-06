"""QC human iris reviews and freeze a new scale snapshot; no training or GT edits."""
import argparse
import csv
import json
import math
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.workspace_paths import resolve_workspace_path
from research.hirschberg_localization.data import ROOT,sha,latest,image_path
from research.hirschberg_localization.geometry import radius_from_endpoints,summarize
from research.hirschberg_localization.eye_crops import crop_eye
from scripts.hirschberg_localizer import prepare
from scripts.hirschberg_added25_scale_review import SNAPSHOT,REVIEWS,LOG
from scripts.audit_hirschberg_localization_errors import read_csv,write_csv


def validate_eye(record,eye,width,height,bbox):
    valid=record['scale_valid'][eye]
    if not isinstance(valid,bool):raise ValueError('scale_valid must be boolean')
    a,b=(record['iris_endpoints'][eye+'_iris_'+side] for side in ('left','right'))
    if not valid:
        if record['iris_radius_px'][eye] is not None:raise ValueError('Invalid scale must have null radius')
        return {'valid':False,'radius':None,'tilt_deg':None}
    radius=radius_from_endpoints(a,b,width,height)
    if radius is None:raise ValueError('Valid scale requires two endpoints')
    stored=record['iris_radius_px'][eye]
    if not isinstance(stored,(int,float)) or not math.isfinite(stored) or not math.isclose(radius,stored,abs_tol=1e-8):
        raise ValueError('Stored radius inconsistent with endpoints')
    x0,y0,x1,y1=bbox
    if not all(x0<=p[0]<x1 and y0<=p[1]<y1 for p in (a,b)):raise ValueError('Iris endpoints outside anatomical eye half')
    return {'valid':True,'radius':radius,'tilt_deg':abs(math.degrees(math.atan2(b[1]-a[1],b[0]-a[0])))}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();out=args.output.resolve()
    if not out.is_relative_to(ROOT) or out.exists():parser.error('New workspace output required')
    base=resolve_workspace_path(ROOT/'research/hirschberg_localization')
    prior=base/'audits/localization_error_review_v1'
    protected=json.loads((prior/'protected_before.json').read_text(encoding='utf-8'))
    assert all(sha(resolve_workspace_path(ROOT/p))==digest for p,digest in protected.items())
    for path in prior.rglob('*'):
        if path.is_file():protected[path.relative_to(ROOT).as_posix()]=sha(path)
    old_log=resolve_workspace_path(ROOT/'data/processed/hirschberg_iris_scale_reviews.jsonl')
    old=latest(old_log);new=latest(LOG)
    for path in (LOG,REVIEWS,SNAPSHOT):protected[path.relative_to(ROOT).as_posix()]=sha(path)
    snapshot=json.loads(SNAPSHOT.read_text(encoding='utf-8'))
    cohort={r['relative_path']:r for r in snapshot if r.get('source_relative_path')}
    assert len(cohort)==25 and len({r['subject_id'] for r in cohort.values()})==25
    assert set(new)==set(cohort) and not set(old)&set(new)
    current=latest(REVIEWS)
    eye_rows=[];flags=[]
    for path,row in cohort.items():
        record=new[path]
        assert row['split']=='train' and current[path]['points']==row['points']
        assert record['decision']=='accepted' and record['coordinate_space']=='stored_source_pixels'
        assert record['scale_method']=='human_horizontal_iris_endpoints'
        assert record['center_annotations_modified'] is False
        assert record['annotator'].strip() and record['timestamp']
        assert record['reviews_sha256']==sha(REVIEWS)
        assert record['image_sha256']==row['image_sha256']==sha(image_path(path))
        with __import__('PIL.Image',fromlist=['Image']).open(image_path(path)) as source:image=source.convert('RGB')
        for eye in ('od','os'):
            crop,transform=crop_eye(image,eye,row['orientation']);_,letterbox=prepare(crop,192)
            checked=validate_eye(record,eye,image.width,image.height,transform['bbox'])
            radius=checked['radius'];pupil=row['points'][eye+'_pupil']['xy']
            a,b=(record['iris_endpoints'][eye+'_iris_'+side] for side in ('left','right'))
            offset=math.dist(pupil,[(a[0]+b[0])/2,(a[1]+b[1])/2])/radius if radius else None
            warnings=[]
            if checked['valid'] and checked['tilt_deg']>15:warnings.append('Iris endpoints tilt >15 degrees; review only')
            if offset is not None and offset>1:warnings.append('Pupil farther than radius from iris midpoint; review only')
            entry={'image':path,'subject_id':row['subject_id'],'eye':eye,'split':'train','scale_valid':checked['valid'],
                   'radius_px':radius,'iris_diameter_heat_px':2*radius*math.sqrt(letterbox[0]*letterbox[1]) if radius else None,
                   'endpoint_tilt_deg':checked['tilt_deg'],'pupil_midpoint_distance_over_radius':offset,
                   'notes':record['notes'],'warnings':warnings}
            eye_rows.append(entry)
            if warnings:flags.append(entry)
    assert len(eye_rows)==50
    radii={(r['image'],r['eye']):r['radius_px'] for r in eye_rows}
    predictions=read_csv(prior/'per_eye_models.csv')
    metrics=[];metric_summary={}
    models=sorted({r['model'] for r in predictions})
    for model in models:
        source=[r for r in predictions if r['model']==model and r['split']=='train']
        assert len(source)==50 and all(r['paired'] for r in source)
        model_rows=[]
        for row in source:
            radius=radii[row['image'],row['eye']]
            rec={'image':row['image'],'subject_id':row['subject_id'],'eye':row['eye'],'model':model,'seed':row['seed'],
                 'evaluation_split':'train','iris_radius_px':radius,'vector_error_px':row['vector_error'],
                 'vector_error_over_iris_radius':row['vector_error']/radius if radius else None,
                 'pupil_error_over_iris_radius':row['pupil_error']/radius if radius else None,
                 'reflex_error_over_iris_radius':row['reflex_error']/radius if radius else None}
            model_rows.append(rec)
        metrics.extend(model_rows)
        metric_summary[model]={k:summarize([r[k] for r in model_rows if r[k] is not None]) for k in
            ('vector_error_over_iris_radius','pupil_error_over_iris_radius','reflex_error_over_iris_radius')}
        assert metric_summary[model]['vector_error_over_iris_radius']['count']==sum(r['scale_valid'] for r in eye_rows)
    merged={**old,**new}
    out.mkdir(parents=True)
    with (out/'scale_snapshot.jsonl').open('x',encoding='utf-8') as handle:
        for path in sorted(merged):handle.write(json.dumps(merged[path],ensure_ascii=False)+'\n')
    write_csv(out/'eye_scale_qc.csv',eye_rows);write_csv(out/'train_only_scaled_metrics.csv',metrics)
    valid=[r for r in eye_rows if r['scale_valid']]
    result={'images_reviewed':25,'subjects':25,'valid_eyes':len(valid),'invalid_eyes':50-len(valid),
            'both_eyes_valid_images':sum(new[p]['scale_valid']['od'] and new[p]['scale_valid']['os'] for p in new),
            'no_valid_scale_images':sum(not any(new[p]['scale_valid'].values()) for p in new),
            'warnings':flags,'images_with_notes':sum(bool(r['notes'].strip()) for r in new.values()),
            'iris_diameter_heat_px':summarize([r['iris_diameter_heat_px'] for r in valid]),
            'train_only_metrics':metric_summary,'merged_scale_images':len(merged),
            'input_sha256':{p.relative_to(ROOT).as_posix():sha(p) for p in (LOG,old_log,REVIEWS,SNAPSHOT)},
            'scale_snapshot_sha256':sha(out/'scale_snapshot.jsonl'),
            'checks':{'protected_count':len(protected),'protected_changes':[],'centers_modified':False,'test_evaluated':False,
                      'trained':False,'classifier_modified':False},
            'limitations':['31 scaled eyes are human-selected; 19 invalid scales retained, not imputed.',
                          'All additional25 images are training data; normalized errors here are in-sample, not external validation.',
                          'No crop QC notes entered: cannot infer crops approved or bboxes reviewed.',
                          'Large enough iris diameter does not exclude blur, reflection ambiguity, pupil/reflex proximity, or upstream distortion.']}
    assert all(sha(resolve_workspace_path(ROOT/p))==digest for p,digest in protected.items())
    result['source_code_sha256']={'scripts/verify_hirschberg_added25_scales.py':sha(Path(__file__))}
    (out/'protected_before.json').write_text(json.dumps(protected,indent=2),encoding='utf-8')
    (out/'summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    lines=['# QC iris scale của 25 ảnh mới','',
           f"Đã review 25 ảnh/25 người: {len(valid)}/50 mắt có scale hợp lệ; {50-len(valid)} mắt giữ invalid. Không điền scale thay người review.",'',
           f"Hai mắt valid: {result['both_eyes_valid_images']} ảnh; không có mắt valid: {result['no_valid_scale_images']} ảnh. Cờ cần review thêm: {len(flags)} mắt.",'',
           f"Iris diameter trên đầu vào 192: median {result['iris_diameter_heat_px']['median']:.2f} px, range {min(r['iris_diameter_heat_px'] for r in valid):.2f}–{max(r['iris_diameter_heat_px'] for r in valid):.2f} px. Chưa có bằng chứng iris quá nhỏ là nguyên nhân chính; không loại trừ blur hoặc gần nhau giữa hai tâm.",'',
           'Không có ghi chú crop: chưa thể coi đây là xác nhận crop/bbox đạt QC. Scale validity là một quyết định riêng.','',
           '## Metric trên 31 mắt có scale — train-only','',
           '| Model | Pupil / iris | Reflex / iris | Vector / iris |','|---|---|---|---|']
    for model,m in metric_summary.items():lines.append('| '+' | '.join([model,*[f"{m[k]['mean']:.6f}" for k in
        ('pupil_error_over_iris_radius','reflex_error_over_iris_radius','vector_error_over_iris_radius')]])+' |')
    lines+=['','Cùng 31 mắt ở tất cả model. Không so trực tiếp mean pixel của 50 mắt với normalized mean của 31 mắt; subset valid có thể bỏ các ca khó. Baseline không train 25 ảnh bổ sung, nhưng nguồn này đã được xem trong phát triển; không coi là test mới.','',
            f"Snapshot scale mới có {len(merged)} ảnh (giữ nguyên 60 ảnh cũ + 25 ảnh mới). Log/snapshot/checkpoint trước không đổi. Dùng --scales với scale_snapshot.jsonl cho phân tích mới; không thay mặc định của script cũ.",'',
            'Bước tiếp theo: review bbox/crop bằng một quy ước riêng, độc lập với tâm GT; chốt thí nghiệm crop trước khi train. Không sửa algorithm/architecture/loss trong lượt QC này.','',
            f"{len(protected)} file bảo vệ không đổi. Không train, dùng test, sửa centers/classifier hoặc suy nhãn bệnh."]
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps({k:result[k] for k in ('images_reviewed','valid_eyes','invalid_eyes','both_eyes_valid_images','no_valid_scale_images','merged_scale_images','iris_diameter_heat_px','checks')},indent=2))


if __name__=='__main__':main()
