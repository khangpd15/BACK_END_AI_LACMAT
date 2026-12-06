"""Freeze reviewed training proposals, candidate labels and bounds diagnostics."""
import copy
import json
import math
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.workspace_paths import resolve_workspace_path
from research.hirschberg_localization.data import ROOT,sha,check_record,image_path
from scripts.hirschberg_train_pupil_adjudication import QUEUE,LOG,proposal_record
from scripts.audit_hirschberg_train_pupil_qc import SNAPSHOT
from scripts.report_hirschberg_train_pupil_qc import DEST

OUT=resolve_workspace_path(ROOT/'research/hirschberg_localization/audits/train_adjudication_proposals_qc_v1')


def main():
    if OUT.exists():raise ValueError('Refusing overwrite')
    queue=json.loads(QUEUE.read_text(encoding='utf-8'));lookup={(r['image'],r['eye']):r for r in queue};qhash=sha(QUEUE)
    history=[json.loads(l) for l in LOG.read_text(encoding='utf-8').splitlines() if l.strip()];reviewed={}
    for r in history:
        key=r['relative_path'],r['eye'];assert key in lookup and r['queue_sha256']==qhash
        row=lookup[key];assert sha(image_path(r['relative_path']))==r['image_sha256']==row['image_sha256'] and r['subject_id']==row['subject_id']
        assert r['decision']=='proposal_only' and not r['applied_to_training'] and not r['annotations_modified'] and not r['training_crop_modified']
        proposal_record(row,r['crop_action'],r['proposed_bbox_xyxy'],r['pupil_action'],r['proposed_pupil_xy'],r['reviewer'],r['notes'],qhash)
        reviewed[key]=r
    assert reviewed.keys()==lookup.keys() and len(reviewed)==19
    original=json.loads(SNAPSHOT.read_text());candidate=copy.deepcopy(original);by_image={r['relative_path']:r for r in candidate};diagnostics=[];boxes=[];holds=[]
    for key,r in reviewed.items():
        q=lookup[key];row=by_image[r['relative_path']];eye=r['eye'];pupil_key=eye+'_pupil';old=copy.deepcopy(row['points'][pupil_key]);held='cannot be located without guessing' in r['notes'].lower() and r['pupil_action']=='visible'
        if held:holds.append({'image':r['relative_path'],'eye':eye,'reason':'Visible proposal contradicts note: cannot locate without guessing','applied_to_candidate':False})
        elif r['pupil_action'] in ('visible','occluded','not_visible'):
            row['points'][pupil_key]={'visibility':r['pupil_action'],'xy':r['proposed_pupil_xy'] if r['pupil_action']=='visible' else None}
        updated=row['points'][pupil_key];displacement=math.dist(old['xy'],updated['xy']) if old['visibility']=='visible' and updated['visibility']=='visible' else None
        sx,sy,*_=q['letterbox'];input_displacement=math.hypot((old['xy'][0]-updated['xy'][0])*sx,(old['xy'][1]-updated['xy'][1])*sy) if displacement is not None else None
        inclusion={}
        if r['crop_action']=='new_bbox':
            x0,y0,x1,y1=r['proposed_bbox_xyxy']
            for kind in ('pupil','reflex'):
                p=row['points'][eye+'_'+kind];inclusion[kind]=x0<=p['xy'][0]<x1 and y0<=p['xy'][1]<y1 if p['visibility']=='visible' else None
            boxes.append({'relative_path':r['relative_path'],'eye':eye,'bbox_xyxy':r['proposed_bbox_xyxy'],'image_sha256':r['image_sha256'],
                          'candidate_GT_inside':inclusion,'training_crop_modified':False})
        diagnostics.append({'image':r['relative_path'],'eye':eye,'old_pupil':old,'candidate_pupil':updated,'held':held,
                            'displacement_source_px':displacement,'displacement_input_px':input_displacement,'crop_action':r['crop_action'],
                            'candidate_centers_inside_new_bbox':inclusion,'notes':r['notes']})
    assert all(not check_record(r) for r in candidate)
    for old,new in zip(original,candidate):
        assert old['relative_path']==new['relative_path'] and old['split']==new['split'] and old['subject_id']==new['subject_id']
        assert all(old['points'][e+'_reflex']==new['points'][e+'_reflex'] for e in ('od','os'))
        if old['split']!='train':assert old==new
    protected=json.loads((DEST/'protected_before.json').read_text())
    for f in DEST.rglob('*'):
        if f.is_file():protected[f.relative_to(ROOT).as_posix()]=sha(f)
    protected[LOG.relative_to(ROOT).as_posix()]=sha(LOG)
    changes=[p for p,h in protected.items() if not (resolve_workspace_path(ROOT/p)).is_file() or sha(resolve_workspace_path(ROOT/p))!=h];assert not changes
    summary={'reviewed_eyes':19,'new_bbox_count':len(boxes),'bbox_GT_conflicts':[b for b in boxes if False in b['candidate_GT_inside'].values()],
             'candidate_pupil_changes':sum(d['old_pupil']!=d['candidate_pupil'] for d in diagnostics),
             'candidate_visibility_changes':sum(d['old_pupil']['visibility']!=d['candidate_pupil']['visibility'] for d in diagnostics),
             'holds':holds,'training_images':134,'validation_images':23,'validation_changed':False,'reflex_changed':False,
             'old_data_modified':False,'model_trained':False,'candidate_applied_to_runtime':False,'protected_count':len(protected),'protected_changes':changes}
    OUT.mkdir(parents=True)
    for name,data in [('summary.json',summary),('proposal_snapshot.json',list(reviewed.values())),('per_eye_diagnostics.json',diagnostics),
                      ('candidate_development_snapshot.json',candidate),('candidate_train_bboxes.json',boxes),('protected_before.json',protected),
                      ('config.json',{'source_sha256':sha(Path(__file__)),'proposal_log_sha256':sha(LOG),'original_snapshot_sha256':sha(SNAPSHOT),'queue_sha256':qhash})]:
        (OUT/name).write_text(json.dumps(data,indent=2,ensure_ascii=False),encoding='utf-8')
    lines=['# Adjudication proposals QC','',json.dumps(summary,indent=2,ensure_ascii=False),'',
           'Candidate snapshot là bản riêng, chưa dùng train hoặc runtime. Chỉ đổi pupil của train theo proposal không mâu thuẫn; reflex, subject IDs và23 validation giữ nguyên. Không regenerate images hoặc sửa original annotations.',
           '', 'Bbox candidates cũng tách riêng: chưa đưa vào training vì thay crop và labels đồng thời làm khó quy kết kết quả. Kiểm tra GT inclusion chỉ làm sau human bbox selection; không tự kéo bbox theo GT.',
           '', 'Ca visible nhưng ghi chú không locate được tâm được HOLD, giữ old label trong candidate. Không tự suy ra occluded/not_visible. Sau người dùng xác nhận mới tạo snapshot version tiếp theo, không overwrite snapshot này.',
           '', 'Bước thử nghiệm tiếp theo nếu đủ QC: label-only matched pilot, crop/decoder/loss/model architecture giữ nguyên; bbox pilot là thí nghiệm riêng. Kết quả train trên GT được sửa không được gọi là generalization gain.']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
