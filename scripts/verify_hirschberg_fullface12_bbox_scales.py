"""QC completed fullface eye reviews; separate snapshots, no pipeline changes."""
import argparse
from collections import Counter
import copy
import json
import math
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.workspace_paths import resolve_workspace_path
from research.hirschberg_localization.data import ROOT,sha,latest,image_path
from scripts.hirschberg_fullface12_bbox_scale_review import BASE,SPEC,LOG,batch,record
from scripts.hirschberg_eye_bbox_review import latest_eyes
from scripts.verify_hirschberg_eye_bboxes import centers_inside
from scripts.benchmark_hirschberg_eye_crops import overlap


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();out=args.output.resolve()
    if out.exists() or not out.is_relative_to(ROOT):parser.error('New workspace output required')
    prior=resolve_workspace_path(ROOT/'research/hirschberg_localization/audits/pedseye_missing9_scale_qc_v1')
    protected=json.loads((prior/'protected_before.json').read_text())
    for folder in (prior,BASE):
        for p in folder.rglob('*'):
            if p.is_file():protected[p.relative_to(ROOT).as_posix()]=sha(p)
    protected[LOG.relative_to(ROOT).as_posix()]=sha(LOG)
    changes=lambda:[p for p,h in protected.items() if not (resolve_workspace_path(ROOT/p)).is_file() or sha(resolve_workspace_path(ROOT/p))!=h]
    assert not changes()
    items,pending=batch();assert len(items)==24 and not pending
    reviewed=latest_eyes(LOG);assert set(reviewed)=={(r['relative_path'],e) for r,e,_ in items}
    from PIL import Image,ImageDraw
    diagnostics=[];flags=[];overlays=[];scale_rows={}
    for row,eye,candidate in items:
        path=row['relative_path'];r=reviewed[path,eye]
        with Image.open(image_path(path)) as source:image=source.convert('RGB')
        assert r['source_size']==list(image.size) and r['subject_id']==row['subject_id'] and r['orientation']==row['orientation']
        assert r['image_sha256']==sha(image_path(path))==row['image_sha256']
        assert r['decision']=='reviewed' and r['split']=='' and r['batch_spec_sha256']==sha(SPEC)
        assert r['centers_displayed_in_this_tool'] is False and r['center_annotations_modified'] is False and r['training_crop_modified'] is False
        checked=record(row,eye,r['bbox_xyxy'],r['bbox_status'],r['iris_endpoints'],r['scale_status'],r['annotator'],r['notes'],image.width,image.height,candidate)
        assert checked['iris_radius_px']==r['iris_radius_px'] and checked['scale_valid']==r['scale_valid']
        assert r['proposal_bbox_xyxy']==candidate and r['original_iris_endpoints']==checked['original_iris_endpoints']
        bbox=r['bbox_xyxy'];inside=centers_inside(row,eye,bbox)
        warning=[];scale_inside=None
        if any(v is False for v in inside.values()):warning.append('visible center outside reviewed bbox')
        if r['scale_valid']:
            scale_inside=bbox is not None and all(bbox[0]<=p[0]<bbox[2] and bbox[1]<=p[1]<bbox[3] for p in r['iris_endpoints'])
            if not scale_inside:warning.append('valid iris endpoint outside reviewed bbox')
            a,b=r['iris_endpoints'];tilt=abs(math.degrees(math.atan2(b[1]-a[1],b[0]-a[0])))
            if tilt>15:warning.append('iris endpoint tilt >15 degrees')
        margins=[]
        if bbox:
            for kind in ('pupil','reflex'):
                p=row['points'][eye+'_'+kind]
                if p['visibility']=='visible':
                    x,y=p['xy'];margins.append(min(x-bbox[0],bbox[2]-1-x,y-bbox[1],bbox[3]-1-y))
        entry={'image':path,'eye':eye,'bbox_status':r['bbox_status'],'scale_status':r['scale_status'],
               'visible_centers_inside':inside,'valid_iris_endpoints_inside':scale_inside,'min_center_margin_source_px':min(margins) if margins else None,
               'independent_proposal_vs_review':overlap(candidate,bbox) if bbox else None,'warnings':warning}
        diagnostics.append(entry)
        if warning:flags.append(entry)
        if path not in scale_rows:
            scale_rows[path]={'relative_path':path,'image_sha256':row['image_sha256'],'coordinate_space':'stored_source_pixels',
                              'decision':'accepted','iris_endpoints':{},'scale_valid':{},'iris_radius_px':{},
                              'scale_method':'human_horizontal_iris_endpoints','center_annotations_modified':False,
                              'source_review_log_sha256':sha(LOG),'source_center_snapshot_sha256':sha(BASE/'review_snapshot.jsonl'),
                              'split':'','training_eligible':False,'review_records':{}}
        s=scale_rows[path];s['scale_valid'][eye]=r['scale_valid'];s['iris_radius_px'][eye]=r['iris_radius_px']
        for side,p in zip(('left','right'),r['iris_endpoints']):s['iris_endpoints'][eye+'_iris_'+side]=p
        s['review_records'][eye]={'annotator':r['annotator'],'timestamp':r['timestamp'],'scale_status':r['scale_status'],'notes':r['notes']}
        roi=row['eye_roi_source_xyxy'];canvas=image.crop(roi);draw=ImageDraw.Draw(canvas)
        for box,color in ((candidate,'orange'),(bbox,'lime')):
            if box:draw.rectangle([box[0]-roi[0],box[1]-roi[1],box[2]-1-roi[0],box[3]-1-roi[1]],outline=color,width=2)
        for kind,color in (('pupil','cyan'),('reflex','yellow')):
            p=row['points'][eye+'_'+kind]
            if p['visibility']=='visible':
                x,y=p['xy'][0]-roi[0],p['xy'][1]-roi[1];draw.ellipse([x-2,y-2,x+2,y+2],outline=color,width=1)
        if r['scale_valid']:draw.line([(p[0]-roi[0],p[1]-roi[1]) for p in r['iris_endpoints']],fill='magenta',width=1)
        overlays.append((Path(path).stem+'_'+eye+'.png',canvas))
    ious=[d['independent_proposal_vs_review']['iou'] for d in diagnostics if d['independent_proposal_vs_review']]
    summary={'images':12,'eyes':24,'bbox_status':dict(Counter(r['bbox_status'] for r in reviewed.values())),
             'scale_status':dict(Counter(r['scale_status'] for r in reviewed.values())),
             'valid_scale_eyes':sum(r['scale_valid'] for r in reviewed.values()),
             'iris_endpoints_changed_eyes':sum(r['iris_endpoints']!=r['original_iris_endpoints'] for r in reviewed.values()),
             'all_visible_centers_inside_reviewed_bbox':sum(all(v is True for v in d['visible_centers_inside'].values()) for d in diagnostics),
             'valid_iris_endpoints_inside_reviewed_bbox':sum(d['valid_iris_endpoints_inside'] is True for d in diagnostics),
             'mean_independent_proposal_review_iou':sum(ious)/len(ious) if ious else None,'warnings':flags,
             'training_ready':False,'blockers':['New 12-person cohort split has not been assigned.','Cross-source crop policy must be prespecified before training.'],
             'protected_files':len(protected),'protected_changes':changes(),'source_code_sha256':sha(Path(__file__)),
             'trained':False,'default_crop_modified':False,'old_split_modified':False,'test_evaluated':False,
             'limitations':['Proposal-assisted human reference, reviewer previously saw centers; not a fully blinded bbox test.','IoU is only on 12 new annotated people; no clinical/CNN accuracy is measured.','No disease class labels inferred.']}
    assert not changes()
    out.mkdir(parents=True);(out/'overlays').mkdir()
    for name,image in overlays:image.save(out/'overlays'/name)
    (out/'bbox_scale_snapshot.jsonl').write_text(''.join(json.dumps(reviewed[r['relative_path'],e],ensure_ascii=False)+'\n' for r,e,_ in items),encoding='utf-8')
    (out/'fullface12_scale_snapshot.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for p,r in sorted(scale_rows.items())),encoding='utf-8')
    # New cohort remains separate from the historical training scale snapshot until split is locked.
    for name,value in (('summary.json',summary),('per_eye_qc.json',diagnostics),('protected_before.json',protected)):
        (out/name).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    lines=['# QC bbox và iris fullface12','',f'12/12 ảnh, 24/24 mắt review xong. Bbox: {summary["bbox_status"]}; scale: {summary["scale_status"]}.',
           '',f'{summary["all_visible_centers_inside_reviewed_bbox"]}/24 bbox chứa đủ tâm visible; {summary["valid_iris_endpoints_inside_reviewed_bbox"]} bbox chứa hai iris endpoints valid. Cờ cần xem lại: {len(flags)}.',
           '',f'IoU trung bình FaceMesh proposal độc lập với bbox sau review: {summary["mean_independent_proposal_review_iou"]:.4f}. Đây là tham chiếu có hỗ trợ proposal, reviewer từng chấm tâm; không phải blind test, CNN accuracy hay performance toàn dataset.',
           '',f'Endpoints được sửa: {summary["iris_endpoints_changed_eyes"]} mắt. Snapshot fullface12 riêng gồm 12 ảnh, {summary["valid_scale_eyes"]} mắt valid; không nhập vào snapshot scale train cũ khi chưa khóa split.',
           '',f'{len(protected)} file được bảo vệ không đổi; không train, sửa split, crop mặc định, model hoặc center annotation.',
           '', '## Cờ QC','',json.dumps(flags,ensure_ascii=False,indent=2),
           '', '## Tiếp theo','', 'Khóa mục đích/split của 12 người mới trước khi train. Nếu dùng làm kiểm tra trên nguồn full-face, không train những người đó. Thí nghiệm crop phải có policy độc lập và nhất quán trên nguồn crop cũ lẫn full-face; không dùng GT tạo crop inference. Nhãn bệnh vẫn unknown.',
           '', 'Overlay: orange proposal FaceMesh, green bbox người review, cyan pupil, yellow reflex, magenta iris edges. Overlay dùng ROI cũ để hiển thị, không sửa ảnh nguồn.']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
