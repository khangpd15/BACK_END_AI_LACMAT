"""Freeze and QC fullface12 human centers; do not modify annotation or splits."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.workspace_paths import resolve_workspace_path
from research.hirschberg_localization.data import ROOT,latest,sha,POINTS,image_path
from research.hirschberg_localization.geometry import radius_from_endpoints
from scripts.hirschberg_review_tool import annotation_errors
from scripts.verify_hirschberg_eye_bboxes import centers_inside

SOURCE=resolve_workspace_path(ROOT/'research/hirschberg_localization/audits/reference_sources_12fullface_pedseye_v1')
LOG=resolve_workspace_path(ROOT/'data/processed/hirschberg_fullface12_localization_reviews_v1.jsonl')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();out=args.output.resolve()
    if out.exists() or not out.is_relative_to(ROOT):parser.error('New workspace output required')
    protected=json.loads((SOURCE/'protected_before.json').read_text())
    for p in SOURCE.rglob('*'):
        if p.is_file():protected[p.relative_to(ROOT).as_posix()]=sha(p)
    protected[LOG.relative_to(ROOT).as_posix()]=sha(LOG)
    changes=lambda:[p for p,h in protected.items() if not (resolve_workspace_path(ROOT/p)).is_file() or sha(resolve_workspace_path(ROOT/p))!=h]
    assert not changes()
    manifest=[json.loads(l) for l in (SOURCE/'new_fullface_manifest.jsonl').read_text().splitlines()]
    rows=latest(LOG);assert len(rows)==12 and set(rows)=={m['relative_path'] for m in manifest}
    from PIL import Image,ImageDraw
    diagnostics=[];zero=[];overlays=[];scale_candidates=[]
    for m in manifest:
        path=m['relative_path'];r=rows[path]
        assert not annotation_errors(r,pending=True),path
        assert r['image_sha256']==m['sha256']==sha(image_path(path))
        assert r['subject_id']==m['subject_id'] and r['class_label'] is None and r['split']==''
        assert r['manifest_sha256']==sha(SOURCE/'new_fullface_review_manifest.csv')
        assert r['training_eligible'] is False and r['coordinate_space']=='stored_source_pixels'
        with Image.open(image_path(path)) as source:image=source.convert('RGB')
        w,h=image.size;roi=r['eye_roi_source_xyxy'];assert 0<=roi[0]<roi[2]<=w and 0<=roi[1]<roi[3]<=h
        crop=image.crop(roi);factor=min(1,1100/crop.width,450/crop.height)
        canvas=crop.resize((max(1,round(crop.width*factor)),max(1,round(crop.height*factor))))
        draw=ImageDraw.Draw(canvas);sx,sy=canvas.width/crop.width,canvas.height/crop.height
        for e in ('od','os'):
            bbox=m['eye_bbox_candidates_source_xyxy'][0 if (e=='od')==(r['orientation']=='unmirrored') else 1]
            contains=centers_inside(r,e,bbox)
            pair=[r['points'][e+'_'+k] for k in ('pupil','reflex')]
            separation=math.dist(pair[0]['xy'],pair[1]['xy']) if all(p['visibility']=='visible' for p in pair) else None
            endpoints=[r['iris_endpoints'][e+'_iris_'+side] for side in ('left','right')]
            radius=radius_from_endpoints(*endpoints,w,h)
            if radius is not None:
                assert math.isclose(radius,r['iris_radius_px'][e],abs_tol=1e-8)
                scale_candidates.append({'image':path,'eye':e,'iris_radius_px':radius,'scale_valid':None,'status':'endpoints_present_validity_not_explicitly_reviewed'})
            item={'image':path,'eye':e,'proposal_bbox':bbox,'proposal_visible_centers_inside':contains,
                  'proposal_iris_endpoints_inside':all(bbox[0]<=p[0]<bbox[2] and bbox[1]<=p[1]<bbox[3] for p in endpoints) if radius else None,
                  'pupil_reflex_separation_source_px':separation,'iris_radius_px':radius}
            diagnostics.append(item)
            if separation==0:zero.append({'image':path,'eye':e})
            draw.rectangle([(bbox[0]-roi[0])*sx,(bbox[1]-roi[1])*sy,(bbox[2]-roi[0])*sx,(bbox[3]-roi[1])*sy],outline='orange',width=1)
            for kind,color in (('pupil','cyan'),('reflex','yellow')):
                p=r['points'][e+'_'+kind]
                if p['visibility']=='visible':
                    x,y=(p['xy'][0]-roi[0])*sx,(p['xy'][1]-roi[1])*sy
                    draw.ellipse([x-2,y-2,x+2,y+2],outline=color,width=1)
            for p in endpoints:
                if p is not None:
                    x,y=(p[0]-roi[0])*sx,(p[1]-roi[1])*sy;draw.line([x-3,y,x+3,y],fill='lime')
        overlays.append((Path(path).stem+'.png',canvas))
    summary={'reviewed_images':len(rows),'accepted_images':len(rows),'subjects':len({r['subject_id'] for r in rows.values()}),
             'visibility':dict(Counter(r['points'][k]['visibility'] for r in rows.values() for k in POINTS)),
             'capture_view':dict(Counter(r['capture_view'] for r in rows.values())),'orientation':dict(Counter(r['orientation'] for r in rows.values())),
             'iris_endpoint_pair_eyes':len(scale_candidates),'explicitly_scale_valid_eyes':0,
             'zero_separation_eyes':zero,'face_mesh_proposal_eyes':len(diagnostics),
             'face_mesh_proposal_all_visible_centers_inside':sum(all(v is True for v in d['proposal_visible_centers_inside'].values()) for d in diagnostics),
             'face_mesh_proposal_iris_endpoints_inside':sum(d['proposal_iris_endpoints_inside'] is True for d in diagnostics),
             'training_ready':False,'blockers':['Subject split not yet assigned.','Independent per-eye bbox anatomy review pending.','Optional iris endpoints lack explicit scale_valid review.'],
             'protected_files':len(protected),'protected_changes':changes(),'source_log_sha256':sha(LOG),'source_code_sha256':sha(Path(__file__)),
             'trained':False,'old_splits_modified':False,'test_evaluated':False}
    assert not summary['protected_changes']
    out.mkdir(parents=True);(out/'overlays').mkdir()
    for filename,image in overlays:image.save(out/'overlays'/filename)
    (out/'review_snapshot.jsonl').write_text(''.join(json.dumps(rows[m['relative_path']],ensure_ascii=False)+'\n' for m in manifest),encoding='utf-8')
    for filename,data in (('summary.json',summary),('per_eye_diagnostics.json',diagnostics),('iris_endpoint_candidates.json',scale_candidates),('protected_before.json',protected)):
        (out/filename).write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    lines=['# QC 12 ảnh full-face vừa chấm','',f'12/12 accepted; 12 người. Visibility: {summary["visibility"]}. Không có lỗi schema/tọa độ/ROI/hash.',
           '',f'FaceMesh proposal chứa cả hai tâm visible: {summary["face_mesh_proposal_all_visible_centers_inside"]}/24 mắt; chứa hai iris endpoints: {summary["face_mesh_proposal_iris_endpoints_inside"]}/24. Đây là containment trên 12 ảnh mới, không phải IoU/độ chính xác bbox hoặc độ chính xác CNN.',
           '',f'Đã có {len(scale_candidates)}/24 cặp iris endpoints. Tool center không có scale_valid; không tự nâng thành scale GT đã xác nhận.',
           '',f'{len(zero)} mắt có pupil/reflex trùng tọa độ; giữ nguyên annotation. Không suy ra nhãn normal, không tự sửa hoặc loại. Danh sách trong summary.json.',
           '',f'{len(protected)} file bảo vệ không đổi; raw log giữ nguyên. Chưa chia split, train, sửa crop/model hoặc dùng test.',
           '', '## Overlay','', 'Ảnh hiển thị ROI người chấm: orange bbox FaceMesh, cyan pupil, yellow reflex, green iris endpoints. Tọa độ nguồn giữ nguyên; overlay chỉ phục vụ review.',
           '', '## Tiếp theo','', 'Hoàn tất 9 iris train Pedseye. Sau đó review bbox riêng mỗi mắt và scale_valid cho 12 ảnh mới, khóa split theo người trước khi train. Disease labels tiếp tục unknown.']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
