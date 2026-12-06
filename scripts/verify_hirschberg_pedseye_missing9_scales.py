"""Verify nine train-only scale reviews and freeze a separate merged snapshot."""
import argparse
import json
import math
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.workspace_paths import resolve_workspace_path
from research.hirschberg_localization.data import ROOT,latest,sha,image_path
from research.hirschberg_localization.eye_crops import crop_eye
from scripts.hirschberg_pedseye_missing_scale_review import LOG,QUEUE,REVIEWS,SPEC
from scripts.verify_hirschberg_added25_scales import validate_eye


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();out=args.output.resolve()
    if out.exists() or not out.is_relative_to(ROOT):parser.error('New workspace output required')
    prior=resolve_workspace_path(ROOT/'research/hirschberg_localization/audits/fullface12_annotation_qc_v1')
    protected=json.loads((prior/'protected_before.json').read_text())
    for p in prior.rglob('*'):
        if p.is_file():protected[p.relative_to(ROOT).as_posix()]=sha(p)
    old_snapshot=resolve_workspace_path(ROOT/'research/hirschberg_localization/audits/added25_scale_qc_v1/scale_snapshot.jsonl')
    for p in (LOG,old_snapshot,QUEUE,SPEC,REVIEWS):protected[p.relative_to(ROOT).as_posix()]=sha(p)
    changes=lambda:[p for p,h in protected.items() if not (resolve_workspace_path(ROOT/p)).is_file() or sha(resolve_workspace_path(ROOT/p))!=h]
    assert not changes()
    spec=json.loads(SPEC.read_text())
    for p,h in spec['protected_inputs'].items():assert sha(resolve_workspace_path(ROOT/p))==h
    new=latest(LOG);old=latest(old_snapshot);centers=latest(REVIEWS)
    queue=[json.loads(l) for l in QUEUE.read_text().splitlines()]
    assert len(new)==9 and set(new)=={q['relative_path'] for q in queue} and not set(old)&set(new)
    results=[];warnings=[]
    from PIL import Image,ImageDraw
    overlays=[]
    for q in queue:
        path=q['relative_path'];r=new[path];c=centers[path]
        assert c['split']=='train' and q['verified_split']=='train'
        assert r['decision']=='accepted' and r['coordinate_space']=='stored_source_pixels'
        assert r['scale_method']=='human_horizontal_iris_endpoints' and r['center_annotations_modified'] is False
        assert r['annotator'].strip() and r['timestamp'] and r['reviews_sha256']==sha(REVIEWS)
        assert r['image_sha256']==q['sha256']==c['image_sha256']==sha(image_path(path))
        with Image.open(image_path(path)) as source:image=source.convert('RGB')
        canvas=image.copy();draw=ImageDraw.Draw(canvas)
        for eye in ('od','os'):
            _,transform=crop_eye(image,eye,c['orientation'])
            checked=validate_eye(r,eye,image.width,image.height,transform['bbox'])
            entry={'image':path,'eye':eye,'split':'train',**checked,'warnings':[]}
            if checked['valid']:
                a,b=[r['iris_endpoints'][eye+'_iris_'+side] for side in ('left','right')]
                if checked['tilt_deg']>15:entry['warnings'].append('endpoint tilt >15 degrees')
                pupil=c['points'][eye+'_pupil']
                if pupil['visibility']=='visible' and math.dist(pupil['xy'],[(a[0]+b[0])/2,(a[1]+b[1])/2])>checked['radius']:
                    entry['warnings'].append('pupil outside iris midpoint radius; review only')
                draw.line([tuple(a),tuple(b)],fill='lime',width=2)
            for kind,color in (('pupil','cyan'),('reflex','yellow')):
                p=c['points'][eye+'_'+kind]
                if p['visibility']=='visible':
                    x,y=p['xy'];draw.ellipse([x-2,y-2,x+2,y+2],outline=color,width=1)
            results.append(entry)
            if entry['warnings']:warnings.append(entry)
        overlays.append((Path(path).stem+'.png',canvas))
    merged={**old,**new};ped={p:r for p,r in merged.items() if p.startswith('dataset_by_pedseye_manifest/')}
    fullface=latest(resolve_workspace_path(ROOT/'data/processed/hirschberg_fullface12_localization_reviews_v1.jsonl'))
    summary={'new_images':9,'new_train_images':9,'new_val_images':0,'new_test_images':0,
             'new_valid_scale_eyes':sum(r['valid'] for r in results),'new_invalid_scale_eyes':sum(not r['valid'] for r in results),
             'warnings':warnings,'merged_scale_images':len(merged),
             'merged_scale_valid_eyes':sum(sum(r['scale_valid'].values()) for r in merged.values()),
             'pedseye_scale_reviewed_images':len(ped),'pedseye_scale_valid_eyes':sum(sum(r['scale_valid'].values()) for r in ped.values()),
             'pedseye_remaining_unreviewed_train_val':[p for p,r in centers.items() if p.startswith('dataset_by_pedseye_manifest/') and r['split'] in ('train','val') and p not in merged],
             'fullface12_explicit_scale_validity':'pending; optional endpoints remain separate and are not merged',
             'fullface12_centers_images':len(fullface),'protected_files':len(protected),'protected_changes':changes(),
             'source_code_sha256':sha(Path(__file__)),'input_hashes':{p.relative_to(ROOT).as_posix():sha(p) for p in (LOG,old_snapshot,QUEUE,REVIEWS)},
             'trained':False,'default_crop_modified':False,'old_split_modified':False,'test_evaluated':False}
    assert not summary['protected_changes']
    out.mkdir(parents=True);(out/'overlays').mkdir()
    for filename,image in overlays:image.save(out/'overlays'/filename)
    (out/'scale_snapshot.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for p,r in sorted(merged.items())),encoding='utf-8')
    for filename,value in (('summary.json',summary),('per_eye_qc.json',results),('protected_before.json',protected)):
        (out/filename).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    lines=['# QC iris 9 train Pedseye','',
           f'9/9 ảnh hoàn tất, {summary["new_valid_scale_eyes"]}/18 mắt scale valid; {summary["new_invalid_scale_eyes"]} invalid. Kiểm tra hash, endpoints, radius và phía mắt đều đạt. Cờ diagnostic: {len(warnings)}.',
           '',f'Pedseye hiện có {len(ped)}/55 ảnh train/val đã review iris; {summary["pedseye_scale_valid_eyes"]} mắt có scale valid. Reviewed không có nghĩa mọi mắt đều valid; giữ nguyên cờ invalid.',
           '',f'Snapshot mới gộp {len(merged)} ảnh, {summary["merged_scale_valid_eyes"]} mắt valid từ log cũ, added25 và missing9. Log/snapshot trước giữ nguyên. Không gộp scale tùy chọn chưa xác nhận của fullface12.',
           '', '12 ảnh test Pedseye chưa review iris được giữ nguyên và không dùng ở bước development này.',
           '',f'{len(protected)} file được bảo vệ không đổi; chưa train, sửa split, crop, checkpoint hoặc classifier.',
           '', '## Tiếp theo','', 'Fullface12 đã có center và optional iris endpoints. Cần xác nhận scale_valid và bbox mắt trước khi dùng làm tham chiếu detector; chưa khóa split nên chưa training-ready. Không cần chấm lại 4 tâm hoặc endpoints đã lưu nếu đúng.',
           '', 'Overlays: pupil cyan, reflex yellow, iris endpoints green. Đây là diagnostic annotation, không phải CNN prediction hoặc nhãn bệnh.']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
