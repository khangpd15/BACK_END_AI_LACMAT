"""Train-only crop/label diagnostic and frozen human QC queue; never edits labels."""
import argparse
import json
import math
from pathlib import Path
import random
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.workspace_paths import resolve_workspace_path
from research.hirschberg_localization.data import ROOT,sha,latest,image_path
from research.hirschberg_localization.eye_crops import crop_eye,to_crop,to_source
from research.hirschberg_localization.geometry import summarize
from scripts.hirschberg_localizer import prepare,inverse
from scripts.audit_hirschberg_localization_errors import write_csv

BASE=resolve_workspace_path(ROOT/'research/hirschberg_localization')
PRIOR=BASE/'runs/paired_pupil_weight2_seed31415_v1'
SNAPSHOT=BASE/'runs/resolution_finetune_pilot_seed31415_v1/development_snapshot.json'
SCALES=BASE/'runs/resolution_finetune_pilot_seed31415_v1/scale_snapshot.jsonl'
OUT=BASE/'audits/train_pupil_crop_label_qc_v1'


def geometry_metrics(xy,t,lb,width,height):
    local=to_crop(xy,t);sx,sy,left,top=lb
    heat=[local[0]*sx+left,local[1]*sy+top]
    restored=to_source(inverse(heat,lb),t)
    return {'local_xy':local,'heat_xy':heat,'inside_crop':0<=local[0]<width and 0<=local[1]<height,
            'margin_source_px':min(local[0],width-1-local[0],local[1],height-1-local[1]),
            'margin_input_px':min(local[0]*sx,(width-1-local[0])*sx,local[1]*sy,(height-1-local[1])*sy),
            'roundtrip_error':math.dist(xy,restored)}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=OUT);a=p.parse_args();out=a.output.resolve()
    if out.exists() or not out.is_relative_to(ROOT):p.error('New workspace output required')
    import cv2
    import numpy as np
    from PIL import Image,ImageDraw
    rows=[r for r in json.loads(SNAPSHOT.read_text()) if r['split']=='train'];assert len(rows)==134
    cached=json.loads((PRIOR/'train_only_diagnostics.json').read_text());scales=latest(SCALES)
    models={n:{(e['image'],e['eye']):e for e in d['paired_eyes']} for n,d in cached.items()}
    point_errors={(p['image'],p['eye'],p['kind']):p['error_px'] for p in cached['matched192']['points']}
    protected=json.loads((PRIOR/'protected_before.json').read_text())
    for f in PRIOR.rglob('*'):
        if f.is_file():protected[f.relative_to(ROOT).as_posix()]=sha(f)
    out.mkdir(parents=True);(out/'overlays').mkdir();(out/'blind').mkdir();records=[]
    for r in rows:
        assert sha(image_path(r['relative_path']))==r['image_sha256']
        with Image.open(image_path(r['relative_path'])) as im:image=im.convert('RGB')
        scale=scales.get(r['relative_path'])
        if scale:assert scale['image_sha256']==r['image_sha256']
        for eye in ('od','os'):
            crop,t=crop_eye(image,eye,r['orientation']);array,lb=prepare(crop,192);sx,sy,left,top=lb
            points={k:r['points'][eye+'_'+k] for k in ('pupil','reflex')};diagnostics={k:geometry_metrics(v['xy'],t,lb,crop.width,crop.height) for k,v in points.items() if v['visibility']=='visible'}
            e=models['matched192'].get((r['relative_path'],eye));old=models['retained'].get((r['relative_path'],eye))
            error=point_errors[r['relative_path'],eye,'pupil'];flags=[]
            pupil=diagnostics.get('pupil');iris_diameter=None;pupil_outside_iris_x=None
            if pupil and pupil['margin_input_px']<5:flags.append('pupil_near_half_crop_edge_5inputpx')
            if scale and scale['scale_valid'][eye]:
                l=scale['iris_endpoints'][eye+'_iris_left'];rr=scale['iris_endpoints'][eye+'_iris_right']
                iris_diameter=math.dist(l,rr)*sx
                if iris_diameter<16:flags.append('iris_horizontal_diameter_below16inputpx')
                if pupil:
                    x=points['pupil']['xy'][0];pupil_outside_iris_x=not min(l[0],rr[0])<=x<=max(l[0],rr[0])
                    if pupil_outside_iris_x:flags.append('pupil_outside_reviewed_iris_horizontal_extent')
            separation=math.dist(diagnostics['pupil']['heat_xy'],diagnostics['reflex']['heat_xy']) if len(diagnostics)==2 else None
            if separation is not None and separation<2.5:flags.append('GT_centers_closer_than_gaussian_sigma_not_label_error')
            gray=cv2.cvtColor(np.asarray(crop),cv2.COLOR_RGB2GRAY)
            rec={'image':r['relative_path'],'subject_id':r['subject_id'],'eye':eye,'split':'train','source':r['relative_path'].split('/')[0],
                 'image_sha256':r['image_sha256'],'orientation':r['orientation'],'source_size':list(image.size),'crop_size':list(crop.size),
                 'crop_transform':t,'letterbox':lb,'points':points,'geometry':diagnostics,'flags':flags,
                 'iris_diameter_input_px':iris_diameter,'pupil_outside_iris_horizontal_extent':pupil_outside_iris_x,
                 'GT_pair_separation_input_px':separation,'gt_zero_vector':separation==0 if separation is not None else None,
                 'crop_laplacian_variance':float(cv2.Laplacian(gray,cv2.CV_64F).var()),
                 'matched_pupil_error_px':error,'matched_pupil_error_input_px':math.hypot(e['pupil_error_xy'][0]*sx,e['pupil_error_xy'][1]*sy) if e else error*math.sqrt(sx*sy) if error is not None else None,
                 'matched_vector_error_px':e['vector_error'] if e else None,'retained_pupil_error_px':old['pupil_error'] if old else None,
                 'matched_prediction':{k:[points[k]['xy'][j]+e[k+'_error_xy'][j] for j in range(2)] for k in points} if e else None}
            records.append(rec)
    assert len(records)==268
    eligible=[r for r in records if r['matched_pupil_error_input_px'] is not None]
    # One eye/person, rank in model input units rather than mixing source resolutions.
    priority=[];seen=set()
    for r in sorted(eligible,key=lambda r:r['matched_pupil_error_input_px'],reverse=True):
        if r['subject_id'] not in seen:priority.append({**r,'selection_group':'high_pupil_error'});seen.add(r['subject_id'])
        if len(priority)==20:break
    remainder=[r for r in records if r['subject_id'] not in seen];rng=random.Random(31415);rng.shuffle(remainder);controls=[]
    for r in remainder:
        if r['subject_id'] not in seen:controls.append({**r,'selection_group':'random_control'});seen.add(r['subject_id'])
        if len(controls)==10:break
    queue=priority+controls;rng.shuffle(queue)
    for i,r in enumerate(queue,1):
        with Image.open(image_path(r['image'])) as im:image=im.convert('RGB')
        crop,t=crop_eye(image,r['eye'],r['orientation']);array,lb=prepare(crop,192)
        # Both panels use the canonical input orientation. Enlargement is display only.
        source=crop.copy();source.thumbnail((550,330));sx=source.width/crop.width;sy=source.height/crop.height
        input_image=Image.fromarray(np.uint8(np.clip(array.transpose(1,2,0)*255,0,255))).resize((384,384),Image.Resampling.NEAREST)
        sheet=Image.new('RGB',(980,445),'#171a20');sheet.paste(source,(10,50));sheet.paste(input_image,(580,50));draw=ImageDraw.Draw(sheet)
        draw.text((10,10),f'QC {i:02} | {r["eye"].upper()} | canonical source crop left / actual192 input x2 right',fill='white')
        sheet.save(out/'blind'/f'{i:02}.png')
        for k,color in [('pupil','lime'),('reflex','orange')]:
            if k not in r['geometry']:continue
            xy=r['geometry'][k]['local_xy'];hxy=r['geometry'][k]['heat_xy']
            for x,y in [(10+xy[0]*sx,50+xy[1]*sy),(580+2*hxy[0],50+2*hxy[1])]:draw.line((x-5,y,x+5,y),fill=color,width=2);draw.line((x,y-5,x,y+5),fill=color,width=2)
        draw.text((10,405),'HUMAN GT ONLY: pupil green / reflex orange. CNN predictions hidden. No automatic relabel.',fill='white')
        sheet.save(out/'overlays'/f'{i:02}.png');r['review_id']=i
    margin=[d['pupil']['margin_input_px'] for r in records if 'pupil' in (d:=r['geometry'])]
    summary={'train_images':134,'train_eyes':268,'queue_eyes':30,'queue_subjects':len(seen),'selection':{'high_pupil_error':20,'random_control':10},
             'flags':{f:sum(f in r['flags'] for r in records) for f in sorted({f for r in records for f in r['flags']})},
             'GT_outside_crop':sum(not v['inside_crop'] for r in records for v in r['geometry'].values()),
             'max_roundtrip_error':max(v['roundtrip_error'] for r in records for v in r['geometry'].values()),
             'pupil_crop_margin_input_px':summarize(margin),'iris_diameter_input_px':summarize([r['iris_diameter_input_px'] for r in records if r['iris_diameter_input_px'] is not None]),
             'human_review_pending':30,'label_errors_confirmed':0,'test_used':False,'validation_used':False,'trained':False}
    changed=[name for name,h in protected.items() if not (resolve_workspace_path(ROOT/name)).is_file() or sha(resolve_workspace_path(ROOT/name))!=h];assert not changed
    for name,data in [('all_train_eyes.json',records),('review_queue.json',queue),('summary.json',summary),('protected_before.json',protected),
                      ('config.json',{'source_sha256':sha(Path(__file__)),'snapshot_sha256':sha(SNAPSHOT),'scales_sha256':sha(SCALES),'cached_train_diagnostics_sha256':sha(PRIOR/'train_only_diagnostics.json')}),
                      ('verification.json',{'protected_count':len(protected),'protected_changes':changed})]:
        (out/name).write_text(json.dumps(data,indent=2),encoding='utf-8')
    write_csv(out/'review_queue.csv',[{k:r[k] for k in ('review_id','image','subject_id','eye','selection_group','matched_pupil_error_px','matched_pupil_error_input_px','iris_diameter_input_px','flags')} for r in queue])
    lines=['# Audit train pupil / crop / labels','',json.dumps(summary,indent=2),'',
           'Flags là dấu hiệu cần xem, không là kết luận nhãn sai. Laplacian variance chỉ mô tả whole-crop texture, không xác định pupil blur. Iris scale chỉ có trên một phần train; không suy ra pupil diameter từ iris. GT separation dưới Gaussian sigma và zero vector có thể hợp lệ.',
           '', 'Queue:20 mắt có pupil error cao nhất tính theo input192, tối đa1 mắt/người;10 random control từ người còn lại, shuffled cố định seed31415. Đây là queue chọn theo lỗi, không dùng để ước lượng tỷ lệ lỗi toàn dataset. Chỉ train, không val/test/fullface12.',
           '', 'Review blind/*.png trước để đánh giá crop/độ rõ pupil; overlays/*.png sau để xem GT pupil xanh và reflex cam. CNN predictions không hiển thị. Ghi uncertain khi không thấy rõ pupil; không ép đoán hoặc sửa nhãn tự động. Review queue immutable; QC được ghi vào log riêng.',
           '', f'{len(protected)} protected files unchanged. Không train, không thay crop/algorithm/annotations/checkpoints.']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
