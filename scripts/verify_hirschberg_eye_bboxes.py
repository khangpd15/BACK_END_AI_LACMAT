"""QC the independent human bbox pilot; write diagnostics only, never training crops."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.workspace_paths import resolve_workspace_path
from research.hirschberg_localization.data import ROOT,sha,image_path,check_record,latest
from research.hirschberg_localization.eye_crops import crop_eye,to_crop,to_source
from research.hirschberg_localization.geometry import radius_from_endpoints,summarize
from scripts.hirschberg_localizer import prepare,inverse
from scripts.hirschberg_eye_bbox_review import SNAPSHOT,QUEUE,LOG,latest_eyes,bbox_errors,DECISIONS
from scripts.audit_hirschberg_localization_errors import write_csv,heat_xy


def proposed_transform(bbox,eye,orientation):
    left=(eye=='od')==(orientation=='unmirrored')
    return {'bbox':list(bbox),'horizontal_flip':not left,'crop_width':bbox[2]-bbox[0]}


def centers_inside(row,eye,bbox):
    result={}
    for kind in ('pupil','reflex'):
        point=row['points'][eye+'_'+kind];xy=point['xy']
        result[kind]=(bbox[0]<=xy[0]<bbox[2] and bbox[1]<=xy[1]<bbox[3]) if bbox is not None and point['visibility']=='visible' else None
    return result


def center_diagnostics(row,eye,transform,letterbox):
    points={kind:row['points'][eye+'_'+kind] for kind in ('pupil','reflex')}
    mapped={kind:heat_xy(p['xy'],transform,letterbox) if p['visibility']=='visible' else None for kind,p in points.items()}
    margins=[];residuals=[]
    sx,sy,left,top=letterbox;x0,y0,x1,y1=transform['bbox']
    for kind,point in points.items():
        if point['visibility']!='visible':continue
        x,y=to_crop(point['xy'],transform)
        margins.append(min(x*sx,(transform['crop_width']-1-x)*sx,y*sy,(y1-y0-1-y)*sy))
        recovered=to_source(inverse(mapped[kind],letterbox),transform)
        residuals.append(math.dist(recovered,point['xy']))
    return {'separation_heat_px':math.dist(mapped['pupil'],mapped['reflex']) if all(p is not None for p in mapped.values()) else None,
            'min_gt_margin_heat_px':min(margins) if margins else None,
            'max_roundtrip_px':max(residuals,default=0)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();out=args.output.resolve()
    if not out.is_relative_to(ROOT) or out.exists():parser.error('New workspace output required')
    base=resolve_workspace_path(ROOT/'research/hirschberg_localization')
    scale_qc=base/'audits/added25_scale_qc_v1'
    protected=json.loads((scale_qc/'protected_before.json').read_text(encoding='utf-8'))
    assert all(sha(resolve_workspace_path(ROOT/p))==digest for p,digest in protected.items())
    for path in scale_qc.rglob('*'):
        if path.is_file():protected[path.relative_to(ROOT).as_posix()]=sha(path)
    for path in (LOG,SNAPSHOT,QUEUE):protected[path.relative_to(ROOT).as_posix()]=sha(path)
    snapshot=json.loads(SNAPSHOT.read_text(encoding='utf-8'));by_path={r['relative_path']:r for r in snapshot}
    priority=json.loads(QUEUE.read_text(encoding='utf-8'))['top16'];reviewed=latest_eyes(LOG)
    assert len(priority)==16 and set(reviewed)=={(q['image'],q['eye']) for q in priority}
    scales=latest(scale_qc/'scale_snapshot.jsonl')
    from PIL import Image,ImageDraw
    import numpy as np
    results=[];overlays=[];flags=[]
    # Validate all records before creating output.
    for q in priority:
        path,eye=q['image'],q['eye'];row=by_path[path];record=reviewed[path,eye]
        assert not check_record(row) and row['split'] in ('train','val')
        assert record['decision']=='reviewed' and record['current_crop_qc'] in DECISIONS
        assert record['snapshot_sha256']==sha(SNAPSHOT) and record['queue_sha256']==sha(QUEUE)
        assert record['image_sha256']==row['image_sha256']==sha(image_path(path))
        assert record['subject_id']==row['subject_id'] and record['orientation']==row['orientation'] and record['split']==row['split']
        assert record['coordinate_space']=='stored_source_pixels' and record['bbox_method']=='human_visible_eye_anatomy_no_gt_or_cnn_display'
        assert record['gt_centers_displayed'] is False and record['cnn_predictions_displayed'] is False
        assert record['center_annotations_modified'] is False and record['training_crop_modified'] is False
        assert record['annotator'].strip() and record['timestamp']
        with Image.open(image_path(path)) as source:image=source.convert('RGB')
        assert record['source_size']==list(image.size)
        old_crop,old_transform=crop_eye(image,eye,row['orientation'])
        assert record['current_half_bbox_xyxy']==list(old_transform['bbox'])
        bbox=record['bbox_xyxy']
        if bbox is not None or record['current_crop_qc']!='uncertain':
            assert not bbox_errors(bbox,image.width,image.height,eye,row['orientation'])
        if record['current_crop_qc']=='uncertain':assert record['notes'].strip()
        inside=centers_inside(row,eye,bbox)
        assert inside==record['gt_centers_inside_bbox']
        item={'image':path,'eye':eye,'subject_id':row['subject_id'],'split':row['split'],
              'current_crop_qc':record['current_crop_qc'],'bbox_xyxy':bbox,'old_bbox_xyxy':list(old_transform['bbox']),
              'pupil_inside':inside['pupil'],'reflex_inside':inside['reflex'],'notes':record['notes']}
        old_array,old_lb=prepare(old_crop,192)
        old_geo=center_diagnostics(row,eye,old_transform,old_lb)
        scale=scales.get(path);radius=None
        if scale and scale['decision']=='accepted' and scale['image_sha256']==row['image_sha256'] and scale['scale_valid'].get(eye):
            radius=radius_from_endpoints(scale['iris_endpoints'][eye+'_iris_left'],scale['iris_endpoints'][eye+'_iris_right'],image.width,image.height)
        item.update(iris_radius=radius,old_separation_heat_px=old_geo['separation_heat_px'],old_min_gt_margin_heat_px=old_geo['min_gt_margin_heat_px'],
                    old_iris_diameter_heat_px=2*radius*math.sqrt(old_lb[0]*old_lb[1]) if radius else None)
        if bbox is not None:
            t=proposed_transform(bbox,eye,row['orientation'])
            crop=image.crop(bbox)
            if t['horizontal_flip']:crop=crop.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            array,lb=prepare(crop,192);geo=center_diagnostics(row,eye,t,lb)
            area=(bbox[2]-bbox[0])*(bbox[3]-bbox[1]);old_area=old_crop.width*old_crop.height
            item.update(proposed_area_over_old=area/old_area,new_separation_heat_px=geo['separation_heat_px'],
                        new_min_gt_margin_heat_px=geo['min_gt_margin_heat_px'],
                        new_iris_diameter_heat_px=2*radius*math.sqrt(lb[0]*lb[1]) if radius else None,
                        linear_scale_gain=math.sqrt(lb[0]*lb[1]/(old_lb[0]*old_lb[1])),
                        max_roundtrip_px=max(old_geo['max_roundtrip_px'],geo['max_roundtrip_px']))
            # These are QC flags, not automatic bbox/label repairs or clinical thresholds.
            warnings=[]
            if any(v is False for v in inside.values()):warnings.append('visible_GT_outside_bbox')
            if geo['min_gt_margin_heat_px'] is not None and geo['min_gt_margin_heat_px']<2.5:warnings.append('GT_within_one_sigma_of_crop_edge')
            if radius:
                endpoints=[scale['iris_endpoints'][eye+'_iris_'+side] for side in ('left','right')]
                if not all(bbox[0]<=p[0]<bbox[2] and bbox[1]<=p[1]<bbox[3] for p in endpoints):warnings.append('reviewed_iris_endpoint_outside_bbox')
            if warnings:flags.append({'image':path,'eye':eye,'warnings':warnings})
            item['qc_flags']=warnings
            # GT visible only now, after the independent rectangle was saved.
            canvas=Image.new('RGB',(800,460),'#171a20');draw=ImageDraw.Draw(canvas)
            draw.text((8,6),f"{len(results)+1:02d} {row['split']} {eye.upper()} {Path(path).name} | {record['current_crop_qc']}",fill='white')
            draw.text((8,24),'Current half input LEFT / proposed bbox input RIGHT | Pupil cyan / Reflex yellow | display only x2',fill='white')
            for offset,a,tr,letterbox in ((8,old_array,old_transform,old_lb),(408,array,t,lb)):
                panel=Image.fromarray(np.rint(a.transpose(1,2,0)*255).astype('uint8')).resize((384,384),Image.Resampling.NEAREST)
                d=ImageDraw.Draw(panel)
                for kind,color in (('pupil','cyan'),('reflex','yellow')):
                    point=row['points'][eye+'_'+kind]
                    if point['visibility']=='visible':
                        x,y=[v*2 for v in heat_xy(point['xy'],tr,letterbox)]
                        d.ellipse((x-4,y-4,x+4,y+4),outline=color,width=2)
                canvas.paste(panel,(offset,48))
            draw.text((8,438),f"Scale gain {item['linear_scale_gain']:.2f}x | area {item['proposed_area_over_old']:.3f} | GT margin {item['new_min_gt_margin_heat_px']:.2f} heat px",fill='white')
            overlays.append((f'{len(results)+1:02d}_{row["split"]}_{eye}.png',canvas))
        else:
            item.update({k:None for k in ('proposed_area_over_old','new_separation_heat_px','new_min_gt_margin_heat_px','new_iris_diameter_heat_px','linear_scale_gain','max_roundtrip_px')})
            item['qc_flags']=['uncertain_without_bbox'];flags.append({'image':path,'eye':eye,'warnings':item['qc_flags']})
        results.append(item)
    assert all(r['max_roundtrip_px'] is None or r['max_roundtrip_px']<1e-8 for r in results)
    counts=dict(Counter(r['current_crop_qc'] for r in results))
    summary={'eyes_reviewed':len(results),'images':len({r['image'] for r in results}),'qc_decisions':counts,
             'visible_gt_outside_bbox':sum(any(r[k] is False for k in ('pupil_inside','reflex_inside')) for r in results),
             'bbox_qc_flags':flags,'metrics':{k:summarize([r[k] for r in results if r[k] is not None]) for k in
                 ('proposed_area_over_old','linear_scale_gain','old_separation_heat_px','new_separation_heat_px','new_min_gt_margin_heat_px','old_iris_diameter_heat_px','new_iris_diameter_heat_px')},
             'coverage':{'train_eyes_reviewed':sum(r['split']=='train' for r in results),'train_eyes_total':268,
                         'val_eyes_reviewed':sum(r['split']=='val' for r in results),'val_eyes_total':46,'test':0},
             'training_ready':False,'training_blocker':'Pilot covers 4/268 training eyes; full, consistent independent crop policy and prespecified control required',
             'input_sha256':{p.relative_to(ROOT).as_posix():sha(p) for p in (LOG,SNAPSHOT,QUEUE,scale_qc/'scale_snapshot.jsonl')},
             'source_code_sha256':{'scripts/verify_hirschberg_eye_bboxes.py':sha(Path(__file__))},
             'limitations':['Error-selected pilot, not representative crop success or unseen-subject evaluation.',
                           'Scale gain is geometric; no CNN accuracy gain is measured or promised.',
                           'Human bbox can be a QC reference; inference requires an independent, consistent crop source.',
                           'Bbox does not undo unknown upstream aspect-ratio distortion.'],
             'checks':{'protected_count':len(protected),'protected_changes':[],'centers_modified':False,
                       'training_crops_modified':False,'trained':False,'classifier_modified':False,'test_evaluated':False}}
    assert all(sha(resolve_workspace_path(ROOT/p))==digest for p,digest in protected.items())
    out.mkdir(parents=True);(out/'overlays').mkdir()
    for name,canvas in overlays:canvas.save(out/'overlays'/name)
    write_csv(out/'bbox_qc.csv',results)
    with (out/'bbox_snapshot.jsonl').open('x',encoding='utf-8') as handle:
        for q in priority:handle.write(json.dumps(reviewed[q['image'],q['eye']],ensure_ascii=False)+'\n')
    (out/'protected_before.json').write_text(json.dumps(protected,indent=2),encoding='utf-8')
    (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    lines=['# QC bbox pilot Hirschberg','',
           f"Đã review {len(results)} mắt trên {summary['images']} ảnh: {counts.get('current_crop_ok',0)} half-crop OK, {counts.get('needs_adjustment',0)} cần chỉnh, {counts.get('uncertain',0)} chưa chắc. Đây là đánh giá crop hiện tại; khung đề xuất lưu riêng.",'',
           f"BBox đề xuất ngoài ảnh/sai mắt: 0. Mắt có GT visible ngoài bbox: {summary['visible_gt_outside_bbox']}. Cờ mép crop/iris cần kiểm tra: {len(flags)} mắt.",'',
           '## Tín hiệu trên đầu vào 192 — diagnostic hình học','',
           '| Metric | Count | Mean | Median |','|---|---|---|---|']
    for key,metric in summary['metrics'].items():
        fmt=lambda v:f'{v:.4f}' if v is not None else 'unknown'
        lines.append('| '+' | '.join([key,str(metric['count']),fmt(metric['mean']),fmt(metric['median'])])+' |')
    lines+=['','Tăng scale không phải tăng accuracy. Không chạy CNN trên crop mới rồi chọn policy theo validation; không train, đổi loss/architecture, hoặc thay half-crop mặc định.','',
            '## Crop hiện tại cần chỉnh','']
    for r in results:
        if r['current_crop_qc']=='needs_adjustment':lines.append(f"- `{r['image']}` {r['eye']}: proposed bbox {r['bbox_xyxy']}.")
    lines+=['','## Cờ cần review','',json.dumps(flags,ensure_ascii=False,indent=2),'','## Ảnh đối chiếu','',
            'GT chỉ được vẽ sau khi bbox độc lập đã lưu. Hai panel đều dùng letterbox hiện có, phóng x2 nearest-neighbor để xem lưới; ảnh nguồn không thay đổi.','']
    for i,(name,canvas) in enumerate(overlays,1):lines.append(f'- [Overlay {i}](overlays/{name})')
    lines+=['','## Điều kiện trước thí nghiệm crop','',
            'Chưa training-ready: chỉ 4/268 mắt train và 12/46 mắt validation có bbox. Không dùng bbox riêng cho vài ca lỗi rồi để các ca khác half-crop và gọi là đối chứng crop sạch.','',
            'Hướng tiếp theo là benchmark một detector/crop proposal độc lập với GT trên bbox pilot, báo cả failure và coverage, rồi review policy trên toàn bộ train/validation. Nếu dùng bbox người chấm, cần coverage nhất quán trước train. Model hiện tại và classifier giữ nguyên.','',
            f"{len(protected)} file bảo vệ không đổi; bbox log/snapshot mới không sửa center annotation. Không dùng test. Pilot chọn từ lỗi validation nên không đánh giá clinical accuracy hoặc external generalization."]
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps({k:summary[k] for k in ('eyes_reviewed','images','qc_decisions','visible_gt_outside_bbox','bbox_qc_flags','metrics','coverage','training_ready','checks')},indent=2))


if __name__=='__main__':main()
