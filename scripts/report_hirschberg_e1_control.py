"""Paired E1/E0 Added-25 evaluation with original decoder and soft-coordinate diagnostics."""
import argparse
import csv
import json
import os
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.workspace_paths import resolve_workspace_path
from research.hirschberg_localization.data import ROOT, sha, image_path, latest
from research.hirschberg_localization.geometry import radius_from_endpoints, summarize
from research.hirschberg_localization.eye_crops import crop_eye, to_source
from scripts.hirschberg_localizer import network, prepare, inverse
from scripts.hirschberg_eye_localizer import predict_eyes
from scripts.hirschberg_vector_loss import spatial_expectation
from scripts.hirschberg_e0_matched_control import weights_digest
from scripts.report_hirschberg_e0_control import clustered_interval
from scripts.audit_added25_vector_regression import group_summary, cancellation, delta, norm, angular_error


def soft_centers(model,image,orientation,torch):
    result={}
    for eye in ('od','os'):
        crop,transform=crop_eye(image,eye,orientation)
        array,letterbox=prepare(crop,192)
        with torch.no_grad():
            logits,_=model(torch.tensor(array[None]))
            centers=spatial_expectation(logits,torch)[0].tolist()
        for kind,xy in zip(('pupil','reflex'),centers):
            result[eye+'_'+kind]=to_source(inverse(xy,letterbox),transform)
    return result


def compare_rows(val,models,scales,torch):
    from PIL import Image
    rows=[]
    for source_row in val:
        with Image.open(image_path(source_row['relative_path'])) as source:image=source.convert('RGB')
        predicted={n:predict_eyes(m,image,source_row['orientation'],192,torch,'cpu') for n,m in models.items()}
        soft={n:soft_centers(m,image,source_row['orientation'],torch) for n,m in models.items()}
        scale=scales.get(source_row['relative_path']);radii={eye:None for eye in ('od','os')}
        if scale and scale['decision']=='accepted' and scale['image_sha256']==source_row['image_sha256']:
            for eye in radii:
                if scale['scale_valid'].get(eye):radii[eye]=radius_from_endpoints(scale['iris_endpoints'].get(eye+'_iris_left'),scale['iris_endpoints'].get(eye+'_iris_right'),image.width,image.height)
        for eye in ('od','os'):
            row={'image':source_row['relative_path'],'subject_id':source_row['subject_id'],
                 'eye':eye,'class_label':source_row['class_label'],'iris_radius':radii[eye]}
            row['paired']=all(source_row['points'][eye+'_'+k]['visibility']=='visible' for k in ('pupil','reflex'))
            for kind in ('pupil','reflex'):
                key=eye+'_'+kind;truth=source_row['points'][key]
                row['gt_'+kind]=truth['xy'];row['gt_'+kind+'_visibility']=truth['visibility']
                for name in models:
                    p=predicted[name][key];row[name+'_'+kind]=p['peak_xy']
                    row[name+'_'+kind+'_soft']=soft[name][key]
                    row[name+'_'+kind+'_visibility']=p['visibility'];row[name+'_'+kind+'_in_image']=p['in_image']
                    row[name+'_'+kind+'_heatmap_peak']=p['heatmap_peak']
                    transform=p['crop_transform'];sx,sy,px,py=p['letterbox_transform']
                    cx=p['peak_xy'][0]-transform['bbox'][0]
                    if transform['horizontal_flip']:cx=transform['crop_width']-1-cx
                    row[name+'_'+kind+'_heat_xy']=[cx*sx+px,(p['peak_xy'][1]-transform['bbox'][1])*sy+py]
                    visible=truth['visibility']=='visible'
                    error=delta(p['peak_xy'],truth['xy']) if visible else None
                    row[name+'_'+kind+'_error_xy']=error
                    row[name+'_'+kind+'_error']=norm(error) if error is not None else None
                    row[name+'_'+kind+'_soft_argmax_gap']=norm(delta(p['peak_xy'],soft[name][key])) if visible else None
            row['gt_vector']=delta(row['gt_reflex'],row['gt_pupil']) if row['paired'] else None
            for name in models:
                vector=delta(row[name+'_reflex'],row[name+'_pupil']);row[name+'_vector']=vector
                softvector=delta(row[name+'_reflex_soft'],row[name+'_pupil_soft']);row[name+'_soft_vector']=softvector
                row[name+'_vector_error']=norm(delta(vector,row['gt_vector'])) if row['paired'] else None
                row[name+'_soft_vector_error']=norm(delta(softvector,row['gt_vector'])) if row['paired'] else None
                row[name+'_magnitude_error']=abs(norm(vector)-norm(row['gt_vector'])) if row['paired'] else None
                row[name+'_angular_error_deg']=angular_error(vector,row['gt_vector']) if row['paired'] else None
                row[name+'_normalized_vector_error']=row[name+'_vector_error']/radii[eye] if row['paired'] and radii[eye] else None
                row[name+'_soft_normalized_vector_error']=row[name+'_soft_vector_error']/radii[eye] if row['paired'] and radii[eye] else None
            row['vector_delta']=row['new_vector_error']-row['old_vector_error'] if row['paired'] else None
            rows.append(row)
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    args=parser.parse_args();folder=args.run.resolve()
    if not folder.is_relative_to(ROOT):parser.error('Workspace run required')
    out=folder/'analysis'
    if out.exists() or (folder/'REPORT.md').exists():parser.error('Refusing to overwrite analysis/report')
    protocol=json.loads((folder/'protocol.json').read_text(encoding='utf-8'))
    complete=json.loads((folder/'completion.json').read_text(encoding='utf-8'))
    assert complete['completed_steps']==1120 and complete['matched_e0_batches'] and not complete['protected_changes']
    control=resolve_workspace_path(ROOT/protocol['control_relative_path']);baseline=control/'added25'
    assert sha(control/'protocol.json')==protocol['control_protocol_sha256']
    assert sha(baseline/'development_snapshot.json')==protocol['control_snapshot_sha256']
    assert sha(baseline/'exposures.json')==protocol['control_exposures_sha256']
    snapshots=json.loads((folder/'development_snapshot.json').read_text(encoding='utf-8'))
    assert snapshots==json.loads((baseline/'development_snapshot.json').read_text(encoding='utf-8'))
    val=[r for r in snapshots if r['split']=='val'];assert len(val)==23
    exposures=json.loads((folder/'exposures.json').read_text(encoding='utf-8'))
    original_exposures=json.loads((baseline/'exposures.json').read_text(encoding='utf-8'))
    assert all(exposures[k]==original_exposures[k] for k in ('total','min','max','stream_sha256','rows'))
    assert sum(r['times_seen'] for r in exposures['rows'])==8960
    protected=json.loads((folder/'protected_before.json').read_text(encoding='utf-8'))
    assert not [p for p,d in protected.items() if sha(resolve_workspace_path(ROOT/p))!=d]
    assert all(sha(resolve_workspace_path(ROOT/p))==d for p,d in protocol['source_code_sha256'].items())
    import torch
    from PIL import Image,ImageDraw
    torch.set_num_threads(2)
    assert weights_digest(torch.load(folder/'initial.pt',map_location='cpu',weights_only=True)['state_dict'])==protocol['initial_weights_sha256']
    assert weights_digest(torch.load(baseline/'initial.pt',map_location='cpu',weights_only=True)['state_dict'])==protocol['initial_weights_sha256']
    scales_path=resolve_workspace_path(ROOT/'data/processed/hirschberg_iris_scale_reviews.jsonl')
    assert sha(scales_path)==protocol['scales_sha256'];scales=latest(scales_path)
    out.mkdir();overlays=out/'overlays';overlays.mkdir()
    milestones=[];flat=[]
    for step in protocol['milestones']:
        checkpoints={name:torch.load(path/f'step_{step:04d}.pt',map_location='cpu',weights_only=True)
                     for name,path in (('old',baseline),('new',folder))}
        assert checkpoints['old']['sampler_state']==checkpoints['new']['sampler_state']
        models={}
        for name,c in checkpoints.items():
            assert c['step']==step and c['sampler_state']['seen']==step*8
            assert c['initial_weights_sha256']==protocol['initial_weights_sha256']
            assert c['architecture']==protocol['architecture'] and c['size']==192
            assert c['protocol_sha256']==sha((control if name=='old' else folder)/'protocol.json')
            assert all(int(v['step'])==step for v in c['optimizer_state_dict']['state'].values())
            m=network(torch,spatial_logits=True,targets=2);m.load_state_dict(c['state_dict']);m.eval();models[name]=m
        rows=compare_rows(val,models,scales,torch)
        for row in rows:row['step']=step
        summary=group_summary(rows);confusion={}
        for name,path in (('old',baseline),('new',folder)):
            summary[name].pop('vector_error_heat_px')
            summary[name]['soft_vector_error']=summarize([r[name+'_soft_vector_error'] for r in rows if r['paired']])
            summary[name]['soft_normalized_vector_error']=summarize([r[name+'_soft_normalized_vector_error'] for r in rows if r[name+'_soft_normalized_vector_error'] is not None])
            summary[name]['soft_argmax_center_gap']=summarize([r[name+'_'+k+'_soft_argmax_gap'] for r in rows for k in ('pupil','reflex') if r[name+'_'+k+'_soft_argmax_gap'] is not None])
            metrics=json.loads((path/f'validation_step_{step:04d}.json').read_text(encoding='utf-8'))
            assert abs(summary[name]['vector_error']['mean']-metrics['summary']['vector_error_px']['mean'])<1e-8
            assert abs(summary[name]['normalized_vector_error']['mean']-metrics['summary']['vector_error_over_iris_radius']['mean'])<1e-8
            assert abs(summary[name]['center_error']['mean']-metrics['center_error_px']['mean'])<1e-8
            confusion[name]=metrics['visibility_confusion']
        point={'step':step,'summary':summary,'visibility_confusion':confusion,
            'paired_point_error':{n:{k:sum(r[n+'_'+k+'_error'] for r in rows if r['paired'])/42 for k in ('pupil','reflex')} for n in models},
            'cancellation':{n:cancellation(rows,n) for n in models},
            'pupil_horizontal_edge_peaks':{n:sum(r['paired'] and (r[n+'_pupil_heat_xy'][0]<.5 or r[n+'_pupil_heat_xy'][0]>190.5) for r in rows) for n in models},
            'predicted_points_outside_image':{n:sum(not r[n+'_'+k+'_in_image'] for r in rows for k in ('pupil','reflex')) for n in models},
            'by_class':{label:group_summary([r for r in rows if r['class_label']==label]) for label in ('normal','esotropia','exotropia')}}
        worst=sorted([r for r in rows if r['paired']],key=lambda r:max(r['old_vector_error'],r['new_vector_error']),reverse=True)[:4]
        point['worst_eyes']=worst
        for rank,row in enumerate(worst,1):
            with Image.open(image_path(row['image'])) as source:canvas=source.convert('RGB')
            draw=ImageDraw.Draw(canvas);radius=max(3,round(canvas.width/180))
            for name,color in (('gt','yellow'),('old','lime'),('new','red')):
                for kind in ('pupil','reflex'):
                    x,y=row[name+'_'+kind]
                    draw.ellipse((x-radius,y-radius,x+radius,y+radius),outline=color,width=2)
                    draw.text((x+radius+2,y),name+' '+kind,fill=color,stroke_width=1,stroke_fill='black')
                draw.line([tuple(row[name+'_pupil']),tuple(row[name+'_reflex'])],fill=color,width=2)
            draw.text((5,5),f"Step {step} {row['eye']} | GT yellow | E0 green {row['old_vector_error']:.2f}px | E1 red {row['new_vector_error']:.2f}px",fill='white',stroke_width=1,stroke_fill='black')
            canvas.save(overlays/f'step_{step:04d}_worst_{rank}_{row["eye"]}.png')
        milestones.append(point);flat.extend(rows)
        print(json.dumps({'step':step,'e0_vector':summary['old']['vector_error']['mean'],'e1_vector':summary['new']['vector_error']['mean']}),flush=True)
    final=milestones[-1];finalrows=[r for r in flat if r['step']==1120]
    assert len(finalrows)==46 and sum(r['paired'] for r in finalrows)==42
    assert final['summary']['new']['normalized_vector_error']['count']==29
    intervals={key:clustered_interval(finalrows,key) for key in ('vector_error','normalized_vector_error')}
    deltas={key:final['summary']['new'][key]['mean']-final['summary']['old'][key]['mean'] for key in ('vector_error','normalized_vector_error')}
    improves=all(v<0 for v in deltas.values())
    result={'protocol':protocol,'milestones':milestones,'primary_step':1120,'e1_minus_e0':deltas,
        'subject_clustered_95_intervals':intervals,'exposures':exposures,
        'decision':'E1 improves both primary means for this seed' if improves else 'E1 does not improve both primary means for this seed',
        'checks':{'initial_weights_equal':True,'batch_stream_and_exposures_equal':True,'snapshots_equal':True,
            'optimizer_steps_verified':True,'metrics_independently_reproduced':True,'test_evaluated':False,
            'classifier_modified':False,'protected_count':len(protected),'protected_changes':[]},
        'limitations':['One fixed seed and vector weight; no training-variance estimate.',
            'Subject bootstrap measures validation sampling uncertainty for two fixed models.',
            'Development validation repeatedly inspected; no clinical accuracy claim.',
            'Soft expectation is only a training surrogate; original argmax remains primary.'],
        'model_decision':'Retain eye_crop_192_v1 and its classifier binding; no automatic promotion'}
    assert not [p for p,d in protected.items() if sha(resolve_workspace_path(ROOT/p))!=d]
    (out/'comparison.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    with (out/'per_eye_all_milestones.csv').open('x',encoding='utf-8-sig',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(flat[0]));writer.writeheader()
        writer.writerows({k:json.dumps(v) if isinstance(v,(list,dict,tuple)) else v for k,v in row.items()} for row in flat)
    def table(headers,values):return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join('---' for _ in headers)+'|']+['| '+' | '.join(map(str,row))+' |' for row in values])+'\n'
    e0_reference=json.loads((control/'old_data/validation_step_1120.json').read_text(encoding='utf-8'))
    lines=['# E1: loss vector pupil–reflex','',
        'E1 giảm cả hai sai số geometry trung bình ở seed này.' if improves else 'E1 chưa giảm cả hai sai số geometry trung bình ở seed này.',
        '', 'Đối chứng chính: E0 cộng 25 ảnh. Cùng 134 ảnh train/268 eye crops, 23 ảnh validation, trọng số khởi tạo, chuỗi batch, seed 42, CPU/bốn threads, Adam lr=0.001, batch 8, 1.120 updates và 8.960 lượt eye crop.',
        '', 'Chỉ thêm 0.25 × masked vector Huber, scale=2.5 pixel heatmap, beta=1, temperature=1. Chỉ supervise khi cả hai tâm GT visible; vector zero được giữ. Kiến trúc, crop/letterbox, argmax decoder và geometry không đổi.',
        '', 'Mốc chính đã chốt trước train: update 1.120. best.pt chỉ là kết quả phụ; không chọn riêng mốc có kết quả tốt nhất.',
        '',table(['Update','E0 vector px','E1 vector px','E0 / iris radius','E1 / iris radius'],[[m['step'],*[f"{m['summary'][n][key]['mean']:.6f}" for key in ('vector_error','normalized_vector_error') for n in ('old','new')]] for m in milestones]),
        '',table(['Metric cuối (argmax)','E0 +25','E1 +25'],[[key,f"{final['summary']['old'][key]['mean']:.6f}",f"{final['summary']['new'][key]['mean']:.6f}"] for key in ('center_error','vector_error','magnitude_error','normalized_vector_error')]),
        '', 'Lỗi tâm trên đúng 42 mắt paired:',
        '',table(['Tâm','E0 +25','E1 +25'],[[key,f"{final['paired_point_error']['old'][key]:.6f}",f"{final['paired_point_error']['new'][key]:.6f}"] for key in ('pupil','reflex')]),
        '', 'Phân rã MSE trên cùng 42 mắt: MSE_vector = MSE_pupil + MSE_reflex - 2 × mean(error_pupil dot error_reflex). Đơn vị pixel ảnh nguồn bình phương.',
        '',table(['Thành phần','E0 +25','E1 +25'],[[key,f"{final['cancellation']['old'][key]:.6f}",f"{final['cancellation']['new'][key]:.6f}"] for key in ('pupil_mse','reflex_mse','mean_error_dot_product','vector_mse','common_mode_mse')]),
        '', 'Khoảng tin cậy bootstrap 95% theo subject, chênh lệch E1 trừ E0:',
        '',table(['Metric','Chênh lệch mean','Lower','Upper'],[[key,f'{deltas[key]:+.6f}',*[f'{v:.6f}' for v in intervals[key]['new_minus_old_percentile_95']]] for key in deltas]),
        '', 'Khoảng này chỉ mô tả bất định lấy mẫu validation của hai model đã cố định; không phản ánh biến thiên giữa các seed hoặc độ chính xác lâm sàng.',
        '', 'Kiểm tra surrogate: tọa độ kỳ vọng chỉ phục vụ gradient; decoder argmax vẫn là thước đo chính.',
        '',table(['Metric cuối','E0 +25','E1 +25'],[[key,f"{final['summary']['old'][key]['mean']:.6f}",f"{final['summary']['new'][key]['mean']:.6f}"] for key in ('soft_vector_error','soft_normalized_vector_error','soft_argmax_center_gap')]),
        '', 'Vector dự đoán zero trong khi GT khác zero:',
        '',table(['Update','E0 +25','E1 +25'],[[m['step'],m['summary']['old']['zero_predicted_vector_nonzero_gt'],m['summary']['new']['zero_predicted_vector_nonzero_gt']] for m in milestones]),
        '', 'Pupil argmax ở biên ngang heatmap trên mắt paired:',
        '',table(['Update','E0 +25','E1 +25'],[[m['step'],m['pupil_horizontal_edge_peaks']['old'],m['pupil_horizontal_edge_peaks']['new']] for m in milestones]),
        '', 'Visibility confusion cuối: hàng GT/cột dự đoán, thứ tự visible, occluded, not_visible.',
        '', '```json',json.dumps(final['visibility_confusion'],indent=2),'```',
        '', 'Metric geometry dùng GT-visible nên không xác nhận khả năng phát hiện INCONCLUSIVE. Cần đánh giá visibility riêng.',
        '', f"Tham chiếu E0 chỉ dữ liệu cũ (khác dataset train): {e0_reference['summary']['vector_error_px']['mean']:.6f} px / {e0_reference['summary']['vector_error_over_iris_radius']['mean']:.6f}. Model đang giữ eye_crop_192_v1: 4.027541 px / 0.153111. Đây không phải hai đối chứng loss cùng dataset với E1.",
        '', f"Toàn vẹn: {len(protected)} file bảo vệ không đổi, gồm 701 file gốc và kết quả E0. Không sửa annotation, không dùng test hoặc train classifier. Chuỗi batch, số lượt từng eye crop và optimizer steps khớp; metric argmax tái tính khớp trong ngưỡng 1e-8.",
        '', 'Giữ model eye_crop_192_v1 và liên kết classifier hiện có. Chưa tự động thay checkpoint.',
        '', 'Artifacts: protocol.json, history.json, exposures.json, step_*.pt, analysis/comparison.json, analysis/per_eye_all_milestones.csv, analysis/comparison.png và 16 overlay. GT màu vàng, E0 xanh, E1 đỏ; các outlier vẫn được tính đủ.',
        '', 'Bước tiếp theo: chỉ cân nhắc replicate seed hoặc sampler ablation sau khi đọc kết quả này; không tự đổi hệ số loss dựa trên một validation run.']
    (folder/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    os.environ['MPLCONFIGDIR']=str(out/'plot_cache')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(11,8))
    for ax,key,title,ylabel in zip(axes.flat,('vector_error','normalized_vector_error','soft_vector_error','soft_argmax_center_gap'),
                                 ('Original argmax: 42 paired eyes','Same 29 iris-reviewed eyes','Training surrogate diagnostic','Visible points: soft/argmax gap'),
                                 ('Vector error, source px','Error / iris radius','Soft vector error, source px','Center gap, source px')):
        for name,label in (('old','E0 +25'),('new','E1 +25 vector loss')):
            ax.plot([m['step'] for m in milestones],[m['summary'][name][key]['mean'] for m in milestones],marker='o',label=label)
        ax.set(title=title,xlabel='Optimizer update',ylabel=ylabel);ax.legend();ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(out/'comparison.png',dpi=150);plt.close(fig)
    print(json.dumps({'decision':result['decision'],'deltas':deltas,'checks':result['checks']},indent=2))


if __name__=='__main__':main()
