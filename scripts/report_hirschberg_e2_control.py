"""Analyze E2 source-dose experiment against E0, with independent sampler replay."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.workspace_paths import resolve_workspace_path
from research.hirschberg_localization.data import ROOT, sha, latest, image_path
from scripts.hirschberg_localizer import network
from scripts.hirschberg_e0_matched_control import BatchStream, weights_digest
from scripts.hirschberg_source_sampler import CappedSourceStream
from scripts.report_hirschberg_e1_control import compare_rows
from scripts.report_hirschberg_e0_control import clustered_interval
from scripts.audit_added25_vector_regression import group_summary, cancellation


def verify_source_plan(protocol, exposures):
    """Replay complete schedule, preserving baseline within-source prefixes."""
    added=set(protocol['added_indices']);sampler=CappedSourceStream(268,added,42)
    counts=[0]*268;digest=hashlib.sha256();actual=[];states={}
    for step in range(1,1121):
        batch=sampler.take(8);digest.update(json.dumps(batch).encode());actual.extend(batch)
        for index in batch:counts[index]+=1
        if step in protocol['milestones']:states[step]=sampler.state()
    assert counts==protocol['planned_exposures']
    assert digest.hexdigest()==protocol['planned_stream_sha256']==exposures['stream_sha256']
    assert [r['times_seen'] for r in exposures['rows']]==counts
    assert sum(counts)==exposures['total']==8960
    assert exposures['source_counts']==sampler.source_seen=={'original':8064,'added':896}
    assert min(counts)>0
    reference=BatchStream(268,42);partitioned={'original':[],'added':[]}
    while len(partitioned['original'])<8064 or len(partitioned['added'])<896:
        index=reference.take(1)[0]
        partitioned['added' if index in added else 'original'].append(index)
    for source in ('original','added'):
        values=[i for i in actual if (i in added)==(source=='added')]
        assert values==partitioned[source][:len(values)]
    return states


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    args=parser.parse_args();folder=args.run.resolve()
    if not folder.is_relative_to(ROOT):parser.error('Workspace run required')
    out=folder/'analysis'
    if out.exists() or (folder/'REPORT.md').exists():parser.error('Refusing to overwrite analysis/report')
    protocol=json.loads((folder/'protocol.json').read_text(encoding='utf-8'))
    complete=json.loads((folder/'completion.json').read_text(encoding='utf-8'))
    assert complete['completed_steps']==1120 and complete['source_plan_verified'] and not complete['protected_changes']
    control=resolve_workspace_path(ROOT/protocol['control_relative_path']);baseline=control/'added25'
    assert sha(control/'protocol.json')==protocol['control_protocol_sha256']
    assert sha(baseline/'development_snapshot.json')==protocol['control_snapshot_sha256']
    assert sha(baseline/'exposures.json')==protocol['control_exposures_sha256']
    snapshots=json.loads((folder/'development_snapshot.json').read_text(encoding='utf-8'))
    assert snapshots==json.loads((baseline/'development_snapshot.json').read_text(encoding='utf-8'))
    keys=[(r['relative_path'],eye) for r in snapshots if r['split']=='train' for eye in ('od','os')]
    added_paths={r['relative_path'] for r in snapshots if r['split']=='train' and r.get('source_relative_path')}
    assert [i for i,key in enumerate(keys) if key[0] in added_paths]==protocol['added_indices']
    val=[r for r in snapshots if r['split']=='val'];assert len(val)==23 and len(keys)==268
    assert not any(r.get('source_relative_path') for r in val)
    val_sources={source:sum(r['relative_path'].split('/')[0]==source for r in val)
                 for source in sorted({r['relative_path'].split('/')[0] for r in val})}
    exposures=json.loads((folder/'exposures.json').read_text(encoding='utf-8'))
    assert [(r['image'],r['eye']) for r in exposures['rows']]==keys
    assert all(r['source_group']==('added' if i in protocol['added_indices'] else 'original') for i,r in enumerate(exposures['rows']))
    replay_states=verify_source_plan(protocol,exposures)
    protected=json.loads((folder/'protected_before.json').read_text(encoding='utf-8'))
    assert not [p for p,d in protected.items() if sha(resolve_workspace_path(ROOT/p))!=d]
    assert all(sha(resolve_workspace_path(ROOT/p))==d for p,d in protocol['source_code_sha256'].items())
    import torch
    from PIL import Image,ImageDraw
    torch.set_num_threads(2)
    for path in (folder,baseline):
        initial=torch.load(path/'initial.pt',map_location='cpu',weights_only=True)
        assert weights_digest(initial['state_dict'])==protocol['initial_weights_sha256']
    scales_path=resolve_workspace_path(ROOT/'data/processed/hirschberg_iris_scale_reviews.jsonl')
    assert sha(scales_path)==protocol['scales_sha256'];scales=latest(scales_path)
    out.mkdir();overlays=out/'overlays';overlays.mkdir()
    milestones=[];flat=[]
    for step in protocol['milestones']:
        models={}
        for name,path in (('old',baseline),('new',folder)):
            checkpoint=torch.load(path/f'step_{step:04d}.pt',map_location='cpu',weights_only=True)
            assert checkpoint['step']==step and checkpoint['sampler_state']['seen']==step*8
            assert checkpoint['initial_weights_sha256']==protocol['initial_weights_sha256']
            assert checkpoint['architecture']=='tiny_unet_eye_v3' and checkpoint['size']==192
            assert checkpoint['protocol_sha256']==sha((control if name=='old' else folder)/'protocol.json')
            assert all(int(v['step'])==step for v in checkpoint['optimizer_state_dict']['state'].values())
            if name=='new':
                assert checkpoint['sampler_state']==replay_states[step]
                restored=CappedSourceStream(2,[1],0);restored.restore(checkpoint['sampler_state'])
                reference=CappedSourceStream(2,[1],0);reference.restore(replay_states[step])
                assert restored.take(8)==reference.take(8)
            model=network(torch,spatial_logits=True,targets=2);model.load_state_dict(checkpoint['state_dict']);model.eval();models[name]=model
        rows=compare_rows(val,models,scales,torch)
        for row in rows:row['step']=step
        summary=group_summary(rows);confusion={}
        for name,path in (('old',baseline),('new',folder)):
            summary[name].pop('vector_error_heat_px')
            saved=json.loads((path/f'validation_step_{step:04d}.json').read_text(encoding='utf-8'))
            assert abs(summary[name]['vector_error']['mean']-saved['summary']['vector_error_px']['mean'])<1e-8
            assert abs(summary[name]['normalized_vector_error']['mean']-saved['summary']['vector_error_over_iris_radius']['mean'])<1e-8
            assert abs(summary[name]['center_error']['mean']-saved['center_error_px']['mean'])<1e-8
            confusion[name]=saved['visibility_confusion']
        assert len(rows)==46 and sum(r['paired'] for r in rows)==42
        assert summary['new']['normalized_vector_error']['count']==29
        point={'step':step,'summary':summary,'visibility_confusion':confusion,
            'paired_point_error':{n:{k:sum(r[n+'_'+k+'_error'] for r in rows if r['paired'])/42 for k in ('pupil','reflex')} for n in models},
            'cancellation':{n:cancellation(rows,n) for n in models},
            'pupil_horizontal_edge_peaks':{n:sum(r['paired'] and (r[n+'_pupil_heat_xy'][0]<.5 or r[n+'_pupil_heat_xy'][0]>190.5) for r in rows) for n in models},
            'predicted_points_outside_image':{n:sum(not r[n+'_'+k+'_in_image'] for r in rows for k in ('pupil','reflex')) for n in models},
            'by_source':{source:group_summary([r for r in rows if r['image'].split('/')[0]==source]) for source in val_sources},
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
            draw.text((5,5),f"Step {step} {row['eye']} | GT yellow | E0 green {row['old_vector_error']:.2f}px | E2 red {row['new_vector_error']:.2f}px",fill='white',stroke_width=1,stroke_fill='black')
            canvas.save(overlays/f'step_{step:04d}_worst_{rank}_{row["eye"]}.png')
        milestones.append(point);flat.extend(rows)
        print(json.dumps({'step':step,'e0_vector':summary['old']['vector_error']['mean'],'e2_vector':summary['new']['vector_error']['mean']}),flush=True)
    final=milestones[-1];finalrows=[r for r in flat if r['step']==1120]
    added_train=[r for r in snapshots if r['split']=='train' and r.get('source_relative_path')]
    assert len(added_train)==25
    train_only_rows=compare_rows(added_train,models,scales,torch)
    assert len(train_only_rows)==50 and all(r['paired'] for r in train_only_rows)
    for row in train_only_rows:row.update(step=1120,evaluation_split='train')
    train_only_summary=group_summary(train_only_rows)
    for name in models:train_only_summary[name].pop('vector_error_heat_px')
    intervals={key:clustered_interval(finalrows,key) for key in ('vector_error','normalized_vector_error')}
    deltas={key:final['summary']['new'][key]['mean']-final['summary']['old'][key]['mean'] for key in intervals}
    improves=all(v<0 for v in deltas.values())
    result={'protocol':protocol,'milestones':milestones,'primary_step':1120,'e2_minus_e0':deltas,
        'subject_clustered_95_intervals':intervals,'exposures':exposures,'validation_source_profile':val_sources,
        'added_source_train_only':{'images':25,'subjects':len({r['subject_id'] for r in added_train}),
            'evaluation_split':'train','scope':'In-sample reconstruction only, not generalization',
            'summary':train_only_summary},
        'decision':'E2 improves both primary means for this seed' if improves else 'E2 does not improve both primary means for this seed',
        'checks':{'initial_weights_equal':True,'snapshots_equal':True,'total_examples_equal':True,
            'source_schedule_and_exposures_replayed':True,'within_source_e0_prefix_verified':True,
            'sampler_checkpoints_reproduced':True,'optimizer_steps_verified':True,
            'metrics_independently_reproduced':True,'test_evaluated':False,'classifier_modified':False,
            'protected_count':len(protected),'protected_changes':[]},
        'analysis_code_sha256':{p:sha(resolve_workspace_path(ROOT/p)) for p in ('scripts/report_hirschberg_e2_control.py','scripts/report_hirschberg_e1_control.py')},
        'limitations':['One seed and one dose; bootstrap does not measure training variance.',
            'Source proportions/exposures and minibatch interleaving change together.',
            'Validation contains original sources only; added-source subjects are all in train.',
            'Validation repeatedly inspected during development, not clinical accuracy.'],
        'model_decision':'Retain eye_crop_192_v1 and classifier binding; no automatic promotion'}
    assert not [p for p,d in protected.items() if sha(resolve_workspace_path(ROOT/p))!=d]
    (out/'comparison.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    with (out/'per_eye_all_milestones.csv').open('x',encoding='utf-8-sig',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(flat[0]));writer.writeheader()
        writer.writerows({k:json.dumps(v) if isinstance(v,(list,dict,tuple)) else v for k,v in row.items()} for row in flat)
    with (out/'added_source_train_only.csv').open('x',encoding='utf-8-sig',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(train_only_rows[0]));writer.writeheader()
        writer.writerows({k:json.dumps(v) if isinstance(v,(list,dict,tuple)) else v for k,v in row.items()} for row in train_only_rows)
    def table(headers,values):return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join('---' for _ in headers)+'|']+['| '+' | '.join(map(str,row))+' |' for row in values])+'\n'
    other=json.loads((control/'old_data/validation_step_1120.json').read_text(encoding='utf-8'))
    lines=['# E2: tỷ lệ lấy mẫu nguồn mới 10%','',
        'E2 giảm cả hai sai số geometry trung bình ở seed này.' if improves else 'E2 chưa giảm cả hai sai số geometry trung bình ở seed này.',
        '', 'Đối chứng chính là E0 cộng 25 ảnh: cùng 134 ảnh/268 eye crops train, 23 ảnh validation, init weights, seed 42, CPU/bốn threads, kiến trúc/decoder, loss gốc và 1.120 updates/8.960 lượt mẫu. E2 chỉ đổi chính sách sampling, không dùng loss vector E1.',
        '', '23 ảnh validation đều thuộc nguồn cũ; 25 ảnh mới đều ở train. Phép so sánh này đánh giá ảnh hưởng lên validation hiện có, chưa đo khả năng tổng quát trên người mới của nguồn bổ sung.',
        '',table(['Lượt sử dụng nguồn','E0 +25','E2'],[['Cũ',8960-protocol['e0_actual_added_examples'],8064],['25 ảnh mới',protocol['e0_actual_added_examples'],896],['Tỷ lệ mới',f"{protocol['e0_actual_added_fraction']*100:.3f}%",'10%']]),
        '', 'Thứ tự eye crop bên trong mỗi nguồn khớp prefix của chuỗi E0; lượng tiếp xúc và cách xen kẽ nguồn thay đổi. Kế hoạch/checkpoint/exposure được replay độc lập và hash khớp. Tất cả 268 mắt đã được sử dụng.',
        '', 'Mốc chính update 1.120 đã chốt trước train. best.pt chỉ là phụ; không chọn mốc thuận lợi riêng.',
        '',table(['Update','E0 vector px','E2 vector px','E0 / iris radius','E2 / iris radius'],[[m['step'],*[f"{m['summary'][n][k]['mean']:.6f}" for k in ('vector_error','normalized_vector_error') for n in ('old','new')]] for m in milestones]),
        '',table(['Metric cuối','E0 +25','E2 cap10'],[[k,f"{final['summary']['old'][k]['mean']:.6f}",f"{final['summary']['new'][k]['mean']:.6f}"] for k in ('center_error','vector_error','magnitude_error','normalized_vector_error')]),
        '',table(['Nguồn validation','Ảnh','E0 vector px','E2 vector px'],[[source,count,f"{final['by_source'][source]['old']['vector_error']['mean']:.6f}",f"{final['by_source'][source]['new']['vector_error']['mean']:.6f}"] for source,count in val_sources.items()]),
        '', 'Diagnostic riêng trên 25 ảnh mới đã dùng train (50 mắt): chỉ là độ khớp in-sample, không đo generalization. Không dùng kết quả này để chọn checkpoint.',
        '',table(['Metric train-only, source px','E0 +25','E2'],[[k,f"{train_only_summary['old'][k]['mean']:.6f}",f"{train_only_summary['new'][k]['mean']:.6f}"] for k in ('center_error','pupil_error','reflex_error','vector_error')]),
        '', 'Lỗi tâm trên đúng 42 mắt paired:',
        '',table(['Tâm','E0 +25','E2'],[[k,f"{final['paired_point_error']['old'][k]:.6f}",f"{final['paired_point_error']['new'][k]:.6f}"] for k in ('pupil','reflex')]),
        '', 'Phân rã MSE_vector = MSE_pupil + MSE_reflex - 2 × mean(error_pupil dot error_reflex), pixel ảnh nguồn bình phương:',
        '',table(['Thành phần','E0 +25','E2'],[[k,f"{final['cancellation']['old'][k]:.6f}",f"{final['cancellation']['new'][k]:.6f}"] for k in ('pupil_mse','reflex_mse','mean_error_dot_product','vector_mse')]),
        '', 'Khoảng bootstrap 95% theo subject, E2 trừ E0:',
        '',table(['Metric','Chênh mean','Lower','Upper'],[[k,f'{deltas[k]:+.6f}',*[f'{v:.6f}' for v in intervals[k]['new_minus_old_percentile_95']]] for k in intervals]),
        '', 'Khoảng này mô tả lấy mẫu validation của hai model cố định, không đo biến thiên giữa các seed hoặc độ chính xác lâm sàng.',
        '', 'Vector dự đoán zero dù GT khác zero:',
        '',table(['Update','E0 +25','E2'],[[m['step'],m['summary']['old']['zero_predicted_vector_nonzero_gt'],m['summary']['new']['zero_predicted_vector_nonzero_gt']] for m in milestones]),
        '', 'Visibility confusion cuối (GT hàng / dự đoán cột; visible, occluded, not_visible):',
        '', '```json',json.dumps(final['visibility_confusion'],indent=2),'```',
        '', 'GT-visible geometry metric không xác nhận khả năng nhận biết INCONCLUSIVE. Visibility cần đánh giá riêng.',
        '', f"Tham chiếu khác dataset: E0 chỉ dữ liệu cũ {other['summary']['vector_error_px']['mean']:.6f} px / {other['summary']['vector_error_over_iris_radius']['mean']:.6f}. Model đang giữ eye_crop_192_v1: 4.027541 px / 0.153111. Không tự động thay model hoặc liên kết classifier.",
        '', f"{len(protected)} file bảo vệ không đổi, gồm dữ liệu/annotation/model gốc và E0/E1. Không dùng test, không train classifier, không sửa annotation hoặc disease labels. Metric tái tính khớp ngưỡng 1e-8.",
        '', 'Kết quả giới hạn trong một seed/tỷ lệ: không quy tác động thuần cho tỷ lệ, vì tổng exposure và minibatch interleaving cũng đổi. Validation đã được xem nhiều lần; cần replicate seed được chốt trước khi nâng model.',
        '', 'Artifacts: protocol.json; exposures.json; step_*.pt; analysis/comparison.json; CSV validation 184 mắt×mốc; added_source_train_only.csv (50 dòng train); 16 overlay (GT vàng/E0 xanh/E2 đỏ); comparison.png. Các outlier được giữ đầy đủ.']
    (folder/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    os.environ['MPLCONFIGDIR']=str(out/'plot_cache')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for name,label in (('old','E0 +25, 18.7% added'),('new','E2 +25, 10% added')):
        for ax,key in zip(axes,('vector_error','normalized_vector_error')):
            ax.plot([m['step'] for m in milestones],[m['summary'][name][key]['mean'] for m in milestones],marker='o',label=label)
    for ax,title,ylabel in zip(axes,('Original argmax: 42 paired eyes','Same 29 iris-reviewed eyes'),('Vector error, source px','Error / iris radius')):
        ax.set(title=title,xlabel='Optimizer update',ylabel=ylabel);ax.legend();ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(out/'comparison.png',dpi=150);plt.close(fig)
    print(json.dumps({'decision':result['decision'],'deltas':deltas,'checks':result['checks']},indent=2))


if __name__=='__main__':main()
