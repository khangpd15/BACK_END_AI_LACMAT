"""Analyze completed matched controls; validation only, no model promotion."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.workspace_paths import resolve_workspace_path
from research.hirschberg_localization.data import ROOT, sha, image_path, latest, VISIBILITY
from research.hirschberg_localization.geometry import radius_from_endpoints
from scripts.hirschberg_localizer import network
from scripts.hirschberg_eye_localizer import predict_eyes
from scripts.audit_added25_vector_regression import group_summary, cancellation, delta, norm, angular_error
from scripts.hirschberg_e0_matched_control import weights_digest, BatchStream


def clustered_interval(rows,key,seed=20261005,repetitions=2000):
    """Bootstrap subject clusters; interval covers validation sampling, not training seeds."""
    import numpy as np
    subjects=sorted({r['subject_id'] for r in rows})
    clusters={s:[r for r in rows if r['subject_id']==s and r.get('old_'+key) is not None and r.get('new_'+key) is not None] for s in subjects}
    generator=np.random.default_rng(seed);values=[]
    for _ in range(repetitions):
        sample=[r for s in generator.choice(subjects,len(subjects),replace=True) for r in clusters[s]]
        if sample:values.append(sum(r['new_'+key]-r['old_'+key] for r in sample)/len(sample))
    return {'repetitions':len(values),'new_minus_old_percentile_95':np.quantile(values,[.025,.975]).tolist(),
            'scope':'Subject-clustered development sampling uncertainty, not clinical accuracy or training-seed uncertainty'}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    args=p.parse_args();runpath=args.run.resolve()
    if not runpath.is_relative_to(ROOT):p.error('Workspace run required')
    out=runpath/'analysis'
    if out.exists() or (runpath/'REPORT.md').exists():p.error('Refusing to overwrite analysis/report')
    completion=json.loads((runpath/'completion.json').read_text(encoding='utf-8'))
    protocol=json.loads((runpath/'protocol.json').read_text(encoding='utf-8'))
    assert completion['completed_steps_per_case']==protocol['steps_per_case']
    assert not completion['protected_changes']
    import torch
    from PIL import Image, ImageDraw
    torch.set_num_threads(2)
    snapshots={n:json.loads((runpath/n/'development_snapshot.json').read_text(encoding='utf-8')) for n in ('old_data','added25')}
    original_sources={'old_data':'eye_crop_192_v1','added25':'eye_crop_192_added25_v1'}
    for name,source_run in original_sources.items():
        source=resolve_workspace_path(ROOT/'research/hirschberg_localization/runs'/source_run/'development_snapshot.json')
        assert sha(source)==protocol['source_snapshot_sha256'][name]
        assert snapshots[name]==json.loads(source.read_text(encoding='utf-8'))
    val=[r for r in snapshots['old_data'] if r['split']=='val']
    assert len(val)==23 and val==[r for r in snapshots['added25'] if r['split']=='val']
    scales_path=resolve_workspace_path(ROOT/'data/processed/hirschberg_iris_scale_reviews.jsonl')
    assert sha(scales_path)==protocol['scales_sha256']
    scales=latest(scales_path)
    exposures={}
    for name in ('old_data','added25'):
        c=torch.load(runpath/name/'initial.pt',map_location='cpu',weights_only=True)
        assert weights_digest(c['state_dict'])==protocol['initial_weights_sha256']
        exposure=json.loads((runpath/name/'exposures.json').read_text(encoding='utf-8'))
        assert exposure['total']==protocol['examples_per_case']
        assert sum(r['times_seen'] for r in exposure['rows'])==exposure['total']
        assert len(exposure['rows'])==2*sum(r['split']=='train' for r in snapshots[name])
        additional={r['relative_path'] for r in snapshots[name] if r.get('source_relative_path')}
        exposures[name]={'all_examples':exposure['total'],
            'original_examples':sum(r['times_seen'] for r in exposure['rows'] if r['image'] not in additional),
            'added_examples':sum(r['times_seen'] for r in exposure['rows'] if r['image'] in additional),
            'min_per_eye':exposure['min'],'max_per_eye':exposure['max']}
    out.mkdir()
    overlays=out/'overlays';overlays.mkdir()
    milestones=[];flat=[]
    for step in protocol['milestones']:
        models={}
        for alias,name in (('old','old_data'),('new','added25')):
            checkpoint=torch.load(runpath/name/f'step_{step:04d}.pt',map_location='cpu',weights_only=True)
            assert checkpoint['step']==step and checkpoint['sampler_state']['seen']==step*8
            assert checkpoint['initial_weights_sha256']==protocol['initial_weights_sha256']
            assert checkpoint['protocol_sha256']==sha(runpath/'protocol.json')
            assert checkpoint['architecture']==protocol['architecture'] and checkpoint['size']==protocol['size']
            assert all(int(s['step'])==step for s in checkpoint['optimizer_state_dict']['state'].values())
            resumed=BatchStream(1,0);resumed.restore(checkpoint['sampler_state']);assert len(resumed.take(8))==8
            m=network(torch,spatial_logits=True,targets=2);m.load_state_dict(checkpoint['state_dict']);m.eval();models[alias]=m
        rows=[]
        for row in val:
            with Image.open(image_path(row['relative_path'])) as source:image=source.convert('RGB')
            predictions={n:predict_eyes(m,image,row['orientation'],192,torch,'cpu') for n,m in models.items()}
            scale=scales.get(row['relative_path']);radii={e:None for e in ('od','os')}
            if scale and scale['decision']=='accepted' and scale['image_sha256']==row['image_sha256']:
                for eye in radii:
                    if scale['scale_valid'].get(eye):radii[eye]=radius_from_endpoints(scale['iris_endpoints'].get(eye+'_iris_left'),scale['iris_endpoints'].get(eye+'_iris_right'),image.width,image.height)
            for eye in ('od','os'):
                r={'step':step,'image':row['relative_path'],'subject_id':row['subject_id'],'eye':eye,'class_label':row['class_label'],'iris_radius':radii[eye]}
                r['paired']=all(row['points'][eye+'_'+k]['visibility']=='visible' for k in ('pupil','reflex'))
                for kind in ('pupil','reflex'):
                    truth=row['points'][eye+'_'+kind];r['gt_'+kind]=truth['xy'];r['gt_'+kind+'_visibility']=truth['visibility']
                    for name in models:
                        pred=predictions[name][eye+'_'+kind]
                        r[name+'_'+kind]=pred['peak_xy'];r[name+'_'+kind+'_visibility']=pred['visibility'];r[name+'_'+kind+'_in_image']=pred['in_image']
                        transform=pred['crop_transform'];sx,sy,px,py=pred['letterbox_transform']
                        cx=pred['peak_xy'][0]-transform['bbox'][0]
                        if transform['horizontal_flip']:cx=transform['crop_width']-1-cx
                        hx=cx*sx+px;hy=(pred['peak_xy'][1]-transform['bbox'][1])*sy+py
                        r[name+'_'+kind+'_heat_xy']=[hx,hy]
                        r[name+'_'+kind+'_heatmap_peak']=pred['heatmap_peak']
                        err=delta(pred['peak_xy'],truth['xy']) if truth['visibility']=='visible' else None
                        r[name+'_'+kind+'_error_xy']=err;r[name+'_'+kind+'_error']=norm(err) if err is not None else None
                r['gt_vector']=delta(r['gt_reflex'],r['gt_pupil']) if r['paired'] else None
                for name in models:
                    v=delta(r[name+'_reflex'],r[name+'_pupil']);r[name+'_vector']=v
                    r[name+'_collapsed_nonzero_gt']=bool(r['paired'] and norm(r['gt_vector'])>0 and norm(v)==0)
                    r[name+'_vector_error']=norm(delta(v,r['gt_vector'])) if r['paired'] else None
                    r[name+'_magnitude_error']=abs(norm(v)-norm(r['gt_vector'])) if r['paired'] else None
                    r[name+'_angular_error_deg']=angular_error(v,r['gt_vector']) if r['paired'] else None
                    r[name+'_normalized_vector_error']=r[name+'_vector_error']/radii[eye] if r['paired'] and radii[eye] else None
                r['vector_delta']=r['new_vector_error']-r['old_vector_error'] if r['paired'] else None
                rows.append(r)
        summary=group_summary(rows)
        visibility={}
        for alias,name in (('old','old_data'),('new','added25')):
            summary[alias].pop('vector_error_heat_px')
            saved=json.loads((runpath/name/f'validation_step_{step:04d}.json').read_text(encoding='utf-8'))
            visibility[alias]=saved['visibility_confusion']
            assert abs(summary[alias]['vector_error']['mean']-saved['summary']['vector_error_px']['mean'])<1e-8
            assert abs(summary[alias]['normalized_vector_error']['mean']-saved['summary']['vector_error_over_iris_radius']['mean'])<1e-8
        point={'step':step,'summary':summary,'paired_point_error':{n:{kind:sum(r[n+'_'+kind+'_error'] for r in rows if r['paired'])/sum(r['paired'] for r in rows) for kind in ('pupil','reflex')} for n in models},
            'visibility_confusion':visibility,
            'predicted_points_outside_image':{n:sum(not r[n+'_'+kind+'_in_image'] for r in rows for kind in ('pupil','reflex')) for n in models},
            'paired_pupil_horizontal_edge_peaks':{n:sum(r['paired'] and (r[n+'_pupil_heat_xy'][0]<.5 or r[n+'_pupil_heat_xy'][0]>190.5) for r in rows) for n in models},
            'collapsed_vectors_on_nonzero_gt':{n:sum(r[n+'_collapsed_nonzero_gt'] for r in rows) for n in models},
            'cancellation':{n:cancellation(rows,n) for n in models},
            'by_class':{label:group_summary([r for r in rows if r['class_label']==label]) for label in ('normal','esotropia','exotropia')}}
        worst=sorted([r for r in rows if r['paired']],key=lambda r:max(r['old_vector_error'],r['new_vector_error']),reverse=True)[:4]
        point['worst_eyes']=worst
        for rank,r in enumerate(worst,1):
            with Image.open(image_path(r['image'])) as source:canvas=source.convert('RGB')
            draw=ImageDraw.Draw(canvas)
            radius=max(3,round(canvas.width/180))
            for prefix,color in (('gt','yellow'),('old','lime'),('new','red')):
                for kind in ('pupil','reflex'):
                    x,y=r[prefix+'_'+kind]
                    draw.ellipse((x-radius,y-radius,x+radius,y+radius),outline=color,width=2)
                    draw.text((x+radius+2,y),prefix+' '+kind,fill=color,stroke_width=1,stroke_fill='black')
                draw.line([tuple(r[prefix+'_pupil']),tuple(r[prefix+'_reflex'])],fill=color,width=2)
            draw.text((5,5),f"Step {step} {r['eye']} | GT yellow | old green {r['old_vector_error']:.2f}px | added red {r['new_vector_error']:.2f}px",fill='white',stroke_width=1,stroke_fill='black')
            canvas.save(overlays/f'step_{step:04d}_worst_{rank}_{r["eye"]}.png')
        milestones.append(point);flat.extend(rows)
        print(json.dumps({'analyzed_step':step,'old_vector':summary['old']['vector_error']['mean'],'added_vector':summary['new']['vector_error']['mean']}),flush=True)
    finalrows=[r for r in flat if r['step']==protocol['steps_per_case']]
    final=milestones[-1]
    intervals={k:clustered_interval(finalrows,k) for k in ('vector_error','normalized_vector_error')}
    raw_delta=final['summary']['new']['vector_error']['mean']-final['summary']['old']['vector_error']['mean']
    normalized_delta=final['summary']['new']['normalized_vector_error']['mean']-final['summary']['old']['normalized_vector_error']['mean']
    checks={'same_initial_state':True,'matched_updates':True,'matched_examples':True,'validation_records_identical':True,
            'snapshots_match_frozen_sources':True,
            'milestone_metrics_reproduced':True,'checkpoint_optimizer_steps_verified':True,'sampler_state_restorable':True,
            'test_evaluated':False,'classifier_consumed_new_outputs':False}
    before=json.loads((runpath/'protected_before.json').read_text(encoding='utf-8'))
    changed=[path for path,digest in before.items() if sha(resolve_workspace_path(ROOT/path))!=digest]
    assert not changed
    assert all(sha(resolve_workspace_path(ROOT/path))==digest for path,digest in protocol['source_code_sha256'].items())
    checks.update(protected_count=len(before),protected_changes=changed)
    result={'protocol':protocol,'milestones':milestones,'primary_final_step':final['step'],
        'final_deltas_new_minus_old':{'raw_vector_px':raw_delta,'normalized_vector':normalized_delta},
        'paired_subject_bootstrap':intervals,'exposures':exposures,'checks':checks,
        'decision':'Added data improves both primary metrics in this seed/policy' if raw_delta<0 and normalized_delta<0 else 'Added data does not improve both primary metrics in this seed/policy',
        'production_decision':'No automatic promotion; retain eye_crop_192_v1 and classifier binding',
        'limitations':['Single training seed. Bootstrap does not capture training variance.','Both controls use a common full-batch streaming policy; not exact historical epoch replay.','Validation repeatedly used for development; not clinical accuracy.','Dataset membership also changes minibatch composition; no universal causal attribution.']}
    (out/'comparison.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    with (out/'per_eye_all_milestones.csv').open('x',encoding='utf-8-sig',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(flat[0]));writer.writeheader()
        writer.writerows({k:json.dumps(v) if isinstance(v,(list,dict,tuple)) else v for k,v in row.items()} for row in flat)
    def table(headers,rows):return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join('---' for _ in headers)+'|']+['| '+' | '.join(map(str,r))+' |' for r in rows])+'\n'
    lines=['# E0 matched CPU/data control','',result['decision']+'.','',
        'Both models started from identical weights. Same CPU backend, deterministic algorithms, four threads, seed 42, architecture, loss, Adam lr=1e-3, fixed batch 8, 1120 updates and 8960 examples each. Added source has unknown disease labels; these are localization-only runs.',
        '', 'Primary endpoint was prespecified update 1120. Checkpoints at 280/560/840/1120 include optimizer, sampler and torch RNG state. Best checkpoint is secondary only.',
        '', table(['Case','Train images','Eye crops','Original-source examples','Added-source examples'],[[name,sum(r['split']=='train' for r in snapshots[name]),2*sum(r['split']=='train' for r in snapshots[name]),exposures[name]['original_examples'],exposures[name]['added_examples']] for name in ('old_data','added25')]),
        '',table(['Update','Old-data raw vector','Added-25 raw vector','Old-data normalized','Added-25 normalized'],[[m['step'],f"{m['summary']['old']['vector_error']['mean']:.6f}",f"{m['summary']['new']['vector_error']['mean']:.6f}",f"{m['summary']['old']['normalized_vector_error']['mean']:.6f}",f"{m['summary']['new']['normalized_vector_error']['mean']:.6f}"] for m in milestones]),
        '',table(['Final metric','Old data','Added-25'],[[k,f"{final['summary']['old'][k]['mean']:.6f}",f"{final['summary']['new'][k]['mean']:.6f}"] for k in ('center_error','pupil_error','reflex_error','vector_error','magnitude_error','normalized_vector_error')]),
        '', 'Paired-point means (42 eyes, excluding the misleading unpaired-point contribution):',
        '',table(['Point','Old data','Added-25'],[[k,f"{final['paired_point_error']['old'][k]:.6f}",f"{final['paired_point_error']['new'][k]:.6f}"] for k in ('pupil','reflex')]),
        '', f"Predicted coincident centers despite nonzero ground-truth vectors at the final update: old data {final['collapsed_vectors_on_nonzero_gt']['old']}, Added-25 {final['collapsed_vectors_on_nonzero_gt']['new']}. Confirmed coincident annotations remain unchanged.",
        '', 'Visibility confusion at the final update (true rows / predicted columns, order visible, occluded, not_visible):',
        '', '```json',json.dumps(final['visibility_confusion'],indent=2),'```',
        '', 'Geometry metrics use GT-visible pairs, so they do not establish reliable detection of inconclusive inputs. Visibility requires its own evaluation.',
        '', 'Four worst paired eyes at each milestone are retained in analysis/overlays/ and comparison.json. No outliers were removed from scoring.',
        '', 'Pupil peaks at horizontal heatmap borders on paired eyes (diagnostic only; coordinates still use the unchanged decoder):',
        '',table(['Update','Old data','Added-25'],[[m['step'],m['paired_pupil_horizontal_edge_peaks']['old'],m['paired_pupil_horizontal_edge_peaks']['new']] for m in milestones]),
        '',f"Final raw vector delta (new-old): {raw_delta:+.6f} px; normalized delta: {normalized_delta:+.6f}.",
        '', 'Subject-clustered 95% bootstrap intervals for these differences:',
        '',table(['Metric','Lower','Upper'],[[k,*[f'{v:.6f}' for v in interval['new_minus_old_percentile_95']]] for k,interval in intervals.items()]),
        '', 'These intervals describe validation subject sampling with two fixed trained models, not training-seed variability or clinical accuracy. No test inference or classifier changes.',
        '', 'Historical retained model eye_crop_192_v1: raw vector 4.027541, normalized 0.153111. Historical Added-25: 4.390103 / 0.194687. This control changes common batch policy/evaluation cadence and uses CPU for both; differences from history cannot be attributed exclusively to CUDA.',
        '', 'Full-batch stream crosses shuffled-pass boundaries; no samples discarded and no partial batches. The two datasets necessarily create different batches and original/new-source frequencies. One fixed seed supports a scoped comparison, not a universal causal conclusion.',
        '', result['production_decision']+'.',
        '', 'Next: use this evidence to choose a separately preregistered vector-aware loss ablation, with fixed initialization/update budget, masked paired supervision and the same decoder. Do not alter confirmed annotations or move validation outliers into train. Repeat a prespecified seed before drawing strong generalization conclusions.',
        '',f"Integrity: {len(before)} protected files unchanged. Checkpoint steps, optimizer updates, initial weight hashes, sampler recovery and independent validation reproduction pass.",
        '', 'Artifacts: protocol.json; old_data/ and added25/ step checkpoints; analysis/comparison.json; analysis/per_eye_all_milestones.csv. Existing runs and audit report remain unchanged.']
    (runpath/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    os.environ['MPLCONFIGDIR']=str(out/'plot_cache')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for alias,label in (('old','Old data, CPU'),('new','Old data +25, CPU')):
        axes[0].plot([m['step'] for m in milestones],[m['summary'][alias]['vector_error']['mean'] for m in milestones],marker='o',label=label)
        axes[1].plot([m['step'] for m in milestones],[m['summary'][alias]['normalized_vector_error']['mean'] for m in milestones],marker='o',label=label)
    axes[0].set(title='Matched update checkpoints: vector error',ylabel='Source px')
    axes[1].set(title='Same 29 iris-scale-reviewed eyes',ylabel='Error / iris radius')
    for ax in axes:ax.set_xlabel('Optimizer update');ax.legend();ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(out/'comparison.png',dpi=150);plt.close(fig)
    print(json.dumps({'decision':result['decision'],'deltas':result['final_deltas_new_minus_old'],'checks':checks},indent=2))


if __name__=='__main__':main()
