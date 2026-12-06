"""Frozen decoder-only pilot plus pupil/reflex regression attribution."""
import argparse
import json
import math
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.workspace_paths import resolve_workspace_path
from research.hirschberg_localization.data import ROOT,sha,latest,image_path,VISIBILITY
from research.hirschberg_localization.eye_crops import crop_eye,to_source
from research.hirschberg_localization.geometry import radius_from_endpoints,summarize
from scripts.hirschberg_localizer import network,prepare,inverse
from scripts.audit_hirschberg_localization_errors import paired_errors,write_csv

BASE=resolve_workspace_path(ROOT/'research/hirschberg_localization')
PRIOR=BASE/'runs/resolution_finetune_pilot_seed31415_v1'
PROTOCOL=BASE/'SUBPIXEL_DECODER_PROTOCOL.md'


def decode(logits,mode):
    import numpy as np
    if logits.ndim!=2 or not np.isfinite(logits).all():raise ValueError('Finite 2D logits required')
    h,w=logits.shape;y,x=np.unravel_index(logits.argmax(),logits.shape)
    if mode=='argmax':return [float(x),float(y)],'integer'
    if mode!='quadratic_subpixel':raise ValueError('Unknown decoder')
    if x==0 or y==0 or x==w-1 or y==h-1:return [float(x),float(y)],'border_fallback'
    def offset(left,center,right):
        denom=float(left)-2*float(center)+float(right)
        if denom>=-1e-6:return 0.,False
        delta=.5*(float(left)-float(right))/denom
        return max(-.5,min(.5,delta)),True
    dx,okx=offset(logits[y,x-1],logits[y,x],logits[y,x+1]);dy,oky=offset(logits[y-1,x],logits[y,x],logits[y+1,x])
    return [float(x)+dx,float(y)+dy],'refined' if okx and oky else 'curvature_axis_fallback'


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();out=args.output.resolve()
    if out.exists() or not out.is_relative_to(ROOT):parser.error('New workspace output required')
    protected=json.loads((PRIOR/'protected_before.json').read_text())
    for p in PRIOR.rglob('*'):
        if p.is_file():protected[p.relative_to(ROOT).as_posix()]=sha(p)
    changes=lambda:[p for p,h in protected.items() if not (resolve_workspace_path(ROOT/p)).is_file() or sha(resolve_workspace_path(ROOT/p))!=h]
    assert not changes()
    rows=[r for r in json.loads((PRIOR/'development_snapshot.json').read_text()) if r['split']=='val']
    assert len(rows)==len({r['subject_id'] for r in rows})==23
    models={'retained192':BASE/'runs/eye_crop_192_v1/best.pt','finetune192':PRIOR/'input192/step_280.pt','finetune256':PRIOR/'input256/step_280.pt'}
    out.mkdir(parents=True)
    config={'protocol_sha256':sha(PROTOCOL),'source_code_sha256':sha(Path(__file__)),'model_sha256':{n:sha(p) for n,p in models.items()},
            'snapshot_sha256':sha(PRIOR/'development_snapshot.json'),'scale_snapshot_sha256':sha(PRIOR/'scale_snapshot.jsonl'),
            'primary_model':'retained192','decoders':['argmax','quadratic_subpixel'],'test_used':False,'fullface12_used':False,'trained':False}
    (out/'config.json').write_text(json.dumps(config,indent=2))
    import torch
    import numpy as np
    from PIL import Image
    from collections import Counter
    torch.set_num_threads(4);scales=latest(PRIOR/'scale_snapshot.jsonl');all_points=[];all_eyes=[];summary={}
    for name,path in models.items():
        checkpoint=torch.load(path,map_location='cpu',weights_only=True);size=checkpoint['size'];assert checkpoint['architecture']=='tiny_unet_eye_v3'
        model=network(torch,spatial_logits=True,targets=2);model.load_state_dict(checkpoint['state_dict']);model.eval()
        for row in rows:
            with Image.open(image_path(row['relative_path'])) as image:image=image.convert('RGB')
            assert sha(image_path(row['relative_path']))==row['image_sha256']
            scale=scales.get(row['relative_path'])
            if scale:assert scale['image_sha256']==row['image_sha256']
            for eye in ('od','os'):
                crop,t=crop_eye(image,eye,row['orientation']);array,lb=prepare(crop,size)
                with torch.no_grad():heat,visibility=model(torch.tensor(array[None]))
                logits=heat[0].numpy();flags=visibility[0].softmax(-1).tolist()
                radius=radius_from_endpoints(scale['iris_endpoints'][eye+'_iris_left'],scale['iris_endpoints'][eye+'_iris_right'],image.width,image.height) if scale and scale['scale_valid'][eye] else None
                for mode in config['decoders']:
                    predictions={}
                    for i,kind in enumerate(('pupil','reflex')):
                        peak,decode_status=decode(logits[i],mode);local=inverse(peak,lb);xy=to_source(local,t)
                        visibility_name=VISIBILITY[max(range(3),key=lambda j:flags[i][j])]
                        in_crop=0<=local[0]<crop.width and 0<=local[1]<crop.height
                        truth=row['points'][eye+'_'+kind];error=math.dist(xy,truth['xy']) if truth['visibility']=='visible' else None
                        p={'image':row['relative_path'],'subject_id':row['subject_id'],'eye':eye,'kind':kind,'model':name,'decoder':mode,
                           'prediction':xy,'truth':truth['xy'],'truth_visibility':truth['visibility'],'error_px':error,
                           'predicted_visibility':visibility_name,'in_crop':in_crop,'decode_status':decode_status,'crop_transform':t,'letterbox':lb}
                        all_points.append(p);predictions[kind]=p
                    if all(predictions[k]['truth_visibility']=='visible' for k in ('pupil','reflex')):
                        p,r=predictions['pupil'],predictions['reflex'];e=paired_errors(p['prediction'],r['prediction'],p['truth'],r['truth'])
                        all_eyes.append({'image':row['relative_path'],'subject_id':row['subject_id'],'eye':eye,'source':row['relative_path'].split('/')[0],
                                         'model':name,'decoder':mode,'pupil_error':p['error_px'],'reflex_error':r['error_px'],
                                         'radius_px':radius,'normalized_vector_error':e['vector_error']/radius if radius else None,
                                         'predicted_visible_pair':all(v['predicted_visibility']=='visible' and v['in_crop'] for v in predictions.values()),**e})
        for mode in config['decoders']:
            points=[p for p in all_points if p['model']==name and p['decoder']==mode]
            eyes=[e for e in all_eyes if e['model']==name and e['decoder']==mode]
            summary[name+'_'+mode]={'visible_centers':sum(p['error_px'] is not None for p in points),'paired_eyes':len(eyes),
                'center_error_px':summarize([p['error_px'] for p in points if p['error_px'] is not None]),
                'pupil_error_paired':summarize([e['pupil_error'] for e in eyes]),'reflex_error_paired':summarize([e['reflex_error'] for e in eyes]),
                'vector_error_px':summarize([e['vector_error'] for e in eyes]),'normalized_vector_error':summarize([e['normalized_vector_error'] for e in eyes if e['normalized_vector_error'] is not None]),
                'mse_decomposition':{key:sum(e[key] for e in eyes)/len(eyes) for key in ('pupil_mse','reflex_mse','error_dot','vector_mse')},
                'visible_pairs':sum(e['predicted_visible_pair'] for e in eyes),'decode_status':dict(Counter(p['decode_status'] for p in points))}
    reference={'retained192':json.loads((PRIOR/'retained_baseline_validation.json').read_text()),'finetune192':json.loads((PRIOR/'input192/final_validation.json').read_text()),'finetune256':json.loads((PRIOR/'input256/final_validation.json').read_text())}
    for name,r in reference.items():
        s=summary[name+'_argmax'];assert s['visible_centers']==88 and s['paired_eyes']==42 and s['normalized_vector_error']['count']==29
        assert abs(s['center_error_px']['mean']-r['center_error_px']['mean'])<1e-8
        assert abs(s['vector_error_px']['mean']-r['summary']['vector_error_px']['mean'])<1e-8
        assert abs(s['normalized_vector_error']['mean']-r['summary']['vector_error_over_iris_radius']['mean'])<1e-8
    primary=[e for e in all_eyes if e['model']=='retained192'];old={(e['image'],e['eye']):e for e in primary if e['decoder']=='argmax'}
    new={(e['image'],e['eye']):e for e in primary if e['decoder']=='quadratic_subpixel'}
    clusters={r['subject_id']:[0.,0] for r in rows};deltas=[]
    for key,a in old.items():
        b=new[key];deltas.append({'image':key[0],'eye':key[1],'delta_vector_px':b['vector_error']-a['vector_error']})
        if a['normalized_vector_error'] is not None:
            c=clusters[a['subject_id']];c[0]+=b['normalized_vector_error']-a['normalized_vector_error'];c[1]+=1
    values=np.array(list(clusters.values()));rng=np.random.default_rng(31415);resampled=values[rng.integers(0,23,(10000,23))].sum(1);valid=resampled[:,1]>0
    ci={'mean_delta_norm':float(values[:,0].sum()/values[:,1].sum()),'bootstrap95':np.quantile(resampled[valid,0]/resampled[valid,1],[.025,.975]).tolist(),
        'subjects':23,'normalized_eyes':29,'vector_px_improved_eyes':sum(d['delta_vector_px']<0 for d in deltas)}
    result={'metrics':summary,'primary_subject_bootstrap':ci,'protected_count':len(protected),'protected_changes':changes(),'runtime_decoder_changed':False,'classifier_changed':False,'trained':False,'fullface12_used':False,'test_used':False}
    assert not changes()
    for name,data in (('summary.json',result),('points.json',all_points),('paired_eyes.json',all_eyes),('retained_decoder_deltas.json',deltas),('protected_before.json',protected)):(out/name).write_text(json.dumps(data,indent=2))
    lines=['# Subpixel decoder pilot + attribution','', '| Model / decode | Center px | Pupil paired px | Reflex paired px | Vector px | Vector / iris |','|---|---|---|---|---|---|']
    for name,s in summary.items():lines.append(f'| {name} | {s["center_error_px"]["mean"]:.4f} | {s["pupil_error_paired"]["mean"]:.4f} | {s["reflex_error_paired"]["mean"]:.4f} | {s["vector_error_px"]["mean"]:.4f} | {s["normalized_vector_error"]["mean"]:.4f} |')
    lines+=['','Primary: retained192 quadratic_subpixel minus argmax. Same23 validation subjects, 42 paired eyes, 29 normalized eyes. No train/threshold search/fullface12/test use.',
            '',json.dumps(ci,indent=2),'', '## MSE decomposition','',json.dumps({n:s['mse_decomposition'] for n,s in summary.items() if n.endswith('_argmax')},indent=2),
            '', 'MSE_vector=MSE_pupil+MSE_reflex-2*error_dot. Larger center errors or reduced common-mode cancellation can increase vector error. Decomposition is descriptive, not proof of a physical cause.',
            '', 'Parabola phantom recovery does not prove CNN heatmaps are quadratic or optics calibrated. Repeatedly viewed validation, one retained checkpoint; no promotion. Runtime decoder and classifier remain bound to original argmax. Do not feed experimental coordinates to the frozen classifier.',
            '',f'Argmax reproduced all3 historical/final reports to1e-8. {len(protected)} protected files unchanged. Details: points.json, paired_eyes.json and retained_decoder_deltas.json.']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n');print(json.dumps({'metrics':{n:{'center_px':s['center_error_px']['mean'],'vector_px':s['vector_error_px']['mean'],'vector_norm':s['normalized_vector_error']['mean']} for n,s in summary.items()},'primary':ci,'protected':len(protected)},indent=2))


if __name__=='__main__':main()
