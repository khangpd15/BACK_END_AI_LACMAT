"""Fixed paired pupil CE weighting experiment; original runtime stays unchanged."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.workspace_paths import resolve_workspace_path
from research.hirschberg_localization.data import ROOT,sha,latest,image_path,check_record
from research.hirschberg_localization.eye_crops import crop_conflicts
from research.hirschberg_localization.geometry import radius_from_endpoints,summarize
from scripts.hirschberg_localizer import network
from scripts.hirschberg_eye_localizer import eye_tensors,predict_eyes
from scripts.hirschberg_e0_matched_control import BatchStream,weights_digest
from scripts.audit_hirschberg_localization_errors import paired_errors
from scripts.benchmark_hirschberg_geometry import run

BASE=resolve_workspace_path(ROOT/'research/hirschberg_localization')
PRIOR=BASE/'runs/resolution_finetune_pilot_seed31415_v1'
AUDIT=BASE/'audits/subpixel_decoder_retained_and_finetune_v1'
MODEL=BASE/'runs/eye_crop_192_v1/best.pt'
CONTROL=PRIOR/'input192/step_280.pt'
PROTOCOL=BASE/'PAIRED_PUPIL_WEIGHT_PILOT_PROTOCOL.md'


def weighted_loss(logits,targets,mask,torch,pupil_weight=2.):
    if pupil_weight<=0:raise ValueError('Positive weight required')
    flat=targets.flatten(2)
    distribution=flat/flat.sum(-1,keepdim=True).clamp(min=1e-8)
    loss=-(distribution*logits.flatten(2).log_softmax(-1)).sum(-1)
    weights=torch.ones_like(mask)
    paired=(mask[:,0]>0)&(mask[:,1]>0)
    weights[:,0]=torch.where(paired,pupil_weight,1.)
    visible_weights=weights*mask
    return (loss*visible_weights).sum()/visible_weights.sum().clamp(min=1)


def diagnose(model,rows,scales,torch):
    from PIL import Image
    points=[];eyes=[]
    model.eval()
    for row in rows:
        with Image.open(image_path(row['relative_path'])) as im:image=im.convert('RGB')
        pred=predict_eyes(model,image,row['orientation'],192,torch,'cpu')
        scale=scales.get(row['relative_path'])
        if scale:assert scale['image_sha256']==row['image_sha256']
        for eye in ('od','os'):
            truth={k:row['points'][eye+'_'+k] for k in ('pupil','reflex')}
            paired=all(t['visibility']=='visible' for t in truth.values())
            for kind in truth:
                t=truth[kind];p=pred[eye+'_'+kind]
                points.append({'image':row['relative_path'],'subject_id':row['subject_id'],'eye':eye,'kind':kind,'paired':paired,
                               'error_px':math.dist(p['peak_xy'],t['xy']) if t['visibility']=='visible' else None})
            if not paired:continue
            p,r=pred[eye+'_pupil'],pred[eye+'_reflex']
            errors=paired_errors(p['peak_xy'],r['peak_xy'],truth['pupil']['xy'],truth['reflex']['xy'])
            radius=radius_from_endpoints(scale['iris_endpoints'][eye+'_iris_left'],scale['iris_endpoints'][eye+'_iris_right'],image.width,image.height) if scale and scale['scale_valid'][eye] else None
            eyes.append({'image':row['relative_path'],'subject_id':row['subject_id'],'eye':eye,'source':row['relative_path'].split('/')[0],
                         'pupil_error':math.dist(p['peak_xy'],truth['pupil']['xy']),'reflex_error':math.dist(r['peak_xy'],truth['reflex']['xy']),
                         'gt_zero_vector':truth['pupil']['xy']==truth['reflex']['xy'],
                         'normalized_vector_error':errors['vector_error']/radius if radius else None,
                         'predicted_visible_pair':all(x['visibility']=='visible' and x['in_image'] for x in (p,r)),**errors})
    def group(es):
        return {k:summarize([e[k] for e in es if e[k] is not None]) for k in ('pupil_error','reflex_error','vector_error','normalized_vector_error')}
    summary={'paired':group(eyes),'paired_visible_centers':summarize([p['error_px'] for p in points if p['paired'] and p['error_px'] is not None]),
             'unpaired_visible_centers':summarize([p['error_px'] for p in points if not p['paired'] and p['error_px'] is not None]),
             'mse_decomposition':{k:sum(e[k] for e in eyes)/len(eyes) for k in ('pupil_mse','reflex_mse','error_dot','vector_mse')},
             'by_source':{s:group([e for e in eyes if e['source']==s]) for s in sorted({e['source'] for e in eyes})},
             'by_gt_zero_vector':{str(z):group([e for e in eyes if e['gt_zero_vector']==z]) for z in (False,True)},
             'visible_pairs':sum(e['predicted_visible_pair'] for e in eyes)}
    return {'summary':summary,'points':points,'paired_eyes':eyes}


def bootstrap(a,b,rows):
    import numpy as np
    old={(e['image'],e['eye']):e for e in a['paired_eyes']}
    new={(e['image'],e['eye']):e for e in b['paired_eyes']};assert old.keys()==new.keys()
    clusters={r['subject_id']:[0.,0] for r in rows}
    for key,e in old.items():
        if e['normalized_vector_error'] is not None:
            c=clusters[e['subject_id']];c[0]+=new[key]['normalized_vector_error']-e['normalized_vector_error'];c[1]+=1
    values=np.array(list(clusters.values()));rng=np.random.default_rng(31415)
    samples=values[rng.integers(0,len(values),(10000,len(values)))].sum(1);valid=samples[:,1]>0
    return {'subjects':len(values),'normalized_eyes':int(values[:,1].sum()),'mean_delta':float(values[:,0].sum()/values[:,1].sum()),
            'bootstrap95':np.quantile(samples[valid,0]/samples[valid,1],[.025,.975]).tolist(),
            'raw_vector_improved_eyes':sum(new[k]['vector_error']<e['vector_error'] for k,e in old.items())}


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();out=args.output.resolve()
    if out.exists() or not out.is_relative_to(ROOT):parser.error('New workspace output required')
    import torch
    from PIL import Image
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True);torch.manual_seed(31415)
    protected=json.loads((AUDIT/'protected_before.json').read_text())
    for p in AUDIT.rglob('*'):
        if p.is_file():protected[p.relative_to(ROOT).as_posix()]=sha(p)
    changes=lambda:[p for p,h in protected.items() if not (resolve_workspace_path(ROOT/p)).is_file() or sha(resolve_workspace_path(ROOT/p))!=h]
    assert not changes()
    pc=json.loads((PRIOR/'config.json').read_text());rows=json.loads((PRIOR/'development_snapshot.json').read_text())
    train=[r for r in rows if r['split']=='train'];val=[r for r in rows if r['split']=='val']
    assert len(train)==134 and len(val)==23 and len(rows)==157
    assert not {r['subject_id'] for r in train}&{r['subject_id'] for r in val}
    reserved=latest(BASE/'audits/fullface12_cnn_reference_eval_v1/cohort_role_snapshot.jsonl')
    assert not {r['subject_id'] for r in reserved.values()}&{r['subject_id'] for r in rows}
    assert sha(MODEL)==pc['model_sha256'] and str(torch.__version__)==pc['torch_version']
    assert sha(resolve_workspace_path(ROOT/'scripts/hirschberg_resolution_finetune_pilot.py'))==pc['source_code_sha256']
    assert sha(PRIOR/'scale_snapshot.jsonl')==pc['scale_snapshot_sha256']
    assert rows==json.loads((BASE/'runs/sampling_replication_seeds7_2026_v1/development_snapshot.json').read_text())
    tensors=[]
    for row in rows:
        assert not check_record(row) and sha(image_path(row['relative_path']))==row['image_sha256']
        with Image.open(image_path(row['relative_path'])) as im:image=im.convert('RGB')
        assert not crop_conflicts(row,image)
        if row['split']=='train':
            tensors.extend(eye_tensors(row,e,image,192,torch) for e in ('od','os'))
    stream=BatchStream(268,31415);plan=[stream.take(8) for _ in range(280)]
    planhash=hashlib.sha256(json.dumps(plan).encode()).hexdigest();assert planhash==pc['source_index_plan_sha256']
    counts=[0]*268
    for batch in plan:
        for index in batch:counts[index]+=1
    assert counts==pc['exposure_counts']
    checkpoint=torch.load(MODEL,map_location='cpu',weights_only=True)
    control=torch.load(CONTROL,map_location='cpu',weights_only=True)
    assert control['step']==280 and control['size']==192 and control['seed']==31415
    assert control['sampler_indices_sha256']==planhash and control['initial_weights_sha256']==weights_digest(checkpoint['state_dict'])==pc['initial_weights_sha256']
    assert pc['steps']==280 and pc['batch_size']==8 and pc['lr']==.0001
    model=network(torch,spatial_logits=True,targets=2);model.load_state_dict(checkpoint['state_dict'])
    historical=network(torch,spatial_logits=True,targets=2);historical.load_state_dict(control['state_dict'])
    scales=latest(PRIOR/'scale_snapshot.jsonl')
    out.mkdir(parents=True)
    config={**pc,'sizes':[192],'paired_pupil_weight':2.,'historical_control_checkpoint_sha256':sha(CONTROL),
            'protocol_sha256':sha(PROTOCOL),'source_code_sha256':sha(Path(__file__)),'model_promoted':False}
    (out/'config.json').write_text(json.dumps(config,indent=2));(out/'protected_before.json').write_text(json.dumps(protected,indent=2))
    diagnostics={name:diagnose(m,train,scales,torch) for name,m in [('retained',model),('matched192',historical)]}
    (out/'train_only_diagnostics.json').write_text(json.dumps(diagnostics,indent=2))
    print(json.dumps({'stage':'train_diagnostics','summary':{n:d['summary']['paired'] for n,d in diagnostics.items()}},indent=2),flush=True)
    optimizer=torch.optim.Adam(model.parameters(),lr=.0001);losses=[];start=time.monotonic()
    for step,indices in enumerate(plan,1):
        model.train();x,target,mask,flags=[torch.stack([tensors[index][i] for index in indices]) for i in range(4)]
        heat,visibility=model(x)
        loss=weighted_loss(heat,target,mask,torch)+.1*torch.nn.functional.cross_entropy(visibility.reshape(-1,3),flags.reshape(-1))
        assert torch.isfinite(loss)
        optimizer.zero_grad();loss.backward();optimizer.step();losses.append(loss.item())
        if step in (70,140,210,280):
            assert all(torch.isfinite(v).all() for v in model.state_dict().values())
            torch.save({'architecture':'tiny_unet_eye_v3','size':192,'state_dict':model.state_dict(),'optimizer_state_dict':optimizer.state_dict(),
                        'step':step,'seed':31415,'sampler_indices_sha256':planhash,'initial_weights_sha256':pc['initial_weights_sha256'],
                        'paired_pupil_weight':2.},out/f'step_{step}.pt')
        if step%10==0:
            status={'step':step,'total':280,'loss':loss.item(),'elapsed_seconds':time.monotonic()-start}
            (out/'progress.json').write_text(json.dumps(status,indent=2));print(json.dumps(status),flush=True)
    (out/'training_losses.json').write_text(json.dumps(losses))
    model.eval();report=run(model,val,192,torch,'cpu',scales,predictor=predict_eyes)
    (out/'final_validation.json').write_text(json.dumps(report,indent=2))
    # Cached argmax predictions from the prior fixed audit, no control retraining.
    prior_eyes=json.loads((AUDIT/'paired_eyes.json').read_text())
    references={}
    for name,key in [('retained','retained192'),('matched192','finetune192')]:
        references[name]={'paired_eyes':[e for e in prior_eyes if e['model']==key and e['decoder']=='argmax']}
    weighted=diagnose(model,val,scales,torch)
    assert weighted['summary']['paired']['vector_error']['count']==42 and weighted['summary']['paired']['normalized_vector_error']['count']==29
    assert abs(weighted['summary']['paired']['vector_error']['mean']-report['summary']['vector_error_px']['mean'])<1e-8
    (out/'weighted_validation_attribution.json').write_text(json.dumps(weighted,indent=2))
    completion={'weighted_summary':weighted['summary'],'primary_vs_matched192':bootstrap(references['matched192'],weighted,val),
                'secondary_vs_retained':bootstrap(references['retained'],weighted,val),'steps':280,'model_promoted':False,
                'test_used':False,'fullface12_used':False,'protected_count':len(protected),'protected_changes':changes(),
                'elapsed_seconds':time.monotonic()-start}
    assert not changes();(out/'completion.json').write_text(json.dumps(completion,indent=2));print(json.dumps(completion,indent=2),flush=True)


if __name__=='__main__':main()
