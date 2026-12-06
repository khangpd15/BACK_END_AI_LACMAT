"""E2: cap added-source exposure at 10%, retaining E0 loss and source subsequences."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.workspace_paths import resolve_workspace_path
from research.hirschberg_localization.data import ROOT, sha, check_record, image_path, latest
from research.hirschberg_localization.eye_crops import crop_conflicts
from scripts.hirschberg_localizer import network, localization_loss
from scripts.hirschberg_eye_localizer import eye_tensors, predict_eyes
from scripts.hirschberg_e0_matched_control import weights_digest
from scripts.hirschberg_source_sampler import CappedSourceStream
from scripts.benchmark_hirschberg_geometry import run


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();output=args.output.resolve()
    if not output.is_relative_to(ROOT) or output.exists():parser.error('New workspace output required')
    import numpy as np
    import torch
    from PIL import Image
    base=resolve_workspace_path(ROOT/'research/hirschberg_localization/runs')
    e0_path=base/'e0_matched_cpu_steps_seed42_v1';baseline=e0_path/'added25'
    e1_path=base/'e1_added25_vector_huber_seed42_v1'
    e0=json.loads((e0_path/'protocol.json').read_text(encoding='utf-8'))
    assert json.loads((e0_path/'completion.json').read_text(encoding='utf-8'))['completed_steps_per_case']==1120
    assert json.loads((e1_path/'completion.json').read_text(encoding='utf-8'))['completed_steps']==1120
    assert e0['steps_per_case']==1120 and e0['milestones']==[280,560,840,1120]
    assert e0['batch_size']==8 and e0['threads']==4 and e0['seed']==42 and e0['backend']=='cpu'
    assert e0['architecture']=='tiny_unet_eye_v3' and e0['size']==192 and e0['learning_rate']==1e-3
    assert e0['optimizer']=='Adam' and str(torch.__version__)==e0['torch_version']
    rows=json.loads((baseline/'development_snapshot.json').read_text(encoding='utf-8'))
    train=[r for r in rows if r['split']=='train'];val=[r for r in rows if r['split']=='val']
    assert len(train)==134 and len(val)==23 and len(rows)==157
    assert not {r['subject_id'] for r in train}&{r['subject_id'] for r in val}
    assert not {r['image_sha256'] for r in train}&{r['image_sha256'] for r in val}
    for row in rows:
        errors=check_record(row)
        if errors:parser.error(json.dumps({'image':row['relative_path'],'errors':errors}))
    protected=json.loads((e1_path/'protected_before.json').read_text(encoding='utf-8'))
    # Verify already-frozen hashes before collecting any new hashes.
    changed=[p for p,d in protected.items() if sha(resolve_workspace_path(ROOT/p))!=d]
    if changed:parser.error('Protected inputs changed: '+json.dumps(changed))
    e1_protocol=json.loads((e1_path/'protocol.json').read_text(encoding='utf-8'))
    for relative,digest in e1_protocol['source_code_sha256'].items():
        assert sha(resolve_workspace_path(ROOT/relative))==digest;protected[relative]=digest
    for folder in (e0_path,e1_path):
        for path in folder.rglob('*'):
            if path.is_file():protected[path.relative_to(ROOT).as_posix()]=sha(path)
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    random.seed(42);np.random.seed(42);torch.manual_seed(42)
    initial=torch.load(baseline/'initial.pt',map_location='cpu',weights_only=True)
    assert weights_digest(initial['state_dict'])==e0['initial_weights_sha256']
    scales_path=resolve_workspace_path(ROOT/'data/processed/hirschberg_iris_scale_reviews.jsonl')
    assert sha(scales_path)==e0['scales_sha256'];scales=latest(scales_path)
    keys=[(r['relative_path'],eye) for r in train for eye in ('od','os')]
    added_paths={r['relative_path'] for r in train if r.get('source_relative_path')}
    assert len(added_paths)==25
    added_indices=[i for i,k in enumerate(keys) if k[0] in added_paths]
    assert len(added_indices)==50 and len(keys)==268
    bank={}
    for row in train:
        with Image.open(image_path(row['relative_path'])) as source:image=source.convert('RGB')
        if crop_conflicts(row,image):raise ValueError('Unexpected crop conflict')
        for eye in ('od','os'):bank[(row['relative_path'],eye)]=eye_tensors(row,eye,image,192,torch)
    stream=CappedSourceStream(len(keys),added_indices,42)
    # Freeze exact planned sequence/exposures without using any image labels.
    planner=CappedSourceStream(len(keys),added_indices,42);planned=[0]*len(keys);planned_digest=hashlib.sha256()
    for _ in range(1120):
        batch=planner.take(8);planned_digest.update(json.dumps(batch).encode())
        for index in batch:planned[index]+=1
    assert planner.source_seen=={'original':8064,'added':896}
    assert min(planned)>0
    model=network(torch,spatial_logits=True,targets=2);model.load_state_dict(initial['state_dict'])
    assert weights_digest(model.state_dict())==e0['initial_weights_sha256']
    optimizer=torch.optim.Adam(model.parameters(),lr=1e-3)
    original_exposure=json.loads((baseline/'exposures.json').read_text(encoding='utf-8'))
    e0_added=sum(r['times_seen'] for r in original_exposure['rows'] if r['image'] in added_paths)
    output.mkdir(parents=True)
    protocol={**e0,'experiment':'E2 added-source cap 10%','cases_interleaved':False,
        'control_relative_path':e0_path.relative_to(ROOT).as_posix(),'control_case':'added25',
        'control_protocol_sha256':sha(e0_path/'protocol.json'),
        'control_snapshot_sha256':sha(baseline/'development_snapshot.json'),
        'control_exposures_sha256':sha(baseline/'exposures.json'),
        'loss':'spatial CE + 0.1 visibility CE','vector_weight':0.0,
        'sampler':'E0 source subsequences queued, every tenth example added; remaining slots original',
        'added_indices':added_indices,'train_images':134,'train_eye_crops':268,'val_images':23,
        'planned_original_examples':8064,'planned_added_examples':896,'planned_added_fraction':0.1,
        'e0_actual_added_examples':e0_added,'e0_actual_added_fraction':e0_added/8960,
        'planned_exposures':planned,'planned_stream_sha256':planned_digest.hexdigest(),
        'all_training_eyes_exposed':True,'within_source_order':'same prefix as E0 uniform reference stream',
        'primary_comparison':'fixed final update versus E0 Added-25 on same raw and iris-normalized geometry',
        'source_code_sha256':{p:sha(resolve_workspace_path(ROOT/p)) for p in (*e0['source_code_sha256'],
            'scripts/hirschberg_source_sampler.py','scripts/hirschberg_e2_source_control.py')},
        'limitations':'One seed/dose. Source proportions, total source exposures and minibatch interleaving change together; no universal causal claim. Validation repeatedly used for development. No clinical accuracy.'}
    (output/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    (output/'protected_before.json').write_text(json.dumps(protected,indent=2),encoding='utf-8')
    (output/'development_snapshot.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
    torch.save(initial,output/'initial.pt')
    exposure=[0]*len(keys);digest=hashlib.sha256();history=[];losses=[];best=float('inf');start=time.monotonic()
    for step in range(1,1121):
        indices=stream.take(8);digest.update(json.dumps(indices).encode())
        for index in indices:exposure[index]+=1
        batch=[bank[keys[i]] for i in indices]
        x,target,mask,flags=[torch.stack([b[i] for b in batch]) for i in range(4)]
        model.train();heat,visibility=model(x)
        loss=localization_loss(heat,target,mask,torch)+.1*torch.nn.functional.cross_entropy(visibility.reshape(-1,3),flags.reshape(-1))
        if not bool(torch.isfinite(loss)):raise ValueError(f'Nonfinite loss at update {step}')
        optimizer.zero_grad();loss.backward();optimizer.step();losses.append(loss.item())
        if step%25==0 or step==1120:
            progress={'step':step,'budget':1120,'elapsed_seconds':round(time.monotonic()-start,2),
                'last_loss':loss.item(),'examples_seen':stream.seen,'source_examples_seen':stream.source_seen}
            (output/'progress.json').write_text(json.dumps(progress,indent=2),encoding='utf-8')
            print(json.dumps(progress),flush=True)
        if step in e0['milestones']:
            assert stream.source_seen['added']==step*8//10
            model.eval();metrics=run(model,val,192,torch,'cpu',scales,predictor=predict_eyes)
            score=metrics['summary']['vector_error_px']['mean']
            point={'step':step,'loss':sum(losses)/len(losses),'val_vector_error_px':score,
                'val_center_error_px':metrics['center_error_px']['mean'],
                'val_normalized_vector_error':metrics['summary']['vector_error_over_iris_radius']['mean'],
                'examples_seen':stream.seen,'source_examples_seen':stream.source_seen.copy()}
            history.append(point);losses=[]
            checkpoint={'architecture':'tiny_unet_eye_v3','size':192,'step':step,
                'epoch':math.floor(stream.seen/len(keys)),'state_dict':model.state_dict(),
                'optimizer_state_dict':optimizer.state_dict(),'torch_rng_state':torch.get_rng_state(),
                'sampler_state':stream.state(),'initial_weights_sha256':e0['initial_weights_sha256'],
                'protocol_sha256':sha(output/'protocol.json'),
                'selection_subjects':sorted({r['subject_id'] for r in rows}),
                'selection_hashes':sorted({r['image_sha256'] for r in rows})}
            torch.save(checkpoint,output/f'step_{step:04d}.pt')
            (output/f'validation_step_{step:04d}.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
            if score<best:
                best=score;torch.save(checkpoint,output/'best.pt')
                (output/'validation_geometry.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
            (output/'history.json').write_text(json.dumps(history,indent=2),encoding='utf-8')
            print(json.dumps(point),flush=True)
    assert exposure==planned and digest.hexdigest()==protocol['planned_stream_sha256']
    assert stream.source_seen=={'original':8064,'added':896}
    exposures={'total':sum(exposure),'source_counts':stream.source_seen,'stream_sha256':digest.hexdigest(),
        'rows':[{'image':key[0],'eye':key[1],'source_group':'added' if i in stream.added else 'original','times_seen':count} for i,(key,count) in enumerate(zip(keys,exposure))]}
    (output/'exposures.json').write_text(json.dumps(exposures,indent=2),encoding='utf-8')
    changed=[p for p,d in protected.items() if sha(resolve_workspace_path(ROOT/p))!=d];assert not changed
    assert all(sha(resolve_workspace_path(ROOT/p))==d for p,d in protocol['source_code_sha256'].items())
    final={'completed_steps':1120,'source_plan_verified':True,'protected_file_count':len(protected),
        'protected_changes':changed,'test_evaluated':False,'classifier_modified':False,'elapsed_seconds':time.monotonic()-start}
    (output/'completion.json').write_text(json.dumps(final,indent=2),encoding='utf-8')
    print(json.dumps(final),flush=True)


if __name__=='__main__':main()
