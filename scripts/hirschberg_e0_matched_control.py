"""Matched CPU/data ablation in new output only. Reuses original architecture and losses."""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.workspace_paths import resolve_workspace_path
from research.hirschberg_localization.data import ROOT, sha, image_path, check_record, latest
from research.hirschberg_localization.eye_crops import crop_conflicts
from scripts.hirschberg_localizer import network, localization_loss
from scripts.hirschberg_eye_localizer import eye_tensors, predict_eyes
from scripts.benchmark_hirschberg_geometry import run


class BatchStream:
    """Shuffle every complete data pass; carry tails into the next full batch."""
    def __init__(self,count,seed):
        if count<1:raise ValueError('Nonempty pool required')
        self.count=count;self.rng=random.Random(seed)
        self.order=[];self.cursor=0;self.seen=0;self.passes_started=0

    def take(self,size):
        if size<1:raise ValueError('Positive batch required')
        batch=[]
        while len(batch)<size:
            if self.cursor==len(self.order):
                self.order=list(range(self.count));self.rng.shuffle(self.order)
                self.cursor=0;self.passes_started+=1
            n=min(size-len(batch),len(self.order)-self.cursor)
            batch.extend(self.order[self.cursor:self.cursor+n]);self.cursor+=n
        self.seen+=size
        return batch

    def state(self):
        return {'count':self.count,'order':self.order.copy(),'cursor':self.cursor,
                'seen':self.seen,'passes_started':self.passes_started,'rng_state':self.rng.getstate()}

    def restore(self,state):
        self.count=state['count'];self.order=state['order'].copy();self.cursor=state['cursor']
        self.seen=state['seen'];self.passes_started=state['passes_started'];self.rng.setstate(state['rng_state'])


def weights_digest(state):
    digest=hashlib.sha256()
    for name,tensor in sorted(state.items()):
        digest.update(name.encode());digest.update(str(tensor.dtype).encode());digest.update(str(tuple(tensor.shape)).encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--steps',type=int,default=1120)
    p.add_argument('--milestone',type=int,default=280)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--threads',type=int,default=4)
    args=p.parse_args();args.output=args.output.resolve()
    if not args.output.is_relative_to(ROOT) or args.output.exists():p.error('New output folder inside workspace required')
    if args.steps<1 or args.milestone<1 or args.threads<1:p.error('Positive step/milestone/thread counts required')
    import torch
    import numpy as np
    from PIL import Image
    torch.set_num_threads(args.threads);torch.use_deterministic_algorithms(True)
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    base=resolve_workspace_path(ROOT/'research/hirschberg_localization/runs')
    sources={'old_data':base/'eye_crop_192_v1/development_snapshot.json',
             'added25':base/'eye_crop_192_added25_v1/development_snapshot.json'}
    snapshots={n:json.loads(path.read_text(encoding='utf-8')) for n,path in sources.items()}
    val=[r for r in snapshots['old_data'] if r['split']=='val']
    assert len(val)==23 and val==[r for r in snapshots['added25'] if r['split']=='val']
    training={n:[r for r in rows if r['split']=='train'] for n,rows in snapshots.items()}
    assert len(training['old_data'])==109 and len(training['added25'])==134
    assert [r for r in training['added25'] if not r.get('source_relative_path')]==training['old_data']
    for name,rows in snapshots.items():
        assert all(r['split'] in ('train','val') for r in rows)
        for row in rows:
            errors=check_record(row)
            if errors:p.error(json.dumps({'image':row['relative_path'],'errors':errors}))
        train_ids={r['subject_id'] for r in training[name]}
        assert not train_ids & {r['subject_id'] for r in val}
    audit_manifest=resolve_workspace_path(ROOT/'research/hirschberg_localization/audits/added25_vector_regression_v2/protected_before.json')
    protected=json.loads(audit_manifest.read_text(encoding='utf-8'))
    changes=[path for path,digest in protected.items() if sha(resolve_workspace_path(ROOT/path))!=digest]
    if changes:p.error('Inputs changed since audit: '+json.dumps(changes))
    args.output.mkdir(parents=True)
    (args.output/'protected_before.json').write_text(json.dumps(protected,indent=2),encoding='utf-8')
    milestones=sorted(set(range(args.milestone,args.steps+1,args.milestone))|{args.steps})
    scales_path=resolve_workspace_path(ROOT/'data/processed/hirschberg_iris_scale_reviews.jsonl');scales=latest(scales_path)
    initial=network(torch,spatial_logits=True,targets=2).state_dict()
    initial_hash=weights_digest(initial)
    source_codes=('scripts/hirschberg_e0_matched_control.py','scripts/hirschberg_eye_localizer.py',
        'scripts/hirschberg_localizer.py','scripts/benchmark_hirschberg_geometry.py',
        'research/hirschberg_localization/eye_crops.py','research/hirschberg_localization/geometry.py')
    protocol={'experiment':'E0 matched CPU/data pilot','seed':args.seed,'backend':'cpu','threads':args.threads,
        'deterministic_algorithms':True,'torch_version':str(torch.__version__),'steps_per_case':args.steps,
        'batch_size':8,'examples_per_case':args.steps*8,'milestones':milestones,'architecture':'tiny_unet_eye_v3',
        'size':192,'optimizer':'Adam','learning_rate':1e-3,'loss':'spatial CE + 0.1 visibility CE',
        'primary_comparison':'fixed final update, raw vector and iris-normalized vector; not best-validation hunting',
        'best_checkpoint_role':'secondary only, equal milestone opportunities',
        'sampler':'shuffled cycling stream, tails carried, no partial batches or discarded samples',
        'cases_interleaved':True,'initial_weights_sha256':initial_hash,'scales_sha256':sha(scales_path),
        'source_snapshot_sha256':{n:sha(path) for n,path in sources.items()},
        'source_code_sha256':{path:sha(resolve_workspace_path(ROOT/path)) for path in source_codes},'test_evaluated':False,
        'labels_inferred':False,'pipeline_modified':False,
        'limitations':'Single prespecified seed; modified common batching policy versus historical epoch runs. Dataset changes also change batch composition/sampling frequencies.'}
    (args.output/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    bank={}
    for row in training['added25']:
        with Image.open(image_path(row['relative_path'])) as source:image=source.convert('RGB')
        if crop_conflicts(row,image):raise ValueError('Unexpected eye-crop conflict')
        for eye in ('od','os'):bank[(row['relative_path'],eye)]=eye_tensors(row,eye,image,192,torch)
    cases={}
    for name in ('old_data','added25'):
        folder=args.output/name;folder.mkdir()
        model=network(torch,spatial_logits=True,targets=2);model.load_state_dict(initial)
        assert weights_digest(model.state_dict())==initial_hash
        rows=training[name]
        keys=[(r['relative_path'],eye) for r in rows for eye in ('od','os')]
        cases[name]={'model':model,'optimizer':torch.optim.Adam(model.parameters(),lr=1e-3),
            'stream':BatchStream(len(keys),args.seed),'keys':keys,'history':[],'best':float('inf'),
            'losses':[],'folder':folder,'exposures':[0]*len(keys),'sampler_digest':hashlib.sha256()}
        torch.save({'state_dict':copy.deepcopy(initial),'weights_sha256':initial_hash},folder/'initial.pt')
        (folder/'development_snapshot.json').write_text(json.dumps(snapshots[name],indent=2),encoding='utf-8')
        config={**protocol,'case':name,'train_images':len(rows),'val_images':len(val),'train_eye_crops':len(keys),
                'source_snapshot_sha256':protocol['source_snapshot_sha256'][name],
                'selection_metric':'fixed-final-update primary; secondary best raw-vector among milestones'}
        (folder/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    start=time.monotonic()
    for step in range(1,args.steps+1):
        for name,case in cases.items():
            indices=case['stream'].take(8)
            for index in indices:case['exposures'][index]+=1
            case['sampler_digest'].update(json.dumps(indices).encode())
            batch=[bank[case['keys'][i]] for i in indices]
            x,target,mask,flags=[torch.stack([b[i] for b in batch]) for i in range(4)]
            model=case['model'];model.train();heat,visibility=model(x)
            loss=localization_loss(heat,target,mask,torch)+.1*torch.nn.functional.cross_entropy(visibility.reshape(-1,3),flags.reshape(-1))
            optimizer=case['optimizer'];optimizer.zero_grad();loss.backward();optimizer.step()
            case['losses'].append(loss.item())
        if step%25==0:
            progress={'step':step,'budget':args.steps,'elapsed_seconds':round(time.monotonic()-start,2),
                      'last_loss':{n:c['losses'][-1] for n,c in cases.items()}}
            (args.output/'progress.json').write_text(json.dumps(progress,indent=2),encoding='utf-8')
            print(json.dumps(progress),flush=True)
        if step in milestones:
            for name,case in cases.items():
                model=case['model'];model.eval()
                metrics=run(model,val,192,torch,'cpu',scales,predictor=predict_eyes)
                score=metrics['summary']['vector_error_px']['mean']
                point={'step':step,'mean_train_loss_since_last_milestone':statistics_mean(case['losses']),
                    'val_vector_error_px':score,'val_center_error_px':metrics['center_error_px']['mean'],
                    'val_normalized_vector_error':metrics['summary']['vector_error_over_iris_radius']['mean'],
                    'examples_seen':case['stream'].seen,'completed_data_passes':case['stream'].seen/len(case['keys'])}
                case['history'].append(point);case['losses']=[]
                folder=case['folder']
                checkpoint={'architecture':'tiny_unet_eye_v3','size':192,'step':step,
                    'epoch':math.floor(case['stream'].seen/len(case['keys'])),
                    'state_dict':model.state_dict(),'optimizer_state_dict':case['optimizer'].state_dict(),
                    'torch_rng_state':torch.get_rng_state(),'sampler_state':case['stream'].state(),
                    'selection_subjects':sorted({r['subject_id'] for r in snapshots[name]}),
                    'selection_hashes':sorted({r['image_sha256'] for r in snapshots[name]}),
                    'initial_weights_sha256':initial_hash,'protocol_sha256':sha(args.output/'protocol.json')}
                torch.save(checkpoint,folder/f'step_{step:04d}.pt')
                (folder/f'validation_step_{step:04d}.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
                if score<case['best']:
                    case['best']=score;torch.save(checkpoint,folder/'best.pt')
                    (folder/'validation_geometry.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
                (folder/'history.json').write_text(json.dumps(case['history'],indent=2),encoding='utf-8')
                print(json.dumps({'case':name,**point}),flush=True)
    for name,case in cases.items():
        assert case['stream'].seen==args.steps*8
        exposure={'total':sum(case['exposures']),'min':min(case['exposures']),'max':max(case['exposures']),
            'stream_sha256':case['sampler_digest'].hexdigest(),'rows':[{'image':k[0],'eye':k[1],'times_seen':v} for k,v in zip(case['keys'],case['exposures'])]}
        (case['folder']/'exposures.json').write_text(json.dumps(exposure,indent=2),encoding='utf-8')
    changed=[path for path,digest in protected.items() if sha(resolve_workspace_path(ROOT/path))!=digest]
    assert not changed
    final={'completed_steps_per_case':args.steps,'cases':list(cases),'protected_file_count':len(protected),
           'protected_changes':changed,'test_evaluated':False,'classifier_modified':False,
           'elapsed_seconds':time.monotonic()-start}
    (args.output/'completion.json').write_text(json.dumps(final,indent=2),encoding='utf-8')
    print(json.dumps(final),flush=True)


def statistics_mean(items):
    return sum(items)/len(items)


if __name__=='__main__':main()
