"""E1: frozen Added-25 E0 batches/initialization with one masked vector-loss ablation."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.workspace_paths import resolve_workspace_path
from research.hirschberg_localization.data import ROOT, sha, check_record, image_path, latest
from research.hirschberg_localization.eye_crops import crop_conflicts
from scripts.hirschberg_localizer import network, localization_loss
from scripts.hirschberg_eye_localizer import eye_tensors, predict_eyes
from scripts.hirschberg_e0_matched_control import BatchStream, weights_digest
from scripts.hirschberg_vector_loss import vector_target, masked_vector_loss
from scripts.benchmark_hirschberg_geometry import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--control', type=Path, default=resolve_workspace_path(ROOT/'research/hirschberg_localization/runs/e0_matched_cpu_steps_seed42_v1'))
    args = parser.parse_args()
    output, control = args.output.resolve(), args.control.resolve()
    if not output.is_relative_to(ROOT) or output.exists():
        parser.error('New output inside workspace required; existing runs are protected')
    if not control.is_relative_to(ROOT):
        parser.error('Control must be inside this workspace')
    import numpy as np
    import torch
    from PIL import Image
    baseline = control/'added25'
    e0 = json.loads((control/'protocol.json').read_text(encoding='utf-8'))
    complete = json.loads((control/'completion.json').read_text(encoding='utf-8'))
    assert complete['completed_steps_per_case'] == 1120 and not complete['protected_changes']
    assert e0['steps_per_case'] == 1120 and e0['batch_size'] == 8
    assert e0['milestones'] == [280, 560, 840, 1120]
    assert e0['backend'] == 'cpu' and e0['threads'] == 4 and e0['seed'] == 42
    assert e0['architecture'] == 'tiny_unet_eye_v3' and e0['size'] == 192
    assert e0['learning_rate'] == 1e-3 and e0['optimizer'] == 'Adam'
    assert str(torch.__version__) == e0['torch_version']
    rows = json.loads((baseline/'development_snapshot.json').read_text(encoding='utf-8'))
    train, val = [r for r in rows if r['split']=='train'], [r for r in rows if r['split']=='val']
    assert len(train) == 134 and len(val) == 23 and len(train)+len(val) == len(rows)
    assert not {r['subject_id'] for r in train} & {r['subject_id'] for r in val}
    assert not {r['image_sha256'] for r in train} & {r['image_sha256'] for r in val}
    for row in rows:
        errors = check_record(row)
        if errors: parser.error(json.dumps({'image':row['relative_path'],'errors':errors}))
    protected = json.loads((control/'protected_before.json').read_text(encoding='utf-8'))
    for path in control.rglob('*'):
        if path.is_file(): protected[path.relative_to(ROOT).as_posix()] = sha(path)
    for relative, digest in e0['source_code_sha256'].items():
        assert sha(resolve_workspace_path(ROOT/relative)) == digest
        protected[relative] = digest
    changed = [p for p,d in protected.items() if sha(resolve_workspace_path(ROOT/p)) != d]
    if changed: parser.error('Protected inputs changed: '+json.dumps(changed))
    torch.set_num_threads(e0['threads']); torch.use_deterministic_algorithms(True)
    random.seed(e0['seed']); np.random.seed(e0['seed']); torch.manual_seed(e0['seed'])
    initial = torch.load(baseline/'initial.pt', map_location='cpu', weights_only=True)
    assert weights_digest(initial['state_dict']) == e0['initial_weights_sha256']
    scales_path = resolve_workspace_path(ROOT/'data/processed/hirschberg_iris_scale_reviews.jsonl')
    assert sha(scales_path) == e0['scales_sha256']
    scales = latest(scales_path)
    bank, keys = {}, [(r['relative_path'],eye) for r in train for eye in ('od','os')]
    paired_count = zero_count = 0
    for row in train:
        with Image.open(image_path(row['relative_path'])) as source: image=source.convert('RGB')
        if crop_conflicts(row,image): raise ValueError('Unexpected crop conflict')
        for eye in ('od','os'):
            original = eye_tensors(row,eye,image,192,torch)
            target = vector_target(row,eye,image,192,torch)
            bank[(row['relative_path'],eye)] = (*original, target)
            paired = bool((original[2] == 1).all())
            paired_count += paired
            zero_count += paired and bool((target == 0).all())
    model = network(torch,spatial_logits=True,targets=2); model.load_state_dict(initial['state_dict'])
    assert weights_digest(model.state_dict()) == e0['initial_weights_sha256']
    optimizer = torch.optim.Adam(model.parameters(),lr=1e-3)
    stream = BatchStream(len(keys),e0['seed'])
    output.mkdir(parents=True)
    protocol = {**e0, 'experiment':'E1 masked vector loss on Added-25', 'cases_interleaved':False,
        'control_relative_path':control.relative_to(ROOT).as_posix(), 'control_case':'added25',
        'control_protocol_sha256':sha(control/'protocol.json'),
        'control_snapshot_sha256':sha(baseline/'development_snapshot.json'),
        'control_exposures_sha256':sha(baseline/'exposures.json'),
        'loss':'spatial CE + 0.1 visibility CE + 0.25 masked vector Huber',
        'vector_weight':0.25, 'vector_scale_heat_px':2.5, 'vector_temperature':1.0,
        'vector_huber_beta':1.0, 'vector_definition':'reflex minus pupil in canonical letterboxed heatmap coordinates',
        'vector_target':'exact mapped human coordinates, not Gaussian centroid or model pseudo-label',
        'vector_mask':'both GT point visibilities visible; confirmed zero vectors included',
        'inference_decoder':'unchanged argmax; spatial expectation is training-only',
        'train_images':len(train), 'val_images':len(val), 'train_eye_crops':len(keys),
        'train_paired_eyes':paired_count, 'train_zero_gt_vectors':zero_count,
        'primary_comparison':'fixed final update versus E0 Added-25 on same raw and iris-normalized geometry metrics',
        'source_code_sha256':{p:sha(resolve_workspace_path(ROOT/p)) for p in (*e0['source_code_sha256'],
            'scripts/hirschberg_vector_loss.py','scripts/hirschberg_e1_vector_control.py')},
        'limitations':'One fixed seed/weight. Soft expectation supervision can disagree with argmax. E0 and E1 run sequentially on the same CPU backend; timing is not a performance benchmark.'}
    (output/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    (output/'protected_before.json').write_text(json.dumps(protected,indent=2),encoding='utf-8')
    (output/'development_snapshot.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
    torch.save(initial,output/'initial.pt')
    history, losses, exposure = [], [], [0]*len(keys)
    digest = hashlib.sha256(); best = float('inf'); started = time.monotonic()
    components = {'center':[], 'visibility':[], 'vector':[]}; paired_examples = 0
    for step in range(1,1121):
        indices=stream.take(8); digest.update(json.dumps(indices).encode())
        for index in indices: exposure[index]+=1
        batch=[bank[keys[index]] for index in indices]
        x,target,mask,flags,vectors=[torch.stack([b[i] for b in batch]) for i in range(5)]
        model.train(); heat,visibility=model(x)
        center=localization_loss(heat,target,mask,torch)
        visible=torch.nn.functional.cross_entropy(visibility.reshape(-1,3),flags.reshape(-1))
        geom=masked_vector_loss(heat,vectors,mask,torch,scale=2.5,temperature=1.0)
        loss=center+.1*visible+.25*geom
        if not bool(torch.isfinite(loss)): raise ValueError(f'Nonfinite loss at update {step}')
        optimizer.zero_grad(); loss.backward(); optimizer.step()
        losses.append(loss.item())
        for name,value in (('center',center),('visibility',visible),('vector',geom)): components[name].append(value.item())
        paired_examples+=int((mask==1).all(1).sum())
        if step%25==0 or step==1120:
            progress={'step':step,'budget':1120,'elapsed_seconds':round(time.monotonic()-started,2),
                'last_loss':loss.item(),'last_center_loss':center.item(),'last_visibility_loss':visible.item(),
                'last_vector_loss':geom.item(),'examples_seen':stream.seen}
            (output/'progress.json').write_text(json.dumps(progress,indent=2),encoding='utf-8')
            print(json.dumps(progress),flush=True)
        if step in e0['milestones']:
            reference=torch.load(baseline/f'step_{step:04d}.pt',map_location='cpu',weights_only=True)
            assert stream.state()==reference['sampler_state']
            del reference
            model.eval(); metrics=run(model,val,192,torch,'cpu',scales,predictor=predict_eyes)
            score=metrics['summary']['vector_error_px']['mean']
            point={'step':step,'loss':sum(losses)/len(losses),
                'loss_components':{k:sum(v)/len(v) for k,v in components.items()},
                'val_vector_error_px':score,'val_center_error_px':metrics['center_error_px']['mean'],
                'val_normalized_vector_error':metrics['summary']['vector_error_over_iris_radius']['mean'],
                'examples_seen':stream.seen}
            history.append(point); losses=[]; components={k:[] for k in components}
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
                best=score; torch.save(checkpoint,output/'best.pt')
                (output/'validation_geometry.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
            (output/'history.json').write_text(json.dumps(history,indent=2),encoding='utf-8')
            print(json.dumps(point),flush=True)
    exposures={'total':sum(exposure),'min':min(exposure),'max':max(exposure),
        'stream_sha256':digest.hexdigest(),'paired_examples_supervised':paired_examples,
        'rows':[{'image':k[0],'eye':k[1],'times_seen':v} for k,v in zip(keys,exposure)]}
    expected=json.loads((baseline/'exposures.json').read_text(encoding='utf-8'))
    assert all(exposures[k]==expected[k] for k in ('total','min','max','stream_sha256','rows'))
    (output/'exposures.json').write_text(json.dumps(exposures,indent=2),encoding='utf-8')
    changed=[p for p,d in protected.items() if sha(resolve_workspace_path(ROOT/p))!=d]
    assert not changed
    assert all(sha(resolve_workspace_path(ROOT/p))==d for p,d in protocol['source_code_sha256'].items())
    final={'completed_steps':1120,'matched_e0_batches':True,'protected_file_count':len(protected),
        'protected_changes':changed,'test_evaluated':False,'classifier_modified':False,
        'elapsed_seconds':time.monotonic()-started}
    (output/'completion.json').write_text(json.dumps(final,indent=2),encoding='utf-8')
    print(json.dumps(final),flush=True)


if __name__=='__main__':main()
