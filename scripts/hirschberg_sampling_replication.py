"""Prespecified paired E0/E2 replication, new outputs only; original CNN/loss."""
import argparse
import copy
import hashlib
import json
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
from scripts.hirschberg_source_sampler import CappedSourceStream
from scripts.benchmark_hirschberg_geometry import run

SEEDS = (7, 2026)
CASES = ('uniform', 'cap10')
STEPS = 1120
MILESTONES = (280, 560, 840, 1120)


def sampler(case, added, seed):
    if case == 'uniform':
        return BatchStream(268, seed)
    if case == 'cap10':
        return CappedSourceStream(268, added, seed)
    raise ValueError('Unknown case')


def source_plan(case, added, seed):
    stream = sampler(case, added, seed)
    counts = [0]*268
    digest = hashlib.sha256()
    states = {}
    added = set(added)
    for step in range(1, STEPS+1):
        batch = stream.take(8)
        digest.update(json.dumps(batch).encode())
        for index in batch:
            counts[index] += 1
        if step in MILESTONES:
            states[step] = stream.state()
    added_count = sum(counts[i] for i in added)
    assert sum(counts) == 8960 and min(counts) > 0
    if case == 'cap10':
        assert added_count == 896
    return {'counts': counts, 'stream_sha256': digest.hexdigest(),
            'source_counts': {'original': 8960-added_count, 'added': added_count}}, states


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--resume', action='store_true', help='Resume all paired cases at the last shared milestone')
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(ROOT):
        parser.error('Workspace output required')
    if output.exists() != args.resume:
        parser.error('Use a new output, or explicitly --resume an existing run')
    import numpy as np
    import torch
    from PIL import Image
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    base = resolve_workspace_path(ROOT/'research/hirschberg_localization/runs')
    e0 = base/'e0_matched_cpu_steps_seed42_v1'
    e2 = base/'e2_added25_cap10_seed42_v1'
    reference = json.loads((e2/'protocol.json').read_text(encoding='utf-8'))
    assert reference['torch_version'] == str(torch.__version__)
    assert json.loads((e2/'completion.json').read_text(encoding='utf-8'))['completed_steps'] == STEPS
    rows = json.loads((e2/'development_snapshot.json').read_text(encoding='utf-8'))
    assert rows == json.loads((e0/'added25/development_snapshot.json').read_text(encoding='utf-8'))
    train = [r for r in rows if r['split'] == 'train']
    val = [r for r in rows if r['split'] == 'val']
    assert len(train) == 134 and len(val) == 23 and len(rows) == 157
    assert not {r['subject_id'] for r in train} & {r['subject_id'] for r in val}
    assert not {r['image_sha256'] for r in train} & {r['image_sha256'] for r in val}
    assert not any(r.get('source_relative_path') for r in val)
    for row in rows:
        assert not check_record(row), row['relative_path']
    protected = json.loads((e2/'protected_before.json').read_text(encoding='utf-8'))
    assert not [p for p, digest in protected.items() if sha(resolve_workspace_path(ROOT/p)) != digest]
    for p, digest in reference['source_code_sha256'].items():
        assert sha(resolve_workspace_path(ROOT/p)) == digest
        protected[p] = digest
    for path in e2.rglob('*'):
        if path.is_file():
            protected[path.relative_to(ROOT).as_posix()] = sha(path)
    scales_path = resolve_workspace_path(ROOT/'data/processed/hirschberg_iris_scale_reviews.jsonl')
    assert sha(scales_path) == reference['scales_sha256']
    scales = latest(scales_path)
    keys = [(r['relative_path'], eye) for r in train for eye in ('od', 'os')]
    added_paths = {r['relative_path'] for r in train if r.get('source_relative_path')}
    added = [i for i, key in enumerate(keys) if key[0] in added_paths]
    assert len(added_paths) == 25 and len(added) == 50
    bank = {}
    for row in train:
        with Image.open(image_path(row['relative_path'])) as source:
            image = source.convert('RGB')
        assert not crop_conflicts(row, image)
        for eye in ('od', 'os'):
            bank[(row['relative_path'], eye)] = eye_tensors(row, eye, image, 192, torch)
    codes = {**reference['source_code_sha256'],
             'scripts/hirschberg_sampling_replication.py': sha(Path(__file__)),
             'research/hirschberg_localization/SAMPLING_REPLICATION_PROTOCOL.md':
             sha(resolve_workspace_path(ROOT/'research/hirschberg_localization/SAMPLING_REPLICATION_PROTOCOL.md'))}
    plans = {f'seed_{seed}/{case}': source_plan(case, added, seed)[0] for seed in SEEDS for case in CASES}
    protocol = {'experiment': 'Paired E0/E2 sampling replication', 'seeds': list(SEEDS),
                'historical_seed': 42, 'historical_seed_role': 'Exploratory; separate from two prespecified replications',
                'cases': list(CASES), 'steps': STEPS, 'milestones': list(MILESTONES),
                'batch_size': 8, 'threads': 4, 'backend': 'cpu', 'deterministic_algorithms': True,
                'torch_version': str(torch.__version__), 'architecture': 'tiny_unet_eye_v3', 'size': 192,
                'optimizer': 'Adam', 'learning_rate': 1e-3, 'loss': 'spatial CE + 0.1 visibility CE',
                'snapshot_sha256': sha(e2/'development_snapshot.json'), 'scales_sha256': sha(scales_path),
                'source_code_sha256': codes, 'added_indices': added, 'plans': plans,
                'train_images': 134, 'val_images': 23, 'cases_interleaved': True,
                'primary_step': 1120, 'primary_metrics': ['vector_error_px', 'vector_error_over_iris_radius'],
                'promotion': 'None; retain eye_crop_192_v1 and frozen classifier',
                'limitations': 'Two prespecified seeds, reused development validation, no new-source holdout. Changes in exposure and interleaving coexist. No clinical accuracy.'}
    if args.resume:
        assert not (output/'completion.json').exists(), 'Run already complete'
        assert protocol == json.loads((output/'protocol.json').read_text(encoding='utf-8'))
        assert protected == json.loads((output/'protected_before.json').read_text(encoding='utf-8'))
    else:
        output.mkdir(parents=True)
        for name, value in (('protocol', protocol), ('protected_before', protected), ('development_snapshot', rows)):
            (output/f'{name}.json').write_text(json.dumps(value, indent=2), encoding='utf-8')
    shared = [step for step in MILESTONES if all((output/f'seed_{seed}/{case}/step_{step:04d}.pt').exists() for seed in SEEDS for case in CASES)]
    resumed_step = max(shared, default=0) if args.resume else 0
    cases = {}
    for seed in SEEDS:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        initial = copy.deepcopy(network(torch, spatial_logits=True, targets=2).state_dict())
        initial_hash = weights_digest(initial)
        for case in CASES:
            name = f'seed_{seed}/{case}'
            folder = output/name
            folder.mkdir(parents=True, exist_ok=args.resume)
            if args.resume:
                assert weights_digest(torch.load(folder/'initial.pt', map_location='cpu', weights_only=True)['state_dict']) == initial_hash
            else:
                torch.save({'state_dict': initial, 'weights_sha256': initial_hash, 'seed': seed}, folder/'initial.pt')
            model = network(torch, spatial_logits=True, targets=2)
            model.load_state_dict(initial)
            optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
            stream = sampler(case, added, seed)
            history = []
            counts = [0]*268
            digest = hashlib.sha256()
            if resumed_step:
                checkpoint = torch.load(folder/f'step_{resumed_step:04d}.pt', map_location='cpu', weights_only=True)
                assert checkpoint['protocol_sha256'] == sha(output/'protocol.json')
                assert checkpoint['initial_weights_sha256'] == initial_hash
                model.load_state_dict(checkpoint['state_dict'])
                optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                history = json.loads((folder/'history.json').read_text(encoding='utf-8'))
                history = [h for h in history if h['step'] <= resumed_step]
                for _ in range(resumed_step):
                    batch = stream.take(8)
                    digest.update(json.dumps(batch).encode())
                    for index in batch:
                        counts[index] += 1
                assert stream.state() == checkpoint['sampler_state']
                assert counts == checkpoint['exposure_counts']
            cases[name] = dict(model=model, optimizer=optimizer, stream=stream, folder=folder, seed=seed,
                               initial_hash=initial_hash, history=history, counts=counts, digest=digest, losses=[])
    start = time.monotonic()
    for step in range(resumed_step+1, STEPS+1):
        for name, case in cases.items():
            indices = case['stream'].take(8)
            case['digest'].update(json.dumps(indices).encode())
            for index in indices:
                case['counts'][index] += 1
            batch = [bank[keys[i]] for i in indices]
            x, target, mask, flags = [torch.stack([b[i] for b in batch]) for i in range(4)]
            model = case['model']
            model.train()
            heat, visibility = model(x)
            loss = localization_loss(heat, target, mask, torch)+.1*torch.nn.functional.cross_entropy(visibility.reshape(-1, 3), flags.reshape(-1))
            assert bool(torch.isfinite(loss)), (name, step)
            case['optimizer'].zero_grad()
            loss.backward()
            case['optimizer'].step()
            case['losses'].append(loss.item())
        if step % 10 == 0 or step == STEPS:
            progress = {'step_per_case': step, 'budget': STEPS, 'cases': 4, 'resumed_step': resumed_step,
                        'elapsed_seconds': round(time.monotonic()-start, 2),
                        'last_loss': {n: c['losses'][-1] for n, c in cases.items()}}
            (output/'progress.json').write_text(json.dumps(progress, indent=2), encoding='utf-8')
            print(json.dumps(progress), flush=True)
        if step in MILESTONES:
            for name, case in cases.items():
                model = case['model']
                model.eval()
                metrics = run(model, val, 192, torch, 'cpu', scales, predictor=predict_eyes)
                point = {'step': step, 'mean_loss': sum(case['losses'])/len(case['losses']),
                         'vector_error_px': metrics['summary']['vector_error_px']['mean'],
                         'normalized_vector_error': metrics['summary']['vector_error_over_iris_radius']['mean'],
                         'center_error_px': metrics['center_error_px']['mean']}
                case['history'].append(point)
                case['losses'] = []
                checkpoint = {'architecture': 'tiny_unet_eye_v3', 'size': 192, 'step': step,
                              'epoch': step*8//268, 'seed': case['seed'],
                              'state_dict': model.state_dict(), 'optimizer_state_dict': case['optimizer'].state_dict(),
                              'sampler_state': case['stream'].state(), 'exposure_counts': case['counts'],
                              'initial_weights_sha256': case['initial_hash'], 'protocol_sha256': sha(output/'protocol.json'),
                              'selection_subjects': sorted({r['subject_id'] for r in rows}),
                              'selection_hashes': sorted({r['image_sha256'] for r in rows})}
                torch.save(checkpoint, case['folder']/f'step_{step:04d}.pt')
                for filename, value in ((f'validation_step_{step:04d}.json', metrics), ('history.json', case['history'])):
                    (case['folder']/filename).write_text(json.dumps(value, indent=2), encoding='utf-8')
                print(json.dumps({'case': name, **point}), flush=True)
    for name, case in cases.items():
        plan = plans[name]
        assert case['counts'] == plan['counts'] and case['digest'].hexdigest() == plan['stream_sha256']
        (case['folder']/'exposures.json').write_text(json.dumps(plan, indent=2), encoding='utf-8')
    assert all(sha(resolve_workspace_path(ROOT/p)) == digest for p, digest in codes.items())
    assert not [p for p, digest in protected.items() if sha(resolve_workspace_path(ROOT/p)) != digest]
    completion = {'completed_steps_per_case': STEPS, 'cases': list(cases), 'seeds': list(SEEDS),
                  'protected_count': len(protected), 'protected_changes': [], 'test_evaluated': False,
                  'classifier_modified': False, 'resumed_step': resumed_step, 'elapsed_seconds': time.monotonic()-start}
    (output/'completion.json').write_text(json.dumps(completion, indent=2), encoding='utf-8')
    print(json.dumps(completion), flush=True)


if __name__ == '__main__':
    main()
