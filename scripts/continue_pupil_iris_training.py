"""Continue the frozen reviewed iris and pupil training into a new, non-promoted run.

This is a development/train-fit run. It never overwrites or promotes runtime weights.
"""
import argparse
import hashlib
import json
import math
import os
import random
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.workspace_paths import resolve_workspace_path

from scripts.hirschberg_review100_finetune import INITIAL
from scripts.hirschberg_iris_geometry_stable_pilot import stable_model
from scripts.hirschberg_reviewed_incremental_train import crop_input, prepare, to_crop
from scripts.hirschberg_localizer import inverse, localization_loss
from scripts.train_pupil_color_features import BASE as PUPIL_BASE
from research.hirschberg_localization.eye_crops import to_source
from research.hirschberg_localization.iris_four_points import four_point_model, predict_four
from research.hirschberg_localization.pupil_center_decoder import expected_center
from research.hirschberg_localization.pupil_iris_prior import make_model, soft_prior

RUNS = resolve_workspace_path(ROOT / 'research/hirschberg_localization/runs')
IRIS_START = RUNS / 'iris_four_reviewed_20261011_v1'
PUPIL_START = RUNS / 'pupil_color_features_20261012_v1'
FLAGS = ('visible', 'occluded', 'not_visible')
IRIS_KEYS = ('iris_left', 'iris_right', 'iris_top', 'iris_bottom')


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def summary(values):
    a = np.asarray(values, dtype=float)
    return {'n': len(a), 'mean_px': float(a.mean()) if len(a) else None,
            'median_px': float(np.median(a)) if len(a) else None,
            'p95_px': float(np.percentile(a, 95)) if len(a) else None}


def iris_center(points):
    return [(points['iris_left'][0] + points['iris_right'][0]) / 2,
            (points['iris_top'][1] + points['iris_bottom'][1]) / 2]


def ordered_iris_targets(points, transform):
    """Map source extrema to crop coordinates and restore crop-space semantics."""
    local = [to_crop(points[key], transform) for key in IRIS_KEYS]
    return sorted(local[:2], key=lambda p: p[0]) + sorted(local[2:], key=lambda p: p[1])


def preflight_mirror_semantics():
    points = {'iris_left':[10,20], 'iris_right':[30,20], 'iris_top':[20,10], 'iris_bottom':[20,30]}
    plain = ordered_iris_targets(points, {'bbox':[0,0,40,40], 'horizontal_flip':False, 'crop_width':40})
    mirrored = ordered_iris_targets(points, {'bbox':[0,0,40,40], 'horizontal_flip':True, 'crop_width':40})
    assert plain[0][0] < plain[1][0] and mirrored[0][0] < mirrored[1][0]
    assert plain[2][1] < plain[3][1] and mirrored[2][1] < mirrored[3][1]
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--iris-steps', type=int, default=300)
    parser.add_argument('--pupil-steps', type=int, default=300)
    parser.add_argument('--seed', type=int, default=20261015)
    args = parser.parse_args()
    if args.iris_steps <= 0 or args.pupil_steps <= 0:
        parser.error('Training steps must be positive')
    preflight_mirror_semantics()
    out = args.output.resolve()
    if not out.is_relative_to(ROOT) or out.exists():
        parser.error('Output must be a new directory inside the workspace')

    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    import torch
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    out.mkdir(parents=True)
    shutil.copyfile(__file__, out/'training_source.py')

    iris_checkpoint = IRIS_START/'iris_four_final.pt'
    pupil_checkpoint = PUPIL_START/'control_final.pt'
    iris_completion = json.loads((IRIS_START/'completion.json').read_text(encoding='utf-8'))
    pupil_completion = json.loads((PUPIL_START/'completion.json').read_text(encoding='utf-8'))
    assert iris_completion['complete'] and digest(iris_checkpoint) == iris_completion['checkpoint_sha256']
    assert pupil_completion['complete'] and digest(pupil_checkpoint) == pupil_completion['checkpoint_sha256']['control']
    iris_records = json.loads((IRIS_START/'snapshot.json').read_text(encoding='utf-8'))
    pupil_records = json.loads((PUPIL_START/'snapshot.json').read_text(encoding='utf-8'))
    assert iris_records and pupil_records

    source_paths = {resolve_workspace_path(ROOT/r['source_path']) for r in iris_records}
    source_paths.update(resolve_workspace_path(ROOT/r['source_path']) for r in pupil_records)
    protected_paths = [iris_checkpoint, pupil_checkpoint, IRIS_START/'snapshot.json',
                       PUPIL_START/'snapshot.json', PUPIL_BASE, Path(__file__)] + sorted(source_paths)
    protected = {str(p.relative_to(ROOT)): digest(p) for p in protected_paths}
    write(out/'protected_before.json', protected)
    write(out/'iris_snapshot.json', iris_records)
    write(out/'pupil_snapshot.json', pupil_records)
    config = {
        'seed': args.seed, 'device': device, 'torch': str(torch.__version__),
        'iris': {'steps': args.iris_steps, 'batch': 16, 'lr': 3e-5, 'size': 192,
                 'initial_checkpoint': str(iris_checkpoint.relative_to(ROOT)),
                 'initial_sha256': digest(iris_checkpoint), 'training_eyes': len(iris_records),
                 'loss': 'SmoothL1 beta0.05 on four reviewed extrema'},
        'pupil': {'steps': args.pupil_steps, 'batch': 8, 'lr': 1e-5, 'size': 256,
                  'initial_checkpoint': str(pupil_checkpoint.relative_to(ROOT)),
                  'initial_sha256': digest(pupil_checkpoint), 'training_eyes': len(pupil_records),
                  'loss': 'spatial CE + 0.1 visibility CE + 0.1 expected-center SmoothL1'},
        'sequence': 'continue iris first; recompute frozen pupil soft-prior with new iris; continue pupil second',
        'augmentation': 'brightness 0.9..1.1 only; fixed seeded index plans',
        'selection': 'final checkpoint only; no milestone or test-based selection',
        'scope': 'reviewed development/train pool; no independent validation; no runtime promotion',
        'clinical_output': 'none; localization proposals require human review'}
    write(out/'config.json', config)
    (out/'PROTOCOL.md').write_text(
        '# Pupil and iris continuation protocol\n\n'
        'Continue the current frozen iris checkpoint, then recompute the soft iris prior and continue the current pupil '
        'checkpoint. Use only the snapshots already frozen by the prior runs. Fixed steps, seed, learning rates and final '
        'checkpoint selection. Brightness augmentation only. Iris targets are four reviewed extrema; iris center is derived '
        'only for reporting. Pupil targets are reviewed visible centers, while hidden/occluded rows contribute visibility '
        'loss without a coordinate target. Metrics are train fit and cannot establish generalization. No runtime activation, '
        'diagnosis, classifier update, pseudo-label, source edit or old-checkpoint overwrite.\n', encoding='utf-8')

    # Iris continuation.
    horizontal = stable_model(torch, torch.load(INITIAL, map_location='cpu', weights_only=True))
    iris_model = four_point_model(torch, horizontal).to(device)
    iris_model.load_state_dict(torch.load(iris_checkpoint, map_location='cpu', weights_only=True)['state_dict'])
    iris_tensors = []
    for row in iris_records:
        with Image.open(resolve_workspace_path(ROOT/row['source_path'])) as im:
            crop, transform = crop_input(im.convert('RGB'), row['bbox'], row['side'])
        array, (sx, sy, left, top) = prepare(crop, 192)
        points = ordered_iris_targets(row['points'], transform)
        target = torch.tensor([v for x, y in points for v in ((x*sx+left)/192, (y*sy+top)/192)], dtype=torch.float32)
        iris_tensors.append((torch.tensor(array), target))

    def assess_iris(model):
        model.eval(); details = []
        for row in iris_records:
            with Image.open(resolve_workspace_path(ROOT/row['source_path'])) as im:
                pred = predict_four(model, im.convert('RGB'), row['bbox'], row['side'], torch, device)
            errors = {key: math.dist(pred[key], row['points'][key]) for key in IRIS_KEYS} if pred else None
            center_error = math.dist(iris_center(pred), iris_center(row['points'])) if pred else None
            details.append({'image_id': row['image_id'], 'side': row['side'], 'prediction': pred,
                            'errors_px': errors, 'center_error_px': center_error})
        return details

    iris_initial = assess_iris(iris_model)
    write(out/'iris_initial_fit.json', iris_initial)
    rng = random.Random(args.seed)
    iris_plan = [{'indices': [rng.randrange(len(iris_tensors)) for _ in range(16)],
                  'brightness': [rng.uniform(.9, 1.1) for _ in range(16)]} for _ in range(args.iris_steps)]
    write(out/'iris_index_plan.json', iris_plan)
    optimizer = torch.optim.Adam(iris_model.parameters(), lr=3e-5)
    iris_losses = []
    for step, row in enumerate(iris_plan, 1):
        iris_model.train()
        x = torch.stack([iris_tensors[i][0] for i in row['indices']]).to(device)
        target = torch.stack([iris_tensors[i][1] for i in row['indices']]).to(device)
        x = (x * torch.tensor(row['brightness'], device=device)[:, None, None, None]).clamp(0, 1)
        loss = torch.nn.functional.smooth_l1_loss(iris_model(x), target, beta=.05)
        if not torch.isfinite(loss): raise RuntimeError('Non-finite iris loss')
        optimizer.zero_grad(); loss.backward(); optimizer.step(); iris_losses.append(float(loss.item()))
        if step % 50 == 0: print(json.dumps({'phase':'iris','step':step,'loss':loss.item()}), flush=True)
    iris_out = out/'iris_four_final.pt'
    torch.save({'state_dict': iris_model.state_dict(), 'optimizer_state_dict': optimizer.state_dict(),
                'architecture': 'iris_four_extrema_groupnorm_v1', 'target_order': list(IRIS_KEYS),
                'size': 192, 'continued_steps': args.iris_steps, 'proposal_only': True,
                'config': config['iris'], 'snapshot_sha256': digest(out/'iris_snapshot.json')}, iris_out)
    iris_model.load_state_dict(torch.load(iris_out, map_location=device, weights_only=True)['state_dict'])
    iris_final = assess_iris(iris_model)
    write(out/'iris_final_fit.json', iris_final)
    iris_metrics = {'initial_center': summary([r['center_error_px'] for r in iris_initial if r['center_error_px'] is not None]),
                    'final_center': summary([r['center_error_px'] for r in iris_final if r['center_error_px'] is not None])}
    for key in IRIS_KEYS:
        iris_metrics[key] = {'initial': summary([r['errors_px'][key] for r in iris_initial if r['errors_px']]),
                             'final': summary([r['errors_px'][key] for r in iris_final if r['errors_px']])}
    print(json.dumps({'phase_complete':'iris','metrics':iris_metrics}), flush=True)

    # Recompute iris priors with the new frozen iris checkpoint, then continue pupil.
    base_state = torch.load(PUPIL_BASE, map_location='cpu', weights_only=True)['state_dict']
    pupil_model = make_model(torch, base_state).to(device)
    pupil_model.load_state_dict(torch.load(pupil_checkpoint, map_location='cpu', weights_only=True)['state_dict'])
    yy, xx = np.mgrid[:256, :256]
    pupil_tensors = []
    prior_missing = 0
    for row in pupil_records:
        with Image.open(resolve_workspace_path(ROOT/row['source_path'])) as im:
            image = im.convert('RGB')
            crop, transform = crop_input(image, row['bbox'], row['side'])
            predicted_iris = predict_four(iris_model, image, row['bbox'], row['side'], torch, device)
        array, lb = prepare(crop, 256)
        if predicted_iris is None: prior_missing += 1
        prior = soft_prior(predicted_iris, transform, lb, 256)
        sx, sy, left, top = lb
        valid = (xx >= left) & (xx < left+round(crop.width*sx)) & (yy >= top) & (yy < top+round(crop.height*sy))
        annotation = row['annotation']; visibility = annotation['visibility']['pupil']; xy = [0., 0.]
        target = np.zeros((1, 256, 256), np.float32)
        if visibility == 'visible':
            x, y = to_crop(annotation['pupil'], transform); xy = [x*sx+left, y*sy+top]
            target[0] = np.exp(-((xx-xy[0])**2+(yy-xy[1])**2)/(2*2.5**2))
        pupil_tensors.append((torch.from_numpy(np.concatenate((array, prior))), torch.from_numpy(target),
                              torch.tensor([float(visibility == 'visible')]), torch.tensor(FLAGS.index(visibility)),
                              torch.tensor(xy, dtype=torch.float32), torch.from_numpy(valid), lb, transform))

    def assess_pupil(model):
        model.eval(); details = []
        for row, parts in zip(pupil_records, pupil_tensors):
            with torch.no_grad():
                heat, flags = model(parts[0][None].to(device))
                center = expected_center(heat[:, 0], parts[5][None].to(device), torch)[0].cpu().tolist()
            point = to_source(inverse(center, parts[6]), parts[7])
            visibility = row['annotation']['visibility']['pupil']
            error = math.dist(point, row['annotation']['pupil']) if visibility == 'visible' else None
            details.append({'image_id': row['image_id'], 'side': row['side'], 'point': point, 'error_px': error,
                            'gt_visibility': visibility, 'predicted_visibility': FLAGS[int(flags[0,0].argmax())]})
        return details

    pupil_initial = assess_pupil(pupil_model)
    write(out/'pupil_initial_fit.json', pupil_initial)
    rng = random.Random(args.seed + 1)
    pupil_plan = [{'indices': [rng.randrange(len(pupil_tensors)) for _ in range(8)],
                   'brightness': [rng.uniform(.9, 1.1) for _ in range(8)]} for _ in range(args.pupil_steps)]
    write(out/'pupil_index_plan.json', pupil_plan)
    optimizer = torch.optim.Adam(pupil_model.parameters(), lr=1e-5)
    pupil_losses = []
    for step, row in enumerate(pupil_plan, 1):
        parts = [torch.stack([pupil_tensors[i][j] for i in row['indices']]) for j in range(6)]
        x = parts[0].clone(); x[:, :3] = (x[:, :3] * torch.tensor(row['brightness'])[:, None, None, None]).clamp(0, 1)
        pupil_model.train(); heat, flags = pupil_model(x.to(device))
        target, mask, visibility, xy_target, valid = [p.to(device) for p in parts[1:]]
        loss = localization_loss(heat[:, :1], target, mask, torch) + .1*torch.nn.functional.cross_entropy(flags[:,0], visibility)
        center = expected_center(heat[:,0], valid, torch)
        raw = torch.nn.functional.smooth_l1_loss(center, xy_target, beta=2, reduction='none').mean(1)
        loss += .1*(raw*mask[:,0]).sum()/mask.sum().clamp(min=1)
        if not torch.isfinite(loss): raise RuntimeError('Non-finite pupil loss')
        optimizer.zero_grad(); loss.backward(); optimizer.step(); pupil_losses.append(float(loss.item()))
        if step % 50 == 0: print(json.dumps({'phase':'pupil','step':step,'loss':loss.item()}), flush=True)
    pupil_out = out/'pupil_final.pt'
    torch.save({'state_dict': pupil_model.state_dict(), 'optimizer_state_dict': optimizer.state_dict(),
                'architecture': 'pupil_soft_iris_prior_v1', 'decoder':'expected_center', 'size':256,
                'continued_steps': args.pupil_steps, 'trained_targets':['pupil'], 'reflex_channel_not_for_use':True,
                'proposal_only':True, 'config':config['pupil'], 'snapshot_sha256':digest(out/'pupil_snapshot.json'),
                'iris_checkpoint_sha256':digest(iris_out)}, pupil_out)
    pupil_model.load_state_dict(torch.load(pupil_out, map_location=device, weights_only=True)['state_dict'])
    pupil_final = assess_pupil(pupil_model)
    write(out/'pupil_final_fit.json', pupil_final)
    pupil_metrics = {
        'initial': summary([r['error_px'] for r in pupil_initial if r['error_px'] is not None]),
        'final': summary([r['error_px'] for r in pupil_final if r['error_px'] is not None]),
        'initial_false_visible_on_hidden': sum(r['gt_visibility'] != 'visible' and r['predicted_visibility'] == 'visible' for r in pupil_initial),
        'final_false_visible_on_hidden': sum(r['gt_visibility'] != 'visible' and r['predicted_visibility'] == 'visible' for r in pupil_final),
        'new_iris_prior_missing': prior_missing}
    print(json.dumps({'phase_complete':'pupil','metrics':pupil_metrics}), flush=True)

    write(out/'training.json', {'iris_losses': iris_losses, 'pupil_losses': pupil_losses})
    write(out/'metrics.json', {'iris': iris_metrics, 'pupil': pupil_metrics})
    after = {path: digest(resolve_workspace_path(ROOT/path)) for path in protected}
    write(out/'protected_after.json', after)
    changed = [path for path in protected if protected[path] != after[path]]
    if changed: raise RuntimeError('Protected inputs changed: '+repr(changed))
    completion = {'complete': True, 'device': device, 'iris_checkpoint_sha256': digest(iris_out),
                  'pupil_checkpoint_sha256': digest(pupil_out), 'metrics': {'iris': iris_metrics, 'pupil': pupil_metrics},
                  'protected_changed': changed, 'checkpoint_reload': 'PASS', 'runtime_changed': False,
                  'runtime_promoted': False, 'independent_evaluation': False}
    write(out/'completion.json', completion)
    (out/'REPORT.md').write_text(
        '# Continued pupil and iris training — TRAIN FIT ONLY\n\n'
        f'Iris: {len(iris_records)} reviewed eyes, {args.iris_steps} continuation steps. '
        f'Pupil: {len(pupil_records)} reviewed eyes, {args.pupil_steps} continuation steps. '
        'The new iris checkpoint supplies the soft prior used for pupil continuation.\n\n'
        '```json\n'+json.dumps(completion['metrics'], ensure_ascii=False, indent=2)+'\n```\n\n'
        'All metrics are measured on the development/training snapshots. They describe fit only and do not estimate '
        'independent accuracy. Visibility failures remain reported. New checkpoints are not activated in runtime; human '
        'review remains required. Source images, annotations and previous checkpoints were hash-checked unchanged.\n', encoding='utf-8')
    print(json.dumps({'complete': True, 'output': str(out), 'metrics': completion['metrics']}), flush=True)


if __name__ == '__main__':
    main()
