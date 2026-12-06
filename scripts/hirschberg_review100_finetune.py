"""Frozen human-review localization fine-tune; no disease classifier promotion."""
import argparse
import copy
import json
import math
import os
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.workspace_paths import resolve_workspace_path
from scripts.hirschberg_all_image_review import digest, write_json, read_jsonl, review_errors
from scripts.hirschberg_localizer import network, localization_loss, prepare, inverse
from scripts.hirschberg_eye_localizer import eye_tensors, predict_eyes
from research.hirschberg_localization.eye_crops import crop_conflicts
from scripts.benchmark_hirschberg_geometry import run as benchmark

WORK = resolve_workspace_path(ROOT / 'data/reviews/hirschberg_review_all_v1')
OUT = resolve_workspace_path(ROOT / 'research/hirschberg_localization/runs/review100_localizer_v1')
INITIAL = resolve_workspace_path(ROOT / 'research/hirschberg_localization/runs/eye_crop_192_v1/best.pt')


def converted(item, review):
    row = {'relative_path': item['source_paths'][0], 'subject_id': review['subject_id'],
           'orientation': review['orientation'], 'class_label': review['group'],
           'points': copy.deepcopy(review['canonical_points']), 'image_sha256': item['sha256'],
           'image_id': item['image_id'], 'iris_radius_px': {}}
    for side in ('image_left', 'image_right'):
        anatomical = ('od' if side == 'image_left' else 'os') if row['orientation'] == 'unmirrored' else ('os' if side == 'image_left' else 'od')
        eye = review['eyes'][side]
        if eye.get('iris_scale_valid'):
            row['iris_radius_px'][anatomical] = math.dist(eye['iris_left'], eye['iris_right']) / 2
    return row


def protected_snapshot(out, after=False):
    before_path = out / 'protected_before.json'
    if not after:
        paths = json.loads((WORK / 'protected_before.json').read_text(encoding='utf-8'))
        write_json(before_path, {p: digest(resolve_workspace_path(ROOT / p)) for p in paths})
        return
    before = json.loads(before_path.read_text(encoding='utf-8'))
    current = {p: digest(resolve_workspace_path(ROOT / p)) for p in before}
    write_json(out / 'protected_after.json', current)
    changed = [p for p in before if before[p] != current[p]]
    write_json(out / 'integrity.json', {'protected_files': len(before), 'changed': changed})
    if changed:
        raise ValueError('Protected files changed: ' + str(changed))


def freeze(out, allow_new):
    from PIL import Image
    if out.exists():
        raise ValueError('Refusing to overwrite a previous experiment')
    manifest = json.loads((WORK / 'manifest.json').read_text(encoding='utf-8'))
    latest = {r['image_id']: r for r in read_jsonl(WORK / 'reviews.jsonl')}
    reviewed = [r for r in latest.values() if r['decision'] == 'reviewed']
    if len(reviewed) != 100:
        raise ValueError('Expected exactly 100 reviewed images; received ' + str(len(reviewed)))
    reserved_subjects = {s for i in manifest['items'] if i['split'] in ('val', 'test', 'conflict') or i.get('holdout_source')
                         for s in ([i.get('subject_id')] + i.get('subject_ids_from_sources', [])) if s}
    train, val, excluded = [], [], []
    items = {i['image_id']: i for i in manifest['items']}
    for review in reviewed:
        item = items[review['image_id']]
        errors = review_errors(item, review)
        if errors or digest(resolve_workspace_path(ROOT / item['source_paths'][0])) != item['sha256']:
            raise ValueError('Review/source QC failed: ' + str((item['image_id'], errors)))
        row = converted(item, review)
        with Image.open(resolve_workspace_path(ROOT / row['relative_path'])) as im:
            conflicts = crop_conflicts(row, im)
        if conflicts:
            raise ValueError('Crop conflicts must be reviewed: ' + str((item['image_id'], conflicts)))
        reason = None
        if item.get('holdout_source') or item['split'] in ('test', 'conflict'):
            reason = 'protected_test_or_reserved'
        elif item['split'] == 'val':
            val.append(row)
        elif row['subject_id'] in reserved_subjects:
            reason = 'reserved_subject_overlap'
        elif item['split'] == 'train':
            train.append(row)
        elif item['split'] == 'pending' and allow_new:
            train.append(row)
        else:
            reason = 'new_subject_identity_confirmation_pending'
        if reason:
            excluded.append({'image_id': item['image_id'], 'reason': reason})
    assert not {r['subject_id'] for r in train} & {r['subject_id'] for r in val}
    assert train
    out.mkdir(parents=True)
    protected_snapshot(out)
    snapshot = {'human_reviews': reviewed, 'train': train, 'validation': val, 'excluded': excluded,
                'inference_items': [i for i in manifest['items'] if i['image_id'] not in {r['image_id'] for r in reviewed}]}
    write_json(out / 'snapshot.json', snapshot)
    config = {'architecture': 'tiny_unet_eye_v3', 'size': 192, 'steps': 280, 'batch_size': 8,
              'seed': 31415, 'lr': 0.0001, 'loss': 'original spatial CE + 0.1 visibility CE',
              'initial_checkpoint': str(INITIAL.relative_to(ROOT)), 'initial_sha256': digest(INITIAL),
              'snapshot_sha256': digest(out / 'snapshot.json'), 'train_images': len(train),
              'validation_images': len(val), 'inference_images': len(snapshot['inference_items']),
              'new_subject_identity_owner_confirmed': allow_new, 'checkpoint_selection': 'final step only',
              'decoder': 'argmax', 'test_used_for_training_or_evaluation': False,
              'disease_classifier_updated': False, 'iris_or_eyelid_model_trained': False}
    write_json(out / 'config.json', config)
    (out / 'PROTOCOL.md').write_text(
        '# Frozen review-100 localization pilot\n\n'
        f'Freeze 100 human reviews. Train {len(train)} images, final evaluation on {len(val)} previously reviewed development validation images. '
        'All test/reserved sources are excluded from training and evaluation. New pending sources enter training only after owner identity confirmation. '
        'No class inference: all 100 reviewed images are source-labelled eso; this does not support retraining a disease classifier.\n\n'
        'Retained tiny_unet_eye_v3 initial weights, input192, aspect-preserving bilateral half crops, existing horizontal flip/inverse mapping. '
        'Original spatial CE plus0.1 visibility CE, Gaussian sigma2.5, fresh Adam lr0.0001, batch8, seed31415, uniform sampling, 280 fixed updates. '
        'No hyperparameter/seed/best-checkpoint selection. Compare initial and final only on the same development validation labels. '
        'Report pupil/reflex pixel errors, vector/iris when valid, visibility and paired coverage separately. '
        'One seed and small eso-only development validation; no independent or clinical accuracy claim.\n\n'
        'Generate proposals for all518 unreviewed images with final checkpoint regardless of validation gain. '
        'Bilateral images use deterministic halves. Full-face inputs use existing detector FaceMesh eye ROIs (distribution shift); if none, mark unavailable. '
        'Keep iris/eyelid proposals from existing detector, never substitute iris center for pupil. '
        'No automatic acceptance; low-visibility/out-of-crop points stay null, raw peaks retained as diagnostics. '
        'Human reviews always take precedence; sources, historical checkpoints/reports remain unchanged. '
        'No runtime classifier promotion. Proposals including historical test/reserved images are review exposure only, not evaluation.\n', encoding='utf-8')
    write_json(out / 'frozen_hashes.json', {n: digest(out / n) for n in ('snapshot.json', 'config.json', 'PROTOCOL.md')})
    print(json.dumps(config), flush=True)


def proposal_prediction(model, image, item, baseline, torch, device):
    if baseline.get('method') != 'FaceMesh_eye_ROI' and (min(image.size) <= 400 or image.width / image.height > 1.35):
        prediction = predict_eyes(model, image, 'unmirrored', 192, torch, device)
        return {s: {k: prediction[eye + '_' + k] for k in ('pupil', 'reflex')}
                for s, eye in (('image_left', 'od'), ('image_right', 'os'))}, 'CNN_bilateral_half_ROI'
    result = {}
    for side in ('image_left', 'image_right'):
        box = baseline.get(side, {}).get('bbox')
        if not box or baseline.get('method') != 'FaceMesh_eye_ROI':
            result[side] = {}
            continue
        from PIL import Image
        x0, y0, x1, y1 = map(int, box)
        crop = image.crop((x0, y0, x1, y1))
        flip = side == 'image_right'
        if flip:
            crop = crop.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        array, transform = prepare(crop, 192)
        with torch.no_grad():
            heat, flags = model(torch.tensor(array[None]).to(device))
            heat = heat.flatten(2).softmax(-1).reshape_as(heat)
        result[side] = {}
        for j, kind in enumerate(('pupil', 'reflex')):
            flat = heat[0, j].argmax().item()
            local = inverse([flat % 192, flat // 192], transform)
            valid = 0 <= local[0] < crop.width and 0 <= local[1] < crop.height
            source = [x0 + (crop.width - 1 - local[0] if flip else local[0]), y0 + local[1]]
            probs = flags[0, j].softmax(0).cpu().tolist()
            result[side][kind] = {'peak_xy': source, 'in_image': valid,
                'visibility': ('visible', 'occluded', 'not_visible')[max(range(3), key=lambda n: probs[n])],
                'visibility_probabilities': probs, 'heatmap_peak': heat[0, j].max().item(),
                'eye_bbox': box, 'letterbox_transform': transform, 'horizontal_flip': flip}
    return result, 'CNN_FaceMesh_ROI_domain_shift' if any(result.values()) else 'CNN_NO_TRUSTWORTHY_ROI'


def train(out):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    import torch
    from PIL import Image
    frozen = json.loads((out / 'frozen_hashes.json').read_text(encoding='utf-8'))
    for name, value in frozen.items():
        assert digest(out / name) == value
    config = json.loads((out / 'config.json').read_text(encoding='utf-8'))
    assert digest(INITIAL) == config['initial_sha256']
    if (out / 'final.pt').exists():
        raise ValueError('Refusing to overwrite checkpoint')
    snapshot = json.loads((out / 'snapshot.json').read_text(encoding='utf-8'))
    torch.set_num_threads(4)
    torch.manual_seed(31415)
    torch.use_deterministic_algorithms(True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    # CUDA interpolation/backward may require the documented deterministic workspace.
    model = network(torch, spatial_logits=True, targets=2).to(device)
    old = torch.load(INITIAL, map_location=device, weights_only=True)
    assert old['architecture'] == config['architecture'] and old['size'] == 192
    model.load_state_dict(old['state_dict'])
    model.eval()
    baseline = benchmark(model, snapshot['validation'], 192, torch, device, predictor=predict_eyes)
    write_json(out / 'initial_validation.json', baseline)
    tensors = []
    for row in snapshot['train']:
        with Image.open(resolve_workspace_path(ROOT / row['relative_path'])) as im:
            for eye in ('od', 'os'):
                tensors.append(eye_tensors(row, eye, im.convert('RGB'), 192, torch))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)
    rng = random.Random(31415)
    plan = [[rng.randrange(len(tensors)) for _ in range(8)] for _ in range(280)]
    write_json(out / 'index_plan.json', plan)
    losses = []
    start = time.monotonic()
    for step, indices in enumerate(plan, 1):
        model.train()
        x, target, mask, flags = [torch.stack([tensors[i][j] for i in indices]).to(device) for j in range(4)]
        heat, vis = model(x)
        loss = localization_loss(heat, target, mask, torch) + .1 * torch.nn.functional.cross_entropy(vis.reshape(-1, 3), flags.reshape(-1))
        assert torch.isfinite(loss)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        if step % 20 == 0:
            print(json.dumps({'step': step, 'total': 280, 'loss': losses[-1], 'seconds': time.monotonic() - start}), flush=True)
    torch.save({'architecture': config['architecture'], 'size': 192, 'state_dict': model.state_dict(),
                'steps': 280, 'review_snapshot_sha256': config['snapshot_sha256'], 'proposal_only': True}, out / 'final.pt')
    write_json(out / 'training.json', {'losses': losses, 'elapsed_seconds': time.monotonic() - start,
               'torch': str(torch.__version__), 'device': device})
    model.eval()
    final = benchmark(model, snapshot['validation'], 192, torch, device, predictor=predict_eyes)
    write_json(out / 'final_validation.json', final)
    base = {r['image_id']: r for r in read_jsonl(WORK / 'proposals.jsonl')}
    proposals = []
    for i, item in enumerate(snapshot['inference_items'], 1):
        row = copy.deepcopy(base[item['image_id']])
        try:
            with Image.open(resolve_workspace_path(ROOT / item['source_paths'][0])) as im:
                result, method = proposal_prediction(model, im.convert('RGB'), item, row, torch, device)
            for side in ('image_left', 'image_right'):
                eye = row.setdefault(side, {})
                eye['cnn_predictions'] = result[side]
                for kind in ('pupil', 'reflex'):
                    pred = result[side].get(kind, {})
                    xy = pred.get('peak_xy')
                    accepted = pred.get('visibility') == 'visible' and pred.get('in_image') and xy and 0 <= xy[0] < item['width'] and 0 <= xy[1] < item['height']
                    eye[kind] = xy if accepted else None
                    eye[kind + '_status'] = 'CNN_PROPOSAL_REQUIRES_REVIEW' if accepted else 'CNN_INCONCLUSIVE'
                for key in ('iris_center', 'iris_left', 'iris_right', 'iris_top', 'iris_bottom'):
                    xy = eye.get(key)
                    if xy and not (0 <= xy[0] < item['width'] and 0 <= xy[1] < item['height']):
                        eye[key] = None
            row.update(method=method, cnn_localizer_status='final280_review100_candidate',
                       checkpoint_sha256=digest(out / 'final.pt'), raw_detector_method=base[item['image_id']]['method'],
                       iris_eyelid_source='existing_detector_not_finetuned', requires_human_review=True,
                       automatically_accepted=False, disease_label_inferred=False)
        except Exception as exc:
            row.update(method='CNN_ERROR', error=str(exc), image_left={}, image_right={})
        proposals.append(row)
        if i % 50 == 0:
            print(json.dumps({'proposals': i, 'total': len(snapshot['inference_items'])}), flush=True)
    with (out / 'proposals.jsonl').open('x', encoding='utf-8') as f:
        for row in proposals:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    assert len(proposals) == 518
    protected_snapshot(out, after=True)
    completion = {'train_images': len(snapshot['train']), 'validation_images': len(snapshot['validation']),
                  'reviewed_images_preserved': 100, 'proposals': len(proposals),
                  'errors': sum(r['method'] == 'CNN_ERROR' for r in proposals), 'checkpoint_sha256': digest(out / 'final.pt'),
                  'proposals_sha256': digest(out / 'proposals.jsonl'), 'production_model_promoted': False,
                  'protected_changes': [], 'frozen_hashes': frozen}
    write_json(out / 'completion.json', completion)
    print(json.dumps(completion), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('freeze', 'train'))
    parser.add_argument('--output', type=Path, default=OUT)
    parser.add_argument('--new-subjects-confirmed', action='store_true')
    args = parser.parse_args()
    out = args.output.resolve()
    if not out.is_relative_to(ROOT):
        parser.error('Output must remain inside project')
    if args.mode == 'freeze':
        freeze(out, args.new_subjects_confirmed)
    else:
        train(out)


if __name__ == '__main__':
    main()
