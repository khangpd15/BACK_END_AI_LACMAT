"""Train/evaluate/infer a new reviewed four-center CNN; never overwrite old models."""
import argparse
import json
import math
import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research.hirschberg_localization.data import ROOT, LOG, POINTS, VISIBILITY, readiness, sha


def prepare(image, size):
    from PIL import Image
    import numpy as np
    width, height = image.size
    factor = min(size / width, size / height)
    w, h = max(1, round(width * factor)), max(1, round(height * factor))
    left, top = (size-w)//2, (size-h)//2
    canvas = Image.new('RGB', (size, size))
    canvas.paste(image.resize((w, h)), (left, top))
    return np.asarray(canvas, dtype='float32').transpose(2, 0, 1) / 255, (w/width, h/height, left, top)


def inverse(xy, transform):
    sx, sy, left, top = transform
    return [(xy[0]-left)/sx, (xy[1]-top)/sy]


def network(torch, spatial_logits=False, targets=4):
    nn = torch.nn

    def block(a, b):
        return nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.ReLU(), nn.Conv2d(b, b, 3, padding=1), nn.ReLU())

    class Localizer(nn.Module):
        def __init__(self):
            super().__init__()
            self.spatial_logits = spatial_logits
            self.e1, self.e2, self.e3 = block(5 if spatial_logits else 3, 16), block(16, 32), block(32, 64)
            self.d2, self.d1 = block(96, 32), block(48, 16)
            self.heat = nn.Conv2d(16, targets, 1)
            self.visible = nn.Linear(64, targets*3)

        def forward(self, x):
            if self.spatial_logits:
                # Position channels distinguish anatomical targets in bilateral crops.
                height, width = x.shape[-2:]
                yy, xx = torch.meshgrid(torch.linspace(-1, 1, height, device=x.device, dtype=x.dtype),
                                       torch.linspace(-1, 1, width, device=x.device, dtype=x.dtype), indexing='ij')
                coordinates = torch.stack((xx, yy))[None].expand(x.shape[0], -1, -1, -1)
                x = torch.cat((x, coordinates), 1)
            a = self.e1(x)
            b = self.e2(nn.functional.max_pool2d(a, 2))
            c = self.e3(nn.functional.max_pool2d(b, 2))
            d = self.d2(torch.cat((nn.functional.interpolate(c, size=b.shape[-2:], mode='bilinear', align_corners=False), b), 1))
            d = self.d1(torch.cat((nn.functional.interpolate(d, size=a.shape[-2:], mode='bilinear', align_corners=False), a), 1))
            heat = self.heat(d)
            return (heat if self.spatial_logits else heat.sigmoid()), self.visible(c.mean((2, 3))).reshape(-1, targets, 3)
    return Localizer()


def localization_loss(logits, targets, mask, torch):
    flat = targets.flatten(2)
    distribution = flat/flat.sum(-1, keepdim=True).clamp(min=1e-8)
    loss = -(distribution*logits.flatten(2).log_softmax(-1)).sum(-1)
    return (loss*mask).sum()/mask.sum().clamp(min=1)


def tensors(row, size, torch):
    import numpy as np
    from PIL import Image
    from research.hirschberg_localization.data import image_path
    with Image.open(image_path(row['relative_path'])) as im:
        array, transform = prepare(im.convert('RGB'), size)
    sx, sy, left, top = transform
    yy, xx = np.mgrid[:size, :size]
    heatmaps, mask, flags = [], [], []
    for key in POINTS:
        point = row['points'][key]
        visible = point['visibility'] == 'visible'
        flags.append(VISIBILITY.index(point['visibility']))
        mask.append(float(visible))
        if visible:
            x, y = point['xy'][0]*sx+left, point['xy'][1]*sy+top
            heatmaps.append(np.exp(-((xx-x)**2+(yy-y)**2)/(2*2.5**2)))
        else:
            heatmaps.append(np.zeros((size, size)))
    return (torch.tensor(array), torch.tensor(np.asarray(heatmaps), dtype=torch.float32),
            torch.tensor(mask), torch.tensor(flags), transform)


def predict(model, image, size, torch, device):
    array, transform = prepare(image, size)
    with torch.no_grad():
        maps, flags = model(torch.tensor(array[None]).to(device))
        if model.spatial_logits:
            maps = maps.flatten(2).softmax(-1).reshape_as(maps)
    result = {}
    for i, key in enumerate(POINTS):
        flat = maps[0, i].argmax().item()
        xy = inverse((flat % size, flat // size), transform)
        probabilities = flags[0, i].softmax(0).cpu().tolist()
        in_image = 0 <= xy[0] < image.width and 0 <= xy[1] < image.height
        result[key] = {'peak_xy': xy, 'visibility': VISIBILITY[max(range(3), key=lambda j: probabilities[j])],
                       'visibility_probabilities': probabilities, 'in_image': in_image,
                       'heatmap_peak': maps[0, i].max().item()}
    return result


def evaluate(model, rows, size, torch, device):
    from PIL import Image
    from research.hirschberg_localization.data import image_path
    model.eval()
    pixels, normalized, flags, details = [], [], [], []
    visibility_confusion = [[0]*3 for _ in range(3)]
    for row in rows:
        with Image.open(image_path(row['relative_path'])) as im:
            prediction = predict(model, im.convert('RGB'), size, torch, device)
        for key in POINTS:
            truth, pred = row['points'][key], prediction[key]
            flags.append(pred['visibility'] == truth['visibility'])
            visibility_confusion[VISIBILITY.index(truth['visibility'])][VISIBILITY.index(pred['visibility'])] += 1
            if truth['visibility'] == 'visible':
                error = math.dist(truth['xy'], pred['peak_xy'])
                pixels.append(error)
                radius = row.get('iris_radius_px', {}).get(key[:2])
                normalized_error = error/radius if isinstance(radius, (float, int)) and radius > 0 else None
                if normalized_error is not None:
                    normalized.append(normalized_error)
                details.append({'image': row['relative_path'], 'point': key, 'pixel_error': error,
                                'class_label': row['class_label'], 'source': row['relative_path'].split('/')[0],
                                'iris_radius_normalized_error': normalized_error, **pred})
    def summary(items):
        values = [item['pixel_error'] for item in items]
        return {'targets': len(values), 'mean_pixel_error': statistics.mean(values) if values else None,
                'median_pixel_error': statistics.median(values) if values else None,
                'within_5px_fraction': sum(v <= 5 for v in values)/len(values) if values else None,
                'within_10px_fraction': sum(v <= 10 for v in values)/len(values) if values else None}
    return {'images': len(rows), 'subjects': len({r['subject_id'] for r in rows}),
            'visible_targets': len(pixels), 'mean_pixel_error': sum(pixels)/len(pixels) if pixels else None,
            'normalized_targets': len(normalized), 'mean_iris_radius_error': sum(normalized)/len(normalized) if normalized else None,
            'visibility_accuracy': sum(flags)/len(flags) if flags else None,
            'visibility_confusion': {'labels': list(VISIBILITY), 'rows_true_columns_predicted': visibility_confusion},
            'localization_summary': summary(details),
            'by_target': {key: summary([d for d in details if d['point'] == key]) for key in POINTS},
            'by_source': {source: summary([d for d in details if d['source'] == source]) for source in sorted({d['source'] for d in details})},
            'by_class': {label: summary([d for d in details if d['class_label'] == label]) for label in sorted({d['class_label'] for d in details})},
            'points': details, 'clinical_accuracy': None, 'auto_accept_calibrated': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='mode', required=True)
    for mode in ('check', 'train', 'evaluate', 'infer'):
        p = sub.add_parser(mode)
        if mode in ('check', 'train', 'evaluate'):
            p.add_argument('--reviews', type=Path, default=LOG)
        if mode == 'train':
            p.add_argument('--output', type=Path, required=True, help='New empty experiment directory')
            p.add_argument('--epochs', type=int, default=40)
            p.add_argument('--size', type=int, default=160)
            p.add_argument('--batch-size', type=int, default=8)
            p.add_argument('--seed', type=int, default=42)
        if mode in ('evaluate', 'infer'):
            p.add_argument('--checkpoint', type=Path, required=True)
        if mode == 'infer':
            p.add_argument('--image', type=Path, required=True)
        if mode != 'check':
            p.add_argument('--device', default='cpu')
    args = parser.parse_args()
    if args.mode != 'infer':
        rows, report = readiness(args.reviews)
        if args.mode == 'check' or not report['ready']:
            print(json.dumps(report, indent=2))
            return 0 if report['ready'] else 2
    try:
        import torch
    except ImportError:
        print('Missing dependency: torch. No packages installed and no training started.', file=sys.stderr)
        return 3
    if args.mode == 'train':
        if args.epochs < 1 or args.size < 32 or args.batch_size < 1:
            parser.error('epochs >= 1, size >= 32, batch-size >= 1 required')
        if args.output.exists():
            parser.error('Refusing to overwrite existing experiment directory')
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        model = network(torch, spatial_logits=True).to(args.device)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        training = [r for r in rows if r['split'] == 'train']
        validation = [r for r in rows if r['split'] == 'val']
        # Exclude test from tensor preparation and model selection.
        prepared = [tensors(r, args.size, torch)[:4] for r in training]
        args.output.mkdir(parents=True)
        (args.output/'review_snapshot.json').write_text(json.dumps(rows, indent=2), encoding='utf-8')
        (args.output/'config.json').write_text(json.dumps({**vars(args), 'output': str(args.output),
            'reviews': str(args.reviews), 'reviews_sha256': sha(args.reviews),
            'architecture': 'tiny_unet_four_centers_v2', 'loss': 'spatial_gaussian_crossentropy_plus_0.1_visibility_ce',
            'position_channels': True, 'torch_version': str(torch.__version__),
            'cuda_version': torch.version.cuda,
            'gpu': torch.cuda.get_device_name() if str(args.device).startswith('cuda') else None}, indent=2), encoding='utf-8')
        best, history = float('inf'), []
        for epoch in range(args.epochs):
            started = time.monotonic()
            model.train()
            random.shuffle(prepared)
            losses = []
            for start in range(0, len(prepared), args.batch_size):
                batch = prepared[start:start+args.batch_size]
                x, target, mask, flags = [torch.stack([item[i] for item in batch]).to(args.device) for i in range(4)]
                maps, visibility = model(x)
                center_loss = localization_loss(maps, target, mask, torch)
                visibility_loss = torch.nn.functional.cross_entropy(visibility.reshape(-1, 3), flags.reshape(-1))
                loss = center_loss + 0.1*visibility_loss
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                losses.append(loss.item())
            metrics = evaluate(model, validation, args.size, torch, args.device)
            score = metrics['mean_pixel_error']
            if score is None:
                raise ValueError('Validation has no visible targets')
            history.append({'epoch': epoch+1, 'loss': sum(losses)/len(losses), 'val_mean_pixel_error': score,
                            'epoch_seconds': time.monotonic()-started})
            print(json.dumps(history[-1]), flush=True)
            if score < best:
                best = score
                torch.save({'architecture': 'tiny_unet_four_centers_v2', 'size': args.size,
                            'state_dict': model.state_dict(), 'epoch': epoch+1,
                            'selection_subjects': sorted({r['subject_id'] for r in training + validation}),
                            'selection_hashes': sorted({r['image_sha256'] for r in training + validation})}, args.output/'best.pt')
            (args.output/'history.json').write_text(json.dumps(history, indent=2), encoding='utf-8')
        return 0
    checkpoint = torch.load(args.checkpoint, map_location=args.device, weights_only=True)
    if checkpoint['architecture'] not in ('tiny_unet_four_centers_v1', 'tiny_unet_four_centers_v2'):
        parser.error('Unsupported checkpoint; existing representation models are not localizers')
    model = network(torch, spatial_logits=checkpoint['architecture'] == 'tiny_unet_four_centers_v2').to(args.device)
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
    if args.mode == 'evaluate':
        testing = [r for r in rows if r['split'] == 'test']
        if any(r['subject_id'] in checkpoint['selection_subjects'] or r['image_sha256'] in checkpoint['selection_hashes'] for r in testing):
            parser.error('Test subject/image used during training or model selection')
        print(json.dumps(evaluate(model, testing, checkpoint['size'], torch, args.device), indent=2))
    else:
        from PIL import Image
        with Image.open(args.image) as im:
            points = predict(model, im.convert('RGB'), checkpoint['size'], torch, args.device)
        measurable = all(p['visibility'] == 'visible' and p['in_image'] for p in points.values())
        # Peaks are proposals; visibility scores are not calibrated clinical confidence.
        print(json.dumps({'status': 'HUMAN_REVIEW' if measurable else 'INCONCLUSIVE', 'points': points,
                          'clinical_class': None, 'auto_accept_calibrated': False}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
