import math
from pathlib import Path

from app.workspace_paths import WORKSPACE
from scripts.hirschberg_localizer import prepare
from scripts.prepare_hirschberg_602020 import CLASSES, TARGETS, sha


def canonical_key(key, mirrored):
    if mirrored and key.endswith('iris_left'):
        return key.removesuffix('left') + 'right'
    if mirrored and key.endswith('iris_right'):
        return key.removesuffix('right') + 'left'
    return key


def load_examples(rows, size, torch, require_class_label=True):
    import numpy as np
    from PIL import Image
    examples = []
    yy, xx = np.mgrid[:size, :size]
    for row in rows:
        path = WORKSPACE / row['relative_path']
        if sha(path) != row['image_sha256']:
            raise ValueError('Input image changed: ' + row['relative_path'])
        with Image.open(path) as image:
            image = image.convert('RGB')
            if row['orientation'] == 'mirrored':
                image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            array, transform = prepare(image, size)
        sx, sy, left, top = transform
        heatmaps, masks, visibilities, visibility_masks = [], [], [], []
        for key in TARGETS:
            target = row['targets'][canonical_key(key, row['orientation'] == 'mirrored')]
            valid = target['coordinate_valid']
            masks.append(float(valid))
            if valid:
                x, y = target['xy']
                if row['orientation'] == 'mirrored':
                    x = row['width'] - 1 - x
                x, y = x * sx + left, y * sy + top
                heatmaps.append(np.exp(-((xx - x)**2 + (yy - y)**2) / (2 * 2.0**2)))
            else:
                heatmaps.append(np.zeros((size, size)))
            visibility_masks.append(float(target['visibility_supervised']))
            visibilities.append(('visible', 'occluded', 'not_visible').index(target['visibility']) if target['visibility_supervised'] else 0)
        label=row.get('class_label')
        if label not in CLASSES and require_class_label:
            raise ValueError('Reviewed classifier label required')
        examples.append({'row': row, 'transform': transform, 'image': torch.tensor(array),
                         'heat': torch.tensor(np.asarray(heatmaps), dtype=torch.float32),
                         'mask': torch.tensor(masks), 'visibility': torch.tensor(visibilities),
                         'visibility_mask': torch.tensor(visibility_masks), 'class': CLASSES.index(label) if label in CLASSES else None})
    return examples


def decode(maps, example):
    """Return source-frame proposals and canonical image-frame model features; no GT access."""
    import torch
    size = maps.shape[-1]
    probability = maps.flatten(1).softmax(-1)
    indices = probability.argmax(-1)
    entropy = -(probability * probability.clamp_min(1e-12).log()).sum(-1) / math.log(size * size)
    sx, sy, left, top = example['transform']
    row = example['row']
    points, features = {}, []
    for index, key in enumerate(TARGETS):
        flat = int(indices[index])
        y, x = divmod(flat, size)
        # Local centroid reduces integer-peak quantization without averaging separate modes.
        patch = probability[index].reshape(size, size)
        x0, x1, y0, y1 = max(0, x-2), min(size, x+3), max(0, y-2), min(size, y+3)
        weight = patch[y0:y1, x0:x1]
        mass = weight.sum().clamp_min(1e-12)
        px = float((weight * torch.arange(x0, x1, device=maps.device)[None, :]).sum() / mass)
        py = float((weight * torch.arange(y0, y1, device=maps.device)[:, None]).sum() / mass)
        cx, cy = (px - left) / sx, (py - top) / sy
        valid = 0 <= cx < row['width'] and 0 <= cy < row['height']
        confidence = float((1 - entropy[index]).clamp(0, 1))
        features.extend([cx / row['width'] if valid else 0.0, cy / row['height'] if valid else 0.0,
                         confidence, float(valid)])
        if row['orientation'] == 'mirrored':
            cx = row['width'] - 1 - cx
        source_key = canonical_key(key, row['orientation'] == 'mirrored')
        points[source_key] = [cx, cy] if valid else None
    return points, torch.tensor(features, dtype=torch.float32)


def validate_split(rows):
    subjects, hashes = {}, {}
    for row in rows:
        if row['split'] not in ('train', 'val', 'test'):
            raise ValueError('Invalid split')
        if row.get('subject_identity_status') != 'owner_confirmed':
            raise ValueError('Subject identity must be confirmed')
        for index, value in ((subjects, row['subject_id']), (hashes, row['image_sha256'])):
            if value in index and index[value] != row['split']:
                raise ValueError('Subject or image crosses splits')
            index[value] = row['split']
