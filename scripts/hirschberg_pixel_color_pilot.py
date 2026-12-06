"""Train-only color/position segmentation pilot using cached CNN seeds.

No labels enter segmentation. Masks are candidates, not anatomical ground truth.
Run from workspace: python -B scripts/hirschberg_pixel_color_pilot.py
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.workspace_paths import resolve_workspace_path
from research.hirschberg_localization.eye_crops import crop_eye, to_crop, to_source

BASE = resolve_workspace_path(ROOT / 'research/hirschberg_localization/audits')
CACHE = BASE / 'paper2023_hsv_train_diagnosis_v1/diagnostics.json'
METHODS = ('lab_l', 'clahe_l', 'hsv_v', 'color_position')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_path(relative):
    for path in (resolve_workspace_path(ROOT / relative), resolve_workspace_path(ROOT / 'data/raw' / relative)):
        if path.is_file() and path.resolve().is_relative_to(ROOT):
            return path
    raise FileNotFoundError(relative)


def channels(rgb):
    """OpenCV uint8 HSV and Lab encoding; original RGB retained losslessly."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(lab[:, :, 0])
    return hsv, lab, clahe


def color_clusters(lab, seed, sx, sy):
    """Deterministic 3-means: Lab color plus weak CNN-relative spatial context."""
    yy, xx = np.indices(lab.shape[:2])
    features = np.column_stack((lab.reshape(-1, 3) / 255.0,
                                .2 * (xx.ravel() - seed[0]) * sx / 32,
                                .2 * (yy.ravel() - seed[1]) * sy / 32))
    order = np.argsort(features[:, 0], kind='stable')
    centers = features[order[(np.array([.15, .5, .85]) * (len(order) - 1)).astype(int)]].copy()
    for _ in range(30):
        labels = ((features[:, None] - centers[None]) ** 2).sum(2).argmin(1)
        updated = np.array([features[labels == i].mean(0) if np.any(labels == i)
                            else centers[i] for i in range(3)])
        if np.max(np.abs(updated - centers)) < 1e-5:
            break
        centers = updated
    labels = ((features[:, None] - centers[None]) ** 2).sum(2).argmin(1)
    rank = np.argsort(centers[:, 0])
    lookup = np.empty(3, dtype=np.uint8)
    lookup[rank] = np.arange(3, dtype=np.uint8)
    return lookup[labels].reshape(lab.shape[:2])


def segment(rgb, seed, sx, sy, method):
    """Returns gated pupil center and diagnostic masks in ROI coordinates."""
    if method not in METHODS:
        raise ValueError('Unknown method')
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8 or min(rgb.shape[:2]) < 3:
        raise ValueError('uint8 RGB ROI of at least 3x3 required')
    if not np.isfinite([*seed, sx, sy]).all() or sx <= 0 or sy <= 0:
        raise ValueError('Finite seed and positive scales required')
    hsv, lab, clahe = channels(rgb)
    empty = np.zeros(rgb.shape[:2], np.uint8)
    info = {'method': method, 'reason': 'low_contrast'}
    if float(np.ptp(lab[:, :, 0])) < 8:
        return None, info, empty, empty, (hsv, lab, clahe)
    # Bright low-saturation pixels are excluded from pupil selection, not inpainted.
    reflex = (hsv[:, :, 2] >= 220) & (hsv[:, :, 1] <= 60)
    if method == 'color_position':
        classes = color_clusters(lab, seed, sx, sy)
        dark = ((classes == 0) & ~reflex).astype(np.uint8)
        iris = (classes == 1).astype(np.uint8)
        info['threshold'] = None
    else:
        plane = {'lab_l': lab[:, :, 0], 'clahe_l': clahe, 'hsv_v': hsv[:, :, 2]}[method]
        smooth = cv2.GaussianBlur(plane, (3, 3), 0)
        threshold, binary = cv2.threshold(smooth, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
        dark = ((binary > 0) & ~reflex).astype(np.uint8)
        iris = empty.copy()
        info['threshold'] = float(threshold)
    count, labels, stats, centers = cv2.connectedComponentsWithStats(dark, 8)
    candidates = []
    for i in range(1, count):
        x, y, w, h, area = stats[i].tolist()
        if x == 0 or y == 0 or x + w >= rgb.shape[1] or y + h >= rgb.shape[0]:
            continue
        if area * sx * sy < 4 or not .5 <= w * sx / (h * sy) <= 2:
            continue
        mask = (labels == i).astype(np.uint8)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contour = max(contours, key=cv2.contourArea)
        perimeter = cv2.arcLength(contour, True)
        circularity = 4 * np.pi * cv2.contourArea(contour) / perimeter**2 if perimeter else 0
        shift = float(np.linalg.norm((centers[i] - seed) * [sx, sy]))
        if circularity < .5 or shift > 8:
            continue
        outer = cv2.dilate(mask, np.ones((5, 5), np.uint8)) > 0
        ring = outer & (mask == 0) & ~reflex
        contrast = float(lab[:, :, 0][ring].mean() - lab[:, :, 0][mask > 0].mean()) if ring.any() else 0
        if contrast < 3:
            continue
        score = circularity + contrast / 255 - shift / 8
        candidates.append((score, i, circularity, shift, contrast))
    info['candidate_count'] = len(candidates)
    if not candidates:
        info['reason'] = 'no_component_passed_gates'
        return None, info, empty, iris, (hsv, lab, clahe)
    _, i, circularity, shift, contrast = max(candidates)
    pupil = (labels == i).astype(np.uint8)
    info.update(reason='accepted', circularity=float(circularity), shift_input_px=shift,
                ring_contrast_L=contrast, area_source_px=int(pupil.sum()))
    return centers[i].tolist(), info, pupil, iris, (hsv, lab, clahe)


def metrics(values):
    if not values:
        return {'n': 0}
    a = np.asarray(values)
    return {'n': len(values), 'mean': float(a.mean()), 'median': float(np.median(a)),
            'p90': float(np.quantile(a, .9)), 'within_2px': int((a <= 2).sum())}


def region_stats(rgb, hsv, lab, mask, source_x, source_y):
    selected = mask > 0
    if not selected.any():
        return {'pixels': 0}
    return {'pixels': int(selected.sum()), 'mean_rgb': rgb[selected].mean(0).tolist(),
            'mean_hsv_sv': hsv[selected, 1:].mean(0).tolist(),
            'mean_lab': lab[selected].mean(0).tolist(),
            'mean_source_xy': [float(source_x[selected].mean()), float(source_y[selected].mean())]}


def panel(rgb, clahe, pupil, iris, seed, gt, proposal, name):
    overlay = rgb.copy()
    overlay[pupil > 0] = (overlay[pupil > 0] * .4 + np.array([0, 255, 0]) * .6).astype(np.uint8)
    overlay[iris > 0] = (overlay[iris > 0] * .6 + np.array([0, 100, 255]) * .4).astype(np.uint8)
    image = Image.fromarray(overlay)
    draw = ImageDraw.Draw(image)
    for point, color in ((seed, 'yellow'), (gt, 'magenta'), (proposal, 'cyan')):
        if point is not None:
            x, y = point
            draw.line((x-2, y, x+2, y), fill=color)
            draw.line((x, y-2, x, y+2), fill=color)
    sheet = Image.new('RGB', (900, 260), '#171a20')
    d = ImageDraw.Draw(sheet)
    for i, (im, caption) in enumerate(((Image.fromarray(rgb), 'Original RGB'),
                                     (Image.fromarray(clahe), 'CLAHE L'),
                                     (image, name + ': green pupil / blue iris candidate'))):
        im.thumbnail((290, 210), Image.Resampling.NEAREST)
        sheet.paste(im, (i*300+(300-im.width)//2, 30+(210-im.height)//2))
        d.text((i*300+5, 5), caption, fill='white')
    d.text((5, 244), 'Yellow CNN seed | cyan proposal | magenta center label (evaluation only)', fill='white')
    return sheet


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=BASE / 'pixel_color_position_train_v1')
    args = parser.parse_args()
    out = args.output.resolve()
    if not out.is_relative_to(ROOT) or out.exists():
        raise ValueError('A new output directory inside workspace is required')
    rows = json.loads(CACHE.read_text(encoding='utf-8'))
    assert len(rows) == 268 and all(r['split'] == 'train' for r in rows)
    metadata = BASE / 'train_pupil_crop_label_qc_v1/all_train_eyes.json'
    originals = json.loads(metadata.read_text(encoding='utf-8'))
    expected = {(r['image'], r['eye']): r for r in originals}
    protected = {str(p.relative_to(ROOT)): digest(p) for p in (CACHE, metadata, Path(__file__))}
    for r in originals:
        protected[str(source_path(r['image']).relative_to(ROOT))] = r['image_sha256']
    assert all(digest(resolve_workspace_path(ROOT / p)) == h for p, h in protected.items())
    out.mkdir(parents=True)
    for name in ('maps', 'panels'):
        (out / name).mkdir()
    config = {'scope': 'train_only', 'eyes': len(rows), 'methods': METHODS,
              'seed': 'cached frozen CNN, not labels', 'source_sha256': digest(Path(__file__)),
              'cache_sha256': digest(CACHE), 'GT': 'cached post_GT after label_only_seed31415_v1 corrections; evaluation only',
              'ROI': 'cached trimmed CNN window, never label-defined',
              'gates': {'min_L_range': 8, 'area_input_px2_min': 4, 'aspect': [.5, 2],
                        'circularity_min': .5, 'shift_input_px_max': 8, 'ring_contrast_L_min': 3},
              'color_position': '3-means Lab/255 + 0.2*(pixel-seed)*scale/32; 30 iterations; luminance quantile initialization',
              'CLAHE': {'clipLimit': 2, 'tileGridSize': [4, 4]},
              'iris_mask': 'middle brightness cluster, unvalidated and may include skin/mids',
              'reflex_exclusion': 'V>=220 and S<=60; no inpainting',
              'model_updated': False, 'mask_GT_available': False,
              'map_schema': 'full crop RGB, HSV, Lab, CLAHE L, crop_xy, source_xy; ROI features/masks; uint8 OpenCV HSV H=0..179, S/V=0..255 and encoded Lab L/a/b=0..255; means refer to encoded values',
              'versions': {'opencv': cv2.__version__, 'numpy': np.__version__}}
    (out / 'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    records = []
    counts = {m: Counter() for m in METHODS}
    errors = {m: {'seed': [], 'fallback': [], 'accepted_seed': [], 'accepted': [], 'improved': 0, 'worsened': 0} for m in METHODS}
    for row in rows:
        reference = expected[row['image'], row['eye']]
        assert reference['orientation'] == row['orientation']
        with Image.open(source_path(row['image'])) as source:
            crop, transform = crop_eye(source.convert('RGB'), row['eye'], row['orientation'])
        full = np.asarray(crop)
        hsv_full, lab_full, clahe_full = channels(full)
        yy, xx = np.indices(full.shape[:2], dtype=np.int32)
        source_x = (crop.width - 1 - xx if transform['horizontal_flip'] else xx) + transform['bbox'][0]
        source_y = yy + transform['bbox'][1]
        maps = {'rgb': full, 'hsv': hsv_full, 'lab': lab_full, 'clahe_l': clahe_full,
                'crop_xy': np.stack((xx, yy), -1), 'source_xy': np.stack((source_x, source_y), -1)}
        roi = row['roi_xyxy']
        seed = row['seed_local_xy']
        record = {'eye_id': row['eye_id'], 'image': row['image'], 'eye': row['eye'],
                  'roi_xyxy': roi, 'seed_local_xy': seed, 'methods': {}}
        if roi is None or seed is None:
            for m in METHODS:
                counts[m]['missing_cached_roi_or_seed'] += 1
            record['reason'] = 'missing_cached_roi_or_seed'
            np.savez_compressed(out / 'maps' / (row['eye_id'] + '.npz'), **maps)
            records.append(record)
            continue
        x0, y0, x1, y1 = roi
        rgb = full[y0:y1, x0:x1].copy()
        sx, sy = row['letterbox'][:2]
        local_seed = [seed[0]-x0, seed[1]-y0]
        gt = row['post_GT']['pupil']
        gt_local = to_crop(gt['xy'], transform) if gt['visibility'] == 'visible' else None
        maps['roi_xyxy'] = np.array(roi)
        maps['roi_rgb'] = rgb
        for method in METHODS:
            center, info, pupil, iris, (hsv, lab, clahe) = segment(rgb, local_seed, sx, sy, method)
            proposal = [center[0]+x0, center[1]+y0] if center is not None else None
            info['proposal_local_xy'] = proposal
            info['proposal_source_xy'] = to_source(proposal, transform) if proposal is not None else None
            info['pupil_statistics'] = region_stats(rgb, hsv, lab, pupil, source_x[y0:y1,x0:x1], source_y[y0:y1,x0:x1])
            info['iris_candidate_statistics'] = region_stats(rgb, hsv, lab, iris, source_x[y0:y1,x0:x1], source_y[y0:y1,x0:x1])
            counts[method][info['reason']] += 1
            maps[method+'_pupil_mask'] = pupil
            maps[method+'_iris_candidate_mask'] = iris
            if gt_local is not None:
                distance = lambda p: float(np.linalg.norm((np.array(p)-gt_local)*[sx,sy]))
                seed_error = distance(seed)
                output_error = distance(proposal if proposal is not None else seed)
                info.update(seed_error_input_px=seed_error, output_error_input_px=output_error)
                errors[method]['seed'].append(seed_error)
                errors[method]['fallback'].append(output_error)
                if proposal is not None:
                    errors[method]['accepted_seed'].append(seed_error)
                    errors[method]['accepted'].append(output_error)
                    errors[method]['improved'] += int(output_error < seed_error - 1e-6)
                    errors[method]['worsened'] += int(output_error > seed_error + 1e-6)
            record['methods'][method] = info
            if method == 'color_position':
                maps.update(roi_hsv=hsv, roi_lab=lab, roi_clahe_l=clahe)
                gt_roi = [gt_local[0]-x0,gt_local[1]-y0] if gt_local else None
                preview = panel(rgb, clahe, pupil, iris, local_seed, gt_roi, center, method)
                preview.save(out / 'panels' / (row['eye_id'] + '.png'))
        np.savez_compressed(out / 'maps' / (row['eye_id'] + '.npz'), **maps)
        records.append(record)
    summary = {}
    for method in METHODS:
        e = errors[method]
        summary[method] = {'coverage': dict(counts[method]),
                           'paired_input_px': {k: metrics(e[k]) for k in ('seed', 'fallback', 'accepted_seed', 'accepted')},
                           'improved': e['improved'], 'worsened': e['worsened']}
    (out / 'results.json').write_text(json.dumps(records, indent=2), encoding='utf-8')
    (out / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    changed = [p for p, h in protected.items() if digest(resolve_workspace_path(ROOT / p)) != h]
    (out / 'completion.json').write_text(json.dumps({'protected_files_checked': len(protected),
                                                    'changed': changed, 'complete': not changed}, indent=2), encoding='utf-8')
    assert not changed
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
