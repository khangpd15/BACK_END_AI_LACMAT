"""Benchmark CNN displacement against human pupil/reflex centers, without retraining."""
import argparse
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.workspace_paths import resolve_workspace_path
from research.hirschberg_localization.data import ROOT, latest, readiness, image_path, sha
from research.hirschberg_localization.geometry import compare, geometry_summary, radius_from_endpoints, summarize
from scripts.hirschberg_localizer import network, predict


def run(model, rows, size, torch, device, scales=None, predictor=predict):
    from PIL import Image
    details = []
    center_errors = []
    visibility_confusion=[[0]*3 for _ in range(3)]
    labels=('visible','occluded','not_visible')
    scale_mismatches = []
    for row in rows:
        with Image.open(image_path(row['relative_path'])) as im:
            im = im.convert('RGB')
            predictions = predictor(model, im, size, torch, device) if predictor is predict else predictor(model, im, row['orientation'], size, torch, device)
            center_errors.extend(math.dist(p['xy'], predictions[key]['peak_xy']) for key,p in row['points'].items() if p['visibility']=='visible')
            for key,p in row['points'].items():
                visibility_confusion[labels.index(p['visibility'])][labels.index(predictions[key]['visibility'])]+=1
            radii = None
            scale = (scales or {}).get(row['relative_path'])
            if scale and scale.get('image_sha256') == row['image_sha256'] and scale.get('decision') == 'accepted':
                radii = {eye: radius_from_endpoints(scale['iris_endpoints'].get(eye+'_iris_left'),
                         scale['iris_endpoints'].get(eye+'_iris_right'), im.width, im.height)
                         if scale['scale_valid'].get(eye) else None for eye in ('od', 'os')}
            elif scale:
                scale_mismatches.append(row['relative_path'])
        details.extend(compare(row, predictions, radii))
    return {'images': len(rows), 'center_error_px': summarize(center_errors), 'summary': geometry_summary(details),
            'visibility_confusion':{'labels':labels,'rows_true_columns_predicted':visibility_confusion},
            'by_eye': {eye: geometry_summary([d for d in details if d['eye']==eye]) for eye in ('od', 'os')},
            'by_source': {s: geometry_summary([d for d in details if d['source']==s]) for s in sorted({d['source'] for d in details})},
            'scale_records_not_used': scale_mismatches, 'details': details,
            'reference_center': 'pupil', 'scale_denominator': 'iris_radius',
            'clinical_classification': None, 'auto_accept_calibrated': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reviews', type=Path, default=resolve_workspace_path(ROOT/'data/processed/hirschberg_localization_split_verified_v1.jsonl'))
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--scales', type=Path, default=resolve_workspace_path(ROOT/'data/processed/hirschberg_iris_scale_reviews.jsonl'))
    parser.add_argument('--split', choices=('train', 'val', 'test'), default='val')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Refusing to overwrite benchmark output')
    rows, gate = readiness(args.reviews)
    if not gate['ready']:
        parser.error(json.dumps(gate))
    import torch
    checkpoint = torch.load(args.checkpoint, map_location=args.device, weights_only=True)
    architecture=checkpoint['architecture']
    if architecture not in ('tiny_unet_four_centers_v2','tiny_unet_eye_v3'):
        parser.error('Expected v2 bilateral or v3 per-eye localizer')
    predictor=predict
    if architecture=='tiny_unet_eye_v3':
        from scripts.hirschberg_eye_localizer import predict_eyes
        predictor=predict_eyes
    model = network(torch, spatial_logits=True, targets=2 if architecture=='tiny_unet_eye_v3' else 4).to(args.device)
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
    selected = [r for r in rows if r['split']==args.split]
    if architecture=='tiny_unet_eye_v3':
        from research.hirschberg_localization.eye_crops import crop_conflicts
        from PIL import Image
        conflicts={}
        valid=[]
        for row in selected:
            with Image.open(image_path(row['relative_path'])) as im:
                issues=crop_conflicts(row,im)
            if issues:
                conflicts[row['relative_path']]=issues
            else:
                valid.append(row)
        selected=valid
    else:
        conflicts={}
    report = run(model, selected, checkpoint['size'], torch, args.device, latest(args.scales), predictor=predictor)
    report['excluded_crop_conflicts']=conflicts
    report.update(split=args.split, checkpoint_sha256=sha(args.checkpoint), reviews_sha256=sha(args.reviews),
                  fresh_external_test=False, role='development benchmark' if args.split!='test' else 'previously viewed test: exploratory only')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report['summary'], indent=2))


if __name__ == '__main__':
    main()
