"""Validation-only center substitution diagnostic; never training or clinical inference."""
import argparse
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.workspace_paths import resolve_workspace_path
from research.hirschberg_localization.data import ROOT, latest, image_path, sha
from research.hirschberg_localization.geometry import vector
from scripts.export_hirschberg_geometry_features import FEATURES, features
from scripts.hirschberg_geometry_classifier import metrics
from scripts.hirschberg_localizer import network
from scripts.hirschberg_eye_localizer import predict_eyes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Refusing to overwrite diagnostic report')
    import joblib
    import torch
    from PIL import Image
    torch.set_num_threads(8)
    run = resolve_workspace_path(ROOT / 'research/hirschberg_localization/runs/geometry_classifier_pilot_v1')
    checkpoint_path = resolve_workspace_path(ROOT / 'research/hirschberg_localization/runs/eye_crop_192_v1/best.pt')
    bundle = joblib.load(run / 'cnn_geometry.joblib')
    if sha(checkpoint_path) != bundle['cnn_checkpoint_sha256']:
        parser.error('Localizer does not match frozen classifier')
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    model = network(torch, spatial_logits=True, targets=2)
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
    reviews = latest(resolve_workspace_path(ROOT / 'data/processed/hirschberg_localization_split_verified_v1.jsonl'))
    with (run / 'features_snapshot.csv').open(encoding='utf-8-sig', newline='') as handle:
        rows = [r for r in csv.DictReader(handle)
                if r['split'] == 'val' and r['cnn_all_points_visible'] == 'True']
    variants = {'cnn': (), 'reference_pupil_only': ('pupil',),
                'reference_reflex_only': ('reflex',), 'reference_both': ('pupil', 'reflex')}
    details = []
    for entry in rows:
        row = reviews[entry['relative_path']]
        if row['split'] != 'val' or sha(image_path(row['relative_path'])) != row['image_sha256']:
            raise ValueError('Expected unchanged validation image')
        with Image.open(image_path(row['relative_path'])) as im:
            prediction = predict_eyes(model, im.convert('RGB'), row['orientation'],
                                      checkpoint['size'], torch, 'cpu')
        item = {'relative_path': row['relative_path'], 'truth': row['class_label'], 'variants': {}}
        for name, replace in variants.items():
            vectors = {}
            for eye in ('od', 'os'):
                centers = [row['points'][eye+'_'+kind]['xy'] if kind in replace
                           else prediction[eye+'_'+kind]['peak_xy'] for kind in ('pupil', 'reflex')]
                vectors[eye] = vector(*centers, eye, row['orientation'], float(entry[eye+'_iris_radius_px']))
            values = features(vectors)
            if name == 'cnn' and any(abs(values[k]-float(entry['cnn_'+k])) > 1e-5 for k in FEATURES):
                raise ValueError('CNN features differ from frozen feature snapshot')
            proposed = str(bundle['pipeline'].predict([[values[k] for k in FEATURES]])[0])
            item['variants'][name] = {'class_proposal': proposed, 'features': values}
        details.append(item)
    result = {'diagnostic_only': True, 'test_used': False, 'classifier_retrained': False,
              'warning': 'Reference substitutions require manual centers and are not deployable predictions. All variants use the same frozen CNN-feature classifier and reviewed iris scale.',
              'checkpoint_sha256': sha(checkpoint_path), 'classifier_sha256': sha(run/'cnn_geometry.joblib'),
              'metrics': {name: metrics([d['truth'] for d in details],
                          [d['variants'][name]['class_proposal'] for d in details]) for name in variants},
              'details': details}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as handle:
        json.dump(result, handle, indent=2)
    print(json.dumps({name: {'accuracy': m['accuracy'], 'exo_recall': m['class_metrics']['exotropia']['recall']}
                      for name, m in result['metrics'].items()}, indent=2))


if __name__ == '__main__':
    main()
