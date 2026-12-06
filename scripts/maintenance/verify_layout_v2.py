"""Validate canonical layout, shared split, source labels and the trained matched pair."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.prepare_hirschberg_602020 import sha
from research.hirschberg_training.data import validate_split


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def main():
    import torch
    audit = ROOT / 'audits/layout_v2_602020_20261122'
    errors = []
    aliases = read(audit / 'aliases_removed.json')
    for entry in aliases:
        if (ROOT / entry['source']).exists() or not (ROOT / entry['canonical']).is_dir():
            errors.append('Alias retirement/canonical target mismatch: ' + entry['source'])
    if (ROOT / 'ai').exists() or (ROOT / 'models').exists():
        errors.append('Legacy top-level directory remains')
    if any(p.is_junction() for p in ROOT.iterdir()):
        errors.append('A root junction remains')
    if not (ROOT / 'archive/provenance/ai/copy_inventory.json').is_file():
        errors.append('Missing original provenance ledger')
    split_dir = ROOT / 'data/splits/hirschberg_602020_v1'
    summary = read(split_dir / 'summary.json')
    for split, expected in summary['split_sha256'].items():
        if sha(split_dir / f'{split}.jsonl') != expected:
            errors.append('Split changed: ' + split)
    for relative, expected in summary['source_sha256'].items():
        if sha(ROOT / relative) != expected:
            errors.append('Historical labels changed: ' + relative)
    rows = [json.loads(line) for line in (split_dir / 'all.jsonl').read_text(encoding='utf-8').splitlines()]
    validate_split(rows)
    counts = {s: sum(r['split'] == s for r in rows) for s in ('train', 'val', 'test')}
    if counts != {'train': 94, 'val': 31, 'test': 31}:
        errors.append('Unexpected split counts')
    for row in rows:
        if sha(ROOT / row['relative_path']) != row['image_sha256']:
            errors.append('Source image changed: ' + row['relative_path'])
    output = ROOT / 'research/hirschberg_training/runs/shared_602020_20261122_v1'
    bundle = read(output / 'bundle.json')
    test_rows = [r for r in rows if r['split'] == 'test']
    for role in ('localizer', 'classifier'):
        path = output / bundle[role]['path']
        if sha(path) != bundle[role]['sha256']:
            errors.append('Checkpoint changed: ' + role)
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        for row in test_rows:
            if row['subject_id'] in checkpoint['selection_subjects'] or row['image_sha256'] in checkpoint['selection_hashes']:
                errors.append('Test exposure in checkpoint: ' + role)
        if checkpoint['split_sha256'] != summary['split_sha256']:
            errors.append('Checkpoint split mismatch: ' + role)
        history = read(output / ('localizer_history.json' if role == 'localizer' else 'classifier_history.json'))
        criterion = 'val_score' if role == 'localizer' else 'val_nll'
        if checkpoint['epoch'] != min(history, key=lambda e: e[criterion])['epoch']:
            errors.append('Checkpoint not selected by prescribed validation criterion: ' + role)
        if role == 'classifier' and checkpoint['localizer_sha256'] != bundle['localizer']['sha256']:
            errors.append('Classifier/localizer pair mismatch')
    result = {'root_junctions': 0 if not any(p.is_junction() for p in ROOT.iterdir()) else None,
              'aliases_retired': len(aliases), 'source_images_verified': len(rows),
              'historical_label_sources_verified': len(summary['source_sha256']),
              'split_counts': counts, 'matched_checkpoints_verified': 2,
              'test_used_for_selection': False, 'errors': errors}
    (audit / 'verification.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
