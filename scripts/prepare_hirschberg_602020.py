"""Freeze reviewed pupil/reflex/iris labels and a shared subject/hash-safe 60/20/20 split."""
import argparse
from collections import Counter
import copy
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.workspace_paths import resolve_workspace_path
from scripts.split_hirschberg_reviews import assign_subjects

CLASSES = ('normal', 'esotropia', 'exotropia')
TARGETS = tuple(f'{side}_{kind}' for side in ('od', 'os')
                for kind in ('pupil', 'reflex', 'iris_left', 'iris_right', 'iris_top', 'iris_bottom'))


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def valid_point(point, width, height):
    return (isinstance(point, (list, tuple)) and len(point) == 2
            and all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in point)
            and 0 <= point[0] < width and 0 <= point[1] < height)


def prepare(output, seed=42):
    from PIL import Image
    if output.exists():
        raise ValueError('Refusing to overwrite an existing split')
    base = ROOT / 'data/processed/hirschberg_localization_split_verified_v1.jsonl'
    reviews_path = ROOT / 'data/reviews/hirschberg_review_all_v1/reviews.latest.json'
    iris_path = ROOT / 'research/hirschberg_localization/runs/iris_four_reviewed_20261011_v1/snapshot.json'
    reviews = {r['sha256']: r for r in read_json(reviews_path) if r.get('decision') == 'reviewed'}
    iris = {}
    for row in read_json(iris_path):
        path = resolve_workspace_path(row['source_path'])
        iris[(sha(path), row['side'])] = row
    rows = []
    for line in base.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        original = json.loads(line)
        if original.get('decision') != 'accepted' or original.get('subject_identity_status') != 'owner_confirmed':
            raise ValueError('Unverified image or subject in authoritative source')
        path = resolve_workspace_path(original['relative_path'])
        if sha(path) != original['image_sha256']:
            raise ValueError(f'Image hash mismatch: {path}')
        with Image.open(path) as image:
            width, height = image.size
        review = reviews.get(original['image_sha256'])
        orientation = original['orientation']
        targets = {}
        for anatomical in ('od', 'os'):
            for kind in ('pupil', 'reflex'):
                key = anatomical + '_' + kind
                point = copy.deepcopy(original['points'][key])
                provenance = 'accepted_verified_review'
                if review and review.get('orientation') == orientation:
                    side = ('image_left' if anatomical == 'od' else 'image_right') if orientation == 'unmirrored' else ('image_right' if anatomical == 'od' else 'image_left')
                    eye = review.get('eyes', {}).get(side, {})
                    visibility = eye.get('visibility', {}).get(kind)
                    candidate = eye.get(kind)
                    if visibility in ('occluded', 'not_visible'):
                        point = {'xy': None, 'visibility': visibility}
                        provenance = 'latest_human_review'
                    elif (visibility == 'visible' and valid_point(candidate, width, height)
                          and (kind != 'reflex' or eye.get('main_reflex_status') == 'identified')):
                        point = {'xy': candidate, 'visibility': visibility}
                        provenance = 'latest_human_review'
                coordinate_valid = point['visibility'] == 'visible' and valid_point(point['xy'], width, height)
                if point['visibility'] == 'visible' and not coordinate_valid:
                    raise ValueError(f'Invalid visible annotation: {path} {key}')
                targets[key] = {**point, 'coordinate_valid': coordinate_valid, 'visibility_supervised': True,
                                'label_source': provenance}
            image_side = ('image_left' if anatomical == 'od' else 'image_right') if orientation == 'unmirrored' else ('image_right' if anatomical == 'od' else 'image_left')
            reference = iris.get((original['image_sha256'], image_side))
            for kind in ('iris_left', 'iris_right', 'iris_top', 'iris_bottom'):
                point = reference['points'].get(kind) if reference else None
                coordinate_valid = valid_point(point, width, height)
                targets[anatomical + '_' + kind] = {'xy': point if coordinate_valid else None,
                    'visibility': 'unknown', 'coordinate_valid': coordinate_valid, 'visibility_supervised': False,
                    'label_source': 'reviewed_four_iris_points_snapshot' if coordinate_valid else 'unannotated'}
        label = original['class_label']
        label_source = 'accepted_verified_review'
        reviewed_label = {'normal': 'normal', 'eso': 'esotropia', 'exo': 'exotropia'}.get(review.get('group')) if review else None
        if review and review.get('clinical_confirmed') and reviewed_label:
            label, label_source = reviewed_label, 'latest_review_clinical_confirmed_flag'
        if label not in CLASSES:
            raise ValueError('Unknown class')
        rows.append({'relative_path': path.relative_to(ROOT).as_posix(), 'image_sha256': original['image_sha256'],
                     'subject_id': original['subject_id'], 'subject_identity_status': 'owner_confirmed',
                     'width': width, 'height': height, 'orientation': orientation,
                     'class_label': label, 'class_label_source': label_source,
                     'targets': targets, 'original_split': original['split'],
                     'historical_development_exposure': True})
    if len({r['image_sha256'] for r in rows}) != len(rows):
        raise ValueError('Duplicate images in source; reconcile before training')
    mapping = assign_subjects(rows, seed, (0.6, 0.2, 0.2))
    for row in rows:
        row['split'] = mapping[row['subject_id']]
    counts = {}
    for split in ('train', 'val', 'test'):
        subset = [r for r in rows if r['split'] == split]
        counts[split] = {'images': len(subset), 'subjects': len({r['subject_id'] for r in subset}),
                         'classes': dict(Counter(r['class_label'] for r in subset)),
                         'annotated_targets': {key: sum(r['targets'][key]['coordinate_valid'] for r in subset) for key in TARGETS}}
        if any(counts[split]['classes'].get(label, 0) == 0 for label in CLASSES):
            raise ValueError(f'Missing class in {split}')
        if not all(counts[split]['annotated_targets'][key] for key in TARGETS):
            raise ValueError(f'No coordinate labels for one or more targets in {split}')
    output.mkdir(parents=True)
    for split in ('all', 'train', 'val', 'test'):
        subset = rows if split == 'all' else [r for r in rows if r['split'] == split]
        (output / f'{split}.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in subset), encoding='utf-8')
    summary = {'seed': seed, 'ratios': {'train': .6, 'val': .2, 'test': .2}, 'counts': counts,
               'source_sha256': {p.relative_to(ROOT).as_posix(): sha(p) for p in (base, reviews_path, iris_path)},
               'split_sha256': {s: sha(output / f'{s}.jsonl') for s in ('all', 'train', 'val', 'test')},
               'target_order': list(TARGETS), 'class_order': list(CLASSES),
               'new_coordinates_fabricated': False, 'historical_manifests_changed': False,
               'independent_clinical_test': False,
               'limitations': ['Images previously exposed to development; resplit is for fresh research models only.',
                              'Legacy iris extrema have no per-point visibility; supervise coordinates only where reviewed.']}
    write_json(output / 'summary.json', summary)
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'data/splits/hirschberg_602020_v1')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    prepare(args.output, args.seed)
