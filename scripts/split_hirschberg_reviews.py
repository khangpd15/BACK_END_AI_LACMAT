"""Create a separate reproducible subject split without changing annotation coordinates."""
import argparse
import copy
import csv
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research.hirschberg_localization.data import LOG, check_record, latest, sha


def assign_subjects(rows, seed=42, ratios=(0.6, 0.2, 0.2)):
    if len(ratios) != 3 or any(not math.isfinite(r) or r <= 0 for r in ratios) or not math.isclose(sum(ratios), 1.0):
        raise ValueError('Three positive ratios summing to 1 are required')
    parent = {r['subject_id']: r['subject_id'] for r in rows}
    def find(subject):
        while parent[subject] != subject:
            parent[subject] = parent[parent[subject]]
            subject = parent[subject]
        return subject
    hashes = {}
    for row in rows:
        digest = row.get('image_sha256')
        if digest in hashes:
            a, b = find(row['subject_id']), find(hashes[digest])
            parent[max(a, b)] = min(a, b)
        elif digest:
            hashes[digest] = row['subject_id']
    groups = defaultdict(list)
    for row in rows:
        groups[find(row['subject_id'])].append(row)
    subjects = sorted(groups)
    if len(subjects) < 3:
        raise ValueError('At least three independently identified subjects are required')
    n_val = max(1, round(len(subjects)*ratios[1]))
    n_test = max(1, round(len(subjects)*ratios[2]))
    if n_val + n_test >= len(subjects):
        raise ValueError('Ratios leave no training group; use more subjects')
    labels = Counter(r['class_label'] for r in rows)
    rng = random.Random(seed)
    best = None
    for _ in range(512):
        candidate = subjects.copy()
        rng.shuffle(candidate)
        mapping = {s: ('val' if i < n_val else 'test' if i < n_val+n_test else 'train')
                   for i, s in enumerate(candidate)}
        counts = {split: Counter(r['class_label'] for r in rows if mapping[find(r['subject_id'])] == split)
                  for split in ('train', 'val', 'test')}
        score = sum((counts[split][label]-fraction*count)**2/max(1, count)
                    for split, fraction in zip(('train', 'val', 'test'), ratios)
                    for label, count in sorted(labels.items()))
        for split, fraction in zip(('train', 'val', 'test'), ratios):
            image_count = sum(len(groups[s]) for s in subjects if mapping[s] == split)
            score += 4 * (image_count - fraction * len(rows))**2 / max(1, len(rows))
        score += 1000 * sum(counts[s][label] == 0 for s in counts for label in labels)
        if best is None or score < best[0]:
            best = score, mapping
    return {subject: best[1][find(subject)] for subject in parent}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reviews', type=Path, default=LOG)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--ratios', type=float, nargs=3, default=(0.6, 0.2, 0.2), metavar=('TRAIN','VAL','TEST'))
    parser.add_argument('--subject-map', type=Path, help='CSV with relative_path and verified subject_id; does not edit review log')
    parser.add_argument('--subject-ids-verified', action='store_true',
                        help='Use only after the owner confirms IDs identify people, not individual images')
    args = parser.parse_args()
    report_path = args.output.with_suffix('.summary.json')
    if args.output.exists() or report_path.exists():
        parser.error('Refusing to overwrite existing split or report')
    rows, excluded = [], {}
    for path, row in latest(args.reviews).items():
        issues = check_record(row)
        if issues:
            excluded[path] = issues
        else:
            rows.append(copy.deepcopy(row))
    if args.subject_map:
        with args.subject_map.open(encoding='utf-8-sig', newline='') as handle:
            entries = list(csv.DictReader(handle))
        identifiers = {r['relative_path']: r['subject_id'].strip() for r in entries}
        if len(identifiers) != len(entries):
            parser.error('Duplicate image paths in subject map')
        if any(not identifiers.get(r['relative_path']) for r in rows):
            parser.error('Every accepted image requires a nonempty verified subject ID')
        for row in rows:
            row['original_image_id'] = row['subject_id']
            row['subject_id'] = identifiers[row['relative_path']]
    if not rows:
        parser.error('No accepted reviews to split')
    mapping = assign_subjects(rows, args.seed, tuple(args.ratios))
    hash_splits = defaultdict(set)
    for row in rows:
        row['original_split'] = row['split']
        row['split'] = mapping[row['subject_id']]
        row['subject_identity_status'] = 'owner_confirmed' if args.subject_ids_verified else 'pending_confirmation'
        hash_splits[row['image_sha256']].add(row['split'])
    if any(len(splits) > 1 for splits in hash_splits.values()):
        parser.error('Identical image assigned different subject IDs; reconcile IDs first')
    summary = {'source_log': str(args.reviews.resolve()), 'source_sha256': sha(args.reviews),
               'seed': args.seed, 'accepted_images': len(rows), 'recorded_subject_ids': len(mapping),
               'requested_ratios': dict(zip(('train', 'val', 'test'), args.ratios)),
               'subject_identity_status': rows[0]['subject_identity_status'],
               'counts': {s: {'images': sum(r['split'] == s for r in rows),
                              'subjects': sum(split == s for split in mapping.values()),
                              'classes': dict(Counter(r['class_label'] for r in rows if r['split'] == s))}
                          for s in ('train', 'val', 'test')},
               'excluded': excluded, 'coordinates_modified': False, 'source_log_modified': False}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False)+'\n')
    report_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps({k: v for k, v in summary.items() if k != 'excluded'}, indent=2))


if __name__ == '__main__':
    main()
