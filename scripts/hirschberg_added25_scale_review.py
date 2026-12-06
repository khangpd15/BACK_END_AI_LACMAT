"""Reuse iris-scale UI for the frozen additional25 cohort, with a separate append-only log."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.workspace_paths import resolve_workspace_path
from research.hirschberg_localization.data import ROOT, sha
from scripts import hirschberg_iris_scale_tool as scale_tool

SNAPSHOT = resolve_workspace_path(ROOT/'research/hirschberg_localization/runs/sampling_replication_seeds7_2026_v1/development_snapshot.json')
REVIEWS = resolve_workspace_path(ROOT/'data/processed/cropped_img_localization_train_v1/reviews.jsonl')
LOG = resolve_workspace_path(ROOT/'data/processed/hirschberg_iris_scale_added25_reviews_v1.jsonl')


def select_added_batch(rows, frozen):
    cohort = {r['relative_path']: r for r in frozen if r.get('source_relative_path')}
    if len(cohort) != 25 or len({r['subject_id'] for r in cohort.values()}) != 25:
        raise ValueError('Expected 25 confirmed additional subjects')
    if any(r['split'] != 'train' for r in cohort.values()):
        raise ValueError('Additional cohort must remain train only')
    actual = {r['relative_path']: r for r in rows}
    selected = []
    for path, expected in sorted(cohort.items()):
        if path not in actual:
            continue  # Original scale UI removes previously reviewed images first.
        row = actual[path]
        for key in ('subject_id', 'split', 'image_sha256', 'orientation', 'points'):
            if row[key] != expected[key]:
                raise ValueError(f'Frozen annotation changed: {path}: {key}')
        selected.append(row)
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--smoke-ui', action='store_true')
    args = parser.parse_args()
    frozen = json.loads(SNAPSHOT.read_text(encoding='utf-8'))
    if args.check:
        rows, gate = scale_tool.readiness(REVIEWS)
        if not gate['ready']:
            parser.error(json.dumps(gate))
        batch = select_added_batch(rows, frozen)
        reviewed = scale_tool.latest(LOG)
        pending = [r for r in batch if r['relative_path'] not in reviewed]
        print(json.dumps({'cohort_images': len(batch), 'pending': len(pending),
                          'reviewed': len(batch)-len(pending), 'train':len(pending), 'val':0, 'test':0,
                          'frozen_snapshot_sha256':sha(SNAPSHOT), 'scale_log':str(LOG),
                          'centers_read_only':True,'original_scale_log_unchanged':True}))
        return
    # Adapt only cohort selection in this process; original tool source remains unchanged.
    original_selector = scale_tool.select_batch
    original_argv = sys.argv
    try:
        scale_tool.select_batch = lambda rows, limit: select_added_batch(rows, frozen)
        sys.argv = [str(Path(scale_tool.__file__)), '--reviews', str(REVIEWS), '--log', str(LOG), '--limit', '0']
        if args.smoke_ui:
            sys.argv.append('--smoke-ui')
        scale_tool.main()
    finally:
        scale_tool.select_batch = original_selector
        sys.argv = original_argv


if __name__ == '__main__': main()
