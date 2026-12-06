from app.workspace_paths import resolve_workspace_path
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
POINTS = ('od_pupil', 'od_reflex', 'os_pupil', 'os_reflex')
VISIBILITY = ('visible', 'occluded', 'not_visible')
LOG = resolve_workspace_path(ROOT / 'data/processed/hirschberg_localization_reviews.jsonl')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def image_path(relative):
    path = (resolve_workspace_path(ROOT / relative)).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError('Image must be inside workspace')
    return path


def latest(log=LOG):
    records = {}
    if log.exists():
        for line in log.read_text(encoding='utf-8').splitlines():
            if line.strip():
                row = json.loads(line)
                records[row['relative_path']] = row
    return records


def check_record(row):
    errors = []
    if row.get('decision') != 'accepted':
        return ['not accepted']
    for field in ('subject_id', 'annotator', 'timestamp', 'image_sha256'):
        if not row.get(field):
            errors.append('missing ' + field)
    if row.get('orientation') not in ('unmirrored', 'mirrored'):
        errors.append('orientation not verified')
    if row.get('split') not in ('train', 'val', 'test'):
        errors.append('split missing')
    try:
        path = image_path(row['relative_path'])
        if sha(path) != row.get('image_sha256'):
            errors.append('image changed')
        from PIL import Image
        with Image.open(path) as im:
            w, h = im.size
        for key in POINTS:
            point = row['points'][key]
            visibility = point['visibility']
            xy = point['xy']
            if visibility not in VISIBILITY:
                errors.append(key + ': invalid visibility')
            elif visibility == 'visible':
                if xy is None or len(xy) != 2 or not (0 <= xy[0] < w and 0 <= xy[1] < h):
                    errors.append(key + ': invalid center')
            elif xy is not None:
                errors.append(key + ': hidden center must be null')
        if not any(row['points'][k]['visibility'] == 'visible' for k in POINTS):
            errors.append('no visible targets')
        for eye in ('od', 'os'):
            if row['points'][eye + '_reflex']['visibility'] == 'visible' and row['reflex_status'][eye] != 'identified':
                errors.append(eye + ': primary light reflex not identified')
    except (KeyError, TypeError, ValueError, OSError) as exc:
        errors.append(str(exc))
    return errors


def readiness(log=LOG):
    rows, excluded = [], {}
    for path, row in latest(log).items():
        errors = check_record(row)
        if errors:
            excluded[path] = errors
        else:
            rows.append(row)
    subjects, hashes, errors = {}, {}, []
    if any(row.get('subject_identity_status') in ('pending_confirmation', 'image_ids_not_subject_ids') for row in rows):
        errors.append('Subject IDs require confirmation as real-person groups before training')
    for row in rows:
        for identity, registry in ((row['subject_id'], subjects), (row['image_sha256'], hashes)):
            if identity in registry and registry[identity] != row['split']:
                errors.append('subject or identical image crosses splits: ' + identity)
            registry[identity] = row['split']
    counts = {split: sum(r['split'] == split for r in rows) for split in ('train', 'val', 'test')}
    if len(rows) < 20:
        errors.append('Initial protocol review gate requires at least 20 accepted images')
    for split, count in counts.items():
        if not count:
            errors.append('no reviewed images in ' + split)
    return rows, {'ready': not errors, 'accepted_images': len(rows), 'subjects': len(subjects),
                  'split_images': counts, 'excluded': excluded, 'blockers': sorted(set(errors))}
