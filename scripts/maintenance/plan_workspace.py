"""Inventory a one-time workspace migration; --verify checks every moved file."""
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
AUDIT = ROOT / 'audits/workspace_structure_20261122'
EXCLUDED = {'.venv', '.venv312', 'venv', '.git'}
CACHE_NAMES = {'__pycache__', '.pytest_cache', '.pytest_tmp_full_fixation'}
MOVES = [
    ('ai/hirschberg/datasets', 'data/raw', True),
    ('clear_images_20261010_strict', 'data/curated/clear_images_20261010_strict', True),
    ('image_for_train', 'data/incoming/image_for_train', True),
    ('processed', 'data/processed', True),
    ('hirschberg_review_all_v1', 'data/reviews/hirschberg_review_all_v1', True),
    ('real_landmark_review_20261011_v1', 'data/reviews/real_landmark_review_20261011_v1', True),
    ('real_screening_experiments', 'artifacts/screening_uploads', True),
    ('screening_comparison_clear_images_20261011_v1', 'reports/screening_comparison_clear_images_20261011_v1', True),
    ('test_result_clear_images_20261010_strict', 'reports/test_result_clear_images_20261010_strict', True),
    ('ai/hirschberg/source_snapshot', 'archive/source_snapshots/hirschberg', True),
    ('ai/hirschberg/docs', 'archive/reference_copies/hirschberg/docs', True),
    ('ai/hirschberg/reports', 'archive/reference_copies/hirschberg/reports', True),
    ('ai/hirschberg/processed', 'archive/reference_copies/hirschberg/processed', True),
    ('data_after_review163_all618_v1.zip', 'archive/packages/data_after_review163_all618_v1.zip', False),
    ('real_screening_experiments_protected_before.json', 'audits/screening_integrity/real_screening_experiments_protected_before.json', False),
    ('real_screening_experiments_protected_after.json', 'audits/screening_integrity/real_screening_experiments_protected_after.json', False),
]


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def files(path):
    if path.is_file():
        yield path
        return
    for base, directories, names in os.walk(path, followlinks=False):
        parent = Path(base)
        directories[:] = [d for d in directories if d not in EXCLUDED | CACHE_NAMES
                          and not (parent / d).is_symlink() and not (parent / d).is_junction()]
        for name in names:
            yield parent / name


def write(name, value):
    (AUDIT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def verify():
    plan = json.loads((AUDIT / 'plan.json').read_text(encoding='utf-8'))
    errors = []
    checked = 0
    intentionally_retired = 0
    retirement_file = ROOT / 'audits/obsolete_cleanup_20261122/deleted.json'
    retirements = {}
    if retirement_file.exists():
        retirements = {e['path']: e for e in json.loads(retirement_file.read_text(encoding='utf-8-sig'))}
    aliases_retired_file = ROOT / 'audits/layout_v2_602020_20261122/aliases_removed.json'
    aliases_retired = {}
    if aliases_retired_file.exists():
        aliases_retired = {e['source']: e['canonical'] for e in json.loads(aliases_retired_file.read_text(encoding='utf-8-sig'))}
    for move in plan['moves']:
        destination = ROOT / move['destination']
        original = ROOT / move['source']
        if (move['compatibility_link'] and aliases_retired.get(move['source']) != move['destination']
                and (not original.is_junction() or original.resolve() != destination.resolve())):
            errors.append(f"Invalid compatibility link: {move['source']}")
        for entry in move['files']:
            path = destination / entry['relative'] if destination.is_dir() else destination
            retirement = retirements.get(path.relative_to(ROOT).as_posix())
            if not path.exists() and retirement and retirement['sha256'] == entry['sha256']:
                intentionally_retired += 1
                continue
            if not path.is_file() or digest(path) != entry['sha256']:
                errors.append(str(path.relative_to(ROOT)))
            checked += 1
    for entry in plan['duplicates']:
        copy, canonical = ROOT / entry['copy'], ROOT / entry['canonical']
        alias_parent = str(Path(entry['copy']).parent).replace('\\', '/')
        alias_retired = aliases_retired.get(alias_parent)
        if alias_retired and canonical.parent == ROOT / alias_retired and digest(canonical) == entry['sha256']:
            continue
        if not copy.is_file() or copy.resolve() != canonical.resolve() or digest(canonical) != entry['sha256']:
            errors.append(entry['copy'])
    result = {'moved_files_checked': checked, 'intentionally_retired_files': intentionally_retired, 'errors': errors,
              'duplicate_bytes_removed': sum(e['bytes'] for e in plan['duplicates']),
              'cache_bytes_removed': sum(e['bytes'] for e in plan['caches'])}
    write('verification.json', result)
    print(json.dumps(result, indent=2))
    if errors:
        raise SystemExit(1)


def main():
    if '--verify' in sys.argv:
        verify()
        return
    AUDIT.mkdir(parents=True, exist_ok=True)
    if (AUDIT / 'plan.json').exists():
        raise SystemExit('Existing migration plan; refusing to overwrite.')
    moves = []
    for source, destination, link in MOVES:
        path = ROOT / source
        if not path.exists() or path.is_junction() or (ROOT / destination).exists():
            raise ValueError(f'Unexpected source/destination: {source} -> {destination}')
        entries = [{'relative': str(p.relative_to(path)).replace('\\', '/') if path.is_dir() else '.',
                    'bytes': p.stat().st_size, 'sha256': digest(p)} for p in files(path)]
        moves.append({'source': source, 'destination': destination, 'compatibility_link': link, 'files': entries})
    ledger = json.loads((ROOT / 'ai/copy_inventory.json').read_text(encoding='utf-8-sig'))
    duplicates = []
    for entry in ledger['files']:
        if not entry['copy'].startswith('ai/hirschberg/models/'):
            continue
        canonical, copy = ROOT / entry['source'], ROOT / entry['copy']
        if canonical.is_file() and copy.is_file():
            sha = digest(canonical)
            if digest(copy) == sha == entry['sha256']:
                duplicates.append({'canonical': entry['source'], 'copy': entry['copy'], 'sha256': sha,
                                   'bytes': copy.stat().st_size})
    caches = []
    for base, directories, names in os.walk(ROOT, followlinks=False):
        parent = Path(base)
        for name in list(directories):
            path = parent / name
            if name in EXCLUDED or path.is_junction() or path.is_symlink():
                directories.remove(name)
            elif name in CACHE_NAMES:
                contents = [p for p in path.rglob('*') if p.is_file()]
                caches.append({'path': path.relative_to(ROOT).as_posix(), 'files': len(contents),
                               'bytes': sum(p.stat().st_size for p in contents)})
                directories.remove(name)
    aliases = [{'source': 'ai/hirschberg/models/candidates', 'destination': 'app/models/research'},
               {'source': 'ai/hirschberg/models/representation', 'destination': 'app/models'}]
    write('plan.json', {'moves': moves, 'duplicates': duplicates, 'caches': caches, 'model_aliases': aliases,
                        'retained': ['Python environments', 'unique data and annotations', 'unique checkpoints',
                                     'historical snapshots/reports', 'unverified ZIP archive']})
    print(json.dumps({'moves': len(moves), 'files_to_verify': sum(len(m['files']) for m in moves),
                      'verified_model_duplicates': len(duplicates), 'cache_directories': len(caches),
                      'bytes_to_remove': sum(x['bytes'] for x in duplicates + caches)}, indent=2))


if __name__ == '__main__':
    main()
