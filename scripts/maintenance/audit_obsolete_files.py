"""Prepare evidence for retiring obsolete outputs; never delete source datasets."""
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[2]
AUDIT = ROOT / 'audits/obsolete_cleanup_20261122'
SKIP = {'.venv', '.venv312', 'venv', '.git', '__pycache__', '.pytest_cache'}


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def walk(path):
    for base, dirs, names in os.walk(path, followlinks=False):
        parent = Path(base)
        dirs[:] = [d for d in dirs if d not in SKIP and not (parent / d).is_junction()
                   and not (parent / d).is_symlink()]
        for name in names:
            yield parent / name


def write(name, value):
    (AUDIT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def main():
    AUDIT.mkdir(parents=True, exist_ok=True)
    if (AUDIT / 'plan.json').exists():
        raise SystemExit('Plan exists; refusing to overwrite evidence.')
    deletions = {}
    retained = []
    guards = {}

    def protect(path):
        path = path.resolve()
        guards[path.relative_to(ROOT).as_posix()] = {'sha256': sha(path), 'bytes': path.stat().st_size}

    def retire(path, reason, replacement=None):
        path = path.resolve()
        if not path.is_relative_to(ROOT):
            raise ValueError(path)
        relative = path.relative_to(ROOT).as_posix()
        if relative in guards:
            raise ValueError(f'Refusing to retire protected file: {relative}')
        entry = {'path': relative, 'bytes': path.stat().st_size, 'sha256': sha(path), 'reason': reason}
        if replacement is not None:
            replacement = replacement.resolve()
            entry['replacement'] = replacement.relative_to(ROOT).as_posix()
            protect(replacement)
        deletions[relative] = entry

    # All current datasets, annotations, uploads and app artifacts are protected.
    for directory in ('data', 'artifacts/screening_uploads', 'app/models'):
        for path in walk(ROOT / directory):
            protect(path)

    # Source/copy ledger identifies exact redundant historical copies, not filenames alone.
    ledger = json.loads((ROOT / 'ai/copy_inventory.json').read_text(encoding='utf-8-sig'))
    for entry in ledger['files']:
        original, copy = ROOT / entry['source'], ROOT / entry['copy']
        if not original.is_file() or not copy.is_file():
            continue
        original, copy = original.resolve(), copy.resolve()
        if not copy.is_relative_to(ROOT / 'archive/reference_copies'):
            continue
        if original == copy:
            continue
        if sha(original) == sha(copy) == entry['sha256']:
            retire(copy, 'Historical reference copy; byte-identical canonical file retained', original)

    # Superseded diagnostic v1: remove only output files identical to authoritative v2.
    old = ROOT / 'research/hirschberg_localization/audits/train_paper_pupil_failure_diagnosis_v1'
    new = old.with_name('train_paper_pupil_failure_diagnosis_v2')
    protect(old / 'SUPERSEDED.md')
    for path in walk(old):
        replacement = new / path.relative_to(old)
        if replacement.is_file() and sha(path) == sha(replacement):
            retire(path, 'SUPERSEDED.md declares v2 authoritative; exact v2 output retained', replacement)

    # Failed candidate is explicitly prohibited from promotion by ABORTED.md.
    failed = ROOT / 'research/hirschberg_localization/runs/pupil_iris_continued_20261015_v1'
    protect(failed / 'ABORTED.md')
    retire(failed / 'iris_four_final.pt', 'ABORTED.md: incorrect horizontal iris target ordering; invalid checkpoint')

    # Non-promoted classifiers on 112 old training images; metadata/reports remain.
    for run in ('screening_regularized_old_20261030_v1', 'screening_continue_review_20261030_v1'):
        directory = ROOT / 'research/hirschberg_localization/runs' / run
        protect(directory / 'REPORT_VI.md')
        retire(directory / 'candidate_final.pt', 'Obsolete non-promoted 112-image classifier; report records failed improvement; current runtime is retained')

    # Intermediate epochs are redundant for the finished 300-epoch experiment.
    run = ROOT / 'research/hirschberg_localization/runs/cv_visibility_prior_20261030_v1/boundary_classifier_300ep_20261031_v1'
    protect(run / 'candidate_final.pt')
    protect(run / 'epoch_comparison.json')
    for name in ('epoch_030.pt', 'epoch_100.pt', 'epoch_200.pt'):
        retire(run / name, 'Intermediate training checkpoint; final epoch300 and comparison metrics retained')

    # Do not retire anything referenced by live Python entry points/core modules/tests.
    active_text = '\n'.join(path.read_text(encoding='utf-8-sig', errors='replace')
                            for folder in ('scripts', 'app', 'cv', 'tests')
                            for path in walk(ROOT / folder)
                            if path.suffix == '.py' and 'maintenance' not in path.parts)
    for entry in list(deletions.values()):
        if entry['path'].startswith('research/'):
            run_name = Path(entry['path']).parts[3]
            if run_name in active_text:
                retained.append({'path': entry['path'], 'reason': 'Referenced by active Python code'})
                del deletions[entry['path']]

    # The 618-image ZIP is a generated inference export, not a distinct training dataset.
    # Remove it only if every embedded original image survives byte-for-byte outside the archive.
    package = ROOT / 'archive/packages/data_after_review163_all618_v1.zip'
    images = {}
    for directory in ('data', 'artifacts/screening_uploads'):
        for path in walk(ROOT / directory):
            if path.suffix.lower() in {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}:
                images.setdefault(sha(path), path)
    zip_evidence = []
    with zipfile.ZipFile(package) as zipped:
        originals = [n for n in zipped.namelist() if '/00_original.' in n]
        for name in originals:
            with zipped.open(name) as stream:
                digest = hashlib.file_digest(stream, 'sha256').hexdigest()
            match = images.get(digest)
            zip_evidence.append({'entry': name, 'sha256': digest,
                                 'retained_original': match.relative_to(ROOT).as_posix() if match else None})
        missing = [entry for entry in zip_evidence if entry['retained_original'] is None]
        if originals and not missing:
            metadata = AUDIT / 'retired_export_metadata'
            metadata.mkdir(exist_ok=True)
            # Preserve all JSON evidence, including per-image predictions and transforms.
            for name in zipped.namelist():
                if name.endswith('.json') or name.endswith('/README.md'):
                    relative = Path(*name.split('/')[1:])
                    target = (metadata / relative).resolve()
                    if not target.is_relative_to(metadata.resolve()):
                        raise ValueError('Unsafe ZIP member')
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(zipped.read(name))
                    protect(target)
            retire(package, f'Obsolete 20261009 inference visualization export; all {len(originals)} original images retained with identical SHA-256; JSON metadata retained in audit')
        else:
            retained.append({'path': package.relative_to(ROOT).as_posix(),
                             'reason': f'{len(missing)}/{len(originals)} originals not verified outside ZIP'})
    write('zip_originals.json', zip_evidence)
    # Guard retained checkpoints, including the web runtime and newer matched bundle.
    for path in walk(ROOT / 'research'):
        if path.suffix.lower() in {'.pt', '.pth', '.onnx', '.joblib'}:
            if path.relative_to(ROOT).as_posix() not in deletions:
                protect(path)
    write('plan.json', {'delete_files': list(deletions.values()), 'retained_guards': guards,
                        'retained_uncertain': retained, 'source_datasets_deleted': False,
                        'basis': 'Explicit obsolete/failed status or exact SHA-256 duplicate; not filesystem age'})
    print(json.dumps({'delete_files': len(deletions), 'bytes': sum(e['bytes'] for e in deletions.values()),
                      'protected_files': len(guards), 'zip_originals': len(zip_evidence),
                      'zip_originals_missing': len(missing), 'retained_uncertain_count': len(retained)}, indent=2))


if __name__ == '__main__':
    main()
