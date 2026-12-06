"""Verify deletion ledger and every retained guard from the obsolete-file audit."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
AUDIT = ROOT / 'audits/obsolete_cleanup_20261122'


def main():
    plan = json.loads((AUDIT / 'plan.json').read_text(encoding='utf-8'))
    deleted = json.loads((AUDIT / 'deleted.json').read_text(encoding='utf-8-sig'))
    errors = []
    if {e['path'] for e in deleted} != {e['path'] for e in plan['delete_files']}:
        errors.append('Incomplete deletion ledger')
    for entry in deleted:
        if (ROOT / entry['path']).exists():
            errors.append('Still exists: ' + entry['path'])
    for relative, expected in plan['retained_guards'].items():
        path = ROOT / relative
        if not path.is_file():
            errors.append('Missing protected file: ' + relative)
            continue
        with path.open('rb') as stream:
            actual = hashlib.file_digest(stream, 'sha256').hexdigest()
        if actual != expected['sha256']:
            errors.append('Protected file changed: ' + relative)
    result = {'deleted_files': len(deleted), 'bytes_removed': sum(e['bytes'] for e in deleted),
              'retained_files_verified': len(plan['retained_guards']), 'errors': errors}
    (AUDIT / 'verification.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
