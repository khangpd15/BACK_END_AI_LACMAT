"""Migrate live ROOT / path expressions, preserving immutable snapshots and logs."""
import ast
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from app.workspace_paths import canonical_relative

AUDIT = ROOT / 'audits/layout_v2_602020_20261122'
BACKUP = ROOT / 'archive/source_snapshots/layout_before_v2_20261122'


def root_chain(node):
    while isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        node = node.left
    return isinstance(node, ast.Name) and node.id in {'ROOT', 'PROJECT_ROOT'}


def migrate(path):
    text = path.read_text(encoding='utf-8-sig')
    tree = ast.parse(text)
    parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
    lines = text.splitlines(keepends=True)
    starts = [0]
    for line in lines:
        starts.append(starts[-1] + len(line))

    def pos(line, column):
        # AST columns count UTF-8 bytes, not Unicode characters.
        return starts[line - 1] + len(lines[line - 1].encode('utf-8')[:column].decode('utf-8'))

    replacements = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.BinOp) or not isinstance(node.op, ast.Div) or not root_chain(node):
            continue
        parent = parents.get(node)
        if isinstance(parent, ast.BinOp) and isinstance(parent.op, ast.Div) and parent.left is node:
            continue
        start, end = pos(node.lineno, node.col_offset), pos(node.end_lineno, node.end_col_offset)
        expression = text[start:end]
        # Rewrite literal path prefixes when possible; dynamic historical paths use the resolver.
        inner = []
        for child in ast.walk(node):
            child_parent = parents.get(child)
            if (isinstance(child, ast.Constant) and isinstance(child.value, str)
                    and isinstance(child_parent, ast.BinOp) and child_parent.right is child
                    and isinstance(child_parent.left, ast.Name)
                    and child_parent.left.id in {'ROOT', 'PROJECT_ROOT'}):
                canonical = canonical_relative(child.value)
                if canonical != child.value.replace('\\', '/'):
                    a, b = pos(child.lineno, child.col_offset) - start, pos(child.end_lineno, child.end_col_offset) - start
                    inner.append((a, b, repr(canonical)))
        for a, b, value in sorted(inner, reverse=True):
            expression = expression[:a] + value + expression[b:]
        replacements.append((start, end, f'resolve_workspace_path({expression})'))
    if not replacements:
        return None
    for start, end, value in sorted(replacements, reverse=True):
        text = text[:start] + value + text[end:]
    # Insert after the top-level statement ensuring the project is on sys.path.
    parsed = ast.parse(text)
    insert_line = None
    for node in parsed.body:
        segment = ast.get_source_segment(text, node) or ''
        if 'sys.path.insert' in segment:
            insert_line = node.end_lineno
            break
    if insert_line is None:
        doc_end = parsed.body[0].end_lineno if parsed.body and isinstance(parsed.body[0], ast.Expr) and isinstance(parsed.body[0].value, ast.Constant) and isinstance(parsed.body[0].value.value, str) else 0
        future_ends = [node.end_lineno for node in parsed.body if isinstance(node, ast.ImportFrom) and node.module == '__future__']
        insert_line = max([doc_end] + future_ends)
    lines = text.splitlines(keepends=True)
    lines.insert(insert_line, 'from app.workspace_paths import resolve_workspace_path\n')
    updated = ''.join(lines)
    ast.parse(updated)
    return updated


def main():
    apply = '--apply' in sys.argv
    if apply and (AUDIT / 'source_migration.json').exists():
        raise SystemExit('This source migration was already applied; refusing to repeat.')
    entries = []
    for folder in ('scripts', 'research', 'app', 'cv'):
        for path in (ROOT / folder).rglob('*.py'):
            rel = path.relative_to(ROOT)
            if any(p in {'runs', 'audits', '__pycache__', 'maintenance'} for p in rel.parts) or path.name == 'workspace_paths.py':
                continue
            updated = migrate(path)
            if updated is None:
                continue
            original = path.read_bytes()
            if apply:
                backup = BACKUP / rel
                if backup.exists():
                    raise ValueError(f'Backup exists: {backup}')
                backup.parent.mkdir(parents=True, exist_ok=True)
                backup.write_bytes(original)
                path.write_text(updated, encoding='utf-8')
            entries.append({'path': rel.as_posix(), 'before_sha256': hashlib.sha256(original).hexdigest(),
                            'after_sha256': hashlib.sha256(updated.encode('utf-8')).hexdigest()})
    AUDIT.mkdir(parents=True, exist_ok=True)
    (AUDIT / ('source_migration.json' if apply else 'source_plan.json')).write_text(json.dumps(entries, indent=2), encoding='utf-8')
    print(json.dumps({'files': len(entries), 'applied': apply}))


if __name__ == '__main__':
    main()
