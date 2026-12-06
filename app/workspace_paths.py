"""Canonical paths, including read compatibility for immutable historical manifests."""
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[1]
LEGACY_ROOTS = ('D:/REMICARE-STRABISMUS-AI', 'D:/REMICARE-STRABISMUS-AI-HIRSCHBERG')
PATH_RELOCATIONS = {
    'ai/hirschberg/models/representation': 'app/models',
    'ai/hirschberg/models/candidates': 'app/models/research',
    'ai/hirschberg/source_snapshot': 'archive/source_snapshots/hirschberg',
    'ai/hirschberg/processed': 'archive/reference_copies/hirschberg/processed',
    'ai/hirschberg/reports': 'archive/reference_copies/hirschberg/reports',
    'ai/hirschberg/docs': 'archive/reference_copies/hirschberg/docs',
    'ai/hirschberg/datasets': 'data/raw',
    'ai': 'archive/provenance/ai',
    'harschberg_data_detect': 'data/raw/harschberg_data_detect',
    'dataset_by_pedseye_manifest': 'data/raw/dataset_by_pedseye_manifest',
    'clear_images_20261010_strict': 'data/curated/clear_images_20261010_strict',
    'image_for_train': 'data/incoming/image_for_train',
    'hirschberg_review_all_v1': 'data/reviews/hirschberg_review_all_v1',
    'real_landmark_review_20261011_v1': 'data/reviews/real_landmark_review_20261011_v1',
    'real_screening_experiments': 'artifacts/screening_uploads',
    'processed': 'data/processed',
    'screening_comparison_clear_images_20261011_v1': 'reports/screening_comparison_clear_images_20261011_v1',
    'test_result_clear_images_20261010_strict': 'reports/test_result_clear_images_20261010_strict',
    'models/candidates': 'app/models/research',
}


def canonical_relative(value):
    text = str(value).replace('\\', '/').removeprefix('./')
    for old, new in sorted(PATH_RELOCATIONS.items(), key=lambda pair: -len(pair[0])):
        if text == old or text.startswith(old + '/'):
            return new + text[len(old):]
    return text


def resolve_workspace_path(value):
    """Map known old workspace paths without changing stored metadata or global Path behavior.

    Paths outside this workspace are left alone (for CLI inputs and test fixtures).
    Callers that require containment must still validate the returned resolved path.
    """
    text = str(value).replace('\\', '/')
    roots = (WORKSPACE.as_posix(),) + LEGACY_ROOTS
    for root in roots:
        if text.casefold() == root.casefold():
            return WORKSPACE
        if text.casefold().startswith(root.casefold() + '/'):
            return WORKSPACE / canonical_relative(text[len(root) + 1:])
    path = Path(text)
    if path.is_absolute():
        return path
    return WORKSPACE / canonical_relative(text)
