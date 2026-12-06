"""Create lossless ROI copies and a separate localization-only training manifest."""
import argparse
import copy
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.workspace_paths import resolve_workspace_path
from research.hirschberg_localization.data import ROOT, latest, image_path, sha, readiness
from research.hirschberg_localization.eye_crops import crop_conflicts
from scripts.hirschberg_review_tool import annotation_errors


def roi_record(row, relative, digest):
    result = copy.deepcopy(row)
    x, y, _, _ = row['eye_roi_source_xyxy']
    for point in result['points'].values():
        if point['xy'] is not None:
            point['xy'] = [point['xy'][0]-x, point['xy'][1]-y]
    result['iris_endpoints'] = {k: [p[0]-x, p[1]-y] if p is not None else None
                               for k, p in row.get('iris_endpoints', {}).items()}
    result.update(relative_path=relative, image_sha256=digest, split='train',
                  subject_id='cropped_img:'+row['subject_id'], local_subject_id=row['subject_id'],
                  class_label=None, class_label_status='unknown',
                  training_eligible=True, dataset_status='localization_only',
                  subject_identity_status='owner_confirmed_distinct_within_batch',
                  source_relative_path=row['relative_path'], source_image_sha256=row['image_sha256'],
                  source_coordinate_offset_xy=[x, y], source_eye_roi_xyxy=row['eye_roi_source_xyxy'],
                  coordinate_space='stored_source_pixels')
    result.pop('eye_roi_source_xyxy', None)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--owner-confirmed-distinct-25', action='store_true', required=True)
    parser.add_argument('--owner-confirmed-centers', action='store_true', required=True)
    args = parser.parse_args()
    args.output = args.output.resolve()
    if not args.output.is_relative_to(ROOT) or args.output.exists():
        parser.error('Output must be a new folder inside this workspace')
    from PIL import Image
    source_log = resolve_workspace_path(ROOT/'data/processed/cropped_img_localization_reviews_v1.jsonl')
    base_log = resolve_workspace_path(ROOT/'data/processed/hirschberg_localization_split_verified_v1.jsonl')
    new_rows = list(latest(source_log).values())
    if len(new_rows) != 25 or len({r['subject_id'] for r in new_rows}) != 25:
        parser.error('Expected confirmed 25-image, 25-identity batch')
    base_rows, gate = readiness(base_log)
    if not gate['ready']:
        parser.error(json.dumps(gate))
    original_source_hash = sha(source_log)
    prepared = []
    for row in new_rows:
        errors = annotation_errors(row, pending=True)
        if errors:
            parser.error(json.dumps({'image': row['relative_path'], 'errors': errors}))
        with Image.open(image_path(row['relative_path'])) as image:
            bbox = row['eye_roi_source_xyxy']
            if not all(isinstance(v, int) for v in bbox) or not (0 <= bbox[0] < bbox[2] <= image.width and 0 <= bbox[1] < bbox[3] <= image.height):
                parser.error('Invalid ROI bounds')
            roi = image.convert('RGB').crop(bbox)
        temporary = roi_record(row, row['relative_path'], row['image_sha256'])
        if crop_conflicts(temporary, roi):
            parser.error('Anatomical eye-half conflict: '+row['relative_path'])
        prepared.append((row, roi))
    args.output.mkdir(parents=True)
    derived = []
    for row, roi in prepared:
        path = args.output/(image_path(row['relative_path']).stem+'.png')
        roi.save(path, format='PNG')
        derived.append(roi_record(row, path.relative_to(ROOT).as_posix(), sha(path)))
    manifest = args.output/'reviews.jsonl'
    with manifest.open('x', encoding='utf-8') as handle:
        for row in base_rows+derived:
            handle.write(json.dumps(row, ensure_ascii=False)+'\n')
    _, combined_gate = readiness(manifest)
    if not combined_gate['ready']:
        raise ValueError(combined_gate)
    assert [r for r in base_rows if r['split']!='train'] == [r for r in latest(manifest).values() if r['split']!='train']
    assert sha(source_log) == original_source_hash
    report = {'localization_only': True, 'additional_train_images': len(derived),
              'combined_gate': combined_gate, 'source_reviews_sha256': original_source_hash,
              'base_reviews_sha256': sha(base_log), 'manifest_sha256': sha(manifest),
              'original_annotations_modified': False, 'original_images_modified': False,
              'val_test_unchanged': True, 'new_disease_labels_inferred': False,
              'owner_confirmed_centers': True, 'new_iris_scales_available': False,
              'note': 'Additional images already inspected in a development baseline; all are train-only. ROI pixel copies retain source offsets and hashes. Unknown disease labels must not be used for classifier training.'}
    (args.output/'preparation.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
