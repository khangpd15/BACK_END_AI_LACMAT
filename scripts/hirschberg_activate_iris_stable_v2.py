"""Activate frozen iris proposals for manual review; never write human labels."""
import copy
import json
import math
import sys
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from app.workspace_paths import resolve_workspace_path
from hirschberg_all_image_review import ROOT, digest, read_jsonl, write_json


def main():
    out = resolve_workspace_path(ROOT / 'data/reviews/hirschberg_review_all_v1')
    run = resolve_workspace_path(ROOT / 'research/hirschberg_localization/runs/iris_center_width_tightcrop_stable_v2')
    destination = out / 'proposals_pupil_reflex_iris_stable_v2.jsonl'
    report_path = out / 'iris_stable_v2_activation.json'
    assert not destination.exists() and not report_path.exists(), 'Activation already exists; do not overwrite.'
    completion = json.loads((run / 'completion.json').read_text(encoding='utf-8'))
    source = run / 'offline_proposals.jsonl'
    assert digest(source) == completion['offline_proposals_sha256']
    assert digest(run / 'final.pt') == completion['checkpoint_sha256']
    pointer = out / 'active_proposals.json'
    old_pointer = json.loads(pointer.read_text(encoding='utf-8'))
    baseline = {r['image_id']: r for r in read_jsonl(resolve_workspace_path(ROOT / old_pointer['path']))}
    reviews = {r['image_id']: r for r in read_jsonl(out / 'reviews.jsonl')}
    reviewed = {key for key, r in reviews.items() if r.get('decision') == 'reviewed'}
    manifest = {r['image_id']: r for r in json.loads((out / 'manifest.json').read_text(encoding='utf-8'))['items']}
    rows = read_jsonl(source)
    assert len(rows) == 518 and len({r['image_id'] for r in rows}) == 518
    assert {r['image_id'] for r in rows} == set(manifest) - reviewed, 'Review pool changed; audit first.'
    protected_paths = json.loads((run / 'protected_before.json').read_text(encoding='utf-8'))
    protected_paths.pop(str(pointer.relative_to(ROOT)).replace('\\', '/'), None)
    protected_paths.pop(str(pointer.relative_to(ROOT)), None)
    for path in (out / 'reviews.jsonl', out / 'reviews.latest.json', out / 'reviewed_candidates.jsonl', source, run / 'final.pt'):
        if path.exists(): protected_paths[str(path.relative_to(ROOT))] = digest(path)
    before = {p: digest(resolve_workspace_path(ROOT / p)) for p in protected_paths}
    counts = Counter()
    for row in rows:
        key = row['image_id']
        for side in ('image_left', 'image_right'):
            eye = row[side]
            assert all(eye.get(k) == baseline[key][side].get(k) for k in ('pupil', 'reflex'))
            geometry = eye['iris_pilot_geometry']
            edges = geometry.get('edges')
            eye['previous_detector_iris_geometry'] = {k: copy.deepcopy(eye.get(k)) for k in ('iris_left', 'iris_right', 'iris_center', 'iris_top', 'iris_bottom', 'iris_source', 'iris_method')}
            if edges is not None:
                assert len(edges) == 2 and all(len(p) == 2 for p in edges)
                w, h = manifest[key]['width'], manifest[key]['height']
                assert all(math.isfinite(v) for p in edges for v in p)
                assert all(0 <= p[0] < w and 0 <= p[1] < h for p in edges)
                left, right = sorted(edges, key=lambda p: p[0])
                assert math.dist(left, right) > 0
                eye.update(iris_left=left, iris_right=right,
                           iris_center=[(left[0]+right[0])/2, (left[1]+right[1])/2],
                           iris_top=None, iris_bottom=None, iris_diameter_px=math.dist(left, right),
                           iris_source='CNN_center_width_stable_v2', iris_method='iris_center_width_tilt_groupnorm_v2',
                           iris_center_source='iris_edge_midpoint_not_pupil', iris_status='CNN_IRIS_PROPOSAL_REQUIRES_REVIEW')
                counts['pilot_iris_eyes'] += 1
            else:
                counts['fallback_detector_eyes' if eye.get('iris_left') and eye.get('iris_right') else 'iris_unavailable_eyes'] += 1
                eye['iris_source'] = 'existing_detector_fallback' if eye.get('iris_left') and eye.get('iris_right') else 'unavailable'
            eye['iris_scale_valid'] = False
            eye['requires_human_review'] = True
        row.update(method='CNN_pupil_reflex + iris_center_width_stable_v2 (manual-review proposals)',
                   iris_checkpoint_sha256=completion['checkpoint_sha256'],
                   pupil_reflex_checkpoint_sha256=row['checkpoint_sha256'],
                   automatically_accepted=False, requires_human_review=True,
                   proposal_warning='Pupil/reflex CNN + iris pilot mới: chỉ là proposal, cần sửa và xác nhận tay. Iris thiếu ROI dùng detector cũ nếu có; không phải nhãn chuẩn hay chẩn đoán.')
    destination.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')
    new_pointer = dict(path=str(destination.relative_to(ROOT)), sha256=digest(destination),
                       checkpoint_sha256=old_pointer['checkpoint_sha256'],
                       iris_checkpoint_sha256=completion['checkpoint_sha256'],
                       role='CNN_pupil_reflex_and_stable_v2_iris_manual_review',
                       reviewed_images_overridden=False, automatically_accepted=False)
    after = {p: digest(resolve_workspace_path(ROOT / p)) for p in before}
    assert after == before, 'Protected files changed; pointer not activated.'
    write_json(out / 'iris_stable_v2_protected_before.json', before)
    write_json(out / 'iris_stable_v2_protected_after.json', after)
    write_json(out / 'active_proposals_before_iris_stable_v2.json', old_pointer)
    temporary = out / 'active_proposals.iris_stable_v2.tmp'
    write_json(temporary, new_pointer)
    temporary.replace(pointer)
    with urllib.request.urlopen('http://127.0.0.1:8773/api/items') as response:
        items = json.load(response)['items']
    assert sum(bool(r['reviewed']) for r in items) == len(reviewed)
    for row in rows:
        with urllib.request.urlopen('http://127.0.0.1:8773/api/item?id=' + row['image_id']) as response:
            served = json.load(response)
        assert served['proposal'] == row
    final_hashes = {p: digest(resolve_workspace_path(ROOT / p)) for p in before}
    assert final_hashes == before
    write_json(out / 'iris_stable_v2_protected_after.json', final_hashes)
    report = dict(activated_at=datetime.now(timezone.utc).isoformat(), images=len(rows),
                  reviewed_images_preserved=len(reviewed), draft_images_preserved=sum(r.get('decision') != 'reviewed' for r in reviews.values()),
                  counts=dict(counts), protected_files=len(before), protected_changes=[],
                  proposal_path=new_pointer['path'], proposal_sha256=new_pointer['sha256'],
                  source_sha256=digest(source), iris_checkpoint_sha256=completion['checkpoint_sha256'],
                  pupil_reflex_unchanged=True, human_review_files_unchanged=True,
                  api_proposals_verified=len(rows), independent_accuracy_claim=False,
                  training_performed=False, original_models_promoted=False, active_pointer=new_pointer)
    write_json(report_path, report)
    print(json.dumps(report))


if __name__ == '__main__':
    main()
