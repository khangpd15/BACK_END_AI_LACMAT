"""Validate pupil/reflex corrections without modifying AI results or training labels."""
import math
import hashlib
import json
import uuid
from datetime import datetime, timezone


def save_review(store, payload):
    key = payload.get('case_id', '')
    if not isinstance(key, str) or len(key) != 32 or any(c not in '0123456789abcdef' for c in key):
        raise ValueError('Case ID không hợp lệ.')
    source = store / key / 'result.json'
    raw = source.read_bytes()
    result = json.loads(raw)
    if result['case_id'] != key:
        raise ValueError('Case ID không khớp hồ sơ.')
    review = validate_review(result, payload)
    review.update(review_id=uuid.uuid4().hex, timestamp_utc=datetime.now(timezone.utc).isoformat(),
                  result_sha256=hashlib.sha256(raw).hexdigest())
    review_folder = review['landmark_reviewed'] + '_reviews'
    destination = store / key / review_folder
    destination.mkdir(exist_ok=True)
    target = destination / (review['review_id'] + '.json')
    with target.open('x', encoding='utf-8') as stream:
        json.dump(review, stream, ensure_ascii=False, indent=2)
    return {'saved': True, 'review_id': review['review_id'],
            'url': f'/results/{key}/{review_folder}/{target.name}'}


def validate_review(result, payload):
    landmark = payload.get('landmark', 'reflex')
    if landmark not in ('pupil', 'reflex', 'iris_left', 'iris_right', 'iris_top', 'iris_bottom'):
        raise ValueError('Landmark không được hỗ trợ.')
    reviewer = str(payload.get('reviewer', '')).strip()
    if not reviewer or len(reviewer) > 100:
        raise ValueError('Nhập tên người review (tối đa 100 ký tự).')
    eyes = {}
    for side in ('image_left', 'image_right'):
        item = payload.get('eyes', {}).get(side, {})
        visibility = item.get('visibility')
        if visibility not in ('visible', 'occluded', 'not_visible'):
            raise ValueError('Xác nhận visibility cho cả hai mắt.')
        point = item.get(landmark)
        if visibility == 'visible':
            if landmark == 'reflex' and item.get('main_light_confirmed') is not True:
                raise ValueError('Xác nhận reflex của nguồn sáng chính; nếu không rõ, chưa lưu là visible.')
            if not isinstance(point, list) or len(point) != 2 or any(isinstance(v, bool) or not isinstance(v, (float, int)) or not math.isfinite(v) for v in point):
                raise ValueError(f'Chấm tâm {landmark} cho mắt visible.')
            box = result.get('eyes', {}).get(side, {}).get('bbox')
            if not box or not (box[0] <= point[0] < box[2] and box[1] <= point[1] < box[3]):
                raise ValueError(f'Tâm {landmark} phải nằm trong crop gốc của mắt.')
        else:
            point = None
        source_eye = result.get('eyes', {}).get(side, {})
        ai_point = source_eye.get(landmark)
        if landmark in ('iris_left', 'iris_right'):
            edges = source_eye.get('iris_edges')
            if edges: ai_point = edges[0 if landmark == 'iris_left' else 1]
        eyes[side] = {landmark: point, 'visibility': visibility,
                      'ai_' + landmark: ai_point}
        if landmark == 'reflex':
            eyes[side]['main_light_confirmed'] = visibility == 'visible'
        else:
            eyes[side]['reflex_context_readonly'] = result.get('eyes', {}).get(side, {}).get('reflex')
    notes = str(payload.get('notes', '')).strip()
    if len(notes) > 2000:
        raise ValueError('Ghi chú tối đa 2000 ký tự.')
    return {'case_id': result['case_id'], 'source_sha256': result['source_sha256'], 'landmark_reviewed': landmark,
            'coordinate_space': result['coordinate_space'], 'reviewer': reviewer,
            'notes': notes, 'eyes': eyes, 'training_eligible': False,
            'review_exposure': 'AI proposal visible; not blinded', 'clinical_diagnosis': None}
