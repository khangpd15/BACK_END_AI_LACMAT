"""Consolidate source images and provide an append-only human annotation workspace.

Grouping uses source-label provenance, never AI classification. Unknown is a
review pool, not a disease class. Originals and historical splits are protected.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import io
import json
import math
import shutil
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import RLock
from pathlib import Path
from urllib.parse import urlparse, parse_qs

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.workspace_paths import resolve_workspace_path
DEFAULT = resolve_workspace_path(ROOT / 'data/reviews/hirschberg_review_all_v1')
GROUPS = ('eso', 'exo', 'normal', 'unknow')
LABEL_MAP = {'esotropia': 'eso', 'exotropia': 'exo', 'normal': 'normal'}
EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff'}
FIELDS = ('pupil', 'reflex', 'iris_center', 'iris_left', 'iris_right', 'iris_top', 'iris_bottom')
SOURCE_ROOTS = ('harschberg_data_detect', 'dataset_by_pedseye_manifest', 'cropped_img',
                'new_data_images_full_face', 'data_test_real', 'data', 'datasets',
                'ai/hirschberg/datasets/harschberg_data_detect',
                'ai/hirschberg/datasets/dataset_by_pedseye_manifest')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''): h.update(block)
    return h.hexdigest()


def write_json(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def read_jsonl(path):
    if not Path(path).exists(): return []
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]


def resolve_review_image(item, workspace=DEFAULT):
    """Recover only byte-identical review copies when a historical path moved."""
    candidates = [resolve_workspace_path(ROOT / p) for p in item['source_paths']]
    candidates += sorted(Path(workspace).glob('*/'+item['image_id']+'__*'))
    for path in candidates:
        if path.is_file() and digest(path) == item['sha256']:
            return path
    raise FileNotFoundError('No byte-identical image for '+item['image_id'])


def inside(path, base=ROOT):
    result = Path(path).resolve()
    if not result.is_relative_to(base.resolve()): raise ValueError('Path outside workspace')
    return result


def old_annotations():
    records = {}
    logs = ('processed/hirschberg_localization_reviews.jsonl',
            'processed/hirschberg_localization_split_verified_v1.jsonl',
            'processed/cropped_img_localization_reviews_v1.jsonl',
            'processed/cropped_img_localization_identity_verified_v1.jsonl',
            'processed/hirschberg_fullface12_localization_reviews_v1.jsonl')
    for log in logs:
        for row in read_jsonl(resolve_workspace_path(ROOT / log)):
            if row.get('relative_path'):
                records[row['relative_path']] = copy.deepcopy(row)
    snapshot = resolve_workspace_path(ROOT / 'research/hirschberg_localization/runs/label_only_seed31415_v1/final_development_snapshot.json')
    if snapshot.exists():
        for row in json.loads(snapshot.read_text(encoding='utf-8')):
            r = copy.deepcopy(row)
            if r.get('source_relative_path'):
                dx, dy = r['source_coordinate_offset_xy']
                for p in r.get('points', {}).values():
                    if p.get('xy') is not None: p['xy'] = [p['xy'][0] + dx, p['xy'][1] + dy]
                for key, xy in r.get('iris_endpoints', {}).items():
                    if xy is not None: r['iris_endpoints'][key] = [xy[0] + dx, xy[1] + dy]
                r['relative_path'] = r['source_relative_path']
                r['image_sha256'] = r['source_image_sha256']
                r['eye_roi_source_xyxy'] = r.get('source_eye_roi_xyxy')
            r['imported_from_frozen_snapshot'] = str(snapshot.relative_to(ROOT))
            records[r['relative_path']] = r
    for log in ('processed/hirschberg_iris_scale_reviews.jsonl', 'processed/hirschberg_iris_scale_added25_reviews_v1.jsonl',
                'processed/hirschberg_iris_scale_pedseye_missing9_v1.jsonl'):
        for r in read_jsonl(resolve_workspace_path(ROOT / log)):
            key = r.get('relative_path')
            if key in records and r.get('image_sha256') == records[key].get('image_sha256'):
                for field in ('iris_endpoints', 'iris_radius_px', 'scale_valid'):
                    if field in r: records[key][field] = r[field]
    return records


def source_label(path, filter_rows):
    rel = path.relative_to(ROOT).as_posix()
    row = filter_rows.get(path.name) if 'harschberg_data_detect' in rel else None
    if row and row.get('source_label') in LABEL_MAP:
        return LABEL_MAP[row['source_label']], 'filter_report.original_source_label', row.get('rejection_reason', '')
    parents = set(path.parts)
    known = {'esotropia_harschberg': 'eso', 'exotropia_harschberg': 'exo', 'normal_harschberg': 'normal',
             'esotropia_patient_before': 'eso', 'exotropia_patient_before': 'exo', 'normal_patient_minifest_after': 'normal'}
    for folder, group in known.items():
        if folder in parents: return group, 'existing_dataset_folder_unverified', ''
    return 'unknow', 'no_confirmed_source_label', ''


def build(out):
    from PIL import Image
    out = inside(out)
    if out.exists(): raise ValueError('Refusing to overwrite review workspace')
    filter_rows = {}
    report = resolve_workspace_path(ROOT / 'data/raw/harschberg_data_detect/report.csv')
    if report.exists():
        filter_rows = {r['filename']: r for r in csv.DictReader(report.open(encoding='utf-8-sig'))}
    metadata = old_annotations()
    by_hash, protected, excluded = {}, {}, []
    for folder in SOURCE_ROOTS:
        for p in sorted((resolve_workspace_path(ROOT / folder)).rglob('*')):
            if not p.is_file() or p.suffix.lower() not in EXTS: continue
            rel = p.relative_to(ROOT).as_posix()
            if any(part.lower() in {'debug', 'overlays', 'reports', 'thumbnails', 'node_modules'} for part in p.parts):
                excluded.append(rel); continue
            sha = digest(p); protected[rel] = sha
            group, provenance, rejected = source_label(p, filter_rows)
            if sha not in by_hash:
                try:
                    with Image.open(p) as im: width, height = im.size
                except Exception:
                    excluded.append(rel); continue
                by_hash[sha] = {'image_id': 'img_' + sha[:16], 'sha256': sha, 'width': width, 'height': height,
                               'source_paths': [], 'source_labels': [], 'old_annotations': [], 'prior_filter_reasons': []}
            item = by_hash[sha]
            item['source_paths'].append(rel)
            item['source_labels'].append({'path': rel, 'group': group, 'provenance': provenance, 'clinician_confirmed': False})
            if rejected: item['prior_filter_reasons'].append(rejected)
            if rel in metadata and metadata[rel].get('image_sha256') == sha:
                item['old_annotations'].append(metadata[rel])
    # Protect original annotations, checkpoints and the previous real-image reports.
    for folder in ('processed', 'app/models', 'ai/hirschberg/models', 'research/hirschberg_localization/runs', 'data_after_test_real'):
        for p in (resolve_workspace_path(ROOT / folder)).rglob('*'):
            if p.is_file() and p.suffix.lower() in {'.jsonl', '.json', '.csv', '.md', '.pt', '.pth', '.onnx', '.joblib', '.png', '.jpg'}:
                protected[p.relative_to(ROOT).as_posix()] = digest(p)
    for group in GROUPS: (out / group).mkdir(parents=True)
    items = []
    for item in by_hash.values():
        labels = {r['group'] for r in item['source_labels'] if r['group'] != 'unknow'}
        item['group'] = next(iter(labels)) if len(labels) == 1 else 'unknow'
        item['source_label_conflict'] = len(labels) > 1
        old = item['old_annotations']
        subjects = {r['subject_id'] for r in old if r.get('subject_id')}
        splits = {r['split'] for r in old if r.get('split')}
        item['subject_id'] = next(iter(subjects)) if len(subjects) == 1 else ''
        item['subject_ids_from_sources'] = sorted(subjects)
        item['split'] = next(iter(splits)) if len(splits) == 1 else ('conflict' if splits else 'pending')
        item['split_provenance'] = [{'path': r['relative_path'], 'split': r.get('split', ''), 'subject_id': r.get('subject_id', '')} for r in old]
        if any(p.startswith('data_test_real/') for p in item['source_paths']): item['holdout_source'] = 'data_test_real'
        elif any(p.startswith('new_data_images_full_face/') for p in item['source_paths']): item['holdout_source'] = 'fullface12_reserved'
        else: item['holdout_source'] = None
        name = item['image_id'] + '__' + Path(item['source_paths'][0]).name
        item['copy_path'] = item['group'] + '/' + name
        src, dst = resolve_workspace_path(ROOT / item['source_paths'][0]), out / item['copy_path']
        shutil.copy2(src, dst)
        if digest(dst) != item['sha256']: raise ValueError('Copy hash mismatch')
        item['label_status'] = 'unlabelled' if item['group'] == 'unknow' else 'source_label_not_clinical_confirmation'
        items.append(item)
    items.sort(key=lambda r: (GROUPS.index(r['group']), r['source_paths'][0]))
    manifest = {'version': 1, 'created_at': datetime.now(timezone.utc).isoformat(), 'source_roots': list(SOURCE_ROOTS),
                'items': items, 'excluded_generated_files': excluded,
                'policy': 'Copies only. Source labels are not confirmed diagnoses. Unknown is not a classifier class. No split assignment or training.'}
    write_json(out / 'manifest.json', manifest)
    write_json(out / 'protected_before.json', protected)
    verify_protected(out)
    summary = {'source_files': sum(len(r['source_paths']) for r in items), 'unique_images': len(items),
               'duplicate_source_copies': sum(len(r['source_paths']) - 1 for r in items),
               'counts': dict(Counter(r['group'] for r in items)), 'split_counts': dict(Counter(r['split'] for r in items)),
               'protected_files': len(protected), 'original_files_changed': 0}
    write_json(out / 'summary.json', summary)
    (out / 'README.md').write_text('# Hirschberg all-image review\n\nFour folders: eso / exo / normal / unknow. Folder names reflect inherited source labels, not proof of clinical diagnosis.\n\n'
        'Exact-byte duplicates are represented once with every source path retained. Debug/overlay images and generated crops are not treated as new source subjects. Difficult/rejected sources are included.\n\n'
        'Previous labels are optional review context, separate from AI proposals. MediaPipe iris center is NEVER a pupil label. Every accepted pupil/reflex requires explicit human confirmation or hidden visibility.\n\n'
        'Review logs are append-only. Prior train/val/test roles remain locked; test, fullface12 and data_test_real cannot be auto-promoted to training. Reviewing historical test labels is additional development exposure; a future independent cohort is needed for independent claims.\n\n'
        'No train is run by this tool. Exports are candidates awaiting QC, subject-group checks and a frozen training protocol.\n', encoding='utf-8')
    print(json.dumps(summary))


def verify_protected(out):
    before = json.loads((out / 'protected_before.json').read_text(encoding='utf-8'))
    after = {p: digest(resolve_workspace_path(ROOT / p)) if (resolve_workspace_path(ROOT / p)).is_file() else None for p in before}
    changed = [p for p in before if before[p] != after[p]]
    write_json(out / 'protected_after.json', after)
    write_json(out / 'integrity.json', {'protected_files': len(before), 'changed': changed})
    if changed: raise ValueError('Protected files changed: ' + str(changed[:8]))


def mesh_eyes(lms, width, height):
    # Official MediaPipe rings: center468 +469..472 and center473 +474..477.
    groups = [(468, (469, 470, 471, 472), (33,7,163,144,145,153,154,155,133,173,157,158,159,160,161,246)),
              (473, (474,475,476,477), (362,382,381,380,374,373,390,249,263,466,388,387,386,385,384,398))]
    point = lambda i: [float(lms[i].x * width), float(lms[i].y * height)]
    result = []
    for center_idx, ring, contour in groups:
        center, boundary, lid = point(center_idx), [point(i) for i in ring], [point(i) for i in contour]
        edges = {'iris_left': min(boundary, key=lambda p:p[0]), 'iris_right': max(boundary, key=lambda p:p[0]),
                 'iris_top': min(boundary, key=lambda p:p[1]), 'iris_bottom': max(boundary, key=lambda p:p[1])}
        xs, ys = [p[0] for p in lid], [p[1] for p in lid]
        dx, dy = (max(xs)-min(xs))*.2, max(max(ys)-min(ys), edges['iris_bottom'][1]-edges['iris_top'][1])*.5
        bbox = [max(0,int(min(xs)-dx)),max(0,int(min(ys)-dy)),min(width,math.ceil(max(xs)+dx)),min(height,math.ceil(max(ys)+dy))]
        result.append({'iris_center': center, **edges, 'eyelid_contour': lid, 'bbox': bbox,
                       'iris_method': 'MediaPipe_refined_iris', 'iris_is_pupil': False})
    return sorted(result, key=lambda r:r['iris_center'][0])


def detect_eye(image, eye):
    import cv2
    import numpy as np
    from app.services.research_measurement_service import detect_pupil_in_roi, detect_reflexes_in_roi
    x0,y0,x1,y1 = eye['bbox']
    crop = image[y0:y1,x0:x1]
    if not crop.size: return eye
    h,w = crop.shape[:2]; scale = min(224/w,224/h)
    nw,nh = max(1,round(w*scale)),max(1,round(h*scale)); sx,sy = nw/w,nh/h
    left,top = (224-nw)//2,(224-nh)//2
    canvas=np.zeros((224,224,3),dtype=np.uint8); canvas[top:top+nh,left:left+nw]=cv2.resize(crop,(nw,nh))
    rgb=cv2.cvtColor(canvas,cv2.COLOR_BGR2RGB)
    center=eye.get('iris_center')
    if center is None:
        gray=cv2.cvtColor(canvas,cv2.COLOR_BGR2GRAY)
        circles=cv2.HoughCircles(cv2.medianBlur(gray,7),cv2.HOUGH_GRADIENT,1.2,50,param1=45,param2=24,minRadius=25,maxRadius=75)
        accepted=[] if circles is None else [c for c in circles[0] if math.hypot(c[0]-112,c[1]-112)<45]
        if not accepted:
            eye['pupil_status']='NO_IRIS_SEED';eye['reflex_status']='NO_IRIS_SEED';return eye
        c=min(accepted,key=lambda c:math.hypot(c[0]-112,c[1]-112));cx,cy,rad=map(float,c)
        inverse=lambda x,y: [(x-left)/sx+x0,(y-top)/sy+y0]
        eye.update(iris_center=inverse(cx,cy),iris_left=inverse(cx-rad,cy),iris_right=inverse(cx+rad,cy),
                   iris_top=inverse(cx,cy-rad),iris_bottom=inverse(cx,cy+rad),iris_method='Hough_candidate_not_ground_truth')
        diameter=rad*2
    else:
        cx,cy=(center[0]-x0)*sx+left,(center[1]-y0)*sy+top
        diameter=math.dist(eye['iris_left'],eye['iris_right'])*sx
        inverse=lambda x,y: [(x-left)/sx+x0,(y-top)/sy+y0]
    pupil,pd,pstatus=detect_pupil_in_roi(rgb,cx,cy,diameter)
    refs,rstatus,tier=detect_reflexes_in_roi(rgb,cx,cy,diameter)
    eye.update(pupil_status=pstatus,reflex_status=rstatus,reflex_tier=tier,
               detector_coordinate_transform={'bbox':[x0,y0,x1,y1],'scale_xy':[sx,sy],'padding_xy':[left,top]},
               pupil=inverse(pupil['x'],pupil['y']) if pupil is not None and pstatus=='DETECTED' else None,
               reflex=None,reflex_candidate_count=len(refs))
    if refs:
        r=min(refs,key=lambda r:(r['x']-cx)**2+(r['y']-cy)**2)
        eye['reflex']=inverse(r['x'],r['y'])
    return eye


def propose(out):
    import cv2
    import numpy as np
    import mediapipe as mp
    data=json.loads((out/'manifest.json').read_text(encoding='utf-8')); target=out/'proposals.jsonl'
    if target.exists(): raise ValueError('Refusing to overwrite proposals')
    counts=Counter()
    with mp.solutions.face_mesh.FaceMesh(static_image_mode=True,max_num_faces=1,refine_landmarks=True,
             min_detection_confidence=.5,min_tracking_confidence=.5) as mesh, target.open('x',encoding='utf-8') as f:
        for n,item in enumerate(data['items'],1):
            try:
                path=out/item['copy_path']; image=cv2.imdecode(np.fromfile(str(path),dtype=np.uint8),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
                if image is None: raise ValueError('Cannot decode source')
                h,w=image.shape[:2]; result=mesh.process(cv2.cvtColor(image,cv2.COLOR_BGR2RGB))
                if result.multi_face_landmarks:
                    eyes=mesh_eyes(result.multi_face_landmarks[0].landmark,w,h); method='FaceMesh_eye_ROI'
                else:
                    old=item['old_annotations']; roi=next((r.get('eye_roi_source_xyxy') for r in old if r.get('eye_roi_source_xyxy')),None)
                    if roi is None and (min(w,h)<=400 or w/h>1.35): roi=[0,0,w,h]
                    if roi:
                        x0,y0,x1,y1=roi;mid=int((x0+x1)/2)
                        eyes=[{'bbox':[x0,y0,mid,y1],'eyelid_contour':[]},{'bbox':[mid,y0,x1,y1],'eyelid_contour':[]}]
                        method='reviewed_bilateral_ROI_halves' if old and any(r.get('eye_roi_source_xyxy') for r in old) else 'periocular_midpoint_ROI_heuristic'
                    else: eyes=[];method='NO_FACE_OR_TRUSTWORTHY_EYE_ROI'
                eyes=[detect_eye(image,eye) for eye in eyes]
                row={'image_id':item['image_id'],'sha256':item['sha256'],'coordinate_space':'stored_source_pixels',
                     'method':method,'disease_label_inferred':False,'requires_human_review':True,
                     'image_left':eyes[0] if eyes else {},'image_right':eyes[1] if len(eyes)>1 else {},
                     'pupil_source':'existing_classical_detector_not_MediaPipe_iris_center',
                     'cnn_localizer_status':'not_run_torch_not_available_in_active_runtime'}
                counts[method]+=1
                for eye in eyes: counts['pupil_'+str(eye.get('pupil_status'))]+=1
            except Exception as exc:
                row={'image_id':item['image_id'],'sha256':item['sha256'],'method':'ERROR','error':str(exc),
                     'image_left':{},'image_right':{},'requires_human_review':True,'disease_label_inferred':False};counts['ERROR']+=1
            f.write(json.dumps(row,ensure_ascii=False)+'\n');f.flush()
            if n%50==0: print(json.dumps({'processed':n,'total':len(data['items'])}),flush=True)
    write_json(out/'proposal_summary.json',{'counts':dict(counts),'total':len(data['items']),
        'thresholds':'existing MediaPipe0.5 and pupil/reflex detector thresholds unchanged',
        'ground_truth_used_for_pupil_or_reflex_seed':False,'old_reviewed_roi_used_only_if_mesh_missing':True})
    verify_protected(out)
    print(json.dumps(dict(counts)))


def review_errors(item, review):
    errors=[];w,h=item['width'],item['height']
    if not isinstance(review.get('eyes'),dict) or any(not isinstance(review['eyes'].get(s),dict) for s in ('image_left','image_right')):
        return ['Both image-side eye records are required']
    if review.get('group') not in GROUPS: errors.append('Choose eso/exo/normal/unknow')
    if review.get('decision') not in ('draft','reviewed'): errors.append('Invalid review decision')
    if not str(review.get('reviewer','')).strip(): errors.append('Enter reviewer ID')
    if not isinstance(review.get('clinical_confirmed',False),bool): errors.append('Clinical confirmation must be a boolean')
    if review.get('clinical_confirmed') and (review.get('group')=='unknow' or not review.get('clinical_reference','').strip()):
        errors.append('Clinical confirmation needs a known label and examination/reference ID')
    if item.get('subject_id') and review.get('subject_id')!=item['subject_id']: errors.append('Existing subject ID is protected')
    if review.get('decision')=='reviewed' and review.get('orientation') not in ('unmirrored','mirrored'):
        errors.append('Verify image orientation before finishing')
    for side in ('image_left','image_right'):
        eye=review.get('eyes',{}).get(side,{})
        for kind in FIELDS:
            xy=eye.get(kind)
            if xy is not None:
                if not isinstance(xy,list) or len(xy)!=2 or not all(isinstance(v,(int,float)) and math.isfinite(v) for v in xy) or not (0<=xy[0]<w and 0<=xy[1]<h):
                    errors.append(side+' '+kind+': point outside stored image')
        for kind in ('pupil','reflex'):
            visibility=eye.get('visibility',{}).get(kind,'pending_review')
            if visibility not in ('pending_review','visible','occluded','not_visible'): errors.append('Invalid visibility')
            if review.get('decision')=='reviewed' and visibility=='pending_review': errors.append(side+' '+kind+': confirm visibility')
            if visibility=='visible' and eye.get(kind) is None: errors.append(side+' '+kind+': visible center missing')
            if visibility in ('occluded','not_visible') and eye.get(kind) is not None: errors.append(side+' '+kind+': hidden center must be cleared')
        for xy in eye.get('eyelid_contour',[]):
            if not isinstance(xy,list) or len(xy)!=2 or not all(isinstance(v,(int,float)) and math.isfinite(v) for v in xy) or not (0<=xy[0]<w and 0<=xy[1]<h): errors.append('Eyelid contour point outside image')
        box=eye.get('bbox')
        if box is not None and (not isinstance(box,list) or len(box)!=4 or not all(isinstance(v,(int,float)) and math.isfinite(v) for v in box) or not (0<=box[0]<box[2]<=w and 0<=box[1]<box[3]<=h)):
            errors.append(side+': invalid eye bbox')
        if review.get('decision')=='reviewed' and eye.get('visibility',{}).get('reflex')=='visible' and eye.get('main_reflex_status')!='identified':
            errors.append(side+': verify main light reflex')
        if eye.get('iris_scale_valid') and (eye.get('iris_left') is None or eye.get('iris_right') is None or math.dist(eye['iris_left'],eye['iris_right'])<=0):
            errors.append(side+': valid iris scale needs distinct left/right edges')
    return sorted(set(errors))


def serve(out,port):
    from PIL import Image
    manifest=json.loads((out/'manifest.json').read_text(encoding='utf-8'));items={r['image_id']:r for r in manifest['items']}
    proposals={r['image_id']:r for r in read_jsonl(out/'proposals.jsonl')}
    reviews={r['image_id']:r for r in read_jsonl(out/'reviews.jsonl')}
    html=(resolve_workspace_path(ROOT/'research/hirschberg_localization/all_image_review.html')).read_bytes()
    active_cache={'sha256':None,'rows':{}}
    request_lock=RLock()
    def active_proposal(key):
        # Versioned proposals never overwrite either the baseline or human labels.
        # The UI always opens saved human labels first. Returning the candidate
        # also for reviewed images allows explicit comparison via Reset AI;
        # fetching it does not overwrite a human review.
        pointer=out/'active_proposals.json'
        if pointer.exists():
            config=json.loads(pointer.read_text(encoding='utf-8'))
            path=inside(resolve_workspace_path(ROOT/config['path']))
            if active_cache['sha256']!=config['sha256']:
                if digest(path)!=config['sha256']:raise ValueError('Active proposal hash mismatch')
                active_cache.update(sha256=config['sha256'],rows={r['image_id']:r for r in read_jsonl(path)})
            return active_cache['rows'].get(key,proposals.get(key,{}))
        return proposals.get(key,{})
    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            super().setup()
            self.connection.settimeout(20)
        def log_message(self,*args): pass
        def respond(self,data,status=200,mime='application/json'):
            payload=data if isinstance(data,bytes) else json.dumps(data,ensure_ascii=False).encode('utf-8')
            self.send_response(status);self.send_header('Content-Type',mime);self.send_header('Content-Length',str(len(payload)));self.end_headers();self.wfile.write(payload)
        def do_GET(self):
            with request_lock:
                return self.handle_get()
        def handle_get(self):
            parsed=urlparse(self.path)
            if parsed.path=='/':return self.respond(html,mime='text/html; charset=utf-8')
            if parsed.path=='/api/items':
                return self.respond({'items':[{'image_id':r['image_id'],'source_name':Path(r['source_paths'][0]).name,
                    'group':reviews.get(r['image_id'],{}).get('group',r['group']),'split':r['split'],'holdout_source':r.get('holdout_source'),
                    'reviewed':reviews.get(r['image_id'],{}).get('decision')=='reviewed'} for r in items.values()]})
            key=parse_qs(parsed.query).get('id',[''])[0]
            if key not in items:return self.respond({'error':'Unknown image'},404)
            if parsed.path=='/api/item':
                try:
                    selected=active_proposal(key)
                    warning=selected.get('proposal_warning','')
                    if not warning and selected.get('cnn_localizer_status')=='final280_review100_candidate':
                        warning='CNN thử nghiệm: chưa cải thiện trên validation; mọi điểm cần người chấm kiểm tra.'
                    return self.respond({'item':items[key],'proposal':selected,'baseline_proposal':proposals.get(key,{}),
                                         'proposal_warning':warning,'review':reviews.get(key)})
                except Exception as exc:return self.respond({'error':str(exc)},500)
            if parsed.path=='/image':
                with Image.open(resolve_review_image(items[key],out)) as image:
                    buf=io.BytesIO();image.convert('RGB').save(buf,'PNG')
                return self.respond(buf.getvalue(),mime='image/png')
            return self.respond({'error':'Not found'},404)
        def do_POST(self):
            with request_lock:
                return self.handle_post()
        def handle_post(self):
            if self.path!='/api/review':return self.respond({'error':'Not found'},404)
            # Local tool only; reject cross-origin writes.
            if self.headers.get('Origin') not in (None,f'http://127.0.0.1:{port}',f'http://localhost:{port}'):
                return self.respond({'error':'Origin rejected'},403)
            try:
                size=int(self.headers.get('Content-Length','0'))
                if not 0<size<2_000_000:raise ValueError('Invalid payload size')
                row=json.loads(self.rfile.read(size));key=row['image_id'];item=items[key]
                errors=review_errors(item,row)
                if errors:return self.respond({'errors':errors},400)
                source_image=resolve_review_image(item,out)
                row.update(sha256=item['sha256'],source_paths=item['source_paths'],original_group=item['group'],
                    original_split=item['split'],holdout_source=item.get('holdout_source'),
                    coordinate_space='stored_source_pixels',timestamp=datetime.now(timezone.utc).isoformat(),
                    training_eligible=False,training_status='candidate_pending_freeze_and_identity_QC',
                    label_status='clinician_confirmed_as_reported_by_reviewer' if row.get('clinical_confirmed') else 'human_review_not_clinical_ground_truth',
                    review_exposure=True,proposal_methods=(proposals.get(key,{}) if row.get('proposal_selection')=='baseline_detector' else active_proposal(key)).get('method'))
                canonical={};orientation=row.get('orientation')
                if orientation in ('unmirrored','mirrored'):
                    for side,anatomical in (('image_left','od' if orientation=='unmirrored' else 'os'),('image_right','os' if orientation=='unmirrored' else 'od')):
                        eye=row['eyes'][side]
                        for kind in ('pupil','reflex'):
                            canonical[anatomical+'_'+kind]={'xy':eye.get(kind),'visibility':eye['visibility'][kind]}
                row['canonical_points']=canonical
                with (out/'reviews.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(row,ensure_ascii=False)+'\n')
                reviews[key]=row
                # Only reorganize the byte-identical copy in this new review workspace.
                new=out/row['group']/Path(item['copy_path']).name
                existing=[out/g/Path(item['copy_path']).name for g in GROUPS if (out/g/Path(item['copy_path']).name).exists()]
                if not new.exists():shutil.copy2(source_image,inside(new,out))
                for p in existing:
                    if p!=new:inside(p,out).unlink()
                write_json(out/'reviews.latest.json',list(reviews.values()))
                with (out/'reviewed_candidates.jsonl').open('w',encoding='utf-8') as f:
                    for r in reviews.values():
                        if r['decision']=='reviewed':f.write(json.dumps(r,ensure_ascii=False)+'\n')
                self.respond({'saved':True,'reviewed':sum(r['decision']=='reviewed' for r in reviews.values()),'training_started':False})
            except Exception as exc:self.respond({'error':str(exc)},400)
    # Idle browser preconnections must not block all other requests. The lock
    # still serializes actual requests, including append-only review commits.
    server=ThreadingHTTPServer(('127.0.0.1',port),Handler)
    print(f'REVIEW_URL=http://127.0.0.1:{port}',flush=True)
    server.serve_forever()


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('mode',choices=('build','propose','serve','check'))
    ap.add_argument('--workspace',type=Path,default=DEFAULT);ap.add_argument('--port',type=int,default=8773)
    args=ap.parse_args();out=inside(args.workspace)
    if args.mode=='build':build(out)
    elif args.mode=='propose':propose(out)
    elif args.mode=='serve':serve(out,args.port)
    else:verify_protected(out);print((out/'summary.json').read_text(encoding='utf-8'))


if __name__=='__main__':main()
