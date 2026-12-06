"""Audit supplied source images and annotations; no training or annotation edits."""
import argparse
from collections import Counter,defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.workspace_paths import resolve_workspace_path
from research.hirschberg_localization.data import ROOT,latest,sha,check_record,POINTS
from research.hirschberg_localization.geometry import radius_from_endpoints
from scripts.benchmark_hirschberg_eye_crops import padded_box


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();out=args.output.resolve()
    if out.exists() or not out.is_relative_to(ROOT):parser.error('New workspace output required')
    import cv2
    import numpy as np
    from PIL import Image,ImageDraw
    new=sorted((resolve_workspace_path(ROOT/'new_data_images_full_face')).glob('*'))
    new=[p for p in new if p.is_file() and p.suffix.lower() in ('.jpg','.jpeg','.png')]
    ped=sorted(p for p in (resolve_workspace_path(ROOT/'data/raw/dataset_by_pedseye_manifest')).rglob('*') if p.is_file() and p.suffix.lower() in ('.jpg','.jpeg','.png'))
    protected=json.loads((resolve_workspace_path(ROOT/'research/hirschberg_localization/audits/eye_bbox_pilot_qc_v1/protected_before.json')).read_text())
    for folder in ('processed','new_data_images_full_face','dataset_by_pedseye_manifest'):
        for p in (resolve_workspace_path(ROOT/folder)).rglob('*'):
            if p.is_file():protected[p.relative_to(ROOT).as_posix()]=sha(p)
    assert all((resolve_workspace_path(ROOT/p)).is_file() and sha(resolve_workspace_path(ROOT/p))==h for p,h in protected.items())
    verified=latest(resolve_workspace_path(ROOT/'data/processed/hirschberg_localization_split_verified_v1.jsonl'))
    raw=latest(resolve_workspace_path(ROOT/'data/processed/hirschberg_localization_reviews.jsonl'))
    scales=latest(resolve_workspace_path(ROOT/'data/processed/hirschberg_iris_scale_reviews.jsonl'))
    development=json.loads((resolve_workspace_path(ROOT/'research/hirschberg_localization/runs/sampling_replication_seeds7_2026_v1/development_snapshot.json')).read_text())
    dev_paths={r['relative_path'] for r in development}
    ped_rows=[];missing=[]
    for p in ped:
        path=p.relative_to(ROOT).as_posix();row=verified.get(path);review=raw.get(path);scale=scales.get(path)
        with Image.open(p) as image:w,h=image.size
        errors=check_record(row) if row else ['no verified center record']
        scale_errors=[];valid=[]
        if scale:
            if scale.get('image_sha256')!=sha(p):scale_errors.append('image hash mismatch')
            if scale.get('decision')!='accepted':scale_errors.append('scale not accepted')
            for eye in ('od','os'):
                if scale.get('scale_valid',{}).get(eye):
                    try:radius=radius_from_endpoints(scale['iris_endpoints'][eye+'_iris_left'],scale['iris_endpoints'][eye+'_iris_right'],w,h)
                    except (KeyError,TypeError,ValueError) as exc:scale_errors.append(eye+': '+str(exc));continue
                    if radius and not scale_errors:valid.append(eye)
        item={'relative_path':path,'sha256':sha(p),'source_size':[w,h],'center_review_present':review is not None,
              'verified_split':row.get('split') if row else None,'subject_id':row.get('subject_id') if row else None,
              'center_errors':errors,'in_frozen_development':path in dev_paths,'visible_points':sum(row['points'][k]['visibility']=='visible' for k in POINTS) if row else 0,
              'scale_review_present':scale is not None,'scale_review_errors':scale_errors,'valid_scale_eyes':valid,
              'scale_valid_flags':scale.get('scale_valid') if scale else None,
              'subject_identity_status':row.get('subject_identity_status') if row else None,
              'identity_note':'Verified split owner confirmation takes precedence over historical inferred-cluster manifest.'}
        ped_rows.append(item)
        if not scale:missing.append(item)
    # Independent proposals on only the newly supplied 12 images. No holdout image inference.
    import mediapipe as mp
    contours=[sorted({i for edge in edges for i in edge}) for edges in (mp.solutions.face_mesh.FACEMESH_LEFT_EYE,mp.solutions.face_mesh.FACEMESH_RIGHT_EYE)]
    mesh=mp.solutions.face_mesh.FaceMesh(static_image_mode=True,max_num_faces=1,refine_landmarks=True,min_detection_confidence=0.5,min_tracking_confidence=0.5)
    new_rows=[];thumbnails=[]
    try:
        for p in new:
            with Image.open(p) as source:image=source.convert('RGB');exif_orientation=source.getexif().get(274)
            w,h=image.size;ratio=min(1,1280/max(w,h));resized=image.resize((round(w*ratio),round(h*ratio))) if ratio<1 else image
            rgb=np.asarray(resized);face=False;boxes=[];error=None
            try:
                result=mesh.process(rgb);face=bool(result.multi_face_landmarks)
                if face:
                    landmarks=result.multi_face_landmarks[0].landmark
                    for indices in contours:
                        xs=[landmarks[i].x*w for i in indices];ys=[landmarks[i].y*h for i in indices]
                        box=padded_box([min(xs),min(ys),max(xs),max(ys)],w,h,.2)
                        if box:boxes.append(box)
                    boxes.sort(key=lambda b:(b[0]+b[2])/2)
            except Exception as exc:error=f'{type(exc).__name__}: {exc}'
            path=p.relative_to(ROOT).as_posix();token=p.stem.split('_',1)[-1]
            gray=cv2.cvtColor(np.array(image),cv2.COLOR_RGB2GRAY)
            new_rows.append({'relative_path':path,'sha256':sha(p),'width':w,'height':h,'exif_orientation':exif_orientation,
                             'subject_id':'fullface12_'+token,'subject_id_scope':'new_data_images_full_face',
                             'identity_source':'owner confirmed 12 distinct people, none overlapping previous cohorts',
                             'cross_dataset_identity_status':'owner_confirmed_distinct_from_existing_cohorts',
                             'class_label':None,'filename_label_hint':p.stem.split('_',1)[0],'class_label_status':'unverified_filename_only',
                             'orientation':'pending_human_review','split':None,'training_eligible':False,'center_annotation_status':'not_reviewed',
                             'face_detected':face,'eye_bbox_candidates_source_xyxy':boxes,'proposal_error':error,
                             'detector_input_size':list(resized.size),'source_aspect_ratio_preserved':True,
                             'laplacian_variance_source':float(cv2.Laplacian(gray,cv2.CV_64F).var()),
                             'mean_luma_source':float(gray.mean()),'clinical_label_inferred':False})
            thumb=image.copy();thumb.thumbnail((250,280));panel=Image.new('RGB',(280,330),'#20242c');panel.paste(thumb,((280-thumb.width)//2,25))
            draw=ImageDraw.Draw(panel);draw.text((6,4),p.name,fill='white');draw.text((6,308),f'{w}x{h} FaceMesh: {face} eyes: {len(boxes)}',fill='white')
            sx,sy=thumb.width/w,thumb.height/h;ox=(280-thumb.width)//2
            for b in boxes:draw.rectangle([ox+b[0]*sx,25+b[1]*sy,ox+b[2]*sx,25+b[3]*sy],outline='orange',width=2)
            thumbnails.append(panel)
    finally:mesh.close()
    # Exact duplicate audit: includes legacy crops and originals, no identity inference from faces.
    candidates=set(p for folder in ('harschberg_data_detect','dataset_by_pedseye_manifest','cropped_img','processed/cropped_img_localization_train_v1') for p in (resolve_workspace_path(ROOT/folder)).rglob('*') if p.is_file() and p.suffix.lower() in ('.jpg','.jpeg','.png'))
    by_hash=defaultdict(list)
    for p in candidates:by_hash[sha(p)].append(p.relative_to(ROOT).as_posix())
    for row in new_rows:row['exact_file_duplicates_existing']=by_hash.get(row['sha256'],[])
    changes=[p for p,h in protected.items() if sha(resolve_workspace_path(ROOT/p))!=h];assert not changes
    summary={'new_fullface_images':len(new_rows),'owner_confirmed_distinct_new_people':12,'new_face_detected_images':sum(r['face_detected'] for r in new_rows),
             'new_two_eye_proposal_images':sum(len(r['eye_bbox_candidates_source_xyxy'])==2 for r in new_rows),
             'new_exact_file_duplicate_images':sum(bool(r['exact_file_duplicates_existing']) for r in new_rows),
             'new_unreviewed_images':len(new_rows),'pedseye_images':len(ped_rows),'pedseye_center_valid_images':sum(not r['center_errors'] for r in ped_rows),
             'pedseye_verified_splits':dict(Counter(r['verified_split'] for r in ped_rows)),
             'pedseye_in_frozen_development':sum(r['in_frozen_development'] for r in ped_rows),
             'pedseye_scale_reviewed_images':sum(r['scale_review_present'] for r in ped_rows),
             'pedseye_scale_valid_eyes':sum(len(r['valid_scale_eyes']) for r in ped_rows),
             'pedseye_scale_missing_images':len(missing),'pedseye_scale_missing_by_split':dict(Counter(r['verified_split'] for r in missing)),
             'pedseye_scale_error_images':sum(bool(r['scale_review_errors']) for r in ped_rows),
             'protected_files':len(protected),'protected_changes':changes,'trained':False,'old_split_modified':False,
             'runtime':{'mediapipe':mp.__version__,'opencv':cv2.__version__},
             'limitations':['FaceMesh detection is not eye bbox accuracy without human bbox references.','No labels derived from faces or filenames.','Exact duplicate absence does not prove person independence.','Pedseye already used in existing localization dataset; not a new external test set.']}
    out.mkdir(parents=True)
    for name,rows in (('new_fullface_manifest.jsonl',new_rows),('pedseye_annotation_inventory.jsonl',ped_rows),('pedseye_missing_iris_queue.jsonl',missing)):
        (out/name).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
    with (out/'new_fullface_review_manifest.csv').open('w',newline='',encoding='utf-8') as handle:
        fields=['relative_path','sha256','width','height','subject_id','subject_id_scope','cross_dataset_identity_status','class_label','orientation','split']
        writer=csv.DictWriter(handle,fieldnames=fields);writer.writeheader()
        for row in new_rows:writer.writerow({k:row.get(k) if k not in ('class_label','orientation','split') else '' for k in fields})
    sheet=Image.new('RGB',(1120,330*math_ceil(len(thumbnails)/4)),'#20242c')
    for i,panel in enumerate(thumbnails):sheet.paste(panel,((i%4)*280,(i//4)*330))
    sheet.save(out/'new_fullface_contact_sheet.jpg',quality=94)
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    (out/'protected_before.json').write_text(json.dumps(protected,indent=2))
    print(json.dumps(summary,indent=2))


def math_ceil(value):
    import math
    return math.ceil(value)


if __name__=='__main__':main()
