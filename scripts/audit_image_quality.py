"""Source-stratified, non-destructive image quality audit and duplicate review."""
from app.workspace_paths import resolve_workspace_path
import json
import hashlib
import html
import shutil
from collections import Counter,defaultdict
from pathlib import Path
import cv2
import numpy as np
from PIL import Image,ImageDraw

ROOT=Path(__file__).resolve().parents[1]
OUT=resolve_workspace_path(ROOT/'image_quality_audit_20261010_v2')
SIDES=('image_left','image_right')
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def write(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def point(p):return isinstance(p,list) and len(p)==2 and all(isinstance(v,(int,float)) and np.isfinite(v) for v in p)

def phash(gray):
    d=cv2.dct(cv2.resize(gray.astype(np.float32),(32,32),interpolation=cv2.INTER_AREA))[:8,:8].ravel()
    bits=d>np.median(d[1:]);bits[0]=False
    return int(''.join('1' if v else '0' for v in bits),2)

def quality(gray):
    # Source-pixel metrics, no sharpen and no upsampling for analysis.
    h,w=gray.shape;s=min(1.,128/max(h,w));small=cv2.resize(gray,(max(2,round(w*s)),max(2,round(h*s))),interpolation=cv2.INTER_AREA)
    gx=cv2.Sobel(small,cv2.CV_64F,1,0);gy=cv2.Sobel(small,cv2.CV_64F,0,1)
    cov=np.array([[np.mean(gx*gx),np.mean(gx*gy)],[np.mean(gx*gy),np.mean(gy*gy)]])
    eig=np.linalg.eigvalsh(cov);anis=float((eig[1]-eig[0])/(eig.sum()+1e-6))
    median=cv2.medianBlur(gray,3);residual=gray.astype(float)-median
    noise=float(np.median(np.abs(residual-np.median(residual))))
    dx=np.abs(np.diff(gray.astype(float),axis=1));dy=np.abs(np.diff(gray.astype(float),axis=0))
    block=[]
    for a in (dx,dy.T):
        if a.shape[1]>16:
            cols=np.arange(a.shape[1]);edge=a[:,cols%8==7];other=a[:,cols%8!=7]
            block.append(float(edge.mean()/(other.mean()+1e-6)))
    return dict(native_laplacian_variance=float(cv2.Laplacian(gray,cv2.CV_64F).var()),
        laplacian_variance=float(cv2.Laplacian(small,cv2.CV_64F).var()),metric_scale=s,
        contrast=float(np.percentile(gray,95)-np.percentile(gray,5)),mean=float(gray.mean()),
        dark_fraction=float((gray<10).mean()),bright_fraction=float((gray>245).mean()),
        directional_edge_anisotropy=anis,median_residual_noise_proxy=noise,
        jpeg_block_boundary_ratio=max(block) if block else None)

def classify_type(im,source,cascade):
    gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY);h,w=gray.shape
    scale=min(1.,640/max(h,w));small=cv2.resize(gray,(round(w*scale),round(h*scale)))
    faces=cascade.detectMultiScale(small,scaleFactor=1.15,minNeighbors=5,minSize=(60,60))
    boxes=[[int(v/scale) for v in face] for face in faces]
    # Detection alone is not verification of frontal head pose.
    if len(boxes)==1:
        x,y,bw,bh=boxes[0]
        if y+bh<.98*h and bw>.15*w:return 'full_face_candidate',boxes
    if w/h>2 or 'cropped_img' in source or 'harschberg_data_detect' in source:return 'bilateral_eye_crop_candidate',boxes
    if 'full_face' in source:return 'full_face_candidate_from_source',boxes
    return 'type_uncertain',boxes

def main():
    manifest=resolve_workspace_path(ROOT/'data/reviews/hirschberg_review_all_v1/manifest.json');reviews_path=resolve_workspace_path(ROOT/'data/reviews/hirschberg_review_all_v1/reviews.latest.json');prediction_path=resolve_workspace_path(ROOT/'data_after_review163_all618_v1/results.json')
    m=read(manifest);reviews={r['image_id']:r for r in read(reviews_path) if r.get('decision')=='reviewed'};pred={r['image_id']:r for r in read(prediction_path)}
    OUT.mkdir(exist_ok=False)
    for status in ('PASS','REVIEW','REJECT'):
        for group in ('eso','exo','unk','nor'):(OUT/status/group).mkdir(parents=True)
    (OUT/'previews').mkdir()
    protected={str(p.relative_to(ROOT)):sha(p) for p in (manifest,reviews_path,prediction_path)}
    copies=[];sources={}
    for item in m['items']:
        for name in item['source_paths']:
            p=resolve_workspace_path(ROOT/name)
            if p.is_file():
                digest=sha(p);protected[name]=digest;copies.append(dict(image_id=item['image_id'],path=name,sha256=digest,reported_split=item.get('split')))
                sources.setdefault(item['image_id'],p)
        if item['image_id'] not in sources:
            # Human review can move a byte-identical copy into a new class folder.
            # Recover by ID AND full SHA256, never by filename/class prediction.
            for p in (resolve_workspace_path(ROOT/'data/reviews/hirschberg_review_all_v1')).glob('*/'+item['image_id']+'__*'):
                if p.is_file() and sha(p)==item['sha256']:
                    name=p.relative_to(ROOT).as_posix();protected[name]=item['sha256']
                    copies.append(dict(image_id=item['image_id'],path=name,sha256=item['sha256'],reported_split=item.get('split'),recovered_review_copy=True))
                    sources[item['image_id']]=p;break
    write(OUT/'protected_before.json',protected)
    cascade=cv2.CascadeClassifier(cv2.data.haarcascades+'haarcascade_frontalface_default.xml')
    rows=[];hashes={};strata=defaultdict(list)
    for item in m['items']:
        key=item['image_id'];r=reviews.get(key);prediction=pred.get(key,{})
        reported=r['group'] if r else item.get('group');label={'eso':'eso','exo':'exo','normal':'nor'}.get(reported,'unk')
        trustworthy=bool(r and r.get('clinical_confirmed') and not item.get('source_label_conflict'))
        row=dict(image_id=key,reported_label=reported,folder_label=label if trustworthy else 'unk',
            label_evidence='reviewer_reported_reference_not_independently_verified' if trustworthy else 'unverified_source_or_class',
            reported_split=item.get('split'),human_reviewed=bool(r),upstream_training_exposed=prediction.get('training_exposed'),
            source_paths=item['source_paths'],reasons=[],hard_failures=[],eyes={},limitations=[],
            occlusion=dict(hair='unassessed',reflective_glasses='unassessed',eyelid='unassessed',objects='unassessed',head_pose='unassessed'),
            full_face_frontal_verified=False)
        p=sources.get(key)
        if not p:row['hard_failures'].append('source_missing');rows.append(row);continue
        row.update(source_path=str(p.relative_to(ROOT)),sha256=protected[p.relative_to(ROOT).as_posix()],bytes=p.stat().st_size)
        if row['sha256']!=item['sha256']:row['hard_failures'].append('source_hash_mismatch')
        if p.stat().st_size==0:row['hard_failures'].append('empty_file');rows.append(row);continue
        try:
            with Image.open(p) as pil:
                pil.verify();fmt=pil.format
            with Image.open(p) as pil:pil.load();dims=pil.size
            im=cv2.imdecode(np.frombuffer(p.read_bytes(),np.uint8),cv2.IMREAD_COLOR)
            if im is None:raise ValueError('decode_failed')
        except (ValueError,OSError) as e:row['hard_failures'].append('decode_or_format_error:'+str(e));rows.append(row);continue
        h,w=im.shape[:2];gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
        row.update(width=w,height=h,format=fmt,aspect_ratio=w/h,whole_image_metrics=quality(gray))
        valid_ext={'JPEG':('.jpg','.jpeg','.jpe'),'PNG':('.png',),'WEBP':('.webp',),'BMP':('.bmp',),'TIFF':('.tif','.tiff')}
        if fmt in valid_ext and p.suffix.lower() not in valid_ext[fmt]:row['reasons'].append('extension_does_not_match_decoded_format')
        if min(w,h)<24:row['hard_failures'].append('image_extremely_small')
        image_type,faceboxes=classify_type(im,row['source_path'],cascade)
        row.update(image_type=image_type,face_detector_boxes=faceboxes,phash_hex=f'{phash(gray):016x}')
        hashes[key]=int(row['phash_hex'],16)
        family=Path(row['source_path']).parts[0]
        row['source_family']=family;row['sharpness_stratum']=family+'|'+image_type
        if image_type.startswith('full_face'):row['limitations'].append('frontal_pose_unverified_do_not_reject_full_face')
        if image_type=='type_uncertain':row['reasons'].append('image_type_needs_review')
        eye_tiles=[];observed=[]
        for side in SIDES:
            e=prediction.get('eyes',{}).get(side,{});he=r.get('eyes',{}).get(side,{}) if r else {}
            vis=he.get('visibility',{})
            pupil=he.get('pupil') or e.get('pupil');reflex=he.get('reflex') or e.get('reflex');center=he.get('iris_center') or e.get('iris_center')
            a,b=he.get('iris_left'),he.get('iris_right')
            radius=float(np.linalg.norm(np.asarray(a)-b)/2) if point(a) and point(b) else (e.get('iris_diameter_px') or 0)/2
            eye=dict(pupil_visibility=vis.get('pupil','unverified'),reflex_visibility=vis.get('reflex','unverified'),
                iris_observability='human_scale_confirmed_proxy' if he.get('iris_scale_valid') is True else 'unverified',
                primary_reflex_status=he.get('main_reflex_status','unverified'),
                roi_source='human_iris_geometry' if point(he.get('iris_center')) else 'CNN_region_proposal_not_visibility_evidence')
            if eye['pupil_visibility']!='visible' or eye['reflex_visibility']!='visible' or eye['iris_observability']=='unverified' or eye['primary_reflex_status']!='identified':
                row['reasons'].append(side+':pupil_iris_reflex_observability_not_fully_confirmed')
            if vis.get('pupil') in ('occluded','not_visible') or vis.get('reflex') in ('occluded','not_visible'):
                row['limitations'].append(side+':human_point_not_observable');observed.append(False)
                if vis.get('pupil')=='occluded':row['occlusion']['eyelid']='occlusion_reported_cause_not_confirmed'
            else:observed.append(vis.get('pupil')=='visible' and vis.get('reflex')=='visible')
            if point(center) and np.isfinite(radius) and radius>0:
                x,y=center;half=1.5*radius
                box=[max(0,int(x-half)),max(0,int(y-half)),min(w,int(x+half)+1),min(h,int(y+half)+1)]
            else:box=he.get('bbox') or e.get('bbox')
            if not isinstance(box,list) or len(box)!=4 or not (0<=box[0]<box[2]<=w and 0<=box[1]<box[3]<=h):
                row['reasons'].append(side+':eye_region_missing');row['eyes'][side]=eye;continue
            box=[int(v) for v in box];x0,y0,x1,y1=box;patch=gray[y0:y1,x0:x1]
            if min(patch.shape)<4:row['reasons'].append(side+':eye_region_too_small');row['eyes'][side]=eye;continue
            eye.update(bbox=box,iris_diameter_px=2*radius,metrics=quality(patch))
            if radius<8:row['reasons'].append(side+':small_iris_detail_requires_review')
            top,bottom=he.get('iris_top'),he.get('iris_bottom')
            if point(a) and point(b) and point(top) and point(bottom):
                ratio=float(np.linalg.norm(np.asarray(top)-bottom)/(np.linalg.norm(np.asarray(a)-b)+1e-6))
                eye['human_iris_vertical_horizontal_ratio']=ratio
                if ratio>1.6:row['reasons'].append(side+':possible_source_aspect_distortion')
            row['eyes'][side]=eye
            tile=Image.fromarray(cv2.cvtColor(im[y0:y1,x0:x1],cv2.COLOR_BGR2RGB));tile.thumbnail((300,210));eye_tiles.append(tile)
        metrics=[e['metrics'] for e in row['eyes'].values() if 'metrics' in e]
        if len(metrics)!=2:row['reasons'].append('bilateral_eye_region_incomplete')
        if metrics:
            row['min_eye_laplacian']=min(e['laplacian_variance'] for e in metrics)
            strata[row['sharpness_stratum']].append(row['min_eye_laplacian'])
            for metric in metrics:
                if metric['dark_fraction']>.85:row['reasons'].append('possible_severe_underexposure')
                if metric['bright_fraction']>.85:row['reasons'].append('possible_severe_overexposure')
                if metric['directional_edge_anisotropy']>.95:row['reasons'].append('directional_smear_or_source_distortion_suspected')
                if metric['jpeg_block_boundary_ratio'] and metric['jpeg_block_boundary_ratio']>2:row['reasons'].append('compression_blocks_suspected')
        row['bilateral_points_human_visible']=all(observed) and len(observed)==2
        if not trustworthy:row['reasons'].append('class_label_needs_confirmation_original_retained_in_report')
        # Explicit visual review of the example supplied by the user, matched by pHash then inspected.
        if key=='img_1076d699fa37ceec':
            row['hard_failures'].append('visual_review_severe_vertical_smear_and_aspect_distortion')
            row['visual_review_evidence']='User screenshot matched pHash distance 4; original esotropia_045.jpg inspected. Pupil/reflex detail insufficient.'
        rows.append(row)
    calibration={}
    for name,values in strata.items():
        values=np.asarray(values);median=float(np.median(values));mad=float(np.median(np.abs(values-median)))
        calibration[name]=dict(n=len(values),median=median,mad=mad,q15=float(np.percentile(values,15)),
            threshold_validated=False,usage='source-specific relative low-sharpness REVIEW only; not automatic blur rejection')
    byid={r['image_id']:r for r in rows};pairs=[]
    keys=list(hashes)
    for i,a in enumerate(keys):
        for b in keys[i+1:]:
            distance=(hashes[a]^hashes[b]).bit_count()
            if distance<=6:
                ra,rb=byid[a],byid[b];sa,sb=ra['reported_split'],rb['reported_split']
                cross=sa in ('train','val','test') and sb in ('train','val','test') and sa!=sb
                pairs.append(dict(a=a,b=b,distance=distance,cross_reported_split=cross,splits=[sa,sb],confirmed_duplicate=False))
                ra['reasons'].append('near_duplicate_candidate');rb['reasons'].append('near_duplicate_candidate')
                if cross:ra['reasons'].append('near_duplicate_cross_split_candidate');rb['reasons'].append('near_duplicate_cross_split_candidate')
    exact=defaultdict(list)
    for copy in copies:exact[copy['sha256']].append(copy)
    exact_groups=[dict(sha256=k,copies=v) for k,v in exact.items() if len(v)>1]
    write(OUT/'exact_duplicates.json',exact_groups);write(OUT/'near_duplicates.json',pairs)
    write(OUT/'sharpness_calibration.json',calibration)
    cohorts=defaultdict(list)
    for row in rows:
        cal=calibration.get(row.get('sharpness_stratum'))
        if cal and cal['n']>=20 and row.get('min_eye_laplacian',1e10)<cal['q15']:row['reasons'].append('source_stratum_low_sharpness_review')
        if cal and cal['n']<20:row['limitations'].append('small_source_stratum_no_calibrated_blur_threshold')
        row['reasons']=sorted(set(row['reasons']))
        row['status']='REJECT' if row['hard_failures'] else 'REVIEW' if row['reasons'] else 'PASS'
        row['pass_scope']='research_annotation_observability; not clinical diagnosis'
        row['research_other_use']='preserved; suitability for other research not assessed'
        if row['status']=='REJECT':cohorts['not_suitable_hirschberg'].append(row['image_id'])
        if row.get('image_type','').startswith('full_face'):cohorts['full_face_pose_unverified'].append(row['image_id'])
        if row.get('image_type')=='bilateral_eye_crop_candidate':cohorts['bilateral_eye_crops_candidate'].append(row['image_id'])
        if row.get('bilateral_points_human_visible'):cohorts['bilateral_pupil_reflex_human_visible'].append(row['image_id'])
        if row['eyes'] and all(e.get('iris_observability')=='human_scale_confirmed_proxy' for e in row['eyes'].values()):cohorts['iris_scale_human_confirmed'].append(row['image_id'])
        if not row.get('bilateral_points_human_visible'):cohorts['reflex_or_pupil_visibility_unconfirmed_or_limited'].append(row['image_id'])
        p=sources.get(row['image_id'])
        if p:
            destination=OUT/row['status']/row['folder_label']/(row['image_id']+'__'+p.name)
            shutil.copyfile(p,destination);assert sha(destination)==row['sha256'];row['output_path']=str(destination.relative_to(OUT))
            if row.get('width'):
                with Image.open(p) as original:
                    original=original.convert('RGB');original.thumbnail((440,260));original.save(OUT/'previews'/(row['image_id']+'.jpg'),quality=90)
    cohorts['full_face_frontal_verified']=[]
    write(OUT/'cohorts.json',dict(cohorts));write(OUT/'manifest.json',rows)
    after={p:sha(resolve_workspace_path(ROOT/p)) for p in protected};write(OUT/'protected_after.json',after)
    changed=[p for p in protected if protected[p]!=after[p]]
    counts=Counter(r['status'] for r in rows)
    summary=dict(images=len(rows),statuses=dict(counts),exact_duplicate_groups=len(exact_groups),near_duplicate_pairs=len(pairs),
        cross_split_near_duplicate_pairs=sum(p['cross_reported_split'] for p in pairs),protected_files=len(protected),protected_changes=changed,
        sharpened=0,upscaled_sources=0,source_deleted=0,independent_split_integrity_verified=False,
        occlusion_cause_automatically_confirmed=False,frontal_pose_automatically_confirmed=False)
    write(OUT/'completion.json',summary)
    cards=[]
    for row in sorted(rows,key=lambda r:({'REJECT':0,'REVIEW':1,'PASS':2}[r['status']],r['folder_label'])):
        if not row.get('width'):continue
        cards.append('<article data-status="'+row['status']+'"><h3>'+html.escape(row['status']+' / '+row['folder_label']+' / '+Path(row['source_path']).name)+'</h3><a href="'+html.escape(row['output_path'],quote=True)+'"><img loading="lazy" src="previews/'+row['image_id']+'.jpg"></a><p>'+html.escape(', '.join(row['hard_failures']+row['reasons']) or 'Human landmarks visible; no detected QC flag')+'</p></article>')
    (OUT/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Image QC audit</title><style>body{background:#202329;color:white;font:16px Arial;padding:20px}main{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}img{width:100%;height:250px;object-fit:contain}article{border:1px solid #777;padding:10px}button{margin:8px;padding:10px}</style><h1>Hirschberg image QC: PASS / REVIEW / REJECT</h1><p>Ảnh gốc giữ nguyên; nhãn chưa xác minh được đặt unk. Pupil/reflex AI không xác nhận nhìn thấy. Các loại che khuất và góc mặt chưa chấm ghi unassessed.</p>'+''.join('<button onclick="document.querySelectorAll(\'article\').forEach(e=>e.hidden=this.dataset.filter!==\'ALL\'&&e.dataset.status!==this.dataset.filter)" data-filter="'+s+'">'+s+'</button>' for s in ('ALL','PASS','REVIEW','REJECT'))+'<main>'+''.join(cards)+'</main>',encoding='utf-8')
    reasons=Counter(f for r in rows for f in r['reasons']+r['hard_failures'])
    (OUT/'REPORT.md').write_text('# Kiểm tra chất lượng ảnh Hirschberg\n\n'+json.dumps(summary,indent=2)+'\n\n'
        'Đánh giá 618 ảnh duy nhất theo manifest và mọi bản sao nguồn được tham chiếu. Không duyệt venv/cache hoặc ảnh xuất heatmap như dữ liệu nguồn. '
        'Không có ground truth blur độc lập cho từng nguồn: Laplacian được phân tầng nguồn + loại ảnh, chỉ gắn REVIEW ở đuôi thấp nếu n>=20. '
        'Không lấy một threshold Laplacian cố định làm PASS/REJECT cho mọi nguồn. Các proxy thiếu sáng/cháy sáng/nén/anisotropy không xác nhận nguyên nhân blur. '
        'Nhiễu được đo median residual; chưa có ngưỡng nhiễu hợp lệ nên không tự reject.\n\n'
        'PASS yêu cầu pupil/reflex human-visible hai mắt, iris scale được human xác nhận, nguồn reflex chính identified, nhãn reviewer có tham chiếu và không có cờ QC/near-duplicate. '
        'Iris scale là proxy observability, không phải annotation segmentation. PASS chỉ phù hợp review/annotation nghiên cứu. '
        'REVIEW giữ thiếu visibility, chất lượng tương đối thấp, nhãn chưa xác minh, nghi méo, thiếu vùng mắt, gần trùng. '
        'REJECT dành cho lỗi đọc/hash/kích thước cực nhỏ và ví dụ mờ méo đã kiểm trực quan. '
        'Không suy đoán tóc/kính/mi/vật thể hoặc frontal pose: các nguyên nhân này nằm unassessed. '
        'Face detector/source/aspect ratio chỉ phân loại type provisional; không tự loại toàn mặt. Nhóm full_face_frontal_verified trống đến khi review pose.\n\n'
        'Nhãn gốc luôn có reported_label. Folder dùng nhãn người review có clinical_reference được báo cáo, chưa xác minh lâm sàng độc lập; nguồn khác dùng unk. '
        'REJECT được copy để bảo toàn ca khó; không dùng train Hirschberg tự động. '
        'cohorts.json là các danh sách nghiên cứu, không phải tập train/val/test mới.\n\n'
        'SHA256 phát hiện bản sao chính xác. pHash DCT 64-bit, DC bỏ qua, Hamming<=6 là ứng viên gần trùng, không bằng chứng cùng người. '
        'Các cặp gần trùng không tự xóa/gộp; cross_split dựa trên split được báo cáo trong manifest. '
        'Không khẳng định split độc lập: CNN đã thấy nhiều ảnh historic holdout.\n\n'
        '| Cờ (không loại trừ nhau) | Số ảnh |\n|---|---:|\n'+ '\n'.join(f'| {reason} | {n} |' for reason,n in reasons.most_common())+'\n',encoding='utf-8')
    if changed:raise RuntimeError('Protected files changed')
    print(json.dumps(summary))

if __name__=='__main__':main()
