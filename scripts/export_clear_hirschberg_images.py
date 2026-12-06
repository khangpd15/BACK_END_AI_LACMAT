"""Copy original images with conservative eye-region sharpness QC; preserve sources."""
from app.workspace_paths import resolve_workspace_path
import hashlib
import html
import json
import shutil
from collections import Counter
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT=Path(__file__).resolve().parents[1]
OUT=resolve_workspace_path(ROOT/'data/curated/clear_images_20261010_strict')
def read(p): return json.loads(p.read_text(encoding='utf-8'))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x): p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')

def main():
    manifest=resolve_workspace_path(ROOT/'data/reviews/hirschberg_review_all_v1/manifest.json')
    reviews=resolve_workspace_path(ROOT/'data/reviews/hirschberg_review_all_v1/reviews.latest.json')
    predictions=resolve_workspace_path(ROOT/'data_after_review163_all618_v1/results.json')
    items=read(manifest)['items']; rev={r['image_id']:r for r in read(reviews) if r.get('decision')=='reviewed'}
    pred={r['image_id']:r for r in read(predictions)}
    OUT.mkdir(exist_ok=False)
    for group in ('eso','exo','unk','nor'): (OUT/group).mkdir()
    config=dict(min_iris_diameter_source_px=40,min_normalized_laplacian_variance=200,
                min_normalized_percentile_contrast=30,normalized_patch_size=96,
                patch_half_width_over_iris_radius=1.5,require_both_eyes=True,
                method='automatic sharpness estimate, not human certification',
                labels='latest human-reviewed class; otherwise existing manifest class; never CNN class')
    write(OUT/'quality_config.json',config)
    protected={str(p.relative_to(ROOT)):sha(p) for p in (manifest,reviews,predictions)}
    rows=[]; thumbnails=[]
    for item in items:
        key=item['image_id']; review=rev.get(key)
        group=review['group'] if review else item['group']
        group={'eso':'eso','exo':'exo','normal':'nor'}.get(group,'unk')
        if not review and item.get('source_label_conflict'): group='unk'
        source=next((resolve_workspace_path(ROOT/p) for p in item['source_paths'] if (resolve_workspace_path(ROOT/p)).is_file()),None)
        row=dict(image_id=key,group=group,label_source='human_review' if review else 'existing_source_label_unverified',eyes={},reasons=[])
        if source is None:
            row['reasons'].append('source_missing');rows.append(row);continue
        source_hash=sha(source);protected[str(source.relative_to(ROOT))]=source_hash
        row.update(source_path=str(source.relative_to(ROOT)),source_sha256=source_hash)
        if source_hash!=item['sha256']: row['reasons'].append('source_hash_mismatch')
        im=cv2.imdecode(np.frombuffer(source.read_bytes(),np.uint8),cv2.IMREAD_COLOR)
        if im is None:
            row['reasons'].append('unreadable_image');rows.append(row);continue
        prediction=pred.get(key,{})
        if prediction.get('source_sha256')!=source_hash:row['reasons'].append('prediction_source_mismatch')
        h,w=im.shape[:2]
        for side in ('image_left','image_right'):
            e=prediction.get('eyes',{}).get(side,{})
            # Prefer reviewed iris geometry for selecting quality region, never redraw source.
            human=review.get('eyes',{}).get(side,{}) if review else {}
            center=human.get('iris_center') or e.get('iris_center')
            left,right=human.get('iris_left'),human.get('iris_right')
            radius=float(np.linalg.norm(np.asarray(left)-right)/2) if left and right else (e.get('iris_diameter_px') or 0)/2
            if not center or not np.isfinite(center).all() or not np.isfinite(radius) or radius<20:
                row['reasons'].append(side+':iris_region_missing_or_too_small');continue
            cx,cy=center;half=radius*1.5
            x0,y0=max(0,int(cx-half)),max(0,int(cy-half));x1,y1=min(w,int(cx+half)),min(h,int(cy+half))
            if x1-x0<2*radius or y1-y0<2*radius:
                row['reasons'].append(side+':iris_region_clipped');continue
            gray=cv2.cvtColor(im[y0:y1,x0:x1],cv2.COLOR_BGR2GRAY)
            patch=cv2.resize(gray,(96,96),interpolation=cv2.INTER_AREA)
            lap=float(cv2.Laplacian(patch,cv2.CV_64F).var())
            contrast=float(np.percentile(patch,95)-np.percentile(patch,5))
            row['eyes'][side]=dict(bbox=[x0,y0,x1,y1],laplacian_variance=lap,contrast=contrast,iris_diameter_px=2*radius)
            if lap<200:row['reasons'].append(side+':blur_candidate')
            if contrast<30:row['reasons'].append(side+':low_contrast')
        row['selected']=not row['reasons']
        if row['selected']:
            name=key+'__'+source.name
            destination=OUT/group/name
            shutil.copyfile(source,destination)
            assert sha(destination)==source_hash
            row['output_path']=str(destination.relative_to(OUT))
            worst=min(v['laplacian_variance'] for v in row['eyes'].values())
            thumbnails.append((worst,row,source))
        rows.append(row)
    write(OUT/'manifest.json',rows)
    write(OUT/'excluded_images.json',[r for r in rows if not r.get('selected')])
    counts=Counter(r['group'] for r in rows if r.get('selected'))
    after={p:sha(resolve_workspace_path(ROOT/p)) for p in protected}
    write(OUT/'protected_before.json',protected);write(OUT/'protected_after.json',after)
    assert protected==after
    write(OUT/'completion.json',dict(total=len(rows),copied=dict(counts),excluded=len(rows)-sum(counts.values()),protected_files=len(protected),protected_changes=[],source_deleted=0))
    cards=[]
    for _,r,_ in sorted(thumbnails,key=lambda t:t[0]):
        uri=html.escape(r['output_path'],quote=True)
        cards.append(f'<article><h3>{html.escape(r["group"]+" / "+Path(r["source_path"]).name)}</h3><a href="{uri}"><img loading="lazy" src="{uri}"></a><p>Label: {r["label_source"]}</p></article>')
    (OUT/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Clear Hirschberg images</title><style>body{background:#202329;color:white;font-family:Arial}main{display:grid;grid-template-columns:repeat(3,1fr);gap:15px}img{width:100%;max-height:300px;object-fit:contain}article{border:1px solid #777;padding:10px}</style><h1>Ảnh qua kiểm tra độ rõ tự động</h1><p>Nhãn có sẵn, không phải chẩn đoán mới. Cần xem lại độ rõ trước khi train. Ảnh nguyên bản, không làm nét hoặc upscale file nguồn.</p><main>'+''.join(cards)+'</main>',encoding='utf-8')
    # Visual spot-check: weakest retained cases first, across the four groups.
    selected=[]
    for group in ('eso','exo','unk','nor'):
        selected.extend([t for t in sorted(thumbnails,key=lambda t:t[0]) if t[1]['group']==group][:6])
    sheet=Image.new('RGB',(1200,220*((len(selected)+3)//4)), '#202329');d=ImageDraw.Draw(sheet)
    for j,(score,r,p) in enumerate(selected):
        x,y=(j%4)*300,(j//4)*220
        im=Image.open(p).convert('RGB');im.thumbnail((290,180));sheet.paste(im,(x+(290-im.width)//2,y+25))
        d.text((x+5,y+5),f'{r["group"]} / sharpness {score:.0f}',fill='white')
    if selected:sheet.save(OUT/'quality_contact_sheet.jpg',quality=93)
    (OUT/'README.md').write_text(f'# Ảnh rõ cho review Hirschberg\n\n{dict(counts)}; tổng {sum(counts.values())}/{len(rows)} ảnh.\n\n'
        'Đây là lọc độ rõ tự động trên vùng iris hai mắt, không bảo đảm mọi ảnh đều rõ khi xem bằng mắt. '
        'Nhãn latest human review được ưu tiên; còn lại giữ nhãn nguồn chưa xác minh. Unknown được đặt vào unk, normal vào nor. '
        'Không tự gán bệnh bằng AI. Không làm nét, không upscale ảnh đầu ra; mỗi bản copy có SHA256 trùng nguồn. '
        'Ngưỡng và vùng QC nằm trong quality_config.json/manifest.json. Ảnh mờ, nhỏ, thiếu vùng iris hoặc thiếu tương phản '
        'không copy sang folder này nhưng nguồn vẫn giữ nguyên. Xem excluded_images.json và index.html.\n',encoding='utf-8')
    print(json.dumps(dict(output=str(OUT),copied=dict(counts),excluded=len(rows)-sum(counts.values()))))

if __name__=='__main__':main()
