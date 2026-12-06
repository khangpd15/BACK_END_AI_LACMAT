"""Broader source-image subset for human pupil/reflex review; not automatic GT."""
from app.workspace_paths import resolve_workspace_path
import html
from collections import Counter
from pathlib import Path
import shutil
import cv2
import numpy as np
from PIL import Image,ImageDraw
from export_clear_hirschberg_images import ROOT,read,write,sha

OUT=resolve_workspace_path(ROOT/'pupil_reflex_readable_20261010')

def main():
    paths=[resolve_workspace_path(ROOT/'data/reviews/hirschberg_review_all_v1/manifest.json'),resolve_workspace_path(ROOT/'data/reviews/hirschberg_review_all_v1/reviews.latest.json'),resolve_workspace_path(ROOT/'data_after_review163_all618_v1/results.json')]
    items=read(paths[0])['items'];reviews={r['image_id']:r for r in read(paths[1]) if r.get('decision')=='reviewed'};pred={r['image_id']:r for r in read(paths[2])}
    strict={r['image_id'] for r in read(resolve_workspace_path(ROOT/'data/curated/clear_images_20261010_strict/manifest.json')) if r.get('selected')}
    OUT.mkdir(exist_ok=False)
    for group in ('eso','exo','unk','nor'): (OUT/group).mkdir()
    (OUT/'previews').mkdir()
    config=dict(min_iris_radius_px=8,normalized_pupil_patch=64,min_pupil_contrast=18,
        min_pupil_laplacian=50,min_glint_local_contrast=25,min_glint_peak=180,
        pupil_window_over_R=.7,reflex_window_over_R=.35,
        mode='broader candidates for human review, not certified visibility',require_both_eyes=True,
        human_visibility='explicit occluded/not_visible excluded; CNN visibility not used as ground truth')
    write(OUT/'quality_config.json',config)
    protected={str(p.relative_to(ROOT)):sha(p) for p in paths};rows=[]
    for item in items:
        key=item['image_id'];human=reviews.get(key);prediction=pred.get(key,{})
        group={'eso':'eso','exo':'exo','normal':'nor'}.get(human['group'] if human else item['group'],'unk')
        if not human and item.get('source_label_conflict'):group='unk'
        source=next((resolve_workspace_path(ROOT/p) for p in item['source_paths'] if (resolve_workspace_path(ROOT/p)).is_file()),None)
        row=dict(image_id=key,group=group,reasons=[],eyes={},selected=False,was_in_strict=key in strict,
            label_source='human_review' if human else 'existing_source_label_unverified')
        if source is None:row['reasons'].append('source_missing');rows.append(row);continue
        actual=sha(source);protected[str(source.relative_to(ROOT))]=actual
        row.update(source_path=str(source.relative_to(ROOT)),sha256=actual)
        if actual!=item['sha256'] or prediction.get('source_sha256')!=actual:row['reasons'].append('source_hash_mismatch')
        im=cv2.imdecode(np.frombuffer(source.read_bytes(),np.uint8),cv2.IMREAD_COLOR)
        if im is None:row['reasons'].append('unreadable');rows.append(row);continue
        gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY);h,w=gray.shape;tiles=[]
        for side in ('image_left','image_right'):
            ai=prediction.get('eyes',{}).get(side,{})
            he=human.get('eyes',{}).get(side,{}) if human else {}
            explicit=he.get('visibility',{})
            if any(explicit.get(k) in ('occluded','not_visible') for k in ('pupil','reflex')):
                row['reasons'].append(side+':human_point_not_visible');continue
            pupil=he.get('pupil') or ai.get('pupil');reflex=he.get('reflex') or ai.get('reflex')
            a,b=he.get('iris_left'),he.get('iris_right')
            R=float(np.linalg.norm(np.asarray(a)-b)/2) if a and b else (ai.get('iris_diameter_px') or 0)/2
            if not pupil or not reflex or not np.isfinite([*pupil,*reflex,R]).all() or R<8:
                row['reasons'].append(side+':missing_region_or_too_small');continue
            metrics=dict(region_source='human_points' if he.get('pupil') and he.get('reflex') else 'AI_proposal_requires_review',iris_radius_px=R)
            patches=[]
            for name,point,factor in (('pupil',pupil,.7),('reflex',reflex,.35)):
                x,y=point;half=max(4,factor*R)
                x0,y0=max(0,int(x-half)),max(0,int(y-half));x1,y1=min(w,int(x+half)+1),min(h,int(y+half)+1)
                patch=gray[y0:y1,x0:x1]
                if patch.size==0 or min(patch.shape)<5:row['reasons'].append(side+':'+name+'_window_invalid');patches=[];break
                metrics[name+'_bbox']=[x0,y0,x1,y1];patches.append(patch)
            if len(patches)!=2:row['eyes'][side]=metrics;continue
            pupilpatch,glintpatch=patches
            norm=cv2.resize(pupilpatch,(64,64),interpolation=cv2.INTER_AREA)
            lap=float(cv2.Laplacian(norm,cv2.CV_64F).var());contrast=float(np.percentile(norm,90)-np.percentile(norm,10))
            peak=int(glintpatch.max());gc=float(peak-np.percentile(glintpatch,40))
            metrics.update(pupil_laplacian=lap,pupil_contrast=contrast,reflex_peak=peak,reflex_local_contrast=gc)
            if contrast<18 or lap<50:row['reasons'].append(side+':pupil_detail_weak')
            if peak<180 or gc<25:row['reasons'].append(side+':reflex_detail_weak')
            row['eyes'][side]=metrics
            center=(np.asarray(pupil)+reflex)/2;half=R*1.25
            x0,y0=max(0,int(center[0]-half)),max(0,int(center[1]-half));x1,y1=min(w,int(center[0]+half)),min(h,int(center[1]+half))
            tile=Image.fromarray(cv2.cvtColor(im[y0:y1,x0:x1],cv2.COLOR_BGR2RGB));tile.thumbnail((300,220));tiles.append(tile)
        row['selected']=not row['reasons'] and len(row['eyes'])==2
        if row['selected']:
            target=OUT/group/(key+'__'+source.name);shutil.copyfile(source,target);assert sha(target)==actual
            row['output_path']=str(target.relative_to(OUT))
            preview=Image.new('RGB',(620,260),'#202329');d=ImageDraw.Draw(preview)
            d.text((10,6),f'{group} / {source.name} / review candidate',fill='white')
            for i,t in enumerate(tiles):preview.paste(t,(i*310+(300-t.width)//2,30))
            preview.save(OUT/'previews'/(key+'.jpg'),quality=93)
        rows.append(row)
    write(OUT/'manifest.json',rows);write(OUT/'excluded_images.json',[r for r in rows if not r['selected']])
    selected=[r for r in rows if r['selected']];counts=Counter(r['group'] for r in selected)
    write(OUT/'protected_before.json',protected);after={p:sha(resolve_workspace_path(ROOT/p)) for p in protected};write(OUT/'protected_after.json',after);assert protected==after
    extra=sum(not r['was_in_strict'] for r in selected)
    write(OUT/'completion.json',dict(total=len(rows),copied=dict(counts),selected=len(selected),additional_over_strict=extra,
        excluded=len(rows)-len(selected),protected_files=len(protected),protected_changes=[],source_deleted=0))
    cards=[]
    for r in selected:
        uri=html.escape(r['output_path'],quote=True);name=html.escape(Path(r['source_path']).name)
        cards.append(f'<article><h3>{r["group"]} · {name}</h3><a href="{uri}"><img loading="lazy" src="previews/{r["image_id"]}.jpg"></a><p>{r["label_source"]} · '+('Có trong bộ strict' if r['was_in_strict'] else 'Ảnh bổ sung')+'</p></article>')
    (OUT/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Pupil reflex review images</title><style>body{background:#202329;color:white;font-family:Arial}main{display:grid;grid-template-columns:repeat(2,1fr);gap:12px}img{width:100%}article{padding:12px;border:1px solid #667}</style><h1>Ảnh để review pupil và reflex</h1><p>Lọc mở rộng theo chi tiết vùng pupil và đốm sáng. AI chỉ giúp chọn vùng kiểm tra; chưa bảo đảm điểm đúng. Bấm ảnh crop để mở ảnh gốc. Nhãn là nhãn có sẵn.</p><main>'+''.join(cards)+'</main>',encoding='utf-8')
    weakest=sorted(selected,key=lambda r:min(e['pupil_laplacian'] for e in r['eyes'].values()))[:24]
    if weakest:
        sheet=Image.new('RGB',(1240,260*((len(weakest)+1)//2)),'#202329')
        for i,r in enumerate(weakest):sheet.paste(Image.open(OUT/'previews'/(r['image_id']+'.jpg')),((i%2)*620,(i//2)*260))
        sheet.save(OUT/'quality_contact_sheet.jpg',quality=93)
    (OUT/'README.md').write_text(f'# Bộ ảnh mở rộng cho pupil/reflex\n\n{dict(counts)}; {len(selected)} ảnh, {extra} ảnh bổ sung so với bộ strict.\n\n'
        'Chỉ đo chi tiết/độ tương phản cục bộ quanh điểm human hoặc proposal AI. Không yêu cầu cả iris sắc nét. '
        'Đây là ứng viên để người chấm xem lại, không phải chứng nhận pupil/reflex nhìn rõ hay đúng tọa độ. '
        'Ảnh nguồn và bộ strict giữ nguyên. File trong eso/exo/unk/nor là bản copy nguyên byte, không làm nét/upscale. '
        'previews chỉ là crop hiển thị. Không tự train hoặc thay nhãn bệnh.\n',encoding='utf-8')
    print(read(OUT/'completion.json'))

if __name__=='__main__':main()
