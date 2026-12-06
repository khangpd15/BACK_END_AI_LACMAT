"""Export every source and actual CNN intermediate for offline manual review."""
import copy
import html
import json
import math
import shutil
import sys
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from app.workspace_paths import resolve_workspace_path
from scripts.hirschberg_all_image_review import digest,read_jsonl,write_json
from scripts.hirschberg_reviewed_incremental_train import OUT as RUN,crop_input
from scripts.hirschberg_review100_finetune import WORK,INITIAL
from scripts.hirschberg_localizer import network,prepare,inverse
from scripts.hirschberg_iris_geometry_stable_pilot import stable_model,OUT as IRIS_PRIOR
from scripts.hirschberg_iris_geometry_pilot import predict_geometry
from research.hirschberg_localization.eye_crops import to_source

OUT=resolve_workspace_path(ROOT/'data_after_review163_all618_v1')


def mark(draw,point,color,width=2,radius=4):
    if point:
        x,y=point;draw.ellipse((x-radius,y-radius,x+radius,y+radius),outline=color,width=width)
        draw.line((x-radius,y,x+radius,y),fill=color,width=width)
        draw.line((x,y-radius,x,y+radius),fill=color,width=width)


def overlay(image,box,result,kinds,human=None):
    from PIL import ImageDraw
    canvas=image.crop(box);draw=ImageDraw.Draw(canvas)
    local=lambda p:[p[0]-box[0],p[1]-box[1]] if p else None
    width=max(2,round(min(canvas.size)/180));radius=max(4,width*2)
    for kind,color in (('pupil','#00ff88'),('reflex','#ff4242')):
        if kind in kinds:mark(draw,local(result.get(kind)),color,width,radius)
    edges=result.get('iris_edges')
    if 'iris' in kinds and edges:
        a,b=map(local,edges);cx,cy=(a[0]+b[0])/2,(a[1]+b[1])/2;r=math.dist(a,b)/2
        draw.ellipse((cx-r,cy-r,cx+r,cy+r),outline='#459bff',width=width)
        draw.line((tuple(a),tuple(b)),fill='#ffdc55',width=width)
        mark(draw,[cx,cy],'#ffdc55',width,radius)
        for p in (a,b):mark(draw,p,'#459bff',width,radius)
    if 'vector' in kinds and result.get('pupil') and result.get('reflex'):
        draw.line((tuple(local(result['pupil'])),tuple(local(result['reflex']))),fill='white',width=width)
    if human:
        for kind in ('pupil','reflex','iris_left','iris_right'):
            p=human.get(kind)
            if p:mark(draw,local(p),'white',width,radius+3)
    return canvas


def panel(image,title,subtitle='',size=(360,235)):
    from PIL import Image,ImageDraw,ImageOps
    canvas=Image.new('RGB',size,'#202329');draw=ImageDraw.Draw(canvas)
    draw.text((8,7),title,fill='white')
    if image is not None:
        fitted=ImageOps.contain(image.convert('RGB'),(size[0]-12,size[1]-57))
        canvas.paste(fitted,((size[0]-fitted.width)//2,30+(size[1]-57-fitted.height)//2))
    else:draw.text((20,95),'UNAVAILABLE - no trustworthy ROI',fill='#ffbb66')
    draw.text((8,size[1]-20),subtitle[:65],fill='#dddddd')
    return canvas


def decode(pr_model,image,box,side,torch,device,size=192):
    import numpy as np
    from PIL import Image
    result={'bbox':box,'pupil':None,'reflex':None,'raw_predictions':{},'heatmap_transforms':{}}
    if not box:return result,{}
    crop,t=crop_input(image,box,side);array,letterbox=prepare(crop,size)
    with torch.no_grad():heat,flags=pr_model(torch.tensor(array[None]).to(device));prob=heat.flatten(2).softmax(-1).reshape_as(heat)
    maps={}
    for j,kind in enumerate(('pupil','reflex')):
        flat=prob[0,j].argmax().item();p=inverse([flat%size,flat//size],letterbox);source=to_source(p,t)
        visibility_probs=flags[0,j].softmax(0).cpu().tolist();visibility=('visible','occluded','not_visible')[max(range(3),key=lambda i:visibility_probs[i])]
        valid=0<=p[0]<crop.width and 0<=p[1]<crop.height and 0<=source[0]<image.width and 0<=source[1]<image.height
        result['raw_predictions'][kind]={'peak_xy':source,'in_crop_and_source':valid,'visibility':visibility,'visibility_probabilities':visibility_probs}
        result[kind]=source if valid and visibility=='visible' else None
        values=prob[0,j].cpu().numpy(); gray=Image.fromarray(np.round(values/values.max()*255).astype('uint8'))
        maps[kind+f'_model{size}']=gray
        sx,sy,left,top=letterbox;w,h=round(crop.width*sx),round(crop.height*sy)
        source_map=gray.crop((left,top,left+w,top+h)).resize(crop.size,Image.Resampling.BILINEAR)
        if t['horizontal_flip']:source_map=source_map.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        maps[kind]=source_map
        result['heatmap_transforms'][kind]={'crop':t,'letterbox':letterbox,'normalization':'spatial softmax divided by max for visualization only'}
    return result,maps


def main():
    import torch
    from PIL import Image,ImageDraw
    assert not OUT.exists(),'Never overwrite an export'
    completion=json.loads((RUN/'completion.json').read_text())
    for n,h in completion['checkpoints'].items():assert digest(RUN/n)==h
    manifest=json.loads((WORK/'manifest.json').read_text(encoding='utf-8'))['items'];assert len(manifest)==618
    reviews={r['image_id']:r for r in read_jsonl(WORK/'reviews.jsonl')}
    train={r['image_id'] for r in json.loads((RUN/'snapshot.json').read_text(encoding='utf-8'))['records']}
    old=json.loads((IRIS_PRIOR/'snapshot.json').read_text(encoding='utf-8'))
    iris_rois={r['image_id']:r['eyes'] for r in old['training_images']+old['inference_images']}
    baseline={r['image_id']:r for r in read_jsonl(WORK/'proposals.jsonl')}
    protected=json.loads((RUN/'protected_after.json').read_text())
    for p in list(protected):protected[p]=digest(resolve_workspace_path(ROOT/p))
    for p in RUN.rglob('*'):
        if p.is_file():protected[str(p.relative_to(ROOT))]=digest(p)
    for item in manifest:
        path=item['source_paths'][0];assert digest(resolve_workspace_path(ROOT/path))==item['sha256'];protected[path]=item['sha256']
    OUT.mkdir();(OUT/'per_image').mkdir();(OUT/'contact_sheets').mkdir();(OUT/'process_panels').mkdir()
    write_json(OUT/'protected_before.json',protected)
    write_json(OUT/'config.json',{'images':618,'checkpoints':completion['checkpoints'],'run':str(RUN.relative_to(ROOT)),
               'ground_truth_used_for_inference':False,'rotate_unwarp':False,'independent_evaluation':False,
               'iris_circle':'derived visualization from two predicted edges, not segmentation',
               'heatmaps':'actual pupil/reflex spatial softmax; divided by max for display; not segmentation',
               'source_coordinates':'stored pixels without EXIF rotation; crop offset and letterbox saved',
               'active_proposals_changed':False})
    torch.set_num_threads(4);device='cuda' if torch.cuda.is_available() else 'cpu'
    pr=network(torch,spatial_logits=True,targets=2).to(device)
    pr.load_state_dict(torch.load(RUN/'pupil_reflex_final.pt',map_location=device,weights_only=True)['state_dict']);pr.eval()
    iris=stable_model(torch,torch.load(INITIAL,map_location='cpu',weights_only=True)).to(device)
    iris.load_state_dict(torch.load(RUN/'iris_final.pt',map_location=device,weights_only=True)['state_dict']);iris.eval()
    entries=[];sheets=[];counts=Counter();predictions=[]
    for index,item in enumerate(manifest,1):
        key=item['image_id'];review=reviews.get(key);group=review.get('group',item['group']) if review else item['group']
        folder=OUT/'per_image'/group/key;folder.mkdir(parents=True)
        source=resolve_workspace_path(ROOT/item['source_paths'][0]);shutil.copy2(source,folder/('00_original'+source.suffix))
        with Image.open(source) as im:image=im.convert('RGB')
        base=baseline[key];result={'image_id':key,'source_name':source.name,'source_sha256':item['sha256'],
                'group':group,'group_provenance':'human/source label; not model diagnosis','training_exposed':key in train,
                'human_reviewed':bool(review and review['decision']=='reviewed'),'coordinate_space':'stored_source_pixels',
                'requires_human_review':True,'automatically_accepted':False,'eyes':{}}
        process=Image.new('RGB',(2160,525),'#202329');draw=ImageDraw.Draw(process)
        draw.text((10,8),f'{index:03d} {source.name} | AI PROPOSALS | '+('TRAIN EXPOSED' if key in train else 'UNREVIEWED / REVIEW ONLY'),fill='white')
        full=image.copy();full_draw=ImageDraw.Draw(full)
        for side_index,side in enumerate(('image_left','image_right')):
            eye_dir=folder/side;eye_dir.mkdir()
            if base.get('method')=='FaceMesh_eye_ROI':box=base.get(side,{}).get('bbox')
            elif min(image.size)<=400 or image.width/image.height>1.35:
                mid=image.width//2;box=[0,0,mid,image.height] if side=='image_left' else [mid,0,image.width,image.height]
            else:box=None
            box=list(map(int,box)) if box else None
            eye,maps=decode(pr,image,box,side,torch,device)
            iris_box=iris_rois[key][side]['bbox'];edges=predict_geometry(iris,image,{'bbox':iris_box},side,torch,device)
            eye.update(iris_edges=edges,iris_bbox=iris_box,iris_scale_valid=False,iris_source='review163_incremental_CNN')
            if edges:
                eye['iris_center']=[(edges[0][0]+edges[1][0])/2,(edges[0][1]+edges[1][1])/2];eye['iris_diameter_px']=math.dist(*edges);counts['iris_available']+=1
            else:counts['iris_unavailable']+=1
            for kind in ('pupil','reflex'):counts[kind+'_available' if eye[kind] else kind+'_unavailable']+=1
            if eye['pupil'] and eye['reflex']:
                dx,dy=eye['reflex'][0]-eye['pupil'][0],eye['reflex'][1]-eye['pupil'][1]
                eye['geometry']={'dx_px':dx,'dy_px':dy,'distance_px':math.hypot(dx,dy),
                                 'distance_over_predicted_iris_radius':math.hypot(dx,dy)/(eye['iris_diameter_px']/2) if edges else None,
                                 'physical_mm':None,'clinical_angle_degrees':None}
            display_box=box or iris_box
            images={}
            if display_box:
                images['crop']=image.crop(display_box);images['crop'].save(eye_dir/'01_eye_crop.png')
                for name,kinds in (('pupil',('pupil',)),('iris',('iris',)),('reflex',('reflex',)),('combined',('pupil','iris','reflex','vector'))):
                    images[name]=overlay(image,display_box,eye,kinds);images[name].save(eye_dir/({'pupil':'03_pupil','iris':'04_iris','reflex':'06_reflex','combined':'07_combined'}[name]+'.png'))
                if iris_box:image.crop(iris_box).save(eye_dir/'04_iris_model_crop.png')
                if review and review['decision']=='reviewed':overlay(image,display_box,eye,('pupil','iris','reflex','vector'),review['eyes'][side]).save(eye_dir/'08_human_comparison_white.png')
                roi=images['crop'].copy();roi_draw=ImageDraw.Draw(roi)
                if iris_box:roi_draw.rectangle([iris_box[0]-display_box[0],iris_box[1]-display_box[1],iris_box[2]-display_box[0],iris_box[3]-display_box[1]],outline='cyan',width=max(2,roi.width//200))
                images['roi']=roi
            for kind in ('pupil','reflex'):
                if kind in maps:
                    maps[kind].save(eye_dir/('02_pupil_heatmap.png' if kind=='pupil' else '05_reflex_heatmap.png'))
                    maps[kind+'_model192'].save(eye_dir/(kind+'_model192_heatmap.png'))
            labels=[('roi','01 Crop / cyan iris ROI'),('pupil_heat','02 Pupil CNN heatmap'),('pupil','03 Pupil center'),('iris','04 Iris edges / derived circle'),('reflex_heat','05 Reflex CNN heatmap'),('combined','06 Pupil + iris + reflex + vector')]
            for col,(name,title) in enumerate(labels):
                picture=maps.get('pupil') if name=='pupil_heat' else maps.get('reflex') if name=='reflex_heat' else images.get(name)
                subtitle=side+(' | NO IRIS' if name=='iris' and not edges else ' | MODEL PROPOSAL')
                process.paste(panel(picture,title,subtitle),(col*360,38+side_index*235))
            small=Image.new('RGB',(1080,265),'#202329');ImageDraw.Draw(small).text((8,7),f'{index:03d} {source.name} {side}',fill='white')
            for col,(name,title) in enumerate((('roi','ROI'),('pupil_heat','Actual pupil heatmap'),('combined','AI combined overlay'))):
                picture=maps.get('pupil') if name=='pupil_heat' else images.get(name)
                small.paste(panel(picture,title,'TRAIN FIT ONLY' if key in train else 'PROPOSAL - HUMAN REVIEW'),(col*360,30))
            sheets.append(small)
            for kind,color in (('pupil','#00ff88'),('reflex','#ff4242')):mark(full_draw,eye[kind],color,max(2,image.width//400),max(4,image.width//200))
            if edges:
                cx,cy=eye['iris_center'];r=eye['iris_diameter_px']/2
                full_draw.ellipse((cx-r,cy-r,cx+r,cy+r),outline='#459bff',width=max(2,image.width//400))
            result['eyes'][side]=eye
        full.save(folder/'09_full_image_overlay.jpg',quality=95)
        process.save(folder/'10_process.jpg',quality=93)
        process.save(OUT/'process_panels'/f'{index:03d}_{key}.jpg',quality=93)
        write_json(folder/'predictions.json',result)
        predictions.append(result)
        entries.append({'image_id':key,'name':source.name,'group':group,'path':str((folder/'10_process.jpg').relative_to(OUT)).replace('\\','/'),'metadata':str((folder/'predictions.json').relative_to(OUT)).replace('\\','/')})
        if len(sheets)>=10:
            sheet=Image.new('RGB',(2160,1325),'#202329')
            for n,tile in enumerate(sheets):sheet.paste(tile,((n%2)*1080,(n//2)*265))
            sheet.save(OUT/'contact_sheets'/f'page_{(index+4)//5:03d}.jpg',quality=93);sheets=[]
        if index%25==0:print(json.dumps({'exported_images':index,'total':618,'counts':dict(counts)}),flush=True)
    if sheets:
        sheet=Image.new('RGB',(2160,math.ceil(len(sheets)/2)*265),'#202329')
        for n,tile in enumerate(sheets):sheet.paste(tile,((n%2)*1080,(n//2)*265))
        sheet.save(OUT/'contact_sheets'/'page_124.jpg',quality=93)
    write_json(OUT/'results.json',predictions);write_json(OUT/'manifest.json',entries)
    cards=''.join(f'<article><h3>{html.escape(r["name"])} · {r["group"]}</h3><a href="{r["path"]}"><img loading="lazy" src="{r["path"]}"></a><p><a href="{r["metadata"]}">Coordinates and transforms</a></p></article>' for r in entries)
    (OUT/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Hirschberg 618 process images</title><style>body{background:#202329;color:white;font-family:Arial;margin:20px}article{margin:25px 0}img{width:100%;height:auto}a{color:#8dcaff}</style><h1>618 images — pupil / iris / reflex</h1><p>AI proposals only. Green=pupil; red=reflex; blue=derived iris circle; yellow=iris edges; white=human reference or vector. Actual CNN heatmaps are not segmentation masks. Training-exposed images are marked. No diagnosis.</p>'+cards,encoding='utf-8')
    current={p:digest(resolve_workspace_path(ROOT/p)) for p in protected};changes=[p for p in protected if protected[p]!=current[p]]
    write_json(OUT/'protected_after.json',current)
    assert not changes,changes
    write_json(OUT/'completion.json',{'images':618,'eyes':1236,'counts':dict(counts),'contact_sheets':124,'protected_files':len(protected),'protected_changes':changes,'device':device,'checkpoints':completion['checkpoints'],'active_tool_unchanged':True,'script_sha256':digest(Path(__file__))})
    (OUT/'README.md').write_text('# Hirschberg — all618 process export\n\nOpen index.html or process_panels for per-image two-eye processes; contact_sheets contains124 pages,10 eyes/page except final. '
        'per_image/<group>/<image_id>: byte-identical original, source-resolution crops, actual pupil/reflex heatmaps (source view and model192), '
        'separate pupil/iris/reflex overlays, combined geometry, human white references when reviewed, coordinates and invertible transforms.\n\n'
        'Green=pupil,red=reflex,blue=iris circle derived from two regression edges,yellow=iris midpoint/edges,white=vector or human reference. '
        'Iris circle is not segmented boundary. Heatmaps use spatial softmax normalized by peak for display, not binary masks or calibrated probabilities. '
        'Null/hidden/out-of-crop points are not forced. Missing ROI eyes remain in outputs. No image rotation/unwarp; display panels letterbox without distortion. '
        '163 images are training-exposed,455 are offline proposals, not independent clinical validation. No disease classifier or active tool changes. '
        'Source,annotation,old checkpoints preserved with SHA256.\n',encoding='utf-8')
    print(json.dumps({'completed':str(OUT),'counts':dict(counts),'protected_files':len(protected)}),flush=True)


if __name__=='__main__':main()
