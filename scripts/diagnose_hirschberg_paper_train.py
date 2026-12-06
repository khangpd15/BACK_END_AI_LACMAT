"""TRAIN-ONLY, two-phase cause analysis of the already-frozen paper HSV pipeline."""
import argparse
import hashlib
import json
import math
import random
import re
from collections import Counter,defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.workspace_paths import resolve_workspace_path
import numpy as np
import cv2
from PIL import Image,ImageDraw,ImageFont
from research.hirschberg_localization.data import ROOT,sha,image_path,latest
from research.hirschberg_localization.eye_crops import crop_eye,to_crop,to_source
from research.hirschberg_localization.geometry import radius_from_endpoints,summarize
from scripts.hirschberg_localizer import prepare,network
from scripts.hirschberg_eye_localizer import predict_eyes
from scripts.hirschberg_paper_pupil_refinement import refine
from scripts.hirschberg_paper_pupil_refinement import __file__ as refiner_module
from scripts.hirschberg_label_only_pilot import MODEL

BASE=resolve_workspace_path(ROOT/'research/hirschberg_localization')
PRIOR=BASE/'audits/paper2023_pupil_refinement_v1'
LABEL_RUN=BASE/'runs/label_only_seed31415_v1'
REVIEW_LOG=resolve_workspace_path(ROOT/'data/processed/hirschberg_localization_reviews.jsonl')
ADJUDICATION=resolve_workspace_path(ROOT/'data/processed/hirschberg_train_pupil_adjudication_v1.jsonl')
SCALE_SNAPSHOT=LABEL_RUN/'scale_snapshot.jsonl'
PROTOCOL=BASE/'PAPER2023_PUPIL_REFINEMENT_PROTOCOL.md'
TRAIN_EYE_CACHE=BASE/'audits/train_pupil_crop_label_qc_v1/all_train_eyes.json'
OUT=BASE/'audits/train_paper_pupil_failure_diagnosis_v2'
TRAIN_LINE=re.compile(rb'"split"\s*:\s*"train"')
MODES=('uncorrected','corrected')


def read_train_eye_cache(include_gt=False):
    """TRAIN-only cache reader. Phase1 scans object boundaries and decodes only metadata values."""
    if include_gt:
        raw=json.loads(TRAIN_EYE_CACHE.read_text(encoding='utf-8'))
        assert len(raw)==268 and all(row.get('split')=='train' for row in raw)
        return raw
    payload=TRAIN_EYE_CACHE.read_bytes();objects=[];depth=0;start=None;quoted=False;escaped=False
    for i,byte in enumerate(payload):
        if quoted:
            if escaped:escaped=False
            elif byte==92:escaped=True
            elif byte==34:quoted=False
            continue
        if byte==34:quoted=True
        elif byte==123:
            if depth==0:start=i
            depth+=1
        elif byte==125:
            depth-=1
            if depth==0 and start is not None:objects.append(payload[start:i+1])
    assert len(objects)==268 and depth==0
    keys=('image','subject_id','eye','split','source','image_sha256','orientation')
    rows=[]
    for obj in objects:
        row={}
        for key in keys:
            match=re.search(rb'"'+key.encode()+rb'"\s*:\s*("(?:\\.|[^"\\])*")',obj)
            if match is None:raise ValueError(f'Missing train metadata field: {key}')
            row[key]=json.loads(match.group(1))
        if row['split']!='train':raise ValueError('Non-train record found in train-only cache')
        rows.append(row)
    return rows


def raw_roi_geometry(crop,seed,sx,sy):
    x0,y0=math.floor(seed[0]-32/sx),math.floor(seed[1]-32/sy)
    x1,y1=math.ceil(seed[0]+32/sx),math.ceil(seed[1]+32/sy)
    raw=[x0,y0,x1,y1]
    if not(0<=x0<x1<=crop.width and 0<=y0<y1<=crop.height):return raw,None
    dx,dy=math.floor(.2*(x1-x0)),math.floor(.24*(y1-y0))
    return raw,[x0+dx,y0+dy,x1-dx,y1-dy]


def image_type(image):
    w,h=image.size;ratio=w/h
    if abs(ratio-1)<.03 and max(w,h)<=512:return 'low_resolution_square'
    if ratio>1.5:return 'landscape_crop'
    if ratio<.67:return 'portrait_crop'
    return 'other_aspect_crop'


def protected_map(train_paths,log_path):
    baseline=json.loads((PRIOR/'protected_before.json').read_text(encoding='utf-8'))
    protected={};excluded=Counter();exclude_examples=defaultdict(list)
    image_suffixes={'.png','.jpg','.jpeg','.bmp','.webp','.tif','.tiff'}
    for key in baseline:
        norm=key.replace('\\','/').casefold();parts=norm.split('/')
        if 'new_data_images_full_face' in parts or any('fullface12' in part for part in parts):reason='reserved_fullface12'
        elif Path(norm).suffix in image_suffixes and any(part in {'datasets','datasets_by_pedseye_manifest','dataset_by_pedseye_manifest','harschberg_data_detect','cropped_img','processed'} for part in parts) and key not in train_paths:
            reason='non_train_source_image'
        else:reason=None
        if reason:
            excluded[reason]+=1
            if len(exclude_examples[reason])<12:exclude_examples[reason].append(key)
        else:
            path=Path(key) if Path(key).is_absolute() else resolve_workspace_path(ROOT/key)
            if path.is_file():protected[key]=sha(path)
            else:raise FileNotFoundError(key)
    if log_path.is_file():protected[log_path.relative_to(ROOT).as_posix()]=sha(log_path)
    return protected,{'excluded_from_hash_read_to_honor_train_only':dict(excluded),'examples':dict(exclude_examples)}


def model_seed(model,image,row,torch):
    preds=predict_eyes(model,image,row['orientation'],192,torch,'cpu');out={}
    for eye in ('od','os'):
        crop,t=crop_eye(image,eye,row['orientation']);array,lb=prepare(crop,192)
        sx,sy,left,top=lb;p=preds[eye+'_pupil'];r=preds[eye+'_reflex']
        out[eye]={'crop_transform':t,'letterbox':lb,'crop_size':[crop.width,crop.height],
                  'seed_pupil_source_xy':p['peak_xy'],'seed_reflex_source_xy':r['peak_xy'],
                  'seed_pupil_crop_xy':to_crop(p['peak_xy'],t),'seed_reflex_crop_xy':to_crop(r['peak_xy'],t),
                  'pupil_visibility_proposal':p['visibility'],'reflex_visibility_proposal':r['visibility'],
                  'pupil_in_crop':p['in_image'],'reflex_in_crop':r['in_image'],'scale_xy':[sx,sy]}
    return out


def run_one(crop,eye_data):
    sx,sy=eye_data['scale_xy'];raw,trim=raw_roi_geometry(crop,eye_data['seed_pupil_crop_xy'],sx,sy)
    result={'seed_window_crop_xyxy':raw,'trimmed_roi_crop_xyxy':trim,'raw_contour_center_source_xy':None,
            'raw_contour_radius_source_px':None,'mask_png':None,'selected_contour_roi_xy':None,
            'external_contours':0,'mode':{},'rgb_crop_size':[crop.width,crop.height]}
    for mode in MODES:
        if not(eye_data['pupil_visibility_proposal']=='visible' and eye_data['reflex_visibility_proposal']=='visible' and eye_data['pupil_in_crop'] and eye_data['reflex_in_crop']):
            result['mode'][mode]={'reason':'cnn_not_visible_or_out_of_crop'};continue
        xy,info=refine(crop,eye_data['seed_pupil_crop_xy'],eye_data['seed_reflex_crop_xy'],sx,sy,mode=='corrected')
        result['mode'][mode]={**info,'accepted':xy is not None,'proposal_crop_xy':xy,'reason':info['reason']}
    if trim is None:
        if all(v['reason']!='cnn_not_visible_or_out_of_crop' for v in result['mode'].values()):
            for mode in MODES:result['mode'][mode]={'reason':'seed_window_outside_crop','accepted':False,'proposal_crop_xy':None}
        return result
    x0,y0,x1,y1=trim
    rgb=np.asarray(crop)[y0:y1,x0:x1]
    mask=cv2.inRange(cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV),np.array([30,0,0],np.uint8),np.array([179,255,100],np.uint8))
    result['mask_png']=cv2.imencode('.png',mask)[1].tobytes().hex()
    contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    result['external_contours']=len(contours)
    if contours:
        contour=max(contours,key=cv2.contourArea);center,radius=cv2.minEnclosingCircle(contour)
        result['selected_contour_roi_xy']=contour.reshape(-1,2).astype(int).tolist()
        result['raw_contour_center_source_xy']=[center[0]+x0+eye_data['crop_transform']['bbox'][0],center[1]+y0]
        if eye_data['crop_transform']['horizontal_flip']:
            result['raw_contour_center_source_xy'][0]=eye_data['crop_transform']['bbox'][2]-1-(center[0]+x0)
        result['raw_contour_radius_source_px']=radius
    return result


def phase1():
    if OUT.exists():raise ValueError('Refusing to overwrite diagnosis run')
    import torch
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    # Cache has train eyes only. Phase1 retains no labels, scales or error fields.
    source_rows=read_train_eye_cache(include_gt=False)
    images={}
    for r in source_rows:images.setdefault(r['image'],r)
    assert len(images)==134,len(images)
    metas=[]
    for name,r in images.items():
        metas.append({'relative_path':name,'image_sha256':r['image_sha256'],'orientation':r['orientation'],
                      'subject_id':r['subject_id'],'dataset_subfolder':Path(name).parent.name,
                      'split':'train','source':r['source']})
    assert all(r['split']=='train' for r in metas)
    train_paths={r['relative_path'] for r in metas};protected,exclusions=protected_map(train_paths,REVIEW_LOG)
    current=json.loads((PRIOR/'config.json').read_text(encoding='utf-8'))
    assert sha(PROTOCOL)==current['protocol_sha256'] and sha(Path(refiner_module))==current['refiner_sha256']
    assert sha(MODEL)==current['model_sha256']
    cp=__import__('torch').load(MODEL,map_location='cpu',weights_only=True)
    assert cp['architecture']=='tiny_unet_eye_v3' and cp['size']==192
    model=network(torch,spatial_logits=True,targets=2);model.load_state_dict(cp['state_dict']);model.eval()
    OUT.mkdir(parents=True);(OUT/'masks').mkdir();meta_out=[];per_eye=[]
    from PIL import Image
    for image_idx,row in enumerate(metas):
        assert sha(image_path(row['relative_path']))==row['image_sha256']
        with Image.open(image_path(row['relative_path'])) as im:image=im.convert('RGB')
        type_name=image_type(image);seed=model_seed(model,image,row,torch)
        meta_out.append({**row,'source':row['relative_path'].split('/')[0],'image_type':type_name,'source_size':[image.width,image.height],
                         'gray_like':float(np.asarray(image.convert('RGB'),dtype=np.float32).std(axis=2).mean())<1.})
        for eye in ('od','os'):
            crop,_=crop_eye(image,eye,row['orientation']);eye_data=seed[eye];run=run_one(crop,eye_data)
            # Store binary masks separately; diagnosis JSON stays compact and GT-free.
            if run['mask_png'] is not None:
                raw=bytes.fromhex(run.pop('mask_png'));name=f'{image_idx:03}_{eye}.png';(OUT/'masks'/name).write_bytes(raw);run['mask_file']='masks/'+name
            else:run.pop('mask_png',None)
            per_eye.append({'image_idx':image_idx,'image':row['relative_path'],'image_sha256':row['image_sha256'],'subject_id':row['subject_id'],
                            'split':'train','source':row['source'],'image_type':type_name,'dataset_subfolder':row['dataset_subfolder'],
                            'eye':eye,**eye_data,**run})
        if (image_idx+1)%10==0:print(json.dumps({'phase':'inference_no_GT','train_images':image_idx+1,'total':134}),flush=True)
    assert len(per_eye)==268
    config={'protocol_sha256':sha(PROTOCOL),'frozen_method_config_sha256':sha(PRIOR/'config.json'),'refiner_sha256':sha(Path(refiner_module)),
            'model_sha256':sha(MODEL),'train_annotation_log_sha256':sha(REVIEW_LOG),'train_images':134,'train_eyes':268,
            'modes':list(MODES),'seed_source':'retained CNN pupil argmax, retained CNN reflex argmax',
            'phase1_gt_opened':False,'test_used':False,'validation_used':False,'fullface12_used':False,
            'protected_count':len(protected),'protected_exclusion_policy':exclusions}
    (OUT/'train_manifest_no_GT.json').write_text(json.dumps(meta_out,indent=2),encoding='utf-8')
    (OUT/'diagnostics_no_GT.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in per_eye),encoding='utf-8')
    (OUT/'protected_before.json').write_text(json.dumps(protected,indent=2),encoding='utf-8')
    (OUT/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    print(json.dumps({'phase':'inference_complete_no_GT','eyes':len(per_eye),'protected_count':len(protected),'protected_exclusions':exclusions,
                      'method_reasons':dict(Counter(r['mode']['corrected']['reason'] for r in per_eye))},indent=2),flush=True)


def panel(image,eye,diagnostic,gt=None,mode='corrected',width=400,height=310):
    from PIL import ImageOps
    crop,_=crop_eye(image,eye,gt['orientation'] if gt else diagnostic['orientation'])
    rgb=np.asarray(crop).copy();canvas=Image.new('RGB',(width*4,height+46),(25,27,31));draw=ImageDraw.Draw(canvas)
    sx=min((width-16)/crop.width,(height-16)/crop.height);w,h=max(1,round(crop.width*sx)),max(1,round(crop.height*sx))
    # True geometric aspect, same original eye crop in every source-space panel.
    resized=Image.fromarray(rgb).resize((w,h),Image.Resampling.LANCZOS);left=(width-w)//2;top=31+(height-h)//2
    def paste_source(im,xslot):canvas.paste(im.resize((w,h),Image.Resampling.NEAREST if im.mode=='L' else Image.Resampling.LANCZOS),(xslot*width+left,top))
    xslot=0;source=Image.fromarray(rgb);d=ImageDraw.Draw(source);raw=diagnostic['seed_window_crop_xyxy'];trim=diagnostic['trimmed_roi_crop_xyxy']
    x0,y0,x1,y1=diagnostic['crop_transform']['bbox'];
    for box,color,style in ((raw,'cyan',None),(trim,'yellow',None)):
        if box:
            a,b,c,e=box;d.rectangle((a,b,c,e),outline=color,width=2)
    seed=diagnostic['seed_pupil_crop_xy'];d.ellipse((seed[0]-4,seed[1]-4,seed[0]+4,seed[1]+4),outline='red',width=2)
    paste_source(source,0);draw.text((xslot*width+8,8),'(a) Crop + ROI + CNN seed',fill='white')
    xslot=1;maskpath=diagnostic.get('mask_file');fullmask=Image.new('L',(crop.width,crop.height),0)
    if maskpath:
        mask=Image.open(OUT/maskpath).convert('L');box=trim;fullmask.paste(mask,(box[0],box[1]))
    paste_source(fullmask,xslot);draw.text((xslot*width+8,8),'(b) Frozen HSV mask',fill='white')
    xslot=2;contourview=source.copy();d=ImageDraw.Draw(contourview)
    c=diagnostic['selected_contour_roi_xy'];box=trim
    if c and box:
        pts=[(box[0]+p[0],box[1]+p[1]) for p in c]
        if len(pts)>=2:d.line(pts+[pts[0]],fill='magenta',width=2)
        rawcenter=diagnostic['raw_contour_center_source_xy'];local=to_crop(rawcenter,diagnostic['crop_transform'])
        rad=diagnostic['raw_contour_radius_source_px'];d.ellipse((local[0]-rad,local[1]-rad,local[0]+rad,local[1]+rad),outline='lime',width=2)
    paste_source(contourview,xslot);draw.text((xslot*width+8,8),f'(c) Selected contour + raw min-circle ({mode})',fill='white')
    xslot=3;truthview=source.copy();d=ImageDraw.Draw(truthview)
    if gt:
        for kind,color in (('pupil','lime'),('reflex','orange')):
            point=gt['points'][kind]
            if point['visibility']=='visible':
                pt=to_crop(point['xy'],diagnostic['crop_transform']);d.line((pt[0]-5,pt[1],pt[0]+5,pt[1]),fill=color,width=2);d.line((pt[0],pt[1]-5,pt[0],pt[1]+5),fill=color,width=2)
    paste_source(truthview,xslot);draw.text((xslot*width+8,8),'(d) POST-RUN GT overlay; green pupil / orange reflex',fill='white')
    draw=ImageDraw.Draw(canvas);draw.text((width*3+8,height+16),'GT shown only after inference',fill='white')
    return canvas


def phase2():
    if not (OUT/'diagnostics_no_GT.jsonl').exists():raise FileNotFoundError('Run phase1 before loading train GT')
    # Only decode train records from the JSONL; other split rows are neither parsed nor used.
    rows=read_train_eye_cache(include_gt=True);assert len(rows)==268
    rowmap={(r['image'],r['eye']):r for r in rows}
    changes=json.loads((LABEL_RUN/'label_changes.json').read_text(encoding='utf-8'));assert len(changes)==14
    for change in changes:
        row=rowmap[change['image'],change['eye']];old=row['points']['pupil'];assert old==change['pupil_old']
        row['points']['pupil']=change['pupil_new']
    assert all(r['split']=='train' for r in rows)
    # Iris scale and final adjudicated labels are now available, post-inference.
    train_eye_cache=rowmap
    # Post-run only: load train GT and attach to frozen inference records.
    diag=[json.loads(line) for line in (OUT/'diagnostics_no_GT.jsonl').read_text(encoding='utf-8').splitlines() if line]
    assert len(diag)==268 and all(r['split']=='train' for r in diag)
    lookup={(r['image'],r['eye']):r for r in diag}
    bymode={m:[] for m in MODES};all_stats=[];folder=OUT/'diagnostic_panels';folder.mkdir()
    for idx,d in enumerate(diag):
        eye=d['eye'];row=train_eye_cache[d['image'],eye];scale=row;radius=None
        with Image.open(image_path(d['image'])) as im:image=im.convert('RGB')
        if scale.get('iris_diameter_input_px') is not None:
            radius=float(scale['iris_diameter_input_px'])/(2*d['scale_xy'][0])
        gt=row['points']['pupil'];reflex=row['points']['reflex'];center=d['raw_contour_center_source_xy']
        contour_error=math.dist(center,gt['xy']) if center is not None and gt['visibility']=='visible' else None
        result={**d,'gt_pupil':gt,'gt_reflex':reflex,'iris_radius_px':radius,'contour_center_error_px':contour_error,
                'contour_center_error_over_iris':contour_error/radius if contour_error is not None and radius else None,
                'gt_pair_visibility':'paired' if gt['visibility']=='visible' and reflex['visibility']=='visible' else 'unpaired',
                'gate_bucket':d['mode']['corrected']['reason']}
        all_stats.append(result)
        for mode in MODES:
            branch=d['mode'][mode];xy=branch.get('proposal_crop_xy')
            proposal_source=to_source(xy,d['crop_transform']) if xy is not None else None
            status=branch['reason'];(bymode[mode]).append({'image':d['image'],'eye':eye,'subject_id':d['subject_id'],'source':d['source'],
                'image_type':d['image_type'],'dataset_subfolder':Path(d['image']).parent.name,'pupil_visibility':gt['visibility'],
                'reason':status,'accepted':bool(branch.get('accepted',False)),
                'contour_exists':d['selected_contour_roi_xy'] is not None,
                'contour_error_px':contour_error,'contour_error_over_iris':result['contour_center_error_over_iris'],
                'contour_gate_rejected':d['selected_contour_roi_xy'] is not None and status not in ('accepted','accepted_corrected'),
                'proposal_source_xy':proposal_source,
                'proposal_error_px':math.dist(proposal_source,gt['xy']) if proposal_source is not None and gt['visibility']=='visible' else None,
                'proposal_error_over_iris':math.dist(proposal_source,gt['xy'])/radius if proposal_source is not None and gt['visibility']=='visible' and radius else None})
        if idx<0:pass
        # Required image set: both algorithm branches, same source crop/ROI/seed/GT.
        for mode in MODES:
            canvas=panel(image,eye,d,{'points':row['points'],'orientation':row['orientation']},mode)
            canvas.save(folder/f'{idx:03}_{eye}_{mode}.jpg',quality=88)
    counts={}
    for mode,values in bymode.items():
        counts[mode]={'eyes':len(values),'accepted':sum(x['accepted'] for x in values),
                      'rejected_by_reason':dict(Counter(x['reason'] for x in values)),
                      'by_source':{},'by_eye':{},'by_image_type':{},'by_dataset_subfolder':{},'by_pupil_visibility':{},
                      'contour_exists':sum(x['contour_exists'] for x in values),
                      'contour_gate_rejected':sum(x['contour_gate_rejected'] for x in values)}
        for field,key in (('source','by_source'),('eye','by_eye'),('image_type','by_image_type'),('dataset_subfolder','by_dataset_subfolder'),('pupil_visibility','by_pupil_visibility')):
            grouped=defaultdict(list)
            for x in values:grouped[str(x[field])].append(x)
            counts[mode][key]={g:{'eyes':len(v),'accepted':sum(x['accepted'] for x in v),'rejected':len(v)-sum(x['accepted'] for x in v),
                'contour_exists':sum(x['contour_exists'] for x in v),'reasons':dict(Counter(x['reason'] for x in v))} for g,v in grouped.items()}
        counts[mode]['all_contour_center_error_px']=summarize([x['contour_error_px'] for x in values if x['contour_error_px'] is not None])
        counts[mode]['all_contour_center_error_over_iris']=summarize([x['contour_error_over_iris'] for x in values if x['contour_error_over_iris'] is not None])
        counts[mode]['rejected_contour_center_error_px']=summarize([x['contour_error_px'] for x in values if x['contour_gate_rejected'] and x['contour_error_px'] is not None])
        counts[mode]['rejected_contour_center_error_over_iris']=summarize([x['contour_error_over_iris'] for x in values if x['contour_gate_rejected'] and x['contour_error_over_iris'] is not None])
    # Fixed, auditable cause sample uses the corrected branch's frozen primary gate.
    cause_groups={g:[r for r in all_stats if r['mode']['corrected']['reason']==g] for g in ('contour_touches_ROI_border','shape_or_area_gate')}
    seed=31415;sampling={};cause_queue=[]
    for group,items in cause_groups.items():
        ordered=sorted(items,key=lambda r:(r['image'],r['eye']))
        if len(ordered)<=60:selected=ordered;method='all_cases'
        else:
            selected=sorted(random.Random(seed).sample(ordered,30),key=lambda r:(r['image'],r['eye']));method='random30'
        sampling[group]={'population':len(ordered),'selected':len(selected),'method':method,'seed':seed}
        cause_queue.extend({'image':r['image'],'eye':r['eye'],'source':r['source'],'image_type':r['image_type'],
             'primary_gate':group,'reason_label':None,'secondary_labels':[],'note':'','sampling_seed':seed,
             'gt_or_CNN_errors_shown_to_cause_reviewer':False} for r in selected)
    (OUT/'diagnostics.json').write_text(json.dumps(all_stats,indent=2,ensure_ascii=False),encoding='utf-8')
    (OUT/'coverage.json').write_text(json.dumps(counts,indent=2,ensure_ascii=False),encoding='utf-8')
    (OUT/'cause_sampling.json').write_text(json.dumps(sampling,indent=2,ensure_ascii=False),encoding='utf-8')
    (OUT/'cause_labels.json').write_text(json.dumps(cause_queue,indent=2,ensure_ascii=False),encoding='utf-8')
    # Cause panels omit human GT, regression/CNN errors, labels/classes and candidate coordinates.
    cause_dir=OUT/'cause_review';cause_dir.mkdir()
    train_manifest=json.loads((OUT/'train_manifest_no_GT.json').read_text(encoding='utf-8'))
    train_meta_by_path={r['relative_path']:r for r in train_manifest}
    for i,item in enumerate(cause_queue):
        d=lookup[item['image'],item['eye']];rowmeta=train_meta_by_path[item['image']]
        with Image.open(image_path(item['image'])) as im:image=im.convert('RGB')
        crop,_=crop_eye(image,item['eye'],rowmeta['orientation']);full=np.asarray(crop);roi=d['trimmed_roi_crop_xyxy'];maskfile=d.get('mask_file')
        source=Image.fromarray(full).copy();draw=ImageDraw.Draw(source);draw.rectangle(d['seed_window_crop_xyxy'],outline='cyan',width=3)
        if roi:draw.rectangle(roi,outline='yellow',width=3)
        seed=d['seed_pupil_crop_xy'];draw.ellipse((seed[0]-7,seed[1]-7,seed[0]+7,seed[1]+7),outline='red',width=3)
        masked=Image.new('L',crop.size,0)
        if maskfile:masked.paste(Image.open(OUT/maskfile).convert('L'),(roi[0],roi[1]))
        overlay=source.copy();odraw=ImageDraw.Draw(overlay);contour=d['selected_contour_roi_xy']
        if contour and roi:odraw.line([(roi[0]+p[0],roi[1]+p[1]) for p in contour]+[(roi[0]+contour[0][0],roi[1]+contour[0][1])],fill='magenta',width=3)
        panels=[source,Image.merge('RGB',(masked,masked,masked)),overlay]
        w,h=330,250;page=Image.new('RGB',(3*w,h+45),(25,27,31))
        for j,panelim in enumerate(panels):
            factor=min((w-6)/panelim.width,(h-8)/panelim.height);size=(round(panelim.width*factor),round(panelim.height*factor));resized=panelim.resize(size,Image.Resampling.NEAREST if panelim.mode=='L' else Image.Resampling.LANCZOS)
            page.paste(resized,(j*w+(w-size[0])//2,(h-size[1])//2))
        ImageDraw.Draw(page).text((6,h+8),f'Cause QC {i+1:02} | {item["eye"].upper()} | no GT or CNN error',fill='white')
        page.save(cause_dir/f'{i+1:02}.jpg',quality=88)
    old=json.loads((OUT/'protected_before.json').read_text(encoding='utf-8'));changes=[p for p,h in old.items() if not (resolve_workspace_path(ROOT/p)).is_file() or sha(resolve_workspace_path(ROOT/p))!=h]
    after={p:sha(resolve_workspace_path(ROOT/p)) for p in old}
    assert after==old, 'A protected input changed during diagnostic run'
    (OUT/'protected_after.json').write_text(json.dumps(after,indent=2),encoding='utf-8')
    summary={'train_images':134,'train_eyes':268,'modes':counts,'cause_sample':sampling,
             'protected_count':len(old),'protected_changes':changes,'test_used':False,'validation_used':False,'fullface12_used':False,
             'phase1_GT_opened_after_inference':True,'GT_was_not_available_to_ROI_seed_or_mask':True}
    (OUT/'completion.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    report=['# TRAIN-only diagnosis: frozen HSV/min-circle pupil failure','',
        'Phase1 ran all268 training eyes with labels unavailable; the inference-only diagnostics and mask PNGs were frozen before phase2 opened train GT. GT did not set crops, CNN seeds, ROIs, masks or contour selection.',
        '', '## Per-branch coverage','', '| Mode | Accepted | Rejected | Contours | Contours rejected by gate |', '|---|---:|---:|---:|---:|']
    for mode,v in counts.items():report.append(f'| {mode} | {v["accepted"]} | {v["eyes"]-v["accepted"]} | {v["contour_exists"]} | {v["contour_gate_rejected"]} |')
    report+=['','Frozen primary corrected branch rejection reasons: '+json.dumps(counts['corrected']['rejected_by_reason'],ensure_ascii=False),
             '', '## Source, eye, image type, data subfolder and pupil visibility','',json.dumps({m:{k:v[k] for k in ('by_source','by_eye','by_image_type','by_dataset_subfolder','by_pupil_visibility')} for m,v in counts.items()},indent=2,ensure_ascii=False),
             '', '## Raw contour center errors','',json.dumps({m:{k:v[k] for k in ('all_contour_center_error_px','all_contour_center_error_over_iris','rejected_contour_center_error_px','rejected_contour_center_error_over_iris')} for m,v in counts.items()},indent=2,ensure_ascii=False),
             '', 'These are minEnclosingCircle centers on the selected HSV contour, including gated-out contours. Error is computed only after inference using finalized human pupil label; normalized error uses train-only valid iris endpoints. Fallbacks are not counted as HSV contour proposals.',
             '', '## Manual cause sample','',json.dumps(sampling,indent=2),f'{len(cause_queue)} selected cause cases. cause_review panels exclude GT, source class, and CNN error. One cause label per eye; select uncertain when image evidence is insufficient. See cause_labels.json for coding template and seed.',
             '', 'Cause labels: ROI_too_tight, mask_merges_iris_or_lid_or_skin, pupil_dark_same_as_iris, reflex_breaks_contour, seed_offset_wrong, source_aspect_distortion, pupil_not_visible_or_occluded, capture_condition_different, other, uncertain.',
             '', '## Limitations','', 'Diagnosis is on TRAIN only and assigned by one reviewer. Sampling of failures is fixed; it does not estimate population-wide cause rates when a group exceeds30. Mask/contour evidence can suggest a cause but cannot prove causality. Contour GT errors are post-run descriptive, not used to tune frozen thresholds.',
             '', 'Protected hashes are checked as opaque bytes; held-out/fullface source image files are excluded from hash reads to honor the no-read split constraint. Exact protected inventory and exclusions are in config.json; 134 training images and all checkpoint/code/report artifacts are covered.',
             '',f'Protected SHA changes: {len(changes)}. No train/test/validation/fullface data were modified. Gates were not changed.']
    (OUT/'REPORT.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
    print(json.dumps({'eyes':268,'coverage':{m:{'accepted':v['accepted'],'rejected':v['eyes']-v['accepted'],'reasons':v['rejected_by_reason']} for m,v in counts.items()},
                      'cause_queue':len(cause_queue),'protected_count':len(old),'protected_changes':changes},indent=2),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--phase',choices=('inference','gt'),required=True);args=p.parse_args()
    phase1() if args.phase=='inference' else phase2()


if __name__=='__main__':main()
