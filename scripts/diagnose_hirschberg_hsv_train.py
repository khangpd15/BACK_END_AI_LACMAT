"""TRAIN-only instrumentation of frozen refiner; no changed decision thresholds."""
from collections import Counter,defaultdict
import copy
import json
import math
from pathlib import Path
import random
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.workspace_paths import resolve_workspace_path
import cv2
import numpy as np
from PIL import Image,ImageDraw
from research.hirschberg_localization.data import ROOT,sha,image_path
from research.hirschberg_localization.eye_crops import crop_eye,to_crop,to_source
from research.hirschberg_localization.geometry import summarize
from scripts.hirschberg_localizer import network
from scripts.hirschberg_eye_localizer import predict_eyes
from scripts.hirschberg_paper_pupil_refinement import refine,correct_extrema

BASE=resolve_workspace_path(ROOT/'research/hirschberg_localization')
FROZEN=BASE/'audits/paper2023_pupil_refinement_v1'
OUT=BASE/'audits/paper2023_hsv_train_diagnosis_v1'
EYES=BASE/'audits/train_pupil_crop_label_qc_v1/all_train_eyes.json'
LABELS=BASE/'runs/label_only_seed31415_v1/label_changes.json'
PROTOCOL=BASE/'PAPER2023_PUPIL_REFINEMENT_PROTOCOL.md'
MODEL=BASE/'runs/eye_crop_192_v1/best.pt'
SEED=271828


def stage_artifacts(crop,pupil,sx,sy,executed):
    """Read-only reconstruction for logging after frozen pipeline; never proposal input."""
    x0,y0=math.floor(pupil[0]-32/sx),math.floor(pupil[1]-32/sy)
    x1,y1=math.ceil(pupil[0]+32/sx),math.ceil(pupil[1]+32/sy)
    result={'seed_window_xyxy':[x0,y0,x1,y1],'roi_xyxy':None,'selected_contour':None,'mask':None,'raw_circle_local':None}
    if not executed or not (0<=x0<x1<=crop.width and 0<=y0<y1<=crop.height):return result
    dx,dy=math.floor(.2*(x1-x0)),math.floor(.24*(y1-y0));x0+=dx;x1-=dx;y0+=dy;y1-=dy
    rgb=np.asarray(crop)[y0:y1,x0:x1];mask=cv2.inRange(cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV),np.array([30,0,0],np.uint8),np.array([179,255,100],np.uint8))
    contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    result.update(roi_xyxy=[x0,y0,x1,y1],mask=mask)
    if contours:
        contour=max(contours,key=cv2.contourArea);(cx,cy),radius=cv2.minEnclosingCircle(contour)
        result.update(selected_contour=contour,raw_circle_local={'center':[cx+x0,cy+y0],'radius':radius})
    return result


def frame(image,width=360,height=320):
    factor=min(width/image.width,height/image.height);w,h=max(1,round(image.width*factor)),max(1,round(image.height*factor))
    output=Image.new('RGB',(width,height),'#171a20');left,top=(width-w)//2,(height-h)//2
    output.paste(image.resize((w,h),Image.Resampling.NEAREST if image.mode=='L' else Image.Resampling.BICUBIC),(left,top))
    return output,{'sx':w/image.width,'sy':h/image.height,'left':left,'top':top}


def paint(crop,art,gt,t):
    a=crop.copy();draw=ImageDraw.Draw(a)
    draw.rectangle(art['seed_window_xyxy'],outline='cyan',width=1)
    if art['roi_xyxy']:draw.rectangle(art['roi_xyxy'],outline='yellow',width=1)
    mask=Image.fromarray(art['mask']) if art['mask'] is not None else Image.new('L',(160,100))
    c=crop.copy();draw=ImageDraw.Draw(c)
    if art['selected_contour'] is not None:
        x0,y0,*_=art['roi_xyxy'];vertices=[(float(p[0][0])+x0,float(p[0][1])+y0) for p in art['selected_contour']]
        if len(vertices)>1:draw.line(vertices+[vertices[0]],fill='red',width=1)
        circ=art['raw_circle_local'];x,y=circ['center'];r=circ['radius'];draw.ellipse((x-r,y-r,x+r,y+r),outline='lime',width=1)
    d=crop.copy();draw=ImageDraw.Draw(d)
    for k,color in [('pupil','lime'),('reflex','orange')]:
        if gt[k]['visibility']=='visible':
            x,y=to_crop(gt[k]['xy'],t);draw.line((x-3,y,x+3,y),fill=color,width=1);draw.line((x,y-3,x,y+3),fill=color,width=1)
    sheet=Image.new('RGB',(1440,390),'#171a20');caption=ImageDraw.Draw(sheet);transforms={}
    for i,(name,image) in enumerate(zip(('a crop: cyan seed / yellow ROI','b fixed HSV mask','c contour RED / raw circle GREEN','d GT AFTER processing: P green R orange'),(a,mask,c,d))):
        panel,transform=frame(image);sheet.paste(panel,(i*360,40));caption.text((i*360+5,15),name,fill='white');transforms[str(i)]=transform
    if art['mask'] is None:caption.text((370,140),'Mask stage NOT EXECUTED',fill='white')
    caption.text((5,370),'Aspect preserved; canonical eye orientation. GT only post-processing. No CNN error numbers.',fill='white')
    return sheet,transforms


def main():
    if OUT.exists():raise ValueError('New output required')
    import torch
    frozen=json.loads((FROZEN/'config.json').read_text());assert sha(PROTOCOL)==frozen['protocol_sha256'] and sha(MODEL)==frozen['model_sha256']
    assert sha(resolve_workspace_path(ROOT/'scripts/hirschberg_paper_pupil_refinement.py'))==frozen['refiner_sha256']
    train=copy.deepcopy(json.loads(EYES.read_text(encoding='utf-8')));assert len(train)==268 and all(r['split']=='train' for r in train)
    changes=json.loads(LABELS.read_text(encoding='utf-8'));by_key={(r['image'],r['eye']):r for r in train}
    for c in changes:
        assert by_key[c['image'],c['eye']]['points']['pupil']==c['pupil_old'];by_key[c['image'],c['eye']]['points']['pupil']=c['pupil_new']
    grouped=defaultdict(list)
    for r in train:grouped[r['image']].append(r)
    assert len(grouped)==134 and all(len(v)==2 for v in grouped.values())
    protected=json.loads((FROZEN/'protected_before.json').read_text())
    for folder in (FROZEN,BASE/'audits/paper2023_method_review_v1'):
        for path in folder.rglob('*'):
            if path.is_file():protected[path.relative_to(ROOT).as_posix()]=sha(path)
    for path in (EYES,LABELS,Path(__file__),resolve_workspace_path(ROOT/'research/hirschberg_localization/data.py')):
        protected[path.relative_to(ROOT).as_posix()]=sha(path)
    check=lambda:[p for p,h in protected.items() if not (resolve_workspace_path(ROOT/p)).is_file() or sha(resolve_workspace_path(ROOT/p))!=h]
    assert not check()
    OUT.mkdir(parents=True)
    for name in ('images','masks','contours','manual_samples'):(OUT/name).mkdir()
    config={'scope':'train_only','train_images':134,'train_eyes':268,'source_sha256':sha(Path(__file__)),'protocol_sha256':sha(PROTOCOL),
            'frozen_refiner_sha256':frozen['refiner_sha256'],'model_sha256':sha(MODEL),'train_metadata_sha256':sha(EYES),'train_label_changes_sha256':sha(LABELS),
            'sampling_seed':SEED,'seed_model':'retained192 original argmax','seed_window':'64x64 inputpx mapped via actual sx/sy; floor left/top, ceil right/bottom',
            'ROI_trim_each_side':{'x':.2,'y':.24},'HSV_lower':[30,0,0],'HSV_upper':[179,255,100],
            'gates':{'area_input_px2_min':4,'circularity_min':.5,'bbox_input_aspect':[.5,2.],'shift_input_px_max':8},
            'touch_rule':'x==0 or y==0 or x+w>=ROI_width or y+h>=ROI_height; based on chosen largest contour bbox',
            'GT_used':'only after frozen calls for statistics/GT overlay; final14 train changes applied','iris_radius':'TRAIN-only cached audit diameter_input/(2*sx), not loaded from mixed split log',
            'non_train_access':'integrity hashing only; no non-train images decoded, labels parsed or model calls',
            'diagnostic_circle':'raw largest contour minEnclosingCircle even if rejected, diagnostic only; no gates relaxed/no output applied',
            'image_type':'source subfolder + stored bilateral periocular vs derived bilateral crop; not clinical inference','trained':False}
    (OUT/'config.json').write_text(json.dumps(config,indent=2));(OUT/'protected_before.json').write_text(json.dumps(protected,indent=2))
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True);checkpoint=torch.load(MODEL,map_location='cpu',weights_only=True)
    model=network(torch,spatial_logits=True,targets=2);model.load_state_dict(checkpoint['state_dict']);model.eval();records=[]
    for image_name,items in grouped.items():
        assert sha(image_path(image_name))==items[0]['image_sha256']
        with Image.open(image_path(image_name)) as im:image=im.convert('RGB')
        predictions=predict_eyes(model,image,items[0]['orientation'],192,torch,'cpu')
        for meta in items:
            eye=meta['eye'];crop,t=crop_eye(image,eye,meta['orientation']);p,r=predictions[eye+'_pupil'],predictions[eye+'_reflex'];sx,sy,left,top=p['letterbox_transform']
            localp,localr=to_crop(p['peak_xy'],t),to_crop(r['peak_xy'],t);eligible=all(v['visibility']=='visible' and v['in_image'] for v in (p,r));branches={}
            # frozen algorithm calls happen before any GT comparison or overlay.
            for mode in ('uncorrected','corrected'):
                if eligible:proposal,info=refine(crop,localp,localr,sx,sy,mode=='corrected')
                else:proposal,info=None,{'reason':'CNN_not_visible_or_out_of_crop'}
                branches[mode]={'proposal_local_xy':proposal,'frozen_info':info,'accepted':proposal is not None}
            art=stage_artifacts(crop,localp,sx,sy,eligible)
            for mode,b in branches.items():
                info=b['frozen_info']
                if 'roi_xyxy' in info:assert info['roi_xyxy']==art['roi_xyxy'] and info['mask_nonzero']==int(np.count_nonzero(art['mask']))
            index=len(records)+1;tag=f'{index:03}_{eye}';maskpath=None;contourpath=None
            if art['mask'] is not None:maskpath=f'masks/{tag}.png';Image.fromarray(art['mask']).save(OUT/maskpath)
            gates={}
            if art['selected_contour'] is not None:
                contourpath=f'contours/{tag}.json';(OUT/contourpath).write_text(json.dumps(art['selected_contour'].reshape(-1,2).tolist()))
                ct=art['selected_contour'];area=float(cv2.contourArea(ct));perimeter=cv2.arcLength(ct,True);x,y,w,h=cv2.boundingRect(ct)
                gates={'area_input_px2':area*sx*sy,'circularity':4*math.pi*area/perimeter**2 if perimeter else 0,'bbox_aspect_input':w*sx/(h*sy),
                       'area_below4':area*sx*sy<4,'circularity_below0_5':(4*math.pi*area/perimeter**2 if perimeter else 0)<.5,'aspect_outside0_5_2':not .5<=w*sx/(h*sy)<=2,
                       'touches_ROI_border':x==0 or y==0 or x+w>=art['mask'].shape[1] or y+h>=art['mask'].shape[0]}
            # All GT-dependent calculations are strictly post frozen selection.
            gt=meta['points'];radius=meta['iris_diameter_input_px']/(2*sx) if meta['iris_diameter_input_px'] is not None else None
            raw=art['raw_circle_local'];center_source=to_source(raw['center'],t) if raw else None
            error=math.dist(center_source,gt['pupil']['xy']) if raw and gt['pupil']['visibility']=='visible' else None
            for mode,b in branches.items():
                proposal=b['proposal_local_xy'];source=to_source(proposal,t) if proposal else None
                b['accepted_error_source_px']=math.dist(source,gt['pupil']['xy']) if source and gt['pupil']['visibility']=='visible' else None
                b['accepted_error_over_iris']=b['accepted_error_source_px']/radius if b['accepted_error_source_px'] is not None and radius else None
            sheet,panel_maps=paint(crop,art,gt,t);sheet.save(OUT/'images'/f'{tag}.png')
            record={'eye_id':tag,'image':image_name,'subject_id':meta['subject_id'],'eye':eye,'split':'train','source':meta['source'],
                    'image_type':'derived_bilateral_crop' if image_name.startswith('processed/') else 'stored_bilateral_periocular',
                    'source_subfolder':str(Path(image_name).parent).replace('\\','/'),'source_size':list(image.size),'crop_size':list(crop.size),'orientation':meta['orientation'],
                    'crop_transform':t,'letterbox':[sx,sy,left,top],'panel_transforms':panel_maps,'seed_local_xy':localp,'reflex_seed_local_xy':localr,
                    'seed_window_xyxy':art['seed_window_xyxy'],'roi_xyxy':art['roi_xyxy'],'mask_file':maskpath,'selected_contour_file':contourpath,
                    'image_file':f'images/{tag}.png','branches':branches,'post_GT':gt,'GT_visibility_pupil':gt['pupil']['visibility'],
                    'raw_contour_circle_local':raw,'raw_contour_center_source':center_source,'raw_contour_error_source_px':error,
                    'iris_radius_source_px':radius,'raw_contour_error_over_iris':error/radius if error is not None and radius else None,'gate_diagnostics':gates}
            records.append(record)
        if len(records)%40==0:print(json.dumps({'eyes_done':len(records),'total':268}),flush=True)
    assert len(records)==268
    coverage={}
    for mode in ('uncorrected','corrected'):
        counts=lambda rs:dict(Counter(r['branches'][mode]['frozen_info']['reason'] for r in rs))
        coverage[mode]={'overall':counts(records)}
        for field in ('source','eye','image_type','source_subfolder','GT_visibility_pupil'):
            coverage[mode]['by_'+field]={v:counts([r for r in records if r[field]==v]) for v in sorted({r[field] for r in records})}
    metrics={}
    for group in ('all_contours','gate_rejected_contours','accepted_contours'):
        selected=[r for r in records if r['raw_contour_circle_local'] is not None and (group=='all_contours' or r['branches']['corrected']['accepted']==(group=='accepted_contours'))]
        metrics[group]={'eyes':len(selected),'source_px':summarize([r['raw_contour_error_source_px'] for r in selected if r['raw_contour_error_source_px'] is not None]),
                        'over_iris':summarize([r['raw_contour_error_over_iris'] for r in selected if r['raw_contour_error_over_iris'] is not None])}
    sample=[];rng=random.Random(SEED)
    for group in ('contour_touches_ROI_border','shape_or_area_gate'):
        population=[r for r in records if any(b['frozen_info']['reason']==group for b in r['branches'].values())]
        picked=population if len(population)<=60 else rng.sample(population,30)
        for r in picked:sample.append({'eye_id':r['eye_id'],'sampling_group':group,'population_eyes':len(population),'selection':'all' if len(population)<=60 else 'random30',
                                     'image_file':r['image_file'],'primary_cause':None,'secondary_causes':[],'notes':'','reviewer':None})
    for name,data in [('diagnostics.json',records),('coverage.json',coverage),('contour_errors.json',metrics),('cause_sample.json',{'seed':SEED,'samples':sample})]:
        (OUT/name).write_text(json.dumps(data,indent=2,ensure_ascii=False),encoding='utf-8')
    # Review sheets contain no GT and no numeric CNN/contour errors; preserve the first3 panels.
    for start in range(0,len(sample),6):
        canvas=Image.new('RGB',(1080,420*min(6,len(sample)-start)),'#171a20');draw=ImageDraw.Draw(canvas)
        for j,s in enumerate(sample[start:start+6]):
            with Image.open(OUT/s['image_file']) as im:canvas.paste(im.crop((0,0,1080,360)),(0,j*420+40))
            draw.text((5,j*420+10),f'SAMPLE {start+j+1:02} | {s["eye_id"]} | {s["sampling_group"]}',fill='white')
        canvas.save(OUT/'manual_samples'/f'{start//6+1:02}.png')
    assert not check();(OUT/'protected_after.json').write_text(json.dumps({p:sha(resolve_workspace_path(ROOT/p)) for p in protected},indent=2))
    (OUT/'completion.json').write_text(json.dumps({'train_eyes':268,'train_images':134,'frozen_pipeline_calls':536,'trained':False,'algorithm_modified':False,
        'non_train_decoded':0,'protected_count':len(protected),'protected_changes':check(),'manual_samples':len(sample),'manual_classification_complete':False},indent=2))
    print(json.dumps({'coverage':coverage['corrected']['overall'],'contour_errors':metrics,'sampled':len(sample),'protected':len(protected)},indent=2))


if __name__=='__main__':main()
