"""Export latest research checkpoints, actual intermediates and frozen HSV diagnostics."""
import json,sys,math,hashlib,shutil,html,concurrent.futures
from pathlib import Path
from collections import Counter
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from app.workspace_paths import resolve_workspace_path
from scripts.retrain_pupil_iris_reviewed import digest
from scripts.hirschberg_localizer import network,inverse
from scripts.hirschberg_reviewed_incremental_train import crop_input,prepare
from research.hirschberg_localization.eye_crops import to_source,to_crop
from research.hirschberg_localization.pupil_iris_prior import make_model,soft_prior
from research.hirschberg_localization.iris_four_points import four_point_model,predict_four
from scripts.hirschberg_iris_geometry_stable_pilot import stable_model
from scripts.hirschberg_review100_finetune import INITIAL
from scripts.export_hirschberg_review163_steps import decode,panel
from scripts.hirschberg_paper_pupil_refinement import refine,correct_extrema
from research.hirschberg_localization.reflex_roi_qc import diagnose
from research.hirschberg_localization.binocular_guard import compare_eyes
from research.hirschberg_localization.screening_fusion import ScreeningFusion,infer as fusion_infer
LOCAL=resolve_workspace_path(ROOT/'research/hirschberg_localization/runs/crop256_human_review_20261010_v1')
PUPIL=resolve_workspace_path(ROOT/'research/hirschberg_localization/runs/pupil_soft_iris_prior_20261011_v1')
IRIS=resolve_workspace_path(ROOT/'research/hirschberg_localization/runs/iris_four_reviewed_20261011_v1')
FUSION=resolve_workspace_path(ROOT/'research/hirschberg_localization/runs/screening_crop256_resnet50_geometry_20261011_v1')
SOURCE=resolve_workspace_path(ROOT/'data/curated/clear_images_20261010_strict')
OUT=resolve_workspace_path(ROOT/'reports/test_result_clear_images_20261010_strict')
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
def draw_eye(image,box,e,parts):
    from PIL import ImageDraw
    canvas=image.crop(box);d=ImageDraw.Draw(canvas)
    def mark(p,color):
        if p is None:return
        x,y=p[0]-box[0],p[1]-box[1];d.ellipse((x-3,y-3,x+3,y+3),outline=color,width=2)
        d.line((x-5,y,x+5,y),fill=color,width=1);d.line((x,y-5,x,y+5),fill=color,width=1)
    if 'eyelid' in parts:
        pts=e.get('eyelid_contour',[])
        if len(pts)>=3:
            pts=[(p[0]-box[0],p[1]-box[1]) for p in pts];d.line(pts+[pts[0]],fill='#ff4242',width=1)
    if 'iris' in parts and e.get('iris_four'):
        p=e['iris_four'];a,b,c,f=[p[k] for k in ('iris_left','iris_right','iris_top','iris_bottom')]
        # This bounding ellipse is a visualization of four extrema, not segmentation.
        d.ellipse((a[0]-box[0],c[1]-box[1],b[0]-box[0],f[1]-box[1]),outline='#459bff',width=2)
        d.line((a[0]-box[0],a[1]-box[1],b[0]-box[0],b[1]-box[1]),fill='#ffdc55',width=1)
        d.line((c[0]-box[0],c[1]-box[1],f[0]-box[0],f[1]-box[1]),fill='#ffdc55',width=1)
        for v in p.values():mark(v,'#459bff')
    for k,color in [('pupil','#00ff88'),('reflex','#ff4242')]:
        if k in parts:mark(e.get(k),color)
    if 'vector' in parts and e.get('pupil') and e.get('reflex'):
        a,b=e['pupil'],e['reflex'];d.line((a[0]-box[0],a[1]-box[1],b[0]-box[0],b[1]-box[1]),fill='white',width=1)
    return canvas
def main():
    import torch,numpy as np,cv2
    from PIL import Image,ImageDraw,ImageOps
    resume='--resume-detector' in sys.argv
    if resume:
        assert (OUT/'completion.json').is_file(),'Resume requires completed export'
        backup=OUT/'first_pass_metadata';backup.mkdir(exist_ok=True)
        for n in ('config.json','export_protocol.json','summary.json','manifest.json','REPORT.md','completion.json'):
            if not (backup/n).exists():shutil.copy2(OUT/n,backup/n)
    else:
        assert not OUT.exists(),'Refuse overwrite'
        OUT.mkdir();(OUT/'per_image').mkdir();(OUT/'contact_sheets').mkdir()
    files=sorted(p for p in SOURCE.rglob('*') if p.is_file() and p.suffix.lower() in ('.jpg','.jpeg','.png','.webp','.bmp','.tif','.tiff'))
    snapshot=json.loads((LOCAL/'snapshot.json').read_text(encoding='utf-8'));lookup={r['item']['sha256']:r for r in snapshot}
    original={r['sha256']:r for r in [json.loads(l) for l in (resolve_workspace_path(ROOT/'data/reviews/hirschberg_review_all_v1/proposals.jsonl')).read_text(encoding='utf-8').splitlines() if l.strip()]}
    pupil_gt=json.loads((PUPIL/'snapshot.json').read_text(encoding='utf-8'));train_ids={r['item']['image_id'] for r in pupil_gt}
    checkpoints={'pupil_candidate':PUPIL/'candidate_final.pt','pupil_control':PUPIL/'control_final.pt','iris_four':IRIS/'iris_four_final.pt','reflex_unchanged':LOCAL/'final.pt','classifier':FUSION/'candidate_final.pt'}
    protected=json.loads((PUPIL/'protected_after.json').read_text())
    for p in files+list(checkpoints.values()):protected[str(p.relative_to(ROOT))]=None
    for p in PUPIL.rglob('*'):
        if p.is_file():protected[str(p.relative_to(ROOT))]=None
    def hashkey(k):return k,digest(resolve_workspace_path(ROOT/k)) if (resolve_workspace_path(ROOT/k)).is_file() else None
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:before=dict(pool.map(hashkey,protected))
    write(OUT/'protected_before.json',before)
    cfg={'files':len(files),'checkpoints':{k:{'path':str(p.relative_to(ROOT)),'sha256':digest(p)} for k,p in checkpoints.items()},
         'no_training':True,'no_gt_used_for_inference':True,'no_rotate_unwarp':True,'no_source_edits':True,'independent_evaluation':False,
         'iris_render':'four extrema bounding ellipse; NOT segmentation','HSV':'existing frozen refine code, input192, H30..179 S0..255 V0..100; gates unchanged; diagnostic only',
         'classifier':'experimental on NEW landmark geometry; classifier trained with older geometry; uncalibrated scores, no clinical accuracy claim',
         'screening':'INCONCLUSIVE: capture fixation not verified; retain proposals for human review',
         'missing_ROI_detection':'fresh FaceMesh on source pixels; if absent, bilateral-image heuristic + frozen pupil seed, never GT',
         'derived_artifact':'quality_contact_sheet.jpg retained as artifact, never treated as a patient photo'}
    write(OUT/'config.json',cfg)
    write(OUT/'export_protocol.json',{'config_sha256':digest(OUT/'config.json'),'selection':'all source images including duplicates, missing crops and hard cases','GT':'never inference; source group retained, unverified','outputs':'actual model inputs/heatmaps/prior, source offsets, intermediate HSV mask/contour and acceptance reasons; no HSV replacement of CNN'})
    torch.set_num_threads(4);device='cuda' if torch.cuda.is_available() else 'cpu'
    state=torch.load(PUPIL/'control_final.pt',map_location='cpu',weights_only=True)['state_dict']
    candidate=make_model(torch,torch.load(resolve_workspace_path(ROOT/'research/hirschberg_localization/runs/pupil_iris_reviewed_20261011_v1/pupil_final.pt'),map_location='cpu',weights_only=True)['state_dict']).to(device)
    candidate.load_state_dict(torch.load(PUPIL/'candidate_final.pt',map_location=device,weights_only=True)['state_dict']);candidate.eval()
    control=network(torch,spatial_logits=True,targets=2).to(device);control.load_state_dict(state);control.eval()
    reflex=network(torch,spatial_logits=True,targets=2).to(device);reflex.load_state_dict(torch.load(LOCAL/'final.pt',map_location=device,weights_only=True)['state_dict']);reflex.eval()
    seed=network(torch,spatial_logits=True,targets=2).to(device);seed.load_state_dict(torch.load(INITIAL,map_location=device,weights_only=True)['state_dict']);seed.eval()
    iris=four_point_model(torch,stable_model(torch,torch.load(INITIAL,map_location='cpu',weights_only=True))).to(device)
    iris.load_state_dict(torch.load(IRIS/'iris_four_final.pt',map_location=device,weights_only=True)['state_dict']);iris.eval()
    fc=torch.load(FUSION/'candidate_final.pt',map_location=device,weights_only=True);fusion=ScreeningFusion().to(device);fusion.load_state_dict(fc['state_dict']);fusion.eval()
    rows=[];unique={};coverage=Counter();reasons=Counter();cards=[]
    for index,path in enumerate(files,1):
        sha=digest(path);group=path.parent.name;folder=OUT/'per_image'/group/path.stem;folder.mkdir(parents=True,exist_ok=resume)
        shutil.copy2(path,folder/('00_original'+path.suffix.lower()))
        with Image.open(path) as im:image=im.convert('RGB');exif=im.getexif().get(274,1)
        frozen=lookup.get(sha);itemid=frozen['item']['image_id'] if frozen else 'sha_'+sha[:16]
        roi_source='frozen_detector_CNN_ROI'
        artifact=path.name.lower()=='quality_contact_sheet.jpg'
        if not artifact and (not frozen or not any(e.get('bbox') for e in frozen['eyes'].values())):
            import mediapipe as mp
            from scripts.hirschberg_all_image_review import mesh_eyes
            from scripts.hirschberg_crop256_review_pilot import padded_box
            from scripts.hirschberg_eye_localizer import predict_eyes
            from scripts.hirschberg_iris_geometry_pilot import tight_box
            with mp.solutions.face_mesh.FaceMesh(static_image_mode=True,max_num_faces=2,refine_landmarks=True,min_detection_confidence=.5) as mesh:
                detected=mesh.process(np.asarray(image))
            faces=detected.multi_face_landmarks or []
            fresh={}
            if len(faces)==1:
                for side,e in zip(('image_left','image_right'),mesh_eyes(faces[0].landmark,*image.size)):
                    fresh[side]={'bbox':padded_box(e['bbox'],*image.size),'iris_bbox':e['bbox'],'eyelid_contour':e['eyelid_contour']}
                roi_source='fresh_FaceMesh_source_pixels_plus10percent'
            elif len(faces)==0 and (min(image.size)<=400 or image.width/image.height>1.35):
                predicted=predict_eyes(seed,image,'unmirrored',192,torch,device);mid=image.width//2
                for side,k in [('image_left','od'),('image_right','os')]:
                    half=[0,0,mid,image.height] if side=='image_left' else [mid,0,image.width,image.height]
                    pt=predicted[k+'_pupil'];ib=tight_box(half,pt['peak_xy'] if pt['in_image'] else None,*image.size)
                    fresh[side]={'bbox':padded_box(ib,*image.size),'iris_bbox':ib,'eyelid_contour':[]}
                roi_source='bilateral_type_heuristic_CNN_seed_plus10percent_unverified'
            if fresh:frozen={'item':{'image_id':itemid},'eyes':fresh,'review':frozen.get('review') if frozen else None}
        record={'filename':path.name,'source_path':str(path.relative_to(ROOT)),'source_sha256':sha,'source_group':group,'source_label_verified':False,'image_id':itemid,
                'width':image.width,'height':image.height,'exif_orientation':exif,'coordinate_space':'stored source pixels, no EXIF rotate/unwarp',
                'localizer_training_exposed':itemid in train_ids,'duplicate_of':unique.get(sha),'checkpoints':cfg['checkpoints'],'eyes':{},'clinical_diagnosis':None,
                'screening':{'status':'INCONCLUSIVE','reason':'capture_fixation_unverified_and_new_landmark_candidate','clinical_diagnosis':None},'training_eligible':False}
        record['roi_source']=roi_source;record['derived_artifact_not_patient_photo']=artifact
        if artifact:record['screening']={'status':'NOT_INPUT_PHOTO','reason':'derived_contact_sheet','clinical_diagnosis':None}
        unique.setdefault(sha,str(path.relative_to(ROOT)))
        process=Image.new('RGB',(2880,500),'#202329');full=image.copy();proposal={}
        for row,side in enumerate(('image_left','image_right')):
            e0=frozen['eyes'][side] if frozen else {};box=e0.get('bbox');ib=e0.get('iris_bbox');eye={'bbox':box,'pupil':None,'reflex':None,'iris_four':None,'iris_scale_valid':False,'iris_bbox':ib}
            panels=[]
            if box:
                coverage['eye_crop_available']+=1;crop,t=crop_input(image,box,side);array,lb=prepare(crop,256)
                points=predict_four(iris,image,ib,side,torch,device);eye['iris_four']=points
                prior=soft_prior(points,t,lb,256)
                with torch.no_grad():heat,flags=candidate(torch.tensor(np.concatenate((array,prior),axis=0)[None]).to(device))
                probs=heat[0,0].flatten().softmax(0).reshape(256,256).cpu().numpy();flat=int(probs.argmax());xy=to_source(inverse([flat%256,flat//256],lb),t)
                visible_probs=flags[0,0].softmax(0).cpu().tolist();visibility=('visible','occluded','not_visible')[int(flags[0,0].argmax().item())]
                valid=box[0]<=xy[0]<box[2] and box[1]<=xy[1]<box[3]
                eye['pupil']=xy if valid and visibility=='visible' else None
                eye['pupil_raw']={'xy':xy,'in_crop':valid,'visibility':visibility,'visibility_probabilities':visible_probs,'warning':'visibility head failed hidden-point detection in TRAIN; requires human review'}
                eye['pupil_input_transform']={'crop':t,'letterbox':lb,'size':256,'input_channels':'RGB plus soft predicted iris prior; appended coordinate channels in CNN'}
                old,maps=decode(reflex,image,box,side,torch,device,size=256);eye['reflex']=old['reflex'];eye['reflex_raw']=old['raw_predictions']['reflex']
                ctrl,_=decode(control,image,box,side,torch,device,size=256);eye['pupil_control']=ctrl['pupil']
                eye['eyelid_contour']=e0.get('eyelid_contour') or original.get(sha,{}).get(side,{}).get('eyelid_contour',[])
                if points:
                    coverage['iris_four_available']+=1;eye.update(points)
                    eye['iris_edges']=[points['iris_left'],points['iris_right']]
                    eye['iris_center']=[(points['iris_left'][0]+points['iris_right'][0])/2,(points['iris_top'][1]+points['iris_bottom'][1])/2]
                    eye['iris_diameter_px']=math.dist(points['iris_left'],points['iris_right'])
                eye['reflex_qc'],qc_mask=diagnose(image,eye)
                if qc_mask:qc_mask.save(folder/(side+'_reflex_search_mask.png'))
                Image.fromarray(np.uint8(np.round(prior[0]*255))).save(folder/(side+'_iris_prior_model256.png'))
                Image.fromarray(np.uint8(np.round(probs/probs.max()*255))).save(folder/(side+'_pupil_heatmap_model256.png'))
                Image.fromarray(np.uint8(np.round(array.transpose(1,2,0)*255))).save(folder/(side+'_pupil_input256.png'))
                for k,v in maps.items():v.save(folder/(side+'_'+k+'_reflex_model_heatmap.png'))
                image.crop(box).save(folder/(side+'_01_crop.png'))
                for n,kinds in [('02_pupil',('pupil',)),('03_iris_four',('iris',)),('04_reflex',('reflex',)),('05_eye_contour',('eyelid',)),('06_combined',('pupil','iris','reflex','eyelid','vector'))]:
                    draw_eye(image,box,eye,kinds).save(folder/(side+'_'+n+'.png'))
                full.paste(draw_eye(image,box,eye,('pupil','iris','reflex','eyelid','vector')),(box[0],box[1]))
                # Frozen paper branch: diagnostics only, seed from new CNN pupil and OLD reflex.
                paper={'status':'unavailable_missing_pupil_or_reflex'};paper_mask=None;paper_view=None;hsv_view=None
                if eye['pupil'] and eye['reflex']:
                    cp=to_crop(eye['pupil'],t);cr=to_crop(eye['reflex'],t);_,small_lb=prepare(crop,192);sx,sy=small_lb[:2]
                    un,ui=refine(crop,cp,cr,sx,sy,False);co,ci=refine(crop,cp,cr,sx,sy,True)
                    paper={'uncorrected':ui,'corrected':ci,'uncorrected_source':to_source(un,t) if un else None,'corrected_source':to_source(co,t) if co else None,
                           'feeds_landmark_or_classifier':False,'canonical_transform':t,'input192_letterbox':small_lb}
                    reasons[ci['reason']]+=1
                    roi=ui.get('roi_xyxy')
                    if roi:
                        rgb=np.asarray(crop)[roi[1]:roi[3],roi[0]:roi[2]];hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
                        mask=cv2.inRange(hsv,np.array([30,0,0],np.uint8),np.array([179,255,100],np.uint8));paper_mask=Image.fromarray(mask)
                        paper_mask.save(folder/(side+'_HSV_mask.png'));Image.fromarray(rgb).save(folder/(side+'_HSV_ROI_RGB.png'))
                        np.savez_compressed(folder/(side+'_HSV_channels.npz'),H=hsv[:,:,0],S=hsv[:,:,1],V=hsv[:,:,2])
                        hsv_view=Image.fromarray(hsv);hsv_view.save(folder/(side+'_HSV_channels_falsecolor.png'))
                        gray=Image.fromarray(rgb).convert('L');gray.save(folder/(side+'_HSV_ROI_gray.png'))
                        contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE);view=cv2.cvtColor(mask,cv2.COLOR_GRAY2RGB)
                        if contours:
                            contour=max(contours,key=cv2.contourArea);cv2.drawContours(view,[contour],-1,(255,60,60),1);center,rad=cv2.minEnclosingCircle(contour);cv2.circle(view,tuple(round(v) for v in center),round(rad),(50,255,100),1)
                            corrected,status=correct_extrema(contour,[cr[0]-roi[0],cr[1]-roi[1]]);paper['diagnostic_correction']=status
                            if corrected is not None:
                                center2,rad2=cv2.minEnclosingCircle(corrected);cv2.circle(view,tuple(round(v) for v in center2),round(rad2),(50,150,255),1)
                            paper['roi_canonical_xyxy']=roi;paper['roi_source_corners']=[to_source([roi[0],roi[1]],t),to_source([roi[2],roi[3]],t)]
                        paper_view=Image.fromarray(view);paper_view.save(folder/(side+'_HSV_contour_min_circle.png'))
                eye['paper_diagnostic']=paper
                if eye['pupil'] and eye['reflex'] and eye.get('iris_diameter_px'):
                    radius=eye['iris_diameter_px']/2;eye['hirschberg_vector']=[(eye['reflex'][i]-eye['pupil'][i])/radius for i in (0,1)]
                    eye['hirschberg_geometry_units']='image-axis displacement / predicted horizontal iris radius; not clinical degrees or prism diopters'
                panels=[(image.crop(box),'Original eye crop'),(Image.fromarray(np.uint8(prior[0]*255)),'Soft predicted iris prior (model256)'),
                        (Image.fromarray(np.uint8(probs/probs.max()*255)),'Actual pupil heatmap (model256)'),(draw_eye(image,box,eye,('iris','pupil','reflex')),'Four iris / pupil / reflex'),
                        (hsv_view,'HSV channel falsecolor (not RGB)'),(paper_mask,'Frozen HSV mask'),(paper_view,'Contour/min-circle; diagnostic only'),
                        (draw_eye(image,box,eye,('pupil','iris','reflex','eyelid','vector')),'Combined; human review required')]
            else:coverage['missing_eye_crop']+=1;eye['reason']='missing_frozen_detector_CNN_ROI';panels=[(None,'Unavailable: no frozen ROI')]*8
            for j,(im,title) in enumerate(panels):process.paste(panel(im,title,side),(j*360,30+row*235))
            record['eyes'][side]=eye;proposal[side]={**eye,'iris_left':eye.get('iris_left'),'iris_right':eye.get('iris_right')}
        record['binocular_comparison']={'available':False,'reason':'orientation unverified'}
        # Use existing orientation if verified; otherwise keep comparison unavailable.
        orientation=frozen['review'].get('orientation') if frozen and frozen.get('review') else None
        record['orientation_from_saved_review']=orientation
        if orientation in ('unmirrored','mirrored'):record['binocular_comparison']=compare_eyes(record,orientation)
        record['experimental_classifier_proposal']=fusion_infer(fusion,image,proposal,fc['mean'],fc['std'],device) if not artifact else {'status':'NOT_INPUT_PHOTO'}
        record['experimental_classifier_warning']='New candidate landmarks differ from classifier training geometry; scores uncalibrated. QC/fixation not clinically verified. Not a diagnostic result.'
        full.save(folder/'07_full_overlay.jpg',quality=94);process.save(folder/'08_process.jpg',quality=94)
        write(folder/'result.json',record)
        rel=folder.relative_to(OUT).as_posix();card={'source_path':record['source_path'],'sha256':sha,'group':group,'folder':rel,'image_id':itemid,'training_exposed':record['localizer_training_exposed'],
                                               'classifier_proposal':record['experimental_classifier_proposal'],'screening':record['screening']}
        rows.append(card);coverage['files_processed']+=1;cards.append((image.copy(),path.name,rel))
        if index%20==0:print(f'{index}/{len(files)}',flush=True)
    # A gallery for ALL files and fixed-size contact sheets, including duplicates.
    gallery=['<!doctype html><meta charset="utf-8"><title>Latest landmark detailed review</title><style>body{font:16px Arial;background:#17212b;color:white;margin:20px}img{max-width:100%}a{color:#9ce5d3}details{border:1px solid #456;padding:12px;margin:12px 0}</style><h1>Clear images — latest pupil / four-point iris / unchanged reflex</h1><p>Research proposals only. Includes TRAIN-exposed images; not an independent test. HSV panels are diagnostic, not a replacement for CNN. No clinical diagnosis or calibrated probabilities.</p>']
    for r in rows:
        url=r['folder'];gallery.append('<details><summary>'+html.escape(r['group']+' / '+Path(r['source_path']).name)+'</summary><p><a href="'+url+'/result.json">Coordinates, QC and geometry JSON</a> · <a href="'+url+'/07_full_overlay.jpg">Full overlay</a></p><img loading="lazy" src="'+url+'/08_process.jpg"></details>')
    (OUT/'index.html').write_text('\n'.join(gallery),encoding='utf-8')
    for start in range(0,len(cards),20):
        sheet=Image.new('RGB',(1440,5*235),'#202329')
        for j,(pic,name,rel) in enumerate(cards[start:start+20]):
            processed=Image.open(OUT/rel/'07_full_overlay.jpg');sheet.paste(panel(processed,name[:45]),((j%4)*360,(j//4)*235))
        sheet.save(OUT/'contact_sheets'/f'{start+1:03d}_{min(start+20,len(cards)):03d}.jpg',quality=92)
    write(OUT/'manifest.json',rows);write(OUT/'summary.json',{'files':len(rows),'unique_sha256':len(unique),'duplicates':len(rows)-len(unique),'coverage':dict(coverage),'HSV_reasons_per_file_eye':dict(reasons),
                                                          'source_groups':dict(Counter(r['group'] for r in rows)),'screening':'all INCONCLUSIVE, fixation unverified','independent_evaluation':False})
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:after=dict(pool.map(hashkey,before))
    write(OUT/'protected_after.json',after);changed=[k for k in before if before[k]!=after[k]];assert not changed
    report='# Latest checkpoints detailed export\n\n'+json.dumps({'files':len(rows),'unique_images':len(unique),'coverage':dict(coverage),'HSV_acceptance_reasons':dict(reasons)},indent=2)+'\n\nAll source images copied byte-for-byte, groups preserved; duplicates retained. Actual pupil prior/heatmap/model input exported. Four iris landmarks predict extrema; drawn ellipse not segmentation. Reflex checkpoint unchanged. HSV masks/contours/corrections from frozen code are diagnostic only. No thresholds tuned, no clinical degree conversion. Classifier research proposals use changed geometry and are not independent or calibrated; screening remains INCONCLUSIVE due unverified capture. Missing crop, iris or pupil explicitly retained. Source offsets/flip/letterbox and checkpoints in per-image JSON. No human GT used for inference. No retraining or runtime changes.\n'
    (OUT/'REPORT.md').write_text(report,encoding='utf-8')
    write(OUT/'completion.json',{'complete':True,'files':len(rows),'unique_images':len(unique),'protected_count':len(before),'protected_changed':changed,'config_sha256':digest(OUT/'config.json'),
                               'report_sha256':digest(OUT/'REPORT.md'),'runtime_changed':False,'new_training':False})
    print(json.dumps({'complete':True,'files':len(rows),'unique_images':len(unique),'coverage':dict(coverage),'protected_changed':changed}),flush=True)
if __name__=='__main__':main()
