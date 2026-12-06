"""Evaluate held-out ROI boxes, controls and complete pipeline before installation."""
from pathlib import Path
import sys,json,hashlib,collections,importlib.util,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));BACK=Path('D:/REMICARE-STRABISMUS-AI-HIRSCHBERG');sys.path.insert(0,str(BACK));OUT=resolve_workspace_path(ROOT/'research/hirschberg_localization/runs/learned_eye_roi_eso_exo_20261101_v1');sys.stdout.reconfigure(encoding='utf-8')
from app.workspace_paths import resolve_workspace_path
from PIL import Image,ImageDraw
import numpy as np
from research.hirschberg_localization.learned_eye_roi import LearnedEyeROIs,overlap
from research.hirschberg_localization.automatic_upload import paired_eye_rois
from scripts.learned_eye_roi_runtime_patch import patch_engine
completion=json.loads((OUT/'training_completion.json').read_text());assert completion['complete'];assert hashlib.sha256((OUT/'candidate_best.pt').read_bytes()).hexdigest()==completion['checkpoint_sha256']
engine_code=patch_engine((BACK/'app/hirschberg_runtime/scripts/hirschberg_engine.py').read_text(encoding='utf-8'),namespace='research.hirschberg_localization');(OUT/'evaluation_engine.py').write_text(engine_code,encoding='utf-8')
spec=importlib.util.spec_from_file_location('candidate_eye_engine',OUT/'evaluation_engine.py');runtime=importlib.util.module_from_spec(spec);spec.loader.exec_module(runtime)
# Preserve the original artifact ROOT used to load unchanged pupil/iris/reflex/classifier weights.
runtime.ROOT=BACK/'app/hirschberg_runtime';runtime.paired_eye_rois=paired_eye_rois;engine=runtime.Engine();engine.roi_detector=LearnedEyeROIs(OUT/'candidate_best.pt',device='cpu');engine.model_info['roi_policy']='learned_eye_roi_eso_exo_v1'
prior=json.loads((resolve_workspace_path(ROOT/'reports/roi_detector_20261101_v1/candidate_results.json')).read_text(encoding='utf-8'));labels={r['sha256']:r for r in json.loads((OUT/'dataset.json').read_text(encoding='utf-8'))['rows']};records=OUT/'e2e_records';records.mkdir(exist_ok=True);overlays=OUT/'e2e_overlays';overlays.mkdir(exist_ok=True);rows=[]
for n,old in enumerate(prior,1):
 p=resolve_workspace_path(ROOT/old['path']);raw=p.read_bytes();digest=hashlib.sha256(raw).hexdigest();t=time.monotonic();rec=engine.process(raw,p.name,'unmirrored','auto','confirmed');elapsed=time.monotonic()-t;s=rec['screening'];boxes={side:e.get('bbox') for side,e in rec['eyes'].items()};reference=labels.get(digest,{}).get('boxes');metrics=[overlap(boxes[side],reference[i]) if boxes[side] and reference else 0 for i,side in enumerate(['image_left','image_right'])] if reference else None
 (records/f'{n:03d}.json').write_text(json.dumps(rec,ensure_ascii=False,indent=2),encoding='utf-8');row=dict(index=n,file=p.name,path=old['path'],group=old['group'],split=labels.get(digest,{}).get('split','not_detector_training'),sha256=digest,previous=old['prediction'],prediction=s.get('class_proposal') or 'INCONCLUSIVE',classifier_called=s.get('classifier_called'),roi_pair=all(boxes.values()),roi_method=(rec.get('eye_roi_fallback') or {}).get('method'),detected_faces=rec.get('detected_faces'),reference_ious=metrics,feedback=rec.get('feedback'),seconds=elapsed);rows.append(row)
 with Image.open(p) as original:
  canvas=original.convert('RGB');d=ImageDraw.Draw(canvas);line=max(1,canvas.width//450)
  for i,(side,e) in enumerate(rec['eyes'].items()):
   if reference:d.rectangle(reference[i],outline='white',width=line)
   if e.get('bbox'):d.rectangle(e['bbox'],outline='cyan',width=line)
   for kind,color in [('pupil','red'),('reflex','yellow')]:
    point=e.get(kind)
    if point:x,y=point;d.ellipse((x-line*3,y-line*3,x+line*3,y+line*3),outline=color,width=line)
  canvas.thumbnail((1200,600));canvas.save(overlays/f'{n:03d}.jpg')
 if n%20==0:print('end-to-end',n,len(prior),flush=True)
summary={}
for group in ['nor','eso','exo','image_for_train']:
 subset=[r for r in rows if r['group']==group];summary[group]=dict(images=len(subset),counts=dict(collections.Counter(r['prediction'] for r in subset)),roi_pairs=sum(r['roi_pair'] for r in subset),classifier_called=sum(bool(r['classifier_called']) for r in subset),learned_used=sum(r['roi_method']=='learned_eye_roi_eso_exo_v1' for r in subset),changes=[dict(file=r['file'],previous=r['previous'],prediction=r['prediction']) for r in subset if r['prediction']!=r['previous']])
(OUT/'e2e_results.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8');(OUT/'e2e_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
# Out-of-training human bbox sources and single-eye/no-eye controls.
sources=json.loads((resolve_workspace_path(ROOT/'reports/roi_detector_20261101_v1/human_reference_sources.json')).read_text());controls=[];human=[];detector=engine.roi_detector
for digest,path in sources['found'].items():
 image=Image.open(path).convert('RGB');refs=[r for r in sources['references'] if r['image_sha256']==digest];candidates=detector.detect(image)[1]['candidates']
 for ref in refs:human.append(dict(sha256=digest,eye=ref['eye'],detector_source_overlap=digest in labels,best_iou=max([overlap(c['bbox'],ref['bbox_xyxy']) for c in candidates] or [0.])))
 if len(refs)!=2:continue
 x0=min(r['bbox_xyxy'][0] for r in refs);y0=min(r['bbox_xyxy'][1] for r in refs);x1=max(r['bbox_xyxy'][2] for r in refs);y1=max(r['bbox_xyxy'][3] for r in refs);dx=round((x1-x0)*.1);dy=round((y1-y0)*.3);band=[max(0,x0-dx),max(0,y0-dy),min(image.width,x1+dx),min(image.height,y1+dy)];crop=image.crop(band)
 for side in ['left','right']:
  masked=crop.copy();d=ImageDraw.Draw(masked);mid=crop.width//2;d.rectangle((0 if side=='left' else mid,0,mid if side=='left' else crop.width,crop.height),fill=(124,116,104));boxes,meta=detector.detect(masked);controls.append(dict(sha256=digest,type='one_eye_'+side,pair_returned=bool(boxes),candidates=meta['candidates']))
 # Real non-eye background band below reviewed eye rectangles, on fullface photographs only.
 if image.height>image.width and y1+20<image.height:
  background=image.crop((0,y1+20,image.width,image.height));boxes,meta=detector.detect(background);controls.append(dict(sha256=digest,type='non_eye_lower_face',pair_returned=bool(boxes),candidates=meta['candidates']))
for kind,image in [('blank',Image.new('RGB',(800,200),(128,128,128))),('noise',Image.fromarray(np.random.default_rng(44).integers(0,256,(200,800,3),dtype=np.uint8)))]:
 boxes,meta=detector.detect(image);controls.append(dict(type=kind,pair_returned=bool(boxes),candidates=meta['candidates']))
(OUT/'external_human_bbox.json').write_text(json.dumps(dict(rows=human,mean_iou_all=float(np.mean([r['best_iou'] for r in human])),eyes=len(human),eyes_overlapping_detector_sources=sum(r['detector_source_overlap'] for r in human)),indent=2));(OUT/'external_controls.json').write_text(json.dumps(controls,indent=2))
# Capture metadata and absence of eyes must still prevent classification.
checks=[]
for orientation,fixation in [('auto','confirmed'),('unmirrored','unknown'),('auto','unknown')]:
 p=resolve_workspace_path(ROOT/'data/curated/clear_images_20261010_strict/exo/15.jpg');r=engine.process(p.read_bytes(),p.name,orientation,'auto',fixation);checks.append(dict(orientation=orientation,fixation=fixation,screening=r['screening']));assert r['screening']['status']=='INCONCLUSIVE' and not r['screening']['classifier_called']
(OUT/'metadata_checks.json').write_text(json.dumps(checks,indent=2));print('EVALUATION COMPLETE',json.dumps(summary), 'external false pairs',sum(r['pair_returned'] for r in controls),'/',len(controls),flush=True)
