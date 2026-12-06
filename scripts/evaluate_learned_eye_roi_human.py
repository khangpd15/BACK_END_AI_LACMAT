from pathlib import Path
import sys,json,hashlib
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,'D:/REMICARE-STRABISMUS-AI-HIRSCHBERG');OUT=resolve_workspace_path(ROOT/'research/hirschberg_localization/runs/learned_eye_roi_eso_exo_20261101_v1')
from app.workspace_paths import resolve_workspace_path
import mediapipe as mp,numpy as np
from PIL import Image,ImageDraw
from research.hirschberg_localization.learned_eye_roi import LearnedEyeROIs,overlap
from research.hirschberg_localization.automatic_upload import paired_eye_rois as candidate
from app.hirschberg_runtime.research.hirschberg_localization.automatic_upload import paired_eye_rois as baseline
from scripts.hirschberg_all_image_review import mesh_eyes
from scripts.hirschberg_crop256_review_pilot import padded_box
sources=json.loads((resolve_workspace_path(ROOT/'reports/roi_detector_20261101_v1/human_reference_sources.json')).read_text());labels={r['sha256'] for r in json.loads((OUT/'dataset.json').read_text(encoding='utf-8'))['rows']};detector=LearnedEyeROIs(OUT/'candidate_best.pt');mesh=mp.solutions.face_mesh.FaceMesh(static_image_mode=True,max_num_faces=2,refine_landmarks=True,min_detection_confidence=.5,min_tracking_confidence=.5);rows=[];visuals=[]
for digest,path in sources['found'].items():
 image=Image.open(path).convert('RGB');refs=[r for r in sources['references'] if r['image_sha256']==digest];variants=[('original',image,[0,0,image.width,image.height])]
 if len(refs)==2:
  x0=min(r['bbox_xyxy'][0] for r in refs);y0=min(r['bbox_xyxy'][1] for r in refs);x1=max(r['bbox_xyxy'][2] for r in refs);y1=max(r['bbox_xyxy'][3] for r in refs);dx=round((x1-x0)*.1);dy=round((y1-y0)*.3);band=[max(0,x0-dx),max(0,y0-dy),min(image.width,x1+dx),min(image.height,y1+dy)];variants.append(('controlled_eye_band',image.crop(band),band))
 for variant,im,band in variants:
  face=mesh.process(np.asarray(im));faces=face.multi_face_landmarks or [];proposals={};metadata={}
  if len(faces)==1:
   eyes=mesh_eyes(faces[0].landmark,*im.size);proposals={name:{side:padded_box(e['bbox'],*im.size) for side,e in zip(('image_left','image_right'),eyes)} for name in ['baseline','learned']};metadata=dict(baseline='MediaPipe',learned='MediaPipe')
  elif not faces:
   for name,method in [('baseline',lambda x:baseline(x)),('learned',lambda x:candidate(x,detector))]:
    boxes,info=method(im);proposals[name]={side:b if info.get('roi_padding_applied') else padded_box(b,*im.size) for side,b in boxes.items()};metadata[name]=info.get('method',info['status'])
  else:proposals=dict(baseline={},learned={});metadata=dict(baseline='multiple_faces',learned='multiple_faces')
  canvas=im.copy();draw=ImageDraw.Draw(canvas);line=max(1,canvas.width//450)
  for ref in refs:
   side='image_left' if (ref['eye']=='od')==(ref['orientation']=='unmirrored') else 'image_right';r=ref['bbox_xyxy'];gt=[r[0]-band[0],r[1]-band[1],r[2]-band[0],r[3]-band[1]];draw.rectangle(gt,outline='white',width=line)
   for name,color in [('baseline','orange'),('learned','cyan')]:
    b=proposals[name].get(side);rows.append(dict(sha256=digest,variant=variant,method=name,eye=ref['eye'],bbox=b,reference=gt,iou=overlap(b,gt) if b else 0,source_overlap=digest in labels,roi_method=metadata[name],detected_faces=len(faces)))
    if b:draw.rectangle(b,outline=color,width=line)
  if variant=='controlled_eye_band':canvas.thumbnail((590,160));visuals.append(canvas)
mesh.close();summary={}
for variant in ['original','controlled_eye_band']:
 summary[variant]={}
 for name in ['baseline','learned']:
  subset=[r for r in rows if r['variant']==variant and r['method']==name];summary[variant][name]=dict(eyes=len(subset),detected=sum(bool(r['bbox']) for r in subset),mean_iou_all=float(np.mean([r['iou'] for r in subset])),iou_ge_0_5=sum(r['iou']>=.5 for r in subset),source_overlap_eyes=sum(r['source_overlap'] for r in subset))
(OUT/'human_pipeline_bbox.json').write_text(json.dumps(dict(summary=summary,rows=rows),indent=2));sheet=Image.new('RGB',(1200,180*((len(visuals)+1)//2)),(240,242,244))
for i,im in enumerate(visuals):sheet.paste(im,((i%2)*600+5,(i//2)*180+10))
sheet.save(OUT/'human_controlled_crop_comparison.jpg');print(json.dumps(summary),flush=True)
