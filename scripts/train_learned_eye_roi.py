"""Train an eye object detector from existing weak ROI labels; no clinical classes."""
from pathlib import Path
import sys,json,hashlib,random,math,time,copy,collections
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from app.workspace_paths import resolve_workspace_path
import numpy as np,cv2,torch
from PIL import Image,ImageEnhance,ImageFilter,ImageDraw
from torch import nn
from research.hirschberg_localization.learned_eye_roi import EyeDetector,prepare,decode,select_pair,overlap,INPUT_SIZE,STRIDE,POLICY
OUT=resolve_workspace_path(ROOT/'research/hirschberg_localization/runs/learned_eye_roi_eso_exo_20261101_v1')
PRIOR=resolve_workspace_path(ROOT/'research/hirschberg_localization/runs/cv_visibility_prior_20261030_v1/matched_bundle_retrain_20261101_v1/snapshot.json')
INITIAL=resolve_workspace_path(ROOT/'research/hirschberg_localization/runs/resnet50_stylegan_strict33_20261010_v1/resnet50_imagenet_v1.pth')
SEED=20261101;EPOCHS=120;BATCH=4
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(name,obj):(OUT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def phash(image):
 a=cv2.resize(np.array(image.convert('L'),dtype=np.float32),(32,32));d=cv2.dct(a)[:8,:8].flatten();return d>np.median(d[1:])
def inventory():
 previous=json.loads(PRIOR.read_text(encoding='utf-8'))['records'];bysha={r['sha256']:r for r in previous}
 reviews=[json.loads(s) for s in (resolve_workspace_path(ROOT/'data/reviews/hirschberg_review_all_v1/reviews.jsonl')).read_text(encoding='utf-8').splitlines() if s.strip()]
 subjects={r.get('sha256',r.get('image_id','').removeprefix('img_')):r.get('subject_id') for r in reviews}
 rows={};files=[]
 for folder in ['eso','exo']:
  for p in sorted((resolve_workspace_path(ROOT/'data/curated/clear_images_20261010_strict'/folder)).iterdir()):
   if p.suffix.lower() not in ['.jpg','.jpeg','.png','.webp']:continue
   digest=sha(p);files.append(str(p.relative_to(ROOT)));old=bysha[digest]
   if digest in rows:rows[digest]['paths'].append(str(p.relative_to(ROOT)));continue
   image=Image.open(p).convert('RGB');boxes=[old['proposal'][s]['bbox'] for s in ['image_left','image_right']]
   assert all(b and 0<=b[0]<b[2]<=image.width and 0<=b[1]<b[3]<=image.height for b in boxes)
   subject=subjects.get(digest) or subjects.get(digest[:16]);rows[digest]=dict(sha256=digest,paths=[str(p.relative_to(ROOT))],folder=folder,width=image.width,height=image.height,boxes=boxes,subject_id=subject,label_provenance='Existing detector/CNN-seeded TRAIN ROIs; weak supervision, not manually drawn eye bounding boxes')
 rows=list(rows.values());fingerprints=[phash(Image.open(resolve_workspace_path(ROOT/r['paths'][0]))) for r in rows];parent=list(range(len(rows)))
 def find(i):
  while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
  return i
 for i in range(len(rows)):
  for j in range(i):
   a,b=rows[i]['subject_id'],rows[j]['subject_id'];same_subject=a and a==b and not any(s in a.lower() for s in ['unknown','unassigned','uncertain'])
   if same_subject or np.count_nonzero(fingerprints[i]!=fingerprints[j])<=6:parent[find(i)]=find(j)
 groups=collections.defaultdict(list)
 for i,r in enumerate(rows):r['group_id']='group_'+str(find(i));groups[r['group_id']].append(r)
 ids=sorted(groups);random.Random(SEED).shuffle(ids);nv=max(2,round(len(ids)*.15));nt=max(2,round(len(ids)*.15));split={g:'val' if i<nv else 'test' if i<nv+nt else 'train' for i,g in enumerate(ids)}
 for r in rows:r['split']=split[r['group_id']]
 assert set(r['sha256'] for r in rows if r['split']=='train').isdisjoint(r['sha256'] for r in rows if r['split']!='train')
 save('dataset.json',dict(files=files,unique_images=len(rows),groups=len(groups),duplicate_files=len(files)-len(rows),grouping='SHA dedup + pHash distance<=6 + available exact reviewed subject IDs; patient IDs unresolved for other images',split_counts=dict(collections.Counter(r['split'] for r in rows)),subject_ids_available=sum(bool(r['subject_id']) for r in rows),rows=rows))
 return rows

def variant(image,boxes,mode,rng,augment=False):
 image=image.copy();boxes=copy.deepcopy(boxes)
 if mode.startswith('single'):
  which=int(mode[-1]);gap=round((boxes[0][2]+boxes[1][0])/2)
  if rng.random()<.5:
   region=(0,0,gap,image.height) if which==0 else (gap,0,image.width,image.height);image=image.crop(region);boxes=[[boxes[which][0]-region[0],boxes[which][1],boxes[which][2]-region[0],boxes[which][3]]]
  else:
   draw=ImageDraw.Draw(image);draw.rectangle((gap if which==0 else 0,0,image.width if which==0 else gap,image.height),fill=(124,116,104));boxes=[boxes[which]]
 elif mode=='negative':
  # No eyeball labels are fabricated on negative examples.
  width,height=image.size
  noise=np.random.default_rng(rng.randrange(2**32)).integers(0,256,(height,width,3),dtype=np.uint8)
  image=Image.fromarray(noise) if rng.random()<.5 else Image.new('RGB',image.size,tuple(rng.randrange(256) for _ in range(3)));boxes=[]
 if augment:
  if rng.random()<.5:
   image=image.transpose(Image.Transpose.FLIP_LEFT_RIGHT);boxes=[[image.width-b[2],b[1],image.width-b[0],b[3]] for b in boxes]
  # Affine jitter is applied to pixels and every target corner together.
  width,height=image.size;scale=rng.uniform(.8,1.15);angle=rng.uniform(-5,5);matrix=cv2.getRotationMatrix2D((width/2,height/2),angle,scale);matrix[:,2]+=[rng.uniform(-.07,.07)*width,rng.uniform(-.08,.08)*height]
  array=cv2.warpAffine(np.asarray(image),matrix,(width,height),borderValue=(124,116,104));image=Image.fromarray(array);transformed=[]
  for b in boxes:
   corners=np.array([[b[0],b[1],1],[b[2],b[1],1],[b[2],b[3],1],[b[0],b[3],1]])@matrix.T;raw=[float(corners[:,0].min()),float(corners[:,1].min()),float(corners[:,0].max()),float(corners[:,1].max())];new=[max(0,raw[0]),max(0,raw[1]),min(width,raw[2]),min(height,raw[3])]
   if (new[2]-new[0])*(new[3]-new[1])>=.8*(raw[2]-raw[0])*(raw[3]-raw[1]):transformed.append(new)
  boxes=transformed
  image=ImageEnhance.Brightness(image).enhance(rng.uniform(.7,1.3));image=ImageEnhance.Contrast(image).enhance(rng.uniform(.7,1.3));image=ImageEnhance.Color(image).enhance(rng.uniform(.6,1.3))
  if rng.random()<.2:image=image.filter(ImageFilter.GaussianBlur(rng.uniform(.2,1.0)))
 return image,boxes

def targets(boxes,transform):
 iw,ih=INPUT_SIZE;gw,gh=iw//STRIDE,ih//STRIDE;heat=np.zeros((1,gh,gw),np.float32);distance=np.zeros((4,gh,gw),np.float32);offset=np.zeros((2,gh,gw),np.float32);mask=np.zeros((gh,gw),np.float32);yy,xx=np.mgrid[:gh,:gw]
 for box in boxes:
  x0,y0,x1,y1=box;xs,ys=transform['scale_x'],transform['scale_y'];x0,x1=x0*xs+transform['left'],x1*xs+transform['left'];y0,y1=y0*ys+transform['top'],y1*ys+transform['top'];cx,cy=(x0+x1)/2,(y0+y1)/2;gx,gy=cx/STRIDE,cy/STRIDE;ix,iy=int(gx),int(gy)
  if not(0<=ix<gw and 0<=iy<gh):continue
  sigma=max(1.,min((x1-x0)/STRIDE,(y1-y0)/STRIDE)/6);gauss=np.exp(-((xx-ix)**2+(yy-iy)**2)/(2*sigma*sigma));heat[0]=np.maximum(heat[0],gauss);mask[iy,ix]=1
  distance[:,iy,ix]=[(cx-x0)/iw,(cy-y0)/ih,(x1-cx)/iw,(y1-cy)/ih];offset[:,iy,ix]=[gx-ix,gy-iy]
 return [torch.from_numpy(a) for a in (heat,distance,offset,mask)]

def loss(outputs,target):
 logits,dist,offset=outputs;heat,gd,go,mask=target;positive=heat.eq(1);negative=heat.lt(1);prob=logits.sigmoid().clamp(1e-5,1-1e-5);count=positive.sum().clamp(min=1)
 focal=(-(prob.log()*(1-prob)**2)*positive-((1-prob).log()*prob**2*(1-heat)**4)*negative).sum()/count
 denom=mask.sum().clamp(min=1);box=(nn.functional.smooth_l1_loss(dist,gd,reduction='none',beta=.05)*mask[:,None]).sum()/denom;off=(nn.functional.l1_loss(offset,go,reduction='none')*mask[:,None]).sum()/denom
 return focal+10*box+2*off,dict(focal=float(focal.detach()),box=float(box.detach()),offset=float(off.detach()))

def evaluate(model,rows,images,device,threshold=.5,controls=False):
 model.eval();results=[];total_loss=0;count=0
 with torch.inference_mode():
  for row in rows:
   modes=['pair','single0','single1','negative'] if controls else ['pair']
   for mode in modes:
    image,boxes=variant(images[row['sha256']],row['boxes'],mode,random.Random(SEED+len(results)));array,transform=prepare(image);outputs=model(torch.from_numpy(array)[None].to(device));target=[a[None].to(device) for a in targets(boxes,transform)];value,_=loss(outputs,target);total_loss+=float(value);count+=1
    candidates=decode(outputs,transform,threshold);pair,meta=select_pair(candidates,*image.size);ious=[max([overlap(box,c['bbox']) for c in candidates] or [0.]) for box in boxes]
    results.append(dict(sha256=row['sha256'],mode=mode,split=row['split'],boxes=boxes,candidates=candidates,pair=pair,pair_status=meta['status'],matched_ious=ious,loss=float(value)))
 return dict(loss=total_loss/max(1,count),mean_iou_all=float(np.mean([i for r in results for i in r['matched_ious']])) if rows else 0,pair_count=sum(bool(r['pair']) for r in results if r['mode']=='pair'),pair_images=sum(r['mode']=='pair' for r in results),negative_pair_false_positives=sum(bool(r['pair']) for r in results if r['mode']!='pair'),rows=results)

def main():
 OUT.mkdir(parents=True,exist_ok=True);assert not (OUT/'candidate_best.pt').exists(),'Refuse overwrite of trained run'
 torch.manual_seed(SEED);np.random.seed(SEED);random.seed(SEED);torch.set_num_threads(4);device='cuda' if torch.cuda.is_available() else 'cpu';rows=inventory();images={r['sha256']:Image.open(resolve_workspace_path(ROOT/r['paths'][0])).convert('RGB') for r in rows};training=[r for r in rows if r['split']=='train'];validation=[r for r in rows if r['split']=='val'];testing=[r for r in rows if r['split']=='test'];assert training and validation and testing
 protected={str(resolve_workspace_path(ROOT/p)):sha(resolve_workspace_path(ROOT/p)) for r in rows for p in r['paths']};protected.update({str(PRIOR):sha(PRIOR),str(INITIAL):sha(INITIAL)});save('hashes_before.json',protected)
 config=dict(policy=POLICY,epochs=EPOCHS,batch_size=BATCH,seed=SEED,device=device,initialization='ImageNet ResNet50 stem/layer1/layer2/layer3; new FPN and anchor-free eye heads',initializer_sha256=sha(INITIAL),input_size=INPUT_SIZE,output_stride=STRIDE,labels='weak ROI boxes from existing TRAIN snapshot; no clinical labels fed to model',split_counts=dict(collections.Counter(r['split'] for r in rows)),patient_independent=False,selection='minimum fixed validation loss, evaluated every5 epochs; test read for metrics only after final checkpoint selection',negatives='single-eye crop/masking, blank and noise; no inferred second eye',augmentation='flip, affine scale .8..1.15 rotation +-5deg shift +-7/8%, brightness/contrast/color, occasional blur',score_selection='validation only among .3,.4,.5,.6,.7,.8,.9; prefer no false pairs on val controls then highest pair recovery',clinical_validated=False)
 save('config.json',config);print('DATASET',json.dumps(config['split_counts']),'GPU',device,flush=True)
 initializer=torch.load(INITIAL,map_location='cpu',weights_only=True);model=EyeDetector(initializer).to(device);del initializer
 for module in [model.stem,model.layer1]:
  for parameter in module.parameters():parameter.requires_grad=False
 backbone=list(model.layer2.parameters())+list(model.layer3.parameters());backbone_ids={id(p) for p in backbone};heads=[p for p in model.parameters() if p.requires_grad and id(p) not in backbone_ids]
 optimizer=torch.optim.AdamW([dict(params=backbone,lr=3e-5),dict(params=heads,lr=8e-4)],weight_decay=.01);scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,EPOCHS,eta_min=3e-6);best=float('inf');history=[];started=time.time()
 for epoch in range(1,EPOCHS+1):
  model.train()
  for module in model.modules():
   if isinstance(module,nn.BatchNorm2d):module.eval()
  rng=random.Random(SEED+epoch);order=list(training)*2;rng.shuffle(order);epoch_loss=0
  for start in range(0,len(order),BATCH):
   batch=order[start:start+BATCH];arrays=[];labels=[]
   for row in batch:
    mode=rng.choices(['pair','single0','single1','negative'],weights=[.6,.12,.12,.16])[0];im,boxes=variant(images[row['sha256']],row['boxes'],mode,rng,augment=True);array,transform=prepare(im);arrays.append(torch.from_numpy(array));labels.append(targets(boxes,transform))
   x=torch.stack(arrays).to(device);target=[torch.stack([v[j] for v in labels]).to(device) for j in range(4)];value,_=loss(model(x),target);assert torch.isfinite(value);optimizer.zero_grad();value.backward();nn.utils.clip_grad_norm_(model.parameters(),5);optimizer.step();epoch_loss+=float(value.detach())*len(batch)
  scheduler.step();entry=dict(epoch=epoch,train_loss=epoch_loss/len(order),seconds=round(time.time()-started,1))
  if epoch==1 or epoch%5==0:
   val=evaluate(model,validation,images,device,controls=True);entry.update(val_loss=val['loss'],val_mean_iou=val['mean_iou_all'],val_pair_count=val['pair_count'],val_false_pair_controls=val['negative_pair_false_positives'])
   if val['loss']<best:
    best=val['loss'];torch.save(dict(policy=POLICY,state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()},epoch=epoch,score_threshold=.5,config=config),OUT/'candidate_best.pt')
   print(json.dumps(entry),flush=True)
  history.append(entry);save('losses.json',history)
 checkpoint=torch.load(OUT/'candidate_best.pt',map_location='cpu',weights_only=True);model.load_state_dict(checkpoint['state_dict']);choices=[]
 for threshold in [.3,.4,.5,.6,.7,.8,.9]:
  val=evaluate(model,validation,images,device,threshold,controls=True);choices.append(dict(threshold=threshold,false_pairs=val['negative_pair_false_positives'],pair_count=val['pair_count'],mean_iou=val['mean_iou_all']))
 selected=min(choices,key=lambda v:(v['false_pairs'],-v['pair_count'],-v['mean_iou'],v['threshold']));checkpoint['score_threshold']=selected['threshold'];checkpoint['threshold_selection']=choices;torch.save(checkpoint,OUT/'candidate_best.pt');save('threshold_selection.json',dict(selected=selected,choices=choices))
 summaries={}
 for name,group in [('train',training),('val',validation),('test',testing)]:
  result=evaluate(model,group,images,device,selected['threshold'],controls=True);save(name+'_evaluation.json',result);summaries[name]={k:v for k,v in result.items() if k!='rows'}
 save('evaluation_summary.json',summaries);after={p:sha(p) for p in protected};assert after==protected;save('hashes_after.json',after);save('training_completion.json',dict(complete=True,checkpoint='candidate_best.pt',checkpoint_sha256=sha(OUT/'candidate_best.pt'),best_epoch=checkpoint['epoch'],score_threshold=selected['threshold'],seconds=round(time.time()-started,1),source_files_unchanged=True));print('TRAIN COMPLETE',json.dumps(summaries),flush=True)
if __name__=='__main__':main()
