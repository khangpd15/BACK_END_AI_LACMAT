"""Separate iris center/width pilot with detector-only crops and no runtime promotion."""
import argparse
import copy
import json
import math
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from app.workspace_paths import resolve_workspace_path
from scripts.hirschberg_all_image_review import digest,read_jsonl,write_json
from scripts.hirschberg_review100_finetune import INITIAL,WORK,protected_snapshot
from scripts.hirschberg_localizer import network,prepare
from scripts.hirschberg_eye_localizer import predict_eyes
from research.hirschberg_localization.geometry import summarize

OUT=resolve_workspace_path(ROOT/'research/hirschberg_localization/runs/iris_center_width_tightcrop_v1')
PRIOR=resolve_workspace_path(ROOT/'research/hirschberg_localization/runs/review100_pupil_reflex_iris_v1')


def tight_box(box,seed,width,height):
    if not seed:return None
    x0,y0,x1,y1=box;x,y=seed
    if not(x0<=x<x1 and y0<=y<y1):return None
    w=max(4,min(x1-x0,round((x1-x0)*.6)))
    h=max(4,min(y1-y0,round((y1-y0)*.6)))
    a=min(max(round(x-w/2),x0),x1-w);b=min(max(round(y-h/2),y0),y1-h)
    return [int(a),int(b),int(a+w),int(b+h)]


def model_factory(torch,initializer):
    nn=torch.nn
    class IrisGeometry(nn.Module):
        def __init__(self):
            super().__init__()
            original=network(torch,spatial_logits=True,targets=2)
            original.load_state_dict(initializer['state_dict'])
            self.e1,self.e2,self.e3=original.e1,original.e2,original.e3
            for module in (self.e1,self.e2):
                for p in module.parameters():p.requires_grad=False
            # Fixed192 input ->48 feature pixels. AvgPool8 is exactly equivalent
            # to adaptive pooling to6, with deterministic CUDA backward support.
            self.head=nn.Sequential(nn.AvgPool2d(8),nn.Flatten(),nn.Linear(64*36,128),nn.ReLU(),nn.Linear(128,4))
        def forward(self,x):
            h,w=x.shape[-2:];yy,xx=torch.meshgrid(torch.linspace(-1,1,h,device=x.device),torch.linspace(-1,1,w,device=x.device),indexing='ij')
            x=torch.cat((x,torch.stack((xx,yy))[None].expand(x.shape[0],-1,-1,-1)),1)
            a=self.e1(x);b=self.e2(nn.functional.max_pool2d(a,2));c=self.e3(nn.functional.max_pool2d(b,2))
            raw=self.head(c);center=raw[:,:2].sigmoid()
            # Positive half-width bounded by image edges; signed half-height preserves tilt.
            rx=raw[:,2].sigmoid()*torch.minimum(center[:,0],1-center[:,0])
            dy=raw[:,3].tanh()*torch.minimum(center[:,1],1-center[:,1])
            return torch.stack((center[:,0]-rx,center[:,1]-dy,center[:,0]+rx,center[:,1]+dy),1)
    return IrisGeometry()


def freeze():
    import torch
    from PIL import Image
    if OUT.exists():raise ValueError('Refusing to overwrite frozen pilot')
    source=json.loads((PRIOR/'snapshot.json').read_text(encoding='utf-8'))
    baseline={r['image_id']:r for r in read_jsonl(WORK/'proposals.jsonl')}
    torch.set_num_threads(4);device='cuda' if torch.cuda.is_available() else 'cpu'
    initial=torch.load(INITIAL,map_location=device,weights_only=True)
    seed_model=network(torch,spatial_logits=True,targets=2).to(device);seed_model.load_state_dict(initial['state_dict']);seed_model.eval()
    records=[];inference=[];qc=Counter()
    for n,item in enumerate(source['items']+source['inference_items'],1):
        with Image.open(resolve_workspace_path(ROOT/item['source_paths'][0])) as im:image=im.convert('RGB')
        row={'image_id':item['image_id'],'source_path':item['source_paths'][0],'sha256':item['sha256'],'width':image.width,'height':image.height,'eyes':{}}
        old=baseline[item['image_id']];pred=None;bilateral=min(image.size)<=400 or image.width/image.height>1.35
        if old.get('method')!='FaceMesh_eye_ROI' and bilateral:
            pred=predict_eyes(seed_model,image,'unmirrored',192,torch,device)
        for side,eye in (('image_left','od'),('image_right','os')):
            if old.get('method')=='FaceMesh_eye_ROI':
                box=old.get(side,{}).get('bbox');method='FaceMesh_eye_ROI'
            elif pred:
                p=pred[eye+'_pupil'];half=[0,0,image.width//2,image.height] if side=='image_left' else [image.width//2,0,image.width,image.height]
                box=tight_box(half,p['peak_xy'] if p['in_image'] else None,image.width,image.height);method='retained_pupil_CNN_seed_no_GT'
            else:box=None;method='NO_ROI'
            row['eyes'][side]={'bbox':box,'crop_source':method}
        if n<=100:
            review=source['human_reviews'][n-1];row['subject_id']=review['subject_id']
            for side in ('image_left','image_right'):
                annotation=review['eyes'][side];eye=row['eyes'][side];eye['iris_confirmed']=bool(annotation.get('iris_scale_valid'))
                if eye['iris_confirmed']:
                    eye['edges']=sorted([annotation['iris_left'],annotation['iris_right']],key=lambda xy:xy[0])
                    box=eye['bbox'];eye['train_eligible']=bool(box and all(box[0]<=x<box[2] and box[1]<=y<box[3] for x,y in eye['edges']))
                    qc['confirmed_iris']+=1;qc['covered_by_detector_crop' if eye['train_eligible'] else 'crop_miss']+=1
                else:eye['train_eligible']=False;qc['not_confirmed']+=1
            records.append(row)
        else:inference.append(row)
        if n%100==0:print(json.dumps({'ROI_prepared':n,'total':618}),flush=True)
    OUT.mkdir(parents=True);protected_snapshot(OUT)
    protected=json.loads((OUT/'protected_before.json').read_text(encoding='utf-8'))
    for path in PRIOR.rglob('*'):
        if path.is_file():protected[str(path.relative_to(ROOT))]=digest(path)
    active=json.loads((WORK/'active_proposals.json').read_text(encoding='utf-8'))
    protected[str((WORK/'active_proposals.json').relative_to(ROOT))]=digest(WORK/'active_proposals.json')
    protected[active['path']]=digest(resolve_workspace_path(ROOT/active['path']));write_json(OUT/'protected_before.json',protected)
    write_json(OUT/'snapshot.json',{'training_images':records,'inference_images':inference,'qc':dict(qc)})
    config={'seed':31415,'steps':600,'batch_size':16,'size':192,'lr':.001,'loss':'SmoothL1 normalized edges beta0.05',
            'encoder':'retained e1/e2/e3; e1/e2 frozen; e3 and new geometry head trained',
            'geometry':'center + positive bounded halfwidth + signed halfheight; source edges derived',
            'crop':'FaceMesh ROI or retained pupil seed; fixed0.6 halfwidth/halfheight; no GT seed',
            'labels':'confirmed horizontal iris edges only; unconfirmed masked',
            'training_images':100,'iris_qc':dict(qc),'initial_sha256':digest(INITIAL),
            'augmentation':False,'evaluation':'training-fit diagnostics only; all100 previously training-exposed',
            'independent_evaluation':False,'promote_to_tool':False}
    write_json(OUT/'config.json',config)
    (OUT/'PROTOCOL.md').write_text('# Frozen separate iris geometry pilot\n\n'+json.dumps(config,indent=2)+'\n\n'
        'ROI generation completes before reading GT edges for crop-coverage QC. GT never creates seed or crop. '
        'Every confirmed eye, including crop misses, remains in diagnostics; crop misses do not enter regression loss. '
        'One fixed600-step run, no best checkpoint/tuning after results. No independent accuracy claim, '
        'because100 images were used in previous pilots and subject identities may overlap. '
        'Compare original detector and final on identical confirmed eyes; report coverage and paired intersection, not different subsets. '
        'Generate518 proposals as a separate artifact; do not change active_proposals, runtime pupil/reflex, or default iris. '
        'A new independently identified annotated cohort is required before default activation.\n',encoding='utf-8')
    write_json(OUT/'frozen_hashes.json',{n:digest(OUT/n) for n in ('snapshot.json','config.json','PROTOCOL.md')})
    print(json.dumps(config),flush=True)


def predict_geometry(model,image,eye,side,torch,device):
    from PIL import Image
    box=eye.get('bbox')
    if not box:return None
    crop=image.crop(box);flip=side=='image_right'
    if flip:crop=crop.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    array,(sx,sy,left,top)=prepare(crop,192)
    with torch.no_grad():raw=model(torch.tensor(array[None]).to(device))[0].cpu().tolist()
    points=[]
    for x,y in ((raw[0],raw[1]),(raw[2],raw[3])):
        x=(x*192-left)/sx;y=(y*192-top)/sy
        if not(0<=x<=crop.width-1 and 0<=y<=crop.height-1):return None
        points.append([box[0]+(crop.width-1-x if flip else x),box[1]+y])
    points.sort(key=lambda p:p[0])
    return points if points[0][0]<points[1][0] else None


def metric(pred,gt):
    if not pred:return None
    center=lambda p:[(p[0][0]+p[1][0])/2,(p[0][1]+p[1][1])/2]
    diameter=math.dist(*gt)
    return {'edge_error_px':(math.dist(pred[0],gt[0])+math.dist(pred[1],gt[1]))/2,
            'center_error_px':math.dist(center(pred),center(gt)),
            'diameter_error_px':abs(math.dist(*pred)-diameter),
            'relative_diameter_error':abs(math.dist(*pred)-diameter)/diameter}


def train():
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    import torch
    from PIL import Image
    if (OUT/'final.pt').exists():raise ValueError('Refusing checkpoint overwrite')
    frozen=json.loads((OUT/'frozen_hashes.json').read_text(encoding='utf-8'))
    assert all(digest(OUT/k)==v for k,v in frozen.items())
    config=json.loads((OUT/'config.json').read_text(encoding='utf-8'));assert digest(INITIAL)==config['initial_sha256']
    snap=json.loads((OUT/'snapshot.json').read_text(encoding='utf-8'));torch.set_num_threads(4);torch.manual_seed(31415);torch.use_deterministic_algorithms(True)
    device='cuda' if torch.cuda.is_available() else 'cpu';model=model_factory(torch,torch.load(INITIAL,map_location='cpu',weights_only=True)).to(device)
    tensors=[]
    for row in snap['training_images']:
        with Image.open(resolve_workspace_path(ROOT/row['source_path'])) as im:image=im.convert('RGB')
        for side,eye in row['eyes'].items():
            if not eye['train_eligible']:continue
            box=eye['bbox'];crop=image.crop(box);flip=side=='image_right'
            if flip:crop=crop.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            array,(sx,sy,left,top)=prepare(crop,192);points=[]
            for x,y in eye['edges']:
                x=x-box[0];y=y-box[1]
                if flip:x=crop.width-1-x
                points.append([(x*sx+left)/192,(y*sy+top)/192])
            points.sort(key=lambda p:p[0]);tensors.append((torch.tensor(array),torch.tensor(points,dtype=torch.float32).flatten()))
    assert tensors;rng=random.Random(31415);plan=[[rng.randrange(len(tensors)) for _ in range(16)] for _ in range(600)]
    if (OUT/'index_plan.json').exists():assert json.loads((OUT/'index_plan.json').read_text(encoding='utf-8'))==plan
    else:write_json(OUT/'index_plan.json',plan)
    optimizer=torch.optim.Adam([p for p in model.parameters() if p.requires_grad],lr=.001);losses=[];start=time.monotonic()
    for step,indices in enumerate(plan,1):
        model.train();x=torch.stack([tensors[i][0] for i in indices]).to(device);target=torch.stack([tensors[i][1] for i in indices]).to(device)
        pred=model(x);loss=torch.nn.functional.smooth_l1_loss(pred,target,beta=.05)
        assert torch.isfinite(loss);optimizer.zero_grad();loss.backward();optimizer.step();losses.append(loss.item())
        if step%50==0:print(json.dumps({'step':step,'total':600,'loss':loss.item(),'seconds':time.monotonic()-start}),flush=True)
    torch.save({'architecture':config.get('architecture','iris_center_width_tilt_encoder_v1'),'state_dict':model.state_dict(),'size':192,'steps':600,'proposal_only':True},OUT/'final.pt')
    write_json(OUT/'training.json',{'losses':losses,'eligible_iris_eyes':len(tensors),'torch':str(torch.__version__),'device':device,'seconds':time.monotonic()-start})
    model.eval();baseline={r['image_id']:r for r in read_jsonl(WORK/'proposals.jsonl')};details=[]
    for row in snap['training_images']:
        with Image.open(resolve_workspace_path(ROOT/row['source_path'])) as im:image=im.convert('RGB')
        for side,eye in row['eyes'].items():
            if not eye['iris_confirmed']:continue
            gt=eye['edges'];pred=predict_geometry(model,image,eye,side,torch,device);old=baseline[row['image_id']].get(side,{})
            oldpoints=[old.get('iris_left'),old.get('iris_right')];oldpoints=oldpoints if all(oldpoints) and oldpoints[0][0]<oldpoints[1][0] and all(0<=x<image.width and 0<=y<image.height for x,y in oldpoints) else None
            details.append({'image_id':row['image_id'],'source_path':row['source_path'],'subject_id':row['subject_id'],'side':side,'bbox':eye['bbox'],
                            'crop_covered_labels':eye['train_eligible'],'gt':gt,'prediction':pred,'detector_prediction':oldpoints,'pilot':metric(pred,gt),'detector':metric(oldpoints,gt)})
    write_json(OUT/'training_fit_diagnostics.json',details)
    common=[r for r in details if r['pilot'] and r['detector']]
    summary={'reference_eyes':len(details),'pilot_coordinate_coverage':sum(bool(r['pilot']) for r in details),'detector_coordinate_coverage':sum(bool(r['detector']) for r in details),
             'matched_eyes':len(common),'matched_comparison':{method:{k:summarize([r[method][k] for r in common]) for k in ('edge_error_px','center_error_px','diameter_error_px','relative_diameter_error')} for method in ('pilot','detector')},
             'crop_misses':[r['image_id']+' '+r['side'] for r in details if not r['crop_covered_labels']],
             'independent_evaluation':False,'role':'training-fit diagnostics; not model selection evidence'}
    write_json(OUT/'metrics.json',summary)
    # Fixed first20 confirmed eyes, regardless of their error; preserve aspect for display.
    (OUT/'overlays').mkdir()
    from PIL import ImageDraw
    for n,row in enumerate(details[:20],1):
        with Image.open(resolve_workspace_path(ROOT/row['source_path'])) as im:image=im.convert('RGB')
        scale=min(1,1200/image.width);image=image.resize((round(image.width*scale),round(image.height*scale)));draw=ImageDraw.Draw(image)
        for key,color in (('gt','#ffffff'),('prediction','#00ff88'),('detector_prediction','#0099ff')):
            if not row[key]:continue
            points=[(round(x*scale),round(y*scale)) for x,y in row[key]];draw.line(points,fill=color,width=2)
            for x,y in points:draw.ellipse((x-3,y-3,x+3,y+3),outline=color,width=2)
        draw.text((5,5),'TRAIN FIT ONLY: white=human, green=pilot, blue=detector',fill='yellow');image.save(OUT/'overlays'/f'{n:02d}_{row["image_id"]}_{row["side"]}.png')
    active=json.loads((WORK/'active_proposals.json').read_text(encoding='utf-8'));base_active={r['image_id']:r for r in read_jsonl(resolve_workspace_path(ROOT/active['path']))};proposals=[]
    for n,row in enumerate(snap['inference_images'],1):
        proposal=copy.deepcopy(base_active[row['image_id']])
        with Image.open(resolve_workspace_path(ROOT/row['source_path'])) as im:image=im.convert('RGB')
        for side,eye in row['eyes'].items():
            pred=predict_geometry(model,image,eye,side,torch,device)
            proposal.setdefault(side,{})['iris_pilot_geometry']={'edges':pred,'crop':eye['bbox'],'requires_human_review':True,'independent_validation':False}
            # Preserve all visible pupil/reflex/default-iris fields; this is an offline comparison artifact.
        proposals.append(proposal)
        if n%100==0:print(json.dumps({'offline_proposals':n,'total':518}),flush=True)
    with (OUT/'offline_proposals.jsonl').open('x',encoding='utf-8') as f:
        for row in proposals:f.write(json.dumps(row,ensure_ascii=False)+'\n')
    protected_snapshot(OUT,after=True)
    completion={'training_images':100,'confirmed_iris_eyes':len(details),'trained_iris_eyes':len(tensors),'offline_proposals':len(proposals),
                'default_tool_unchanged':True,'pupil_reflex_unchanged':True,'independent_evaluation':False,
                'checkpoint_sha256':digest(OUT/'final.pt'),'offline_proposals_sha256':digest(OUT/'offline_proposals.jsonl'),'protected_changes':[],'frozen_hashes':frozen}
    write_json(OUT/'completion.json',completion);print(json.dumps({'completion':completion,'metrics':summary}),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('mode',choices=('freeze','train'));args=parser.parse_args()
    freeze() if args.mode=='freeze' else train()


if __name__=='__main__':main()
