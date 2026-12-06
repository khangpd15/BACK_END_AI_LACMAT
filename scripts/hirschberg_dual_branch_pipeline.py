"""Experimental FaceMesh iris + independent CNN pupil + constrained glint + dual CNN.

Commands prepare/train/infer never modify existing checkpoints or the running app.
No synthetic 3D frontalization: pose is estimated and gated; source pixels stay intact.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from app.workspace_paths import resolve_workspace_path
from research.hirschberg_localization.data_quality import QC, SIDES, point, biometric, restricted_reflex
from scripts.audit_hirschberg_labels import read, write, digest

CLASSES = ['normal', 'eso', 'exo']
FEATURES = ['od_dx_over_R','od_dy_over_R','os_dx_over_R','os_dy_over_R','normalized_aperture_width_od_over_os']
LIDS = ([33,160,158,133,153,144], [362,385,387,263,373,380])


def load_image(path):
    image = cv2.imdecode(np.frombuffer(Path(path).read_bytes(),np.uint8),cv2.IMREAD_COLOR)
    if image is None: raise ValueError('unreadable_image')
    if image.shape[0]*image.shape[1] > 25_000_000: raise ValueError('image_above_25MP')
    return image


def pose_angles(xy, w, h):
    # Approximate intrinsics and generic face: screening QC only, not calibrated pose.
    # OpenCV camera coordinates: x right, y down, +z away from the camera.
    # Nose is nearer than eye corners, so corners have POSITIVE relative depth.
    model = np.array([(0,0,0),(0,330,65),(-225,-170,135),(225,-170,135),(-150,150,125),(150,150,125)],np.float64)
    camera = np.array([[w,0,w/2],[0,w,h/2],[0,0,1]],np.float64)
    ok, rv, tv = cv2.solvePnP(model,xy[[1,152,33,263,61,291]].astype(np.float64),camera,np.zeros(4),flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok or tv[2,0] <= 0: raise ValueError('head_pose_unavailable')
    angles = cv2.RQDecomp3x3(cv2.Rodrigues(rv)[0])[0]
    if not all(math.isfinite(v) for v in angles): raise ValueError('nonfinite_head_pose')
    return dict(zip(('pitch','yaw','roll'), map(float,angles)))


def image_tensor(image, box, mirror=False):
    x0,y0,x1,y1 = box; crop = image[y0:y1,x0:x1].copy()
    if crop.size == 0: raise ValueError('empty_eye_crop')
    # CLAHE only in the appearance branch. Preserve unmodified intensities for glints.
    lab = cv2.cvtColor(crop,cv2.COLOR_BGR2LAB)
    lab[:,:,0] = cv2.createCLAHE(clipLimit=2.0,tileGridSize=(8,8)).apply(lab[:,:,0])
    crop = cv2.cvtColor(lab,cv2.COLOR_LAB2RGB)
    if mirror: crop = crop[:,::-1]
    h,w = crop.shape[:2]; scale = min(128/w,128/h)
    nw,nh = max(1,round(w*scale)),max(1,round(h*scale))
    canvas = np.zeros((128,128,3),np.uint8)
    px,py = (128-nw)//2,(128-nh)//2
    canvas[py:py+nh,px:px+nw] = cv2.resize(crop,(nw,nh),interpolation=cv2.INTER_AREA)
    return canvas.transpose(2,0,1).astype(np.float32)/255., dict(bbox=box,scale_xy=[nw/w,nh/h],padding=[px,py],mirror=mirror)


def extract(image, proposal, orientation, mesh, cfg=QC):
    """Image and frozen predicted pupil only. Human point labels never enter features."""
    if orientation not in ('mirrored','unmirrored'): raise ValueError('orientation_unverified')
    h,w = image.shape[:2]
    face = mesh.process(cv2.cvtColor(image,cv2.COLOR_BGR2RGB))
    if not face.multi_face_landmarks or len(face.multi_face_landmarks) != 1:
        raise ValueError('single_full_face_required_no_bilateral_half_fallback')
    lm = face.multi_face_landmarks[0].landmark
    if len(lm) < 478: raise ValueError('iris_landmarks_unavailable')
    xy = np.array([[p.x*w,p.y*h] for p in lm],np.float32)
    angles = pose_angles(xy,w,h)
    if any(abs(v)>cfg['max_pose_deg'] for v in angles.values()): raise ValueError('pose_outside_research_range')
    iris = sorted([(xy[468],xy[469:473],xy[LIDS[0]]),(xy[473],xy[474:478],xy[LIDS[1]])],key=lambda e:e[0][0])
    eyes, crops, transforms, masks = {}, {}, {}, {}
    for side, (center,edges,lid) in zip(SIDES,iris):
        raw = proposal.get('eyes',{}).get(side,{})
        pupil = raw.get('pupil')
        if raw.get('raw_predictions',{}).get('pupil',{}).get('visibility') != 'visible' or not point(pupil):
            raise ValueError(side+':CNN_pupil_unavailable_or_not_visible')
        if not (0<=pupil[0]<w and 0<=pupil[1]<h) or cv2.pointPolygonTest(lid,tuple(map(float,pupil)),False)<=0:
            raise ValueError(side+':CNN_pupil_outside_aperture')
        r = float(np.linalg.norm(edges-center,axis=1).mean())
        if not math.isfinite(r) or r<=0: raise ValueError(side+':invalid_iris_radius')
        glint, mask = restricted_reflex(image,pupil,center.tolist(),r,lid.tolist(),cfg)
        if glint['status'] != 'PROPOSAL': raise ValueError(side+':'+glint['reason'])
        eye = dict(pupil=pupil,reflex=glint['reflex'],iris_center=center.tolist(),iris_radius_px=r,eyelid_contour=lid.tolist())
        eyes[side]=eye; masks[side]=mask
        lo=lid.min(axis=0)-[r*.4,r*.6]; hi=lid.max(axis=0)+[r*.4,r*.6]
        box=[max(0,int(np.floor(lo[0]))),max(0,int(np.floor(lo[1]))),min(w,int(np.ceil(hi[0]))),min(h,int(np.ceil(hi[1])))]
        anatomical='od' if (side=='image_left')==(orientation=='unmirrored') else 'os'
        crops[anatomical],transforms[anatomical]=image_tensor(image,box,orientation=='mirrored')
    features=biometric(eyes,orientation,cfg)
    return np.stack([crops['od'],crops['os']]),features,dict(eyes=eyes,pose=angles,transforms=transforms),masks


def mesh_context():
    import mediapipe as mp
    return mp.solutions.face_mesh.FaceMesh(static_image_mode=True,max_num_faces=2,refine_landmarks=True,min_detection_confidence=.5)


def prepare(args):
    rows=read(args.labels); predictions=read(args.predictions)
    provenance_path=args.predictions.parent/'completion.json'
    provenance=read(provenance_path)
    if provenance.get('checkpoints',{}).get('pupil_reflex_final.pt')!=args.localizer_id:
        raise ValueError('prediction_completion_does_not_match_pupil_checkpoint')
    if len({r['image_id'] for r in predictions})!=len(predictions): raise ValueError('duplicate_predictions')
    pred={r['image_id']:r for r in predictions}
    args.out.mkdir(parents=True,exist_ok=False)
    records=[]; rejected=[]
    frozen={str(p.resolve()):digest(p) for p in (args.labels,args.predictions,provenance_path)}
    with mesh_context() as mesh:
        for row in rows:
            key=row['image_id']; source=resolve_workspace_path(ROOT/row['source_path'])
            frozen[str(source.resolve())]=digest(source)
            try:
                proposal=pred[key]
                if frozen[str(source.resolve())] != row['sha256'] or proposal['source_sha256'] != row['sha256']:
                    raise ValueError('source_hash_mismatch')
                im,feat,meta,masks=extract(load_image(source),proposal,row['orientation'],mesh)
                np.savez_compressed(args.out/(key+'.npz'),images=im,features=feat)
                write(args.out/(key+'.json'),meta)
                for side,mask in masks.items(): cv2.imwrite(str(args.out/(key+'_'+side+'_mask.png')),mask)
                records.append(dict(image_id=key,subject_id=row['subject_id'],label=row['group'],
                                    source_sha256=row['sha256'],file=key+'.npz',
                                    sha256=digest(args.out/(key+'.npz'))))
            except (ValueError,KeyError) as e:
                rejected.append(dict(image_id=key,label=row.get('group'),reason=str(e)))
    after={p:digest(p) for p in frozen}
    write(args.out/'protected_before.json',frozen);write(args.out/'protected_after.json',after)
    if frozen!=after: raise RuntimeError('input_changed_during_preparation')
    write(args.out/'prepared.json',dict(records=records,rejected=rejected,config=QC,features=FEATURES,
          classes=CLASSES,localizer_id=args.localizer_id,feature_source='CNN pupil + FaceMesh iris + image glint',
          pose_method='generic solvePnP gate; no frontalization',input_hashes=frozen))
    print(json.dumps(dict(prepared=len(records),rejected=len(rejected))))


class DualBranch(nn.Module):
    def __init__(self):
        super().__init__()
        self.eye=nn.Sequential(nn.Conv2d(3,16,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
            nn.Conv2d(16,32,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),
            nn.Conv2d(32,64,3,padding=1),nn.ReLU(),nn.AdaptiveAvgPool2d(1),nn.Flatten())
        self.bio=nn.Sequential(nn.Linear(5,16),nn.ReLU())
        self.head=nn.Sequential(nn.Linear(144,32),nn.ReLU(),nn.Dropout(.2),nn.Linear(32,3))

    def forward(self,images,features):
        b=images.shape[0]; vision=self.eye(images.reshape(b*2,3,128,128)).reshape(b,128)
        return self.head(torch.cat([vision,self.bio(features)],dim=1))


class Samples(Dataset):
    def __init__(self,rows,root,mean,std): self.rows,self.root,self.mean,self.std=rows,root,mean,std
    def __len__(self): return len(self.rows)
    def __getitem__(self,i):
        r=self.rows[i]
        with np.load(self.root/r['file'],allow_pickle=False) as z:
            return torch.from_numpy(z['images']),torch.from_numpy(((z['features']-self.mean)/self.std).astype(np.float32)),CLASSES.index(r['label'])


def checked_split(rows,plan):
    if plan.get('identity_verified') is not True or plan.get('upstream_holdout_verified') is not True:
        raise ValueError('Verify subject identities and upstream localizer holdout exposure before train/validation splitting')
    assignments=plan['assignments']; groups={}; hashes={}; parts={'train':[],'val':[]}
    for r in rows:
        a=assignments[r['image_id']]; s=a['split']; subject=a['subject_id']
        if s not in parts or not subject: raise ValueError('Only explicit train/val assignments with verified subjects supported')
        if subject in groups and groups[subject]!=s: raise ValueError('subject_leakage')
        if r['source_sha256'] in hashes and hashes[r['source_sha256']]!=s: raise ValueError('image_leakage')
        groups[subject]=s;hashes[r['source_sha256']]=s;parts[s].append(r)
    if not all(parts.values()): raise ValueError('train_and_val_required')
    return parts


def train(args):
    prepared=read(args.prepared); rows=prepared['records']; root=args.prepared.parent
    if not rows: raise ValueError('No prepared QC-passing samples; complete review, do not relax gates to obtain a fit')
    if len({r['image_id'] for r in rows}) != len(rows): raise ValueError('duplicate_prepared_images')
    for r in rows:
        if digest(root/r['file'])!=r['sha256']: raise ValueError('prepared_sample_hash_changed')
    if args.development_fit:
        if args.split_plan: raise ValueError('Development fit does not accept independent split claims')
        parts={'train':rows,'val':[]}
    else:
        if not args.split_plan: raise ValueError('--split-plan or --development-fit required')
        parts=checked_split(rows,read(args.split_plan))
    counts=Counter(r['label'] for r in parts['train'])
    if set(counts)!=set(CLASSES): raise ValueError('All three classes required in training')
    random.seed(args.seed); np.random.seed(args.seed);torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    # CPU default: small model and reproducible fit; no hidden GPU fallback.
    torch.set_num_threads(4)
    features=[]
    for r in parts['train']:
        with np.load(root/r['file'],allow_pickle=False) as z: features.append(z['features'])
    features=np.asarray(features); mean=features.mean(0).astype(np.float32);std=np.maximum(features.std(0),1e-6).astype(np.float32)
    args.out.mkdir(parents=True,exist_ok=False)
    config=dict(seed=args.seed,epochs=args.epochs,batch_size=args.batch_size,lr=args.lr,classes=CLASSES,
        loss='weighted_cross_entropy',counts=dict(counts),torch_version=str(torch.__version__),
        checkpoint_selection='fixed final epoch only',development_fit=args.development_fit,
        prepared_sha256=digest(args.prepared),split_plan_sha256=digest(args.split_plan) if args.split_plan else None,
        qc=prepared['config'],features=FEATURES,localizer_id=prepared['localizer_id'],
        pseudostrabismus_supported=False,calibrated_probabilities=False)
    write(args.out/'protocol.json',config)
    protocol_hash=digest(args.out/'protocol.json')
    model=DualBranch(); opt=torch.optim.Adam(model.parameters(),lr=args.lr)
    weights=torch.tensor([len(parts['train'])/(3*counts[c]) for c in CLASSES],dtype=torch.float32)
    loss_fn=nn.CrossEntropyLoss(weight=weights)
    generator=torch.Generator().manual_seed(args.seed)
    loader=DataLoader(Samples(parts['train'],root,mean,std),batch_size=args.batch_size,shuffle=True,generator=generator,num_workers=0)
    losses=[]
    for epoch in range(args.epochs):
        model.train();total=0.
        for images,bio,labels in loader:
            opt.zero_grad();loss=loss_fn(model(images,bio),labels);loss.backward();opt.step();total+=loss.item()*len(labels)
        losses.append(total/len(parts['train']))
    model.eval(); report={}
    with torch.no_grad():
        for name,subset in parts.items():
            if not subset: continue
            matrix=np.zeros((3,3),int)
            for images,bio,labels in DataLoader(Samples(subset,root,mean,std),batch_size=args.batch_size):
                guess=model(images,bio).argmax(1)
                for y,p in zip(labels.tolist(),guess.tolist()): matrix[y,p]+=1
            report[name]=dict(confusion_matrix=matrix.tolist(),accuracy=float(np.trace(matrix)/matrix.sum()),
                class_recall=[float(matrix[i,i]/matrix[i].sum()) if matrix[i].sum() else None for i in range(3)])
    torch.save(dict(state_dict=model.state_dict(),mean=mean.tolist(),std=std.tolist(),config=config),args.out/'candidate_final.pt')
    write(args.out/'completion.json',dict(metrics=report,loss=losses,protocol_sha256=protocol_hash,
        checkpoint_sha256=digest(args.out/'candidate_final.pt'),promoted=False,
        interpretation='TRAIN fit only' if args.development_fit else 'Research validation; no clinical or independent-test claim'))
    print(json.dumps(report))


def infer(args):
    checkpoint=torch.load(args.model,map_location='cpu',weights_only=True)
    if args.localizer_id!=checkpoint['config']['localizer_id']: raise ValueError('wrong_pupil_localizer')
    proposal=read(args.pupil_proposal)
    if proposal.get('source_sha256')!=digest(args.image): raise ValueError('proposal_image_mismatch')
    if not args.primary_light_confirmed:
        print(json.dumps(dict(status='INCONCLUSIVE',reason='primary_light_not_confirmed',scores=None)));return
    try:
        with mesh_context() as mesh:
            im,bio,meta,_=extract(load_image(args.image),proposal,args.orientation,mesh,checkpoint['config']['qc'])
    except ValueError as e:
        print(json.dumps(dict(status='INCONCLUSIVE',reason=str(e),scores=None)));return
    model=DualBranch();model.load_state_dict(checkpoint['state_dict']);model.eval()
    bio=(bio-np.array(checkpoint['mean'],np.float32))/np.array(checkpoint['std'],np.float32)
    with torch.no_grad(): score=model(torch.from_numpy(im[None]),torch.from_numpy(bio[None])).softmax(1)[0].tolist()
    print(json.dumps(dict(status='HUMAN_REVIEW',uncalibrated_scores=dict(zip(CLASSES,score)),
        geometry=meta,clinical_diagnosis=None,pseudostrabismus_supported=False)))


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    a=sub.add_parser('prepare');a.add_argument('--labels',type=Path,required=True);a.add_argument('--predictions',type=Path,required=True);a.add_argument('--localizer-id',required=True);a.add_argument('--out',type=Path,required=True);a.set_defaults(run=prepare)
    a=sub.add_parser('train');a.add_argument('--prepared',type=Path,required=True);a.add_argument('--split-plan',type=Path);a.add_argument('--development-fit',action='store_true');a.add_argument('--epochs',type=int,default=30);a.add_argument('--seed',type=int,default=31415);a.add_argument('--batch-size',type=int,default=8);a.add_argument('--lr',type=float,default=1e-4);a.add_argument('--out',type=Path,required=True);a.set_defaults(run=train)
    a=sub.add_parser('infer');a.add_argument('--model',type=Path,required=True);a.add_argument('--image',type=Path,required=True);a.add_argument('--pupil-proposal',type=Path,required=True);a.add_argument('--localizer-id',required=True);a.add_argument('--orientation',choices=['mirrored','unmirrored'],required=True);a.add_argument('--primary-light-confirmed',action='store_true');a.set_defaults(run=infer)
    args=p.parse_args()
    if args.command=='train' and (args.epochs<=0 or args.batch_size<=0 or not math.isfinite(args.lr) or args.lr<=0): p.error('epochs, batch-size, lr must be positive')
    args.run(args)


if __name__=='__main__': main()
