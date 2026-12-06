"""Matched TRAIN-only ResNet18 vs ResNet50 on the CURRENT user-selected folder."""
import argparse
import hashlib
import importlib.util
import json
import random
import shutil
import subprocess
import sys
import time
import zipfile
from collections import Counter
from pathlib import Path
import cv2
import numpy as np
from PIL import Image,ImageEnhance,ImageDraw
import torch
from torch import nn

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from app.workspace_paths import resolve_workspace_path
from research.hirschberg_localization.resnet_reference import resnet
RUN=resolve_workspace_path(ROOT/'research/hirschberg_localization/runs/resnet50_stylegan_selected_20261010_v1')
DATA=resolve_workspace_path(ROOT/'data/curated/clear_images_20261010_strict')
LABELS=['nor','eso','exo']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
def read(p):return json.loads(p.read_text(encoding='utf-8'))

def selected_rows():
    items={r['sha256']:r for r in read(resolve_workspace_path(ROOT/'data/reviews/hirschberg_review_all_v1/manifest.json'))['items']}
    predictions={r['image_id']:r for r in read(resolve_workspace_path(ROOT/'data_after_review163_all618_v1/results.json'))}
    reviews={r['image_id']:r for r in read(resolve_workspace_path(ROOT/'data/reviews/hirschberg_review_all_v1/reviews.latest.json'))}
    groups={};duplicates=[]
    for group in LABELS:
        for p in sorted((DATA/group).iterdir()):
            if not p.is_file() or p.suffix.lower() not in ('.jpg','.jpeg','.png','.webp','.bmp'):continue
            digest=sha(p)
            if digest in groups:
                if groups[digest]['group']!=group:raise ValueError('Duplicate bytes with conflicting class folders')
                duplicates.append(dict(kept=groups[digest]['output_path'],duplicate=str(p.relative_to(DATA)),sha256=digest));continue
            item=items[digest];key=item['image_id'];prediction=predictions[key];human=reviews.get(key,{})
            with Image.open(p) as im:w,h=im.size
            row=dict(image_id=key,group=group,source_path=str(p.relative_to(ROOT)),
                output_path=str(p.relative_to(DATA)),source_sha256=digest,eyes={})
            for side in ('image_left','image_right'):
                e=prediction['eyes'][side];he=human.get('eyes',{}).get(side,{})
                center=he.get('iris_center') or e.get('iris_center')
                a,b=he.get('iris_left'),he.get('iris_right')
                radius=float(np.linalg.norm(np.asarray(a)-b)/2) if a and b else (e.get('iris_diameter_px') or 0)/2
                if center and np.isfinite([*center,radius]).all() and radius>0:
                    x,y=center;half=1.5*radius
                    box=[max(0,int(x-half)),max(0,int(y-half)),min(w,int(x+half)+1),min(h,int(y+half)+1)]
                else:box=e.get('bbox')
                if not box or not (0<=box[0]<box[2]<=w and 0<=box[1]<box[3]<=h):raise ValueError(key+':invalid_eye_crop')
                row['eyes'][side]=dict(bbox=box)
            groups[digest]=row
    return list(groups.values()),duplicates
def panel(source,row):
    with Image.open(source) as im:
        im=im.convert('RGB');out=Image.new('RGB',(224,224))
        transforms=[]
        for i,side in enumerate(('image_left','image_right')):
            box=row['eyes'][side]['bbox'];crop=im.crop(box);w,h=crop.size
            scale=min(224/w,112/h);nw,nh=max(1,round(w*scale)),max(1,round(h*scale))
            crop=crop.resize((nw,nh),Image.Resampling.BILINEAR);x,y=(224-nw)//2,i*112+(112-nh)//2
            out.paste(crop,(x,y));transforms.append(dict(side=side,bbox=box,scale_xy=[nw/w,nh/h],offset=[x,y]))
        return out,transforms

def tensor(im):
    a=np.asarray(im,np.float32).transpose(2,0,1)/255
    return torch.from_numpy((a-np.array([.485,.456,.406],np.float32)[:,None,None])/np.array([.229,.224,.225],np.float32)[:,None,None])

def scores(model,images,labels):
    model.eval();probs=[]
    with torch.no_grad():
        for i in range(0,len(images),4):probs.extend(model(images[i:i+4]).softmax(1).cpu().tolist())
    p=np.asarray(probs);pred=p.argmax(1);cm=np.zeros((3,3),int)
    for y,g in zip(labels.cpu().tolist(),pred):cm[y,g]+=1
    recalls=[float(cm[i,i]/cm[i].sum()) for i in range(3)]
    return dict(accuracy=float(np.trace(cm)/cm.sum()),balanced_accuracy=float(np.mean(recalls)),
        class_recall=dict(zip(LABELS,recalls)),confusion_matrix=cm.tolist(),
        uncalibrated_scores=p.tolist(),interpretation='TRAIN fit only; not independent accuracy')

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--epochs',type=int,default=20);args=parser.parse_args()
    if (RUN/'completion.json').exists():raise RuntimeError('Refuse overwrite completed pilot')
    RUN.mkdir(exist_ok=True)
    rows,duplicates=selected_rows()
    write(RUN/'exact_duplicate_copies_excluded.json',duplicates)
    protected={str(p.relative_to(ROOT)):sha(p) for p in DATA.rglob('*') if p.is_file()}
    for p in [resolve_workspace_path(ROOT/'data/reviews/hirschberg_review_all_v1/reviews.latest.json'),resolve_workspace_path(ROOT/'research/hirschberg_localization/runs/review163_incremental_20261009_v1/pupil_reflex_final.pt'),resolve_workspace_path(ROOT/'research/hirschberg_localization/runs/review163_incremental_20261009_v1/iris_final.pt'),resolve_workspace_path(ROOT/'research/hirschberg_localization/runs/review163_screening_geometry_20261009_v1/screening_geometry.joblib')]:
        protected[str(p.relative_to(ROOT))]=sha(p)
    write(RUN/'protected_before.json',protected)
    counts=Counter(r['group'] for r in rows)
    config=dict(seed=31415,epochs=args.epochs,batch_size=4,loss='weighted_cross_entropy',
        head_lr=.001,layer4_lr=.0001,trainable='layer4 + 3-class head; BatchNorm stats frozen',
        input='two eye patches 224x112 letterboxed vertically into 224x224, no point overlays',
        augment='brightness/contrast +/-10%; no flip/rotation/warp',classes=LABELS,counts=dict(counts),
        arms=['resnet18_ImageNet_v1','resnet50_ImageNet_v1'],final_epoch_only=True,
        split='all current unique selected images TRAIN; no validation/test or model selection',
        clinical_reference_independently_verified=False,subject_overlap_unresolved=True,
        localizer_changed=False,classification_only=True,stylegan_images_used_for_classifier=False)
    write(RUN/'protocol.json',config);protocol_hash=sha(RUN/'protocol.json')
    (RUN/'inputs').mkdir(exist_ok=False);(RUN/'gan_dataset').mkdir(exist_ok=False)
    panels=[];metadata=[]
    for i,r in enumerate(rows):
        source=DATA/r['output_path'];assert sha(source)==r['source_sha256']
        im,transform=panel(source,r);im.save(RUN/'inputs'/(r['image_id']+'.png'));panels.append(im)
        # GAN fixed 256 square tensor; pad instead of inventing/upscaling detail.
        gan=Image.new('RGB',(256,256));gan.paste(im,(16,16));gan.save(RUN/'gan_dataset'/f'{i:04d}.png')
        metadata.append(dict(image_id=r['image_id'],class_label=r['group'],source_path=r['source_path'],
            source_sha256=r['source_sha256'],crop_transforms=transform,training_exposed=True))
    write(RUN/'snapshot.json',metadata)
    write(RUN/'gan_dataset/dataset.json',dict(labels=[[f'{i:04d}.png',LABELS.index(r['group'])] for i,r in enumerate(rows)]))
    with zipfile.ZipFile(RUN/'stylegan_selected.zip','w',compression=zipfile.ZIP_STORED) as z:
        for p in (RUN/'gan_dataset').iterdir():z.write(p,p.name)
    modules=['requests','tqdm','psutil','ninja','pyspng','imageio','imageio_ffmpeg']
    preflight=dict(missing_modules=[x for x in modules if importlib.util.find_spec(x) is None],nvcc=shutil.which('nvcc'),
        msvc_cl=shutil.which('cl'),gpu_vram_gb=torch.cuda.get_device_properties(0).total_memory/1024**3,
        official_recommended_vram_gb=12,torch_version=str(torch.__version__),
        generated_images=0,synthetic_labels_accepted=0,packages_installed=0)
    official=resolve_workspace_path(ROOT/'research/hirschberg_localization/runs/resnet50_stylegan_strict33_20261010_v1/stylegan2_ada_official')
    preflight['official_commit']='d72cc7d041b42ec8e806021a205ed9349f87c6a4'
    command=[sys.executable,str(official/'train.py'),'--outdir='+str(RUN/'gan_runs'),'--data='+str(RUN/'stylegan_selected.zip'),
        '--gpus=1','--cfg=auto','--batch=4','--kimg=1','--cond=1','--aug=ada','--metrics=none','--mirror=0','--dry-run']
    attempt=subprocess.run(command,capture_output=True,text=True,timeout=60)
    preflight.update(dry_run_returncode=attempt.returncode,dry_run_stderr=attempt.stderr[-6000:],
        dry_run_stdout=attempt.stdout[-6000:],status='BLOCKED_DEPENDENCIES' if attempt.returncode else 'PREFLIGHT_PASS_NOT_TRAINED',command=command)
    write(RUN/'stylegan_preflight.json',preflight)
    print('StyleGAN preflight:',preflight['status'],preflight['missing_modules'],flush=True)
    mean=torch.tensor([.485,.456,.406])[:,None,None];std=torch.tensor([.229,.224,.225])[:,None,None]
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    images=torch.stack([tensor(im) for im in panels]).to(device);y=torch.tensor([LABELS.index(r['group']) for r in rows],device=device)
    weights=torch.tensor([len(rows)/(3*counts[c]) for c in LABELS],device=device)
    report={};start=time.monotonic()
    for name in ('resnet18','resnet50'):
        random.seed(31415);np.random.seed(31415);torch.manual_seed(31415);torch.cuda.manual_seed_all(31415)
        model=resnet(name)
        weight_path=Path.home()/'.cache/torch/hub/checkpoints/resnet18-f37072fd.pth' if name=='resnet18' else resolve_workspace_path(ROOT/'research/hirschberg_localization/runs/resnet50_stylegan_strict33_20261010_v1/resnet50_imagenet_v1.pth')
        weight_hash=sha(weight_path)
        expected='f37072fd' if name=='resnet18' else '0676ba61';assert weight_hash.startswith(expected)
        model.load_state_dict(torch.load(weight_path,map_location='cpu',weights_only=True),strict=True)
        width=model.fc.in_features;model.fc=nn.Linear(width,3)
        for p in model.parameters():p.requires_grad=False
        for p in list(model.layer4.parameters())+list(model.fc.parameters()):p.requires_grad=True
        model=model.to(device)
        optimizer=torch.optim.Adam([dict(params=model.layer4.parameters(),lr=.0001),dict(params=model.fc.parameters(),lr=.001)])
        loss_fn=nn.CrossEntropyLoss(weight=weights)
        before=scores(model,images,y);losses=[]
        # Identical augmentation/index sequence across arms, no milestones chosen.
        rng=np.random.default_rng(31415)
        for epoch in range(args.epochs):
            model.eval() # Frozen BatchNorm; Dropout absent in this architecture.
            total=0.;order=rng.permutation(len(rows))
            for offset in range(0,len(rows),4):
                idx=order[offset:offset+4];aug=[]
                for index in idx:
                    im=ImageEnhance.Brightness(panels[index]).enhance(float(rng.uniform(.9,1.1)))
                    im=ImageEnhance.Contrast(im).enhance(float(rng.uniform(.9,1.1)));aug.append(tensor(im))
                batch=torch.stack(aug).to(device);target=y[torch.tensor(idx,device=device)]
                optimizer.zero_grad();loss=loss_fn(model(batch),target);loss.backward();optimizer.step();total+=loss.item()*len(idx)
            losses.append(total/len(rows))
            if (epoch+1)%5==0:print(name,'epoch',epoch+1,'loss',round(losses[-1],4),flush=True)
        final=scores(model,images,y)
        torch.save(dict(architecture=name,state_dict={k:v.cpu() for k,v in model.state_dict().items()},classes=LABELS,
            config=config,initial_weight_sha256=weight_hash,protocol_sha256=protocol_hash),RUN/(name+'_candidate_final.pt'))
        report[name]=dict(before=before,final=final,losses=losses,initial_weight_sha256=weight_hash,
            checkpoint_sha256=sha(RUN/(name+'_candidate_final.pt')),
            parameters=sum(p.numel() for p in model.parameters()),trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
        del model,optimizer;torch.cuda.empty_cache()
    write(RUN/'train_results.json',report)
    after={p:sha(resolve_workspace_path(ROOT/p)) for p in protected};write(RUN/'protected_after.json',after)
    changed=[p for p in protected if protected[p]!=after[p]];assert not changed
    write(RUN/'completion.json',dict(protocol_sha256=protocol_hash,images=len(rows),counts=dict(counts),
        elapsed_seconds=time.monotonic()-start,protected_files=len(protected),protected_changes=changed,
        stylegan_status=preflight['status'],generated_images=0,synthetic_training=False,
        independent_evaluation=False,model_promoted=False,classification_only=True,
        checkpoint_files=['resnet18_candidate_final.pt','resnet50_candidate_final.pt']))
    text='# ResNet18 vs ResNet50 / current selected folder pilot\n\n'
    for name,result in report.items():
        final=result['final'];text+=f'{name}: TRAIN accuracy={final["accuracy"]:.4f}, balanced accuracy={final["balanced_accuracy"]:.4f}; class recalls={final["class_recall"]}.\n\n'
    text+=f'All {len(rows)} unique images were TRAIN. These are fit diagnostics, not screening accuracy, probabilities or evidence of improved generalization. '
    text+='No architecture chosen/promoted. Pupil/reflex/iris localizers unchanged. GAN did not train: official dry-run logs and environment limits are in stylegan_preflight.json. '
    text+=f'Dataset ZIP is preparation only, not synthetic data. Conditional GAN with {dict(counts)} has severe memorization/label-validity risk; generated labels must never be assumed clinically valid.\n'
    (RUN/'REPORT.md').write_text(text,encoding='utf-8')
    print(json.dumps(read(RUN/'completion.json')),flush=True)

if __name__=='__main__':main()
