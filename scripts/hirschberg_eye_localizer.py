"""Experimental per-eye CNN; optimize on validation geometry, never on previously viewed test."""
import argparse
import json
from pathlib import Path
import random
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.workspace_paths import resolve_workspace_path
from research.hirschberg_localization.data import ROOT, readiness, image_path, sha, latest
from research.hirschberg_localization.geometry import vector, radius_from_endpoints
from research.hirschberg_localization.eye_crops import crop_eye, to_crop, to_source, crop_conflicts
from scripts.hirschberg_localizer import network, localization_loss
from scripts.benchmark_hirschberg_geometry import run


def eye_tensors(row, eye, image, size, torch):
    import numpy as np
    from scripts.hirschberg_localizer import prepare
    from research.hirschberg_localization.data import VISIBILITY
    crop,t=crop_eye(image,eye,row['orientation'])
    array,letterbox=prepare(crop,size)
    sx,sy,left,top=letterbox
    yy,xx=np.mgrid[:size,:size]
    heat,mask,flags=[],[],[]
    for kind in ('pupil','reflex'):
        p=row['points'][eye+'_'+kind]
        visible=p['visibility']=='visible'
        flags.append(VISIBILITY.index(p['visibility']))
        mask.append(float(visible))
        if visible:
            x,y=to_crop(p['xy'],t)
            x,y=x*sx+left,y*sy+top
            heat.append(np.exp(-((xx-x)**2+(yy-y)**2)/(2*2.5**2)))
        else:
            heat.append(np.zeros((size,size)))
    return (torch.tensor(array),torch.tensor(np.asarray(heat),dtype=torch.float32),torch.tensor(mask),torch.tensor(flags))


def predict_eyes(model, image, orientation, size, torch, device):
    from scripts.hirschberg_localizer import prepare, inverse
    from research.hirschberg_localization.data import VISIBILITY
    output={}
    for eye in ('od','os'):
        crop,t=crop_eye(image,eye,orientation)
        array,letterbox=prepare(crop,size)
        with torch.no_grad():
            heat,flags=model(torch.tensor(array[None]).to(device))
            heat=heat.flatten(2).softmax(-1).reshape_as(heat)
        for i,kind in enumerate(('pupil','reflex')):
            flat=heat[0,i].argmax().item()
            local=inverse([flat%size,flat//size],letterbox)
            xy=to_source(local,t)
            probabilities=flags[0,i].softmax(0).cpu().tolist()
            output[eye+'_'+kind]={'peak_xy':xy,'visibility':VISIBILITY[max(range(3),key=lambda j:probabilities[j])],
                                 'visibility_probabilities':probabilities,'heatmap_peak':heat[0,i].max().item(),
                                 'in_image':0<=local[0]<crop.width and 0<=local[1]<crop.height,
                                 'crop_transform':t,'letterbox_transform':letterbox}
    return output


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='mode',required=True)
    p=sub.add_parser('train')
    p.add_argument('--reviews',type=Path,default=resolve_workspace_path(ROOT/'data/processed/hirschberg_localization_split_verified_v1.jsonl'))
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--size',type=int,default=160)
    p.add_argument('--epochs',type=int,default=40)
    p.add_argument('--batch-size',type=int,default=8)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--device',default='cpu')
    p=sub.add_parser('infer')
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--image',type=Path,required=True)
    p.add_argument('--orientation',choices=('unmirrored','mirrored'),required=True)
    p.add_argument('--bilateral-crop-confirmed',action='store_true',required=True)
    p.add_argument('--scales',type=Path,default=resolve_workspace_path(ROOT/'data/processed/hirschberg_iris_scale_reviews.jsonl'))
    p.add_argument('--device',default='cpu')
    args=parser.parse_args()
    import torch
    from PIL import Image
    if args.mode=='infer':
        checkpoint=torch.load(args.checkpoint,map_location=args.device,weights_only=True)
        if checkpoint['architecture']!='tiny_unet_eye_v3':
            parser.error('Expected per-eye v3 checkpoint')
        model=network(torch,spatial_logits=True,targets=2).to(args.device)
        model.load_state_dict(checkpoint['state_dict']);model.eval()
        with Image.open(args.image) as im:
            image=im.convert('RGB')
        result=predict_eyes(model,image,args.orientation,checkpoint['size'],torch,args.device)
        try:
            relative=args.image.resolve().relative_to(ROOT).as_posix()
        except ValueError:
            relative=None
        scale=latest(args.scales).get(relative)
        radii={eye:None for eye in ('od','os')}
        if scale and scale.get('decision')=='accepted' and scale.get('image_sha256')==sha(args.image):
            for eye in radii:
                if scale['scale_valid'].get(eye):
                    radii[eye]=radius_from_endpoints(scale['iris_endpoints'].get(eye+'_iris_left'),
                        scale['iris_endpoints'].get(eye+'_iris_right'),image.width,image.height)
        geometry={}
        for eye in radii:
            pupil,reflex=result[eye+'_pupil'],result[eye+'_reflex']
            geometry[eye]=vector(pupil['peak_xy'],reflex['peak_xy'],eye,args.orientation,radii[eye]) if all(p['visibility']=='visible' and p['in_image'] for p in (pupil,reflex)) else None
        measurable=all(p['visibility']=='visible' and p['in_image'] for p in result.values())
        print(json.dumps({'status':'HUMAN_REVIEW' if measurable else 'INCONCLUSIVE','points':result,
                          'geometry_proposals':geometry,'iris_radius_px':radii,'clinical_class':None,
                          'localizer_checkpoint_sha256':sha(args.checkpoint),
                          'scale_source':'human-reviewed endpoints' if any(r is not None for r in radii.values()) else None,
                          'crop_method':'bilateral_midpoint_heuristic','auto_accept_calibrated':False},indent=2))
        return
    if args.output.exists():
        parser.error('Refusing to overwrite experiment')
    if args.epochs<1 or args.size<32 or args.batch_size<1:
        parser.error('Invalid epochs/size/batch-size')
    rows,gate=readiness(args.reviews)
    if not gate['ready']:
        parser.error(json.dumps(gate))
    # Test rows are not loaded into tensors, crop checks, or model selection.
    development=[r for r in rows if r['split'] in ('train','val')]
    valid,excluded=[],{}
    for row in development:
        with Image.open(image_path(row['relative_path'])) as im:
            conflicts=crop_conflicts(row,im)
        if conflicts:
            excluded[row['relative_path']]=conflicts
        else:
            valid.append(row)
    training=[r for r in valid if r['split']=='train']
    validation=[r for r in valid if r['split']=='val']
    if not training or not validation:
        parser.error('No valid train/validation images')
    random.seed(args.seed);torch.manual_seed(args.seed)
    model=network(torch,spatial_logits=True,targets=2).to(args.device)
    optimizer=torch.optim.Adam(model.parameters(),lr=1e-3)
    prepared=[]
    for row in training:
        with Image.open(image_path(row['relative_path'])) as im:
            image=im.convert('RGB')
        prepared.extend(eye_tensors(row,eye,image,args.size,torch) for eye in ('od','os'))
    args.output.mkdir(parents=True)
    config={**vars(args),'output':str(args.output),'reviews':str(args.reviews),'reviews_sha256':sha(args.reviews),
            'architecture':'tiny_unet_eye_v3','torch_version':str(torch.__version__),
            'train_images':len(training),'val_images':len(validation),'train_eye_crops':len(prepared),
            'excluded_crop_conflicts':excluded,'test_evaluated':False,
            'selection_metric':'validation mean pupil-reflex vector error in source pixels',
            'crop_method':'bilateral_midpoint_heuristic_not_learned_detector'}
    (args.output/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    (args.output/'development_snapshot.json').write_text(json.dumps(valid,indent=2),encoding='utf-8')
    best=float('inf');history=[]
    for epoch in range(args.epochs):
        start=time.monotonic();model.train();random.shuffle(prepared);losses=[]
        for first in range(0,len(prepared),args.batch_size):
            batch=prepared[first:first+args.batch_size]
            x,target,mask,flags=[torch.stack([item[i] for item in batch]).to(args.device) for i in range(4)]
            heat,visibility=model(x)
            loss=localization_loss(heat,target,mask,torch)+.1*torch.nn.functional.cross_entropy(visibility.reshape(-1,3),flags.reshape(-1))
            optimizer.zero_grad();loss.backward();optimizer.step();losses.append(loss.item())
        model.eval()
        metrics=run(model,validation,args.size,torch,args.device,predictor=predict_eyes)
        score=metrics['summary']['vector_error_px']['mean']
        if score is None:
            raise ValueError('No validation geometry')
        item={'epoch':epoch+1,'loss':sum(losses)/len(losses),'val_vector_error_px':score,
              'val_center_error_px':metrics['center_error_px']['mean'],'epoch_seconds':time.monotonic()-start}
        history.append(item);print(json.dumps(item),flush=True)
        if score<best:
            best=score
            torch.save({'architecture':'tiny_unet_eye_v3','size':args.size,'epoch':epoch+1,'state_dict':model.state_dict(),
                        'selection_subjects':sorted({r['subject_id'] for r in valid}),
                        'selection_hashes':sorted({r['image_sha256'] for r in valid})},args.output/'best.pt')
            (args.output/'validation_geometry.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
        (args.output/'history.json').write_text(json.dumps(history,indent=2),encoding='utf-8')


if __name__=='__main__':
    main()
