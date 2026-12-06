"""Train all100 reviewed images as development-only, adding confirmed iris edges."""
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.workspace_paths import resolve_workspace_path
from scripts.hirschberg_all_image_review import digest, read_jsonl, review_errors, write_json
from scripts.hirschberg_review100_finetune import converted, protected_snapshot, INITIAL, WORK
from scripts.hirschberg_localizer import network, localization_loss, prepare, inverse
from scripts.hirschberg_eye_localizer import eye_tensors
from research.hirschberg_localization.eye_crops import crop_eye, crop_conflicts, to_crop, to_source

OUT = resolve_workspace_path(ROOT / 'research/hirschberg_localization/runs/review100_pupil_reflex_iris_v1')


def confirmed_edges(review, side, transform):
    eye = review['eyes'][side]
    if not eye.get('iris_scale_valid'):
        return None, 'not_confirmed'
    points = [to_crop(eye[k], transform) for k in ('iris_left', 'iris_right')]
    x0, y0, x1, y1 = transform['bbox']
    if not all(0 <= x < x1-x0 and 0 <= y < y1-y0 for x, y in points):
        return None, 'confirmed_edge_outside_eye_half'
    points.sort(key=lambda p: p[0])
    if points[0][0] >= points[1][0]:
        return None, 'degenerate_or_vertical_edges'
    return points, 'confirmed_valid'


def expanded_model(torch, checkpoint, device):
    # Keep the retained backbone and both old heads; add two new heatmap outputs.
    torch.manual_seed(31415)
    model = network(torch, spatial_logits=True, targets=4).to(device)
    state = model.state_dict()
    for key, value in checkpoint['state_dict'].items():
        if state[key].shape == value.shape:
            state[key] = value.clone()
        elif key in ('heat.weight', 'heat.bias'):
            state[key][:2] = value
        elif key in ('visible.weight', 'visible.bias'):
            state[key][:6] = value
        else:
            raise ValueError('Unexpected incompatible initializer: ' + key)
    model.load_state_dict(state)
    return model


def freeze(out):
    from PIL import Image
    if out.exists():
        raise ValueError('Never overwrite an experiment')
    items = json.loads((WORK/'manifest.json').read_text(encoding='utf-8'))['items']
    by_id = {i['image_id']: i for i in items}
    latest = {r['image_id']: r for r in read_jsonl(WORK/'reviews.jsonl')}
    reviews = [r for r in latest.values() if r['decision'] == 'reviewed']
    if len(reviews) != 100:
        raise ValueError('Expected exactly100 completed human reviews')
    qc = Counter()
    for review in reviews:
        item = by_id[review['image_id']]
        assert not review_errors(item, review)
        assert digest(resolve_workspace_path(ROOT/item['source_paths'][0])) == item['sha256']
        row = converted(item, review)
        with Image.open(resolve_workspace_path(ROOT/row['relative_path'])) as image:
            assert not crop_conflicts(row, image)
            for side, anatomical in (('image_left', 'od' if review['orientation']=='unmirrored' else 'os'),
                                     ('image_right', 'os' if review['orientation']=='unmirrored' else 'od')):
                _, transform = crop_eye(image, anatomical, review['orientation'])
                _, status = confirmed_edges(review, side, transform)
                qc[status] += 1
    assert qc['confirmed_valid'] > 0
    out.mkdir(parents=True)
    protected_snapshot(out)
    protected = json.loads((out/'protected_before.json').read_text(encoding='utf-8'))
    # Also protect the preceding experiment; it remains available for comparison.
    prior = resolve_workspace_path(ROOT/'research/hirschberg_localization/runs/review100_localizer_v1')
    for path in prior.rglob('*'):
        if path.is_file():
            protected[str(path.relative_to(ROOT))] = digest(path)
    write_json(out/'protected_before.json', protected)
    snapshot = {'human_reviews': reviews, 'items': [by_id[r['image_id']] for r in reviews],
                'inference_items': [i for i in items if i['image_id'] not in {r['image_id'] for r in reviews}]}
    write_json(out/'snapshot.json', snapshot)
    config = {'train_images':100,'train_eyes':200,'iris_qc':dict(qc),
              'targets':['pupil','reflex','iris_crop_left','iris_crop_right'],
              'architecture':'tiny_unet_eye_v3_iris_edges4_candidate', 'size':192,
              'seed':31415,'steps':280,'batch_size':8,'lr':0.0001,
              'loss':'original spatial CE over visible pupil/reflex and confirmed iris edges +0.1 pupil/reflex visibility CE',
              'initial_checkpoint':str(INITIAL.relative_to(ROOT)), 'initial_sha256':digest(INITIAL),
              'all100_train_authorization':'User explicitly requested all100 for localization then adding iris.',
              'subject_overlap_unresolved':True,'historical_val_test_reclassified_as_training_in_this_run':True,
              'independent_validation':False,'classifier_changed':False,'iris_center_ground_truth_used':False,
              'iris_visibility_loss_applied':False,'inference_images':len(snapshot['inference_items'])}
    write_json(out/'config.json', config)
    (out/'PROTOCOL.md').write_text(
        '# Frozen all100 pupil/reflex + iris-edge training\n\n'
        'User authorizes all100 reviewed images for localization. Historical split metadata is preserved, '
        'but all100 (34 train,7 val,7 test,52 pending) are training-exposed in this experiment. '
        'Subject overlap remains uncertain. No validation/test or independent accuracy claims. '
        'Fullface12/data_test_real are not training sources. No disease classifier training.\n\n'
        'Same retained UNet backbone; pupil/reflex heads initialized exactly from retained192 checkpoint. '
        'Two additional iris-edge heatmaps. Train only manually confirmed iris_scale_valid pairs passing crop QC; '
        'other iris channels masked, not labelled invisible. Iris visibility head ignored. '
        'Flip/sort edges into crop-left/right; invert to source pixels and sort source-left/right at inference. '
        'Iris center is derived midpoint, not learned pupil/iris center GT. Top/bottom and iris circle are not annotated GT.\n\n'
        'Original Gaussian sigma2.5 and normalized spatial CE, visibility CE0.1 for pupil/reflex only; '
        'Adam1e-4, uniform sampling batch8,seed31415,280 fixed steps,input192,final checkpoint only. '
        'No hyperparameter/seed search or choosing best epoch. Descriptive training loss only, not independent evaluation.\n\n'
        'Generate518 proposal-only predictions. Bilateral images use existing half-crop transform; '
        'fullface inputs use frozen detector eye ROI if available, else null proposals. '
        'Accept iris coordinate proposals only when finite,in crop,in image and left/right separated. '
        'Derived midpoint/diameter retained separately; predicted scale never auto-confirmed. '
        'Human reviews always win. Source images/old labels/old reports/checkpoints preserved. '
        'New candidate is integrated into annotation proposals, never promoted to screening classifier.\n', encoding='utf-8')
    write_json(out/'frozen_hashes.json',{n:digest(out/n) for n in ('snapshot.json','config.json','PROTOCOL.md')})
    print(json.dumps(config),flush=True)


def decode_crop(model, crop, transform, torch, device):
    array, letterbox = prepare(crop,192)
    with torch.no_grad():
        heat, visibility = model(torch.tensor(array[None]).to(device))
        heat = heat.flatten(2).softmax(-1).reshape_as(heat)
    result = {}
    for index, kind in enumerate(('pupil','reflex','iris_crop_left','iris_crop_right')):
        flat = heat[0,index].argmax().item()
        local = inverse([flat%192,flat//192],letterbox)
        source = to_source(local,transform)
        valid = 0<=local[0]<crop.width and 0<=local[1]<crop.height
        pred = {'peak_xy':source,'in_crop':valid,'heatmap_peak':heat[0,index].max().item()}
        if index<2:
            probabilities = visibility[0,index].softmax(0).cpu().tolist()
            pred.update(visibility=('visible','occluded','not_visible')[max(range(3),key=lambda n:probabilities[n])],
                        visibility_probabilities=probabilities)
        result[kind]=pred
    result['transform']={'crop':transform,'letterbox':letterbox}
    return result


def make_proposal(model,item,baseline,torch,device):
    from PIL import Image
    row=copy.deepcopy(baseline)
    with Image.open(resolve_workspace_path(ROOT/item['source_paths'][0])) as im:
        image=im.convert('RGB')
    methods=[]
    bilateral=min(image.size)<=400 or image.width/image.height>1.35
    for side,eye in (('image_left','od'),('image_right','os')):
        if baseline.get('method')=='FaceMesh_eye_ROI':
            box=baseline.get(side,{}).get('bbox')
            if box:
                box=list(map(int,box));crop=image.crop(box);flip=side=='image_right'
                if flip:crop=crop.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                transform={'bbox':box,'horizontal_flip':flip,'crop_width':crop.width}
                method='CNN4_FaceMesh_ROI_domain_shift'
            else:crop=None
        elif bilateral:
            crop,transform=crop_eye(image,eye,'unmirrored');method='CNN4_bilateral_half_ROI'
        else:crop=None
        output=row.setdefault(side,{})
        # Old unverified iris/reflex centers must not be used as CNN labels or fallbacks.
        for key in ('pupil','reflex','iris_left','iris_right','iris_center','iris_top','iris_bottom'):
            output[key]=None
        output['iris_scale_valid']=False
        if crop is None:
            output.update(cnn_predictions={},iris_status='NO_TRUSTWORTHY_ROI');methods.append('CNN4_NO_TRUSTWORTHY_ROI');continue
        pred=decode_crop(model,crop,transform,torch,device);output['cnn_predictions']=pred
        methods.append(method)
        valid=lambda p: p['in_crop'] and all(math.isfinite(v) for v in p['peak_xy']) and 0<=p['peak_xy'][0]<image.width and 0<=p['peak_xy'][1]<image.height
        for kind in ('pupil','reflex'):
            point=pred[kind];output[kind]=point['peak_xy'] if valid(point) and point['visibility']=='visible' else None
        edges=[pred['iris_crop_left'],pred['iris_crop_right']]
        if all(valid(p) for p in edges):
            xy=sorted([p['peak_xy'] for p in edges],key=lambda a:a[0])
            if xy[0][0]<xy[1][0]:
                output.update(iris_left=xy[0],iris_right=xy[1],iris_center=[(xy[0][0]+xy[1][0])/2,(xy[0][1]+xy[1][1])/2],
                              iris_status='CNN_EDGE_PROPOSAL_REQUIRES_REVIEW',iris_diameter_px=math.dist(*xy),
                              iris_center_source='derived_midpoint_of_CNN_edges_not_pupil',iris_method='CNN_confirmed_horizontal_edges')
        if output.get('iris_left') is None:output['iris_status']='CNN_IRIS_INCONCLUSIVE'
    row.update(method='+'.join(sorted(set(methods))),cnn_localizer_status='review100_pupil_reflex_iris_candidate',
               requires_human_review=True,automatically_accepted=False,disease_label_inferred=False,
               pupil_source='CNN_pupil_head_not_iris_midpoint',eyelid_source='existing_detector',
               proposal_warning='CNN pupil/reflex + iris thử nghiệm; train cả100 ảnh, chưa có đánh giá độc lập.')
    return row


def train(out):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    import numpy as np
    import torch
    from PIL import Image
    config=json.loads((out/'config.json').read_text(encoding='utf-8'))
    frozen=json.loads((out/'frozen_hashes.json').read_text(encoding='utf-8'))
    assert all(digest(out/name)==value for name,value in frozen.items())
    assert digest(INITIAL)==config['initial_sha256']
    if (out/'final.pt').exists():raise ValueError('Refusing checkpoint overwrite')
    snapshot=json.loads((out/'snapshot.json').read_text(encoding='utf-8'))
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    old=torch.load(INITIAL,map_location=device,weights_only=True)
    model=expanded_model(torch,old,device)
    assert torch.equal(model.heat.weight[:2],old['state_dict']['heat.weight'])
    tensors=[];yy,xx=np.mgrid[:192,:192]
    for review,item in zip(snapshot['human_reviews'],snapshot['items']):
        row=converted(item,review)
        with Image.open(resolve_workspace_path(ROOT/row['relative_path'])) as im:
            image=im.convert('RGB')
        for side,eye in (('image_left','od' if review['orientation']=='unmirrored' else 'os'),
                         ('image_right','os' if review['orientation']=='unmirrored' else 'od')):
            x,heat,mask,flags=eye_tensors(row,eye,image,192,torch)
            crop,transform=crop_eye(image,eye,review['orientation'])
            _,letterbox=prepare(crop,192);sx,sy,left,top=letterbox
            edges,status=confirmed_edges(review,side,transform)
            iris_heat=[]
            for index in range(2):
                if edges:
                    px,py=edges[index][0]*sx+left,edges[index][1]*sy+top
                    iris_heat.append(np.exp(-((xx-px)**2+(yy-py)**2)/(2*2.5**2)))
                else:iris_heat.append(np.zeros((192,192)))
            tensors.append((x,torch.cat((heat,torch.tensor(np.asarray(iris_heat),dtype=torch.float32))),
                            torch.cat((mask,torch.tensor([float(bool(edges))]*2))),flags))
    assert len(tensors)==200
    rng=random.Random(31415);plan=[[rng.randrange(200) for _ in range(8)] for _ in range(280)]
    write_json(out/'index_plan.json',plan)
    optimizer=torch.optim.Adam(model.parameters(),lr=.0001);losses=[];start=time.monotonic()
    for step,indices in enumerate(plan,1):
        model.train();x,target,mask,flags=[torch.stack([tensors[i][j] for i in indices]).to(device) for j in range(4)]
        heat,vis=model(x);loss=localization_loss(heat,target,mask,torch)+.1*torch.nn.functional.cross_entropy(vis[:,:2,:].reshape(-1,3),flags.reshape(-1))
        assert torch.isfinite(loss);optimizer.zero_grad();loss.backward();optimizer.step();losses.append(loss.item())
        if step%20==0:print(json.dumps({'step':step,'total':280,'loss':loss.item(),'seconds':time.monotonic()-start}),flush=True)
    torch.save({'architecture':config['architecture'],'targets':config['targets'],'size':192,'state_dict':model.state_dict(),
                'steps':280,'proposal_only':True,'snapshot_sha256':digest(out/'snapshot.json')},out/'final.pt')
    write_json(out/'training.json',{'losses':losses,'torch':str(torch.__version__),'device':device,'seconds':time.monotonic()-start,
                                   'independent_evaluation':False,'classification_trained':False})
    model.eval();baseline={r['image_id']:r for r in read_jsonl(WORK/'proposals.jsonl')};props=[]
    for index,item in enumerate(snapshot['inference_items'],1):
        try:row=make_proposal(model,item,baseline[item['image_id']],torch,device)
        except Exception as exc:row={'image_id':item['image_id'],'method':'CNN4_ERROR','error':str(exc),'image_left':{},'image_right':{}}
        row['checkpoint_sha256']=digest(out/'final.pt');props.append(row)
        if index%50==0:print(json.dumps({'proposals':index,'total':len(snapshot['inference_items'])}),flush=True)
    with (out/'proposals.jsonl').open('x',encoding='utf-8') as f:
        for row in props:f.write(json.dumps(row,ensure_ascii=False)+'\n')
    protected_snapshot(out,after=True)
    current={r['image_id']:r for r in read_jsonl(WORK/'reviews.jsonl')}
    assert all(current[r['image_id']]['eyes']==r['eyes'] for r in snapshot['human_reviews'])
    completion={'train_images':100,'iris_training_eyes':config['iris_qc']['confirmed_valid'],'proposals':len(props),
                'iris_proposal_eyes':sum(bool(r.get(s,{}).get('iris_left')) for r in props for s in ('image_left','image_right')),
                'errors':sum(r['method']=='CNN4_ERROR' for r in props),'checkpoint_sha256':digest(out/'final.pt'),
                'proposals_sha256':digest(out/'proposals.jsonl'),'independent_evaluation':False,
                'historical_val_test_now_training_exposed':True,'production_classifier_promoted':False,
                'human_labels_preserved':True,'protected_changes':[],'frozen_hashes':frozen}
    write_json(out/'completion.json',completion);print(json.dumps(completion),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('mode',choices=('freeze','train'))
    args=parser.parse_args()
    freeze(OUT) if args.mode=='freeze' else train(OUT)


if __name__=='__main__':main()
