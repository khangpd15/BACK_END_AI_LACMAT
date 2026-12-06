"""Frozen incremental pupil/reflex and stable iris training, development only."""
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
from scripts.hirschberg_review100_finetune import WORK, INITIAL, protected_snapshot
from scripts.hirschberg_localizer import network, prepare, inverse, localization_loss
from scripts.hirschberg_iris_geometry_stable_pilot import stable_model
from scripts.hirschberg_iris_geometry_pilot import predict_geometry, metric
from research.hirschberg_localization.eye_crops import to_crop, to_source
from research.hirschberg_localization.geometry import summarize

PRIOR = resolve_workspace_path(ROOT / 'research/hirschberg_localization/runs/review100_pupil_reflex_iris_v1')
IRIS = resolve_workspace_path(ROOT / 'research/hirschberg_localization/runs/iris_center_width_tightcrop_stable_v2')
OUT = resolve_workspace_path(ROOT / 'research/hirschberg_localization/runs/review163_incremental_20261009_v1')


def freeze():
    assert not OUT.exists(), 'Never overwrite an experiment'
    items = {r['image_id']: r for r in json.loads((WORK/'manifest.json').read_text(encoding='utf-8'))['items']}
    reviews = {r['image_id']: r for r in read_jsonl(WORK/'reviews.jsonl')}
    done = [r for r in reviews.values() if r['decision'] == 'reviewed']
    assert len(done) == 163, 'Review pool changed: audit before freeze'
    old = json.loads((IRIS/'snapshot.json').read_text(encoding='utf-8'))
    rois = {r['image_id']: r for r in old['training_images'] + old['inference_images']}
    detector = {r['image_id']: r for r in read_jsonl(WORK/'proposals.jsonl')}
    records, qc = [], Counter()
    for review in done:
        item = items[review['image_id']]
        assert not review_errors(item, review), (item['image_id'], review_errors(item, review))
        assert digest(resolve_workspace_path(ROOT/item['source_paths'][0])) == item['sha256']
        row = {'image_id': item['image_id'], 'source_path': item['source_paths'][0],
               'sha256': item['sha256'], 'subject_id': review['subject_id'], 'group': review['group'],
               'width': item['width'], 'height': item['height'], 'original_split': item['split'],
               'holdout_source': item.get('holdout_source'), 'human_review': review, 'eyes': {}}
        base = detector[item['image_id']]
        for side in ('image_left', 'image_right'):
            annotation = review['eyes'][side]
            if base.get('method') == 'FaceMesh_eye_ROI':
                box = base.get(side, {}).get('bbox')
                source = 'frozen_FaceMesh_ROI'
            elif min(item['width'], item['height']) <= 400 or item['width']/item['height'] > 1.35:
                middle = item['width']//2
                box = [0, 0, middle, item['height']] if side == 'image_left' else [middle, 0, item['width'], item['height']]
                source = 'existing_bilateral_half'
            else:
                box, source = None, 'NO_ROI'
            box = list(map(int, box)) if box else None
            covered = bool(box and all(annotation['visibility'][k] != 'visible' or
                          box[0] <= annotation[k][0] < box[2] and box[1] <= annotation[k][1] < box[3]
                          for k in ('pupil', 'reflex')))
            iris_box = rois[item['image_id']]['eyes'][side]['bbox']
            edges = sorted([annotation['iris_left'], annotation['iris_right']], key=lambda p:p[0]) if annotation.get('iris_scale_valid') else None
            iris_covered = bool(edges and iris_box and all(iris_box[0] <= x < iris_box[2] and iris_box[1] <= y < iris_box[3] for x,y in edges))
            row['eyes'][side] = {'annotation': copy.deepcopy(annotation), 'bbox': box, 'crop_source': source,
                                'pupil_reflex_eligible': covered, 'iris_bbox': iris_box,
                                'iris_edges': edges, 'iris_eligible': iris_covered}
            qc['pupil_reflex_eligible' if covered else 'pupil_reflex_crop_missing_or_miss'] += 1
            qc['iris_confirmed' if edges else 'iris_not_confirmed'] += 1
            if edges: qc['iris_eligible' if iris_covered else 'iris_crop_missing_or_miss'] += 1
        records.append(row)
    assert qc['pupil_reflex_eligible'] and qc['iris_eligible']
    OUT.mkdir(parents=True)
    protected_snapshot(OUT)
    protected = json.loads((OUT/'protected_before.json').read_text(encoding='utf-8'))
    for prior in (PRIOR, IRIS):
        for path in prior.rglob('*'):
            if path.is_file(): protected[str(path.relative_to(ROOT))] = digest(path)
    for path in (WORK/'reviews.jsonl', WORK/'reviews.latest.json', WORK/'reviewed_candidates.jsonl', WORK/'active_proposals.json'):
        protected[str(path.relative_to(ROOT))] = digest(path)
    active = json.loads((WORK/'active_proposals.json').read_text(encoding='utf-8'))
    protected[active['path']] = digest(resolve_workspace_path(ROOT/active['path']))
    write_json(OUT/'protected_before.json', protected)
    write_json(OUT/'snapshot.json', {'records': records, 'qc': dict(qc)})
    config = {'training_images':len(records), 'groups':dict(Counter(r['group'] for r in records)),
              'qc':dict(qc), 'size':192, 'seed':31415, 'pupil_reflex_steps':280, 'pupil_reflex_batch':8,
              'pupil_reflex_lr':.0001, 'iris_steps':600, 'iris_batch':16, 'iris_lr':.001,
              'pupil_reflex_initializer':str((PRIOR/'final.pt').relative_to(ROOT)),
              'pupil_reflex_initializer_sha256':digest(PRIOR/'final.pt'),
              'iris_initializer':str((IRIS/'final.pt').relative_to(ROOT)), 'iris_initializer_sha256':digest(IRIS/'final.pt'),
              'independent_evaluation':False, 'historical_holdouts_training_exposed':True,
              'subject_overlap_unresolved':True, 'disease_classifier_changed':False,
              'active_proposals_changed':False, 'checkpoint_selection':'final fixed step only'}
    write_json(OUT/'config.json', config)
    (OUT/'PROTOCOL.md').write_text(
        '# Frozen incremental localization training\n\n'
        'User requests newly corrected images plus original100 for localization. Freeze163 human-reviewed images; '
        'drafts and unconfirmed iris edges excluded from loss. Train all reviewed sources, including historical '
        'test and reserved fullface12/real images: these are now training-exposed for this candidate, never independent evaluation. '
        'Subject overlap remains uncertain. No disease classification, clinical accuracy or diagnosis claims.\n\n'
        'Pupil/reflex: retain same UNet architecture and first two trained outputs from all100 checkpoint; '
        'discard failed iris heatmaps rather than retrain them. Original spatial CE sigma2.5 plus0.1 visibility CE, '
        'Adam1e-4,batch8,280steps. Iris: unchanged stable-v2 center/width/tilt architecture initialized from '
        'stable-v2 final checkpoint; e1/e2 remain frozen, SmoothL1 beta0.05,Adam0.001,batch16,600steps. '
        'Input192,seed31415,uniform fixed plans,aspect-preserving letterbox/right-eye flip,final steps only. '
        'No seed,threshold,architecture or best-checkpoint search. No source rotate/unwarp or annotation edits.\n\n'
        'Frozen detector-only ROIs: bilateral halves for pupil/reflex; FaceMesh ROI for fullface. '
        'Iris uses existing frozen tight ROIs generated without GT from prior pilot. GT only checks crop coverage '
        'after ROI selection. Missing/crop-miss eyes retained in QC and diagnostics but excluded from affected loss. '
        'No forced hidden points, no iris-center substitution for pupil. Evaluate before/after on identical TRAIN '
        'labels only; pupil/reflex/vector and iris edge/center/width separately. Missing predictions not zero errors. '
        'Class groups and source splits retained as metadata. Check protected hashes before/after. '
        'Save new checkpoints only; tool proposals and screening models remain unchanged in this task.\n', encoding='utf-8')
    write_json(OUT/'frozen_hashes.json', {n:digest(OUT/n) for n in ('snapshot.json','config.json','PROTOCOL.md')})
    print(json.dumps(config), flush=True)


def crop_input(image, box, side):
    from PIL import Image
    crop = image.crop(box)
    if side == 'image_right': crop = crop.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    return crop, {'bbox':box, 'horizontal_flip':side == 'image_right', 'crop_width':crop.width}


def build_tensors(records, torch):
    import numpy as np
    from PIL import Image
    pr, iris = [], []
    yy, xx = np.mgrid[:192,:192]
    for row in records:
        with Image.open(resolve_workspace_path(ROOT/row['source_path'])) as im: image = im.convert('RGB')
        for side, eye in row['eyes'].items():
            if eye['pupil_reflex_eligible']:
                crop, transform = crop_input(image, eye['bbox'], side)
                array, (sx,sy,left,top) = prepare(crop,192)
                heat, mask, flags = [], [], []
                for kind in ('pupil','reflex'):
                    visibility = eye['annotation']['visibility'][kind]
                    flags.append(('visible','occluded','not_visible').index(visibility))
                    mask.append(float(visibility == 'visible'))
                    if visibility == 'visible':
                        x,y = to_crop(eye['annotation'][kind], transform); x=x*sx+left; y=y*sy+top
                        heat.append(np.exp(-((xx-x)**2+(yy-y)**2)/(2*2.5**2)))
                    else: heat.append(np.zeros((192,192)))
                pr.append((torch.tensor(array),torch.tensor(np.array(heat),dtype=torch.float32),torch.tensor(mask),torch.tensor(flags)))
            if eye['iris_eligible']:
                crop, transform = crop_input(image, eye['iris_bbox'], side)
                array, (sx,sy,left,top) = prepare(crop,192)
                points = [to_crop(p,transform) for p in eye['iris_edges']]
                points = sorted([[(x*sx+left)/192,(y*sy+top)/192] for x,y in points],key=lambda p:p[0])
                iris.append((torch.tensor(array),torch.tensor(points,dtype=torch.float32).flatten()))
    return pr, iris


def fit_metrics(pr_model, iris_model, records, torch, device):
    from PIL import Image
    values = {k:[] for k in ('pupil_px','reflex_px','vector_px','vector_over_human_iris_radius','iris_edge_px','iris_center_px','iris_diameter_px')}
    details=[]
    pr_model.eval(); iris_model.eval()
    for row in records:
        with Image.open(resolve_workspace_path(ROOT/row['source_path'])) as im:image=im.convert('RGB')
        for side,eye in row['eyes'].items():
            result={'image_id':row['image_id'],'side':side,'pupil_reflex_eligible':eye['pupil_reflex_eligible'],'iris_eligible':eye['iris_eligible']}
            errors, predictions = {}, {}
            if eye['bbox']:
                crop,t=crop_input(image,eye['bbox'],side);array,letterbox=prepare(crop,192)
                with torch.no_grad():heat,flags=pr_model(torch.tensor(array[None]).to(device))
                for j,kind in enumerate(('pupil','reflex')):
                    flat=heat[0,j].argmax().item();local=inverse([flat%192,flat//192],letterbox)
                    xy=to_source(local,t); valid=0<=local[0]<crop.width and 0<=local[1]<crop.height
                    predictions[kind]=xy if valid else None
                    if eye['annotation']['visibility'][kind]=='visible' and valid:
                        error=math.dist(xy,eye['annotation'][kind]);values[kind+'_px'].append(error);errors[kind+'_px']=error
                if all(predictions.get(k) and eye['annotation']['visibility'][k]=='visible' for k in ('pupil','reflex')):
                    p,r=predictions['pupil'],predictions['reflex'];gp,gr=eye['annotation']['pupil'],eye['annotation']['reflex']
                    error=math.hypot(r[0]-p[0]-(gr[0]-gp[0]),r[1]-p[1]-(gr[1]-gp[1]))
                    values['vector_px'].append(error);errors['vector_px']=error
                    if eye['iris_edges']:
                        normalized=error/(math.dist(*eye['iris_edges'])/2)
                        values['vector_over_human_iris_radius'].append(normalized);errors['vector_over_human_iris_radius']=normalized
            iris_prediction = predict_geometry(iris_model,image,{'bbox':eye['iris_bbox']},side,torch,device)
            iris_metric=metric(iris_prediction,eye['iris_edges']) if eye['iris_edges'] else None
            if iris_metric:
                for dest,src in (('iris_edge_px','edge_error_px'),('iris_center_px','center_error_px'),('iris_diameter_px','diameter_error_px')):values[dest].append(iris_metric[src])
            result.update(predictions=predictions,errors=errors,iris_prediction=iris_prediction,iris_metrics=iris_metric)
            details.append(result)
    return {'role':'TRAIN FIT ONLY', 'independent_evaluation':False, 'metrics':{k:summarize(v) for k,v in values.items()},
            'all_eyes':len(details),'iris_prediction_coverage':sum(bool(r['iris_metrics']) for r in details)}, details


def train():
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    import torch
    assert not (OUT/'pupil_reflex_final.pt').exists() and not (OUT/'iris_final.pt').exists()
    frozen=json.loads((OUT/'frozen_hashes.json').read_text());assert all(digest(OUT/n)==h for n,h in frozen.items())
    config=json.loads((OUT/'config.json').read_text());records=json.loads((OUT/'snapshot.json').read_text(encoding='utf-8'))['records']
    assert digest(PRIOR/'final.pt')==config['pupil_reflex_initializer_sha256']
    assert digest(IRIS/'final.pt')==config['iris_initializer_sha256']
    torch.set_num_threads(4);torch.manual_seed(31415);torch.use_deterministic_algorithms(True)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    old=torch.load(PRIOR/'final.pt',map_location='cpu',weights_only=True)['state_dict']
    state={k:v.clone() for k,v in old.items()}
    for k in ('heat.weight','heat.bias'):state[k]=state[k][:2]
    for k in ('visible.weight','visible.bias'):state[k]=state[k][:6]
    pr_model=network(torch,spatial_logits=True,targets=2).to(device);pr_model.load_state_dict(state)
    iris_model=stable_model(torch,torch.load(INITIAL,map_location='cpu',weights_only=True)).to(device)
    iris_model.load_state_dict(torch.load(IRIS/'final.pt',map_location=device,weights_only=True)['state_dict'])
    pr,iris=build_tensors(records,torch)
    initial,details=fit_metrics(pr_model,iris_model,records,torch,device)
    write_json(OUT/'initial_training_fit.json',initial);write_json(OUT/'initial_training_fit_details.json',details)
    logs={}
    for name,model,tensors,steps,batch,lr in (('pupil_reflex',pr_model,pr,280,8,.0001),('iris',iris_model,iris,600,16,.001)):
        rng=random.Random(31415);plan=[[rng.randrange(len(tensors)) for _ in range(batch)] for _ in range(steps)]
        write_json(OUT/(name+'_index_plan.json'),plan)
        optimizer=torch.optim.Adam([p for p in model.parameters() if p.requires_grad],lr=lr)
        losses=[];start=time.monotonic()
        for step,indices in enumerate(plan,1):
            model.train();parts=[torch.stack([tensors[i][j] for i in indices]).to(device) for j in range(len(tensors[0]))]
            if name=='pupil_reflex':
                x,target,mask,flags=parts;heat,vis=model(x)
                loss=localization_loss(heat,target,mask,torch)+.1*torch.nn.functional.cross_entropy(vis.reshape(-1,3),flags.reshape(-1))
            else:x,target=parts;loss=torch.nn.functional.smooth_l1_loss(model(x),target,beta=.05)
            assert torch.isfinite(loss);optimizer.zero_grad();loss.backward();optimizer.step();losses.append(loss.item())
            if step%50==0:print(json.dumps({'head':name,'step':step,'total':steps,'loss':loss.item(),'seconds':time.monotonic()-start}),flush=True)
        torch.save({'architecture':'tiny_unet_eye_v3' if name=='pupil_reflex' else 'iris_center_width_tilt_groupnorm_v2',
                    'state_dict':model.state_dict(),'size':192,'steps':steps,'proposal_only':True,
                    'snapshot_sha256':frozen['snapshot.json']},OUT/(name+'_final.pt'))
        logs[name]={'losses':losses,'seconds':time.monotonic()-start,'training_eyes':len(tensors)}
    write_json(OUT/'training.json',dict(logs=logs,torch=str(torch.__version__),device=device))
    final,details=fit_metrics(pr_model,iris_model,records,torch,device)
    write_json(OUT/'final_training_fit.json',final);write_json(OUT/'final_training_fit_details.json',details)
    protected_snapshot(OUT,after=True)
    report='# Incremental localization training — TRAIN FIT ONLY\n\n'
    report+=f"Frozen163 reviewed images (100 original +63 new), {len(pr)} pupil/reflex eyes and {len(iris)} confirmed iris eyes used for loss.\n\n"
    report+='| Metric | Initial mean | Final mean | Initial/final count |\n|---|---:|---:|---:|\n'
    for k,a in initial['metrics'].items():
        b=final['metrics'][k];report+=f"| {k} | {a['mean']} | {b['mean']} | {a['count']}/{b['count']} |\n"
    report+='\nCounts/coverage can differ; means are descriptive TRAIN fit, not independent accuracy or model-selection evidence. '
    report+='All326 eyes remain in diagnostics, including crop misses. Missing predictions never contribute zero error. '
    report+='Historical test/fullface12/real sources in this snapshot are training-exposed; subject overlap unresolved. '
    report+='No diagnosis, disease classifier updates or automatic label acceptance. New final checkpoints only; active tool proposals unchanged.\n'
    (OUT/'REPORT.md').write_text(report,encoding='utf-8')
    write_json(OUT/'completion.json',{'training_images':len(records),'new_images':63,'pupil_reflex_training_eyes':len(pr),
               'iris_training_eyes':len(iris),'checkpoints':{n:digest(OUT/n) for n in ('pupil_reflex_final.pt','iris_final.pt')},
               'protected_changes':[],'independent_evaluation':False,'classifier_changed':False,'active_tool_unchanged':True,
               'frozen_hashes':frozen,'report_sha256':digest(OUT/'REPORT.md')})
    print(json.dumps({'completed':str(OUT),'final_training_fit':final}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('mode',choices=('freeze','train'))
    freeze() if parser.parse_args().mode=='freeze' else train()
