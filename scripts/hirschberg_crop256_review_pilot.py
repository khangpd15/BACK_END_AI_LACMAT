"""Fixed localization pilot and versioned proposals for explicit human review."""
from __future__ import annotations
import argparse
import copy
import json
import math
import os
import random
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.workspace_paths import resolve_workspace_path
from scripts.hirschberg_all_image_review import digest, write_json, read_jsonl, review_errors, resolve_review_image
from scripts.hirschberg_review100_finetune import WORK, INITIAL
from scripts.hirschberg_reviewed_incremental_train import OUT as INITIAL_RUN, crop_input
from scripts.hirschberg_iris_geometry_stable_pilot import stable_model, OUT as ROI_RUN
from scripts.hirschberg_iris_geometry_pilot import predict_geometry, metric
from scripts.hirschberg_localizer import network, prepare, localization_loss
from scripts.export_hirschberg_review163_steps import decode, overlay, panel
from research.hirschberg_localization.eye_crops import to_crop
from research.hirschberg_localization.geometry import summarize

OUT = resolve_workspace_path(ROOT / 'research/hirschberg_localization/runs/crop256_human_review_20261010_v1')
IRIS_RUN = resolve_workspace_path(ROOT / 'research/hirschberg_localization/runs/review163_mixed_crop_aug_20261009_v2')
SIDES = ('image_left', 'image_right')


def protected_snapshot(out, after=False):
    if not after:
        old=json.loads((WORK/'protected_before.json').read_text())
        write_json(out/'historical_missing_paths.json',[p for p in old if not (resolve_workspace_path(ROOT/p)).is_file()])
        write_json(out/'protected_before.json',{p:digest(resolve_workspace_path(ROOT/p)) for p in old if (resolve_workspace_path(ROOT/p)).is_file()})
        return
    before=json.loads((out/'protected_before.json').read_text())
    with ThreadPoolExecutor(max_workers=8) as pool:
        hashes=list(pool.map(lambda p:digest(resolve_workspace_path(ROOT/p)) if (resolve_workspace_path(ROOT/p)).is_file() else None,before))
    current=dict(zip(before,hashes))
    changed=[p for p,h in before.items() if current[p]!=h]
    write_json(out/'protected_after.json',current)
    write_json(out/'integrity.json',{'protected_files':len(before),'changed':changed})
    assert not changed,changed[:10]


def padded_box(box, width, height):
    if not box or len(box) != 4 or not all(math.isfinite(v) for v in box):
        return None
    x0, y0, x1, y1 = box
    if x1 <= x0 or y1 <= y0:
        return None
    dx, dy = (x1-x0)*.1, (y1-y0)*.1
    result = [max(0, math.floor(x0-dx)), max(0, math.floor(y0-dy)),
              min(width, math.ceil(x1+dx)), min(height, math.ceil(y1+dy))]
    return result if result[0] < result[2] and result[1] < result[3] else None


def freeze():
    if OUT.exists():
        assert {p.name for p in OUT.iterdir()} <= {'protected_before.json','historical_missing_paths.json'}, 'Refuse overwrite of a frozen experiment'
    manifest = json.loads((WORK/'manifest.json').read_text(encoding='utf-8'))['items']
    reviews = {r['image_id']:r for r in read_jsonl(WORK/'reviews.jsonl')}
    old = json.loads((ROI_RUN/'snapshot.json').read_text(encoding='utf-8'))
    rois = {r['image_id']:r['eyes'] for r in old['training_images']+old['inference_images']}
    base = {r['image_id']:r for r in read_jsonl(WORK/'proposals.jsonl')}
    entries = []
    for item in manifest:
        source=resolve_review_image(item,WORK)
        review = reviews.get(item['image_id'])
        if review and review['decision']=='reviewed':
            assert not review_errors(item, review), item['image_id']
        row = {'item':item, 'resolved_source_path':str(source.relative_to(ROOT)), 'review':review, 'eyes':{}}
        for side in SIDES:
            coarse = base[item['image_id']].get(side, {})
            # Frozen detector/CNN-seeded ROI only; never center on human labels.
            seed = rois[item['image_id']][side]['bbox'] or coarse.get('bbox')
            row['eyes'][side] = {'bbox':padded_box(seed,item['width'],item['height']),
                                 'iris_bbox':rois[item['image_id']][side]['bbox'],
                                 'eyelid_contour':coarse.get('eyelid_contour',[]),
                                 'crop_provenance':rois[item['image_id']][side].get('crop_source','frozen_detector_ROI')}
        entries.append(row)
    OUT.mkdir(parents=True,exist_ok=True)
    protected_snapshot(OUT)
    protected = json.loads((OUT/'protected_before.json').read_text())
    for row in entries:protected[row['resolved_source_path']]=row['item']['sha256']
    paths=[]
    for folder in (resolve_workspace_path(ROOT/'data/processed'), resolve_workspace_path(ROOT/'app/models'), resolve_workspace_path(ROOT/'archive/provenance/ai/hirschberg/models'),
                   resolve_workspace_path(ROOT/'research/hirschberg_localization/runs'), resolve_workspace_path(ROOT/'data_after_review163_all618_v1')):
        for p in folder.rglob('*'):
            if p.is_file() and not p.is_relative_to(OUT):
                paths.append(p)
    print(json.dumps({'hashing_protected_files':len(paths)}),flush=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for p,h in zip(paths,pool.map(digest,paths)):
            protected[str(p.relative_to(ROOT))]=h
    for p in WORK.iterdir():
        if p.is_file(): protected[str(p.relative_to(ROOT))] = digest(p)
    write_json(OUT/'protected_before.json', protected)
    write_json(OUT/'snapshot.json', entries)
    config = {'seed':31415, 'size':256, 'steps':600, 'batch':8, 'lr':.0001,
              'loss':'original spatial CE sigma2.5 + 0.1 visibility CE',
              'crop':'frozen detector/CNN-seeded tight ROI +10% padding; no human GT seed',
              'train_images':sum(bool(r['review'] and r['review']['decision']=='reviewed') for r in entries),
              'proposal_images':len(entries), 'subject_overlap_unresolved':True,
              'selection':'final600 only; no milestone/seed search', 'independent_evaluation':False,
              'iris_training':False, 'iris_input':192,
              'augmentation':'brightness uniform0.9..1.1; no geometry or source edits',
              'pr_initializer':str((INITIAL_RUN/'pupil_reflex_final.pt').relative_to(ROOT)),
              'iris_checkpoint':str((IRIS_RUN/'iris_final.pt').relative_to(ROOT))}
    config['checkpoint_hashes']={p:digest(resolve_workspace_path(ROOT/p)) for p in (config['pr_initializer'],config['iris_checkpoint'])}
    write_json(OUT/'config.json',config)
    (OUT/'PROTOCOL.md').write_text(
        '# Frozen crop256 proposal pilot\n\n'+json.dumps(config,indent=2)+'\n\n'
        'This is a combined crop/resolution experiment, not an isolated resolution ablation. '
        'Same pupil/reflex architecture and original loss. Train confirmed human-reviewed images only; '
        'GT checks coverage after label-independent crop construction. Failed/missing crops and hidden points '
        'remain in the snapshot and diagnostics. No fabricated centers. Iris reuses existing mixed-crop candidate, '
        'with original192 input and decoder; derived circle is not segmentation. '
        'Original192 checkpoint and final256 candidate evaluated on SAME proposed crop and human labels, '
        'TRAIN fit only; do not claim generalization. Compare paired visible errors, raw peaks, emitted coverage, '
        'vector/valid human iris radius and iris errors separately. Hidden predictions are not scored as zero. '
        'All618 are inference/review proposals only; previously exposed holdouts cannot be independent tests. '
        'No disease classification changes, GAN, new clinical labels, automatic acceptance or classifier promotion. '
        'Protocol/snapshot/config and index plan hashed before train. Old sources/reviews/checkpoints/reports '
        'hashed before and after. Activate versioned proposals only after integrity succeeds, with pointer backup. '
        'Saved human reviews open first; Reset AI is explicit and never writes without human Save.\n',encoding='utf-8')
    write_json(OUT/'frozen_hashes.json',{n:digest(OUT/n) for n in ('snapshot.json','config.json','PROTOCOL.md')})
    print(json.dumps(config),flush=True)


def build_tensors(entries, size, torch):
    import numpy as np
    from PIL import Image
    yy,xx=np.mgrid[:size,:size]; result=[]; qc=Counter()
    for row in entries:
        review=row['review']
        if not review or review['decision']!='reviewed':continue
        with Image.open(resolve_workspace_path(ROOT/row['resolved_source_path'])) as im:image=im.convert('RGB')
        for side in SIDES:
            box=row['eyes'][side]['bbox']; ann=review['eyes'][side]
            covered=bool(box and all(ann['visibility'][k]!='visible' or
                box[0]<=ann[k][0]<box[2] and box[1]<=ann[k][1]<box[3] for k in ('pupil','reflex')))
            qc['eligible' if covered else 'crop_missing_or_miss']+=1
            if not covered:continue
            crop,t=crop_input(image,box,side);array,(sx,sy,left,top)=prepare(crop,size)
            heat=[];mask=[];flags=[]
            for k in ('pupil','reflex'):
                vis=ann['visibility'][k]; flags.append(('visible','occluded','not_visible').index(vis));mask.append(float(vis=='visible'))
                if vis=='visible':
                    x,y=to_crop(ann[k],t);x=x*sx+left;y=y*sy+top
                    heat.append(np.exp(-((xx-x)**2+(yy-y)**2)/(2*2.5**2)))
                else:heat.append(np.zeros((size,size)))
            result.append((torch.tensor(array),torch.tensor(np.array(heat),dtype=torch.float32),
                           torch.tensor(mask),torch.tensor(flags)))
    return result,dict(qc)


def assess(pr, iris, entries, size, torch, device):
    from PIL import Image
    details=[]
    for row in entries:
        if not row['review'] or row['review']['decision']!='reviewed':continue
        with Image.open(resolve_workspace_path(ROOT/row['resolved_source_path'])) as im:image=im.convert('RGB')
        for side in SIDES:
            eye=row['eyes'][side];ann=row['review']['eyes'][side]
            pred,_=decode(pr,image,eye['bbox'],side,torch,device,size)
            errors={}
            raw={k:pred['raw_predictions'].get(k,{}) for k in ('pupil','reflex')}
            for k in raw:
                if ann['visibility'][k]=='visible' and raw[k].get('in_crop_and_source'):
                    errors[k+'_px']=math.dist(raw[k]['peak_xy'],ann[k])
            if all(k+'_px' in errors for k in raw):
                p,r=raw['pupil']['peak_xy'],raw['reflex']['peak_xy'];gp,gr=ann['pupil'],ann['reflex']
                errors['vector_px']=math.hypot(r[0]-p[0]-gr[0]+gp[0],r[1]-p[1]-gr[1]+gp[1])
                if ann.get('iris_scale_valid'):
                    radius=math.dist(ann['iris_left'],ann['iris_right'])/2
                    if radius>0:errors['vector_over_iris_radius']=errors['vector_px']/radius
            edges=predict_geometry(iris,image,{'bbox':eye['iris_bbox']},side,torch,device)
            if ann.get('iris_scale_valid'):
                m=metric(edges,sorted([ann['iris_left'],ann['iris_right']],key=lambda p:p[0]))
                if m:errors.update({'iris_'+k:v for k,v in m.items()})
            details.append({'image_id':row['item']['image_id'],'side':side,'errors':errors,
                            'emitted':{k:bool(pred.get(k)) for k in raw},'raw_predictions':raw})
    return details


def run():
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    import torch
    from PIL import Image, ImageDraw
    assert not (OUT/'final.pt').exists(),'Refuse checkpoint overwrite'
    frozen=json.loads((OUT/'frozen_hashes.json').read_text())
    assert all(digest(OUT/n)==h for n,h in frozen.items())
    cfg=json.loads((OUT/'config.json').read_text()); entries=json.loads((OUT/'snapshot.json').read_text(encoding='utf-8'))
    assert all(digest(resolve_workspace_path(ROOT/p))==h for p,h in cfg['checkpoint_hashes'].items())
    torch.set_num_threads(4); torch.manual_seed(cfg['seed']);torch.use_deterministic_algorithms(True)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    pr=network(torch,spatial_logits=True,targets=2).to(device)
    pr.load_state_dict(torch.load(resolve_workspace_path(ROOT/cfg['pr_initializer']),map_location=device,weights_only=True)['state_dict']);pr.eval()
    iris=stable_model(torch,torch.load(INITIAL,map_location='cpu',weights_only=True)).to(device)
    iris.load_state_dict(torch.load(resolve_workspace_path(ROOT/cfg['iris_checkpoint']),map_location=device,weights_only=True)['state_dict']);iris.eval()
    before=assess(pr,iris,entries,192,torch,device);write_json(OUT/'initial_train_details.json',before)
    tensors,qc=build_tensors(entries,cfg['size'],torch);assert tensors
    rng=random.Random(cfg['seed']);plan=[{'indices':[rng.randrange(len(tensors)) for _ in range(cfg['batch'])],
                                       'brightness':[rng.uniform(.9,1.1) for _ in range(cfg['batch'])]} for _ in range(cfg['steps'])]
    write_json(OUT/'index_plan.json',plan);write_json(OUT/'index_plan_hash.json',{'sha256':digest(OUT/'index_plan.json')})
    optimizer=torch.optim.Adam(pr.parameters(),lr=cfg['lr']);losses=[]
    for step,row in enumerate(plan,1):
        pr.train();parts=[torch.stack([tensors[i][j] for i in row['indices']]).to(device) for j in range(4)]
        brightness=torch.tensor(row['brightness'],device=device)[:,None,None,None]
        heat,vis=pr((parts[0]*brightness).clamp(0,1))
        loss=localization_loss(heat,parts[1],parts[2],torch)+.1*torch.nn.functional.cross_entropy(vis.reshape(-1,3),parts[3].reshape(-1))
        assert torch.isfinite(loss);optimizer.zero_grad();loss.backward();optimizer.step();losses.append(loss.item())
        if step%100==0:print(json.dumps({'step':step,'total':cfg['steps'],'loss':loss.item()}),flush=True)
    torch.save({'state_dict':pr.state_dict(),'size':256,'steps':600,'proposal_only':True,
                'snapshot_sha256':frozen['snapshot.json']},OUT/'final.pt');pr.eval()
    after=assess(pr,iris,entries,256,torch,device);write_json(OUT/'final_train_details.json',after)
    comparison={}
    for k in sorted({k for r in before+after for k in r['errors']}):
        pairs=[(a['errors'][k],b['errors'][k]) for a,b in zip(before,after) if k in a['errors'] and k in b['errors']]
        comparison[k]={'before':summarize([a for a,b in pairs]),'after':summarize([b for a,b in pairs]),
                       'delta':summarize([b-a for a,b in pairs])}
    write_json(OUT/'train_comparison.json',{'role':'TRAIN FIT ONLY','paired':comparison,'training_qc':qc,
               'emitted_before':dict(Counter(k for r in before for k,v in r['emitted'].items() if v)),
               'emitted_after':dict(Counter(k for r in after for k,v in r['emitted'].items() if v)),
               'losses':losses,'torch':str(torch.__version__),'device':device})
    (OUT/'panels').mkdir();proposals=[];links=[];counts=Counter()
    for i,row in enumerate(entries,1):
        item=row['item'];key=item['image_id']
        with Image.open(resolve_workspace_path(ROOT/row['resolved_source_path'])) as im:image=im.convert('RGB')
        proposal={'image_id':key,'sha256':item['sha256'],'method':'crop256_final600_review_only',
                  'coordinate_space':'stored_source_pixels','requires_human_review':True,'disease_label_inferred':False,
                  'proposal_warning':'Bản crop256 thử nghiệm; chưa đánh giá độc lập. Không phải nhãn đúng hoặc chẩn đoán.',
                  'automatically_accepted':False,'human_reviewed':bool(row['review'] and row['review']['decision']=='reviewed')}
        canvas=Image.new('RGB',(1800,470),'#202329')
        for si,side in enumerate(SIDES):
            eye=row['eyes'][side];pred,maps=decode(pr,image,eye['bbox'],side,torch,device,256)
            edges=predict_geometry(iris,image,{'bbox':eye['iris_bbox']},side,torch,device)
            candidate=copy.deepcopy(eye);candidate.update(pupil=pred['pupil'],reflex=pred['reflex'],
                  raw_predictions=pred['raw_predictions'],transforms=pred['heatmap_transforms'],
                  iris_scale_valid=False,visibility={'pupil':'pending_review','reflex':'pending_review'},
                  main_reflex_status='pending_review',iris_is_pupil=False,iris_top=None,iris_bottom=None)
            if edges:
                candidate.update(iris_left=edges[0],iris_right=edges[1],iris_center=[sum(p[j] for p in edges)/2 for j in (0,1)])
            else:candidate.update(iris_left=None,iris_right=None,iris_center=None)
            proposal[side]=candidate
            for k in ('pupil','reflex'):counts[k+'_available' if candidate[k] else k+'_unavailable']+=1
            counts['iris_available' if edges else 'iris_unavailable']+=1
            display={**pred,'iris_edges':edges}
            pictures=[image.crop(eye['bbox']) if eye['bbox'] else None,maps.get('pupil'),maps.get('reflex'),
                overlay(image,eye['bbox'],display,('pupil','iris','reflex','vector')) if eye['bbox'] else None,
                overlay(image,eye['bbox'],display,('pupil','iris','reflex'),row['review']['eyes'][side]) if eye['bbox'] and row['review'] else None]
            for col,(pic,title) in enumerate(zip(pictures,('Crop original','Pupil heatmap256','Reflex heatmap256','AI iris+pupil+reflex','Human points WHITE'))):
                canvas.paste(panel(pic,title,side+' | '+item['source_paths'][0].split('/')[-1]),(col*360,si*235))
            if eye['bbox']:
                folder=OUT/'panels'/key/side;folder.mkdir(parents=True)
                for pic,name in zip(pictures[:4],('crop','pupil_heatmap','reflex_heatmap','combined')):
                    if pic is not None:pic.save(folder/(name+'.png'))
        canvas.save(OUT/'panels'/(key+'.jpg'),quality=94)
        links.append(f'<a href="panels/{key}.jpg">{i:03d} {key}</a>');proposals.append(proposal)
        if i%100==0:print(json.dumps({'exported':i,'total':len(entries)}),flush=True)
    with (OUT/'proposals.jsonl').open('x',encoding='utf-8') as f:
        for p in proposals:f.write(json.dumps(p,ensure_ascii=False)+'\n')
    (OUT/'index.html').write_text('<meta charset="utf-8"><title>Crop256 human review</title><h1>AI proposals — cần người chấm</h1><p>163 ảnh có nhãn cũ mở bằng nhãn đã lưu trong tool. Không phải kết quả chẩn đoán.</p>'+'<br>'.join(links),encoding='utf-8')
    protected_snapshot(OUT,after=True)
    (OUT/'REPORT.md').write_text('# Crop256 localization proposal pilot\n\nTRAIN fit only. Human labels unchanged; no classifier promotion.\n\n'+json.dumps({'config':cfg,'training_qc':qc,'coverage':dict(counts),'paired_train':comparison},indent=2)+'\n',encoding='utf-8')
    write_json(OUT/'completion.json',{'completed':True,'images':len(entries),'coverage':dict(counts),
              'checkpoint_sha256':digest(OUT/'final.pt'),'proposals_sha256':digest(OUT/'proposals.jsonl'),
              'protected_changes':[],'independent_evaluation':False,'classifier_changed':False})


def activate():
    done=json.loads((OUT/'completion.json').read_text());assert done['completed']
    assert digest(OUT/'proposals.jsonl')==done['proposals_sha256']
    # Recheck protected inputs immediately before the intentional pointer update.
    protected_snapshot(OUT,after=True)
    pointer=WORK/'active_proposals.json';backup=OUT/'previous_active_proposals.json'
    assert not backup.exists(),'Already activated'
    backup.write_bytes(pointer.read_bytes())
    config={'path':str((OUT/'proposals.jsonl').relative_to(ROOT)),'sha256':done['proposals_sha256'],
            'checkpoint_sha256':done['checkpoint_sha256'],'role':'human_review_proposals_only',
            'reviewed_images_overridden':False,'automatically_accepted':False}
    temp=WORK/'active_proposals.crop256.tmp';write_json(temp,config);temp.replace(pointer)
    write_json(OUT/'activation.json',{'previous_pointer_sha256':digest(backup),'new_pointer_sha256':digest(pointer),
              'human_reviews_changed':False,'classifier_changed':False})
    print('Activated review-only proposals; saved human labels remain the initial view.',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('mode',choices=('freeze','run','activate'))
    mode=parser.parse_args().mode
    {'freeze':freeze,'run':run,'activate':activate}[mode]()
