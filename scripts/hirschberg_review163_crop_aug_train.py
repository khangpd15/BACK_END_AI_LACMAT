"""Fixed mixed-ROI and photometric fine-tune; preserve labels/geometry/architecture."""
import argparse
import copy
import json
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from app.workspace_paths import resolve_workspace_path
from scripts.hirschberg_all_image_review import digest,write_json
from scripts import hirschberg_reviewed_incremental_train as prior
from scripts.hirschberg_iris_geometry_stable_pilot import stable_model
from scripts.hirschberg_localizer import network,localization_loss
from scripts.hirschberg_review100_finetune import INITIAL,WORK,protected_snapshot
from research.hirschberg_localization.geometry import summarize

OLD=prior.OUT
OUT=resolve_workspace_path(ROOT/'research/hirschberg_localization/runs/review163_mixed_crop_aug_20261009_v2')


def covered(eye,box):
    return bool(box and all(eye['annotation']['visibility'][k]!='visible' or
                box[0]<=eye['annotation'][k][0]<box[2] and box[1]<=eye['annotation'][k][1]<box[3]
                for k in ('pupil','reflex')))


def tight_records(records):
    output=copy.deepcopy(records)
    for row in output:
        for eye in row['eyes'].values():
            # Predetermined detector-only iris box; GT cannot generate or move it.
            eye['bbox']=eye['iris_bbox'] or eye['bbox']
            eye['pupil_reflex_eligible']=covered(eye,eye['bbox'])
            eye['crop_source']='frozen_tight_ROI_or_original_when_no_tight_ROI'
    return output


def photometric(x,brightness,gamma,blur_mix,torch):
    # No geometric transform: all centers/edges and coordinate inverses stay valid.
    result=(x.clamp(0,1).pow(gamma)*brightness).clamp(0,1)
    if blur_mix:
        blurred=torch.nn.functional.avg_pool2d(result,3,stride=1,padding=1)
        result=(1-blur_mix)*result+blur_mix*blurred
    return result


def freeze():
    assert not OUT.exists(),'Refuse overwrite'
    snap=json.loads((OLD/'snapshot.json').read_text(encoding='utf-8'))
    records=snap['records'];assert len(records)==163
    # Review source is unchanged since the authorized all163 freeze.
    before=json.loads((OLD/'protected_after.json').read_text())
    assert digest(WORK/'reviews.jsonl')==before[str((WORK/'reviews.jsonl').relative_to(ROOT))]
    tight=tight_records(records);variants=copy.deepcopy(records);counts=Counter()
    for base,extra in zip(records,tight):
        row=copy.deepcopy(extra)
        for side,eye in row['eyes'].items():
            eye['iris_eligible']=False
            eye['pupil_reflex_eligible']=eye['pupil_reflex_eligible'] and eye['bbox']!=base['eyes'][side]['bbox']
            counts['extra_tight_eligible' if eye['pupil_reflex_eligible'] else 'extra_tight_not_added']+=1
        variants.append(row)
    counts['original_pupil_reflex_eyes']=sum(e['pupil_reflex_eligible'] for r in records for e in r['eyes'].values())
    counts['iris_eyes']=sum(e['iris_eligible'] for r in records for e in r['eyes'].values())
    OUT.mkdir(parents=True);protected_snapshot(OUT)
    protected=json.loads((OUT/'protected_before.json').read_text())
    for p in OLD.rglob('*'):
        if p.is_file():protected[str(p.relative_to(ROOT))]=digest(p)
    for p in (WORK/'reviews.jsonl',WORK/'reviews.latest.json',WORK/'active_proposals.json'):
        protected[str(p.relative_to(ROOT))]=digest(p)
    write_json(OUT/'protected_before.json',protected)
    write_json(OUT/'snapshot.json',{'original_records':records,'tight_records':tight,'training_variants':variants,'qc':dict(counts)})
    config={'training_images':163,'new_labels':0,'qc':dict(counts),'input_size':192,'seed':31415,
            'steps':{'pupil_reflex':600,'iris':600},'batch':{'pupil_reflex':8,'iris':16},
            'lr':{'pupil_reflex':.0001,'iris':.0001},
            'initial_checkpoints':{n:digest(OLD/n) for n in ('pupil_reflex_final.pt','iris_final.pt')},
            'crop':'existing original ROI plus frozen detector-only tight iris ROI; no GT recentering',
            'augmentation':{'brightness':[.85,1.15],'gamma':[.9,1.1],'blur_blend_choices':[0,.15],
                            'probability':.75,'geometric_transform':False},
            'loss':'unchanged original spatial CE+0.1 visibility CE; iris SmoothL1 beta0.05',
            'architecture_changed':False,'geometry_algorithm_changed':False,'independent_evaluation':False,
            'selection':'final fixed steps only; no tuning/best epoch','runtime_promoted':False}
    write_json(OUT/'config.json',config)
    (OUT/'PROTOCOL.md').write_text('# Frozen mixed-crop / photometric localization pilot\n\n'+json.dumps(config,indent=2)+'\n\n'
        'No new labels: same163 reviewed training images and same human center/iris-edge annotations. '
        'Motivation: real-image bilateral half crops leave eyes small at input192. '
        'Keep original pupil/reflex crops in training; add existing detector-only tight ROI as a second view '
        'only where different and visible points lie inside. GT checks coverage after crop selection, never creates/moves a crop. '
        'Missing or crop-miss eyes retained in snapshot/diagnostics, no deletion or fabricated labels. '
        'Tight-view evaluation always uses frozen tight box if present, even if GT missed; never GT-select a good view. '
        'No new rotation,unwarp,source edits,loss weighting or architecture changes. Iris uses same confirmed frozen crops. '
        'Photometric brightness/gamma and mild blur change RGB only, no landmark coordinate transform. '
        'Use all163 as already-authorized training; historical test/fullface12 training-exposed. '
        'Fixed seed31415,600steps/head,Adam1e-4,uniform mixed views,final checkpoints only. '
        'Save index/augmentation plans before each head trains. Evaluate initial/final on ORIGINAL and TIGHT TRAIN views; '
        'paired errors on identical eyes, pupil/reflex/vector/iris separately. No independent test, model selection '
        'or clinical accuracy claim, no use of unlabeled real image as a target or benchmark. '
        'Existing page/classifier/tool remain bound to prior checkpoints. New localizer pair cannot silently replace '
        'classifier inputs; a separate matched feature/classifier rebuild is needed before integration.\n',encoding='utf-8')
    write_json(OUT/'frozen_hashes.json',{n:digest(OUT/n) for n in ('snapshot.json','config.json','PROTOCOL.md')})
    print(json.dumps(config),flush=True)


def paired(a,b):
    before={(r['image_id'],r['side']):r for r in a};after={(r['image_id'],r['side']):r for r in b}
    output={}
    for key in ('pupil_px','reflex_px','vector_px','vector_over_human_iris_radius','iris_edge_px','iris_center_px','iris_diameter_px'):
        def value(row):
            if key.startswith('iris_'):return (row['iris_metrics'] or {}).get({'iris_edge_px':'edge_error_px','iris_center_px':'center_error_px','iris_diameter_px':'diameter_error_px'}[key])
            return row['errors'].get(key)
        pairs=[(value(before[i]),value(after[i])) for i in before if value(before[i]) is not None and value(after[i]) is not None]
        output[key]={'initial':summarize([p[0] for p in pairs]),'final':summarize([p[1] for p in pairs]),'delta':summarize([p[1]-p[0] for p in pairs])}
    return output


def train():
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    import torch
    assert not (OUT/'pupil_reflex_final.pt').exists() and not (OUT/'iris_final.pt').exists()
    frozen=json.loads((OUT/'frozen_hashes.json').read_text());assert all(digest(OUT/n)==h for n,h in frozen.items())
    config=json.loads((OUT/'config.json').read_text());snap=json.loads((OUT/'snapshot.json').read_text(encoding='utf-8'))
    for n,h in config['initial_checkpoints'].items():assert digest(OLD/n)==h
    torch.set_num_threads(4);torch.manual_seed(31415);torch.use_deterministic_algorithms(True)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    pr=network(torch,spatial_logits=True,targets=2).to(device)
    pr.load_state_dict(torch.load(OLD/'pupil_reflex_final.pt',map_location=device,weights_only=True)['state_dict'])
    iris=stable_model(torch,torch.load(INITIAL,map_location='cpu',weights_only=True)).to(device)
    iris.load_state_dict(torch.load(OLD/'iris_final.pt',map_location=device,weights_only=True)['state_dict'])
    initial={};initial_details={}
    for view in ('original','tight'):
        summary,details=prior.fit_metrics(pr,iris,snap[view+'_records'],torch,device)
        initial[view]=summary;initial_details[view]=details
        write_json(OUT/('initial_'+view+'_fit.json'),summary);write_json(OUT/('initial_'+view+'_details.json'),details)
    pr_tensors,iris_tensors=prior.build_tensors(snap['training_variants'],torch)
    logs={}
    for name,model,tensors in (('pupil_reflex',pr,pr_tensors),('iris',iris,iris_tensors)):
        batch=config['batch'][name];rng=random.Random(31415);plan=[]
        for _ in range(600):
            indices=[rng.randrange(len(tensors)) for _ in range(batch)]
            transforms=[]
            for _ in indices:
                if rng.random()<.75:transforms.append([rng.uniform(.85,1.15),rng.uniform(.9,1.1),rng.choice([0,.15])])
                else:transforms.append([1,1,0])
            plan.append({'indices':indices,'photometric':transforms})
        write_json(OUT/(name+'_plan.json'),plan)
        optimizer=torch.optim.Adam([p for p in model.parameters() if p.requires_grad],lr=.0001)
        start=time.monotonic();losses=[]
        for step,row in enumerate(plan,1):
            model.train();indices=row['indices'];parts=[torch.stack([tensors[i][j] for i in indices]).to(device) for j in range(len(tensors[0]))]
            x=torch.stack([photometric(parts[0][i:i+1],*params,torch)[0] for i,params in enumerate(row['photometric'])])
            if name=='pupil_reflex':
                heat,vis=model(x);loss=localization_loss(heat,parts[1],parts[2],torch)+.1*torch.nn.functional.cross_entropy(vis.reshape(-1,3),parts[3].reshape(-1))
            else:loss=torch.nn.functional.smooth_l1_loss(model(x),parts[1],beta=.05)
            assert torch.isfinite(loss);optimizer.zero_grad();loss.backward();optimizer.step();losses.append(loss.item())
            if step%100==0:print(json.dumps({'head':name,'step':step,'total':600,'loss':loss.item(),'seconds':time.monotonic()-start}),flush=True)
        torch.save({'architecture':'tiny_unet_eye_v3' if name=='pupil_reflex' else 'iris_center_width_tilt_groupnorm_v2',
                    'state_dict':model.state_dict(),'size':192,'steps':600,'proposal_only':True,'snapshot_sha256':frozen['snapshot.json']},OUT/(name+'_final.pt'))
        logs[name]={'losses':losses,'seconds':time.monotonic()-start,'training_views':len(tensors)}
    write_json(OUT/'training.json',{'logs':logs,'device':device,'torch':str(torch.__version__)})
    comparison={}
    for view in ('original','tight'):
        summary,details=prior.fit_metrics(pr,iris,snap[view+'_records'],torch,device)
        write_json(OUT/('final_'+view+'_fit.json'),summary);write_json(OUT/('final_'+view+'_details.json'),details)
        comparison[view]=paired(initial_details[view],details)
    write_json(OUT/'paired_train_comparison.json',comparison)
    protected_snapshot(OUT,after=True)
    report='# Mixed ROI + photometric fine-tune — TRAIN FIT ONLY\n\n'
    report+='Same163 labels; no new ground truth. Old architecture/loss/Hirschberg formula unchanged. '
    report+='Added frozen tight crops and mild RGB augmentation;600 fixed steps each,final checkpoints only.\n\n'
    for view,values in comparison.items():
        report+=f'## {view.upper()} view — paired TRAIN eyes\n\n| Metric | Eyes | Initial mean | Final mean |\n|---|---:|---:|---:|\n'
        for k,r in values.items():report+=f"| {k} | {r['initial']['count']} | {r['initial']['mean']} | {r['final']['mean']} |\n"
        report+='\n'
    report+='No independent validation; crop misses/hidden/unavailable eyes remain in diagnostics. '
    report+='Training fit cannot prove better performance on real images. New pair remains a proposal checkpoint; '
    report+='current page/classifier unchanged because it is tied to the previous pair. No disease/clinical conclusion.\n'
    (OUT/'REPORT.md').write_text(report,encoding='utf-8')
    write_json(OUT/'completion.json',{'training_images':163,'new_labels':0,'pupil_reflex_training_views':len(pr_tensors),
               'iris_training_views':len(iris_tensors),'checkpoints':{n:digest(OUT/n) for n in ('pupil_reflex_final.pt','iris_final.pt')},
               'protected_changes':[],'independent_evaluation':False,'runtime_promoted':False,'frozen_hashes':frozen,
               'script_sha256':digest(Path(__file__)),'report_sha256':digest(OUT/'REPORT.md')})
    print(json.dumps({'completed':str(OUT),'paired':comparison}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('mode',choices=('freeze','train'))
    freeze() if parser.parse_args().mode=='freeze' else train()
