"""Reviewed iris enrichment, balanced visibility and resolution study; TEST stays locked."""
import copy
import json
import math
import random
import shutil
import statistics
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from app.workspace_paths import WORKSPACE
from research.hirschberg_training.data import TARGETS, canonical_key, decode, load_examples, validate_split
from research.hirschberg_training.localizer_labels import prepare_labels, review_pack, SCALE_LOGS
from research.hirschberg_training.models import make_localizer
from research.hirschberg_training.resnet18_experiment import load_inputs
from research.hirschberg_training.resnet50_ablation import run_trial as classifier_trial, study_plan as classifier_plan
from research.hirschberg_training.resnet50_finetune_search import SEEDS, WEIGHTS_SHA256
from research.hirschberg_training.runner import batches, coordinate_loss, write
from scripts.prepare_hirschberg_602020 import sha

VISIBILITY=('visible','occluded','not_visible')


def study_plan():
    return [{'id':'L1','name':'reviewed_endpoints_192','size':192,'balanced_visibility':False},
            {'id':'L2','name':'reviewed_balanced_visibility_192','size':192,'balanced_visibility':True},
            {'id':'L3','name':'reviewed_balanced_visibility_256','size':256,'balanced_visibility':True}]


def load_local_examples(rows,size,torch):
    examples=load_examples(rows,size,torch,require_class_label=False)
    if size!=192:
        # Keep Gaussian width constant in source-space units while changing resolution.
        yy,xx=torch.meshgrid(torch.arange(size),torch.arange(size),indexing='ij')
        for example in examples:
            row=example['row'];sx,sy,left,top=example['transform']
            for index,key in enumerate(TARGETS):
                target=row['targets'][canonical_key(key,row['orientation']=='mirrored')]
                if target['coordinate_valid']:
                    x,y=target['xy']
                    if row['orientation']=='mirrored':x=row['width']-1-x
                    x,y=x*sx+left,y*sy+top
                    example['heat'][index]=torch.exp(-((xx-x)**2+(yy-y)**2)/(2*(2*size/192)**2))
    return examples


def visibility_class_weights(examples,torch):
    counts=torch.zeros(3,dtype=torch.long)
    for example in examples:
        flags=example['visibility'][example['visibility_mask'].bool()]
        counts+=torch.bincount(flags,minlength=3)
    weights=torch.zeros(3)
    present=counts>0
    weights[present]=counts.sum()/(int(present.sum())*counts[present].float())
    return counts,weights


def masked_visibility_loss(logits,flags,mask,torch,weights=None):
    losses=torch.nn.functional.cross_entropy(logits.flatten(0,1),flags.flatten(),
                                             weight=weights,reduction='none').reshape_as(flags)
    # Denominator is number of supervised targets, not the sum of class weights.
    return (losses*mask).sum()/mask.sum().clamp_min(1)


def visibility_metrics(truth,probabilities):
    matrix=[[0]*3 for _ in range(3)];binary=[[0,0],[0,0]]
    for t,p in zip(truth,probabilities):
        matrix[t][max(range(3),key=lambda i:p[i])]+=1
        binary[int(t!=0)][int(p[0]<.5)]+=1
    visible=sum(binary[0]);hidden=sum(binary[1])
    visible_recall=binary[0][0]/visible if visible else None
    hidden_recall=binary[1][1]/hidden if hidden else None
    recalls=[x for x in (visible_recall,hidden_recall) if x is not None]
    return {'supervised_targets':len(truth),'class_order':list(VISIBILITY),'confusion_matrix':matrix,
            'binary_order':['visible','hidden'],'binary_confusion_matrix':binary,'threshold_visible':.5,
            'visible_reference_targets':visible,'hidden_reference_targets':hidden,
            'false_visible_on_hidden':binary[1][0],
            'false_visible_rate':binary[1][0]/hidden if hidden else None,
            'visible_recall':visible_recall,'hidden_recall':hidden_recall,
            'binary_balanced_accuracy':statistics.mean(recalls) if recalls else None,
            'binary_brier':statistics.mean((p[0]-float(t==0))**2 for t,p in zip(truth,probabilities)) if truth else None}


def gate_geometry(geometry,visible_probabilities,supervised_indices,torch):
    """Mask only supervised target types; never gate unsupervised legacy iris visibility."""
    result=geometry.clone()
    for index in supervised_indices:
        if float(visible_probabilities[index][0])<.5:
            result[index*4:index*4+4]=0
    return result


def assessment(model,examples,torch,device,supervised_indices):
    model.eval();errors={k:[] for k in TARGETS};normalized={k:[] for k in TARGETS}
    missing=Counter();truth=[];probabilities=[];records=[];gated_kept=0;annotated=0
    with torch.inference_mode():
        for batch in batches(examples,8):
            maps,visibility=model(torch.stack([e['image'] for e in batch]).to(device))
            maps=maps.cpu();visible=visibility.softmax(-1).cpu()
            for heat,probs,example in zip(maps,visible,batch):
                row=example['row'];points,geometry=decode(heat,example)
                gated=gate_geometry(geometry,probs,supervised_indices,torch)
                diagonal=math.hypot(row['width'],row['height'])
                for key,target in row['targets'].items():
                    if target['coordinate_valid']:
                        annotated+=1
                        canonical=canonical_key(key,row['orientation']=='mirrored')
                        if gated[TARGETS.index(canonical)*4+3]>0:gated_kept+=1
                        if points[key] is None:
                            normalized[key].append(1.);missing[key]+=1
                        else:
                            error=math.dist(points[key],target['xy'])
                            errors[key].append(error);normalized[key].append(error/diagonal)
                mask=example['visibility_mask'].bool()
                truth.extend(example['visibility'][mask].tolist());probabilities.extend(probs[mask].tolist())
                source_visibility={canonical_key(TARGETS[i],row['orientation']=='mirrored'):probs[i].tolist()
                                   for i in supervised_indices}
                records.append({'relative_path':row['relative_path'],'subject_id':row['subject_id'],
                                'predicted_source_points':points,'geometry':geometry.tolist(),
                                'visibility_gated_geometry':gated.tolist(),
                                'visibility_probabilities':source_visibility,
                                'iris_visibility_supervised_indices':[TARGETS[i] for i in supervised_indices if 'iris' in TARGETS[i]],
                                'clinical_diagnosis':None})
    def stats(values):
        import numpy as np
        return {'mean':float(np.mean(values)) if values else None,'median':float(np.median(values)) if values else None,
                'p95':float(np.percentile(values,95)) if values else None}
    per_target={key:{'annotated':len(normalized[key]),'measured':len(errors[key]),'missing_predictions':missing[key],
                     'pixel_error':stats(errors[key]),'normalized_error':stats(normalized[key])} for key in TARGETS}
    coordinate_score=statistics.mean(statistics.mean(v) for v in normalized.values() if v)
    vm=visibility_metrics(truth,probabilities)
    groups={kind:{'annotated':sum(len(normalized[k]) for k in TARGETS if kind in k),
                  'missing_predictions':sum(missing[k] for k in TARGETS if kind in k),
                  'pixel_error':stats([v for k in TARGETS if kind in k for v in errors[k]]),
                  'normalized_error':stats([v for k in TARGETS if kind in k for v in normalized[k]])}
            for kind in ('pupil','reflex','iris')}
    metric={'images':len(examples),'coordinate_score':coordinate_score,'per_target':per_target,'by_kind':groups,
            'visibility':vm,'gated_coordinate_reference_coverage':gated_kept/annotated,
            'composite_score':coordinate_score+.02*(1-vm['binary_balanced_accuracy'])}
    return metric,records


def local_trial(config,seed,train,val,initial,context,args,torch,supervised_indices):
    out=args.output/'localizer_trials'/f"{config['id']}_seed{seed}";out.mkdir(parents=True,exist_ok=False)
    random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();started=time.monotonic()
    model=make_localizer(torch).to(args.device);model.load_state_dict(initial['state_dict'],strict=True)
    counts,weights=visibility_class_weights(train,torch)
    selected_weights=weights.to(args.device) if config['balanced_visibility'] else None
    learning_rate=config.get('learning_rate',1e-4)
    maximum_epochs=config.get('maximum_epochs',60)
    minimum_epochs=config.get('minimum_epochs',15)
    patience=config.get('early_stopping_patience',12)
    selection_metric=config.get('selection_metric','composite_score')
    optimizer=torch.optim.AdamW(model.parameters(),lr=learning_rate,weight_decay=1e-4)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='min',factor=.5,patience=3,min_lr=1e-6)
    history=[];best=float('inf');best_epoch=None;best_state=None;stale=0
    write(out/'config.json',{**config,'seed':seed,'visibility_counts_train':counts.tolist(),
          'visibility_weights_train':weights.tolist() if config['balanced_visibility'] else [1,1,1],
          'initializer_sha256':context['initial_localizer_sha256'],'lr':learning_rate,'weight_decay':1e-4,
          'visibility_loss_multiplier':.1,'gaussian_sigma':2*config['size']/192,
          'total_parameters':sum(p.numel() for p in model.parameters()),'max_epochs':maximum_epochs,
          'early_stopping':patience,'minimum_epochs':minimum_epochs,'selection_metric':selection_metric})
    for epoch in range(1,maximum_epochs+1):
        model.train();losses=[];spatial_losses=[];vis_losses=[];rate=optimizer.param_groups[0]['lr']
        for batch in batches(train,8,shuffle=True):
            image,heat,mask,flags,vmask=[torch.stack([e[k] for e in batch]).to(args.device)
                                       for k in ('image','heat','mask','visibility','visibility_mask')]
            brightness=torch.empty(len(batch),1,1,1,device=args.device).uniform_(.85,1.15)
            maps,visibility=model((image*brightness).clamp(0,1))
            spatial=coordinate_loss(maps,heat,mask)
            vl=masked_visibility_loss(visibility,flags,vmask,torch,selected_weights)
            loss=spatial+.1*vl
            if not torch.isfinite(loss):raise ValueError('Nonfinite localizer loss')
            optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);optimizer.step()
            losses.append(float(loss.detach()));spatial_losses.append(float(spatial.detach()));vis_losses.append(float(vl.detach()))
        metric,_=assessment(model,val,torch,args.device,supervised_indices)
        score=metric[selection_metric]
        scheduler.step(score)
        history.append({'epoch':epoch,'train_loss':statistics.mean(losses),'spatial_loss':statistics.mean(spatial_losses),
                        'visibility_loss':statistics.mean(vis_losses),'lr_used':rate,'val':metric})
        if score<best:
            best=score;best_epoch=epoch;stale=0
            best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        else:stale+=1
        write(out/'history.json',history)
        if epoch%10==0:print(json.dumps({'localizer':config['id'],'seed':seed,'epoch':epoch,
            'best_score':best,'false_visible':metric['visibility']['false_visible_on_hidden']}),flush=True)
        if epoch>=minimum_epochs and stale>=patience:break
    checkpoint={'architecture':'tiny_unet_twelve_targets_v1','state_dict':best_state,'size':config['size'],
                'target_order':list(TARGETS),'seed':seed,'epoch':best_epoch,'config':config,
                'visibility_supervised_indices':supervised_indices,'iris_visibility_not_inferred':True,
                'label_snapshot_sha256':context['label_snapshot_sha256'],
                'initial_localizer_sha256':context['initial_localizer_sha256'],
                'split_sha256':context['split_sha256'],'selection_subjects':context['selection_subjects'],
                'selection_hashes':context['selection_hashes'],'class_order':list(VISIBILITY),'runtime_promoted':False}
    torch.save(checkpoint,out/'localizer_best.pt');del model,optimizer,scheduler,best_state,checkpoint;torch.cuda.empty_cache()
    saved=torch.load(out/'localizer_best.pt',map_location='cpu',weights_only=True)
    model=make_localizer(torch).to(args.device);model.load_state_dict(saved['state_dict'],strict=True)
    metrics={}
    for split,examples in (('train',train),('val',val)):
        metrics[split],records=assessment(model,examples,torch,args.device,supervised_indices)
        write(out/f'{split}_predictions.json',records)
    assert abs(metrics['val'][selection_metric]-best)<1e-7
    result={'id':config['id'],'seed':seed,'size':config['size'],'epoch':best_epoch,'epochs_completed':len(history),
            'metrics':metrics,'checkpoint':(out/'localizer_best.pt').relative_to(args.output).as_posix(),
            'sha256':sha(out/'localizer_best.pt'),'seconds':time.monotonic()-started,'strict_reload':True,
            'gpu_peak_allocated_bytes':torch.cuda.max_memory_allocated()}
    write(out/'result.json',result)
    print(json.dumps({'localizer_complete':config['id'],'seed':seed,'coordinate_score':metrics['val']['coordinate_score'],
                     'visibility':metrics['val']['visibility'],'seconds':result['seconds']}),flush=True)
    del model,saved;torch.cuda.empty_cache()
    return result


def run(args):
    import torch
    if args.device!='cuda' or not torch.cuda.is_available():raise ValueError('Controlled experiment requires CUDA')
    args.output=args.output.resolve()
    if args.output.exists():raise ValueError('Refusing to overwrite any experiment')
    torch.set_num_threads(4);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    started=time.monotonic()
    prior=WORKSPACE/'research/hirschberg_training/runs/resnet50_ablation_20261122_v2'
    baseline=WORKSPACE/'research/hirschberg_training/runs/shared_602020_20261122_v1'
    guards=json.loads((prior/'integrity_after.json').read_text())
    for path in prior.rglob('*'):
        if path.is_file() and 'source_snapshot' not in path.parts and 'plot_cache' not in path.parts:
            guards[path.relative_to(WORKSPACE).as_posix()]=sha(path)
    for rel in SCALE_LOGS:guards[rel]=sha(WORKSPACE/rel)
    if args.human_reviews:
        if not args.human_reviews.resolve().is_relative_to(WORKSPACE):raise ValueError('Keep reviewed annotation inputs in workspace for provenance')
        guards[args.human_reviews.resolve().relative_to(WORKSPACE).as_posix()]=sha(args.human_reviews)
    for rel,digest in guards.items():
        if sha(WORKSPACE/rel)!=digest:raise ValueError('Protected file changed: '+rel)
    args.output.mkdir(parents=True)
    rows,enriched,audit=prepare_labels(args.output/'labels',args.human_reviews)
    validate_split(rows);assert Counter(r['split'] for r in rows)=={'train':94,'val':31,'test':31}
    assert [r for r in rows if r['split']!='train']==[r for r in enriched if r['split']!='train']
    trainrows=[r for r in enriched if r['split']=='train'];valrows=[r for r in rows if r['split']=='val']
    split_summary=json.loads((WORKSPACE/'data/splits/hirschberg_602020_v1/summary.json').read_text())
    bundle=json.loads((baseline/'bundle.json').read_text())
    initial_path=baseline/bundle['localizer']['path'];assert sha(initial_path)==bundle['localizer']['sha256']
    initial=torch.load(initial_path,map_location='cpu',weights_only=True)
    context={'initial_localizer_sha256':sha(initial_path),'split_sha256':split_summary['split_sha256'],
             'label_snapshot_sha256':sha(args.output/'labels/train_enriched.jsonl'),
             'selection_subjects':sorted(r['subject_id'] for r in trainrows+valrows),
             'selection_hashes':sorted(r['image_sha256'] for r in trainrows+valrows)}
    supervised_indices=[i for i,key in enumerate(TARGETS)
                        if any(r['targets'][canonical_key(key,r['orientation']=='mirrored')]['visibility_supervised'] for r in trainrows)]
    configs=study_plan()
    plan={**context,'configs':configs,'seeds':list(SEEDS),'localizer_fits':9,'classifier_fits':9,
          'train_images':94,'val_images':31,'test_images':31,'test_inference':False,
          'localizer_selection':'mean VAL [equal-target normalized coordinate error + .02 * binary visibility balanced error]; candidate coordinate mean must be <=1.05 * old baseline; baseline competes',
          'candidate_research_policy':'If baseline wins, still evaluate the best new candidate as an unpromoted research comparison, clearly marked.',
          'downstream_arms':['current_localizer_raw48','new_localizer_raw48','new_localizer_visibility_gated48'],
          'downstream_selection':'mean VAL NLL across3 paired classifier seeds; no old classifier weights loaded',
          'visibility_supervised_targets':[TARGETS[i] for i in supervised_indices],
          'gating':'Fixed p_visible>=0.5 for TRAIN-supervised target types only; otherwise zero all4 features; legacy iris is never gated without supervision.',
          'normalization':'Refit TRAIN mean/std, std floor .05 separately for each seed/pipeline; image192 ImageNet normalization unchanged',
          'labels':{'added_human_coordinates':audit['added_coordinates'],'new_visibility_labels':len(audit.get('explicit_human_patch',{}).get('changes',[])),
                    'no_visibility_inferred_from_coordinates':True,'no_pseudo_labels':True},
          'gpu':torch.cuda.get_device_name(),'torch':str(torch.__version__),'runtime_promoted':False}
    write(args.output/'experiment_plan.json',plan);write(args.output/'integrity_before.json',guards)
    for folder in ('research/hirschberg_training','scripts','tests'):
        for path in (WORKSPACE/folder).glob('*'):
            if not path.is_file():continue
            if folder=='scripts' and path.name not in ('improve_hirschberg_localizer.py','report_localizer_improvement.py','hirschberg_localizer.py','prepare_hirschberg_602020.py'):continue
            if folder=='tests' and path.name!='test_localizer_improvement.py':continue
            if path.suffix not in ('.py','.html'):continue
            dest=args.output/'source_snapshot'/path.relative_to(WORKSPACE);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,dest)
    for rel in ('app/workspace_paths.py','research/hirschberg_localization/resnet_reference.py'):
        dest=args.output/'source_snapshot'/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(WORKSPACE/rel,dest)
    datasets={size:(load_local_examples(trainrows,size,torch),load_local_examples(valrows,size,torch)) for size in (192,256)}
    model=make_localizer(torch).to(args.device);model.load_state_dict(initial['state_dict'],strict=True)
    baseline_metrics={}
    for split,examples in zip(('train','val'),datasets[192]):
        baseline_metrics[split],predictions=assessment(model,examples,torch,args.device,supervised_indices)
        write(args.output/f'baseline_{split}_predictions.json',predictions)
    write(args.output/'baseline_metrics.json',baseline_metrics);del model;torch.cuda.empty_cache()
    print(json.dumps({'baseline_validation':baseline_metrics['val'],'added_human_labels':audit['added_coordinates']}),flush=True)
    results=[]
    for config in configs:
        for seed in SEEDS:
            result=local_trial(config,seed,*datasets[config['size']],initial,context,args,torch,supervised_indices)
            results.append(result);write(args.output/'localizer_results.json',results)
    ranking=[]
    for config in configs:
        group=[r for r in results if r['id']==config['id']]
        ranking.append({'id':config['id'],'mean_composite':statistics.mean(r['metrics']['val']['composite_score'] for r in group),
                        'std_composite':statistics.stdev(r['metrics']['val']['composite_score'] for r in group),
                        'mean_coordinate':statistics.mean(r['metrics']['val']['coordinate_score'] for r in group),'runs':group})
    coordinate_limit=baseline_metrics['val']['coordinate_score']*1.05
    eligible=[r for r in ranking if r['mean_coordinate']<=coordinate_limit]
    candidate=min(eligible or ranking,key=lambda r:(r['mean_composite'],r['std_composite'],r['id']))
    beats_baseline=bool(eligible) and candidate['mean_composite']<baseline_metrics['val']['composite_score']
    write(args.output/'selected_localizer.json',{'candidate_id':candidate['id'],'candidate_beats_baseline_rule':beats_baseline,
          'coordinate_limit':coordinate_limit,'ranking':ranking,'operational_promotion':False})
    candidate42=next(r for r in candidate['runs'] if r['seed']==42)
    candidates_dir=(args.output/candidate42['checkpoint']).parent
    queue=review_pack(args.output,trainrows,json.loads((candidates_dir/'train_predictions.json').read_text()))
    write(args.output/'human_review_status.json',queue)
    # Fit fresh classifiers to each changed geometry pipeline; never silently swap the localizer.
    weights_path=WORKSPACE/'research/hirschberg_localization/runs/resnet50_stylegan_strict33_20261010_v1/resnet50_imagenet_v1.pth'
    assert sha(weights_path)==WEIGHTS_SHA256
    pretrained=torch.load(weights_path,map_location='cpu',weights_only=True)
    downstream=[]
    for pipeline in plan['downstream_arms']:
        for seed in SEEDS:
            if pipeline=='current_localizer_raw48':
                train_path=baseline/'train_localizer_predictions.json';val_path=baseline/'val_localizer_predictions.json'
                localizer_hash=context['initial_localizer_sha256'];localizer_size=192
            else:
                local=next(r for r in candidate['runs'] if r['seed']==seed)
                trialdir=(args.output/local['checkpoint']).parent
                localizer_hash=local['sha256'];localizer_size=local['size']
                train_path=trialdir/'train_predictions.json';val_path=trialdir/'val_predictions.json'
                if pipeline.endswith('gated48'):
                    for split in ('train','val'):
                        records=json.loads((trialdir/f'{split}_predictions.json').read_text())
                        for r in records:r['geometry']=r['visibility_gated_geometry']
                        path=args.output/'gated_geometry'/f'seed{seed}_{split}.json';path.parent.mkdir(parents=True,exist_ok=True);write(path,records)
                    train_path=args.output/'gated_geometry'/f'seed{seed}_train.json';val_path=args.output/'gated_geometry'/f'seed{seed}_val.json'
            train=load_inputs(trainrows,train_path,192,torch);val=load_inputs(valrows,val_path,192,torch)
            feature=torch.stack([e['geometry'] for e in train]);mean=feature.mean(0);std=feature.std(0).clamp_min(.05)
            classifier_context={**context,'localizer_sha256':localizer_hash}
            config={**classifier_plan()[0],'pipeline':pipeline}
            trial_args=SimpleNamespace(output=args.output/'downstream'/pipeline,device=args.device)
            r=classifier_trial(torch,config,seed,train,val,mean,std,pretrained,classifier_context,trial_args)
            r.update(pipeline=pipeline,checkpoint=(Path('downstream')/pipeline/r['checkpoint']).as_posix(),
                     localizer_sha256=localizer_hash,localizer_size=localizer_size,
                     geometry_mean=mean.tolist(),geometry_std=std.tolist())
            if pipeline=='current_localizer_raw48':
                old=next(x for x in json.loads((prior/'ablation_results.json').read_text()) if x['id']=='A0' and x['seed']==seed)
                r['control_delta_nll']=r['metrics']['val']['nll']-old['metrics']['val']['nll']
                if abs(r['control_delta_nll'])>1e-6:raise ValueError('Classifier control does not reproduce previous ablation')
            downstream.append(r);write(args.output/'downstream_results.json',downstream)
    for rel,digest in guards.items():
        if sha(WORKSPACE/rel)!=digest:raise ValueError('Protected file changed after study: '+rel)
    write(args.output/'integrity_after.json',{rel:sha(WORKSPACE/rel) for rel in guards})
    write(args.output/'completion.json',{'complete':False,'training_complete':True,'localizer_fits':9,'classifier_fits':9,
          'test_inference':False,'runtime_promoted':False,'old_classifier_weights_loaded':False,
          'source_hashes_verified':len(guards),'seconds':time.monotonic()-started,
          'peak_gpu_allocated_bytes':max([r['gpu_peak_allocated_bytes'] for r in results+downstream]),
          'human_review_pending':True,'added_human_coordinates':audit['added_coordinates']})
    from research.hirschberg_training.localizer_improvement_reporting import report
    report(args.output)
