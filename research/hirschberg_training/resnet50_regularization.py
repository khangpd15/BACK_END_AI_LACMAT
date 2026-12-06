"""Controlled regularization study; current TEST stays locked."""
import itertools,json,random,shutil,statistics,time
from pathlib import Path
from app.workspace_paths import WORKSPACE
from scripts.prepare_hirschberg_602020 import sha
from research.hirschberg_training.resnet18_experiment import load_inputs
from research.hirschberg_training.resnet50_finetune_search import run_trial,build_model,WEIGHTS_SHA256,remove_generated_checkpoint
from research.hirschberg_training.resnet50_reporting import assessment,aggregate
from research.hirschberg_training.runner import write


def study_plan():
    base={'id':'control','fine_tuning':'layer3_4','batchnorm':'frozen','backbone_lr':1e-4,
          'head_lr':.000316,'weight_decay':.01,'batch_size':4,'dropout':0.,'label_smoothing':.1,
          'study_kind':'control','changed_factor':'none'}
    configs=[base]
    for key,values in [('dropout',(.2,.3,.5)),('weight_decay',(.03,.05)),('backbone_lr',(3e-5,5e-5)),
                       ('batch_size',(8,16)),('fine_tuning',('layer4',))]:
        for value in values:
            configs.append({**base,'id':f'ofat_{len(configs):02d}',key:value,'study_kind':'one_factor','changed_factor':key})
    rng=random.Random(20261123)
    for mode,lr in itertools.product(('layer4','layer3_4'),(3e-5,5e-5)):
        decay=[.01,.03,.05];rng.shuffle(decay)
        for index,dropout in enumerate((.2,.3,.5)):
            configs.append({**base,'id':f'joint_{len(configs)-10:02d}','fine_tuning':mode,'backbone_lr':lr,
                            'weight_decay':decay[index],'dropout':dropout,'batch_size':(8,16)[len(configs)%2],
                            'study_kind':'combined','changed_factor':'multiple'})
    assert len(configs)==23
    return configs


def run(args):
    import torch
    torch.set_num_threads(4);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    args.output=args.output.resolve()
    if args.output.exists():raise ValueError('Refusing to overwrite experiment')
    start=time.monotonic()
    baseline=WORKSPACE/'research/hirschberg_training/runs/shared_602020_20261122_v1'
    prior=WORKSPACE/'research/hirschberg_training/runs/resnet50_hpo_validation_20261122_v1'
    previous=json.loads((prior/'experiment_plan.json').read_text())
    before=json.loads((prior/'integrity_after.json').read_text())
    for p in prior.rglob('*.json'):
        if 'source_snapshot' not in p.parts:before[str(p.relative_to(WORKSPACE))]=sha(p)
    for p in prior.rglob('*.pt'):before[str(p.relative_to(WORKSPACE))]=sha(p)
    for rel,h in before.items():
        if sha(WORKSPACE/rel)!=h:raise ValueError('Protected input changed: '+rel)
    splitdir=WORKSPACE/'data/splits/hirschberg_602020_v1'
    rows=[json.loads(l) for l in (splitdir/'all.jsonl').read_text(encoding='utf-8').splitlines()]
    trainrows=[r for r in rows if r['split']=='train'];valrows=[r for r in rows if r['split']=='val']
    train=load_inputs(trainrows,baseline/'train_localizer_predictions.json',192,torch)
    val=load_inputs(valrows,baseline/'val_localizer_predictions.json',192,torch)
    features=torch.stack([r['geometry'] for r in train]);mean=features.mean(0);std=features.std(0).clamp_min(.05)
    assert torch.equal(mean,torch.tensor(previous['geometry_mean'])) and torch.equal(std,torch.tensor(previous['geometry_std']))
    weights=Path(previous['weights_path']);assert sha(weights)==WEIGHTS_SHA256
    pretrained=torch.load(weights,map_location='cpu',weights_only=True)
    bundle=json.loads((baseline/'bundle.json').read_text())
    context={'size':192,'localizer_sha256':bundle['localizer']['sha256'],'split_sha256':previous['split_sha256'],
             'selection_subjects':sorted(r['subject_id'] for r in trainrows+valrows),
             'selection_hashes':sorted(r['image_sha256'] for r in trainrows+valrows),'stage':'screening'}
    configs=study_plan();lookup={c['id']:c for c in configs}
    args.output.mkdir(parents=True)
    plan={**previous,'configs':configs,'design':'11 control/one-factor configs + 12 combined; 23 screening + 2 baseline seed repeats + 6 candidate confirmation =31 new fits',
          'selection':'mean validation NLL, SD tie-break, ID; control competes with top3 candidates; final seed42 fixed',
          'stage_seeds':[42,123,2026],'test_policy':'NO new current TEST evaluation','screening_trials':23,'confirmation_trials':8,
          'bn_design':'all frozen statistics; unchanged in every trial',
          'gpu':torch.cuda.get_device_name(),'note':'Combined subset covers proposed levels, not all72 combinations; OFAT screening uses single seed only.'}
    write(args.output/'experiment_plan.json',plan);write(args.output/'integrity_before.json',before)
    for directory in ('research/hirschberg_training','scripts'):
        paths=(WORKSPACE/directory).glob('*.py')
        for p in paths:
            if directory=='scripts' and p.name not in ('tune_resnet50_regularization.py','report_resnet50_regularization.py','evaluate_resnet50_independent.py'):continue
            dest=args.output/'source_snapshot'/p.relative_to(WORKSPACE);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dest)
    results=[]
    for config in configs:
        r=run_trial(config,42,train,val,mean,std,pretrained,context,args,torch);results.append(r)
        if config['id']=='control':
            old=json.loads((prior/'seed_comparison.json').read_text())['seeds'];old42=next(x for x in old if x['seed']==42)
            write(args.output/'control_reproduction.json',{'previous_val_nll':old42['metrics']['val']['nll'],'current_val_nll':r['validation']['nll'],'absolute_difference':abs(old42['metrics']['val']['nll']-r['validation']['nll'])})
        top=sorted([x for x in results if x['id']!='control'],key=lambda x:(x['validation']['nll'],x['id']))[:3]
        for old in results:
            if old['id']!='control' and old['id'] not in {x['id'] for x in top}:remove_generated_checkpoint(args.output/old['checkpoint'],args.output)
        write(args.output/'screening_results.json',results)
    chosen_screen=[results[0]]+top
    confirm=[];context['stage']='confirmation'
    for candidate in chosen_screen:
        for seed in (123,2026):
            confirm.append(run_trial(lookup[candidate['id']],seed,train,val,mean,std,pretrained,context,args,torch))
            write(args.output/'confirmation_results.json',confirm)
    ranking=[]
    for r in chosen_screen:
        group=[r]+[x for x in confirm if x['id']==r['id']]
        ranking.append({'id':r['id'],'mean_nll':statistics.mean(x['validation']['nll'] for x in group),'std_nll':statistics.stdev(x['validation']['nll'] for x in group),'runs':group})
    ranking.sort(key=lambda r:(r['mean_nll'],r['std_nll'],r['id']));winner=ranking[0]
    write(args.output/'selected_config.json',{'config':lookup[winner['id']],'ranking':ranking,'representative_seed':42,'current_test_evaluated':False})
    for r in chosen_screen+confirm:
        if r['id']!=winner['id']:remove_generated_checkpoint(args.output/r['checkpoint'],args.output)
    evaluated=[]
    for r in winner['runs']:
        ck=torch.load(args.output/r['checkpoint'],map_location='cpu',weights_only=True)
        model=build_model(torch,ck['config']).to(args.device);model.load_state_dict(ck['state_dict'],strict=True)
        metrics={}
        for split,data in (('train',train),('val',val)):
            metrics[split],details=assessment(model,data,mean,std,torch,args.device,ck['config']['batch_size'])
            write(args.output/f'seed{r["seed"]}_{split}_predictions.json',details)
        evaluated.append({'seed':r['seed'],'checkpoint':r['checkpoint'],'sha256':r['checkpoint_sha256'],'epoch':r['best_epoch'],'metrics':metrics})
        del model;torch.cuda.empty_cache()
    chosen=next(e for e in evaluated if e['seed']==42)
    # Copy rather than link: works inside the sandbox without a system permission prompt.
    shutil.copyfile(args.output/chosen['checkpoint'],args.output/'classifier_best.pt')
    write(args.output/'bundle.json',{'classifier':{'path':'classifier_best.pt','sha256':chosen['sha256'],'config':lookup[winner['id']],'seed':42},'localizer':{'path':str((baseline/bundle['localizer']['path']).relative_to(WORKSPACE)),'sha256':bundle['localizer']['sha256']},'runtime_promoted':False,'calibrated':False})
    write(args.output/'seed_comparison.json',{'seeds':evaluated,'aggregate':aggregate(evaluated)})
    write(args.output/'metrics.json',chosen['metrics'])
    write(args.output/'search_results.json',{'screening':results,'confirmation':confirm,'all':results+confirm})
    write(args.output/'training_history.json',{r['id']+'_seed'+str(r['seed']):json.loads((args.output/r['checkpoint']).parent.joinpath('history.json').read_text()) for r in results+confirm})
    for rel,h in before.items():
        if sha(WORKSPACE/rel)!=h:raise ValueError('Protected input changed after experiment: '+rel)
    write(args.output/'integrity_after.json',{rel:sha(WORKSPACE/rel) for rel in before})
    write(args.output/'completion.json',{'complete':True,'trials':31,'seconds':time.monotonic()-start,'selected':lookup[winner['id']],'current_test_evaluated':False,'runtime_promoted':False,'protected_hashes_verified':len(before),'gpu_peak_allocated_bytes':max(r['gpu_peak_allocated_bytes'] for r in results+confirm),'gpu_peak_reserved_bytes':max(r['gpu_peak_reserved_bytes'] for r in results+confirm)})
    print(json.dumps({'complete':True,'selected':lookup[winner['id']],'validation':aggregate(evaluated)['val']}),flush=True)
