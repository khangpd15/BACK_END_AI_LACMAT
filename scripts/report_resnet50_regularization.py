"""Verify and summarize the regularization study without any TEST inference."""
import argparse,csv,json,os,statistics,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.prepare_hirschberg_602020 import sha,CLASSES

def report(out):
    import torch
    from research.hirschberg_training.resnet50_finetune_search import build_model
    read=lambda p:json.loads(p.read_text(encoding='utf-8'))
    done=read(out/'completion.json');assert done['complete'] and done['trials']==31 and not done['current_test_evaluated']
    plan=read(out/'experiment_plan.json');configs={c['id']:c for c in plan['configs']}
    results=read(out/'search_results.json');screen=results['screening'];confirm=results['confirmation'];allrows=results['all']
    assert len(screen)==23 and len(confirm)==8 and len(allrows)==31
    selection=read(out/'selected_config.json');seeds=read(out/'seed_comparison.json')
    for split in ('train','val'):
        seeds['aggregate'][split]['per_class_recall']={c:{'mean':statistics.mean(r['metrics'][split]['per_class_recall'][c] for r in seeds['seeds']),'std':statistics.stdev(r['metrics'][split]['per_class_recall'][c] for r in seeds['seeds'])} for c in CLASSES}
    (out/'seed_comparison.json').write_text(json.dumps(seeds,indent=2))
    top=sorted([r for r in screen if r['id']!='control'],key=lambda r:(r['validation']['nll'],r['id']))[:3]
    assert {(r['id'],r['seed']) for r in confirm}=={(i,s) for i in ['control']+[r['id'] for r in top] for s in (123,2026)}
    ranking=[]
    for ident in ['control']+[r['id'] for r in top]:
        group=[r for r in allrows if r['id']==ident];values=[r['validation']['nll'] for r in group]
        ranking.append((statistics.mean(values),statistics.stdev(values),ident))
    assert min(ranking)[2]==selection['config']['id']
    assert read(out/'integrity_before.json')==read(out/'integrity_after.json')
    for rel,h in read(out/'integrity_before.json').items():assert sha(ROOT/rel)==h,rel
    pretrained=torch.load(Path(plan['weights_path']),map_location='cpu',weights_only=True)
    for r in seeds['seeds']:
        p=out/r['checkpoint'];assert sha(p)==r['sha256'];ck=torch.load(p,map_location='cpu',weights_only=True)
        model=build_model(torch,ck['config']);model.load_state_dict(ck['state_dict'],strict=True)
        for name,value in model.image.named_parameters():
            if not value.requires_grad:assert torch.equal(value.detach(),pretrained[name])
        for name,value in model.image.named_buffers():
            if name in pretrained and name.endswith(('running_mean','running_var')):assert torch.equal(value,pretrained[name])
        assert ck['epoch']==min(read(p.parent/'history.json'),key=lambda e:e['val_nll'])['epoch']
    assert sha(out/'classifier_best.pt')==read(out/'bundle.json')['classifier']['sha256']
    assert not list(out.glob('*test*predictions*'))
    with (out/'search_results.csv').open('w',newline='',encoding='utf-8-sig') as f:
        fields=list(configs['control'])+['seed','best_epoch','steps_per_epoch','best_checkpoint_updates','seconds','val_nll','val_accuracy','val_macro_f1','gpu_peak_allocated_bytes']
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for r in allrows:
            steps=(94+configs[r['id']]['batch_size']-1)//configs[r['id']]['batch_size']
            w.writerow({**configs[r['id']],**{k:r[k] for k in ('seed','best_epoch','seconds','gpu_peak_allocated_bytes')},'steps_per_epoch':steps,'best_checkpoint_updates':steps*r['best_epoch'],'val_nll':r['validation']['nll'],'val_accuracy':r['validation']['accuracy'],'val_macro_f1':r['validation']['macro_f1']})
    base=screen[0];ofat=[]
    for r in screen[1:11]:ofat.append({'config':configs[r['id']],'validation':r['validation'],'delta_nll_vs_control':r['validation']['nll']-base['validation']['nll']})
    (out/'one_factor_analysis.json').write_text(json.dumps(ofat,indent=2))
    control_runs=[r for r in allrows if r['id']=='control'];control_nll=statistics.mean(r['validation']['nll'] for r in control_runs)
    selected=seeds['aggregate']['val'];delta=control_nll-selected['nll']['mean']
    control_by_seed={r['seed']:r for r in control_runs}
    paired=[{'seed':r['seed'],'selected_val_nll':r['metrics']['val']['nll'],'control_val_nll':control_by_seed[r['seed']]['validation']['nll'],
             'delta_nll_selected_minus_control':r['metrics']['val']['nll']-control_by_seed[r['seed']]['validation']['nll']} for r in seeds['seeds']]
    (out/'paired_seed_comparison.json').write_text(json.dumps(paired,indent=2))
    os.environ['MPLCONFIGDIR']=str(out/'plot_cache')
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    hist=read(out/'training_history.json')
    for r in seeds['seeds']:
        h=hist[selection['config']['id']+'_seed'+str(r['seed'])]
        axes[0].plot([x['train_loss'] for x in h],label=str(r['seed']));axes[1].plot([x['val_nll'] for x in h],label=str(r['seed']))
    for ax,title in zip(axes,['TRAIN weighted/smoothed loss','Validation NLL']):ax.set(title=title,xlabel='Epoch');ax.legend()
    fig.tight_layout();fig.savefig(out/'learning_curves.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(12,4));ax.bar(range(23),[r['validation']['nll'] for r in screen]);ax.axhline(base['validation']['nll'],color='red',linestyle='--',label='rerun control');ax.set(xticks=range(23),xticklabels=[r['id'] for r in screen],ylabel='Validation NLL',title='Control, one-factor and combined screening');ax.tick_params(axis='x',rotation=70,labelsize=7);ax.legend();fig.tight_layout();fig.savefig(out/'hyperparameter_comparison.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4))
    for rank in selection['ranking']:ax.errorbar(rank['id'],rank['mean_nll'],yerr=rank['std_nll'],fmt='o',capsize=5)
    ax.set(ylabel='Mean validation NLL ± SD',title='Three-seed confirmation: control and candidates');fig.tight_layout();fig.savefig(out/'seed_comparison.png',dpi=150);plt.close(fig)
    m=read(out/'metrics.json')['val']['confusion_matrix'];fig,ax=plt.subplots(figsize=(5,4));ax.imshow(m,cmap='Blues');ax.set(xticks=range(3),yticks=range(3),xticklabels=CLASSES,yticklabels=CLASSES,title='VALIDATION, selected config, fixed seed42',xlabel='Predicted',ylabel='Reference')
    for i in range(3):
        for j in range(3):ax.text(j,i,str(m[i][j]),ha='center',va='center')
    fig.tight_layout();fig.savefig(out/'confusion_matrix.png',dpi=150);plt.close(fig)
    lines=['# ResNet-50: controlled regularization experiment','',
           '31 new fits: 23 screening (baseline +10 one-factor +12 combined), then baseline and top3 nonbaseline candidates confirmed with seeds123/2026. Same ImageNet initialization, fixed94/31/31, frozen localizer/geometry, normalization, BN frozen, head LR0.000316, smoothing0.1, AdamW/ReduceLROnPlateau, max60/early-stop12. No TEST inference and no production changes.',
           '', '## Selected by mean validation NLL, SD tie-break; seed42 fixed', '', '```json',json.dumps(selection['config'],indent=2),'```','',
           '| Configuration | Mean validation NLL | SD NLL |','|---|---:|---:|']
    for r in selection['ranking']:lines.append(f"| {r['id']} | {r['mean_nll']:.4f} | {r['std_nll']:.4f} |")
    lines+=['',f"NLL reduction versus concurrently rerun three-seed control: {delta:.4f}. Selected validation accuracy: {selected['accuracy']['mean']:.4f} ± {selected['accuracy']['std']:.4f}; macro-F1 {selected['macro_f1']['mean']:.4f} ± {selected['macro_f1']['std']:.4f}.",
            '', '| Seed | Epoch | TRAIN accuracy | Validation accuracy | TRAIN NLL | Validation NLL |','|---|---:|---:|---:|---:|---:|']
    for r in seeds['seeds']:
        a,b=r['metrics']['train'],r['metrics']['val'];lines.append(f"| {r['seed']} | {r['epoch']} | {a['accuracy']:.4f} | {b['accuracy']:.4f} | {a['nll']:.4f} | {b['nll']:.4f} |")
    lines+=['','## One-factor contrasts: screening seed42 only','', '| Factor | Trial value | Delta validation NLL (negative better) |','|---|---|---:|']
    for row in ofat:
        c=row['config'];k=c['changed_factor'];lines.append(f"| {k} | {c[k]} | {row['delta_nll_vs_control']:.4f} |")
    lines+=['','## Interpretation and limits','',
            'One-factor rows isolate each configuration change at seed42, but not its effect independently of random augmentation/dropout trajectories or number of optimizer steps (batch size changes this). Only the top3 candidates were confirmed across seeds; do not infer that every factor effect is stable.',
            'Combined configurations sample12 of72 possible combinations. Joint effects cannot be assigned to a single factor. More regularization can reduce memorization but can also impair optimization; compare TRAIN and validation NLL rather than equating lower TRAIN accuracy with better generalization. TRAIN weighted/smoothed loss has a positive floor under label smoothing0.1 and is not directly comparable to unweighted validation NLL.',
            'Epoch budget and scheduler patience are held fixed, not optimizer-step count. With94 TRAIN images, batch4/8/16 yield24/12/6 updates per epoch. Lower backbone LR plus larger batches therefore reduces effective adaptation within60 epochs; poorer scores can reflect optimization budget as well as regularization. search_results.csv records update counts at the selected checkpoint.',
            'Winner is chosen using validation mean NLL, not highest accuracy of a single seed. The concurrently rerun control also competes, so retaining the original configuration is a legitimate negative result. See control_reproduction.json for seed42 reproduction versus the previous experiment.',
            'Validation has only31 historically exposed images and is repeatedly used for model development. Standard deviation here measures seed variation, not a patient confidence interval. Failure to improve this validation does not rule out a benefit on genuinely new data. No independent generalization or clinical improvement is established. TEST remains locked; the independent cohort evaluator from the previous study remains applicable.',
            'Frozen localizer visibility/iris limitations and correlated predicted geometry remain unchanged. Hyperparameter tuning cannot repair missing reference labels or incorrect landmarks.',
            '',f"Elapsed {done['seconds']/60:.2f} min; peak GPU allocation {done['gpu_peak_allocated_bytes']/1024**3:.3f} GiB. Histories, validation predictions, checkpoint hashes and source snapshot retained; nonselected generated checkpoints pruned. No source data, labels, manifests or past runs were modified."]
    (out/'experiment_report.md').write_text('\n'.join(lines),encoding='utf-8')
    required=['experiment_plan.json','search_results.csv','search_results.json','selected_config.json','seed_comparison.json','metrics.json','training_history.json','classifier_best.pt','bundle.json','completion.json','source_snapshot','learning_curves.png','confusion_matrix.png','hyperparameter_comparison.png','seed_comparison.png','experiment_report.md']
    assert all((out/f).exists() for f in required)
    (out/'verification.json').write_text(json.dumps({'trials':31,'strict_reloads':3,'selection_verified':True,'hashes_unchanged':True,'bn_frozen_verified':True,'test_inference':False,'required_artifacts':required,'errors':[]},indent=2))
    print(json.dumps({'selected':selection['config'],'nll_reduction_vs_control':delta,'validation':selected},indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);report(p.parse_args().run.resolve())
