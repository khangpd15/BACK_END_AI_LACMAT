"""Paired TRAIN94/VAL31 comparison of joint landmarks versus the shipped pupil ellipse."""
import json
import math
import shutil
import statistics
import sys
from pathlib import Path
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))

from research.hirschberg_training.resnet18_experiment import load_inputs
from research.hirschberg_training.resnet50_ablation import run_trial,study_plan
from research.hirschberg_training.resnet50_finetune_search import WEIGHTS_SHA256
from research.hirschberg_training.resnet50_reporting import aggregate
from research.hirschberg_training.runner import write
from scripts.prepare_hirschberg_602020 import sha


def conditional_metrics(details,eligible):
    chosen=[r for r in details if r['relative_path'] in eligible]
    return {'images':len(chosen),'correct':sum(r['truth']==r['prediction'] for r in chosen),
            'accuracy':sum(r['truth']==r['prediction'] for r in chosen)/len(chosen) if chosen else None,
            'nll':statistics.mean(-math.log(max(r['scores'][r['truth']],1e-12)) for r in chosen) if chosen else None}


def main():
    import torch
    out=ROOT/'research/hirschberg_training/runs/runtime_upgrade_20261122_v1'
    if (out/'experiment_plan.json').exists():raise ValueError('Do not overwrite comparison')
    torch.set_num_threads(4);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    records=json.loads((out/'runtime_records.json').read_text(encoding='utf-8'))
    rows=[json.loads(l) for l in (ROOT/'data/splits/hirschberg_602020_v1/all.jsonl').read_text(encoding='utf-8').splitlines()]
    trainrows=[r for r in rows if r['split']=='train'];valrows=[r for r in rows if r['split']=='val']
    assert len(records)==125 and {r['split'] for r in records}=={'train','val'}
    lookup={r['relative_path']:r for r in records}
    eligible={r['relative_path'] for r in records if r['split']=='val' and r['record']['screening'].get('classifier_called')}
    legacy=[r for r in records if r['relative_path'] in eligible]
    baseline={'eligible':len(legacy),'total':31,'coverage':len(legacy)/31,
              'correct':sum(r['record']['screening']['class_proposal']==r['reference_label'] for r in legacy),
              'nll':statistics.mean(-math.log(max(r['record']['screening']['uncalibrated_model_scores'][r['reference_label']],1e-12)) for r in legacy)}
    backend=ROOT/'integrations/backend_resnet50_20261122'
    bundle=json.loads((backend/'app/hirschberg_runtime/model_bundle.json').read_text())
    localizer=ROOT/'research/hirschberg_training/runs/shared_602020_20261122_v1/localizer_best.pt'
    previous=ROOT/'research/hirschberg_training/runs/resnet50_regularization_20261122_v1'
    previous_plan=json.loads((previous/'experiment_plan.json').read_text())
    weights=Path(previous_plan['weights_path']);assert sha(weights)==WEIGHTS_SHA256
    pretrained=torch.load(weights,map_location='cpu',weights_only=True)
    hashes={str(localizer):sha(localizer),str(weights):sha(weights),str(out/'runtime_records.json'):sha(out/'runtime_records.json')}
    for row in rows:hashes[str(ROOT/row['relative_path'])]=row['image_sha256']
    for artifact in bundle['artifacts'].values():hashes[str(backend/'app/hirschberg_runtime'/artifact['path'])]=artifact['sha256']
    write(out/'integrity_before.json',hashes)
    plan={'families':['joint48_v1','joint48_circle_pupil_v1'],'seeds':[42,123,2026],'fits':6,
          'train_images':94,'val_images':31,'test_inference':False,'legacy':baseline,
          'selection':'Best checkpoint on all31 VAL NLL; family mean NLL, seed SD. Check same8 eligible cases before proposing deployment.',
          'circle_features':'Replace pupil normalized xy, entropy confidence and validity with matched boundary center xy, visible-head probability and valid flag. Other10 landmarks unchanged.',
          'gate_policy':'No change to ROI, visibility, reflex QC, fixation, orientation or abstention gates.',
          'limitations':'Development-exposed data; only8 eligible VAL cases; legacy classifier historically trained on some overlapping images. No independent clinical superiority claim.',
          'localizer_sha256':sha(localizer),'pupil_sha256':bundle['artifacts']['pupil']['sha256'],
          'eye_roi_sha256':bundle['artifacts']['eye_roi']['sha256']}
    write(out/'experiment_plan.json',plan)
    for rel in ('scripts/train_runtime_geometry_comparison.py','research/hirschberg_training/resnet50_ablation.py',
                'research/hirschberg_training/resnet50_finetune_search.py','research/hirschberg_training/data.py',
                'research/hirschberg_training/models.py','research/hirschberg_training/resnet18_experiment.py'):
        dest=out/'source_snapshot'/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/rel,dest)
    for rel in ('scripts/compare_resnet50_geometry.py','research/resnet50_geometry_adapter.py'):
        dest=out/'source_snapshot/backend'/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(backend/rel,dest)
    context={'localizer_sha256':sha(localizer),'split_sha256':previous_plan['split_sha256'],
             'selection_subjects':sorted(r['subject_id'] for r in trainrows+valrows),
             'selection_hashes':sorted(r['image_sha256'] for r in trainrows+valrows)}
    results=[]
    for ident,method,column in [('joint','joint48_v1','geometry_joint48'),('circle','joint48_circle_pupil_v1','geometry_circle48')]:
        for split,subset in [('train',trainrows),('val',valrows)]:
            write(out/f'{ident}_{split}_features.json',[{'relative_path':r['relative_path'],'subject_id':r['subject_id'],
                  'geometry':lookup[r['relative_path']][column]} for r in subset])
        train=load_inputs(trainrows,out/f'{ident}_train_features.json',192,torch)
        val=load_inputs(valrows,out/f'{ident}_val_features.json',192,torch)
        values=torch.stack([e['geometry'] for e in train]);mean=values.mean(0);std=values.std(0).clamp_min(.05)
        config={**study_plan()[0],'id':ident,'feature_method':method,
                'circle_pupil_sha256':plan['pupil_sha256'] if ident=='circle' else None,
                'eye_roi_sha256':plan['eye_roi_sha256'] if ident=='circle' else None}
        for seed in plan['seeds']:
            result=run_trial(torch,config,seed,train,val,mean,std,pretrained,context,
                             SimpleNamespace(output=out,device='cuda'))
            result['feature_method']=method
            details=json.loads((out/result['checkpoint']).parent.joinpath('val_predictions.json').read_text())
            result['same_runtime_eligible']=conditional_metrics(details,eligible)
            results.append(result);write(out/'comparison_results.json',results)
    ranking=[]
    for family in plan['families']:
        group=[r for r in results if r['feature_method']==family]
        ranking.append({'feature_method':family,'aggregate':aggregate(group),'runs':group,
                        'conditional_nll_mean':statistics.mean(r['same_runtime_eligible']['nll'] for r in group),
                        'conditional_accuracy_mean':statistics.mean(r['same_runtime_eligible']['accuracy'] for r in group)})
    ranking.sort(key=lambda r:(r['aggregate']['val']['nll']['mean'],r['aggregate']['val']['nll']['std']))
    write(out/'selection.json',{'ranking':ranking,'legacy':baseline,'representative_seed':42,'test_inference':False})
    for p,h in hashes.items():assert sha(Path(p))==h,p
    write(out/'integrity_after.json',{p:sha(Path(p)) for p in hashes})
    write(out/'completion.json',{'complete':True,'fits':6,'test_inference':False,'protected_hashes_verified':len(hashes),
          'production_changed':False,'legacy_gates_unchanged':True})
    print(json.dumps({'legacy':baseline,'families':[{'method':r['feature_method'],'all_val':r['aggregate']['val'],
          'conditional_nll_mean':r['conditional_nll_mean'],'conditional_accuracy_mean':r['conditional_accuracy_mean']} for r in ranking]},indent=2),flush=True)


if __name__=='__main__':main()
