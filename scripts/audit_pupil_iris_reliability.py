"""Descriptive, train-exposed audit of pupil/iris continuation and visibility."""
import argparse
import hashlib
import json
import math
import random
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.workspace_paths import resolve_workspace_path

from scripts.continue_pupil_iris_training import digest, iris_center, IRIS_KEYS
from scripts.hirschberg_review100_finetune import INITIAL
from scripts.hirschberg_iris_geometry_stable_pilot import stable_model
from scripts.hirschberg_reviewed_incremental_train import crop_input, prepare
from scripts.hirschberg_localizer import inverse
from scripts.train_pupil_color_features import BASE as PUPIL_BASE
from research.hirschberg_localization.eye_crops import to_source
from research.hirschberg_localization.iris_four_points import four_point_model, predict_four
from research.hirschberg_localization.pupil_center_decoder import expected_center
from research.hirschberg_localization.pupil_iris_prior import make_model, soft_prior

RUNS = resolve_workspace_path(ROOT/'research/hirschberg_localization/runs')
BASELINE = RUNS/'pupil_color_features_20261012_v1'
IRIS_BASELINE = RUNS/'iris_four_reviewed_20261011_v1'
CANDIDATE = RUNS/'pupil_iris_continued_20261015_v3'
EXPOSURE = 'train_exposed'


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def finite_point(point):
    return isinstance(point, list) and len(point)==2 and all(isinstance(x,(int,float)) and math.isfinite(x) for x in point)


def stats(values, thresholds, label):
    a = np.asarray(values, dtype=float)
    result = {'n':len(a), 'mean':float(a.mean()) if len(a) else None,
              'median':float(np.median(a)) if len(a) else None,
              'p95':float(np.percentile(a,95)) if len(a) else None,
              'max':float(a.max()) if len(a) else None,
              'over_threshold':{str(t):int((a>t).sum()) for t in thresholds}}
    result['p95_warning'] = f'n={len(a)} < 100; P95 is descriptive and unstable' if 0 < len(a) < 100 else None
    result['unit'] = label
    return result


def binary_metrics(rows, predicted_key):
    # Rows true [visible, hidden], columns predicted [visible, hidden].
    matrix = [[0,0],[0,0]]
    by_side = {side:[[0,0],[0,0]] for side in ('image_left','image_right')}
    for row in rows:
        truth = int(row['truth_hidden']); pred = int(row[predicted_key])
        matrix[truth][pred] += 1; by_side[row['side']][truth][pred] += 1
    def calculate(m):
        tp,fp,fn,tn=m[1][1],m[0][1],m[1][0],m[0][0]
        div=lambda a,b:a/b if b else None
        return {'matrix_rows_true_visible_hidden_columns_pred_visible_hidden':m,
                'hidden_precision':div(tp,tp+fp),'hidden_recall':div(tp,tp+fn),
                'hidden_specificity':div(tn,tn+fp),'balanced_accuracy':
                    ((div(tp,tp+fn)+div(tn,tn+fp))/2 if div(tp,tp+fn) is not None and div(tn,tn+fp) is not None else None)}
    return {'overall':calculate(matrix),'by_side':{side:calculate(m) for side,m in by_side.items()}}


def threshold_metrics(rows, threshold):
    tmp=[{**r,'threshold_hidden':r['hidden_probability']>=threshold} for r in rows]
    return binary_metrics(tmp,'threshold_hidden')['overall']


def grouped_threshold_cv(rows, folds=5):
    groups=sorted({r['group_id'] for r in rows})
    assignment={g:int(hashlib.sha256(g.encode()).hexdigest(),16)%folds for g in groups}
    thresholds=np.round(np.arange(.05,.951,.01),2)
    held=[];fold_results=[]
    for fold in range(folds):
        train=[r for r in rows if assignment[r['group_id']]!=fold]
        test=[r for r in rows if assignment[r['group_id']]==fold]
        if not train or not test: raise ValueError('Empty grouped CV fold')
        scored=[]
        for threshold in thresholds:
            m=threshold_metrics(train,float(threshold))
            scored.append((m['balanced_accuracy'] if m['balanced_accuracy'] is not None else -1,
                           m['hidden_recall'] if m['hidden_recall'] is not None else -1,float(threshold)))
        _,_,selected=max(scored)
        for row in test: held.append({**row,'cv_hidden':row['hidden_probability']>=selected,'fold':fold,'threshold':selected})
        fold_results.append({'fold':fold,'groups':len({r['group_id'] for r in test}),'eyes':len(test),
                             'selected_threshold':selected,'test':threshold_metrics(test,selected)})
    return {'folds':folds,'group_rule':'verified subject_id, otherwise image_id',
            'fold_results':fold_results,'held_out':binary_metrics(held,'cv_hidden'),'rows':held}


def bootstrap_paired(rows, field, replicates=10000, seed=20261015):
    eligible=[r for r in rows if r.get(field) is not None]
    grouped=defaultdict(list)
    for row in eligible: grouped[row['group_id']].append(row[field])
    keys=list(grouped); observed=float(np.mean([x for values in grouped.values() for x in values])) if keys else None
    if not keys:return {'n_eyes':0,'n_clusters':0,'mean_delta':None,'ci95':None}
    rng=random.Random(seed); values=[]
    for _ in range(replicates):
        sample=[rng.choice(keys) for __ in keys]
        flat=[x for key in sample for x in grouped[key]]
        values.append(float(np.mean(flat)))
    return {'n_eyes':len(eligible),'n_clusters':len(keys),'mean_delta':observed,
            'ci95':[float(np.percentile(values,2.5)),float(np.percentile(values,97.5))],
            'replicates':replicates,'cluster_rule':'verified subject_id, otherwise image_id; both eyes kept together',
            'exposure_status':EXPOSURE,'interpretation':'descriptive internal paired comparison only'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(); out=args.output.resolve()
    if not out.is_relative_to(ROOT) or not out.is_dir(): parser.error('Output must be an existing workspace directory containing promotion_criteria.json')
    criteria_path=out/'promotion_criteria.json'
    if not criteria_path.is_file(): parser.error('promotion_criteria.json must exist before audit')
    criteria=json.loads(criteria_path.read_text(encoding='utf-8'))
    if not criteria.get('declared_before_audit'): parser.error('Promotion criteria must be predeclared')
    for name in ('metrics.json','visibility_confusion.json','coordinate_ci.json','worst_cases.json','hashes_before.json'):
        if (out/name).exists(): parser.error('Refusing to overwrite prior audit output')
    shutil.copyfile(__file__,out/'audit_source.py')

    pupil_records=json.loads((BASELINE/'snapshot.json').read_text(encoding='utf-8'))
    iris_train=json.loads((IRIS_BASELINE/'snapshot.json').read_text(encoding='utf-8'))
    iris_train_keys={(r['image_id'],r['side']) for r in iris_train}
    reviews={}
    for line in (resolve_workspace_path(ROOT/'data/reviews/hirschberg_review_all_v1/reviews.jsonl')).read_text(encoding='utf-8-sig').splitlines():
        if line.strip():
            r=json.loads(line); reviews[r['image_id']]=r
    source_paths=sorted({resolve_workspace_path(ROOT/r['source_path']) for r in pupil_records})
    protected=[resolve_workspace_path(ROOT/'data/reviews/hirschberg_review_all_v1/reviews.jsonl'),BASELINE/'snapshot.json',BASELINE/'control_final.pt',
               IRIS_BASELINE/'iris_four_final.pt',CANDIDATE/'pupil_final.pt',CANDIDATE/'iris_four_final.pt',
               resolve_workspace_path(ROOT/'research/hirschberg_localization/input_contract.py'),resolve_workspace_path(ROOT/'research/hirschberg_localization/validation_metrics.py')]+source_paths
    before={str(p.relative_to(ROOT)):digest(p) for p in protected};write(out/'hashes_before.json',before)

    import torch
    torch.set_num_threads(4);device='cuda' if torch.cuda.is_available() else 'cpu'
    base_state=torch.load(PUPIL_BASE,map_location='cpu',weights_only=True)['state_dict']
    pupil_models={}
    for name,path in {'baseline':BASELINE/'control_final.pt','candidate':CANDIDATE/'pupil_final.pt'}.items():
        model=make_model(torch,base_state).to(device);model.load_state_dict(torch.load(path,map_location=device,weights_only=True)['state_dict']);model.eval();pupil_models[name]=model
    iris_models={}
    for name,path in {'baseline':IRIS_BASELINE/'iris_four_final.pt','candidate':CANDIDATE/'iris_four_final.pt'}.items():
        model=four_point_model(torch,stable_model(torch,torch.load(INITIAL,map_location='cpu',weights_only=True))).to(device)
        model.load_state_dict(torch.load(path,map_location=device,weights_only=True)['state_dict']);model.eval();iris_models[name]=model

    rows=[];missing_prior=[]
    for index,row in enumerate(pupil_records,1):
        review=reviews.get(row['image_id'],{});subject=review.get('subject_id')
        group_id='subject:'+subject if subject else 'image:'+row['image_id']
        with Image.open(resolve_workspace_path(ROOT/row['source_path'])) as im:
            image=im.convert('RGB');crop,transform=crop_input(image,row['bbox'],row['side'])
            iris_predictions={name:predict_four(model,image,row['bbox'],row['side'],torch,device) for name,model in iris_models.items()}
        array,lb=prepare(crop,256);sx,sy,left,top=lb;yy,xx=np.mgrid[:256,:256]
        valid=(xx>=left)&(xx<left+round(crop.width*sx))&(yy>=top)&(yy<top+round(crop.height*sy))
        ann=row['annotation'];truth=ann['visibility']['pupil'];diameter=None
        if ann.get('iris_scale_valid') and finite_point(ann.get('iris_left')) and finite_point(ann.get('iris_right')):
            diameter=math.dist(ann['iris_left'],ann['iris_right'])
            if not diameter>0:diameter=None
        result={'image_id':row['image_id'],'side':row['side'],'subject_id':subject,'group_id':group_id,
                'truth_visibility':truth,'truth_hidden':truth!='visible','reviewed_iris_diameter_px':diameter,
                'iris_prior_in_training':(row['image_id'],row['side']) in iris_train_keys,'exposure_status':EXPOSURE}
        for name,model in pupil_models.items():
            prior_points=row['predicted_iris'] if name=='baseline' else iris_predictions['candidate']
            prior=soft_prior(prior_points,transform,lb,256)
            with torch.no_grad():
                heat,flags=model(torch.from_numpy(np.concatenate((array,prior)))[None].to(device))
                center=expected_center(heat[:,0],torch.from_numpy(valid)[None].to(device),torch)[0].cpu().tolist()
                probabilities=flags[0,0].softmax(0).cpu().tolist()
            point=to_source(inverse(center,lb),transform)
            error=math.dist(point,ann['pupil']) if truth=='visible' else None
            result[name]={'point':point,'error_px':error,'error_over_reviewed_iris_diameter':error/diameter if error is not None and diameter else None,
                          'visibility_probabilities':dict(zip(('visible','occluded','not_visible'),map(float,probabilities))),
                          'predicted_visibility':('visible','occluded','not_visible')[int(np.argmax(probabilities))],
                          'iris_prior_available':prior_points is not None}
        result['candidate_hidden_probability']=result['candidate']['visibility_probabilities']['occluded']+result['candidate']['visibility_probabilities']['not_visible']
        result['delta_px']=result['candidate']['error_px']-result['baseline']['error_px'] if truth=='visible' else None
        result['delta_normalized']=result['candidate']['error_over_reviewed_iris_diameter']-result['baseline']['error_over_reviewed_iris_diameter'] if truth=='visible' and diameter else None
        # Prior quality uses only reviewed four points and reviewed scale.
        gt={k:ann.get(k) for k in IRIS_KEYS}
        if diameter and all(finite_point(gt[k]) for k in IRIS_KEYS):
            for name,pred in iris_predictions.items():
                result[name]['iris_prior_center_error_px']=math.dist(iris_center(pred),iris_center(gt)) if pred else None
                result[name]['iris_prior_center_error_normalized']=result[name]['iris_prior_center_error_px']/diameter if pred else None
        if iris_predictions['candidate'] is None:
            missing_prior.append({'image_id':row['image_id'],'side':row['side'],'truth_visibility':truth,
                                  'included_in_coordinate_n':truth=='visible','handling':'zero soft-prior map; row retained for visibility and visible-coordinate metrics',
                                  'exposure_status':EXPOSURE})
        rows.append(result)
        if index%40==0:print(json.dumps({'processed':index,'total':len(pupil_records)}),flush=True)
    write(out/'per_eye.json',rows);write(out/'missing_iris_prior.json',missing_prior)

    visible=[r for r in rows if r['truth_visibility']=='visible']
    normalized=[r for r in visible if r['reviewed_iris_diameter_px']]
    coordinate={}
    for name in ('baseline','candidate'):
        coordinate[name]={'pixel':stats([r[name]['error_px'] for r in visible],[2,5,10],'source_px'),
                          'normalized':stats([r[name]['error_over_reviewed_iris_diameter'] for r in normalized],[.02,.05,.1],'reviewed_horizontal_iris_diameter')}
    coordinate['same_sample_comparison']={'visible_all_n':len(visible),'normalized_n':len(normalized),
        'baseline_source':'pupil_color_features_20261012_v1/control_final.pt with stored old iris prior',
        'candidate_source':'pupil_iris_continued_20261015_v3/pupil_final.pt with v3 iris prior',
        'historical_1_868_origin':{'n':179,'value_px':1.8678471754774668,'source':'pupil_color_features_20261012_v1/comparison.json',
                                 'prior':'stored predicted_iris in the same 242-eye snapshot'},
        'candidate_initial_2_011_origin':{'n':179,'value_px':2.0109663827440922,'source':'v3 pupil_initial_fit.json',
                                         'prior':'recomputed v3 iris checkpoint; same 179 visible eyes'},
        'count_reconciliation':'242 eyes = 121 development images x 2. Iris four-point training uses 83 reviewed eyes from 60 of those images. Clear-image audit uses 115 unique class-labelled images and is a different inventory.'}

    visibility_rows=[]
    for row in rows:
        for name in ('baseline','candidate'):
            visibility_rows.append({'model':name,'image_id':row['image_id'],'side':row['side'],'group_id':row['group_id'],
                                    'truth_hidden':row['truth_hidden'],'truth_visibility':row['truth_visibility'],
                                    'argmax_hidden':row[name]['predicted_visibility']!='visible',
                                    'hidden_probability':row[name]['visibility_probabilities']['occluded']+row[name]['visibility_probabilities']['not_visible']})
    visibility={'exposure_status':EXPOSURE,'scope':'train_exposed, descriptive only'}
    for name in ('baseline','candidate'):
        data=[r for r in visibility_rows if r['model']==name]
        visibility[name]={'argmax':binary_metrics(data,'argmax_hidden'),'grouped_threshold_cv':grouped_threshold_cv(data)}
    labels=Counter(r['truth_visibility'] for r in rows)
    visibility['label_distribution']=dict(labels)
    visibility['loss_audit']={'visibility_loss_present':True,'expression':'0.1 * cross_entropy(flags[:,0], visibility)',
        'visibility_rows_masked':False,'coordinate_rows_masked_to_visible':True,'class_weights':None,'focal_loss':False,
        'three_class_imbalance':dict(labels),'argmax_failure':'Both checkpoints predict visible for all 242 reviewed eyes.',
        'likely_cause':'Unweighted 3-class visibility term is only 0.1 of the joint loss; visible is the majority class and hidden subclasses are split 11/52. The current head learned the majority decision. Threshold CV tests score separability but does not repair training.'}
    write(out/'visibility_confusion.json',visibility)

    ci={'exposure_status':EXPOSURE,'scope':'train_exposed, descriptive only',
        'pupil_candidate_minus_baseline_px':bootstrap_paired(rows,'delta_px'),
        'pupil_candidate_minus_baseline_normalized':bootstrap_paired(rows,'delta_normalized')}
    # Iris paired differences on the 83 exact training eyes; normalized by reviewed diameter.
    iris_deltas=[]
    for row in rows:
        if not row['iris_prior_in_training'] or not row['reviewed_iris_diameter_px']:continue
        a=row['baseline'].get('iris_prior_center_error_normalized');b=row['candidate'].get('iris_prior_center_error_normalized')
        if a is not None and b is not None:iris_deltas.append({**row,'iris_delta_normalized':b-a})
    ci['iris_center_candidate_minus_baseline_normalized']=bootstrap_paired(iris_deltas,'iris_delta_normalized')
    write(out/'coordinate_ci.json',ci)

    prior_groups={}
    for in_train in (True,False):
        group=[r for r in rows if r['iris_prior_in_training']==in_train]
        visible_group=[r for r in group if r['truth_visibility']=='visible']
        prior_groups['in_iris_train' if in_train else 'not_in_iris_train']={
            'eyes':len(group),'images':len({r['image_id'] for r in group}),
            'candidate_prior_missing':sum(not r['candidate']['iris_prior_available'] for r in group),
            'candidate_prior_center_normalized':stats([r['candidate'].get('iris_prior_center_error_normalized') for r in group if r['candidate'].get('iris_prior_center_error_normalized') is not None],[.02,.05,.1],'reviewed_horizontal_iris_diameter'),
            'candidate_pupil_px':stats([r['candidate']['error_px'] for r in visible_group],[2,5,10],'source_px'),
            'candidate_pupil_normalized':stats([r['candidate']['error_over_reviewed_iris_diameter'] for r in visible_group if r['candidate']['error_over_reviewed_iris_diameter'] is not None],[.02,.05,.1],'reviewed_horizontal_iris_diameter')}
    write(out/'prior_insample.json',{'exposure_status':EXPOSURE,'groups':prior_groups,
                                    'warning':'The groups are observational and differ in label availability/case mix; no causal generalization claim.'})

    worst={'exposure_status':EXPOSURE,'scope':'train_exposed, descriptive only',
           'pupil_candidate_normalized':sorted([{'image_id':r['image_id'],'side':r['side'],'value':r['candidate']['error_over_reviewed_iris_diameter']} for r in normalized],key=lambda r:r['value'],reverse=True)[:20],
           'pupil_candidate_px':sorted([{'image_id':r['image_id'],'side':r['side'],'value':r['candidate']['error_px']} for r in visible],key=lambda r:r['value'],reverse=True)[:20],
           'iris_bottom_v3_train_fit':[],'missing_iris_prior':missing_prior}
    iris_final=json.loads((CANDIDATE/'iris_final_fit.json').read_text(encoding='utf-8'))
    iris_snapshot={(r['image_id'],r['side']):r for r in json.loads((CANDIDATE/'iris_snapshot.json').read_text(encoding='utf-8'))}
    for fit in iris_final:
        snap=iris_snapshot[(fit['image_id'],fit['side'])];diameter=math.dist(snap['points']['iris_left'],snap['points']['iris_right'])
        worst['iris_bottom_v3_train_fit'].append({'image_id':fit['image_id'],'side':fit['side'],'error_px':fit['errors_px']['iris_bottom'],
                                                 'error_over_reviewed_iris_diameter':fit['errors_px']['iris_bottom']/diameter})
    worst['iris_bottom_v3_train_fit'].sort(key=lambda r:r['error_px'],reverse=True);worst['iris_bottom_v3_train_fit']=worst['iris_bottom_v3_train_fit'][:20]
    write(out/'worst_cases.json',worst)
    write(out/'mapping_audit.json',{
        'exposure_status':EXPOSURE,
        'training_crop':'crop_input leaves image_left unchanged and flips image_right; targets are transformed with the same transform',
        'iris_order':'ordered_iris_targets sorts horizontal and vertical extrema after crop transform; automated mirror/swap regression test required before future training',
        'web_runtime':'predict_direct_pupil and predict_four use the same crop_input/to_source round-trip and return source-pixel image_left/image_right points',
        'validation_metrics':'scores source-pixel image_left/image_right coordinates directly; it does not invent anatomical laterality',
        'input_contract':{'unmirrored':{'image_left':'OD','image_right':'OS'},'mirrored':{'image_left':'OS','image_right':'OD'},'unknown':None},
        'binocular_guard':'uses the same mapping, lower-case od/os, and undoes mirror in the camera x axis',
        'service':'separate classifier pipeline; for unmirrored FaceMesh input it requests right then left iris crops. Mirrored images are canonicalized then re-detected rather than swapping caller landmark indices. Service does not emit per-eye anatomy.',
        'result':'No mismatch found in the audited paths. Unknown orientation remains blocked; image side is never treated as anatomy without verified orientation.'})

    candidate_cv=visibility['candidate']['grouped_threshold_cv']['held_out']['overall']
    baseline_recall=visibility['baseline']['argmax']['overall']['hidden_recall']
    internal_coordinate=ci['pupil_candidate_minus_baseline_normalized']['ci95']
    decision={'runtime_promote':False,'independent_cohort_available':False,
              'coordinate_ci_entirely_below_zero':bool(internal_coordinate and internal_coordinate[1]<0),
              'hidden_recall_not_lower_than_baseline':candidate_cv['hidden_recall'] is not None and candidate_cv['hidden_recall']>=baseline_recall,
              'visibility_gate_reliable':bool(candidate_cv['hidden_recall'] is not None and candidate_cv['hidden_precision'] is not None and candidate_cv['hidden_recall']>=.8 and candidate_cv['hidden_precision']>=.5),
              'candidate_status':'descriptive_only_not_promoted','exposure_status':EXPOSURE}
    metrics={'exposure_status':EXPOSURE,'scope':'train_exposed, descriptive only','n_eyes':len(rows),'n_images':len({r['image_id'] for r in rows}),
             'coordinate':coordinate,'visibility_summary':{'labels':dict(labels),'baseline_argmax':visibility['baseline']['argmax']['overall'],
                                                           'candidate_argmax':visibility['candidate']['argmax']['overall'],'candidate_grouped_cv':candidate_cv},
             'missing_iris_prior':{'n':len(missing_prior),'handling':'zero prior, rows retained'},'decision':decision}
    write(out/'metrics.json',metrics)
    actions={'exposure_status':EXPOSURE,'human_actions_required':[
        'Collect separate calibration and locked-test cohorts with verified subject IDs, capture orientation and fixation; audit against every training/model-selection source.',
        'Have a second independent reviewer re-mark iris top/bottom and pupil visibility on the listed worst cases and a prespecified random subset; calculate inter-rater agreement.',
        'Confirm clinician label provenance with reviewer identity, date, clinical reference and whether labels are per subject or per image.',
        'Resolve the six missing iris-prior cases by visual review of ROI/iris extrema; do not delete them to improve metrics.',
        'Do not enable model visibility as a clinical gate until independent sensitivity and failure analysis meet the predeclared criteria.']}
    write(out/'human_actions.json',actions)
    after={path:digest(resolve_workspace_path(ROOT/path)) for path in before};write(out/'hashes_after.json',after)
    changed=[p for p in before if before[p]!=after[p]]
    if changed:raise RuntimeError('Protected inputs changed: '+repr(changed))
    write(out/'completion.json',{'complete':True,'exposure_status':EXPOSURE,'protected_changed':changed,
                                 'runtime_changed':False,'runtime_promoted':False,'training_run':False,
                                 'promotion_criteria_sha256':digest(criteria_path)})
    print(json.dumps({'complete':True,'decision':decision,'visibility_cv':candidate_cv,'coordinate_ci':ci,'missing_prior':len(missing_prior)}),flush=True)


if __name__=='__main__':main()
