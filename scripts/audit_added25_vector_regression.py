"""Read-only model/data audit. Writes new diagnostics only; never trains or fixes labels."""
import argparse
import copy
import csv
import json
import math
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.workspace_paths import resolve_workspace_path
from research.hirschberg_localization.data import ROOT, latest, image_path, sha, POINTS, VISIBILITY
from research.hirschberg_localization.eye_crops import crop_eye, to_crop, to_source, crop_conflicts
from research.hirschberg_localization.geometry import vector, radius_from_endpoints, summarize
from scripts.hirschberg_localizer import network, prepare, inverse
from scripts.hirschberg_eye_localizer import predict_eyes


def delta(a, b):
    return [a[0]-b[0], a[1]-b[1]]


def norm(v):
    return math.hypot(*v)


def angular_error(a, b):
    if norm(a) < 1e-8 or norm(b) < 1e-8:
        return None
    difference = math.atan2(a[1], a[0])-math.atan2(b[1], b[0])
    return abs(math.degrees(math.atan2(math.sin(difference), math.cos(difference))))


def cancellation(rows, model):
    paired = [r for r in rows if r['paired']]
    ep = [r[model+'_pupil_error_xy'] for r in paired]
    er = [r[model+'_reflex_error_xy'] for r in paired]
    mean = lambda xs: statistics.mean(xs)
    p2 = mean([norm(e)**2 for e in ep]); r2 = mean([norm(e)**2 for e in er])
    dot = mean([a[0]*b[0]+a[1]*b[1] for a,b in zip(ep,er)])
    v2 = mean([r[model+'_vector_error']**2 for r in paired])
    assert abs(v2-(p2+r2-2*dot)) < 1e-8
    mp = [mean([e[j] for e in ep]) for j in range(2)]
    mr = [mean([e[j] for e in er]) for j in range(2)]
    covariance = mean([sum((a[j]-mp[j])*(b[j]-mr[j]) for j in range(2)) for a,b in zip(ep,er)])
    return {'eyes':len(paired), 'pupil_mse':p2, 'reflex_mse':r2, 'mean_error_dot_product':dot,
            'vector_mse':v2, 'identity_residual':v2-(p2+r2-2*dot),
            'centered_cross_covariance_trace':covariance,
            'common_mode_mse':mean([norm([(a[j]+b[j])/2 for j in range(2)])**2 for a,b in zip(ep,er)])}


def group_summary(rows):
    output = {'eyes':len(rows), 'paired':sum(r['paired'] for r in rows)}
    for model in ('old','new'):
        output[model] = {k:summarize([r[model+'_'+k] for r in rows if r.get(model+'_'+k) is not None])
                         for k in ('pupil_error','reflex_error','vector_error','magnitude_error',
                                   'angular_error_deg','normalized_vector_error','vector_error_heat_px')}
        output[model]['center_error'] = summarize([r[model+'_'+kind+'_error'] for r in rows
                for kind in ('pupil','reflex') if r[model+'_'+kind+'_error'] is not None])
        output[model]['zero_predicted_vector_nonzero_gt'] = sum(r['paired'] and norm(r[model+'_vector'])<1e-8 and norm(r['gt_vector'])>=1e-8 for r in rows)
    return output


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    out=args.output.resolve()
    if not out.is_relative_to(ROOT) or out.exists():
        parser.error('New output folder inside workspace required')
    base=resolve_workspace_path(ROOT/'research/hirschberg_localization/runs')
    oldrun=base/'eye_crop_192_v1';newrun=base/'eye_crop_192_added25_v1'
    source_files=[resolve_workspace_path(ROOT/p) for p in ('scripts/hirschberg_eye_localizer.py','scripts/hirschberg_localizer.py',
        'scripts/benchmark_hirschberg_geometry.py','scripts/prepare_hirschberg_additional_training.py',
        'research/hirschberg_localization/geometry.py','research/hirschberg_localization/eye_crops.py',
        'processed/hirschberg_localization_split_verified_v1.jsonl','processed/cropped_img_localization_reviews_v1.jsonl',
        'processed/cropped_img_localization_train_v1/reviews.jsonl','processed/hirschberg_iris_scale_reviews.jsonl')]
    protected=set(source_files)
    for folder in (oldrun,newrun,base/'geometry_classifier_pilot_v1',resolve_workspace_path(ROOT/'cropped_img'),resolve_workspace_path(ROOT/'data/processed/cropped_img_localization_train_v1')):
        protected.update(p for p in folder.rglob('*') if p.is_file())
    with (resolve_workspace_path(ROOT/'audits/cnn_geometry_phase1_20261005/image_inventory.csv')).open(encoding='utf-8-sig',newline='') as f:
        original_images=list(csv.DictReader(f))
    protected.update(resolve_workspace_path(ROOT/r['path']) for r in original_images)
    prior_protected=json.loads((resolve_workspace_path(ROOT/'reports/hirschberg_localizer_pretrain_20261005.json')).read_text(encoding='utf-8'))['protected_before_training']
    protected.update(resolve_workspace_path(ROOT/p) for p in prior_protected)
    before={p.relative_to(ROOT).as_posix():sha(p) for p in protected}
    out.mkdir(parents=True)
    (out/'protected_before.json').write_text(json.dumps(before,indent=2),encoding='utf-8')
    import numpy as np
    import torch
    from PIL import Image, ImageDraw
    torch.set_num_threads(2)
    models={}; checkpoints={}
    for name,run in (('old',oldrun),('new',newrun)):
        c=torch.load(run/'best.pt',map_location='cpu',weights_only=True)
        assert c['architecture']=='tiny_unet_eye_v3' and c['size']==192
        m=network(torch,spatial_logits=True,targets=2);m.load_state_dict(c['state_dict']);m.eval()
        models[name]=m;checkpoints[name]=c
    oldsnapshot=json.loads((oldrun/'development_snapshot.json').read_text(encoding='utf-8'))
    newsnapshot=json.loads((newrun/'development_snapshot.json').read_text(encoding='utf-8'))
    oldval=[r for r in oldsnapshot if r['split']=='val'];newval=[r for r in newsnapshot if r['split']=='val']
    assert oldval==newval and len(oldval)==23
    oldtrain=[r for r in oldsnapshot if r['split']=='train']
    added=[r for r in newsnapshot if r.get('source_relative_path')]
    assert len(oldtrain)==109 and len(added)==25
    assert [r for r in newsnapshot if r['split']=='train' and not r.get('source_relative_path')]==oldtrain
    scales=latest(resolve_workspace_path(ROOT/'data/processed/hirschberg_iris_scale_reviews.jsonl'))
    allrows=[];pointrows=[];prediction_cache={};roundtrip_residuals=[];heatrows=[]
    for group,rows in (('validation',oldval),('old_train',oldtrain),('added_train',added)):
        for row in rows:
            with Image.open(image_path(row['relative_path'])) as source:im=source.convert('RGB')
            pred={name:predict_eyes(m,im,row['orientation'],192,torch,'cpu') for name,m in models.items()}
            if group=='validation':prediction_cache[row['relative_path']]=pred
            radius={eye:None for eye in ('od','os')}
            scale=scales.get(row['relative_path'])
            if scale and scale.get('decision')=='accepted' and scale.get('image_sha256')==row['image_sha256']:
                for eye in radius:
                    if scale['scale_valid'].get(eye):radius[eye]=radius_from_endpoints(scale['iris_endpoints'].get(eye+'_iris_left'),scale['iris_endpoints'].get(eye+'_iris_right'),im.width,im.height)
            for eye in ('od','os'):
                crop,t=crop_eye(im,eye,row['orientation']);array,lb=prepare(crop,192)
                sx,sy,left,top=lb
                entry={'group':group,'image':row['relative_path'],'subject_id':row['subject_id'],'eye':eye,
                       'class_label':row['class_label'],'orientation':row['orientation'],'source_size':[im.width,im.height],
                       'eye_crop':t,'letterbox':lb,'iris_radius':radius[eye],
                       'gt_pupil':row['points'][eye+'_pupil']['xy'],'gt_reflex':row['points'][eye+'_reflex']['xy'],
                       'gt_pupil_visibility':row['points'][eye+'_pupil']['visibility'],
                       'gt_reflex_visibility':row['points'][eye+'_reflex']['visibility']}
                entry['paired']=entry['gt_pupil_visibility']=='visible' and entry['gt_reflex_visibility']=='visible'
                if entry['paired']:
                    entry['gt_vector']=delta(entry['gt_reflex'],entry['gt_pupil'])
                    p=to_crop(entry['gt_pupil'],t);r=to_crop(entry['gt_reflex'],t)
                    entry['gt_separation_heat_px']=math.hypot((r[0]-p[0])*sx,(r[1]-p[1])*sy)
                else:entry.update(gt_vector=None,gt_separation_heat_px=None)
                for kind in ('pupil','reflex'):
                    truth=row['points'][eye+'_'+kind]
                    if truth['visibility']=='visible':
                        cp=to_crop(truth['xy'],t)
                        recovered=to_source(inverse([cp[0]*sx+left,cp[1]*sy+top],lb),t)
                        roundtrip_residuals.append(math.dist(truth['xy'],recovered))
                    for name in models:
                        p=pred[name][eye+'_'+kind]
                        entry[name+'_'+kind]=p['peak_xy'];entry[name+'_'+kind+'_visibility']=p['visibility']
                        entry[name+'_'+kind+'_in_image']=p['in_image']
                        error=delta(p['peak_xy'],truth['xy']) if truth['visibility']=='visible' else None
                        entry[name+'_'+kind+'_error_xy']=error
                        entry[name+'_'+kind+'_error']=norm(error) if error is not None else None
                        if group=='validation':pointrows.append({'image':row['relative_path'],'eye':eye,'kind':kind,'model':name,
                            'truth_visibility':truth['visibility'],'prediction_visibility':p['visibility'],'in_image':p['in_image'],
                            'error_px':norm(error) if error is not None else None,'probabilities':p['visibility_probabilities']})
                for name in models:
                    pv=delta(entry[name+'_reflex'],entry[name+'_pupil'])
                    entry[name+'_vector']=pv
                    if entry['paired']:
                        dv=delta(pv,entry['gt_vector'])
                        entry[name+'_vector_error']=norm(dv)
                        entry[name+'_vector_error_heat_px']=math.hypot(dv[0]*sx,dv[1]*sy)
                        entry[name+'_magnitude_error']=abs(norm(pv)-norm(entry['gt_vector']))
                        entry[name+'_angular_error_deg']=angular_error(pv,entry['gt_vector'])
                        entry[name+'_normalized_vector_error']=norm(dv)/radius[eye] if radius[eye] else None
                        entry[name+'_sum_localization_error']=entry[name+'_pupil_error']+entry[name+'_reflex_error']
                        swapped=math.dist(entry[name+'_pupil'],entry['gt_reflex'])+math.dist(entry[name+'_reflex'],entry['gt_pupil'])
                        entry[name+'_swapped_assignment_gain_px']=entry[name+'_sum_localization_error']-swapped
                    else:
                        for k in ('vector_error','magnitude_error','angular_error_deg','normalized_vector_error','vector_error_heat_px','swapped_assignment_gain_px'):entry[name+'_'+k]=None
                entry['vector_regression']=entry['new_vector_error']-entry['old_vector_error'] if entry['paired'] else None
                entry['normalized_regression']=entry['new_normalized_vector_error']-entry['old_normalized_vector_error'] if radius[eye] and entry['paired'] else None
                allrows.append(entry)
                if group=='validation':
                    for name,m in models.items():
                        with torch.no_grad():logits,_=m(torch.tensor(array[None]));probs=logits.flatten(2).softmax(-1).reshape(1,2,192,192)
                        for i,kind in enumerate(('pupil','reflex')):
                            q=probs[0,i];yy,xx=torch.meshgrid(torch.arange(192),torch.arange(192),indexing='ij')
                            xy=[float((q*xx).sum()),float((q*yy).sum())]
                            entropy=float(-(q*q.clamp(min=1e-30).log()).sum())
                            expected=to_source(inverse(xy,lb),t)
                            peak=entry[name+'_'+kind]
                            assert math.dist(peak,to_source(inverse([int(q.argmax())%192,int(q.argmax())//192],lb),t))<1e-8
                            heatrows.append({'image':row['relative_path'],'eye':eye,'kind':kind,'model':name,'entropy_nats':entropy,
                                             'peak_probability':float(q.max()),'centroid_xy':expected,'peak_to_centroid_px':math.dist(expected,peak)})
        print(json.dumps({'group':group,'images':len(rows),'complete':True}),flush=True)
    val=[r for r in allrows if r['group']=='validation'];paired=[r for r in val if r['paired']]
    def write_csv(name,rows):
        with (out/name).open('x',encoding='utf-8-sig',newline='') as handle:
            writer=csv.DictWriter(handle,fieldnames=list(rows[0]));writer.writeheader()
            writer.writerows({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict,tuple)) else v for k,v in r.items()} for r in rows)
    write_csv('validation_per_eye.csv',val);write_csv('validation_per_point.csv',pointrows)
    write_csv('all_development_per_eye.csv',allrows);write_csv('heatmap_diagnostics.csv',heatrows)
    regressions=sorted(paired,key=lambda r:r['vector_regression'],reverse=True)[:10]
    improvements=sorted(paired,key=lambda r:r['vector_regression'])[:10]
    normalized=sorted([r for r in paired if r['iris_radius']],key=lambda r:r['normalized_regression'],reverse=True)
    write_csv('top10_regression.csv',regressions);write_csv('top10_improvement.csv',improvements)
    write_csv('normalized_regressions.csv',normalized)
    # Preserve native crop pixels and enlarge for inspection. Lines are diagnostic predictions only.
    overlay_rows=[]
    for label,items in (('regression',regressions),('improvement',improvements)):
        panels=[]
        for index,r in enumerate(items):
            source_row=next(x for x in oldval if x['relative_path']==r['image'])
            with Image.open(image_path(r['image'])) as image:crop,t=crop_eye(image.convert('RGB'),r['eye'],r['orientation'])
            # Return to anatomical source view; canonical flip remains documented in metadata.
            if t['horizontal_flip']:crop=crop.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            w,h=crop.size;factor=min(600/w,350/h);cw,ch=round(w*factor),round(h*factor)
            panel=Image.new('RGB',(620,430),'#181818');panel.paste(crop.resize((cw,ch)),(10,65));d=ImageDraw.Draw(panel)
            d.text((10,5),f"{index+1}. {r['subject_id']} {r['eye'].upper()} delta={r['vector_regression']:+.3f}px",fill='white')
            d.text((10,22),Path(r['image']).name,fill='white')
            d.text((10,40),'GT green | OLD cyan | NEW orange; P=circle R=cross',fill='white')
            for name,color in (('gt','#55ee77'),('old','#55ddff'),('new','#ff9955')):
                coords=[]
                for kind in ('pupil','reflex'):
                    p=r[name+'_'+kind];x=10+(p[0]-t['bbox'][0])*cw/w;y=65+(p[1]-t['bbox'][1])*ch/h;coords.append((x,y))
                    if kind=='pupil':d.ellipse((x-5,y-5,x+5,y+5),outline=color,width=2)
                    else:d.line((x-5,y,x+5,y),fill=color,width=2);d.line((x,y-5,x,y+5),fill=color,width=2)
                d.line(coords,fill=color,width=1)
            d.text((10,410),f"vector: {r['old_vector_error']:.3f} -> {r['new_vector_error']:.3f}; radius={r['iris_radius']}",fill='white')
            name=f'{label}_{index+1:02}_{r["eye"]}.png';panel.save(out/name);panels.append(panel)
            overlay_rows.append({'category':label,'rank':index+1,'image':r['image'],'eye':r['eye'],'overlay':name})
        sheet=Image.new('RGB',(1240,430*5),'#181818')
        for i,panel in enumerate(panels):sheet.paste(panel,((i%2)*620,(i//2)*430))
        sheet.save(out/f'top10_{label}_sheet.png')
    # Full coordinate and pixel audit for all 25 ROI copies; no target-derived recropping.
    dq=[];raw=latest(resolve_workspace_path(ROOT/'data/processed/cropped_img_localization_reviews_v1.jsonl'))
    for row in added:
        original=raw[row['source_relative_path']];bbox=row['source_eye_roi_xyxy']
        with Image.open(image_path(row['source_relative_path'])) as im:
            expected=im.convert('RGB').crop(bbox);original_size=list(im.size)
        with Image.open(image_path(row['relative_path'])) as im:stored=im.convert('RGB')
        pixel_match=expected.size==stored.size and expected.tobytes()==stored.tobytes()
        offsets=[]
        for key in POINTS:
            if row['points'][key]['xy'] is not None:
                recovered=[row['points'][key]['xy'][j]+row['source_coordinate_offset_xy'][j] for j in range(2)]
                offsets.append(math.dist(recovered,original['points'][key]['xy']))
        eye_stats=[r for r in allrows if r['image']==row['relative_path']]
        dq.append({'source':row['source_relative_path'],'derived':row['relative_path'],'subject_id':row['subject_id'],
                   'original_size':original_size,'roi_xyxy':bbox,'roi_size':list(stored.size),'roi_aspect_ratio':stored.width/stored.height,
                   'pixel_exact':pixel_match,'max_offset_residual':max(offsets),'crop_conflicts':crop_conflicts(row,stored),
                   'frontal_label':original['capture_view'],'orientation_label':original['orientation'],
                   'coincident_eyes':[r['eye'] for r in eye_stats if norm(r['gt_vector'])<1e-8],
                   'separation_heat_px':{r['eye']:r['gt_separation_heat_px'] for r in eye_stats},
                   'notes':original['notes'],'iris_scale_available':any(v is not None for v in row['iris_radius_px'].values())})
        assert pixel_match and max(offsets)<1e-8
    write_csv('added25_data_quality.csv',dq)
    # Geometry code agrees with independent coordinate subtraction; reproduce all published means.
    published_old=json.loads((newrun/'baseline_geometry_scaled.json').read_text(encoding='utf-8'))
    published_new=json.loads((newrun/'validation_geometry_scaled.json').read_text(encoding='utf-8'))
    summaries={g:group_summary([r for r in allrows if r['group']==g]) for g in ('validation','old_train','added_train')}
    for name,published in (('old',published_old),('new',published_new)):
        s=summaries['validation'][name]
        for actual,expected in ((s['center_error']['mean'],published['center_error_px']['mean']),
                                (s['vector_error']['mean'],published['summary']['vector_error_px']['mean']),
                                (s['normalized_vector_error']['mean'],published['summary']['vector_error_over_iris_radius']['mean'])):
            assert abs(actual-expected)<1e-8
        published_details={(r['image'],r['eye']):r for r in published['details']}
        for r in paired:
            p=published_details[(r['image'],r['eye'])]
            assert abs(r[name+'_vector_error']-p['vector_error_px'])<1e-8
    allbase=list(latest(resolve_workspace_path(ROOT/'data/processed/hirschberg_localization_split_verified_v1.jsonl')).values())
    combined=list(latest(resolve_workspace_path(ROOT/'data/processed/cropped_img_localization_train_v1/reviews.jsonl')).values())
    fairness={'same_23_validation_records':oldval==newval,'same_109_original_train_records':True,
              'same_val_test_manifest_records':[r for r in allbase if r['split']!='train']==[r for r in combined if r['split']!='train'],
              'same_prediction_function':True,'same_cpu_audit_backend':True,'visibility_filter_for_geometry':'GT both visible; predicted visibility only reported, not filtered',
              'confidence_threshold':'none; visibility class argmax','same_29_scaled_eyes':len(normalized)==29,
              'sampled_identity_leakage':sorted({r['subject_id'] for r in combined if r['split']=='train'} & {r['subject_id'] for r in combined if r['split'] in ('val','test')}),
              'stored_image_hash_leakage':sorted({r['image_sha256'] for r in combined if r['split']=='train'} & {r['image_sha256'] for r in combined if r['split'] in ('val','test')}),
              'source_image_hash_leakage':sorted({r.get('source_image_sha256',r['image_sha256']) for r in combined if r['split']=='train'} & {r['image_sha256'] for r in combined if r['split'] in ('val','test')}),
              'identity_limit':'Owner-supplied identities; no independent cross-source person verification. No biometric identity inference from appearance.'}
    confusion={name:[[0]*3 for _ in range(3)] for name in models}
    for p in pointrows:confusion[p['model']][VISIBILITY.index(p['truth_visibility'])][VISIBILITY.index(p['prediction_visibility'])]+=1
    after={p:sha(resolve_workspace_path(ROOT/p)) for p in before};changed=[p for p in before if before[p]!=after[p]]
    assert not changed
    rawhashes=[r['source_image_sha256'] for r in added]
    duplicate_data={'duplicate_subject_ids_within_added':len(added)-len({r['subject_id'] for r in added}),
                    'duplicate_source_sha256':len(rawhashes)-len(set(rawhashes)),
                    'source_exact_matches_original_dataset':[r['source_relative_path'] for r in added if r['source_image_sha256'] in {i['sha256'] for i in original_images}],
                    'scope':'Exact bytes/declared identities only; no perceptual-duplicate or biological-identity proof.'}
    history={name:json.loads((run/'history.json').read_text(encoding='utf-8')) for name,run in (('old',oldrun),('new',newrun))}
    config={name:json.loads((run/'config.json').read_text(encoding='utf-8')) for name,run in (('old',oldrun),('new',newrun))}
    result={'groups':summaries,'cancellation':{name:cancellation(val,name) for name in models},
            'paired_center':{name:summarize([r[name+'_'+k+'_error'] for r in paired for k in ('pupil','reflex')]) for name in models},
            'unpaired_center':{name:summarize([r[name+'_'+k+'_error'] for r in val if not r['paired'] for k in ('pupil','reflex') if r[name+'_'+k+'_error'] is not None]) for name in models},
            'visibility_confusion':confusion,'visibility_label_changes':sum(p['old_'+k+'_visibility']!=p['new_'+k+'_visibility'] for p in val for k in ('pupil','reflex')),
            'heatmap':{name:{kind:{'entropy':summarize([h['entropy_nats'] for h in heatrows if h['model']==name and h['kind']==kind]),'peak':summarize([h['peak_probability'] for h in heatrows if h['model']==name and h['kind']==kind])} for kind in ('pupil','reflex')} for name in models},
            'target_distribution':{g:{'visible_points':sum(r['gt_'+k+'_visibility']=='visible' for r in allrows if r['group']==g for k in ('pupil','reflex')),
                'separation_heat_px':summarize([r['gt_separation_heat_px'] for r in allrows if r['group']==g and r['paired']]),
                'separation_below_1_heat_px':sum(r['paired'] and r['gt_separation_heat_px']<1 for r in allrows if r['group']==g),
                'coincident_eyes':sum(r['paired'] and norm(r['gt_vector'])<1e-8 for r in allrows if r['group']==g)} for g in summaries},
            'by_eye':{eye:group_summary([r for r in val if r['eye']==eye]) for eye in ('od','os')},
            'by_class':{label:group_summary([r for r in val if r['class_label']==label]) for label in ('normal','esotropia','exotropia')},
            'by_source':{source:group_summary([r for r in val if r['image'].split('/')[0]==source]) for source in sorted({r['image'].split('/')[0] for r in val})},
            'regression_eyes':sum(r['vector_regression']>0 for r in paired),'improvement_eyes':sum(r['vector_regression']<0 for r in paired),
            'regression_sum_px':sum(r['vector_regression'] for r in paired),'top10_regression_sum_px':sum(r['vector_regression'] for r in regressions),
            'normalized_sum_change':sum(r['normalized_regression'] for r in normalized),
            'top10_normalized_sum_change':sum(r['normalized_regression'] for r in normalized[:10]),
            'roundtrip_max_residual':max(roundtrip_residuals),'fairness':fairness,'duplicates':duplicate_data,'config':config,
            'history':history,'checkpoint_metadata':{n:{'epoch':c['epoch'],'architecture':c['architecture'],'size':c['size'],'sha256':sha((oldrun if n=='old' else newrun)/'best.pt')} for n,c in checkpoints.items()},
            'optimizer_steps':{n:math.ceil(c['train_eye_crops']/c['batch_size'])*c['epochs'] for n,c in config.items()},
            'other_epoch_checkpoints_available':False,'test_inference_performed':False,'classifier_consumed_new_predictions':False,
            'overlays':overlay_rows,'protected_file_count':len(before),'protected_changed':changed}
    with (out/'audit_results.json').open('x',encoding='utf-8') as handle:json.dump(result,handle,indent=2)
    print(json.dumps({'validation':summaries['validation'],'cancellation':result['cancellation'],'target_distribution':result['target_distribution'],'visibility':confusion,'fairness':fairness,'protected_changed':changed},indent=2))


if __name__=='__main__':main()
