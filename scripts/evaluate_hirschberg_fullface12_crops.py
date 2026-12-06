"""Prespecified two-adapter reference evaluation of retained CNN; never train."""
import argparse
import copy
import json
import math
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.workspace_paths import resolve_workspace_path
from research.hirschberg_localization.data import ROOT,sha,image_path,VISIBILITY
from research.hirschberg_localization.eye_crops import crop_eye,to_source
from research.hirschberg_localization.geometry import compare,geometry_summary,summarize
from scripts.hirschberg_localizer import network,prepare,inverse
from scripts.verify_hirschberg_eye_bboxes import proposed_transform

MODEL=resolve_workspace_path(ROOT/'research/hirschberg_localization/runs/eye_crop_192_v1/best.pt')
MODEL_HASH='cc1e9558be005b809b0d5ee79644a56bfe6d8342d251e748d32230b6530d9941'
REFERENCE=resolve_workspace_path(ROOT/'research/hirschberg_localization/audits/fullface12_bbox_scale_qc_v1')
SOURCE=resolve_workspace_path(ROOT/'research/hirschberg_localization/audits/reference_sources_12fullface_pedseye_v1/new_fullface_manifest.jsonl')
PROTOCOL=resolve_workspace_path(ROOT/'research/hirschberg_localization/FULLFACE12_CNN_EVALUATION_PROTOCOL.md')
POLICIES=('detector_bilateral_half','detector_per_eye')


def adapter(image,eye,orientation,boxes,policy):
    from PIL import Image
    if len(boxes)!=2:raise ValueError('Two independent eye proposals required; no fallback')
    boxes=sorted(boxes,key=lambda b:(b[0]+b[2])/2)
    if policy=='detector_per_eye':
        bbox=boxes[0 if (eye=='od')==(orientation=='unmirrored') else 1]
        transform=proposed_transform(bbox,eye,orientation);crop=image.crop(bbox)
        if transform['horizontal_flip']:crop=crop.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        return crop,transform
    if policy!='detector_bilateral_half':raise ValueError('Unknown policy')
    roi=[min(b[0] for b in boxes),min(b[1] for b in boxes),max(b[2] for b in boxes),max(b[3] for b in boxes)]
    crop,t=crop_eye(image.crop(roi),eye,orientation)
    b=t['bbox'];t['bbox']=[b[0]+roi[0],b[1]+roi[1],b[2]+roi[0],b[3]+roi[1]]
    return crop,t


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();out=args.output.resolve()
    if out.exists() or not out.is_relative_to(ROOT):parser.error('New workspace output required')
    protected=json.loads((REFERENCE/'protected_before.json').read_text())
    for p in REFERENCE.rglob('*'):
        if p.is_file():protected[p.relative_to(ROOT).as_posix()]=sha(p)
    assert sha(MODEL)==MODEL_HASH
    protected[MODEL.relative_to(ROOT).as_posix()]=MODEL_HASH
    changes=lambda:[p for p,h in protected.items() if not (resolve_workspace_path(ROOT/p)).is_file() or sha(resolve_workspace_path(ROOT/p))!=h]
    assert not changes()
    original=[json.loads(l) for l in (resolve_workspace_path(ROOT/'research/hirschberg_localization/audits/fullface12_annotation_qc_v1/review_snapshot.jsonl')).read_text().splitlines()]
    scales={r['relative_path']:r for r in map(json.loads,(REFERENCE/'fullface12_scale_snapshot.jsonl').read_text().splitlines())}
    source={r['relative_path']:r for r in map(json.loads,SOURCE.read_text().splitlines())}
    # No human crop, center or scale enters adapter(). Lock new cohort role before forward passes.
    reservation=[{'relative_path':r['relative_path'],'subject_id':r['subject_id'],'image_sha256':r['image_sha256'],
                  'role':'reference_eval_only','training_eligible':False,'disease_label':None} for r in original]
    assert len(original)==12 and len({r['subject_id'] for r in original})==12
    out.mkdir(parents=True)
    (out/'cohort_role_snapshot.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in reservation))
    config={'protocol_sha256':sha(PROTOCOL),'model_sha256':MODEL_HASH,'source_manifest_sha256':sha(SOURCE),
            'reference_scale_sha256':sha(REFERENCE/'fullface12_scale_snapshot.jsonl'),'source_code_sha256':sha(Path(__file__)),
            'policies':POLICIES,'device':'cpu','trained':False,'historical_test_evaluated':False}
    (out/'config.json').write_text(json.dumps(config,indent=2))
    import torch
    from PIL import Image
    import numpy as np
    torch.set_num_threads(4)
    checkpoint=torch.load(MODEL,map_location='cpu',weights_only=True)
    assert checkpoint['architecture']=='tiny_unet_eye_v3' and checkpoint['size']==192
    model=network(torch,spatial_logits=True,targets=2);model.load_state_dict(checkpoint['state_dict']);model.eval()
    predictions=[];summary={};subject_metrics={}
    for policy in POLICIES:
        geometry=[];points=[];subject_metrics[policy]={}
        for row in original:
            path=row['relative_path'];s=source[path];assert sha(image_path(path))==row['image_sha256']==s['sha256']
            with Image.open(image_path(path)) as image:image=image.convert('RGB')
            pred={}
            for eye in ('od','os'):
                crop,t=adapter(image,eye,row['orientation'],s['eye_bbox_candidates_source_xyxy'],policy)
                array,lb=prepare(crop,192)
                with torch.no_grad():heat,flags=model(torch.tensor(array[None]))
                heat=heat.flatten(2).softmax(-1).reshape_as(heat)
                for i,kind in enumerate(('pupil','reflex')):
                    flat=heat[0,i].argmax().item();local=inverse([flat%192,flat//192],lb)
                    xy=to_source(local,t);probs=flags[0,i].softmax(0).tolist()
                    value={'peak_xy':xy,'visibility':VISIBILITY[max(range(3),key=lambda j:probs[j])],
                           'visibility_probabilities':probs,'in_image':0<=local[0]<crop.width and 0<=local[1]<crop.height,
                           'crop_transform':t,'letterbox_transform':lb}
                    pred[eye+'_'+kind]=value
                    truth=row['points'][eye+'_'+kind]
                    if truth['visibility']=='visible':
                        error=math.dist(xy,truth['xy']);radius=scales[path]['iris_radius_px'][eye] if scales[path]['scale_valid'][eye] else None
                        points.append({'image':path,'subject_id':row['subject_id'],'eye':eye,'kind':kind,'error_px':error,
                                       'error_over_iris_radius':error/radius if radius else None,'in_crop':value['in_image'],'predicted_visibility':value['visibility']})
            radii={e:scales[path]['iris_radius_px'][e] if scales[path]['scale_valid'][e] else None for e in ('od','os')}
            detail=compare(row,pred,radii);geometry.extend(detail)
            subject_metrics[policy][row['subject_id']]=sum(d['vector_error_over_iris_radius'] for d in detail)/len(detail)
            predictions.append({'policy':policy,'image':path,'subject_id':row['subject_id'],'points':pred,'geometry':detail})
        summary[policy]={'images':12,'eyes':24,'visible_targets':len(points),'point_error_px':summarize([p['error_px'] for p in points]),
                         'point_error_over_iris_radius':summarize([p['error_over_iris_radius'] for p in points if p['error_over_iris_radius'] is not None]),
                         'predicted_visible_points':sum(p['predicted_visibility']=='visible' for p in points),'predicted_in_crop_points':sum(p['in_crop'] for p in points),
                         'geometry':geometry_summary(geometry),'per_point':points}
    ids=sorted(subject_metrics[POLICIES[0]])
    delta=np.array([subject_metrics[POLICIES[1]][s]-subject_metrics[POLICIES[0]][s] for s in ids])
    rng=np.random.default_rng(20261006);boot=delta[rng.integers(0,len(delta),(10000,len(delta)))].mean(1)
    difference={'metric':'mean per-subject vector_error_over_iris_radius','direction':'per_eye minus bilateral_half; negative favors per_eye',
                'subjects':12,'mean_delta':float(delta.mean()),'bootstrap_95_interval':np.quantile(boot,[.025,.975]).tolist(),
                'per_subject':[{'subject_id':s,'delta':float(d)} for s,d in zip(ids,delta)]}
    report={'policies':summary,'paired_subject_difference':difference,'protected_files':len(protected),'protected_changes':changes(),
            'trained':False,'default_crop_modified':False,'historical_split_modified':False,'historical_test_evaluated':False,
            'cohort_role':'reference_eval_only','clinical_accuracy':None,'auto_accept_calibrated':False}
    assert not changes()
    for name,data in (('predictions.json',predictions),('summary.json',report),('protected_before.json',protected)):(out/name).write_text(json.dumps(data,indent=2))
    lines=['# Fullface12 CNN reference evaluation','','Frozen retained CNN; 12 new people reserved evaluation-only. No training or default crop change.',
           '', '| Input adapter | Point error / iris radius | Vector error / iris radius | Visible pairs |','|---|---|---|---|']
    for policy,s in summary.items():lines.append(f'| {policy} | {s["point_error_over_iris_radius"]["mean"]:.4f} | {s["geometry"]["vector_error_over_iris_radius"]["mean"]:.4f} | {s["geometry"]["predicted_visible_pair_count"]}/24 |')
    lines+=['','Both adapters use original FaceMesh proposals, never human bbox/ROI or GT centers. Bilateral control first forms an independent periocular ROI; raw full-face halves violate the original CNN input context and are not used.',
            '',json.dumps(difference,indent=2),'','Exploratory 12-subject reference, already used for annotation/detector review; not an untouched external clinical test. No policy promotion or tuning based on this comparison. Errors include peaks with failed visibility/in-crop predictions. Ground-truth iris radius is only an evaluation reference, not an inference scale.',
            '',f'{len(protected)} protected files unchanged. Historical train/val/test, checkpoint and classifier unchanged.']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({p:{'point_norm':s['point_error_over_iris_radius']['mean'],'vector_norm':s['geometry']['vector_error_over_iris_radius']['mean'],'visible_pairs':s['geometry']['predicted_visible_pair_count']} for p,s in summary.items()},indent=2))
    print(json.dumps(difference,indent=2))


if __name__=='__main__':main()
