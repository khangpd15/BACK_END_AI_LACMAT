"""Frozen human label-only pilot; same seed/control, no promotion or bbox use."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.workspace_paths import resolve_workspace_path
from research.hirschberg_localization.data import ROOT,sha,image_path,check_record,latest
from research.hirschberg_localization.eye_crops import crop_conflicts
from research.hirschberg_localization.geometry import summarize
from scripts.hirschberg_localizer import network,localization_loss
from scripts.hirschberg_eye_localizer import eye_tensors,predict_eyes
from scripts.hirschberg_e0_matched_control import BatchStream,weights_digest
from scripts.hirschberg_paired_pupil_weight_pilot import diagnose,bootstrap,PRIOR,AUDIT,MODEL,CONTROL
from scripts.benchmark_hirschberg_geometry import run

QC=resolve_workspace_path(ROOT/'research/hirschberg_localization/audits/train_adjudication_proposals_qc_v1')
PROTOCOL='''# Frozen label-only pilot

Reviewer decision: jak OD keeps old label because insufficient certainty to edit.
Freeze final snapshot and full old/new target change list with SHA256 before updates.
Only14 train pupil targets change, including2 visibility changes.134 train images,
268 eyes;23 validation people unchanged. Reflex/class/subject/split unchanged.
Eight candidate bboxes remain separate; original half crop, images and orientation
stay unchanged. No rotating/unwarping, outlier removal or source exclusions.

Initial retained192 weights; architecture tiny_unet_eye_v3; input192; Gaussian
sigma2.5; original normalized spatial CE +0.1 visibility CE; argmax decoder.
Fresh Adam lr0.0001, batch8, uniform source-index plan seed31415, CPU4 deterministic,
280 updates. Save70/140/210/280, evaluate ONLY final280. No best checkpoint,
seed/hyperparameter/threshold search after seeing results.

Historical matched192 control: same initial weights/index plan/optimizer/lr/steps/
Torch version. Verify hashes and control metadata, do not retrain it. Target/input
parity checks ensure unchanged targets and every image tensor match control prep.

Primary: mean vector error / human iris radius on29 valid-scale GT-paired eyes
in the unchanged23 validation subjects. Paired delta=pilot minus matched192.
Bootstrap10000 draws seed31415 from ALL23 subject clusters; each carries valid-eye
delta sum/count. Zero-denominator draws omitted and counted. Do not resample eyes
independently. No filtering by predicted visibility. Report95% percentile CI.

Decision rule fixed in advance: no improvement if point estimate >=0 (worse or
equal), or CI contains0. Negative point estimate with CI containing0 is compatible
with noise; do not claim a gain. Positive estimate even with CI excluding0 means
worse. Only negative estimate and upperCI<0 constitutes exploratory improvement;
still no checkpoint promotion. Failure to improve does not prove revised labels
useless. No clinical diagnoses or independent generalization claim.

Secondary endpoints:42 GT-paired pupil/reflex px, vector px and MSE decomposition;
84 paired visible centers vs4 unpaired centers, predicted-visible pairs. Never use
center total alone. Separately report changed14 train eyes vs unchanged254 eyes,
with per-eye old/new labels, errors and visibility. Train comparisons use the SAME
final GT for both models and are training-fit diagnostics, not generalization.
All validation eyes are unchanged; no changed-label validation subgroup exists.

Limitations:1 seed,280 updates, repeatedly viewed development validation, human
review may have seen old labels, not blinded ground truth/clinical confirmation.
No test/fullface12 use or model/classifier replacement. Experimental checkpoint
only yields geometry proposals for human review. Check protected SHA256 before
and after, run tests and inference smoke, retain all old artifacts.
'''


def freeze_changes(original,candidate):
    assert len(original)==len(candidate)==157
    changes=[]
    for old,new in zip(original,candidate):
        assert set(old)==set(new)
        assert all(old[k]==new[k] for k in old if k!='points')
        assert old['split'] in ('train','val') and not check_record(new)
        for eye in ('od','os'):
            assert old['points'][eye+'_reflex']==new['points'][eye+'_reflex']
            a,b=old['points'][eye+'_pupil'],new['points'][eye+'_pupil']
            if a!=b:
                assert old['split']=='train'
                changes.append({'image':new['relative_path'],'subject_id':new['subject_id'],'eye':eye,'pupil_old':a,'pupil_new':b,
                                'visibility_old':a['visibility'],'visibility_new':b['visibility']})
        if old['split']=='val':assert old==new
        if old['relative_path'].endswith('unknow_jak.png'):assert old['points']['od_pupil']==new['points']['od_pupil']
    assert len(changes)==14 and sum(c['visibility_old']!=c['visibility_new'] for c in changes)==2
    return changes


def decision(primary):
    delta=primary['mean_delta'];lo,hi=primary['bootstrap95']
    if delta>=0:return 'no_improvement_point_estimate_worse_or_equal'
    if lo<=0<=hi:return 'no_improvement_CI_contains_zero'
    assert hi<0
    return 'exploratory_improvement_no_promotion'


def primary_bootstrap(reference,pilot,rows):
    import numpy as np
    result=bootstrap(reference,pilot,rows)
    prior={(e['image'],e['eye']):e for e in reference['paired_eyes']}
    clusters={r['subject_id']:[0.,0] for r in rows}
    for e in pilot['paired_eyes']:
        old=prior[e['image'],e['eye']]
        if old['normalized_vector_error'] is not None:
            c=clusters[e['subject_id']];c[0]+=e['normalized_vector_error']-old['normalized_vector_error'];c[1]+=1
    values=np.array(list(clusters.values()));rng=np.random.default_rng(31415)
    samples=values[rng.integers(0,len(values),(10000,len(values)))].sum(1)
    result['zero_denominator_resamples']=int((samples[:,1]==0).sum())
    assert result['subjects']==23 and result['normalized_eyes']==29
    return result


def grouped_train(diagnostic,changed):
    result={}
    for name,flag in [('changed',True),('unchanged',False)]:
        points=[p for p in diagnostic['points'] if ((p['image'],p['eye']) in changed)==flag]
        eyes=[e for e in diagnostic['paired_eyes'] if ((e['image'],e['eye']) in changed)==flag]
        result[name]={'eyes':len({(p['image'],p['eye']) for p in points}),
                      'paired_centers':summarize([p['error_px'] for p in points if p['paired'] and p['error_px'] is not None]),
                      'unpaired_centers':summarize([p['error_px'] for p in points if not p['paired'] and p['error_px'] is not None]),
                      'metrics':{k:summarize([e[k] for e in eyes if e[k] is not None]) for k in ('pupil_error','reflex_error','vector_error','normalized_vector_error')},
                      'per_eye':eyes,'points':points}
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args();out=args.output.resolve()
    if out.exists() or not out.is_relative_to(ROOT):parser.error('New workspace output required')
    import torch
    from PIL import Image
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True);torch.manual_seed(31415)
    original=json.loads((PRIOR/'development_snapshot.json').read_text());rows=json.loads((QC/'candidate_development_snapshot.json').read_text(encoding='utf-8'))
    changes_list=freeze_changes(original,rows);changed={(c['image'],c['eye']) for c in changes_list}
    train=[r for r in rows if r['split']=='train'];val=[r for r in rows if r['split']=='val'];assert len(train)==134 and len(val)==23
    assert not {r['subject_id'] for r in train}&{r['subject_id'] for r in val}
    reserved=latest(resolve_workspace_path(ROOT/'research/hirschberg_localization/audits/fullface12_cnn_reference_eval_v1/cohort_role_snapshot.jsonl'))
    assert not {r['subject_id'] for r in rows}&{r['subject_id'] for r in reserved.values()}
    protected=json.loads((QC/'protected_before.json').read_text(encoding='utf-8'))
    for f in QC.rglob('*'):
        if f.is_file():protected[f.relative_to(ROOT).as_posix()]=sha(f)
    for f in (Path(__file__),resolve_workspace_path(ROOT/'tests/research/test_label_only_pilot.py')):protected[f.relative_to(ROOT).as_posix()]=sha(f)
    protected_changes=lambda:[p for p,h in protected.items() if not (resolve_workspace_path(ROOT/p)).is_file() or sha(resolve_workspace_path(ROOT/p))!=h]
    assert not protected_changes()
    pc=json.loads((PRIOR/'config.json').read_text());assert str(torch.__version__)==pc['torch_version'] and sha(MODEL)==pc['model_sha256']
    assert sha(resolve_workspace_path(ROOT/'scripts/hirschberg_resolution_finetune_pilot.py'))==pc['source_code_sha256']
    scales_path=PRIOR/'scale_snapshot.jsonl';assert sha(scales_path)==pc['scale_snapshot_sha256'];scales=latest(scales_path)
    tensors=[]
    for old,row in zip(original,rows):
        assert sha(image_path(row['relative_path']))==row['image_sha256']
        with Image.open(image_path(row['relative_path'])) as im:image=im.convert('RGB')
        assert not crop_conflicts(row,image)
        if row['split']=='train':
            for eye in ('od','os'):
                current=eye_tensors(row,eye,image,192,torch);prior=eye_tensors(old,eye,image,192,torch)
                assert torch.equal(current[0],prior[0]) and torch.equal(current[1][1],prior[1][1]) and torch.equal(current[2][1],prior[2][1]) and torch.equal(current[3][1],prior[3][1])
                if (row['relative_path'],eye) not in changed:assert all(torch.equal(a,b) for a,b in zip(current,prior))
                tensors.append(current)
    assert len(tensors)==268
    stream=BatchStream(268,31415);plan=[stream.take(8) for _ in range(280)];planhash=hashlib.sha256(json.dumps(plan).encode()).hexdigest()
    counts=[0]*268
    for batch in plan:
        for i in batch:counts[i]+=1
    assert planhash==pc['source_index_plan_sha256'] and counts==pc['exposure_counts'] and pc['lr']==.0001 and pc['steps']==280 and pc['batch_size']==8
    checkpoint=torch.load(MODEL,map_location='cpu',weights_only=True);control=torch.load(CONTROL,map_location='cpu',weights_only=True)
    assert control['sampler_indices_sha256']==planhash and control['initial_weights_sha256']==weights_digest(checkpoint['state_dict'])==pc['initial_weights_sha256']
    assert control['step']==280 and control['size']==192 and control['seed']==31415
    model=network(torch,spatial_logits=True,targets=2);model.load_state_dict(checkpoint['state_dict']);historical=network(torch,spatial_logits=True,targets=2);historical.load_state_dict(control['state_dict'])
    out.mkdir(parents=True)
    files={'final_development_snapshot.json':rows,'label_changes.json':changes_list,'jak_decision.json':{'image':'processed/cropped_img_localization_train_v1/unknow_jak.png','eye':'od','action':'keep_old_label','reason':'chưa đủ chắc chắn để sửa','authority':'explicit user decision'}}
    for name,data in files.items():(out/name).write_text(json.dumps(data,indent=2,ensure_ascii=False),encoding='utf-8')
    (out/'PROTOCOL.md').write_text(PROTOCOL,encoding='utf-8')
    frozen={name:sha(out/name) for name in [*files,'PROTOCOL.md']}
    config={**pc,'sizes':[192],'source_code_sha256':sha(Path(__file__)),'frozen_sha256':frozen,'control_checkpoint_sha256':sha(CONTROL),
            'label_target_changes':14,'visibility_changes':2,'bbox_applied':False,'loss':'original CE +0.1 visibility CE'}
    (out/'config.json').write_text(json.dumps(config,indent=2));(out/'protected_before.json').write_text(json.dumps(protected,indent=2))
    print(json.dumps({'frozen_before_training':frozen,'protected_count':len(protected),'protected_changes':protected_changes()},indent=2),flush=True)
    optimizer=torch.optim.Adam(model.parameters(),lr=.0001);losses=[];start=time.monotonic()
    for step,indices in enumerate(plan,1):
        assert all(sha(out/name)==h for name,h in frozen.items())
        model.train();x,target,mask,flags=[torch.stack([tensors[index][i] for index in indices]) for i in range(4)]
        heat,vis=model(x);loss=localization_loss(heat,target,mask,torch)+.1*torch.nn.functional.cross_entropy(vis.reshape(-1,3),flags.reshape(-1))
        assert torch.isfinite(loss);optimizer.zero_grad();loss.backward();optimizer.step();losses.append(loss.item())
        if step in (70,140,210,280):
            assert all(torch.isfinite(v).all() for v in model.state_dict().values())
            torch.save({'architecture':'tiny_unet_eye_v3','size':192,'state_dict':model.state_dict(),'optimizer_state_dict':optimizer.state_dict(),
                        'step':step,'seed':31415,'sampler_indices_sha256':planhash,'initial_weights_sha256':pc['initial_weights_sha256'],
                        'snapshot_sha256':frozen['final_development_snapshot.json']},out/f'step_{step}.pt')
        if step%10==0:
            status={'step':step,'total':280,'loss':loss.item(),'elapsed_seconds':time.monotonic()-start};(out/'progress.json').write_text(json.dumps(status));print(json.dumps(status),flush=True)
    (out/'training_losses.json').write_text(json.dumps(losses))
    model.eval();validation=run(model,val,192,torch,'cpu',scales,predictor=predict_eyes);attribution=diagnose(model,val,scales,torch)
    assert attribution['summary']['paired']['vector_error']['count']==42 and attribution['summary']['paired']['normalized_vector_error']['count']==29
    assert abs(validation['summary']['vector_error_px']['mean']-attribution['summary']['paired']['vector_error']['mean'])<1e-8
    cache=json.loads((AUDIT/'paired_eyes.json').read_text());reference={'paired_eyes':[e for e in cache if e['model']=='finetune192' and e['decoder']=='argmax']}
    primary=primary_bootstrap(reference,attribution,val)
    train_diagnostics={n:grouped_train(diagnose(m,train,scales,torch),changed) for n,m in [('matched192',historical),('label_only',model)]}
    done={'steps':280,'decision':decision(primary),'primary_vs_matched192':primary,'validation_summary':attribution['summary'],
          'model_promoted':False,'test_used':False,'fullface12_used':False,'bbox_applied':False,'protected_count':len(protected),
          'protected_changes':protected_changes(),'frozen_sha256':frozen,'elapsed_seconds':time.monotonic()-start}
    assert not protected_changes() and all(sha(out/name)==h for name,h in frozen.items())
    for name,data in [('final_validation.json',validation),('validation_attribution.json',attribution),('train_changed_unchanged.json',train_diagnostics),('completion.json',done)]:
        (out/name).write_text(json.dumps(data,indent=2));
    old_report=json.loads((PRIOR/'input192/final_validation.json').read_text());s=attribution['summary'];lines=['# Label-only pilot — fixed final280','',
        '| Metric validation ↓ | Matched192 | Label-only |','|---|---|---|',
        f'| Pupil paired px | 3.9936877 | {s["paired"]["pupil_error"]["mean"]:.7f} |',
        f'| Reflex paired px | 1.8811956 | {s["paired"]["reflex_error"]["mean"]:.7f} |',
        f'| Vector px | {old_report["summary"]["vector_error_px"]["mean"]:.7f} | {s["paired"]["vector_error"]["mean"]:.7f} |',
        f'| Vector / iris | {old_report["summary"]["vector_error_over_iris_radius"]["mean"]:.7f} | {s["paired"]["normalized_vector_error"]["mean"]:.7f} |',
        f'| Paired84 centers px | 2.9374416 | {s["paired_visible_centers"]["mean"]:.7f} |',
        f'| Unpaired4 centers px | 11.7251054 | {s["unpaired_visible_centers"]["mean"]:.7f} |',
        f'| Predicted-visible pairs | 42 | {s["visible_pairs"]} |','',json.dumps(primary,indent=2),'',
        'Kết luận theo quy tắc protocol: '+done['decision']+'. Nếu CI chứa0, chênh lệch tương thích nhiễu; không chứng minh nhãn mới vô ích. Nếu point estimate xấu hơn, không gọi là cải thiện. Một seed/280 updates, validation đã xem nhiều lần; không là independent evaluation hoặc clinical confirmation. Không promote.',
        '', '14 changed train eyes /254 unchanged: chi tiết từng mắt, pupil/reflex/paired-unpaired và visibility ở train_changed_unchanged.json; cả hai model so với cùng final GT. Chỉ là training fit, không generalization. Toàn bộ46 validation eyes unchanged, không có changed validation subgroup.',
        '', '14 target pupil,2 visibility changes; jak OD giữ old label theo người dùng. label_changes.json liệt kê đầy đủ old/new và visibility.8 bboxes không áp dụng. No test/fullface12, algorithm/runtime/classifier unchanged.',
        '', 'Snapshot/protocol hashes: '+json.dumps(frozen,indent=2),'',f'{len(protected)} protected files unchanged before/after. Checkpoints only geometry proposals for human review.']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');print(json.dumps(done,indent=2),flush=True)


if __name__=='__main__':main()
