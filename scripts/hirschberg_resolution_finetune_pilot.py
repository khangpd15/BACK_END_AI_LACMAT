"""Paired 192/256 fine-tune pilot, original CNN/loss/crops; no model promotion."""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.workspace_paths import resolve_workspace_path
from research.hirschberg_localization.data import ROOT,sha,image_path,check_record,latest,VISIBILITY
from research.hirschberg_localization.eye_crops import crop_eye,to_crop,crop_conflicts
from scripts.hirschberg_localizer import network,prepare,localization_loss
from scripts.hirschberg_eye_localizer import predict_eyes,eye_tensors
from scripts.hirschberg_e0_matched_control import BatchStream,weights_digest
from scripts.benchmark_hirschberg_geometry import run

BASE=resolve_workspace_path(ROOT/'research/hirschberg_localization')
SNAPSHOT=BASE/'runs/sampling_replication_seeds7_2026_v1/development_snapshot.json'
MODEL=BASE/'runs/eye_crop_192_v1/best.pt'
HASH='cc1e9558be005b809b0d5ee79644a56bfe6d8342d251e748d32230b6530d9941'
SCALES=BASE/'audits/pedseye_missing9_scale_qc_v1/scale_snapshot.jsonl'
PROTOCOL=BASE/'RESOLUTION_FINETUNE_PILOT_PROTOCOL.md'


def prepared(row,eye,image,size,torch):
    import numpy as np
    crop,t=crop_eye(image,eye,row['orientation']);array,lb=prepare(crop,size)
    sx,sy,left,top=lb;yy,xx=np.mgrid[:size,:size];sigma=2.5*size/192
    maps=[];mask=[];flags=[]
    for kind in ('pupil','reflex'):
        p=row['points'][eye+'_'+kind];visible=p['visibility']=='visible';mask.append(float(visible));flags.append(VISIBILITY.index(p['visibility']))
        if visible:
            x,y=to_crop(p['xy'],t);x,y=x*sx+left,y*sy+top
            maps.append(np.exp(-((xx-x)**2+(yy-y)**2)/(2*sigma**2)))
        else:maps.append(np.zeros((size,size)))
    return torch.tensor(array),torch.tensor(np.asarray(maps),dtype=torch.float32),torch.tensor(mask),torch.tensor(flags)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();out=args.output.resolve()
    if out.exists() or not out.is_relative_to(ROOT):parser.error('New workspace output required')
    import numpy as np
    import torch
    from PIL import Image
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True);torch.manual_seed(31415)
    prior=BASE/'audits/fullface12_cnn_reference_eval_v1'
    protected=json.loads((prior/'protected_before.json').read_text())
    for p in prior.rglob('*'):
        if p.is_file():protected[p.relative_to(ROOT).as_posix()]=sha(p)
    for p in (MODEL,SNAPSHOT,SCALES):protected[p.relative_to(ROOT).as_posix()]=sha(p)
    changes=lambda:[p for p,h in protected.items() if not (resolve_workspace_path(ROOT/p)).is_file() or sha(resolve_workspace_path(ROOT/p))!=h]
    assert not changes() and sha(MODEL)==HASH
    rows=json.loads(SNAPSHOT.read_text());train=[r for r in rows if r['split']=='train'];val=[r for r in rows if r['split']=='val']
    assert len(train)==134 and len(val)==23 and all(r['split'] in ('train','val') for r in rows)
    reserved={r['subject_id'] for r in map(json.loads,(prior/'cohort_role_snapshot.jsonl').read_text().splitlines())}
    assert not reserved&{r['subject_id'] for r in rows}
    tensors={192:[],256:[]}
    for r in rows:
        assert not check_record(r)
        with Image.open(image_path(r['relative_path'])) as image:image=image.convert('RGB')
        assert not crop_conflicts(r,image)
        if r['split']=='train':
            for e in ('od','os'):
                for size in tensors:tensors[size].append(prepared(r,e,image,size,torch))
                assert all(torch.equal(a,b) for a,b in zip(tensors[192][-1],eye_tensors(r,e,image,192,torch)))
    assert all(len(t)==268 for t in tensors.values())
    checkpoint=torch.load(MODEL,map_location='cpu',weights_only=True);assert checkpoint['architecture']=='tiny_unet_eye_v3' and checkpoint['size']==192
    initial=weights_digest(checkpoint['state_dict']);stream=BatchStream(268,31415);plan=[stream.take(8) for _ in range(280)]
    counts=[0]*268
    for batch in plan:
        for index in batch:counts[index]+=1
    assert sum(counts)==2240 and min(counts)>0
    out.mkdir(parents=True);cases={}
    config={'protocol_sha256':sha(PROTOCOL),'source_code_sha256':sha(Path(__file__)),'model_sha256':HASH,'initial_weights_sha256':initial,
            'snapshot_sha256':sha(SNAPSHOT),'scale_snapshot_sha256':sha(SCALES),'steps':280,'sizes':[192,256],
            'seed':31415,'batch_size':8,'lr':.0001,'sigma_rule':'2.5*size/192','torch_version':str(torch.__version__),
            'source_index_plan_sha256':hashlib.sha256(json.dumps(plan).encode()).hexdigest(),'exposure_counts':counts,
            'training_images':134,'validation_images':23,'fullface12_trained':False,'test_evaluated':False,'primary_step':280}
    (out/'config.json').write_text(json.dumps(config,indent=2));(out/'protected_before.json').write_text(json.dumps(protected,indent=2))
    (out/'development_snapshot.json').write_text(json.dumps(rows,indent=2));(out/'scale_snapshot.jsonl').write_text(SCALES.read_text())
    for size in tensors:
        model=network(torch,spatial_logits=True,targets=2);model.load_state_dict(checkpoint['state_dict']);assert weights_digest(model.state_dict())==initial
        folder=out/f'input{size}';folder.mkdir();cases[size]={'model':model,'optimizer':torch.optim.Adam(model.parameters(),lr=.0001),'folder':folder,'losses':[]}
    baseline=run(cases[192]['model'].eval(),val,192,torch,'cpu',latest(SCALES),predictor=predict_eyes)
    (out/'retained_baseline_validation.json').write_text(json.dumps(baseline,indent=2))
    start=time.monotonic()
    for step,indices in enumerate(plan,1):
        for size,c in cases.items():
            model=c['model'];model.train();optimizer=c['optimizer']
            x,target,mask,flags=[torch.stack([tensors[size][index][i] for index in indices]) for i in range(4)]
            heat,visibility=model(x);loss=localization_loss(heat,target,mask,torch)+.1*torch.nn.functional.cross_entropy(visibility.reshape(-1,3),flags.reshape(-1))
            optimizer.zero_grad();loss.backward();optimizer.step();c['losses'].append(loss.item())
            if step in (70,140,210,280):torch.save({'architecture':'tiny_unet_eye_v3','size':size,'state_dict':model.state_dict(),'optimizer_state_dict':optimizer.state_dict(),
                                                    'step':step,'seed':31415,'sampler_indices_sha256':config['source_index_plan_sha256'],'initial_weights_sha256':initial},c['folder']/f'step_{step}.pt')
        if step%10==0:
            status={'step':step,'total':280,'elapsed_seconds':time.monotonic()-start,'loss192':cases[192]['losses'][-1],'loss256':cases[256]['losses'][-1]}
            (out/'progress.json').write_text(json.dumps(status,indent=2));print(json.dumps(status),flush=True)
    results={}
    for size,c in cases.items():
        report=run(c['model'].eval(),val,size,torch,'cpu',latest(SCALES),predictor=predict_eyes)
        (c['folder']/'final_validation.json').write_text(json.dumps(report,indent=2));(c['folder']/'training_losses.json').write_text(json.dumps(c['losses']))
        results[str(size)]={'center_px':report['center_error_px']['mean'],'vector_px':report['summary']['vector_error_px']['mean'],
                            'vector_over_iris':report['summary']['vector_error_over_iris_radius']['mean'],'visible_pairs':report['summary']['predicted_visible_pair_count']}
    a=json.loads((out/'input192/final_validation.json').read_text());b=json.loads((out/'input256/final_validation.json').read_text())
    da={(d['image'],d['eye']):d for d in a['details']};db={(d['image'],d['eye']):d for d in b['details']};assert set(da)==set(db)
    subject={}
    for key,d in da.items():
        if d['vector_error_over_iris_radius'] is not None:
            sid=next(r['subject_id'] for r in val if r['relative_path']==d['image']);subject.setdefault(sid,[]).append(db[key]['vector_error_over_iris_radius']-d['vector_error_over_iris_radius'])
    values=np.array([sum(v)/len(v) for v in subject.values()]);rng=np.random.default_rng(31415)
    samples=values[rng.integers(0,len(values),(10000,len(values)))].mean(1)
    final={'steps_each':280,'results':results,'baseline':{'center_px':baseline['center_error_px']['mean'],'vector_px':baseline['summary']['vector_error_px']['mean'],
           'vector_over_iris':baseline['summary']['vector_error_over_iris_radius']['mean']},
           'paired_subject_delta256_minus192':{'subjects_with_valid_scale':len(subject),'mean':float(values.mean()),'bootstrap95':np.quantile(samples,[.025,.975]).tolist()},
           'protected_count':len(protected),'protected_changes':changes(),'trained_cases':2,'model_promoted':False,'fullface12_evaluated':False,'test_evaluated':False,'elapsed_seconds':time.monotonic()-start}
    assert not changes();(out/'completion.json').write_text(json.dumps(final,indent=2));print(json.dumps(final,indent=2),flush=True)


if __name__=='__main__':main()
