"""Fixed TRAIN-only crop consensus diagnostic; never modifies runtime or labels."""
import json, math, hashlib, sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from app.workspace_paths import resolve_workspace_path
from scripts.hirschberg_localizer import network
from scripts.hirschberg_review100_finetune import INITIAL
from scripts.hirschberg_iris_geometry_stable_pilot import stable_model
from scripts.hirschberg_iris_geometry_pilot import predict_geometry
from scripts.export_hirschberg_review163_steps import decode,overlay,panel

RUN=resolve_workspace_path(ROOT/'research/hirschberg_localization/runs/crop256_human_review_20261010_v1')
OUT=resolve_workspace_path(ROOT/'research/hirschberg_localization/runs/landmark_crop_consensus_20261011_v1')
SCALES=(0.9,1.0,1.1)
def scaled_box(box,scale,w,h):
    if not box:return None
    x,y=(box[0]+box[2])/2,(box[1]+box[3])/2
    a,b=(box[2]-box[0])*scale/2,(box[3]-box[1])*scale/2
    return [max(0,round(x-a)),max(0,round(y-b)),min(w,round(x+a)),min(h,round(y+b))]
def consensus(points):
    if any(p is None for p in points):return None
    return np.median(np.asarray(points,float),axis=0).tolist()
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    import torch
    from PIL import Image,ImageDraw
    assert not OUT.exists(),'Refusing overwrite'
    OUT.mkdir(parents=True);(OUT/'panels').mkdir()
    config=json.loads((RUN/'config.json').read_text(encoding='utf-8'))
    all_rows=json.loads((RUN/'snapshot.json').read_text(encoding='utf-8'))
    snapshot=[r for r in all_rows if r.get('review') and r['review'].get('decision')=='reviewed'
              and not r['item'].get('holdout_source') and r['item'].get('split') not in ('val','test')]
    iris_path=resolve_workspace_path(ROOT/config['iris_checkpoint'])
    protected=[RUN/'snapshot.json',RUN/'final.pt',iris_path,INITIAL]
    protected+=list({resolve_workspace_path(ROOT/r['resolved_source_path']) for r in snapshot})
    before={str(p.relative_to(ROOT)):digest(p) for p in protected}
    (OUT/'protected_before.json').write_text(json.dumps(before,indent=2))
    protocol={'scales':SCALES,'aggregation':'coordinate median; all 3 predictions required; missing is retained',
              'label_usage':'only post-inference metrics; frozen detector/CNN ROIs, no GT seed',
              'primary':'paired pupil/reflex pixel error, iris center error and radius error separately',
              'scope':'reviewed development TRAIN/pending images only; explicitly exclude val/test and all holdout sources',
              'images':len(snapshot),'subject_identity_uncertain':True,
              'selection':'no scale or threshold selection after results','runtime_changed':False}
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2))
    torch.set_num_threads(4);device='cuda' if torch.cuda.is_available() else 'cpu'
    pr=network(torch,spatial_logits=True,targets=2).to(device)
    pr.load_state_dict(torch.load(RUN/'final.pt',map_location=device,weights_only=True)['state_dict']);pr.eval()
    iris=stable_model(torch,torch.load(INITIAL,map_location='cpu',weights_only=True)).to(device)
    iris.load_state_dict(torch.load(iris_path,map_location=device,weights_only=True)['state_dict']);iris.eval()
    records=[];rows=[]
    for i,r in enumerate(snapshot):
        image=Image.open(resolve_workspace_path(ROOT/r['resolved_source_path'])).convert('RGB')
        for side,e in r['eyes'].items():
            proposals=[]
            for scale in SCALES:
                box=scaled_box(e['bbox'],scale,*image.size)
                p,_=decode(pr,image,box,side,torch,device,size=256)
                p['iris_edges']=predict_geometry(iris,image,{'bbox':scaled_box(e['iris_bbox'],scale,*image.size)},side,torch,device)
                proposals.append(p)
            base=proposals[1]
            candidate={'bbox':e['bbox'],'pupil':consensus([p['pupil'] for p in proposals]),
                       'reflex':consensus([p['reflex'] for p in proposals]),
                       'iris_edges':consensus([p['iris_edges'] for p in proposals])}
            rec={'image_id':r['item']['image_id'],'side':side,'base':base,'candidate':candidate,'variants':proposals}
            gt=r['review']['eyes'][side]
            for kind in ('pupil','reflex'):
                visible=gt.get('visibility',{}).get(kind)=='visible'
                if visible and gt.get(kind) is not None:
                    a,b=base.get(kind),candidate.get(kind)
                    rows.append({'image_id':rec['image_id'],'side':side,'metric':kind,'baseline':math.dist(a,gt[kind]) if a else None,'candidate':math.dist(b,gt[kind]) if b else None})
            ga,gb=gt.get('iris_left'),gt.get('iris_right')
            if gt.get('iris_scale_valid') and ga and gb:
                for metric in ('iris_center','iris_radius'):
                    errors=[]
                    for p in (base,candidate):
                        edges=p.get('iris_edges')
                        if edges is None:errors.append(None);continue
                        if metric=='iris_center':errors.append(math.dist(np.mean(edges,axis=0),np.mean([ga,gb],axis=0)))
                        else:errors.append(abs(math.dist(*edges)-math.dist(ga,gb))/2)
                    rows.append({'image_id':rec['image_id'],'side':side,'metric':metric,'baseline':errors[0],'candidate':errors[1]})
            records.append(rec)
            canvas=Image.new('RGB',(1080,235),'#202329')
            for j,(label,p) in enumerate((('Current CNN',base),('Crop median proposal',candidate),('Human review reference',{**gt,'iris_edges':[ga,gb] if ga and gb else None}))):
                canvas.paste(panel(overlay(image,e['bbox'],p,('pupil','iris','reflex','vector')),label,rec['image_id']+' '+side),(j*360,0))
            canvas.save(OUT/'panels'/f"{rec['image_id']}__{side}.jpg")
        if (i+1)%20==0:print(f'{i+1}/{len(snapshot)}',flush=True)
    (OUT/'diagnostics.json').write_text(json.dumps(records,indent=2))
    (OUT/'errors.json').write_text(json.dumps(rows,indent=2))
    summary={}
    for metric in ('pupil','reflex','iris_center','iris_radius'):
        allrows=[r for r in rows if r['metric']==metric]
        paired=[r for r in allrows if r['baseline'] is not None and r['candidate'] is not None]
        delta=np.array([r['candidate']-r['baseline'] for r in paired])
        by_image={}
        for r in paired:by_image.setdefault(r['image_id'],[]).append(r['candidate']-r['baseline'])
        clusters=list(by_image.values());rng=np.random.default_rng(31415)
        boots=[float(np.mean([v for idx in rng.integers(0,len(clusters),len(clusters)) for v in clusters[idx]])) for _ in range(2000)] if clusters else []
        summary[metric]={'labeled':len(allrows),'paired':len(paired),'baseline_missing':sum(r['baseline'] is None for r in allrows),'candidate_missing':sum(r['candidate'] is None for r in allrows),
                         'baseline_mean_px':float(np.mean([r['baseline'] for r in paired])) if paired else None,
                         'candidate_mean_px':float(np.mean([r['candidate'] for r in paired])) if paired else None,
                         'delta_mean_px':float(delta.mean()) if paired else None,'image_cluster_ci95':np.percentile(boots,[2.5,97.5]).tolist() if boots else None}
    after={str(p.relative_to(ROOT)):digest(p) for p in protected}
    (OUT/'protected_after.json').write_text(json.dumps(after,indent=2))
    changed=[k for k in before if before[k]!=after[k]]
    result={'images':len(snapshot),'eyes':len(records),'metrics':summary,'protected_changed':changed,'protocol_sha256':digest(OUT/'protocol.json'),'runtime_changed':False,'independent_evaluation':False,'bootstrap_unit':'image, NOT confirmed subject; subject identity uncertain'}
    (OUT/'completion.json').write_text(json.dumps(result,indent=2))
    lines=['# Fixed crop consensus pilot','', 'TRAIN development only. No runtime, label or checkpoint changes. Bootstrap by image; uncertain subject identity prevents a subject-independent claim.','', '| Metric | Paired | Current px | Median px | Delta px | Image cluster 95% CI | Missing current / median |','|---|---:|---:|---:|---:|---|---|']
    for k,v in summary.items():lines.append(f"| {k} | {v['paired']} | {v['baseline_mean_px']:.3f} | {v['candidate_mean_px']:.3f} | {v['delta_mean_px']:.3f} | {v['image_cluster_ci95']} | {v['baseline_missing']} / {v['candidate_missing']} |")
    lines+=['','Negative delta means lower error. Separate metrics and missing detections must be considered; this is not a classifier or clinical accuracy study.',f'Protected files: {len(before)}; changed: {len(changed)}.','', 'Panels show current CNN, fixed crop-median proposal, and human reference. Iris circle is derived from two endpoints, not segmentation.']
    (OUT/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps(result),flush=True)
if __name__=='__main__':main()
