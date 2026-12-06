"""Declared supplemental zero-prior stress test; not checkpoint selection."""
import json,math,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from app.workspace_paths import resolve_workspace_path

def main():
    import numpy as np,torch
    from PIL import Image
    from scripts.hirschberg_reviewed_incremental_train import crop_input,prepare
    from scripts.hirschberg_localizer import inverse
    from research.hirschberg_localization.eye_crops import to_source
    from research.hirschberg_localization.pupil_iris_prior import make_model
    from research.hirschberg_localization.pupil_center_decoder import expected_center
    run=resolve_workspace_path(ROOT/'research/hirschberg_localization/runs/pupil_prior_dropout_20261011_v1')
    assert (run/'completion.json').exists() and (run/'STRESS_ADDENDUM.md').exists()
    records=json.loads((run/'snapshot.json').read_text(encoding='utf-8'))
    torch.set_num_threads(4);device='cuda' if torch.cuda.is_available() else 'cpu'
    state=torch.load(resolve_workspace_path(ROOT/'research/hirschberg_localization/runs/pupil_iris_reviewed_20261011_v1/pupil_final.pt'),map_location='cpu',weights_only=True)['state_dict']
    paths={'initial':resolve_workspace_path(ROOT/'research/hirschberg_localization/runs/pupil_direct_center_20261011_v1/candidate_final.pt'),'control':run/'control_final.pt','candidate':run/'candidate_final.pt'}
    models={}
    for name,path in paths.items():
        model=make_model(torch,state).to(device);model.load_state_dict(torch.load(path,map_location=device,weights_only=True)['state_dict']);models[name]=model.eval()
    results=[];yy,xx=np.mgrid[:256,:256]
    for r in records:
        image=Image.open(resolve_workspace_path(ROOT/r['source_path'])).convert('RGB');crop,t=crop_input(image,r['bbox'],r['side']);a,lb=prepare(crop,256);sx,sy,left,top=lb
        valid=(xx>=left)&(xx<left+round(crop.width*sx))&(yy>=top)&(yy<top+round(crop.height*sy))
        x=torch.from_numpy(np.concatenate((a,np.zeros((1,256,256),np.float32)),axis=0))[None].to(device)
        record={'image_id':r['image_id'],'side':r['side'],'points':{},'error_px':{}}
        for name,model in models.items():
            with torch.no_grad():
                heat,_=model(x);v=expected_center(heat[:,0],torch.from_numpy(valid)[None].to(device),torch)[0].cpu().tolist()
            p=to_source(inverse(v,lb),t);record['points'][name]=p
            record['error_px'][name]=math.dist(p,r['annotation']['pupil']) if r['annotation']['visibility']['pupil']=='visible' else None
        results.append(record)
    paired=[r for r in results if r['error_px']['initial'] is not None]
    summary={name:{'mean_px':float(np.mean([r['error_px'][name] for r in paired])),'p95_px':float(np.percentile([r['error_px'][name] for r in paired],95))} for name in models}
    clusters={}
    for r in paired:clusters.setdefault(r['image_id'],[]).append(r['error_px']['candidate']-r['error_px']['control'])
    groups=list(clusters.values());rng=np.random.default_rng(31415);boots=[np.mean([v for i in rng.integers(0,len(groups),len(groups)) for v in groups[i]]) for _ in range(2000)]
    summary.update(paired_visible=len(paired),candidate_minus_control_ci95=np.percentile(boots,[2.5,97.5]).tolist(),scope='supplemental TRAIN stress with zero prior; no selection or generalization claim')
    (run/'stress_zero_prior.json').write_text(json.dumps({'summary':summary,'eyes':results},indent=2),encoding='utf-8')
    print(json.dumps(summary),flush=True)

if __name__=='__main__':main()
