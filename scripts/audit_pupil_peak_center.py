"""Fixed TRAIN-only decoder pilot; never changes checkpoints or runtime."""
import json, math, hashlib, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from app.workspace_paths import resolve_workspace_path

def main():
    import numpy as np, torch
    from PIL import Image
    from scripts.hirschberg_reviewed_incremental_train import crop_input,prepare
    from scripts.hirschberg_localizer import inverse
    from research.hirschberg_localization.eye_crops import to_source
    from research.hirschberg_localization.pupil_iris_prior import make_model,soft_prior
    from research.hirschberg_localization.pupil_center_decoder import expected_center
    from research.hirschberg_localization.pupil_peak_decoder import peak_center
    from scripts.export_hirschberg_review163_steps import overlay,panel
    run=resolve_workspace_path(ROOT/'research/hirschberg_localization/runs/pupil_peak_center_20261011_v1')
    assert not (run/'completion.json').exists(), 'Never overwrite completed pilot'
    cfg=json.loads((run/'config.json').read_text());assert cfg['radius_input_px']==8
    src=resolve_workspace_path(ROOT/'research/hirschberg_localization/runs/pupil_direct_center_20261011_v1')
    records=json.loads((src/'snapshot.json').read_text(encoding='utf-8'))
    torch.set_num_threads(4);device='cuda' if torch.cuda.is_available() else 'cpu'
    base=resolve_workspace_path(ROOT/'research/hirschberg_localization/runs/pupil_iris_reviewed_20261011_v1/pupil_final.pt')
    model=make_model(torch,torch.load(base,map_location='cpu',weights_only=True)['state_dict']).to(device)
    model.load_state_dict(torch.load(src/'candidate_final.pt',map_location=device,weights_only=True)['state_dict']);model.eval()
    yy,xx=np.mgrid[:256,:256];results=[];links=[];(run/'panels').mkdir(exist_ok=True)
    for i,r in enumerate(records):
        image=Image.open(resolve_workspace_path(ROOT/r['source_path'])).convert('RGB');crop,t=crop_input(image,r['bbox'],r['side']);a,lb=prepare(crop,256)
        prior=soft_prior(r['predicted_iris'],t,lb,256);sx,sy,left,top=lb
        valid=(xx>=left)&(xx<left+round(crop.width*sx))&(yy>=top)&(yy<top+round(crop.height*sy))
        with torch.no_grad():
            heat,_=model(torch.from_numpy(np.concatenate((a,prior),axis=0))[None].to(device))
            mask=torch.from_numpy(valid)[None].to(device)
            centers={'global':expected_center(heat[:,0],mask,torch)[0].cpu().tolist(),'peak_local':peak_center(heat[:,0],mask,torch,8)[0].cpu().tolist()}
        points={k:to_source(inverse(v,lb),t) for k,v in centers.items()}
        ann=r['annotation'];visible=ann['visibility']['pupil']=='visible'
        errors={k:math.dist(p,ann['pupil']) if visible else None for k,p in points.items()}
        radius=math.dist(ann['iris_left'],ann['iris_right'])/2 if ann.get('iris_scale_valid') and ann.get('iris_left') and ann.get('iris_right') else None
        result={'image_id':r['image_id'],'side':r['side'],'source_path':r['source_path'],'visibility':ann['visibility']['pupil'],'points':points,'error_px':errors,'iris_radius':radius,
                'delta_px':errors['peak_local']-errors['global'] if visible else None}
        results.append(result)
        canvas=Image.new('RGB',(1080,235),'#202329')
        for j,(name,point) in enumerate([('Current global',points['global']),('Candidate local peak',points['peak_local']),('Saved human pupil',ann.get('pupil') if visible else None)]):
            canvas.paste(panel(overlay(image,r['bbox'],{'pupil':point},('pupil',)),name,r['image_id']+' '+r['side']),(j*360,0))
        name=r['image_id']+'__'+r['side']+'.jpg';canvas.save(run/'panels'/name)
        links.append((result,'<p>'+r['image_id']+' '+r['side']+' delta px '+str(result['delta_px'])+'</p><img loading="lazy" style="max-width:100%" src="panels/'+name+'">'))
        if (i+1)%60==0:print(json.dumps({'eyes':i+1,'total':len(records)}),flush=True)
    paired=[r for r in results if r['delta_px'] is not None];clusters={}
    for r in paired:clusters.setdefault(r['image_id'],[]).append(r['delta_px'])
    values=list(clusters.values());rng=np.random.default_rng(31415)
    boot=[np.mean([v for i in rng.integers(0,len(values),len(values)) for v in values[i]]) for _ in range(2000)]
    ci=np.percentile(boot,[2.5,97.5]).tolist()
    distributions={k:{'mean':float(np.mean([r['error_px'][k] for r in paired])),'median':float(np.median([r['error_px'][k] for r in paired])),'p95':float(np.percentile([r['error_px'][k] for r in paired],95))} for k in ('global','peak_local')}
    delta=float(np.mean([r['delta_px'] for r in paired]));favorable=delta<0 and ci[1]<0 and distributions['peak_local']['p95']<=distributions['global']['p95']
    normalized=[r for r in paired if r['iris_radius'] and r['iris_radius']>0]
    summary={'paired_visible':len(paired),'all_eyes':len(results),'distributions':distributions,'delta_mean_px':delta,'image_cluster_ci95':ci,'improved_eyes':sum(r['delta_px']<0 for r in paired),'worse_eyes':sum(r['delta_px']>0 for r in paired),'normalized_paired':len(normalized),'normalized_mean':{k:float(np.mean([r['error_px'][k]/r['iris_radius'] for r in normalized])) for k in distributions},'favorable_TRAIN_signal':favorable,'runtime_promoted':False,'trained':False,'independent_evaluation':False}
    before=json.loads((run/'protected_before.json').read_text());after={p:hashlib.sha256((resolve_workspace_path(ROOT/p)).read_bytes()).hexdigest() for p in before};assert before==after
    (run/'protected_after.json').write_text(json.dumps(after,indent=2))
    for name,value in [('diagnostics.json',results),('metrics.json',summary),('completion.json',{**summary,'protected_files':len(before),'protected_unchanged':True})]:
        (run/name).write_text(json.dumps(value,indent=2),encoding='utf-8')
    head='<meta charset="utf-8"><style>body{background:#202329;color:white;font-family:Arial}img{max-width:100%}</style><h1>Pupil decoder — TRAIN proposals only</h1><p>Human pupil shown only for comparison; hidden points never used as coordinate target.</p>'
    (run/'index.html').write_text(head+''.join(x[1] for x in links),encoding='utf-8')
    worse=sorted([x for x in links if x[0]['delta_px'] is not None and x[0]['delta_px']>0],key=lambda x:x[0]['delta_px'],reverse=True)
    (run/'worse_cases.html').write_text(head+''.join(x[1] for x in worse),encoding='utf-8')
    (run/'REPORT.md').write_text('# Pupil local peak decoder pilot\n\n'+json.dumps(summary,indent=2)+'\n\nSame checkpoint, fixed decoder radius8 input pixels; no threshold search or training. TRAIN/pending human annotations, subject overlaps unresolved. Bootstrap by image, not subject. No independent accuracy claim. Dominant peak may still be wrong; hidden pupils retained, visibility head unchanged/unreliable. No iris-center substitution, no reflex-target influence. All regressions retained in worse_cases.html. Runtime unchanged.\n',encoding='utf-8')
    print(json.dumps(summary),flush=True)

if __name__=='__main__':main()
