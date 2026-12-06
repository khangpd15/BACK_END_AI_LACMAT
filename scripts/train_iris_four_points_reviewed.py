"""Fixed TRAIN-only four-iris-point fine-tune from existing human reviews."""
import os,json,sys,math,random,hashlib,concurrent.futures
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from app.workspace_paths import resolve_workspace_path
from scripts.retrain_pupil_iris_reviewed import digest
from scripts.hirschberg_reviewed_incremental_train import crop_input,prepare,to_crop
from scripts.hirschberg_review100_finetune import INITIAL
from scripts.hirschberg_iris_geometry_stable_pilot import stable_model
from scripts.hirschberg_iris_geometry_pilot import predict_geometry
from research.hirschberg_localization.iris_four_points import four_point_model,predict_four
from scripts.export_hirschberg_review163_steps import panel
PRIOR=resolve_workspace_path(ROOT/'research/hirschberg_localization/runs/pupil_iris_reviewed_20261011_v1')
OUT=resolve_workspace_path(ROOT/'research/hirschberg_localization/runs/iris_four_reviewed_20261011_v1')
KEYS=('iris_left','iris_right','iris_top','iris_bottom')
def write(n,v):(OUT/n).write_text(json.dumps(v,indent=2),encoding='utf-8')
def main():
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    import torch,numpy as np
    from PIL import Image,ImageDraw
    assert not OUT.exists(),'Refuse overwrite'
    OUT.mkdir(parents=True)
    entries=json.loads((PRIOR/'snapshot.json').read_text(encoding='utf-8'))
    reviews={r['image_id']:r for r in [json.loads(l) for l in (resolve_workspace_path(ROOT/'data/reviews/hirschberg_review_all_v1/reviews.jsonl')).read_text(encoding='utf-8').splitlines() if l.strip()]}
    for r in entries:r['review']=reviews[r['item']['image_id']]
    before_map=json.loads((PRIOR/'protected_after.json').read_text())
    for p in PRIOR.rglob('*'):
        if p.is_file():before_map[str(p.relative_to(ROOT))]=digest(p)
    def hashkey(k):return k,digest(resolve_workspace_path(ROOT/k)) if (resolve_workspace_path(ROOT/k)).is_file() else None
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:protected=dict(pool.map(hashkey,before_map))
    write('protected_before.json',protected)
    examples=[];exclusions=[]
    for r in entries:
        assert not r['item'].get('holdout_source') and r['item'].get('split') not in ('val','test')
        for side,e in r['eyes'].items():
            a=r['review']['eyes'][side];box=e.get('iris_bbox');pts=[a.get(k) for k in KEYS];reason=None
            if not a.get('iris_scale_valid'):reason='horizontal_scale_not_confirmed'
            elif not all(pts):reason='missing_iris_point'
            elif not box:reason='missing_frozen_ROI'
            elif any(not all(isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v) for v in p) or not(box[0]<=p[0]<box[2] and box[1]<=p[1]<box[3]) for p in pts):reason='point_outside_frozen_crop_or_invalid'
            elif not(pts[0][0]<pts[1][0] and pts[2][1]<pts[3][1]):reason='extrema_order_invalid'
            if reason:exclusions.append({'image_id':r['item']['image_id'],'side':side,'reason':reason});continue
            examples.append({'image_id':r['item']['image_id'],'side':side,'source_path':r['resolved_source_path'],'bbox':box,'points':dict(zip(KEYS,pts))})
    assert examples
    write('snapshot.json',examples);write('excluded_eyes.json',exclusions)
    cfg={'seed':31415,'steps':600,'batch':16,'lr':1e-4,'size':192,'loss':'SmoothL1 beta0.05 eight normalized coordinates',
         'augmentation':'brightness0.9..1.1 only','target_order':KEYS,'training_eyes':len(examples),'source_images':len(entries),
         'initializer_sha256':digest(PRIOR/'iris_final.pt'),'crop':'unchanged frozen detector/CNN ROI, no GT crop seed','selection':'final600 only',
         'labels':'existing reviewed four points, owner confirms previously annotated; per-point visibility absent in legacy records',
         'independent_evaluation':False,'pupil_reflex_classifier_unchanged':True}
    write('config.json',cfg)
    (OUT/'PROTOCOL.md').write_text('# Fixed four iris points pilot\n\nTrain only existing reviewed labels with four finite source/crop-valid extrema and valid horizontal scale. No new labels fabricated, no crop expansion using GT, no val/test/holdout. Transfer existing horizontal model; extend final head from4 to8 geometry parameters for vertical pair. Preserve left/right semantics under mirror preprocessing. Last600 only, seed31415, no milestone search. Legacy per-point visibility absent: do not claim top/bottom are all visible or segmentation ground truth; review exposure exists. Metrics TRAIN only, identity overlap unresolved. Pupil/reflex stay separate; no runtime promotion or classifier changes. Report omitted eyes and prediction misses, never delete difficult sources.\n',encoding='utf-8')
    write('frozen_hashes.json',{n:digest(OUT/n) for n in ('snapshot.json','config.json','PROTOCOL.md')})
    torch.set_num_threads(4);torch.manual_seed(31415);torch.use_deterministic_algorithms(True);device='cuda' if torch.cuda.is_available() else 'cpu'
    old=stable_model(torch,torch.load(INITIAL,map_location='cpu',weights_only=True))
    old.load_state_dict(torch.load(PRIOR/'iris_final.pt',map_location='cpu',weights_only=True)['state_dict'])
    import copy
    model=four_point_model(torch,copy.deepcopy(old)).to(device);old=old.to(device).eval()
    tensors=[]
    for r in examples:
        image=Image.open(resolve_workspace_path(ROOT/r['source_path'])).convert('RGB');crop,t=crop_input(image,r['bbox'],r['side']);array,(sx,sy,left,top)=prepare(crop,192)
        pts=[to_crop(r['points'][k],t) for k in KEYS];pts=sorted(pts[:2],key=lambda p:p[0])+sorted(pts[2:],key=lambda p:p[1])
        tensors.append((torch.tensor(array),torch.tensor([v for x,y in pts for v in ((x*sx+left)/192,(y*sy+top)/192)],dtype=torch.float32)))
    def assess():
        model.eval();details=[]
        for r in examples:
            image=Image.open(resolve_workspace_path(ROOT/r['source_path'])).convert('RGB');p=predict_four(model,image,r['bbox'],r['side'],torch,device)
            edges=predict_geometry(old,image,{'bbox':r['bbox']},r['side'],torch,device)
            baseline=None
            if edges:
                center=np.mean(edges,axis=0);radius=math.dist(*edges)/2
                baseline=dict(zip(KEYS,edges+[[center[0],center[1]-radius],[center[0],center[1]+radius]]))
            details.append({'image_id':r['image_id'],'side':r['side'],'prediction':p,'old_circle_reference':baseline,
                            'errors_px':{k:math.dist(p[k],r['points'][k]) for k in KEYS} if p else None,
                            'old_errors_px':{k:math.dist(baseline[k],r['points'][k]) for k in KEYS} if baseline else None})
        return details
    initial=assess();write('initial_fit.json',initial)
    rng=random.Random(cfg['seed']);plan=[{'indices':[rng.randrange(len(tensors)) for _ in range(cfg['batch'])],'brightness':[rng.uniform(.9,1.1) for _ in range(cfg['batch'])]} for _ in range(cfg['steps'])]
    write('index_plan.json',plan);write('index_plan_hash.json',{'sha256':digest(OUT/'index_plan.json')})
    opt=torch.optim.Adam([p for p in model.parameters() if p.requires_grad],lr=cfg['lr']);losses=[]
    for step,row in enumerate(plan,1):
        model.train();x=torch.stack([tensors[i][0] for i in row['indices']]).to(device);target=torch.stack([tensors[i][1] for i in row['indices']]).to(device)
        x=(x*torch.tensor(row['brightness'],device=device)[:,None,None,None]).clamp(0,1)
        loss=torch.nn.functional.smooth_l1_loss(model(x),target,beta=.05);assert torch.isfinite(loss)
        opt.zero_grad();loss.backward();opt.step();losses.append(loss.item())
        if step%100==0:print(json.dumps({'step':step,'total':cfg['steps'],'loss':loss.item()}),flush=True)
    torch.save({'state_dict':model.state_dict(),'size':192,'steps':600,'architecture':'iris_four_extrema_groupnorm_v1','target_order':list(KEYS),
                'config':cfg,'proposal_only':True,'snapshot_sha256':digest(OUT/'snapshot.json')},OUT/'iris_four_final.pt')
    model.load_state_dict(torch.load(OUT/'iris_four_final.pt',map_location=device,weights_only=True)['state_dict']);model.eval()
    final=assess();write('final_fit.json',final);write('training.json',{'device':device,'torch':str(torch.__version__),'losses':losses})
    summary={}
    for k in KEYS:
        paired=[(a['errors_px'][k],b['errors_px'][k]) for a,b in zip(initial,final) if a['errors_px'] and b['errors_px']]
        oldpairs=[(r['old_errors_px'][k],r['errors_px'][k]) for r in final if r['old_errors_px'] and r['errors_px']]
        summary[k]={'paired_initial_final':len(paired),'initial_four_px':float(np.mean([a for a,b in paired])) if paired else None,'final_four_px':float(np.mean([b for a,b in paired])) if paired else None,
                    'paired_old_final':len(oldpairs),'old_horizontal_or_DERIVED_circle_px':float(np.mean([a for a,b in oldpairs])) if oldpairs else None,'final_px_on_old_paired':float(np.mean([b for a,b in oldpairs])) if oldpairs else None}
    write('metrics.json',summary)
    (OUT/'panels').mkdir();links=[]
    for r,f in zip(examples,final):
        image=Image.open(resolve_workspace_path(ROOT/r['source_path'])).convert('RGB');box=r['bbox'];canvas=Image.new('RGB',(1080,235),'#202329')
        for j,(label,points) in enumerate((('Old two edges + DERIVED circle',f['old_circle_reference']),('New FOUR point CNN',f['prediction']),('Saved human review',r['points']))):
            crop=image.crop(box);d=ImageDraw.Draw(crop)
            if points:
                order=['iris_left','iris_top','iris_right','iris_bottom'];local=[(points[k][0]-box[0],points[k][1]-box[1]) for k in order]
                d.line(local+[local[0]],fill='#459bff',width=2)
                for k in KEYS:
                    x,y=points[k][0]-box[0],points[k][1]-box[1];d.ellipse((x-3,y-3,x+3,y+3),outline='#ffdc55',width=2)
            canvas.paste(panel(crop,label,r['image_id']+' '+r['side']),(j*360,0))
        name=r['image_id']+'__'+r['side']+'.jpg';canvas.save(OUT/'panels'/name);links.append('<img loading="lazy" src="panels/'+name+'"><br>')
    (OUT/'index.html').write_text('<meta charset="utf-8"><h2>Four iris points — TRAIN only, not segmentation</h2>'+''.join(links),encoding='utf-8')
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:after=dict(pool.map(hashkey,protected))
    write('protected_after.json',after);changed=[k for k in protected if protected[k]!=after[k]];assert not changed
    report='# Four iris point training — TRAIN FIT ONLY\n\n'+json.dumps({'images':len({r['image_id'] for r in examples}),'training_eyes':len(examples),'excluded_eyes':len(exclusions),'metrics':summary,'initial_valid':sum(bool(r['prediction']) for r in initial),'final_valid':sum(bool(r['prediction']) for r in final)},indent=2)+'\n\nOld top/bottom are DERIVED circle points, not predictions or human labels. Four extrema do not constitute segmentation. Legacy visibility per iris point is absent; occlusion uncertainty remains. Pupil, reflex and runtime unchanged. No claim of improved pupil or independent accuracy. Sources and old labels unchanged.\n'
    (OUT/'REPORT.md').write_text(report,encoding='utf-8')
    write('completion.json',{'complete':True,'training_eyes':len(examples),'training_images':len({r['image_id'] for r in examples}),'metrics':summary,'checkpoint_sha256':digest(OUT/'iris_four_final.pt'),
          'protected_count':len(protected),'protected_changed':changed,'reload_inference':'PASS','runtime_changed':False,'independent_evaluation':False})
    print(json.dumps({'complete':True,'metrics':summary,'protected_changed':changed}),flush=True)
if __name__=='__main__':main()
