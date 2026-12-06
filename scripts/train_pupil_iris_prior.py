"""Matched pupil experiment: continued CNN versus soft predicted iris prior."""
import os,json,sys,math,random,hashlib,concurrent.futures
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from app.workspace_paths import resolve_workspace_path
from scripts.retrain_pupil_iris_reviewed import digest
from scripts.hirschberg_localizer import network,localization_loss,inverse
from scripts.hirschberg_reviewed_incremental_train import crop_input,prepare,to_crop
from research.hirschberg_localization.eye_crops import to_source
from research.hirschberg_localization.pupil_iris_prior import make_model,soft_prior
from research.hirschberg_localization.iris_four_points import four_point_model,predict_four
from scripts.hirschberg_iris_geometry_stable_pilot import stable_model
from scripts.hirschberg_review100_finetune import INITIAL
from scripts.export_hirschberg_review163_steps import overlay,panel
BASE=resolve_workspace_path(ROOT/'research/hirschberg_localization/runs/pupil_iris_reviewed_20261011_v1')
IRIS=resolve_workspace_path(ROOT/'research/hirschberg_localization/runs/iris_four_reviewed_20261011_v1')
OUT=resolve_workspace_path(ROOT/'research/hirschberg_localization/runs/pupil_soft_iris_prior_20261011_v1')
def write(n,v):(OUT/n).write_text(json.dumps(v,indent=2),encoding='utf-8')
def main():
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    import torch,numpy as np
    from PIL import Image
    assert not OUT.exists(),'Refuse overwrite'
    OUT.mkdir(parents=True)
    entries=json.loads((BASE/'snapshot.json').read_text(encoding='utf-8'))
    protected=json.loads((IRIS/'protected_after.json').read_text())
    for p in IRIS.rglob('*'):
        if p.is_file():protected[str(p.relative_to(ROOT))]=digest(p)
    def hashkey(k):return k,digest(resolve_workspace_path(ROOT/k)) if (resolve_workspace_path(ROOT/k)).is_file() else None
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:protected=dict(pool.map(hashkey,protected))
    write('protected_before.json',protected)
    cfg={'seed':31415,'steps':400,'batch':8,'lr':1e-4,'size':256,'loss':'original pupil spatial CE sigma2.5 +0.1 pupil visibility CE',
         'augmentation':'brightness0.9..1.1 on RGB only','prior':'one soft Gaussian ellipse from predicted four iris extrema; zeros when prediction missing',
         'crop':'full frozen detector/CNN crop unchanged; no GT seed or masking','control':'same weights, index plan, brightness, optimizer and400steps; RGB-only input',
         'selection':'final400 only, no milestone search','initializers':{'pupil_sha256':digest(BASE/'pupil_final.pt'),'iris_four_sha256':digest(IRIS/'iris_four_final.pt')},
         'scope':'121 reviewed TRAIN/pending images; val/test/holdout excluded','metric':'paired pupil pixel and normalized by valid human horizontal iris radius',
         'independent_evaluation':False,'runtime_changed':False,'reflex_channel_not_for_use':True}
    write('config.json',cfg);write('snapshot.json',entries)
    (OUT/'PROTOCOL.md').write_text('# Fixed pupil soft iris prior experiment\n\n'+json.dumps(cfg,indent=2)+'\n\nIris geometry is model-predicted before reading pupil GT; GT only creates pupil targets and metrics. Original crop retained, all eyes with covered labels retained including hard/hidden cases; missing iris prediction gets zero prior. New channel starts with zero weights preserving initial CNN output. Train visibility for hidden pupil, no guessed coordinate. Cluster bootstrap by image (not confirmed subject), 2000 resamples seed31415. Favorable development signal only if candidate-control delta negative and CI excludes0; never a clinical/independent claim. No classifier, reflex or runtime promotion. Legacy iris visibility uncertainty remains.\n',encoding='utf-8')
    write('frozen_hashes.json',{n:digest(OUT/n) for n in ('config.json','snapshot.json','PROTOCOL.md')})
    torch.set_num_threads(4);torch.manual_seed(31415);torch.use_deterministic_algorithms(True);device='cuda' if torch.cuda.is_available() else 'cpu'
    iris=four_point_model(torch,stable_model(torch,torch.load(INITIAL,map_location='cpu',weights_only=True))).to(device)
    iris.load_state_dict(torch.load(IRIS/'iris_four_final.pt',map_location=device,weights_only=True)['state_dict']);iris.eval()
    state=torch.load(BASE/'pupil_final.pt',map_location='cpu',weights_only=True)['state_dict']
    control=network(torch,spatial_logits=True,targets=2).to(device);control.load_state_dict(state);control.eval()
    candidate=make_model(torch,state).to(device).eval()
    tensors=[];records=[];skipped=[];yy,xx=np.mgrid[:256,:256]
    # Frozen prediction pass; no GT coordinate is used for iris or ROI.
    for r in entries:
        assert not r['item'].get('holdout_source') and r['item'].get('split') not in ('val','test')
        image=Image.open(resolve_workspace_path(ROOT/r['resolved_source_path'])).convert('RGB')
        for side,e in r['eyes'].items():
            box=e.get('bbox');ann=r['review']['eyes'][side]
            if not box:skipped.append({'image_id':r['item']['image_id'],'side':side,'reason':'missing_crop'});continue
            points=predict_four(iris,image,e.get('iris_bbox'),side,torch,device)
            crop,t=crop_input(image,box,side);array,lb=prepare(crop,256);prior=soft_prior(points,t,lb,256)
            vis=ann['visibility']['pupil'];flag=('visible','occluded','not_visible').index(vis)
            target=np.zeros((1,256,256),dtype='float32')
            if vis=='visible':
                p=ann.get('pupil')
                if not p or not(box[0]<=p[0]<box[2] and box[1]<=p[1]<box[3]):
                    skipped.append({'image_id':r['item']['image_id'],'side':side,'reason':'existing_crop_misses_pupil'});continue
                x,y=to_crop(p,t);sx,sy,left,top=lb;x=x*sx+left;y=y*sy+top
                target[0]=np.exp(-((xx-x)**2+(yy-y)**2)/(2*2.5**2))
            tensors.append((torch.tensor(array),torch.tensor(prior),torch.tensor(target),torch.tensor([float(vis=='visible')]),torch.tensor(flag)))
            records.append({'image_id':r['item']['image_id'],'source_path':r['resolved_source_path'],'side':side,'bbox':box,'transform':t,'letterbox':lb,'annotation':ann,'predicted_iris':points})
    write('training_records.json',records);write('skipped_eyes.json',skipped)
    assert tensors
    with torch.no_grad():
        a=control(tensors[0][0][None].to(device))[0];b=candidate(torch.cat((tensors[0][0],tensors[0][1]),0)[None].to(device))[0]
        assert torch.allclose(a,b,atol=1e-5,rtol=1e-5)
    write('checks.json',{'initial_output_preserved':'PASS','no_holdout':'PASS','iris_prior_uses_predicted_points':'PASS'})
    def assess(model,with_prior):
        model.eval();details=[]
        for r,parts in zip(records,tensors):
            x=torch.cat((parts[0],parts[1]),0) if with_prior else parts[0]
            with torch.no_grad():heat,flags=model(x[None].to(device))
            flat=heat[0,0].argmax().item();p=inverse([flat%256,flat//256],r['letterbox']);point=to_source(p,r['transform'])
            box=r['bbox'];valid=box[0]<=point[0]<box[2] and box[1]<=point[1]<box[3]
            emitted=valid and flags[0,0].argmax().item()==0;ann=r['annotation'];error=math.dist(point,ann['pupil']) if valid and ann['visibility']['pupil']=='visible' else None
            radius=math.dist(ann['iris_left'],ann['iris_right'])/2 if ann.get('iris_scale_valid') and ann.get('iris_left') and ann.get('iris_right') else None
            details.append({'image_id':r['image_id'],'side':r['side'],'pupil':point if valid else None,'emitted_visible':emitted,'gt_visibility':ann['visibility']['pupil'],
                            'error_px':error,'error_over_iris_radius':error/radius if error is not None and radius and radius>0 else None})
        return details
    initial=assess(control,False);write('initial_fit.json',initial)
    rng=random.Random(cfg['seed']);plan=[{'indices':[rng.randrange(len(tensors)) for _ in range(cfg['batch'])],'brightness':[rng.uniform(.9,1.1) for _ in range(cfg['batch'])]} for _ in range(cfg['steps'])]
    write('index_plan.json',plan);write('index_plan_hash.json',{'sha256':digest(OUT/'index_plan.json')})
    logs={}
    for name,model,with_prior in [('control',control,False),('candidate',candidate,True)]:
        opt=torch.optim.Adam(model.parameters(),lr=cfg['lr']);losses=[]
        for step,row in enumerate(plan,1):
            model.train();parts=[torch.stack([tensors[i][j] for i in row['indices']]).to(device) for j in range(5)]
            rgb=(parts[0]*torch.tensor(row['brightness'],device=device)[:,None,None,None]).clamp(0,1)
            x=torch.cat((rgb,parts[1]),1) if with_prior else rgb;heat,flags=model(x)
            loss=localization_loss(heat[:,:1],parts[2],parts[3],torch)+.1*torch.nn.functional.cross_entropy(flags[:,0],parts[4])
            assert torch.isfinite(loss);opt.zero_grad();loss.backward();opt.step();losses.append(loss.item())
            if step%100==0:print(json.dumps({'head':name,'step':step,'total':cfg['steps'],'loss':loss.item()}),flush=True)
        torch.save({'state_dict':model.state_dict(),'size':256,'steps':400,'architecture':'pupil_soft_predicted_iris_prior_v1' if with_prior else 'pupil_rgb_matched_v1',
                    'config':cfg,'trained_targets':['pupil'],'reflex_channel_not_for_use':True,'proposal_only':True},OUT/(name+'_final.pt'))
        model.eval();model.load_state_dict(torch.load(OUT/(name+'_final.pt'),map_location=device,weights_only=True)['state_dict']);logs[name]=losses
    c=assess(control,False);p=assess(candidate,True);write('control_fit.json',c);write('candidate_fit.json',p)
    summary={}
    for metric in ('error_px','error_over_iris_radius'):
        matched=[(a[metric],b[metric],d[metric],a['image_id']) for a,b,d in zip(initial,c,p) if all(r[metric] is not None for r in (a,b,d))]
        clusters={}
        for a,b,d,key in matched:clusters.setdefault(key,[]).append(d-b)
        vals=list(clusters.values());rng=np.random.default_rng(31415)
        boots=[float(np.mean([v for i in rng.integers(0,len(vals),len(vals)) for v in vals[i]])) for _ in range(2000)]
        ci=np.percentile(boots,[2.5,97.5]).tolist();delta=float(np.mean([d-b for a,b,d,key in matched]))
        summary[metric]={'paired':len(matched),'initial_mean':float(np.mean([a for a,b,d,key in matched])),'control_mean':float(np.mean([b for a,b,d,key in matched])),
                         'candidate_mean':float(np.mean([d for a,b,d,key in matched])),'candidate_minus_control':delta,'image_cluster_ci95':ci,'favorable_TRAIN_signal':delta<0 and ci[1]<0}
    coverage={name:{'raw_valid':sum(r['pupil'] is not None for r in values),'gt_visible_emitted':sum(r['gt_visibility']=='visible' and r['emitted_visible'] for r in values),
                    'false_visible_on_hidden':sum(r['gt_visibility']!='visible' and r['emitted_visible'] for r in values)} for name,values in [('initial',initial),('control',c),('candidate',p)]}
    write('metrics.json',{'metrics':summary,'coverage':coverage});write('training.json',{'device':device,'torch':str(torch.__version__),'losses':logs})
    (OUT/'panels').mkdir();links=[]
    for r,a,b,d in zip(records,initial,c,p):
        image=Image.open(resolve_workspace_path(ROOT/r['source_path'])).convert('RGB');canvas=Image.new('RGB',(1440,235),'#202329');ann=r['annotation']
        for j,(label,pt) in enumerate((('Initial pupil',a['pupil']),('Matched continued RGB',b['pupil']),('Soft iris prior CNN',d['pupil']),('Human pupil',ann.get('pupil')))):
            pred={'pupil':pt};pts=r['predicted_iris']
            if pts:pred['iris_edges']=[pts['iris_left'],pts['iris_right']]
            canvas.paste(panel(overlay(image,r['bbox'],pred,('pupil','iris')),label,r['image_id']+' '+r['side']),(j*360,0))
        name=r['image_id']+'__'+r['side']+'.jpg';canvas.save(OUT/'panels'/name);links.append('<img loading="lazy" style="max-width:100%" src="panels/'+name+'"><br>')
    (OUT/'index.html').write_text('<meta charset="utf-8"><h2>Pupil comparison — TRAIN only</h2>'+''.join(links),encoding='utf-8')
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:after=dict(pool.map(hashkey,protected))
    write('protected_after.json',after);changed=[k for k in protected if protected[k]!=after[k]];assert not changed
    report='# Pupil soft predicted iris prior — matched TRAIN experiment\n\n'+json.dumps({'training_eyes':len(records),'missing_iris_prior':sum(r['predicted_iris'] is None for r in records),'skipped':skipped,'metrics':summary,'coverage':coverage},indent=2)+'\n\nNegative delta favors candidate. Bootstrap by image, not confirmed subject. No independent or clinical accuracy claim. Raw-location errors and emitted visibility reported separately. Iris geometry only a soft input, never a forced pupil center. Reflex channels not for use; runtime unchanged.\n'
    (OUT/'REPORT.md').write_text(report,encoding='utf-8')
    write('completion.json',{'complete':True,'training_eyes':len(records),'metrics':summary,'coverage':coverage,'protected_count':len(protected),'protected_changed':changed,'runtime_changed':False,
              'checkpoint_reload_inference':'PASS','checkpoints':{n:digest(OUT/n) for n in ('control_final.pt','candidate_final.pt')}})
    print(json.dumps({'complete':True,'metrics':summary,'protected_changed':changed}),flush=True)
if __name__=='__main__':main()
