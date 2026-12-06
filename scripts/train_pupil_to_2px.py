"""User-requested TRAIN mean target, fixed round endpoints; no runtime promotion."""
import os,json,math,sys,random,concurrent.futures,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from app.workspace_paths import resolve_workspace_path
from scripts.retrain_pupil_iris_reviewed import digest
from scripts.hirschberg_reviewed_incremental_train import crop_input,prepare,to_crop
from scripts.hirschberg_localizer import localization_loss,inverse
from research.hirschberg_localization.eye_crops import to_source
from research.hirschberg_localization.pupil_iris_prior import make_model,soft_prior
from research.hirschberg_localization.pupil_center_decoder import expected_center
from scripts.export_hirschberg_review163_steps import panel,overlay
OUT=resolve_workspace_path(ROOT/'research/hirschberg_localization/runs/pupil_target2px_20261011_v1')
START=resolve_workspace_path(ROOT/'research/hirschberg_localization/runs/pupil_translation_finetune_20261011_v2')
PRIOR=resolve_workspace_path(ROOT/'research/hirschberg_localization/runs/pupil_soft_iris_prior_20261011_v1')
BASE=resolve_workspace_path(ROOT/'research/hirschberg_localization/runs/pupil_iris_reviewed_20261011_v1')

def write(name,value):(OUT/name).write_text(json.dumps(value,indent=2),encoding='utf-8')

def main():
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    import torch,numpy as np
    from PIL import Image
    assert not OUT.exists(),'Never overwrite a run'
    OUT.mkdir();records=json.loads((START/'snapshot.json').read_text(encoding='utf-8'))
    protected=json.loads((START/'protected_after.json').read_text())
    for directory in (START,resolve_workspace_path(ROOT/'research/hirschberg_localization/runs/pupil_direct_center_20261011_v1')):
        for p in directory.rglob('*'):
            if p.is_file():protected[str(p.relative_to(ROOT))]=None
    def hashkey(k):return k,digest(resolve_workspace_path(ROOT/k)) if (resolve_workspace_path(ROOT/k)).is_file() else None
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:before=dict(pool.map(hashkey,protected))
    write('protected_before.json',before);write('snapshot.json',records)
    cfg={'seed':31415,'steps_per_round':300,'max_rounds':20,'batch':8,'lr':3e-5,'size':256,'target_mean_source_px':2.0,
         'initial_checkpoint':str((START/'control_final.pt').relative_to(ROOT)),'initial_sha256':digest(START/'control_final.pt'),
         'stop':'first final-round checkpoint with mean source pupil error <=2.0 over all179 human-visible points; otherwise final round20, no best milestone search',
         'loss':'spatial CE +0.1 visibility CE +0.1 SmoothL1 expected center input pixels beta2',
         'decoder':'global expectation excluding letterbox padding','brightness':[.9,1.1],'translation':False,'prior_dropout':False,
         'optimizer':'Adam initialized once; state maintained across rounds','data':'same242 reviewed TRAIN/pending eyes /121images; hidden pupils have no coordinate targets',
         'scope':'TRAIN mean target requested by user; no validation/test/fullface12; adaptive development with repeated TRAIN inspection; no independent accuracy claim',
         'promotion':'none; source labels, current runtime and iris/reflex/classifier unchanged'}
    write('config.json',cfg)
    (OUT/'PROTOCOL.md').write_text('# TRAIN pupil mean target2px\n\n'+json.dumps(cfg,indent=2),encoding='utf-8')
    shutil.copyfile(__file__,OUT/'training_source.py')
    write('frozen_hashes.json',{n:digest(OUT/n) for n in ('config.json','snapshot.json','PROTOCOL.md','training_source.py')})
    rng=random.Random(cfg['seed']);plan=[{'indices':[rng.randrange(len(records)) for _ in range(cfg['batch'])],
          'brightness':[rng.uniform(.9,1.1) for _ in range(cfg['batch'])]} for _ in range(cfg['steps_per_round']*cfg['max_rounds'])]
    write('index_plan.json',plan);write('index_plan_hash.json',{'sha256':digest(OUT/'index_plan.json')})
    torch.set_num_threads(4);torch.manual_seed(cfg['seed']);torch.use_deterministic_algorithms(True)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    model=make_model(torch,torch.load(BASE/'pupil_final.pt',map_location='cpu',weights_only=True)['state_dict']).to(device)
    model.load_state_dict(torch.load(START/'control_final.pt',map_location=device,weights_only=True)['state_dict'])
    tensors=[];yy,xx=np.mgrid[:256,:256]
    for r in records:
        image=Image.open(resolve_workspace_path(ROOT/r['source_path'])).convert('RGB');crop,t=crop_input(image,r['bbox'],r['side']);a,lb=prepare(crop,256)
        assert t==r['transform'] and list(lb)==r['letterbox']
        prior=soft_prior(r['predicted_iris'],t,lb,256);sx,sy,left,top=lb
        valid=(xx>=left)&(xx<left+round(crop.width*sx))&(yy>=top)&(yy<top+round(crop.height*sy))
        ann=r['annotation'];vis=ann['visibility']['pupil'];xy=[0.,0.];heat=np.zeros((1,256,256),np.float32)
        if vis=='visible':
            x,y=to_crop(ann['pupil'],t);xy=[x*sx+left,y*sy+top];heat[0]=np.exp(-((xx-xy[0])**2+(yy-xy[1])**2)/(2*2.5**2))
        tensors.append((torch.from_numpy(np.concatenate((a,prior),axis=0)),torch.tensor(heat),torch.tensor([float(vis=='visible')]),
                        torch.tensor(('visible','occluded','not_visible').index(vis)),torch.tensor(xy),torch.tensor(valid)))
    def assess():
        model.eval();out=[]
        for r,parts in zip(records,tensors):
            with torch.no_grad():
                heat,flags=model(parts[0][None].to(device));p=expected_center(heat[:,0],parts[5][None].to(device),torch)[0].cpu().tolist()
            point=to_source(inverse(p,r['letterbox']),r['transform']);box=r['bbox']
            assert all(math.isfinite(v) for v in point) and box[0]<=point[0]<box[2] and box[1]<=point[1]<box[3]
            ann=r['annotation'];error=math.dist(point,ann['pupil']) if ann['visibility']['pupil']=='visible' else None
            radius=math.dist(ann['iris_left'],ann['iris_right'])/2 if ann.get('iris_scale_valid') and ann.get('iris_left') and ann.get('iris_right') else None
            out.append({'image_id':r['image_id'],'side':r['side'],'point':point,'error_px':error,'error_over_iris_radius':error/radius if error is not None and radius else None,
                        'gt_visibility':ann['visibility']['pupil'],'predicted_visibility':('visible','occluded','not_visible')[int(flags[0,0].argmax())]})
        errors=[x['error_px'] for x in out if x['error_px'] is not None];assert len(errors)==179
        norm=[x['error_over_iris_radius'] for x in out if x['error_over_iris_radius'] is not None]
        return out,{'paired_visible':len(errors),'mean_px':float(np.mean(errors)),'median_px':float(np.median(errors)),'p95_px':float(np.percentile(errors,95)),
                    'normalized_paired':len(norm),'mean_over_iris_radius':float(np.mean(norm)),
                    'false_visible_on_hidden':sum(x['gt_visibility']!='visible' and x['predicted_visibility']=='visible' for x in out)}
    initial,metrics=assess();write('initial_fit.json',initial);history=[{'round':0,'steps':0,**metrics}]
    opt=torch.optim.Adam(model.parameters(),lr=cfg['lr']);losses=[];target=False
    for round_index in range(1,cfg['max_rounds']+1):
        for step in range((round_index-1)*300,round_index*300):
            row=plan[step];parts=[torch.stack([tensors[i][j] for i in row['indices']]).to(device) for j in range(6)]
            x=parts[0].clone();x[:,:3]=(x[:,:3]*torch.tensor(row['brightness'],device=device)[:,None,None,None]).clamp(0,1)
            model.train();heat,vis=model(x)
            loss=localization_loss(heat[:,:1],parts[1],parts[2],torch)+.1*torch.nn.functional.cross_entropy(vis[:,0],parts[3])
            center=expected_center(heat[:,0],parts[5],torch);raw=torch.nn.functional.smooth_l1_loss(center,parts[4],beta=2,reduction='none').mean(1)
            loss+=.1*(raw*parts[2][:,0]).sum()/parts[2].sum().clamp(min=1)
            assert torch.isfinite(loss);opt.zero_grad();loss.backward();opt.step();losses.append(loss.item())
            if (step+1)%100==0:print(json.dumps({'round':round_index,'steps':step+1,'loss':loss.item()}),flush=True)
        fit,metrics=assess();name=f'round{round_index:02d}_final.pt'
        torch.save({'state_dict':model.state_dict(),'optimizer_state_dict':opt.state_dict(),'size':256,'decoder':'expected_center','trained_targets':['pupil'],
                    'proposal_only':True,'reflex_channel_not_for_use':True,'round':round_index,'steps':round_index*300,'config':cfg},OUT/name)
        write(f'round{round_index:02d}_fit.json',fit);history.append({'round':round_index,'steps':round_index*300,'checkpoint':name,**metrics});write('history.json',history)
        print(json.dumps({'round_complete':round_index,**metrics}),flush=True)
        if metrics['mean_px']<=cfg['target_mean_source_px']:target=True;break
    checkpoint=OUT/name;model.load_state_dict(torch.load(checkpoint,map_location=device,weights_only=True)['state_dict'])
    reloaded,reload_metrics=assess();assert abs(reload_metrics['mean_px']-metrics['mean_px'])<1e-7
    write('final_fit.json',reloaded);write('training.json',{'device':device,'torch':str(torch.__version__),'losses':losses})
    clusters={}
    for a,b in zip(initial,reloaded):
        if a['error_px'] is not None:clusters.setdefault(a['image_id'],[]).append(b['error_px']-a['error_px'])
    groups=list(clusters.values());rng_np=np.random.default_rng(31415)
    boots=[np.mean([v for i in rng_np.integers(0,len(groups),len(groups)) for v in groups[i]]) for _ in range(2000)]
    comparison={'delta_mean_px':metrics['mean_px']-history[0]['mean_px'],'image_cluster_ci95':np.percentile(boots,[2.5,97.5]).tolist(),'cluster_warning':'image clusters, subject overlap unresolved; TRAIN stopping target, not independent evidence'}
    write('comparison.json',comparison)
    (OUT/'panels').mkdir();links=[];worse=[]
    for r,a,b in zip(records,initial,reloaded):
        image=Image.open(resolve_workspace_path(ROOT/r['source_path'])).convert('RGB');canvas=Image.new('RGB',(1080,235),'#202329');visible=r['annotation']['visibility']['pupil']=='visible'
        for j,(label,p) in enumerate([('Initial mean2.350px',a['point']),('Final TRAIN target proposal',b['point']),('Saved human pupil' if visible else 'Hidden: no GT point',r['annotation'].get('pupil') if visible else None)]):
            canvas.paste(panel(overlay(image,r['bbox'],{'pupil':p},('pupil',)),label,r['image_id']+' '+r['side']),(j*360,0))
        panelname=r['image_id']+'__'+r['side']+'.jpg';canvas.save(OUT/'panels'/panelname)
        delta=b['error_px']-a['error_px'] if visible else None
        text='<p>'+r['image_id']+' '+r['side']+' delta px '+str(delta)+'</p><img loading="lazy" style="max-width:100%" src="panels/'+panelname+'">';links.append(text)
        if delta is not None and delta>0:worse.append((delta,text))
    header='<meta charset="utf-8"><style>body{background:#202329;color:white;font:16px Arial}a{color:cyan}</style><h1>Pupil TRAIN mean target2px</h1><p>TRAIN only, not independent accuracy. Runtime unchanged.</p><a href="REPORT.md">REPORT</a> | <a href="worse_cases.html">Worse cases</a>'
    (OUT/'index.html').write_text(header+''.join(links),encoding='utf-8');(OUT/'worse_cases.html').write_text(header+''.join(v for _,v in sorted(worse,reverse=True)),encoding='utf-8')
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:after=dict(pool.map(hashkey,before))
    write('protected_after.json',after);changed=[k for k in before if before[k]!=after[k]];assert not changed
    report='# Pupil TRAIN mean target2px\n\n'+json.dumps({'target_reached':target,'history':history,'comparison':comparison},indent=2)
    report+='\n\nStopping rule fixed before training: first round endpoint with mean<=2px on all179 visible points, never drop hard cases or change labels. Same242 eyes,121 reviewed TRAIN/pending photos. No validation/test/fullface12. User-authorized repeated TRAIN development; cannot infer real-image accuracy, diagnosis or generalization from crossing this target. Iris radius is not a pupil coordinate target. Visibility unreliable: hidden-point results retained in coverage. All regressions retained in gallery. Original labels, images, old checkpoints/reports protected. No runtime promotion.\n'
    (OUT/'REPORT.md').write_text(report,encoding='utf-8')
    write('completion.json',{'complete':True,'target_reached':target,'checkpoint':name,'checkpoint_sha256':digest(checkpoint),'rounds':round_index,'steps':round_index*300,'metrics':metrics,
                            'initial_metrics':history[0],'comparison':comparison,'protected_count':len(before),'protected_changed':changed,'runtime_changed':False,'checkpoint_reload':'PASS','worse_eyes':len(worse)})
    print(json.dumps({'complete':True,'target_reached':target,'checkpoint':name,'metrics':metrics,'protected_changed':changed}),flush=True)

if __name__=='__main__':main()
