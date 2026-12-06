"""Fixed matched pupil translation fine-tune; TRAIN-only and no promotion."""
import os,json,math,sys,random,hashlib,concurrent.futures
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
PRIOR=resolve_workspace_path(ROOT/'research/hirschberg_localization/runs/pupil_soft_iris_prior_20261011_v1')
BASE=resolve_workspace_path(ROOT/'research/hirschberg_localization/runs/pupil_iris_reviewed_20261011_v1')
CURRENT=resolve_workspace_path(ROOT/'research/hirschberg_localization/runs/pupil_translation_finetune_20261011_v1')
OUT=resolve_workspace_path(ROOT/'research/hirschberg_localization/runs/pupil_translation_finetune_20261011_v2')
def write(n,v):(OUT/n).write_text(json.dumps(v,indent=2),encoding='utf-8')
def main():
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    import torch,numpy as np
    from PIL import Image
    assert not OUT.exists(),'Never overwrite'
    OUT.mkdir(parents=True)
    records=json.loads((PRIOR/'training_records.json').read_text(encoding='utf-8'))
    protected=json.loads((PRIOR/'protected_after.json').read_text())
    for folder in (PRIOR,CURRENT,resolve_workspace_path(ROOT/'reports/test_result_clear_images_20261010_strict')):
        for p in folder.rglob('*'):
            if p.is_file():protected[str(p.relative_to(ROOT))]=None
    def hashkey(k):return k,digest(resolve_workspace_path(ROOT/k)) if (resolve_workspace_path(ROOT/k)).is_file() else None
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:before=dict(pool.map(hashkey,protected))
    write('protected_before.json',before);write('snapshot.json',records)
    cfg={'seed':31415,'steps':300,'batch':8,'lr':3e-5,'size':256,'initial_checkpoint':str((CURRENT/'control_final.pt').relative_to(ROOT)),
         'initial_sha256':digest(CURRENT/'control_final.pt'),'same_frozen_predicted_iris_prior':True,'same_full_crop':True,'brightness':[.9,1.1],
         'control_loss':'pupil spatial CE +0.1 visibility CE +0.1 SmoothL1(expected_center, human_center), beta2','candidate_loss':'same loss; jointly translate RGB/prior/heatmap/coordinates/contentmask by integer dx,dy in [-4,4] input pixels','translation_limit_input_px':4,'prior_dropout_probability':0.0,'initial_selection_note':'previous translation pilot control selected after TRAIN review and user request; repeated development on same121 images, no independent model selection claim',
         'candidate_decoder':'global spatial expectation excluding only letterbox padding','selection':'final300, no milestone/tuning',
         'primary':'paired source pupil px, candidate expectation versus matched control expectation; secondary normalized iris radius and all decoder combinations',
         'scope':'same121 reviewed train/pending images, no val/test/holdout','bootstrap':'2000 image-cluster samples seed31415, not confirmed subject',
         'decision':'favorable TRAIN signal if mean delta negative and CI95 upper<0; no runtime promotion','reflex_channel_not_for_use':True}
    write('config.json',cfg)
    (OUT/'PROTOCOL.md').write_text('# Fixed translation pupil pilot\n\n'+json.dumps(cfg,indent=2)+'\n\nInitialize previous translation pilot control, fixed300 matched steps. Same121 reviewed TRAIN/pending images and repeated index plan; repeated development can overfit, no independent validation claim. Candidate translates image and prior and targets together using dx,dy independently uniform integers -4..4 at input256, without wraparound; brightness/index plan matched with control. No forced iris/pupil agreement. Both use current expectation decoder and direct center loss. Evaluate original input once at final300; no tuning of translation magnitude or learning rate after results. Predict pupil using human pupil center only. Iris is a frozen soft cue, no enforced agreement with iris center. Expectation can average multiple peaks; retain argmax comparison and worst regressions. Hidden pupils have no coordinate target. Visibility failure of prior is reported again; never equate valid coordinates to correct anatomy. Development TRAIN only; no independent validation or clinical claim. New checkpoint and reports only, previous outputs protected.\n',encoding='utf-8')
    write('frozen_hashes.json',{n:digest(OUT/n) for n in ('config.json','snapshot.json','PROTOCOL.md')})
    torch.set_num_threads(4);torch.manual_seed(31415);torch.use_deterministic_algorithms(True);device='cuda' if torch.cuda.is_available() else 'cpu'
    original_state=torch.load(BASE/'pupil_final.pt',map_location='cpu',weights_only=True)['state_dict'];state=torch.load(CURRENT/'control_final.pt',map_location='cpu',weights_only=True)['state_dict']
    models={}
    for name in ('control','candidate'):
        m=make_model(torch,original_state).to(device);m.load_state_dict(state);models[name]=m.eval()
    yy,xx=np.mgrid[:256,:256];tensors=[]
    for r in records:
        image=Image.open(resolve_workspace_path(ROOT/r['source_path'])).convert('RGB');crop,t=crop_input(image,r['bbox'],r['side']);a,lb=prepare(crop,256)
        assert t==r['transform'] and list(lb)==r['letterbox']
        prior=soft_prior(r['predicted_iris'],t,lb,256);sx,sy,left,top=lb
        valid=(xx>=left)&(xx<left+round(crop.width*sx))&(yy>=top)&(yy<top+round(crop.height*sy))
        ann=r['annotation'];vis=ann['visibility']['pupil'];flag=('visible','occluded','not_visible').index(vis)
        target=np.zeros((1,256,256),dtype='float32');xy=[0.,0.]
        if vis=='visible':
            x,y=to_crop(ann['pupil'],t);xy=[x*sx+left,y*sy+top];target[0]=np.exp(-((xx-xy[0])**2+(yy-xy[1])**2)/(2*2.5**2))
        tensors.append((torch.tensor(np.concatenate((a,prior),axis=0)),torch.tensor(target),torch.tensor([float(vis=='visible')]),torch.tensor(flag),torch.tensor(xy,dtype=torch.float32),torch.tensor(valid)))
    def assess(model):
        model.eval();result=[]
        for r,parts in zip(records,tensors):
            with torch.no_grad():
                heat,vis=model(parts[0][None].to(device));center=expected_center(heat[:,0],parts[5][None].to(device),torch)[0].cpu().tolist()
            flat=heat[0,0].argmax().item();points={'argmax':to_source(inverse([flat%256,flat//256],r['letterbox']),r['transform']),
                                               'expectation':to_source(inverse(center,r['letterbox']),r['transform'])}
            ann=r['annotation'];errors={};norm={};box=r['bbox']
            radius=math.dist(ann['iris_left'],ann['iris_right'])/2 if ann.get('iris_scale_valid') and ann.get('iris_left') and ann.get('iris_right') else None
            for k,p in points.items():
                valid=box[0]<=p[0]<box[2] and box[1]<=p[1]<box[3]
                if not valid:points[k]=None
                error=math.dist(p,ann['pupil']) if valid and ann['visibility']['pupil']=='visible' else None
                errors[k]=error;norm[k]=error/radius if error is not None and radius and radius>0 else None
            result.append({'image_id':r['image_id'],'side':r['side'],'points':points,'error_px':errors,'error_over_iris_radius':norm,
                           'predicted_visibility':('visible','occluded','not_visible')[int(vis[0,0].argmax())],'gt_visibility':ann['visibility']['pupil']})
        return result
    initial=assess(models['control']);write('initial_fit.json',initial)
    rng=random.Random(cfg['seed']);plan=[{'indices':[rng.randrange(len(tensors)) for _ in range(cfg['batch'])],'brightness':[rng.uniform(.9,1.1) for _ in range(cfg['batch'])],'translation':[[rng.randint(-4,4),rng.randint(-4,4)] for _ in range(cfg['batch'])]} for _ in range(cfg['steps'])]
    write('index_plan.json',plan);write('index_plan_hash.json',{'sha256':digest(OUT/'index_plan.json')})
    logs={}
    for name,model in models.items():
        opt=torch.optim.Adam(model.parameters(),lr=cfg['lr']);losses=[]
        for step,row in enumerate(plan,1):
            model.train();parts=[torch.stack([tensors[i][j] for i in row['indices']]).to(device) for j in range(6)]
            if name=='candidate':
                from research.hirschberg_localization.pupil_translation import translate_batch
                parts=translate_batch(parts,row['translation'],torch)
            x=parts[0].clone();x[:,:3]=(x[:,:3]*torch.tensor(row['brightness'],device=device)[:,None,None,None]).clamp(0,1)
            heat,vis=model(x);loss=localization_loss(heat[:,:1],parts[1],parts[2],torch)+.1*torch.nn.functional.cross_entropy(vis[:,0],parts[3])
            if True:
                center=expected_center(heat[:,0],parts[5],torch)
                raw=torch.nn.functional.smooth_l1_loss(center,parts[4],beta=2,reduction='none').mean(1)
                loss=loss+.1*(raw*parts[2][:,0]).sum()/parts[2].sum().clamp(min=1)
            assert torch.isfinite(loss);opt.zero_grad();loss.backward();opt.step();losses.append(loss.item())
            if step%100==0:print(json.dumps({'head':name,'step':step,'total':300,'loss':loss.item()}),flush=True)
        torch.save({'state_dict':model.state_dict(),'architecture':'pupil_soft_iris_prior_v1','decoder':'expected_center','size':256,'steps':300,
                    'trained_targets':['pupil'],'reflex_channel_not_for_use':True,'proposal_only':True,'config':cfg},OUT/(name+'_final.pt'))
        model.eval();model.load_state_dict(torch.load(OUT/(name+'_final.pt'),map_location=device,weights_only=True)['state_dict']);logs[name]=losses
    control=assess(models['control']);candidate=assess(models['candidate']);write('control_fit.json',control);write('candidate_fit.json',candidate)
    summaries={}
    for metric in ('error_px','error_over_iris_radius'):
        paired=[(a,b,c) for a,b,c in zip(initial,control,candidate) if all(r[metric][d] is not None for r in (a,b,c) for d in ('argmax','expectation'))]
        clusters={}
        for a,b,c in paired:clusters.setdefault(c['image_id'],[]).append(c[metric]['expectation']-b[metric]['expectation'])
        vals=list(clusters.values());rng=np.random.default_rng(31415);boots=[float(np.mean([v for i in rng.integers(0,len(vals),len(vals)) for v in vals[i]])) for _ in range(2000)]
        ci=np.percentile(boots,[2.5,97.5]).tolist();delta=float(np.mean([c[metric]['expectation']-b[metric]['expectation'] for a,b,c in paired]))
        summaries[metric]={'paired':len(paired),'initial_argmax':float(np.mean([a[metric]['argmax'] for a,b,c in paired])),
            'initial_expectation':float(np.mean([a[metric]['expectation'] for a,b,c in paired])),
            'control_argmax':float(np.mean([b[metric]['argmax'] for a,b,c in paired])),'control_expectation':float(np.mean([b[metric]['expectation'] for a,b,c in paired])),
            'candidate_argmax':float(np.mean([c[metric]['argmax'] for a,b,c in paired])),'candidate_expectation':float(np.mean([c[metric]['expectation'] for a,b,c in paired])),
            'primary_delta':delta,'image_cluster_ci95':ci,'favorable_TRAIN_signal':delta<0 and ci[1]<0}
    coverage={name:{'valid_argmax':sum(r['points']['argmax'] is not None for r in values),'valid_expectation':sum(r['points']['expectation'] is not None for r in values),
                   'visible_emitted_on_visible':sum(r['gt_visibility']=='visible' and r['predicted_visibility']=='visible' for r in values),
                   'false_visible_on_hidden':sum(r['gt_visibility']!='visible' and r['predicted_visibility']=='visible' for r in values)} for name,values in [('initial',initial),('control',control),('candidate',candidate)]}
    write('metrics.json',{'metrics':summaries,'coverage':coverage});write('training.json',{'device':device,'torch':str(torch.__version__),'losses':logs})
    worse=[{'image_id':c['image_id'],'side':c['side'],'delta_px':c['error_px']['expectation']-b['error_px']['expectation']} for b,c in zip(control,candidate) if b['error_px']['argmax'] is not None and c['error_px']['expectation'] is not None and c['error_px']['expectation']>b['error_px']['expectation']]
    write('worse_cases.json',sorted(worse,key=lambda r:r['delta_px'],reverse=True))
    (OUT/'panels').mkdir();links=[]
    for r,a,b,c in zip(records,initial,control,candidate):
        image=Image.open(resolve_workspace_path(ROOT/r['source_path'])).convert('RGB');canvas=Image.new('RGB',(1440,235),'#202329')
        for j,(label,p) in enumerate((('Initial expectation',a['points']['expectation']),('Matched control expectation',b['points']['expectation']),('Translation candidate expectation',c['points']['expectation']),('Saved human pupil',r['annotation'].get('pupil')))):
            canvas.paste(panel(overlay(image,r['bbox'],{'pupil':p},('pupil',)),label,r['image_id']+' '+r['side']),(j*360,0))
        name=r['image_id']+'__'+r['side']+'.jpg';canvas.save(OUT/'panels'/name);links.append('<img loading="lazy" style="max-width:100%" src="panels/'+name+'"><br>')
    (OUT/'index.html').write_text('<meta charset="utf-8"><h2>Pupil translation fine-tune — TRAIN development</h2>'+''.join(links),encoding='utf-8')
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:after=dict(pool.map(hashkey,before))
    write('protected_after.json',after);changed=[k for k in before if before[k]!=after[k]];assert not changed
    (OUT/'REPORT.md').write_text('# Translation pupil pilot\n\n'+json.dumps({'metrics':summaries,'coverage':coverage},indent=2)+'\n\nTRAIN development only, matched300step control. Primary decoder was frozen before training, not selected from results. Expectation can average modes; worst cases retained. Pupil distinct from iris center. No visibility/clinical validation claim. No runtime promotion.\n',encoding='utf-8')
    write('completion.json',{'complete':True,'training_eyes':len(records),'metrics':summaries,'coverage':coverage,'protected_count':len(before),'protected_changed':changed,'runtime_changed':False,
                            'checkpoint_reload_inference':'PASS','checkpoints':{n:digest(OUT/n) for n in ('control_final.pt','candidate_final.pt')}})
    print(json.dumps({'complete':True,'metrics':summaries,'coverage':coverage,'protected_changed':changed}),flush=True)
if __name__=='__main__':main()
