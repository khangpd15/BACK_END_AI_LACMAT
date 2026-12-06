"""Fixed reviewed-data pupil-only and iris fine-tune; no runtime promotion."""
import os,json,sys,random,math,hashlib,concurrent.futures
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from app.workspace_paths import resolve_workspace_path
from scripts.hirschberg_crop256_review_pilot import build_tensors,assess,crop_input,prepare,to_crop
from scripts.hirschberg_localizer import network,localization_loss
from scripts.hirschberg_iris_geometry_stable_pilot import stable_model
from scripts.hirschberg_review100_finetune import INITIAL
from scripts.export_hirschberg_review163_steps import decode,overlay,panel
from scripts.hirschberg_iris_geometry_pilot import predict_geometry
RUN=resolve_workspace_path(ROOT/'research/hirschberg_localization/runs/crop256_human_review_20261010_v1')
OUT=resolve_workspace_path(ROOT/'research/hirschberg_localization/runs/pupil_iris_reviewed_20261011_v1')
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def write(name,obj): (OUT/name).write_text(json.dumps(obj,indent=2),encoding='utf-8')
def main():
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    import torch,numpy as np
    from PIL import Image
    assert not OUT.exists(),'Refuse overwrite'
    OUT.mkdir(parents=True)
    rows=json.loads((RUN/'snapshot.json').read_text(encoding='utf-8'))
    latest={r['image_id']:r for r in [json.loads(l) for l in (resolve_workspace_path(ROOT/'data/reviews/hirschberg_review_all_v1/reviews.jsonl')).read_text(encoding='utf-8').splitlines() if l.strip()]}
    entries=[]
    for r in rows:
        review=latest.get(r['item']['image_id'])
        if review and review.get('decision')=='reviewed' and not r['item'].get('holdout_source') and r['item'].get('split') not in ('val','test'):
            r['review']=review;entries.append(r)
    config=json.loads((RUN/'config.json').read_text());iris_path=resolve_workspace_path(ROOT/config['iris_checkpoint'])
    baseline=json.loads((resolve_workspace_path(ROOT/'research/hirschberg_localization/runs/real_page_fusion_integration_20261011_v1/protected_after.json')).read_text())
    baseline['hirschberg_review_all_v1/reviews.jsonl']=digest(resolve_workspace_path(ROOT/'data/reviews/hirschberg_review_all_v1/reviews.jsonl'))
    def hashkey(k):return k,digest(resolve_workspace_path(ROOT/k)) if (resolve_workspace_path(ROOT/k)).is_file() else None
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:before=dict(pool.map(hashkey,baseline))
    write('protected_before.json',before);write('snapshot.json',entries)
    cfg={'seed':31415,'images':len(entries),'pupil':{'size':256,'steps':400,'batch':8,'lr':1e-4,'loss':'original spatial CE sigma2.5 pupil only +0.1 pupil visibility CE'},
         'iris':{'size':192,'steps':600,'batch':16,'lr':1e-4,'loss':'SmoothL1 beta0.05 on horizontal iris endpoints'},
         'augmentation':'brightness uniform0.9..1.1 only','crop':'existing frozen detector/CNN ROI; no GT crop seed','selection':'final step only',
         'initializers':{str(RUN/'final.pt'):digest(RUN/'final.pt'),str(iris_path):digest(iris_path)},'runtime_changed':False,'reflex_training':False,
         'subject_overlap_unresolved':True,'independent_evaluation':False,'exclusions':'val/test and all holdout sources'}
    write('config.json',cfg)
    (OUT/'PROTOCOL.md').write_text('# Fixed pupil / iris fine-tune\n\nOnly reviewed train/pending images. Pupil and iris losses separate. The pupil checkpoint has two output channels for architecture compatibility, but ONLY pupil is trained/usable; reflex must remain the old model. No classifier changes or runtime promotion. Iris requires valid human scale and two source/crop-valid endpoints. Missing/occluded pupil never gets a guessed center. Final400 pupil and final600 iris only; no best milestone or hyperparameter selection. Metrics are TRAIN fit only; identities unresolved. Preserve original data, labels, checkpoints and old reports.\n',encoding='utf-8')
    frozen={n:digest(OUT/n) for n in ('snapshot.json','config.json','PROTOCOL.md')};write('frozen_hashes.json',frozen)
    torch.set_num_threads(4);torch.manual_seed(31415);torch.use_deterministic_algorithms(True)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    pr=network(torch,spatial_logits=True,targets=2).to(device)
    pr.load_state_dict(torch.load(RUN/'final.pt',map_location=device,weights_only=True)['state_dict']);pr.eval()
    iris=stable_model(torch,torch.load(INITIAL,map_location='cpu',weights_only=True)).to(device)
    iris.load_state_dict(torch.load(iris_path,map_location=device,weights_only=True)['state_dict']);iris.eval()
    pt,qc=build_tensors(entries,256,torch)
    it=[];iris_qc={'valid':0,'excluded':0}
    for r in entries:
        image=Image.open(resolve_workspace_path(ROOT/r['resolved_source_path'])).convert('RGB')
        for side,e in r['eyes'].items():
            a=r['review']['eyes'][side];box=e.get('iris_bbox');points=[a.get('iris_left'),a.get('iris_right')]
            valid=a.get('iris_scale_valid') and box and all(p and all(math.isfinite(v) for v in p) and box[0]<=p[0]<box[2] and box[1]<=p[1]<box[3] for p in points)
            if not valid:iris_qc['excluded']+=1;continue
            crop,t=crop_input(image,box,side);array,(sx,sy,left,top)=prepare(crop,192)
            target=sorted([[(x*sx+left)/192,(y*sy+top)/192] for x,y in [to_crop(p,t) for p in points]],key=lambda p:p[0])
            it.append((torch.tensor(array),torch.tensor(target,dtype=torch.float32).flatten()));iris_qc['valid']+=1
    assert pt and it;write('training_qc.json',{'pupil':qc,'iris':iris_qc})
    plans={}
    for name,tensors in [('pupil',pt),('iris',it)]:
        rng=random.Random(cfg['seed']);settings=cfg[name]
        plans[name]=[{'indices':[rng.randrange(len(tensors)) for _ in range(settings['batch'])],'brightness':[rng.uniform(.9,1.1) for _ in range(settings['batch'])]} for _ in range(settings['steps'])]
        write(name+'_index_plan.json',plans[name])
    write('plan_hashes.json',{n:digest(OUT/(n+'_index_plan.json')) for n in plans})
    before_fit=assess(pr,iris,entries,256,torch,device);write('before_fit.json',before_fit)
    logs={}
    for name,model,tensors in [('pupil',pr,pt),('iris',iris,it)]:
        optimizer=torch.optim.Adam([p for p in model.parameters() if p.requires_grad],lr=cfg[name]['lr']);losses=[]
        for step,row in enumerate(plans[name],1):
            model.train();parts=[torch.stack([tensors[i][j] for i in row['indices']]).to(device) for j in range(len(tensors[0]))]
            x=(parts[0]*torch.tensor(row['brightness'],device=device)[:,None,None,None]).clamp(0,1)
            if name=='pupil':
                heat,vis=model(x);loss=localization_loss(heat[:,:1],parts[1][:,:1],parts[2][:,:1],torch)+.1*torch.nn.functional.cross_entropy(vis[:,0],parts[3][:,0])
            else:loss=torch.nn.functional.smooth_l1_loss(model(x),parts[1],beta=.05)
            assert torch.isfinite(loss);optimizer.zero_grad();loss.backward();optimizer.step();losses.append(loss.item())
            if step%100==0:print(json.dumps({'head':name,'step':step,'total':cfg[name]['steps'],'loss':loss.item()}),flush=True)
        model.eval();torch.save({'state_dict':model.state_dict(),'size':cfg[name]['size'],'steps':cfg[name]['steps'],'proposal_only':True,
              'trained_targets':['pupil'] if name=='pupil' else ['iris_left','iris_right'],'reflex_channel_not_for_use':name=='pupil','snapshot_sha256':frozen['snapshot.json']},OUT/(name+'_final.pt'))
        logs[name]=losses
    after_fit=assess(pr,iris,entries,256,torch,device);write('after_fit.json',after_fit)
    summary={}
    for key in ('pupil_px','iris_center_error_px','iris_edge_error_px','iris_relative_diameter_error'):
        paired=[(a['errors'][key],b['errors'][key]) for a,b in zip(before_fit,after_fit) if key in a['errors'] and key in b['errors']]
        summary[key]={'paired':len(paired),'before':float(np.mean([a for a,b in paired])) if paired else None,'after':float(np.mean([b for a,b in paired])) if paired else None,
                      'before_coverage':sum(key in a['errors'] for a in before_fit),'after_coverage':sum(key in a['errors'] for a in after_fit)}
    write('metrics.json',summary);write('training.json',{'device':device,'torch':str(torch.__version__),'losses':logs})
    # Reload both files to verify inference and export the same images for visual review.
    pr.load_state_dict(torch.load(OUT/'pupil_final.pt',map_location=device,weights_only=True)['state_dict'])
    iris.load_state_dict(torch.load(OUT/'iris_final.pt',map_location=device,weights_only=True)['state_dict'])
    (OUT/'panels').mkdir();links=[]
    old_pr=network(torch,spatial_logits=True,targets=2).to(device);old_pr.load_state_dict(torch.load(RUN/'final.pt',map_location=device,weights_only=True)['state_dict']);old_pr.eval()
    for r in entries:
        image=Image.open(resolve_workspace_path(ROOT/r['resolved_source_path'])).convert('RGB')
        for side,e in r['eyes'].items():
            if not e.get('bbox'):continue
            pred,_=decode(pr,image,e['bbox'],side,torch,device,size=256);old,_=decode(old_pr,image,e['bbox'],side,torch,device,size=256)
            pred['reflex']=old['reflex'];pred['iris_edges']=predict_geometry(iris,image,{'bbox':e.get('iris_bbox')},side,torch,device)
            gt=r['review']['eyes'][side];human={**gt,'iris_edges':[gt.get('iris_left'),gt.get('iris_right')] if gt.get('iris_left') and gt.get('iris_right') else None}
            canvas=Image.new('RGB',(720,235),'#202329')
            for j,(label,p) in enumerate((('New pupil/iris; OLD reflex',pred),('Human review reference',human))):canvas.paste(panel(overlay(image,e['bbox'],p,('pupil','iris','reflex')),label),(j*360,0))
            name=r['item']['image_id']+'__'+side+'.jpg';canvas.save(OUT/'panels'/name);links.append('<img loading="lazy" src="panels/'+name+'"><br>')
    (OUT/'index.html').write_text('<meta charset="utf-8"><h2>TRAIN fit — new pupil/iris, old reflex</h2>'+''.join(links),encoding='utf-8')
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:after=dict(pool.map(hashkey,before))
    write('protected_after.json',after);changed=[k for k in before if before[k]!=after[k]]
    report='# Pupil and iris fine-tune — TRAIN FIT ONLY\n\n'+json.dumps({'images':len(entries),'training_qc':{'pupil':qc,'iris':iris_qc},'metrics':summary},indent=2)+'\n\nOnly pupil is usable from pupil_final.pt; its reflex channel is not retrained/approved. Runtime and classifier remain unchanged. No real human labels available from the new review pack. No independent accuracy claim. Final steps only.\n'
    (OUT/'REPORT.md').write_text(report,encoding='utf-8')
    write('completion.json',{'complete':True,'images':len(entries),'training_eyes':{'pupil':len(pt),'iris':len(it)},'metrics':summary,'checkpoints':{n:digest(OUT/n) for n in ('pupil_final.pt','iris_final.pt')},
          'protected_count':len(before),'protected_changed':changed,'checkpoint_reload_inference':'PASS','runtime_changed':False,'independent_evaluation':False,'frozen_hashes':frozen})
    assert not changed;print(json.dumps({'complete':True,'metrics':summary,'protected_changed':changed}),flush=True)
if __name__=='__main__':main()
