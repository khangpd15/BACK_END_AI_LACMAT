"""Fixed matched TRAIN experiment: image + Hirschberg with/without pupil-opening branch."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import sys,json,copy,random,html
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from app.workspace_paths import resolve_workspace_path
import numpy as np
import torch
from torch import nn
from PIL import Image,ImageDraw,ImageEnhance
from research.hirschberg_localization.screening_fusion import ScreeningFusion,CLASSES,image_panel,tensor,normalize_features
from research.hirschberg_localization.eyelid_segmentation import EyelidUNet,predict_mask
from research.hirschberg_localization.screening_eyelid_branch import ScreeningEyelidBranch,opening_features,normalize_opening,FEATURE_NAMES
from scripts.hirschberg_all_image_review import write_json,digest
BASE=resolve_workspace_path(ROOT/'research/hirschberg_localization/runs/screening_verified_clear_directpupil_iris4_20261011_v1')
EYELID=resolve_workspace_path(ROOT/'research/hirschberg_localization/runs/eyelid_reviewed_20261011_v1')
RUN=resolve_workspace_path(ROOT/'research/hirschberg_localization/runs/screening_eyelid_branch_20261011_v1')
WEIGHTS=resolve_workspace_path(ROOT/'research/hirschberg_localization/runs/resnet50_stylegan_strict33_20261010_v1/resnet50_imagenet_v1.pth')

def hashes(keys):
    with ThreadPoolExecutor(max_workers=8) as pool:return dict(zip(keys,pool.map(lambda p:digest(resolve_workspace_path(ROOT/p)),keys)))

def main():
    assert not RUN.exists(),'Never overwrite run'
    RUN.mkdir();(RUN/'images').mkdir()
    old=json.loads((BASE/'snapshot.json').read_text(encoding='utf-8'))
    eyelid_done=json.loads((EYELID/'completion.json').read_text(encoding='utf-8'));assert digest(EYELID/'candidate_final.pt')==eyelid_done['checkpoint_sha256']
    keys={p for p in json.loads((EYELID/'protected_after.json').read_text(encoding='utf-8')) if (resolve_workspace_path(ROOT/p)).is_file()}
    for folder in (BASE,EYELID):keys.update(str(p.relative_to(ROOT)) for p in folder.rglob('*') if p.is_file())
    for p in (resolve_workspace_path(ROOT/'scripts/hirschberg_real_screening_page.py'),resolve_workspace_path(ROOT/'research/hirschberg_localization/real_screening.html'),WEIGHTS):keys.add(str(p.relative_to(ROOT)))
    for row in old['records']:keys.add(row['source_path']);assert digest(resolve_workspace_path(ROOT/row['source_path']))==row['sha256']
    keys=sorted(keys);before=hashes(keys);write_json(RUN/'protected_before.json',before)
    device='cuda' if torch.cuda.is_available() else 'cpu';torch.set_num_threads(4)
    segmentation=EyelidUNet().to(device);segmentation.load_state_dict(torch.load(EYELID/'candidate_final.pt',map_location=device,weights_only=True)['state_dict']);segmentation.eval()
    rows=[];panels=[];cards=[];coverage=Counter()
    for row in old['records']:
        row=copy.deepcopy(row)
        with Image.open(resolve_workspace_path(ROOT/row['source_path'])) as im:image=im.convert('RGB')
        eyes=copy.deepcopy({s:row['proposal'][s] for s in ('image_left','image_right')})
        overlay=image.copy();draw=ImageDraw.Draw(overlay)
        for side,e in eyes.items():
            pts,mask,metadata=predict_mask(segmentation,image,e['bbox'],side,device)
            e['eyelid_contour']=pts;e['eyelid_prediction_metadata']=metadata
            if pts:draw.line([tuple(p) for p in pts+[pts[0]]],fill='#00cc88',width=1)
        feat,details=opening_features(eyes);row['opening_features']=feat.tolist();row['opening_details']=details;row['predicted_eyelids']=eyes
        for side,d in details.items():
            coverage['valid_eyes']+=bool(d['valid'])
            if d['valid']:
                a,b=d['left_endpoint'],d['right_endpoint'];draw.line((*a,*b),fill='#ffcc55',width=1)
                for p in (a,b):draw.ellipse((p[0]-2,p[1]-2,p[0]+2,p[1]+2),fill='#ffcc55')
            else:coverage[d['reason']]+=1
        coverage['complete_images']+=bool(all(feat[-2:]));rows.append(row)
        panel,_=image_panel(image,row['proposal']);panels.append(panel)
        overlay.save(RUN/'images'/(row['image_id']+'.jpg'),quality=95)
        cards.append('<article><h3>'+html.escape(row['source_path'])+'</h3><img src="images/'+row['image_id']+'.jpg"><pre>'+html.escape(json.dumps(details,indent=2))+'</pre></article>')
    del segmentation;torch.cuda.empty_cache()
    counts=Counter(r['class_label'] for r in rows)
    cfg={'epochs':20,'batch':4,'seed':31415,'lr_layer4':.0001,'lr_heads':.001,'classes':CLASSES,'counts':dict(counts),'opening_feature_names':FEATURE_NAMES,'coverage':dict(coverage),'initial':'same ImageNet ResNet50 + identical random base heads; new residual branch zero initialized','control':'image + Hirschberg geometry','candidate':'control + pupil position relative to PCA mask endpoints residual logits','endpoint_provenance':'predicted eye-opening extrema, not human-verified canthi','selection':'final20 only; no tuning','split':'same112 TRAIN images as frozen screening run; no independent validation available','pseudostrabismus_supported':False,'geometry_missing':'retain TRAIN masked features; no new clinical inference rule','missing_opening':'residual branch disabled when either eye invalid; base retained','eyelid_checkpoint_sha256':digest(EYELID/'candidate_final.pt'),'runtime_integrated':False,'clinical_validated':False}
    write_json(RUN/'config.json',cfg);write_json(RUN/'snapshot.json',{'records':rows,'prior_excluded':old['excluded'],'prior_duplicates':old['duplicate_copies']})
    (RUN/'PROTOCOL.md').write_text('# Pupil-opening branch matched pilot\n\n'+json.dumps(cfg,indent=2)+'\n\nOne new MLP branch consumes pupil projection u, perpendicular position v, opening height/width for both image sides and common/difference u. Endpoints come from the CNN mask principal-axis extrema; not clinical canthi and not GT. The branch contributes residual logits, gated off for missing bilateral opening. This late fusion can preserve the established base architecture. Control and candidate train with identical base initial state, preprocessing, class weights, 20 epoch plan, photometric augmentation and base optimizer rates. TRAIN accuracy/macro F1/NLL are fit diagnostics only, no calibrated risk or independent improvement claim. Both prior models have training exposure. No image-level random split, no validation/test/fullface12 images, no selection from real uploads. Current runtime and all original annotations unchanged. No reflex/iris threshold changed.\n',encoding='utf-8')
    plan=json.loads((BASE/'training_plan.json').read_text(encoding='utf-8'));assert len(plan)==20
    write_json(RUN/'training_plan.json',plan);write_json(RUN/'frozen_hashes.json',{n:digest(RUN/n) for n in ('snapshot.json','config.json','PROTOCOL.md','training_plan.json')})
    np.random.seed(31415);random.seed(31415);torch.manual_seed(31415);torch.use_deterministic_algorithms(True)
    base=ScreeningFusion();initial=torch.load(WEIGHTS,map_location='cpu',weights_only=True);initial.pop('fc.weight');initial.pop('fc.bias');base.image.load_state_dict(initial)
    for p in base.image.parameters():p.requires_grad=False
    for p in base.image.layer4.parameters():p.requires_grad=True
    control=copy.deepcopy(base).to(device);candidate=ScreeningEyelidBranch(copy.deepcopy(base)).to(device)
    old_ck=torch.load(BASE/'candidate_final.pt',map_location='cpu',weights_only=True);bio_arr=np.asarray([r['features'] for r in rows],np.float32)
    bio=torch.from_numpy(np.stack([normalize_features(f,old_ck['mean'],old_ck['std']) for f in bio_arr])).to(device)
    feat=np.asarray([r['opening_features'] for r in rows],np.float32);complete=feat[(feat[:,-2:]>0).all(1)];assert len(complete)>0
    mean=complete[:,:8].mean(0);std=np.maximum(complete[:,:8].std(0),1e-6);opening=torch.from_numpy(np.stack([normalize_opening(f,mean,std) for f in feat])).to(device)
    x=torch.stack([tensor(p) for p in panels]).to(device);y=torch.tensor([CLASSES.index(r['class_label']) for r in rows],device=device)
    control.eval();candidate.eval()
    with torch.no_grad():assert torch.equal(control(x[:4],bio[:4]),candidate(x[:4],bio[:4],opening[:4]))
    write_json(RUN/'initial_match.json',{'logits_exactly_equal':True,'weights_sha256':digest(WEIGHTS)})
    weights=torch.tensor([len(rows)/(3*counts[c]) for c in CLASSES],device=device);loss_fn=nn.CrossEntropyLoss(weight=weights)
    predictions={};metrics={};models={'control':control,'candidate':candidate}
    for name,model in models.items():
        core=model.base if name=='candidate' else model
        heads=list(core.biometry.parameters())+list(core.fusion.parameters())+(list(model.opening.parameters()) if name=='candidate' else [])
        opt=torch.optim.Adam([{'params':core.image.layer4.parameters(),'lr':.0001},{'params':heads,'lr':.001}]);losses=[]
        for epoch,row in enumerate(plan,1):
            model.train()
            for m in model.modules():
                if isinstance(m,nn.BatchNorm2d):m.eval()
            total=0.
            for offset in range(0,len(rows),4):
                inds=row['order'][offset:offset+4];aug=[]
                for i,(brightness,contrast) in zip(inds,row['photometric'][offset:offset+4]):aug.append(tensor(ImageEnhance.Contrast(ImageEnhance.Brightness(panels[i]).enhance(brightness)).enhance(contrast)))
                idx=torch.tensor(inds,device=device);images=torch.stack(aug).to(device)
                logits=model(images,bio[idx],opening[idx]) if name=='candidate' else model(images,bio[idx]);loss=loss_fn(logits,y[idx]);assert torch.isfinite(loss)
                opt.zero_grad();loss.backward();opt.step();total+=loss.item()*len(inds)
            losses.append(total/len(rows))
            if epoch%5==0:print(json.dumps({'branch':name,'epoch':epoch,'loss':losses[-1]}),flush=True)
        model.eval();probs=[]
        with torch.no_grad():
            for offset in range(0,len(rows),4):
                logits=model(x[offset:offset+4],bio[offset:offset+4],opening[offset:offset+4]) if name=='candidate' else model(x[offset:offset+4],bio[offset:offset+4])
                probs.append(logits.softmax(1).cpu().numpy())
        prob=np.concatenate(probs);pred=prob.argmax(1);matrix=np.zeros((3,3),int)
        for a,b in zip(y.cpu().tolist(),pred):matrix[a,b]+=1
        recall=np.diag(matrix)/matrix.sum(1);precision=np.divide(np.diag(matrix),matrix.sum(0),out=np.zeros(3),where=matrix.sum(0)>0);f1=np.divide(2*precision*recall,precision+recall,out=np.zeros(3),where=precision+recall>0)
        metrics[name]={'role':'TRAIN FIT ONLY','accuracy':float(np.trace(matrix)/matrix.sum()),'macro_f1':float(f1.mean()),'confusion':matrix.tolist(),'NLL':float(-np.log(np.maximum(prob[np.arange(len(rows)),y.cpu().numpy()],1e-12)).mean())};predictions[name]=prob.tolist()
        ck={'state_dict':{k:v.cpu() for k,v in model.state_dict().items()},'architecture':'screening_eyelid_residual_v1' if name=='candidate' else 'resnet50_geometry_fusion_v1','config':cfg,'geometry_mean':old_ck['mean'],'geometry_std':old_ck['std'],'opening_mean':mean.tolist(),'opening_std':std.tolist(),'research_only':True}
        torch.save(ck,RUN/(name+'_final.pt'));write_json(RUN/(name+'_losses.json'),losses)
    restored=ScreeningEyelidBranch().to(device);restored.load_state_dict(torch.load(RUN/'candidate_final.pt',map_location=device,weights_only=True)['state_dict']);restored.eval()
    with torch.no_grad():assert torch.allclose(candidate(x[:4],bio[:4],opening[:4]),restored(x[:4],bio[:4],opening[:4]),atol=1e-6)
    metrics['class_disagreement_images']=int(np.sum(np.argmax(predictions['control'],1)!=np.argmax(predictions['candidate'],1)))
    write_json(RUN/'metrics.json',metrics);write_json(RUN/'train_predictions.json',predictions)
    (RUN/'index.html').write_text('<meta charset="utf-8"><style>body{background:#18252f;color:white;font:16px Arial}main{display:grid;grid-template-columns:repeat(2,1fr);gap:15px}article{background:#243746;padding:15px}img{max-width:100%;max-height:300px}pre{white-space:pre-wrap}</style><h1>Nhánh pupil–khe mi: review điểm ước lượng</h1><p>Xanh: mask CNN. Vàng: hai đầu theo trục PCA; chưa xác nhận là khóe mắt chuẩn. TRAIN only, chưa tích hợp runtime.</p><pre>'+html.escape(json.dumps(metrics,indent=2))+'</pre><main>'+''.join(cards)+'</main>',encoding='utf-8')
    after=hashes(keys);write_json(RUN/'protected_after.json',after);changed=[p for p in before if before[p]!=after[p]];assert not changed,changed
    conclusion='No independent evidence of improvement; TRAIN accuracy saturates for both models.' if metrics['control']['accuracy']==metrics['candidate']['accuracy']==1 else 'TRAIN differences only; no independent evidence of improved screening.'
    (RUN/'REPORT.md').write_text('# Nhánh pupil–khe mi thử nghiệm\n\n'+json.dumps(metrics,indent=2)+'\n\n'+json.dumps(cfg,indent=2)+'\n\n'+conclusion+' Lower TRAIN NLL is not calibration or clinical benefit. Mask extrema are proposals, not independently verified canthi. Missing/truncated masks disable the new branch. Model can encode head-pose and anatomy confounding; no pseudostrabismus label or independent subject evaluation available. No runtime integration or thresholds modified. See gallery for each endpoint and pupil u/v; human review is needed before promotion.\n',encoding='utf-8')
    write_json(RUN/'completion.json',{'complete':True,'metrics':metrics,'coverage':dict(coverage),'checkpoint_sha256':digest(RUN/'candidate_final.pt'),'initial_logits_match':'PASS','reload':'PASS','protected_files':len(keys),'protected_changed':changed,'runtime_integrated':False})
    print(json.dumps(metrics),flush=True)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--train',action='store_true');a=p.parse_args()
    if a.train:main()
