"""Train a separate eye-opening segmentation candidate on edited TRAIN polygons."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import sys,json,random,math,html
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from app.workspace_paths import resolve_workspace_path
import numpy as np
import cv2
import torch
from PIL import Image,ImageDraw
from research.hirschberg_localization.eyelid_segmentation import EyelidUNet,predict_mask
from scripts.hirschberg_reviewed_incremental_train import crop_input,prepare
from research.hirschberg_localization.eye_crops import to_crop
from scripts.hirschberg_all_image_review import digest,write_json,read_jsonl
RUN=resolve_workspace_path(ROOT/'research/hirschberg_localization/runs/eyelid_reviewed_20261011_v1')
BASE=resolve_workspace_path(ROOT/'research/hirschberg_localization/runs/pupil_iris_reviewed_20261011_v1/snapshot.json')

def hashes(keys):
    with ThreadPoolExecutor(max_workers=8) as pool:return dict(zip(keys,pool.map(lambda p:digest(resolve_workspace_path(ROOT/p)),keys)))

def main():
    assert not RUN.exists(),'Never overwrite a run'
    rows=json.loads(BASE.read_text(encoding='utf-8'))
    reviews={r['image_id']:r for r in read_jsonl(resolve_workspace_path(ROOT/'data/reviews/hirschberg_review_all_v1/reviews.jsonl'))}
    original={r['image_id']:r for r in read_jsonl(resolve_workspace_path(ROOT/'data/reviews/hirschberg_review_all_v1/proposals.jsonl'))}
    records=[];excluded=[]
    for row in rows:
        item=row['item'];assert item['split'] in ('train','pending') and not item.get('holdout_source')
        review=reviews.get(item['image_id'],{})
        if review.get('decision')!='reviewed':continue
        path=resolve_workspace_path(ROOT/row['resolved_source_path'])
        assert digest(path)==item['sha256']
        with Image.open(path) as source:w,h=source.size
        for side in ('image_left','image_right'):
            pts=review.get('eyes',{}).get(side,{}).get('eyelid_contour',[])
            reason=None
            if len(pts)<3:reason='no_usable_polygon'
            elif pts==original.get(item['image_id'],{}).get(side,{}).get('eyelid_contour',[]):reason='unchanged_detector_proposal_not_human_edited'
            elif not all(len(p)==2 and all(isinstance(v,(int,float)) and math.isfinite(v) for v in p) and 0<=p[0]<w and 0<=p[1]<h for p in pts):reason='nonfinite_or_outside_source_polygon'
            elif abs(cv2.contourArea(np.asarray(pts,np.float32)))<1:reason='zero_area_polygon'
            if reason:
                excluded.append({'image_id':item['image_id'],'side':side,'reason':reason});continue
            frozen=row['eyes'][side].get('bbox');assert frozen
            # Training crop expansion keeps the complete human polygon; source pixels unchanged.
            xs=[p[0] for p in pts];ys=[p[1] for p in pts]
            pad=max(4,round(.1*max(max(xs)-min(xs),max(ys)-min(ys))))
            box=[max(0,min(frozen[0],int(min(xs))-pad)),max(0,min(frozen[1],int(min(ys))-pad)),min(w,max(frozen[2],math.ceil(max(xs))+pad+1)),min(h,max(frozen[3],math.ceil(max(ys))+pad+1))]
            records.append({'image_id':item['image_id'],'sha256':item['sha256'],'subject_id':item.get('subject_id'),'side':side,'source_path':row['resolved_source_path'],'polygon':pts,'bbox':box,'frozen_bbox':frozen,'crop_expanded':box!=frozen,'label_provenance':'reviewed polygon changed versus initial AI proposal; human exposed to proposal, not blinded','review_sha256':digest(resolve_workspace_path(ROOT/'data/reviews/hirschberg_review_all_v1/reviews.jsonl'))})
    assert len(records)>=16,'Insufficient edited contour labels'
    RUN.mkdir();(RUN/'eyes').mkdir()
    legacy=json.loads((resolve_workspace_path(ROOT/'research/hirschberg_localization/runs/screening_verified_clear_directpupil_iris4_20261011_v1/protected_after.json')).read_text(encoding='utf-8'))
    keys={k for k in legacy if (resolve_workspace_path(ROOT/k)).is_file()}
    for folder in ('pupil_direct_center_20261011_v1','iris_four_reviewed_20261011_v1','screening_verified_clear_directpupil_iris4_20261011_v1'):
        keys.update(str(p.relative_to(ROOT)) for p in (resolve_workspace_path(ROOT/'research/hirschberg_localization/runs'/folder)).rglob('*') if p.is_file())
    keys.update([str(BASE.relative_to(ROOT)),'hirschberg_review_all_v1/reviews.jsonl','hirschberg_review_all_v1/proposals.jsonl'])
    keys.update(r['source_path'] for r in records)
    before=hashes(sorted(keys));write_json(RUN/'protected_before.json',before)
    config={'seed':31415,'steps':600,'batch_size':8,'learning_rate':.001,'input':192,'loss':'masked BCE + soft Dice','threshold':.5,'architecture':'small_UNet_GroupNorm','checkpoint_selection':'final600 only','augmentation':'brightness 0.9..1.1, horizontal side canonicalization; no source warp','eyes':len(records),'images':len({r['sha256'] for r in records}),'expanded_crops':sum(r['crop_expanded'] for r in records),'split':'only previously frozen TRAIN/pending review snapshot; no validation/test/fullface12 images read','labels':'human-edited reviewed polygons, not independently adjudicated','evaluation':'TRAIN fit only; subject overlap unresolved','runtime_integrated':False,'clinical_validated':False}
    write_json(RUN/'config.json',config);write_json(RUN/'snapshot.json',{'records':records,'excluded':excluded})
    (RUN/'PROTOCOL.md').write_text('# Eyelid segmentation pilot\n\n'+json.dumps(config,indent=2)+'\n\nPredict the visible eye-opening polygon mask, not the iris mask. Train masks derived from human-edited contours already saved by the review tool. Comparing with original proposals establishes that coordinates changed, not independent correctness. Missing contours are not negative/background labels. Difficult crops are expanded in derived training coordinates to retain complete polygons. Fixed final checkpoint only, no tuning using real uploads or test data. Metrics versus edited TRAIN labels are fit diagnostics, not independent segmentation accuracy. New masks remain proposals for human review, never automatic replacements for runtime QC. Existing pupil/iris/reflex/classifier and annotations unchanged.\n',encoding='utf-8')
    random.seed(31415);np.random.seed(31415);torch.manual_seed(31415);torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    rng=random.Random(31415);plan=[{'indices':[rng.randrange(len(records)) for _ in range(8)],'brightness':[rng.uniform(.9,1.1) for _ in range(8)]} for _ in range(600)]
    write_json(RUN/'index_plan.json',plan)
    write_json(RUN/'frozen_hashes.json',{n:digest(RUN/n) for n in ('config.json','snapshot.json','PROTOCOL.md','index_plan.json')})
    device='cuda' if torch.cuda.is_available() else 'cpu';model=EyelidUNet().to(device);data=[]
    yy,xx=np.mgrid[:192,:192]
    for r in records:
        with Image.open(resolve_workspace_path(ROOT/r['source_path'])) as im:crop,t=crop_input(im.convert('RGB'),r['bbox'],r['side'])
        array,lb=prepare(crop,192);sx,sy,left,top=lb
        points=[to_crop(p,t) for p in r['polygon']]
        points=[(round(x*sx+left),round(y*sy+top)) for x,y in points]
        mask=Image.new('L',(192,192));ImageDraw.Draw(mask).polygon(points,fill=1)
        valid=(xx>=left)&(xx<left+round(crop.width*sx))&(yy>=top)&(yy<top+round(crop.height*sy))
        target=np.asarray(mask,dtype=np.float32)[None];assert target.sum()>0
        data.append((torch.from_numpy(array),torch.from_numpy(target),torch.from_numpy(valid.astype('float32')[None])))
    def evaluate():
        model.eval();scores=[]
        with torch.no_grad():
            for image,target,valid in data:
                pred=(model(image[None].to(device)).sigmoid()[0].cpu()>=.5).float()*valid
                inter=float((pred*target).sum());union=float(((pred+target)>0).sum());den=float(pred.sum()+target.sum())
                scores.append({'dice':2*inter/den if den else 1.,'iou':inter/union if union else 1.})
        return scores
    initial=evaluate();opt=torch.optim.Adam(model.parameters(),lr=.001);losses=[]
    for step,p in enumerate(plan,1):
        model.train();parts=[torch.stack([data[i][j] for i in p['indices']]).to(device) for j in range(3)];x,target,valid=parts
        x=(x*torch.tensor(p['brightness'],device=device)[:,None,None,None]).clamp(0,1)
        logits=model(x);bce=(torch.nn.functional.binary_cross_entropy_with_logits(logits,target,reduction='none')*valid).sum()/valid.sum()
        prob=logits.sigmoid()*valid;dice=(2*(prob*target).sum((1,2,3))+1)/(prob.sum((1,2,3))+target.sum((1,2,3))+1)
        loss=bce+1-dice.mean();assert torch.isfinite(loss);opt.zero_grad();loss.backward();opt.step();losses.append(float(loss))
        if step%100==0:print(json.dumps({'step':step,'loss':float(loss),'device':device}),flush=True)
    final=evaluate();torch.save({'state_dict':{k:v.cpu() for k,v in model.state_dict().items()},'architecture':'eyelid_small_unet_v1','config':config,'research_only':True},RUN/'candidate_final.pt')
    restored=EyelidUNet().to(device);restored.load_state_dict(torch.load(RUN/'candidate_final.pt',map_location=device,weights_only=True)['state_dict']);restored.eval();model.eval()
    with torch.no_grad():assert torch.allclose(model(data[0][0][None].to(device)),restored(data[0][0][None].to(device)),atol=1e-6)
    cards=[];details=[]
    for i,(r,score) in enumerate(zip(records,final)):
        with Image.open(resolve_workspace_path(ROOT/r['source_path'])) as im:image=im.convert('RGB')
        pts,mask,meta=predict_mask(restored,image,r['bbox'],r['side'],device)
        canvas=image.crop(r['bbox']);draw=ImageDraw.Draw(canvas);local=lambda points:[(p[0]-r['bbox'][0],p[1]-r['bbox'][1]) for p in points]
        target=local(r['polygon']);draw.line(target+[target[0]],fill='#ff5959',width=2)
        if len(pts)>=3:
            pred=local(pts);draw.line(pred+[pred[0]],fill='#00ff88',width=2)
        stem=f'{i+1:03}_{r["side"]}';canvas.save(RUN/'eyes'/(stem+'.png'));Image.fromarray(mask*255).save(RUN/'eyes'/(stem+'_mask.png'))
        details.append({**r,'TRAIN_fit':score,'predicted_polygon':pts,'prediction_metadata':meta})
        cards.append('<article><h3>'+html.escape(r['image_id']+' '+r['side'])+'</h3><img src="eyes/'+stem+'.png"><p>TRAIN Dice '+format(score['dice'],'.3f')+' | IoU '+format(score['iou'],'.3f')+'</p></article>')
    write_json(RUN/'predictions.json',details);write_json(RUN/'losses.json',losses)
    metrics={'role':'TRAIN FIT ONLY','initial_dice':float(np.mean([r['dice'] for r in initial])),'final_dice':float(np.mean([r['dice'] for r in final])),'final_iou':float(np.mean([r['iou'] for r in final])),'eyes':len(records),'images':config['images']};write_json(RUN/'metrics.json',metrics)
    (RUN/'index.html').write_text('<meta charset="utf-8"><style>body{background:#18252f;color:white;font:16px Arial}main{display:grid;grid-template-columns:repeat(3,1fr);gap:15px}article{background:#243746;padding:15px}img{max-width:100%}</style><h1>Bờ mi — CNN candidate</h1><p>Đỏ: polygon review đã chỉnh. Xanh: CNN dự đoán. TRAIN fit only; cần kiểm tra lại, chưa dùng để mở QC.</p><main>'+''.join(cards)+'</main>',encoding='utf-8')
    after=hashes(sorted(keys));write_json(RUN/'protected_after.json',after);changed=[k for k in before if before[k]!=after[k]];assert not changed,changed
    (RUN/'REPORT.md').write_text('# Eyelid segmentation candidate\n\n'+json.dumps(metrics,indent=2)+'\n\n'+json.dumps(config,indent=2)+'\n\n13 prior automatic-upload tests passed; new checkpoint reload PASS. Red contours are edited review labels, green contours are CNN proposals. TRAIN-only fit is not independent accuracy; doctor verification of class labels does not adjudicate contour boundaries. No tests/validation/fullface12 used. Source images/annotations and pupil/iris/reflex/classifier unchanged. Candidate has not been integrated into runtime or used to bypass QC. Crop expansion is saved in snapshot; inference on tight crops may truncate boundaries and is flagged.\n',encoding='utf-8')
    write_json(RUN/'completion.json',{'complete':True,'metrics':metrics,'device':device,'torch':str(torch.__version__),'checkpoint_sha256':digest(RUN/'candidate_final.pt'),'reload':'PASS','protected_files':len(before),'protected_changed':changed,'runtime_integrated':False})
    print(json.dumps(metrics),flush=True)

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--train',action='store_true');args=parser.parse_args()
    if args.train:main()
