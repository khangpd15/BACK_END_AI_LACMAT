"""Doctor-verified source labels (owner attestation), latest pupil/iris screening pilot."""
import argparse
import copy
import json
import os
import random
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from app.workspace_paths import resolve_workspace_path
from scripts.hirschberg_all_image_review import digest,write_json,read_jsonl
from research.hirschberg_localization.screening_fusion import *
RUN=resolve_workspace_path(ROOT/'research/hirschberg_localization/runs/screening_verified_clear_directpupil_iris4_20261011_v1')
LOCAL=resolve_workspace_path(ROOT/'research/hirschberg_localization/runs/crop256_human_review_20261010_v1')
DATA=resolve_workspace_path(ROOT/'data/curated/clear_images_20261010_strict')
WEIGHTS=resolve_workspace_path(ROOT/'research/hirschberg_localization/runs/resnet50_stylegan_strict33_20261010_v1/resnet50_imagenet_v1.pth')
GROUPS={'nor':'normal','eso':'esotropia','exo':'exotropia'}


def hashes(paths):
    with ThreadPoolExecutor(max_workers=8) as pool:return dict(zip(paths,pool.map(lambda p:digest(resolve_workspace_path(ROOT/p)),paths)))


def train():
    from PIL import ImageEnhance,ImageDraw
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    assert not RUN.exists(),'Refuse overwrite'
    from scripts.verified_clear_proposals import proposals, DIRECT, EXPORT, IRIS, REFLEX, BASE
    local_done=json.loads((DIRECT/'completion.json').read_text(encoding='utf-8'))
    predictions=proposals()
    reviews={}
    rows=[];excluded=[];seen={};duplicates=[]
    for group in ('nor','eso','exo','unk'):
        for path in sorted((DATA/group).rglob('*')):
            if not path.is_file() or path.suffix.lower() not in {'.png','.jpg','.jpeg','.webp','.bmp','.tif','.tiff'}:continue
            sha=digest(path)
            if sha in seen:
                assert seen[sha]['folder_group']==group,'Conflicting class copies'
                duplicates.append(str(path.relative_to(ROOT)));continue
            assert sha in predictions,'Missing crop256 inference for '+str(path)
            proposal=predictions[sha];human=reviews.get(proposal['image_id']);label=GROUPS.get(group)
            if label is None:
                excluded.append({'path':str(path.relative_to(ROOT)),'reason':'unknown_class'});continue
            with Image.open(path) as im:
                im=im.convert('RGB')
                try:_,transforms=image_panel(im,proposal)
                except ValueError as e:
                    excluded.append({'path':str(path.relative_to(ROOT)),'reason':str(e)});continue
                bio=geometry(proposal,*im.size).tolist()
            row={'image_id':proposal['image_id'],'source_path':str(path.relative_to(ROOT)),
                 'sha256':sha,'folder_group':group,'class_label':label,'features':bio,'proposal':proposal,
                 'crop_transforms':transforms,'human_review':human,'label_provenance':'source folder; doctor verified according to owner on 2026-10-11; examination records not supplied'}
            seen[sha]=row;rows.append(row)
    counts=Counter(r['class_label'] for r in rows);assert all(counts[k]>0 for k in CLASSES),counts
    RUN.mkdir(parents=True);(RUN/'inputs').mkdir()
    protected={p:h for p,h in json.loads((DIRECT/'protected_after.json').read_text()).items() if (resolve_workspace_path(ROOT/p)).is_file()}
    for p in DATA.rglob('*'):
        if p.is_file():protected[str(p.relative_to(ROOT))]=None
    for p in list(DIRECT.rglob('*'))+[IRIS,REFLEX,BASE,WEIGHTS,resolve_workspace_path(ROOT/'data/reviews/hirschberg_review_all_v1/reviews.jsonl')]:
        if not p.is_file():continue
        protected[str(p.relative_to(ROOT))]=None
    before=hashes(protected);write_json(RUN/'protected_before.json',before)
    (RUN/'proposals').mkdir()
    for sha,proposal in predictions.items():write_json(RUN/'proposals'/(sha+'.json'),proposal)
    write_json(RUN/'snapshot.json',{'records':rows,'excluded':excluded,'duplicate_copies':duplicates})
    config={'classes':CLASSES,'feature_names':FEATURES,'seed':31415,'epochs':20,'batch_size':4,
        'lr_layer4':.0001,'lr_heads':.001,'loss':'weighted_cross_entropy','trainable':'ResNet50 layer4 + biometry/fusion heads; frozen BN statistics',
        'input':'two label-independent detector/CNN-seeded eye ROIs letterboxed224x112 vertically into224x224',
        'augmentation':'brightness/contrast +-10%; no geometry changes','counts':dict(counts),
        'split':'all selected unique images TRAIN; subject overlap unresolved','independent_evaluation':False,
        'checkpoint_selection':'final20 only; no tuning/best epoch','geometry_source':'direct-center approved pupil + predicted four-extrema iris + unchanged crop256 reflex; no GT coordinates',
        'label_provenance':'doctor verification reported by owner on 2026-10-11; source folder labels authoritative',
        'visibility_warning':'pupil visibility head unreliable; numeric validity is insufficient QC',
        'localizer_checkpoint_sha256':local_done['checkpoints']['candidate_final.pt'],'iris_checkpoint_sha256':digest(IRIS),'reflex_checkpoint_sha256':digest(REFLEX),
        'weights_sha256':digest(WEIGHTS),'calibrated_probabilities':False,'pseudostrabismus_supported':False,'runtime_promoted':False}
    write_json(RUN/'config.json',config)
    (RUN/'PROTOCOL.md').write_text('# Frozen screening fusion pilot\n\n'+json.dumps(config,indent=2)+'\n\n'
        'Train on source-labelled selection only, unknown labels excluded and reported. Exact duplicates represented once. '
        'Upstream localizer has training overlap; do not split these images randomly or claim independent validation. '
        'Geometry uses image-left/right source axes, not anatomical direction labels. Common/difference features let the network '
        'receive paired-eye evidence but do not establish correct head-pose compensation. No warp, loss threshold, clinical conversion '
        'or landmark changes. Missing geometry masked; invalid bilateral landmarks at inference return INCONCLUSIVE without scores. '
        'Numeric validity is not landmark QC; Doctor verification of source labels is attested by the owner; clinical examination records were not provided. '
        'Predefine20epochs,seed31415,weightedCE,final checkpoint only. No model comparison or clinical gain claim. '
        'Scores uncalibrated, all outputs need human review. Old classifiers/runtime and human annotations unchanged.\n',encoding='utf-8')
    write_json(RUN/'frozen_hashes.json',{n:digest(RUN/n) for n in ('snapshot.json','config.json','PROTOCOL.md')})
    assert config['weights_sha256'].startswith('0676ba61')
    import numpy as np
    np.random.seed(31415);random.seed(31415);torch.manual_seed(31415);torch.use_deterministic_algorithms(True);torch.set_num_threads(4)
    device='cuda' if torch.cuda.is_available() else 'cpu';model=ScreeningFusion()
    initial=torch.load(WEIGHTS,map_location='cpu',weights_only=True);initial.pop('fc.weight');initial.pop('fc.bias')
    model.image.load_state_dict(initial,strict=True)
    for p in model.image.parameters():p.requires_grad=False
    for p in model.image.layer4.parameters():p.requires_grad=True
    model=model.to(device)
    all_bio=np.array([r['features'] for r in rows],np.float32)
    complete=all_bio[np.all(all_bio[:,-2:]>0,axis=1)];assert len(complete)>0
    mean=complete[:,:9].mean(0);std=np.maximum(complete[:,:9].std(0),1e-6)
    bio=torch.from_numpy(np.stack([normalize_features(r,mean,std) for r in all_bio])).to(device)
    y=torch.tensor([CLASSES.index(r['class_label']) for r in rows],device=device)
    panels=[]
    for row in rows:
        with Image.open(resolve_workspace_path(ROOT/row['source_path'])) as im:pic,_=image_panel(im.convert('RGB'),row['proposal'])
        pic.save(RUN/'inputs'/(row['image_id']+'.png'));panels.append(pic)
    x=torch.stack([tensor(p) for p in panels]).to(device)
    weights=torch.tensor([len(rows)/(3*counts[c]) for c in CLASSES],device=device)
    loss_fn=nn.CrossEntropyLoss(weight=weights)
    opt=torch.optim.Adam([{'params':model.image.layer4.parameters(),'lr':.0001},
                         {'params':list(model.biometry.parameters())+list(model.fusion.parameters()),'lr':.001}])
    rng=np.random.default_rng(31415);plan=[]
    for epoch in range(20):
        order=rng.permutation(len(rows)).tolist()
        plan.append({'order':order,'photometric':[[float(rng.uniform(.9,1.1)),float(rng.uniform(.9,1.1))] for _ in order]})
    write_json(RUN/'training_plan.json',plan);write_json(RUN/'plan_hash.json',{'sha256':digest(RUN/'training_plan.json')})
    losses=[]
    for epoch,plan_row in enumerate(plan,1):
        model.train()
        for m in model.modules():
            if isinstance(m,nn.BatchNorm2d):m.eval()
        total=0.
        for offset in range(0,len(rows),4):
            indices=plan_row['order'][offset:offset+4];aug=[]
            for i,(brightness,contrast) in zip(indices,plan_row['photometric'][offset:offset+4]):
                pic=ImageEnhance.Contrast(ImageEnhance.Brightness(panels[i]).enhance(brightness)).enhance(contrast)
                aug.append(tensor(pic))
            idx=torch.tensor(indices,device=device);opt.zero_grad()
            loss=loss_fn(model(torch.stack(aug).to(device),bio[idx]),y[idx]);assert torch.isfinite(loss)
            loss.backward();opt.step();total+=loss.item()*len(indices)
        losses.append(total/len(rows))
        if epoch%5==0:print(json.dumps({'epoch':epoch,'loss':losses[-1],'device':device}),flush=True)
    model.eval()
    with torch.no_grad():
        probabilities=torch.cat([model(x[i:i+4],bio[i:i+4]).softmax(1).cpu() for i in range(0,len(rows),4)]).numpy()
    guesses=probabilities.argmax(1);matrix=np.zeros((3,3),int)
    for a,b in zip(y.cpu().tolist(),guesses):matrix[a,b]+=1
    recall=np.diag(matrix)/matrix.sum(1);precision=np.divide(np.diag(matrix),matrix.sum(0),out=np.zeros(3),where=matrix.sum(0)>0)
    f1=np.divide(2*recall*precision,recall+precision,out=np.zeros(3),where=recall+precision>0)
    metrics={'role':'TRAIN FIT ONLY','confusion_matrix_rows_true_columns_predicted':matrix.tolist(),
        'class_order':CLASSES,'accuracy':float(np.trace(matrix)/matrix.sum()),'balanced_accuracy':float(recall.mean()),
        'macro_f1':float(f1.mean()),'class_recall':dict(zip(CLASSES,map(float,recall))),
        'geometry_complete_images':len(complete),'geometry_missing_images':len(rows)-len(complete)}
    checkpoint={'state_dict':{k:v.cpu() for k,v in model.state_dict().items()},'mean':mean.tolist(),'std':std.tolist(),
        'config':config,'architecture':'resnet50_geometry_fusion_v1','research_only':True}
    torch.save(checkpoint,RUN/'candidate_final.pt')
    restored=ScreeningFusion().to(device);restored.load_state_dict(torch.load(RUN/'candidate_final.pt',map_location=device,weights_only=True)['state_dict']);restored.eval()
    with torch.no_grad():assert torch.allclose(model(x[:4],bio[:4]),restored(x[:4],bio[:4]),atol=1e-6)
    details=[{'image_id':r['image_id'],'source_path':r['source_path'],'truth':r['class_label'],
              'predicted':CLASSES[int(g)],'uncalibrated_scores':dict(zip(CLASSES,map(float,p)))} for r,g,p in zip(rows,guesses,probabilities)]
    write_json(RUN/'train_predictions.json',details);write_json(RUN/'train_errors.json',[r for r in details if r['truth']!=r['predicted']])
    write_json(RUN/'train_metrics.json',metrics);write_json(RUN/'losses.json',losses)
    chart=Image.new('RGB',(720,350),'white');draw=ImageDraw.Draw(chart);draw.text((15,10),'TRAIN FIT ONLY - not independent screening performance',fill='black')
    for j,c in enumerate(CLASSES):draw.text((180+j*175,55),c,fill='black')
    for i,c in enumerate(CLASSES):
        draw.text((10,105+i*70),c,fill='black')
        for j in range(3):draw.text((230+j*175,105+i*70),str(matrix[i,j]),fill='black')
    chart.save(RUN/'confusion_train_only.png')
    guard=infer(restored,panels[0],{},mean,std,device)
    assert guard['status']=='INCONCLUSIVE' and guard['scores'] is None
    write_json(RUN/'guardrail_check.json',guard)
    after=hashes(protected);write_json(RUN/'protected_after.json',after)
    changed=[p for p in before if before[p]!=after[p]];assert not changed,changed
    (RUN/'REPORT.md').write_text('# Screening ResNet50 + geometry\n\n'+json.dumps(metrics,indent=2)+'\n\n'
        'TRAIN fit only; Source classes doctor verified according to owner; examination records not supplied. No independent sensitivity/specificity, calibration, '
        'patient diagnosis or generalization claim. Geometry coordinate validity does not guarantee localization accuracy. '
        'Missing landmarks cause INCONCLUSIVE at inference. Pseudostrabismus unsupported. '
        'Localizer/checkpoints/annotations/runtime unchanged. New candidate only; not promoted.\n',encoding='utf-8')
    write_json(RUN/'completion.json',{'images':len(rows),'classes':dict(counts),'metrics':metrics,'device':device,
        'torch':str(torch.__version__),'checkpoint_sha256':digest(RUN/'candidate_final.pt'),
        'protected_files':len(before),'protected_changes':changed,'checkpoint_reload_pass':True,
        'runtime_promoted':False,'independent_evaluation':False})
    print(json.dumps(metrics),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='mode',required=True)
    sub.add_parser('train');p=sub.add_parser('infer');p.add_argument('--image',type=Path,required=True);p.add_argument('--proposal',type=Path,required=True);p.add_argument('--model',type=Path,default=RUN/'candidate_final.pt')
    args=parser.parse_args()
    if args.mode=='train':train()
    else:
        torch.set_num_threads(4);c=torch.load(args.model,map_location='cpu',weights_only=True)
        proposal=json.loads(args.proposal.read_text(encoding='utf-8'))
        assert digest(args.image)==proposal['sha256'],'Source/proposal mismatch'
        assert proposal['method']=='direct_center_iris_four_reflex_frozen_v1','Wrong localizer version'
        assert proposal['pupil_checkpoint_sha256']==c['config']['localizer_checkpoint_sha256'],'Pupil/classifier version mismatch'
        model=ScreeningFusion();model.load_state_dict(c['state_dict']);model.eval()
        with Image.open(args.image) as im:result=infer(model,im.convert('RGB'),proposal,c['mean'],c['std'])
        print(json.dumps(result,ensure_ascii=False,indent=2))
