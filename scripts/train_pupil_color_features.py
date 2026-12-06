"""Matched 300-step fine-tune from current pupil checkpoint with color features.

TRAIN development only. No pseudo segmentation labels or runtime promotion.
"""
import argparse
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.workspace_paths import resolve_workspace_path
from scripts.hirschberg_pixel_color_pilot import digest
from scripts.hirschberg_reviewed_incremental_train import crop_input, prepare, to_crop
from scripts.hirschberg_localizer import localization_loss, inverse
from research.hirschberg_localization.eye_crops import to_source
from research.hirschberg_localization.pupil_iris_prior import make_model, soft_prior
from research.hirschberg_localization.pupil_center_decoder import expected_center

RUNS = resolve_workspace_path(ROOT / 'research/hirschberg_localization/runs')
START = RUNS / 'pupil_target2px_20261011_v1'
BASE = RUNS / 'pupil_iris_reviewed_20261011_v1/pupil_final.pt'
FLAGS = ('visible', 'occluded', 'not_visible')


def color_features(rgb, valid):
    """Four float maps computed from image only; zero letterbox padding."""
    if rgb.dtype != np.uint8 or rgb.shape[:2] != valid.shape:
        raise ValueError('uint8 RGB and matching valid mask required')
    yy, xx = np.where(valid)
    if not len(xx):
        raise ValueError('Empty valid mask')
    y0,y1,x0,x1 = yy.min(),yy.max()+1,xx.min(),xx.max()+1
    roi = rgb[y0:y1,x0:x1]
    lab = cv2.cvtColor(roi,cv2.COLOR_RGB2LAB)
    hsv = cv2.cvtColor(roi,cv2.COLOR_RGB2HSV)
    l = lab[:,:,0]
    clahe = cv2.createCLAHE(clipLimit=2,tileGridSize=(4,4)).apply(l)
    lf = l.astype(np.float32)/255
    # Positive values mean darker than the local neighborhood; no hard threshold.
    contrast = np.clip(cv2.GaussianBlur(lf,(0,0),3)-lf,0,1)
    features = np.zeros((4,*valid.shape),np.float32)
    features[:,y0:y1,x0:x1] = np.stack((lf,clahe/255,hsv[:,:,2]/255,contrast))
    features[:,~valid] = 0
    return features


def add_color_inputs(model, torch):
    """RGB/prior/color4/coords2 input; zero new weights preserves outputs."""
    old = model.e1[0]
    assert old.in_channels == 6
    new = torch.nn.Conv2d(10,old.out_channels,3,padding=1).to(old.weight.device)
    with torch.no_grad():
        new.weight.zero_()
        new.bias.copy_(old.bias)
        new.weight[:,:4].copy_(old.weight[:,:4])
        new.weight[:,8:].copy_(old.weight[:,4:])
    model.e1[0] = new
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=RUNS/'pupil_color_features_20261012_v1')
    args = parser.parse_args()
    out = args.output.resolve()
    assert out.is_relative_to(ROOT) and not out.exists(),'New workspace run required'
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    import torch
    torch.set_num_threads(4)
    torch.manual_seed(31415)
    torch.use_deterministic_algorithms(True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    completion = json.loads((START/'completion.json').read_text())
    checkpoint = START/completion['checkpoint']
    assert completion['complete'] and digest(checkpoint) == completion['checkpoint_sha256']
    records = json.loads((START/'snapshot.json').read_text(encoding='utf-8'))
    assert len(records)==242 and len({r['image_id'] for r in records})==121
    # Reuse exactly the reviewed TRAIN/pending pool from the completed run.
    old_config = json.loads((START/'config.json').read_text())
    assert 'TRAIN' in old_config['scope'] and 'no validation/test' in old_config['scope']
    protected_paths = [BASE,checkpoint,START/'snapshot.json',START/'completion.json',Path(__file__),
                       resolve_workspace_path(ROOT/'app/services/strabismus_inference_service.py'),
                       resolve_workspace_path(ROOT/'app/services/eye_crop_geometry_service.py')]
    protected_paths += list(START.glob('*.pt'))
    protected_paths += [resolve_workspace_path(ROOT/r['source_path']) for r in records]
    protected = {str(p.relative_to(ROOT)):digest(p) for p in protected_paths}
    out.mkdir(parents=True)
    def write(name,value):
        (out/name).write_text(json.dumps(value,indent=2),encoding='utf-8')
    shutil.copyfile(__file__,out/'training_source.py')
    write('snapshot.json',records)
    write('protected_before.json',protected)
    cfg = {'seed':31415,'steps':300,'batch':8,'lr':3e-5,'size':256,
           'initial_checkpoint':str(checkpoint.relative_to(ROOT)),'initial_sha256':digest(checkpoint),
           'train_images':121,'train_eyes':242,'visible_targets':179,
           'features':['Lab L /255','CLAHE L /255','HSV V /255','positive Gaussian(local L, sigma3)-L'],
           'candidate_input_order':'RGB, frozen predicted iris prior, color4, internal coordinates2',
           'augmentation':'same sampled brightness0.9..1.1; recompute color after brightness',
           'loss':'spatial CE sigma2.5 +0.1 visibility CE +0.1 SmoothL1 expected center beta2',
           'optimizer':'fresh Adam for both branches; matched continuation from same weights',
           'selection':'fixed final300 for each branch, no metric-based checkpoint selection',
           'scope':'same reviewed TRAIN/pending pool; no validation/test/holdout; no mask targets; no runtime promotion',
           'source_sha256':digest(Path(__file__)),'torch':str(torch.__version__),'opencv':cv2.__version__,'device':device}
    write('config.json',cfg)
    state = torch.load(checkpoint,map_location='cpu',weights_only=True)['state_dict']
    original = torch.load(BASE,map_location='cpu',weights_only=True)['state_dict']
    models = {}
    for branch in ('control','color'):
        model = make_model(torch,original)
        model.load_state_dict(state)
        if branch=='color':
            model=add_color_inputs(model,torch)
        models[branch]=model.to(device).eval()
    tensors=[]
    yy,xx=np.mgrid[:256,:256]
    for r in records:
        with Image.open(resolve_workspace_path(ROOT/r['source_path'])) as image:
            crop,t=crop_input(image.convert('RGB'),r['bbox'],r['side'])
        a,lb=prepare(crop,256)
        assert t==r['transform'] and list(lb)==r['letterbox']
        prior=soft_prior(r['predicted_iris'],t,lb,256)
        sx,sy,left,top=lb
        valid=(xx>=left)&(xx<left+round(crop.width*sx))&(yy>=top)&(yy<top+round(crop.height*sy))
        ann=r['annotation'];vis=ann['visibility']['pupil'];xy=[0.,0.]
        target=np.zeros((1,256,256),np.float32)
        if vis=='visible':
            x,y=to_crop(ann['pupil'],t);xy=[x*sx+left,y*sy+top]
            target[0]=np.exp(-((xx-xy[0])**2+(yy-xy[1])**2)/(2*2.5**2))
        rgb=np.rint(a.transpose(1,2,0)*255).astype(np.uint8)
        colors=color_features(rgb,valid)
        tensors.append((torch.from_numpy(np.concatenate((a,prior))),torch.from_numpy(target),
                        torch.tensor([float(vis=='visible')]),torch.tensor(FLAGS.index(vis)),
                        torch.tensor(xy,dtype=torch.float32),torch.from_numpy(valid),torch.from_numpy(colors)))
    def assess(model,branch):
        model.eval();details=[]
        for r,parts in zip(records,tensors):
            x=parts[0] if branch=='control' else torch.cat((parts[0],parts[6]))
            with torch.no_grad():
                heat,flags=model(x[None].to(device))
                center=expected_center(heat[:,0],parts[5][None].to(device),torch)[0].cpu().tolist()
            point=to_source(inverse(center,r['letterbox']),r['transform'])
            ann=r['annotation'];box=r['bbox']
            assert all(math.isfinite(v) for v in point) and box[0]<=point[0]<box[2] and box[1]<=point[1]<box[3]
            error=math.dist(point,ann['pupil']) if ann['visibility']['pupil']=='visible' else None
            details.append({'image_id':r['image_id'],'side':r['side'],'point':point,'error_px':error,
                            'gt_visibility':ann['visibility']['pupil'],'predicted_visibility':FLAGS[int(flags[0,0].argmax())]})
        errors=[r['error_px'] for r in details if r['error_px'] is not None]
        assert len(errors)==179
        return details,{'visible':len(errors),'mean_px':float(np.mean(errors)),'median_px':float(np.median(errors)),
                        'p95_px':float(np.percentile(errors,95)),'within_2px':int((np.array(errors)<=2).sum()),
                        'false_visible_on_hidden':sum(r['gt_visibility']!='visible' and r['predicted_visibility']=='visible' for r in details)}
    with torch.no_grad():
        for parts in tensors[:3]:
            a=models['control'](parts[0][None].to(device))
            b=models['color'](torch.cat((parts[0],parts[6]))[None].to(device))
            assert all(torch.allclose(v,w,atol=1e-5,rtol=1e-5) for v,w in zip(a,b))
    initial,initial_metrics=assess(models['control'],'control')
    write('initial_fit.json',initial)
    print(json.dumps({'initial':initial_metrics,'device':device}),flush=True)
    rng=random.Random(cfg['seed'])
    plan=[{'indices':[rng.randrange(len(records)) for _ in range(cfg['batch'])],
           'brightness':[rng.uniform(.9,1.1) for _ in range(cfg['batch'])]} for _ in range(cfg['steps'])]
    write('index_plan.json',plan)
    results={};metrics={};loss_logs={}
    for branch,model in models.items():
        opt=torch.optim.Adam(model.parameters(),lr=cfg['lr']);losses=[]
        for step,row in enumerate(plan,1):
            parts=[torch.stack([tensors[i][j] for i in row['indices']]) for j in range(6)]
            x=parts[0].clone()
            x[:,:3]=(x[:,:3]*torch.tensor(row['brightness'])[:,None,None,None]).clamp(0,1)
            if branch=='color':
                rgb=np.rint(x[:,:3].numpy().transpose(0,2,3,1)*255).astype(np.uint8)
                features=np.stack([color_features(im,v.numpy()) for im,v in zip(rgb,parts[5])])
                x=torch.cat((x,torch.from_numpy(features)),1)
            model.train();heat,flags=model(x.to(device))
            target,mask,visibility,xy,valid=[p.to(device) for p in parts[1:]]
            loss=localization_loss(heat[:,:1],target,mask,torch)+.1*torch.nn.functional.cross_entropy(flags[:,0],visibility)
            center=expected_center(heat[:,0],valid,torch)
            raw=torch.nn.functional.smooth_l1_loss(center,xy,beta=2,reduction='none').mean(1)
            loss+=.1*(raw*mask[:,0]).sum()/mask.sum().clamp(min=1)
            assert torch.isfinite(loss)
            opt.zero_grad();loss.backward();opt.step();losses.append(loss.item())
            if step%50==0:
                print(json.dumps({'branch':branch,'step':step,'loss':loss.item()}),flush=True)
        path=out/(branch+'_final.pt')
        torch.save({'state_dict':model.state_dict(),'optimizer_state_dict':opt.state_dict(),'config':cfg,
                    'size':256,'branch':branch,'decoder':'expected_center','trained_targets':['pupil'],
                    'reflex_channel_not_for_use':True,'proposal_only':True},path)
        details,metric=assess(model,branch)
        model.load_state_dict(torch.load(path,map_location=device,weights_only=True)['state_dict'])
        reloaded,reload_metric=assess(model,branch)
        assert abs(metric['mean_px']-reload_metric['mean_px'])<1e-7
        results[branch]=reloaded;metrics[branch]=metric;loss_logs[branch]=losses
        write(branch+'_fit.json',reloaded)
        print(json.dumps({'branch_complete':branch,'metrics':metric}),flush=True)
    deltas=[b['error_px']-a['error_px'] for a,b in zip(results['control'],results['color']) if a['error_px'] is not None]
    comparison={'candidate_minus_control_mean_px':float(np.mean(deltas)),
                'improved':int((np.array(deltas)<0).sum()),'worsened':int((np.array(deltas)>0).sum()),
                'initial':initial_metrics,'control':metrics['control'],'color':metrics['color'],
                'warning':'TRAIN fit, no independent generalization estimate'}
    write('comparison.json',comparison);write('training.json',{'losses':loss_logs})
    after={p:digest(resolve_workspace_path(ROOT/p)) for p in protected}
    write('protected_after.json',after)
    changed=[p for p in protected if protected[p]!=after[p]]
    assert not changed
    report='# Fine-tune đồng tử với filter màu — 12/10/2026\n\n'
    report+='Hai nhánh fine-tune từ checkpoint đạt TRAIN mean 1,940px; mỗi nhánh 300 bước, cùng lịch lấy mẫu, brightness và loss. Candidate thêm Lab L, CLAHE L, HSV V và tương phản cục bộ; không dùng mask ứng viên làm nhãn. Giữ nguyên RGB và prior mống mắt dự đoán.\n\n'
    report+='242 mắt/121 ảnh reviewed TRAIN/pending; đánh giá 179 tâm có nhãn visible. Đây là số liệu fit trên tập train, chưa đo tổng quát hóa.\n\n```json\n'+json.dumps(comparison,indent=2)+'\n```\n\n'
    report+='Checkpoint `control_final.pt` dùng đầu vào cũ; `color_final.pt` cần 4 map màu bổ sung qua `color_features` và kiến trúc `add_color_inputs`. Trọng số các kênh mới khởi tạo bằng 0; đã kiểm tra bảo toàn output trước train và reload cả hai checkpoint sau train. Optimizer Adam khởi tạo mới cho cả hai nhánh.\n\n'
    report+='Visibility vẫn phải kiểm tra riêng; báo cáo giữ false-visible trên tất cả mắt hidden, không loại ca khó. Không sửa runtime, nhãn, ảnh hoặc checkpoint cũ. Không dùng đầu reflex của checkpoint này.\n'
    (out/'REPORT.md').write_text(report,encoding='utf-8')
    write('completion.json',{'complete':True,'steps_per_branch':300,'branches':list(models),
                            'checkpoint_sha256':{b:digest(out/(b+'_final.pt')) for b in models},
                            'comparison':comparison,'protected_changed':changed,'runtime_changed':False,
                            'initial_output_preserved':True,'checkpoint_reload':'PASS'})
    print(json.dumps({'complete':True,**comparison}),flush=True)


if __name__=='__main__':
    main()
