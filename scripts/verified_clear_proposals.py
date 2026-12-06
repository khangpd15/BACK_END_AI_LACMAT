"""Recompute approved direct-center pupils on frozen, label-independent eye ROIs."""
from app.workspace_paths import resolve_workspace_path
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from scripts.retrain_pupil_iris_reviewed import digest
from scripts.hirschberg_localizer import inverse
from scripts.hirschberg_reviewed_incremental_train import crop_input, prepare
from research.hirschberg_localization.eye_crops import to_source
from research.hirschberg_localization.pupil_iris_prior import make_model, soft_prior
from research.hirschberg_localization.pupil_center_decoder import expected_center

ROOT=Path(__file__).resolve().parents[1]
DIRECT=resolve_workspace_path(ROOT/'research/hirschberg_localization/runs/pupil_direct_center_20261011_v1')
EXPORT=resolve_workspace_path(ROOT/'reports/test_result_clear_images_20261010_strict')
IRIS=resolve_workspace_path(ROOT/'research/hirschberg_localization/runs/iris_four_reviewed_20261011_v1/iris_four_final.pt')
REFLEX=resolve_workspace_path(ROOT/'research/hirschberg_localization/runs/crop256_human_review_20261010_v1/final.pt')
BASE=resolve_workspace_path(ROOT/'research/hirschberg_localization/runs/pupil_iris_reviewed_20261011_v1/pupil_final.pt')

def proposals():
    done=json.loads((DIRECT/'completion.json').read_text(encoding='utf-8'))
    assert digest(DIRECT/'candidate_final.pt')==done['checkpoints']['candidate_final.pt']
    config=json.loads((EXPORT/'config.json').read_text(encoding='utf-8'))
    for name,path in [('iris_four',IRIS),('reflex_unchanged',REFLEX)]:
        assert digest(path)==config['checkpoints'][name]['sha256']
    device='cuda' if torch.cuda.is_available() else 'cpu';torch.set_num_threads(4)
    model=make_model(torch,torch.load(BASE,map_location='cpu',weights_only=True)['state_dict']).to(device)
    model.load_state_dict(torch.load(DIRECT/'candidate_final.pt',map_location=device,weights_only=True)['state_dict']);model.eval()
    result={}
    for row in json.loads((EXPORT/'manifest.json').read_text(encoding='utf-8')):
        path=resolve_workspace_path(ROOT/row['source_path'])
        assert digest(path)==row['sha256'],'Source changed since frozen ROI export'
        if row['sha256'] in result:continue
        record=json.loads((EXPORT/row['folder']/'result.json').read_text(encoding='utf-8'))
        assert record['source_sha256']==row['sha256']
        out={'image_id':row['image_id'],'sha256':row['sha256'],
             'method':'direct_center_iris_four_reflex_frozen_v1',
             'pupil_checkpoint_sha256':done['checkpoints']['candidate_final.pt'],
             'frozen_roi_record_sha256':digest(EXPORT/row['folder']/'result.json')}
        with Image.open(path) as opened:
            image=opened.convert('RGB')
            for side in ('image_left','image_right'):
                eye=dict(record['eyes'].get(side,{}));box=eye.get('bbox')
                eye['pupil']=None
                if box:
                    crop,transform=crop_input(image,box,side);array,lb=prepare(crop,256)
                    prior=soft_prior(eye.get('iris_four'),transform,lb,256)
                    data=np.concatenate((array,prior),axis=0)
                    yy,xx=np.mgrid[:256,:256];sx,sy,left,top=lb
                    mask=(xx>=left)&(xx<left+round(crop.width*sx))&(yy>=top)&(yy<top+round(crop.height*sy))
                    assert mask.any()
                    with torch.no_grad():
                        heat,flags=model(torch.from_numpy(data)[None].to(device))
                        xy=expected_center(heat[:,0],torch.from_numpy(mask)[None].to(device),torch)[0].cpu().tolist()
                    point=to_source(inverse(xy,lb),transform)
                    if all(np.isfinite(point)) and 0<=point[0]<image.width and 0<=point[1]<image.height:
                        eye['pupil']=list(map(float,point))
                    eye['pupil_decoder']='expected_center';eye['pupil_transform']={'crop':transform,'letterbox':lb}
                    eye['visibility_warning']='Visibility head unreliable on occluded eyes; human QC required'
                out[side]=eye
        result[row['sha256']]=out
    return result
