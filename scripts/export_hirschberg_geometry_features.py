"""Export reviewed radius-normalized features; no training and no annotation writes."""
import argparse
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.workspace_paths import resolve_workspace_path
from research.hirschberg_localization.data import ROOT,latest,readiness,image_path,sha
from research.hirschberg_localization.geometry import vector,radius_from_endpoints
from research.hirschberg_localization.eye_crops import crop_conflicts
from scripts.hirschberg_localizer import network
from scripts.hirschberg_eye_localizer import predict_eyes

FEATURES=('od_nasal','od_vertical','os_nasal','os_vertical','nasal_difference','vertical_difference')


def features(vectors):
    od,os=vectors['od'],vectors['os']
    if any(v is None or v['nasal_dx_over_iris_radius'] is None for v in (od,os)):
        return None
    a,b,c,d=od['nasal_dx_over_iris_radius'],od['dy_over_iris_radius'],os['nasal_dx_over_iris_radius'],os['dy_over_iris_radius']
    return dict(zip(FEATURES,(a,b,c,d,a-c,b-d)))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reviews',type=Path,default=resolve_workspace_path(ROOT/'data/processed/hirschberg_localization_split_verified_v1.jsonl'))
    parser.add_argument('--scales',type=Path,default=resolve_workspace_path(ROOT/'data/processed/hirschberg_iris_scale_reviews.jsonl'))
    parser.add_argument('--checkpoint',type=Path,default=resolve_workspace_path(ROOT/'research/hirschberg_localization/runs/eye_crop_192_v1/best.pt'))
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--device',default='cpu')
    args=parser.parse_args()
    summary_path=args.output.with_suffix('.summary.json')
    if args.output.exists() or summary_path.exists():parser.error('Refusing to overwrite feature export')
    rows,gate=readiness(args.reviews)
    if not gate['ready']:parser.error(json.dumps(gate))
    scales=latest(args.scales)
    import torch
    from PIL import Image
    checkpoint=torch.load(args.checkpoint,map_location=args.device,weights_only=True)
    if checkpoint['architecture']!='tiny_unet_eye_v3':parser.error('Expected v3 per-eye candidate')
    model=network(torch,spatial_logits=True,targets=2).to(args.device)
    model.load_state_dict(checkpoint['state_dict']);model.eval()
    exported=[];excluded={}
    for row in rows:
        # No new use of previously viewed test for development feature export.
        if row['split']=='test':continue
        path=row['relative_path'];scale=scales.get(path)
        if not scale or scale.get('decision')!='accepted' or scale.get('image_sha256')!=row['image_sha256']:
            excluded[path]='missing/mismatched accepted scale';continue
        if not all(scale['scale_valid'].get(e) for e in ('od','os')):
            excluded[path]='bilateral iris scale unavailable';continue
        if not all(p['visibility']=='visible' for p in row['points'].values()):
            excluded[path]='essential pupil/reflex not visible';continue
        with Image.open(image_path(path)) as im:image=im.convert('RGB')
        if crop_conflicts(row,image):excluded[path]='orientation/crop conflict';continue
        radii={e:radius_from_endpoints(scale['iris_endpoints'].get(e+'_iris_left'),scale['iris_endpoints'].get(e+'_iris_right'),image.width,image.height) for e in ('od','os')}
        if any(r is None for r in radii.values()):excluded[path]='incomplete iris endpoints';continue
        pred=predict_eyes(model,image,row['orientation'],checkpoint['size'],torch,args.device)
        truth={e:vector(row['points'][e+'_pupil']['xy'],row['points'][e+'_reflex']['xy'],e,row['orientation'],radii[e]) for e in radii}
        predicted={e:vector(pred[e+'_pupil']['peak_xy'],pred[e+'_reflex']['peak_xy'],e,row['orientation'],radii[e]) for e in radii}
        exported.append({'relative_path':path,'subject_id':row['subject_id'],'split':row['split'],'class_label':row['class_label'],
                         'od_iris_radius_px':radii['od'],'os_iris_radius_px':radii['os'],
                         'cnn_all_points_visible':all(p['visibility']=='visible' and p['in_image'] for p in pred.values()),
                         **{'reference_'+k:v for k,v in features(truth).items()},
                         **{'cnn_'+k:v for k,v in features(predicted).items()}})
    args.output.parent.mkdir(parents=True,exist_ok=True)
    columns=['relative_path','subject_id','split','class_label','od_iris_radius_px','os_iris_radius_px','cnn_all_points_visible']+[prefix+k for prefix in ('reference_','cnn_') for k in FEATURES]
    with args.output.open('x',encoding='utf-8-sig',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=columns);writer.writeheader();writer.writerows(exported)
    from collections import Counter
    summary={'feature_rows':len(exported),'by_split':dict(Counter(r['split'] for r in exported)),
             'classes_by_split':{s:dict(Counter(r['class_label'] for r in exported if r['split']==s)) for s in ('train','val')},
             'excluded':excluded,'reference_center':'pupil','normalization':'iris_radius','scale_source':'human-reviewed endpoints',
             'runtime_automatic_scale_estimator_available':False,'classifier_trained':False,
             'requires_more_training_subjects':True,'reviews_sha256':sha(args.reviews),'scales_sha256':sha(args.scales),'checkpoint_sha256':sha(args.checkpoint),
             'warning':'Reference features and CNN features both use manual scale. Classifier evaluation is pending; do not substitute reference centers for CNN inference.'}
    summary_path.write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in summary.items() if k!='excluded'},indent=2))


if __name__=='__main__':main()
