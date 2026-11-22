"""Read-only TRAIN/VAL runtime collection for a matched feature-contract comparison."""
import argparse
import io
import hashlib
import json
import sys
import time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))


def main(args):
    import torch
    from PIL import Image
    from app.hirschberg_runtime.scripts.hirschberg_engine import Engine
    from research.resnet50_geometry_adapter import JointGeometryClassifier,circle_pupil_features
    torch.set_num_threads(4);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    if args.output.exists():raise ValueError('Never overwrite comparison')
    manifest=json.loads(args.manifest.read_text(encoding='utf-8'))
    if any(r['split'] not in ('train','val') for r in manifest):raise ValueError('TEST not allowed in development collector')
    if any(r['orientation'] not in ('unmirrored','mirrored') for r in manifest):raise ValueError('Verified orientation required')
    ck=torch.load(args.classifier,map_location='cpu',weights_only=True)
    lc=torch.load(args.localizer,map_location='cpu',weights_only=True)
    with args.localizer.open('rb') as stream:localizer_sha=hashlib.file_digest(stream,'sha256').hexdigest()
    joint=JointGeometryClassifier(ck,lc,'joint48_v1',localizer_sha256=localizer_sha)
    engine=Engine();assert not engine.frozen_rois
    output=[];started=time.monotonic()
    for i,row in enumerate(manifest,1):
        with Path(row['source']).open('rb') as stream:
            if hashlib.file_digest(stream,'sha256').hexdigest()!=row['image_sha256']:raise ValueError('Input image changed')
        with Image.open(row['source']) as im:
            if im.getexif().get(274,1)!=1:raise ValueError('Normalize EXIF explicitly before evaluation')
            image=im.convert('RGB')
        # Same canonicalization used by classifier training; no GT ROI/landmark is read.
        if row['orientation']=='mirrored':image=image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        encoded=io.BytesIO();image.save(encoded,format='PNG')
        record=engine.process(encoded.getvalue(),'evaluation.png','unmirrored','auto',args.fixation,'evaluation_manifest')
        tensor,geometry,points=joint.features(image,record,'unmirrored')
        hybrid_geometry=circle_pupil_features(geometry,record,*image.size,'unmirrored')
        prediction=joint.predict(image,{'orientation':'unmirrored'})
        output.append({'relative_path':row['relative_path'],'subject_id':row['subject_id'],'image_sha256':row['image_sha256'],
                       'split':row['split'],'reference_label':row['class_label'],'record':record,
                       'geometry_joint48':geometry.tolist(),'geometry_circle48':hybrid_geometry.tolist(),
                       'joint_landmarks_canonical':points,'joint_seed42_prediction':prediction})
        if i%10==0:print(json.dumps({'collected':i,'total':len(manifest),'seconds':time.monotonic()-started}),flush=True)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x',encoding='utf-8') as stream:
        json.dump(output,stream,ensure_ascii=False,indent=2)
    print(json.dumps({'complete':True,'records':len(output),'seconds':time.monotonic()-started}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--classifier',type=Path,required=True);p.add_argument('--localizer',type=Path,required=True)
    p.add_argument('--fixation',choices=('unknown','confirmed','offaxis'),default='unknown',
                   help='Use confirmed only with verified straight-source fixation metadata.')
    main(p.parse_args())
