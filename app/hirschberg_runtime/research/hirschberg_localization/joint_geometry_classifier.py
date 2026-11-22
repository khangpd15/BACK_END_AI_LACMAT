"""Matched ResNet50/geometry inference; Engine applies input/capture/QC guards.

Direct adapter predictions have NOT passed those guards and remain research-only.
"""
import math
import numpy as np
import torch
from torch import nn
from PIL import Image

from app.hirschberg_runtime.research.hirschberg_localization.resnet_reference import resnet
from app.hirschberg_runtime.scripts.hirschberg_localizer import network

CLASSES=['normal','esotropia','exotropia']
TARGETS=tuple(f'{side}_{kind}' for side in ('od','os')
              for kind in ('pupil','reflex','iris_left','iris_right','iris_top','iris_bottom'))
FEATURE_METHODS=('joint48_v1','joint48_circle_pupil_v1')


def prepare_image(image,size=192):
    width,height=image.size
    factor=min(size/width,size/height)
    w,h=max(1,round(width*factor)),max(1,round(height*factor))
    left,top=(size-w)//2,(size-h)//2
    canvas=Image.new('RGB',(size,size));canvas.paste(image.resize((w,h)),(left,top))
    return torch.from_numpy(np.asarray(canvas,dtype='float32').transpose(2,0,1)/255),(w/width,h/height,left,top)


def decode_features(maps,width,height,transform):
    """Exact training decoder: source-normalized x/y, entropy confidence, in-image validity."""
    size=maps.shape[-1];probability=maps.flatten(1).softmax(-1);indices=probability.argmax(-1)
    entropy=-(probability*probability.clamp_min(1e-12).log()).sum(-1)/math.log(size*size)
    sx,sy,left,top=transform;points={};features=[]
    for index,key in enumerate(TARGETS):
        y,x=divmod(int(indices[index]),size)
        patch=probability[index].reshape(size,size)
        x0,x1,y0,y1=max(0,x-2),min(size,x+3),max(0,y-2),min(size,y+3)
        weight=patch[y0:y1,x0:x1];mass=weight.sum().clamp_min(1e-12)
        px=float((weight*torch.arange(x0,x1,device=maps.device)[None,:]).sum()/mass)
        py=float((weight*torch.arange(y0,y1,device=maps.device)[:,None]).sum()/mass)
        cx,cy=(px-left)/sx,(py-top)/sy
        valid=0<=cx<width and 0<=cy<height
        features.extend([cx/width if valid else 0.,cy/height if valid else 0.,
                         float((1-entropy[index]).clamp(0,1)),float(valid)])
        points[key]=[cx,cy] if valid else None
    return points,torch.tensor(features,dtype=torch.float32)


def circle_pupil_features(features,record,width,height,orientation):
    if orientation not in ('unmirrored','mirrored'):
        raise ValueError('Verified orientation required')
    result=features.clone()
    for index,side in ((0,'image_left'),(6,'image_right')):
        if orientation=='mirrored':side='image_right' if side=='image_left' else 'image_left'
        eye=record.get('eyes',{}).get(side,{})
        point=eye.get('pupil');raw=eye.get('raw_predictions',{}).get('pupil',{})
        valid=(raw.get('branch')=='pupil_boundary' and raw.get('in_crop_and_source') is True
               and isinstance(point,(list,tuple)) and len(point)==2
               and all(isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v) for v in point)
               and 0<=point[0]<width and 0<=point[1]<height)
        values=[0.,0.,0.,0.]
        if valid:
            probabilities=raw.get('visibility_probabilities',[])
            if len(probabilities)!=3 or not all(math.isfinite(v) and 0<=v<=1 for v in probabilities):
                raise ValueError('Missing pupil-boundary visibility feature')
            x=width-1-point[0] if orientation=='mirrored' else point[0]
            values=[x/width,point[1]/height,float(probabilities[0]),1.]
        result[index*4:index*4+4]=torch.tensor(values)
    return result


class ImageGeometryResNet50(nn.Module):
    def __init__(self,dropout=0.):
        super().__init__();self.image=resnet('resnet50');self.image.fc=nn.Identity()
        self.geometry=nn.Sequential(nn.Linear(48,32),nn.SiLU(),nn.Dropout(dropout))
        self.head=nn.Sequential(nn.Linear(2080,64),nn.SiLU(),nn.Dropout(dropout),nn.Linear(64,3))
        self.register_buffer('imagenet_mean',torch.tensor([.485,.456,.406])[None,:,None,None])
        self.register_buffer('imagenet_std',torch.tensor([.229,.224,.225])[None,:,None,None])

    def forward(self,image,geometry):
        appearance=self.image((image-self.imagenet_mean)/self.imagenet_std)
        return self.head(torch.cat((appearance,self.geometry(geometry)),dim=1))


class JointGeometryClassifier:
    def __init__(self,classifier,localizer,feature_method='joint48_v1',device='cpu',localizer_sha256=None,
                 pupil_sha256=None,eye_roi_sha256=None):
        if feature_method not in FEATURE_METHODS:raise ValueError('Unknown feature contract')
        if classifier.get('class_order')!=CLASSES:raise ValueError('Classifier class order mismatch')
        if classifier.get('size')!=192 or localizer.get('size')!=192:raise ValueError('Expected matched192 input')
        if localizer.get('target_order')!=list(TARGETS):raise ValueError('Localizer target order mismatch')
        if not localizer_sha256 or classifier.get('localizer_sha256')!=localizer_sha256:
            raise ValueError('Classifier/localizer feature provenance mismatch')
        if classifier['config'].get('feature_method','joint48_v1')!=feature_method:
            raise ValueError('Classifier feature method mismatch')
        if feature_method=='joint48_circle_pupil_v1':
            for name,value in (('circle_pupil_sha256',pupil_sha256),('eye_roi_sha256',eye_roi_sha256)):
                if not value or classifier['config'].get(name)!=value:
                    raise ValueError('Pupil/ROI feature provenance mismatch')
        mean,std=classifier['geometry_mean'],classifier['geometry_std']
        if tuple(mean.shape)!=(48,) or tuple(std.shape)!=(48,) or not torch.isfinite(mean).all() or not torch.isfinite(std).all() or not (std>0).all():
            raise ValueError('Invalid TRAIN geometry normalizer')
        self.device=device;self.feature_method=feature_method
        self.mean,self.std=mean.to(device),std.to(device)
        self.model=ImageGeometryResNet50(classifier['config']['dropout']).to(device)
        self.model.load_state_dict(classifier['state_dict'],strict=True);self.model.eval()
        self.localizer=network(torch,spatial_logits=True,targets=12).to(device)
        self.localizer.load_state_dict(localizer['state_dict'],strict=True);self.localizer.eval()

    def features(self,image,record=None,orientation='unmirrored'):
        if orientation not in ('unmirrored','mirrored'):raise ValueError('Verified orientation required')
        canonical=image.transpose(Image.Transpose.FLIP_LEFT_RIGHT) if orientation=='mirrored' else image
        tensor,transform=prepare_image(canonical)
        with torch.inference_mode():maps,_=self.localizer(tensor[None].to(self.device))
        points,geometry=decode_features(maps[0].cpu(),*canonical.size,transform)
        if self.feature_method=='joint48_circle_pupil_v1':
            if record is None:raise ValueError('Matched pupil-boundary record required')
            geometry=circle_pupil_features(geometry,record,*image.size,orientation)
        return tensor,geometry,points

    def predict(self,image,record):
        tensor,geometry,_=self.features(image,record,record.get('orientation'))
        if not torch.isfinite(geometry).all():raise ValueError('Nonfinite predicted geometry')
        with torch.inference_mode():
            scores=self.model(tensor[None].to(self.device),((geometry.to(self.device)-self.mean)/self.std)[None]).softmax(-1)[0].cpu().tolist()
        if not all(math.isfinite(v) and 0<=v<=1 for v in scores):raise ValueError('Nonfinite classifier output')
        proposal=CLASSES[max(range(3),key=lambda i:scores[i])]
        return {'status':'RESEARCH_ONLY_UNGUARDED','class_proposal':proposal,'uncalibrated_model_scores':dict(zip(CLASSES,scores)),
                'opening_branch_active':False,'clinical_diagnosis':None,'requires_human_review':True,
                'feature_method':self.feature_method,'classifier_called':True,
                'screening_proposal':'NO_ALIGNMENT_SIGN_DETECTED' if proposal=='normal' else 'POSSIBLE_ALIGNMENT_SIGN',
                'pseudostrabismus_supported':False}
