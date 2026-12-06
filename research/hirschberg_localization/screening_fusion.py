"""Research image/geometry screening; raw scores are not disease probabilities."""
import math
import numpy as np
import torch
from torch import nn
from PIL import Image
from research.hirschberg_localization.resnet_reference import resnet

CLASSES=['normal','esotropia','exotropia']
FEATURES=['left_dx_R','left_dy_R','right_dx_R','right_dy_R','common_dx_R','common_dy_R',
          'difference_dx_R','difference_dy_R','radius_min_over_max','left_valid','right_valid']


def geometry(proposal, width, height):
    vectors=[];radii=[];valid=[]
    for side in ('image_left','image_right'):
        eye=proposal.get(side,{})
        points=[eye.get(k) for k in ('pupil','reflex','iris_left','iris_right')]
        ok=all(isinstance(p,list) and len(p)==2 and all(isinstance(v,(int,float)) and math.isfinite(v) for v in p)
               and 0<=p[0]<width and 0<=p[1]<height for p in points)
        radius=math.dist(points[2],points[3])/2 if ok else 0
        ok=bool(ok and radius>0)
        vectors.append([(points[1][j]-points[0][j])/radius for j in (0,1)] if ok else [0.,0.])
        radii.append(radius if ok else 0.);valid.append(float(ok))
    left,right=vectors
    pair=all(valid)
    common=[(a+b)/2 for a,b in zip(left,right)] if pair else [0.,0.]
    difference=[a-b for a,b in zip(left,right)] if pair else [0.,0.]
    return np.array(left+right+common+difference+[min(radii)/max(radii) if pair else 0.]+valid,np.float32)


def image_panel(image, proposal):
    out=Image.new('RGB',(224,224));transforms=[]
    for index,side in enumerate(('image_left','image_right')):
        box=proposal.get(side,{}).get('bbox')
        if not box or not all(isinstance(x,(float,int)) and math.isfinite(x) for x in box) or not (
            0<=box[0]<box[2]<=image.width and 0<=box[1]<box[3]<=image.height):
            raise ValueError('missing_or_invalid_eye_crop:'+side)
        crop=image.crop(box);w,h=crop.size;scale=min(224/w,112/h)
        nw,nh=max(1,round(w*scale)),max(1,round(h*scale));x,y=(224-nw)//2,index*112+(112-nh)//2
        out.paste(crop.resize((nw,nh),Image.Resampling.BILINEAR),(x,y))
        transforms.append({'side':side,'bbox':box,'scale_xy':[nw/w,nh/h],'offset_xy':[x,y]})
    return out,transforms


def tensor(image):
    a=np.asarray(image,np.float32).transpose(2,0,1)/255
    return torch.from_numpy((a-np.array([.485,.456,.406],np.float32)[:,None,None])/
                           np.array([.229,.224,.225],np.float32)[:,None,None])


def normalize_features(features,mean,std):
    z=(features[:9]-np.asarray(mean,np.float32))/np.asarray(std,np.float32)
    # Missing geometry is explicitly masked, not replaced by manual targets.
    z[:2]*=features[9];z[2:4]*=features[10];z[4:]*=features[9]*features[10]
    return np.r_[z,features[9:]].astype(np.float32)


class ScreeningFusion(nn.Module):
    def __init__(self):
        super().__init__();self.image=resnet('resnet50');self.image.fc=nn.Identity()
        self.biometry=nn.Sequential(nn.Linear(11,32),nn.ReLU())
        self.fusion=nn.Sequential(nn.Linear(2080,128),nn.ReLU(),nn.Linear(128,3))
    def forward(self,image,features):
        return self.fusion(torch.cat((self.image(image),self.biometry(features)),dim=1))


def infer(model, image, proposal, mean, std, device='cpu'):
    features=geometry(proposal,*image.size)
    if not all(features[-2:]):
        return {'status':'INCONCLUSIVE','reason':'missing_or_invalid_bilateral_geometry','scores':None}
    try:panel,_=image_panel(image,proposal)
    except ValueError as e:return {'status':'INCONCLUSIVE','reason':str(e),'scores':None}
    with torch.no_grad():
        scores=model(tensor(panel)[None].to(device),torch.from_numpy(normalize_features(features,mean,std))[None].to(device)).softmax(1)[0].cpu().tolist()
    label=CLASSES[max(range(3),key=lambda j:scores[j])]
    return {'status':'HUMAN_REVIEW','class_proposal':label,'uncalibrated_model_scores':dict(zip(CLASSES,scores)),
            'screening_proposal':'NO_ALIGNMENT_SIGN_DETECTED' if label=='normal' else 'POSSIBLE_ALIGNMENT_SIGN',
            'clinical_diagnosis':None,'pseudostrabismus_supported':False,
            'warning':'Research only; valid coordinates do not establish correct landmarks or clinical validity.'}
