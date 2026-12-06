"""Deterministic bilateral half crops, not a learned detector. Never use target centers to crop."""
from PIL import Image


def crop_eye(image, eye, orientation):
    if eye not in ('od', 'os') or orientation not in ('unmirrored', 'mirrored'):
        raise ValueError('Verified anatomical eye and orientation required')
    left = (eye=='od') == (orientation=='unmirrored')
    midpoint = image.width//2
    bbox = (0, 0, midpoint, image.height) if left else (midpoint, 0, image.width, image.height)
    crop = image.crop(bbox)
    flip = not left
    if flip:
        crop = crop.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    return crop, {'bbox':bbox, 'horizontal_flip':flip, 'crop_width':crop.width}


def to_crop(xy, transform):
    x,y = xy[0]-transform['bbox'][0],xy[1]-transform['bbox'][1]
    if transform['horizontal_flip']:
        x=transform['crop_width']-1-x
    return [x,y]


def to_source(xy, transform):
    x,y=xy
    if transform['horizontal_flip']:
        x=transform['crop_width']-1-x
    return [x+transform['bbox'][0],y+transform['bbox'][1]]


def crop_conflicts(row, image):
    conflicts=[]
    for eye in ('od', 'os'):
        _,t=crop_eye(image,eye,row['orientation'])
        x0,y0,x1,y1=t['bbox']
        for kind in ('pupil','reflex'):
            key=eye+'_'+kind
            p=row['points'][key]
            if p['visibility']=='visible' and not (x0<=p['xy'][0]<x1 and y0<=p['xy'][1]<y1):
                conflicts.append(key)
    return conflicts
