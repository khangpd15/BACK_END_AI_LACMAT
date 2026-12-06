"""Paper-inspired HSV pupil proposals. Independent experiment, never runtime default."""
import math
import numpy as np
import cv2


def correct_extrema(contour,reflex):
    """Eq9-12 inspired equal-diameter correction; not a general rhombus theorem."""
    points=np.asarray(contour,dtype=float).reshape(-1,2)
    ext=np.array([points[points[:,0].argmin()],points[points[:,0].argmax()],points[points[:,1].argmin()],points[points[:,1].argmax()]])
    a,b,c,d=ext.copy();index=int(np.linalg.norm(ext-np.array(reflex),axis=1).argmin())
    if index in (0,1):
        diameter=np.linalg.norm(c-d);radicand=diameter**2-(a[1]-b[1])**2
        if radicand<0:return None,'invalid_radicand'
        if index==0:ext[0,0]=b[0]-math.sqrt(radicand)
        else:ext[1,0]=a[0]+math.sqrt(radicand)
    else:
        diameter=np.linalg.norm(a-b);radicand=diameter**2-(c[0]-d[0])**2
        if radicand<0:return None,'invalid_radicand'
        if index==2:ext[2,1]=d[1]-math.sqrt(radicand)
        else:ext[3,1]=c[1]+math.sqrt(radicand)
    if not (ext[0,0]<ext[1,0] and ext[2,1]<ext[3,1]):return None,'invalid_extents'
    return ext.astype(np.float32).reshape(-1,1,2),'corrected_'+str(index)


def refine(crop,pupil,reflex,sx,sy,corrected=True):
    """Input: canonical RGB eye + CNN local source points. No human GT/iris radius."""
    if sx<=0 or sy<=0:raise ValueError('Positive scales required')
    width,height=crop.size
    if not all(math.isfinite(x) for point in (pupil,reflex) for x in point):return None,{'reason':'nonfinite_seed'}
    # Fixed64x64 input-pixel seed window; paper trim20% each x,24% each y.
    x0,y0=math.floor(pupil[0]-32/sx),math.floor(pupil[1]-32/sy)
    x1,y1=math.ceil(pupil[0]+32/sx),math.ceil(pupil[1]+32/sy)
    if not (0<=x0<x1<=width and 0<=y0<y1<=height):return None,{'reason':'seed_window_outside_crop'}
    dx,dy=math.floor(.2*(x1-x0)),math.floor(.24*(y1-y0));x0+=dx;x1-=dx;y0+=dy;y1-=dy
    rgb=np.asarray(crop)[y0:y1,x0:x1];mask=cv2.inRange(cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV),np.array([30,0,0],np.uint8),np.array([179,255,100],np.uint8))
    contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    info={'roi_xyxy':[x0,y0,x1,y1],'mask_nonzero':int(np.count_nonzero(mask))}
    if not contours:return None,{**info,'reason':'no_contour'}
    contour=max(contours,key=cv2.contourArea);area=float(cv2.contourArea(contour));x,y,w,h=cv2.boundingRect(contour)
    perimeter=cv2.arcLength(contour,True);circularity=4*math.pi*area/(perimeter**2) if perimeter else 0
    info.update(area_source_px=area,circularity=circularity,contour_bbox=[x,y,w,h])
    # Explicit additions to the paper, fixed engineering gates; not clinical QC.
    if x==0 or y==0 or x+w>=rgb.shape[1] or y+h>=rgb.shape[0]:return None,{**info,'reason':'contour_touches_ROI_border'}
    if area*sx*sy<4 or circularity<.5 or not .5<=w*sx/(h*sy)<=2:return None,{**info,'reason':'shape_or_area_gate'}
    if corrected:
        geometry,status=correct_extrema(contour,[reflex[0]-x0,reflex[1]-y0]);info['correction']=status
        if geometry is None:return None,{**info,'reason':status}
        if np.any(geometry[:,:,0]<0) or np.any(geometry[:,:,0]>=rgb.shape[1]) or np.any(geometry[:,:,1]<0) or np.any(geometry[:,:,1]>=rgb.shape[0]):return None,{**info,'reason':'corrected_extents_outside_ROI'}
    else:geometry=contour
    center,radius=cv2.minEnclosingCircle(geometry);proposal=[center[0]+x0,center[1]+y0]
    shift=math.hypot((proposal[0]-pupil[0])*sx,(proposal[1]-pupil[1])*sy);info.update(proposal_local_xy=proposal,shift_input_px=shift,radius_source_px=radius)
    if shift>8:return None,{**info,'reason':'shift_exceeds8inputpx'}
    return proposal,{**info,'reason':'accepted'}
