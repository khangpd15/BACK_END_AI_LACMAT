"""Translate image/prior, targets and content mask together, without wraparound."""
def shifted(value, dx, dy, torch):
    out=torch.roll(value,shifts=(dy,dx),dims=(-2,-1)).clone()
    if dy>0:out[..., :dy,:]=0
    elif dy<0:out[...,dy:,:]=0
    if dx>0:out[...,:,:dx]=0
    elif dx<0:out[..., :,dx:]=0
    return out


def translate_batch(parts, shifts, torch):
    x,target,visible,flags,points,valid=[v.clone() for v in parts]
    for i,(dx,dy) in enumerate(shifts):
        x[i]=shifted(x[i],dx,dy,torch)
        target[i]=shifted(target[i],dx,dy,torch)
        valid[i]=shifted(valid[i],dx,dy,torch)
        points[i]+=points.new_tensor([dx,dy])
        h,w=valid.shape[-2:]
        if not (0<=points[i,0]<w and 0<=points[i,1]<h) and visible[i].item()>0:
            visible[i]=0
            flags[i]=2  # Synthetic view no longer contains the previously visible pupil.
    return [x,target,visible,flags,points,valid]
