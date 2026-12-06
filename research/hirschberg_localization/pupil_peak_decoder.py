"""Experimental local expectation, not a pupil/iris anatomical constraint."""
def peak_center(logits, valid_mask, torch, radius=8):
    # Radius fixed before audit: ceil(3 * training target sigma=2.5).
    h,w=logits.shape[-2:]
    masked=logits.masked_fill(~valid_mask,-1e9)
    indices=masked.flatten(1).argmax(1)
    cy,cx=indices//w,indices%w
    yy,xx=torch.meshgrid(torch.arange(h,device=logits.device,dtype=logits.dtype),torch.arange(w,device=logits.device,dtype=logits.dtype),indexing='ij')
    region=valid_mask & ((xx[None]-cx[:,None,None])**2+(yy[None]-cy[:,None,None])**2<=radius**2)
    probabilities=masked.masked_fill(~region,-1e9).flatten(1).softmax(1).reshape_as(logits)
    return torch.stack(((probabilities*xx).sum((1,2)),(probabilities*yy).sum((1,2))),1)
