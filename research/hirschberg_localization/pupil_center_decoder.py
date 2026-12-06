"""Differentiable center of spatial pupil probability within valid image content."""
def expected_center(logits, valid_mask, torch):
    # logits B,H,W; padding is excluded, never anatomy or iris hard-masked.
    h,w=logits.shape[-2:]
    probs=logits.masked_fill(~valid_mask,-1e9).flatten(1).softmax(-1).reshape_as(logits)
    yy,xx=torch.meshgrid(torch.arange(h,device=logits.device,dtype=logits.dtype),torch.arange(w,device=logits.device,dtype=logits.dtype),indexing='ij')
    return torch.stack(((probs*xx).sum((1,2)),(probs*yy).sum((1,2))),1)
