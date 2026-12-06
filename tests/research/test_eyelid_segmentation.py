import torch
from PIL import Image,ImageDraw
from research.hirschberg_localization.eyelid_segmentation import EyelidUNet,predict_mask

class BrightMask(torch.nn.Module):
    def forward(self,x):return (x[:,:1]-.5)*40

def test_network_outputs_single_eye_opening_logit_mask():
    torch.set_num_threads(2);m=EyelidUNet().eval()
    with torch.no_grad():assert m(torch.zeros(1,3,192,192)).shape==(1,1,192,192)

def test_right_eye_flip_is_inverted_back_to_source_pixels():
    im=Image.new('RGB',(120,60));ImageDraw.Draw(im).rectangle((80,20,95,40),fill='white')
    pts,mask,meta=predict_mask(BrightMask(),im,[60,0,120,60],'image_right')
    assert len(pts)>=3 and mask.shape==(60,60)
    assert all(78<=x<=97 and 18<=y<=42 for x,y in pts)
    assert meta['crop']['horizontal_flip'] and meta['human_review_required']

def test_empty_mask_cannot_supply_a_contour():
    pts,_,meta=predict_mask(BrightMask(),Image.new('RGB',(60,40)),[0,0,60,40],'image_left')
    assert pts==[] and not meta['clinical_validated']
