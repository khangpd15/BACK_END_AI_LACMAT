import torch

from scripts.hirschberg_review163_crop_aug_train import photometric, tight_records


def test_tight_roi_is_not_recentered_using_an_outside_label():
    eye={'bbox':[0,0,100,100],'iris_bbox':[20,20,60,60],
         'annotation':{'visibility':{'pupil':'visible','reflex':'visible'},'pupil':[90,90],'reflex':[92,91]}}
    original=[{'eyes':{'image_left':eye}}]
    revised=tight_records(original)
    assert revised[0]['eyes']['image_left']['bbox']==[20,20,60,60]
    assert not revised[0]['eyes']['image_left']['pupil_reflex_eligible']
    assert original[0]['eyes']['image_left']['bbox']==[0,0,100,100]
    assert revised[0]['eyes']['image_left']['annotation']==eye['annotation']


def test_photometric_views_preserve_shape_and_do_not_mutate_source_tensor():
    source=torch.linspace(0,1,3*16*16).reshape(1,3,16,16)
    saved=source.clone()
    assert torch.equal(photometric(source,1,1,0,torch),source)
    result=photometric(source,1.15,.9,.15,torch)
    assert result.shape==source.shape
    assert torch.isfinite(result).all() and result.min()>=0 and result.max()<=1
    assert torch.equal(source,saved)
