import numpy as np
import pytest
from scripts.train_pupil_color_features import color_features, add_color_inputs


def test_features_ignore_padding_and_preserve_shape():
    rgb=np.full((32,32,3),100,np.uint8)
    valid=np.zeros((32,32),bool);valid[4:28,2:30]=True
    a=color_features(rgb,valid)
    rgb[~valid]=255
    b=color_features(rgb,valid)
    assert a.shape==(4,32,32) and a.dtype==np.float32
    assert np.array_equal(a,b) and not a[:,~valid].any()
    assert np.isfinite(a).all() and 0<=a.min()<=a.max()<=1


def test_local_contrast_highlights_dark_region():
    rgb=np.full((32,32,3),200,np.uint8);rgb[13:19,13:19]=20
    a=color_features(rgb,np.ones((32,32),bool))
    assert a[3,15,15]>a[3,2,2]


def test_expansion_preserves_rgb_prior_coordinate_weights():
    torch=pytest.importorskip('torch')
    from scripts.hirschberg_localizer import network
    torch.set_num_threads(2);torch.manual_seed(7)
    model=network(torch,True,2)
    model.e1[0]=torch.nn.Conv2d(6,16,3,padding=1)
    model.eval();x=torch.rand(1,4,16,16)
    with torch.no_grad():before=model(x)
    add_color_inputs(model,torch)
    with torch.no_grad():after=model(torch.cat((x,torch.rand(1,4,16,16)),1))
    assert all(torch.allclose(a,b,atol=1e-6) for a,b in zip(before,after))
