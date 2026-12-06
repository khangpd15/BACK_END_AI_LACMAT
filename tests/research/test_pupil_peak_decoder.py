import torch
from research.hirschberg_localization.pupil_peak_decoder import peak_center


def test_secondary_peak_cannot_pull_center_between_distant_modes():
    a=torch.full((1,40,40),-30.);a[0,12,10]=10.;a[0,12,30]=9.9
    p=peak_center(a,torch.ones_like(a,dtype=torch.bool),torch)[0]
    assert torch.allclose(p,torch.tensor([10.,12.]),atol=.01)


def test_padding_peak_is_excluded():
    a=torch.zeros((1,40,40));a[0,0,0]=100.;a[0,20,20]=15.
    valid=torch.ones_like(a,dtype=torch.bool);valid[:,:10]=False
    p=peak_center(a,valid,torch)[0]
    assert torch.allclose(p,torch.tensor([20.,20.]),atol=.01)


def test_symmetric_subpixel_distribution():
    yy,xx=torch.meshgrid(torch.arange(40.),torch.arange(40.),indexing='ij')
    a=-((xx-20.25)**2+(yy-19.5)**2)/2
    p=peak_center(a[None],torch.ones((1,40,40),dtype=torch.bool),torch)[0]
    assert torch.allclose(p,torch.tensor([20.25,19.5]),atol=.01)
