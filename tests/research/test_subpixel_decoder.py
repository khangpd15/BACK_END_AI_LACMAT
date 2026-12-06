import numpy as np
import pytest
from scripts.audit_hirschberg_subpixel_decoder import decode


def test_quadratic_off_grid_peak_recovers_analytic_center():
    yy,xx=np.mgrid[:15,:17];logits=-((xx-7.3)**2+(yy-8.2)**2)/(2*2.5**2)
    peak,status=decode(logits,'quadratic_subpixel')
    assert peak==pytest.approx([7.3,8.2]) and status=='refined'
    assert decode(logits,'argmax')[0]==[7.,8.]


def test_border_and_flat_fall_back_without_out_of_bounds():
    logits=np.zeros((5,5));assert decode(logits,'quadratic_subpixel')==([0.,0.],'border_fallback')
    logits[0,3]=10;assert decode(logits,'quadratic_subpixel')[0]==[3.,0.]


def test_shallow_axis_is_safe_and_pair_identical_maps_stay_coincident():
    yy,xx=np.mgrid[:7,:7];logits=-(xx-3.4)**2*1e-8-(yy-3.2)**2
    peak,status=decode(logits,'quadratic_subpixel');assert peak==pytest.approx([3.,3.2]) and status=='curvature_axis_fallback'
    assert peak==decode(logits.copy(),'quadratic_subpixel')[0]
    with pytest.raises(ValueError):decode(np.full((2,2),np.nan),'quadratic_subpixel')
