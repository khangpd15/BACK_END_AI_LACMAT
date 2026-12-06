import numpy as np
import pytest
from PIL import Image
from scripts.hirschberg_paper_pupil_refinement import correct_extrema,refine


def test_reflex_boundary_extension_repaired_under_equal_diameter_assumption():
    contour=np.array([[-8.,0.],[5.,0.],[0.,-5.],[0.,5.]],dtype=np.float32).reshape(-1,1,2)
    result,status=correct_extrema(contour,[-8.,0.])
    assert status=='corrected_0' and result[0,0].tolist()==pytest.approx([-5.,0.])


def test_source_offset_roundtrip_green_dark_pupil_without_GT():
    a=np.full((192,192,3),180,np.uint8);yy,xx=np.mgrid[:192,:192];a[(xx-98)**2+(yy-92)**2<=7**2]=[20,70,20]
    xy,info=refine(Image.fromarray(a),[96.,96.],[96.,92.],1.,1.,False)
    assert xy==pytest.approx([98.,92.],abs=.2) and info['reason']=='accepted'


def test_no_contour_and_clipped_seed_do_not_force_prediction():
    image=Image.new('RGB',(192,192),'white')
    assert refine(image,[96,96],[96,96],1,1)[0] is None
    assert refine(image,[5,5],[5,5],1,1)[1]['reason']=='seed_window_outside_crop'
