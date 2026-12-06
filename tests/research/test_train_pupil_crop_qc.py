import pytest
from scripts.audit_hirschberg_train_pupil_qc import geometry_metrics


def test_flipped_anisotropic_letterbox_roundtrip_and_content_margin():
    t={'bbox':[101,0,202,40],'horizontal_flip':True,'crop_width':101}
    m=geometry_metrics([180.,10.],t,(192/101,76/40,0,58),101,40)
    assert m['local_xy']==[21.,10.] and m['roundtrip_error']<1e-12
    assert m['margin_input_px']==pytest.approx(19.) and m['inside_crop']


def test_padding_does_not_hide_content_edge_and_outside_point():
    t={'bbox':[0,0,100,30],'horizontal_flip':False,'crop_width':100}
    m=geometry_metrics([50.,0.],t,(1.92,1.9,0,67),100,30)
    assert m['margin_input_px']==0 and m['heat_xy'][1]==67
    assert not geometry_metrics([100.,15.],t,(1.92,1.9,0,67),100,30)['inside_crop']
