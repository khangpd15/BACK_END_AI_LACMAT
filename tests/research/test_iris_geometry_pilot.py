import torch
from PIL import Image

from scripts.hirschberg_iris_geometry_pilot import tight_box, predict_geometry, metric


def test_tight_crop_uses_prediction_and_stays_inside_its_eye_half():
    assert tight_box([0,0,100,60],[50,30],200,60)==[20,12,80,48]
    assert tight_box([0,0,100,60],[2,2],200,60)==[0,0,60,36]
    assert tight_box([0,0,100,60],[101,30],200,60) is None


def test_decoding_handles_mirrored_eye_and_letterbox_without_swapping_edges():
    class FixedModel:
        def __call__(self,x):
            return torch.tensor([[.25,.5,.75,.5]])
    image=Image.new('RGB',(200,100));eye={'bbox':[80,20,180,80]}
    for side in ('image_left','image_right'):
        points=predict_geometry(FixedModel(),image,eye,side,torch,'cpu')
        assert points[0][0]<points[1][0]
        assert all(80<=x<180 and 20<=y<80 for x,y in points)
        assert abs(points[0][1]-points[1][1])<1e-8
    assert predict_geometry(FixedModel(),image,{'bbox':None},'image_left',torch,'cpu') is None


def test_metric_does_not_turn_missing_proposals_into_zero_error():
    assert metric(None,[[10,10],[30,10]]) is None
    assert metric([[12,10],[32,10]],[[10,10],[30,10]])=={
        'edge_error_px':2,'center_error_px':2,'diameter_error_px':0,'relative_diameter_error':0}
