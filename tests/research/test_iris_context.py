from PIL import Image
from research.hirschberg_localization import iris_context as module


def test_context_keeps_source_pixels_and_clamps_at_image_boundary():
    assert module.square_height_context([10,20,110,60],120,90)==[10,0,110,90]
    assert module.square_height_context([10,40,90,60],120,160)==[10,10,90,90]


def test_accepted_original_never_retried(monkeypatch):
    calls=[]
    def predict(*args):
        calls.append(args[2]);return {'iris_left':[20,30]}
    monkeypatch.setattr(module,'predict_four',predict)
    result,meta=module.predict_with_context(None,Image.new('RGB',(120,160)),[10,40,90,60],'image_left',None,'cpu')
    assert result and len(calls)==1 and not meta['retry_used']


def test_rejected_original_gets_one_retry_without_clipping(monkeypatch):
    calls=[]
    def predict(*args):
        calls.append(args[2]);return None
    monkeypatch.setattr(module,'predict_four',predict)
    result,meta=module.predict_with_context(None,Image.new('RGB',(120,160)),[10,40,90,60],'image_left',None,'cpu')
    assert result is None and calls==[[10,40,90,60],[10,10,90,90]]
    assert meta['status']=='rejected_retry'


def test_context_reflects_exactly_with_half_open_crop_coordinates():
    box=[10,40,90,60];w,h=130,160
    a=module.square_height_context(box,w,h)
    b=module.square_height_context([w-box[2],box[1],w-box[0],box[3]],w,h)
    assert b==[w-a[2],a[1],w-a[0],a[3]]
