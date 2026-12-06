import numpy as np
from PIL import Image
from research.hirschberg_localization.screening_fusion import geometry,normalize_features,image_panel,infer


def proposal():
    eyes={}
    for side,x in [('image_left',50),('image_right',150)]:
        eyes[side]={'pupil':[x,50],'reflex':[x+2,50],'iris_left':[x-10,50],
                    'iris_right':[x+10,50],'bbox':[x-20,30,x+20,70]}
    return eyes


def test_same_direction_has_zero_differential_and_nonzero_common():
    f=geometry(proposal(),200,100)
    assert np.allclose(f[4:6],[.2,0])
    assert np.allclose(f[6:8],[0,0])
    assert np.allclose(f[-2:],[1,1])


def test_missing_landmark_abstains_without_calling_model():
    p=proposal();p['image_left']['reflex']=None
    result=infer(None,Image.new('RGB',(200,100)),p,[0]*9,[1]*9)
    assert result['status']=='INCONCLUSIVE' and result['scores'] is None


def test_nonfinite_or_outside_source_invalidates_geometry():
    p=proposal();p['image_left']['reflex']=[float('nan'),10]
    assert geometry(p,200,100)[-2]==0
    p['image_left']['reflex']=[200,10]
    assert geometry(p,200,100)[-2]==0


def test_missing_geometry_does_not_become_normalized_fake_measurement():
    f=np.zeros(11,np.float32);f[10]=1
    z=normalize_features(f,np.ones(9),np.ones(9))
    assert np.allclose(z[:2],0) and np.allclose(z[4:9],0)


def test_panels_preserve_crop_aspect_and_source_offsets():
    p=proposal();p['image_left']['bbox']=[0,20,100,70]
    panel,t=image_panel(Image.new('RGB',(200,100)),p)
    assert panel.size==(224,224)
    assert t[0]['bbox']==[0,20,100,70]
    assert t[0]['scale_xy']==[2.24,2.24]
