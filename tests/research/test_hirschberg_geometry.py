import math
import pytest
from PIL import Image
from research.hirschberg_localization.geometry import vector, compare, radius_from_endpoints
from research.hirschberg_localization.eye_crops import crop_eye, to_crop, to_source, crop_conflicts
from scripts.hirschberg_iris_scale_tool import select_batch


def test_pupil_vector_radius_and_anatomical_sign():
    v=vector([10,10],[13,14],'os','unmirrored',5)
    assert (v['dx_px'],v['dy_px'],v['distance_px'])==(3,4,5)
    assert v['nasal_dx_px']==-3
    assert v['distance_over_iris_radius']==1
    assert vector([10,10],[13,14],'os','mirrored')['nasal_dx_px']==3
    assert v['physical_mm'] is None and v['clinical_angle_degrees'] is None
    assert vector([1,1],[1,1],'od','unmirrored')['angle_rad'] is None
    assert vector(None,[1,1],'od','unmirrored') is None


def test_shared_center_shift_cancels_in_geometry():
    row={'relative_path':'source/image.png','class_label':'normal','orientation':'unmirrored',
         'points':{k:{'xy':xy,'visibility':'visible'} for k,xy in
                   [('od_pupil',[10,10]),('od_reflex',[13,14]),('os_pupil',[30,10]),('os_reflex',[27,14])]}}
    predictions={k:{'peak_xy':[p['xy'][0]+5,p['xy'][1]+7],'visibility':'visible','in_image':True} for k,p in row['points'].items()}
    assert all(d['vector_error_px']==0 for d in compare(row,predictions))
    row['points']['od_reflex']['visibility']='occluded'
    assert len(compare(row,predictions))==1


def test_radius_is_half_diameter_and_invalid_endpoints_are_rejected():
    assert radius_from_endpoints([2,5],[12,5],20,20)==5
    assert radius_from_endpoints(None,[12,5],20,20) is None
    with pytest.raises(ValueError):
        radius_from_endpoints([12,5],[2,5],20,20)
    with pytest.raises(ValueError):
        radius_from_endpoints([2,5],[20,5],20,20)


@pytest.mark.parametrize('eye',['od','os'])
@pytest.mark.parametrize('orientation',['mirrored','unmirrored'])
def test_odd_width_crop_inverse_and_side_mapping(eye,orientation):
    image=Image.new('RGB',(855,235))
    crop,t=crop_eye(image,eye,orientation)
    xy=[t['bbox'][0]+30.25,100.75]
    assert to_source(to_crop(xy,t),t)==xy
    assert crop.width==t['bbox'][2]-t['bbox'][0]
    assert (t['bbox'][0]==0)==((eye=='od')==(orientation=='unmirrored'))


def test_scale_batch_prioritizes_validation_without_test():
    rows=[{'relative_path':str(i),'class_label':label,'split':split} for i,(label,split) in enumerate(
          [('normal','train'),('normal','val'),('esotropia','val'),('exotropia','train')])]
    batch=select_batch(rows,3)
    assert len(batch)==3
    assert any(r['class_label']=='normal' and r['split']=='val' for r in batch)


def test_classifier_features_use_pupil_and_radius_without_filling_missing_scale():
    from scripts.export_hirschberg_geometry_features import features
    vectors={'od':vector([10,10],[13,14],'od','unmirrored',5),
             'os':vector([20,10],[17,14],'os','unmirrored',5)}
    values=features(vectors)
    assert values['od_nasal']==pytest.approx(.6)
    assert values['os_nasal']==pytest.approx(.6)
    assert values['od_vertical']==pytest.approx(.8)
    assert values['nasal_difference']==0
    vectors['os']=vector([20,10],[17,14],'os','unmirrored',None)
    assert features(vectors) is None
