import copy
from PIL import Image
from research.hirschberg_localization.reflex_roi_qc import diagnose, guarded_infer


def eye(reflex=(50,50)):
    return {'bbox':[0,0,100,100], 'pupil':[50,50], 'reflex':list(reflex),
            'iris_center':[50,50], 'iris_diameter_px':60,
            'eyelid_contour':[[10,30],[90,30],[90,70],[10,70]]}


def test_bright_sclera_and_lid_excluded_without_changing_landmarks():
    im=Image.new('RGB',(100,100),(10,10,10));im.putpixel((85,50),(255,255,255));im.putpixel((50,10),(255,255,255));im.putpixel((52,50),(200,200,200))
    e=eye();old=copy.deepcopy(e);q,m=diagnose(im,e)
    assert q['local_intensity_candidate']==[52,50] and q['eligible_for_score']
    assert m.getpixel((85,50))==m.getpixel((50,10))==0 and e==old


def test_extreme_vector_blocks_score_before_classifier():
    im=Image.new('RGB',(100,100));im.putpixel((50,50),(200,200,200));q,_=diagnose(im,eye((65,50)))
    assert 'reflex_pupil_vector_exceeds_0_4R' in q['reasons']
    calls=[];r=guarded_infer({}, {'eyes':{s:{'reflex_qc':q} for s in ('image_left','image_right')}}, 'unmirrored',lambda *a:calls.append(a))
    assert not calls and r['status']=='INCONCLUSIVE' and r['class_proposal'] is None


def test_missing_contour_and_flat_roi_abstain():
    im=Image.new('RGB',(100,100));e=eye();e['eyelid_contour']=[]
    assert diagnose(im,e)[0]['reasons']==['missing_visible_eye_boundary']
    assert 'flat_intensity_roi' in diagnose(im,eye())[0]['reasons']


def test_clipped_visible_mask_does_not_include_hidden_iris():
    im=Image.new('RGB',(100,100));im.putpixel((50,45),(255,255,255));im.putpixel((50,55),(200,200,200))
    e=eye((50,55));e['eyelid_contour']=[[10,52],[90,52],[90,70],[10,70]]
    q,m=diagnose(im,e);assert m.getpixel((50,45))==0
    assert q['local_intensity_candidate']==[50,55]


def test_maximum_ties_not_averaged_into_non_glint():
    im=Image.new('RGB',(100,100));im.putpixel((45,50),(255,255,255));im.putpixel((55,50),(255,255,255))
    q,_=diagnose(im,eye());assert q['local_intensity_candidate']==[45,50] and q['maximum_pixel_count']==2
