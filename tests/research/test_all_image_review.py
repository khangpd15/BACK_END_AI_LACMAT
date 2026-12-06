import copy
from types import SimpleNamespace

from scripts.hirschberg_all_image_review import review_errors, mesh_eyes, source_label, ROOT


def sample():
    item={'width':300,'height':200,'subject_id':'person_001'}
    eye={'pupil':[40,60],'reflex':[41,61],'visibility':{'pupil':'visible','reflex':'visible'},
         'main_reflex_status':'identified','iris_scale_valid':False,'eyelid_contour':[]}
    row={'group':'unknow','reviewer':'human01','decision':'reviewed','orientation':'unmirrored',
         'subject_id':'person_001','clinical_confirmed':False,'eyes':{'image_left':copy.deepcopy(eye),'image_right':copy.deepcopy(eye)}}
    return item,row


def test_unknown_class_can_have_reviewed_geometry_without_clinical_label():
    item,row=sample()
    assert review_errors(item,row)==[]


def test_iris_center_does_not_satisfy_missing_visible_pupil():
    item,row=sample();row['eyes']['image_left']['pupil']=None
    row['eyes']['image_left']['iris_center']=[40,60]
    assert any('visible center missing' in e for e in review_errors(item,row))


def test_hidden_pupil_must_be_null_and_unknown_visibility_cannot_be_final():
    item,row=sample();row['eyes']['image_left']['visibility']['pupil']='occluded'
    assert any('must be cleared' in e for e in review_errors(item,row))
    row['eyes']['image_left']['pupil']=None
    assert review_errors(item,row)==[]
    row['eyes']['image_right']['visibility']['reflex']='pending_review'
    assert any('confirm visibility' in e for e in review_errors(item,row))


def test_invalid_coordinates_and_unidentified_main_reflex_rejected():
    item,row=sample();row['eyes']['image_left']['pupil']=[float('nan'),40]
    row['eyes']['image_right']['main_reflex_status']='ambiguous'
    errors=review_errors(item,row)
    assert any('outside' in e for e in errors)
    assert any('main light reflex' in e for e in errors)


def test_protected_identity_cannot_be_reassigned():
    item,row=sample();row['subject_id']='a_different_person'
    assert 'Existing subject ID is protected' in review_errors(item,row)


def test_claimed_clinical_confirmation_requires_known_class_and_reference():
    item,row=sample();row['clinical_confirmed']=True
    assert review_errors(item,row)
    row.update(group='eso',clinical_reference='anonymous_visit_001')
    assert review_errors(item,row)==[]


def test_real_iris_scale_requires_two_distinct_edges():
    item,row=sample();eye=row['eyes']['image_left'];eye.update(iris_scale_valid=True,iris_left=[1,1],iris_right=[1,1])
    assert any('distinct' in e for e in review_errors(item,row))


def test_fullface_normal_filename_is_not_a_disease_label():
    assert source_label(ROOT/'new_data_images_full_face/normal_buu.jpg',{})[0]=='unknow'
    assert source_label(ROOT/'harschberg_data_detect/rejected/esotropia_003.jpg',
                        {'esotropia_003.jpg':{'source_label':'esotropia','rejection_reason':'NO_REFLEX'}})[:2]==('eso','filter_report.original_source_label')


def test_official_iris_center_is_preserved_separately_from_pupil():
    lms=[SimpleNamespace(x=.5,y=.5) for _ in range(478)]
    for center,boundary,x in [(468,[469,470,471,472],.25),(473,[474,475,476,477],.75)]:
        lms[center]=SimpleNamespace(x=x,y=.5)
        for idx,(dx,dy) in zip(boundary,[(.05,0),(0,-.05),(-.05,0),(0,.05)]):
            lms[idx]=SimpleNamespace(x=x+dx,y=.5+dy)
    eyes=mesh_eyes(lms,1000,500)
    assert eyes[0]['iris_center']==[250,250]
    assert eyes[1]['iris_center']==[750,250]
    assert 'pupil' not in eyes[0] and not eyes[0]['iris_is_pupil']
