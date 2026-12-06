import copy
import pytest
import torch

from research.hirschberg_training.folder_localizer import accepted_targets,select_examples
from research.hirschberg_training.localizer_improvement import load_local_examples
from scripts.prepare_hirschberg_602020 import TARGETS,sha
from research.hirschberg_training.localizer_labels import apply_reviewed_images_only


def targets():
    return {k:{'xy':[10.,10.] if k=='od_pupil' else None,'visibility':'visible' if k=='od_pupil' else 'unknown',
               'coordinate_valid':k=='od_pupil','visibility_supervised':k=='od_pupil'} for k in TARGETS}


def row(digest='a',subject='person',split='train'):
    return {'image_sha256':digest,'subject_id':subject,'split':split,'subject_identity_status':'owner_confirmed',
            'relative_path':'old.png','width':100,'height':100,'orientation':'unmirrored','class_label':'normal','targets':targets()}


def source(digest='a',name='image.png'):
    return {'sha256':digest,'source':'D:/IMAGE_REAL_STRABISMUS/nor/'+name,'relative_path':'nor/'+name,
            'folder':'nor','width':100,'height':100,'exif_orientation':1}


def human_record(subject='new_person'):
    return {'image_sha256':'new','subject_id':subject,'decision':'accepted','annotation_source':'human_corrected',
            'annotator':'expert','coordinate_space':'stored_source_pixels','orientation':'unmirrored',
            'cross_dataset_identity_status':'owner_confirmed_distinct_from_existing_cohorts',
            'points':{'od_pupil':{'xy':[25.,50.],'visibility':'visible'},
                      'od_reflex':{'xy':None,'visibility':'not_visible'}},
            'iris_endpoints':{'od_iris_left':[20.,50.],'od_iris_right':[40.,50.]},
            'iris_radius_px':{'od':10.},'scale_method':'human_horizontal_iris_endpoints'}


def test_folder_selection_deduplicates_and_never_moves_holdout_to_train():
    frozen=[row(),row('v','valperson','val'),row('t','testperson','test')]
    files=[source(),source('a','duplicate.png'),source('v'),source('t')]
    kept,audit=select_examples(files,frozen,[],{})
    assert len(kept)==1 and len(kept[0]['source_aliases'])==2
    assert {r['decision'] for r in audit}=={'selected_train','frozen_val_excluded_from_train','frozen_test_excluded_from_train'}
    assert frozen[0]['relative_path']=='old.png'


def test_additional_human_landmarks_require_global_identity_and_preserve_unknown_iris_visibility():
    human=human_record();manifest={'new':{'old_annotations':[human]}}
    kept,audit=select_examples([source('new')],[row()],[],manifest)
    assert len(kept)==1 and kept[0]['subject_id']=='new_person'
    t=kept[0]['targets'];assert t['od_iris_left']['coordinate_valid']
    assert t['od_iris_left']['visibility']=='unknown' and not t['od_iris_left']['visibility_supervised']
    assert not t['od_iris_top']['coordinate_valid']
    human['cross_dataset_identity_status']='not verified'
    kept,audit=select_examples([source('new')],[row()],[],manifest)
    assert not kept


def test_subject_overlap_and_invalid_human_points_are_rejected():
    human=human_record('heldout');manifest={'new':{'old_annotations':[human]}}
    kept,audit=select_examples([source('new')],[row('v','heldout','val')],[],manifest)
    assert not kept and audit[0]['decision']=='heldout_subject_overlap'
    bad=human_record();bad['points']['od_pupil']['xy']=[100.,50.]
    with pytest.raises(ValueError,match='Invalid visible'):accepted_targets(bad,100,100)
    bad=human_record();bad['points']['od_reflex']['xy']=[25.,50.]
    with pytest.raises(ValueError,match='Hidden targets'):accepted_targets(bad,100,100)


def test_unknown_clinical_class_can_train_localization_without_becoming_normal(tmp_path,monkeypatch):
    from PIL import Image
    import research.hirschberg_training.data as data
    monkeypatch.setattr(data,'WORKSPACE',tmp_path)
    p=tmp_path/'old.png';Image.new('RGB',(100,100)).save(p)
    r=row(sha(p));r['class_label']=None
    example=load_local_examples([r],192,torch)[0]
    assert example['class'] is None and example['row']['class_label'] is None
    with pytest.raises(ValueError,match='classifier label'):data.load_examples([r],192,torch)


def test_reviewed_only_keeps_holdouts_and_drops_skipped_or_quality_rejected_images():
    rows=[row('a'),row('b','other'),row('c','third'),row('v','val','val')]
    patch={'schema':'localizer_train_review_v1','human_review_attested':True,'reviewer':'expert',
           'excluded_images':{'b':'blurry'},'records':[
               {'image_sha256':h,'subject_id':subject,'coordinate_space':'stored_source_pixels',
                'targets':{'od_pupil':{'xy':[20.,30.],'visibility':'visible','reviewed':True}}}
               for h,subject in [('a','person'),('b','other')]]}
    kept,audit=apply_reviewed_images_only(rows,patch)
    assert {r['image_sha256'] for r in kept}=={'a','v'}
    assert next(r for r in kept if r['split']=='val')==rows[-1]
    assert {r['image_sha256'] for r in audit['excluded_images']}=={'b','c'}
