import copy
import cv2
import numpy as np
import pytest
import torch
from research.hirschberg_localization.data_quality import audit_eye, restricted_reflex, biometric
from scripts.hirschberg_dual_branch_pipeline import DualBranch, checked_split, image_tensor, pose_angles


def eye():
    return dict(pupil=[50,50],reflex=[52,50],iris_center=[50,50],iris_radius_px=20,
        visibility={'pupil':'visible','reflex':'visible'},iris_scale_valid=True,
        main_reflex_status='identified',bbox=[0,0,100,100],
        eyelid_contour=[[10,10],[90,10],[90,90],[10,90]])


def test_thresholds_are_separate_and_original_preserved():
    e=eye();e['reflex']=[63,50];old=copy.deepcopy(e)
    q=audit_eye(e,100,100)
    assert 'reflex_pupil_above_0_45R_review' in q['flags']
    assert 'vector_above_0_6R_exclude_candidate_classifier' in q['flags']
    assert 'reflex_outside_estimated_iris_circle' not in q['flags']
    assert e==old


def test_missing_aperture_is_not_pass():
    e=eye();e['eyelid_contour']=[]
    assert 'eyelid_contour_unavailable' in audit_eye(e,100,100)['missing']


def test_circle_uses_iris_not_pupil():
    e=eye();e.update(pupil=[69,50],reflex=[71,50])
    assert 'reflex_outside_estimated_iris_circle' in audit_eye(e,100,100)['flags']


def test_roi_ignores_bright_corner_and_abstains_without_glint():
    im=np.zeros((100,100,3),np.uint8);im[15:18,15:18]=255
    e=eye();q,mask=restricted_reflex(im,e['pupil'],e['iris_center'],20,e['eyelid_contour'])
    assert q['reflex'] is None and mask[16,16]==0
    im[50,52]=240
    q,_=restricted_reflex(im,e['pupil'],e['iris_center'],20,e['eyelid_contour'])
    assert q['reflex']==[52.,50.]


def test_multiple_glints_not_average_between_lights():
    im=np.zeros((100,100,3),np.uint8);im[50,47]=255;im[50,53]=250;e=eye()
    q,_=restricted_reflex(im,e['pupil'],e['iris_center'],20,e['eyelid_contour'])
    assert q['reason']=='multiple_glints_primary_source_unknown' and q['reflex'] is None


def test_nonfinite_geometry_abstains():
    e=eye();e['pupil']=[float('nan'),20]
    assert 'pupil_missing_or_nonfinite' in audit_eye(e,100,100)['missing']
    q,_=restricted_reflex(np.zeros((100,100,3),np.uint8),e['pupil'],[50,50],20,e['eyelid_contour'])
    assert q['status']=='INCONCLUSIVE'


def test_radius_denominator_is_max_and_mirror_maps_anatomy():
    a,b=eye(),eye();b['iris_radius_px']=17;b['reflex']=[53,50]
    unmirrored=biometric({'image_left':a,'image_right':b},'unmirrored')
    mirrored=biometric({'image_left':a,'image_right':b},'mirrored')
    assert np.allclose(mirrored[:4],[-unmirrored[2],unmirrored[3],-unmirrored[0],unmirrored[1]])
    b['iris_radius_px']=16.9
    with pytest.raises(ValueError,match='asymmetry'): biometric({'image_left':a,'image_right':b},'unmirrored')


def test_subject_and_duplicate_image_leakage_rejected():
    rows=[dict(image_id='a',source_sha256='x'),dict(image_id='b',source_sha256='y')]
    plan=dict(identity_verified=True,upstream_holdout_verified=True,assignments={
        'a':dict(subject_id='p',split='train'),'b':dict(subject_id='p',split='val')})
    with pytest.raises(ValueError,match='subject_leakage'): checked_split(rows,plan)
    plan['assignments']['b']['subject_id']='q';rows[1]['source_sha256']='x'
    with pytest.raises(ValueError,match='image_leakage'): checked_split(rows,plan)


def test_appearance_preprocessing_preserves_source_and_aspect():
    im=np.full((80,160,3),100,np.uint8);old=im.copy()
    x,t=image_tensor(im,[0,0,160,80])
    assert x.shape==(3,128,128) and t['scale_xy']==[.8,.8] and t['padding']==[0,32]
    assert np.array_equal(im,old)


def test_dual_branch_backward_reaches_both_inputs():
    model=DualBranch();im=torch.rand(2,2,3,128,128,requires_grad=True);bio=torch.randn(2,5,requires_grad=True)
    loss=torch.nn.functional.cross_entropy(model(im,bio),torch.tensor([0,2]));loss.backward()
    assert im.grad.abs().sum()>0 and bio.grad.abs().sum()>0


def test_pose_convention_with_projected_frontal_face():
    obj=np.array([(0,0,0),(0,330,65),(-225,-170,135),(225,-170,135),(-150,150,125),(150,150,125)],np.float64)
    camera=np.array([[1000,0,500],[0,1000,500],[0,0,1]],np.float64)
    projected,_=cv2.projectPoints(obj,np.zeros(3),np.array([0.,0.,1500.]),camera,np.zeros(4))
    xy=np.zeros((478,2));xy[[1,152,33,263,61,291]]=projected[:,0]
    assert max(abs(a) for a in pose_angles(xy,1000,1000).values())<.01


def test_train_serialization_and_train_only_scaler(tmp_path):
    from argparse import Namespace
    from scripts.hirschberg_dual_branch_pipeline import train
    from scripts.audit_hirschberg_labels import write,digest,read
    from research.hirschberg_localization.data_quality import QC
    rows=[];assignments={}
    for i in range(6):
        name=str(i)+'.npz';value=float(i if i<3 else 100)
        np.savez_compressed(tmp_path/name,images=np.zeros((2,3,128,128),np.float32),features=np.full(5,value,np.float32))
        rows.append(dict(image_id=str(i),subject_id=str(i),source_sha256=str(i),file=name,sha256=digest(tmp_path/name),label=['normal','eso','exo'][i%3]))
        assignments[str(i)]=dict(subject_id=str(i),split='train' if i<3 else 'val')
    write(tmp_path/'prepared.json',dict(records=rows,config=QC,localizer_id='synthetic_test_only'))
    write(tmp_path/'split.json',dict(identity_verified=True,upstream_holdout_verified=True,assignments=assignments))
    train(Namespace(prepared=tmp_path/'prepared.json',split_plan=tmp_path/'split.json',development_fit=False,
                    seed=31415,epochs=1,batch_size=3,lr=.0001,out=tmp_path/'out'))
    saved=torch.load(tmp_path/'out/candidate_final.pt',weights_only=True)
    assert saved['mean']==[1.]*5  # The validation values of 100 cannot leak into scaling.
    assert read(tmp_path/'out/completion.json')['promoted'] is False
