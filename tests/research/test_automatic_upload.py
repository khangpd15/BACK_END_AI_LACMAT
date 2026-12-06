from PIL import Image
from research.hirschberg_localization.automatic_upload import capture_assessment,mirrored_proposal,mirror_preview

def proposal():
    return {'image_left':{'bbox':[0,0,20,20],'pupil':[10,10],'reflex':[11,10],'iris_left':[5,10],'iris_right':[15,10]},
            'image_right':{'bbox':[20,0,40,20],'pupil':[30,10],'reflex':[31,10],'iris_left':[25,10],'iris_right':[35,10]}}

def test_mirror_twice_restores_geometry_and_crops():
    p=proposal();r=mirrored_proposal(mirrored_proposal(p,40),40)
    for side in p:
        for key in p[side]:assert r[side][key]==p[side][key]

def test_capture_never_fabricates_fixation_or_mirror():
    r=capture_assessment(Image.new('RGB',(400,100)),[],[])
    assert r['input_type']=='bilateral_candidate'
    assert not r['fixation_verified'] and r['mirror_status']=='unknown'

def test_orientation_disagreement_suppresses_preview_scores():
    outputs=iter([{'status':'HUMAN_REVIEW','class_proposal':'normal','uncalibrated_model_scores':{'normal':1}},
                  {'status':'HUMAN_REVIEW','class_proposal':'esotropia','uncalibrated_model_scores':{'esotropia':1}}])
    r=mirror_preview(lambda *args:next(outputs),None,Image.new('RGB',(40,20)),proposal(),[],[],'cpu')
    assert r['status']=='INCONCLUSIVE' and r['scores'] is None
    assert r['mirror_diagnostics']['class_original']=='normal'
    assert r['mirror_diagnostics']['class_mirrored']=='esotropia'

def test_agreement_is_only_research_preview():
    def infer(*args):return {'status':'HUMAN_REVIEW','class_proposal':'normal','uncalibrated_model_scores':{'normal':.9,'esotropia':.1}}
    r=mirror_preview(infer,None,Image.new('RGB',(40,20)),proposal(),[],[],'cpu')
    assert r['role']=='RESEARCH_PREVIEW_ONLY' and not r['capture_verified']

def test_near_square_crop_can_use_detected_pair(monkeypatch):
    import cv2,numpy as np
    from research.hirschberg_localization.automatic_upload import paired_eye_rois
    class Detector:
        def empty(self):return False
        def detectMultiScale(self,*a,**k):return np.array([[10,30,30,30],[65,31,30,30]])
    monkeypatch.setattr(cv2,'CascadeClassifier',lambda *a:Detector())
    boxes,meta=paired_eye_rois(Image.new('RGB',(100,100)))
    assert len(boxes)==2 and boxes['image_left']==[10,36,40,54]
    assert meta['anatomical_sides_verified'] is False

def test_one_detected_eye_does_not_invent_a_pair(monkeypatch):
    import cv2,numpy as np
    from research.hirschberg_localization.automatic_upload import paired_eye_rois
    class Detector:
        def empty(self):return False
        def detectMultiScale(self,*a,**k):return np.array([[10,30,30,30]])
    monkeypatch.setattr(cv2,'CascadeClassifier',lambda *a:Detector())
    boxes,meta=paired_eye_rois(Image.new('RGB',(100,100)))
    assert not boxes and meta['status']=='not_found'


def test_mirror_restores_nested_iris_geometry_and_source_rois():
    p=proposal()
    for side,e in p.items():
        e['iris_bbox']=e['bbox'][:]
        e['iris_edges']=[e['iris_left'][:],e['iris_right'][:]]
        e['iris_four']={k:e[k][:] for k in ('iris_left','iris_right')}
    mirrored=mirrored_proposal(p,40)
    assert mirrored['image_left']['iris_bbox']==[0,0,20,20]
    assert mirrored['image_left']['iris_edges']==[[4,10],[14,10]]
    assert mirrored_proposal(mirrored,40)==p


def test_mirror_mean_is_invariant_to_orientation_order():
    def evaluate(reverse):
        rows=[{'status':'HUMAN_REVIEW','class_proposal':'exotropia',
               'uncalibrated_model_scores':{'normal':.1,'esotropia':.1,'exotropia':.8}},
              {'status':'HUMAN_REVIEW','class_proposal':'exotropia',
               'uncalibrated_model_scores':{'normal':.2,'esotropia':.1,'exotropia':.7}}]
        values=iter(rows[::-1] if reverse else rows)
        return mirror_preview(lambda *args:next(values),None,Image.new('RGB',(40,20)),proposal(),[],[],'cpu')
    assert evaluate(False)['uncalibrated_model_scores']==evaluate(True)['uncalibrated_model_scores']
