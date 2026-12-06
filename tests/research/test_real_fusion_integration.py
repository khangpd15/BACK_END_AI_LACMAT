from scripts.hirschberg_real_screening_page import screen_with_guards


def record():
    return {'eyes':{s:{'reflex_qc':{'eligible_for_score':True,'reasons':[]}} for s in ('image_left','image_right')},
            'binocular_comparison':{'available':True,'same_half_plane':False}}


def test_failed_quality_never_calls_classifier_or_exposes_scores():
    r=record();r['eyes']['image_left']['reflex_qc']['eligible_for_score']=False
    r['eyes']['image_left']['reflex_qc']['reasons']=['missing_visible_eye_boundary']
    calls=[];out=screen_with_guards(lambda:calls.append(True),r,'unmirrored','confirmed')
    assert out['status']=='INCONCLUSIVE' and not out['classifier_called']
    assert not calls and not out.get('uncalibrated_model_scores')


def test_unconfirmed_fixation_blocks_before_classifier():
    calls=[];out=screen_with_guards(lambda:calls.append(True),record(),'unmirrored','unknown')
    assert out['reason']=='fixation_not_confirmed' and not calls
    assert not out['classifier_called'] and not out.get('uncalibrated_model_scores')


def test_common_direction_blocks_before_classifier():
    r=record();r['binocular_comparison']['same_half_plane']=True
    calls=[];out=screen_with_guards(lambda:calls.append(True),r,'unmirrored','confirmed')
    assert out['reason']=='common_direction_ambiguous' and not calls


def test_passed_quality_and_capture_use_new_classifier():
    calls=[]
    def classifier():
        calls.append(True);return {'status':'HUMAN_REVIEW','class_proposal':'normal','classifier_called':True}
    out=screen_with_guards(classifier,record(),'unmirrored','confirmed')
    assert calls==[True] and out['status']=='HUMAN_REVIEW'
