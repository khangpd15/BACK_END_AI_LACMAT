from scripts.hirschberg_real_screening_page import screen_with_guards

def test_soft_geometry_allows_review_without_mutating_record():
 r={'eyes':{s:{'reflex_qc':{'eligible_for_score':False,'reasons':['bilateral_iris_radius_difference_over_0_15']}} for s in ('image_left','image_right')},'binocular_comparison':{'available':True,'same_half_plane':True}}
 calls=[]
 def classify():
  calls.append(1);return {'status':'HUMAN_REVIEW','class_proposal':'normal','classifier_called':True}
 out=screen_with_guards(classify,r,'unmirrored','confirmed',policy='review_warnings')
 assert calls==[1] and out['status']=='HUMAN_REVIEW' and len(out['quality_warnings'])==3
 assert r['binocular_comparison']['same_half_plane'] and not r['eyes']['image_left']['reflex_qc']['eligible_for_score']
 r['eyes']['image_left']['reflex_qc']['reasons'].append('missing_visible_eye_boundary')
 calls.clear();out=screen_with_guards(classify,r,'unmirrored','confirmed',policy='review_warnings')
 assert out['status']=='INCONCLUSIVE' and not calls
 r['eyes']['image_left']['reflex_qc']['reasons'].remove('missing_visible_eye_boundary')
 out=screen_with_guards(classify,r,'unmirrored','unknown',policy='review_warnings')
 assert out['status']=='INCONCLUSIVE' and not calls
