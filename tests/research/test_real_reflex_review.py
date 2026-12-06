import copy
import json
import pytest
from research.hirschberg_localization.real_reflex_review import validate_review, save_review


def fixture():
    r={'case_id':'abc','source_sha256':'xyz','coordinate_space':'stored pixels',
       'eyes':{s:{'bbox':[100,200,300,400],'reflex':[150,250]} for s in ('image_left','image_right')}}
    p={'reviewer':'reviewer','eyes':{s:{'visibility':'visible','reflex':[150.25,250.5],'main_light_confirmed':True} for s in r['eyes']}}
    return r,p


def test_source_coordinates_preserved_and_ai_result_untouched():
    r,p=fixture();original=copy.deepcopy(r);v=validate_review(r,p)
    assert v['eyes']['image_left']['reflex']==[150.25,250.5]
    assert r==original and v['training_eligible'] is False


@pytest.mark.parametrize('point',[[99,250],[300,250],[150,400],[float('nan'),250],[True,250]])
def test_invalid_coordinates_rejected(point):
    r,p=fixture();p['eyes']['image_left']['reflex']=point
    with pytest.raises(ValueError):validate_review(r,p)


def test_primary_light_confirmation_required():
    r,p=fixture();p['eyes']['image_left']['main_light_confirmed']=False
    with pytest.raises(ValueError):validate_review(r,p)


def test_hidden_point_not_kept_as_training_target():
    r,p=fixture();p['eyes']['image_left']['visibility']='occluded'
    assert validate_review(r,p)['eyes']['image_left']['reflex'] is None


def test_saves_separate_versions_preserving_original(tmp_path):
    r,p=fixture();key='a'*32;r['case_id']=key;p['case_id']=key
    folder=tmp_path/key;folder.mkdir();source=folder/'result.json'
    source.write_text(json.dumps(r),encoding='utf-8');before=source.read_bytes()
    first=save_review(tmp_path,p);second=save_review(tmp_path,p)
    assert first['review_id'] != second['review_id']
    assert len(list((folder/'reflex_reviews').glob('*.json')))==2
    assert source.read_bytes()==before


def test_traversal_rejected_before_read(tmp_path):
    with pytest.raises(ValueError):save_review(tmp_path,{'case_id':'../outside'})


def test_pupil_review_preserves_reflex_and_requires_no_flash_confirmation():
    r,p=fixture();old=copy.deepcopy(r);p['landmark']='pupil'
    for item in p['eyes'].values():
        item['pupil']=item.pop('reflex');item.pop('main_light_confirmed')
    validated=validate_review(r,p)
    assert validated['landmark_reviewed']=='pupil'
    assert validated['eyes']['image_left']['pupil']==[150.25,250.5]
    assert validated['eyes']['image_left']['reflex_context_readonly']==[150,250]
    assert 'reflex' not in validated['eyes']['image_left'] and r==old


def test_pupil_requires_a_manual_point_and_discards_occluded_target():
    r,p=fixture();p['landmark']='pupil'
    with pytest.raises(ValueError,match='pupil'):validate_review(r,p)
    for item in p['eyes'].values():item.update(visibility='occluded',pupil=[150,250])
    assert validate_review(r,p)['eyes']['image_left']['pupil'] is None


def test_pupil_and_reflex_reviews_have_separate_immutable_histories(tmp_path):
    r,p=fixture();key='b'*32;r['case_id']=key;p['case_id']=key
    folder=tmp_path/key;folder.mkdir();source=folder/'result.json'
    source.write_text(json.dumps(r),encoding='utf-8');before=source.read_bytes()
    reflex=save_review(tmp_path,p)
    p['landmark']='pupil'
    for item in p['eyes'].values():item['pupil']=[155,255]
    pupil=save_review(tmp_path,p)
    assert '/reflex_reviews/' in reflex['url'] and '/pupil_reviews/' in pupil['url']
    assert source.read_bytes()==before


@pytest.mark.parametrize('landmark',['iris_left','iris_right','iris_top','iris_bottom'])
def test_iris_edges_reviewed_independently_and_occluded_not_guessed(landmark):
    r,p=fixture();old=copy.deepcopy(r);p['landmark']=landmark
    for item in p['eyes'].values():item[landmark]=[160,260]
    v=validate_review(r,p)
    assert v['eyes']['image_left'][landmark]==[160,260] and r==old
    assert v['training_eligible'] is False
    p['eyes']['image_left']['visibility']='occluded'
    assert validate_review(r,p)['eyes']['image_left'][landmark] is None


def test_iris_review_preserves_horizontal_ai_reference(tmp_path):
    r,p=fixture();key='c'*32;r['case_id']=key;p.update(case_id=key,landmark='iris_left')
    for side in r['eyes']:
        r['eyes'][side]['iris_edges']=[[120,250],[220,250]]
        p['eyes'][side]['iris_left']=[125,250]
    folder=tmp_path/key;folder.mkdir();source=folder/'result.json';source.write_text(json.dumps(r))
    original=source.read_bytes();answer=save_review(tmp_path,p)
    saved=json.loads((tmp_path/key/'iris_left_reviews'/ (answer['review_id']+'.json')).read_text())
    assert saved['eyes']['image_left']['ai_iris_left']==[120,250]
    assert source.read_bytes()==original
