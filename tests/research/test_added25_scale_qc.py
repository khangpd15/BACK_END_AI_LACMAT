import pytest
from scripts.verify_hirschberg_added25_scales import validate_eye


def record(valid=True):
    return {'scale_valid':{'od':valid},'iris_endpoints':{'od_iris_left':[10,20],'od_iris_right':[30,20]},
            'iris_radius_px':{'od':10 if valid else None}}


def test_invalid_scale_stays_invalid_even_when_endpoints_present():
    assert validate_eye(record(False),'od',100,60,(0,0,50,60))['radius'] is None


def test_valid_endpoints_and_radius_must_match():
    r=record();assert validate_eye(r,'od',100,60,(0,0,50,60))['radius']==10
    r['iris_radius_px']['od']=11
    with pytest.raises(ValueError):validate_eye(r,'od',100,60,(0,0,50,60))


def test_wrong_anatomical_half_and_missing_endpoints_rejected():
    with pytest.raises(ValueError):validate_eye(record(),'od',100,60,(50,0,100,60))
    r=record();r['iris_endpoints']['od_iris_left']=None
    with pytest.raises(ValueError):validate_eye(r,'od',100,60,(0,0,50,60))
