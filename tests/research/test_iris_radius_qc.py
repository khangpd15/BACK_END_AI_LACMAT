from research.hirschberg_localization.iris_radius_qc import compare_diameters

def test_reported_photo_uses_max_denominator_not_mean():
    a,b=104.12924177230038,89.05345068716669
    q=compare_diameters([a,b])
    assert abs(q['relative_difference']-abs(a-b)/max(a,b))<1e-12
    assert q['status']=='PASS_RESEARCH_ONLY'
    assert abs(a-b)/((a+b)/2)>.15

def test_limit_still_rejects_larger_asymmetry():
    assert compare_diameters([100.,84.])['status']=='Invalid Landmark / Low Confidence'
    assert compare_diameters([100.,85.])['status']=='PASS_RESEARCH_ONLY'

def test_missing_or_invalid_scale_is_not_a_pass():
    for v in ([None,10],[0,10],[float('nan'),10],[True,10]):
        assert compare_diameters(v)['status']=='NOT_ASSESSED'
