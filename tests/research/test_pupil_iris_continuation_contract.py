from research.hirschberg_localization.eye_crops import to_source
from research.hirschberg_localization.input_contract import anatomical_sides
from scripts.continue_pupil_iris_training import ordered_iris_targets, preflight_mirror_semantics


POINTS = {'iris_left':[110,50], 'iris_right':[130,50], 'iris_top':[120,40], 'iris_bottom':[120,60]}


def test_mirrored_crop_restores_left_right_and_roundtrips_source_points():
    transform = {'bbox':[100,20,140,80], 'horizontal_flip':True, 'crop_width':40}
    ordered = ordered_iris_targets(POINTS, transform)
    assert ordered[0][0] < ordered[1][0]
    assert ordered[2][1] < ordered[3][1]
    restored = sorted([to_source(point, transform) for point in ordered[:2]], key=lambda p:p[0])
    assert restored == [POINTS['iris_left'], POINTS['iris_right']]
    assert preflight_mirror_semantics()


def test_anatomical_swap_is_only_controlled_by_verified_orientation():
    assert anatomical_sides('unmirrored') == {'image_left':'OD', 'image_right':'OS'}
    assert anatomical_sides('mirrored') == {'image_left':'OS', 'image_right':'OD'}
    assert anatomical_sides('unknown') == {'image_left':None, 'image_right':None}
