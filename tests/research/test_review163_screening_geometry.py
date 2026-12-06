import copy
import math

from scripts.train_review163_screening_geometry import extract, infer


def measurement():
    return {'eyes': {
        'image_left': {'pupil': [50, 50], 'reflex': [54, 51], 'iris_diameter_px': 20},
        'image_right': {'pupil': [150, 50], 'reflex': [146, 49], 'iris_diameter_px': 20},
    }}


def test_normalized_geometry_is_invariant_to_uniform_image_scaling():
    original = measurement()
    scaled = copy.deepcopy(original)
    for eye in scaled['eyes'].values():
        for kind in ('pupil', 'reflex'):
            eye[kind] = [v * 3 for v in eye[kind]]
        eye['iris_diameter_px'] *= 3
    assert extract(original, 'unmirrored') == extract(scaled, 'unmirrored')


def test_verified_mirror_preserves_anatomical_geometry():
    original = measurement()
    mirrored = {'eyes': {}}
    for old_side, new_side in (('image_left', 'image_right'), ('image_right', 'image_left')):
        eye = copy.deepcopy(original['eyes'][old_side])
        for kind in ('pupil', 'reflex'):
            eye[kind][0] = 200 - eye[kind][0]
        mirrored['eyes'][new_side] = eye
    a, b = extract(original, 'unmirrored'), extract(mirrored, 'mirrored')
    assert all(math.isclose(a[k], b[k]) for k in a)


def test_missing_point_scale_or_orientation_abstains_before_model_use():
    original = measurement()
    assert infer({}, original, 'unknown')['status'] == 'INCONCLUSIVE'
    for kind in ('pupil', 'reflex', 'iris_diameter_px'):
        missing = copy.deepcopy(original)
        missing['eyes']['image_left'][kind] = None
        assert infer({}, missing, 'unmirrored')['status'] == 'INCONCLUSIVE'
