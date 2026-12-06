import numpy as np
import pytest

from scripts.hirschberg_pixel_color_pilot import METHODS, segment


@pytest.mark.parametrize('method', METHODS)
def test_uniform_roi_abstains(method):
    center, info, pupil, _, _ = segment(np.full((48, 48, 3), 80, np.uint8), [24, 24], 1, 1, method)
    assert center is None and info['reason'] == 'low_contrast'
    assert not pupil.any()


@pytest.mark.parametrize('method', METHODS)
def test_dark_disk_with_reflex_keeps_center_and_excludes_glint(method):
    yy, xx = np.indices((64, 64))
    rgb = np.full((64, 64, 3), 200, np.uint8)
    rgb[(xx-33)**2+(yy-31)**2 <= 17**2] = [100, 80, 60]
    disk = (xx-33)**2+(yy-31)**2 <= 7**2
    rgb[disk] = [20, 20, 20]
    rgb[29:31, 32:34] = 255
    center, info, pupil, _, _ = segment(rgb, [32, 32], 1, 1, method)
    assert center is not None and info['reason'] == 'accepted'
    assert np.linalg.norm(np.array(center)-[33, 31]) < 1
    assert not pupil[29:31, 32:34].any()


def test_border_darkness_cannot_be_selected_as_pupil():
    rgb = np.full((48, 48, 3), 200, np.uint8)
    rgb[:, :20] = 10
    center, info, *_ = segment(rgb, [22, 24], 1, 1, 'lab_l')
    assert center is None and info['reason'] == 'no_component_passed_gates'


def test_invalid_scale_rejected():
    with pytest.raises(ValueError):
        segment(np.full((48, 48, 3), 100, np.uint8), [24, 24], 0, 1, 'lab_l')
