import pytest
from scripts.audit_added25_vector_regression import angular_error, cancellation


def test_audit_direction_is_wrapped_and_zero_is_undefined():
    assert angular_error([1, 0], [0, 1]) == pytest.approx(90)
    assert angular_error([-1, .01], [-1, -.01]) < 2
    assert angular_error([0, 0], [1, 1]) is None


def test_audit_error_decomposition_distinguishes_common_shift():
    row={'paired':True, 'old_pupil_error_xy':[3, 4],
         'old_reflex_error_xy':[3, 4], 'old_vector_error':0}
    result=cancellation([row], 'old')
    assert result['pupil_mse']==25 and result['reflex_mse']==25
    assert result['mean_error_dot_product']==25
    assert result['vector_mse']==0
    row.update(old_reflex_error_xy=[-3, -4], old_vector_error=10)
    assert cancellation([row], 'old')['vector_mse']==100
