"""A matrix with a column of zeros is scaled without a warning, and as it was before."""

import warnings

import numpy as np
import pytest

from fullflow.Solvers.nonlinear import column_scale, damped_direction
from fullflow.Solvers.transient import newton


def as_before(norms, reference):
    """The scales as they were worked out before, with the warning of the division silenced."""
    with np.errstate(over="ignore"):
        return np.clip(reference / np.maximum(norms, np.finfo(float).tiny), 1.0e-8, 1.0e8)


NORMS = [
    [200.0, 0.0, 300.0],
    [0.0, 0.0, 5.0],
    [1.0e-320, 3.0, 4.0e12],
    [2.0e-300, 1.0e300, 7.0],
    [1.0e-12, 1.0, 1.0e12],
    [1.0e-305, 0.0, 3.0e-306],
    [4.0],
    [3.0, float("nan"), 0.0],
]


@pytest.mark.parametrize("norms", NORMS)
def test_scales_of_columns_are_what_they_were_to_the_last_digit(norms):
    norms = np.array(norms)
    reference = float(np.median(norms[norms > 0.0]))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        found = column_scale(norms, reference)
    assert np.array_equal(found, as_before(norms, reference), equal_nan=True)


@pytest.mark.parametrize("norms", [np.array([200.0, 0.0, 300.0], dtype=np.float32), [200.0, 0.0, 300.0],
                                   np.array([200, 0, 300])])
def test_scales_of_columns_given_as_other_kinds_of_numbers(norms):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        found = column_scale(norms, np.float64(200.0))
    assert np.array_equal(found, [1.0, 1.0e8, 200.0 / 300.0])


def test_a_direction_through_a_matrix_with_an_empty_column_gives_no_warning():
    matrix = 100.0 * np.array([[2.0, 0.0, 1.0], [0.5, 0.0, 3.0], [1.0, 0.0, -2.0]])
    residual = np.array([1.0, 2.0, 3.0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        direction = damped_direction(matrix, residual)
    assert direction[1] == 0.0
    assert np.all(np.isfinite(direction))
    # The other two unknowns solve the equations in the least-squares sense.
    expected = np.linalg.lstsq(matrix[:, [0, 2]], -residual, rcond=None)[0]
    np.testing.assert_allclose(direction[[0, 2]], expected, rtol=1e-6)


def test_newton_with_an_unknown_that_changes_nothing_gives_no_warning():
    def rows(x):
        return 100.0 * np.array([2.0 * x[0] + x[2] - 1.0, 0.5 * x[0] + 3.0 * x[2] - 2.0, 0.0 * x[1]])

    start = np.zeros(3)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        solution = newton.solve_modified_newton(rows, start, rows(start), rtol=1e-10)
    np.testing.assert_allclose(solution.x[[0, 2]], [2.0 / 11.0, 7.0 / 11.0], rtol=1e-8)
    assert solution.x[1] == 0.0


def test_the_kept_factors_of_a_matrix_with_an_empty_column_give_no_overflow():
    matrix = 100.0 * np.array([[2.0, 0.0, 1.0], [0.5, 0.0, 3.0], [1.0, 0.0, -2.0]])
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with pytest.raises(Exception) as caught:
            newton._FactoredNewtonMatrix(matrix)
    assert "overflow" not in str(caught.value)
