"""Shared nonlinear-solve utilities."""

from __future__ import annotations

import inspect
import sys

import numpy as np
from scipy import linalg
from scipy.optimize import least_squares
from scipy.optimize._numdiff import approx_derivative


HAS_LEAST_SQUARES_CALLBACK = "callback" in inspect.signature(least_squares).parameters


def residual_converged(values, tolerance):
    values = np.asarray(values, dtype=float)
    return bool(np.all(np.isfinite(values)) and np.max(np.abs(values), initial=0.0) <= tolerance)


def difference_step(method):
    eps = np.finfo(float).eps
    return np.cbrt(eps) if method == "3-point" else np.sqrt(eps)


class NumericalJacobian:
    """Reuse the initial Jacobian and verify learned sparsity on later calls."""

    def __init__(self, fun, method, bounds, *, structure=None, x0=None,
                 first=None, scaling=None):
        self.fun = fun
        self.method = method
        self.bounds = bounds
        self.structure = structure
        self.x0 = None if x0 is None else np.array(x0, dtype=float, copy=True)
        self.first = first
        self.scaling = scaling
        self.unbounded = bounds is None or not any(np.any(np.isfinite(b)) for b in bounds)
        if self.unbounded and structure is not None and first is not None:
            structure.observe(np.atleast_2d(first))

    def __call__(self, x):
        # The scaling Jacobian can be consumed once at its original iterate.
        first, self.first = self.first, None
        if first is not None and np.array_equal(x, self.x0):
            raw = first
        else:
            raw = None
            if self.unbounded and self.structure is not None and self.structure.groups:
                raw = self.structure.build(
                    x, self.fun(x), self.fun, difference_step(self.method), self.method,
                )
            if raw is None:
                options = {} if self.bounds is None else {"bounds": self.bounds}
                raw = np.atleast_2d(approx_derivative(self.fun, x, method=self.method, **options))
                if self.structure is not None:
                    self.structure.dense_builds += 1
                    if self.unbounded:
                        self.structure.observe(raw)
        raw = np.atleast_2d(raw)
        return raw if self.scaling is None else raw / self.scaling.scales[:, None]


def column_scale(norms, reference):
    """What brings each column of a matrix to the size ``reference``, within limits.

    ``norms`` holds the largest entry of each column. A column of zeros is left out of
    the division and gets what the limits give a column that is as small as can be.
    """
    norms = np.asarray(norms, dtype=float)
    reference = float(reference)
    tiny = sys.float_info.min
    scale = np.full(norms.shape, min(max(reference / tiny, 1.0e-8), 1.0e8))
    # A norm that is not a number stays one: the matrix is refused where it is used.
    filled = ~(norms < tiny)
    with np.errstate(over="ignore"):
        scale[filled] = np.clip(reference / norms[filled], 1.0e-8, 1.0e8)
    return scale


def damped_direction(matrix, residual):
    """Compute a regularized least-squares direction in equilibrated coordinates."""
    norms = np.max(np.abs(matrix), axis=0)
    positive = norms[norms > 0.0]
    if not len(positive):
        return np.zeros(matrix.shape[1])
    scale = column_scale(norms, float(np.median(positive)))
    scaled = matrix * scale[None, :]
    if not np.all(np.isfinite(scaled)):
        raise linalg.LinAlgError("Non-finite scaled Jacobian")
    u, singular, vh = linalg.svd(scaled, full_matrices=False, check_finite=False)
    if not len(singular) or singular[0] == 0.0:
        return np.zeros(matrix.shape[1])
    # Damping suppresses directions associated with near-zero singular values.
    relative = singular / singular[0]
    weights = relative / (relative**2 + 1e-8) / singular[0]
    return -scale * (vh.T @ (weights * (u.T @ residual)))
