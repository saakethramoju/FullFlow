"""Shared nonlinear-solve utilities."""

from __future__ import annotations

from functools import lru_cache
import inspect
import sys

import numpy as np

from fullflow.Engine.newton import DENSE_LIMIT, median
from fullflow.Engine.scipy_parts import differences, linalg, optimize


@lru_cache(maxsize=1)
def least_squares_has_callback() -> bool:
    """Whether this version of SciPy tells its caller about every iteration."""
    return "callback" in inspect.signature(optimize.least_squares).parameters


def residual_converged(values, tolerance):
    values = np.asarray(values, dtype=float)
    return bool(np.all(np.isfinite(values)) and np.max(np.abs(values), initial=0.0) <= tolerance)


def difference_step(method):
    eps = np.finfo(float).eps
    return np.cbrt(eps) if method == "3-point" else np.sqrt(eps)


class Remembered:
    """A function of the unknowns that keeps what it gave last, and where.

    SciPy asks for a matrix at the point whose rows it evaluated last, and takes the
    differences of its own from those rows. A matrix made for it starts from them too.
    """

    def __init__(self, fun):
        self.fun = fun
        self.x = self.f = None

    def __call__(self, x):
        self.f = self.fun(x)
        self.x = np.array(x, dtype=float, copy=True)
        return self.f

    def at(self, x):
        """What was given at ``x``, where that was the last point; None otherwise."""
        return self.f if self.x is not None and np.array_equal(x, self.x) else None


class NumericalJacobian:
    """Reuse the initial Jacobian and verify learned sparsity on later calls.

    With bounds, or with ``as_dense``, a matrix made from the learned groups has the
    numbers of the dense differences that it stands for (``JacobianStructure.dense_by_groups``,
    with a structure that is ``exact``); without either it is made as
    ``JacobianStructure.build`` makes it. ``rel_step`` is the step of the differences as a
    fraction of each unknown. A ``fun`` that is ``Remembered`` gives the rows at the point
    of the matrix without another evaluation, as SciPy's own differences have them.
    """

    def __init__(self, fun, method, bounds, *, structure=None, x0=None,
                 first=None, scaling=None, rel_step=None, as_dense=False):
        self.fun = fun
        self.method = method
        self.bounds = bounds
        self.x0 = None if x0 is None else np.array(x0, dtype=float, copy=True)
        self.first = first
        self.scaling = scaling
        self.rel_step = rel_step
        self.unbounded = bounds is None or not any(np.any(np.isfinite(b)) for b in bounds)
        self.as_dense = as_dense or not self.unbounded
        if structure is not None and structure.exact != self.as_dense:
            # A structure is learned for one kind of matrix.
            structure = None
        self.structure = structure
        # With bounds, a first matrix may itself come from the groups: they are learned from
        # a dense one only.
        if structure is not None and first is not None and not (self.as_dense and structure.groups):
            structure.observe(np.atleast_2d(first))

    def __call__(self, x):
        # The scaling Jacobian can be consumed once at its original iterate.
        first, self.first = self.first, None
        if first is not None and np.array_equal(x, self.x0):
            raw = first
        else:
            raw = None
            known = self.fun.at(x) if isinstance(self.fun, Remembered) else None
            if self.structure is not None and self.structure.groups:
                if self.as_dense:
                    raw = self.structure.dense_by_groups(
                        self.fun, x, self.method, self.bounds, self.rel_step, known)
                else:
                    raw = self.structure.build(
                        x, self.fun(x), self.fun, difference_step(self.method), self.method,
                    )
            if raw is None:
                options = {} if self.bounds is None else {"bounds": self.bounds}
                if self.rel_step is not None:
                    options["rel_step"] = self.rel_step
                if known is not None:
                    options["f0"] = known
                raw = np.atleast_2d(differences.approx_derivative(self.fun, x, method=self.method, **options))
                if self.structure is not None:
                    self.structure.dense_builds += 1
                    noise = step = None
                    if self.structure.exact and len(x) > DENSE_LIMIT:
                        # The rows at the same point once more: how far each ends apart says
                        # which entries of its row are none; see ``JacobianStructure.observe``.
                        before = np.asarray(self.fun(x) if known is None else known, dtype=float)
                        noise = np.abs(np.asarray(self.fun(x), dtype=float) - before)
                        step = (difference_step(self.method) if self.rel_step is None else self.rel_step) \
                            * np.maximum(np.abs(x), 1.0)
                    self.structure.observe(raw, noise, step)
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
    scale = column_scale(norms, median(positive))
    scaled = matrix * scale[None, :]
    if not np.all(np.isfinite(scaled)):
        raise np.linalg.LinAlgError("Non-finite scaled Jacobian")
    u, singular, vh = linalg.svd(scaled, full_matrices=False, check_finite=False)
    if not len(singular) or singular[0] == 0.0:
        return np.zeros(matrix.shape[1])
    # Damping suppresses directions associated with near-zero singular values.
    relative = singular / singular[0]
    weights = relative / (relative**2 + 1e-8) / singular[0]
    return -scale * (vh.T @ (weights * (u.T @ residual)))
