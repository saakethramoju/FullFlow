"""Modified Newton iteration with colored finite-difference Jacobians.

The iteration matrix is built in scaled coordinates: columns by
``max(|x|, 1)`` and algebraic rows by the largest scaled Jacobian entry
(integration rows are already normalized). Row scales are refitted at every
Jacobian build. A step is accepted only when the maximum scaled residual at
the evaluated point is at or below ``rtol``.
"""

from __future__ import annotations

import copy
import math

import numpy as np

from .scipy_parts import is_sparse, lu_factor, lu_solve, sparse, sparse_linalg
from .structure import color_columns

_EPS = np.finfo(float).eps
# Forward-difference step; larger than sqrt(eps) to tolerate inner-iteration noise in components.
_STEP = _EPS ** (1.0 / 3.0)
# Systems with more unknowns than this use sparse matrices and sparse LU.
DENSE_LIMIT = 200
# Rank-one updates kept on a sparse factorization before updates stop.
_MAX_UPDATES = 50


class NewtonFailure(Exception):
    pass


class NewtonStalled(NewtonFailure):
    """The iteration went as far as it could: the residual fell no further, or the iterations ran out.

    A solve that ends so may still meet a looser tolerance.
    """


def _dense_lu(matrix, check_finite):
    """Dense LU factors; a singular matrix gives a zero pivot."""
    return lu_factor(matrix, check_finite)[0]


def sparse_lu(matrix):
    """Sparse LU factors of a matrix; NewtonFailure for a singular one.

    The sparse solver is given a matrix only where each row can be paired with a
    column of its own in which it holds an entry. Handed any other, such as one
    with a row that holds nothing, it reads past what it was given, and that can
    end the process. A matrix that is singular in its numbers alone it refuses.
    """
    from scipy.sparse.csgraph import structural_rank

    matrix = sparse.csc_matrix(matrix)
    if not np.all(np.isfinite(matrix.data)):
        raise NewtonFailure("non-finite iteration matrix")
    rows, columns = matrix.shape
    if rows == columns and structural_rank(matrix) < rows:
        raise NewtonFailure("singular iteration matrix: an equation or an unknown with no entry of its own")
    try:
        return sparse_linalg.splu(matrix)
    except RuntimeError as error:
        raise NewtonFailure(f"singular iteration matrix: {error}") from None


def median(values) -> float:
    """``np.median`` of numbers that are not NaN, to the last bit.

    NumPy's own looks for masked arrays, and loads them for that: 3 ms of a first solve.
    """
    values = np.ravel(np.asarray(values, dtype=float))
    half = len(values) // 2
    if len(values) % 2:
        return float(np.partition(values, half)[half])
    ordered = np.partition(values, (half - 1, half))
    return float((ordered[half - 1] + ordered[half]) / 2.0)


def fit_row_scales(matrix: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Row scales for algebraic rows (mask True); same rule as the general solver's equation scaling."""
    if is_sparse(matrix):
        row_size = np.asarray(abs(matrix).max(axis=1).todense(), dtype=float).ravel()
    else:
        row_size = np.max(np.abs(matrix), axis=1, initial=0.0)
    scales = np.ones(len(mask), dtype=float)
    valid = mask & np.isfinite(row_size) & (row_size >= 1.0e-10)
    typical = median(row_size[valid]) if np.any(valid) else 1.0
    largest = min(1.0e12, max(1.0e-10, typical * 1000.0))
    scales[valid] = np.clip(row_size[valid], 1.0e-10, largest)
    return scales


class Sizes:
    """What the rows of integrated States that are unknowns themselves are measured against.

    Such a row is what is left of the step over the largest of what the State is, what it was before the step, and
    what its rate moves it by, but no less than 1. A State that grows fast changes the size of its own row, and
    Newton's steps would follow that size, and not the State: the rows are taken against the sizes that the matrix
    was made with. ``rows`` are the rows, ``columns`` the unknowns, and ``previous`` what each was before the step.
    """

    __slots__ = ("rows", "columns", "previous")

    def __init__(self, rows, columns, previous):
        self.rows, self.columns, self.previous = rows, columns, previous

    def at(self, x):
        now, before = np.abs(x[self.columns]), np.abs(self.previous)
        return np.maximum(np.maximum(now, before), np.maximum(np.abs(x[self.columns] - self.previous), 1.0))

    def column_scale(self, x):
        """What each unknown is measured against in a matrix made at ``x``: these States as their rows are."""
        scale = np.maximum(np.abs(x), 1.0)
        scale[self.columns] = self.at(x)
        return scale

    def level(self, scaled, x, column_scale):
        """The rows ``scaled`` at ``x`` against the sizes of the matrix with ``column_scale``."""
        levelled = scaled.copy()
        levelled[self.rows] = scaled[self.rows] * (self.at(x) / column_scale[self.columns])
        return levelled


class JacobianModel:
    """Factorized iteration matrix plus the data it was built from.

    Dense matrices are refactorized after each secant update. Sparse matrices
    keep their factorization and apply the updates through the
    Sherman-Morrison formula.
    """

    __slots__ = ("lu", "matrix", "column_scale", "row_scale", "dt", "key", "age", "updates", "raw", "mask")

    def __init__(self, matrix, column_scale, row_scale, dt, key):
        self.column_scale = column_scale
        self.row_scale = row_scale
        self.dt = dt
        self.key = key
        self.age = 0
        self.raw = None
        self.mask = None
        if matrix.shape[0] > matrix.shape[1]:
            # The general solver takes more equations than unknowns, and says why where they disagree.
            raise NewtonFailure("not as many equations as unknowns")
        if is_sparse(matrix):
            matrix = sparse.csc_matrix(matrix)
            self.lu = sparse_lu(matrix)
            self.updates = []
        else:
            self.lu = _dense_lu(matrix, check_finite=True)
            self.updates = None
        self.matrix = matrix

    @classmethod
    def from_jacobian(cls, jacobian, x, mask, dt, key, row_scale=None, sizes=None):
        """Scale columns by ``max(|x|, 1)``, or as ``sizes`` says, and rows by ``row_scale`` (fitted when None)."""
        column_scale = np.maximum(np.abs(x), 1.0) if sizes is None else sizes.column_scale(x)
        if is_sparse(jacobian):
            scaled = sparse.csr_matrix(jacobian) @ sparse.diags(column_scale)
        else:
            scaled = jacobian * column_scale[None, :]
        if row_scale is None:
            row_scale = fit_row_scales(scaled, mask)
        if is_sparse(scaled):
            matrix = sparse.diags(1.0 / row_scale) @ scaled
        else:
            matrix = scaled / row_scale[:, None]
        return cls(matrix, column_scale, row_scale, dt, key)

    def copy(self):
        """The same matrix, which updates of this one do not reach."""
        copied = copy.copy(self)
        if self.updates is None:
            copied.matrix = self.matrix.copy()
            copied.lu = (self.lu[0].copy(), self.lu[1].copy())
        else:
            copied.updates = list(self.updates)
        return copied

    def _solve(self, rhs: np.ndarray) -> np.ndarray:
        if self.updates is None:
            return lu_solve(self.lu, rhs)
        y = self.lu.solve(np.asarray(rhs, dtype=float))
        for w, v, _, d in self.updates:
            y = y - w * (float(v @ y) / d)
        return y

    def step(self, scaled_residual: np.ndarray) -> np.ndarray:
        return -self._solve(scaled_residual) * self.column_scale

    def broyden(self, dx: np.ndarray, d_scaled_residual: np.ndarray) -> bool:
        """Rank-one secant update in scaled coordinates; False if the update is unusable."""
        s = dx / self.column_scale
        ss = float(s @ s)
        if not ss > 0.0:
            return False
        if self.updates is not None:
            if len(self.updates) >= _MAX_UPDATES:
                return False
            product = self.matrix @ s
            for _, v, u, _ in self.updates:
                product = product + u * float(v @ s)
            u = (d_scaled_residual - product) / ss
            if not np.all(np.isfinite(u)):
                return False
            w = self._solve(u)
            d = 1.0 + float(s @ w)
            if not (np.all(np.isfinite(w)) and abs(d) > 1.0e-12):
                return False
            self.updates.append((w, s, u, d))
            self.age += 1
            return True
        matrix = self.matrix + np.outer(d_scaled_residual - self.matrix @ s, s / ss)
        if not np.all(np.isfinite(matrix)):
            return False
        try:
            lu = _dense_lu(matrix, check_finite=False)
        except Exception:
            return False
        if not np.all(np.isfinite(lu[0])) or np.min(np.abs(np.diag(lu[0]))) == 0.0:
            return False
        self.matrix = matrix
        self.lu = lu
        self.age += 1
        return True


class ColoredJacobian:
    """Forward differences, one residual call per color group."""

    def __init__(self, pattern: np.ndarray | None, n: int, m: int):
        if pattern is None:
            pattern = np.ones((m, n), dtype=bool)
        self.pattern = pattern
        self.colors = color_columns(pattern)
        self.rows = [np.flatnonzero(pattern[:, j]) for j in range(n)]
        # The rows that a group reaches, in order. np.unique would load NumPy's masked arrays, 3 ms.
        self.group_rows = [np.flatnonzero(pattern[:, group].any(axis=1))
                           if len(group) else np.zeros(0, int) for group in self.colors]
        self.sparse = n > DENSE_LIMIT
        # Each group's entries at once, in the order of its columns and of their rows: the row,
        # the column, and the place of the column in the group.
        self._entries = []
        for group in self.colors:
            counts = [len(self.rows[j]) for j in group]
            self._entries.append((
                np.concatenate([self.rows[j] for j in group]) if len(group) else np.zeros(0, int),
                np.repeat(np.asarray(group, dtype=int), counts),
                np.repeat(np.arange(len(group)), counts),
            ))

    def build(self, fun, x: np.ndarray, r0: np.ndarray, lower: np.ndarray, upper: np.ndarray,
              probe=None, shorter=1.0, sizes=None):
        """``probe(trial, k)``, when given, evaluates the probe of color ``k`` in place of ``fun``.

        ``shorter`` is what the difference step is shortened by; see ``TransientStepSolve.shorter``.
        ``sizes``, when given, are what each unknown's step is a part of, in place of ``max(|x|, 1)``.
        """
        n = len(x)
        if self.sparse:
            entries, row_index, column_index = [], [], []
        else:
            jac = np.zeros((len(r0), n))
        for k, group in enumerate(self.colors):
            h = _STEP * shorter * (np.maximum(np.abs(x[group]), 1.0) if sizes is None else sizes[group])
            forward = x[group] + h
            flip = forward > upper[group]
            h = np.where(flip, -h, h)
            trial = x.copy()
            trial[group] = x[group] + h
            # Recompute the actual step for exact representation in floating point.
            h = trial[group] - x[group]
            r = fun(trial) if probe is None else probe(trial, k)
            if r is None or not np.all(np.isfinite(r)):
                # A point the model cannot be evaluated at, as past the end of a table: the other way.
                h = -h
                trial[group] = x[group] + h
                h = trial[group] - x[group]
                r = fun(trial) if probe is None else probe(trial, k)
                if r is None or not np.all(np.isfinite(r)):
                    raise NewtonFailure("non-finite residual in Jacobian probe")
            diff = r - r0
            rows, columns, places = self._entries[k]
            if self.sparse:
                entries.append(diff[rows] / h[places])
                row_index.append(rows)
                column_index.append(columns)
            else:
                jac[rows, columns] = diff[rows] / h[places]
        if self.sparse:
            if not entries:
                return sparse.csc_matrix((len(r0), n))
            return sparse.csc_matrix(
                (np.concatenate(entries), (np.concatenate(row_index), np.concatenate(column_index))),
                shape=(len(r0), n))
        return jac


# A single step, taken to find a switch or a rate, may iterate this long: its matrix costs one
# evaluation for each unknown, so a few more iterations are cheaper than a new matrix. Runs of
# plain steps keep the shorter limit, and with it the points the general solver arrives at.
SINGLE_ITERATIONS = 40

# What the difference step of a matrix is shortened by for a bold solve. The usual one keeps rounding out, but is
# 1 % of an unknown of 0.0005, such as the way a stiff line stretches, and Newton then closes in slowly or not at all.
CLOSER = 0.01


def newton_solve(fun, x_start, *, model_getter, rtol, lower, upper, max_iterations=12,
                 r_start=None, rebuild_cost=1, start_rtol=None, fine=None, sizes=None, bold=False):
    """Iterate from ``x_start``; ``model_getter(x, r, force)`` returns (JacobianModel, built).

    Between builds the matrix receives Broyden updates from accepted iterates.
    It is rebuilt at the current iterate when the observed contraction predicts
    more remaining iterations than a rebuild costs (``rebuild_cost`` residual
    calls plus three iterations), or when a step from a matrix built elsewhere
    does not reduce the residual. With a matrix built at the current iterate a
    failed step is backtracked. Returns (x, r, iterations, builds); the network
    holds the evaluation of ``x`` on return. Raises NewtonFailure otherwise.
    ``start_rtol``, when given, is what the starting point has to pass to be taken as it is.
    ``sizes`` are the ``Sizes`` of the rows of integrated States. ``bold`` makes a matrix
    at every iterate, and takes a step where that matrix puts the solution nearer to its end
    than to its start, whatever the residual does. Where a row is stiff at a stop or its
    largest entry says little, the residual rises on the way to the solution.

    The tolerance is one on the rows, each against the largest entry of its row of the
    matrix. ``fine``, when given, says how far each unknown may still move: Newton then
    goes on from where the tolerance was met while its next step would move an unknown
    by more than that, as long as each step is smaller than the one before and leaves
    the rows within the tolerance. It is given where an answer is differenced or combined
    afterwards, and where a row's largest entry says little about its unknown.
    """
    x = np.array(x_start, dtype=float)
    r = fun(x) if r_start is None else r_start
    if r is None or not np.all(np.isfinite(r)):
        raise NewtonFailure("residual evaluation failed at the initial point")
    model, here = model_getter(x, r, False)
    builds = int(here)
    scaled = r / model.row_scale
    norm = float(np.max(np.abs(scaled))) if len(scaled) else 0.0
    def level(scaled, x):
        return scaled if sizes is None else sizes.level(scaled, x, model.column_scale)

    def next_step(x, scaled):
        """Where the next step leads, and how many times what ``fine`` allows it moves an unknown."""
        dx = model.step(level(scaled, x))
        if not np.all(np.isfinite(dx)):
            return x, 0.0
        trial = np.clip(x + dx, lower, upper)
        return trial, float(np.max(np.abs(trial - x) / fine, initial=0.0))

    def finish(x, r, scaled, norm, iterations, last=None):
        """The answer from ``x``, where the rows are within tolerance; ``last`` is the step that led there."""
        if fine is None:
            return x, r, iterations, builds
        before, kept, back, further = None, None, False, 0
        for _ in range(2 * max_iterations + 2):
            trial, size = next_step(x, scaled)
            if last is not None and (size > 1.0 or before is not None):
                # What the rows did over the last step goes into the matrix before the next one
                # is looked at: of the step that led to the tolerance once another is needed,
                # of a step taken here at once.
                updated = model.broyden(*last)
                last = None
                if updated:
                    continue
            if before is not None and not size < before:
                # The step after the one taken last is no smaller: that one is taken back.
                x, r = kept
                back = True
                break
            if not size > 1.0 or further >= max_iterations:
                break
            r_trial = fun(trial)
            good = r_trial is not None and np.all(np.isfinite(r_trial))
            if good:
                trial_scaled = r_trial / model.row_scale
                trial_norm = float(np.max(np.abs(trial_scaled))) if len(trial_scaled) else 0.0
                good = trial_norm <= max(norm, rtol)
            if not good:
                back = True
                break
            further += 1
            kept, last = (x, r), (trial - x, level(trial_scaled, trial) - level(scaled, x))
            x, r, scaled, norm, before = trial, r_trial, trial_scaled, trial_norm, size
        if back:
            # The network holds the evaluation of the answer on return.
            r = fun(x)
        return x, r, iterations, builds

    if norm <= (rtol if start_rtol is None else start_rtol):
        if here:
            r = fun(x)
        return finish(x, r, scaled, norm, 0)
    threshold = 3.0 + float(rebuild_cost)
    iterations = 0
    while iterations < max_iterations:
        iterations += 1
        dx = model.step(level(scaled, x))
        if not np.all(np.isfinite(dx)):
            if here:
                raise NewtonFailure("non-finite Newton step")
            model, here = model_getter(x, r, True)
            builds += 1
            scaled = r / model.row_scale
            norm = float(np.max(np.abs(scaled)))
            continue
        alpha = 1.0
        moved = False
        while alpha >= 1.0 / 64.0:
            trial = np.clip(x + alpha * dx, lower, upper)
            r_trial = fun(trial)
            if r_trial is not None and np.all(np.isfinite(r_trial)):
                trial_scaled = r_trial / model.row_scale
                trial_norm = float(np.max(np.abs(trial_scaled))) if len(trial_scaled) else 0.0
                if trial_norm <= rtol:
                    return finish(trial, r_trial, trial_scaled, trial_norm, iterations,
                                  (trial - x, level(trial_scaled, trial) - level(scaled, x)))
                if bold:
                    size = np.maximum(np.abs(x), 1.0)
                    ahead = model.step(level(trial_scaled, trial))
                    moved = bool(np.max(np.abs(ahead) / size) <= (1.0 - 0.25 * alpha) * np.max(np.abs(dx) / size))
                else:
                    moved = trial_norm < norm
                if moved:
                    break
            if not here:
                break
            alpha *= 0.5
        if not moved:
            if here:
                raise NewtonStalled("line search failed with a current Jacobian")
            model, here = model_getter(x, r, True)
            builds += 1
            scaled = r / model.row_scale
            norm = float(np.max(np.abs(scaled)))
            continue
        contraction = trial_norm / norm if norm > 0.0 else 0.0
        if not bold:
            model.broyden(trial - x, level(trial_scaled, trial) - level(scaled, x))
        x, r, scaled, norm = trial, r_trial, trial_scaled, trial_norm
        here = False
        if contraction > 0.0:
            needed = math.log(rtol / norm) / math.log(contraction) if contraction < 1.0 else math.inf
        else:
            needed = 0.0
        if bold or needed > threshold or needed > max_iterations - iterations:
            model, here = model_getter(x, r, True)
            builds += 1
            scaled = r / model.row_scale
            norm = float(np.max(np.abs(scaled)))
    raise NewtonStalled("Newton did not converge")


def polish(fun, x, r, *, model_getter, lower, upper, max_builds=6, step_tolerance=1.0e-12):
    """Full Newton steps with fresh matrices while the scaled residual keeps falling.

    Used after acceptance where results must be converged well below the
    acceptance tolerance (steady states). The network holds the evaluation of
    the returned point. Returns (x, r, builds).
    """
    builds = 0
    while builds < max_builds:
        model, _ = model_getter(x, r, True)
        builds += 1
        scaled = r / model.row_scale
        norm = float(np.max(np.abs(scaled))) if len(scaled) else 0.0
        if norm == 0.0:
            break
        dx = model.step(scaled)
        if not np.all(np.isfinite(dx)):
            break
        trial = np.clip(x + dx, lower, upper)
        r_trial = fun(trial)
        if r_trial is None or not np.all(np.isfinite(r_trial)):
            fun(x)
            break
        trial_norm = float(np.max(np.abs(r_trial / model.row_scale)))
        if not trial_norm < norm:
            fun(x)
            break
        x, r = trial, r_trial
        if np.max(np.abs(dx) / np.maximum(np.abs(x), 1.0)) <= step_tolerance:
            break
    return x, r, builds
