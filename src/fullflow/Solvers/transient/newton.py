"""Safeguarded Newton solver with Broyden Jacobian updates."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable
import warnings

import numpy as np
from scipy import linalg, sparse
from scipy.sparse.linalg import MatrixRankWarning
from scipy.optimize import OptimizeResult

from fullflow.Engine.newton import NewtonFailure, sparse_lu
from fullflow.Solvers.equation_scaling import EquationScaling
from fullflow.Solvers.jacobian import JacobianStructure
from fullflow.Solvers.nonlinear import column_scale, damped_direction, difference_step


@dataclass(frozen=True, slots=True)
class ModifiedNewtonOptions:
    max_iterations: int = 14
    max_jacobian_builds: int = 3
    max_backtracks: int = 9
    max_relative_evaluations: int = 4
    refresh_ratio: float = 0.80
    sufficient_decrease: float = 1.0e-4
    secant_error_limit: float = 0.65


class ModifiedNewtonFailure(RuntimeError):
    """Signal an unsuccessful nonlinear solve."""


class _InvalidNewtonTrial(ModifiedNewtonFailure):
    pass


class _FactoredNewtonMatrix:
    """Reuse a matrix factorization through safeguarded Broyden rank-one updates."""

    def __init__(self, matrix: np.ndarray):
        column_norm = np.max(np.abs(matrix), axis=0)
        positive = column_norm[column_norm > 0.0]
        if not len(positive):
            raise linalg.LinAlgError("Zero Jacobian")
        reference = float(np.median(positive))
        self.column_scale = column_scale(column_norm, reference)
        scaled = matrix * self.column_scale[np.newaxis, :]
        if not np.all(np.isfinite(scaled)):
            raise linalg.LinAlgError("Non-finite scaled Jacobian")
        self.sparse = (matrix.shape[0] == matrix.shape[1]
                       and len(self.column_scale) >= 48
                       and np.count_nonzero(scaled) < 0.12 * scaled.size)
        if self.sparse:
            try:
                self.factor = sparse_lu(sparse.csc_matrix(scaled))
            except NewtonFailure as failure:
                raise linalg.LinAlgError(str(failure)) from None
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("error", linalg.LinAlgWarning)
                self.factor = linalg.lu_factor(scaled, check_finite=False)
        self.corrections = []

    def solve(self, rhs: np.ndarray) -> np.ndarray:
        if self.sparse:
            direction = self.factor.solve(rhs)
        else:
            direction = linalg.lu_solve(self.factor, rhs, check_finite=False)
        direction = self.column_scale * direction
        for action, row, denominator in self.corrections:
            direction -= action * (float(np.dot(row, direction)) / denominator)
        if not np.all(np.isfinite(direction)):
            raise linalg.LinAlgError("Non-finite Newton direction")
        return direction

    def update(self, column: np.ndarray, row: np.ndarray) -> bool:
        action = self.solve(column)
        product = float(np.dot(row, action))
        denominator = 1.0 + product
        if (not np.isfinite(denominator)
                or abs(denominator) <= 1.0e-8 * (1.0 + abs(product))):
            return False
        self.corrections.append((action, row.copy(), denominator))
        return True


def solve_modified_newton(
    fun: Callable[[np.ndarray], np.ndarray],
    x0: np.ndarray,
    f0: np.ndarray,
    *,
    rtol: float,
    jacobian_method: str = "2-point",
    options: ModifiedNewtonOptions | None = None,
    initial_jacobian: np.ndarray | None = None,
    initial_scale: np.ndarray | None = None,
    equation_scaling: EquationScaling | None = None,
    on_jacobian_build: Callable[[], None] | None = None,
    jacobian_structure: JacobianStructure | None = None,
) -> OptimizeResult:
    """Solve an unbounded system using modified Newton and Broyden updates."""
    opt = options or ModifiedNewtonOptions()
    x0 = np.asarray(x0, dtype=float)
    f0 = np.asarray(f0, dtype=float)
    if x0.ndim != 1 or f0.ndim != 1 or not len(x0) or len(f0) < len(x0):
        raise ModifiedNewtonFailure("Modified Newton requires m >= n > 0.")
    if not np.all(np.isfinite(x0)) or not np.all(np.isfinite(f0)):
        raise ModifiedNewtonFailure("Modified Newton requires finite initial values.")
    if jacobian_method not in {"2-point", "3-point"}:
        raise ModifiedNewtonFailure("Unsupported numerical Jacobian method.")
    if rtol <= 0.0 or not np.isfinite(rtol):
        raise ModifiedNewtonFailure("Invalid residual tolerance.")

    # Newton operates in magnitude-scaled unknown coordinates y = x / scale.
    scale = np.maximum(np.abs(x0), 1.0)
    y = x0 / scale
    f = (equation_scaling.residual(f0) if equation_scaling is not None
         else f0.copy())
    count = 0
    builds = 0
    updates = 0
    total_iterations = 0
    matrix = None
    factorization = None
    fresh_matrix = False
    reused_jacobian = False
    last_secant_error = None
    eps = difference_step(jacobian_method)
    max_evals = max(20, opt.max_relative_evaluations * (len(x0) + 1)) + 2 * opt.max_backtracks

    if initial_jacobian is not None and initial_scale is not None:
        prior_matrix = np.asarray(initial_jacobian, dtype=float)
        prior_scale = np.asarray(initial_scale, dtype=float)
        if (prior_matrix.shape == (len(f), len(y))
                and prior_scale.shape == scale.shape
                and np.all(np.isfinite(prior_matrix))
                and np.all(np.isfinite(prior_scale))
                and np.all(prior_scale > 0.0)):
            # Transform the previous Jacobian to the current unknown coordinates.
            ratio = scale / prior_scale
            if np.all(np.isfinite(ratio)) and np.all((ratio >= 0.2) & (ratio <= 5.0)):
                matrix = prior_matrix * ratio[np.newaxis, :]
                if np.all(np.isfinite(matrix)):
                    reused_jacobian = True
                else:
                    matrix = None

    def evaluate(candidate_y: np.ndarray) -> np.ndarray:
        """Evaluate the residual at a candidate Newton iterate."""
        nonlocal count
        if count >= max_evals:
            raise ModifiedNewtonFailure("Modified Newton evaluation budget exhausted.")
        candidate_x = candidate_y * scale
        if not np.all(np.isfinite(candidate_x)):
            raise _InvalidNewtonTrial("Non-finite trial unknowns.")
        values = np.asarray(fun(candidate_x), dtype=float)
        count += 1
        if values.shape != f0.shape:
            raise ModifiedNewtonFailure("Inconsistent trial residual shape.")
        if not np.all(np.isfinite(values)):
            raise _InvalidNewtonTrial("Non-finite trial residuals.")
        return equation_scaling.residual(values) if equation_scaling is not None else values

    def build_jacobian(current_y: np.ndarray, current_f: np.ndarray) -> np.ndarray:
        """Build a finite-difference Newton Jacobian."""
        nonlocal builds, f
        if builds >= opt.max_jacobian_builds:
            raise ModifiedNewtonFailure("Jacobian refresh limit reached.")
        builds += 1
        if on_jacobian_build is not None:
            on_jacobian_build()
        jac = (jacobian_structure.build(current_y, current_f, evaluate, eps, jacobian_method)
               if jacobian_structure is not None else None)
        if jac is None:
            jac = np.empty((len(current_f), len(current_y)), dtype=float)
            for j in range(len(current_y)):
                step = eps * max(abs(float(current_y[j])), 1.0)
                positive = current_y.copy()
                positive[j] += step
                positive_f = evaluate(positive)
                if jacobian_method == "3-point":
                    negative = current_y.copy()
                    negative[j] -= step
                    negative_f = evaluate(negative)
                    jac[:, j] = (positive_f - negative_f) / (2.0 * step)
                else:
                    jac[:, j] = (positive_f - current_f) / step
            if jacobian_structure is not None:
                jacobian_structure.dense_builds += 1
                jacobian_structure.observe(jac)
        if not np.all(np.isfinite(jac)):
            raise ModifiedNewtonFailure("Non-finite numerical Jacobian.")
        if equation_scaling is not None and equation_scaling.scales is None:
            jac = equation_scaling.fit(jac)
            f = equation_scaling.residual(f)
        return jac

    for iteration in range(opt.max_iterations):
        total_iterations = iteration + 1
        if float(np.max(np.abs(f))) <= rtol:
            break
        if matrix is None:
            matrix = build_jacobian(y, f)
            fresh_matrix = True

        try:
            if len(f) == len(y) and len(y) >= 48:
                if factorization is None:
                    factorization = _FactoredNewtonMatrix(matrix)
                direction = factorization.solve(-f)
            else:
                column_norm = np.max(np.abs(matrix), axis=0)
                positive_norm = column_norm[column_norm > 0.0]
                if not len(positive_norm):
                    raise linalg.LinAlgError("Zero Jacobian")
                reference = float(np.median(positive_norm))
                scale_of_columns = column_scale(column_norm, reference)
                scaled_matrix = matrix * scale_of_columns[np.newaxis, :]
                if len(f) == len(y):
                    scaled_direction = linalg.solve(
                        scaled_matrix, -f, check_finite=False, assume_a="gen",
                    )
                else:
                    scaled_direction, _, rank, _ = linalg.lstsq(
                        scaled_matrix, -f, cond=1.0e-12, check_finite=False,
                        lapack_driver="gelsy",
                    )
                    if rank < len(y):
                        raise linalg.LinAlgError("Rank-deficient Jacobian")
                direction = scale_of_columns * scaled_direction
        except (linalg.LinAlgError, MatrixRankWarning, ValueError, FloatingPointError, OverflowError, RuntimeError):
            direction = damped_direction(matrix, f)
            if not np.any(direction):
                if fresh_matrix or builds >= opt.max_jacobian_builds:
                    raise ModifiedNewtonFailure("Cannot solve Newton direction.")
                matrix = None
                factorization = None
                continue

        if not np.all(np.isfinite(direction)):
            raise ModifiedNewtonFailure("Non-finite Newton direction.")
        if not np.any(direction):
            matrix = None
            factorization = None
            continue

        # Backtracking accepts only sufficient residual reduction or convergence.
        old_norm = float(np.linalg.norm(f))
        factor = 1.0
        trial = None
        for _ in range(opt.max_backtracks):
            trial_y = y + factor * direction
            try:
                trial_f = evaluate(trial_y)
            except (_InvalidNewtonTrial, ValueError, OverflowError, FloatingPointError):
                factor *= 0.5
                continue
            if (float(np.max(np.abs(trial_f))) <= rtol or
                    float(np.linalg.norm(trial_f)) < old_norm * (1.0 - opt.sufficient_decrease * factor)):
                trial = trial_y, trial_f
                break
            factor *= 0.5
        if trial is None:
            # A fresh matrix at an unchanged iterate cannot benefit from another
            # identical finite-difference build. Let the trust-region solver recover.
            if fresh_matrix or builds >= opt.max_jacobian_builds:
                raise ModifiedNewtonFailure("Backtracking did not reduce the residual.")
            matrix = None
            factorization = None
            continue
        trial_y, trial_f = trial
        fresh_matrix = False

        dy = trial_y - y
        df = trial_f - f
        # Compare the secant prediction with the actual residual change before
        # trusting another Broyden update.
        predicted_df = matrix @ dy
        prediction_scale = max(float(np.linalg.norm(df)), float(np.linalg.norm(predicted_df)))
        if prediction_scale > 0.0 and np.isfinite(prediction_scale):
            last_secant_error = float(np.linalg.norm(df - predicted_df)) / prediction_scale
        else:
            last_secant_error = None
        y, f = trial_y, trial_f
        converged = float(np.max(np.abs(f))) <= rtol
        denom = float(np.dot(dy, dy))
        if (not np.isfinite(denom) or denom <= 1.0e-24
                or last_secant_error is None
                or not np.isfinite(last_secant_error)
                or last_secant_error > opt.secant_error_limit):
            matrix = None
            factorization = None
        else:
            update_column = df - predicted_df
            update_row = dy / denom
            matrix += np.outer(update_column, update_row)
            if factorization is not None:
                try:
                    stable = factorization.update(update_column, update_row)
                except (linalg.LinAlgError, ValueError, FloatingPointError, OverflowError):
                    stable = False
                if not stable:
                    matrix = None
                    factorization = None
            updates += 1
            if matrix is not None and (not np.all(np.isfinite(matrix)) or
                                       float(np.linalg.norm(f)) > opt.refresh_ratio * old_norm):
                matrix = None
                factorization = None
        if converged:
            break
    else:
        raise ModifiedNewtonFailure("Modified Newton iteration limit reached.")

    if not np.all(np.isfinite(f)) or float(np.max(np.abs(f))) > rtol:
        raise ModifiedNewtonFailure("Modified Newton did not reach the residual tolerance.")

    raw_f = equation_scaling.raw(f) if equation_scaling is not None else f
    return OptimizeResult(
        x=y * scale,
        fun=raw_f.copy(),
        scaled_fun=f.copy(),
        success=True,
        status=1,
        message=f"Newton/Broyden accepted after {total_iterations} iteration{'s' if total_iterations != 1 else ''}.",
        nfev=count,
        njev=builds,
        nit=total_iterations,
        broyden_updates=updates,
        jacobian=matrix.copy() if matrix is not None else None,
        jacobian_scale=scale.copy() if matrix is not None else None,
        jacobian_reused=reused_jacobian,
        jacobian_rebuilt=builds > 0,
        jacobian_secant_error=last_secant_error,
        cost=0.5 * float(np.dot(f, f)),
        optimality=float(np.max(np.abs(f))) if len(f) else 0.0,
        method="newton-broyden",
    )
