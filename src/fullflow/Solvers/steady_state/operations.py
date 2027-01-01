"""One-shot steady-state operations."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any
import time

import numpy as np

from .settings import LeastSquaresSettings, StateEvaluationSettings
from .statistics import SolverStatistics, statistics_path
from fullflow.Engine.runtime import engine_enabled, resume, suspend
from fullflow.Engine.scipy_parts import Solution, optimize, sparse
from fullflow.Engine.steady import rows_for
from fullflow.Exports.HDF5 import HDF5Target, run_group_path, safe_group_name, write_tables
from fullflow.Exceptions import (FullFlowConfigurationError, FullFlowStateError, SolverConvergenceError,
                                 SolverSetupError)
from fullflow.Solvers.equation_scaling import EquationScaling
from fullflow.Solvers.linearization.checkpoints import captured, give_back, held_objects, put_back
from fullflow.Solvers.jacobian import JacobianStructure
from fullflow.Solvers.nonlinear import NumericalJacobian


# A row holds to rounding where it is this small against how strongly it answers to the unknowns.
_ROUNDING = 1.0e3 * np.finfo(float).eps
# Newton steps that an answer may take after it looked converged, while each brings it closer:
# enough for a root of zero slope, where each step only halves the distance, from where Newton
# stopped to a part _FLOOR of the guess and on to rounding.
_HELD_STEPS = 60
# Below this part of its guess (of 1 where the guess is 0) an unknown is as good as 0: the size
# a step is measured against, which a root at 0 of zero slope is only ever halved towards.
_FLOOR = np.sqrt(np.finfo(float).eps)


def _prepares(cache) -> bool:
    """Whether a component of ``cache`` has a ``pre_evaluation()`` of its own, which may change the network.

    Where none has, the view of the network made before them is the view after them.
    """
    from fullflow.System.Component import Component

    plain = Component.pre_evaluation
    return any(getattr(call, "__func__", None) is not plain for call in cache.pre_evaluation_callables)

@dataclass(slots=True)
class StaticDiagnostics:
    """Timing information for a static evaluation."""

    elapsed_time: float


@dataclass(slots=True)
class SolveDiagnostics:
    """Data needed for verbose nonlinear-solver reporting."""

    sol: Any
    x0: np.ndarray
    settings: LeastSquaresSettings
    overconstrained: bool
    elapsed_time: float


class StaticEvaluation:
    """Evaluate a network without changing any iteration variable by solving."""

    def __init__(self, network, refresh_cache: Callable[[], Any], evaluator) -> None:
        self.network = network
        self.refresh_cache = refresh_cache
        self.evaluator = evaluator

    def run_once(
        self,
        filename: str | None = None,
        state_settings: StateEvaluationSettings | None = None,
        group_path: str = "steady_state",
        metadata: dict[str, Any] | None = None,
        keep_records: bool = True,
    ):
        """Run pre-evaluation, settle derived states, and export results.

        Without ``keep_records`` the network's values are neither listed nor
        written: the caller keeps the few it was asked for.
        """
        state_settings = state_settings or StateEvaluationSettings()
        state_settings.validate()

        start_time = time.perf_counter()

        # Pre-evaluation may change the network structure.
        cache = self.refresh_cache()
        if _prepares(cache):
            cache.run_pre_evaluation()
            self.refresh_cache()

        self.evaluator.run(
            max_passes=state_settings.max_passes,
            tolerance=state_settings.tolerance,
        )
        elapsed_time = time.perf_counter() - start_time

        if not keep_records:
            return [], StaticDiagnostics(elapsed_time=elapsed_time)
        records = self.network._save_records(filename=filename, group_path=group_path, metadata=metadata)

        if filename is not None:
            write_tables(
                HDF5Target(filename, f"{safe_group_name(self.network.name)}/{group_path}"),
                {
                    "diagnostics": [
                        {
                            "solver_type": "static_evaluation",
                            "solve_time_s": elapsed_time,
                        }
                    ]
                },
            )

        return records, StaticDiagnostics(elapsed_time=elapsed_time)


class NonlinearSolve:
    """Execute one bounded or unbounded nonlinear least-squares solve."""

    def __init__(
        self,
        network,
        refresh_cache: Callable[[], Any],
        evaluator,
        residual_function: Callable[[np.ndarray], np.ndarray],
        static_runner: StaticEvaluation,
    ) -> None:
        self.network = network
        self.refresh_cache = refresh_cache
        self.evaluator = evaluator
        self.residual_function = residual_function
        self.static_runner = static_runner

    def run_once(
        self,
        filename: str | None = None,
        least_squares_settings: LeastSquaresSettings | None = None,
        state_settings: StateEvaluationSettings | None = None,
        statistics: SolverStatistics | None = None,
        statistics_filename: str | None = None,
        group_path: str = "steady_state",
        metadata: dict[str, Any] | None = None,
        keep_records: bool = True,
    ):
        """Run one steady-state solve on the current concrete network."""
        ls_settings = least_squares_settings or LeastSquaresSettings()
        state_settings = state_settings or StateEvaluationSettings(max_passes=50)
        statistics = statistics or SolverStatistics(enabled=False)
        ls_settings.validate()
        state_settings.validate()

        # Refresh the runtime view after component preparation.
        cache = self.refresh_cache()
        accepted_snapshot = cache.snapshot_mutable_states()
        try:
            if _prepares(cache):
                cache.run_pre_evaluation()
                cache = self.refresh_cache()
            if hasattr(cache, "configure_sensor_balances"):
                cache.configure_sensor_balances(float(self.network.time.value), stop_on_missing=True)
            # Compiled rows made in an earlier solve of this network are used again.
            compiled_rows = rows_for(self.network)
            compiled_rows.serve(cache, state_settings.max_passes, state_settings.tolerance)

            x0 = np.array(cache.iteration_values, dtype=float)
            if not np.all(np.isfinite(x0)):
                from fullflow.Solvers.check import unfinished_start

                raise FullFlowStateError(unfinished_start(
                    cache.iteration_variables, cache.iteration_labels, x0))
            statistics.reset()
            statistics.configure(
                cache=cache,
                least_squares_settings=ls_settings,
                state_settings=state_settings,
                x0=x0,
            )

            # Validate the initial state and detect static networks before SciPy.
            self.evaluator.run(
                max_passes=state_settings.max_passes,
                tolerance=state_settings.tolerance,
            )
            r0 = cache.collect_residuals()
            statistics.record(x0, r0, cache, phase="initial")

            # Seed invalid-trial handling from the valid initial point.
            residual_owner = getattr(self.residual_function, "__self__", None)
            if residual_owner is not None:
                if hasattr(residual_owner, "_last_valid_x"):
                    residual_owner._last_valid_x = np.array(x0, dtype=float)
                if hasattr(residual_owner, "_last_valid_residual"):
                    residual_owner._last_valid_residual = np.array(r0, dtype=float)

            if len(x0) == 0 and len(r0) == 0:
                return self.static_runner.run_once(
                    filename=filename,
                    state_settings=state_settings,
                    group_path=group_path,
                    metadata=metadata,
                    keep_records=keep_records,
                )

            if not np.all(np.isfinite(r0)):
                from fullflow.Solvers.check import unfinished_rows

                message = unfinished_rows(cache.collect_residual_labels(), r0)
                if message is not None:
                    # A ValueError, as SciPy's own was.
                    raise FullFlowConfigurationError(message)

            if len(r0) < len(x0):
                from fullflow.Solvers.check import failure

                raise SolverSetupError(failure(cache, "There are fewer equations than unknowns."))

            start_time = time.perf_counter()
            scaling = EquationScaling(np.ones(len(r0), dtype=bool))
            initial_zero = (
                not np.any(r0)
                and np.all(np.isfinite(x0))
                and np.all(x0 >= cache.lower_bounds)
                and np.all(x0 <= cache.upper_bounds)
                and not (ls_settings.solver_method == "lm" and
                         any(state.has_bounds for state in cache.iteration_variables))
            )
            engine_sol = dropped = None
            if not initial_zero and engine_enabled() and len(x0) and len(r0) == len(x0):
                engine_sol = self._engine_solve(cache, x0, r0, ls_settings, state_settings)
                if engine_sol is not None:
                    self._judged(cache, *engine_sol, x0, ls_settings, state_settings)
                    if getattr(engine_sol[0], "unheld", None):
                        # Newton stopped where the rows looked small, and one more step shows that it is
                        # no answer: least squares goes on from the start, as where Newton finds none.
                        dropped, engine_sol = engine_sol, None
                if engine_sol is None:
                    suspend(cache)
                    cache.assign_iteration_values(x0)
            if engine_sol is not None:
                sol, scaling = engine_sol
                elapsed_time = time.perf_counter() - start_time
            elif initial_zero:
                sol = Solution(
                    x=x0.copy(), fun=r0.copy(), success=True, status=1,
                    message="Initial residual is zero.", nfev=1, njev=0,
                    cost=0.0, optimality=0.0,
                    active_mask=np.zeros(len(x0), dtype=int),
                )
                elapsed_time = time.perf_counter() - start_time
            else:
                if len(x0):
                    bounds = (cache.lower_bounds, cache.upper_bounds)
                    first_jac = scaling.initialize(
                        self.residual_function, x0, ls_settings.jacobian_method,
                        bounds=bounds,
                    )
                else:
                    first_jac = None
                solver_kwargs = self._least_squares_kwargs(cache, x0, ls_settings)
                solver_kwargs["fun"] = lambda x: scaling.residual(self.residual_function(x))
                if first_jac is not None:
                    structure = JacobianStructure()
                    unbounded = not (np.any(np.isfinite(cache.lower_bounds)) or
                                     np.any(np.isfinite(cache.upper_bounds)))
                    scaled_jacobian = NumericalJacobian(
                        self.residual_function, ls_settings.jacobian_method,
                        (cache.lower_bounds, cache.upper_bounds), structure=structure,
                        x0=x0, first=first_jac, scaling=scaling,
                    )

                    scipy_sparse = (unbounded and ls_settings.solver_method == "trf"
                                    and structure.groups and len(x0) >= 128
                                    and len(r0) == len(x0)
                                    and np.count_nonzero(first_jac) < 0.12 * first_jac.size)
                    if scipy_sparse:
                        original_jacobian = scaled_jacobian
                        def sparse_jacobian(x):
                            return sparse.csr_matrix(original_jacobian(x))
                        solver_kwargs["jac"] = sparse_jacobian
                    else:
                        solver_kwargs["jac"] = scaled_jacobian
                try:
                    sol = optimize.least_squares(**solver_kwargs)
                except Exception:
                    statistics.export(statistics_filename)
                    raise
                elapsed_time = time.perf_counter() - start_time
            if engine_sol is None:
                self._judged(cache, sol, scaling, x0, ls_settings, state_settings)
                if dropped is not None and not (sol.success and len(sol.scaled_fun)
                                                and np.max(np.abs(sol.scaled_fun)) <= ls_settings.rtol):
                    # Least squares found no answer either: the solve fails as Newton's did, naming the unknown.
                    sol, scaling = dropped
            sol.cost = 0.5 * float(np.dot(sol.fun, sol.fun))

            statistics.finalize(
                sol=sol,
                elapsed_time=elapsed_time,
                cache=cache,
                least_squares_settings=ls_settings,
                state_settings=state_settings,
                overconstrained=len(r0) > len(x0),
            )

            try:
                self._check_solution(sol, ls_settings, cache, statistics)
            except Exception:
                statistics.export(statistics_filename)
                raise

            # Apply the accepted vector and refresh derived outputs.
            on_code = compiled_rows.used and engine_sol is None
            compiled_rows.to_python()
            compiled_rows.touched()
            compiled_rows.finished(cache)
            cache.assign_iteration_values(sol.x)
            self.evaluator.run(
                max_passes=state_settings.max_passes,
                tolerance=state_settings.tolerance,
            )
            if on_code:
                # The solver that took over from Newton ended on compiled rows. Where the rows in
                # Python are other rows at that point, the compiled ones are not the model's:
                # the solve is taken again in Python, which evaluates this network from here on.
                rows = cache.collect_residuals()
                if not compiled_rows.same(sol.fun, rows, None, (sol.scaled_fun, scaling.residual(rows))):
                    compiled_rows.refused()
                    cache.restore_mutable_states(accepted_snapshot)
                    return self.run_once(
                        filename=filename, least_squares_settings=least_squares_settings,
                        state_settings=state_settings, statistics=statistics,
                        statistics_filename=statistics_filename, group_path=group_path,
                        metadata=metadata, keep_records=keep_records,
                    )
            records = (self.network._save_records(filename=filename, group_path=group_path, metadata=metadata)
                       if keep_records else [])

            if filename is not None and keep_records:
                write_tables(
                    HDF5Target(filename, f"{safe_group_name(self.network.name)}/{group_path}"),
                    {
                        "diagnostics": [
                            {
                                "solver_type": "steady_state",
                                "success": bool(getattr(sol, "success", False)),
                                "status": getattr(sol, "status", None),
                                "message": str(getattr(sol, "message", "")),
                                "function_evaluations": getattr(sol, "nfev", None),
                                "jacobian_evaluations": getattr(sol, "njev", None),
                                "cost": getattr(sol, "cost", None),
                                "optimality": getattr(sol, "optimality", None),
                                "max_abs_residual": float(np.max(np.abs(cache.collect_residuals()))) if len(cache.collect_residuals()) else 0.0,
                                "residual_count": len(cache.collect_residuals()),
                                "variable_count": len(sol.x),
                                "solve_time_s": elapsed_time,
                            }
                        ]
                    },
                )

            statistics.export(statistics_filename)

            diagnostics = SolveDiagnostics(
                sol=sol,
                x0=x0,
                settings=ls_settings,
                overconstrained=len(r0) > len(x0),
                elapsed_time=elapsed_time,
            )
            return records, diagnostics

        except Exception:
            cache.restore_mutable_states(accepted_snapshot)
            raise
        finally:
            resume(cache)

    def _engine_solve(self, cache, x0, r0, settings, state_settings):
        """Newton on the engine with colored Jacobians, polished to convergence; None hands over to SciPy.

        A failed solve is retraced at the points it reached and retried when the
        schedule missed a dependency; a converged point must pass ``verify_evaluation``.
        """
        from fullflow.Engine.newton import (
            ColoredJacobian, JacobianModel, NewtonFailure, newton_solve, polish,
        )
        from fullflow.Engine.runtime import (
            ScheduleChanged, evaluation_program, retrace, verify_evaluation,
        )
        from fullflow.Engine.structure import jacobian_structure

        lower = np.asarray(cache.lower_bounds, dtype=float)
        upper = np.asarray(cache.upper_bounds, dtype=float)
        fun = self.residual_function
        # The converged point is evaluated in Python, which leaves the network at it.
        in_python = getattr(getattr(fun, "__self__", None), "_residual_in_python", fun)
        compiled_rows = rows_for(self.network)
        calls = [0]
        builds = [0]
        last = [None, None]
        attempts = 3
        for attempt in range(attempts):
            points = []
            compiled_rows.to_python()
            compiled_rows.touched()

            def counted(x):
                calls[0] += 1
                if len(points) < 2:
                    points.append(np.array(x, dtype=float))
                else:
                    points[1] = np.array(x, dtype=float)
                return fun(x)

            try:
                cache.assign_iteration_values(x0)
                program = evaluation_program(cache, state_settings.max_passes, state_settings.tolerance)
                snapshot = cache.snapshot_mutable_states()
                try:
                    pattern = jacobian_structure(cache, program, len(r0))
                finally:
                    cache.restore_mutable_states(snapshot)
                colored = compiled_rows.colored_for(pattern, len(x0), len(r0))
                if colored is None:
                    colored = ColoredJacobian(pattern, len(x0), len(r0))
                    compiled_rows.colored = colored
                mask = np.ones(len(r0), dtype=bool)
                scales = []

                def model_getter(x, r, force):
                    matrix = colored.build(counted, x, r, lower, upper)
                    builds[0] += 1
                    model = JacobianModel.from_jacobian(matrix, x, mask, 0.0, None,
                                                        scales[0] if scales else None)
                    if not scales:
                        scales.append(model.row_scale)
                    # The last matrix, and where it was made: the answer is tested with it.
                    last[:] = [np.array(x, dtype=float), matrix]
                    return model, True

                start = counted(x0) if attempt else r0
                x, r, _, _ = newton_solve(
                    counted, x0, model_getter=model_getter, rtol=settings.rtol, lower=lower,
                    upper=upper, r_start=start, max_iterations=50, rebuild_cost=len(colored.colors),
                )
                x, r, _ = polish(counted, x, r, model_getter=model_getter, lower=lower, upper=upper)
                calls[0] += 1
                found = r
                there = None
                moved = compiled_rows.moved(x, lower, upper) if compiled_rows.used else None
                if moved is not None:
                    # How large the terms of the rows are, asked of Python a little way off. The
                    # time that takes is no part of what the solve took on compiled rows.
                    asked = time.perf_counter()
                    # The network is left as the solve left it: its States, and what its
                    # components keep in plain attributes from one evaluation to the next.
                    compiled_rows.to_python()
                    held = held_objects(cache, compiled_rows.compiled)
                    states, attributes = cache.snapshot_mutable_states(), captured(self.network, lookups=False)
                    try:
                        there = (fun(moved), in_python(moved))
                    except Exception:
                        there = None
                    finally:
                        compiled_rows.to_python()
                        cache.restore_mutable_states(states)
                        give_back(held)
                        put_back(attributes)
                        compiled_rows.touched()
                    if compiled_rows.began is not None:
                        compiled_rows.began += time.perf_counter() - asked
                r = in_python(x)
                if compiled_rows.used and not compiled_rows.same(found, r, there,
                                                                 (found / scales[0], r / scales[0])):
                    # The compiled rows are not the rows Python gives at the point they ended at:
                    # they are not the model's. The solve is taken again in Python, which
                    # evaluates this network from here on.
                    compiled_rows.refused()
                    continue
                if compiled_rows.proven():
                    cache._schedule_proven = True
                verify_evaluation(cache)
            except ScheduleChanged:
                continue
            except NewtonFailure:
                compiled_rows.to_python()
                compiled_rows.touched()
                if attempt + 1 < attempts and retrace(cache, points):
                    continue
                return None
            except (ValueError, FloatingPointError, OverflowError,
                    np.linalg.LinAlgError, SolverSetupError):
                return None
            break
        else:
            return None
        scaling = EquationScaling(mask, scales[0])
        sol = Solution(
            x=np.array(x, dtype=float), fun=scaling.residual(r), success=True, status=1,
            message="Newton converged.", nfev=calls[0] + 1, njev=builds[0],
            cost=0.5 * float(np.dot(r, r)), optimality=0.0,
            active_mask=np.zeros(len(x), dtype=int),
        )
        if last[0] is not None:
            # Made at the answer, or at the step before it, which Newton found close enough.
            sol.matrix_at, sol.matrix = last
        return sol, scaling

    def _judged(self, cache, sol, scaling, x0, settings, state_settings):
        """Give ``sol`` its raw rows, and accept it only where ``_held`` does."""
        sol.scaled_fun = np.asarray(sol.fun, dtype=float).copy()
        sol.fun = scaling.raw(sol.scaled_fun)
        scaled_max = float(np.max(np.abs(sol.scaled_fun))) if len(sol.scaled_fun) else 0.0
        if sol.success and scaled_max <= settings.rtol and 0 < len(sol.x) == len(sol.fun):
            self._held(cache, sol, scaling, x0, settings, state_settings)

    def _held(self, cache, sol, scaling, x0, settings, state_settings):
        """Accept ``sol`` only where one more Newton step would move each unknown by less than ``rtol`` of its size.

        Each equation is held in its own units this way: a row that is scaled by how
        strongly it answers to an unknown can look small while the unknowns are far
        from where it holds. The size is the unknown's value, but no less than ``_FLOOR`` of
        its guess, and the step is taken with a matrix of the answer: measured against a guess
        of 1000, or with a slope 70 times too steep, a point that is no root passed. Where the
        step is longer, Newton goes on, to rounding, and the solve fails only once a step brings
        it no closer. Where each step is shorter than the one before by a part, the steps ahead
        are added up. A root of zero slope at 0, as of a flow with no push, is only halved
        towards by each step: it ends below ``rtol`` of the floor. A row that holds to rounding
        already asks for no step. ``sol`` is changed in place; the network is left at ``sol.x``.
        """
        from fullflow.Engine.newton import _STEP, ColoredJacobian, JacobianModel
        from fullflow.Engine.runtime import evaluation_program
        from fullflow.Engine.structure import jacobian_structure

        lower = np.asarray(cache.lower_bounds, dtype=float)
        upper = np.asarray(cache.upper_bounds, dtype=float)
        fun = self.residual_function
        x, r = np.array(sol.x, dtype=float), np.asarray(sol.fun, dtype=float)
        mask = np.ones(len(r), dtype=bool)
        colored = None
        floor = _FLOOR * np.where(x0 != 0.0, np.abs(x0), 1.0)

        def sizes(x):
            """What each unknown's step is measured against: its value, or its guess where it is 0."""
            size = np.where(x != 0.0, np.abs(x), np.abs(x0))
            size[size == 0.0] = 1.0
            return size

        def matrix_at(x, r):
            nonlocal colored
            if colored is None:
                program = evaluation_program(cache, state_settings.max_passes, state_settings.tolerance)
                snapshot = cache.snapshot_mutable_states()
                try:
                    pattern = jacobian_structure(cache, program, len(r))
                finally:
                    cache.restore_mutable_states(snapshot)
                    # The rows are made again at ``x``, which the network holds from here on.
                    fun(x)
                colored = ColoredJacobian(pattern, len(x), len(r))
            # Differences of each unknown's own size: Newton's, of max(|x|, 1), are no
            # derivative of an unknown far below 1.
            return colored.build(fun, x, r, lower, upper, sizes=sizes(x))

        def step(matrix, x, r):
            """How far one more Newton step would move each unknown, for its size, and the step."""
            model = JacobianModel.from_jacobian(matrix, x, mask, 0.0, None)
            size = sizes(x)
            rounding = np.abs(r) <= _ROUNDING * model.row_scale
            if np.all(rounding):
                return 0.0, np.zeros(len(x))
            dx = model.step(np.where(rounding, 0.0, r) / model.row_scale)
            if not np.all(np.isfinite(dx)):
                return np.inf, dx
            # A step that a bound would cut short says nothing of how close the answer is.
            past = np.maximum(lower - (x + dx), 0.0) + np.maximum((x + dx) - upper, 0.0)
            if np.any(past > _ROUNDING * size):
                return np.inf, dx
            return float(np.max(np.abs(dx) / np.maximum(np.abs(x), floor))), dx

        # Newton's last matrix serves where it was made within a difference step of the answer, of
        # differences of each unknown's size; else one is made at the answer.
        matrix, at = getattr(sol, "matrix", None), getattr(sol, "matrix_at", None)
        evaluated = matrix is None or not (np.all(np.abs(at) >= 1.0) and
                                           np.all(np.abs(x - at) <= _STEP * np.abs(x)))
        try:
            far, dx = step(matrix_at(x, r) if evaluated else matrix, x, r)
        except Exception:   # noqa: BLE001 - where no step can be worked out, the answer is judged as before
            if evaluated:
                fun(x)
            return
        # A step comes closer also where it is shorter for the sizes of the answer: for its own,
        # a step that halves a value is always 0.5 of it. Where each step is ``theta`` of the one
        # before, the steps still ahead add up to 1 / (1 - theta) of the next.
        moved, reference, theta = False, np.maximum(np.abs(x), floor), 0.0
        try:
            for _ in range(_HELD_STEPS):
                # The rows as the solve scaled them must hold as well, as they did when this began.
                ahead = far / (1.0 - theta)
                held = ahead <= settings.rtol and np.max(np.abs(scaling.residual(r))) <= settings.rtol
                # Where Newton had to go on, it goes on to rounding, as the polish of the solve does,
                # but for a value below its floor: that is as good as 0 once it holds.
                rounded = np.all((np.abs(dx) <= _ROUNDING * np.abs(x)) | (np.abs(x) <= floor))
                if held and (not moved or rounded):
                    break
                trial = np.clip(x + dx, lower, upper)
                evaluated = True
                found = fun(trial)
                if found is None or not np.all(np.isfinite(found)):
                    break
                matrix = matrix_at(trial, found)
                closer, trial_dx = step(matrix, trial, found)
                before, after = np.max(np.abs(dx) / reference), np.max(np.abs(trial_dx) / reference)
                if not (closer < far or (np.isfinite(closer) and after < before)):
                    break
                theta = min(closer / far if closer < far else 1.0, after / before if after < before else 1.0)
                x, r, far, dx = trial, np.asarray(found, dtype=float), closer, trial_dx
                ahead = far / (1.0 - theta)
                moved = True
        except Exception:   # noqa: BLE001 - a point Newton cannot go on from is judged as it is
            pass
        if evaluated:
            fun(x)
        if not np.array_equal(x, sol.x):
            sol.x = x
            sol.fun = r
            sol.scaled_fun = scaling.residual(r)
        if ahead > settings.rtol or np.max(np.abs(scaling.residual(r))) > settings.rtol:
            labels = tuple(getattr(cache, "iteration_labels", ()))
            size = sizes(x)
            past = (np.maximum(lower - (x + dx), 0.0) + np.maximum((x + dx) - upper, 0.0)) > _ROUNDING * size
            worst = int(np.argmax(np.where(past, np.inf, np.abs(dx) / np.maximum(np.abs(x), floor)))) if len(dx) else 0
            states = tuple(getattr(cache, "iteration_variables", ()))
            if len(states) == len(labels) and worst < len(states):
                from fullflow.Solvers.check import _name

                # Named as the study of the equations that follows names it.
                name = _name(states[worst])
            else:
                name = labels[worst] if worst < len(labels) else f"unknown {worst}"
            if past[worst] if len(dx) else False:
                how = f"would take {name} past its bound"
            else:
                how = f"would still move {name} by {ahead:.3g} of its size"
            sol.success = False
            sol.message = sol.unheld = (f"the equations do not hold yet: one more Newton step {how}, "
                                        "and Newton came no closer")

    def _least_squares_kwargs(
        self,
        cache,
        x0: np.ndarray,
        settings: LeastSquaresSettings,
    ) -> dict[str, Any]:
        """Build SciPy keyword arguments from current States and settings."""
        kwargs: dict[str, Any] = {
            "fun": self.residual_function,
            "x0": x0,
            "method": settings.solver_method,
            "x_scale": "jac",
            "jac": settings.jacobian_method,
            "ftol": settings.ftol,
            "xtol": settings.xtol,
            "gtol": settings.gtol,
        }

        if settings.solver_method == "lm":
            if any(state.has_bounds for state in cache.iteration_variables):
                raise SolverSetupError("solver_method='lm' does not support bounded States.")
            return kwargs

        kwargs["bounds"] = optimize.Bounds(
            cache.lower_bounds,
            cache.upper_bounds,
            cache.keep_feasible,
        )
        return kwargs

    @staticmethod
    def _check_solution(
        sol: Any,
        settings: LeastSquaresSettings,
        cache,
        statistics: SolverStatistics,
    ) -> None:
        """Raise if SciPy failed or the final residual is too large."""
        final_residual = np.array(sol.fun, dtype=float)

        scaled_residual = getattr(sol, "scaled_fun", final_residual)
        scaled_max = float(np.max(np.abs(scaled_residual))) if len(scaled_residual) else 0.0
        if sol.success and scaled_max <= settings.rtol:
            return

        try:
            residual_labels = cache.collect_residual_labels()
        except Exception:
            residual_labels = []

        if len(residual_labels) < len(final_residual):
            residual_labels.extend(
                f"residual[{i}]"
                for i in range(len(residual_labels), len(final_residual))
            )

        from fullflow.Solvers.check import failure

        statistics.print_failure_report(residual=final_residual, residual_labels=residual_labels)
        held = getattr(sol, "unheld", None)
        heading = "Steady-state solve failed." if held is None else f"Steady-state solve failed: {held}."
        raise SolverConvergenceError(failure(
            cache, heading, point=zip(cache.iteration_variables, sol.x),
            residual=final_residual,
        ))
