"""User-facing steady-state solver API."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any

import numpy as np
from rich.console import Console

from .diagnostics import SteadyStatePrinter
from .evaluation import StateEvaluator
from .operations import NonlinearSolve, StaticDiagnostics, StaticEvaluation, SolveDiagnostics
from .runtime import RuntimeCache
from .settings import LeastSquaresSettings, StateEvaluationSettings
from fullflow.Solvers import clock as _clock
from fullflow.Engine import runtime
from fullflow.Solvers import said
from fullflow.Solvers.balance_filtering import normalize_ignore_balances
from fullflow.Solvers.results import SolutionRecords, steady_result
from fullflow.Solvers.stored import stored_values
from fullflow.Exports.HDF5 import run_group_path, write_minimal_solution
from .statistics import SolverStatistics, statistics_path
from fullflow.Exceptions import SensorDataStop, SolverSetupError
from fullflow.Engine.steady import rows_for

if TYPE_CHECKING:
    from fullflow.System import Network


# Nonlinear solver settings chosen by FullFlow for steady solves and time sweeps.
_SOLVER_SETTINGS = {
    "solver_method": "trf", "jacobian_method": "3-point", "ftol": 1e-8, "xtol": 1e-8, "gtol": 1e-8,
    "state_max_passes": 50, "state_tolerance": 1e-10, "max_step_retries": 8, "minimum_dt": None,
}


# How many caches in a row could not take over what the one before had found, after which
# the question is asked only at every so many-th cache.
_MISSES = 6
_NOW_AND_THEN = 16


class SteadyState:
    """Steady-state, static-evaluation, and quasi-steady solver front end."""

    def __init__(self, network: Network) -> None:
        self.network = network
        self.console = Console()
        self.statistics = SolverStatistics(console=self.console)
        self._runtime_cache: RuntimeCache | None = None
        self._ignore_balances = None
        self._linearization_source = None
        self._solution_records = SolutionRecords()
        self._linearization_tolerance = None
        self._active_state_settings = StateEvaluationSettings()

        # Retain the latest trial for failure diagnostics.
        self._last_debug_x: np.ndarray | None = None
        self._last_debug_residual: np.ndarray | None = None
        self._last_debug_error: Exception | None = None

        # Directional penalties let the solver reject invalid property states.
        self._last_valid_x: np.ndarray | None = None
        self._last_valid_residual: np.ndarray | None = None
        self._invalid_residual_directional_gain = 10.0

        # Operation helpers populate this success summary.
        self._last_success_kind: str | None = None
        self._last_static_elapsed_time: float | None = None
        self._last_solve_diagnostics: SolveDiagnostics | None = None

        self.evaluator = StateEvaluator(self._cache)
        self.printer = SteadyStatePrinter(network, self._cache, self.console)
        self.static_runner = StaticEvaluation(network, self._refresh_runtime_cache, self.evaluator)
        self.nonlinear_runner = NonlinearSolve(
            network,
            self._refresh_runtime_cache,
            self.evaluator,
            self._residual,
            self.static_runner,
        )

    def linearize(
        self, inputs=None, outputs=None, filename=None, *, times=None,
        verbose=False,
    ):
        """Linearize the most recent converged equilibrium."""
        from fullflow.Solvers.linearization.solver import linearize
        if times is None:
            return linearize(
                self, inputs=inputs, outputs=outputs, filename=filename,
                verbose=verbose,
            )

        from fullflow.Solvers.linearization.checkpoints import OperatingCheckpoint
        from fullflow.Solvers.linearization.results import save_linearizations
        from fullflow.Solvers.linearization.solver import LinearizationError

        requested = tuple(float(value) for value in times)
        if not requested or len(set(requested)) != len(requested):
            raise ValueError("times must contain distinct saved operating-point times.")

        current = OperatingCheckpoint(self.network, self._cache())
        source = self._linearization_source
        results = {}
        try:
            for time_value in requested:
                matches = [
                    saved for saved in self._solution_records.operating_points
                    if abs(saved - time_value) <= 1e-9 * max(1.0, abs(time_value))
                ]
                if len(matches) != 1:
                    raise ValueError(f"No unique accepted operating point at t={time_value:g}.")
                checkpoint, issue = self._solution_records.operating_points[matches[0]]
                if issue:
                    raise ValueError(f"Cannot linearize a switching event at t={time_value:g}: {issue}")
                checkpoint.restore()
                self._runtime_cache = None
                self._linearization_source = OperatingCheckpoint(self.network, self._cache())
                try:
                    results[time_value] = linearize(
                        self,
                        inputs=inputs,
                        outputs=outputs,
                        verbose=verbose,
                    )
                except LinearizationError as error:
                    kept = sorted(self._solution_records.operating_points)
                    if len(kept) < 2 or matches[0] != kept[0]:
                        raise
                    raise LinearizationError(
                        f"{error} At t={time_value:g} a sweep in time holds the values the network started "
                        f"from: it solves only the points after it, from t={kept[1]:g} to t={kept[-1]:g}. "
                        "Linearize at one of those, or call solve() of the SteadyState without dt and "
                        "t_final before the sweep, so that the sweep starts from a solved point.") from None
        finally:
            current.restore()
            self._runtime_cache = None
            self._linearization_source = source

        if filename is not None:
            save_linearizations(results, filename, self.network.name, "steady_state")
        return results

    def run(self, *args: Any, **kwargs: Any):
        raise AttributeError("SteadyState.run() is SteadyState.solve() now.")

    def __call__(self, *args: Any, **kwargs: Any):
        raise TypeError("SteadyState(network)() is SteadyState(network).solve() now.")

    def _refresh_runtime_cache(self) -> RuntimeCache:
        """A fresh runtime view of the current network.

        Where the network was solved before and nothing it reaches has been
        given another object since, the view takes over what the last one
        found by looking through the network; see ``RuntimeCache.again``.
        """
        from fullflow.Engine.steady import rows_for

        kept = rows_for(self.network)
        before = kept.cache
        cache = None
        fits = before is not None and before.network is self.network \
            and before.ignore_balances == self._ignore_balances
        # A network that holds other objects at every solve, as one whose components bind a
        # formula anew after each restore, is asked only now and then: asking costs a walk.
        kept.asked += 1
        ask = fits and (kept.missed < _MISSES or kept.asked % _NOW_AND_THEN == 0)
        evaluated = None
        if ask:
            before.__dict__.pop("evaluated", None)
            cache = before.again()
            kept.missed = 0 if cache is not None else kept.missed + 1
            # What the network held before ``again`` evaluated its components, where it did.
            evaluated = before.__dict__.pop("evaluated", None)
        if cache is None:
            cache = RuntimeCache(
                self.network,
                ignore_balances=self._ignore_balances,
                evaluated=evaluated,
            )
            if ask:
                cache.found_again(before)
        kept.cache = cache
        self._runtime_cache = cache
        return self._runtime_cache

    def _cache(self) -> RuntimeCache:
        """Return a current runtime cache, refreshing if the network changed."""
        if self._runtime_cache is None:
            return self._refresh_runtime_cache()
        return self._runtime_cache.ensure_current()

    def _residual(self, x: np.ndarray) -> np.ndarray:
        """Residual function passed to SciPy ``least_squares``."""
        cache = self._cache()
        settings = self._active_state_settings
        residual = rows_for(self.network).rows(cache, x, settings.max_passes, settings.tolerance)
        if residual is None:
            return self._residual_in_python(x)
        self._last_debug_x = np.array(x, dtype=float)
        self._last_debug_residual = residual
        self._last_debug_error = None
        self._last_valid_x = np.array(x, dtype=float)
        self._last_valid_residual = np.array(residual, dtype=float)
        if self.statistics.enabled:
            # What is recorded of the network is read from its States: they get this point's values.
            rows_for(self.network).to_python()
        self.statistics.record(x, residual, cache, phase="solver")
        return residual

    def _residual_in_python(self, x: np.ndarray) -> np.ndarray:
        """The residual with every component evaluated in Python, which leaves the network at ``x``."""
        cache = self._cache()
        rows = rows_for(self.network)
        rows.to_python()
        self._last_debug_x = np.array(x, dtype=float)
        self._last_debug_residual = None
        self._last_debug_error = None
        began = time.perf_counter()
        cache.assign_iteration_values(x)

        try:
            self._evaluate_network_states(
                max_passes=self._active_state_settings.max_passes,
                tolerance=self._active_state_settings.tolerance,
            )
            residual = cache.collect_residuals()
            rows.python(time.perf_counter() - began)
            self._last_debug_residual = residual
            self._last_valid_x = np.array(x, dtype=float)
            self._last_valid_residual = np.array(residual, dtype=float)
            self.statistics.record(x, residual, cache, phase="solver")
            return residual

        except Exception as error:
            rows.touched()
            if isinstance(error, SensorDataStop):
                raise

            self._last_debug_error = error
            penalty_residual = self._invalid_trial_residual(x, cache)

            if penalty_residual is not None:
                self._last_debug_residual = penalty_residual
                self.statistics.record(x, penalty_residual, cache, phase="solver")
                return penalty_residual

            try:
                self._last_debug_residual = cache.collect_residuals()
            except Exception:
                self._last_debug_residual = None

            raise SolverSetupError(
                "Solver encountered an error while evaluating the network "
                "inside _evaluate_network_states().\n\n"
                f"Original error:\n{type(error).__name__}: {error}"
            ) from error

    def _invalid_trial_residual(self, x: np.ndarray, cache: RuntimeCache) -> np.ndarray | None:
        """Return a directional residual for invalid nonlinear trial points."""
        if self._last_valid_residual is None:
            return None

        last_residual = np.array(self._last_valid_residual, dtype=float)
        count = len(last_residual)

        if count == 0:
            return np.array([], dtype=float)

        if self._last_valid_x is None or len(x) == 0:
            # Fall back to the last valid residual direction.
            direction = np.sign(last_residual)
            direction[direction == 0.0] = 1.0
            distance = 1.0
        else:
            dx = np.array(x, dtype=float) - self._last_valid_x
            scale = np.maximum(np.abs(self._last_valid_x), 1.0)
            normalized_dx = dx / scale
            distance = float(np.linalg.norm(normalized_dx))

            if distance == 0.0 or not np.isfinite(distance):
                direction = np.sign(last_residual)
                direction[direction == 0.0] = 1.0
                distance = 1.0
            else:
                # Resize the trial direction to residual space.
                direction = np.resize(normalized_dx / distance, count)

        last_norm = float(np.linalg.norm(last_residual))
        residual_rms = float(np.sqrt(np.mean(last_residual**2)))
        residual_scale = max(residual_rms, 1.0)
        target_norm = max(
            last_norm * (1.0 + self._invalid_residual_directional_gain * distance),
            residual_scale * np.sqrt(count),
        )

        residual = last_residual + (
            self._invalid_residual_directional_gain * residual_scale * distance * direction
        )

        # Keep invalid trials more expensive than the last valid point.
        residual_norm = float(np.linalg.norm(residual))
        if residual_norm == 0.0 or not np.isfinite(residual_norm):
            residual = residual_scale * direction
            residual_norm = float(np.linalg.norm(residual))

        if residual_norm < target_norm:
            residual *= target_norm / max(residual_norm, np.finfo(float).tiny)

        return residual

    def _evaluate_network_states(self, max_passes: int = 20, tolerance: float = 1e-10) -> None:
        """Settle component-derived states without changing iteration variables."""
        self.evaluator.run(max_passes=max_passes, tolerance=tolerance)

    def _static_evaluate_once(
        self,
        filename: str | None = None,
        state_settings: StateEvaluationSettings | None = None,
        group_path: str = "steady_state",
        metadata: dict[str, Any] | None = None,
        kept=None,
    ):
        """Run one static evaluation; ``kept`` is what a minimal history keeps of it."""
        from fullflow.Solvers import rates
        from fullflow.System.Components.Maps import follow_groups

        follow_groups(self.network)
        rates.steady(self.network)
        began = time.perf_counter()
        try:
            solution, diagnostics = self.static_runner.run_once(
                filename=filename if kept is None else None,
                state_settings=state_settings,
                group_path=group_path,
                metadata=metadata,
                keep_records=kept is None,
            )
        except Exception as error:
            self._keep_failed(kept, error, began, filename, group_path, metadata)
            raise
        finally:
            rates.finish(self.network)
        self._last_success_kind = "static"
        self._last_static_elapsed_time = diagnostics.elapsed_time
        self._last_solve_diagnostics = None
        result = steady_result(solution, network=self.network, diagnostics=diagnostics, metadata=metadata)
        said.at_end(self.network, stacklevel=5)
        return result if kept is None else self._minimal(kept, result, filename, group_path, metadata)

    def _minimal(self, kept, result, filename, group_path, metadata):
        """``result`` with only the values ``kept`` names, saved when a file is given."""
        for name in ("tracked", "components", "balances"):
            result.pop(name, None)
        kept.add(float(self.network.time.value))
        result.update(kept.result())
        result["history"] = "minimal"
        if filename is not None:
            write_minimal_solution(
                filename, network_name=self.network.name, entries=kept.entries(),
                solver=result["solver"], group_path=group_path, metadata=metadata,
            )
        return result

    def _keep_failed(self, kept, error, began, filename, group_path, metadata):
        """A minimal history keeps, and saves, the values the network holds after ``error``."""
        if kept is None:
            return
        try:
            result = {
                "time": float(self.network.time.value),
                "events": {"sensor": self.network._sensor_event_records(), "sequence": []},
                "solver": {
                    "success": False,
                    "final_time": float(self.network.time.value),
                    "elapsed_s": time.perf_counter() - began,
                    "message": f"{type(error).__name__}: {error}",
                },
            }
            self._minimal(kept, result, filename, group_path, metadata)
        except Exception:
            # The error of the solve is the one to raise.
            pass

    def _solve_once(
        self,
        filename: str | None = None,
        least_squares_settings: LeastSquaresSettings | None = None,
        state_settings: StateEvaluationSettings | None = None,
        statistics: bool = False,
        statistics_filename: str | None = None,
        group_path: str = "steady_state",
        metadata: dict[str, Any] | None = None,
        kept=None,
    ):
        """Run one nonlinear solve; ``kept`` is what a minimal history keeps of it."""
        from fullflow.Solvers import rates
        from fullflow.System.Components.Maps import follow_groups

        follow_groups(self.network)
        rates.steady(self.network)
        self._active_state_settings = state_settings or StateEvaluationSettings(max_passes=50)
        self.statistics.enabled = statistics
        began = time.perf_counter()
        try:
            solution, diagnostics = self.nonlinear_runner.run_once(
                filename=filename if kept is None else None,
                least_squares_settings=least_squares_settings,
                state_settings=self._active_state_settings,
                statistics=self.statistics,
                statistics_filename=statistics_filename,
                group_path=group_path,
                metadata=metadata,
                keep_records=kept is None,
            )
        except Exception as error:
            self._keep_failed(kept, error, began, filename, group_path, metadata)
            raise
        finally:
            rates.finish(self.network)

        if isinstance(diagnostics, StaticDiagnostics):
            self._last_success_kind = "static"
            self._last_static_elapsed_time = diagnostics.elapsed_time
            self._last_solve_diagnostics = None
        else:
            self._last_success_kind = "solve"
            self._last_static_elapsed_time = None
            self._last_solve_diagnostics = diagnostics

        self._solution_records = SolutionRecords(solution)
        self._linearization_source = self._solution_records.capture(self.network, self._cache())
        result = steady_result(solution, network=self.network, diagnostics=diagnostics, metadata=metadata)
        said.at_end(self.network, stacklevel=5)
        return result if kept is None else self._minimal(kept, result, filename, group_path, metadata)

    def _solve_forced_steady_time_sweep_once(
        self,
        *,
        dt: float,
        t_final: float,
        filename: str | None = None,
        history: str = "full",
        verbose: bool = False,
        statistics: bool = False,
        solver_method: str = "trf",
        jacobian_method: str = "3-point",
        ftol: float = 1e-8,
        xtol: float = 1e-8,
        gtol: float | None = None,
        rtol: float = 1e-8,
        state_max_passes: int = 50,
        state_tolerance: float = 1e-10,
        max_step_retries: int = 8,
        minimum_dt: float | None = None,
        ignore_balances=None,
        exceptions=None,
        group_path: str = "transient",
        metadata: dict[str, Any] | None = None,
        store: dict | None = None,
    ):
        """Run a quasi-steady time sweep using the transient runtime machinery."""
        from fullflow.Solvers.transient.solver import Transient

        metadata = {} if metadata is None else dict(metadata)
        metadata.setdefault("solve_type", "transient")
        metadata.setdefault("run_mode", "forced_steady_time_sweep")

        transient_solver = Transient(self.network)
        result = transient_solver._solve_once(
            dt=dt,
            t_final=t_final,
            filename=filename,
            history=history,
            verbose=verbose,
            statistics=statistics,
            solver_method=solver_method,
            jacobian_method=jacobian_method,
            ftol=ftol,
            xtol=xtol,
            gtol=gtol,
            rtol=rtol,
            state_max_passes=state_max_passes,
            state_tolerance=state_tolerance,
            max_step_retries=max_step_retries,
            minimum_dt=minimum_dt,
            ignore_balances=ignore_balances,
            force_steady="all",
            force_steady_exceptions=exceptions,
            group_path=group_path,
            metadata=metadata,
            store=store,
        )

        self._last_success_kind = "forced_steady_time_sweep"
        self._last_static_elapsed_time = None
        self._last_solve_diagnostics = None
        self._solution_records = transient_solver.history.records
        self._linearization_tolerance = rtol
        self._runtime_cache = None
        from fullflow.Solvers.linearization.checkpoints import OperatingCheckpoint
        self._linearization_source = OperatingCheckpoint(self.network, self._cache())
        return result

    def static_evaluate(
        self,
        filename: str | None = None,
        verbose: bool = False,
        statistics: bool = False,
        group: str | None = None,
        history: str = "full",
        store: dict | None = None,
    ):
        """Evaluate the network without nonlinear solving.

        With ``history="minimal"``, only the values named in ``store`` are kept,
        each in the group it is given there.
        """
        kept = stored_values(self.network, history, store, timed=False)
        if history == "tracked":
            raise ValueError('history="tracked" is only applicable to transient or time-sweep solves.')
        self._linearization_source = None
        self._ignore_balances = None
        self._runtime_cache = None
        state_settings = StateEvaluationSettings(max_passes=20, tolerance=1e-10)
        result = self._static_evaluate_once(
            filename=filename,
            group_path=run_group_path("steady_state", group=group),
            state_settings=state_settings,
            metadata={"solve_type": "steady_state"},
            kept=kept,
        )
        self._print_last_success(verbose)
        return result

    def solve(
        self,
        filename: str | None = None,
        history: str = "full",
        verbose: bool = False,
        statistics: bool = False,
        dt: float | None = None,
        t_final: float | None = None,
        exceptions=None,
        rtol: float | None = None,
        ignore_balances=None,
        group: str | None = None,
        store: dict | None = None,
        compile: bool = True,
    ):
        """Solve the network steady state.

        With ``history="minimal"``, only the values named in ``store`` are kept,
        each in the group it is given there.

        ``rtol`` is the largest scaled residual of an answer: 1e-2 unless it is given, and 1e-8 for
        a solve with ``dt`` and ``t_final``.

        With ``compile=False``, every evaluation runs in Python, so that a
        breakpoint or a ``print`` in a component is reached each time. The
        default leaves it to FullFlow to decide when compiled code pays.
        """
        # Where the time goes, measured only where it is asked for.
        clock = _clock.start() if statistics else None
        try:
            with runtime.in_python(not compile):
                return self._solve(filename, history, verbose, statistics, dt, t_final, exceptions, rtol,
                                   ignore_balances, group, store)
        except Exception:
            _clock.failed(clock, self.printer)
            raise
        finally:
            if clock is not None:
                clock.stop()

    def _solve(self, filename, history, verbose, statistics, dt, t_final, exceptions, rtol,
               ignore_balances, group, store):
        solver = _SOLVER_SETTINGS
        self._linearization_source = None
        self._solution_records = SolutionRecords()
        self._linearization_tolerance = None
        # Read once: names given by something that can be gone through only once are asked for
        # at every look through the network.
        ignore_balances = normalize_ignore_balances(ignore_balances)
        self._ignore_balances = ignore_balances
        self._runtime_cache = None

        if dt is not None or t_final is not None:
            if dt is None or t_final is None:
                raise ValueError("dt and t_final must be provided together for a SteadyState time sweep.")
            # Its points are held by their scaled residuals alone, without the second test of one
            # steady solve, and those can be small far from the answer.
            result = self._solve_forced_steady_time_sweep_once(
                dt=float(dt),
                t_final=float(t_final),
                filename=filename,
                group_path=run_group_path("transient", group=group),
                history=history,
                verbose=verbose,
                statistics=statistics,
                rtol=1e-8 if rtol is None else rtol,
                **solver,
                ignore_balances=ignore_balances,
                exceptions=exceptions,
                metadata={"solve_type": "transient", "run_mode": "forced_steady_time_sweep"},
                store=store,
            )
            self._print_last_success(verbose)
            return result

        # One solve has one value for each name: a minimal history keeps the named ones.
        kept = stored_values(self.network, history, store, timed=False)
        if history == "tracked":
            raise ValueError('history="tracked" is only applicable to transient or time-sweep solves.')
        if exceptions is not None:
            raise ValueError("exceptions can only be used when dt and t_final are provided.")
        least_squares_settings = LeastSquaresSettings(
            solver_method=solver["solver_method"],
            jacobian_method=solver["jacobian_method"],
            ftol=solver["ftol"],
            xtol=solver["xtol"],
            gtol=solver["gtol"],
            rtol=1e-2 if rtol is None else rtol,
        )
        state_settings = StateEvaluationSettings(
            max_passes=solver["state_max_passes"],
            tolerance=solver["state_tolerance"],
        )
        result = self._solve_once(
            filename=filename,
            group_path=run_group_path("steady_state", group=group),
            least_squares_settings=least_squares_settings,
            state_settings=state_settings,
            statistics=statistics,
            statistics_filename=(
                statistics_path(filename, self.network.name, group=group)
                if statistics and filename is not None else None
            ),
            metadata={"solve_type": "steady_state"},
            kept=kept,
        )
        self._print_last_success(verbose)
        return result

    def _print_last_success(self, verbose: bool) -> None:
        """Print final summaries requested by the caller after a success."""
        clock = _clock.ACTIVE if self.statistics.enabled else None
        if clock is not None:
            # Printing is not part of the solve.
            clock.stop()
            self.printer.times = clock
            if not verbose or self._last_success_kind != "solve":
                self.printer.print_python_notes()
        if not verbose:
            return

        if self._last_success_kind == "static":
            self.printer.print_static(self._last_static_elapsed_time or 0.0)
        elif self._last_success_kind == "solve":
            diagnostics = self._last_solve_diagnostics
            if diagnostics is None:
                return
            settings = diagnostics.settings
            self.printer.print_solve(
                diagnostics.sol,
                diagnostics.x0,
                settings.solver_method,
                settings.jacobian_method,
                settings.ftol,
                settings.xtol,
                settings.gtol,
                settings.rtol,
                overconstrained=diagnostics.overconstrained,
                elapsed_time=diagnostics.elapsed_time,
            )

        self.printer.print_network_solution()
