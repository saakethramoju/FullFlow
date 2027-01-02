"""Transient timestep evaluation and nonlinear solution."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any
import contextlib
import sys
import time
import warnings

import numpy as np

from fullflow.Solvers.steady_state.settings import LeastSquaresSettings, StateEvaluationSettings
from fullflow.Solvers.linearization.checkpoints import captured, give_back, held_objects, put_back
from fullflow.Exceptions import SensorDataStop, SolverSetupError, TransientStepError
from .newton import JacobianStructure, ModifiedNewtonFailure, solve_modified_newton
from fullflow.Solvers.equation_scaling import EquationScaling
from fullflow.Solvers import rates as rate_module
from fullflow.Engine.scipy_parts import Solution, is_sparse, optimize, sparse
from fullflow.Engine.runtime import (
    ScheduleChanged, _read_all_states, engine_enabled, restore_states, resume, retrace, suspend,
    verify_evaluation,
)
from fullflow.Solvers.jacobian import SAVING, probe_count, rounding, structure_holds
from fullflow.Solvers.nonlinear import NumericalJacobian, Remembered, least_squares_has_callback, residual_converged


_ENABLE_MODIFIED_NEWTON_BROYDEN = True
# The seconds that a solve may take in Python before it is said that the whole model runs there.
_SLOW_AFTER = 1.0
# The entries of a matrix above which it is not looked at for unknowns that share no row.
_SEEN_LIMIT = 1 << 24


@dataclass(slots=True)
class StepDiagnostics:
    """Diagnostics for one accepted implicit timestep."""

    time: float
    dt: float
    x0: np.ndarray
    sol: Any | None
    residual: np.ndarray
    elapsed_time: float
    retries: int = 0
    scaled_residual: np.ndarray | None = None
    work: dict[str, int | float] | None = None

    @property
    def max_scaled_residual(self) -> float:
        """Maximum residual used for the solver's scaled convergence test."""
        values = self.scaled_residual if self.scaled_residual is not None else self.residual
        return float(np.max(np.abs(values))) if len(values) else 0.0

    @property
    def max_residual(self) -> float:
        """Return the maximum absolute step residual."""
        return float(np.max(np.abs(self.residual))) if len(self.residual) else 0.0

    @property
    def rms_residual(self) -> float:
        """Return the root-mean-square step residual."""
        return float(np.sqrt(np.mean(self.residual**2))) if len(self.residual) else 0.0


# A step at least this part of the run's step size is one of ordinary length.
ORDINARY = 0.7
# Whether a step shorter than that is also held to how far its unknowns still move, and has
# the difference step of its matrix shortened; see ``TransientStepSolve.fine`` and ``shorter``.
FINE = True
# How close to rounding an unknown is solved where that decides a switch; see ``TransientStepSolve.fine``.
_ROUNDING = 4.0 * float(np.finfo(float).eps)


def _sweep_with_switches(cache):
    """Whether ``cache`` is a quasi-steady sweep with a Sequence that switches by itself."""
    found = cache.__dict__.get("_sweep_switches")
    if found is None or found[0] != cache.version:
        sweep = cache.force_steady is not None and any(
            getattr(component, "_event_enabled", False) for component in cache.component_list)
        found = cache.__dict__["_sweep_switches"] = (cache.version, sweep)
    return found[1]


# The least a difference step is shortened to: a millionth, the shortest step of a run in ``dt``.
SHORTEST_DIFFERENCE = 1.0e-6
# A model can stay for many steps at a point its code leaves to Python, and every try costs
# the work of handing the point over. After this many tries in a row that ended so, Python
# takes the next step untried, then two, then four, up to the most.
TRIES = 3
# Least squares that did not halve what is left in this many steps of its own has come to rest.
STALLED = 15
REST = 64


# The rows of compiled code and of Python for one step may differ by this much of the size of
# the terms a row is made of. Rounding is many times less, also where numbers are kept as
# 32-bit floats; the rows of another model are more.
AGREE = 1.0e-6
# The size of the terms is asked of Python: by how far its rows change when every unknown is
# moved by about this part of its own size.
MOVED = 1.0e-3
# Where nothing could be told, as at a point Python cannot evaluate, it is asked this often at most.
ASKED = 2


def _commands_back(snapshot) -> None:
    """Give the States their numbers of ``snapshot`` back, as after commands were taken for a step that is not solved.

    Commands are numbers. What else a State holds was not changed, and is not replaced by a copy.
    """
    for entry in snapshot:
        if entry[0] != "state" or type(entry[2]) not in (float, int, bool):
            continue
        state = entry[1]
        if state._value is not entry[2]:
            state._value = entry[2]


def compared(compiled) -> bool:
    """Whether ``compiled`` was compared with Python already, or asked as often as it is."""
    return compiled.__dict__.get("agrees") is not None or compiled.__dict__.get("asked", 0) >= ASKED


def rest_after(tries):
    """The steps Python takes untried after ``tries`` in a row that the code handed back."""
    return min(2 ** (tries - TRIES), REST) if tries >= TRIES else 0

_READS_DT = {}


def _names(code):
    """The names a code object uses, with those of the functions written inside it."""
    names = set(code.co_names)
    for constant in code.co_consts:
        if hasattr(constant, "co_names"):
            names |= _names(constant)
    return names


_STEP_SIZE = frozenset({"dt", "_transient_dt"})
_PREVIOUS = frozenset({"previous", "second_previous", "_previous", "_second_previous"})


def _reads_dt(kind):
    """Whether the code of a component class, below ``Component``, names the step size."""
    return _reads_names(kind, _STEP_SIZE)


def _reads_names(kind, names):
    """Whether the code of a component class, below ``Component``, uses one of ``names``."""
    from fullflow.System.Component import Component

    found = _READS_DT.get((kind, names))
    if found is None:
        found = False
        for base in kind.__mro__:
            if base is Component or base is object:
                break
            for value in vars(base).values():
                value = getattr(value, "fget", value)
                code = getattr(getattr(value, "__func__", value), "__code__", None)
                if code is not None and _names(code) & names:
                    found = True
        _READS_DT[(kind, names)] = found
    return found


def invalid_trial_residual(x, last_valid_x, last_valid_residual, gain=10.0):
    """Rows for a trial point the network cannot be evaluated at, or None with no valid point yet.

    They grow with the distance from the last valid point, so a solver that
    stepped too far comes back instead of stopping on the component's error.
    """
    if last_valid_residual is None:
        return None

    last_residual = np.array(last_valid_residual, dtype=float)
    count = len(last_residual)
    if count == 0:
        return np.array([], dtype=float)

    if last_valid_x is None or len(x) == 0:
        direction = np.sign(last_residual)
        direction[direction == 0.0] = 1.0
        distance = 1.0
    else:
        dx = np.array(x, dtype=float) - last_valid_x
        scale = np.maximum(np.abs(last_valid_x), 1.0)
        normalized_dx = dx / scale
        distance = float(np.linalg.norm(normalized_dx))
        if distance == 0.0 or not np.isfinite(distance):
            direction = np.sign(last_residual)
            direction[direction == 0.0] = 1.0
            distance = 1.0
        else:
            direction = np.resize(normalized_dx / distance, count)

    last_norm = float(np.linalg.norm(last_residual))
    residual_rms = float(np.sqrt(np.mean(last_residual**2)))
    residual_scale = max(residual_rms, 1.0)
    target_norm = max(
        last_norm * (1.0 + gain * distance),
        residual_scale * np.sqrt(count),
    )
    residual = last_residual + gain * residual_scale * distance * direction
    residual_norm = float(np.linalg.norm(residual))
    if residual_norm == 0.0 or not np.isfinite(residual_norm):
        residual = residual_scale * direction
        residual_norm = float(np.linalg.norm(residual))
    if residual_norm < target_norm:
        residual *= target_norm / max(residual_norm, np.finfo(float).tiny)
    return residual


class _Reached(Exception):
    """Carries the unknowns a step was solved to out of the solve, which is undone as a failed one is.

    True in their place where it was only asked whether the step starts far from what was stored.
    """

    def __init__(self, unknowns):
        super().__init__("solved")
        self.unknowns = unknowns


def sets_the_size(new, stored, flux):
    """Whether the new value of an integrated State is what the error of its equation is measured against.

    That error is ``new - stored - flux`` over the largest of the new value, the stored
    one, the change ``flux`` and 1. Where the largest is the new value itself, the error
    is ``1 - (stored + flux) / new``: about the same for every guess that leaves the new
    value far off, and falling as the guess gets worse where ``stored + flux`` is on the
    other side of zero. Newton has little or nothing to go by there.
    """
    return abs(new) > max(abs(stored), abs(flux), 1.0)


@contextlib.contextmanager
def _quiet():
    """SciPy's least squares without its warnings of a division by a gradient of zero.

    They say that a solve is about to fail, which the solver finds out by itself. Warnings
    from the model's own code, which runs inside the solve, are not held back.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning, module=r"scipy\.optimize\._lsq")
        yield


class TransientStepSolve:
    """Solve one implicit timestep with safeguarded Newton and SciPy fallback."""

    def __init__(self, network, cache_getter: Callable[[], Any], evaluator) -> None:
        self.network = network
        self._cache_getter = cache_getter
        self.evaluator = evaluator
        self._active_time: float = 0.0
        self._active_dt: float = 0.0
        self._active_state_settings = StateEvaluationSettings(max_passes=50)
        self._active_cache: Any | None = None
        self._last_debug_x: np.ndarray | None = None
        self._last_debug_residual: np.ndarray | None = None
        self._last_debug_error: Exception | None = None
        self._last_valid_x: np.ndarray | None = None
        self._last_valid_residual: np.ndarray | None = None
        self._invalid_residual_directional_gain = 10.0
        self._active_equation_scaling: EquationScaling | None = None
        self._reset_prediction_history()
        self._pending_trial = None
        self.last_newton_failure = None
        self.work_statistics = {}
        self._reset_work_statistics()

    def _reset_work_statistics(self):
        # Evaluations of the model in Python, by why they were not of compiled code; see ``_in_python``.
        self.python_reasons = {}
        self._solving_since = time.perf_counter()
        self.work_statistics = dict.fromkeys((
            "implicit_step_calls", "residual_calls", "newton_attempts",
            "newton_jacobian_builds", "newton_rejections", "scipy_solves", "scipy_refinement_solves",
            "scipy_reported_jacobian_builds", "scale_jacobian_builds",
            "one_sided_jacobian_steps", "event_jacobian_seed_uses",
            "event_jacobian_seed_rejections", "dense_jacobian_builds",
            "colored_jacobian_builds", "colored_jacobian_rejections",
            "fast_path_jacobian_retentions",
        ), 0)
        # The step size of the run at hand, which single steps can be shorter than.
        self.nominal_dt = None
        # Measures the feedback of the rates at the point the network holds; set by the run.
        self.measure_feedback = None
        self.engine_statistics = {"fallbacks": 0, "rescales": 0, "compiled_jacobians": 0,
                                  "python_points": 0, "long_rates": 0}
        self._active_compiled = None
        # Compiled code for the rows of a step by stages; see ``stage_code``.
        self._stage_code = None
        self._compiled_stale = False
        self._compiled_last = False
        # Steps in a row whose compiled rows handed a point to Python, and the steps Python
        # then takes without them; see ``TRIES``.
        self._handed, self._rest = 0, 0
        # True while a step is solved in the compiled buffers alone; see ``Lane._newton``.
        self._on_buffers = False
        # True while a step measures each integrated equation against the size it had at the
        # step's start; see ``_reach``.
        self.held_sizes = False
        # How far the general solver left the last step it could not solve, scaled; and whether
        # the retries of a step are left to Newton, where shorter steps did not help it.
        self.general_left = None
        self.newton_only = False
        # For the retries of one step of a large model, which all start from one point; see
        # ``Transient._advance``. (t_new, dt, stalled) of the step that Newton could not solve
        # when it was last asked, and the same of the one it is not asked for again; and
        # (t_new, dt) of the steps that the general solver could not solve as they are, or
        # None where nothing is kept from one try to the next.
        self.newton_refused = None
        self.newton_known = None
        self.general_refused = None
        # While the retries of a step try shorter ones before least squares goes on: with "first",
        # a step that Newton could not solve is left where the first solve of least squares is
        # still on its way when its evaluations are used up, and with "shorter" it is given to
        # nothing else, as ``newton_only`` does. ``held_back`` is (t_new, dt) of the step that
        # was left unsolved so.
        self.shorter_first = False
        self.held_back = None
        # Whether a shorter step is tried where this one is not solved: least squares then stops
        # where it no longer gets closer, as at a value that jumps, which only a shorter step passes.
        self.can_shorten = False
        # What the difference step of a matrix is shortened by; see ``newton.CLOSER``.
        self.closer = 1.0
        self._unfinished = False
        # How Newton ended on the step under way where it could not solve it: whether it went
        # as far as it could (``NewtonStalled``). None where Newton is not what failed, as
        # where the order of the components changed under it.
        self.stalled = None
        # True while such a step is taken only where it starts far from what was stored; see ``far``.
        self._only_far = False
        # True while it is only asked whether a step starts so.
        self._asked = False
        # Whether the last step by itself was taken as one that starts so; the caller sets it back.
        self.started_far = False
        # The sizes of the step under way, and whether every step is first solved with such sizes.
        self._sizes = None
        self._help = False

    # What the general solver keeps of the equations from step to step, with the size they had.
    _SIZED = ("_newton_jacobian", "_newton_jacobian_scale", "_newton_jacobian_method", "_newton_cache_id",
              "_newton_control_values", "_accepted_equation_scales")

    @contextlib.contextmanager
    def held(self):
        """Steps taken inside are first solved with sizes that the guess does not move; see ``_reach``.

        For a step that cannot be solved otherwise, at any size: the last try of the run.
        """
        self._help = True
        try:
            yield
        finally:
            self._help = False

    def _reach(self, only_far, options, ask=False):
        """Where a step ends when the size of each integrated equation is kept as it is at the step's start.

        The unknowns there, or None when the step cannot be solved so. Python takes it,
        with the general solver. The network and what the solver keeps are left as they
        were: the step is then taken the usual way from the point that was found, where no
        integrated value is far from where its equation wants it any more. With
        ``only_far`` the step is looked at only where it starts with a new value that sets
        the size (``far``), and with ``ask`` it is not solved: True says that it starts so.
        """
        if self.general_refused is not None and all(
                item.force_steady for item in self._cache_getter().transient_items):
            # Nothing is integrated: there is no size to keep, and the step is the one that
            # the general solver is given next.
            return None
        kept = {name: getattr(self, name) for name in self._SIZED}
        self.held_sizes, self._only_far, self._asked = True, only_far, ask
        self._clear_newton_jacobian()
        self._accepted_equation_scales = None
        try:
            self.run_once(**options)
        except _Reached as found:
            return found.unknowns
        except SensorDataStop:
            raise
        except Exception:
            return None
        finally:
            self.held_sizes = self._only_far = self._asked = False
            self._sizes = None
            for name, value in kept.items():
                setattr(self, name, value)
        return None

    def far(self, cache, dt):
        """Whether the new value of an integrated State sets the size of its equation, at what the network holds.

        See ``sets_the_size``. That is so at the start of a step in which something else
        puts the value elsewhere at once: a command, or a rate that is part of it.
        """
        owner = None
        derivatives = None
        for item in cache.transient_items:
            if item.owner is not owner:
                owner = item.owner
                derivatives = cache._component_transient_derivatives(owner)
            if item.force_steady:
                continue
            flux = dt * cache._derivative_value(item, derivatives)
            if item.size is not None:
                new, stored = np.abs(item.state.value), np.abs(item.state.previous)
                if np.any(new > np.maximum(np.maximum(stored, np.abs(flux)), 1.0)):
                    return True
                continue
            if sets_the_size(float(item.state.value), float(item.state.previous), flux):
                return True
        return False

    def _rows(self, cache, dt):
        """The rows of a step at what the network holds."""
        if not self.held_sizes:
            return cache.collect_residuals(dt)
        rows, self._sizes = cache.collect_held_residuals(dt, self._sizes)
        return rows

    def _count_newton_jacobian(self):
        self.work_statistics["newton_jacobian_builds"] += 1

    def _count_jacobian_work(self, structure, before):
        for key, previous, current in zip(
            ("dense_jacobian_builds", "colored_jacobian_builds", "colored_jacobian_rejections"),
            before, (structure.dense_builds, structure.colored_builds, structure.rejections),
        ):
            self.work_statistics[key] += current - previous

    def _clear_newton_jacobian(self) -> None:
        """Discard any cached modified-Newton Jacobian."""
        self._newton_jacobian: np.ndarray | None = None
        self._newton_jacobian_scale: np.ndarray | None = None
        self._newton_jacobian_method: str | None = None
        self._newton_cache_id: int | None = None
        self._newton_control_values = ()

    def _reset_prediction_history(self) -> None:
        """Forget prior accepted steps at the beginning of a new solve."""
        # What the last solve learned about the Jacobian goes too, so that a repeated solve
        # takes the steps of the first one, evaluation for evaluation.
        self._jacobian_structure = JacobianStructure()
        self._jacobian_structure_version = None
        self._dense_structure = JacobianStructure(exact=True)
        self._engine_colored = None
        self._engine_seen = None
        self._engine_jacobian = None
        self._older_step = None
        self._clear_newton_jacobian()
        self._scipy_refinement = None
        self._one_sided_recovery_steps = 0
        self._accepted_equation_scales: np.ndarray | None = None
        self._previous_step_x: np.ndarray | None = None
        self._accepted_step_x: np.ndarray | None = None
        self._accepted_step_time: float | None = None
        self._accepted_step_dt: float | None = None
        self._accepted_step_ids: tuple[int, ...] | None = None
        self._accepted_step_version: int | None = None
        self._accepted_residual_count: int | None = None
        self._accepted_control_values: tuple | None = None
        self._control_source_key = None
        self._control_sources = ()

    def _make_diagnostics(self, **kwargs) -> StepDiagnostics:
        result = StepDiagnostics(**kwargs)
        scaling = self._active_equation_scaling
        if scaling is not None:
            result.scaled_residual = scaling.residual(result.residual).copy()
        return result

    def invalidate_equation_scales(self) -> None:
        """Invalidate linearization and equation scales after an operating-mode event."""
        self._clear_newton_jacobian()
        self._accepted_equation_scales = None
        self._previous_step_x = None
        self._older_step = None

    def _residual_norm(self, residual: np.ndarray) -> float:
        scaling = self._active_equation_scaling
        values = scaling.residual(residual) if scaling is not None else residual
        return float(np.max(np.abs(values))) if len(values) else 0.0

    def _scaling_for_step(self, cache, x0, accepted_time, dt, residual_count):
        scales = self._accepted_equation_scales
        if not (
            scales is not None
            and self._accepted_step_time is not None
            and abs(self._accepted_step_time - accepted_time) <= 1e-12 * max(1.0, abs(accepted_time))
            and self._accepted_step_dt is not None
            and abs(self._accepted_step_dt - dt) <= 1e-12 * max(1.0, abs(dt))
            and self._accepted_step_version == getattr(cache, "version", None)
            and self._accepted_step_ids == tuple(id(state) for state in cache.iteration_variables)
            and self._accepted_residual_count == residual_count
            and self._accepted_step_x is not None
            and np.array_equal(self._accepted_step_x, x0)
            and not self._controls_changed(self._accepted_control_values or (), self._control_values(cache))
        ):
            scales = None
            self._clear_newton_jacobian()
        return EquationScaling.transient(cache, residual_count, scales)

    def _finish_trial(self, cache, previous_x, t_new, dt, residual_count, *, commit=True, **jacobian_options):
        """Stage a solved candidate; only accepted trials advance State history."""
        if self.held_sizes:
            raise _Reached(cache.iteration_value_array().copy())
        verify_evaluation(cache, read=commit)
        if commit:
            cache.store_previous_values()
            cache.commit_sequence_commands()
            self._record_accepted_step(cache, previous_x, t_new, dt, residual_count, **jacobian_options)
        else:
            self._pending_trial = (
                cache, previous_x, t_new, dt, residual_count, jacobian_options,
                self._active_equation_scaling,
            )

    def accept_trial(self, commands=True, histories=True):
        """Commit a previously solved candidate without another nonlinear solve.

        A step of a chosen accuracy accepts its substeps without ``commands``:
        the Sequences do not take them as accepted points. It accepts the step
        itself without ``histories``, which its substeps have moved on already.
        """
        if self._pending_trial is None:
            raise RuntimeError("No successfully solved transient trial is pending.")
        cache, previous_x, t_new, dt, residual_count, options, scaling = self._pending_trial
        self._pending_trial = None
        if engine_enabled():
            _read_all_states(cache)
        if histories:
            cache.store_previous_values()
        if commands:
            cache.commit_sequence_commands()
        self._active_equation_scaling = scaling
        try:
            self._record_accepted_step(cache, previous_x, t_new, dt, residual_count, **options)
        finally:
            self._active_equation_scaling = None

    def event_jacobian_seed(self):
        """Return the verified finite-difference model for a pending event trial."""
        pending = self._pending_trial
        if pending is None:
            return None
        cache, _, _, dt, residual_count, options, scaling = pending
        jac = options.get("jacobian")
        scale = options.get("jacobian_scale")
        if (jac is None or scale is None or scaling is None
                or scaling.scales is None):
            return None
        return (
            np.array(jac, copy=True), np.array(scale, copy=True),
            np.array(scaling.scales, copy=True), dt,
            getattr(cache, "version", None),
            tuple(id(state) for state in cache.iteration_variables),
            residual_count, options.get("jacobian_method"),
            cache.iteration_labels,
            frozenset(getattr(cache, "_active_sensor_balance_owner_ids", ())),
            frozenset(getattr(cache, "_direct_sensor_balance_owner_ids", ())),
        )

    def discard_trial(self):
        """Invalidate trial and predictor history after restoring the accepted point.

        The engine iteration matrix is kept: it only drives modified Newton,
        whose accepted points are verified by the residual.
        """
        self._pending_trial = None
        model = self._engine_jacobian
        self._reset_prediction_history()
        self._engine_jacobian = model
        rates = self.network.__dict__.get("_rate_context")
        if rates is not None:
            # The trial's rates went with it.
            rates.over = None

    def _record_accepted_step(
        self, cache, previous_x: np.ndarray, t_new: float, dt: float, residual_count: int,
        *, jacobian=None, jacobian_scale=None, jacobian_method=None,
        retain_jacobian=False,
    ) -> None:
        """Store history after an accepted step."""
        scaling = self._active_equation_scaling
        current_controls = self._control_values(cache)
        retain = (
            retain_jacobian and self._newton_jacobian is not None
            and scaling is not None and scaling.reused
            and self._newton_cache_id == id(cache)
            and self._accepted_step_version == getattr(cache, "version", None)
            and self._accepted_step_ids == tuple(id(state) for state in cache.iteration_variables)
            and self._accepted_residual_count == residual_count
            and not self._controls_changed(self._newton_control_values, current_controls)
        )
        if retain:
            self.work_statistics["fast_path_jacobian_retentions"] += 1
        else:
            self._clear_newton_jacobian()
        consistent = (
            self._previous_step_x is not None and self._accepted_step_x is not None
            and self._accepted_step_dt is not None
            and self._accepted_step_x.shape == np.shape(previous_x)
            and np.array_equal(self._accepted_step_x, previous_x)
        )
        self._older_step = (
            (self._previous_step_x, self._accepted_step_dt) if consistent else None
        )
        self._previous_step_x = np.array(previous_x, dtype=float, copy=True)
        self._accepted_step_x = cache.iteration_value_array().copy()
        self._accepted_step_time = float(t_new)
        self._accepted_step_dt = float(dt)
        self._accepted_step_ids = tuple(id(state) for state in cache.iteration_variables)
        self._accepted_step_version = getattr(cache, "version", None)
        self._accepted_residual_count = residual_count
        if (self._accepted_control_values is not None and
                self._controls_changed(self._accepted_control_values, current_controls)):
            self._one_sided_recovery_steps = 16
        elif self._one_sided_recovery_steps:
            self._one_sided_recovery_steps -= 1
        self._accepted_control_values = current_controls
        self._accepted_equation_scales = (
            scaling.scales.copy() if scaling is not None and scaling.scales is not None
            else None
        )
        if jacobian is not None and jacobian_scale is not None:
            matrix = np.asarray(jacobian, dtype=float)
            scale = np.asarray(jacobian_scale, dtype=float)
            if (matrix.shape == (residual_count, len(self._accepted_step_x))
                    and scale.shape == self._accepted_step_x.shape
                    and np.all(np.isfinite(matrix))
                    and np.all(np.isfinite(scale)) and np.all(scale > 0.0)):
                self._newton_jacobian = matrix.copy()
                self._newton_jacobian_scale = scale.copy()
                self._newton_jacobian_method = jacobian_method
                self._newton_cache_id = id(cache)
                self._newton_control_values = self._accepted_control_values

    def _control_values(self, cache) -> tuple:
        """Return the current transient control values."""
        components = tuple(getattr(cache, "component_list", ()))
        component_ids = tuple(id(component) for component in components)
        cache_key = (id(cache), component_ids)
        if self._control_source_key != cache_key:
            sources = []
            for component in components:
                if "_has_primary_sequence" in getattr(component, "__dict__", ()) or getattr(component, "_has_primary_sequence", False):
                    sources.append((component, True))
                if getattr(type(component), "_command_list", None) is not None:
                    sources.append((component, False))
            self._control_sources = tuple(sources)
            self._control_source_key = cache_key

        values = []
        for component, primary in self._control_sources:
            if primary:
                if not getattr(component, "_has_primary_sequence", False):
                    continue
                target = getattr(component, "target", None)
                # A StateArray that is set whole is a control for each of its numbers.
                for state in getattr(target, "_flat_members", (target,) if target is not None else ()):
                    try:
                        values.append((
                            id(state),
                            'sampled' if getattr(component, '_sample_enabled', False) else True,
                            float(state.value),
                        ))
                    except (TypeError, ValueError, AttributeError):
                        pass
            else:
                for entry in component._command_list:
                    try:
                        values.append((id(entry.target), bool(entry.is_active), float(entry.target.value)))
                    except (TypeError, ValueError, AttributeError):
                        pass
        return tuple(values)

    @staticmethod
    def _controls_changed(previous: tuple, current: tuple) -> bool:
        """Return whether transient controls changed."""
        if len(previous) != len(current):
            return True
        for old, new in zip(previous, current):
            if old[:2] != new[:2]:
                return True
            a, b = old[2], new[2]
            if not np.isfinite(a) or not np.isfinite(b):
                return True
            if old[1] == 'sampled':
                threshold = 0.25 * max(1.0, abs(a), abs(b))
            else:
                threshold = 0.25 * max(abs(a), abs(b), 1.0e-12)
            if abs(a - b) > threshold:
                return True
        return False

    def _initial_newton_jacobian(
        self, cache, x0: np.ndarray, old_time: float, dt: float,
        residual_count: int, jacobian_method: str,
        *, probe_x=None, probe_residual=None, baseline_residual=None,
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Build or reuse the initial Newton Jacobian."""
        if (self._newton_jacobian is None or self._newton_jacobian_scale is None
                or self._active_equation_scaling is None
                or self._active_equation_scaling.scales is None):
            return None, None
        valid = (
            self._newton_cache_id == id(cache)
            and self._newton_jacobian_method == jacobian_method
            and self._accepted_step_time is not None
            and abs(self._accepted_step_time - old_time) <= 1.0e-12 * max(1.0, abs(old_time))
            and self._accepted_step_dt is not None
            and abs(self._accepted_step_dt - dt) <= 1.0e-12 * max(1.0, abs(dt))
            and self._accepted_step_version == getattr(cache, "version", None)
            and self._accepted_step_ids == tuple(id(state) for state in cache.iteration_variables)
            and self._accepted_residual_count == residual_count
            and self._accepted_step_x is not None
            and np.array_equal(self._accepted_step_x, x0)
            and not self._controls_changed(
                self._newton_control_values, self._control_values(cache),
            )
        )
        if not valid:
            self._clear_newton_jacobian()
            return None, None

        probe_error = None
        if probe_x is not None and probe_residual is not None and baseline_residual is not None:
            delta = (np.asarray(probe_x, dtype=float) - x0) / self._newton_jacobian_scale
            if np.all(np.isfinite(delta)) and float(np.max(np.abs(delta))) > 1.0e-9:
                actual = np.asarray(probe_residual, dtype=float) - baseline_residual
                if self._active_equation_scaling is not None:
                    actual = self._active_equation_scaling.residual(actual)
                expected = self._newton_jacobian @ delta
                divisor = max(float(np.linalg.norm(actual)), float(np.linalg.norm(expected)))
                if divisor > 0.0 and np.isfinite(divisor):
                    probe_error = float(np.linalg.norm(actual - expected)) / divisor
                else:
                    probe_error = float("inf")

        if probe_error is not None and (not np.isfinite(probe_error) or probe_error > 0.65):
            self._clear_newton_jacobian()
            return None, None
        return self._newton_jacobian, self._newton_jacobian_scale

    def _predict_initial_guess(
        self, cache, x0: np.ndarray, old_time: float, dt: float, residual_count: int,
    ) -> np.ndarray | None:
        """Extrapolate the generic unknown vector from two accepted time levels."""
        prior = self._previous_step_x
        last = self._accepted_step_x
        old_dt = self._accepted_step_dt
        last_time = self._accepted_step_time
        if prior is None or last is None or old_dt is None or last_time is None:
            return None
        if old_dt <= 0.0 or dt <= 0.0 or dt > 2.0 * old_dt:
            return None
        if abs(last_time - old_time) > 1e-12 * max(1.0, abs(old_time)):
            return None
        if self._accepted_step_version != getattr(cache, "version", None):
            return None
        if self._accepted_step_ids != tuple(id(state) for state in cache.iteration_variables):
            return None
        if self._accepted_residual_count != residual_count:
            return None
        if (self._accepted_control_values is None or
                self._controls_changed(self._accepted_control_values, self._control_values(cache))):
            return None
        if prior.shape != x0.shape or last.shape != x0.shape:
            return None
        if not np.array_equal(last, x0):
            return None

        guess = x0 + (dt / old_dt) * (x0 - prior)
        if not np.all(np.isfinite(guess)) or np.array_equal(guess, x0):
            return None
        normalized_change = np.abs(guess - x0) / np.maximum(
            np.maximum(np.abs(x0), np.abs(prior)), 1.0,
        )
        if float(np.max(normalized_change)) > 2.0:
            return None
        if np.any(guess < cache.lower_bound_array()) or np.any(guess > cache.upper_bound_array()):
            return None
        return guess

    def _restore_trial_start(
        self, cache, snapshot, x0: np.ndarray, t_new: float, dt: float,
    ) -> np.ndarray:
        """Undo speculative evaluations before retrying from the accepted state."""
        cache.clear_sequence_command_pending()
        cache.restore_mutable_states(snapshot)
        self.network.time.value = t_new
        if hasattr(cache, "configure_sensor_balances"):
            cache.configure_sensor_balances(t_new, stop_on_missing=True)
        cache.set_transient_context(dt=dt)
        cache.apply_sequence_commands(t_new)
        return self.residual(x0)

    def _settled_rows(self, cache):
        """Compiled rows that give what component settling gives, or None.

        A solve that Newton could not finish evaluates the rows hundreds of times.
        Code whose components are in an order that holds at every point leaves
        the values that settling ends at, so it can evaluate them.
        """
        entry = cache.__dict__.get("_compiled_transient")
        compiled = entry[1] if entry is not None else None
        if compiled is None or self.held_sizes:
            return None
        return compiled

    def _solve_with_early_acceptance(self, cache, x0: np.ndarray, settings, first_only=False):
        """Stop TRF/dogbox after a complete accepted iterate reaches rtol.

        With ``first_only``, the solves that follow the first are left out where the first was
        still on its way when its evaluations were used up (``_unfinished``): such a step is far
        from its answer, and the caller tries a shorter one. A first solve that came to rest
        short of an answer is followed by the others, which were made for that.
        """
        self._unfinished = False
        compiled = self._settled_rows(cache)
        if compiled is None:
            return self._least_squares(cache, x0, settings, self.residual, first_only)
        # The values are read from the network at the first call; the accepted point is
        # evaluated in Python by the caller, which leaves the network at it.
        self._active_compiled = compiled
        self._compiled_stale = True
        self._compiled_last = False
        try:
            return self._least_squares(cache, x0, settings, self._compiled_residual, first_only)
        finally:
            self._active_compiled = None
            self._compiled_last = False

    def _least_squares(self, cache, x0: np.ndarray, settings, residual, first_only=False):
        scaling = self._active_equation_scaling
        bounds = (cache.lower_bound_array(), cache.upper_bound_array())
        bounded = bool(np.any(np.isfinite(bounds[0])) or np.any(np.isfinite(bounds[1])))
        structure = self._jacobian_structure
        # What is learned from the dense differences that SciPy would take, where nothing is
        # left out but a zero: a matrix of a few hundred unknowns is then made from a few
        # evaluations, with the same numbers.
        dense = self._dense_structure
        if self._engine_seen is not None and not dense.groups:
            # Newton's matrix has the rows of this one: where its entries were, these can be.
            dense.observe(self._engine_seen[2])
        first_jac = None
        if scaling is not None and scaling.scales is None:
            self.work_statistics["scale_jacobian_builds"] += 1
            first_jac = scaling.initialize(
                residual, x0, settings.jacobian_method, bounds=bounds,
                structure=dense if bounded else None,
            )
        kwargs = self._least_squares_kwargs(cache, x0, settings)
        # As many iterations as each refinement below: SciPy's own limit grows with the unknowns, and
        # a step that a shorter one solves at once took half a minute in a large model.
        kwargs["max_nfev"] = 100
        scaled = Remembered((lambda x: scaling.residual(residual(x))) if scaling is not None else residual)
        kwargs["fun"] = scaled
        refinement_key = (id(cache), settings.solver_method, settings.jacobian_method)
        if first_jac is not None or (structure.groups and not bounded):
            kwargs["jac"] = NumericalJacobian(
                residual, settings.jacobian_method, bounds,
                structure=dense if bounded else structure, x0=x0, first=first_jac, scaling=scaling,
            )
        elif bounded:
            kwargs["jac"] = NumericalJacobian(scaled, settings.jacobian_method, bounds, structure=dense)

        def refine_kwargs(diff_step):
            kwargs.update(
                jac=NumericalJacobian(scaled, "2-point", bounds, structure=dense, rel_step=diff_step, as_dense=True),
                diff_step=diff_step, max_nfev=100,
                ftol=None, xtol=None, gtol=10.0 * np.finfo(float).eps,
            )

        if (self._scipy_refinement is not None
                and self._scipy_refinement[:3] == refinement_key):
            refine_kwargs(self._scipy_refinement[3])
        early_stop, left = [False], []
        if least_squares_has_callback() and settings.solver_method != "lm":
            def accepted_iteration(intermediate_result):
                """Record an accepted intermediate Newton iteration."""
                values = getattr(intermediate_result, "fun", None)
                if values is None:
                    return
                values = np.asarray(values, dtype=float)
                if residual_converged(values, settings.rtol):
                    early_stop[0] = True
                    raise StopIteration
                if self.can_shorten:
                    left.append(float(np.dot(values, values)))
                    if len(left) > STALLED and left[-1] > 0.25 * left[-1 - STALLED]:
                        raise StopIteration

            kwargs["callback"] = accepted_iteration

        before = (structure.dense_builds, structure.colored_builds, structure.rejections)
        before_dense = (dense.dense_builds, dense.colored_builds, dense.rejections)
        self.work_statistics["scipy_solves"] += 1
        try:
            with _quiet():
                sol = optimize.least_squares(**kwargs)
        finally:
            self._count_jacobian_work(structure, before)
        self.work_statistics["scipy_reported_jacobian_builds"] += int(sol.njev or 0)
        nfev, njev = sol.nfev, sol.njev
        for diff_step in (np.sqrt(np.finfo(float).eps), np.finfo(float).eps ** 0.75):
            if (settings.solver_method == "lm" or not np.all(np.isfinite(sol.fun))
                    or np.max(np.abs(sol.fun), initial=0.0) <= settings.rtol):
                break
            if first_only and (sol.status == 0 or len(left) > STALLED and sol.status == -2):
                self._unfinished = True
                break
            # Near a point where an equation changes its branch, as a flow that
            # turns about, central differences can span both branches. Large
            # unknowns can also trigger xtol while the equations are still far
            # from converged.
            # Refine the current iterate with a smaller, one-sided Jacobian;
            # acceptance still requires the original residual tolerance.
            kwargs["x0"] = sol.x
            left.clear()
            refine_kwargs(diff_step)
            self.work_statistics["scipy_solves"] += 1
            self.work_statistics["scipy_refinement_solves"] += 1
            with _quiet():
                refined = optimize.least_squares(**kwargs)
            self.work_statistics["scipy_reported_jacobian_builds"] += int(refined.njev or 0)
            nfev += refined.nfev
            if njev is not None and refined.njev is not None:
                njev += refined.njev
            if (np.all(np.isfinite(refined.fun))
                    and np.max(np.abs(refined.fun), initial=0.0)
                    < np.max(np.abs(sol.fun), initial=0.0)):
                sol = refined
                if np.max(np.abs(sol.fun), initial=0.0) <= settings.rtol:
                    # Keep a successful refinement for subsequent steps in
                    # this runtime rather than repeatedly exhausting a coarse
                    # Jacobian near the same zero-flow operating mode.
                    self._scipy_refinement = (*refinement_key, diff_step)
        sol.nfev, sol.njev = nfev, njev
        self._count_jacobian_work(dense, before_dense)
        return sol, early_stop[0]

    @staticmethod
    def _may_try_modified_newton(cache, settings, x0, r0) -> bool:
        """Determine whether the Newton solver can handle this system."""
        if not _ENABLE_MODIFIED_NEWTON_BROYDEN or settings.solver_method != "trf":
            return False
        if not len(x0) or len(r0) < len(x0):
            return False
        if not np.all(np.isfinite(x0)) or not np.all(np.isfinite(r0)):
            return False
        try:
            if (np.any(np.isfinite(cache.lower_bound_array()))
                    or np.any(np.isfinite(cache.upper_bound_array()))
                    or np.any(cache.keep_feasible_array())):
                return False
        except Exception:
            return False
        return True

    def _try_modified_newton(self, cache, x0, r0, settings, jacobian=None, jacobian_scale=None):
        """Solve and verify a timestep using Newton/Broyden."""
        self.work_statistics["newton_attempts"] += 1
        structure_key = (id(cache), getattr(cache, "version", None),
                         tuple(id(state) for state in cache.iteration_variables), len(r0))
        if self._jacobian_structure_version != structure_key:
            self._jacobian_structure = JacobianStructure()
            self._jacobian_structure_version = structure_key
        structure = self._jacobian_structure
        before = (structure.dense_builds, structure.colored_builds, structure.rejections)
        # As in ``_solve_with_early_acceptance``; the answer is evaluated in Python below.
        self._active_compiled = self._settled_rows(cache)
        self._compiled_stale = True
        self._compiled_last = False
        residual = self.residual
        if self._active_compiled is not None:
            residual = self._compiled_residual
        try:
            candidate = solve_modified_newton(
                residual, x0, r0,
                rtol=settings.rtol,
                jacobian_method=settings.jacobian_method,
                initial_jacobian=jacobian,
                initial_scale=jacobian_scale,
                equation_scaling=self._active_equation_scaling,
                on_jacobian_build=self._count_newton_jacobian,
                jacobian_structure=structure,
            )
        finally:
            self._count_jacobian_work(structure, before)
            self._active_compiled = None
            self._compiled_last = False

        cache.assign_iteration_values(candidate.x)
        self.network.time.value = self._active_time
        cache.apply_sequence_commands(self._active_time)
        self.evaluator.run(
            max_passes=self._active_state_settings.max_passes,
            tolerance=self._active_state_settings.tolerance,
            cache=cache,
        )
        candidate_final = self._rows(cache, self._active_dt)
        self._check_residual_vector(
            residual=candidate_final, success=True,
            message=str(candidate.message), settings=settings,
            cache=cache, t_new=self._active_time, dt=self._active_dt,
        )
        if (len(candidate_final) != len(r0)
                or not np.all(np.isfinite(candidate_final))):
            raise ModifiedNewtonFailure("Final Newton residual shape/values changed.")
        candidate.fun = np.array(candidate_final, dtype=float)
        candidate.cost = 0.5 * float(np.dot(candidate_final, candidate_final))
        candidate.optimality = float(np.max(np.abs(candidate_final))) if len(candidate_final) else 0.0
        return candidate, candidate_final

    @staticmethod
    def _mark_early_acceptance(sol, stopped_early: bool) -> None:
        """Report an accepted callback termination accurately in diagnostics."""
        if stopped_early and getattr(sol, "status", None) == -2:
            sol.success = True
            sol.message = "FullFlow accepted a converged residual at a SciPy iteration callback."


    def residual(self, x: np.ndarray) -> np.ndarray:
        """Compute current trial residual: dynamics, algebraic, then balances."""
        self.work_statistics["residual_calls"] += 1
        cache = self._active_cache or self._cache_getter()
        self._in_python(cache)

        trial_snapshot = np.array(x, dtype=float)
        self._last_debug_x = trial_snapshot
        self._last_debug_residual = None
        self._last_debug_error = None

        # Restore the trial coordinates and command context before evaluating
        # component equations; a residual call is not an accepted timestep.
        cache.assign_iteration_values(x)
        self.network.time.value = self._active_time
        cache.set_transient_context(dt=self._active_dt)
        cache.apply_sequence_commands(self._active_time)

        try:
            self.evaluator.run(
                max_passes=self._active_state_settings.max_passes,
                tolerance=self._active_state_settings.tolerance,
                cache=cache,
            )
            residual = self._rows(cache, self._active_dt)
            self._last_debug_residual = residual
            self._last_valid_x = trial_snapshot

            self._last_valid_residual = np.array(residual, dtype=float)
            return residual
        except Exception as error:
            if isinstance(error, SensorDataStop):
                raise

            self._last_debug_error = error
            penalty_residual = self._invalid_trial_residual(x)
            if penalty_residual is not None:
                self._last_debug_residual = penalty_residual
                return penalty_residual

            try:
                self._last_debug_residual = self._rows(cache, self._active_dt)
            except Exception:
                self._last_debug_residual = None

            raise TransientStepError(
                "Transient solver encountered an error while evaluating the network "
                "inside a timestep residual call.\n\n"
                f"time = {self._active_time:.9g}\n"
                f"dt = {self._active_dt:.9g}\n"
                f"Original error:\n{type(error).__name__}: {error}"
            ) from error

    def _in_python(self, cache):
        """Count an evaluation of the model in Python, under why compiled code did not take it."""
        entry = cache.__dict__.get("_compiled_transient")
        if entry is None:
            why = "compiled code is not made yet"
        elif entry[1] is None:
            why = "no compiled code"
            said = cache.__dict__.get("_compiled_reason")
            if said:
                why += ": " + str(said).split(":")[-1].strip()
        else:
            # The part of the solver that evaluated here; a point that compiled code hands over
            # is one of ``_compiled_residual``.
            frame = sys._getframe(2)
            while frame is not None and frame.f_code.co_name in ("residual", "_rows", "fun", "<lambda>"):
                frame = frame.f_back
            name = frame.f_code.co_name if frame is not None else "?"
            why = ("a point that compiled code cannot evaluate" if name == "_compiled_residual"
                   else "compiled code is checked against Python" if name == "_rows_agree"
                   else f"the general solver, in {name}")
        self.python_reasons[why] = self.python_reasons.get(why, 0) + 1
        if (entry is None or entry[1] is None) and not self._told_slow \
                and time.perf_counter() - self._solving_since > _SLOW_AFTER:
            self._tell_slow(cache)

    # Whether it was said that the whole model runs in Python: once for a solver is enough.
    _told_slow = False

    def _tell_slow(self, cache):
        """Warn that the whole model runs in Python, and why, while the solve goes on."""
        from fullflow.Engine.runtime import python_notes, ready_at_hand

        why = next((reason for what, reason in python_notes(cache) if what == "The whole model"), None)
        if why is None or not ready_at_hand():
            # A missing library has a warning of its own.
            return
        self._told_slow = True
        # The line of the script that asked for the solve.
        frame, level = sys._getframe(1), 2
        while frame.f_back is not None and frame.f_globals.get("__name__", "").partition(".")[0] == "fullflow":
            frame, level = frame.f_back, level + 1
        warnings.warn(
            f"{self.network.name}: the whole model runs in Python, which can be many times slower than compiled "
            f"code. The reason: {why}. solve(..., statistics=True) shows where the time goes.",
            RuntimeWarning, stacklevel=level)

    def python_report(self):
        """(evaluations in Python, why most of them were) of the solve, for the statistics."""
        reasons = self.python_reasons
        if not reasons:
            return 0, None
        return sum(reasons.values()), max(reasons, key=reasons.get)

    def rates_at(self, x, time, state_settings):
        """The rows at ``x`` and ``time`` with the rate of each integrated State in place of its equation.

        What a method that takes its steps by stages evaluates; see ``collect_residuals``.
        None where the network cannot be evaluated there. Its components settle, as in a
        step that the general solver takes: nothing has to be known of their order at a
        point between two accepted ones.
        """
        cache = self._cache_getter()
        self._active_time, self._active_dt = float(time), -1.0
        self._active_state_settings = state_settings
        compiled = self._stage_code
        if compiled is not None:
            rows = self._rates_from_code(compiled, cache, x)
            if rows is not None:
                return rows
            # Python evaluates this point, and the ones after it in the step.
            self._stage_code = None
        self._active_cache = cache
        self._last_valid_x = self._last_valid_residual = None
        suspend(cache)
        try:
            rows = self.residual(x)
        except SensorDataStop:
            raise
        except Exception:
            return None
        finally:
            resume(cache)
            self._active_cache = None
        return None if self._last_debug_error is not None else rows

    def stage_code(self, dt, state_settings):
        """Choose what evaluates the rows of a step by stages that starts where the network is.

        Compiled code where there is some that was compared with Python, as for a
        backward Euler step; else Python.
        """
        from fullflow.Engine.runtime import compiled_program

        self._stage_code = None
        if not engine_enabled():
            return
        cache = self._cache_getter()
        try:
            compiled = compiled_program(cache, state_settings.max_passes, state_settings.tolerance, dt)
            if compiled is not None and not compared(compiled):
                self.check_code(dt=dt, state_settings=state_settings)
                compiled = compiled_program(cache, state_settings.max_passes, state_settings.tolerance, dt)
        except SensorDataStop:
            raise
        except Exception:
            return
        if compiled is not None and compared(compiled):
            self._stage_code = compiled

    def _rates_from_code(self, compiled, cache, x):
        """``rates_at`` on compiled code, which leaves the network at the point; None where Python has to."""
        try:
            # As ``residual`` sets the network up for a point.
            self.network.time.value = self._active_time
            cache.set_transient_context(dt=-1.0)
            cache.apply_sequence_commands(self._active_time)
            if not compiled.load(-1.0, every=False) or compiled.layout.soft_failed:
                return None
            rows = compiled.residual(x)
            if rows is None or not compiled.store():
                return None
        except SensorDataStop:
            raise
        except Exception:
            return None
        self.work_statistics["residual_calls"] += 1
        self._last_debug_error = None
        return rows

    def _invalid_trial_residual(self, x: np.ndarray) -> np.ndarray | None:
        """Preserve the existing directional penalty for invalid trial states."""
        return invalid_trial_residual(x, self._last_valid_x, self._last_valid_residual,
                                      self._invalid_residual_directional_gain)

    def initialize(self, state_settings: StateEvaluationSettings, *, store_history=True, evaluate=True) -> None:
        """Evaluate the initial network and store accepted transient history.

        ``evaluate`` False leaves the evaluation to the compiled code that follows.
        """
        state_settings.validate()
        self._reset_prediction_history()
        self._reset_work_statistics()
        cache = self._cache_getter()
        cache.run_pre_evaluation()
        cache = self._cache_getter()
        self._active_cache = cache
        try:
            cache.set_transient_context(dt=0.0)
            cache.apply_sequence_commands(float(self.network.time.value))
            if evaluate:
                self.evaluator.run(
                    max_passes=state_settings.max_passes,
                    tolerance=state_settings.tolerance,
                    cache=cache,
                )
            if store_history:
                cache.store_previous_values()
            cache.commit_sequence_commands()
        finally:
            cache.clear_sequence_command_pending()
            self._active_cache = None
        self._active_equation_scaling = None


    def run_once(
        self,
        *,
        t_new: float,
        dt: float,
        least_squares_settings: LeastSquaresSettings,
        state_settings: StateEvaluationSettings,
        commit: bool = True,
        trial_guess: np.ndarray | None = None,
        event_jacobian_seed=None,
        long_rates: bool = True,
        ahead: bool = False,
        fine: np.ndarray | None = None,
        far: bool = False,
        general: bool = True,
        single: bool = False,
        expected: bool = False,
    ) -> StepDiagnostics:
        """Solve an implicit timestep; optionally defer acceptance for event checks.

        A step shorter than a probe step may be solved with its rates of change measured over
        a probe step; see ``RateContext.long_step``. ``long_rates`` False leaves that out, for
        the substeps of a step of a chosen accuracy. ``ahead`` says that this is a look-ahead
        step, whose answer is differenced, and ``fine`` how far each unknown may still move
        where Newton stops, in place of what ``self.fine`` gives for the step; see there.
        ``far`` says that a step Newton cannot solve is next solved with the sizes of its
        integrated equations kept as they are at its start, where it starts with a new value
        that sets a size (``_reach``), and then taken from the point that gives, before the
        general solver tries it as it is.

        ``single`` and ``general`` are for a step that the compiled code would take by itself
        (``stepping.attempt``), so that both take it the same way. ``single`` starts it from
        the point the network holds and not from where the last steps point to, with the
        longer limit of iterations and with a new matrix weighed at what it costs.
        ``general`` False leaves it unsolved where Newton cannot solve it: the compiled code
        has Newton alone, and the caller makes such a step shorter. A step that Newton was
        not given, as where the order of the components changes under it, is the general
        solver's either way. ``expected`` says that the step before this one started far from
        what it had stored (``started_far``), so that this one is first taken as such a step.
        """
        rates = self.network.__dict__.get("_rate_context")
        span = None
        if rates is not None:
            rates.over = None
            if long_rates:
                span = rates.long_step(dt)
        helped = self._help
        if not self.held_sizes:
            self.stalled = None
        options = dict(t_new=t_new, dt=dt, least_squares_settings=least_squares_settings,
                       state_settings=state_settings, commit=commit, trial_guess=trial_guess,
                       ahead=ahead, fine=fine, single=single)
        held = dict(t_new=t_new, dt=dt, least_squares_settings=least_squares_settings,
                    state_settings=state_settings, commit=False, long_rates=long_rates)

        def newton(options):
            if rates is not None:
                rates.over = None
            return self._engine_steps(options) if span is None else self._short_step(options, rates, span)

        # Whether Newton was given the step, and whether it starts far from what was stored,
        # where that was asked.
        given, starts = False, None
        # The step as the retries of a run ask for it, from the accepted point.
        plain = trial_guess is None and not (single or far or ahead) and fine is None and long_rates
        if engine_enabled() and not self.held_sizes and not helped:
            # A step by itself that starts far from what it stored is Python's on either route.
            # Newton may solve it from where the last steps point to, at a fraction of what
            # the sizes kept as they are cost. That is tried once the step is known to start
            # so, and before anything else where the step before it did.
            pointed = dict(options, single=False, pointed=True)
            first = bool(single and far and expected)
            known, self.newton_known = self.newton_known, None
            if plain and known is not None and known[:2] == (t_new, dt):
                # The retries of this step asked Newton already, from this point.
                self.stalled, diagnostics = known[2], None
            else:
                diagnostics = newton(pointed if first else options)
                if diagnostics is None and plain and self.stalled is not None:
                    # The last steps may point past where the model turns, and the residual may rise on the way.
                    diagnostics = newton(dict(options, still=True))
            if diagnostics is not None:
                if first:
                    self.started_far = True
                return diagnostics
            given = first or self.stalled is not None
            if plain and given:
                self.newton_refused = (t_new, dt, self.stalled)
            if single and far and given:
                starts = self._reach(True, held, ask=True) is True
                self.started_far = starts
                if starts != first:
                    # From the accepted point where the step does not start so after all.
                    diagnostics = newton(pointed if starts else options)
                    if diagnostics is not None:
                        return diagnostics
        if (far or helped) and not self.held_sizes and starts is not False:
            reached = self._reach(not helped, held)
            if rates is not None:
                rates.over = None
            if reached is not None:
                self._help = False
                try:
                    return self.run_once(
                        t_new=t_new, dt=dt, least_squares_settings=least_squares_settings,
                        state_settings=state_settings, commit=commit, trial_guess=reached,
                        event_jacobian_seed=event_jacobian_seed, long_rates=long_rates, ahead=ahead, fine=fine)
                except SensorDataStop:
                    raise
                except Exception:
                    if rates is not None:
                        rates.over = None
                finally:
                    self._help = helped
        if (not general or self.newton_only or self.shorter_first == "shorter") and given:
            if self.shorter_first == "shorter" and not self.held_sizes:
                self.held_back = (t_new, dt)
            raise TransientStepError("Newton could not solve the step.")
        if (helped and plain and not self.held_sizes and self.general_refused is not None
                and (t_new, dt) in self.general_refused):
            # Holding the sizes did not solve it: what is left is the step that the general
            # solver was given before.
            raise TransientStepError("The general solver could not solve the step.")
        self.work_statistics["implicit_step_calls"] += 1
        least_squares_settings.validate()
        state_settings.validate()
        self._active_time = float(t_new)
        self._active_dt = float(dt)
        self._active_state_settings = state_settings

        self._pending_trial = None
        cache = self._cache_getter()
        # A step handed over by the engine is solved with component settling.
        settling = engine_enabled()
        if settling:
            suspend(cache)
        accepted_snapshot = cache.snapshot_mutable_states()
        accepted_time = float(self.network.time.value)
        try:
            self.network.time.value = t_new
            if hasattr(cache, "configure_sensor_balances"):
                cache.configure_sensor_balances(t_new, stop_on_missing=True)
            cache.set_transient_context(dt=dt)
            cache.apply_sequence_commands(t_new)
            self._active_cache = cache
            x0 = cache.iteration_value_array()
            self._last_valid_x = None
            self._last_valid_residual = None

            predictor_start = time.perf_counter()
            self.network.time.value = t_new
            self._sizes = None
            r0 = self.residual(x0)
            predictor_elapsed = time.perf_counter() - predictor_start
            cache.validate_residual_count(r0)
            if self._only_far and (self._last_debug_error is not None or not self.far(cache, dt)):
                raise TransientStepError("No integrated State starts this step with a new value that sets the size of its equation.")
            if self._asked:
                raise _Reached(True)

            self._active_equation_scaling = self._scaling_for_step(
                cache, x0, accepted_time, dt, len(r0),
            )
            if event_jacobian_seed is not None:
                (jac, varscale, rowscale, old_dt, version, ids, count, method,
                 labels, active_sensors, direct_sensors) = event_jacobian_seed
                if (least_squares_settings.solver_method == "trf"
                        and method == least_squares_settings.jacobian_method
                        and old_dt > 0.0 and 0.5 <= dt / old_dt <= 2.0
                        and version == getattr(cache, "version", None)
                        and ids == tuple(id(state) for state in cache.iteration_variables)
                        and labels == cache.iteration_labels
                        and active_sensors == frozenset(getattr(cache, "_active_sensor_balance_owner_ids", ()))
                        and direct_sensors == frozenset(getattr(cache, "_direct_sensor_balance_owner_ids", ()))
                        and count == len(r0)
                        and rowscale.shape == r0.shape
                        and jac.shape == (len(r0), len(x0))
                        and varscale.shape == x0.shape
                        and np.all(np.isfinite(jac))
                        and np.all(np.isfinite(varscale)) and np.all(varscale > 0.0)
                        and np.all(np.isfinite(rowscale)) and np.all(rowscale > 0.0)):
                    self._active_equation_scaling.scales = rowscale.copy()
                else:
                    event_jacobian_seed = None
                    self.work_statistics["event_jacobian_seed_rejections"] += 1
            max_r0 = self._residual_norm(r0)
            if max_r0 <= least_squares_settings.rtol:
                self._finish_trial(cache, x0, t_new, dt, len(r0), commit=commit, retain_jacobian=True)
                return self._make_diagnostics(
                    time=t_new, dt=dt, x0=x0, sol=None,
                    residual=r0, elapsed_time=predictor_elapsed,
                )

            if len(x0) == 0:
                self._check_residual_vector(
                    residual=r0,
                    success=True,
                    message="No nonlinear variables; static transient evaluation.",
                    settings=least_squares_settings,
                    cache=cache,
                    t_new=t_new,
                    dt=dt,
                )
                self._finish_trial(cache, x0, t_new, dt, len(r0), commit=commit)
                return self._make_diagnostics(
                    time=t_new, dt=dt, x0=x0, sol=None,
                    residual=r0, elapsed_time=predictor_elapsed,
                )


            guess = self._predict_initial_guess(cache, x0, accepted_time, dt, len(r0))
            if trial_guess is not None:
                candidate = np.asarray(trial_guess, dtype=float)
                if (candidate.shape == x0.shape and np.all(np.isfinite(candidate))
                        and np.all(candidate >= cache.lower_bound_array())
                        and np.all(candidate <= cache.upper_bound_array())):
                    guess = candidate
            use_prediction = False
            probe_x = None
            probe_residual = None
            if guess is not None:
                try:
                    predicted_residual = self.residual(guess)
                    max_predicted = self._residual_norm(predicted_residual)
                    prediction_valid = (
                        self._last_debug_error is None
                        and len(predicted_residual) == len(r0)
                        and np.all(np.isfinite(predicted_residual))
                    )
                    if prediction_valid:
                        probe_x = guess
                        probe_residual = predicted_residual.copy()
                    use_prediction = (
                        prediction_valid
                        and (max_predicted <= least_squares_settings.rtol
                             or max_predicted < 0.95 * max_r0)
                    )
                except SensorDataStop:
                    raise
                except Exception:
                    use_prediction = False

                if not use_prediction:

                    r0 = self._restore_trial_start(
                        cache, accepted_snapshot, x0, t_new, dt,
                    )
                    cache.validate_residual_count(r0)

            initial_guess = guess if use_prediction else x0
            start_time = time.perf_counter()


            if use_prediction and max_predicted <= least_squares_settings.rtol:
                cache.assign_iteration_values(guess)
                self.network.time.value = t_new
                cache.apply_sequence_commands(t_new)
                self.evaluator.run(
                    max_passes=state_settings.max_passes,
                    tolerance=state_settings.tolerance,
                    cache=cache,
                )
                predicted_final = self._rows(cache, dt)
                if (np.all(np.isfinite(predicted_final)) and
                        len(predicted_final) == len(r0) and
                        (not len(predicted_final) or
                         self._residual_norm(predicted_final) <= least_squares_settings.rtol)):
                    self._initial_newton_jacobian(
                        cache, x0, accepted_time, dt, len(r0), self._newton_jacobian_method,
                        probe_x=guess, probe_residual=predicted_final, baseline_residual=r0,
                    )
                    self._finish_trial(
                        cache, x0, t_new, dt, len(predicted_final), commit=commit, retain_jacobian=True,
                    )
                    return self._make_diagnostics(
                        time=t_new, dt=dt, x0=guess, sol=None,
                        residual=predicted_final,
                        elapsed_time=predictor_elapsed + time.perf_counter() - start_time,
                    )


                use_prediction = False
                initial_guess = x0
                self._restore_trial_start(cache, accepted_snapshot, x0, t_new, dt)


            initial_residual = predicted_residual if use_prediction else r0
            # Use one-sided differences briefly after a command-mode change.
            # Return to the requested method once the transition has settled.
            previous_controls = self._accepted_control_values
            changed_controls = (
                previous_controls is not None
                and self._controls_changed(previous_controls, self._control_values(cache))
            )
            one_sided = (
                (changed_controls or self._one_sided_recovery_steps > 0)
                and least_squares_settings.jacobian_method == "3-point"
            )
            if one_sided:
                self.work_statistics["one_sided_jacobian_steps"] += 1
            step_settings = (
                replace(least_squares_settings, jacobian_method="2-point")
                if one_sided else least_squares_settings
            )
            if self._may_try_modified_newton(
                cache, step_settings, initial_guess, initial_residual,
            ):
                jacobian, jacobian_scale = self._initial_newton_jacobian(
                    cache, x0, accepted_time, dt, len(r0),
                    step_settings.jacobian_method,
                    probe_x=probe_x, probe_residual=probe_residual,
                    baseline_residual=r0,
                )
                if event_jacobian_seed is not None and jacobian is None:
                    seed_jac, seed_scale, _, _, _, _, _, seed_method, _, _, _ = event_jacobian_seed
                    if seed_method == step_settings.jacobian_method:
                        if probe_x is not None and probe_residual is not None:
                            delta = (probe_x - x0) / seed_scale
                            expected = seed_jac @ delta
                            actual = self._active_equation_scaling.residual(probe_residual-r0)
                            magnitude = max(float(np.linalg.norm(actual)), float(np.linalg.norm(expected)))
                            if magnitude and np.isfinite(magnitude):
                                err = float(np.linalg.norm(actual-expected)) / magnitude
                            else:
                                err = float("inf")
                            if np.isfinite(err) and err <= 0.65:
                                jacobian, jacobian_scale = seed_jac, seed_scale
                                self.work_statistics["event_jacobian_seed_uses"] += 1
                            else:
                                self.work_statistics["event_jacobian_seed_rejections"] += 1
                try:
                    newton_sol, _ = self._try_modified_newton(
                        cache, initial_guess, initial_residual, step_settings,
                        jacobian=jacobian, jacobian_scale=jacobian_scale,
                    )

                    # _try_modified_newton already performed the final state
                    # evaluation and residual verification at this candidate.
                    accepted_residual = np.asarray(newton_sol.fun, dtype=float)
                except SensorDataStop:
                    raise
                except Exception as error:
                    self.last_newton_failure = str(error)
                    self.work_statistics["newton_rejections"] += 1
                    self._clear_newton_jacobian()
                    # A component can switch equations without a Sensor event.
                    # If its old row weights fail, rebuild from the new equations.
                    scaling = self._active_equation_scaling
                    if scaling is not None and scaling.reused:
                        scaling.scales = None
                        scaling.reused = False
                    self._restore_trial_start(
                        cache, accepted_snapshot, x0, t_new, dt,
                    )
                else:
                    elapsed_time = time.perf_counter() - start_time
                    self._finish_trial(
                        cache, x0, t_new, dt, len(accepted_residual), commit=commit,
                        jacobian=newton_sol.jacobian,
                        jacobian_scale=newton_sol.jacobian_scale,
                        jacobian_method=step_settings.jacobian_method,
                    )
                    newton_sol.fun = accepted_residual
                    newton_sol.cost = 0.5 * float(np.dot(accepted_residual, accepted_residual))
                    return self._make_diagnostics(
                        time=t_new, dt=dt, x0=initial_guess,
                        sol=newton_sol, residual=accepted_residual,
                        elapsed_time=elapsed_time,
                    )


            # Shorter steps may come before the solves that follow its first.
            first_only = bool(self.shorter_first == "first" and given and not self.held_sizes)
            try:
                sol, stopped_early = self._solve_with_early_acceptance(
                    cache, initial_guess, step_settings, first_only,
                )
                cache.assign_iteration_values(sol.x)
                self.network.time.value = t_new
                cache.apply_sequence_commands(t_new)
                self.evaluator.run(
                    max_passes=state_settings.max_passes,
                    tolerance=state_settings.tolerance,
                    cache=cache,
                )
                final_residual = self._rows(cache, dt)
                self._check_residual_vector(
                    residual=final_residual,
                    success=bool(sol.success),
                    message=str(sol.message),
                    settings=least_squares_settings,
                    cache=cache,
                    t_new=t_new,
                    dt=dt,
                )
            except SensorDataStop:
                raise
            except Exception:
                if first_only and self._unfinished:
                    # Its first solve was still on its way: shorter steps come before the rest.
                    self.held_back = (t_new, dt)
                    raise
                if not use_prediction:
                    raise
                self._restore_trial_start(cache, accepted_snapshot, x0, t_new, dt)
                initial_guess = x0
                sol, stopped_early = self._solve_with_early_acceptance(
                    cache, x0, step_settings,
                )
                cache.assign_iteration_values(sol.x)
                self.network.time.value = t_new
                cache.apply_sequence_commands(t_new)
                self.evaluator.run(
                    max_passes=state_settings.max_passes,
                    tolerance=state_settings.tolerance,
                    cache=cache,
                )
                final_residual = self._rows(cache, dt)
                self._check_residual_vector(
                    residual=final_residual,
                    success=bool(sol.success),
                    message=str(sol.message),
                    settings=least_squares_settings,
                    cache=cache,
                    t_new=t_new,
                    dt=dt,
                )

            self._mark_early_acceptance(sol, stopped_early)
            sol.scaled_fun = self._active_equation_scaling.residual(final_residual).copy()
            sol.fun = np.asarray(final_residual, dtype=float).copy()
            sol.cost = 0.5 * float(np.dot(sol.fun, sol.fun))
            elapsed_time = time.perf_counter() - start_time
            self._finish_trial(cache, x0, t_new, dt, len(final_residual), commit=commit)
            return self._make_diagnostics(
                time=t_new, dt=dt, x0=initial_guess, sol=sol,
                residual=final_residual, elapsed_time=elapsed_time,
            )

        except Exception:
            self._pending_trial = None
            self._clear_newton_jacobian()
            cache.clear_sequence_command_pending()
            cache.restore_mutable_states(accepted_snapshot)
            self.network.time.value = accepted_time
            if (plain and not self.held_sizes and self.general_left is not None
                    and self.general_refused is not None and self.held_back is None):
                self.general_refused.add((t_new, dt))
            raise
        finally:
            if settling:
                resume(cache)
            if commit or self._pending_trial is None:
                cache.clear_sequence_command_pending()
            self._active_cache = None
            self._active_equation_scaling = None

    def _engine_model(self, cache, x, r, force, dt):
        """Stored iteration matrix when still valid for this step, else a new colored build."""
        from fullflow.Engine.newton import ColoredJacobian, JacobianModel
        from fullflow.Engine.runtime import evaluation_program
        from fullflow.Engine.structure import jacobian_structure

        key = (id(cache), getattr(cache, "version", None),
               tuple(id(state) for state in cache.iteration_variables), len(r))
        model = self._engine_jacobian
        if not force and model is not None and model.key == key:
            if abs(dt - model.dt) <= 0.3 * model.dt:
                return model, False
            # Moved to the new step size where only integrated States hold it; made anew otherwise.
            rescaled = None if self._holds_step(cache) else self._engine_rescaled(cache, model, x, r, dt, key)
            if rescaled is not None:
                return rescaled, False
        shorter = self.shorter(cache, dt) * self.closer
        jacobian = self._compiled_jacobian(x, r, cache, shorter)
        if jacobian is None and self._on_buffers:
            # A solve that must leave the network alone does not evaluate it in Python.
            from fullflow.Engine.newton import NewtonFailure

            raise NewtonFailure("a matrix needs Python")
        if jacobian is None and cache.wide is not None:
            jacobian = self._wide_jacobian(cache, x, r, shorter)
            self._compiled_stale = True
            self._compiled_last = False
        if jacobian is None:
            program = evaluation_program(cache, self._active_state_settings.max_passes,
                                         self._active_state_settings.tolerance)
            colored = self._engine_colored
            if colored is None or colored[0] != (key, program):
                snapshot = cache.snapshot_mutable_states()
                pattern = jacobian_structure(cache, program, len(r))
                restore_states(cache, snapshot)
                colored = self._engine_colored = ((key, program), ColoredJacobian(pattern, len(x), len(r)))
            lower, upper = cache.lower_bound_array(), cache.upper_bound_array()
            jacobian = self._seen_matrix(key, colored[1], x, r, lower, upper, shorter)
            if jacobian is None:
                probe = self._engine_probe(cache, program, colored)

                def rows(trial, k):
                    # Rows that stand in for a point the model cannot be evaluated at are no rows of it.
                    found = probe(trial, k)
                    return None if self._last_debug_error is not None else found

                jacobian = colored[1].build(self.residual, x, r, lower, upper, probe=rows, shorter=shorter)
                if not program.cyclic_count:
                    # A loop of components ends where its iteration starts from, to its tolerance:
                    # other evaluations would give other last digits.
                    self._see(key, colored[1], jacobian)
            self._compiled_stale = True
            self._compiled_last = False
        self.work_statistics["newton_jacobian_builds"] += 1
        mask = np.ones(len(r), dtype=bool)
        if cache.wide is not None:
            mask[:cache.transient_rows] = cache.transient_row_mask()
        for i, item in enumerate(cache.transient_items if cache.wide is None else ()):
            mask[i] = bool(item.force_steady)
        # Row scales stay fixed within a step so the acceptance test does not move.
        step = (self._active_time, key)
        row_scale = None
        if model is not None and getattr(self, "_engine_scale_step", None) == step:
            row_scale = model.row_scale
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = JacobianModel.from_jacobian(jacobian, x, mask, dt, key, row_scale, self._sizes_of(cache))
        model.raw = jacobian
        model.mask = mask
        self._engine_scale_step = step
        self._engine_jacobian = model
        return model, True

    def _see(self, key, colored, jacobian):
        """Looks at a matrix that ``colored`` made for unknowns that can be moved together; see ``_seen_matrix``."""
        from fullflow.Engine.newton import DENSE_LIMIT
        from fullflow.Engine.structure import color_columns

        self._engine_seen = None
        if jacobian.shape[1] <= DENSE_LIMIT or jacobian.size > _SEEN_LIMIT:
            return
        there = jacobian != 0
        if not isinstance(there, np.ndarray):
            there = there.toarray()
        groups = color_columns(there)
        # An evaluation of the whole model may cost several of a part of it.
        if SAVING * (len(groups) + probe_count(jacobian.shape[1]) + 2) <= len(colored.colors):
            self._engine_seen = (key, groups, there)

    def _seen_matrix(self, key, colored, x, r, lower, upper, shorter):
        """The matrix that ``colored`` makes, from fewer evaluations where its entries allow it; None otherwise.

        What the components read says which unknowns a row can depend on, and the cells of
        an array are all read by one component: the matrix of a rod of 400 cells takes 400
        evaluations. The matrix that was last made so shows which entries are there at all.
        Unknowns that share none of those rows are moved together, by the same steps, so each
        entry is the number it was while the entries that were zero stay zero. That is
        checked for each matrix (``structure_holds``); where it fails, or the model cannot
        be evaluated at one of the points, the matrix is made as before and looked at again.
        Only a model of more than ``DENSE_LIMIT`` unknowns is looked at, and none with a
        loop of components.
        """
        from fullflow.Engine.newton import _STEP

        seen = self._engine_seen
        if seen is None or seen[0] != key or seen[2].shape != (len(r), len(x)):
            return None
        _, groups, there = seen
        columns = [None] * len(x)
        apart = []
        for group in groups:
            h = _STEP * shorter * np.maximum(np.abs(x[group]), 1.0)
            h = np.where(x[group] + h > upper[group], -h, h)
            trial = x.copy()
            trial[group] = x[group] + h
            h = trial[group] - x[group]
            rows = self.residual(trial)
            if self._last_debug_error is not None or not np.all(np.isfinite(rows)):
                return None
            diff = rows - r
            away = ~there[:, group].any(axis=1)
            apart.append((away, diff[away]))
            for place, column in enumerate(group):
                held = colored.rows[column]
                # A row that does not read the unknown keeps its zero, with the sign it had.
                columns[column] = np.where(there[held, column], diff[held] / h[place], 0.0 / h[place])
        if colored.sparse:
            jacobian = sparse.csc_matrix(
                (np.concatenate(columns), (np.concatenate(colored.rows),
                                           np.repeat(np.arange(len(x)), [len(held) for held in colored.rows]))),
                shape=there.shape)
        else:
            jacobian = np.zeros(there.shape)
            for column, values in enumerate(columns):
                jacobian[colored.rows[column], column] = values

        def evaluate(trial):
            rows = self.residual(trial)
            return rows if self._last_debug_error is None else np.full(len(r), np.nan)

        # A row that had no entry among the unknowns that were moved stays as it is, to rounding;
        # where one has an entry now, the matrix is made as before, and looked at again.
        left = rounding(jacobian, x, r)
        if not all(bool(np.all(np.abs(change) <= left[away])) for away, change in apart):
            return None
        step = _STEP * shorter * np.maximum(np.abs(x), 1.0)
        if not structure_holds(jacobian, x, r, evaluate, step, lower, upper, there):
            return None
        return jacobian

    def _wide_jacobian(self, cache, x, r, shorter):
        """Forward differences of the whole residual, one unknown at a time, as ``ColoredJacobian`` takes them.

        The numbers of a State that holds an array may each depend on any of the others.
        Above the size of a dense matrix, one that is mostly zeros is kept as a sparse one,
        whose updates do not factor it again.
        """
        from fullflow.Engine.newton import _STEP, DENSE_LIMIT, NewtonFailure

        upper = cache.upper_bound_array()
        jacobian = np.empty((len(r), len(x)))
        for j in range(len(x)):
            trial = x.copy()
            h = _STEP * shorter * max(abs(x[j]), 1.0)
            if x[j] + h > upper[j]:
                h = -h
            for _ in range(2):
                trial[j] = x[j] + h
                h = trial[j] - x[j]
                rows = self.residual(trial)
                if self._last_debug_error is None and np.all(np.isfinite(rows)):
                    break
                # A point the model cannot be evaluated at, as past the end of a table: the other way.
                h = -h
            else:
                raise NewtonFailure("non-finite residual in Jacobian probe")
            jacobian[:, j] = (rows - r) / h
        if len(x) > DENSE_LIMIT and np.count_nonzero(jacobian) <= 0.1 * jacobian.size:
            return sparse.csc_matrix(jacobian)
        return jacobian

    def start_rtol(self, cache, dt, rtol):
        """What the starting point of a step has to pass to be taken as it is, or None for ``rtol``.

        A row counts as solved against the largest entry of its row of the matrix. Where
        the equations hold the step size in a rate, that entry grows as the step shrinks,
        so a step far shorter than ``dt`` would take a start as solved that a step of
        ``dt`` would not. Such a step takes its start only where it would also pass with
        every scale the smaller that the step is shorter; otherwise Newton takes a step.
        """
        nominal = self.nominal_dt
        if not nominal or not dt < ORDINARY * nominal or not self._holds_step(cache):
            return None
        return rtol * dt / nominal

    def fine(self, cache, dt, rtol, x, ahead=False):
        """How far each unknown may still move where Newton stops on a step from ``x``, or None.

        The tolerance of a step is one on its rows. Where the equations hold the step size
        in a rate, a row's largest entry grows as the step shrinks and says ever less about
        the row's unknown, and what is left in an unknown is divided by the step where a rate
        is taken over it. A step far shorter than ``dt`` of such a model, and every look-ahead
        step (``ahead``), whose answers are differenced, is solved until Newton's next step
        would move no unknown by more than ``rtol`` of its size, less in the proportion of
        the step to ``dt``; see ``newton_solve``. A step of ordinary length is not held to this.
        """
        if _sweep_with_switches(cache):
            # A located switch reads its guards on the points of a sweep: each is solved until
            # Newton's next step would move no unknown by more than rounding, so that a guard
            # that holds at the end of a step is seen there, and not a step later.
            return _ROUNDING * np.maximum(np.abs(np.asarray(x, dtype=float)), 1.0)
        nominal = self.nominal_dt
        if not FINE or not nominal or not dt < ORDINARY * nominal:
            return None
        if not ahead and not self._holds_step(cache):
            return None
        return (rtol * dt / nominal) * np.maximum(np.abs(np.asarray(x, dtype=float)), 1.0)

    def shorter(self, cache, dt):
        """What the difference step of a matrix is shortened by on a step of ``dt``; 1.0 for not at all.

        Where the equations hold the step size in a rate, a change of an unknown changes the
        rate by that change over the step. On a step far shorter than ``dt``, a difference step
        of the usual length would change the rate by far more than it varies along the run,
        and the matrix would describe rows that are nowhere near the step's. The difference
        step is shortened in the proportion of the step to ``dt``.
        """
        nominal = self.nominal_dt
        if not FINE or not nominal or not dt < ORDINARY * nominal or not self._holds_step(cache):
            return 1.0
        return max(dt / nominal, SHORTEST_DIFFERENCE)

    def _holds_step(self, cache):
        """Whether the equations hold the step size other than as the time States are integrated over.

        They do where a rate was taken over the step of a trial, and where a component's own
        code reads ``dt``.
        """
        from fullflow.Solvers import rates

        context = rates.context_for(self.network)
        if context is not None and context.stepped:
            return True
        return self._reads_step_size(cache)

    def _reads_last(self, cache):
        """Whether a component's own code reads the values of the last accepted step."""
        found = cache.__dict__.get("_reads_previous")
        if found is None:
            found = cache._reads_previous = any(
                _reads_names(type(component), _PREVIOUS) for component in cache.component_list)
        return found

    def _reads_step_size(self, cache):
        """Whether a component's own code reads ``dt``."""
        found = cache.__dict__.get("_reads_dt")
        if found is None:
            found = cache._reads_dt = any(_reads_dt(type(component)) for component in cache.component_list)
        return found

    def _reads_step(self, compiled):
        """Note where the equations of ``compiled`` read a rate taken over the step, as an evaluation in Python notes it."""
        from fullflow.Engine.compiler.rates import rate_view
        from fullflow.Solvers import rates

        context = rates.context_for(self.network)
        if context is None or context.stepped:
            return
        found = compiled.__dict__.get("_reads_h")
        if found is None:
            found = compiled._reads_h = compiled.layout.find(rate_view(context), "h") is not None
        if found:
            context.stepped = True

    def _compiled_residual(self, x):
        """Rows at ``x`` from compiled code; Python evaluates points it cannot."""
        compiled = self._active_compiled
        if compiled is not None and self._compiled_stale:
            # Python evaluated the last point: start again from its values.
            if compiled.load(self._active_dt):
                self._compiled_stale = False
            else:
                compiled = self._active_compiled = None
        if compiled is not None:
            residual = compiled.residual(x)
            if residual is not None:
                self.work_statistics["residual_calls"] += 1
                self._compiled_last = True
                self._last_debug_error = None
                self._last_debug_x = self._last_valid_x = np.array(x, dtype=float)
                self._last_debug_residual = self._last_valid_residual = residual
                return residual
            self.engine_statistics["python_points"] += 1
        self._compiled_stale = True
        self._compiled_last = False
        return self.residual(x)

    def _compiled_jacobian(self, x, r, cache, shorter=1.0):
        """The Jacobian at ``x`` from compiled code, as the compiled step loop makes it, or None."""
        compiled = self._active_compiled
        if compiled is None or self._compiled_stale:
            return None
        # Only a compiled program gets here, so the compiler is installed.
        from fullflow.Engine.newton import NewtonFailure
        from fullflow.Solvers.transient.lane import EXACT

        colored = self._compiled_colored(cache, compiled, len(r))
        if colored is not None:
            # One evaluation for each group of unknowns that share no row, and above the size of
            # a dense matrix, a matrix that keeps only the entries a row can have.
            before = self.work_statistics["residual_calls"]
            try:
                jacobian = colored.build(compiled.residual, x, r, cache.lower_bound_array(),
                                         cache.upper_bound_array(), shorter=shorter)
            except NewtonFailure:
                jacobian = None
            self.work_statistics["residual_calls"] = before + len(colored.colors)
            if jacobian is not None and compiled.residual(x) is None:
                jacobian = None
        elif EXACT:
            result = compiled.jacobian(x)
            jacobian = None if result is None else result[1]
        else:
            before = self.work_statistics["residual_calls"]
            jacobian = compiled.difference_jacobian(x, r, cache.upper_bound_array(), shorter)
            self.work_statistics["residual_calls"] = before + len(x)
            # Leave the buffers at ``x``, where the caller's rows were evaluated.
            if jacobian is not None and compiled.residual(x) is None:
                jacobian = None
        if jacobian is None:
            return None
        self._compiled_last = True
        self.engine_statistics["compiled_jacobians"] += 1
        return jacobian

    def _compiled_colored(self, cache, compiled, rows):
        """Which unknowns share no row, for the matrix of compiled rows; None where not known or not worth it.

        Worked out from what each component and each row was seen to read, with
        the network at a point it holds: it is left as it was. A read that a model
        makes only at other points is not seen, so a matrix of a size that is held
        dense is made one unknown at a time unless the groups save a quarter of that.
        """
        from fullflow.Engine.newton import DENSE_LIMIT, ColoredJacobian
        from fullflow.Engine.structure import jacobian_structure

        entry = cache.__dict__.get("_compiled_transient")
        if entry is None or entry[1] is not compiled:
            return None
        key = (id(cache), getattr(cache, "version", None), entry[0],
               tuple(id(state) for state in cache.iteration_variables), rows)
        found = self.__dict__.get("_compiled_colors")
        if found is None or found[0] != key:
            snapshot = cache.snapshot_mutable_states()
            try:
                pattern = jacobian_structure(cache, entry[0], rows)
            except Exception:
                pattern = None
            finally:
                restore_states(cache, snapshot)
            colored = ColoredJacobian(pattern, len(cache.iteration_variables), rows) if pattern is not None else None
            n = len(cache.iteration_variables)
            if colored is not None and n <= DENSE_LIMIT and 4 * len(colored.colors) > 3 * n:
                colored = None
            found = self._compiled_colors = (key, colored)
        return found[1]

    def _sizes_of(self, cache):
        """The ``Sizes`` of the step at hand, or None where no integrated State is an unknown itself."""
        from fullflow.Engine.newton import Sizes

        found = cache.__dict__.get("_own_rows")
        if found is None or found[0] != getattr(cache, "version", None):
            rows, columns, states = [], [], []
            if cache.wide is None:
                position = {id(state): j for j, state in enumerate(cache.iteration_variables)}
                for i, item in enumerate(cache.transient_items):
                    j = position.get(id(item.state))
                    if not item.force_steady and item.variable is item.state and j is not None:
                        rows.append(i)
                        columns.append(j)
                        states.append(item.state)
            found = cache._own_rows = (getattr(cache, "version", None), np.array(rows, dtype=np.intp),
                                       np.array(columns, dtype=np.intp), states)
        _, rows, columns, states = found
        if not states:
            return None
        try:
            return Sizes(rows, columns, np.array([float(state.previous) for state in states]))
        except (TypeError, ValueError):
            return None

    def _engine_rescaled(self, cache, model, x, r, dt, key):
        """The stored Jacobian moved to a new step size without residual evaluations.

        A dynamic row is ((x - x_n) / dt - f) / scale, so for an integrated State
        that is its own unknown, the diagonal entry shifts by
        (1/dt' - 1/dt) / scale. Terms of f that depend on dt (derivative
        feedback) are left as they are: the matrix only drives modified Newton,
        which rebuilds it when convergence is slow.
        """
        from fullflow.Engine.newton import JacobianModel, NewtonFailure

        raw = getattr(model, "raw", None)
        if raw is None or not model.dt > 0.0 or not dt > 0.0:
            return None
        position = {id(state): j for j, state in enumerate(cache.iteration_variables)}
        rows, columns, shifts = [], [], []
        change = 1.0 / dt - 1.0 / model.dt
        if cache.wide is not None:
            # Each number of a State that holds an array has a row and a column of its own.
            starts = {id(state): start for state, start, _, _ in cache.wide}
            row = 0
            for item in cache.transient_items:
                count = 1 if item.size is None else item.size
                j = starts.get(id(item.state))
                if not (item.force_steady or item.variable is not item.state or j is None):
                    value = np.ravel(np.asarray(item.state.value, dtype=float))
                    previous = np.ravel(np.asarray(item.state.previous, dtype=float))
                    rows.extend(range(row, row + count))
                    columns.extend(range(j, j + count))
                    shifts.extend(change / np.maximum(np.maximum(np.abs(value), np.abs(previous)), 1.0))
                row += count
        for i, item in enumerate(cache.transient_items if cache.wide is None else ()):
            if item.force_steady or item.variable is not item.state:
                continue
            j = position.get(id(item.state))
            if j is None:
                continue
            rows.append(i)
            columns.append(j)
        sizes = self._sizes_of(cache)
        if rows and cache.wide is None:
            if sizes is None:
                return None
            # The rows were made against other sizes: as they would be against those of now.
            now = sizes.at(x)
            by = np.ones(raw.shape[0])
            by[sizes.rows] = model.column_scale[sizes.columns] / now
            raw = sparse.diags(by) @ raw if is_sparse(raw) else raw * by[:, None]
            shifts = change / now
        if is_sparse(raw):
            jacobian = raw + sparse.csr_matrix((shifts, (rows, columns)), shape=raw.shape)
        else:
            jacobian = raw.copy()
            jacobian[rows, columns] += shifts
        step = (self._active_time, key)
        row_scale = model.row_scale if getattr(self, "_engine_scale_step", None) == step else None
        try:
            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                rescaled = JacobianModel.from_jacobian(jacobian, x, model.mask, dt, key, row_scale, sizes)
        except NewtonFailure:
            return None
        rescaled.raw = jacobian
        rescaled.mask = model.mask
        self.engine_statistics["rescales"] += 1
        self._engine_scale_step = step
        self._engine_jacobian = rescaled
        return rescaled

    def _engine_probe(self, cache, program, colored):
        """Jacobian probe that reruns only the blocks and rows a color group affects."""
        from fullflow.Engine.rows import RowSegments

        if len(colored) < 3:
            functions = program.probe_functions(colored[1].colors)
            colored = self._engine_colored = colored[:2] + (functions, [None])
        functions, layout = colored[2], colored[3]
        group_rows = colored[1].group_rows
        base = [None]

        def probe(trial, k):
            if k == 0:
                base[0] = r = self.residual(trial)
                return r
            self.work_statistics["residual_calls"] += 1
            try:
                # Time, step size and commands were set by the full evaluation of probe 0.
                functions[k](trial.tolist())
                if layout[0] is None:
                    layout[0] = RowSegments(cache, len(base[0]), self._active_dt)
                segments = layout[0].segments_for(group_rows[k])
                return layout[0].refresh(base[0], segments, self._active_dt)
            except Exception:
                # Error handling and penalties follow the full residual.
                self.work_statistics["residual_calls"] -= 1
                layout[0] = None
                return self.residual(trial)
        return probe

    def _quadratic_guess(self, cache, x0, dt, linear):
        """Three-level extrapolation; the linear guess when history is short or the result is unsafe."""
        older = self._older_step
        if older is None or older[0] is None or older[0].shape != x0.shape:
            return linear
        oldest, h2 = older
        h1 = self._accepted_step_dt
        if not (h1 > 0.0 and h2 > 0.0):
            return linear
        d1 = (x0 - self._previous_step_x) / h1
        d0 = (self._previous_step_x - oldest) / h2
        guess = x0 + dt * d1 + dt * (dt + h1) * (d1 - d0) / (h1 + h2)
        if not np.all(np.isfinite(guess)):
            return linear
        change = np.abs(guess - x0) / np.maximum(np.abs(x0), 1.0)
        if (float(np.max(change)) > 2.0 or np.any(guess < cache.lower_bound_array())
                or np.any(guess > cache.upper_bound_array())):
            return linear
        return guess

    def _short_step(self, options, rates, span):
        """``_engine_steps`` for a step shorter than the probe step ``span``.

        Backward differences are the rule. Rates measured over a probe step are used once
        Newton cannot solve the step with them, or before them where the step is too short
        for rates that feed back; see ``RateContext.long_step``. None hands the step to the
        general solver, which takes backward differences.
        """
        if self.measure_feedback is not None and rates.due():
            self.measure_feedback()
        for over in ((span, None) if rates.fed_back(options["dt"]) else (None, span)):
            rates.over = over
            diagnostics = self._engine_steps(options)
            if diagnostics is not None:
                if over is not None:
                    self.engine_statistics["long_rates"] += 1
                return diagnostics
        rates.over = None
        return None

    def _engine_steps(self, options):
        """``_engine_run_once``, again where the order of the components changed under it."""
        for _ in range(3):
            try:
                return self._engine_run_once(**options)
            except ScheduleChanged:
                self._engine_colored = None
        return None

    def check_code(self, *, dt, state_settings):
        """Compare the code at hand with Python at the point the network holds, where it was not compared yet.

        The rows are those of a step of ``dt`` that starts and ends here: the time stays
        what it is, and no command is taken that the network does not hold already. True,
        False, or None when there is no code, when it was compared before or when nothing
        can be told. The network is left as it was. See ``_rows_agree``.
        """
        from fullflow.Engine.runtime import compiled_program, refuse

        if not engine_enabled():
            return None
        cache = self._cache_getter()
        if not cache.iteration_variables:
            return None
        rates = self.network.__dict__.get("_rate_context")
        # What a step sets for itself and the next one sets anew: nothing follows this that would.
        told = [(component, component.__dict__.get("_transient_dt")) for component in cache.component_list]
        kept = (rates.h, rates.trial, rates.over) if rates is not None else None
        mine = {name: self.__dict__.get(name) for name in (
            "_active_time", "_active_dt", "_active_state_settings", "_active_cache", "_active_compiled",
            "_compiled_stale", "_compiled_last", "_last_debug_x", "_last_debug_residual", "_last_debug_error",
            "_last_valid_x", "_last_valid_residual")}
        proven = cache.__dict__.get("_schedule_proven")
        now = float(self.network.time.value)
        snapshot, held, compiled, attributes = None, (), None, None
        try:
            if rates is not None:
                rates.over = None
            cache.set_transient_context(dt=dt)
            compiled = compiled_program(cache, state_settings.max_passes, state_settings.tolerance, dt)
            if compiled is None or compared(compiled):
                return None
            snapshot = cache.snapshot_mutable_states()
            # What the components keep in plain attributes, as the values they last worked out and
            # what they remember from one evaluation to the next: Python changes it as it evaluates.
            attributes = captured(self.network, lookups=False)
            self._active_time, self._active_dt = now, float(dt)
            self._active_state_settings, self._active_cache = state_settings, cache
            # The States that no evaluation gives a value keep the objects they hold.
            held = held_objects(cache, compiled)
            compiled.asked = compiled.__dict__.get("asked", 0) + 1
            verdict = self._rows_agree(cache, compiled, cache.iteration_value_array())
            if verdict is not None:
                compiled.agrees = verdict
            return verdict
        finally:
            if snapshot is not None:
                cache.clear_sequence_command_pending()
                restore_states(cache, snapshot)
                give_back(held)
            if attributes is not None:
                put_back(attributes)
            self.network.time.value = now
            for component, size in told:
                if size is not None:
                    component._transient_dt = size
            if kept is not None:
                rates.h, rates.trial, rates.over = kept
            self.__dict__.update(mine)
            if proven is None:
                cache.__dict__.pop("_schedule_proven", None)
            else:
                cache._schedule_proven = proven
            if compiled is not None and compiled.__dict__.get("agrees") is False:
                refuse(cache, compiled)

    def _rows_agree(self, cache, compiled, x0):
        """Whether ``compiled`` gives the rows Python gives for the step at hand; None when that cannot be told.

        The rows are compared at ``x0`` and at a point a little way off. They differ by how
        numbers are rounded, which is little against the terms a row is made of. How large
        those are is asked of Python alone: by how far its rows change between the two
        points, each unknown moved by another amount so that the terms do not cancel in it.
        Each of the two takes the point a little way off first, so that neither meets what
        an evaluation before the step left behind, as the result that a ``Lookup`` keeps
        for inputs it has seen. Python is asked for its rows at both points once more at
        the end. A model whose rows are not the same the second time keeps something from
        one evaluation to the next, and its code is not held to rows that Python does not
        repeat itself. The last evaluation is at ``x0``: what a component keeps for the
        point it evaluated last, as an object of a package that it updates, is for the
        point the network holds.
        """
        lower, upper = cache.lower_bound_array(), cache.upper_bound_array()
        x0 = np.array(x0, dtype=float)
        step = MOVED * np.maximum(np.abs(x0), 1.0) * (0.5 + (0.6180339887498949 * np.arange(1, len(x0) + 1)) % 1.0)
        x1 = x0 + step
        over = x1 > upper
        x1[over] = x0[over] - step[over]
        if np.any(x1 < lower):
            return None
        work, engine = dict(self.work_statistics), dict(self.engine_statistics)
        try:
            code = [compiled.residual(x) for x in (x1, x0)]
            if code[0] is None or code[1] is None:
                return None
            python = [np.asarray(self.residual(x), dtype=float) for x in (x1, x0, x1, x0)]
            if self._last_debug_error is not None:
                return None
        except Exception:
            return None
        finally:
            # The solver's own work is counted, not this.
            self.work_statistics.update(work)
            self.engine_statistics.update(engine)
            self._last_debug_error = None
            # Python evaluated the last point: the code starts again from its values.
            self._compiled_stale = True
        if any(rows.shape != python[0].shape or not np.all(np.isfinite(rows)) for rows in python):
            return None
        if any(np.shape(rows) != python[0].shape for rows in code):
            return False
        size = np.abs(python[1] - python[0]) / MOVED + np.maximum(np.abs(python[0]), np.abs(python[1]))
        allowed = AGREE * np.maximum(size, np.finfo(float).tiny)
        if np.any(np.abs(python[2] - python[0]) > allowed) or np.any(np.abs(python[3] - python[1]) > allowed):
            return None
        return bool(np.all(np.abs(code[0] - python[0]) <= allowed) and np.all(np.abs(code[1] - python[1]) <= allowed))

    def _engine_run_once(self, *, t_new, dt, least_squares_settings, state_settings, commit, trial_guess,
                         ahead=False, fine=None, single=False, pointed=False, still=False):
        """Modified Newton on the scheduled residual; None hands the step to the general solver.

        ``single`` takes the step as the compiled code takes one by itself; see ``run_once``.
        ``pointed`` takes it only where the last steps point somewhere to start it from, and
        ``still`` takes it from the point the network holds, by a bold solve of ``newton_solve``.
        """
        from fullflow.Engine.newton import CLOSER, SINGLE_ITERATIONS, NewtonFailure, NewtonStalled, newton_solve
        from fullflow.Engine.runtime import compiled_program

        least_squares_settings.validate()
        state_settings.validate()
        self._active_time = float(t_new)
        self._active_dt = float(dt)
        self._active_state_settings = state_settings
        self._pending_trial = None
        cache = self._cache_getter()
        if not cache.iteration_variables:
            return None
        accepted_snapshot = cache.snapshot_mutable_states()
        accepted_time = float(self.network.time.value)
        started = time.perf_counter()
        handed_over = False
        tried, handed = False, 0
        try:
            for again in (False, True):
                self.network.time.value = t_new
                if hasattr(cache, "configure_sensor_balances"):
                    cache.configure_sensor_balances(t_new, stop_on_missing=True)
                cache.set_transient_context(dt=dt)
                cache.apply_sequence_commands(t_new)
                self._active_cache = cache
                self._last_valid_x = None
                self._last_valid_residual = None
                x0 = cache.iteration_value_array()
                residual_count = len(cache.transient_items)
                handed = self.engine_statistics["python_points"]
                if self._rest:
                    # The rows handed their points to Python at the last steps; see ``TRIES``.
                    if not again:
                        self._rest -= 1
                    self._active_compiled = None
                else:
                    self._active_compiled = compiled_program(
                        cache, state_settings.max_passes, state_settings.tolerance, dt)
                tried = self._active_compiled is not None
                if again or not tried or compared(self._active_compiled):
                    break
                # Code that has given no step yet in this process, as code made for this step is.
                # It is compared with Python where the step starts: what was set for the step
                # is taken back, and set again afterwards.
                cache.clear_sequence_command_pending()
                _commands_back(accepted_snapshot)
                self.network.time.value = accepted_time
                self.check_code(dt=dt, state_settings=state_settings)
                self._active_time, self._active_dt = float(t_new), float(dt)
                self._active_state_settings = state_settings
            self._compiled_stale = False
            self._compiled_last = False
            if tried and not compared(self._active_compiled):
                # Other code again than the code that was just compared: Python takes this step.
                self._active_compiled = None
                tried = False
            if self._active_compiled is not None:
                self._reads_step(self._active_compiled)
            guess = None
            if trial_guess is not None:
                candidate = np.asarray(trial_guess, dtype=float)
                if (candidate.shape == x0.shape and np.all(np.isfinite(candidate))
                        and np.all(candidate >= cache.lower_bound_array())
                        and np.all(candidate <= cache.upper_bound_array())):
                    guess = candidate
            # Quasi-steady sweeps (every row forced steady) start from the accepted
            # point, which is kept when it already meets the tolerance.
            sweep = all(item.force_steady for item in cache.transient_items)
            if guess is None and self._accepted_residual_count is not None and not sweep and not single:
                guess = self._predict_initial_guess(cache, x0, accepted_time, dt,
                                                    self._accepted_residual_count)
                if guess is not None:
                    guess = self._quadratic_guess(cache, x0, dt, guess)
            if pointed and guess is None:
                # The last steps point nowhere: the caller takes the step another way.
                cache.clear_sequence_command_pending()
                restore_states(cache, accepted_snapshot)
                self.network.time.value = accepted_time
                handed_over = True
                return None
            start = x0 if guess is None or still else guess
            lower, upper = cache.lower_bound_array(), cache.upper_bound_array()
            self.work_statistics["implicit_step_calls"] += 1
            points = []
            calls = [0]

            def fun(xv):
                calls[0] += 1
                if len(points) < 2:
                    points.append(np.array(xv, dtype=float))
                else:
                    points[1] = np.array(xv, dtype=float)
                return self._compiled_residual(xv)

            if single:
                # One evaluation for each unknown, as ``lane.matrix_cost`` counts it.
                rebuild_cost = len(x0)
            elif self._active_compiled is not None:
                rebuild_cost = self._active_compiled.jacobian_cost
            elif self._engine_colored:
                rebuild_cost = len(self._engine_colored[1].colors)
            else:
                rebuild_cost = len(x0)
            began_with = []
            out_of_date = False

            def model_getter(xv, rv, force):
                made = self._engine_model(cache, xv, rv, force, dt)
                if not began_with:
                    # Whether the solve begins with a matrix that was made at another point.
                    began_with.append(not made[1])
                return made

            def solve():
                # What the step is held to is settled once its rows were evaluated: only then is
                # it known whether they read a rate taken over the step.
                rows = fun(start)
                rtol = least_squares_settings.rtol
                return newton_solve(
                    fun, start, rtol=rtol, lower=lower, upper=upper, r_start=rows,
                    model_getter=model_getter, rebuild_cost=rebuild_cost,
                    max_iterations=SINGLE_ITERATIONS if single else 12,
                    start_rtol=self.start_rtol(cache, dt, rtol),
                    fine=self.fine(cache, dt, rtol, x0, ahead) if fine is None else fine,
                    sizes=self._sizes_of(cache), bold=still,
                )

            try:
                try:
                    if still:
                        self._engine_jacobian = None
                        self.closer = CLOSER
                    x, r, iterations, builds = solve()
                except NewtonFailure:
                    if still or not began_with or not began_with[0]:
                        raise
                    # That matrix led the solve away from the solution: it begins again at its
                    # start with a matrix made there, as the compiled attempt does.
                    self._engine_jacobian = None
                    x, r, iterations, builds = solve()
                finally:
                    self.closer = 1.0
                if self._last_debug_error is not None:
                    raise NewtonFailure("accepted point came from an invalid evaluation")
                if self._compiled_last:
                    if not self._active_compiled.store():
                        out_of_date = True
                        raise NewtonFailure("a value compiled as fixed changed during the step")
                    # The compiled schedule was checked for every branch when it was built.
                    cache._schedule_proven = True
            except NewtonFailure as failure:
                self.last_newton_failure = str(failure)
                self._engine_jacobian = None
                changed = retrace(cache, points)
                cache.clear_sequence_command_pending()
                restore_states(cache, accepted_snapshot)
                self.network.time.value = accepted_time
                handed_over = True
                if changed:
                    self.engine_statistics["fallbacks"] += 1
                    raise ScheduleChanged("component dependencies changed during Newton")
                if out_of_date:
                    # The step was solved, on code that the model has outgrown while it ran. It is
                    # taken again from its start: the code made in its place takes it as the
                    # code before would have, where the general solver would end elsewhere in
                    # the last digits.
                    raise ScheduleChanged("a value compiled as fixed changed during the step")
                self.engine_statistics["fallbacks"] += 1
                self.stalled = isinstance(failure, NewtonStalled)
                return None
            self.work_statistics["newton_attempts"] += 1
            self._active_equation_scaling = EquationScaling(
                np.ones(len(r), dtype=bool), self._engine_jacobian.row_scale)
            self._finish_trial(cache, x0, t_new, dt, len(r), commit=commit)
            scaled = self._active_equation_scaling.residual(r)
            sol = Solution(
                x=np.array(x, dtype=float), fun=scaled, success=True, status=1,
                message="Newton converged.", nfev=calls[0], njev=builds, nit=iterations,
                cost=0.5 * float(np.dot(scaled, scaled)), optimality=0.0,
                active_mask=np.zeros(len(x), dtype=int),
            )
            return self._make_diagnostics(
                time=t_new, dt=dt, x0=start, sol=sol, residual=r,
                elapsed_time=time.perf_counter() - started,
            )
        except Exception:
            self._pending_trial = None
            self._engine_jacobian = None
            cache.clear_sequence_command_pending()
            restore_states(cache, accepted_snapshot)
            self.network.time.value = accepted_time
            raise
        finally:
            if handed_over or commit or self._pending_trial is None:
                cache.clear_sequence_command_pending()
            if tried:
                self._handed = self._handed + 1 if self.engine_statistics["python_points"] > handed else 0
                self._rest = rest_after(self._handed)
            self._active_cache = None
            self._active_compiled = None
            self._active_equation_scaling = None
            cache.__dict__.pop("_schedule_proven", None)

    def _least_squares_kwargs(
        self, cache, x0: np.ndarray, settings: LeastSquaresSettings,
    ) -> dict[str, Any]:
        """Construct the original scipy.optimize.least_squares arguments."""
        kwargs: dict[str, Any] = {
            "fun": (lambda x: self._active_equation_scaling.residual(self.residual(x)))
                   if self._active_equation_scaling is not None else self.residual,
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
            cache.lower_bound_array(),
            cache.upper_bound_array(),
            cache.keep_feasible_array(),
        )
        return kwargs

    def _check_residual_vector(
        self, *, residual: np.ndarray, success: bool, message: str,
        settings: LeastSquaresSettings, cache, t_new: float, dt: float,
    ) -> None:
        """Preserve the existing residual tolerance and failure diagnostics."""
        final_residual = np.array(residual, dtype=float)
        scaled_max = self._residual_norm(final_residual)
        if scaled_max <= settings.rtol:
            return
        self.general_left = scaled_max

        error = TransientStepError(f"A step to t = {t_new:.9g} could not be solved.")
        error._attempt = (cache, dict(
            point=[(state, state.value) for state in cache.iteration_variables],
            residual=final_residual, time=t_new, dt=dt,
            references=tuple(item.state.previous for item in cache.transient_items),
        ))
        raise error
