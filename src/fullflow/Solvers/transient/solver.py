"""Public transient solver entry point."""

from __future__ import annotations

from typing import Any
import math
import time
from contextlib import contextmanager
import warnings

import numpy as np

from rich.console import Console

from fullflow.Solvers import clock as _clock
from fullflow.Solvers import origin
from fullflow.Engine import interrupts, runtime
from fullflow.Engine.newton import DENSE_LIMIT
from fullflow.Solvers import said
from fullflow.Solvers.balance_filtering import normalize_ignore_balances
from fullflow.Solvers.steady_state.settings import LeastSquaresSettings, StateEvaluationSettings
from fullflow.Exceptions import DerivativeError, FullFlowStateError, SensorDataStop, TransientStepError
from fullflow.Exports.HDF5 import Columns, run_group_path

from .diagnostics import TransientPrinter
from .evaluation import TransientStateEvaluator
from .operations import StepDiagnostics, TransientStepSolve, compared
from fullflow.Solvers.results import DeferredList
from fullflow.Solvers.stored import stored_values
from fullflow.Solvers.state_copy import copy_state_value
from .results import TransientHistory, DiagnosticSummary
from .runtime import TransientRuntimeCache
from .settings import TransientSettings
from .events import SequenceSwitches, rate_readers, shortest_step

# How many times longer than the step asked for ``Transient._guess_from_longer`` tries a step, at most.
_LONGER = 1024


def _numbers_at_start(cache):
    """Stop before a solve whose unknowns do not all start at a number."""
    if not np.all(np.isfinite(cache.iteration_value_array())):
        from fullflow.Solvers.check import unfinished_start

        raise FullFlowStateError(unfinished_start(
            cache.iteration_variables, cache.iteration_labels, cache.iteration_values()))


# The unknowns from which the steps behind one that only shorter steps could take are Newton's
# first; see ``Transient._advance``. Least squares of a smaller model costs little.
NEWTON_FIRST = 40

class _StartingPoint:
    """What a failed initialization puts back, for a network whose layout the solver already knows.

    It holds what ``Network.snapshot()`` holds of the values, without walking the
    network again to find them.
    """

    def __init__(self, network, cache):
        from fullflow.Solvers.linearization.checkpoints import OperatingCheckpoint, _copy

        self.network = network
        self.operating_point = OperatingCheckpoint(network, cache, capture_signature=False)
        states = self.operating_point.states.states
        self.expressions = [(state, state._expr) for state in states if hasattr(state, "_expr")]
        self.state_configuration = {state: (expression,) for state, expression in self.expressions}
        self.sensor_events = _copy(network.sensor_event_list)

    def restore(self):
        from fullflow.Solvers.linearization.checkpoints import _copy

        network = self.network
        for state, expression in self.expressions:
            state._expr = expression
        self.operating_point.restore()
        network.sensor_event_list = _copy(self.sensor_events)
        rates = network.__dict__.get("_rate_context")
        if rates is not None:
            rates.invalidate()


def _attempted(error):
    """Whether an error, or one that it came from, holds the attempt that a failed solve explains."""
    while error is not None:
        if getattr(error, "_attempt", None) is not None:
            return True
        error = error.__cause__
    return False


def _allowed_error(adaptive):
    """The share of each value that the error of a step may be; None for steps of ``dt``."""
    if adaptive is None or adaptive is False:
        return None
    share = 1.0e-3 if adaptive is True else float(adaptive)
    if not 0.0 < share < 1.0:
        raise ValueError("adaptive must be True, False or a fraction between 0 and 1, such as 1e-6.")
    return share


class Transient:
    """Backward-Euler transient solver for FullFlow networks."""

    def __init__(self, network) -> None:
        self.network = network
        self.console = Console()
        self._runtime_cache: TransientRuntimeCache | None = None
        self._ignore_balances = None
        self._force_steady = None
        self._force_steady_exceptions = None
        self._linearization_source = None
        self.evaluator = TransientStateEvaluator(self._cache)
        self.step_solver = TransientStepSolve(
            network,
            self._cache,
            self.evaluator,
        )
        self.printer = TransientPrinter(network, self._cache, self.console)
        self.history = TransientHistory()
        self.step_diagnostics: list[StepDiagnostics] = DeferredList()
        self.event_records: list[dict[str, Any]] = []
        self.event_probes = 0
        self.work_statistics = {}
        self._last_result = None
        self._run_metadata = None
        self._output_path = "transient"
        self._consistent_initialization = False
        self._given_start = {}
        self._rate_dt = 1e-2  # nominal step for initial rates before any solve
        self._consistency_structure = None

    def linearize(
        self, inputs=None, outputs=None, filename=None, *, times=None,
        verbose=False,
    ):
        """Linearize the latest accepted point or selected saved times."""
        from fullflow.Solvers.linearization.solver import linearize
        return linearize(
            self, inputs=inputs, outputs=outputs, filename=filename, times=times,
            verbose=verbose,
        )

    def run(self, *args: Any, **kwargs: Any):
        raise AttributeError("Transient.run() is Transient.solve() now.")

    def __call__(self, *args: Any, **kwargs: Any):
        raise TypeError("Transient(network)() is Transient(network).solve() now.")

    def _refresh_runtime_cache(self) -> TransientRuntimeCache:
        """Force a fresh transient runtime view of the current network."""
        self._runtime_cache = TransientRuntimeCache(
            self.network,
            ignore_balances=self._ignore_balances,
            force_steady=self._force_steady,
            force_steady_exceptions=self._force_steady_exceptions,
        )
        return self._runtime_cache

    def _cache(self) -> TransientRuntimeCache:
        """Return a current runtime cache, refreshing if the network changed."""
        if self._runtime_cache is None:
            return self._refresh_runtime_cache()
        return self._runtime_cache.ensure_current()

    def _collect_sequence_breakpoints(self) -> tuple[float, ...]:
        """Return known tabular Sequence and command-trace times."""
        breakpoints: set[float] = set()

        for component in self.network.component_list:
            if getattr(component, "_table_sequence", False):
                times = getattr(component, "times", None)
                if times is not None:
                    try:
                        if hasattr(times, "is_assigned") and not times.is_assigned:
                            time_values = ()
                        else:
                            time_values = times.value if hasattr(times, "value") else times
                    except Exception:
                        time_values = ()

                    try:
                        for time_value in time_values:
                            breakpoint_time = float(time_value)
                            if math.isfinite(breakpoint_time):
                                breakpoints.add(breakpoint_time)
                    except (TypeError, ValueError):
                        pass

            _command_breakpoints = getattr(type(component), "_command_breakpoints", None)
            if callable(_command_breakpoints):
                try:
                    for time_value in _command_breakpoints(component):
                        breakpoint_time = float(time_value)
                        if math.isfinite(breakpoint_time):
                            breakpoints.add(breakpoint_time)
                except Exception:
                    continue

        return tuple(sorted(breakpoints))

    def _ended_by_an_abort(self) -> bool:
        """Whether this run goes on from where an abort of a Sequence ended the last one."""
        return self.network._goes_on() and any(
            entry.has_aborted for sequence in self.network._sequence_components()
            for entry in getattr(sequence, "_abort_entries", ()))

    def _commands_of_a_step(self):
        """(Sequence, its command) for each Sequence that gives a command once for each step, as the network holds them."""
        return [(sequence, copy_state_value(sequence.target.value))
                for sequence in self.network._sequence_components()
                if getattr(sequence, "_function_sequence", False) and sequence._has_primary_sequence
                and not (sequence._event_enabled or sequence._sample_enabled or sequence._continuous_feedback)
                and sequence.target.is_assigned]

    def _commands_back(self, kept, cache, state_settings) -> None:
        """Put back the commands ``kept`` that the run which an abort ended left, and what follows from them.

        A run that goes on from there ends at once. It takes no step, but its start made the
        commands of one, from what the last step left: a command once a step that reads a rate
        was another than the one the run ended with, and what was worked out with it met no
        balance, as no step solved it. Only those commands are put back, and the network is
        worked out with them once more: what was changed by hand since the run ended counts,
        and so does what a Sequence with ``event=True`` asks for at the start.
        """
        moved = [(sequence, value) for sequence, value in kept
                 if not np.array_equal(sequence.target.value, value)]
        if not moved:
            return
        held = [(sequence, sequence._step_held) for sequence, _ in moved]
        try:
            for sequence, value in moved:
                sequence.target.value = value
                sequence._store_target_previous()
                # Held as it is while the network is worked out: no command of a step is made.
                sequence._step_held = True
            cache.set_transient_context(dt=0.0)
            cache.apply_sequence_commands(float(self.network.time.value))
            self.evaluator.run(max_passes=state_settings.max_passes, tolerance=state_settings.tolerance, cache=cache)
            cache.store_previous_values()
        finally:
            for sequence, was in held:
                sequence._step_held = was
            cache.clear_sequence_command_pending()

    def _stopped_at(self, cache) -> None:
        """An abort found after the point it stops the run at was recorded is part of that point."""
        self._linearization_issue = "An event or operating mode changed at this timestep."
        self.history.amend(self.network, cache, self._linearization_issue)

    def _pick_timestep(
        self,
        dt: float,
        t_final: float,
        sequence_breakpoints: tuple[float, ...] = (),
        shortest: float = 0.0,
    ) -> float:
        """Return the next timestep, shortened at final time or sequence breakpoints.

        A step that would leave less than ``shortest`` before ``t_final`` ends there.
        """
        current_time = float(self.network.time.value)
        target_time = min(current_time + dt, t_final)

        tolerance = 1.0e-12 * max(1.0, abs(current_time), abs(target_time))
        if tolerance < t_final - target_time <= shortest:
            target_time = t_final

        for breakpoint_time in sequence_breakpoints:
            if breakpoint_time <= current_time + tolerance:
                continue

            if breakpoint_time > target_time + tolerance:
                break

            target_time = min(breakpoint_time, t_final)
            break

        return target_time - current_time

    @staticmethod
    def _validate_timestep(dt: float) -> float:
        """Return ``dt`` as a positive float."""
        if isinstance(dt, str):
            raise ValueError(
                "dt must be a positive number; FullFlow does not choose "
                "the timestep automatically."
            )

        dt = float(dt)
        if not math.isfinite(dt) or dt <= 0.0:
            raise ValueError(f"dt must be finite and positive. Got {dt}")

        return dt

    @staticmethod
    def _diagnostic_rows(diagnostics_list: list[StepDiagnostics]) -> list[dict[str, Any]]:
        """Convert accepted-step diagnostics to HDF5-friendly row dictionaries."""
        rows: list[dict[str, Any]] = []

        for index, diagnostics in enumerate(diagnostics_list, start=1):
            sol = diagnostics.sol
            rows.append(
                {
                    "step": index,
                    "time": diagnostics.time,
                    "dt": diagnostics.dt,
                    "max_abs_residual": diagnostics.max_residual,
                    "rms_residual": diagnostics.rms_residual,
                    "solve_time_s": diagnostics.elapsed_time,
                    "success": True if sol is None else bool(getattr(sol, "success", False)),
                    "status": None if sol is None else getattr(sol, "status", None),
                    "message": "No nonlinear solve" if sol is None else str(getattr(sol, "message", "")),
                    "function_evaluations": 0 if sol is None else getattr(sol, "nfev", None),
                    "jacobian_evaluations": 0 if sol is None else getattr(sol, "njev", None),
                    "cost": 0.0 if sol is None else getattr(sol, "cost", None),
                    "optimality": 0.0 if sol is None else getattr(sol, "optimality", None),
                    "variable_count": len(diagnostics.x0),
                    "residual_count": len(diagnostics.residual),
                    "retries": diagnostics.retries,
                }
            )

        return rows

    @classmethod
    def _diagnostic_columns(cls, diagnostics_list) -> Columns:
        """``_diagnostic_rows`` a column at a time: the steps of compiled code are kept as columns, and written as columns."""
        columns: dict[str, list] = {}
        count = 0
        segments = getattr(diagnostics_list, "segments", None)
        for part in (segments() if segments is not None else [list(diagnostics_list)]):
            if isinstance(part, list):
                rows = cls._diagnostic_rows(part)
                found = {name: [row[name] for row in rows] for name in rows[0]} if rows else {}
                size = len(rows)
            else:
                found = part.columns()
                size = len(found["time"])
            for name, values in found.items():
                if name != "step":
                    columns.setdefault(name, []).extend(values)
            count += size
        table = Columns(rows=count)
        if count:
            table["step"] = list(range(1, count + 1))
            table.update(columns)
        return table

    def solve(
        self,
        dt: float,
        t_final: float,
        filename: str | None = None,
        history: str = "full",
        verbose: bool = False,
        statistics: bool = False,
        rtol: float = 1e-8,
        ignore_balances=None,
        group: str | None = None,
        adaptive: bool | float = False,
        store: dict | None = None,
        compile: bool = True,
    ):
        """Advance the network from its current time to ``t_final``.

        With ``adaptive=True``, FullFlow chooses its own steps and keeps the
        estimated error of each one below a tenth of a percent of each value.
        A number, such as ``adaptive=1e-6``, is the fraction to keep it below
        instead: smaller is closer. ``dt`` then sets only how often results are
        kept and commands held through a step are updated.

        With ``history="minimal"``, only the values named in ``store`` are kept,
        each in the group it is given there.

        With ``compile=False``, every evaluation runs in Python, so that a
        breakpoint or a ``print`` in a component is reached each time. The
        default leaves it to FullFlow to decide when compiled code pays.

        A solve that starts where the last one ended goes on as one run would:
        its Sensors and Sequences remember what they saw and did.
        """
        began = float(self.network.time.value)
        with runtime.in_python(not compile), self._without_code(not compile):
            return self._solve_once(
                dt=dt,
                t_final=t_final,
                filename=filename,
                group_path=run_group_path("transient", group=group),
                history=history,
                verbose=verbose,
                statistics=statistics,
                rtol=rtol,
                ignore_balances=normalize_ignore_balances(ignore_balances),
                force_steady=None,
                force_steady_exceptions=None,
                metadata={"solve_type": "transient"},
                accuracy=_allowed_error(adaptive),
                store=store,
            )

    @contextmanager
    def _without_code(self, held):
        """With ``held``, the code that earlier solves made is set aside while this one runs in Python.

        A solve that goes on with the cache of the one before would otherwise find that
        code there and take its steps on it. The code is put back for the next solve.
        """
        cache = self._runtime_cache if held else None
        if cache is None:
            yield
            return
        from fullflow.Solvers.runtime_metadata import _COMPILED

        aside = {name: cache.__dict__.pop(name) for name in _COMPILED if name in cache.__dict__}
        try:
            yield
        finally:
            if self._runtime_cache is cache:
                # What the solve in Python made in their place, as for another solver, gives way.
                cache.__dict__.update(aside)

    def initialize(
        self, *, verbose: bool = False, statistics: bool = False,
        rtol=1e-8, ignore_balances=None,
    ) -> None:
        """Resolve initial algebraic equations without integrating in time."""
        settings = LeastSquaresSettings(rtol=rtol)
        state_settings = StateEvaluationSettings(max_passes=50, tolerance=1e-10)
        settings.validate()
        state_settings.validate()
        ignore_balances = normalize_ignore_balances(ignore_balances)
        started = time.perf_counter()
        if statistics:
            self.console.print("Transient initialization started.")
        from fullflow.Solvers import rates
        from fullflow.System.Components.Maps import follow_groups

        follow_groups(self.network)
        self._take_targets()
        if self._runtime_cache is not None:
            from fullflow.Engine.runtime import check_compiled_again

            check_compiled_again(self._runtime_cache)
        # Initial rates use the last solve's step, or a default when there is none.
        context = rates.prepare(self.network, self._runtime_cache, self._rate_dt)
        self._given = rate_readers(self.network)
        self.step_solver.nominal_dt = self._rate_dt
        try:
            switches, reused = self._initialize_consistent(
                settings, state_settings, ignore_balances, statistics=statistics,
            )
            self._consistent_initialization = True
            context.configure(self._cache())
            context.adopt()
            if context.nodes:
                self._initialize_rates(context, self._cache(), switches, settings, state_settings)
                self._read_again(context, self._cache(), switches, settings, state_settings)
        except Exception as error:
            from fullflow.Solvers.check import explain_failure

            explain_failure(error)
            raise
        finally:
            from fullflow.Engine.runtime import forget_sources, stop_sharing

            # The caller may change an array in place before the solve: nothing stays shared.
            stop_sharing(self._runtime_cache)
            rates.finish(self.network)
            forget_sources()
        elapsed = time.perf_counter() - started
        self._consistent_initialization = True
        self._last_result = None
        self._linearization_source = None

        if statistics:
            self.console.print(
                f"Transient initialization accepted: t={float(self.network.time.value):.9g}, "
                f"largest scaled error={switches.consistency.max_scaled_residual:.3e}, "
                f"elapsed={elapsed:.3f} s"
            )
        if verbose:
            self.printer.print_initialization_summary(
                switches.consistency, settings, elapsed, reused,
            )
            self.printer.print_network_solution()

    def _take_targets(self):
        """The targets of the Sequences that make values jump, as the run is given them; see ``SequenceSwitches.initialize``."""
        self._targets_given = {id(component): component.target.value for component in self.network.component_list
                               if getattr(component, "_jumps", ()) and component._event_enabled}

    def _initialize_consistent(self, settings, state_settings, ignore_balances, *, statistics=False, left=None,
                               steps=False):
        cache = self._runtime_cache
        current = (cache is not None and cache.is_current() and cache.ignore_balances == ignore_balances
                   and cache.force_steady is None)
        if current and cache.__dict__.get("_checkpoint_state_version") == self.network._version:
            entry = cache.__dict__.get("_compiled_transient")
            if entry is not None and entry[1] is not None:
                # Arrays that nothing changes are shared from here on, so that the point to
                # return to holds them without copying them.
                from fullflow.Engine.runtime import _share_fixed_arrays

                _share_fixed_arrays(cache, entry[1])
            snapshot = _StartingPoint(self.network, cache)
        elif current:
            # What a snapshot of the network holds, with the States that the solver knows of: the
            # network is looked through for them once for a layout, as for any checkpoint.
            from fullflow.System.Network import _NetworkSnapshot

            snapshot = _NetworkSnapshot(self.network, cache)
        else:
            snapshot = self.network.snapshot()
        try:
            self._ignore_balances = ignore_balances
            self._force_steady = self._force_steady_exceptions = None
            cache = self._runtime_cache
            reused = (cache is not None and cache.ignore_balances == ignore_balances
                      and cache.force_steady is None and cache.prepare_reused_run())
            if not reused:
                cache = self._refresh_runtime_cache()
            switches = SequenceSwitches(self)
            if statistics:
                switches.consistency.progress = self.printer.print_initialization_progress
            # The Sequences take their first commands from the start once it is solved.
            switches.initialize(held=True)
            # Compiled steps made for this layout evaluate the network themselves.
            found = cache.__dict__.get("_plain_steps") if reused and not statistics else None
            entry = cache.__dict__.get("_compiled_transient") if found is not None else None
            quick = (entry is not None and found[0] is entry[1] and found[1] is not None
                     and found[1].special is not None)
            self.step_solver.initialize(state_settings, store_history=False, evaluate=not quick)
            cache = self._cache()
            t = float(self.network.time.value)
            if not math.isfinite(t):
                raise ValueError("network.time must be finite.")
            cache.configure_sensor_balances(t)
            # The unknowns as the start was given, before anything is made consistent.
            self._given_start = {id(state): value for state, value
                                 in zip(cache.iteration_variables, cache.iteration_values())}
            _numbers_at_start(cache)
            original_values = snapshot.operating_point.states.values
            # Integrated States that are their own unknowns keep the values they came with.
            pinned = {
                index: float(original_values[item.state][0]) if item.size is None
                else np.array(original_values[item.state][0], dtype=float)
                for index, item in enumerate(cache.transient_items)
                if not item.force_steady and item.variable is item.state
                and item.state in original_values and original_values[item.state][0] is not None
                and snapshot.state_configuration.get(item.state, (None,))[0] is None
            }
            # With ``left`` steps to come, this is where a solve that will be long gets its code.
            self._begin(cache, switches, state_settings, left, at_once=steps and not statistics)
            special = self._single_steps(cache, switches, state_settings) if not statistics else None
            started = special is not None and special.initialize(t, settings.rtol, pinned)
            if quick and not started and special is not None and special.unfit:
                # The model's own code may put back what the code was made for, as it does after
                # a restore: Python evaluates the network once, and the code is asked again.
                try:
                    self.evaluator.run(max_passes=state_settings.max_passes,
                                       tolerance=state_settings.tolerance, cache=cache)
                except Exception:
                    pass
                else:
                    started = special.initialize(t, settings.rtol, pinned)
            if not started and special is not None and special.unfit:
                # An input has a new value: code made for it starts the solve instead.
                special = self._single_steps(cache, switches, state_settings, changed=True)
                started = special is not None and special.initialize(t, settings.rtol, pinned)
            if not started:
                self.evaluator.run(max_passes=state_settings.max_passes,
                                   tolerance=state_settings.tolerance, cache=cache)
                references = switches.consistency.references(cache)
                references = tuple(pinned.get(index, reference) for index, reference in enumerate(references))
                switches.consistency.solve(cache, t, settings, state_settings, references)
                for _ in range(32):
                    pending = switches._requests(t)
                    if not pending:
                        break
                    switches._accept_switches(pending, t, t, settings, state_settings, references)
                else:
                    raise TransientStepError("Initial discrete commands did not settle.")
                cache.clear_previous_values()
                cache.store_previous_values()
            if not (steps and self.network._goes_on()):
                # A new run: what the Sensors saw and the Sequences did belongs to another.
                # ``initialize()`` always starts one.
                self.network._reset_sensor_events()
                self.network._reset_sequence_aborts()
                self.network._initialize_sensor_conditions(t)
            else:
                # An abort that ended the run before ends this one as it did.
                self.network._reset_sequence_aborts(commands=False)
            for component in cache.component_list:
                if getattr(component, "_sample_enabled", False):
                    component._initialize_sampling(t)
            return switches, reused
        except Exception:
            if isinstance(snapshot, _StartingPoint):
                snapshot.restore()
            else:
                self.network.restore(snapshot)
            self._runtime_cache = None
            self.step_solver.discard_trial()
            self.step_solver.invalidate_equation_scales()
            raise

    def _initialize_rates(self, context, cache, switches, settings, state_settings):
        """Rates at the initial point: from probe steps, or worked out from the model."""
        from fullflow.Solvers import rates

        context.configure(cache)
        context.adopt()
        context.restart()
        t = float(self.network.time.value)
        consistent = self._consistent_initialization and self._force_steady is None
        special = self._single_steps(cache, switches) if consistent else None
        if special is not None and special.initialize_rates(t, settings.rtol):
            return

        def resolve():
            cache.set_transient_context(dt=0.0)
            if consistent:
                references = self._start_references(cache, switches, state_settings)
                known, hold = context.known, context.hold
                switches.consistency.solve(cache, t, settings, state_settings, references, again=True)
                # Same point: the rates being resolved still apply to its history.
                context.known, context.hold = known, hold
                cache.clear_previous_values()
                cache.store_previous_values()
            else:
                self.evaluator.run(max_passes=state_settings.max_passes,
                                   tolerance=state_settings.tolerance, cache=cache)
                cache.replace_previous_values()

        def probe():
            point = cache.iteration_value_array()
            stored = dict(context.history), dict(context.known), dict(context.hold)
            try:
                rates.initialize(context, self, settings, state_settings, resolve)
            except DerivativeError:
                if (not switches.probe_passes_end(context, t) or switches.t_final - t <= switches.shortest
                        or not np.array_equal(point, cache.iteration_value_array())):
                    raise
                # The run ends before the probe steps of its start do, and the model has nothing
                # past its end, as a schedule that ends with it does not: they end with the run, as
                # those after a switch near its end; see ``rates.probe_step``.
                context.history, context.known, context.hold = stored
                rates.initialize(context, self, settings, state_settings, resolve, end=switches.t_final)
            if context.nested:
                # The rate of a quantity that moves with a rate is not right from steps ahead.
                switches._onward(t, (), state_settings, dict(context.known), resolve, start=True)

        consistency = switches.consistency
        consistency.let_go = None
        if not (consistent and consistency._keeps()):
            probe()
            return
        from fullflow.Solvers.linearization.checkpoints import OperatingCheckpoint

        before = OperatingCheckpoint(self.network, cache, capture_signature=False)
        stored = (dict(context.history), dict(context.known), dict(context.hold), context.h, context.trial,
                  context.over)
        try:
            probe()
        except DerivativeError:
            if consistency.let_go is None:
                raise
            # An unknown that the first solve of the start kept was let go once the rates were
            # known, where its equation read none of them, and no rates could be found at the
            # point that gave: it was let go at the rates of the way there, which are not those
            # of the point. The start keeps what it kept before any rate was known.
            before.restore()
            cache.clear_sequence_command_pending()
            self.step_solver.discard_trial()
            (context.history, context.known, context.hold, context.h, context.trial,
             context.over) = stored
            consistency._kept, consistency.firm = consistency.let_go, True
            try:
                probe()
            finally:
                consistency.firm = False

    def _start_references(self, cache, switches, state_settings):
        """What the integrated States keep at the start, with the rates and commands of now.

        They keep what they are at the unknowns the start was given. One that is made of a
        rate was first worked out with that rate as zero, so it is worked out again here,
        and the network is left at the unknowns it had.
        """
        found = cache.iteration_value_array()
        given = getattr(self, "_given_start", {})
        start = [given.get(id(state), value) for state, value in zip(cache.iteration_variables, cache.iteration_values())]
        if cache.wide is not None:
            start = np.concatenate([np.ravel(value) for value in start])
        cache.assign_iteration_values(start)
        try:
            self.evaluator.run(max_passes=state_settings.max_passes,
                               tolerance=state_settings.tolerance, cache=cache)
            return switches.consistency.references(cache)
        finally:
            cache.assign_iteration_values(found)

    def _measure_feedback(self, context, cache, switches, settings, state_settings):
        """Measure the feedback of the rates at the point the network holds, which ends as it was.

        See ``rates.measure``: the point is made consistent with rates moved a little, twice.
        """
        from fullflow.Solvers import rates
        from fullflow.Solvers.linearization.checkpoints import OperatingCheckpoint

        t = float(self.network.time.value)
        checkpoint = OperatingCheckpoint(self.network, cache, capture_signature=False)
        kept = (dict(context.history), dict(context.known), dict(context.hold), context.h, context.trial,
                context.over)

        def resolve():
            cache.set_transient_context(dt=0.0)
            known, hold = context.known, context.hold
            switches.consistency.solve(cache, t, settings, state_settings,
                                       switches.consistency.references(cache))
            context.known, context.hold = known, hold
            cache.clear_previous_values()
            cache.store_previous_values()

        try:
            rates.measure(context, self, settings, state_settings, resolve)
        except SensorDataStop:
            raise
        except Exception:
            pass
        finally:
            checkpoint.restore()
            cache.clear_sequence_command_pending()
            self.step_solver.discard_trial()
            (context.history, context.known, context.hold, context.h, context.trial,
             context.over) = kept
        if context.feedback is None:
            # Nothing to go by: the rates do not feed back here.
            context.feedback = 0.0

    def _read_again(self, context, cache, switches, settings, state_settings, fresh=True):
        """Sequences and Sensors read the start again, now that its rates are known.

        They read it first before any rate was known, and a rate read as zero then. A run
        that goes on from where the last one ended (``fresh`` False) keeps what its Sensors
        remember of their lines.
        """
        t = float(self.network.time.value)
        consistent = self._consistent_initialization and self._force_steady is None
        last = math.inf
        for _ in range(32):
            moved = switches.read_again(cache, t)
            if not moved:
                break
            # Other commands: the start is found again with them, and its rates. What was
            # recorded of a start that was read without its rates is not kept.
            del switches.records[:]
            switches._right_limits.clear()
            # Until they are found again the rates read as they did at the first start.
            context.allow_unknown = True
            cache.set_transient_context(dt=0.0)
            if consistent:
                # The start with these commands is what the integrated States keep their values of.
                references = self._start_references(cache, switches, state_settings)
                known, hold = context.known, context.hold
                switches.consistency.solve(cache, t, settings, state_settings, references)
                # Same point: a Sequence that acts on a rate goes on reading the one that was found.
                context.known, context.hold = known, hold
            else:
                cache.apply_sequence_commands(t)
                self.evaluator.run(max_passes=state_settings.max_passes,
                                   tolerance=state_settings.tolerance, cache=cache)
            cache.clear_previous_values()
            cache.store_previous_values()
            self._initialize_rates(context, cache, switches, settings, state_settings)
            if consistent:
                for _ in range(32):
                    pending = switches._requests(t)
                    if not pending:
                        break
                    switches._accept_switches(pending, t, t, settings, state_settings)
                else:
                    raise TransientStepError("Initial discrete commands did not settle.")
                cache.clear_previous_values()
                cache.store_previous_values()
            if moved <= settings.rtol and moved > 0.5 * last:
                # The rates come from steps solved to ``rtol``, and move from one round to the next
                # by what those solves leave. Commands that move by less than that, and no less than
                # the round before, are as settled as the rates they read; the start was solved with them.
                break
            last = moved
        else:
            raise TransientStepError("Initial discrete commands did not settle.")
        if fresh:
            self.network._initialize_sensor_conditions(t)

    def save(self, filename: str, group: str | None = None) -> None:
        """Save the latest completed solve without advancing the Network."""
        minimal = self.history.mode == "minimal"
        if self._last_result is None or (self._linearization_source is None and not minimal):
            raise RuntimeError("Complete a transient solve before saving results.")
        if not minimal:
            # The other histories write the network's values as they are now: they must be the solve's.
            self._linearization_source.validate()
        path = self._output_path if group is None else run_group_path("transient", group=group)
        step_rows = self._diagnostic_columns(self.step_diagnostics) if self.history.mode == "full" else []
        self.history.save(
            filename, self.network, step_rows,
            group_path=path, metadata=self._run_metadata, result=self._last_result,
        )

    def _single_steps(self, cache, switches, state_settings=None, changed=False):
        """What takes single steps on the compiled buffers, or None.

        With ``state_settings`` the code is compiled here when there is none yet, so
        that the first solve starts as every later one does. ``changed`` asks for new
        code after the code at hand no longer fitted the network: None unless a
        State's new value was the reason.
        """
        if state_settings is not None:
            entry = cache.__dict__.get("_compiled_transient")
            compiled = entry[1] if entry is not None else None
            if changed and compiled is not None:
                # Something the code was made around has changed since the last solve: the code
                # is made again here, with what changed read when it runs where that can be, as
                # the first code was. Where it is kept instead, Python starts this solve.
                from fullflow.Engine.runtime import forget_compiled

                if forget_compiled(cache, compiled):
                    entry = None
                else:
                    return None
            elif changed:
                return None
            found = cache.__dict__.get("_plain_steps")
            if entry is None or (compiled is not None and (found is None or found[0] is not compiled)
                                 and cache.__dict__.get("_early_steps") is not compiled):
                self._compile_at_start(cache, switches, state_settings)
        entry = cache.__dict__.get("_compiled_transient")
        if entry is None or entry[1] is None:
            return None
        lane = self._plain_steps(switches)
        if lane is None or lane.special is None or lane.cache is not cache:
            return None
        return lane.special

    @staticmethod
    def _has_steps(cache):
        """Whether the step loop of the code at hand is made. It is not made in the middle of an instant whose
        rates are being worked out: a value that reads one cannot be asked for there, and the model would be
        left to Python for the whole run."""
        entry, found = cache.__dict__.get("_compiled_transient"), cache.__dict__.get("_plain_steps")
        return entry is not None and found is not None and found[0] is entry[1] and found[1] is not None

    def _begin(self, cache, switches, state_settings, left, at_once=True):
        """Ask for the evaluator's operations before the first step.

        The evaluator that comes with the package runs a model at once, so there is
        nothing to decide: no clock and no note of an earlier run has a say, and the
        same script takes the same way every time. ``at_once`` is False where the
        start is evaluated in Python whatever code there is, as for the lines that
        ``statistics`` prints, and where no steps follow, as in ``initialize()``:
        the code is then asked for when steps begin.
        """
        from fullflow.Engine import runtime

        if at_once and runtime.ready_at_hand() and cache.__dict__.get("_compiled_transient") is None:
            self._compile_at_start(cache, switches, state_settings)

    def _made_again(self, switches, state_settings):
        """Make code before the first step of a solve whose code was given up there; True when there is code again.

        The step loop found the code made for other values than the network holds now and
        gave it up. New code is made here, with what changed read as it runs, so that
        the solve takes its first step as a first solve does. Once in a solve.
        """
        cache = self._cache()
        if self._remade or cache.__dict__.get("_compiled_transient") is not None:
            return False
        self._remade = True
        self._compile_at_start(cache, switches, state_settings)
        return self._compiled_code() is not None

    def _compile_at_start(self, cache, switches, state_settings):
        """Write the evaluator's operations for the residual and the step entries before the first step."""
        from fullflow.Engine import runtime
        from fullflow.Engine.runtime import built_program
        from fullflow.Solvers import rates

        if not runtime.ready_at_hand():
            return
        context = rates.context_for(self.network)
        saved = None
        if context is not None:
            context.configure(cache)
            context.adopt()
            context.restart()
            saved = (context.trial, context.h, context.known)
            # Code is read as a step runs it: derivatives are differences over the step, and an
            # accepted point holds a rate for each of them.
            context.trial, context.h = True, context.nominal_dt or 1.0
            context.known = {id(node): rates._zero_like(rates._current(node.source))
                             for node in context.nodes if context._chain(node) is not None}
        # A step reads previous values; before the first one they stand in as the current ones.
        unset = [state for state in cache._history_state_refs
                 if getattr(state, "_previous", 0.0) is None and state.is_assigned]
        for state in unset:
            state._previous = copy_state_value(state.value)
        lane = None
        try:
            compiled = built_program(cache, state_settings.max_passes, state_settings.tolerance)
            if compiled is not None:
                lane = self._plain_steps(switches)
            if getattr(compiled, "ready", False) and lane is None:
                # The evaluator left the model, since it cannot take every step of it: it gets
                # the code that is made for it, as before.
                compiled = built_program(cache, state_settings.max_passes, state_settings.tolerance)
                lane = self._plain_steps(switches) if compiled is not None else None
        finally:
            for state in unset:
                state._previous = None
            if saved is not None:
                context.trial, context.h, context.known = saved
        if compiled is None:
            # The first step compiles as before, when every value it reads is there.
            cache.__dict__.pop("_compiled_transient", None)
            cache.__dict__.pop("_compiled_reason", None)
        elif lane is None:
            cache.__dict__.pop("_plain_steps", None)
            # Not tried again at the start of every solve.
            cache._early_steps = compiled

    def _report_missed_accuracy(self, accuracy, accurate):
        """Say, when a solve ends, how its steps were taken, and where the accuracy asked for was not reached."""
        control = accurate.control
        work = self.work_statistics
        work["adaptive_stage_steps"], work["adaptive_substep_steps"] = control.taken
        if control.why is not None:
            # Why steps were worked out with substeps.
            work["adaptive_substeps_reason"] = control.why
        elif control.taken[1] and not control.taken[0]:
            work["adaptive_substeps_reason"] = "no step by stages could be solved"
        if control.loose:
            work["adaptive_loose_steps"] = control.loose
            work["adaptive_loosest"] = control.loosest
            single = control.loose == 1
            warnings.warn(
                f"adaptive={accuracy:g} is too close to how closely the equations can be solved: in "
                f"{control.loose} step{'' if single else 's'} the substeps were solved to {control.loosest:.3g} "
                "at best, and their combined answer can be off by more than that. Give a larger number, "
                "or a smaller rtol where the model can be solved to it. "
                "work_statistics['adaptive_loose_steps'] counts them.",
                RuntimeWarning, stacklevel=5)
        if not control.misses:
            return
        count = control.misses
        self.work_statistics["adaptive_missed_steps"] = count
        self.work_statistics["adaptive_coarsest"] = control.coarsest
        single = count == 1
        if control.coarsest is not None and math.isfinite(control.coarsest):
            how = f"to {control.coarsest:g}" + ("" if single else " at worst")
        else:
            how = "as one backward Euler step" if single else "at worst as one backward Euler step"
        warnings.warn(
            f"adaptive={accuracy:g} could not be reached in {count} stretch{'' if single else 'es'}, "
            f"{'' if single else 'first '}near t = {control.missed:.6g}: no step small enough could be "
            f"solved there. {'It was' if single else 'They were'} followed less closely, {how}. "
            "work_statistics['adaptive_missed_steps'] counts them.",
            RuntimeWarning, stacklevel=5)

    @staticmethod
    def _give_up(error, retries, time_value, asked, last, settings, first=None):
        """Raise what a step that no size was solved for ends with.

        ``first`` is (the error, its line) that the model's own code raised first in this step:
        the message begins with it.
        """
        cause = error
        lead = ""
        if first is not None:
            cause = first[0]
            lead = (f"{origin.first_lines(first)}\n"
                    f"The model raised this first, at the step from t = {time_value:.9g}. "
                    "Shorter steps were tried after it.\n\n")
        if retries >= settings.max_step_retries:
            raise TransientStepError(
                lead +
                "Transient timestep failed after automatic retry.\n"
                f"time = {time_value:.9g}\n"
                f"requested dt = {asked:.9g}\n"
                f"last attempted dt = {last:.9g}\n"
                f"retries = {retries}\n"
                f"minimum dt = {settings.retry_floor:.9g}\n"
                "Last error:\n"
                f"{error}"
            ) from cause
        raise TransientStepError(
            lead +
            "Transient timestep failed before reaching an acceptable residual, "
            "and the next retry would be below minimum_dt.\n"
            f"time = {time_value:.9g}\n"
            f"requested dt = {asked:.9g}\n"
            f"last attempted dt = {last:.9g}\n"
            f"next attempted dt = {0.5 * last:.9g}\n"
            f"minimum dt = {settings.retry_floor:.9g}\n"
            "Last error:\n"
            f"{error}"
        ) from cause

    def _guess_from_longer(self, switches, now, dt, t_final, settings, state_settings):
        """Unknowns to start a step of ``dt`` from ``now`` with, worked out from longer steps, or None.

        A step that no size up to ``dt`` solves may be solved where it is longer, as where the
        equations change at its end and an integrated value has to reach a new one within it:
        the shorter the step, the larger the value that brings it there, and the further
        Newton has to go to it. Steps twice as long and more are tried, up to ``t_final``, until
        one is solved. Each answer is then the start for a step half as long, down to ``dt``.
        The network is left as it was.
        """
        from fullflow.Solvers.linearization.checkpoints import OperatingCheckpoint

        cache = self._cache()
        checkpoint = OperatingCheckpoint(self.network, cache, capture_signature=False)

        def end(h, start):
            try:
                self.step_solver.run_once(t_new=now + h, dt=h, least_squares_settings=settings,
                                          state_settings=state_settings, commit=False, trial_guess=start)
                return cache.iteration_value_array().copy()
            except Exception:
                return None
            finally:
                switches._restore(checkpoint)

        h, x = dt, None
        while x is None:
            h *= 2.0
            if h > _LONGER * dt or now + h > t_final:
                return None
            x = end(h, None)
        while h > 2.0 * dt:
            h *= 0.5
            x = end(h, x)
            if x is None:
                return None
        return x

    def _steps_left(self, t_final, dt):
        """About how many steps of ``dt`` remain to ``t_final``."""
        left = (float(t_final) - float(self.network.time.value)) / float(dt)
        return max(int(math.ceil(left - 1e-9)), 0) if math.isfinite(left) else None

    def _note_start(self, now):
        """The steps begin, or begin anew after something else was done, at the time ``now``."""
        self._began = self._looked = (now, time.perf_counter())

    def _plain_steps(self, switches):
        """What solves runs of plain steps on the compiled code, or None."""
        cache = self._cache()
        entry = cache.__dict__.get("_compiled_transient")
        compiled = entry[1] if entry is not None else None
        if compiled is None:
            return None
        kept = self.history.kept
        found = cache.__dict__.get("_plain_steps")
        if found is None or found[0] is not compiled or not self._lane_serves(found, kept):
            found = self._another_lane(cache, compiled, switches, kept, found)
            cache._plain_steps = found
        lane = found[1]
        if getattr(compiled, "ready", False) and (lane is None or lane.stepper is None or lane.special is None):
            # The evaluator takes a model whole: where it cannot take every step, the model
            # gets the code that is made for it, as before.
            from fullflow.Engine import runtime

            runtime.leave_ready(cache, cache.__dict__.get("_plain_steps_reason") or (
                lane.stepper_reason or lane.special_reason if lane is not None else "no step loop"))
            return None
        if lane is not None:
            lane.switches = switches
        return lane

    @staticmethod
    def _lane_serves(found, kept):
        """Whether the step loop of ``found`` holds what this solve's history keeps.

        ``found`` is (the code, its step loop or None, what the loop records): the
        network's tracked values when the last is None. A minimal history is
        served by any loop that holds each value it follows from step to step.
        """
        compiled, lane, recorded = found
        if kept is None:
            return recorded is None
        if lane is None:
            # No loop could be made for these very values.
            return recorded is not None and kept.same_followed(recorded, compiled)
        return kept.covered_by(lane)

    def _another_lane(self, cache, compiled, switches, kept, current):
        """A step loop made before that serves this history, or a new one."""
        # Only a compiled program has a lane, so the compiler is installed here.
        from fullflow.Solvers.transient.lane import Lane, _NoLane

        others = [entry for entry in cache.__dict__.get("_lanes", ()) if entry[0] is compiled]
        if current is not None and current[0] is compiled and current[1] is not None \
                and all(entry[1] is not current[1] for entry in others):
            others.append(current)
        # A solver that goes back and forth between two histories keeps the loop of each.
        cache._lanes = others[-3:]
        for entry in others:
            if entry[1] is not None and self._lane_serves(entry, kept):
                return entry
        recorded = None if kept is None else kept.followed(compiled)
        from fullflow.Engine.runtime import building

        try:
            with building():
                lane = Lane(self, cache, compiled, switches, recorded)
        except _NoLane as reason:
            lane = None
            cache._plain_steps_reason = str(reason)
        except Exception as error:
            # Making the step loop must never stop a solve: the general solver takes the steps.
            lane = None
            cache._plain_steps_reason = f"{type(error).__name__}: {error}"
        return (compiled, lane, recorded)

    def _solve_once(self, *args, **kwargs):
        from fullflow.Solvers import rates
        from fullflow.Engine.runtime import check_compiled_again, forget_sources, stop_sharing
        from fullflow.System.Components.Maps import follow_groups

        # A Map whose group is a State reads the group it names now, before anything is evaluated.
        follow_groups(self.network)
        if not self._consistent_initialization:
            self._take_targets()
        # Building the cache here would read rates before the run prepares them.
        if self._runtime_cache is not None:
            check_compiled_again(self._runtime_cache)
        began = time.perf_counter()
        finished = False
        self._run = None
        interrupts.stopped = False
        # Where the time goes, measured only where it is asked for.
        clock = _clock.start() if kwargs.get("statistics") else None
        try:
            result = self._advance(*args, **kwargs)
            finished = True
            return result
        except Exception as error:
            from fullflow.Solvers.check import explain_failure

            explain_failure(error)
            self._keep_failed(error)
            _clock.failed(clock, self.printer)
            raise
        except BaseException:
            # Ctrl-C, or a request to end the process: whoever asked is not kept waiting where
            # Python ends, whatever the script goes on to do with it.
            interrupts.stopped = True
            raise
        finally:
            if clock is not None:
                clock.stop()
            self.step_solver.newton_only = self.step_solver.shorter_first = self.step_solver.can_shorten = False
            self.step_solver.newton_known = self.step_solver.general_refused = None
            accurate = self.__dict__.pop("_accurate", None)
            if accurate is not None:
                accurate.end()
            stop_sharing(self._runtime_cache)
            rates.finish(self.network)
            forget_sources()
            self.network._ended_run(finished, began)

    def _keep_failed(self, error):
        """A minimal history keeps, and saves, what its solve reached before ``error``."""
        run, self._run = self._run, None
        history = self.history
        if run is None or history.mode != "minimal":
            return
        try:
            kept = history.kept
            if not kept.points:
                # Before the first point: the values as the network holds them.
                kept.add(run["start_time"])
            reason = f"{type(error).__name__}: {error}"
            stats = run["summary"].result(
                final_time=float(kept.last_time), elapsed=time.perf_counter() - run["started"],
                start_time=run["start_time"], work=dict(self.step_solver.work_statistics),
                stop_reason=reason,
            )
            metadata = dict(run["metadata"])
            metadata["stop_reason"] = reason
            result = history.result(
                self.network, metadata=metadata, solver=stats,
                events={"sensor": self.network._sensor_event_records(),
                        "sequence": list(getattr(self, "event_records", ())), "abort": None},
            )
            self._last_result = result
            self._run_metadata = metadata
            self._output_path = run["group_path"]
            if run["filename"] is not None:
                history.save(run["filename"], self.network, [], group_path=run["group_path"],
                             metadata=metadata, result=result)
        except Exception:
            # The error of the solve is the one to raise.
            pass

    def _compiled_code(self):
        """The compiled code this network's steps run on, or None."""
        cache = self._runtime_cache
        entry = cache.__dict__.get("_compiled_transient") if cache is not None else None
        return entry[1] if entry is not None else None

    def _advance(
        self,
        dt: float,
        t_final: float,
        filename: str | None = None,
        history: str = "full",
        verbose: bool = False,
        statistics: bool = False,
        solver_method: str = "trf",
        jacobian_method: str = "3-point",
        ftol: float = 1e-12,
        xtol: float = 1e-12,
        gtol: float | None = None,
        rtol: float = 1e-8,
        state_max_passes: int = 50,
        state_tolerance: float = 1e-10,
        max_step_retries: int = 8,
        minimum_dt: float | None = None,
        ignore_balances=None,
        force_steady=None,
        force_steady_exceptions=None,
        group_path: str = "transient",
        metadata: dict[str, Any] | None = None,
        accuracy: float | None = None,
        store: dict | None = None,
    ):
        """Advance the network from its current time to ``t_final``."""
        kept = stored_values(self.network, history, store)
        if accuracy is not None:
            if force_steady is not None:
                raise ValueError("adaptive applies to transient solves, not to quasi-steady sweeps.")
        self._linearization_source = None
        self._last_result = None
        self._linearization_issue = None
        self._ignore_balances = ignore_balances
        self._force_steady = force_steady
        self._force_steady_exceptions = force_steady_exceptions
        prior_cache = self._runtime_cache
        reuse_allowed = (
            prior_cache is not None
            and prior_cache.version == self.network._version
            and prior_cache.ignore_balances == ignore_balances
            and prior_cache.force_steady == force_steady
            and prior_cache.force_steady_exceptions == force_steady_exceptions
        )

        dt = self._validate_timestep(dt)

        start_time_value = float(self.network.time.value)
        if not math.isfinite(start_time_value):
            raise ValueError("network.time must be finite.")
        if start_time_value > t_final:
            raise ValueError(
                f"network.time ({self.network.time.value}) is already greater than "
                f"t_final ({t_final})."
            )

        transient_settings = TransientSettings(
            dt=dt,
            t_final=t_final,
            max_step_retries=max_step_retries,
            minimum_dt=minimum_dt,
        )
        transient_settings.validate()

        least_squares_settings = LeastSquaresSettings(
            solver_method=solver_method,
            jacobian_method=jacobian_method,
            ftol=ftol,
            xtol=xtol,
            gtol=gtol,
            rtol=rtol,
        )
        least_squares_settings.validate()

        state_settings = StateEvaluationSettings(
            max_passes=state_max_passes,
            tolerance=state_tolerance,
        )
        state_settings.validate()

        from fullflow.Solvers import rates

        # Where an abort ended the last run, a run that goes on from there ends at once, as it did before.
        # It takes no step: the commands that its start makes for one are not kept.
        ended_here = self._commands_of_a_step() if self._ended_by_an_abort() else None
        if not self.network._goes_on():
            # A new run learns which unknowns its consistency solves read as the first run did,
            # so that it gives the numbers of the first run.
            self._consistency_structure = None
        initialization_started = time.perf_counter()
        self._rate_dt = float(dt)
        # A run that goes on from where the last one ended starts from the rates of its last
        # step, as one run goes on from a step: probed again, a rate would differ from the one
        # its quantity was stored with, and what is integrated of it would move.
        context = rates.context_for(self.network)
        equations = (ignore_balances, force_steady, force_steady_exceptions)
        ended = (context.ending() if context is not None and context.equations == equations and force_steady is None
                 and not self._consistent_initialization and self.network._goes_on() else None)
        rate_context = rates.prepare(self.network, prior_cache, dt)
        rate_context.equations = equations
        if ended is not None:
            rate_context.go_on(ended)
        self._given = rate_readers(self.network)
        self.history = TransientHistory(history, kept)
        self.step_diagnostics = DeferredList()
        summary_stats = DiagnosticSummary()
        self._remade = False
        solve_start_time = time.perf_counter()
        # What a minimal history that fails on the way still has to give.
        self._run = {"filename": filename, "group_path": group_path, "metadata": dict(metadata or {}),
                     "summary": summary_stats, "start_time": start_time_value, "started": solve_start_time}
        initial_consistency_seconds = 0.0
        initial_consistency_calls = 0
        if self._consistent_initialization and force_steady is None:
            switches, reused = self._initialize_consistent(least_squares_settings, state_settings, ignore_balances,
                                                           left=self._steps_left(t_final, dt), steps=True)
            cache = self._cache()
            initial_consistency_seconds = switches.consistency.reconciliation_seconds
            initial_consistency_calls = switches.consistency.reconciliation_residual_calls
        else:
            reused = reuse_allowed and prior_cache.prepare_reused_run()
            cache = prior_cache if reused else self._refresh_runtime_cache()
            switches = SequenceSwitches(self)
            switches.initialize()
            if not self.network._goes_on():
                switches.unsettled = float(self.network.time.value)
            self.step_solver.initialize(state_settings)
            _numbers_at_start(self._cache())
            if not self.network._goes_on():
                # A new run: what the Sensors saw and the Sequences did belongs to another.
                self.network._reset_sensor_events()
                self.network._reset_sequence_aborts()
                self.network._initialize_sensor_conditions(float(self.network.time.value))
            else:
                # An abort that ended the run before ends this one as it did.
                self.network._reset_sequence_aborts(commands=False)
            self._begin(self._cache(), switches, state_settings, self._steps_left(t_final, dt))
            # Compiled here, the first solve takes its first steps as every later one does.
            self._single_steps(self._cache(), switches, state_settings)
        switches.shortest = shortest_step(dt, least_squares_settings.rtol)
        switches.t_final = t_final
        self.step_solver.nominal_dt = dt
        rate_context.configure(cache)
        rate_context.adopt()
        compiled = self._compiled_code()
        if compiled is not None and not compared(compiled):
            # Code that has given no step yet in this process is compared with Python before
            # the first rates are taken from its steps.
            self.step_solver.check_code(dt=dt, state_settings=state_settings)
            cache = self._cache()
        if rate_context.nodes:
            if ended is None:
                self._initialize_rates(rate_context, cache, switches, least_squares_settings, state_settings)
            else:
                # Code made since then for the steps leaves the rates unknown.
                rate_context.go_on(ended)
                rate_context.allow_unknown = False
            self._read_again(rate_context, cache, switches, least_squares_settings, state_settings,
                             fresh=not self.network._goes_on())
            # A step shorter than a probe step has it measured first, where it was not at that point.
            self.step_solver.measure_feedback = lambda: self._measure_feedback(
                rate_context, self._cache(), switches, least_squares_settings, state_settings)
        run_metadata = dict(metadata or {})
        run_metadata.update(cache.dynamic_mode_summary())
        run_metadata["history"] = history
        self._run["metadata"] = run_metadata
        if accuracy is not None:
            run_metadata["adaptive"] = accuracy
        stop_reason = None
        accurate = None
        if accuracy is not None:
            from .accurate import AccurateSteps

            accurate = switches.accurate = self._accurate = AccurateSteps(self, switches, accuracy)
            accurate.worked_out_rates(state_settings, dt)
        self.event_records = switches.records
        self.event_probes = 0
        self.work_statistics = {}
        self._linearization_issue = ("An initial operating mode changed."
                                     if switches.records else None)
        if switches.jumpers and switches.jump(float(self.network.time.value), least_squares_settings,
                                              state_settings, self.history):
            # A target that goes from 0 to 1 as the run starts makes its values jump there.
            cache = self._cache()
            self._linearization_issue = "Values jumped at this instant."
        if ended_here is not None:
            self._commands_back(ended_here, cache, state_settings)
        self.history.append(self.network, float(self.network.time.value), cache,
                            self._linearization_issue)
        if accurate is not None:
            accurate.begin()
            if ended_here is not None:
                # The first command of a step in substeps is of a step that is not taken either.
                self._commands_back(ended_here, cache, state_settings)
            if rate_context.nodes and (rate_context.due() or accurate.held and rate_context.feedback):
                # Steps of a chosen accuracy are cut into substeps, which must not be shorter than
                # rates that feed back allow: that is measured before the first of them, and once
                # the commands that act once for each step are held through it, as the steps take
                # them. Measured before, a command that reads a rate counted as one that feeds
                # back within a step: the stages took no step as short as they needed, and the
                # substeps that took their place missed the accuracy. So it is measured again
                # where a run before this one, which did not hold them, left what it had measured.
                rate_context.feedback = None
                self._measure_feedback(rate_context, self._cache(), switches, least_squares_settings, state_settings)
        from fullflow.Solvers.linearization.checkpoints import discrete_signature
        previous_mode = discrete_signature(cache)
        sequence_breakpoints = self._collect_sequence_breakpoints()
        sampled = tuple(
            component for component in cache.component_list
            if getattr(component, "_sample_enabled", False)
        )
        for component in sampled:
            component._initialize_sampling(float(self.network.time.value), transient_settings.dt)
        if sampled:
            # What a law can change is looked at once for each solve; see ``Switching.python_laws``.
            cache.__dict__["_laws_looked"] = cache.__dict__.get("_laws_looked", 0) + 1

        initialization_seconds = time.perf_counter() - initialization_started
        step_seconds = 0.0
        # Where and when the steps begin, for how long they still take; see ``left``.
        self._note_start(float(self.network.time.value))
        history_seconds = 0.0
        abort_record = None
        unfinished_endpoint = None
        events_in_interval = 0
        # The time up to which a step is Newton's at every size before least squares is asked, and
        # the size of the last step that was taken so; see below.
        newton_until = newton_step = None
        found = cache.__dict__.get("_plain_steps")
        if found is not None and found[1] is not None:
            found[1].solved_again(self.history)

        while float(self.network.time.value) < t_final:
            current_time = float(self.network.time.value)
            if unfinished_endpoint is None or current_time >= unfinished_endpoint - 1e-12 * max(1.0, abs(current_time)):
                unfinished_endpoint = None
                events_in_interval = 0
            pending_abort_time = self.network._next_sequence_abort_time(current_time)
            tolerance = 1.0e-12 * max(1.0, abs(current_time), abs(t_final))

            if pending_abort_time is not None and pending_abort_time <= current_time + tolerance:
                abort_record = self.network._check_sequence_abort(current_time)
                if abort_record is not None:
                    stop_reason = str(abort_record.get("message") or "Sequence abort requested.")
                    if verbose:
                        self.printer.print_sequence_abort(abort_record)
                    self._stopped_at(self._cache())
                break

            compiled = self._compiled_code()
            if compiled is not None and not compared(compiled):
                # Code that has given no step yet in this process is compared with Python first.
                self.step_solver.check_code(dt=transient_settings.dt, state_settings=state_settings)

            # After a switch at a start that was not made consistent, Python takes the first step,
            # without asking what the run was given there again; see ``SequenceSwitches._switch_at_start``.
            unsettled = switches._jumped is not None and switches._jumped == float(self.network.time.value)
            if accuracy is not None:
                lane = (self._plain_steps(switches)
                        if unfinished_endpoint is None and pending_abort_time is None and not unsettled
                        else None)
                if lane is not None and lane.special is not None:
                    began = time.perf_counter()
                    lane.verbose = verbose
                    taken = lane.run(t_final, transient_settings.dt, least_squares_settings.rtol,
                                     sequence_breakpoints, summary_stats, self.history, transient_settings,
                                     state_settings, plain=False, statistics=statistics,
                                     accuracy=accurate.control)
                    if taken:
                        step_seconds += time.perf_counter() - began
                        self._linearization_issue = lane.last_issue
                        # A switch inside a step leaves the rest of that step to take.
                        unfinished_endpoint = lane.unfinished
                        events_in_interval = lane.events_in_interval
                        # The commands these steps left are where the next step starts from.
                        previous_mode = discrete_signature(self._cache())
                        if lane.sensor_events:
                            sequence_breakpoints = self._collect_sequence_breakpoints()
                            current = float(self.network.time.value)
                            abort_record = self.network._check_sequence_abort(current)
                            if abort_record is not None:
                                stop_reason = str(abort_record.get("message") or "Sequence abort requested.")
                                if verbose:
                                    self.printer.print_sequence_abort(abort_record)
                                self._stopped_at(self._cache())
                                break
                        continue
                    if summary_stats.steps == 0 and self._made_again(switches, state_settings):
                        continue
                # A network or a step the compiled code does not take is solved in Python, by the same method.

            if accuracy is None and unfinished_endpoint is None and pending_abort_time is None and not unsettled:
                lane = self._plain_steps(switches)
                # Runs of plain steps follow two general steps; steps of every kind can start a solve.
                if lane is not None and (summary_stats.steps >= 2 or lane.special is not None):
                    began = time.perf_counter()
                    lane.verbose = verbose
                    taken = lane.run(t_final, transient_settings.dt, least_squares_settings.rtol,
                                     sequence_breakpoints, summary_stats, self.history, transient_settings,
                                     state_settings, plain=summary_stats.steps >= 2, statistics=statistics)
                    if taken:
                        step_seconds += time.perf_counter() - began
                        self._linearization_issue = lane.last_issue
                        # A switch inside a step leaves the rest of that step to take.
                        unfinished_endpoint = lane.unfinished
                        events_in_interval = lane.events_in_interval
                        # The commands these steps left are where the next step starts from.
                        previous_mode = discrete_signature(self._cache())
                        if lane.sensor_events:
                            sequence_breakpoints = self._collect_sequence_breakpoints()
                            current = float(self.network.time.value)
                            abort_record = self.network._check_sequence_abort(current)
                            if abort_record is not None:
                                stop_reason = str(abort_record.get("message") or "Sequence abort requested.")
                                if verbose:
                                    self.printer.print_sequence_abort(abort_record)
                                self._stopped_at(self._cache())
                                break
                        continue
                    if summary_stats.steps == 0 and self._made_again(switches, state_settings):
                        continue

            step_final = t_final
            if pending_abort_time is not None:
                step_final = min(step_final, float(pending_abort_time))

            if unfinished_endpoint is not None:
                step_final = min(step_final, unfinished_endpoint)
            # A sampled controller adds only known time boundaries, never a
            # nonlinear root search.
            if sampled:
                for component in sampled:
                    next_time = component._next_sample_time()
                    if next_time is not None and next_time > current_time:
                        step_final = min(step_final, next_time)
            dt_step = self._pick_timestep(
                transient_settings.dt,
                step_final,
                sequence_breakpoints,
                switches.shortest,
            )
            if dt_step <= 0.0:
                raise ValueError(f"dt is too small to advance network.time at t={current_time:g}.")

            # Predict a nearby command boundary without dropping the remainder
            # of the requested nominal interval.
            trial_dt = switches.limit_timestep(current_time, dt_step, transient_settings.retry_floor)
            unfinished_before = unfinished_endpoint
            if trial_dt < dt_step:
                unfinished_endpoint = current_time + dt_step
            retries = 0
            first_dt, unsolved, first = trial_dt, None, None
            guess, longer = None, False
            # Nothing that is known changes the model before the step that was planned ends.
            switches.holds = current_time + dt_step
            if statistics:
                work_before = self.step_solver.work_statistics.copy()
                wall_before = step_seconds
                consistency_before = switches.consistency.reconciliation_residual_calls
                self.step_solver.last_newton_failure = None

            # What the general solver left at the last retry that it took; see ``newton_only``.
            left = general = None
            # In a large model, least squares takes seconds where Newton says no in a fraction
            # of one, so what failed from this point is not solved a second time. The first
            # step of a run can start far from where it ends, as from the values a network is
            # built with. Where Newton cannot take it there, it is given to the first solve of
            # least squares, and where that is still on its way when its evaluations are used
            # up, shorter steps are tried by Newton alone. Only where no size is solved so are
            # the sizes gone through again as in any model. A later step starts from a point
            # that was solved: what is hard about it is seldom its length, and shorter steps
            # would come ever closer to where it ends.
            unknowns = len(self._cache().iteration_variables)
            large = accuracy is None and unknowns > DENSE_LIMIT
            # Where least squares could not take a step at any size it was given, and Newton then
            # took a shorter one, something stands in the way that only shorter steps pass, as
            # a line that goes taut. Up to where that step was to end, the steps that follow are
            # Newton's at every size before least squares is asked again: it would fail at each
            # of them as it did, with hundreds of matrices. That holds while each step taken so
            # is shorter than the one before, as steps that come up to an instant are. One that
            # is not has passed it, or there is no instant: a stiff part that Newton takes only
            # in short steps is least squares' again, which takes it whole.
            if newton_until is not None and current_time >= newton_until - 1.0e-12 * max(1.0, abs(newton_until)):
                newton_until = None
            behind = accuracy is None and newton_until is not None and unknowns >= NEWTON_FIRST
            shorter_first = behind or (large and summary_stats.steps == 0)
            refused = {}
            self.step_solver.newton_only = False
            self.step_solver.shorter_first = "shorter" if behind else "first" if shorter_first else False
            self.step_solver.general_refused = set() if large else None
            while True:
                self.step_solver.general_left = None
                t_new = min(current_time + trial_dt, t_final)
                tolerance = 1.0e-12 * max(1.0, abs(current_time), abs(t_final))
                if t_final - t_new <= tolerance:
                    t_new = t_final
                step_dt = t_new - current_time
                self.step_solver.newton_refused = self.step_solver.held_back = None
                self.step_solver.newton_known = refused.get((t_new, step_dt))
                self.step_solver.can_shorten = (
                    accuracy is None and unsolved is None and force_steady is None
                    and retries < transient_settings.max_step_retries
                    and 0.5 * trial_dt >= transient_settings.retry_floor)
                solves_before = self.step_solver.work_statistics["scipy_solves"]

                # Accumulate solve time across all attempts, including event probes
                # and right-limit consistency work. History and printing are separate.
                step_started = time.perf_counter()
                try:
                    if unsolved is None or guess is not None:
                        diagnostics, localized_event, step_events = switches.run_step(
                            t_new=t_new, dt=step_dt, settings=least_squares_settings,
                            state_settings=state_settings, sampled=sampled, guess=guess,
                        )
                    else:
                        with self.step_solver.held():
                            diagnostics, localized_event, step_events = switches.run_step(
                                t_new=t_new, dt=step_dt, settings=least_squares_settings,
                                state_settings=state_settings, sampled=sampled,
                            )
                    diagnostics.retries = retries
                    break

                except SensorDataStop as error:
                    stop_reason = str(error)
                    self.network.time.value = current_time
                    self._cache()
                    diagnostics = None
                    break

                except Exception as error:
                    marked = origin.marked(error)
                    if marked is not None:
                        # The model's own code raised it where no shorter step can help.
                        if marked is error:
                            raise
                        raise marked.with_traceback(marked.__traceback__) from None
                    if unsolved is not None:
                        if not longer and accuracy is None:
                            # Nothing else solved the step: it is taken once more as it was
                            # asked for, from where longer steps end.
                            self.network.time.value = current_time
                            self._cache()
                            longer, guess = True, self._guess_from_longer(
                                switches, current_time, first_dt, t_final, least_squares_settings,
                                state_settings)
                            if guess is not None:
                                trial_dt = first_dt
                                self.step_solver.newton_only = False
                                continue
                        raise unsolved from unsolved.__cause__
                    if first is None:
                        first = origin.raised_by_model(error)
                    asked = self.step_solver.newton_refused
                    if (large or behind) and asked is not None and asked[:2] == (t_new, step_dt):
                        refused[asked[:2]] = asked
                    last = (retries >= transient_settings.max_step_retries
                            or 0.5 * trial_dt < transient_settings.retry_floor)
                    if shorter_first:
                        held = self.step_solver.held_back
                        if held == (t_new, step_dt) and not last:
                            self.step_solver.shorter_first = "shorter"
                            retries += 1
                            trial_dt = 0.5 * trial_dt
                            self.network.time.value = current_time
                            self._cache()
                            continue
                        # No size was solved without least squares, or it was held back from a
                        # part of this step: the sizes are gone through as in any model, from
                        # the first one or from this one. A step that failed with nothing held
                        # back is one of those tries already.
                        shorter_first = self.step_solver.shorter_first = False
                        if held is not None:
                            if held == (t_new, step_dt):
                                trial_dt, retries = first_dt, 0
                            self.network.time.value = current_time
                            self._cache()
                            continue
                    if self.step_solver.general_left is not None:
                        general = error
                    if last:
                        # No size of step was solved. Where a value that is integrated was put
                        # far from what was stored by the first guess, every guess has the
                        # same error: the step is taken once more as it was asked for, with
                        # that error measured against what was stored alone.
                        try:
                            # Where Newton alone took the last of them, what the general solver
                            # left says more.
                            self._give_up(general if self.step_solver.newton_only and general is not None
                                          else error, retries, current_time, dt_step, trial_dt,
                                          transient_settings, first)
                        except TransientStepError as failure:
                            unsolved = failure
                            failure._model_raised = first is not None
                            if self._runtime_cache is not None and not _attempted(failure):
                                # Whatever stopped the step, the equations are looked at once the run ends.
                                failure._attempt = (self._runtime_cache, dict(time=t_new, dt=step_dt))
                        trial_dt = first_dt
                        self.step_solver.newton_only = False
                        self.network.time.value = current_time
                        self._cache()
                        continue

                    next_dt = 0.5 * trial_dt
                    retries += 1
                    trial_dt = next_dt
                    now_left = self.step_solver.general_left
                    if now_left is not None:
                        if left is not None and now_left > 0.5 * left:
                            # A shorter step did not bring the general solver closer: the next
                            # shorter ones are Newton's, which is quick to say no.
                            self.step_solver.newton_only = True
                        left = now_left
                    if accuracy is not None and unfinished_endpoint is None:
                        # With an accuracy, results are kept at the times asked for: the rest of
                        # this interval is taken next, and the ones after it start where they would.
                        unfinished_endpoint = current_time + dt_step
                    self.network.time.value = current_time
                    self._cache()
                finally:
                    step_seconds += time.perf_counter() - step_started

            if accuracy is None and diagnostics is not None and diagnostics.dt > 0.0:
                if general is not None and self.step_solver.work_statistics["scipy_solves"] == solves_before:
                    # Least squares failed at a longer step, and this one was solved without it.
                    newton_until = max(current_time + first_dt, -math.inf if newton_until is None else newton_until)
                    newton_step = diagnostics.dt
                elif behind and diagnostics.dt < newton_step * (1.0 - 1.0e-9):
                    newton_step = diagnostics.dt
                elif behind:
                    newton_until = None
            # Between steps nothing else is kept of the tries of one.
            self.step_solver.shorter_first = self.step_solver.can_shorten = False
            self.step_solver.newton_known = self.step_solver.general_refused = None
            if diagnostics is None:
                break

            # A switch at the start of a step takes no step there, and takes no time: the next
            # step is planned again from here, under the new commands.
            if diagnostics.dt == 0.0:
                unfinished_endpoint = unfinished_before
            if diagnostics.dt > 0.0:
                summary_stats.append(diagnostics)
                if history == "full":
                    self.step_diagnostics.append(diagnostics)
                else:
                    self.step_diagnostics[:] = [diagnostics]
            self.event_probes = switches.probes
            if localized_event:
                events_in_interval += 1
                if events_in_interval > 32:
                    raise TransientStepError(
                        "More than 32 Sequence switches inside one requested timestep. "
                        "Use discrete controller functions with a real hysteresis band."
                    )
                if diagnostics.dt > 0.0 and diagnostics.time < t_new - tolerance and unfinished_endpoint is None:
                    unfinished_endpoint = t_new
            elif unfinished_endpoint is not None and diagnostics.time >= unfinished_endpoint - tolerance:
                unfinished_endpoint = None
                events_in_interval = 0
            if step_events and verbose:
                self.printer.print_sensor_events(step_events)
            if step_events:
                sequence_breakpoints = self._collect_sequence_breakpoints()
            jumped = bool(switches.jumpers) and switches.jump(
                diagnostics.time, least_squares_settings, state_settings, self.history)
            faster = switches.faster if jumped else None
            if jumped:
                # Values that jumped are no switch that goes back and forth: the switches are counted again.
                events_in_interval = 0
            if faster is not None:
                stop_reason = faster
                warnings.warn(faster, RuntimeWarning, stacklevel=4)

            abort_record = self.network._check_sequence_abort(diagnostics.time)
            if abort_record is not None:
                stop_reason = str(abort_record.get("message") or "Sequence abort requested.")
                if verbose:
                    self.printer.print_sequence_abort(abort_record)

            # Report work deltas for this accepted step, not just the final
            # successful nonlinear attempt.
            if statistics:
                diagnostics.work = {
                    key: value - work_before.get(key, 0)
                    for key, value in self.step_solver.work_statistics.items()
                }
                diagnostics.work["wall_seconds"] = step_seconds - wall_before
                diagnostics.work["consistency_residual_calls"] = (
                    switches.consistency.reconciliation_residual_calls - consistency_before
                )
                self.printer.print_step(diagnostics)
                if self.step_solver.last_newton_failure:
                    self.console.print(f"  Newton recovery: {self.step_solver.last_newton_failure}", markup=False)

            # Refresh structural changes before the next step.
            self._cache()
            current_mode = discrete_signature(self._cache())
            switched = current_mode != previous_mode
            if switched:
                self.step_solver.invalidate_equation_scales()
            previous_mode = current_mode
            if localized_event or step_events or switched:
                switches.reset_prediction()
            issue = ("Values jumped at this instant." if jumped else
                     "An event or operating mode changed at this timestep."
                     if localized_event or step_events or abort_record or switched else None)
            history_started = time.perf_counter()
            self.history.append(self.network, diagnostics.time, self._cache(), issue)
            history_seconds += time.perf_counter() - history_started
            self._linearization_issue = issue

            if abort_record is not None or faster is not None:
                break

        elapsed_time = time.perf_counter() - solve_start_time
        self.work_statistics = dict(self.step_solver.work_statistics)
        # How many evaluations ran in Python, and why most of them did.
        python, why = self.step_solver.python_report()
        self.work_statistics["python_residual_calls"] = python
        if why is not None:
            self.work_statistics["python_residual_reason"] = why
        if accuracy is not None:
            self._report_missed_accuracy(accuracy, accurate)
        self.work_statistics.update(
            event_probes=switches.probes,
            localized_switches=len(switches.records),
            initialization_seconds=initialization_seconds,
            step_seconds=step_seconds,
            initial_consistency_seconds=initial_consistency_seconds,
            initial_consistency_residual_calls=initial_consistency_calls,
            runtime_cache_reused=int(reused),
            reconciliation_seconds=switches.consistency.reconciliation_seconds - initial_consistency_seconds,
            history_seconds=history_seconds,
            reconciliation_residual_calls=switches.consistency.reconciliation_residual_calls - initial_consistency_calls,
            consistency_colored_jacobian_builds=switches.consistency.colored_builds,
            consistency_colored_jacobian_rejections=switches.consistency.colored_rejections,
            reconciliation_scipy_solves=switches.consistency.reconciliation_scipy_solves,
            reconciliation_reported_jacobian_builds=switches.consistency.reconciliation_reported_jacobian_builds,
            reconciliation_scale_jacobian_builds=switches.consistency.reconciliation_scale_jacobian_builds,
        )
        for key, value in self.work_statistics.items():
            run_metadata[f"solver_work_{key}"] = value
        if self.event_records:
            run_metadata["sequence_localized_event_count"] = len(self.event_records)
            run_metadata["sequence_localized_events"] = list(self.event_records)
        _sensor_event_records = self.network._sensor_event_records()
        if _sensor_event_records:
            run_metadata["sensor_event_count"] = len(_sensor_event_records)
            for role in ("greenline", "blueline", "yellowline", "redline"):
                run_metadata[f"{role}_event_count"] = sum(
                    1 for row in _sensor_event_records if row.get("role") == role
                )
        if abort_record is not None:
            run_metadata["sequence_aborted"] = True
            run_metadata["abort_sequence"] = abort_record.get("sequence", "")
            run_metadata["abort_condition"] = abort_record.get("condition", "")
            run_metadata["abort_time"] = abort_record.get("time", float(self.network.time.value))
            run_metadata["abort_trigger_time"] = abort_record.get("trigger_time", math.nan)
            run_metadata["abort_delay"] = abort_record.get("delay", 0.0)
            run_metadata["abort_message"] = abort_record.get("message", "")
        if stop_reason is not None:
            if abort_record is None:
                run_metadata["stopped_by_sensor"] = True
            run_metadata["stop_reason"] = stop_reason
        final_time = float(self.network.time.value)
        final_issue = self._linearization_issue
        self._linearization_source = self.history.capture_final(self.network, self._cache(), final_issue)
        stats = summary_stats.result(
            final_time=final_time, elapsed=elapsed_time,
            start_time=start_time_value, work=self.work_statistics,
            stop_reason=stop_reason,
        )
        result = self.history.result(
            self.network,
            metadata=run_metadata,
            solver=stats,
            events={
                "sensor": _sensor_event_records,
                "sequence": list(self.event_records),
                "abort": None if abort_record is None else dict(abort_record),
            },
        )
        self._last_result = result
        self._run_metadata = run_metadata
        self._output_path = group_path
        self._run = None
        said.over_run(self.network, result, stacklevel=5)
        if filename is not None:
            self.save(filename)
        clock = _clock.ACTIVE if statistics else None
        if clock is not None:
            # Printing is not part of the solve.
            clock.stop()
            self.printer.times = clock
            if not verbose:
                self.printer.print_python_notes()

        if verbose:
            self.printer.print_summary(
                diagnostics_list=self.step_diagnostics,
                summary_statistics=summary_stats if history != "full" else None,
                start_time=start_time_value,
                final_time=float(self.network.time.value),
                requested_dt=dt,
                method=least_squares_settings.solver_method,
                jac=least_squares_settings.jacobian_method,
                ftol=least_squares_settings.ftol,
                xtol=least_squares_settings.xtol,
                gtol=least_squares_settings.gtol,
                rtol=least_squares_settings.rtol,
                solve_time=elapsed_time,
                success=stop_reason is None,
                stop_reason=stop_reason,
                work_statistics=self.work_statistics,
            )
            self.printer.print_sensor_event_summary(self.network.sensor_event_list)
            self.printer.print_network_solution()

        return result
