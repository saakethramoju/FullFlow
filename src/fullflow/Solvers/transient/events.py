"""Discrete command boundaries and zero-duration consistency solves."""

from __future__ import annotations

import math

import numpy as np

from fullflow.Exceptions import TransientStepError
from fullflow.Solvers.linearization.checkpoints import OperatingCheckpoint
from .consistency import ConsistencySolver


# Times closer than this many times their size are one time.
_RESOLUTION = 64.0 * float(np.finfo(float).eps)
# A run takes no step of its own choosing shorter than this part of its step, the precision a
# switch is located with, nor shorter than rounding lets an integrated State meet the tolerance over.
_SHORTEST = 1.0e-6
_ROUNDING = 4.0 * float(np.finfo(float).eps)


def shortest_step(nominal, rtol):
    """The shortest step a run of step ``nominal`` and tolerance ``rtol`` chooses to take."""
    return max(_SHORTEST * nominal, _ROUNDING / rtol)


def _from_a_rate(state, seen=None):
    """Whether ``state`` is a rate of change, or a formula of one."""
    from fullflow.Engine.expressions import BinaryExpression, ValueReference
    from fullflow.Solvers.rates import DerivativeNode

    seen = set() if seen is None else seen
    if id(state) in seen:
        return False
    seen.add(id(state))
    expression = getattr(state, "_expr", None)
    if type(expression) is DerivativeNode:
        return True
    if isinstance(expression, ValueReference):
        return _from_a_rate(expression.source, seen)
    if isinstance(expression, BinaryExpression):
        return _from_a_rate(expression.left, seen) or _from_a_rate(expression.right, seen)
    return False


def rate_readers(network):
    """(Sequence, the target it was given) for each Sequence whose function acts on a rate of change.

    Asked before anything is evaluated: a Sequence gives its first command at the first
    evaluation, when no rate is known yet, and takes it again once one is.
    """
    return tuple(
        (component, component.target.value) for component in network.component_list
        if getattr(component, "_function_sequence", False) and component._has_primary_sequence
        and not component._sample_enabled and not component._continuous_feedback
        and any(_from_a_rate(item) for item in component._input_list))


class SequenceSwitches:
    """Probe discontinuous controllers outside the implicit residual evaluation."""

    def __init__(self, solver):
        self.solver = solver
        self.sequences = tuple(
            component for component in solver.network.component_list
            if getattr(component, '_event_enabled', False)
        )
        self._command_version = None
        self._commands = ()
        self._starts = ()
        self._pending_sensor_commands = False
        self.records = []
        self._right_limits = {}
        self.probes = 0
        self._guard_history = None
        self._readers = ()
        # The commands of the readers that the start was made with, where they are no longer
        # what their targets hold.
        self.made_with = None
        # The shortest step the run chooses to take; see ``shortest_step``.
        self.shortest = 0.0
        self.consistency = ConsistencySolver(solver)
        # Takes steps of a chosen accuracy in place of single backward Euler steps, for a run that asks.
        self.accurate = None

    def initialize(self):
        self._readers = getattr(self.solver, "_given", ())
        for sequence in self.sequences:
            sequence.initialize_event()

    def read_again(self, cache, t):
        """The first commands of the Sequences that act on a rate, taken with the rates at the start.

        True when one of them is another command than it was.
        """
        if not self._readers:
            return False
        before = self.made_with or [float(sequence.target.value) for sequence, _ in self._readers]
        self.made_with = None
        for sequence, given in self._readers:
            sequence.target.value = given
            if sequence._event_enabled:
                sequence._event_command = None
        # A Sequence acts on what the network holds at its start: its target as it was given,
        # and the rates as they were found.
        cache.clear_previous_values()
        cache.store_previous_values()
        for sequence, _ in self._readers:
            if sequence._event_enabled:
                sequence.initialize_event()
            else:
                sequence.apply_commands(t)
        return any(self._changed(old, float(sequence.target.value))
                   for old, (sequence, _) in zip(before, self._readers))

    @staticmethod
    def _changed(a, b):
        return not math.isclose(float(a), float(b), rel_tol=1e-12, abs_tol=1e-12)

    @staticmethod
    def _time_resolution(*values):
        """Tolerance for representing one physical time with floating-point values."""
        scale = 1.0
        for value in values:
            size = abs(float(value))
            if size > scale:
                scale = size
        return _RESOLUTION * scale

    def _requests(self, time_value):
        requests = []
        for sequence in self.sequences:
            evaluation_time = time_value
            right_limit = self._right_limits.get(sequence)
            if right_limit is not None:
                event_time, probe_time = right_limit
                if abs(time_value - event_time) <= self._time_resolution(time_value, event_time):
                    evaluation_time = max(time_value, probe_time)
            requested = sequence.event_request(evaluation_time)
            if self._changed(requested, sequence._event_command):
                requests.append((sequence, requested))
        return requests

    def _guards(self):
        return {sequence: sequence._event_probe_inputs() for sequence in self.sequences}

    def _requests_from(self, time_value, guards):
        """``_requests`` for the guard inputs ``guards`` instead of the network's."""
        requests = []
        for sequence in self.sequences:
            evaluation_time = time_value
            right_limit = self._right_limits.get(sequence)
            if right_limit is not None:
                event_time, probe_time = right_limit
                if abs(time_value - event_time) <= self._time_resolution(time_value, event_time):
                    evaluation_time = max(time_value, probe_time)
            requested = sequence._event_request_from_inputs(evaluation_time, guards[sequence])
            if self._changed(requested, sequence._event_command):
                requests.append((sequence, requested))
        return requests

    def _event_trials(self, t_start, t_end, settings):
        """Trial steps from ``t_start`` in the compiled buffers, or None."""
        entry = self.solver._cache().__dict__.get("_plain_steps")
        lane = entry[1] if entry is not None else None
        if lane is None or getattr(lane, "switches", None) is not self or self.accurate is not None:
            return None
        return lane.event_trials(t_start, t_end, settings.rtol)

    def _predict_time(self, left, right, t_left, t_right):
        """Estimate a switching instant using cheap pure-function evaluations."""
        entry = self.solver._cache().__dict__.get("_plain_steps")
        lane = entry[1] if entry is not None else None
        if lane is not None and getattr(lane, "switches", None) is self:
            # The same search, run by the compiled functions of the Sequences.
            fraction = lane.switch_fraction(left, right, t_left, t_right)
            if fraction is not None:
                return t_left + min(0.99, max(0.01, fraction)) * (t_right-t_left)
        fractions = []
        for sequence, a in left.items():
            b = right.get(sequence)
            if b is None or len(a) != len(b):
                continue
            try:
                x0 = tuple(float(value) for value in a)
                x1 = tuple(float(value) for value in b)
                if not all(math.isfinite(x) for x in (*x0, *x1)):
                    continue
                if self._changed(sequence._event_request_from_inputs(t_left, x0), sequence._event_command):
                    continue
                if not self._changed(sequence._event_request_from_inputs(t_right, x1), sequence._event_command):
                    continue
                low, high = 0.0, 1.0
                for _ in range(24):
                    fraction = (low + high) * 0.5
                    values = tuple(x + fraction * (y-x) for x, y in zip(x0, x1))
                    if self._changed(
                        sequence._event_request_from_inputs(t_left + fraction*(t_right-t_left), values),
                        sequence._event_command,
                    ):
                        high = fraction
                    else:
                        low = fraction
                fractions.append(high)
            except (ValueError, TypeError, OverflowError):
                continue
        fraction = min(fractions) if fractions else 0.5
        return t_left + min(0.99, max(0.01, fraction)) * (t_right-t_left)

    def reset_prediction(self):
        self._guard_history = None

    def limit_timestep(self, time_value, dt, minimum_dt=0.0, inputs=None):
        """Shorten a trial step near a predicted discrete transition.

        ``inputs`` gives the guard inputs of each event Sequence when the network does not hold them.
        The step is not shortened to less than ``self.shortest``, nor so as to leave less than that.
        """
        if not self.sequences:
            return dt

        guards = {}
        for sequence in self.sequences:
            try:
                values = tuple(float(value) for value in (
                    sequence._event_probe_inputs() if inputs is None else inputs[sequence]))
                if all(math.isfinite(value) for value in values):
                    guards[sequence] = values
            except Exception:
                continue

        previous = self._guard_history
        self._guard_history = (time_value, guards)
        if previous is None:
            return dt
        previous_time, previous_guards = previous
        elapsed = time_value - previous_time
        if elapsed <= self._time_resolution(time_value, previous_time):
            return dt

        projected = {}
        for sequence, values in guards.items():
            old = previous_guards.get(sequence)
            if old is None or len(old) != len(values):
                continue
            try:
                end = tuple(x + (x-y)*dt/elapsed for x, y in zip(values, old))
                if not all(math.isfinite(value) for value in end):
                    continue
                if self._changed(sequence._event_request_from_inputs(time_value, values),
                                 sequence._event_command):
                    continue
                if self._changed(sequence._event_request_from_inputs(time_value+dt, end),
                                 sequence._event_command):
                    projected[sequence] = end
            except Exception:
                continue

        if not projected:
            return dt
        try:
            event_time = self._predict_time(
                {sequence: guards[sequence] for sequence in projected},
                projected, time_value, time_value + dt,
            )
        except Exception:
            return dt
        floor = max(minimum_dt, self.shortest, self._time_resolution(time_value, time_value+dt))
        limited = max(floor, 1.25 * (event_time-time_value))
        return limited if dt - limited >= self.shortest else dt

    def _restore(self, checkpoint):
        checkpoint.restore()
        self.solver.step_solver.discard_trial()
        self.solver._cache().clear_sequence_command_pending()
        if self.accurate is not None:
            self.accurate.restore_rates()

    def _step(self, **options):
        """``TransientStepSolve.run_once``, or the step of a chosen accuracy the run asks for."""
        if self.accurate is not None:
            return self.accurate.run_once(**options)
        return self.solver.step_solver.run_once(**options)

    def _accept(self):
        """Commit the solved trial step."""
        if self.accurate is not None:
            self.accurate.accept()
        else:
            self.solver.step_solver.accept_trial()

    def _accept_switches(self, switches, event_time, evaluation_time, settings, state_settings, references=None):
        """Commit simultaneous commands and reconcile at one physical instant."""
        if references is None:
            references = self.consistency.references(self.solver._cache())
        previous = [(sequence, float(sequence._event_command), value) for sequence, value in switches]
        for sequence, _, value in previous:
            sequence.accept_event(value)
        self.solver.network.time.value = event_time
        self.consistency.solve(
            self.solver._cache(), event_time, settings, state_settings,
            references,
        )
        self._probe_rates(event_time, settings, state_settings, references)
        self._record_switches(previous, event_time, evaluation_time)

    def _probe_rates(self, t, settings, state_settings, references):
        """Right-hand rates after a reconciliation restarted the derivative histories.

        The reconciled point read left-hand rates, so it is re-solved with the
        probed rates until both agree.
        """
        from fullflow.Solvers import rates

        context = rates.context_for(self.solver.network)
        if context is None or not context.nodes or not context.solving or context.allow_unknown:
            return
        cache = self.solver._cache()
        rates.initialize(
            context, self.solver, settings, state_settings,
            lambda: self.consistency.solve(cache, t, settings, state_settings, references, again=True),
            always=True,
        )

    def _record_switches(self, previous, event_time, evaluation_time):
        for sequence, old_value, value in previous:
            self._right_limits[sequence] = (float(event_time), float(evaluation_time))
            self.records.append({
                'time': float(event_time), 'sequence': sequence.name,
                'previous_value': old_value, 'value': float(value),
            })

    def _apply_boundary_switches(self, checkpoint, time_value, probe_time, settings, state_settings):
        """Check a one-sided command change without integrating the plant."""
        self._restore(checkpoint)
        cache = self.solver._cache()
        references = self.consistency.references(cache)
        self.solver.network.time.value = probe_time
        cache.set_transient_context(dt=0.0)
        cache.apply_sequence_commands(probe_time)
        self.solver.evaluator.run(
            max_passes=state_settings.max_passes,
            tolerance=state_settings.tolerance, cache=cache,
        )
        switches = self._requests(probe_time)
        if not switches:
            self._restore(checkpoint)
            return False
        self._accept_switches(switches, time_value, probe_time, settings, state_settings, references)
        self.solver.network.time.value = time_value
        return True

    def _refresh_commands(self, cache):
        self._command_version = cache.version
        self._commands = tuple(c for c in cache.component_list if getattr(c, '_command_entries', ()))
        self._starts = tuple((c, start) for c in self._commands for start in c._command_start_times())
        self._pending_sensor_commands = any(entry.condition_terms and not entry.is_active
                                            for c in self._commands for entry in c._command_entries)

    @staticmethod
    def _target_changed(before, after):
        try:
            return not np.allclose(before, after, rtol=1e-12, atol=1e-12, equal_nan=True)
        except (TypeError, ValueError):
            return not np.array_equal(before, after)

    def run_step(self, t_new, dt, settings, state_settings, sampled=()):
        """Integrate the left limit, then resolve accepted boundary commands."""
        cache = self.solver._cache()
        if self._command_version != cache.version:
            self._refresh_commands(cache)
        t_start = float(self.solver.network.time.value)
        commands = self._commands
        boundary = tuple(dict.fromkeys(c for c, start in self._starts
                         if start > t_start + self._time_resolution(start, t_start)
                         and abs(start-t_new) <= self._time_resolution(start, t_new)))
        pending_sensors = self._pending_sensor_commands
        sample_due = any(c.sample_due(t_new) for c in sampled)
        checkpoint = (OperatingCheckpoint(self.solver.network, cache, capture_signature=False)
                      if self.sequences or boundary or pending_sensors or sample_due else None)
        record_count = len(self.records)
        prior_right_limits = self._right_limits.copy()
        sensor_count = len(self.solver.network.sensor_event_list)
        try:
            for component in boundary:
                component._command_left_boundary = t_new
            try:
                diagnostics, localized, pending_switches = self._run_event_step(
                    t_new, dt, settings, state_settings,
                    checkpoint=None if boundary else checkpoint,
                )
            finally:
                for component in boundary:
                    component._command_left_boundary = None

            t = diagnostics.time
            cache = self.solver._cache()
            step_events = self.solver.network.check_sensor_conditions(t)
            events = list(step_events)
            due = tuple(c for c in sampled if c.sample_due(t))
            at_boundary = bool(boundary and abs(t-t_new) <= self._time_resolution(t, t_new))
            for _ in range(32):
                activate = bool(events and self._pending_sensor_commands)
                if events:
                    self.solver.network.activate_sequence_conditions(events)
                    self._refresh_commands(cache)
                    self.solver.step_solver.invalidate_equation_scales()
                if not (at_boundary or activate or due or pending_switches):
                    break

                references = self.consistency.references(cache)
                targets = {id(entry.target): entry.target for c in commands for entry in c._command_entries}
                targets.update({id(c.target): c.target for c in due})
                before = {key: cache._snapshot_value(state.value) if state.is_assigned else None
                          for key, state in targets.items()}
                pending = [(c, c.prepare_sample(t)) for c in due]
                previous = [(seq, float(seq._event_command), value) for seq, value in pending_switches]
                for seq, _, value in previous:
                    seq.accept_event(value)
                for c, prepared in pending:
                    if prepared is not None:
                        c.accept_sample(*prepared)
                cache.apply_sequence_commands(t)
                changed = bool(previous) or any(
                    self._target_changed(before[key], state.value if state.is_assigned else None)
                    for key, state in targets.items()
                )
                if not changed:
                    for c in commands:
                        for entry in c._command_entries:
                            entry.commit()
                    break

                self.consistency.solve(cache, t, settings, state_settings, references)
                self._probe_rates(t, settings, state_settings, references)
                self._record_switches(previous, t, t)
                localized = True
                at_boundary = False
                due = ()
                events = self.solver.network.check_sensor_conditions(t)
                step_events.extend(events)
                pending_switches = self._requests(t)
            else:
                raise TransientStepError('More than 32 command changes at one timestep boundary.')
            return diagnostics, localized, step_events
        except Exception:
            if checkpoint is not None:
                del self.records[record_count:]
                self._right_limits = prior_right_limits
                del self.solver.network.sensor_event_list[sensor_count:]
                self._restore(checkpoint)
                self._refresh_commands(self.solver._cache())
            raise

    def _run_event_step(self, t_new, dt, settings, state_settings, _boundary_passes=0, checkpoint=None):
        if not self.sequences:
            return self._step(
                t_new=t_new, dt=dt,
                least_squares_settings=settings, state_settings=state_settings,
            ), False, ()

        if _boundary_passes >= 32:
            raise TransientStepError(
                'More than 32 simultaneous or repeated Sequence switches at one timestep boundary.'
            )
        cache = self.solver._cache()
        original = checkpoint or OperatingCheckpoint(self.solver.network, cache, capture_signature=False)
        initial_record_count = len(self.records)
        prior_right_limits = self._right_limits.copy()
        t_start = original.time
        try:
            # An already-due switch is a zero-time mode change, not a transient step.
            if self._requests(t_start):
                if not self._apply_boundary_switches(
                    original, t_start, t_start, settings, state_settings,
                ):
                    raise TransientStepError(
                        f'Sequence command changed during the boundary check at t={t_start:.9g}.'
                    )
                diagnostics, _, pending = self._run_event_step(
                    t_new, dt, settings, state_settings, _boundary_passes + 1,
                )
                return diagnostics, True, pending

            start_x = cache.iteration_value_array()
            start_guards = self._guards()
            diagnostics = self._step(
                t_new=t_new, dt=dt, least_squares_settings=settings,
                state_settings=state_settings, commit=False,
            )
            if not self._requests(t_new):
                self._accept()
                return diagnostics, False, ()
            end_guards = self._guards()
            end_x = cache.iteration_value_array()
            prior_jacobian = self.solver.step_solver.event_jacobian_seed()
            # A step of a chosen accuracy is kept as it showed the switch; see ``AccurateSteps.keep_trial``.
            kept = self.accurate.keep_trial(diagnostics) if self.accurate is not None else None
            self._restore(original)
            low, high = t_start, t_new
            low_x, high_x = start_x, end_x
            low_guards, high_guards = start_guards, end_guards
            tolerance = max(1e-10, abs(dt) * 1e-6)
            boundary_resolution = self._time_resolution(t_start, t_new)
            # Probe the right limit at the frozen accepted plant state first.
            # A known-time setpoint jump must not enter the integration search.
            boundary_time = min(t_new, t_start + boundary_resolution)
            if boundary_time > t_start and self._apply_boundary_switches(
                original, t_start, boundary_time, settings, state_settings,
            ):
                diagnostics, _, pending = self._run_event_step(
                    t_new, dt, settings, state_settings, _boundary_passes + 1,
                )
                return diagnostics, True, pending
            # The same trial steps, solved in the compiled buffers while they can be.
            trials = self._event_trials(t_start, t_new, settings)
            # No step shorter than ``least`` is taken to a switch or left after one: a switch in
            # the last of the step is taken at its end, one right after its start that much later.
            least = self.shortest
            for iteration in range(40):
                if (high - low <= tolerance or t_new - low <= least or high - t_start <= least
                        or t_new - t_start < 2.0 * least):
                    break
                candidate_time = (
                    self._predict_time(low_guards, high_guards, low, high)
                    if iteration < 8 else 0.5 * (low+high)
                )
                candidate_time = min(max(candidate_time, t_start + least), t_new - least)
                if not low < candidate_time < high:
                    break
                self.probes += 1
                fraction = (candidate_time - low) / (high - low)
                guess = low_x + fraction * (high_x - low_x)
                found = trials(candidate_time, guess) if trials is not None else None
                if found is not None:
                    guards, candidate_x = found
                    requested = self._requests_from(candidate_time, guards)
                else:
                    trials = None
                    self._restore(original)
                    trial = self._step(
                        t_new=candidate_time, dt=candidate_time-t_start,
                        least_squares_settings=settings,
                        state_settings=state_settings, commit=False,
                        trial_guess=guess,
                        event_jacobian_seed=prior_jacobian,
                    )
                    prior_jacobian = self.solver.step_solver.event_jacobian_seed()
                    guards = self._guards()
                    candidate_x = cache.iteration_value_array()
                    requested = self._requests(candidate_time)
                    if requested and self.accurate is not None:
                        kept = self.accurate.keep_trial(trial)
                if requested:
                    high, high_guards, high_x = candidate_time, guards, candidate_x
                else:
                    low, low_guards, low_x = candidate_time, guards, candidate_x

            # A jump in external time-dependent commands can be bracketed right
            # beside an accepted step. Confirm it with frozen plant states before
            # treating it as a zero-duration event.
            if high - t_start <= boundary_resolution and self._apply_boundary_switches(
                original, t_start, high, settings, state_settings,
            ):
                diagnostics, _, pending = self._run_event_step(
                    t_new, dt, settings, state_settings, _boundary_passes + 1,
                )
                return diagnostics, True, pending

            self._restore(original)
            if kept is not None:
                diagnostics = self.accurate.use_trial(kept)
            else:
                diagnostics = self._step(
                    t_new=high, dt=high-t_start,
                    least_squares_settings=settings,
                    state_settings=state_settings, commit=False,
                    trial_guess=high_x,
                    event_jacobian_seed=prior_jacobian,
                )
            switches = self._requests(high)
            if not switches:
                raise TransientStepError(f'Could not reproduce Sequence switch at t={high:.9g}.')
            self._accept()
            return diagnostics, True, switches
        except Exception:
            del self.records[initial_record_count:]
            self._right_limits = prior_right_limits
            self._restore(original)
            raise
