"""Discrete command boundaries and zero-duration consistency solves."""

from __future__ import annotations

import math
import time

import numpy as np
from scipy.optimize import least_squares
from scipy.optimize._numdiff import approx_derivative

from fullflow.Exceptions import TransientStepError
from fullflow.Solvers.equation_scaling import EquationScaling
from fullflow.Solvers.linearization.checkpoints import OperatingCheckpoint
from .operations import _HAS_LEAST_SQUARES_CALLBACK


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
        self.reconciliation_residual_calls = 0
        self.reconciliation_scipy_solves = 0
        self.reconciliation_reported_jacobian_builds = 0
        self.reconciliation_scale_jacobian_builds = 0
        self.reconciliation_seconds = 0.0

    def initialize(self):
        for sequence in self.sequences:
            sequence.initialize_event()

    @staticmethod
    def _changed(a, b):
        return not math.isclose(float(a), float(b), rel_tol=1e-12, abs_tol=1e-12)

    @staticmethod
    def _time_resolution(*values):
        """Tolerance for representing one physical time with floating-point values."""
        scale = max(1.0, *(abs(float(value)) for value in values))
        return 64.0 * np.finfo(float).eps * scale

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

    def _predict_time(self, left, right, t_left, t_right):
        """Estimate a switching instant using cheap pure-function evaluations."""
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

    def _restore(self, checkpoint):
        checkpoint.restore()
        self.solver.step_solver.discard_trial()
        self.solver._cache().clear_sequence_command_pending()

    @staticmethod
    def _references(cache):
        return tuple(None if item.force_steady else float(item.state.value)
                     for item in cache.transient_items)

    def _reconcile(self, cache, t, settings, state_settings, references):
        started = time.perf_counter()
        try:
            self._reconcile_at_time(cache, t, settings, state_settings, references)
        finally:
            self.reconciliation_seconds += time.perf_counter() - started

    def _reconcile_at_time(self, cache, t, settings, state_settings, references):
        """Resolve a mode change while preserving integrated quantities."""
        if not cache.is_current():
            raise TransientStepError('A Sequence switch changed the network equation structure.')
        fixed = {id(item.variable): references[i] for i, item in enumerate(cache.transient_items)
                 if not item.force_steady and item.variable is item.state}
        fixed_values = tuple((state, fixed[id(state)]) for state in cache.iteration_variables if id(state) in fixed)
        variables = tuple(state for state in cache.iteration_variables if id(state) not in fixed)
        indices = tuple(i for i, item in enumerate(cache.transient_items)
                        if id(item.variable) not in fixed or item.force_steady)
        labels = cache.collect_residual_labels()
        labels = [labels[i] for i in indices] + labels[len(cache.transient_items):]
        mask = np.asarray([cache.transient_items[i].force_steady for i in indices]
                          + [True] * (len(labels) - len(indices)), dtype=bool)
        cache.set_transient_context(dt=0.0)

        def residual(values):
            self.reconciliation_residual_calls += 1
            for state, value in fixed_values:
                state.value = value
            for state, value in zip(variables, values):
                state.value = float(value)
            cache.apply_sequence_commands(t)
            self.solver.evaluator.run(
                max_passes=state_settings.max_passes,
                tolerance=state_settings.tolerance, cache=cache,
            )
            r = cache.collect_consistency_residuals(references, indices)
            if not cache.is_current() or len(r) != len(labels):
                raise TransientStepError('Sequence switch changed the equation structure.')
            return r

        current = np.asarray([float(s.value) for s in variables])
        remaining = residual(current)
        if not np.all(np.isfinite(remaining)):
            raise TransientStepError(f'Nonfinite consistency residual at Sequence switch t={t:.9g}.')
        scales = EquationScaling(mask)
        if variables and np.max(np.abs(remaining), initial=0.0) > settings.rtol:
            lower = np.asarray([float(s.lower_bound) for s in variables])
            upper = np.asarray([float(s.upper_bound) for s in variables])
            self.reconciliation_scale_jacobian_builds += 1
            first_jac = scales.initialize(
                residual, current, settings.jacobian_method,
                bounds=(lower, upper) if settings.solver_method != 'lm' else None,
            )
            remaining = residual(current)
            for _ in range(3):
                if np.max(np.abs(scales.residual(remaining)), initial=0.0) <= settings.rtol:
                    break
                scale = np.maximum(np.abs(current), 1.0)
                bounds = {} if settings.solver_method == 'lm' else {
                    'bounds': ((lower-current)/scale, (upper-current)/scale),
                }
                def scaled_residual(correction):
                    return scales.residual(residual(current + scale * correction))

                def jacobian(correction):
                    nonlocal first_jac
                    if first_jac is not None and not np.any(correction):
                        matrix = first_jac
                        first_jac = None
                        if np.all(np.isfinite(matrix)):
                            return matrix * scale[None, :] / scales.scales[:, None]
                    first_jac = None
                    return np.atleast_2d(approx_derivative(
                        scaled_residual, correction, method=settings.jacobian_method,
                        **bounds,
                    ))

                def accepted_iteration(intermediate_result):
                    values = np.asarray(intermediate_result.fun, dtype=float)
                    if np.max(np.abs(values), initial=0.0) <= settings.rtol:
                        raise StopIteration

                options = {}
                if _HAS_LEAST_SQUARES_CALLBACK and settings.solver_method != 'lm':
                    options['callback'] = accepted_iteration
                self.reconciliation_scipy_solves += 1
                sol = least_squares(
                    scaled_residual, np.zeros_like(current),
                    jac=jacobian if first_jac is not None else settings.jacobian_method,
                    method=settings.solver_method, **bounds, **options,
                    x_scale='jac', ftol=1e-12, xtol=1e-12, gtol=1e-12, max_nfev=100,
                )
                first_jac = None
                self.reconciliation_reported_jacobian_builds += int(sol.njev or 0)
                current = current + scale*sol.x
                remaining = residual(current)
        error = np.max(np.abs(scales.residual(remaining)), initial=0.0)
        if not np.isfinite(error) or error > settings.rtol:
            detail = ', '.join(f'{name}={value:.4g}' for name, value in
                               sorted(zip(labels, remaining), key=lambda p: -abs(p[1]))[:5])
            raise TransientStepError(
                f'Sequence switch consistency equations did not converge at t={t:.9g}: '
                f'max residual={error:.3e}; {detail}'
            )
        for item, reference in zip(cache.transient_items, references):
            if reference is None:
                continue
            value = float(item.state.value)
            tolerance = 0.0 if id(item.variable) in fixed else settings.rtol * max(abs(reference), 1.0)
            if not math.isfinite(value) or abs(value-reference) > tolerance:
                raise TransientStepError(f'Sequence switch did not preserve {item.state_label}.')
        # The right limit replaces the accepted point; it is not another step.
        cache.replace_previous_values()
        for component in cache.component_list:
            for entry in getattr(component, '_command_entries', ()):
                entry.commit()
        self.solver.step_solver.discard_trial()
        self.solver.step_solver.invalidate_equation_scales()

    def _accept_switches(self, switches, event_time, evaluation_time, settings, state_settings, references=None):
        """Commit simultaneous commands and reconcile at one physical instant."""
        if references is None:
            references = self._references(self.solver._cache())
        previous = [(sequence, float(sequence._event_command), value) for sequence, value in switches]
        for sequence, _, value in previous:
            sequence.accept_event(value)
        self.solver.network.time.value = event_time
        self._reconcile(
            self.solver._cache(), event_time, settings, state_settings,
            references,
        )
        self._record_switches(previous, event_time, evaluation_time)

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
        references = self._references(cache)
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

                references = self._references(cache)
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

                self._reconcile(cache, t, settings, state_settings, references)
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
            return self.solver.step_solver.run_once(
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
            diagnostics = self.solver.step_solver.run_once(
                t_new=t_new, dt=dt, least_squares_settings=settings,
                state_settings=state_settings, commit=False,
            )
            if not self._requests(t_new):
                self.solver.step_solver.accept_trial()
                return diagnostics, False, ()
            end_guards = self._guards()
            end_x = cache.iteration_value_array()
            prior_jacobian = self.solver.step_solver.event_jacobian_seed()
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
            for iteration in range(40):
                if high - low <= tolerance:
                    break
                candidate_time = (
                    self._predict_time(low_guards, high_guards, low, high)
                    if iteration < 8 else 0.5 * (low+high)
                )
                if not low < candidate_time < high:
                    break
                self._restore(original)
                self.probes += 1
                fraction = (candidate_time - low) / (high - low)
                guess = low_x + fraction * (high_x - low_x)
                self.solver.step_solver.run_once(
                    t_new=candidate_time, dt=candidate_time-t_start,
                    least_squares_settings=settings,
                    state_settings=state_settings, commit=False,
                    trial_guess=guess,
                    event_jacobian_seed=prior_jacobian,
                )
                prior_jacobian = self.solver.step_solver.event_jacobian_seed()
                guards = self._guards()
                candidate_x = cache.iteration_value_array()
                if self._requests(candidate_time):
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
            diagnostics = self.solver.step_solver.run_once(
                t_new=high, dt=high-t_start,
                least_squares_settings=settings,
                state_settings=state_settings, commit=False,
                trial_guess=high_x,
                event_jacobian_seed=prior_jacobian,
            )
            switches = self._requests(high)
            if not switches:
                raise TransientStepError(f'Could not reproduce Sequence switch at t={high:.9g}.')
            self.solver.step_solver.accept_trial()
            return diagnostics, True, switches
        except Exception:
            del self.records[initial_record_count:]
            self._right_limits = prior_right_limits
            self._restore(original)
            raise
