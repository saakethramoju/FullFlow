from __future__ import annotations

from dataclasses import dataclass, field
from copy import deepcopy
import inspect
import itertools
import math
from typing import TYPE_CHECKING, Callable, Any

import numpy as np
from fullflow.System.Components._trace import TraceType as _TraceType

from fullflow.Exceptions import SolverSetupError
from fullflow.System import Component, State
from fullflow.System.State import is_assignable_state_like, is_state_like, label_state_refs
from fullflow.System.StateArray import StateArray

if TYPE_CHECKING:
    from fullflow.System import Network


SEQUENCE_COMMAND_ROLE = "command"
SEQUENCE_COMMAND_MISSING = {"hold", "skip", "error"}
_COMMAND_TIME_EPS = 64.0 * np.finfo(float).eps


@dataclass(frozen=True, slots=True)
class SequenceCondition:
    """Reference to one named ``Sensor`` condition used by a sequence command or abort."""

    sensor: Any
    name: str

    @property
    def sensor_name(self) -> str:
        return str(getattr(self.sensor, "name", ""))

    @property
    def key(self) -> tuple[str, str]:
        return (self.sensor_name, str(self.name))

    @property
    def label(self) -> str:
        return f"{self.sensor_name}:{self.name}"


@dataclass(slots=True)
class SequenceCommand:
    """One pending or committed command managed by a ``Sequence``."""

    target: Any
    trace: Trace
    scale: Any = 1.0
    offset: Any = 0.0
    transform: Callable[[Any], Any] | None = None
    missing: str = "hold"
    condition: Any = None
    condition_sensor: Any = None
    condition_name: str | None = None
    condition_terms: tuple[SequenceCondition, ...] = ()
    satisfied_condition_keys: set[tuple[str, str]] = field(default_factory=set)
    satisfied_condition_times: dict[tuple[str, str], float] = field(default_factory=dict)
    activation_time: float | None = 0.0
    is_active: bool = True
    last_value: Any = None
    has_last_value: bool = False
    pending_value: Any = None
    has_pending_value: bool = False

    @property
    def name(self) -> str:
        return str(getattr(self.trace, "name", "command"))

    @property
    def role(self) -> str:
        return str(getattr(self.trace, "role", SEQUENCE_COMMAND_ROLE) or SEQUENCE_COMMAND_ROLE).lower().strip()

    def clear_pending(self) -> None:
        self.pending_value = None
        self.has_pending_value = False

    def set_pending(self, value: Any) -> None:
        self.pending_value = value
        self.has_pending_value = True

    def commit(self) -> None:
        if self.has_pending_value:
            self.last_value = self.pending_value
            self.has_last_value = True
        self.clear_pending()


@dataclass(slots=True)
class SequenceAbort:
    """Clean transient stop condition managed by a ``Sequence``."""

    condition: Any = None
    condition_sensor: Any = None
    condition_name: str | None = None
    condition_terms: tuple[SequenceCondition, ...] = ()
    satisfied_condition_keys: set[tuple[str, str]] = field(default_factory=set)
    satisfied_condition_times: dict[tuple[str, str], float] = field(default_factory=dict)
    trigger_time: float | None = None
    abort_time: float | None = None
    delay: float = 0.0
    message: str | None = None
    is_triggered: bool = False
    has_aborted: bool = False
    condition_state: Any = None


# Jumps of one instant are set in the order they were given.
_given = itertools.count()


def _samples_between(dt, period):
    """After how many samples a controller that is switched off is asked again whether it still is.

    About once in each ``dt``, and at the end of a step where that comes soon, so that being asked makes no more steps.
    """
    least = max(1, int(dt / period + 1e-9))
    for count in range(least, 10 * least + 1):
        steps = count * period / dt if dt > 0.0 else 1.0
        if steps > 0.5 and abs(steps - int(steps + 0.5)) <= 1e-9 * steps:
            return count
    return least


@dataclass(frozen=True, slots=True)
class SequenceJump:
    """A State that a ``Sequence`` gives a new value each time its target becomes 1."""

    state: State
    value: Any
    order: int = field(default_factory=lambda: next(_given), compare=False)


class Sequence(Component):
    """Transient schedules and user-defined feedback or switching control.

    Use it for valve timing, throttle profiles, controllers, and abort logic: commands
    can follow time, conditions on any state, or your own control law. It acts during
    transient solves and steady time sweeps; a plain steady solve ignores it."""

    _TRANSIENT_ONLY = True
    # A run with ``adaptive`` holds the command of a controller through each step it takes, and gives
    # it back at its end: what an operating point keeps leaves that out, so that it is saved and
    # linearized after the run as at any other time.
    _checkpoint_static = frozenset({"_step_held"})

    def __init__(
        self,
        name: str,
        network: Network,
        target: State | None = None,
        times=None,
        values=None,
        function: Callable[..., float] | None = None,
        inputs: list[Any] | tuple[Any, ...] | Any | None = None,
        event: bool = False,
        sample_rate: float | None = None,
        memory: Any = None,
        continuous: bool = False,
        active: State | None = None,
    ):
        self._continuous_feedback = bool(continuous)
        if continuous and (event or sample_rate is not None or function is None):
            raise ValueError(f"{name}: continuous=True requires a function without event or sample_rate.")
        self._event_enabled = bool(event)
        self._event_command = None
        self._step_held = False
        self._sample_enabled = sample_rate is not None
        if self._event_enabled and function is None:
            raise ValueError(f"{name}: event=True requires a function-based Sequence.")
        if self._sample_enabled:
            rate = float(sample_rate)
            if not math.isfinite(rate) or rate <= 0.0 or not math.isfinite(1.0 / rate):
                raise ValueError(f"{name}: sample_rate must be a finite positive frequency in Hz.")
            if rate > 1.0e10:
                raise ValueError(f"{name}: sample_rate is too high for reliable floating-point scheduling.")
            if function is None or event:
                raise ValueError(f"{name}: sampled Sequences require function=... and cannot use event=True.")
            if target is None:
                raise ValueError(f"{name}: sampled Sequences require an initialized target State.")
            self._sample_period = 1.0 / rate
        else:
            if memory is not None:
                raise ValueError(f"{name}: memory requires sample_rate.")
            self._sample_period = None
        if active is not None and not self._sample_enabled:
            raise ValueError(f"{name}: active requires sample_rate.")
        self._rests = 1
        self._sample_memory = deepcopy(memory)
        self._sample_origin = None
        self._sample_index = 1
        self._sample_command = None
        self._sample_pass_dt = False
        self._sample_pass_memory = False
        self._table_sequence = times is not None or values is not None
        self._function_sequence = function is not None
        self._has_primary_sequence = self._table_sequence or self._function_sequence
        self._input_list = self._normalize_inputs(inputs)
        # What says whether the controller is on is measured with the inputs of its function, as the last of them.
        self._has_active = active is not None
        if self._has_active:
            self._input_list += self._normalize_inputs([active])
        self._target_was_provided = target is not None
        self._active_in_transient = False
        self._command_left_boundary = None
        self._command_entries: list[SequenceCommand] = []
        self._abort_entries: list[SequenceAbort] = []
        self._jumps: list[SequenceJump] = []
        self._jump_armed = False
        self._shape = None

        self.setup()
        # Scheduling and memory are internal, not solver State inputs.
        del self.event
        del self.sample_rate
        del self.memory
        del self.continuous
        if not self._has_active:
            del self.active

        self.evaluate_in_pre_evaluation = True

        if self._table_sequence and self._function_sequence:
            raise ValueError(f"{self.name}: provide either times/values or function, not both.")

        if self._table_sequence and self._input_list:
            raise ValueError(f"{self.name}: tabular sequences cannot use inputs; use function=... instead.")

        if not self._has_primary_sequence:
            if self._target_was_provided:
                raise ValueError(
                    f"{self.name}: target was provided but no times/values or function was supplied. "
                    "Use Sequence.command(...) for command traces or provide a schedule."
                )
            return

        if not is_state_like(self.target):
            raise TypeError(f"{self.name}: target must be a State-like object.")
        # A StateArray is set whole: every command is as many numbers as it holds, at the same instant.
        self._shape = tuple(self.target.shape) if getattr(self.target, "_fullflow_state_array", False) else None

        if self._table_sequence:
            if times is None or values is None:
                raise ValueError(f"{self.name}: tabular sequences require both times and values.")

            time_map = np.asarray(self._read(self.times), dtype=float)
            value_map = np.asarray(self._read(self.values), dtype=float)

            if time_map.ndim != 1:
                raise ValueError(f"{self.name}: times must be one-dimensional.")

            if self._shape is None and value_map.ndim != 1:
                raise ValueError(f"{self.name}: values must be one-dimensional.")

            if self._shape is not None and value_map.shape[1:] != self._shape:
                raise ValueError(f"{self.name}: values must have a row of shape {self._shape} for each time, "
                                 f"as the target holds, and not shape {value_map.shape[1:]}.")

            if len(time_map) != len(value_map):
                raise ValueError(f"{self.name}: times and values must have the same length.")

            if len(time_map) < 2:
                raise ValueError(f"{self.name}: sequence requires at least two points.")

            sort_indices = np.argsort(time_map)
            time_map = time_map[sort_indices]
            value_map = value_map[sort_indices]

            if np.any(np.diff(time_map) <= 0.0):
                raise ValueError(f"{self.name}: times must be strictly increasing.")

            self.times.value = time_map
            self.values.value = value_map

        if self._function_sequence:
            if not callable(self._read(self.function)):
                raise TypeError(f"{self.name}: function must be callable.")
            if not self._event_enabled and not self._sample_enabled and any(item is self.target for item in self._input_list):
                self._step_held = True
            if self._sample_enabled:
                try:
                    signature = inspect.signature(self._read(self.function))
                    params = signature.parameters
                    flexible = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
                    self._sample_pass_dt = flexible or 'dt' in params
                    self._sample_pass_memory = flexible or 'memory' in params or memory is not None
                except (TypeError, ValueError):
                    self._sample_pass_dt = memory is not None
                    self._sample_pass_memory = memory is not None
                if not self.target.is_assigned:
                    raise ValueError(f"{self.name}: sampled target State must have an initial command value.")
                self._sample_command = self._command(self.target.value)
                if not np.all(np.isfinite(self._sample_command)):
                    raise ValueError(f"{self.name}: sampled target State must have a finite initial command.")

        if not self._target_was_provided:
            self.target.value = self._command(self._sequenced_value())

    @property
    def _command_list(self) -> tuple[SequenceCommand, ...]:
        """Registered command-trace entries."""
        return tuple(self._command_entries)

    @staticmethod
    def _trace_role(trace: Trace) -> str:
        return str(getattr(trace, "role", SEQUENCE_COMMAND_ROLE) or SEQUENCE_COMMAND_ROLE).lower().strip()

    @staticmethod
    def _validate_trace_object(sequence_name: str, trace: Any) -> None:
        if not isinstance(trace, _TraceType):
            raise SolverSetupError(
                f"Sequence {sequence_name!r} command trace must be a Trace made with fullflow.plotting. "
                f"Got {type(trace).__name__}."
            )

    @classmethod
    def _validate_command_trace(cls, sequence_name: str, trace: Trace) -> None:
        cls._validate_trace_object(sequence_name, trace)
        role = cls._trace_role(trace)
        if role != SEQUENCE_COMMAND_ROLE:
            raise SolverSetupError(
                f"Sequence {sequence_name!r} command trace must have role='command'. "
                f"Trace {getattr(trace, 'name', '<unnamed>')!r} has role={role!r}."
            )

    @staticmethod
    def _trace_arrays_for(trace: Trace, sequence_name: str) -> tuple[np.ndarray, np.ndarray]:
        x_array = np.asarray(getattr(trace, "x", []), dtype=float)
        y_array = np.asarray(getattr(trace, "y", []), dtype=float)

        if x_array.ndim != 1 or y_array.ndim != 1:
            raise SolverSetupError(
                f"Sequence {sequence_name!r} command Trace {getattr(trace, 'name', '<unnamed>')!r} "
                "x and y arrays must be one-dimensional."
            )

        if x_array.shape != y_array.shape:
            raise SolverSetupError(
                f"Sequence {sequence_name!r} command Trace {getattr(trace, 'name', '<unnamed>')!r} "
                f"x and y arrays must have the same length. Got {len(x_array)} and {len(y_array)}."
            )

        if len(x_array) == 0:
            raise SolverSetupError(
                f"Sequence {sequence_name!r} command Trace {getattr(trace, 'name', '<unnamed>')!r} is empty."
            )

        if not np.all(np.isfinite(x_array)):
            raise SolverSetupError(
                f"Sequence {sequence_name!r} command Trace {getattr(trace, 'name', '<unnamed>')!r} "
                "time values must be finite."
            )

        if len(x_array) > 1 and np.any(np.diff(x_array) <= 0.0):
            raise SolverSetupError(
                f"Sequence {sequence_name!r} command Trace {getattr(trace, 'name', '<unnamed>')!r} "
                "time values must be strictly increasing."
            )

        return x_array, y_array

    def command(
        self,
        target: Any = None,
        trace: Trace | None = None,
        *,
        condition: Any = None,
        scale: Any = 1.0,
        offset: Any = 0.0,
        transform: Callable[[Any], Any] | None = None,
        missing: str = "hold",
    ) -> SequenceCommand:
        """Replay a command Trace into an assignable State-like target."""
        if target is None:
            raise SolverSetupError(f"Sequence {self.name!r} command target is required.")
        if trace is None:
            raise SolverSetupError(f"Sequence {self.name!r} command trace is required.")
        self._validate_command_trace(self.name, trace)

        if not is_assignable_state_like(target):
            raise SolverSetupError(
                f"Sequence {self.name!r} command target must be an assignable State-like object. "
                f"Got {type(target).__name__}."
            )

        if transform is not None and not callable(transform):
            raise SolverSetupError(f"Sequence {self.name!r} command transform must be callable or None.")

        missing = str(missing).lower().strip()
        if missing not in SEQUENCE_COMMAND_MISSING:
            valid = ", ".join(repr(item) for item in sorted(SEQUENCE_COMMAND_MISSING))
            raise SolverSetupError(
                f"Sequence {self.name!r} command missing must be one of {valid}. Got {missing!r}."
            )

        self._trace_arrays_for(trace, self.name)
        condition_sensor, condition_name, condition_terms, activation_time, is_active = self._normalize_command_condition(condition)
        label_state_refs(target, f"{self.name}:command:{getattr(trace, 'name', 'command')}")

        entry = SequenceCommand(
            target=target,
            trace=trace,
            scale=scale,
            offset=offset,
            transform=transform,
            missing=missing,
            condition=condition,
            condition_sensor=condition_sensor,
            condition_name=condition_name,
            condition_terms=condition_terms,
            activation_time=activation_time,
            is_active=is_active,
        )
        self._command_entries.append(entry)
        self.network._mark_structure_changed()
        return entry

    def abort(
        self,
        condition: Any = None,
        *,
        delay: float = 0.0,
        message: str | None = None,
    ) -> SequenceAbort:
        """Stop the transient cleanly when a Sequence condition is satisfied.

        The condition may be a State: the run stops when it is 1, at the end of the step
        where it became 1, or at the located instant where a Sequence with ``event=True``
        made it 1.
        """
        try:
            delay = float(delay)
        except Exception as error:
            raise SolverSetupError(f"Sequence {self.name!r} abort delay must be numeric.") from error

        if not math.isfinite(delay) or delay < 0.0:
            raise SolverSetupError(f"Sequence {self.name!r} abort delay must be finite and non-negative.")

        if is_state_like(condition):
            if type(condition) is not State or condition._array_shape is not None:
                raise SolverSetupError(f"Sequence {self.name!r} abort condition must be a State that holds one number.")
            entry = SequenceAbort(condition=condition, condition_state=condition, delay=delay, message=message)
            self._abort_entries.append(entry)
            self.network._mark_structure_changed()
            return entry

        condition_sensor, condition_name, condition_terms, activation_time, is_active = self._normalize_command_condition(condition)

        abort_time = None
        trigger_time = None
        is_triggered = False

        if condition_sensor is None:
            trigger_time = 0.0 if activation_time is None else float(activation_time)
            abort_time = trigger_time + delay
            is_triggered = True

        entry = SequenceAbort(
            condition=condition,
            condition_sensor=condition_sensor,
            condition_name=condition_name,
            condition_terms=condition_terms,
            trigger_time=trigger_time,
            abort_time=abort_time,
            delay=delay,
            message=message,
            is_triggered=is_triggered,
        )
        self._abort_entries.append(entry)
        self.network._mark_structure_changed()
        return entry

    def jump(self, state: State, value: Any) -> None:
        """Give ``state`` a new value each time the target of this Sequence goes from 0 to 1.

        ``value`` is a number, a State or an expression, worked out from the values just
        before that instant, as are all jumps of the same instant. With ``event=True``
        the jump is at the located instant, otherwise at the end of the step::

            BOUNCE.jump(SPEED, -0.8 * SPEED)
        """
        if not self._has_primary_sequence:
            raise SolverSetupError(f"Sequence {self.name!r} has no target, and a jump follows its target.")
        if self._shape is not None:
            raise SolverSetupError(f"Sequence {self.name!r} sets a StateArray, and a jump follows a target "
                                   "that goes from 0 to 1: give the jump to a Sequence of one number.")
        if type(state) is not State or state._array_shape is not None:
            raise SolverSetupError(
                f"Sequence {self.name!r} can make only a State that holds one number jump, "
                f"and not {self._target_label(state)}.")
        if not is_state_like(value):
            try:
                value = float(value)
            except (TypeError, ValueError):
                raise SolverSetupError(
                    f"Sequence {self.name!r}: a jump takes a number, a State or an expression, "
                    f"and not {type(value).__name__}.") from None
            if not math.isfinite(value):
                raise SolverSetupError(f"Sequence {self.name!r}: a jump to {value} is not a finite number.")
        self._jumps.append(SequenceJump(state, value))
        self.network._mark_structure_changed()

    def _jumps_due(self) -> bool:
        """Whether the jumps are due at an accepted point: the target is 1 and was 0 since the last ones."""
        if not self._jumps:
            return False
        target = self.target.value
        if target == 0:
            self._jump_armed = True
        elif target == 1 and self._jump_armed:
            self._jump_armed = False
            return True
        return False

    def set_transient_context(self, *, dt: float) -> None:
        """Receive timestep-level information from the transient solver."""
        super().set_transient_context(dt=dt)
        self._active_in_transient = True

    def pre_evaluation(self):
        """Run pre-residual bookkeeping before component evaluation."""
        if self._active_in_transient and self._read(self.evaluate_in_pre_evaluation):
            self._apply_due_commands()

    def evaluate_states(self):
        if not self._active_in_transient:
            return

        self._apply_due_commands()

    def _apply_due_commands(self, time_value: float | None = None) -> None:
        """Apply this Sequence's commands at the current transient time."""
        if not self._active_in_transient:
            return

        if time_value is None:
            time_value = self._network_time()
        time_value = float(time_value)

        if self._has_primary_sequence and self._shape is not None:
            self._apply_array(time_value)
        elif self._has_primary_sequence:
            if self._sample_enabled:
                self.target.value = self._sample_command
            elif self._event_enabled:
                if self._event_command is None:
                    self._event_command = self._held_command(time_value)
                self.target.value = self._event_command
            elif self._step_held:
                self.target.value = self._previous_input_value(self.target)
            else:
                self.target.value = float(self._sequenced_value(time_value=time_value))

        for entry in self._command_entries:
            self._apply_command(entry, time_value)

    def _initialize_sampling(self, time_value: float, dt: float = 0.0) -> None:
        """Start the clock at the accepted initial point; hold the initial target."""
        if not self._sample_enabled:
            return
        # A controller that is switched off is asked at every so many samples, about once in each ``dt``.
        before, self._rests = self._rests, _samples_between(dt, self._sample_period)
        origin, index = self._sample_origin, self._sample_index
        off = None
        if self._has_active and origin is not None and time_value >= origin:
            elapsed = (time_value - origin) / self._sample_period
            passed = math.floor(elapsed + 1e-12 * max(1.0, elapsed))
            if index > passed + 1 and index == (passed // before + 1) * before:
                # It was off as the last solve ended, with its next sample some way ahead.
                off = (passed // self._rests + 1) * self._rests
        self._sample_origin = float(time_value)
        self._sample_index = 1
        self._sample_command = float(self.target.value) if self._shape is None else self._command(self.target.value)
        loaded = self.__dict__.get("_loaded_sample")
        if loaded is not None and loaded[0] == time_value:
            # A saved point can lie between two samples.
            self._sample_origin = loaded[1]
            elapsed = (time_value - loaded[1]) / self._sample_period
            self._sample_index = math.floor(elapsed + 1e-12 * max(1.0, abs(elapsed))) + 1
        elif origin is not None:
            # A solve that goes on from where the last one ended keeps its clock.
            last = origin + (index - 1) * self._sample_period
            if off is not None or last <= time_value < last + self._sample_period:
                self._sample_origin, self._sample_index = origin, off or index

    @property
    def _law_inputs(self):
        """The inputs that the function is given."""
        return self._input_list[:-1] if self._has_active else self._input_list

    def _index_after(self, measured) -> int:
        """The index of the sample after the one that measured ``measured``; see ``_rests``."""
        every = self._rests if self._has_active and measured[-1] == 0 else 1
        return (self._sample_index // every + 1) * every

    def _next_sample_time(self) -> float | None:
        """Compute the next exact clock time without accumulating time drift."""
        if self._sample_origin is None:
            return None
        return self._sample_origin + self._sample_index * self._sample_period

    def _sample_due(self, time_value: float) -> bool:
        origin = self._sample_origin
        if origin is None:
            return False
        # ``_next_sample_time``, worked out here: this is asked at every step.
        next_time = origin + self._sample_index * self._sample_period
        return abs(time_value - next_time) <= 1e-12 * max(1.0, abs(next_time), abs(time_value))

    def _prepare_sample(self, time_value: float):
        """Evaluate once from an accepted plant state, without committing memory."""
        if not self._sample_due(time_value):
            return None
        measured = [self._read(item) for item in self._input_list]
        return *self._sample_with(time_value, measured), self._index_after(measured)

    def _sample_from_inputs(self, time_value: float, measured):
        """``_sample_with`` for the numbers of the inputs, with each number of an array on its own."""
        return self._sample_with(time_value, self._grouped(measured))

    def _sample_with(self, time_value: float, measured):
        """The command and memory a sample gives for the measured inputs, without committing them.

        What the function raises is raised at once: the sample is at its time, whatever step reaches it.
        """
        try:
            return self._sampled(time_value, measured)
        except Exception as error:
            from fullflow.Solvers.origin import at_once

            at_once(error, f"by the function of the Sequence {self.name!r} at its sample at t = {time_value:.9g}")
            raise

    def _sampled(self, time_value: float, measured):
        kwargs = {}
        if self._sample_pass_dt:
            kwargs['dt'] = self._sample_period
        if self._sample_pass_memory:
            kwargs['memory'] = deepcopy(self._sample_memory)
        if self._sample_origin is not None:
            # The time of the sample itself, which is due. Steps add up to it within rounding,
            # and a law that asks whether its time has come would be one sample late with the sum.
            time_value = self._sample_origin + self._sample_index * self._sample_period
        if self._has_active:
            measured = measured[:-1]
        result = self._read(self.function)(float(time_value), *measured, **kwargs)
        if self._sample_pass_memory:
            if not isinstance(result, tuple) or len(result) != 2:
                raise SolverSetupError(
                    f"{self.name}: stateful sampled function must return (command, new_memory)."
                )
            command, new_memory = result
        else:
            command, new_memory = result, None
        if self._shape is not None:
            return self._array_request(command), deepcopy(new_memory)
        command = float(command)
        if not math.isfinite(command):
            raise SolverSetupError(f"{self.name}: sampled function returned a nonfinite command.")
        return command, deepcopy(new_memory)

    def _accept_sample(self, value, memory, index) -> None:
        """Commit exactly one accepted sample, with no extra nonlinear solve."""
        self._sample_command = value
        self.target.value = value
        self._sample_memory = memory
        self._sample_index = index

    def _initialize_event(self) -> None:
        """Latch an initial discrete command from the current accepted State."""
        if not self._event_enabled:
            return
        self._event_command = None
        self._event_command = self._event_request(float(self._network_time()))
        self.target.value = self._event_command

    def _event_inputs(self):
        """The current guard inputs, without changing the latched command."""
        return tuple(
            self._event_command if item is self.target and self._event_command is not None
            else self._read(item)
            for item in self._input_list
        )

    def _event_probe_inputs(self):
        """Return current guard inputs, with each number of an array on its own: see ``_grouped``."""
        return tuple(self._numbers(self._event_inputs()))

    def _measured(self):
        """The numbers that a sample measures, with each number of an array on its own."""
        return np.array(self._numbers(self._read(item) for item in self._input_list), dtype=float)

    @staticmethod
    def _numbers(values):
        found = []
        for value in values:
            if type(value) is np.ndarray and value.ndim:
                found.extend(value.ravel().tolist())
            else:
                found.append(value)
        return found

    def _input_shapes(self):
        """The shape of each input that holds an array, and None for any other."""
        return [item.shape if type(item) is StateArray else
                (item._array_shape or None) if type(item) is State else None for item in self._input_list]

    def _input_count(self) -> int:
        """How many numbers the inputs hold."""
        return sum(1 if shape is None else math.prod(shape) for shape in self._input_shapes())

    def _grouped(self, values):
        """The inputs as the function takes them, from ``values`` with each number of an array on its own."""
        shapes = self._input_shapes()
        if not any(shapes):
            return values
        found, at = [], 0
        for item, shape in zip(self._input_list, shapes):
            if shape is None:
                found.append(values[at])
                at += 1
                continue
            size = math.prod(shape)
            array = np.array(values[at:at + size]).reshape(shape)
            # Python gives a function the array that a State holds: a copy of it may only be read.
            array.flags.writeable = type(item) is StateArray
            found.append(array)
            at += size
        return found

    def _event_request_from_inputs(self, time_value, values):
        """Probe a discrete function using the numbers ``_event_probe_inputs`` gives, without changing States."""
        return self._event_request_with(time_value, self._grouped(values))

    def _event_request_with(self, time_value, values):
        """What a discrete function asks for with ``values``, its inputs as it takes them."""
        if self._shape is not None:
            return self._array_request(self._read(self.function)(float(time_value), *values))
        value = float(self._read(self.function)(float(time_value), *values))
        if not math.isfinite(value):
            raise SolverSetupError(f"{self.name}: event function returned a nonfinite command.")
        return value

    def _array_request(self, value):
        command = self._command(value)
        if not np.all(np.isfinite(command)):
            raise SolverSetupError(f"{self.name}: its function returned a nonfinite command.")
        return command

    def _event_request(self, time_value: float) -> float:
        """Evaluate a pure discrete function at a converged candidate solution."""
        if not self._event_enabled:
            raise ValueError("Only event-enabled functions have event requests.")
        return self._event_request_with(time_value, self._event_inputs())

    def _accept_event(self, command: float) -> None:
        """Commit the discrete mode exactly once at a located event boundary."""
        if not self._event_enabled:
            raise ValueError("Only event-enabled functions can accept an event.")
        if self._shape is not None:
            self._event_command = self.target.value = self._command(command)
            return
        self._event_command = float(command)
        self.target.value = self._event_command
        if self._event_command == 0:
            # A target that was 0 for an instant has jumps due when it becomes 1 again.
            self._jump_armed = True

    def _commit_commands(self) -> None:
        """Commit valid command samples after an accepted timestep."""
        if self._step_held and self._shape is not None:
            self.target.value = self._command(self._sequenced_value())
            self._store_target_previous()
        elif self._step_held:
            self.target.value = float(self._sequenced_value())
            self.target._store_previous()
        for entry in self._command_entries:
            entry.commit()

    def _clear_command_pending(self) -> None:
        """Clear unaccepted command samples."""
        for entry in self._command_entries:
            entry.clear_pending()

    @staticmethod
    def _same_command_time(a, b):
        return math.isclose(a, b, rel_tol=0.0, abs_tol=_COMMAND_TIME_EPS * max(1.0, abs(a), abs(b)))

    def _command_start(self, entry):
        if entry.activation_time is None or (entry.condition_terms and not entry.is_active):
            return None
        x, _ = self._trace_arrays_for(entry.trace, self.name)
        return max(float(entry.activation_time), float(entry.activation_time) + float(x[0]))

    def _command_start_times(self):
        return tuple(start for entry in self._command_entries
                     if (start := self._command_start(entry)) is not None)

    def _command_breakpoints(self) -> tuple[float, ...]:
        """Return finite command Trace time points for timestep snapping."""
        breakpoints: set[float] = set()

        for entry in self._command_entries:
            try:
                x_array, _ = self._trace_arrays_for(entry.trace, self.name)
            except Exception:
                continue

            offset = 0.0
            if entry.condition_sensor is None and entry.activation_time is not None:
                offset = float(entry.activation_time)
            elif entry.is_active and entry.activation_time is not None:
                offset = float(entry.activation_time)
            else:
                continue

            start = self._command_start(entry)
            if start is not None:
                breakpoints.add(start)
            for time_value in x_array:
                value = offset + float(time_value)
                if math.isfinite(value):
                    breakpoints.add(value)

        return tuple(sorted(breakpoints))

    def _command_trace_records(self) -> list[dict[str, Any]]:
        """Return command Trace definitions for HDF5 export."""
        rows: list[dict[str, Any]] = []

        for entry in self._command_entries:
            try:
                x_array, y_array = self._trace_arrays_for(entry.trace, self.name)
            except Exception:
                x_array = np.asarray(getattr(entry.trace, "x", []), dtype=float)
                y_array = np.asarray(getattr(entry.trace, "y", []), dtype=float)

            rows.append(
                {
                    "sequence": self.name,
                    "trace": entry.name,
                    "role": entry.role,
                    "target": self._target_label(entry.target),
                    "missing": entry.missing,
                    "condition": self._condition_label(entry),
                    "condition_sensor": self._condition_sensor_label(entry),
                    "condition_name": self._condition_name_label(entry),
                    "activation_time": math.nan if entry.activation_time is None else float(entry.activation_time),
                    "scale": self._read(entry.scale),
                    "offset": self._read(entry.offset),
                    "has_transform": entry.transform is not None,
                    "x": x_array,
                    "y": y_array,
                }
            )

        return rows

    @staticmethod
    def _is_missing(value: Any) -> bool:
        if value is None:
            return True
        if isinstance(value, (bool, np.bool_)):
            return False
        try:
            return not math.isfinite(float(value))
        except Exception:
            return False

    def _condition_activation_time(
        self, entry: SequenceCommand | SequenceAbort, event_times: dict[tuple[str, str], float],
    ) -> float | None:
        self._record_satisfied_conditions(
            terms=entry.condition_terms,
            satisfied_keys=entry.satisfied_condition_keys,
            satisfied_times=entry.satisfied_condition_times,
            event_times=event_times,
        )
        if self._all_conditions_satisfied(entry.condition_terms, entry.satisfied_condition_keys):
            return max(entry.satisfied_condition_times.values(), default=self._network_time())
        return None

    def _activate_condition_commands(self, events: list[Any]) -> None:
        """Activate commands whose Sensor conditions occurred on accepted steps."""
        if not events:
            return

        event_times = self._event_time_map(events)

        for entry in self._command_entries:
            if not entry.condition_terms or entry.is_active:
                continue

            activation_time = self._condition_activation_time(entry, event_times)
            if activation_time is None:
                continue
            entry.activation_time = activation_time
            entry.is_active = True
            entry.clear_pending()
            entry.has_last_value = False
            entry.last_value = None

    def _activate_condition_aborts(self, events: list[Any]) -> None:
        """Arm clean abort rules whose Sensor conditions occurred on accepted steps."""
        if not events:
            return

        event_times = self._event_time_map(events)

        for entry in self._abort_entries:
            if not entry.condition_terms or entry.is_triggered:
                continue

            trigger_time = self._condition_activation_time(entry, event_times)
            if trigger_time is None:
                continue
            entry.trigger_time = trigger_time
            entry.abort_time = trigger_time + float(entry.delay)
            entry.is_triggered = True

    def _arm_state_aborts(self, time_value: float) -> None:
        """Arm the abort rules whose State is 1 at ``time_value``, an accepted point."""
        for entry in self._abort_entries:
            state = entry.condition_state
            if state is None or entry.is_triggered or entry.has_aborted:
                continue
            try:
                reached = state.value == 1
            except Exception:
                continue
            if reached is True or (type(reached) is np.bool_ and bool(reached)):
                entry.trigger_time = time_value
                entry.abort_time = time_value + float(entry.delay)
                entry.is_triggered = True

    def _next_abort_time(self, current_time: float | None = None) -> float | None:
        """Return the next clean abort time requested by this Sequence."""
        if current_time is None:
            current_time = self._network_time()
        current_time = float(current_time)
        self._arm_state_aborts(current_time)
        tolerance = 1.0e-12 * max(1.0, abs(current_time))

        candidates: list[float] = []
        for entry in self._abort_entries:
            if entry.has_aborted or not entry.is_triggered or entry.abort_time is None:
                continue
            abort_time = float(entry.abort_time)
            if math.isfinite(abort_time) and abort_time >= current_time - tolerance:
                candidates.append(abort_time)

        if not candidates:
            return None
        return min(candidates)

    def _check_abort(self, time_value: float | None = None) -> dict[str, Any] | None:
        """Return an abort record if any clean abort rule is due."""
        if time_value is None:
            time_value = self._network_time()
        time_value = float(time_value)
        self._arm_state_aborts(time_value)
        tolerance = 1.0e-12 * max(1.0, abs(time_value))

        due_entries = []
        for entry in self._abort_entries:
            if entry.has_aborted or not entry.is_triggered or entry.abort_time is None:
                continue
            abort_time = float(entry.abort_time)
            if math.isfinite(abort_time) and abort_time <= time_value + tolerance:
                due_entries.append(entry)

        if not due_entries:
            return None

        entry = min(due_entries, key=lambda item: float(item.abort_time or time_value))
        entry.has_aborted = True
        return {
            "status": "aborted",
            "sequence": self.name,
            "time": float(entry.abort_time if entry.abort_time is not None else time_value),
            "trigger_time": math.nan if entry.trigger_time is None else float(entry.trigger_time),
            "delay": float(entry.delay),
            "condition": self._abort_condition_label(entry),
            "condition_sensor": self._condition_sensor_label(entry),
            "condition_name": self._condition_name_label(entry),
            "message": entry.message or f"Sequence {self.name!r} requested abort.",
        }

    def _reset_command_history(self) -> None:
        """Reset one-run command activation memory without changing configured commands."""
        for entry in self._command_entries:
            entry.clear_pending()
            entry.has_last_value = False
            entry.last_value = None
            entry.satisfied_condition_keys.clear()
            entry.satisfied_condition_times.clear()

            if entry.condition_terms:
                entry.is_active = False
                entry.activation_time = None
            elif entry.activation_time is None:
                entry.activation_time = 0.0
                entry.is_active = True
            elif float(entry.activation_time) == 0.0:
                entry.is_active = True
            else:
                entry.is_active = False

    def _reset_abort_history(self) -> None:
        """Reset one-run abort state without changing configured abort rules."""
        for entry in self._abort_entries:
            entry.has_aborted = False
            if entry.condition_state is not None:
                entry.is_triggered = False
                entry.trigger_time = None
                entry.abort_time = None
            elif entry.condition_terms:
                entry.is_triggered = False
                entry.trigger_time = None
                entry.abort_time = None
                entry.satisfied_condition_keys.clear()
                entry.satisfied_condition_times.clear()
            else:
                start_time = 0.0 if entry.trigger_time is None else float(entry.trigger_time)
                entry.trigger_time = start_time
                entry.abort_time = start_time + float(entry.delay)
                entry.is_triggered = True

    def _go_on_aborts(self) -> None:
        """Keep the aborts of the last run for one that goes on from it: an armed one stays armed."""
        for entry in self._abort_entries:
            # It ended the last run where this one starts.
            entry.has_aborted = False

    @staticmethod
    def _abort_condition_label(entry: SequenceAbort) -> str:
        return Sequence._condition_label_at(entry, entry.trigger_time)

    @staticmethod
    def _is_single_sensor_condition(condition: Any) -> bool:
        if not isinstance(condition, (tuple, list)) or len(condition) != 2:
            return False
        sensor, _ = condition
        return callable(getattr(type(sensor), "_has_condition", None))

    def _make_condition_term(self, item: Any) -> SequenceCondition:
        if not self._is_single_sensor_condition(item):
            raise SolverSetupError(
                f"Sequence {self.name!r} condition entries must be (Sensor, condition_name). "
                f"Got {type(item).__name__}."
            )

        sensor, condition_name = item
        condition_name = str(condition_name)
        _has_condition = getattr(type(sensor), "_has_condition", None)
        if not _has_condition(sensor, condition_name):
            raise SolverSetupError(
                f"Sequence {self.name!r} command condition {condition_name!r} was not found on "
                f"Sensor {getattr(sensor, 'name', '<unnamed>')!r}."
            )
        return SequenceCondition(sensor=sensor, name=condition_name)

    def _normalize_condition_terms(self, condition: Any) -> tuple[SequenceCondition, ...]:
        if self._is_single_sensor_condition(condition):
            return (self._make_condition_term(condition),)

        if isinstance(condition, (tuple, list)) and condition:
            terms = tuple(self._make_condition_term(item) for item in condition)
            seen: set[tuple[str, str]] = set()
            for term in terms:
                if term.key in seen:
                    raise SolverSetupError(
                        f"Sequence {self.name!r} condition {term.label!r} was listed more than once."
                    )
                seen.add(term.key)
            return terms

        raise SolverSetupError(
            f"Sequence {self.name!r} command condition must be None, a start time, "
            "(Sensor, condition_name), or a list/tuple of (Sensor, condition_name) pairs."
        )

    def _normalize_command_condition(self, condition: Any) -> tuple[Any, str | None, tuple[SequenceCondition, ...], float | None, bool]:
        if condition is None:
            return None, None, (), 0.0, True

        if isinstance(condition, (int, float, np.integer, np.floating)):
            start_time = float(condition)
            if not math.isfinite(start_time):
                raise SolverSetupError(f"Sequence {self.name!r} command condition time must be finite.")
            return None, None, (), start_time, False

        terms = self._normalize_condition_terms(condition)
        if len(terms) == 1:
            return terms[0].sensor, terms[0].name, terms, None, False
        return None, None, terms, None, False

    @staticmethod
    def _event_time_map(events: list[Any]) -> dict[tuple[str, str], float]:
        event_times: dict[tuple[str, str], float] = {}
        for event in events:
            key = (str(getattr(event, "sensor", "")), str(getattr(event, "trace", "")))
            try:
                event_time = float(getattr(event, "time"))
            except Exception:
                event_time = math.nan
            if not math.isfinite(event_time):
                continue
            previous = event_times.get(key)
            if previous is None or event_time > previous:
                event_times[key] = event_time
        return event_times

    @staticmethod
    def _record_satisfied_conditions(
        *,
        terms: tuple[SequenceCondition, ...],
        satisfied_keys: set[tuple[str, str]],
        satisfied_times: dict[tuple[str, str], float],
        event_times: dict[tuple[str, str], float],
    ) -> None:
        for term in terms:
            event_time = event_times.get(term.key)
            if event_time is None:
                continue
            satisfied_keys.add(term.key)
            satisfied_times[term.key] = event_time

    @staticmethod
    def _all_conditions_satisfied(
        terms: tuple[SequenceCondition, ...],
        satisfied_keys: set[tuple[str, str]],
    ) -> bool:
        return all(term.key in satisfied_keys for term in terms)

    def _command_is_active(self, entry: SequenceCommand, time_value: float) -> bool:
        if entry.condition_terms:
            return bool(entry.is_active and entry.activation_time is not None)

        if entry.activation_time is None:
            entry.activation_time = 0.0

        if not entry.is_active and (time_value >= float(entry.activation_time)
                                    or self._same_command_time(time_value, float(entry.activation_time))):
            entry.is_active = True

        return bool(entry.is_active)

    @staticmethod
    def _condition_label_at(entry: SequenceCommand | SequenceAbort, time_value: float | None) -> str:
        state = getattr(entry, "condition_state", None)
        if state is not None:
            labels = getattr(state, "_labels", None)
            return f"state:{labels[0]}" if labels else "state"
        if entry.condition_terms:
            if len(entry.condition_terms) == 1:
                return entry.condition_terms[0].label
            labels = ", ".join(term.label for term in entry.condition_terms)
            return f"all({labels})"
        if time_value is not None and float(time_value) != 0.0:
            return f"time:{float(time_value):.9g}"
        return "immediate"

    @staticmethod
    def _condition_label(entry: SequenceCommand) -> str:
        return Sequence._condition_label_at(entry, entry.activation_time)

    @staticmethod
    def _condition_sensor_label(entry: SequenceCommand | SequenceAbort) -> str:
        return ",".join(term.sensor_name for term in entry.condition_terms)

    @staticmethod
    def _condition_name_label(entry: SequenceCommand | SequenceAbort) -> str:
        return ",".join(str(term.name) for term in entry.condition_terms)

    def _apply_command(self, entry: SequenceCommand, time_value: float) -> None:
        boundary = self._command_left_boundary
        if boundary is not None and self._same_command_time(time_value, boundary):
            start = self._command_start(entry)
            if start is not None and self._same_command_time(start, boundary):
                entry.clear_pending()
                return
        if not self._command_is_active(entry, time_value):
            entry.clear_pending()
            return

        local_time = time_value - float(entry.activation_time or 0.0)
        raw_value = self._sample_command_trace(entry.trace, local_time)

        if self._is_missing(raw_value):
            entry.clear_pending()
            self._handle_missing_command(entry, time_value)
            return

        value = self._converted_command_value(entry, raw_value)
        if self._is_missing(value):
            entry.clear_pending()
            self._handle_missing_command(entry, time_value)
            return

        entry.target.value = value
        entry.set_pending(value)

    def _handle_missing_command(self, entry: SequenceCommand, time_value: float) -> None:
        if entry.missing == "hold":
            if entry.has_last_value:
                entry.target.value = entry.last_value
            return

        if entry.missing == "skip":
            return

        raise SolverSetupError(
            f"Sequence {self.name!r} command Trace {entry.name!r} has no finite command value "
            f"at time {time_value:.9g}."
        )

    def _converted_command_value(self, entry: SequenceCommand, raw_value: Any) -> Any:
        scale = self._read(entry.scale)
        offset = self._read(entry.offset)

        if self._is_missing(scale) or self._is_missing(offset):
            return math.nan

        try:
            value = offset + scale * raw_value
        except Exception:
            return math.nan

        if entry.transform is not None:
            try:
                value = entry.transform(value)
            except Exception:
                return math.nan

        return value

    def _sample_command_trace(self, trace: Trace, time_value: float) -> float:
        if not math.isfinite(time_value):
            return math.nan

        x_array, y_array = self._trace_arrays_for(trace, self.name)

        if time_value < x_array[0] and self._same_command_time(time_value, float(x_array[0])):
            time_value = float(x_array[0])
        elif time_value > x_array[-1] and self._same_command_time(time_value, float(x_array[-1])):
            time_value = float(x_array[-1])
        if time_value < x_array[0] or time_value > x_array[-1]:
            return math.nan

        if len(x_array) == 1:
            return self._finite_number(y_array[0]) if time_value == x_array[0] else math.nan

        return self._finite_number(np.interp(time_value, x_array, y_array))

    def _sequenced_value(self, time_value: float | None = None):
        t = self._network_time() if time_value is None else float(time_value)

        if self._function_sequence:
            if self._event_enabled or self._continuous_feedback:
                input_values = [self._feedback_input_value(item) for item in self._input_list]
            else:
                input_values = [self._previous_input_value(item) for item in self._input_list]
            return self._read(self.function)(t, *input_values)

        if self._shape is not None:
            flat = np.reshape(self.values.value, (len(self.times.value), -1))
            return np.array([np.interp(t, self.times.value, column) for column in flat.T]).reshape(self._shape)
        return np.interp(t, self.times.value, self.values.value)

    def _apply_array(self, time_value):
        """``_apply_due_commands`` for a target that is a StateArray."""
        if self._sample_enabled:
            self.target.value = self._sample_command
        elif self._event_enabled:
            if self._event_command is None:
                self._event_command = self._held_command(time_value)
            self.target.value = self._event_command
        elif self._step_held:
            self.target.value = self._command(self._previous_input_value(self.target))
        else:
            self.target.value = self._command(self._sequenced_value(time_value=time_value))

    def _held_command(self, time_value):
        """The command of a Sequence with ``event=True`` before the run takes its first one.

        The target holds what it was given: the run takes the first command from the start,
        once what the function reads there has been worked out, and not from values that no
        component has worked out yet. A target that was given nothing takes what the function asks.
        """
        if self.target.is_assigned:
            return self._command(self.target.value)
        return self._command(self._sequenced_value(time_value=time_value))

    def _command(self, value):
        """``value`` as the target holds it: one number, or an array of the shape of a StateArray."""
        shape = self._shape
        if shape is None:
            return float(value)
        command = np.array(value, dtype=float)
        if command.shape != shape:
            raise SolverSetupError(f"{self.name}: a command for its target is {math.prod(shape)} numbers "
                                   f"of shape {shape}, and not shape {command.shape}.")
        command.flags.writeable = False
        return command

    def _store_target_previous(self):
        target = self.target
        if getattr(target, "_fullflow_state_array", False):
            for state in target._flat_members:
                state._store_previous()
        else:
            target._store_previous()

    @staticmethod
    def _normalize_input(value):
        if isinstance(value, State):
            return value

        as_state = getattr(type(value), "as_state", None)
        if callable(as_state):
            return as_state(value)

        return value

    @classmethod
    def _normalize_inputs(cls, inputs):
        if inputs is None:
            return []

        if is_state_like(inputs):
            inputs = [inputs]
        elif isinstance(inputs, (list, tuple)):
            inputs = list(inputs)
        else:
            inputs = [inputs]

        return [cls._normalize_input(value) for value in inputs]

    def _network_time(self):
        if not hasattr(self.network, "time"):
            return 0.0

        if is_state_like(self.network.time):
            if not self.network.time.is_assigned:
                return 0.0

            return float(self.network.time.value)

        return float(self.network.time)

    def _feedback_input_value(self, variable):
        """Read the trial plant State, but retain accepted self-feedback."""
        if variable is self.target:
            if self._event_enabled and self._event_command is not None:
                return self._event_command
            return self._previous_input_value(variable)
        current = self._read(variable)
        if current is None and is_state_like(variable):
            return self._previous_input_value(variable)
        return current

    def _previous_input_value(self, variable):
        if is_state_like(variable):
            try:
                return variable.previous
            except Exception:
                if variable.is_assigned:
                    return variable.value
                return None

        return variable

    @staticmethod
    def _finite_number(value: Any) -> float:
        try:
            number = float(value)
        except Exception:
            return math.nan
        return number if math.isfinite(number) else math.nan

    @staticmethod
    def _target_label(target: Any) -> str:
        labels = getattr(target, "_all_labels", None)
        if labels:
            try:
                return str(tuple(labels)[0])
            except Exception:
                pass
        label = getattr(target, "_label", None)
        if label is not None:
            return str(label)
        return str(target)

    def _read(self, variable):
        if is_state_like(variable):
            if not variable.is_assigned:
                return None

            return variable.value

        return variable
