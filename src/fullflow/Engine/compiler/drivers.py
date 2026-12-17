"""Python that the compiler reads to make whole programs.

These functions are never called directly. They state, in ordinary Python,
what one compiled call does, using the same methods the Python solver uses.
"""

from __future__ import annotations

import math

import numpy as np

from fullflow.Exceptions import FullFlowConfigurationError
from fullflow.System.State import is_state_like


def assign(unknowns, values):
    for state, value in zip(unknowns, values):
        state.value = value


def run_schedule(steps, unknowns, values):
    """One pass over the component schedule, as ``EvaluationProgram.evaluate``."""
    for call, reassign in steps:
        call()
        if reassign:
            assign(unknowns, values)


def transient_residual(cache, steps, unknowns, values, dt, out):
    """Residual rows of one implicit step at the unknowns ``values``."""
    assign(unknowns, values)
    run_schedule(steps, unknowns, values)
    rows = cache.collect_residuals(dt)
    out[...] = rows


def rows(cache, dt):
    return cache.collect_residuals(dt)


def lookup(component):
    """A Lookup's output as its function's value; a pure function needs no cache."""
    if component._plain_inputs():
        args, kwargs = component._resolve_plain()
    else:
        args, kwargs = component._resolve_args_kwargs()
    component.output.value = component.callable(*args, **kwargs)
    component._refresh_output_states()


def map_outputs(component, corners):
    """A Map's outputs at its current inputs, without the cache of the last point."""
    point = component._point()
    if component._fast_interpolation_axes is None:
        values = interpolate_grid(component, component._combined_interpolator, point, corners)
    else:
        values = component._interpolate(point)
    for name, value in zip(component._combined_output_names, values):
        getattr(component, name).value = float(value)


def number(owner, name):
    """``getattr(owner, name)`` as a number read when the code runs."""
    return getattr(owner, name)


def optional(owner, name):
    """A number that may be None, read when the code runs; None reads as NaN."""
    value = getattr(owner, name)
    return float("nan") if value is None else float(value)


def sequence(component):
    """The values a Sequence commands, as ``Sequence.apply_commands`` sets them.

    Its bookkeeping (pending samples, latched commands) is left to Python,
    which runs the Sequence once more at the solved point.
    """
    if not number(component, "_active_in_transient"):
        return
    time_value = float(component._network_time())
    if component._has_primary_sequence:
        if component._sample_enabled:
            component.target.value = optional(component, "_sample_command")
        elif component._event_enabled:
            command = optional(component, "_event_command")
            if command != command:
                command = float(sequenced_value(component, time_value, command))
            component.target.value = command
        elif number(component, "_step_held"):
            component.target.value = component._previous_input_value(component.target)
        else:
            component.target.value = float(sequenced_value(component, time_value, float("nan")))
    boundary = optional(component, "_command_left_boundary")
    for entry in component._command_entries:
        sequence_command(component, entry, time_value, boundary)


def sequenced_value(component, time_value, event_command):
    if component._function_sequence:
        if component._event_enabled or component._continuous_feedback:
            inputs = [feedback_input(component, item, event_command) for item in component._input_list]
        else:
            inputs = [component._previous_input_value(item) for item in component._input_list]
        return component._read(component.function)(time_value, *inputs)
    return np.interp(time_value, component.times.value, component.values.value)


def feedback_input(component, variable, event_command):
    if variable is component.target:
        if component._event_enabled and event_command == event_command:
            return event_command
        return component._previous_input_value(variable)
    current = component._read(variable)
    if current is None and is_state_like(variable):
        return component._previous_input_value(variable)
    return current


def sequence_command(component, entry, time_value, boundary):
    activation = optional(entry, "activation_time")
    active = number(entry, "is_active")
    if boundary == boundary and component._same_command_time(time_value, boundary):
        if activation == activation and not (entry.condition_terms and not active):
            x, _ = component._trace_arrays_for(entry.trace, component.name)
            start = max(activation, activation + float(x[0]))
            if component._same_command_time(start, boundary):
                return
    if entry.condition_terms:
        if not (active and activation == activation):
            return
    else:
        if activation != activation:
            activation = 0.0
        if not (active or time_value >= activation
                or component._same_command_time(time_value, activation)):
            return
    raw_value = component._sample_command_trace(entry.trace, time_value - activation)
    if component._is_missing(raw_value):
        missing_command(component, entry, time_value)
        return
    value = component._converted_command_value(entry, raw_value)
    if component._is_missing(value):
        missing_command(component, entry, time_value)
        return
    entry.target.value = value


def missing_command(component, entry, time_value):
    if entry.missing == "hold":
        if number(entry, "has_last_value"):
            entry.target.value = optional(entry, "last_value")
        return
    if entry.missing == "skip":
        return
    component._handle_missing_command(entry, time_value)


def interpolate_grid(component, interpolator, point, corners):
    """Linear interpolation on a grid of any dimension, in the order SciPy adds the corners."""
    grid = interpolator._grid
    table = interpolator._values
    cells = [component._cell(axis, value) for axis, value in zip(grid, point)]
    value = 0.0
    for corner in corners:
        weight = 1.0
        index = ()
        for (low, fraction), high in zip(cells, corner):
            if high:
                index = index + (low + 1,)
                weight = weight * fraction
            else:
                index = index + (low,)
                weight = weight * (1.0 - fraction)
        value = value + table[index] * weight
    return value


def passes(count):
    """``range(count)``, kept as a loop in compiled code."""
    return range(count)


def start_derivatives(block):
    """Compiled with derivatives: the block's outputs start with none."""


def derivative_change(block):
    """Compiled with derivatives: how much the outputs' derivatives changed in the last pass.

    At a settled point the values stop changing after one pass, before the
    derivatives have gone around the loop, so both must settle.
    """
    return 0.0


def cyclic(block):
    """``CyclicBlock.__call__``, with one copy of its passes in compiled code."""
    from fullflow.Engine.program import _change, _settle_value

    old = [_settle_value(state) for state in block.writes]
    start_derivatives(block)
    change = math.inf
    for _ in passes(block.max_passes):
        for call in block.calls:
            call()
        new = [_settle_value(state) for state in block.writes]
        change = max(max((_change(a, b) for a, b in zip(old, new)), default=0.0), derivative_change(block))
        if change < block.tolerance:
            return
        old = new
    raise FullFlowConfigurationError("Transient derived states did not settle in cyclic components: "
                                     + ", ".join(block.names))
