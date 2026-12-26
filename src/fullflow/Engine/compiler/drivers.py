"""Python that the compiler reads to make whole programs.

These functions are never called directly. They state, in ordinary Python,
what one compiled call does, using the same methods the Python solver uses.
"""

from __future__ import annotations

import math

import numpy as np

from fullflow.Engine.tables import table
from fullflow.Exceptions import FullFlowConfigurationError, MapRangeError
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
    # A consistency solve runs the same code with dt = 0 and reads other rows.
    return cache.collect_residuals(dt if dt != 0.0 else 1.0)


def steady_rows(cache):
    """Rows of a steady solve, as ``collect_residuals`` of its cache gives them."""
    residuals = []
    append = residuals.append
    for component in cache.active_component_list:
        cache._component_rows(component, append)
    cache._balance_rows(append)
    return np.asarray(residuals, dtype=float)


def consistency_rows(cache, inputs, indices, references):
    """Rows of a consistency solve; integrated States are held at ``inputs.references``."""
    values = numbers(inputs, "references") if references else None
    return cache.collect_consistency_residuals(values, indices)


def lookup_step(component):
    """A Lookup at its place among the components.

    A function that runs in Python is called where its outputs are read, so a
    Lookup of one that keeps no output States has nothing to do here.
    """
    lookup(component)


def lookup(component):
    """A Lookup's output as its function's value; a pure function needs no cache."""
    component.output.value = lookup_value(component)
    component._refresh_output_states()


def lookup_inputs(component):
    if component._plain_inputs():
        return component._resolve_plain()
    return component._resolve_args_kwargs()


def lookup_value(component):
    """What the Lookup's function gives for its inputs.

    The compiler reads the function when it can. One it cannot read is called
    in Python when the code runs, once for each new set of inputs.
    """
    args, kwargs = lookup_inputs(component)
    return component.callable(*args, **kwargs)


def map_outputs(component, corners):
    """A Map's outputs at its current inputs, without the cache of the last point.

    The tables are read where they lie, so another group of the Map's file,
    with tables of the same shape, takes their place without new code.
    """
    point = map_point(component)
    values = map_values(component, point, corners)
    for name, value in zip(component._combined_output_names, values):
        getattr(component, name).value = float(value)


def map_point(component):
    """``Map._point`` with each input's limits read from the Map's table of limits.

    A point that is refused stops the code; Python evaluates it and says why.
    """
    limits = table(component, "_limits")
    inputs = component.inputs.value
    extrapolate = component.extrapolate.value
    point = []
    for index, input_name in enumerate(component.input_names):
        value = float(inputs[input_name].value)
        if not math.isfinite(value):
            raise MapRangeError("a Map input is not finite")
        if not extrapolate and (value < limits[index, 0] or value > limits[index, 1]):
            raise MapRangeError("a Map input is outside the map range")
        if component._logarithmic[index]:
            if value <= 0.0:
                raise MapRangeError("a log-spaced Map input must be positive")
            value = np.log(value)
        point.append(float(value))
    return tuple(point)


def map_values(component, point, corners):
    """``Map._interpolate`` on the Map's tables as they are when the code runs."""
    values = table(component, "_table")
    count = len(point)
    i, u = component._cell(table(component, "_axes", 0), point[0])
    if count == 1:
        return values[i] * (1.0 - u) + values[i + 1] * u
    j, v = component._cell(table(component, "_axes", 1), point[1])
    if count == 2:
        low = values[i, j] * (1.0 - v) + values[i, j + 1] * v
        high = values[i + 1, j] * (1.0 - v) + values[i + 1, j + 1] * v
        return low * (1.0 - u) + high * u
    cells = [(i, u), (j, v)]
    for index in range(2, count):
        cells.append(component._cell(table(component, "_axes", index), point[index]))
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
        value = value + values[index] * weight
    return value


def number(owner, name):
    """``getattr(owner, name)`` as a number read when the code runs."""
    return getattr(owner, name)


def numbers(owner, name):
    """``getattr(owner, name)``, a numeric array read when the code runs."""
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
    found, value = command_value(component, entry, time_value, boundary)
    if found == 1:
        entry.target.value = value
    elif found == 2:
        missing_command(component, entry, time_value)


def command_value(component, entry, time_value, boundary):
    """(1, value) for a command, (2, nan) when it has no value here, (0, nan) when inactive."""
    activation = optional(entry, "activation_time")
    active = number(entry, "is_active")
    if boundary == boundary and component._same_command_time(time_value, boundary):
        if activation == activation and not (entry.condition_terms and not active):
            x, _ = component._trace_arrays_for(entry.trace, component.name)
            start = max(activation, activation + float(x[0]))
            if component._same_command_time(start, boundary):
                return 0, math.nan
    if entry.condition_terms:
        if not (active and activation == activation):
            return 0, math.nan
    else:
        if activation != activation:
            activation = 0.0
        if not (active or time_value >= activation
                or component._same_command_time(time_value, activation)):
            return 0, math.nan
    raw_value = component._sample_command_trace(entry.trace, time_value - activation)
    if component._is_missing(raw_value):
        return 2, math.nan
    value = component._converted_command_value(entry, raw_value)
    if component._is_missing(value):
        return 2, math.nan
    return 1, value


def missing_command(component, entry, time_value):
    if entry.missing == "hold":
        if number(entry, "has_last_value"):
            entry.target.value = optional(entry, "last_value")
        return
    if entry.missing == "skip":
        return
    component._handle_missing_command(entry, time_value)


def passes(count):
    """``range(count)``, kept as a loop in compiled code."""
    return range(count)


def span(start, stop):
    """``range(start, stop)``, kept as a loop in compiled code."""
    return range(start, stop)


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


class EventRequested(Exception):
    """An accepted point asks for a discrete change that Python must locate."""


def accept_step(clock, events, states, rates, nodes, sequences, sensors, tracked, recorder):
    """What the solver does to the network after it accepts a plain step.

    Event checks, State and derivative histories, command checks, Sensor
    conditions and tracked values, in the order the solver runs them. A
    change that Python must handle ends the call with a status.
    """
    time_value = clock.value
    for sequence in events:
        event_holds(sequence, time_value)
    shift_histories(states)
    # Every rate is read before any is stored: the rate of a rate reads the one below it.
    found = []
    for node in nodes:
        found.append(measure_rate(rates, node))
    for index, node in enumerate(nodes):
        keep_rate(rates, node, found[index])
    end_trial(rates)
    for sequence in sequences:
        commit_held(sequence, time_value)
    for sequence in sequences:
        commands_present(sequence, time_value)
    for sensor in sensors:
        sensor.check_conditions(time_value)
    for index, source in enumerate(tracked):
        record(recorder, index, source)


class PartStopped(Exception):
    """One of the functions that make up ``accept_in_parts`` stopped with a status."""


def accept_in_parts(clock, events, commit, sensing, record):
    """``accept_step`` by the compiled functions that do its parts.

    The event checks are read here. Histories and commands, Sensor conditions and
    tracked values are functions made before, which a step that Python directs
    also calls one by one: the same work in the same order, read once.
    """
    time_value = clock.value
    for sequence in events:
        event_holds(sequence, time_value)
    if call(commit) != 0:
        raise PartStopped
    if sensing is not None:
        if call(sensing) != 0:
            raise PartStopped
    if call(record) != 0:
        raise PartStopped


def event_holds(sequence, time_value):
    """Stop when an event Sequence asks for a new command at this point."""
    requested = sequence._event_request_from_inputs(time_value, sequence._event_probe_inputs())
    if not math.isclose(float(requested), optional(sequence, "_event_command"), rel_tol=1e-12, abs_tol=1e-12):
        raise EventRequested(sequence.name)


def shift_history(state):
    """``State.store_previous`` for a State with a number or numeric array."""
    state.store_previous()


def shift_histories(states):
    """``shift_history`` for every State, in their order.

    Compiled code moves the numbers that lie in the buffers with one loop over
    where they lie, however many States a model has.
    """
    for state in states:
        shift_history(state)


def measure_rate(context, node):
    """What ``RateContext.accept`` reads for one derivative: its rate at this point, and its quantity."""
    from fullflow.Solvers.rates import _current

    return node(), _current(node.source)


def keep_rate(context, node, found):
    """What ``RateContext.accept`` stores for one derivative: its rate, and its quantity as the new history."""
    context.known[id(node)], context.history[id(node)] = found


def restart_rates(context, nodes):
    """``RateContext.restart``: the current point becomes each derivative's history."""
    for node in nodes:
        restart_rate(context, node)


def restart_rate(context, node):
    from fullflow.Solvers.rates import _current

    context.history[id(node)] = _current(node.source)


def end_trial(context):
    """``RateContext.accept`` ends the step: rates are read from what it stored."""
    if context is not None:
        context.trial = False


def commit_held(sequence, time_value):
    """``Sequence.commit_commands`` for a command held through each step."""
    if number(sequence, "_step_held"):
        sequence.target.value = float(sequenced_value(sequence, time_value, math.nan))
        shift_history(sequence.target)


def commands_present(sequence, time_value):
    """Stop when an active command has no value here, which holds the last one in Python."""
    boundary = optional(sequence, "_command_left_boundary")
    for entry in sequence._command_entries:
        found, _ = command_value(sequence, entry, time_value, boundary)
        if found == 2:
            raise EventRequested(sequence.name)


def record(recorder, index, source):
    """Keep the value of one tracked quantity at this point."""
    setattr(recorder, f"value_{index}", source.value)


def record_all(rates, recorder, sources):
    """Keep the value of each of ``sources`` at an accepted point, as ``accept_step`` keeps tracked values."""
    end_trial(rates)
    for index, source in enumerate(sources):
        record(recorder, index, source)


def record_values(recorder, sources):
    """Keep the value of each of ``sources`` at the current point, as reading it would."""
    for index, source in enumerate(sources):
        record(recorder, index, source)


def event_inputs(sequences, memory):
    """The guard inputs of each event Sequence at the current point, as ``_event_probe_inputs``."""
    for index, sequence in enumerate(sequences):
        setattr(memory, f"inputs_{index}",
                np.array([float(value) for value in sequence._event_probe_inputs()]))


def sample_inputs(sequences, memory):
    """What each sampled Sequence measures at the current point, as ``prepare_sample`` reads it."""
    for index, sequence in enumerate(sequences):
        setattr(memory, f"samples_{index}",
                np.array([float(sequence._read(item)) for item in sequence._input_list]))


def predict_events(sequences, memory):
    """``SequenceSwitches.limit_timestep`` for a plain step: stop where it would shorten the step.

    ``memory`` holds the guard inputs and time of the last accepted step, and
    the time and size of the step to come.
    """
    time_value = number(memory, "now")
    dt = number(memory, "dt")
    elapsed = time_value - number(memory, "time")
    for index, sequence in enumerate(sequences):
        values = [float(value) for value in sequence._event_probe_inputs()]
        old = numbers(memory, f"guards_{index}")
        for value in values:
            if not math.isfinite(value):
                raise EventRequested(sequence.name)
        end = [x + (x - y) * dt / elapsed for x, y in zip(values, old)]
        for value in end:
            if not math.isfinite(value):
                raise EventRequested(sequence.name)
        command = optional(sequence, "_event_command")
        requested = sequence._event_request_from_inputs(time_value + dt, end)
        if not math.isclose(float(requested), command, rel_tol=1e-12, abs_tol=1e-12):
            raise EventRequested(sequence.name)
        setattr(memory, f"guards_{index}", np.array(values))
    memory.time = time_value


def predict_instant(sequences, memory):
    """``SequenceSwitches._predict_time``: where between two points an event Sequence first asks
    for another command.

    ``memory`` holds, for each Sequence that takes part, its guard inputs at
    both points, and the two times. The earliest place found, as a fraction of
    the way, is left in ``memory.fraction``; 2.0 when no Sequence changes its
    request on the way.
    """
    t_left = number(memory, "low_time")
    t_right = number(memory, "high_time")
    least = 2.0
    for index, sequence in enumerate(sequences):
        if number(memory, f"use_{index}") != 0.0:
            x0 = numbers(memory, f"low_{index}")
            x1 = numbers(memory, f"high_{index}")
            command = optional(sequence, "_event_command")
            first = sequence._event_request_from_inputs(t_left, [float(x) for x in x0])
            last = sequence._event_request_from_inputs(t_right, [float(x) for x in x1])
            if (math.isclose(float(first), command, rel_tol=1e-12, abs_tol=1e-12)
                    and not math.isclose(float(last), command, rel_tol=1e-12, abs_tol=1e-12)):
                low = 0.0
                high = 1.0
                for _ in passes(24):
                    fraction = (low + high) * 0.5
                    values = [x + fraction * (y - x) for x, y in zip(x0, x1)]
                    requested = sequence._event_request_from_inputs(t_left + fraction * (t_right - t_left), values)
                    if math.isclose(float(requested), command, rel_tol=1e-12, abs_tol=1e-12):
                        low = fraction
                    else:
                        high = fraction
                if high < least:
                    least = high
    memory.fraction = least


# ---- Compiled step loops ------------------------------------------------------------
# The reader compiles these; Python never calls them.

def buffer(name):
    """The compiled program's buffer ``name``."""
    raise NotImplementedError("read by the compiler only")


def call(function):
    """Run another compiled function of the same buffers; its status, 0 when it finished."""
    raise NotImplementedError("read by the compiler only")


def lu_factor(matrix, pivots):
    """LAPACK ``dgetrf`` in place on ``matrix``, stored by columns; 0-based pivots into ``pivots``."""
    raise NotImplementedError("read by the compiler only")


def lu_solve(factors, pivots, rhs):
    """LAPACK ``dgetrs`` in place on ``rhs`` with factors from ``lu_factor``."""
    raise NotImplementedError("read by the compiler only")


def copy(target, source, start, stop):
    """The numbers of ``source`` from place ``start`` up to ``stop`` into the same places of ``target``.

    Both are taken as one run of numbers, whatever rows and columns they have.
    """
    raise NotImplementedError("read by the compiler only")


def zeros(shape):
    """New storage of zeros that the code fills in."""
    raise NotImplementedError("read by the compiler only")


def zero():
    """0.0 as a number read from an array is.

    For a name that a loop goes on to give numbers of arrays: the loop then carries the
    name as it comes in, and is read once.
    """
    raise NotImplementedError("read by the compiler only")
