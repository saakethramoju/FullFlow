"""What the Sensors and Sequences of a transient run had done at its end, kept in its file.

A network that loads the end of the run then goes on as the network that made it would:
a valve that a Sensor closed stays closed, a sample clock keeps its beat and its memory,
and an abort that was due is still due.
"""

from __future__ import annotations

import hashlib
import json
import warnings

import numpy as np

# The attribute of a saved transient run that holds it, as text.
KEY = "run_memory"
_FORMAT = 1


class _Unsaved(Exception):
    """A value that the file cannot hold as it is."""


def _encoded(value):
    if value is None or type(value) in (bool, str):
        return value
    if type(value) is int or isinstance(value, np.integer) and not isinstance(value, np.bool_):
        return int(value)
    if type(value) is float or isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.ndarray) and value.dtype.kind in "biuf":
        return {"array": value.tolist(), "dtype": value.dtype.str, "shape": list(value.shape)}
    if type(value) is list:
        return [_encoded(item) for item in value]
    if type(value) is tuple:
        return {"tuple": [_encoded(item) for item in value]}
    if type(value) is dict:
        return {"dict": [[_encoded(key), _encoded(item)] for key, item in value.items()]}
    raise _Unsaved(type(value).__name__)


def _decoded(value):
    if isinstance(value, list):
        return [_decoded(item) for item in value]
    if not isinstance(value, dict):
        return value
    if "array" in value:
        return np.asarray(value["array"], dtype=np.dtype(value["dtype"])).reshape(value["shape"])
    if "tuple" in value:
        return tuple(_decoded(item) for item in value["tuple"])
    if "dict" not in value:
        return value
    return {_decoded(key): _decoded(item) for key, item in value["dict"]}


def _number(value):
    return None if value is None else float(value)


def _keys(entry):
    return [list(key) for key in sorted(entry.satisfied_condition_keys)]


def _times(entry):
    return [[*key, float(time)] for key, time in sorted(entry.satisfied_condition_times.items())]


def _trace(trace):
    """The name of a trace and a digest of its points, which tell whether two traces are the same."""
    try:
        points = [np.asarray(getattr(trace, axis, []), dtype=float) for axis in ("x", "y")]
    except (TypeError, ValueError):
        return [str(getattr(trace, "name", "")), None]
    digest = hashlib.sha256(b"|".join(item.tobytes() for item in points)).hexdigest()[:20]
    return [str(getattr(trace, "name", "")), digest]


def _condition(entry):
    """What a command or an abort waits for, as it was given."""
    if getattr(entry, "condition_state", None) is not None:
        return ["state", sorted(getattr(entry.condition_state, "_labels", ()))]
    if entry.condition_terms:
        return ["sensors", [term.label for term in entry.condition_terms]]
    try:
        return ["time", None if entry.condition is None else float(entry.condition)]
    except (TypeError, ValueError):
        return ["time", str(entry.condition)]


def _target(owner, target):
    """The names of a State a command is for. All of them: which one comes first depends on the order
    in which the components were made."""
    labels = sorted(str(label) for label in getattr(target, "_labels", ()) or ())
    return labels or owner._target_label(target)


def _signature(owner):
    """What makes a Sensor or Sequence the same as the one that saved a run."""
    if not hasattr(owner, "_command_entries"):
        return [[condition.name, condition.role, condition.action, bool(condition.trigger_all), _trace(condition.trace)]
                for condition in owner.conditions]
    commands = [[_trace(entry.trace), entry.role, entry.missing, _target(owner, entry.target), _condition(entry)]
                for entry in owner._command_entries]
    aborts = [[_condition(entry), float(entry.delay)] for entry in owner._abort_entries]
    return [commands, aborts, owner._sample_period]


def _sensor(sensor):
    return [[condition.name, float(condition.previous_reading), float(condition.previous_line_value),
             bool(condition.was_active), bool(condition.triggered)] for condition in sensor.conditions]


def _sequence(sequence):
    held = {
        "commands": [[_keys(entry), _times(entry), _number(entry.activation_time), bool(entry.is_active),
                      _encoded(entry.last_value), bool(entry.has_last_value)]
                     for entry in sequence._command_entries],
        "aborts": [[_keys(entry), _times(entry), _number(entry.trigger_time), _number(entry.abort_time),
                    bool(entry.is_triggered), bool(entry.has_aborted)]
                   for entry in sequence._abort_entries],
        "sampled": bool(sequence._sample_enabled),
    }
    if sequence._sample_enabled and sequence._sample_origin is not None:
        held["clock"] = [float(sequence._sample_origin), int(sequence._sample_index),
                         _encoded(sequence._sample_command)]
        try:
            held["memory"] = _encoded(sequence._sample_memory)
        except _Unsaved as kind:
            held["unsaved"] = str(kind)
    return held


def remembered(network) -> str | None:
    """The text that a transient run's file keeps of what its Sensors and Sequences had done."""
    sensors = network._sensor_components()
    sequences = network._sequence_components()
    if not sensors and not sequences:
        return None
    try:
        events = [_encoded(dict(event.as_record())) for event in network.sensor_event_list]
        held = {
            "format": _FORMAT,
            "time": float(network.time.value),
            "events": events,
            "sensors": {sensor.name: _sensor(sensor) for sensor in sensors},
            "sequences": {sequence.name: _sequence(sequence) for sequence in sequences},
            "signatures": {owner.name: _signature(owner) for owner in (*sensors, *sequences)},
        }
    except _Unsaved:
        # A command of an outside type: the file keeps the values, as it always did.
        return None
    return json.dumps(held, allow_nan=True, separators=(",", ":"))


def _differences(network, held) -> list[str]:
    """What the Sensors and Sequences of ``network`` have that the saved ones had not, or the other way."""
    found = []
    sensors = {sensor.name: sensor for sensor in network._sensor_components()}
    sequences = {sequence.name: sequence for sequence in network._sequence_components()}
    for kind, here, saved in (("Sensor", sensors, held["sensors"]), ("Sequence", sequences, held["sequences"])):
        found += [f"{kind} {name!r} is not in the file" for name in here.keys() - saved.keys()]
        found += [f"{kind} {name!r} of the file is not in this network" for name in saved.keys() - here.keys()]
        # Lists, as JSON gives them back.
        found += [f"{kind} {name!r} is not the one of the file" for name in here.keys() & saved.keys()
                  if json.loads(json.dumps(_signature(here[name]))) != held["signatures"][name]]
    return sorted(found)


def _restore_sensor(sensor, rows):
    for condition, (_, reading, line, active, triggered) in zip(sensor.conditions, rows):
        condition.previous_reading = float(reading)
        condition.previous_line_value = float(line)
        condition.was_active = bool(active)
        condition.triggered = bool(triggered)


def _restore_conditions(entry, keys, times):
    entry.satisfied_condition_keys.clear()
    entry.satisfied_condition_keys.update(tuple(key) for key in keys)
    entry.satisfied_condition_times.clear()
    entry.satisfied_condition_times.update(((sensor, name), float(time)) for sensor, name, time in times)


def _restore_sequence(sequence, held):
    for entry, (keys, times, activation, active, last, has_last) in zip(sequence._command_entries, held["commands"]):
        _restore_conditions(entry, keys, times)
        entry.activation_time = activation
        entry.is_active = bool(active)
        entry.last_value = _decoded(last)
        entry.has_last_value = bool(has_last)
        entry.clear_pending()
    for entry, (keys, times, trigger, due, triggered, aborted) in zip(sequence._abort_entries, held["aborts"]):
        _restore_conditions(entry, keys, times)
        entry.trigger_time = trigger
        entry.abort_time = due
        entry.is_triggered = bool(triggered)
        entry.has_aborted = bool(aborted)
    if "clock" in held:
        origin, index, command = held["clock"]
        sequence._sample_origin, sequence._sample_index = float(origin), int(index)
        sequence._sample_command = _decoded(command)
        sequence.__dict__.pop("_loaded_sample", None)
        if "memory" in held:
            sequence._sample_memory = _decoded(held["memory"])


def restore(network, text, stamp) -> bool:
    """Give the Sensors and Sequences of ``network`` what they had done at the end of the saved run.

    False, with a warning, where the network has other Sensors or Sequences: the run that the
    next solve begins is then a new one, from the loaded values, as for a file without it.
    """
    from fullflow.System.Components.Sensor import SensorEvent

    held = json.loads(text)
    if held.get("format") != _FORMAT or stamp is None or held["time"] != stamp:
        return False
    differences = _differences(network, held)
    if differences:
        warnings.warn(
            "The file keeps what the Sensors and Sequences of its run had done, but this network has "
            f"others ({'; '.join(differences)}). The next solve starts a new run from the loaded values.",
            stacklevel=4,
        )
        return False
    for sensor in network._sensor_components():
        _restore_sensor(sensor, held["sensors"][sensor.name])
    unsaved = []
    for sequence in network._sequence_components():
        saved = held["sequences"][sequence.name]
        _restore_sequence(sequence, saved)
        if "unsaved" in saved:
            unsaved.append(f"{sequence.name!r} ({saved['unsaved']})")
    if unsaved:
        warnings.warn(
            f"The file could not keep the memory of Sequence {', '.join(unsaved)}: it goes on with the "
            "memory that it was given.",
            stacklevel=4,
        )
    network.sensor_event_list = [SensorEvent(**_decoded(record)) for record in held["events"]]
    # The next solve goes on from here, as one on the network that saved the run would.
    network._ended_run(True)
    return True
