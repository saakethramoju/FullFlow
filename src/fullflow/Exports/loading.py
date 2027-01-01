"""Read one saved operating point into the States of a Network."""

from __future__ import annotations

import json
import math

import h5py
import numpy as np

from fullflow.System.State import State
from fullflow.System.StateArray import StateArray

from . import run_memory
from .HDF5 import HDF5Target, hdf5_path, history_name, opened, safe_group_name


def _run(file, network, group):
    networks = [item for item in file.values() if item.attrs.get("kind") == "network"]
    root = next((item for item in networks if item.attrs.get("name") == network.name), None)
    if root is None:
        if len(networks) != 1:
            raise ValueError(f"No unique saved network for {network.name!r}.")
        root = networks[0]
    if group is not None:
        return root[group.strip("/")]
    for name in ("transient", "steady_state"):
        if name in root:
            return root[name]

    runs = []

    def collect(name, item):
        if isinstance(item, h5py.Group) and item.attrs.get("kind") in ("steady_state", "transient"):
            runs.append(item)

    root.visititems(collect)
    if len(runs) != 1:
        raise ValueError("Choose one saved run with HDF5Target(filename, group_path).")
    return runs[0]


def _point(run, time):
    """Use the final snapshot even for a run that only kept tracks along the way."""
    if run.attrs.get("kind") not in ("transient", "steady_state"):
        raise ValueError("Select a transient or steady_state run.")
    minimal = run.attrs.get("history") == "minimal"
    if "time" not in run:
        if time is not None:
            raise ValueError("This run has no saved times.")
        stamp = run.attrs.get("final_time") if run.attrs["kind"] == "transient" else None
        if stamp is not None and not math.isfinite(stamp):
            raise ValueError("The saved time must be finite.")
        return run, None, stamp
    times = run["time"]
    if not len(times):
        raise ValueError("This run has no saved times.")
    index = len(times) - 1
    if time is not None:
        saved = times[:]
        matches = np.flatnonzero(saved == float(time))
        if not len(matches):
            matches = np.flatnonzero(np.isclose(saved, float(time), rtol=1e-12, atol=1e-12))
        if not len(matches) or np.ptp(saved[matches]) > 0.0:
            raise ValueError(f"No unique saved point at time {time}.")
        # Where values jumped at this instant, the point after the jump.
        index = int(matches[-1])
    stamp = float(times[index])
    if not math.isfinite(stamp):
        raise ValueError("The saved time must be finite.")
    if index == len(times) - 1 and not minimal and "final" in run:
        return run["final"], None, stamp
    return run, index, stamp


def _from_text(item):
    """A number, or a dictionary of numbers, that was saved as text beside others that are not numbers."""
    if not isinstance(item, str):
        return item
    try:
        found = json.loads(item)
    except ValueError:
        return item
    if type(found) in (float, int):
        return float(found)
    named = isinstance(found, dict) and found and all(type(part) in (float, int) for part in found.values())
    return found if named else item


def _holds_states(item):
    if isinstance(item, (list, tuple)):
        return any(map(_holds_states, item))
    return isinstance(item, (State, StateArray))


def _collect(values, target, value):
    if isinstance(target, StateArray):
        if np.shape(value) != target.shape:
            raise ValueError(f"Saved shape {np.shape(value)} does not match StateArray shape {target.shape}.")
        for state, number in zip(target._flat_members, np.ravel(value)):
            _collect(values, state, number)
    elif isinstance(target, (list, tuple)) and np.ndim(value) and len(target) == len(value):
        for state, number in zip(target, value):
            _collect(values, state, _from_text(number))
    elif isinstance(target, State) and not target.is_derived:
        current = target._value
        if isinstance(value, str) and (value in ("<uninitialized>", "<unavailable>") or current is None and not value):
            return
        if isinstance(value, str) and value.startswith("{") and (current is None or isinstance(current, dict)):
            value = _from_text(value)
        if isinstance(value, dict):
            if isinstance(current, dict) and any(isinstance(item, State) for item in current.values()):
                for name in current.keys() & value.keys():
                    _collect(values, current[name], value[name])
                return
            if current is not None and not isinstance(current, dict):
                return
        elif isinstance(current, dict):
            return
        elif isinstance(current, np.ndarray):
            value = np.asarray(value)
        elif isinstance(current, bool):
            value = bool(value)
        elif isinstance(current, str):
            if not isinstance(value, str):
                # A numeric string can be saved as a number, losing its spelling.
                return
        elif isinstance(current, (tuple, list)) and isinstance(value, np.ndarray):
            if _holds_states(current):
                _collect(values, current, value)
                return
            value = type(current)(value.tolist())
        elif current is not None and not isinstance(current, (float, np.ndarray)):
            # An outside object may have been saved only as its printed description.
            return
        numeric = isinstance(value, (float, np.ndarray))
        if target in values and not np.array_equal(values[target], value, equal_nan=numeric):
            raise ValueError(f"Conflicting saved values for {target._label}.")
        values[target] = value


def _read(network, point, index):
    values = {}

    def take(parent, name, target, label, sensor=False):
        data = parent.get(safe_group_name(name))
        if label == "attribute" and (not isinstance(data, h5py.Dataset) or data.attrs.get(label) != name):
            # An attribute called ``time`` is beside the clock in a time history.
            data = parent.get(safe_group_name(history_name(name)))
        if not isinstance(data, h5py.Dataset) or data.attrs.get(label) != name:
            return
        if data.attrs.get("statistic", "final") not in ("trace", "final"):
            return
        source = data.asstr() if data.dtype.kind in "SO" else data
        if "time_axis" in data.attrs or (sensor and index is not None):
            value = source[index]
        elif index is None or index == len(point["time"]) - 1:
            value = source[()]
        else:
            return
        _collect(values, target, value)

    for owner, ignored in network._export_owners():
        kind = "sensors" if type(owner).__name__ == "Sensor" else "components"
        parent = point.get(f"{kind}/{safe_group_name(owner.name)}")
        if parent is None or parent.attrs.get("name") != owner.name:
            continue
        for name, target, listed in network._export_items(owner, ignored):
            if not listed and isinstance(target, (State, StateArray, tuple, list)):
                take(parent, name, target, "attribute", sensor=kind == "sensors")

    tracks = point if point.attrs.get("history") == "minimal" else point.get("tracks")

    def tracked(name, target):
        if isinstance(target, dict):
            for key, child in target.items():
                tracked(f"{name}.{key}", child)
        else:
            take(tracks, name, target, "name")

    if tracks is not None:
        for track in network.tracked_state_list:
            if track["attributes"] is None and track["items"] is None:
                tracked(track["name"], track["value"])
    return values


def _held(sequence, values):
    """The command that a sampled Sequence held at the point read, or None where the point does not hold it."""
    target = sequence.target
    if getattr(target, "_fullflow_state_array", False):
        if not all(state in values for state in target._flat_members):
            return None
        return sequence._command(np.reshape([float(values[state]) for state in target._flat_members], target.shape))
    return float(values[target]) if target in values else None


def load(network, filename, time):
    """Apply all matching values together, including the clock of a timed solve."""
    network._validate_export_names()
    group = None
    if isinstance(filename, HDF5Target):
        filename, group = filename.filename, filename.group_path
    with opened(hdf5_path(filename), "r") as file:
        run = _run(file, network, group)
        point, index, stamp = _point(run, time)
        values = _read(network, point, index)
        origin = float(run["time"][0]) if "time" in run else stamp
        # What the Sensors and Sequences had done is kept for the end of the run only.
        at_end = index is None or index == len(run["time"]) - 1
        memory = run.attrs.get(run_memory.KEY) if at_end and run.attrs.get("kind") == "transient" else None
    if stamp is not None:
        values[network.time] = float(stamp)

    sampled = [(sequence, _held(sequence, values)) for sequence in network._sequence_components()
               if getattr(sequence, "_sample_enabled", False)]
    sampled = [(sequence, command) for sequence, command in sampled if command is not None]
    before = {state: (state._value, state._previous, state._second_previous, state._array_shape) for state in values}
    try:
        for state, value in values.items():
            state.value = value
            state._clear_previous()
    except Exception:
        for state, held in before.items():
            state._value, state._previous, state._second_previous, state._array_shape = held
        raise
    for sequence, command in sampled:
        # The first evaluation reads the held command before the clock starts.
        sequence._sample_command = command
        sequence._loaded_sample = (stamp, origin)
    if not (isinstance(memory, str) and run_memory.restore(network, memory, stamp)):
        # What the network had done itself is not what the loaded values come from.
        network.__dict__.pop("_run_ended", None)
    rates = network.__dict__.get("_rate_context")
    if rates is not None:
        rates.invalidate()
    return len(values) - int(network.time in values)
