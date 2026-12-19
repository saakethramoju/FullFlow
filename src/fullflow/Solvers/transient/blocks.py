"""Full history of a run of compiled steps, kept as columns until it is read.

A run of compiled steps changes the network only through the values compiled
code stores, the clock, the step size and a few solver records. Each step keeps
those values; its records and operating point are the last step's, with them
put back.
"""

from __future__ import annotations

import numpy as np

from fullflow.Solvers.linearization.checkpoints import _copy
from fullflow.System.Component import Component
from fullflow.System.State import State, is_state_like

_CONST = ("const",)
_ATOMIC = frozenset((str, int, bool, type(None), bytes))
_PLAIN = frozenset((float, int, str, bool, type(None)))
_TIME = ("time",)
_TYPES = {"f": float, "i": np.int64, "b": bool}


def record_sources(network, layout, clock, tracked_count, derived):
    """Where each record of ``network._save_records()`` comes from during a run, or None.

    ``derived`` gives the slots compiled code keeps formula States in.
    """
    written = layout.written
    sources = []
    for owner, ignored in network._export_owners():
        for name, value, listed in network._export_items(owner, ignored):
            source = _source(owner, name, value, listed, layout, written, clock, derived)
            if source is None:
                return None
            sources.append(source)
    sources.extend(("tracked", index) for index in range(tracked_count))
    return sources


def _source(owner, name, value, listed, layout, written, clock, derived):
    if listed and type(value) is not State and not isinstance(value, Component):
        # Other values made by ``export_attributes`` may follow the network in any way.
        return None
    if type(value) is State:
        if value._expr is not None:
            slot = derived.get(id(value))
            return None if slot is None else ("slot", slot)
        if value is clock:
            return _TIME
        key = (id(value), "_value")
        if key in written:
            return ("slot", layout.slots[key])
    elif not isinstance(value, Component) and not is_state_like(value):
        key = (id(owner), name)
        if key in written:
            return ("slot", layout.slots[key])
    make = _maker(value, layout, written, clock, derived, 0)
    if make is None:
        return None
    return _CONST if make is _CONST else ("make", make)


def _maker(value, layout, written, clock, derived, depth):
    """How ``Network._safe_value(value)`` follows a run: _CONST, a function of (block, step), or None."""
    kind = type(value)
    if depth > 8:
        return None
    if kind is State:
        if value._expr is not None:
            slot = derived.get(id(value))
            return None if slot is None else _slot_maker(slot)
        if value is clock:
            return _clock_value
        key = (id(value), "_value")
        if key in written:
            return _slot_maker(layout.slots[key])
        inner = value._value
        if inner is None or type(inner) in _PLAIN:
            return _CONST
        return _maker(inner, layout, written, clock, derived, depth + 1)
    if isinstance(value, Component):
        return _CONST
    if is_state_like(value):
        # A Lookup output and the like: kept by compiled code as formula States are.
        slot = derived.get(id(value))
        return None if slot is None else _slot_maker(slot)
    if kind in (list, tuple):
        makers = [_maker(item, layout, written, clock, derived, depth + 1) for item in value]
        if any(make is None for make in makers):
            return None
        if all(make is _CONST for make in makers):
            return _CONST
        parts = [_fixed_part(item) if make is _CONST else make for item, make in zip(value, makers)]
        return lambda block, i: kind(part(block, i) for part in parts)
    if kind is dict:
        keys = list(value)
        makers = [_maker(value[key], layout, written, clock, derived, depth + 1) for key in keys]
        if any(make is None for make in makers):
            return None
        if all(make is _CONST for make in makers):
            return _CONST
        parts = [_fixed_part(value[key]) if make is _CONST else make for key, make in zip(keys, makers)]
        return lambda block, i: {key: part(block, i) for key, part in zip(keys, parts)}
    return _CONST


def _fixed_part(value):
    from fullflow.System.Network import Network

    fixed = Network._safe_value(value)
    return lambda block, i: _copy(fixed)


def _slot_maker(slot):
    return lambda block, i: slot_value(slot, block.stored[i], block.columns[(slot.buffer, slot.offset)])


def _clock_value(block, i):
    return float(block.times[i])


def _number_view(value):
    """True for a State-like value that is not a State and reads as one number, such as a Lookup output."""
    if isinstance(value, Component) or not is_state_like(value):
        return False
    try:
        return value.is_assigned and type(value.value) in (float, np.float64)
    except Exception:
        return False


def _reads_state(view):
    """True for a Lookup input held in a State: restoring the State restores it."""
    lookup = getattr(view, "lookup", None)
    name = getattr(view, "name", None)
    kwargs = getattr(lookup, "kwargs", None)
    return type(kwargs) is dict and isinstance(kwargs.get(name), State)


def derived_states(network):
    """Formula States and number views a run's records read, in a fixed order."""
    found = {}

    def visit(value, depth):
        if depth > 8:
            return
        kind = type(value)
        if kind is State:
            if value._expr is not None:
                found.setdefault(id(value), value)
            elif value._value is not None and type(value._value) not in _PLAIN:
                visit(value._value, depth + 1)
        elif kind in (list, tuple):
            for item in value:
                visit(item, depth + 1)
        elif kind is dict:
            for item in value.values():
                visit(item, depth + 1)
        elif _number_view(value):
            found.setdefault(id(value), value)

    for owner, ignored in network._export_owners():
        for _, value, _ in network._export_items(owner, ignored):
            visit(value, 0)
    return tuple(found.values())


def slot_value(slot, line, column):
    """The value of ``slot`` from a step's stored values, as the Python object would hold it."""
    if slot.shape:
        return line[column:column + slot.size].astype(_TYPES[slot.kind]).reshape(slot.shape)
    number = float(line[column])
    return number if slot.kind == "f" else (bool(number) if slot.kind == "b" else int(number))


class TrackedBlock:
    """Tracked values of a run of compiled steps; the rows are made when they are read."""

    def __init__(self, owner, names, columns, times):
        self.times = times              # (k,) step times
        # Each tracked value at every step: an array of floats, an array whose rows are the
        # arrays of an array value, or a list as Python holds them.
        self.columns = columns
        self.rows = [{"component_name": owner, "component_type": "TrackedState", "attribute": name}
                     for name in names]
        self.sources = tuple(("tracked",) for _ in names)

    def __len__(self):
        return len(self.times)

    def column(self, j):
        column = self.columns[j]
        return column.copy() if type(column) is np.ndarray else list(column)

    def items(self):
        """The rows ``SolutionRecords.add_records`` would have made, step by step."""
        columns = [(column.tolist() if column.ndim == 1 else [row.copy() for row in column])
                   if type(column) is np.ndarray else column for column in self.columns]
        return [{"component_name": row["component_name"], "component_type": row["component_type"],
                 "attribute": row["attribute"], "value": column[i], "time": time_value}
                for i, time_value in enumerate(self.times.tolist())
                for row, column in zip(self.rows, columns)]


class StepBlock:
    """Accepted steps of one run of compiled steps, but the last."""

    def __init__(self, times, dts, stored, tracked, columns, sources, states, entries):
        self.times = times              # (k,) step times
        self.dts = dts                  # (k,) step sizes
        self.stored = stored            # (k, width) stored values of each step
        self.tracked = tracked          # each tracked value at every step
        self.columns = columns          # (buffer, offset) -> column in ``stored``
        self.sources = sources          # record sources, in record order
        self.states = states            # State -> (value, previous, second) makers
        self.entries = entries          # per step: {id(entry): {field: value}} for command entries
        self.rows = None                # records of the last step, the template
        self.point = None               # operating point of the last step, the template
        self.attributes = None

    def __len__(self):
        return len(self.times)

    def finish(self, rows, point, layout, runtime):
        """Take the last step's records and operating point as the template."""
        self.rows = rows
        self.point = point
        patches = []
        slots, written = layout.slots, layout.written
        entries = self.entries[0] if self.entries else {}
        for index, (obj, attrs) in enumerate(point.attributes):
            names = []
            for name in attrs:
                key = (id(obj), name)
                if key in written:
                    names.append((name, "slot", slots[key]))
                elif name in runtime:
                    names.append((name, "dt", None))
                elif id(obj) in entries and name in entries[id(obj)]:
                    names.append((name, "entry", None))
            if names:
                patches.append((index, obj, names))
        self.attributes = patches

    # ---- Records --------------------------------------------------------------------
    def value(self, j, i):
        """Record ``j`` at step ``i``."""
        source = self.sources[j]
        kind = source[0]
        if kind == "const":
            return _copy(self.rows[j]["value"])
        if kind == "time":
            return float(self.times[i])
        if kind == "tracked":
            return _copy(self.tracked[source[1]][i])
        if kind == "make":
            return source[1](self, i)
        slot = source[1]
        return slot_value(slot, self.stored[i], self.columns[(slot.buffer, slot.offset)])

    def column(self, j):
        """Record ``j`` at every step: a float array when it is a number slot, else a list."""
        source = self.sources[j]
        kind = source[0]
        if kind == "time":
            return self.times.copy()
        if kind == "const":
            value = self.rows[j]["value"]
            if type(value) is float:
                return np.full(len(self.times), value)
            if type(value) in _ATOMIC:
                return [value] * len(self.times)
        if kind == "tracked" and len(self.times) and type(self.tracked[source[1]][0]) is float:
            return np.array(self.tracked[source[1]], dtype=float)
        if kind == "slot" and not source[1].shape and source[1].kind == "f":
            slot = source[1]
            return self.stored[:, self.columns[(slot.buffer, slot.offset)]].copy()
        return [self.value(j, i) for i in range(len(self.times))]

    def items(self):
        """The rows ``SolutionRecords.add_records`` would have made, step by step."""
        rows = []
        append = rows.append
        template = self.rows
        for i, time_value in enumerate(self.times.tolist()):
            for j, row in enumerate(template):
                append({"component_name": row["component_name"], "component_type": row["component_type"],
                        "attribute": row["attribute"], "value": self.value(j, i), "time": time_value})
        return rows

    # ---- Operating points -------------------------------------------------------------
    def checkpoint(self, i):
        """The operating point after step ``i``."""
        from fullflow.Solvers.linearization.checkpoints import OperatingCheckpoint
        from fullflow.Solvers.state_copy import NetworkStateSnapshot

        base = self.point
        line = self.stored[i]
        point = object.__new__(OperatingCheckpoint)
        point.network, point.version, point.cache = base.network, base.version, base.cache
        point.time = float(self.times[i])
        point._array_cache = None
        # A Lookup input that reads a State follows that State's value at this step.
        point.proxies = [item for item in base.proxies if not _reads_state(item[1])]
        states = object.__new__(NetworkStateSnapshot)
        states.states = list(base.states.states)
        values = dict(base.states.values)
        for state, makers in self.states.items():
            values[state] = tuple(make(self, i) if make is not None else old
                                  for make, old in zip(makers, values[state]))
        states.values = values
        point.states = states
        attributes = list(base.attributes)
        entries = self.entries[i] if self.entries else {}
        columns = self.columns
        for index, obj, names in self.attributes:
            attrs = dict(attributes[index][1])
            for name, kind, slot in names:
                if kind == "slot":
                    attrs[name] = slot_value(slot, line, columns[(slot.buffer, slot.offset)])
                elif kind == "dt":
                    attrs[name] = float(self.dts[i])
                else:
                    attrs[name] = _copy(entries[id(obj)][name])
            attributes[index] = (obj, attrs)
        point.attributes = attributes
        point.signature = point._signature() if base.signature is not None else None
        point.modes = point.captured_modes() if base.modes is not None else None
        return point
