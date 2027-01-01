"""Full history of a run of compiled steps, kept as columns until it is read.

A run of compiled steps changes the network only through the values compiled
code stores, the clock, the step size and a few solver records. Each step keeps
those values; its records and operating point are the last step's, with them
put back.
"""

from __future__ import annotations

import marshal
from bisect import bisect_right
from copy import copy

import numpy as np

from fullflow.Engine.commands import whole
from fullflow.Solvers.linearization.checkpoints import _copy
from fullflow.Solvers.state_copy import field_names, held_copy, model_object
from fullflow.System.Component import Component
from fullflow.System.State import State, is_state_like

_CONST = ("const",)
# In place of a slot: a State that follows a formula and holds one text through the steps of the code.
HELD = ("held",)
_CONTAINERS = frozenset((list, tuple, dict))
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
        # Other values made by ``_export_attributes`` may follow the network in any way.
        return None
    if type(value) is State:
        if value._expr is not None:
            slot = derived.get(id(value))
            if slot is HELD:
                return _CONST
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
    if kind in _CONTAINERS and _plain(value):
        return _CONST
    if kind is State:
        if value._expr is not None:
            slot = derived.get(id(value))
            if slot is HELD:
                return _CONST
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
    if getattr(kind, "_fullflow_state_array", False):
        # A group of States is recorded as the array of its members' values.
        members = list(value._flat_members)
        makers = [_maker(member, layout, written, clock, derived, depth + 1) for member in members]
        if any(make is None for make in makers):
            return None
        if all(make is _CONST for make in makers):
            return _CONST
        return _Group(value.shape, [_Fixed(member) if make is _CONST else make
                                    for member, make in zip(members, makers)])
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
        return _Items(kind, [_Fixed(item) if make is _CONST else make for item, make in zip(value, makers)])
    if kind is dict:
        keys = list(value)
        makers = [_maker(value[key], layout, written, clock, derived, depth + 1) for key in keys]
        if any(make is None for make in makers):
            return None
        if all(make is _CONST for make in makers):
            return _CONST
        return _Entries(keys, [_Fixed(value[key]) if make is _CONST else make for key, make in zip(keys, makers)])
    if model_object(value):
        # An object of the model's own: what compiled code writes of it changes from step to step.
        fields = []
        for name in field_names(value):
            key = (id(value), name)
            if key in written:
                fields.append((name, _slot_maker(layout.slots[key])))
                continue
            item = getattr(value, name, None)
            if model_object(item):
                make = _maker(item, layout, written, clock, derived, depth + 1)
                if make is None:
                    return None
                if make is not _CONST:
                    fields.append((name, make))
            elif type(item) in _CONTAINERS and not _plain(item):
                # What it holds is itself in a record's copy, and may be written.
                return None
        return _Object(value, fields) if fields else _CONST
    return _CONST


def _plain(value):
    """Whether a list, tuple or dictionary holds nothing but numbers, texts and more of the same, however large.

    ``marshal`` takes exactly these, and goes through them without a step of Python.
    """
    try:
        marshal.dumps(value)
    except ValueError:
        return False
    return True


# What a record holds during a run, when it is not one slot or one fixed value. Each gives
# the value at one step, as Python would hold it, and the values of all steps at once.

class _Fixed:
    """A part that stays as it is."""

    def __init__(self, value):
        from fullflow.System.Network import Network

        # The records' own copy, which stands once for every step.
        self.fixed = _copy(Network._safe_value(value))

    def __call__(self, block, i):
        return self.fixed

    def column(self, block):
        return fixed_column(self.fixed, len(block.times))


class _Object:
    """An object of the model's own, with fields that compiled code writes: (name, part) each."""

    def __init__(self, value, fields):
        # The records' own copy, which each step's copy is made from.
        self.fixed = held_copy(value)
        self.fields = fields

    def __call__(self, block, i):
        made = copy(self.fixed)
        for name, part in self.fields:
            setattr(made, name, part(block, i))
        return made

    def column(self, block):
        return [self(block, i) for i in range(len(block.times))]


class _Slot:
    """A part compiled code keeps in a slot."""

    def __init__(self, slot):
        self.slot = slot

    def __call__(self, block, i):
        slot = self.slot
        return slot_value(slot, block.stored[i], block.columns[(slot.buffer, slot.offset)])

    def column(self, block):
        return slot_column(self.slot, block)


class _Clock:
    """The network's time."""

    def __call__(self, block, i):
        return float(block.times[i])

    def column(self, block):
        return block.times.tolist()


class _Items:
    """A list or tuple of parts."""

    def __init__(self, kind, parts):
        self.kind = kind
        self.parts = parts

    def __call__(self, block, i):
        return self.kind(part(block, i) for part in self.parts)

    def column(self, block):
        kind = self.kind
        return [kind(items) for items in zip(*(part.column(block) for part in self.parts))]


class _Group:
    """The array a group of States gives: one number from each part."""

    def __init__(self, shape, parts):
        self.shape = tuple(shape)
        self.parts = parts

    def __call__(self, block, i):
        return np.asarray([part(block, i) for part in self.parts]).reshape(self.shape)

    def column(self, block):
        whole = np.asarray([part.column(block) for part in self.parts])
        return list(whole.T.reshape((whole.shape[1],) + self.shape))


class _Entries:
    """A dict of parts."""

    def __init__(self, keys, parts):
        self.keys = keys
        self.parts = parts

    def __call__(self, block, i):
        return {key: part(block, i) for key, part in zip(self.keys, self.parts)}

    def column(self, block):
        keys = self.keys
        return [dict(zip(keys, items)) for items in zip(*(part.column(block) for part in self.parts))]


def _slot_maker(slot):
    return _Slot(slot)


_clock_value = _Clock()


def fixed_column(value, count):
    """A record's own ``value`` at each of ``count`` steps it does not change in: it stands once for all of them."""
    return [value] * count


def slot_column(slot, block):
    """``slot_value`` at every step of ``block``, as a list."""
    column = block.columns[(slot.buffer, slot.offset)]
    stored = block.stored
    if slot.shape:
        whole = stored[:, column:column + slot.size].astype(_TYPES[slot.kind])
        return list(whole.reshape((len(stored),) + tuple(slot.shape)))
    numbers = stored[:, column]
    if slot.kind == "f":
        return numbers.tolist()
    if slot.kind == "b":
        return (numbers != 0.0).tolist()
    return numbers.astype(np.int64).tolist()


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
        elif getattr(kind, "_fullflow_state_array", False):
            for item in value._flat_members:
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

    def __init__(self, times, dts, stored, tracked, columns, sources, states, entries, before=(), switched=(),
                 notes=None):
        self.times = times              # (k,) step times
        self.dts = dts                  # (k,) step sizes
        self.stored = stored            # (k, width) stored values of each step
        self.tracked = tracked          # each tracked value at every step
        self.columns = columns          # (buffer, offset) -> column in ``stored``
        self.sources = sources          # record sources, in record order
        self.states = states            # State -> (value, previous, second) makers
        self.entries = entries          # per step: {id(entry): {field: value}} for command entries
        self.before = before            # (object, {field: value}): what the last step changed outside the buffers
        self.held = ()                  # the same by the object's place in the template
        # (first step after it, what it changed as ``before`` says) of each switch inside the steps, in order,
        # and the same by place; and the note of each step a switch was taken in.
        self.switched = list(switched)
        self.stops = None               # the first steps of ``switched``, where they are in order
        self.held_until = {}            # place in ``switched`` -> what it changed, by place, once a step asks
        self._places = {}
        self.notes = notes or {}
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
        places = {id(obj): index for index, (obj, _) in enumerate(point.attributes)}
        self.held = tuple((places[id(obj)], fields) for obj, fields in whole(self.before) if id(obj) in places)
        self._places = places
        # A sample can end a stretch at every few steps: the stretch of a step is found by halves.
        stops = [stop for stop, _ in self.switched]
        self.stops = stops if all(a <= b for a, b in zip(stops, stops[1:])) else None
        self.held_until = {}

    def _held(self, i):
        """What step ``i`` was taken with outside the buffers, by place in the template: what the
        first switch or sample after it changed, else what the template's step changed."""
        stops = self.stops
        if stops is None:
            at = next((at for at, (stop, _) in enumerate(self.switched) if i < stop), len(self.switched))
        else:
            at = bisect_right(stops, i)
        if at == len(self.switched):
            return self.held
        found = self.held_until.get(at)
        if found is None:
            places = self._places
            found = self.held_until[at] = tuple((places[id(obj)], fields)
                                                for obj, fields in whole(self.switched[at][1]) if id(obj) in places)
        return found

    def note(self, i):
        """The note of step ``i``: where a switch was taken in it, the steps after it differ."""
        return self.notes.get(i)

    # ---- Records --------------------------------------------------------------------
    def value(self, j, i):
        """Record ``j`` at step ``i``."""
        source = self.sources[j]
        kind = source[0]
        if kind == "const":
            return self.rows[j]["value"]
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
            return fixed_column(value, len(self.times))
        if kind == "tracked" and len(self.times) and type(self.tracked[source[1]][0]) is float:
            return np.array(self.tracked[source[1]], dtype=float)
        if kind == "slot":
            slot = source[1]
            if not slot.shape and slot.kind == "f":
                return self.stored[:, self.columns[(slot.buffer, slot.offset)]].copy()
            return slot_column(slot, self)
        if kind == "make":
            return source[1].column(self)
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
        # A step taken before a switch or a sample inside the steps: with what that changed.
        for index, fields in self._held(i):

            # These steps were taken with what the template's step changed outside the buffers.
            obj, attrs = attributes[index]
            attrs = dict(attrs)
            attrs.update((name, _copy(value)) for name, value in fields.items() if name in attrs)
            attributes[index] = (obj, attrs)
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
