"""What a solve with ``history="minimal"`` keeps: the values its ``store`` names, and nothing else."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from fullflow.Exports.HDF5 import safe_group_name
from fullflow.System.State import is_state_like

MODES = ("full", "tracked", "minimal")
WORDS = ("initial", "final", "min", "max", "time_min", "time_max", "trace")
# Names every result already has.
RESERVED = frozenset({"time", "solver", "events", "history", "metadata", "diagnostics"})
_EXTREMA = frozenset({"min", "max", "time_min", "time_max"})
_NUMBERS = (float, int, np.floating, np.integer)


def stored_values(network, history, store, *, timed=True):
    """What ``store`` asks a solve to keep, or None for a history that keeps its own."""
    if history not in MODES:
        if history == "summary":
            raise ValueError('history="summary" is gone: use history="minimal" with store, as in '
                             'store={"Altitude [m]": "max"}, and read result["Altitude [m]"].')
        raise ValueError("history must be 'full', 'tracked', or 'minimal'.")
    if history == "minimal":
        if store is None:
            raise ValueError('history="minimal" keeps only what store names. Pass store={...}.')
        return Stored(network, store, timed=timed)
    if store is not None:
        raise ValueError(f'store goes with history="minimal"; this solve has history={history!r}.')
    return None


def _kind(value):
    if isinstance(value, np.ndarray):
        return "array" if value.dtype.kind in "iuf" else "other"
    if isinstance(value, (bool, np.bool_)):
        return "other"
    if isinstance(value, _NUMBERS):
        return "number"
    return "other"


def _copied(value):
    if isinstance(value, np.ndarray):
        return np.array(value)
    if isinstance(value, (list, dict)):
        import copy

        return copy.deepcopy(value)
    return value


class _Kept:
    """What is kept of one value while the points of a solve go by."""

    __slots__ = ("label", "extrema", "trace", "kind", "whole", "shape", "initial", "final",
                 "low", "high", "time_low", "time_high", "parts")

    def __init__(self, label, extrema, trace):
        self.label = label
        self.extrema = extrema
        self.trace = trace
        self.kind = None
        self.whole = False          # a whole number, given back as one
        self.shape = None
        self.initial = self.final = None
        self.low = self.high = self.time_low = self.time_high = None
        self.parts = []             # of a trace: lists of single values and arrays of many

    def _begin(self, value):
        self.kind = _kind(value)
        if self.extrema and self.kind == "other":
            raise ValueError(
                f"store: {self.label!r} is not a number here ({value!r}), so it has no min or max. "
                "Choose 'initial', 'final' or 'trace' for it.")
        self.initial = _copied(value)
        if self.kind == "number":
            self.whole = isinstance(value, (int, np.integer))
            self.low, self.high = math.inf, -math.inf
            self.time_low = self.time_high = math.nan
        elif self.kind == "array":
            self.shape = value.shape
            self.low = np.full(self.shape, np.inf)
            self.high = np.full(self.shape, -np.inf)
            self.time_low = np.full(self.shape, np.nan)
            self.time_high = np.full(self.shape, np.nan)

    def _loose(self):
        parts = self.parts
        if not parts or type(parts[-1]) is not list:
            parts.append([])
        return parts[-1]

    def add(self, value, time_value):
        """One point."""
        if self.kind is None:
            self._begin(value)
        kind = self.kind
        if kind == "number":
            if _kind(value) != "number":
                # A value that could not be read at this point.
                self.final = value
                if self.trace:
                    self._loose().append(math.nan)
                return
            number = float(value)
            self.final = value
            if self.whole and not isinstance(value, (int, np.integer)):
                self.whole = False
            if self.extrema and math.isfinite(number):
                if number < self.low:
                    self.low, self.time_low = number, time_value
                if number > self.high:
                    self.high, self.time_high = number, time_value
            if self.trace:
                self._loose().append(number)
        elif kind == "array":
            if not isinstance(value, np.ndarray) or value.shape != self.shape:
                if self.extrema or self.trace:
                    raise ValueError(f"store: {self.label!r} changed its shape during the solve.")
                self.final = _copied(value)
                return
            self.final = np.array(value)
            if self.extrema:
                self._extremes(value[None], np.array([time_value]))
            if self.trace:
                self._loose().append(self.final)
        else:
            self.final = _copied(value)
            if self.trace:
                self._loose().append(self.final)

    def many(self, values, times, kind):
        """The points of a run of compiled steps: ``values[i]`` at ``times[i]``, read as ``kind``."""
        if self.kind == "number":
            last = float(values[-1])
            if kind is int and math.isfinite(last):
                self.final = int(last)
            else:
                self.final = last
                self.whole = False
            if self.extrema:
                finite = np.isfinite(values)
                if finite.all():
                    low, high = int(values.argmin()), int(values.argmax())
                elif finite.any():
                    low = int(np.where(finite, values, np.inf).argmin())
                    high = int(np.where(finite, values, -np.inf).argmax())
                else:
                    low = high = -1
                # The first time each extreme is reached is the one that is kept.
                if low >= 0 and values[low] < self.low:
                    self.low, self.time_low = float(values[low]), float(times[low])
                if high >= 0 and values[high] > self.high:
                    self.high, self.time_high = float(values[high]), float(times[high])
            if self.trace:
                self.parts.append(np.array(values, dtype=float))
        elif self.kind == "array":
            values = values.reshape((len(values),) + self.shape)
            self.final = np.array(values[-1], dtype=self.initial.dtype)
            if self.extrema:
                self._extremes(values, times)
            if self.trace:
                self.parts.append(np.array(values, dtype=self.initial.dtype))
        else:
            column = values.reshape(len(values), -1)[:, 0].tolist()
            made = [kind(value) for value in column] if kind in (bool, int) else column
            self.final = made[-1]
            if self.trace:
                self._loose().extend(made)

    def _extremes(self, values, times):
        """Each element's own smallest and largest value, and when it was first reached."""
        finite = np.isfinite(values)
        lowest = np.where(finite, values, np.inf)
        highest = np.where(finite, values, -np.inf)
        low, high = lowest.argmin(axis=0), highest.argmax(axis=0)
        found = np.take_along_axis(lowest, low[None], axis=0)[0]
        lower = found < self.low
        self.low = np.where(lower, found, self.low)
        self.time_low = np.where(lower, times[low], self.time_low)
        found = np.take_along_axis(highest, high[None], axis=0)[0]
        higher = found > self.high
        self.high = np.where(higher, found, self.high)
        self.time_high = np.where(higher, times[high], self.time_high)

    def repeat(self, count):
        """``count`` more points at which the value did not change."""
        if not self.trace or count <= 0:
            return
        if self.kind == "number":
            self.parts.append(np.full(count, float(self.final)))
        else:
            self._loose().extend([self.final] * count)

    def value(self, word):
        if word == "initial":
            return _copied(self.initial)
        if word == "final":
            return _copied(self.final)
        if word == "trace":
            return self._trace()
        if self.kind == "number":
            found = {"min": self.low, "max": self.high, "time_min": self.time_low, "time_max": self.time_high}[word]
            return found if math.isfinite(found) else math.nan
        if self.kind == "array":
            if word == "min":
                return np.where(np.isfinite(self.low), self.low, np.nan)
            if word == "max":
                return np.where(np.isfinite(self.high), self.high, np.nan)
            return np.array(self.time_low if word == "time_min" else self.time_high)
        return math.nan

    def _trace(self):
        parts = self.parts
        if self.kind == "number":
            if not parts:
                return np.zeros(0)
            values = np.concatenate([np.asarray(part, dtype=float) for part in parts])
            if self.whole and np.isfinite(values).all():
                return values.astype(np.int64)
            return values
        if self.kind == "array":
            if not parts:
                return np.zeros((0,) + self.shape, dtype=self.initial.dtype)
            return np.concatenate([np.stack(part) if type(part) is list else part for part in parts])
        return [value for part in parts for value in part]


class _Source:
    """One value followed through a solve, read once at each point however many names keep it."""

    __slots__ = ("entry", "constant", "extrema", "trace", "kept", "label")

    def __init__(self, entry, constant, label):
        self.entry = entry          # as a track of the network: its value and how it is read
        self.constant = constant    # a plain value, the same at every point
        self.extrema = False
        self.trace = False
        self.kept = {}              # "" or ".key" of a value that is a dictionary -> _Kept
        self.label = label


class Stored:
    """The values ``store`` names, each kept as its word says."""

    def __init__(self, network, store, *, timed=True):
        self.network = network
        self.timed = timed
        self.items = []             # (group names, name, source, word)
        self.sources = []
        self._found = {}
        if not isinstance(store, dict) or not store:
            raise ValueError("store must be a dictionary that names the values to keep.")
        self._read(store, ())
        self.traced = any(source.trace for source in self.sources)
        self.points = 0
        self.last_time = None
        self._times = []
        # The step loop these values were last matched with, and where it holds them.
        self._lane = None
        self._columns = {}
        self._still = set()

    # ---- Reading ``store`` --------------------------------------------------------------
    def _read(self, mapping, path):
        seen = set()
        for name, what in mapping.items():
            if not isinstance(name, str) or not name.strip():
                raise ValueError(f"store: a name must be text; got {name!r}.")
            safe = safe_group_name(name)
            if safe in seen:
                raise ValueError(f"store: {name!r} is named twice in one group.")
            seen.add(safe)
            if not path and safe in RESERVED:
                raise ValueError(f"store: every result already has {name!r}. Choose another name.")
            if isinstance(what, dict):
                if not what:
                    raise ValueError(f"store: the group {name!r} is empty.")
                self._read(what, path + (name,))
            else:
                self._item(path, name, what)

    def _item(self, path, name, what):
        word = "final"
        if isinstance(what, str):
            # A word alone: the track of this name.
            word = what
            self._word(name, word)
            entry = self._track(name, word)
            # A track that is one State is the same value as that State given by itself.
            plain = entry["attributes"] is None and entry["items"] is None
            key, constant = id(entry["value"]) if plain else id(entry), False
        else:
            if isinstance(what, tuple):
                if len(what) != 2 or not isinstance(what[1], str):
                    raise ValueError(
                        f"store: {name!r} must be a State, (State, word), or a word for a tracked value.")
                what, word = what
                if isinstance(what, str):
                    raise ValueError(
                        f"store: {name!r} names {what!r} where a State belongs. Pass the State itself; "
                        "for a tracked value use its track name as the name and the word alone.")
            self._word(name, word)
            entry = {"name": name, "value": what, "attributes": None, "items": None,
                     "minimum": None, "maximum": None, "max_items": None, "flatten": True}
            key, constant = id(what), not is_state_like(what) and _plain(what)
        source = self._found.get(key)
        if source is None:
            source = self._found[key] = _Source(entry, constant, name)
            self.sources.append(source)
        source.extrema = source.extrema or word in _EXTREMA
        source.trace = source.trace or word == "trace"
        self.items.append((path, name, source, word))

    def _word(self, name, word):
        if word not in WORDS:
            raise ValueError(f"store: {name!r} asks for {word!r}. Choose one of {', '.join(WORDS)}.")
        if not self.timed and word != "final":
            raise ValueError(
                f"store: {name!r} asks for {word!r}, but a steady solve has one value for each name. "
                "Leave the word out.")

    def _track(self, name, word):
        safe = safe_group_name(name)
        for entry in self.network.tracked_state_list:
            if entry["name"] == name or safe_group_name(entry["name"]) == safe:
                return entry
        raise ValueError(
            f"store: {name!r} is given the word {word!r} alone, which is for a tracked value, and the "
            f"network has no track of that name. Pass the State itself, as (State, {word!r}).")

    # ---- Keeping --------------------------------------------------------------------------
    def _records(self, source):
        """(name ending, value) of each value ``source`` gives now."""
        network = self.network
        entry = source.entry
        records = []
        network._append_tracked_records(records, "", network._tracked_value(entry), flatten=entry["flatten"])
        return [(record["attribute"], record["value"]) for record in records]

    def _take(self, source, time_value, records=None):
        kept = source.kept
        for ending, value in self._records(source) if records is None else records:
            found = kept.get(ending)
            if found is None:
                found = kept[ending] = _Kept(source.label + ending, source.extrema, source.trace)
            found.add(value, time_value)

    def taken(self):
        """What ``add`` would keep of the point the network holds now, for ``add`` to keep later."""
        return [[(ending, _copied(value)) for ending, value in self._records(source)] for source in self.sources]

    def add(self, time_value, taken=None):
        """One more point, at which the network holds its values, or held those of ``taken``."""
        for index, source in enumerate(self.sources):
            self._take(source, time_value, None if taken is None else taken[index])
        self.points += 1
        self.last_time = time_value
        if self.traced:
            if not self._times or type(self._times[-1]) is not list:
                self._times.append([])
            self._times[-1].append(time_value)

    def add_steps(self, lane, steps):
        """The points of a run of compiled steps; the network holds the last one."""
        if self._lane is not lane:
            self._bind(lane)
        times = steps.times
        count = len(times)
        last = float(times[-1])
        columns, still = self._columns, self._still
        for source in self.sources:
            column = columns.get(id(source))
            if column is not None:
                values, kind = lane.recorded_values(steps, column)
                for kept in source.kept.values():
                    kept.many(values, times, kind)
            elif source.constant or id(source) in still:
                for kept in source.kept.values():
                    kept.repeat(count)
            else:
                # Only its last value is kept, or the step loop would hold it.
                self._take(source, last)
        self.points += count
        self.last_time = last
        if self.traced:
            self._times.append(np.array(times, dtype=float))

    # ---- With a step loop -------------------------------------------------------------
    def followed(self, compiled=None):
        """The values a step loop has to hold at every step: those kept as extremes or traces.

        With ``compiled``, the States its code cannot change are left out: they
        read at every step as they do at the first.
        """
        values = [source.entry["value"] for source in self.sources
                  if (source.extrema or source.trace) and not source.constant]
        if compiled is not None:
            fixed = {id(state) for state in _same_at_every_step(compiled, values)}
            values = [value for value in values if id(value) not in fixed]
        return tuple(values)

    def same_followed(self, recorded, compiled):
        mine = self.followed(compiled)
        return len(mine) == len(recorded) and all(_alike(a, b, compiled) for a, b in zip(mine, recorded))

    def covered_by(self, lane):
        """Whether ``lane`` holds, at every step, each value this solve follows."""
        if self._lane is lane:
            return True
        self._bind(lane)
        columns, still = self._columns, self._still
        for source in self.sources:
            if (source.extrema or source.trace) and not source.constant \
                    and id(source) not in columns and id(source) not in still:
                self._lane = None
                return False
        return True

    def _bind(self, lane):
        self._lane = lane
        self._columns = columns = {}
        tracked = lane.tracked
        loose = []
        for source in self.sources:
            entry = source.entry
            if source.constant or entry["attributes"] is not None or entry["items"] is not None:
                continue
            value = entry["value"]
            for index, other in enumerate(tracked):
                if _alike(other, value, lane.compiled):
                    columns[id(source)] = index
                    break
            else:
                loose.append(source)
        fixed = {id(state) for state in _same_at_every_step(lane.compiled, [source.entry["value"] for source in loose])}
        self._still = {id(source) for source in loose if id(source.entry["value"]) in fixed}

    # ---- What was kept --------------------------------------------------------------------
    def entries(self):
        """(group names, name, word, value) of everything kept, in the order ``store`` gave."""
        found = []
        for path, name, source, word in self.items:
            for ending, kept in source.kept.items():
                found.append((path, name + ending, word, kept.value(word)))
        return found

    def times(self):
        if not self._times:
            return np.zeros(0)
        return np.concatenate([np.asarray(part, dtype=float) for part in self._times])

    def result(self):
        """The kept values as nested dictionaries, with ``time`` when a trace is among them."""
        data: dict[str, Any] = {}
        for path, name, word, value in self.entries():
            group = data
            for part in path:
                group = group.setdefault(part, {})
            group[name] = value
        if self.traced:
            data["time"] = self.times()
        return data


def _alike(a, b, compiled, depth=0):
    """Whether two values read the same at every step of a solve on ``compiled``.

    One object does, and so do two formulas of the same shape over the same
    States. A number written in a formula is a State of its own, made again
    with the formula: two of those count as one when they hold the same number
    and nothing can change either during a solve.
    """
    if a is b:
        return True
    from fullflow.System.State import State

    if type(a) is not State or type(b) is not State or depth > 64:
        return False
    if a._expr is not None and b._expr is not None:
        return _alike_formula(a._expr, b._expr, compiled, depth + 1)
    if a._expr is not None or b._expr is not None:
        return False
    if not (type(a._value) in (float, int) and type(b._value) is type(a._value) and a._value == b._value
            and a._lower_bound == b._lower_bound and a._upper_bound == b._upper_bound
            and a._keep_feasible == b._keep_feasible):
        return False
    return len(_same_at_every_step(compiled, [a, b])) == 2


def _same_at_every_step(compiled, states):
    """The States of ``states`` that read the same at every step of a solve on ``compiled``.

    Nothing changes them, and what they hold is a value of their own. A State that
    holds another State, as ``State(a + b)`` holds its formula, reads as that one does.
    """
    return [state for state in compiled.unchanging(states) if _plain(state._value)]


def _alike_formula(a, b, compiled, depth):
    from fullflow.Engine.expressions import BinaryExpression, ValueReference

    if a is b:
        return True
    if type(a) is not type(b):
        return False
    if type(a) is ValueReference:
        return _alike(a.source, b.source, compiled, depth)
    if isinstance(a, BinaryExpression):
        return (a.operation is b.operation and _alike(a.left, b.left, compiled, depth)
                and _alike(a.right, b.right, compiled, depth))
    return False


def _plain(value):
    """Whether ``value`` holds no State anywhere, so that it reads the same at every point."""
    if isinstance(value, (list, tuple)):
        return all(_plain(item) for item in value)
    if isinstance(value, dict):
        return all(_plain(item) for item in value.values())
    from fullflow.System.Component import Component

    return not is_state_like(value) and not isinstance(value, Component)
