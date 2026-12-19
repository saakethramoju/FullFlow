"""Operating-point records and consistent Python result dictionaries."""

from __future__ import annotations

import math
from numbers import Real
from typing import Any

import numpy as np


_ATOMIC = frozenset((str, int, bool, type(None), bytes))


# A step of a block is kept as one whole number until it is read: the block's place in
# ``OperatingPoints.blocks`` above this many bits, the step below.
_STEP_BITS = 32


class OperatingPoints(dict):
    """Operating points by time; those of compiled steps are made when first read."""

    def add_block(self, block):
        """The steps of ``block`` at their times, none of them made yet."""
        blocks = self.__dict__.setdefault("blocks", [])
        first = len(blocks) << _STEP_BITS
        blocks.append(block)
        dict.update(self, zip(block.times.tolist(), range(first, first + len(block.times))))

    def _made(self, key, item):
        if type(item) is int:
            block = self.blocks[item >> _STEP_BITS]
            item = (block.checkpoint(item & ((1 << _STEP_BITS) - 1)), None)
            dict.__setitem__(self, key, item)
        return item

    def __getitem__(self, key):
        return self._made(key, dict.__getitem__(self, key))

    def get(self, key, default=None):
        if key in self:
            return self[key]
        return default

    def values(self):
        return [self[key] for key in self]

    def items(self):
        return [(key, self[key]) for key in self]

    def pop(self, key, *default):
        if key in self:
            item = self[key]
            dict.__delitem__(self, key)
            return item
        return dict.pop(self, key, *default)

    def copy(self):
        return dict(self.items())


class DeferredList(list):
    """A list with parts that are made only when it is read.

    Adding items does not make the parts; reading, changing or comparing does.
    """

    def __init__(self, items=()):
        super().__init__(items)
        self.blocks = []        # (position, part); ``part.items()`` makes its items

    def defer(self, part):
        self.blocks.append((list.__len__(self), part))

    def segments(self):
        """Items and parts in order, without making the parts."""
        start = 0
        for position, part in self.blocks:
            yield list.__getitem__(self, slice(start, position))
            yield part
            start = position
        yield list.__getitem__(self, slice(start, None))

    def materialize(self):
        if not self.blocks:
            return
        items = []
        for part in self.segments():
            items.extend(part if isinstance(part, list) else part.items())
        self.blocks = []
        list.clear(self)
        list.extend(self, items)

    def __bool__(self):
        return bool(self.blocks) or list.__len__(self) > 0

    def clear(self):
        self.blocks = []
        list.clear(self)


def _reading(name):
    method = getattr(list, name)

    def read(self, *args, **kwargs):
        self.materialize()
        return method(self, *args, **kwargs)

    read.__name__ = name
    return read


for _name in ("__iter__", "__len__", "__getitem__", "__setitem__", "__delitem__", "__contains__",
              "__reversed__", "__eq__", "__ne__", "__lt__", "__le__", "__gt__", "__ge__", "__repr__",
              "__add__", "__mul__", "__rmul__", "__iadd__", "__imul__", "__reduce_ex__", "copy", "index",
              "count", "pop", "insert", "remove", "sort", "reverse"):
    setattr(DeferredList, _name, _reading(_name))
DeferredList.__hash__ = None


class SolutionRecords(DeferredList):
    """Raw exported rows with optional restorable operating points.

    Runs of compiled steps add blocks, which become rows when the list is read.
    """

    def __init__(self, records=()):
        super().__init__()
        self.operating_points = OperatingPoints()
        self.add_records(records)

    def add_block(self, block):
        self.defer(block)
        self.operating_points.add_block(block)

    def add_records(self, records, time_value=None):
        from .linearization.checkpoints import _copy

        rows = []
        append = rows.append
        if time_value is None:
            for record in records:
                row = dict(record)
                row["value"] = _copy(record["value"])
                append(row)
        else:
            time_float = None
            for record in records:
                row = dict(record)
                row["value"] = _copy(record["value"])
                if time_float is None:
                    time_float = float(time_value)
                row["time"] = time_float
                append(row)
        self.extend(rows)
        return rows

    def capture(self, network, cache, issue=None):
        from .linearization.checkpoints import OperatingCheckpoint

        point = OperatingCheckpoint(network, cache)
        self.operating_points[point.time] = (point, issue)
        return point


def _snapshot(value: Any) -> Any:
    from .linearization.checkpoints import _copy
    return _copy(value)


def _scalar(value: Any) -> float | None:
    if type(value) is float:
        return value if math.isfinite(value) else None
    if isinstance(value, (bool, np.bool_)):
        return None
    if isinstance(value, (Real, np.number)):
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            return None
        if np.isfinite(number):
            return number
    return None


def _initial(value: Any, time_value: float | None) -> dict[str, Any]:
    number = _scalar(value)
    entry = {"initial": _snapshot(value), "final": _snapshot(value)}
    if number is not None:
        entry.update(min=number, max=number, time_min=time_value, time_max=time_value)
    return entry


def update_entry(entry: dict[str, Any], value: Any, time_value: float | None) -> None:
    """Update scalar extrema only at accepted operating points."""
    entry["final"] = _snapshot(value)
    number = _scalar(value)
    if number is None:
        return
    if "min" not in entry or number < entry["min"]:
        entry["min"] = number
        entry["time_min"] = time_value
    if "max" not in entry or number > entry["max"]:
        entry["max"] = number
        entry["time_max"] = time_value


def organized_records(records, *, full: bool = False, steady: bool = False) -> dict[str, Any]:
    """Organize existing export records by tracked name and Component attribute."""
    grouped: dict[str, dict[str, Any]] = {
        "tracked": {}, "components": {}, "balances": {},
    }
    series: dict[tuple[str, str, str], tuple[list[float], list[Any]]] = {}
    if full and not steady and getattr(records, "blocks", None):
        for part in records.segments():
            if isinstance(part, list):
                _organize_rows(part, grouped, series, full, steady)
            else:
                _organize_block(part, grouped, series)
    else:
        _organize_rows(records, grouped, series, full, steady)

    if full:
        for (bucket, owner, key), (times, values) in series.items():
            entry = grouped[bucket][key] if bucket == "tracked" else grouped[bucket][owner][key]
            if any(type(part) is np.ndarray for part in times):
                entry["time"] = np.concatenate([np.asarray(part, dtype=float) for part in times])
                parts = values
                if all(type(part) is np.ndarray or all(_scalar(value) is not None for value in part)
                       for part in parts):
                    entry["values"] = np.concatenate([np.asarray(part, dtype=float) for part in parts])
                else:
                    entry["values"] = [value for part in parts for value in part]
                continue
            entry["time"] = np.asarray(times, dtype=float)
            if all(_scalar(value) is not None for value in values):
                entry["values"] = np.asarray(values, dtype=float)
            else:
                entry["values"] = values

    return grouped


def _organize_block(block, grouped, series):
    """``_organize_rows`` for every row of a block, a column at a time."""
    times = block.times
    for j, row in enumerate(block.rows):
        owner = row["component_name"]
        key = row["attribute"]
        kind = row["component_type"]
        bucket = "tracked" if kind == "TrackedState" else "balances" if kind == "Balance" else "components"
        parent = grouped[bucket] if bucket == "tracked" else grouped[bucket].setdefault(owner, {})
        column = block.column(j)
        if type(column) is np.ndarray and column.ndim > 1:
            # An array value at every step: each row is that step's array, as a list holds them.
            values = list(column)
            if key not in parent:
                parent[key] = _initial(values[0], float(times[0]))
                parent[key]["initial"] = values[0]
            parent[key]["final"] = values[-1]
        elif type(column) is np.ndarray and np.isfinite(column).all():
            first = float(column[0])
            if key not in parent:
                parent[key] = _initial(first, float(times[0]))
                parent[key]["initial"] = first
            entry = parent[key]
            entry["final"] = float(column[-1])
            low, high = int(np.argmin(column)), int(np.argmax(column))
            if "min" not in entry or column[low] < entry["min"]:
                entry["min"], entry["time_min"] = float(column[low]), float(times[low])
            if "max" not in entry or column[high] > entry["max"]:
                entry["max"], entry["time_max"] = float(column[high]), float(times[high])
            values = column
        elif type(column) is list and column and block.sources[j][0] != "tracked" \
                and type(column[0]) is int:
            # Whole numbers a slot holds: the extremes are found as for floats.
            numbers = np.asarray(column, dtype=float)
            if key not in parent:
                parent[key] = _initial(column[0], float(times[0]))
                parent[key]["initial"] = column[0]
            entry = parent[key]
            entry["final"] = column[-1]
            low, high = int(np.argmin(numbers)), int(np.argmax(numbers))
            if "min" not in entry or numbers[low] < entry["min"]:
                entry["min"], entry["time_min"] = float(numbers[low]), float(times[low])
            if "max" not in entry or numbers[high] > entry["max"]:
                entry["max"], entry["time_max"] = float(numbers[high]), float(times[high])
            values = column
        elif type(column) is list and column and block.sources[j][0] != "tracked" \
                and block.sources[j][0] != "const" and _scalar(column[0]) is None:
            # Values of one kind that is not a number: only the first and the last count.
            if key not in parent:
                parent[key] = _initial(column[0], float(times[0]))
                parent[key]["initial"] = column[0]
            parent[key]["final"] = column[-1]
            values = column
        elif type(column) is list and column and block.sources[j][0] == "const" \
                and (type(column[0]) in _ATOMIC or _scalar(column[0]) is None):
            # The same value at every step counts once, at the first.
            value = column[0]
            if key not in parent:
                parent[key] = _initial(value, float(times[0]))
                parent[key]["initial"] = value
            entry = parent[key]
            entry["final"] = value
            number = _scalar(value)
            if number is not None:
                if "min" not in entry or number < entry["min"]:
                    entry["min"], entry["time_min"] = number, float(times[0])
                if "max" not in entry or number > entry["max"]:
                    entry["max"], entry["time_max"] = number, float(times[0])
            values = column
        else:
            values = column if type(column) is list else column.tolist()
            for time_value, value in zip(times.tolist(), values):
                if key not in parent:
                    parent[key] = _initial(value, time_value)
                    parent[key]["initial"] = value
                    parent[key]["final"] = value
                    continue
                entry = parent[key]
                entry["final"] = value
                number = _scalar(value)
                if number is not None:
                    if "min" not in entry or number < entry["min"]:
                        entry["min"], entry["time_min"] = number, time_value
                    if "max" not in entry or number > entry["max"]:
                        entry["max"], entry["time_max"] = number, time_value
        found = series.get((bucket, owner, key))
        if found is None:
            found = series[(bucket, owner, key)] = ([], [])
        _as_parts(found)
        found[0].append(times)
        found[1].append(values)


def _as_parts(found):
    """Turn a series of single values into a list of parts, once a block joins it."""
    times, values = found
    if times and type(times[0]) is not np.ndarray and type(times[0]) is not list:
        loose_times, loose_values = list(times), list(values)
        times.clear()
        values.clear()
        times.append(loose_times)
        values.append(loose_values)


def _organize_rows(records, grouped, series, full, steady):
    for row in records:
        owner = row["component_name"]
        attr = row["attribute"]
        kind = row["component_type"]
        bucket = "tracked" if kind == "TrackedState" else "balances" if kind == "Balance" else "components"
        parent = grouped[bucket] if bucket == "tracked" else grouped[bucket].setdefault(owner, {})
        key = attr
        time_value = row.get("time")
        value = row["value"]
        if steady:
            parent[key] = {"final": _snapshot(value)}
            continue
        if key not in parent:
            parent[key] = _initial(value, time_value)
            if full:
                parent[key]["initial"] = value
                parent[key]["final"] = value
        else:
            if full:
                entry = parent[key]
                entry["final"] = value
                number = _scalar(value)
                if number is not None:
                    if "min" not in entry or number < entry["min"]:
                        entry["min"], entry["time_min"] = number, time_value
                    if "max" not in entry or number > entry["max"]:
                        entry["max"], entry["time_max"] = number, time_value
            else:
                update_entry(parent[key], value, time_value)
        if full and time_value is not None:
            times, values = series.setdefault((bucket, owner, key), ([], []))
            if times and type(times[-1]) in (np.ndarray, list):
                # After a block: single values go in a part of their own.
                if type(times[-1]) is np.ndarray:
                    times.append([])
                    values.append([])
                times[-1].append(float(time_value))
                values[-1].append(value)
            else:
                times.append(float(time_value))
                values.append(value)


def steady_result(records, *, network, diagnostics=None, metadata=None, elapsed=None):
    data = organized_records(records, steady=True)
    sol = getattr(diagnostics, "sol", None)
    raw_residual = None if sol is None else getattr(sol, "fun", None)
    residual_values = None if raw_residual is None else np.asarray(raw_residual, dtype=float)
    data.update(
        time=float(network.time.value),
        history="steady",
        events={"sensor": network.sensor_event_records(), "sequence": []},
        solver={
            "success": True,
            "final_time": float(network.time.value),
            "elapsed_s": float(elapsed if elapsed is not None else getattr(diagnostics, "elapsed_time", 0.0)),
            "status": None if sol is None else getattr(sol, "status", None),
            "message": "Static evaluation" if sol is None else str(getattr(sol, "message", "")),
            "function_evaluations": None if sol is None else getattr(sol, "nfev", None),
            "jacobian_evaluations": None if sol is None else getattr(sol, "njev", None),
            "max_residual": None if residual_values is None else (
                float(np.max(np.abs(residual_values))) if residual_values.size else 0.0
            ),
            "cost": None if sol is None else getattr(sol, "cost", None),
            "optimality": None if sol is None else getattr(sol, "optimality", None),
            "variable_count": None if sol is None else len(getattr(sol, "x", ())),
            "residual_count": None if residual_values is None else residual_values.size,
        },
    )
    return data


class SummaryAccumulator:
    """Streaming tracked-value summaries with constant per-track storage."""

    def __init__(self):
        self.tracked: dict[str, dict[str, Any]] = {}
        self.samples = 0

    def add(self, records, time_value: float) -> None:
        for record in records:
            attr = record["attribute"]
            value = record["value"]
            if attr not in self.tracked:
                self.tracked[attr] = _initial(value, time_value)
            else:
                update_entry(self.tracked[attr], value, time_value)
        self.samples += 1

    def add_columns(self, names, columns, times) -> None:
        """``add`` for many times at once: ``columns[j][i]`` is the value of ``names[j]`` at ``times[i]``."""
        times = np.asarray(times, dtype=float)
        for name, column in zip(names, columns):
            numbers = np.asarray(column) if len(column) and type(column[0]) is float else None
            if numbers is None or numbers.dtype != float or numbers.ndim != 1:
                # Values that are not plain numbers are taken one at a time.
                for value, time_value in zip(column, times.tolist()):
                    if name not in self.tracked:
                        self.tracked[name] = _initial(value, time_value)
                    else:
                        update_entry(self.tracked[name], value, time_value)
                continue
            if name not in self.tracked:
                self.tracked[name] = _initial(float(numbers[0]), float(times[0]))
            entry = self.tracked[name]
            entry["final"] = float(numbers[-1])
            finite = np.isfinite(numbers)
            if not finite.any():
                continue
            # The first time each extreme is reached is the one that is kept.
            low = int(np.argmin(np.where(finite, numbers, np.inf)))
            high = int(np.argmax(np.where(finite, numbers, -np.inf)))
            if "min" not in entry or numbers[low] < entry["min"]:
                entry["min"], entry["time_min"] = float(numbers[low]), float(times[low])
            if "max" not in entry or numbers[high] > entry["max"]:
                entry["max"], entry["time_max"] = float(numbers[high]), float(times[high])
        self.samples += len(times)
