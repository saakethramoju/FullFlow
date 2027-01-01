"""Make a table of a function on a grid and keep it in an HDF5 file that ``Map.from_hdf5`` reads."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import partial
from pathlib import Path
import json
import time

import h5py
import numpy as np

from fullflow.Exceptions import FullFlowMapError

from .HDF5 import _initialize_file, _now, dataset_names, hdf5_path, safe_group_name, writing

_FORMAT = "rectangular-grid-map-v1"
_SPACINGS = ("linear", "log", "values")
_RESERVED = {"axes", "outputs", "status"}
# Points in a row that are given to one worker, and that a solve goes through one after the other.
# The number of workers does not change it, so it does not change the table either.
_BLOCK = 16


class MapGenerationError(FullFlowMapError, RuntimeError):
    """A map could not be made or gone on with."""


class MapOutputError(FullFlowMapError, TypeError):
    """The function of a map returned something that is not a number for each name."""


@dataclass(frozen=True)
class Axis:
    """One input of a map: its name, its grid values, and how to interpolate between them.

    ``spacing="log"`` interpolates on the logarithm of the values.
    """

    name: str
    values: np.ndarray
    units: str = ""
    spacing: str = "values"

    def __str__(self) -> str:
        values = np.asarray(self.values)
        if values.ndim != 1 or values.size == 0:
            summary = f"shape={values.shape}"
        else:
            units = f" {self.units}" if self.units else ""
            summary = f"{values.size} point{'s' * (values.size > 1)}, {values[0]:g} to {values[-1]:g}{units}"
        return f"Axis({self.name!r}, {summary}, spacing={self.spacing!r})"

    @classmethod
    def linear(cls, name: str, start: float, stop: float, count: int, units: str = "") -> Axis:
        """Evenly spaced values from ``start`` to ``stop``."""
        return cls(name, np.linspace(start, stop, count, dtype=float), units, "linear")

    @classmethod
    def log(cls, name: str, start: float, stop: float, count: int, units: str = "") -> Axis:
        """Values with the same ratio from one to the next, interpolated on their logarithm."""
        return cls(name, np.geomspace(start, stop, count, dtype=float), units, "log")

    @classmethod
    def values(cls, name: str, values, units: str = "") -> Axis:
        """The values that are given, in rising order."""
        return cls(name, np.asarray(values, dtype=float), units, "values")


def _check_name(name, label) -> None:
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"{label} names must be non-empty strings.")
    if "/" in name:
        raise ValueError(f"{label} name '{name}' cannot contain '/'.")


def _axes(axes, log) -> list[Axis]:
    """The axes of a map from a dictionary of arrays or a list of ``Axis``, checked."""
    log = [log] if isinstance(log, str) else list(log)
    if isinstance(axes, Mapping):
        axes = [Axis(name, np.asarray(values, dtype=float), "", "log" if name in log else "linear")
                for name, values in axes.items()]
    elif log:
        raise ValueError("log goes with a dictionary of axes. An Axis says itself how it is spaced.")
    axes = list(axes)
    if not axes:
        raise ValueError("At least one axis is required.")
    names = [axis.name for axis in axes]
    if len(set(names)) != len(names):
        raise ValueError("Axis names must be unique.")
    unknown = [name for name in log if name not in names]
    if unknown:
        raise ValueError(f"log names {unknown}, which are not axes.")
    for axis in axes:
        _check_name(axis.name, "Axis")
        values = np.asarray(axis.values, dtype=float)
        if axis.spacing not in _SPACINGS:
            raise ValueError(f"Axis '{axis.name}' has unsupported spacing '{axis.spacing}'.")
        if values.ndim != 1 or len(values) < 2:
            raise ValueError(f"Axis '{axis.name}' must be a list of two values or more.")
        if not np.all(np.isfinite(values)):
            raise ValueError(f"Axis '{axis.name}' values must all be finite.")
        if np.any(np.diff(values) <= 0.0):
            raise ValueError(f"Axis '{axis.name}' must be strictly increasing.")
        if axis.spacing == "log" and values[0] <= 0.0:
            raise ValueError(f"Log axis '{axis.name}' must contain only positive values.")
    return axes


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return repr(value)


def _read_json(attrs, name, default):
    value = attrs.get(name)
    if value is None:
        return default
    return json.loads(value.decode("utf-8") if isinstance(value, bytes) else value)


def _numbers(evaluate, outputs, /, **inputs) -> dict[str, float]:
    """What ``evaluate`` gives at one point, as a number for each output."""
    values = evaluate(**inputs)
    if not isinstance(values, dict):
        raise MapOutputError("evaluate() must return a dictionary of scalar outputs.")
    found = {}
    for name, value in values.items():
        if outputs is not None and name not in outputs:
            continue
        try:
            _check_name(name, "Output")
        except ValueError as error:
            raise MapOutputError(str(error)) from error
        if name in _RESERVED:
            raise MapOutputError(f"evaluate() output name '{name}' is reserved.")
        if isinstance(value, (str, bytes, bool, np.bool_)) or np.ndim(value) != 0:
            raise MapOutputError(f"evaluate() output '{name}' must be one number.")
        try:
            found[name] = float(value)
        except Exception as error:
            raise MapOutputError(f"evaluate() output '{name}' must be one number.") from error
    missing = [name for name in outputs or () if name not in found]
    if missing:
        raise MapOutputError(f"evaluate() did not return required outputs: {missing}")
    return found


def _stops(raise_errors, error) -> bool:
    """Whether an error ends the work, or is written down as a point that failed."""
    from fullflow.Engine.workers import WorkerError

    return raise_errors or isinstance(error, (MapOutputError, WorkerError))


class _Table:
    """The outputs of a map in memory, and the group of the file that they are written to."""

    def __init__(self, path, group, axes, constants, metadata, fill_value, compression, compression_opts):
        self.path, self.group, self.axes = path, group, axes
        self.constants, self.metadata = constants, metadata
        self.fill_value = fill_value
        self.options = {"chunks": True, "compression": compression,
                        "compression_opts": compression_opts if compression is not None else None}
        self.shape = tuple(len(axis.values) for axis in axes)
        self.success = np.zeros(self.shape, dtype=bool)
        self.message = np.full(self.shape, "", dtype=object)
        self.outputs = None
        self.waiting = []

    def name_outputs(self, names):
        self.outputs = {name: np.full(self.shape, self.fill_value, dtype=float) for name in names}

    def put(self, index, values, error):
        if error is None:
            for name, table in self.outputs.items():
                table[index] = values[name]
            self.success[index], self.message[index] = True, ""
        else:
            for table in self.outputs.values():
                table[index] = self.fill_value
            self.success[index], self.message[index] = False, f"{type(error).__name__}: {error}"
        self.waiting.append(index)

    def inputs(self, index):
        point = dict(self.constants)
        point.update((axis.name, float(axis.values[i])) for axis, i in zip(self.axes, index))
        return point

    def take_up(self, wanted) -> bool:
        """Read what an earlier run left in the file; False where it left nothing."""
        if not self.path.exists():
            return False
        with h5py.File(self.path, "r") as file:
            if self.group not in file:
                return False
            group = file[self.group]
            for name in ("axes", "outputs", "status"):
                if not isinstance(group.get(name), h5py.Group):
                    raise MapGenerationError(f"Existing map group is missing required group '{name}'.")
            self._compare(group)
            names = list(wanted) if wanted is not None else dataset_names(group["outputs"], set())
            if not names:
                raise MapGenerationError("Existing map group does not contain any output datasets.")
            missing = [name for name in names if name not in group["outputs"]]
            if missing:
                raise MapGenerationError(f"Existing map group is missing requested outputs: {missing}")
            for where in [f"outputs/{name}" for name in names] + ["status/success", "status/message"]:
                if where not in group or group[where].shape != self.shape:
                    raise MapGenerationError(f"Existing map does not have '{where}' on the requested grid.")
            self.outputs = {name: group["outputs"][name][()].astype(float) for name in names}
            self.success = group["status/success"][()].astype(bool)
            self.message = group["status/message"].asstr()[()]
        return True

    def _compare(self, group):
        """Stop where the map in the file was made for something else."""
        for axis in self.axes:
            kept = group["axes"].get(axis.name)
            if kept is None:
                raise MapGenerationError(f"Existing map group is missing axis '{axis.name}'.")
            if not np.array_equal(kept[()], np.asarray(axis.values, dtype=float)):
                raise MapGenerationError(f"Existing map axis '{axis.name}' does not match requested axis.")
            spacing = kept.attrs.get("spacing", "values")
            spacing = spacing.decode("utf-8") if isinstance(spacing, bytes) else spacing
            if (spacing == "log") != (axis.spacing == "log"):
                raise MapGenerationError(f"Existing map axis '{axis.name}' has spacing {spacing!r}; "
                                         f"requested spacing {axis.spacing!r}.")
        order = _read_json(group.attrs, "axis_order", None)
        if order and order != [axis.name for axis in self.axes]:
            raise MapGenerationError("Existing map axis order does not match requested axis order.")
        for name in ("constants", "metadata"):
            asked = json.loads(json.dumps(getattr(self, name), default=_json_default))
            if _read_json(group.attrs, name, {}) != asked:
                raise MapGenerationError(f"Existing map {name} do not match requested {name}. "
                                         "Use overwrite=True to make the map again.")

    def create(self, name):
        with writing(self.path) as file:
            _initialize_file(file)
            file.attrs["map_schema"] = _FORMAT
            if self.group in file:
                del file[self.group]
            group = file.create_group(self.group)
            group.attrs["kind"] = "map"
            group.attrs["name"] = name
            group.attrs["map_format"] = _FORMAT
            group.attrs["created_utc"] = _now()
            group.attrs["axis_order"] = json.dumps([axis.name for axis in self.axes])
            group.attrs["output_names"] = json.dumps(list(self.outputs))
            group.attrs["constants"] = json.dumps(self.constants, default=_json_default)
            group.attrs["metadata"] = json.dumps(self.metadata, default=_json_default)
            for axis in self.axes:
                kept = group.create_dataset(f"axes/{axis.name}", data=np.asarray(axis.values, dtype=float))
                kept.attrs.update(name=axis.name, units=axis.units, spacing=axis.spacing)
            for output in self.outputs:
                group.create_dataset(f"outputs/{output}", shape=self.shape, dtype="f8", fillvalue=self.fill_value,
                                     **self.options)
            group.create_dataset("status/success", shape=self.shape, dtype="?", fillvalue=False, **self.options)
            group.create_dataset("status/message", shape=self.shape, dtype=h5py.string_dtype("utf-8"), chunks=True)

    def write(self):
        """Put the points that wait into the file, a box around them at a time."""
        if not self.waiting:
            return
        points = np.array(self.waiting)
        box = tuple(slice(low, high + 1) for low, high in zip(points.min(axis=0), points.max(axis=0)))
        with writing(self.path) as file:
            group = file[self.group]
            for name, table in self.outputs.items():
                group["outputs"][name][box] = table[box]
            group["status/success"][box] = self.success[box]
            group["status/message"][box] = self.message[box]
        self.waiting = []


def _blocks(shape):
    """The grid in short rows, each a list of points, and each row beside the one before it."""
    along = int(np.argmax(shape))
    others = [size for axis, size in enumerate(shape) if axis != along]
    starts = list(range(0, shape[along], _BLOCK))
    for count, other in enumerate(_there_and_back(others)):
        for first in starts if count % 2 == 0 else reversed(starts):
            row = range(first, min(first + _BLOCK, shape[along]))
            yield [other[:along] + (i,) + other[along:] for i in row]


def _there_and_back(sizes):
    """Every index of a grid of ``sizes``, so that one differs from the next by one step."""
    if not sizes:
        yield ()
        return
    for i, rest in enumerate([list(_there_and_back(sizes[1:]))] * sizes[0]):
        for item in rest if i % 2 == 0 else reversed(rest):
            yield (i, *item)


def generate_map(
    filename: str | Path,
    axes: Mapping | list[Axis] | tuple[Axis, ...],
    evaluate: Callable,
    group: str = "map",
    outputs: list[str] | tuple[str, ...] | None = None,
    constants: dict | None = None,
    metadata: dict | None = None,
    resume: bool = True,
    overwrite: bool = False,
    fill_value: float = np.nan,
    compression: str | None = "gzip",
    compression_opts=None,
    flush_every: int = 25,
    raise_errors: bool = False,
    log: str | list[str] | tuple[str, ...] = (),
    workers: int = 1,
) -> str:
    """Make a table of ``evaluate`` on a grid and keep it in an HDF5 file.

    ``axes`` is a dictionary with the values of each input. ``evaluate`` is called with one
    value of each, and with ``constants``, and returns a dictionary of numbers. ``log``
    names the axes to interpolate on their logarithm.

    ``workers`` is how many points are worked out at the same time, each in a process of
    its own. An existing map is gone on with, unless ``overwrite`` is True. A point that
    fails is written down and left out, unless ``raise_errors`` is True. Returns the filename.
    """
    from fullflow.Engine import workers as together

    workers = int(workers)
    if workers < 1:
        raise ValueError("workers must be 1 or more.")
    together.refuse_in_a_worker(workers)
    path = hdf5_path(filename)
    axes = _axes(axes, log)
    constants = dict(constants or {})
    both = {axis.name for axis in axes} & set(constants)
    if both:
        raise ValueError(f"{sorted(both)} are axes and constants at once.")
    if outputs is not None:
        outputs = [outputs] if isinstance(outputs, str) else list(outputs)
        if not outputs or len(outputs) != len(set(outputs)):
            raise ValueError("outputs must be one name or more, each once.")
        for name in outputs:
            _check_name(name, "Output")
            if name in _RESERVED:
                raise ValueError(f"Output name '{name}' is reserved.")

    group = group.strip("/") or "map"
    table = _Table(path, safe_group_name(group), axes, constants, dict(metadata or {}),
                   fill_value, compression, compression_opts)
    there = not overwrite and table.take_up(outputs)
    if there and not resume:
        raise FileExistsError(f"HDF5 group '{table.group}' already exists in '{path}'. "
                              "Use resume=True or overwrite=True.")

    function = partial(_numbers, evaluate, outputs)
    stop = partial(_stops, raise_errors)
    start = together.Start(evaluate)
    solves = bool(start.networks)
    rows = [row for row in ([index for index in block if not table.success[index]] for block in _blocks(table.shape))
            if row]
    if outputs is not None and table.outputs is None:
        table.name_outputs(outputs)
    failed = []                                 # points that failed before the outputs had names
    before = start.read() if solves else None   # what the States held after the last point worked out here
    first = None                                # the first point that worked, to compare the workers with
    written = time.monotonic()

    def keep(index, result, error):
        nonlocal there, written
        if error is not None and stop(error):
            raise error
        if table.outputs is None:
            if error is not None:
                failed.append((index, error))
                return
            table.name_outputs(result)
        if not there:
            table.create(group)
            there = True
            for earlier in failed:
                table.put(earlier[0], None, earlier[1])
        table.put(index, result, error)
        if flush_every and len(table.waiting) >= flush_every and time.monotonic() - written >= 1.0:
            table.write()
            written = time.monotonic()

    def lead(index):
        """Work out a point here, from the last point that was worked out here."""
        nonlocal before, first
        point, held = table.inputs(index), before
        (result, error), = together.call_all(function, [point], start, held, stop)
        if error is None:
            first = first or (point, held, result)
            if solves:
                before = start.read()
        keep(index, result, error)

    def handed_out():
        for row in rows:
            # Where a Network is solved, each row begins from the first point of the row before it.
            # The first point that works is what the workers are compared with.
            while row and (first is None or solves):
                lead(row[0])
                row = row[1:]
                if first is not None:
                    break
            if row:
                yield row, [table.inputs(index) for index in row], before, first

    try:
        if workers == 1:
            for row in rows:
                if solves:
                    lead(row[0])
                    row = row[1:]
                results = together.call_all(function, map(table.inputs, row), start, before, stop)
                for index, (result, error) in zip(row, results):
                    keep(index, result, error)
        else:
            for row, results in together.run_jobs(function, handed_out(), workers, stop):
                for index, (result, error) in zip(row, results):
                    keep(index, result, error)
    finally:
        if there:
            table.write()
    if table.outputs is None:
        raise MapGenerationError("Every point of the map failed. The first one: "
                                 f"{type(failed[0][1]).__name__}: {failed[0][1]}") from failed[0][1]
    return str(path)
