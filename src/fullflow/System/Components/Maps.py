from __future__ import annotations

from collections.abc import Mapping
from bisect import bisect_right
import csv
import itertools
import math
from pathlib import Path
from typing import TYPE_CHECKING
import json

import h5py
import numpy as np

from fullflow.Exports.HDF5 import dataset_names, hdf5_filename, safe_group_name
from fullflow.Exceptions import MapLoadError, MapRangeError
from fullflow.System import Component, State
from fullflow.System.State import is_state_like


def _grid_interpolator():
    from scipy.interpolate import RegularGridInterpolator

    return RegularGridInterpolator

if TYPE_CHECKING:
    from fullflow.System import Network


def _decode_string(value):
    if isinstance(value, bytes):
        return value.decode("utf-8")

    return value


def _read_json_attr(attrs, name: str, default=None):
    if name not in attrs:
        return default

    value = _decode_string(attrs[name])

    if isinstance(value, str):
        return json.loads(value)

    return value


def _axis_values_and_spacing(axis):
    if isinstance(axis, dict):
        if "values" not in axis:
            raise ValueError("Axis dictionaries must contain a 'values' entry.")

        values = axis["values"]
        spacing = axis.get("spacing", "linear")

    elif hasattr(axis, "values") and hasattr(axis, "spacing"):
        values = axis.values
        spacing = axis.spacing

    else:
        values = axis
        spacing = "linear"

    spacing = _decode_string(spacing)

    if spacing is None or spacing == "":
        spacing = "linear"

    spacing = str(spacing).lower()

    if spacing not in {"linear", "values", "log"}:
        raise ValueError(
            f"Unsupported axis spacing '{spacing}'. "
            "Supported spacing values are 'linear', 'values', and 'log'."
        )

    return np.asarray(values, dtype=float), spacing


def _interpolation_axis_values(component_name: str, input_name: str, values, spacing: str):
    if spacing == "log":
        if np.any(values <= 0.0):
            raise ValueError(f"{component_name}: log-spaced axis '{input_name}' requires all values to be positive.")

        return np.log(values)

    return values


def _read_csv(name, filename):
    """The columns of a CSV file as numbers, and the line that each row is on."""
    try:
        with open(filename, encoding="utf-8-sig", newline="") as file:
            reader = csv.reader(file)
            rows = [(reader.line_num, row) for row in reader if any(cell.strip() for cell in row)]
    except OSError as error:
        raise MapLoadError(f"{name}: '{filename}' could not be read: {error}") from error
    if len(rows) < 2:
        raise MapLoadError(f"{name}: '{filename}' needs a line of names and lines of numbers below it.")
    names = [cell.strip() for cell in rows[0][1]]
    while names and not names[-1]:
        names.pop()
    if not all(names) or len(set(names)) != len(names):
        raise MapLoadError(f"{name}: each column of '{filename}' needs a name of its own. Got {names}.")
    columns = {column: [] for column in names}
    for line, row in rows[1:]:
        if len(row) < len(names) or any(cell.strip() for cell in row[len(names):]):
            raise MapLoadError(f"{name}: line {line} of '{filename}' does not have {len(names)} numbers.")
        for column, cell in zip(names, row):
            try:
                value = float(cell)
            except ValueError:
                value = math.nan
            if not math.isfinite(value):
                raise MapLoadError(f"{name}: line {line} of '{filename}' has {cell.strip()!r} for {column!r}, "
                                   "which is not a number.")
            columns[column].append(value)
    return {column: np.array(values) for column, values in columns.items()}, [line for line, _ in rows[1:]]


def _slope_inside(before, after, h_before, h_after):
    """Steffen's slope at a point between two intervals that rise by ``before`` and ``after``.

    It is nought where the table turns, and never so steep that a value goes past a point beside it.
    """
    if before == 0.0 or after == 0.0 or (before < 0.0) != (after < 0.0):
        return 0.0
    slope = abs((before * h_after + after * h_before) / (h_before + h_after))
    steepest = 2.0 * min(abs(before), abs(after))
    if slope > steepest:
        slope = steepest
    return slope if before > 0.0 else -slope


def _slope_end(last, next_, h_last, h_next):
    """Steffen's slope at the end of a table, from the parabola through its last three points."""
    share = h_last / (h_last + h_next)
    slope = last * (1.0 + share) - next_ * share
    if slope == 0.0 or last == 0.0 or (slope < 0.0) != (last < 0.0):
        return 0.0
    if abs(slope) > 2.0 * abs(last):
        return 2.0 * last
    return slope


def _smooth(axes, start, n, i, u, before, low, high, after):
    """The value a fraction ``u`` of the way from point ``i`` of an axis to the next.

    The axis has ``n`` points, from ``start`` on in ``axes``. ``low`` and ``high`` are the values
    at the two points, and ``before`` and ``after`` those at the points beside them, where the axis
    has them. Between the points a cubic with continuous slopes that never goes past ``low`` or
    ``high``; beyond the ends of the axis a straight line on the slope there.
    """
    at = start + i
    h = axes[at + 1] - axes[at]
    rise = (high - low) / h
    h_before = h
    h_after = h
    rise_before = rise
    rise_after = rise
    if i > 0:
        h_before = axes[at] - axes[at - 1]
        rise_before = (low - before) / h_before
    if i + 2 < n:
        h_after = axes[at + 2] - axes[at + 1]
        rise_after = (after - high) / h_after
    if i > 0:
        slope_low = _slope_inside(rise_before, rise, h_before, h)
    elif n > 2:
        slope_low = _slope_end(rise, rise_after, h, h_after)
    else:
        slope_low = rise
    if i + 2 < n:
        slope_high = _slope_inside(rise, rise_after, h, h_after)
    elif n > 2:
        slope_high = _slope_end(rise, rise_before, h, h_before)
    else:
        slope_high = rise
    a = h * slope_low
    b = h * slope_high
    if u < 0.0:
        return low + a * u
    if u >= 1.0:
        return high + b * (u - 1.0)
    change = high - low
    value = low + u * (a + u * ((3.0 * change - 2.0 * a - b) + u * ((a + b) - 2.0 * change)))
    # Rounding may not take a value past the points on either side.
    if value < low and value < high:
        return low if low < high else high
    if value > low and value > high:
        return low if low > high else high
    return value


def _smooth_point(flat, axes, spans, work, count, column):
    """One output of a smooth Map, from the cells of its inputs in ``work``.

    The inputs are taken from the last to the first: the points around the point on the last axis
    give a value at each of the nearest points of the axis before it, and so on, so that no value
    goes past the corners of its cell. ``flat`` is the table in a row, ``axes`` all axes in a row,
    and ``spans`` has for each input where its axis begins in ``axes``, its length, and how far
    apart its points lie in ``flat``. ``work`` has the cell and fraction of each input from
    ``4 * count`` on, and room for the four values of each input before that and a count after it.
    """
    offset = column
    for level in range(count):
        low = int(work[4 * count + 2 * level]) - 1
        if low < 0:
            low = 0
        work[6 * count + level] = low
        offset = offset + low * int(spans[3 * level + 2])
    value = 0.0
    done = False
    while not done:
        value = flat[offset]
        level = count - 1
        climbing = True
        while climbing:
            i = int(work[4 * count + 2 * level])
            k = int(work[6 * count + level])
            n = int(spans[3 * level + 1])
            stride = int(spans[3 * level + 2])
            work[4 * level + k - i + 1] = value
            high = i + 2
            if high > n - 1:
                high = n - 1
            if k < high:
                work[6 * count + level] = k + 1
                offset = offset + stride
                climbing = False
            else:
                value = _smooth(axes, int(spans[3 * level]), n, i, work[4 * count + 2 * level + 1],
                                work[4 * level], work[4 * level + 1], work[4 * level + 2], work[4 * level + 3])
                low = i - 1
                if low < 0:
                    low = 0
                work[6 * count + level] = low
                offset = offset - (high - low) * stride
                if level == 0:
                    climbing = False
                    done = True
                else:
                    level = level - 1
    return value


class Map(Component):
    """Generic N-dimensional interpolation component for tabulated engineering data.

    Use it for performance maps, test data, and other tables, such as pump curves or
    valve characteristics, with one or more inputs. Results between table points are
    interpolated; outside the table the solve stops with an error unless
    ``extrapolate=True``.

    ``interpolation="smooth"`` draws a curve with continuous slopes through the points in place
    of straight lines, which lets a solve take longer steps. The curve never goes past the points
    on either side of it, so a table of positive values stays positive."""

    _smooth = False

    # The tables, which change only when another group is read; operating-point checkpoints skip them.
    _checkpoint_static = frozenset({
        "output_maps", "_interpolators", "input_names", "axis_values", "axis_spacing",
        "axis_sort_indices", "axis_interpolation_values", "_point_metadata",
        "_table", "_axes", "_limits", "_logarithmic", "_corners",
        "_combined_output_names", "_file", "_wanted_outputs", "_group_state", "_group", "differences",
        "_smooth", "_flat", "_joined", "_spans", "_work",
    })

    _reserved_output_names = {
        "name",
        "network",
        "inputs",
        "axes",
        "outputs",
        "extrapolate",
        "input_names",
        "axis_values",
        "axis_sort_indices",
        "axis_spacing",
        "axis_interpolation_values",
        "output_maps",
        "_scipy_interpolators",
        "_combined_output_names",
        "_interpolators",
        "_last_interpolation_point",
        "_last_interpolation_values",
        "_point_metadata",
        "_table",
        "_axes",
        "_limits",
        "_logarithmic",
        "_corners",
        "_file",
        "_wanted_outputs",
        "_group_state",
        "_group",
        "differences",
        "interpolation",
        "_interpolation_option",
        "_smooth",
        "_flat",
        "_joined",
        "_spans",
        "_work",
    }

    def __init__(
        self,
        name: str,
        network: Network,
        inputs: dict[str, State],
        axes: dict[str, object],
        outputs: dict[str, object],
        extrapolate: bool = False,
        interpolation: str = "linear",
    ):

        self.setup()

        # A subclass whose own constructor does not name it is given no State for it.
        given = self.__dict__.get("interpolation")
        if given is not None:
            interpolation = given._value if given._expr is None else None
        if not isinstance(interpolation, str) or interpolation not in ("linear", "smooth"):
            raise ValueError(f"{self.name}: interpolation must be 'linear' or 'smooth'. Got {interpolation!r}.")
        self._smooth = interpolation == "smooth"

        if not isinstance(self.inputs.value, dict):
            raise TypeError(f"{self.name}: inputs must be a dictionary of input States.")

        if not isinstance(self.axes.value, dict):
            raise TypeError(f"{self.name}: axes must be a dictionary of axis values.")

        if not isinstance(self.outputs.value, dict):
            raise TypeError(f"{self.name}: outputs must be a dictionary of output maps.")

        self.input_names = list(self.inputs.value.keys())
        # Results leave the option out, and keep an input or an attribute of that name.
        option = self.__dict__.get("interpolation")
        if option is not None and "interpolation" in self.input_names:
            del self.__dict__["interpolation"]
            option = None
        self._interpolation_option = option

        if not self.input_names:
            raise ValueError(f"{self.name}: at least one input is required.")

        if len(self.input_names) != len(set(self.input_names)):
            raise ValueError(f"{self.name}: input names must be unique.")

        for input_name in self.input_names:
            if not isinstance(input_name, str) or not input_name.strip():
                raise ValueError(f"{self.name}: input names must be non-empty strings.")

        # Where the tables came from, when another group of the same file can take their place.
        self._file = None
        self._wanted_outputs = None
        self._group_state = None
        self._group = None
        self.differences = {}
        self._take(self.axes.value, self.outputs.value, first=True)

    def _take(self, axes, outputs, first):
        """Check the axes and output tables and make them the Map's own.

        ``first`` is False for another group of the Map's file: it must have the
        Map's inputs and outputs.
        """
        missing_axes = [input_name for input_name in self.input_names if input_name not in axes]

        if missing_axes:
            raise ValueError(f"{self.name}: missing axes for inputs: {missing_axes}")

        extra_axes = [axis_name for axis_name in axes if axis_name not in self.inputs.value]

        if extra_axes:
            raise ValueError(f"{self.name}: axes were provided for unknown inputs: {extra_axes}")

        axis_values = {}
        axis_sort_indices = {}
        axis_spacing = {}
        axis_interpolation_values = {}

        for input_name in self.input_names:
            values, spacing = _axis_values_and_spacing(axes[input_name])

            if values.ndim != 1:
                raise ValueError(f"{self.name}: axis '{input_name}' must be one-dimensional.")

            if len(values) < 2:
                raise ValueError(f"{self.name}: axis '{input_name}' requires at least two points.")

            if not np.all(np.isfinite(values)):
                raise ValueError(f"{self.name}: axis '{input_name}' values must all be finite.")

            sort_indices = np.argsort(values)
            values = values[sort_indices]

            if np.any(np.diff(values) <= 0.0):
                raise ValueError(f"{self.name}: axis '{input_name}' must be strictly increasing.")

            axis_values[input_name] = values
            axis_sort_indices[input_name] = sort_indices
            axis_spacing[input_name] = spacing
            axis_interpolation_values[input_name] = _interpolation_axis_values(
                self.name,
                input_name,
                values,
                spacing,
            )

        expected_shape = tuple(
            len(axis_values[input_name])
            for input_name in self.input_names
        )

        sort_index_tuple = np.ix_(
            *[
                axis_sort_indices[input_name]
                for input_name in self.input_names
            ]
        )
        # Axes that are already in order leave the tables as they are.
        ordered = all(np.array_equal(axis_sort_indices[name], np.arange(len(axis_sort_indices[name])))
                      for name in self.input_names)

        if not outputs:
            raise ValueError(f"{self.name}: at least one output map is required.")

        if not first and tuple(outputs) != self._combined_output_names:
            raise MapLoadError(
                f"{self.name}: the group has the outputs {list(outputs)}, "
                f"but the Map was made with {list(self._combined_output_names)}."
            )

        output_maps = {}

        for output_name, values in outputs.items():
            if first:
                self._validate_output_name(output_name)
            values = np.asarray(values, dtype=float)

            if values.shape != expected_shape:
                raise ValueError(
                    f"{self.name}: output map '{output_name}' must have shape "
                    f"{expected_shape}. Got {values.shape}."
                )

            if not np.all(np.isfinite(values)):
                raise ValueError(f"{self.name}: output map '{output_name}' values must all be finite.")

            # The Map keeps tables of its own, in the order of its sorted axes.
            output_maps[output_name] = values.copy() if ordered else values[sort_index_tuple]

        # Everything was found fit: the Map takes it.
        self.axis_values = axis_values
        self.axis_sort_indices = axis_sort_indices
        self.axis_spacing = axis_spacing
        self.axis_interpolation_values = axis_interpolation_values
        self.output_maps = output_maps
        self._interpolators = None
        if first:
            from fullflow.System.State import UNASSIGNED_HINTS

            for output_name in output_maps:
                output = State()
                label = f"{self.name}:{output_name}"
                output._add_label(label)
                UNASSIGNED_HINTS[label] = (
                    f"It is the output {output_name!r} of the Map {self.name!r}, which a Map gives only once it "
                    "is evaluated: read it after a solver's solve() or initialize(), or call "
                    "evaluate_states() of the Map first, with every input given a value.")
                setattr(self, output_name, output)
        self._combined_output_names = tuple(output_maps)
        # What an evaluation reads: one table with the outputs side by side, the axes it is laid
        # out on, and the limits of each input. Compiled code reads these where they lie.
        self._table = np.ascontiguousarray(
            np.stack([output_maps[name] for name in self._combined_output_names], axis=-1), dtype=float)
        self._axes = tuple(np.ascontiguousarray(axis_interpolation_values[name], dtype=float)
                           for name in self.input_names)
        self._limits = np.array([[axis_values[name][0], axis_values[name][-1]] for name in self.input_names],
                                dtype=float)
        self._logarithmic = tuple(axis_spacing[name] == "log" for name in self.input_names)
        self._corners = (tuple(itertools.product((0, 1), repeat=len(self.input_names)))
                         if len(self.input_names) > 2 else None)
        if self._smooth:
            # What a smooth evaluation reads, in rows of numbers: see ``_smooth_point``.
            count = len(self.input_names)
            self._flat = self._table.reshape(-1)
            self._joined = np.ascontiguousarray(np.concatenate(self._axes))
            starts = np.cumsum([0] + [len(axis) for axis in self._axes])
            self._spans = np.array([[starts[index], len(axis), self._table.strides[index] // self._table.itemsize]
                                    for index, axis in enumerate(self._axes)], dtype=float).reshape(-1)
            self._work = np.zeros(7 * count)
        self._last_interpolation_point = None
        self._last_interpolation_values = None
        self._point_metadata = tuple(
            (
                input_name,
                axis_values[input_name][0],
                axis_values[input_name][-1],
                axis_spacing[input_name] == "log",
            )
            for input_name in self.input_names
        )

    @property
    def _scipy_interpolators(self):
        """A SciPy interpolator for each output, made when first asked for."""
        if self._interpolators is None:
            axes = [self.axis_interpolation_values[input_name] for input_name in self.input_names]
            self._interpolators = {
                output_name: _grid_interpolator()(axes, values, bounds_error=False, fill_value=None)
                for output_name, values in self.output_maps.items()
            }
        return self._interpolators

    def _validate_output_name(self, output_name: str) -> None:
        if not isinstance(output_name, str) or not output_name.strip():
            raise ValueError(f"{self.name}: output names must be non-empty strings.")

        if output_name in self._reserved_output_names:
            raise ValueError(f"{self.name}: output name '{output_name}' is reserved.")

        if hasattr(self, output_name):
            raise ValueError(
                f"{self.name}: output name '{output_name}' conflicts with an existing Map attribute."
            )

    @staticmethod
    def _hdf5_output_name_map(component_name: str, outputs, available_outputs):
        available_outputs = [
            str(_decode_string(output_name))
            for output_name in available_outputs
        ]

        if outputs is None:
            return {
                output_name: output_name
                for output_name in available_outputs
            }

        if isinstance(outputs, Mapping):
            dataset_to_output = {}
            used_output_names = set()
            used_dataset_names = set()

            for output_name, dataset_name in outputs.items():
                output_name = str(_decode_string(output_name))
                dataset_name = str(_decode_string(dataset_name))

                if output_name in used_output_names:
                    raise MapLoadError(
                        f"{component_name}: duplicate mapped output name "
                        f"{output_name!r} is not allowed."
                    )

                if dataset_name in used_dataset_names:
                    raise MapLoadError(
                        f"{component_name}: multiple output names cannot point "
                        f"to the same HDF5 dataset {dataset_name!r}."
                    )

                used_output_names.add(output_name)
                used_dataset_names.add(dataset_name)
                dataset_to_output[dataset_name] = output_name

            return dataset_to_output

        return {
            str(_decode_string(output_name)): str(_decode_string(output_name))
            for output_name in outputs
        }

    @staticmethod
    def _validate_hdf5_output_name_map(component_name: str, output_name_map: dict[str, str]) -> None:
        if not output_name_map:
            raise MapLoadError(f"{component_name}: HDF5 map does not contain any output datasets.")

        output_names = list(output_name_map.values())
        duplicate_output_names = sorted(
            {
                output_name
                for output_name in output_names
                if output_names.count(output_name) > 1
            }
        )

        if duplicate_output_names:
            raise MapLoadError(
                f"{component_name}: duplicate mapped output names are not allowed: "
                f"{duplicate_output_names}"
            )

        for dataset_name, output_name in output_name_map.items():
            if not dataset_name:
                raise MapLoadError(f"{component_name}: HDF5 output dataset names must be non-empty.")

            if not output_name:
                raise MapLoadError(f"{component_name}: mapped output names must be non-empty.")

    @classmethod
    def from_hdf5(
        cls,
        name: str,
        network: Network,
        filename: str | Path,
        group: str | State,
        inputs: dict[str, State],
        outputs: list[str] | tuple[str, ...] | dict[str, str] | None = None,
        extrapolate: bool = False,
        interpolation: str = "linear",
    ):
        """Construct this object from a supported HDF5 file or group.

        ``group`` is the name of the group to read, or a State that holds it.
        With a State, the Map reads the group it names whenever a solve starts
        and the name has changed, so that a study can go from one group of the
        file to another. Every such group must have the Map's inputs and outputs.
        """
        filename = hdf5_filename(filename)
        group_state = group if is_state_like(group) else None
        group = cls._group_name(name, group_state.value) if group_state is not None else group
        axes, output_maps, inputs = cls._read_group(name, filename, group, inputs, outputs)

        made = cls(
            name,
            network,
            inputs=inputs,
            axes=axes,
            outputs=output_maps,
            extrapolate=extrapolate,
            interpolation=interpolation,
        )
        made._file = filename
        made._wanted_outputs = outputs
        made._group = group
        if group_state is not None:
            made._group_state = group_state
            network.__dict__.setdefault("_group_maps", []).append(made)
        return made

    @classmethod
    def from_csv(
        cls,
        name: str,
        network: Network,
        filename: str | Path,
        inputs: dict[str, State],
        outputs: list[str] | tuple[str, ...] | dict[str, str] | None = None,
        extrapolate: bool = False,
        interpolation: str = "linear",
    ):
        """Make a Map from a CSV file with a column for each input and each output.

        The first line has the names. The points fill a grid, in any order.
        ``outputs`` chooses columns, or renames them as in ``from_hdf5``.
        """
        columns, lines = _read_csv(name, filename)
        missing = [column for column in inputs if column not in columns]
        if missing:
            raise MapLoadError(f"{name}: '{filename}' has no column {missing}. It has {list(columns)}.")
        wanted = cls._hdf5_output_name_map(name, outputs, [column for column in columns if column not in inputs])
        cls._validate_hdf5_output_name_map(name, wanted)
        missing = [column for column in wanted if column not in columns]
        if missing:
            raise MapLoadError(f"{name}: '{filename}' has no column {missing}. It has {list(columns)}.")

        axes, places = {}, []
        for column in inputs:
            axes[column], place = np.unique(columns[column], return_inverse=True)
            places.append(place)
        shape = tuple(len(values) for values in axes.values())
        line = np.zeros(shape, dtype=int)
        for index, number in zip(zip(*places), lines):
            if line[index]:
                raise MapLoadError(f"{name}: lines {line[index]} and {number} of '{filename}' are the same point.")
            line[index] = number
        holes = np.argwhere(line == 0)
        if len(holes):
            point = ", ".join(f"{column}={values[i]:.10g}" for (column, values), i in zip(axes.items(), holes[0]))
            raise MapLoadError(
                f"{name}: '{filename}' does not fill a grid of {' x '.join(map(str, shape))} points. "
                f"{len(holes)} {'is' if len(holes) == 1 else 'are'} missing, the first at {point}."
            )
        tables = {}
        for column, output in wanted.items():
            tables[output] = np.empty(shape)
            tables[output][tuple(places)] = columns[column]
        return cls(name, network, inputs=inputs, axes=axes, outputs=tables, extrapolate=extrapolate,
                   interpolation=interpolation)

    @classmethod
    def from_function(
        cls,
        name: str,
        network: Network,
        function,
        inputs: dict[str, State],
        axes: dict[str, object],
        outputs: list[str] | tuple[str, ...] | None = None,
        constants: dict | None = None,
        log: str | list[str] | tuple[str, ...] = (),
        workers: int = 1,
        extrapolate: bool = False,
        interpolation: str = "linear",
    ):
        """Make a Map of a slow function, and keep its table for the next runs.

        ``function`` is called with one value of each axis and with ``constants``, and returns a
        dictionary of numbers. ``log`` and ``workers`` are as in ``generate_map``.
        The table is made again when the function, what it uses, its constants or the axes
        change. ``differences`` has how far the Map is off between the points of the table.
        """
        from fullflow.Exports.kept_maps import compare, keep_differences, kept_differences, kept_table, publish

        constants = dict(constants or {})
        path, group, work = kept_table(name, function, axes, outputs, constants, log, workers)
        made = cls.from_hdf5(name, network, work or path, group, inputs, extrapolate=extrapolate,
                              interpolation=interpolation)
        known = None if work else kept_differences(path, group, interpolation)
        if known is None:
            worst = compare(made, function, constants)
            made.differences = {output: off for output, (off, _) in worst.items()}
            keep_differences(work or path, group, made.differences, interpolation)
            size = " x ".join(str(len(values)) for values in made.axis_values.values())
            print(f"{name}: {'made' if work else 'kept'} a table of {size} points. Largest differences found between its points:")
            for output, (off, point) in worst.items():
                where = "" if point is None else " at " + ", ".join(f"{key}={value:.5g}" for key, value in point.items())
                print(f"    {output}: {100 * off:.2g}%{where}")
        else:
            made.differences = known
        if work:
            publish(work, path)
            made._file = hdf5_filename(path)
        return made

    @staticmethod
    def _group_name(name, value) -> str:
        """The group a State's value names: text as it is, a whole number by its digits."""
        if isinstance(value, str):
            return value
        if isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)):
            return str(int(value))
        if isinstance(value, (float, np.floating)) and math.isfinite(value) and float(value).is_integer():
            return str(int(value))
        raise MapLoadError(f"{name}: the group of a Map is given by its name; the State holds {value!r}.")

    @classmethod
    def _read_group(cls, name, filename, group, inputs, outputs):
        """(axes, output tables, inputs in the order of the axes) of ``group`` in the file."""
        with h5py.File(filename, "r") as file:
            if group in file:
                map_group = file[group]
            elif safe_group_name(group) in file:
                map_group = file[safe_group_name(group)]
            else:
                available = [name for name, item in file.items() if isinstance(item, h5py.Group)]
                raise MapLoadError(
                    f"{name}: could not find HDF5 map group {group!r}. "
                    f"Available top-level groups: {available}"
                )

            if "axes" in map_group and isinstance(map_group["axes"], h5py.Group):
                return cls._read_axes_group(name, map_group, inputs, outputs)
            return cls._read_flat_group(name, map_group, inputs, outputs)

    def _follow_group(self) -> None:
        """Read the group the Map's group State names now, when it is not the one in use."""
        group = self._group_name(self.name, self._group_state.value)
        if group == self._group:
            return
        axes, output_maps, inputs = self._read_group(
            self.name, self._file, group, self.inputs.value, self._wanted_outputs)
        if list(inputs) != self.input_names:
            raise MapLoadError(
                f"{self.name}: the group {group!r} has the inputs {list(inputs)}, "
                f"but the Map was made with {self.input_names}."
            )
        self._take(axes, output_maps, first=False)
        self.axes.value = axes
        self.outputs.value = output_maps
        self._group = group

    @classmethod
    def _read_axes_group(
        cls,
        name: str,
        map_group: h5py.Group,
        inputs: dict[str, State],
        outputs: list[str] | tuple[str, ...] | dict[str, str] | None,
    ):
        axes_group = map_group["axes"]
        output_group = map_group["outputs"] if "outputs" in map_group else map_group
        axis_order = _read_json_attr(map_group.attrs, "axis_order")

        if axis_order is None:
            axis_order = list(inputs.keys())

        axis_order = [_decode_string(axis_name) for axis_name in axis_order]

        missing_inputs = [axis_name for axis_name in axis_order if axis_name not in inputs]

        if missing_inputs:
            raise MapLoadError(f"{name}: missing inputs for map axes: {missing_inputs}")

        extra_inputs = [input_name for input_name in inputs if input_name not in axis_order]

        if extra_inputs:
            raise MapLoadError(f"{name}: inputs were provided for unknown map axes: {extra_inputs}")

        missing_axes = [axis_name for axis_name in axis_order if axis_name not in axes_group]

        if missing_axes:
            raise MapLoadError(f"{name}: HDF5 map is missing axes: {missing_axes}")

        axes = {}

        for axis_name in axis_order:
            axis_dataset = axes_group[axis_name]
            axes[axis_name] = {
                "values": np.asarray(axis_dataset[()], dtype=float),
                "spacing": _decode_string(axis_dataset.attrs.get("spacing", "linear")),
            }

        ordered_inputs = {
            axis_name: inputs[axis_name]
            for axis_name in axis_order
        }

        available_outputs = dataset_names(output_group, set())
        output_name_map = cls._hdf5_output_name_map(name, outputs, available_outputs)
        cls._validate_hdf5_output_name_map(name, output_name_map)

        missing_outputs = [
            dataset_name
            for dataset_name in output_name_map
            if dataset_name not in output_group
        ]

        if missing_outputs:
            raise MapLoadError(f"{name}: HDF5 map is missing output datasets: {missing_outputs}")

        output_maps = {
            output_name: np.asarray(output_group[dataset_name][()], dtype=float)
            for dataset_name, output_name in output_name_map.items()
        }

        return axes, output_maps, ordered_inputs

    @classmethod
    def _read_flat_group(
        cls,
        name: str,
        map_group: h5py.Group,
        inputs: dict[str, State],
        outputs: list[str] | tuple[str, ...] | dict[str, str] | None,
    ):
        axes = {}
        axis_order = []
        axis_datasets = []

        if "x" in map_group:
            x_dataset = map_group["x"]
            x_name = x_dataset.attrs.get("name", "x")
            x_name = _decode_string(x_name)
            axes[x_name] = {
                "values": np.asarray(x_dataset[()], dtype=float),
                "spacing": _decode_string(x_dataset.attrs.get("spacing", "linear")),
            }
            axis_order.append(x_name)
            axis_datasets.append("x")

        if "y" in map_group:
            y_dataset = map_group["y"]
            y_name = y_dataset.attrs.get("name", "y")
            y_name = _decode_string(y_name)
            axes[y_name] = {
                "values": np.asarray(y_dataset[()], dtype=float),
                "spacing": _decode_string(y_dataset.attrs.get("spacing", "linear")),
            }
            axis_order.append(y_name)
            axis_datasets.append("y")

        if not axes:
            raise MapLoadError(f"{name}: HDF5 group does not contain map axes.")

        missing_inputs = [axis_name for axis_name in axis_order if axis_name not in inputs]

        if missing_inputs:
            raise MapLoadError(f"{name}: missing inputs for map axes: {missing_inputs}")

        extra_inputs = [input_name for input_name in inputs if input_name not in axis_order]

        if extra_inputs:
            raise MapLoadError(f"{name}: inputs were provided for unknown map axes: {extra_inputs}")

        ordered_inputs = {
            axis_name: inputs[axis_name]
            for axis_name in axis_order
        }

        available_outputs = dataset_names(map_group, set(axis_datasets))
        output_name_map = cls._hdf5_output_name_map(name, outputs, available_outputs)
        cls._validate_hdf5_output_name_map(name, output_name_map)

        missing_outputs = [
            dataset_name
            for dataset_name in output_name_map
            if dataset_name not in map_group
        ]

        if missing_outputs:
            raise MapLoadError(f"{name}: HDF5 map is missing output datasets: {missing_outputs}")

        output_maps = {}

        for dataset_name, output_name in output_name_map.items():
            values = np.asarray(map_group[dataset_name][()], dtype=float)

            if axis_datasets == ["x", "y"]:
                values = values.T

            output_maps[output_name] = values

        return axes, output_maps, ordered_inputs

    def _point(self):
        point = []
        inputs = self.inputs.value
        extrapolate = self.extrapolate.value

        for input_name, lower, upper, logarithmic in self._point_metadata:
            value = float(inputs[input_name].value)
            if not math.isfinite(value):
                raise MapRangeError(f"{self.name}: input '{input_name}' must be finite.")
            if not extrapolate and (value < lower or value > upper):
                raise MapRangeError(
                    f"{self.name}: input '{input_name}'={value} is outside the map range "
                    f"[{lower}, {upper}]. Set extrapolate=True to allow extrapolation."
                )
            if logarithmic:
                if value <= 0.0:
                    raise MapRangeError(
                        f"{self.name}: log-spaced input '{input_name}' must be positive."
                    )
                value = np.log(value)
            point.append(float(value))

        return tuple(point)

    @staticmethod
    def _cell(axis, value):
        index = min(max(bisect_right(axis, value) - 1, 0), len(axis) - 2)
        fraction = (value - axis[index]) / (axis[index + 1] - axis[index])
        return index, fraction

    def _interpolate(self, point):
        if self._smooth:
            count, work = len(point), self._work
            for index, value in enumerate(point):
                work[4 * count + 2 * index], work[4 * count + 2 * index + 1] = self._cell(self._axes[index], value)
            return [_smooth_point(self._flat, self._joined, self._spans, work, count, column)
                    for column in range(len(self._combined_output_names))]
        table, axes = self._table, self._axes
        i, u = self._cell(axes[0], point[0])
        if len(axes) == 1:
            return table[i] * (1.0 - u) + table[i + 1] * u

        j, v = self._cell(axes[1], point[1])
        if len(axes) == 2:
            low = table[i, j] * (1.0 - v) + table[i, j + 1] * v
            high = table[i + 1, j] * (1.0 - v) + table[i + 1, j + 1] * v
            return low * (1.0 - u) + high * u

        # Three inputs or more: the corners of the cell, added in the order SciPy adds them.
        cells = [(i, u), (j, v)]
        for axis, value in zip(axes[2:], point[2:]):
            cells.append(self._cell(axis, value))
        value = 0.0
        for corner in self._corners:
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

    def evaluate_states(self):
        point_key = point = self._point()
        # Evaluate all outputs together; unchanged inputs reuse the interpolated values.
        if point_key != self._last_interpolation_point:
            self._last_interpolation_values = self._interpolate(point)
            self._last_interpolation_point = point_key

        for output_name, value in zip(self._combined_output_names, self._last_interpolation_values):
            getattr(self, output_name).value = float(value)

    @property
    def _export_attributes(self) -> dict[str, State]:
        """Export live map inputs using their actual input names."""
        exported: dict[str, State] = {}

        for input_name in self.input_names:
            if input_name in self.output_maps:
                raise ValueError(
                    f"{self.name}: map input name {input_name!r} conflicts with an "
                    "output name. Rename the input or output before exporting."
                )

            exported[input_name] = self.inputs.value[input_name]

        return exported

    @property
    def ignored_export_attributes(self) -> set[str]:
        hidden = super().ignored_export_attributes | {
            "inputs",
            "axes",
            "outputs",
            "axis_values",
            "axis_sort_indices",
            "axis_spacing",
            "axis_interpolation_values",
            "output_maps",
            "_scipy_interpolators",
            "input_names",
            "differences",
        }
        held = self.__dict__.get("interpolation")
        if held is not None and held is self.__dict__.get("_interpolation_option"):
            hidden.add("interpolation")
        return hidden


def follow_groups(network) -> None:
    """Give each Map whose group is a State the group that State names now.

    Solvers call this when a solve starts, before anything is evaluated.
    """
    for found in network.__dict__.get("_group_maps", ()):
        found._follow_group()
