from __future__ import annotations

from collections.abc import Mapping
from bisect import bisect_right
import itertools
import math
from pathlib import Path
from typing import TYPE_CHECKING
import json

import h5py
import numpy as np

from fullflow.Engine import tables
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


class Map(Component):
    """Generic N-dimensional interpolation component for tabulated engineering data.

    Use it for performance maps, test data, and other tables, such as pump curves or
    valve characteristics, with one or more inputs. Results between table points are
    interpolated; outside the table the solve stops with an error unless
    ``extrapolate=True``."""

    # The tables, which change only when another group is read; operating-point checkpoints skip them.
    _checkpoint_static = frozenset({
        "output_maps", "_interpolators", "input_names", "axis_values", "axis_spacing",
        "axis_sort_indices", "axis_interpolation_values", "_point_metadata",
        "_table", "_axes", "_limits", "_logarithmic", "_corners",
        "_combined_output_names", "_file", "_wanted_outputs", "_group_state", "_group",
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
        "interpolators",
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
    }

    def __init__(
        self,
        name: str,
        network: Network,
        inputs: dict[str, State],
        axes: dict[str, object],
        outputs: dict[str, object],
        extrapolate: bool = False,
    ):

        self.setup()

        if not isinstance(self.inputs.value, dict):
            raise TypeError(f"{self.name}: inputs must be a dictionary of input States.")

        if not isinstance(self.axes.value, dict):
            raise TypeError(f"{self.name}: axes must be a dictionary of axis values.")

        if not isinstance(self.outputs.value, dict):
            raise TypeError(f"{self.name}: outputs must be a dictionary of output maps.")

        self.input_names = list(self.inputs.value.keys())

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
            for output_name in output_maps:
                setattr(self, output_name, State())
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
    def interpolators(self):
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
        )
        made._file = filename
        made._wanted_outputs = outputs
        made._group = group
        if group_state is not None:
            made._group_state = group_state
            network.__dict__.setdefault("_group_maps", []).append(made)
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

    def _point_code(self) -> None:
        """Have compiled code read the tables the Map holds now.

        They are other arrays after another group was read, and after a restore
        put back the tables of the point it returns to.
        """
        tables.moved(self, "_table")
        tables.moved(self, "_limits")
        for index in range(len(self._axes)):
            tables.moved(self, "_axes", index)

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
    def export_attributes(self) -> dict[str, State]:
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
        return super().ignored_export_attributes | {
            "inputs",
            "axes",
            "outputs",
            "axis_values",
            "axis_sort_indices",
            "axis_spacing",
            "axis_interpolation_values",
            "output_maps",
            "interpolators",
            "input_names",
        }


def follow_groups(network) -> None:
    """Give each Map whose group is a State the group that State names now.

    Solvers call this when a solve starts, before anything is evaluated.
    """
    for found in network.__dict__.get("_group_maps", ()):
        found._follow_group()
        found._point_code()
