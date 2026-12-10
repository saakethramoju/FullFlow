from __future__ import annotations

from collections.abc import Mapping
from bisect import bisect_right
from pathlib import Path
from typing import TYPE_CHECKING
import json

import h5py
import numpy as np
from scipy.interpolate import RegularGridInterpolator

from fullflow.Exports.HDF5 import dataset_names, hdf5_filename, safe_group_name
from fullflow.Exceptions import MapLoadError, MapRangeError
from fullflow.System import Component, State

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
    """Generic N-dimensional interpolation component for tabulated engineering data."""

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
        "_combined_interpolator",
        "_last_interpolation_point",
        "_last_interpolation_values",
        "_point_metadata",
        "_fast_interpolation_axes",
        "_fast_interpolation_values",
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

        missing_axes = [
            input_name
            for input_name in self.input_names
            if input_name not in self.axes.value
        ]

        if missing_axes:
            raise ValueError(f"{self.name}: missing axes for inputs: {missing_axes}")

        extra_axes = [
            axis_name
            for axis_name in self.axes.value
            if axis_name not in self.inputs.value
        ]

        if extra_axes:
            raise ValueError(f"{self.name}: axes were provided for unknown inputs: {extra_axes}")

        self.axis_values = {}
        self.axis_sort_indices = {}
        self.axis_spacing = {}
        self.axis_interpolation_values = {}

        for input_name in self.input_names:
            values, spacing = _axis_values_and_spacing(self.axes.value[input_name])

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

            self.axis_values[input_name] = values
            self.axis_sort_indices[input_name] = sort_indices
            self.axis_spacing[input_name] = spacing
            self.axis_interpolation_values[input_name] = _interpolation_axis_values(
                self.name,
                input_name,
                values,
                spacing,
            )

        expected_shape = tuple(
            len(self.axis_values[input_name])
            for input_name in self.input_names
        )

        sort_index_tuple = np.ix_(
            *[
                self.axis_sort_indices[input_name]
                for input_name in self.input_names
            ]
        )

        self.output_maps = {}
        self.interpolators = {}

        if not self.outputs.value:
            raise ValueError(f"{self.name}: at least one output map is required.")

        for output_name, values in self.outputs.value.items():
            self._validate_output_name(output_name)
            values = np.asarray(values, dtype=float)

            if values.shape != expected_shape:
                raise ValueError(
                    f"{self.name}: output map '{output_name}' must have shape "
                    f"{expected_shape}. Got {values.shape}."
                )

            if not np.all(np.isfinite(values)):
                raise ValueError(f"{self.name}: output map '{output_name}' values must all be finite.")

            values = values[sort_index_tuple]
            self.output_maps[output_name] = values
            self.interpolators[output_name] = RegularGridInterpolator(
                [
                    self.axis_interpolation_values[input_name]
                    for input_name in self.input_names
                ],
                values,
                bounds_error=False,
                fill_value=None,
            )
            setattr(self, output_name, State())


        self._combined_output_names = tuple(self.output_maps)
        self._combined_interpolator = RegularGridInterpolator(
            [self.axis_interpolation_values[name] for name in self.input_names],
            np.stack([self.output_maps[name] for name in self._combined_output_names], axis=-1),
            bounds_error=False,
            fill_value=None,
        )
        self._fast_interpolation_axes = (
            tuple(self.axis_interpolation_values[name] for name in self.input_names)
            if len(self.input_names) <= 2 else None
        )
        self._fast_interpolation_values = (
            self._combined_interpolator.values
            if self._fast_interpolation_axes is not None else None
        )
        self._last_interpolation_point = None
        self._last_interpolation_values = None
        self._point_metadata = tuple(
            (
                input_name,
                self.axis_values[input_name][0],
                self.axis_values[input_name][-1],
                self.axis_spacing[input_name] == "log",
            )
            for input_name in self.input_names
        )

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
        group: str,
        inputs: dict[str, State],
        outputs: list[str] | tuple[str, ...] | dict[str, str] | None = None,
        extrapolate: bool = False,
    ):
        """Construct this object from a supported HDF5 file or group."""
        filename = hdf5_filename(filename)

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
                axes, output_maps, inputs = cls._read_v2_group(
                    name,
                    map_group,
                    inputs,
                    outputs,
                )
            else:
                axes, output_maps, inputs = cls._read_legacy_group(
                    name,
                    map_group,
                    inputs,
                    outputs,
                )

        return cls(
            name,
            network,
            inputs=inputs,
            axes=axes,
            outputs=output_maps,
            extrapolate=extrapolate,
        )

    @classmethod
    def _read_v2_group(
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
    def _read_legacy_group(
        cls,
        name: str,
        map_group: h5py.Group,
        inputs: dict[str, State],
        outputs: list[str] | tuple[str, ...] | dict[str, str] | None,
    ):
        axes = {}
        axis_order = []
        legacy_axis_datasets = []

        if "x" in map_group:
            x_dataset = map_group["x"]
            x_name = x_dataset.attrs.get("name", "x")
            x_name = _decode_string(x_name)
            axes[x_name] = {
                "values": np.asarray(x_dataset[()], dtype=float),
                "spacing": _decode_string(x_dataset.attrs.get("spacing", "linear")),
            }
            axis_order.append(x_name)
            legacy_axis_datasets.append("x")

        if "y" in map_group:
            y_dataset = map_group["y"]
            y_name = y_dataset.attrs.get("name", "y")
            y_name = _decode_string(y_name)
            axes[y_name] = {
                "values": np.asarray(y_dataset[()], dtype=float),
                "spacing": _decode_string(y_dataset.attrs.get("spacing", "linear")),
            }
            axis_order.append(y_name)
            legacy_axis_datasets.append("y")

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

        available_outputs = dataset_names(map_group, set(legacy_axis_datasets))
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

            if legacy_axis_datasets == ["x", "y"]:
                values = values.T

            output_maps[output_name] = values

        return axes, output_maps, ordered_inputs

    def _point(self):
        point = []
        inputs = self.inputs.value
        extrapolate = self.extrapolate.value

        for input_name, lower, upper, logarithmic in self._point_metadata:
            value = float(inputs[input_name].value)
            if not np.isfinite(value):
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
            point.append(value)

        return np.asarray(point, dtype=float)

    @staticmethod
    def _cell(axis, value):
        index = min(max(bisect_right(axis, value) - 1, 0), len(axis) - 2)
        fraction = (value - axis[index]) / (axis[index + 1] - axis[index])
        return index, fraction

    def _interpolate(self, point):
        axes = self._fast_interpolation_axes
        if axes is None:
            return np.asarray(self._combined_interpolator(point), dtype=float).reshape(-1)

        values = self._fast_interpolation_values
        i, u = self._cell(axes[0], point[0])
        if len(axes) == 1:
            return values[i] * (1.0 - u) + values[i + 1] * u

        j, v = self._cell(axes[1], point[1])
        low = values[i, j] * (1.0 - v) + values[i, j + 1] * v
        high = values[i + 1, j] * (1.0 - v) + values[i + 1, j + 1] * v
        return low * (1.0 - u) + high * u

    def partial(self, output: str, input: str) -> State:
        """Return the live local partial derivative of an interpolated output."""
        if output not in self.output_maps:
            raise ValueError(f"{self.name}: unknown map output {output!r}.")
        if input not in self.input_names:
            raise ValueError(f"{self.name}: unknown map input {input!r}.")
        axis_index = self.input_names.index(input)
        return State().derive_from(lambda: self._partial_value(output, axis_index))

    def _partial_value(self, output: str, axis_index: int) -> float:
        point = self._point()
        axes = tuple(self.axis_interpolation_values[name] for name in self.input_names)
        cells = [self._cell(axis, value) for axis, value in zip(axes, point)]
        indices = tuple(slice(i, i + 2) for i, _ in cells)
        values = self.output_maps[output][indices]
        i = cells[axis_index][0]
        axis = axes[axis_index]
        # Differentiate along one axis and interpolate over the remaining axes.
        values = np.diff(values, axis=axis_index).squeeze(axis=axis_index) / (axis[i + 1] - axis[i])
        for j, (_, fraction) in enumerate(cells):
            if j != axis_index:
                values = values[0] * (1.0 - fraction) + values[1] * fraction
        result = float(values)
        if self.axis_spacing[self.input_names[axis_index]] == "log":
            result /= np.exp(point[axis_index])
        return float(result)

    def _rate_rules(self):
        dependencies = tuple(self.inputs.value[name] for name in self.input_names)
        for output in self.output_maps:
            yield getattr(self, output), dependencies, lambda output=output: tuple(
                self._partial_value(output, i) for i in range(len(dependencies)))

    def _rate_series(self):
        from fullflow.System.expressions import series_log, series_product
        dependencies = tuple(self.inputs.value[name] for name in self.input_names)

        def interpolate(output, series, order):
            point = self._point()
            fractions = []
            indices = []
            for i, (name, dependency) in enumerate(zip(self.input_names, dependencies)):
                axis = self.axis_interpolation_values[name]
                index, _ = self._cell(axis, point[i])
                indices.append(slice(index, index+2))
                values = list(series(dependency, order))
                if self.axis_spacing[name] == 'log':
                    values = series_log(values)
                values[0] = values[0]-axis[index]
                fractions.append([v/(axis[index+1]-axis[index]) for v in values])
            values = [self.output_maps[output][tuple(indices)], *([np.zeros((2,)*len(indices))]*order)]
            for fraction in fractions:
                low = [v[0] for v in values]
                high = [v[1] for v in values]
                product = series_product(fraction, [b-a for a, b in zip(low, high)])
                values = [a+b for a, b in zip(low, product)]
            return values

        for output in self.output_maps:
            yield getattr(self, output), lambda series, order, output=output: interpolate(output, series, order)

    def evaluate_states(self):
        point = self._point()
        point_key = tuple(point)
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
