"""Look into HDF5 files, read them and draw them."""

from __future__ import annotations

import builtins
import itertools
import json
import posixpath
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List

import h5py
import numpy as np

from fullflow.Exports.HDF5 import hdf5_path, safe_group_name, writing

from .errors import AmbiguousDatasetError, DatasetNotFoundError, LinearizationError, PlotDataError
from .figures import (LineSeries, _apply_plot_scales, _check_log_positive, _check_scale, _line_style_for_role,
                      _omit_nonfinite_xy, _save_and_show)
from .linearizations import Linearization, _identity, _is_result, _labels, _point, _read_result, _runs, _select_run
from .studies import Study
from .themes import apply_theme, check_theme, grid_kwargs, style_colorbar, style_legend, theme_colors, theme_settings
from .traces import TimeAxis, Trace


def _is_numeric_dtype(dtype) -> bool:
    try:
        return np.issubdtype(dtype, np.number)
    except TypeError:
        return False


def _shape_string(shape) -> str:
    if shape == ():
        return "scalar"

    return str(shape)


def _clean_root(root: str) -> str:
    root = str(root).strip()

    if root == "":
        root = "/"

    if not root.startswith("/"):
        root = "/" + root

    root = posixpath.normpath(root)

    if root == ".":
        root = "/"

    return root


def _join_h5(root: str, name: str) -> str:
    root = _clean_root(root)
    name = str(name).strip()

    if name.startswith("/"):
        return posixpath.normpath(name)

    if root == "/":
        return posixpath.normpath("/" + name)

    return posixpath.normpath(root + "/" + name)


def _basename(path: str) -> str:
    path = str(path).rstrip("/")

    if path == "":
        return ""

    return path.split("/")[-1]


def _relative_path(path: str, root: str) -> str:
    path = _clean_root(path)
    root = _clean_root(root)

    if root == "/":
        return path.lstrip("/")

    prefix = root.rstrip("/") + "/"

    if path.startswith(prefix):
        return path[len(prefix):]

    return path


def _normalize_name(name: str) -> str:
    name = str(name).lower().strip()

    for char in [" ", "\t", "\n", "\r", "_", "-", "[", "]", "(", ")", "{", "}", ".", ",", "/"]:
        name = name.replace(char, "")

    return name


def _as_list(value) -> builtins.list:
    if value is None:
        return []

    if isinstance(value, (builtins.list, tuple)):
        return builtins.list(value)

    return [value]


def _decode_scalar(value):
    if isinstance(value, bytes):
        return value.decode(errors="replace")

    if isinstance(value, np.generic):
        return value.item()

    return value


def _normalize_axis(axis: int, ndim: int) -> int:
    axis = int(axis)

    if ndim <= 0:
        raise PlotDataError("Cannot select an axis from scalar data.")

    if axis < 0:
        axis += ndim

    if axis < 0 or axis >= ndim:
        raise PlotDataError(f"axis {axis} is out of range for array with {ndim} dimensions.")

    return axis


def _is_integer_index(value) -> bool:
    return isinstance(value, (int, np.integer))


def _normalize_slice_spec(slice_spec, ndim: int) -> dict[int, object]:
    if slice_spec is None:
        return {}

    if not isinstance(slice_spec, dict):
        raise PlotDataError("slice must be a dictionary such as {0: 3} or {2: (0, 10)}.")

    normalized = {}

    for axis, value in slice_spec.items():
        axis = int(axis)

        if axis < 0:
            axis += ndim

        if axis < 0 or axis >= ndim:
            raise PlotDataError(f"slice axis {axis} is out of range for array with {ndim} dimensions.")

        normalized[axis] = value

    return normalized


def _to_numpy_index(value):
    if isinstance(value, builtins.slice):
        return value

    if isinstance(value, tuple) or isinstance(value, builtins.list):
        if len(value) == 2:
            return builtins.slice(value[0], value[1])

        if len(value) == 3:
            return builtins.slice(value[0], value[1], value[2])

        raise PlotDataError("slice tuple/list values must have length 2 or 3.")

    return value


def _dataset_array(dataset):
    """Read native values, with a narrow fallback for old FullFlow array histories."""
    raw = np.asarray(dataset[()])
    if (dataset.file.attrs.get("fullflow_format") != "fullflow-simple-hdf5"
            or raw.ndim != 1 or raw.dtype.kind not in "OSU" or not raw.size):
        return raw
    try:
        values = [None if not value else np.asarray(json.loads(value)) for value in raw]
        present = [value for value in values if value is not None]
        if not present or any(value.ndim == 0 or value.dtype.kind not in "biufc"
                              or value.shape != present[0].shape for value in present):
            return raw
        dtype = np.result_type(*(value.dtype for value in present), float)
        return np.stack([np.full(present[0].shape, np.nan, dtype=dtype)
                         if value is None else value for value in values])
    except (ValueError, TypeError):
        return raw


def _time_dimension(dataset, array):
    if "time_axis" in dataset.attrs:
        return int(dataset.attrs["time_axis"])
    if dataset.ndim == 1 and array.ndim > 1 and dataset.dtype.kind in "OSU":
        return 0
    return None


def _apply_slice_for_lines(array: np.ndarray, axis: int, slice_spec) -> tuple[np.ndarray, int]:
    array = np.asarray(array)

    if array.ndim == 0:
        raise PlotDataError("Cannot line-plot scalar data.")

    original_axis = _normalize_axis(axis, array.ndim)
    normalized_slice = _normalize_slice_spec(slice_spec, array.ndim)

    if original_axis in normalized_slice and _is_integer_index(normalized_slice[original_axis]):
        raise PlotDataError("The plotted axis cannot also be removed with an integer slice.")

    indexer = [builtins.slice(None)] * array.ndim

    for slice_axis, value in normalized_slice.items():
        indexer[slice_axis] = _to_numpy_index(value)

    sliced = array[tuple(indexer)]

    removed_before_axis = 0

    for slice_axis, value in normalized_slice.items():
        if slice_axis < original_axis and _is_integer_index(value):
            removed_before_axis += 1

    new_axis = original_axis - removed_before_axis

    return np.asarray(sliced), new_axis


def _apply_slice_for_map(array: np.ndarray, slice_spec) -> np.ndarray:
    array = np.asarray(array)

    if slice_spec is None:
        return array

    normalized_slice = _normalize_slice_spec(slice_spec, array.ndim)
    indexer = [builtins.slice(None)] * array.ndim

    for slice_axis, value in normalized_slice.items():
        indexer[slice_axis] = _to_numpy_index(value)

    return np.asarray(array[tuple(indexer)])


@dataclass
class H5File:
    """Handle for inspecting and plotting one HDF5 file or root group."""

    filename: str | Path
    root: str = "/"

    def __post_init__(self):
        self.filename = str(self.filename)
        self.root = _clean_root(self.root)

    def __str__(self) -> str:
        """Return the selected file and HDF5 root."""
        return f"H5File({self.filename!r}, root={self.root!r})"

    def at(self, group: str) -> "H5File":
        """Return a new H5File scoped to a specific HDF5 group."""

        with h5py.File(self.filename, "r") as h5:
            group_path = self._resolve_group_path(h5, group)

        return H5File(self.filename, group_path)

    def tree(self, max_depth: int | None = None, print_output: bool = True) -> str:
        """Return a formatted tree of groups and datasets below the current root."""

        with h5py.File(self.filename, "r") as h5:
            if self.root not in h5:
                raise DatasetNotFoundError(f"Root path {self.root!r} was not found in {self.filename!r}.")

            lines = [f"{Path(self.filename).name}:{self.root}"]

            root_object = h5[self.root]

            if isinstance(root_object, h5py.Dataset):
                lines.append(self._dataset_tree_line(root_object, prefix="└── "))
            else:
                self._append_tree_lines(
                    lines=lines,
                    group=root_object,
                    prefix="",
                    depth=0,
                    max_depth=max_depth,
                )

        text = "\n".join(lines)

        if print_output:
            print(text)

        return text

    def list(self, print_output: bool = True) -> str:
        """Return a categorized list of datasets under the current root."""

        with h5py.File(self.filename, "r") as h5:
            paths = self._dataset_paths(h5)

            one_d = []
            two_d = []
            multi_d = []
            scalars = []
            non_numeric = []

            for path in paths:
                dataset = h5[path]
                rel = _relative_path(path, self.root)
                shape = dataset.shape
                dtype = dataset.dtype

                if not _is_numeric_dtype(dtype):
                    non_numeric.append((rel, shape, dtype))
                    continue

                if shape == ():
                    scalars.append((rel, shape, dtype))
                elif len(shape) == 1:
                    one_d.append((rel, shape, dtype))
                elif len(shape) == 2:
                    two_d.append((rel, shape, dtype))
                else:
                    multi_d.append((rel, shape, dtype))

        lines = [f"{Path(self.filename).name}:{self.root}", ""]

        if one_d:
            lines.append("1D numeric datasets:")
            lines.extend(self._format_dataset_rows(one_d))
            lines.append("")

        if two_d:
            lines.append("2D numeric datasets:")
            lines.extend(self._format_dataset_rows(two_d))
            lines.append("")

        if multi_d:
            lines.append("3D+ numeric datasets:")
            lines.extend(self._format_dataset_rows(multi_d))
            lines.append("")

        if scalars:
            lines.append("Scalar numeric datasets:")
            lines.extend(self._format_dataset_rows(scalars))
            lines.append("")

        if non_numeric:
            lines.append("Non-numeric datasets:")
            lines.extend(self._format_dataset_rows(non_numeric))
            lines.append("")

        text = "\n".join(lines).rstrip()

        if print_output:
            print(text)

        return text

    def values(self, group: str | None = None, print_output: bool = True) -> dict[str, Any]:
        """Read scalar datasets under the current root or a selected group."""

        with h5py.File(self.filename, "r") as h5:
            if group is None:
                root = self.root
            else:
                root = self._resolve_group_path(h5, group)

            values = {}

            if isinstance(h5[root], h5py.Dataset):
                dataset = h5[root]

                if dataset.shape == ():
                    values[_basename(root)] = _decode_scalar(dataset[()])

            else:
                paths = self._dataset_paths(h5, root=root)

                for path in paths:
                    dataset = h5[path]

                    if dataset.shape == ():
                        rel = _relative_path(path, root)
                        values[rel] = _decode_scalar(dataset[()])

        if print_output:
            if values:
                width = max(len(name) for name in values)

                for name, value in values.items():
                    print(f"{name:<{width}}  {value}")
            else:
                print("No scalar datasets found.")

        return values

    def read(self, name: str):
        """Read one dataset by absolute path, relative path, or unique short name."""

        with h5py.File(self.filename, "r") as h5:
            path = self._resolve_dataset_path(h5, name)
            dataset = h5[path]
            return dataset[()] if dataset.shape == () else _dataset_array(dataset)

    def time(self, name: str = "time") -> TimeAxis:
        """Read a one-dimensional HDF5 dataset as a shared ``TimeAxis``."""

        with h5py.File(self.filename, "r") as h5:
            path = self._resolve_dataset_path(h5, name)
            dataset = h5[path]
            array = np.asarray(dataset[()])

            if array.ndim != 1:
                raise PlotDataError("time must be a 1D dataset.")

            if not _is_numeric_dtype(array.dtype):
                raise PlotDataError("time must be numeric.")

            attrs = {key: _decode_scalar(value) for key, value in dataset.attrs.items()}

        return TimeAxis(raw=array, name=_basename(path), attrs={"source_file": self.filename, "source_root": self.root, "source_dataset": path, **attrs})

    def traces(self) -> List[str]:
        """Return numeric one-dimensional dataset paths under the current root."""

        with h5py.File(self.filename, "r") as h5:
            names = []

            for path in self._dataset_paths(h5):
                dataset = h5[path]

                if dataset.shape != () and len(dataset.shape) == 1 and _is_numeric_dtype(dataset.dtype):
                    names.append(_relative_path(path, self.root))

        return names

    def trace(
        self,
        y,
        x=None,
        slice=None,
        axis: int = -1,
        name: str | None = None,
        role: str | None = None,
    ) -> Trace:
        """Read one HDF5 dataset or selected slice as a reusable ``Trace``."""

        if isinstance(y, Trace):
            return y.copy(name=name, role=role)

        with h5py.File(self.filename, "r") as h5:
            x_values = None
            x_array = None

            if x is not None:
                if isinstance(x, TimeAxis):
                    x_values = x
                    x_array = x.full_values
                elif isinstance(x, Trace):
                    x_values = x.y
                    x_array = x.y
                elif isinstance(x, str):
                    x_path = self._resolve_dataset_path(h5, x)
                    x_array = np.asarray(h5[x_path][()])
                    x_values = x_array
                else:
                    x_array = np.asarray(x)
                    x_values = x_array

                if x_array.ndim != 1:
                    raise PlotDataError("x must be a 1D dataset, array, TimeAxis, or Trace.")

                if not _is_numeric_dtype(x_array.dtype):
                    raise PlotDataError("x must be numeric.")

            series = self._build_line_series(
                h5=h5,
                selector=y,
                axis=axis,
                slice_spec=slice,
            )

        if len(series) != 1:
            raise PlotDataError(
                f"trace() expected one 1D trace, but {len(series)} traces were produced. "
                "Use plot() directly for multidimensional trace expansion."
            )

        series_item = series[0]

        if x_array is None:
            x_array = np.arange(series_item.length, dtype=float)
            x_values = x_array

        if len(x_array) != series_item.length:
            raise PlotDataError(
                f"Trace {series_item.label!r} has length {series_item.length}, "
                f"but x has length {len(x_array)}."
            )

        return Trace(
            x=x_values,
            y=series_item.data,
            name=series_item.label if name is None else name,
            role="data" if role is None else role,
            attrs={"source_file": self.filename, "source_root": self.root, "source_dataset": str(y)},
        )

    def _series_from_selector(self, h5: h5py.File, selector, axis: int, slice_spec) -> builtins.list[LineSeries]:
        if isinstance(selector, Trace):
            return [
                LineSeries(
                    data=selector.y,
                    label=selector.name,
                    length=len(selector.y),
                    x=selector.x,
                    role=selector.role,
                )
            ]

        return self._build_line_series(
            h5=h5,
            selector=selector,
            axis=axis,
            slice_spec=slice_spec,
        )

    def plot(
        self,
        y=None,
        x=None,
        y2=None,
        slice=None,
        axis: int | None = None,
        labels=None,
        y2labels=None,
        xlabel: str | None = None,
        ylabel: str | None = None,
        y2label: str | None = None,
        title: str | None = None,
        xscale: str = "linear",
        yscale: str = "linear",
        y2scale: str = "linear",
        xlim=None,
        ylim=None,
        y2lim=None,
        legend: bool = True,
        legend_location: str = "best",
        grid: bool = True,
        theme: str = "dark",
        save: str | Path | None = None,
        dpi: int = 200,
        show: bool = False,
        figsize=(9, 5),
        linewidth: float = 1.6,
    ):
        """Plot HDF5 datasets and/or ``Trace`` objects."""

        theme = check_theme(theme)

        if y is None and y2 is None:
            raise PlotDataError("plot requires y, y2, or both.")

        with h5py.File(self.filename, "r") if self.filename else nullcontext(None) as h5:
            x_array = None
            x_name = None
            x_time_axis = None

            if x is not None:
                if isinstance(x, Trace):
                    x_array = x.y
                    x_name = x.name
                elif isinstance(x, TimeAxis):
                    x_time_axis = x
                    x_array = x.values
                    x_name = x.name
                else:
                    if h5 is None:
                        x_array = np.asarray(x)
                        x_name = "x"
                    else:
                        x_path = self._resolve_dataset_path(h5, x)
                        x_name = _basename(x_path)
                        x_array = np.asarray(h5[x_path][()])

                if x_array.ndim != 1:
                    raise PlotDataError("x must be a 1D dataset, array, TimeAxis, or Trace.")

                if not _is_numeric_dtype(x_array.dtype):
                    raise PlotDataError("x must be numeric.")

            left_series = []
            right_series = []

            for selector in _as_list(y):
                left_series.extend(
                    self._series_from_selector(
                        h5=h5,
                        selector=selector,
                        axis=axis,
                        slice_spec=slice,
                    )
                )

            for selector in _as_list(y2):
                right_series.extend(
                    self._series_from_selector(
                        h5=h5,
                        selector=selector,
                        axis=axis,
                        slice_spec=slice,
                    )
                )

        all_series = left_series + right_series

        if not all_series:
            raise PlotDataError("No y data was selected.")
        if y2lim is not None and not right_series:
            raise PlotDataError("y2lim requires y2 data.")

        dataset_series = [series for series in all_series if series.x is None]

        if x_time_axis is not None:
            for series in dataset_series:
                if series.length == x_time_axis.raw_count:
                    series.data = series.data[x_time_axis.selection]
                    series.length = len(series.data)

        if x_array is None and dataset_series:
            x_length = dataset_series[0].length
            x_array = np.arange(x_length)
            x_name = "Index"
        elif x_array is not None:
            x_length = len(x_array)
        else:
            x_length = None
            x_name = "x"

        if x_array is not None:
            for series in dataset_series:
                if series.length != x_length:
                    raise PlotDataError(
                        f"Trace {series.label!r} has length {series.length}, "
                        f"but x has length {x_length}."
                    )

        for series in all_series:
            if series.x is not None:
                if len(series.x) != series.length:
                    raise PlotDataError(f"Trace {series.label!r} has mismatched x and y lengths.")
                if not _is_numeric_dtype(series.x.dtype):
                    raise PlotDataError(f"Trace {series.label!r} has non-numeric x data.")

        self._apply_user_labels(left_series, labels, "labels")
        self._apply_user_labels(right_series, y2labels, "y2labels")

        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=figsize)

        ax2 = None

        if right_series:
            ax2 = ax.twinx()

        apply_theme(fig, [ax, ax2], theme)

        colors = itertools.cycle(theme_colors(theme))

        for series in left_series:
            color = next(colors)
            x_plot = series.x if series.x is not None else x_array
            x_clean, y_clean = _omit_nonfinite_xy(x_plot, series.data, series.label)
            style = _line_style_for_role(series.role, theme, color, linewidth)
            ax.plot(x_clean, y_clean, label=series.label, **style)

        if ax2 is not None:
            for series in right_series:
                color = next(colors)
                x_plot = series.x if series.x is not None else x_array
                x_clean, y_clean = _omit_nonfinite_xy(x_plot, series.data, series.label)
                style = _line_style_for_role(series.role, theme, color, linewidth)
                ax2.plot(x_clean, y_clean, label=series.label, **style)

        if xlabel is None:
            xlabel = x_name

        if ylabel is None:
            if len(left_series) == 1 and not right_series:
                ylabel = left_series[0].label
            else:
                ylabel = "Value"

        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)

        if ax2 is not None:
            if y2label is None:
                if len(right_series) == 1:
                    y2label = right_series[0].label
                else:
                    y2label = "Value"

            ax2.set_ylabel(y2label)

        if title is not None:
            ax.set_title(title)

        _apply_plot_scales(
            ax=ax,
            ax2=ax2,
            x_array=x_array,
            left_series=left_series,
            right_series=right_series,
            xscale=xscale,
            yscale=yscale,
            y2scale=y2scale,
        )

        if xlim is not None:
            ax.set_xlim(xlim)
        if ylim is not None:
            ax.set_ylim(ylim)
        if y2lim is not None:
            ax2.set_ylim(y2lim)

        if grid:
            ax.grid(True, **grid_kwargs(theme))
        else:
            ax.grid(False)

        if legend:
            handles, legend_labels = ax.get_legend_handles_labels()

            if ax2 is not None:
                handles2, legend_labels2 = ax2.get_legend_handles_labels()
                handles += handles2
                legend_labels += legend_labels2

            if handles:
                legend_object = ax.legend(handles, legend_labels, loc=legend_location)
                style_legend(legend_object, theme)

        fig.tight_layout()

        _save_and_show(fig=fig, save=save, dpi=dpi, show=show)

        if ax2 is not None:
            return fig, (ax, ax2)

        return fig, ax

    def map(
        self,
        z,
        x=None,
        y=None,
        slice=None,
        xlabel: str | None = None,
        ylabel: str | None = None,
        zlabel: str | None = None,
        title: str | None = None,
        xscale: str = "linear",
        yscale: str = "linear",
        zscale: str = "linear",
        grid: bool = False,
        theme: str = "dark",
        save: str | Path | None = None,
        dpi: int = 200,
        show: bool = True,
        figsize=(8, 6),
        orientation: str | None = None,
    ):
        """Plot a 2D dataset as a map."""

        theme = check_theme(theme)

        with h5py.File(self.filename, "r") as h5:
            x_array, y_array, z_array, x_name, y_name, z_name = self._field_data(
                h5, z, x, y, slice, orientation)

        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=figsize)
        apply_theme(fig, ax, theme)

        xscale = _check_scale(xscale)
        yscale = _check_scale(yscale)
        zscale = _check_scale(zscale)

        if xscale == "log":
            _check_log_positive(x_array, "x")

        if yscale == "log":
            _check_log_positive(y_array, "y")

        norm = None

        if zscale == "log":
            _check_log_positive(z_array, "z")
            from matplotlib.colors import LogNorm

            norm = LogNorm()

        ax.set_xscale(xscale)
        ax.set_yscale(yscale)

        cmap = theme_settings(theme)["map_cmap"]

        mesh = ax.pcolormesh(
            x_array,
            y_array,
            z_array,
            shading="auto",
            cmap=cmap,
            norm=norm,
        )
        colorbar = fig.colorbar(mesh, ax=ax)
        style_colorbar(colorbar, theme)

        if xlabel is None:
            xlabel = x_name

        if ylabel is None:
            ylabel = y_name

        if zlabel is None:
            zlabel = z_name

        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        colorbar.set_label(zlabel)

        if title is not None:
            ax.set_title(title)

        if grid:
            ax.grid(True, **grid_kwargs(theme))
        else:
            ax.grid(False)

        fig.tight_layout()

        _save_and_show(fig=fig, save=save, dpi=dpi, show=show)

        return fig, ax

    def _field_data(self, h5, z, x, y, slice_spec, orientation):
        if orientation not in (None, "xy", "yx"):
            raise PlotDataError("orientation must be 'xy', 'yx', or None.")
        data, name = self._read_map_z(h5, z)
        time_axis = None
        time_path = None
        if isinstance(z, str):
            dataset = h5[self._resolve_dataset_path(h5, z)]
            time_axis = _time_dimension(dataset, data)
            time_path = dataset.attrs.get("time_dataset")
            if time_path is None and time_axis is not None and "time" in dataset.parent:
                time_path = dataset.parent["time"].name
        normalized = _normalize_slice_spec(slice_spec, data.ndim)
        remaining = [axis for axis in range(data.ndim)
                     if not _is_integer_index(normalized.get(axis, builtins.slice(None)))]
        time_axis = remaining.index(time_axis) if time_axis in remaining else None
        data = _apply_slice_for_map(data, slice_spec)
        if data.ndim != 2:
            raise PlotDataError(f"Field plotting requires 2D data after slicing; got {data.shape}.")
        if x is None and time_axis is not None and time_path is not None:
            x = time_path
        x_values, x_name = self._read_map_axis(h5, x, None, "Column Index", None, "x")
        y_values, y_name = self._read_map_axis(h5, y, None, "Row Index", None, "y")
        candidates = []
        for candidate in ("yx", "xy"):
            rows, cols = data.shape if candidate == "yx" else data.shape[::-1]
            if ((x_values is None or len(x_values) in (cols, cols + 1))
                    and (y_values is None or len(y_values) in (rows, rows + 1))):
                candidates.append(candidate)
        hint = None
        if time_axis is not None and time_path is not None:
            for coordinate, is_x in ((x, True), (y, False)):
                if isinstance(coordinate, str) and h5[self._resolve_dataset_path(h5, coordinate)] == h5[time_path]:
                    hint = "xy" if (time_axis == 0) == is_x else "yx"
        if not candidates:
            raise PlotDataError(f"Coordinate lengths do not match field shape {data.shape}.")
        if orientation is None:
            if hint is not None:
                orientation = hint
            elif len(candidates) == 1:
                orientation = candidates[0]
            elif x is None and y is None:
                orientation = "yx"
            else:
                raise PlotDataError("Ambiguous field orientation; specify orientation='xy' (x first) or 'yx' (y first).")
        if orientation not in candidates:
            raise PlotDataError(f"Coordinate lengths do not match field shape {data.shape} and orientation {orientation!r}.")
        if orientation == "xy":
            data = data.T
        if x_values is None:
            x_values = np.arange(data.shape[1])
        if y_values is None:
            y_values = np.arange(data.shape[0])
        return x_values, y_values, data, x_name, y_name, name

    def surface(self, z, x=None, y=None, slice=None, *, orientation=None,
                xlabel=None, ylabel=None, zlabel=None, title=None, theme="dark",
                save=None, dpi=200, show=False, figsize=(9, 6)):
        """Plot a numerical 3D surface using the same axes and orientation as map()."""
        theme = check_theme(theme)
        with h5py.File(self.filename, "r") as h5:
            xs, ys, values, x_name, y_name, z_name = self._field_data(
                h5, z, x, y, slice, orientation)
        if len(xs) == values.shape[1] + 1:
            xs = (xs[:-1] + xs[1:]) / 2
        if len(ys) == values.shape[0] + 1:
            ys = (ys[:-1] + ys[1:]) / 2
        xx, yy = np.meshgrid(xs, ys)
        import matplotlib.pyplot as plt

        fig = plt.figure(figsize=figsize)
        ax = fig.add_subplot(111, projection="3d")
        apply_theme(fig, ax, theme)
        ax.plot_surface(xx, yy, values, cmap=theme_settings(theme)["map_cmap"])
        ax.set_xlabel(xlabel or x_name)
        ax.set_ylabel(ylabel or y_name)
        ax.set_zlabel(zlabel or z_name)
        if title is not None:
            ax.set_title(title)
        fig.tight_layout()
        _save_and_show(fig, save, dpi, show)
        return fig, ax

    def linearization(
        self,
        solver: str | None = None,
        run: str = "base",
        time: float | None = None,
        times: builtins.list[float] | tuple[float, ...] | None = None,
    ) -> Linearization | dict[float, Linearization]:
        """Read one model, or a time-keyed dictionary of saved transient models."""
        if solver not in (None, "steady_state", "transient"):
            raise ValueError("solver must be 'steady_state' or 'transient'.")
        if time is not None and times is not None:
            raise ValueError("Specify time or times, not both.")
        if times is not None and not times:
            raise ValueError("times must not be empty.")
        with h5py.File(self.filename, "r") as h5:
            root = h5[self.root]
            if _is_result(root) and "/points/" in root.name:
                if time is not None or times is not None:
                    raise ValueError("Already scoped to a point; omit time and times.")
                if solver and _identity(root.name)[1] != solver:
                    raise LinearizationError("The selected point does not match solver=.")
                return _read_result(root)
            selected = _select_run(root, solver, run)
            if time is not None:
                return _read_result(_point(selected, float(time)))
            if times is not None:
                results: dict[float, Linearization] = {}
                for requested in times:
                    key = float(requested)
                    if key in results:
                        raise ValueError(f"Duplicate requested time: {key:g}.")
                    results[key] = _read_result(_point(selected, key))
                return results
            return _read_result(selected)

    def linearizations(self, print_output: bool = True) -> builtins.list[dict[str, Any]]:
        """List available linearization runs and their saved operating times."""
        with h5py.File(self.filename, "r") as h5:
            root = h5[self.root]
            found = []
            for group in _runs(root):
                network, solver, run = _identity(group.name)
                points = group.get("points")
                point_times = []
                if isinstance(points, h5py.Group):
                    for point in points.values():
                        if isinstance(point, h5py.Group) and "time" in point:
                            point_times.append(float(point["time"][()]))
                reference = group
                if not _is_result(group):
                    reference = min(
                        (item for item in points.values() if _is_result(item)),
                        key=lambda item: float(item["time"][()]),
                    )
                found.append({
                    "network": network,
                    "solver": solver,
                    "run": run,
                    "path": group.name,
                    "time": float(group["time"][()]) if _is_result(group) else None,
                    "states": len(_labels(reference, "states")),
                    "inputs": len(_labels(reference, "inputs")),
                    "outputs": len(_labels(reference, "outputs")),
                    "times": sorted(point_times),
                })
        if print_output:
            for item in found:
                print(f"{item['network']} / {item['solver']} / {item['run']}")
                base_time = f"t={item['time']:g}" if item["time"] is not None else "not saved"
                print(f"  Base: {base_time}, {item['states']} states, "
                      f"{item['inputs']} inputs, {item['outputs']} outputs")
                if item["times"]:
                    print("  Points: " + ", ".join(f"{t:g}" for t in item["times"]))
            if not found:
                print("No FullFlow linearization results found.")
        return found

    def study(self, name: str | None = None) -> Study:
        """Read a study of many runs, by the name of its group where the file has more than one."""
        with h5py.File(self.filename, "r") as h5:
            found = []

            def visit(path, item):
                if isinstance(item, h5py.Group) and item.attrs.get("kind") == "study":
                    found.append(item.name)

            root = h5[self.root]
            visit(None, root)
            root.visititems(visit)
        chosen = found if name is None else [path for path in found if _relative_path(path, self.root) == name.strip("/")]
        if len(chosen) != 1:
            names = [_relative_path(path, self.root) for path in found]
            raise DatasetNotFoundError(f"'{self.filename}' has no study {name!r}. It has {names}." if name is not None
                                       else f"Name one of the studies of '{self.filename}': {names}." if found
                                       else f"'{self.filename}' has no study.")
        return Study(self.filename, chosen[0])

    def _resolve_dataset_path(self, h5: h5py.File, selector: str) -> str:
        if not isinstance(selector, str):
            raise DatasetNotFoundError(f"Dataset selector must be a string, got {type(selector)}.")

        selector = selector.strip()

        if selector == "":
            raise DatasetNotFoundError("Empty dataset selector.")

        direct_path = _join_h5(self.root, selector)

        if direct_path in h5:
            if isinstance(h5[direct_path], h5py.Dataset):
                return direct_path

            raise DatasetNotFoundError(f"{direct_path!r} exists, but it is not a dataset.")

        paths = self._dataset_paths(h5)

        exact_matches = []

        for path in paths:
            basename = _basename(path)
            relative = _relative_path(path, self.root)

            if selector == basename or selector == relative:
                exact_matches.append(path)

        if len(exact_matches) == 1:
            return exact_matches[0]

        if len(exact_matches) > 1:
            self._raise_ambiguous(selector, exact_matches)

        normalized_selector = _normalize_name(selector)
        normalized_matches = []

        for path in paths:
            basename = _basename(path)
            relative = _relative_path(path, self.root)

            if (
                _normalize_name(basename) == normalized_selector
                or _normalize_name(relative) == normalized_selector
            ):
                normalized_matches.append(path)

        if len(normalized_matches) == 1:
            return normalized_matches[0]

        if len(normalized_matches) > 1:
            self._raise_ambiguous(selector, normalized_matches)

        raise DatasetNotFoundError(
            f"Could not find dataset {selector!r} under {self.root!r} in {self.filename!r}."
        )

    def _resolve_group_path(self, h5: h5py.File, selector: str) -> str:
        selector = str(selector).strip()

        if selector == "":
            raise DatasetNotFoundError("Empty group selector.")

        direct_path = _join_h5(self.root, selector)

        if direct_path in h5:
            if isinstance(h5[direct_path], h5py.Group):
                return direct_path

            raise DatasetNotFoundError(f"{direct_path!r} exists, but it is not a group.")

        groups = self._group_paths(h5)

        matches = []

        for path in groups:
            basename = _basename(path)
            relative = _relative_path(path, self.root)

            if selector == basename or selector == relative:
                matches.append(path)

        if len(matches) == 1:
            return matches[0]

        if len(matches) > 1:
            self._raise_ambiguous(selector, matches)

        raise DatasetNotFoundError(
            f"Could not find group {selector!r} under {self.root!r} in {self.filename!r}."
        )

    def _dataset_paths(self, h5: h5py.File, root: str | None = None) -> builtins.list[str]:
        if root is None:
            root = self.root

        root = _clean_root(root)

        if root not in h5:
            raise DatasetNotFoundError(f"Root path {root!r} was not found in {self.filename!r}.")

        root_object = h5[root]
        paths = []

        if isinstance(root_object, h5py.Dataset):
            return [root]

        def visit(name, object_):
            if isinstance(object_, h5py.Dataset):
                if root == "/":
                    paths.append("/" + name)
                else:
                    paths.append(root.rstrip("/") + "/" + name)

        root_object.visititems(visit)
        paths.sort()

        return paths

    def _group_paths(self, h5: h5py.File) -> builtins.list[str]:
        if self.root not in h5:
            raise DatasetNotFoundError(f"Root path {self.root!r} was not found in {self.filename!r}.")

        root_object = h5[self.root]
        paths = []

        if isinstance(root_object, h5py.Group):
            paths.append(self.root)

            def visit(name, object_):
                if isinstance(object_, h5py.Group):
                    if self.root == "/":
                        paths.append("/" + name)
                    else:
                        paths.append(self.root.rstrip("/") + "/" + name)

            root_object.visititems(visit)

        paths.sort()

        return paths

    def _raise_ambiguous(self, selector: str, matches: builtins.list[str]):
        lines = [f"Dataset/group name {selector!r} is ambiguous. Matches:"]

        for path in matches:
            lines.append(f"  - {path}")

        lines.append("Use a full path or scope the file with file.at(...).")

        raise AmbiguousDatasetError("\n".join(lines))

    def _dataset_tree_line(self, dataset: h5py.Dataset, prefix: str) -> str:
        name = _basename(dataset.name)
        shape = _shape_string(dataset.shape)
        dtype = dataset.dtype

        return f"{prefix}{name}  {shape}  {dtype}"

    def _append_tree_lines(
        self,
        lines: builtins.list[str],
        group: h5py.Group,
        prefix: str,
        depth: int,
        max_depth: int | None,
    ):
        if max_depth is not None and depth >= max_depth:
            return

        items = sorted(group.items(), key=lambda item: item[0])

        for index, (name, object_) in enumerate(items):
            is_last = index == len(items) - 1
            branch = "└── " if is_last else "├── "
            next_prefix = prefix + ("    " if is_last else "│   ")

            if isinstance(object_, h5py.Dataset):
                shape = _shape_string(object_.shape)
                dtype = object_.dtype
                lines.append(f"{prefix}{branch}{name}  {shape}  {dtype}")
            else:
                lines.append(f"{prefix}{branch}{name}/")
                self._append_tree_lines(
                    lines=lines,
                    group=object_,
                    prefix=next_prefix,
                    depth=depth + 1,
                    max_depth=max_depth,
                )

    def _format_dataset_rows(self, rows: builtins.list[tuple[str, Any, Any]]) -> builtins.list[str]:
        if not rows:
            return []

        width = max(len(row[0]) for row in rows)
        formatted = []

        for name, shape, dtype in rows:
            formatted.append(f"  {name:<{width}}  {_shape_string(shape):<16}  {dtype}")

        return formatted

    def _build_line_series(
        self,
        h5: h5py.File,
        selector: str,
        axis: int,
        slice_spec,
    ) -> builtins.list[LineSeries]:
        path = self._resolve_dataset_path(h5, selector)
        base_label = _basename(path)

        array = _dataset_array(h5[path])
        if axis is None:
            time_axis = _time_dimension(h5[path], array)
            axis = -1 if time_axis is None else time_axis

        if not _is_numeric_dtype(array.dtype):
            raise PlotDataError(f"Dataset {path!r} is not numeric.")

        array, plot_axis = _apply_slice_for_lines(array, axis=axis, slice_spec=slice_spec)

        if array.ndim == 0:
            raise PlotDataError(f"Dataset {path!r} became scalar after slicing.")

        plot_axis = _normalize_axis(plot_axis, array.ndim)
        length = array.shape[plot_axis]

        moved = np.moveaxis(array, plot_axis, -1)

        if moved.ndim == 1:
            return [
                LineSeries(
                    data=np.asarray(moved),
                    label=base_label,
                    length=length,
                )
            ]

        trace_shape = moved.shape[:-1]
        flattened = moved.reshape((-1, moved.shape[-1]))
        series = []

        for trace_index, trace in enumerate(flattened):
            multi_index = np.unravel_index(trace_index, trace_shape)

            if len(multi_index) == 1:
                label = f"{base_label}[{multi_index[0]}]"
            else:
                label = f"{base_label}{multi_index}"

            series.append(
                LineSeries(
                    data=np.asarray(trace),
                    label=label,
                    length=length,
                )
            )

        return series

    def _apply_user_labels(self, series: builtins.list[LineSeries], labels, label_name: str):
        if labels is None:
            return

        labels = _as_list(labels)

        if len(labels) != len(series):
            raise PlotDataError(
                f"{label_name} must contain exactly {len(series)} labels. "
                f"Received {len(labels)}."
            )

        for series_item, label in zip(series, labels):
            series_item.label = str(label)

    def _read_map_z(self, h5: h5py.File, z):
        if isinstance(z, (builtins.list, tuple)):
            arrays = []

            if len(z) == 0:
                raise PlotDataError("z cannot be an empty list.")

            for selector in z:
                path = self._resolve_dataset_path(h5, selector)
                array = _dataset_array(h5[path])

                if not _is_numeric_dtype(array.dtype):
                    raise PlotDataError(f"Dataset {path!r} is not numeric.")

                if array.ndim != 1:
                    raise PlotDataError(
                        f"When z is a list, each selected dataset must be 1D. "
                        f"Dataset {path!r} has shape {array.shape}."
                    )

                arrays.append(array)

            lengths = {len(array) for array in arrays}

            if len(lengths) != 1:
                raise PlotDataError("All z datasets must have the same length to form a heat map.")

            return np.vstack(arrays), "Stacked Values"

        z_path = self._resolve_dataset_path(h5, z)
        z_name = _basename(z_path)
        z_array = _dataset_array(h5[z_path])

        if not _is_numeric_dtype(z_array.dtype):
            raise PlotDataError("z must be numeric.")

        return z_array, z_name

    def _read_map_axis(self, h5: h5py.File, value, default, default_name: str, valid_lengths, axis_name: str):
        if value is None:
            return default, default_name

        if isinstance(value, str):
            path = self._resolve_dataset_path(h5, value)
            array = _dataset_array(h5[path])
            name = _basename(path)
            if array.ndim == 2 and _time_dimension(h5[path], array) == 0:
                if not len(array) or not np.array_equal(array, np.broadcast_to(array[0], array.shape), equal_nan=True):
                    raise PlotDataError(f"{axis_name} coordinate history must be constant over time.")
                array = array[0]
        else:
            array = np.asarray(value)
            name = default_name

        if array.ndim != 1:
            raise PlotDataError(f"{axis_name} must be 1D.")

        if not _is_numeric_dtype(array.dtype):
            raise PlotDataError(f"{axis_name} must be numeric.")

        if valid_lengths is not None and len(array) not in valid_lengths:
            valid_text = " or ".join(str(length) for length in valid_lengths)
            raise PlotDataError(
                f"{axis_name} has length {len(array)}, but expected length {valid_text}."
            )

        return array, name


def _resolve_hdf5_read_filename(filename: str | Path) -> str:
    """Return an existing HDF5 filename, trying .h5 when no suffix is given."""
    path = Path(filename)

    # Respect exact filenames first. This avoids breaking users who really do
    # have an extensionless HDF5 file.
    if path.exists():
        return str(path)

    # Convenience behavior:
    #
    #     fplt.open("run")
    #
    # should open "run.h5" if that is what FullFlow wrote.
    if path.suffix == "":
        h5_path = path.with_suffix(".h5")

        if h5_path.exists():
            return str(h5_path)

        # Return the .h5 candidate anyway so the eventual FileNotFoundError
        # points at the filename that was tried.
        return str(h5_path)

    return str(path)


def open(filename: str | Path, root: str = "/") -> H5File:
    """Open an HDF5 file, to look into it, read it and plot it. ``.h5`` may be left out."""
    return H5File(filename=_resolve_hdf5_read_filename(filename), root=root)


def tree(filename: str | Path, root: str = "/", **kwargs) -> str:
    """Convenience wrapper for ``open(filename, root).tree(...)``."""
    return open(filename, root=root).tree(**kwargs)


def list_h5(filename: str | Path, root: str = "/", **kwargs) -> str:
    """Convenience wrapper for ``open(filename, root).list(...)``."""
    return open(filename, root=root).list(**kwargs)


def read(filename: str | Path, name: str, root: str = "/"):
    """Read one HDF5 dataset without explicitly creating an ``H5File`` object."""
    return open(filename, root=root).read(name)


def time(filename: str | Path, name: str = "time", root: str = "/") -> TimeAxis:
    """Read one HDF5 time dataset as a shared ``TimeAxis``."""
    return open(filename, root=root).time(name)


def values(filename: str | Path, root: str = "/", group: str | None = None, **kwargs):
    """Read scalar datasets from a file, root, or selected group."""
    return open(filename, root=root).values(group=group, **kwargs)


def trace(filename: str | Path, y, x=None, root: str = "/", **kwargs) -> Trace:
    """Read one dataset from a file as a reusable ``Trace``."""
    return open(filename, root=root).trace(y=y, x=x, **kwargs)


def _looks_like_trace_collection(value) -> bool:
    if isinstance(value, Trace):
        return True

    if isinstance(value, (builtins.list, tuple)) and value:
        return all(isinstance(item, Trace) for item in value)

    return False


def plot(filename_or_traces=None, y=None, x=None, root: str = "/", **kwargs):
    """Plot either an HDF5 dataset selection or prepared Trace objects."""

    if _looks_like_trace_collection(filename_or_traces) and y is None:
        return H5File(filename="", root="/").plot(y=filename_or_traces, x=x, **kwargs)

    if filename_or_traces is None:
        raise TypeError("plot() requires either a filename or Trace object(s).")

    return open(filename_or_traces, root=root).plot(y=y, x=x, **kwargs)


def map(filename: str | Path, z, root: str = "/", **kwargs):
    """Plot a 2D HDF5 dataset or stacked 1D datasets as a heat map."""
    return open(filename, root=root).map(z=z, **kwargs)


def write_traces(filename: str | Path, traces, group: str = "traces", overwrite: bool = True) -> str:
    """Write one or more Trace objects to a simple HDF5 trace group."""

    traces = _as_list(traces)

    if not traces:
        raise ValueError("write_traces() requires at least one Trace.")

    for item in traces:
        if not isinstance(item, Trace):
            raise TypeError("write_traces() only accepts Trace objects.")

    output = str(hdf5_path(filename))

    with writing(output) as h5:
        root_group = h5.require_group(safe_group_name(group))

        for item in traces:
            name = safe_group_name(item.name)

            if name in root_group:
                if overwrite:
                    del root_group[name]
                else:
                    raise ValueError(f"Trace group {group}/{name} already exists.")

            trace_group = root_group.create_group(name)
            trace_group.create_dataset("x", data=item.x)
            trace_group.create_dataset("y", data=item.y)
            trace_group.attrs["name"] = item.name
            trace_group.attrs["role"] = item.role

            for key, value in item.attrs.items():
                try:
                    trace_group.attrs[str(key)] = value
                except TypeError:
                    trace_group.attrs[str(key)] = str(value)

    return output


def show():
    """Show all currently open matplotlib figures."""

    import matplotlib.pyplot as plt

    plt.show()


list = list_h5
