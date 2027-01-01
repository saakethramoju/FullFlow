"""Lines of data: test data, results, limits and commands."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .errors import PlotDataError

VALID_TRACE_ROLES = ("data", "redline", "blueline", "yellowline", "greenline", "command")


def _normalize_trace_role(role: str | None) -> str:
    role = str(role or "data").lower().strip()

    if role not in VALID_TRACE_ROLES:
        valid = ", ".join(repr(item) for item in VALID_TRACE_ROLES)
        raise ValueError(f"Invalid trace role {role!r}. Valid roles are: {valid}.")

    return role


def _as_1d_numeric_array(values, name: str, omit_nonfinite: bool = False) -> np.ndarray:
    array = np.asarray(values, dtype=float)

    if array.ndim != 1:
        raise PlotDataError(f"{name} must be one-dimensional.")

    if array.size == 0:
        raise PlotDataError(f"{name} cannot be empty.")

    if omit_nonfinite:
        array = array[np.isfinite(array)]

        if array.size == 0:
            raise PlotDataError(f"{name} has no finite values.")

    return array


def _odd_window_count(count: int, minimum: int = 3) -> int:
    count = int(count)
    count = max(count, minimum)

    if count % 2 == 0:
        count += 1

    return count


def _trace_window_count(x: np.ndarray, window, minimum: int = 3) -> int:
    if window is None:
        raise ValueError("filter window must be provided for this filter.")

    if isinstance(window, (int, np.integer)):
        return _odd_window_count(int(window), minimum=minimum)

    window = float(window)

    if window <= 0.0:
        raise ValueError("filter window must be positive.")

    if x.size < 2:
        return _odd_window_count(1, minimum=minimum)

    dx = np.median(np.diff(x))

    if dx <= 0.0 or not np.isfinite(dx):
        raise ValueError("time-based filter windows require a strictly increasing x array.")

    return _odd_window_count(round(window / dx), minimum=minimum)


@dataclass
class TimeAxis:
    """Shared, shiftable and windowable time basis for related traces."""

    raw: np.ndarray
    name: str = "time"
    zero: float = 0.0
    attrs: dict[str, Any] | None = None

    def __post_init__(self):
        self.raw = _as_1d_numeric_array(self.raw, "TimeAxis raw time")

        if not np.all(np.isfinite(self.raw)):
            raise PlotDataError("TimeAxis cannot contain non-finite time values.")

        if self.raw.size > 1 and np.any(np.diff(self.raw) < 0.0):
            raise PlotDataError("TimeAxis values must not go back.")

        self.name = str(self.name)
        self.zero = float(self.zero)
        self.attrs = {} if self.attrs is None else dict(self.attrs)
        self._window_start: float | None = None
        self._window_stop: float | None = None

    @property
    def full_values(self) -> np.ndarray:
        """Return all shifted time values before any active window is applied."""
        return self.raw - self.zero

    def _selection_for(self, start: float | None, stop: float | None) -> slice:
        if start is not None:
            start = float(start)
        if stop is not None:
            stop = float(stop)
        if start is not None and stop is not None and start > stop:
            raise ValueError("TimeAxis window start cannot be greater than stop.")

        values = self.full_values
        tol = 1e-12
        if self.raw.size > 1:
            tol = max(tol, abs(float(np.median(np.diff(self.raw)))) * 1e-9)

        left = 0 if start is None else int(np.searchsorted(values, start - tol, side="left"))
        right = len(values) if stop is None else int(np.searchsorted(values, stop + tol, side="right"))

        if left >= right:
            raise PlotDataError("TimeAxis window contains no samples.")

        return slice(left, right)

    @property
    def selection(self) -> slice:
        """Slice selecting the active samples from the full time axis."""
        return self._selection_for(self._window_start, self._window_stop)

    @property
    def values(self) -> np.ndarray:
        """Return shifted time values inside the active window."""
        return self.full_values[self.selection]

    @property
    def value(self) -> np.ndarray:
        """Alias for :attr:`values`."""
        return self.values

    @property
    def time(self) -> np.ndarray:
        """Alias for :attr:`values`."""
        return self.values

    @property
    def has_window(self) -> bool:
        """Whether an active time window is limiting the axis."""
        return self._window_start is not None or self._window_stop is not None

    @property
    def window_range(self) -> tuple[float | None, float | None]:
        """Current ``(start, stop)`` window in shifted time coordinates."""
        return self._window_start, self._window_stop

    @property
    def count(self) -> int:
        """Number of samples in the active time window."""
        return int(self.values.size)

    @property
    def raw_count(self) -> int:
        """Number of samples in the original time axis."""
        return int(self.raw.size)

    @property
    def tmin(self) -> float:
        """First shifted time value in the active window."""
        return float(self.values[0])

    @property
    def tmax(self) -> float:
        """Last shifted time value in the active window."""
        return float(self.values[-1])

    @property
    def raw_tmin(self) -> float:
        """First unshifted source time value."""
        return float(self.raw[0])

    @property
    def raw_tmax(self) -> float:
        """Last unshifted source time value."""
        return float(self.raw[-1])

    @property
    def duration(self) -> float:
        """Time span covered by the active window."""
        if self.count < 2:
            return 0.0
        return float(self.values[-1] - self.values[0])

    @property
    def raw_duration(self) -> float:
        """Time span covered by the original source axis."""
        if self.raw.size < 2:
            return 0.0
        return float(self.raw[-1] - self.raw[0])

    @property
    def dt_array(self) -> np.ndarray:
        """Adjacent spacings inside the active window."""
        return np.diff(self.values)

    @property
    def raw_dt_array(self) -> np.ndarray:
        """Adjacent spacings in the original source axis."""
        return np.diff(self.raw)

    @property
    def dt(self) -> float:
        """Nominal timestep in the active window."""
        if self.count < 2:
            return float("nan")
        return float(np.median(self.dt_array))

    @property
    def is_uniform(self) -> bool:
        """Whether active samples are approximately uniformly spaced."""
        if self.count < 3:
            return True
        dt = self.dt_array
        return bool(np.allclose(dt, np.median(dt), rtol=1e-6, atol=1e-12))

    def zero_at(self, time: float) -> "TimeAxis":
        """Shift the time basis so ``time`` in raw data appears as ``t = 0``."""
        zero = float(time)
        if zero != self.zero:
            old_zero = self.zero
            self.zero = zero
            try:
                self._selection_for(self._window_start, self._window_stop)
            except (PlotDataError, ValueError):
                self.zero = old_zero
                raise
        return self

    def align(self, data_time: float, model_time: float = 0.0) -> "TimeAxis":
        """Shift the axis so one raw data time aligns with one model time."""
        return self.zero_at(float(data_time) - float(model_time))

    def window(self, start: float | None = None, stop: float | None = None) -> "TimeAxis":
        """Limit this shared axis, and all attached traces, to a time interval."""
        start = None if start is None else float(start)
        stop = None if stop is None else float(stop)
        self._selection_for(start, stop)

        if (start, stop) != self.window_range:
            self._window_start = start
            self._window_stop = stop
        return self

    def clear_window(self) -> "TimeAxis":
        """Restore the full time range."""
        if self.has_window:
            self._window_start = None
            self._window_stop = None
        return self

    def windowed(self, start: float | None = None, stop: float | None = None) -> "TimeAxis":
        """Return an independent copy with a time window applied."""
        return self.copy().window(start=start, stop=stop)

    def copy(self, name: str | None = None) -> "TimeAxis":
        """Return an independent copy preserving alignment and window state."""
        copied = TimeAxis(
            raw=self.raw.copy(),
            name=self.name if name is None else name,
            zero=self.zero,
            attrs=self.attrs,
        )
        copied._window_start = self._window_start
        copied._window_stop = self._window_stop
        return copied

    def __len__(self) -> int:
        return self.count

    def __array__(self, dtype=None):
        array = self.values
        if dtype is not None:
            array = array.astype(dtype)
        return array

    def __getitem__(self, item):
        return self.values[item]

    def __str__(self) -> str:
        """Return a compact summary of the active time range."""
        active_label = "sample" if self.count == 1 else "samples"
        window = ""
        if self.has_window:
            start, stop = self.window_range
            start_text = "start" if start is None else f"{start:g}"
            stop_text = "end" if stop is None else f"{stop:g}"
            window = f", window={start_text} to {stop_text}"
        return (
            f"TimeAxis({self.name!r}, {self.count}/{self.raw_count} {active_label}, "
            f"range={self.tmin:g} to {self.tmax:g}, zero={self.zero:g}{window})"
        )


class Trace:
    """Prepared one-dimensional engineering data series."""

    def __init__(
        self,
        x,
        y,
        name: str = "trace",
        role: str = "data",
        attrs: dict[str, Any] | None = None,
    ):
        self.time_axis = x if isinstance(x, TimeAxis) else None

        if self.time_axis is None:
            self._x = _as_1d_numeric_array(x, "Trace x")
        else:
            self._x = None

        y_array = _as_1d_numeric_array(y, "Trace y")

        if self.time_axis is None:
            if self._x.shape != y_array.shape:
                raise PlotDataError(
                    f"Trace x and y must have the same length. "
                    f"Received {len(self._x)} and {len(y_array)}."
                )
            self._raw_y = y_array

            mask = np.isfinite(self._x)
            if not np.any(mask):
                raise PlotDataError("Trace has no finite x values.")
            if not np.all(mask):
                self._x = self._x[mask]
                self._raw_y = self._raw_y[mask]
        else:
            if len(y_array) == self.time_axis.raw_count:
                self._raw_y = y_array
            elif len(y_array) == self.time_axis.count:
                self._raw_y = np.full(self.time_axis.raw_count, np.nan, dtype=float)
                self._raw_y[self.time_axis.selection] = y_array
            else:
                raise PlotDataError(
                    f"Trace y must match the TimeAxis raw length ({self.time_axis.raw_count}) "
                    f"or active length ({self.time_axis.count}). Received {len(y_array)}."
                )

        self.name = str(name)
        self.role = _normalize_trace_role(role)
        self.attrs = {} if attrs is None else dict(attrs)

    def __str__(self) -> str:
        """Return a compact summary without printing the underlying arrays."""
        finite_count = int(np.count_nonzero(self.finite))
        count = len(self.x)
        sample_label = "sample" if count == 1 else "samples"
        return (
            f"Trace({self.name!r}, role={self.role!r}, {count} {sample_label}, "
            f"x={self.tmin:g} to {self.tmax:g}, "
            f"finite={finite_count}/{count})"
        )

    @property
    def x(self) -> np.ndarray:
        """Current x-values, including shared alignment and windowing."""
        if self.time_axis is not None:
            return self.time_axis.values
        return self._x

    @property
    def y(self) -> np.ndarray:
        """Current y-values, following any shared ``TimeAxis`` window."""
        if self.time_axis is not None:
            return self._raw_y[self.time_axis.selection]
        return self._raw_y

    @property
    def raw_y(self) -> np.ndarray:
        """Original y-array before shared ``TimeAxis`` windowing."""
        return self._raw_y

    @property
    def time(self) -> np.ndarray:
        """Alias for :attr:`x` when the trace represents time-series data."""
        return self.x

    @property
    def value(self) -> np.ndarray:
        """Alias for the trace y-values."""
        return self.y

    @property
    def finite(self) -> np.ndarray:
        """Boolean mask where both x and y are finite."""
        return np.isfinite(self.x) & np.isfinite(self.y)

    @property
    def tmin(self) -> float:
        """First x-value in the current trace coordinate system."""
        return float(self.x[0])

    @property
    def tmax(self) -> float:
        """Last x-value in the current trace coordinate system."""
        return float(self.x[-1])

    @property
    def time_range(self) -> tuple[float, float]:
        """Tuple of ``(tmin, tmax)`` for quick range checks."""
        return self.tmin, self.tmax

    def _x_for_new_trace(self):
        if self.time_axis is not None:
            return self.time_axis
        return self.x.copy()

    def _new(
        self,
        *,
        x=None,
        y=None,
        name: str | None = None,
        role: str | None = None,
        attrs: dict[str, Any] | None = None,
    ) -> "Trace":
        """Create a new Trace while preserving user-facing metadata by default."""
        x_values = self._x_for_new_trace() if x is None else x
        if y is None:
            y_values = self.raw_y.copy() if isinstance(x_values, TimeAxis) else self.y.copy()
        else:
            y_values = np.asarray(y, dtype=float)

        return Trace(
            x=x_values,
            y=y_values,
            name=self.name if name is None else name,
            role=self.role if role is None else role,
            attrs=dict(self.attrs) if attrs is None else dict(attrs),
        )

    def renamed(self, name: str) -> "Trace":
        """Return a copy of this trace with a new display name."""
        return self._new(name=name)

    @classmethod
    def from_arrays(cls, name: str, x, y, role: str = "data", **attrs) -> "Trace":
        """Create a trace directly from explicit x/y arrays."""
        return cls(x=x, y=np.asarray(y, dtype=float), name=name, role=role, attrs=attrs)

    @classmethod
    def constant(cls, name: str, x, y: float, role: str = "data", **attrs) -> "Trace":
        """Create a constant-valued trace over an existing x-axis."""
        if isinstance(x, TimeAxis):
            x_values = x
            y_array = np.full(x.raw_count, float(y), dtype=float)
        else:
            x_values = _as_1d_numeric_array(x, "Trace x", omit_nonfinite=True)
            y_array = np.full_like(x_values, float(y), dtype=float)
        return cls(x=x_values, y=y_array, name=name, role=role, attrs=attrs)

    @classmethod
    def from_points(cls, name: str, points, x=None, mode: str = "linear", role: str = "data", **attrs) -> "Trace":
        """Create a trace by interpolating or holding a list of ``(x, y)`` points."""
        points = np.asarray(points, dtype=float)

        if points.ndim != 2 or points.shape[1] != 2:
            raise PlotDataError("points must be an array-like sequence of (x, y) pairs.")

        finite_points = np.isfinite(points).all(axis=1)
        points = points[finite_points]

        if points.size == 0:
            raise PlotDataError("points must contain at least one finite (x, y) pair.")

        xp = points[:, 0]
        yp = points[:, 1]
        order = np.argsort(xp)
        xp = xp[order]
        yp = yp[order]

        if x is None:
            x_values = xp
            x_array = xp
        elif isinstance(x, TimeAxis):
            x_values = x
            x_array = x.full_values
        else:
            x_values = _as_1d_numeric_array(x, "Trace x", omit_nonfinite=True)
            x_array = x_values

        mode = str(mode).lower().strip()

        if mode == "linear":
            y_array = np.interp(x_array, xp, yp)
        elif mode in {"previous", "step", "steps-post", "hold"}:
            indices = np.searchsorted(xp, x_array, side="right") - 1
            indices = np.clip(indices, 0, len(yp) - 1)
            y_array = yp[indices]
        else:
            raise ValueError("mode must be 'linear' or 'previous'.")

        return cls(x=x_values, y=y_array, name=name, role=role, attrs=attrs)

    @classmethod
    def from_function(cls, name: str, x, function, role: str = "data", **attrs) -> "Trace":
        """Create a trace by evaluating ``function(x_array)``."""
        if isinstance(x, TimeAxis):
            x_values = x
            x_array = x.full_values
        else:
            x_values = _as_1d_numeric_array(x, "Trace x", omit_nonfinite=True)
            x_array = x_values
        y_array = np.asarray(function(x_array), dtype=float)
        return cls(x=x_values, y=y_array, name=name, role=role, attrs=attrs)

    def __call__(
        self,
        x,
        *,
        method: str = "previous",
        bounds: str = "nan",
    ):
        """Sample the trace at one or more x-values."""
        return self.value_at(x, method=method, bounds=bounds)

    def value_at(
        self,
        x,
        *,
        method: str = "previous",
        bounds: str = "nan",
    ):
        """Return the trace value at one or more x-values."""
        x_data = np.asarray(self.x, dtype=float)
        y_data = np.asarray(self.y, dtype=float)

        finite_x = np.isfinite(x_data)
        x_data = x_data[finite_x]
        y_data = y_data[finite_x]

        if x_data.size == 0:
            raise ValueError(f"Trace {self.name!r} has no finite x-values.")

        query = np.asarray(x, dtype=float)
        scalar = query.ndim == 0
        query = np.atleast_1d(query)

        output = np.full(query.shape, np.nan, dtype=float)

        finite_query = np.isfinite(query)
        inside = finite_query & (query >= x_data[0]) & (query <= x_data[-1])

        if bounds == "raise":
            outside = finite_query & ~inside
            if np.any(outside):
                raise ValueError(
                    f"Requested x-value outside trace range for {self.name!r}. "
                    f"Trace range is {x_data[0]} to {x_data[-1]}."
                )
            sample_mask = finite_query
            sample_x = query

        elif bounds == "nan":
            sample_mask = inside
            sample_x = query

        elif bounds == "clamp":
            sample_mask = finite_query
            sample_x = np.clip(query, x_data[0], x_data[-1])

        else:
            raise ValueError("bounds must be 'nan', 'clamp', or 'raise'.")

        if method == "previous":
            indices = np.searchsorted(x_data, sample_x, side="right") - 1
            indices = np.clip(indices, 0, x_data.size - 1)
            output[sample_mask] = y_data[indices[sample_mask]]

        elif method == "linear":
            output[sample_mask] = np.interp(sample_x[sample_mask], x_data, y_data)

        elif method == "nearest":
            right = np.searchsorted(x_data, sample_x, side="left")
            right = np.clip(right, 0, x_data.size - 1)
            left = np.clip(right - 1, 0, x_data.size - 1)

            choose_right = np.abs(x_data[right] - sample_x) < np.abs(sample_x - x_data[left])
            indices = np.where(choose_right, right, left)

            output[sample_mask] = y_data[indices[sample_mask]]

        else:
            raise ValueError("method must be 'previous', 'linear', or 'nearest'.")

        if scalar:
            return float(output[0])

        return output

    def copy(self, name: str | None = None, role: str | None = None, copy_time_axis: bool = False, **attrs) -> "Trace":
        """Return a copy of the trace with optional name, role, and metadata changes."""
        merged_attrs = dict(self.attrs)
        merged_attrs.update(attrs)
        x_values = self._x_for_new_trace()

        if copy_time_axis and isinstance(x_values, TimeAxis):
            x_values = x_values.copy()

        return Trace(
            x=x_values,
            y=self.raw_y.copy() if isinstance(x_values, TimeAxis) else self.y.copy(),
            name=self.name if name is None else name,
            role=self.role if role is None else role,
            attrs=merged_attrs,
        )

    def window(self, start: float | None = None, stop: float | None = None, name: str | None = None) -> "Trace":
        """Return a trace with values outside the time window replaced by NaN."""
        mask = np.ones_like(self.x, dtype=bool)

        x = np.asarray(self.x, dtype=float)

        if x.size > 1:
            dx = np.nanmedian(np.diff(x))
            tol = max(1e-12, abs(dx) * 1e-9)
        else:
            tol = 1e-12

        if start is not None:
            mask &= x >= float(start) - tol

        if stop is not None:
            mask &= x <= float(stop) + tol

        y = self.y.copy()
        y[~mask] = np.nan

        attrs = dict(self.attrs)
        attrs.update({"window_start": start, "window_stop": stop, "window_mode": "nan_mask"})

        return self._new(y=y, name=name, attrs=attrs)

    def omit_missing(self, name: str | None = None) -> "Trace":
        """Return a compact trace containing only finite x/y pairs."""
        mask = self.finite

        if not np.any(mask):
            raise PlotDataError(f"Trace {self.name!r} has no finite x/y pairs.")

        return Trace(
            x=self.x[mask],
            y=self.y[mask],
            name=self.name if name is None else name,
            role=self.role,
            attrs=self.attrs,
        )

    drop_missing = omit_missing

    def filter(
        self,
        method: str = "moving_average",
        window=None,
        order: int = 2,
        cutoff: float | None = None,
        name: str | None = None,
        role: str | None = None,
    ) -> "Trace":
        """Return a filtered copy of the trace."""
        method = str(method).lower().strip().replace("-", "_").replace(" ", "_")

        finite_self = self.omit_missing(name=self.name)

        if method in {"moving_average", "mean", "average"}:
            count = _trace_window_count(finite_self.x, window, minimum=1)

            if count <= 1:
                finite_y = finite_self.y.copy()
            else:
                left = count // 2
                right = count - 1 - left

                padded_y = np.pad(
                    finite_self.y,
                    pad_width=(left, right),
                    mode="edge",
                )

                kernel = np.ones(count, dtype=float) / count
                finite_y = np.convolve(padded_y, kernel, mode="valid")

        elif method in {"median", "median_filter"}:
            count = _trace_window_count(finite_self.x, window, minimum=3)
            from scipy.signal import medfilt

            finite_y = medfilt(finite_self.y, kernel_size=count)

        elif method in {"savgol", "savitzky_golay", "savitzky-golay"}:
            count = _trace_window_count(finite_self.x, window, minimum=int(order) + 2)
            if count <= order:
                count = _odd_window_count(order + 2, minimum=order + 2)
            if count > len(finite_self.y):
                count = _odd_window_count(len(finite_self.y) if len(finite_self.y) % 2 else len(finite_self.y) - 1, minimum=3)
            from scipy.signal import savgol_filter

            finite_y = savgol_filter(finite_self.y, window_length=count, polyorder=int(order), mode="interp")

        elif method in {"lowpass", "low_pass"}:
            if cutoff is None:
                raise ValueError("lowpass filtering requires cutoff in Hz or cycles per x-unit.")
            if finite_self.x.size < 2:
                raise PlotDataError("lowpass filtering requires at least two samples.")
            dx = np.median(np.diff(finite_self.x))
            if dx <= 0.0 or not np.isfinite(dx):
                raise ValueError("lowpass filtering requires a strictly increasing x array.")
            fs = 1.0 / dx
            normalized_cutoff = float(cutoff) / (0.5 * fs)
            if not 0.0 < normalized_cutoff < 1.0:
                raise ValueError("lowpass cutoff must be between 0 and the Nyquist frequency.")
            from scipy.signal import butter, sosfiltfilt

            sos = butter(N=4, Wn=normalized_cutoff, btype="lowpass", output="sos")
            finite_y = sosfiltfilt(sos, finite_self.y)

        else:
            raise ValueError("Unsupported filter method. Use moving_average, median, savgol, or lowpass.")

        if finite_self.y.size == self.y.size:
            y = np.asarray(finite_y, dtype=float)
        else:
            y = np.full_like(self.y, np.nan, dtype=float)
            y[self.finite] = finite_y

        attrs = dict(self.attrs)
        attrs.update({"filter": method, "window": window, "order": order, "cutoff": cutoff, "source": self.name})

        return self._new(
            y=np.asarray(y, dtype=float),
            name=name,
            role=role,
            attrs=attrs,
        )

    def scale(self, factor: float, name: str | None = None) -> "Trace":
        """Return a trace with all y-values multiplied by ``factor``."""
        return self._new(y=self.y * float(factor), name=name)

    def offset(self, value: float, name: str | None = None) -> "Trace":
        """Return a trace with ``value`` added to every y-sample."""
        return self._new(y=self.y + float(value), name=name)

    def derivative(self, name: str | None = None) -> "Trace":
        """Return a numerical derivative ``dy/dx`` trace using ``np.gradient``."""
        return self._new(y=np.gradient(self.y, self.x), name=name)

    def resample(self, x, name: str | None = None) -> "Trace":
        """Interpolate the trace onto a new x-array or ``TimeAxis``."""
        if isinstance(x, TimeAxis):
            x_values = x
            x_array = x.full_values
        else:
            x_values = _as_1d_numeric_array(x, "resample x", omit_nonfinite=True)
            x_array = x_values

        return Trace(
            x=x_values,
            y=self.value_at(x_array, method="linear", bounds="nan"),
            name=self.name if name is None else name,
            role=self.role,
            attrs=self.attrs,
        )

    def _binary_operation(self, other, operation, symbol: str, reverse: bool = False) -> "Trace":
        attrs = dict(self.attrs)
        attrs.update({"operation": symbol})

        if isinstance(other, Trace):
            if reverse:
                left_y = other.resample(self.x).y
                right_y = self.y
                attrs.update({"left": other.name, "right": self.name})
            else:
                left_y = self.y
                right_y = other.resample(self.x).y
                attrs.update({"left": self.name, "right": other.name})

            return self._new(
                y=operation(left_y, right_y),
                attrs=attrs,
            )

        other_array = np.asarray(other)

        if reverse:
            y = operation(other_array, self.y)
        else:
            y = operation(self.y, other_array)

        attrs.update({"operand": other_array.item() if other_array.ndim == 0 else "array"})

        return self._new(
            y=y,
            attrs=attrs,
        )

    def __add__(self, other):
        return self._binary_operation(other, np.add, "+")

    def __radd__(self, other):
        return self._binary_operation(other, np.add, "+", reverse=True)

    def __sub__(self, other):
        return self._binary_operation(other, np.subtract, "-")

    def __rsub__(self, other):
        return self._binary_operation(other, np.subtract, "-", reverse=True)

    def __mul__(self, other):
        return self._binary_operation(other, np.multiply, "*")

    def __rmul__(self, other):
        return self._binary_operation(other, np.multiply, "*", reverse=True)

    def __truediv__(self, other):
        return self._binary_operation(other, np.divide, "/")

    def __rtruediv__(self, other):
        return self._binary_operation(other, np.divide, "/", reverse=True)
