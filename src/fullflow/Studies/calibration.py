"""Fit constant inputs to measurements over one test."""

from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np

from fullflow.System.Components.Sensor import Sensor
from fullflow.System.State import State

from .monte_carlo import StudyError


def _parameter(name, line):
    if not isinstance(line, (list, tuple)) or len(line) != 3 or not isinstance(line[0], State):
        raise StudyError(f"{name!r} needs (State, lowest, highest).")
    state, low, high = line
    if state.is_derived or type(state._value) is not float or not math.isfinite(state.value):
        raise StudyError(f"{name!r} needs an independent State holding one finite number.")
    try:
        low, high = float(low), float(high)
    except (TypeError, ValueError) as error:
        raise StudyError(f"{name!r} needs two numeric limits.") from error
    if not (state.lower_bound <= low < high <= state.upper_bound and math.isfinite(high - low)):
        raise StudyError(f"{name!r} needs increasing finite limits within the State bounds.")
    return state, low, high


class _Measurements:
    """One residual per finite measurement, in units of the Sensor's scale."""

    def __init__(self, network, sensor):
        if not isinstance(sensor, Sensor) or sensor not in network.component_list:
            raise StudyError("Match Sensors that belong to this Network.")
        self.name = sensor.name
        if not sensor._has_data or sensor._is_anchor:
            raise StudyError(f"Sensor {self.name!r} needs test data and no variable to adjust.")
        self.times, values = sensor._trace_arrays()
        self.keep = np.isfinite(values)
        self.data = values[self.keep]
        if not len(self.data):
            raise StudyError(f"Sensor {self.name!r} has no finite measurements.")
        uncertainty = sensor.data.attrs.get("uncertainty")
        self.known = uncertainty is not None
        if self.known:
            if not isinstance(uncertainty, (float, int, np.number)) or not 0 < uncertainty < math.inf:
                raise StudyError(f"Sensor {self.name!r} needs a positive finite uncertainty.")
            self.scale = float(uncertainty)
        else:
            self.scale = float(np.max(np.abs(self.data))) or 1.0

    def errors(self, results):
        try:
            readings = [point["components"][self.name]["reading"] for point in results]
        except KeyError as error:
            raise StudyError(f"Return a full solve with Sensor {self.name!r} from run().") from error
        if len(results) == 1 and "values" in readings[0]:
            times, values = readings[0]["time"], readings[0]["values"]
        elif all(point["history"] == "steady" for point in results):
            times = np.array([point["time"] for point in results])
            values = np.array([entry["final"] for entry in readings])
            if len(times) == len(self.times) and np.all(times == times[0]):
                # Separate steady solves often all run at time zero, in test order.
                times = self.times
        else:
            raise StudyError(f"Return a full history or steady points for Sensor {self.name!r}.")
        wanted = self.times[self.keep]
        tol = 1e-12 * max(1.0, abs(wanted[0]), abs(wanted[-1]))
        times, values = np.asarray(times, dtype=float), np.asarray(values, dtype=float)
        if (not len(times) or not np.all(np.isfinite(times)) or np.any(np.diff(times) < 0)
                or times[0] > wanted[0] + tol or times[-1] < wanted[-1] - tol):
            raise StudyError(f"run() must cover the test times of Sensor {self.name!r} in order.")
        residual = _between(wanted, times, values) - self.data
        if not np.isfinite(residual).all():
            raise StudyError(f"Sensor {self.name!r} gave a nonfinite reading.")
        return residual / self.scale


def _between(wanted, times, values):
    """Straight lines between the kept points.

    A value that jumps keeps two points at one time: a test time before the jump reads
    the line that ends at the first, and one at or after it the line from the second.
    """
    if len(times) == 1 or np.all(np.diff(times) > 0):
        return np.interp(wanted, times, values)
    after = np.clip(np.searchsorted(times, wanted, side="right"), 1, len(times) - 1)
    before = after - 1
    span = times[after] - times[before]
    share = np.divide(wanted - times[before], span, out=np.ones(len(wanted)), where=span > 0)
    return values[before] + np.clip(share, 0.0, 1.0) * (values[after] - values[before])


class Calibration:
    """Fit bounded State values to Sensor data and leave them in the starting Network.

    Return a full transient or steady sweep from run(), or a series of steady
    results. A Trace can give its measurement uncertainty in attrs["uncertainty"].
    """

    def __init__(self, network, adjust, match, run):
        from scipy.optimize import least_squares

        from fullflow.Engine.workers import Start

        if not isinstance(adjust, Mapping) or not adjust or not callable(run):
            raise StudyError("Give adjust a name for each State and run a function that solves the model.")
        params = [_parameter(name, line) for name, line in adjust.items()]
        states, low, high = zip(*params)
        if len(set(states)) != len(states):
            raise StudyError("Adjust each State only once.")
        channels = [_Measurements(network, sensor) for sensor in match]
        if not channels or len({item.name for item in channels}) != len(channels):
            raise StudyError("Match at least one Sensor and list each only once.")

        # Work in fractions of the allowed changes, even for inputs of very different sizes.
        low = np.array(low)
        span = np.array(high) - low
        original = np.array([state.value for state in states])
        start = network.snapshot()
        # A formula or run() may be the only reference to an input.
        inputs = Start((network, run))
        held = inputs.read()

        def restore():
            network.restore(start)
            inputs.put(held)

        def set_values(values):
            for state, value in zip(states, values):
                state.value = float(value)

        def physical(x):
            return np.clip(low + x * span, low, high)

        unit = None

        def residual(x):
            nonlocal unit
            restore()
            set_values(physical(x))
            result = run()
            results = [result] if isinstance(result, Mapping) else list(result or ())
            if not results or any(not isinstance(point, Mapping) or not point.get("solver", {}).get("success")
                                  for point in results):
                raise StudyError("run() must return successful solves.")
            errors = np.concatenate([item.errors(results) for item in channels])
            # A change of units must not satisfy the absolute gradient test at the first guess.
            if unit is None:
                unit = np.max(np.abs(errors)) or 1.0
            return errors / unit

        try:
            x0 = np.clip((original - low) / span, 1e-5, 1 - 1e-5)
            fit = least_squares(residual, x0, bounds=(0, 1), jac="3-point", gtol=1e-12)
            if not fit.success:
                raise StudyError(f"The fit did not converge. {fit.message}")
        finally:
            restore()
            set_values(original)

        values = physical(fit.x)
        self._report = _report(adjust, values, span, fit, channels, unit)
        set_values(values)

    def __str__(self):
        return self._report


def _report(names, values, span, fit, channels, unit):
    """Use the same weighted differences for the fit and its local standard errors."""
    _, singular, vectors = np.linalg.svd(fit.jac, full_matrices=False)
    dof = len(fit.fun) - len(values)
    lines = ["Fitted values (± one standard error)"]
    errors = None
    known = all(channel.known for channel in channels)
    if dof < 0 or singular[-1] <= singular[0] * np.sqrt(np.finfo(float).eps):
        lines.append("The inputs cannot be told apart by these data.")
    elif known or dof > 0:
        scale = 1 / unit if known else math.sqrt(2 * fit.cost / dof)
        errors = span * scale * np.linalg.norm(vectors.T / singular, axis=1)

    for i, (name, value) in enumerate(zip(names, values)):
        detail = "standard error unavailable" if errors is None else f"± {errors[i]:.4g}"
        if fit.active_mask[i]:
            detail = "at limit, standard error unavailable"
        lines.append(f"  {name} = {value:.8g}  {detail}")
    lines.append("Sensor RMS errors")
    start = 0
    for channel in channels:
        stop = start + len(channel.data)
        rms = channel.scale * unit * np.sqrt(np.mean(fit.fun[start:stop] ** 2))
        lines.append(f"  {channel.name} = {rms:.6g}")
        start = stop
    return "\n".join(lines)
