"""How much each result of a run changes with each input, by differences between runs."""

from __future__ import annotations

from collections.abc import Callable, Mapping
import math
import warnings

import numpy as np

from fullflow.System.State import State

from .monte_carlo import StudyError, _kept, _Stand

# Each input is moved by these fractions of itself, up and down, a round at a time until the
# differences of neighbouring steps agree: a larger step is off by the curvature, a smaller one
# by the noise of a run.
_ROUNDS = ((1e-3, 1e-4), (1e-5, 1e-2), (1e-6,))
# Two steps that give the same change to this fraction of it give the derivative.
_AGREE = 1e-4
# Two steps that differ by more than this fraction of the change: the result jumps.
_JUMPS = 0.1
# A change of less than this, in % of the result for 1 % of the input, is too small to jump or
# to be uncertain: the noise of a run, divided by the smallest step, can be about that size.
_NOTHING = 1e-3


class _Input:
    def __init__(self, name, state):
        if not isinstance(name, str) or not name.strip():
            raise StudyError("The names of inputs must be texts that are not empty.")
        if not isinstance(state, State):
            raise StudyError(f"{name!r} must be a State.")
        if state._expr is not None:
            raise StudyError(f"{name!r} follows an expression, so it cannot be given a value. Use what it reads.")
        value = state._value
        if type(value) not in (float, int) or not math.isfinite(value):
            raise StudyError(f"{name!r} must be a State that holds one finite number, and not {value!r}.")
        if value == 0:
            raise StudyError(f"{name!r} is 0, which has no 1 %. Make the input a number that is not zero, "
                             "such as a factor of 1 that the model multiplies by.")
        self.name, self.state, self.nominal = name, state, float(value)


def _instants(result) -> dict:
    """The instant of each switch that a Sequence with ``event=True`` located, and of an abort."""
    events = result.get("events") or {}
    found = {}
    for record in events.get("sequence") or ():
        found.setdefault(record.get("sequence"), []).append(float(record["time"]))
    named = {}
    for name, times in found.items():
        for number, instant in enumerate(times, 1):
            named[f"{name} (instant)" if len(times) == 1 else f"{name} (instant {number})"] = instant
    abort = events.get("abort")
    if isinstance(abort, Mapping) and "time" in abort:
        named["End (instant)"] = float(abort["time"])
    return named


class _Run:
    """What one run gave: its numbers and arrays, its kept instants, and the instants of its events."""

    def __init__(self, result):
        kept = _kept(result)
        self.time = np.atleast_1d(np.asarray(kept.pop("time", ()), dtype=float))
        self.values = {name: np.asarray(value, dtype=float) for name, value in kept.items()
                       if not isinstance(value, str) and np.asarray(value).dtype != object}
        for name, instant in _instants(result).items():
            self.values.setdefault(name, np.asarray(instant))

    def follows(self, name):
        """Whether a result could be a trace in this run: one row for each kept instant."""
        value = self.values.get(name)
        return value is not None and value.ndim >= 1 and len(value) == len(self.time)

    def at(self, name, nominal, trace):
        """A result as the nominal run has it, and NaN where this run does not have it.

        A trace is taken at the instants that both runs kept: points are kept every ``dt`` in
        every run, and at the instants of events, which move with the inputs.
        """
        want = nominal.values[name]
        value = self.values.get(name)
        if not trace:
            return value if value is not None and value.shape == want.shape else np.full(want.shape, np.nan)
        found = np.full(want.shape, np.nan)
        if value is None or value.shape[1:] != want.shape[1:] or not len(self.time):
            return found
        tol = 1e-12 * max(1.0, float(np.max(np.abs(nominal.time))))
        place = np.searchsorted(self.time, nominal.time)
        for shift in (0, -1):
            near = np.clip(place + shift, 0, len(self.time) - 1)
            same = (np.abs(self.time[near] - nominal.time) <= tol) & np.isnan(found.reshape(len(found), -1)[:, 0])
            found[same] = value[near[same]]
        return found


class Sensitivity:
    """How much each result of ``run`` changes with each input, over the whole run.

    ``inputs`` gives a name to each State that is changed. ``run`` solves the model and
    returns what a solve returns with ``history="minimal"``, as for ``MonteCarlo``: every
    number, array and trace in ``store`` is a result. So is the instant of each switch that a
    Sequence with ``event=True`` locates, and of the end of a run that a Sequence stops.

    ``effects["Result", "Input"]`` is the derivative of the result by the input, in their
    own units: a number, an array, or for a trace an array at ``effects.time``. It is NaN
    where the result jumps with the input, as where an event moves past a kept point or a
    result moves only by whole steps, and at the kept instants of events, which move with
    the input.
    """

    def __init__(self, network, inputs: Mapping, run: Callable) -> None:
        if not isinstance(inputs, Mapping) or not inputs or not callable(run):
            raise StudyError("Give inputs a name for each State and run a function that solves the model.")
        items = [_Input(name, state) for name, state in inputs.items()]
        if len({id(item.state) for item in items}) < len(items):
            raise StudyError("Two inputs are the same State.")
        stand = _Stand(run)
        if network not in stand.networks:
            raise StudyError(f"run() does not use the Network {network.name!r}.")
        self.inputs = [item.name for item in items]
        self._nominals = {item.name: item.nominal for item in items}

        def fire(changed=None, value=None):
            stand.reset()
            for item in items:
                item.state.value = value if item is changed else item.nominal
            return _Run(run())

        try:
            nominal = fire()
            self._nominal_run = nominal
            self.time = nominal.time
            self.nominal = {name: (float(value) if value.ndim == 0 else value)
                            for name, value in nominal.values.items()}
            self._runs = {item.name: [] for item in items}
            # Runs with a larger step only, to see whether it moves what the steps left exactly as it was.
            self._probes = {item.name: [] for item in items}
            for item in items:
                self._input(item, fire)
        finally:
            stand.reset()
            for item in items:
                item.state.value = item.nominal
        traces = self._traces()
        self._derivatives, self._errors, self._jumps, self._rough = {}, {}, {}, {}
        for item in items:
            for name, (slope, error, jumps, rough, _) in self._settle(item, traces).items():
                self._derivatives[name, item.name] = slope
                self._errors[name, item.name] = error
                self._jumps[name, item.name] = jumps
                self._rough[name, item.name] = rough
        self._traced = traces

    # ------------------------------------------------------------------
    # The runs
    # ------------------------------------------------------------------
    def _input(self, item, fire):
        runs = self._runs[item.name]
        failed = []
        larger = False          # only a larger step is wanted: a number that the steps left exactly as it was
        for fractions in _ROUNDS:
            largest = max(line[0] for line in runs) if runs else 0.0
            for fraction in fractions:
                if larger and fraction <= largest:
                    continue
                step = fraction * abs(item.nominal)
                pair = []
                for value in (item.nominal + step, item.nominal - step):
                    try:
                        pair.append(fire(item, value))
                    except Exception as error:      # a run that fails at a larger step leaves the others
                        pair.append(None)
                        failed.append((fraction, error))
                (self._probes[item.name] if larger else runs).append((fraction, *pair))
            if larger:
                break
            found = self._settle(item, self._traces()).values()
            if any(np.any(rough) for _, _, _, rough, _ in found):
                continue
            # A number that moves only by whole steps, as the instant of a kept point, is left exactly
            # as it was by small steps: a larger one shows whether it moves.
            if not any(still for *_, still in found):
                break
            larger = True
        if all(up is None or down is None for _, up, down in runs):
            fraction, error = failed[0]
            raise StudyError(f"Every run with {item.name!r} changed failed. With {fraction:g} of it more or "
                             f"less: {type(error).__name__}: {error}") from error
        if failed:
            fraction, error = failed[0]
            warnings.warn(f"A run with {item.name!r} changed by {fraction:g} of it failed, and the derivatives "
                          f"come from the other steps: {type(error).__name__}: {error}", stacklevel=3)

    def _traces(self):
        """The results that are traces: one row for each kept instant, in every run."""
        nominal = self._nominal_run
        runs = [run for found in self._runs.values() for _, *pair in found for run in pair if run is not None]
        return {name for name in nominal.values
                if len(nominal.time) > 1 and nominal.follows(name) and all(run.follows(name) for run in runs
                                                                            if name in run.values)}

    def _scale(self, name):
        value = self._nominal_run.values[name]
        return float(np.max(np.abs(value), initial=0.0))

    def _settle(self, item, traces):
        """For each result: the slope, how well two steps agree on it, where it jumps, where it is rough,
        and for a number, whether every step left it exactly as it was.

        The two neighbouring steps that agree best are taken, and of these the one that agrees
        better with its other neighbour.
        """
        nominal = self._nominal_run
        runs = sorted(self._runs[item.name], key=lambda line: -line[0])
        found = {}
        for name in nominal.values:
            trace = name in traces

            def slopes(lines):
                none = np.full(nominal.values[name].shape, np.nan)
                return np.array([none] + [none if up is None or down is None else
                                          (up.at(name, nominal, trace) - down.at(name, nominal, trace))
                                          / (2 * fraction * abs(item.nominal)) for fraction, up, down in lines])[1:]

            column = slopes(runs)
            missing = np.all(np.isnan(column), axis=0) & trace
            gaps = np.abs(np.diff(column, axis=0))
            gaps = np.where(np.isnan(gaps), math.inf, gaps)
            pair = np.argmin(gaps, axis=0)
            edge = np.full((1, *gaps.shape[1:]), math.inf)
            larger = np.take_along_axis(np.concatenate([edge, gaps]), pair[None], 0)[0]
            smaller = np.take_along_axis(np.concatenate([gaps, edge])[1:], pair[None], 0)[0] if len(gaps) > 1 \
                else np.full(pair.shape, math.inf)
            pick = np.where(larger < smaller, pair, pair + 1)
            slope = np.take_along_axis(column, pick[None], 0)[0]
            error = np.take_along_axis(gaps, pair[None], 0)[0]
            nothing = _NOTHING * (self._scale(name) or 1.0) / abs(item.nominal)
            # Left exactly as it was by one step and moved by another: it moves by whole steps.
            larger = np.concatenate([column, slopes(self._probes[item.name])])
            whole = np.any(column == 0, axis=0) & np.any(np.abs(np.nan_to_num(larger)) >= nothing, axis=0)
            jumps = ((error > _JUMPS * np.maximum(np.abs(slope), nothing)) | whole) & ~missing
            rough = (error > _AGREE * np.abs(slope)) & (np.abs(slope) >= nothing) & ~jumps & ~missing
            still = slope.ndim == 0 and bool(np.all(column[~np.isnan(column)] == 0)) and not np.all(np.isnan(column))
            slope = np.where(jumps | missing, np.nan, slope)
            if slope.ndim == 0:
                slope, error, jumps, rough = float(slope), float(error), bool(jumps), bool(rough)
            found[name] = slope, error, jumps, rough, still
        return found

    # ------------------------------------------------------------------
    # What it gives
    # ------------------------------------------------------------------
    def __getitem__(self, key):
        try:
            result, name = key
            return self._derivatives[result, name]
        except (TypeError, ValueError, KeyError):
            raise KeyError(f"Ask for effects[result, input], with a result of {sorted(self.nominal)} and an input "
                           f"of {self.inputs}.") from None

    def jumps(self, result, name):
        """The instants at which a trace jumps with the input, or for a number, whether it does."""
        found = self._jumps[result, name]
        if result in self._traced:
            return self.time[np.any(np.reshape(found, (len(self.time), -1)), axis=1)]
        return np.argwhere(found) if np.ndim(found) else found

    def change(self, result, name):
        """By how much of itself the result changes for 1 % of the input, and where.

        The change is in % of the size of the result: a result of -10 that goes to -10.1
        changes by -1 %. For an array or a trace it is the largest change of any part,
        measured against its largest value, with the instant of a trace and the place in an
        array. NaN where all of it jumps.
        """
        slope = np.asarray(self[result, name], dtype=float)
        scale = self._scale(result)
        per = slope * self._nominals[name] / 100.0
        where = None
        if per.ndim:
            if not per.size or np.all(np.isnan(per)):
                return math.nan, None
            index = np.unravel_index(int(np.nanargmax(np.abs(per))), per.shape)
            per = float(per[index])
            where = (float(self.time[index[0]]), index[1:]) if result in self._traced else (None, index)
        return (100.0 * float(per) / scale if scale else float(per)), where

    def __str__(self):
        cells = {(result, name): self.change(result, name) for result in self.nominal for name in self.inputs}

        def size(value):
            return 0.0 if math.isnan(value) else abs(value)

        columns = sorted(self.inputs, key=lambda name: -max(size(cells[r, name][0]) for r in self.nominal))
        rows = sorted(self.nominal, key=lambda r: -max(size(cells[r, name][0]) for name in self.inputs))
        labels = {r: r if np.ndim(self.nominal[r]) == 0 else f"{r} (largest)" for r in rows}
        plain = [r for r in rows if not self._scale(r)]
        jumped = False

        def text(result, name):
            nonlocal jumped
            value = cells[result, name][0]
            where = self.jumps(result, name)
            if result in self._traced and len(where):
                jumped = True
                return f"jumps at {where[0]:.4g} s"
            if math.isnan(value) or (np.ndim(where) and len(where)):
                jumped = True
                return "jumps"
            if abs(value) < 1e-6:          # what a run gives to its last digits
                value = 0.0
            mark = "~" if np.any(self._rough[result, name]) else ""
            return f"{mark}{value:+.3g}" if result in plain else f"{mark}{value:+.3g} %"

        def place(where):
            instant, index = where
            parts = ([f"{instant:.4g} s"] if instant is not None else []) + (
                [f"[{', '.join(str(int(i)) for i in index)}]"] if len(index) else [])
            return "  at " + ", ".join(parts) if parts else ""

        width = max(len(label) for label in labels.values())
        texts = {(r, name): text(r, name) for r in rows for name in columns}
        wide = [max(len(name), 10, *(len(texts[r, name]) for r in rows)) for name in columns]
        lines = ["Change of each result for +1 % of each input, by its derivative", "",
                 " " * width + "".join(f"  {name:>{w}}" for name, w in zip(columns, wide))]
        for r in rows:
            line = f"{labels[r]:<{width}}" + "".join(f"  {texts[r, name]:>{w}}" for name, w in zip(columns, wide))
            if np.ndim(self.nominal[r]) and not any(texts[r, name].startswith("jumps") for name in columns):
                largest = max(columns, key=lambda name: size(cells[r, name][0]))
                if cells[r, largest][1] is not None:
                    line += place(cells[r, largest][1])
            lines.append(line)
        if plain:
            lines += ["", "Results that are 0 change by the number given, in their own units."]
        if any(np.any(rough) for rough in self._rough.values()):
            lines += ["", f"~: steps of several sizes agree only to a tenth of the change or better, and not to "
                          f"{_AGREE:g} of it: the result is not quite smooth in the input."]
        if jumped:
            lines += ["", '"jumps": the result does not change smoothly with the input, as where an event moves '
                          "past a kept point, or comes or goes, or it moves only by whole steps."]
        return "\n".join(lines)
