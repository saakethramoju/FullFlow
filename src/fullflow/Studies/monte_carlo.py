"""Run a model many times with inputs that are drawn at random."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from functools import partial
from pathlib import Path
import json
import sys
import time
import warnings

import h5py
import numpy as np

from fullflow.Exceptions import FullFlowError
from fullflow.Exports.HDF5 import _initialize_file, _now, hdf5_path, safe_group_name, writing
from fullflow.Solvers.stored import RESERVED
from fullflow.System.State import State
from fullflow.System.StateArray import StateArray
from fullflow.plotting.studies import Study

_USES = ("factor", "offset", "absolute", "choice")
_SIMPLE = (float, int, bool, str)
# About how many seconds of runs a worker gets at a time.
_SHARE = 0.1


class StudyError(FullFlowError, RuntimeError):
    """A study is not set up right, or does not go with the one in its file."""


# ---------------------------------------------------------------------------
# What is drawn
# ---------------------------------------------------------------------------

class _Input:
    """One input of a study: its State, how a draw is used, and what it is drawn from."""

    def __init__(self, name, line):
        if not isinstance(name, str) or not name.strip():
            raise StudyError("The names of inputs must be texts that are not empty.")
        line = tuple(line) if isinstance(line, (tuple, list)) else ()
        if len(line) < 3 or not isinstance(line[0], State) or line[1] not in _USES:
            raise StudyError(f'{name!r} must be (State, use, distribution, numbers...) or (State, "choice", values), '
                             f'with one of {", ".join(_USES)} as the use.')
        self.name, self.state, self.use = name, line[0], line[1]
        if self.state._expr is not None:
            raise StudyError(f"{name!r} follows an expression, so it cannot be given a value. Draw what it reads.")
        self.nominal = self.state._value
        if type(self.nominal) not in _SIMPLE:
            raise StudyError(f"{name!r} must be a State that holds one number or a text, and not {self.nominal!r}.")
        if self.use == "choice":
            self.source = _plain(line[2]) if len(line) == 3 and isinstance(line[2], (list, tuple, np.ndarray)) else []
            if not self.source or any(type(value) not in _SIMPLE for value in self.source):
                raise StudyError(f"{name!r} needs a list of numbers or texts to choose from.")
        else:
            self.source = _plain(line[2:])
            if isinstance(self.nominal, (str, bool)):
                raise StudyError(f"{name!r} does not hold a number. Use \"choice\" for it.")

    def draw(self, seed, count):
        """The value of each run. The first keeps what the State holds.

        Every input has random numbers of its own, one after the other. So the value of a run
        does not change with the number of runs, or when another input is added.
        """
        random = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=tuple(self.name.encode())))
        if self.use == "choice":
            chosen = random.integers(0, len(self.source), count - 1)
            return [self.nominal, *(self.source[i] for i in chosen)]
        distribution, *numbers = self.source
        try:
            drawn = np.asarray(getattr(random, distribution)(*numbers, size=count - 1))
            if drawn.shape != (count - 1,) or drawn.dtype.kind not in "iuf" or not np.isfinite(drawn).all():
                raise ValueError("it does not give one number for each run")
        except (AttributeError, TypeError, ValueError) as error:
            raise StudyError(f"{self.name!r} cannot be drawn from {distribution!r} with {numbers}: {error}. Use a "
                             "distribution of numpy.random.Generator, such as normal or uniform, and its "
                             "numbers.") from error
        if self.use == "factor":
            drawn = self.nominal * drawn
        elif self.use == "offset":
            drawn = self.nominal + drawn
        return [self.nominal, *drawn.tolist()]

    def described(self):
        return {"use": self.use, "from": self.source, "nominal": self.nominal}


def _plain(values):
    return [value.item() if isinstance(value, np.generic) else value for value in values]


# ---------------------------------------------------------------------------
# One run
# ---------------------------------------------------------------------------

def _kept(result) -> dict:
    """The numbers of a run by name, from what a solve returned with ``history="minimal"``."""
    found = {}

    def add(name, value, group):
        if isinstance(value, Mapping):
            for key, item in value.items():
                add(str(key), item, name)
            return
        array = np.asarray(value)
        if array.dtype.kind not in "biufU":
            raise StudyError(f"run() returned {type(value).__name__} for {name!r}. A study keeps numbers, arrays of "
                             'numbers and texts. Solve with history="minimal" and name them in store.')
        if name in found:
            name = f"{group}/{name}"
        found[name] = str(value) if array.dtype.kind == "U" and array.ndim == 0 else array.astype(
            float if array.dtype.kind != "U" else object)

    if not isinstance(result, Mapping) or "components" in result:
        raise StudyError('run() has to return what a solve returns with history="minimal", or a dictionary of numbers.')
    for name, value in result.items():
        if name not in RESERVED or name == "time":
            add(str(name), value, None)
    if not found:
        raise StudyError("run() returned nothing to keep. Name what to keep in store.")
    return found


class _Stand:
    """The model of this process, set up again before each run."""

    def __init__(self, run, places=None, held=None):
        from fullflow.Engine import workers

        self.run = run
        self.start = workers.Start(run)
        self.networks = self.start.networks
        if held is not None:
            self.start.put(held)
        self.held = self.start.read()
        self.snapshots = [(network, network.snapshot()) for network in self.networks]
        self.drawn = [] if places is None else [self._state(place) for place in places]

    def place(self, item):
        """Where another process finds the State of an input: its number in the model, or its name in a file."""
        for number, state in enumerate(self.start.states):
            if state is item.state:
                return number
        for module_name, module in list(sys.modules.items()):
            for name, value in list(getattr(module, "__dict__", {}).items()):
                if value is item.state:
                    return module_name, name
                if type(value) is StateArray:
                    for number, state in enumerate(value._flat_members):
                        if state is item.state:
                            return module_name, name, number
        raise StudyError(f"{item.name!r} is a State that run() does not reach. It has to be a part of the Network "
                         "or a variable at the top of a file.")

    def _state(self, place):
        if isinstance(place, int):
            return self.start.states[place]
        found = getattr(sys.modules[place[0]], place[1])
        return found if len(place) == 2 else found._flat_members[place[2]]

    def reset(self):
        for network, snapshot in self.snapshots:
            network.restore(snapshot)

    def fire(self, values):
        self.reset()
        for state, value in zip(self.drawn, values):
            state.value = value
        return _kept(self.run())


_stands = {}


def _fire(run, places, held, values):
    """One run in a worker, which sets up its model at the first."""
    if not _stands:
        _stands[0] = _Stand(run, places, held)
    return _stands[0].fire(values)


def _stops(error) -> bool:
    from fullflow.Engine.workers import WorkerError

    return isinstance(error, (StudyError, WorkerError))


# ---------------------------------------------------------------------------
# The file
# ---------------------------------------------------------------------------

class _File:
    """The study in its file, or in memory where there is none, with one row for each run."""

    def __init__(self, path, group):
        self.path, self.group = path, group
        # Held by HDF5 itself, and not by a Python object that may be gone before the file when Python ends.
        self.memory = None if path is not None else h5py.File(
            f"study-{id(self)}-{time.monotonic_ns()}", "w", driver="core", backing_store=False)
        self.waiting = {}

    def open(self, wait=10.0):
        return writing(self.path, wait) if self.memory is None else _Open(self.memory)

    def begin(self, about, inputs, first, overwrite):
        """Set the file up, or go on with what is there. Returns the runs that are done."""
        count = len(next(iter(inputs.values())))
        with self.open() as file:
            if self.group in file and overwrite:
                del file[self.group]
            if self.group not in file:
                if self.memory is None:
                    _initialize_file(file)
                study = file.create_group(self.group)
                study.attrs.update(kind="study", created_utc=_now(), study=json.dumps(about))
                for part in ("inputs", "outputs"):
                    study.create_group(part, track_order=True)
                study.create_dataset("status/success", (count,), "?", maxshape=(None,))
                study.create_dataset("status/message", (count,), h5py.string_dtype(), maxshape=(None,))
                for name, values in inputs.items():
                    _column(study["inputs"], name, np.asarray(values[0]), count)[:] = values
                for name, value in first.items():
                    _column(study["outputs"], name, value, count)
                return np.zeros(count, dtype=bool)
            study = file[self.group]
            self._compare(study, about, first)
            done = study["status/success"][()]
            if len(done) < count:
                for part in study.values():
                    for data in part.values():
                        data.resize(count, axis=0)
                for data in study["inputs"].values():
                    data[:] = inputs[data.attrs["name"]]
                done = study["status/success"][()]
            return done

    def _compare(self, study, about, first):
        where = f"The study in group {self.group!r} of '{self.path}'"
        from fullflow.Engine.workers import agree

        remedy = "Use overwrite=True to make it again, or another filename or group."
        if study.attrs.get("kind") != "study":
            raise StudyError(f"Group {self.group!r} of '{self.path}' is not a study. Use another group.")
        if json.loads(study.attrs["study"]) != json.loads(json.dumps(about)):
            raise StudyError(f"{where} has other inputs or another seed. {remedy}")
        kept = {data.attrs["name"]: data for data in study["outputs"].values()}
        if set(kept) != set(first):
            raise StudyError(f"{where} keeps other outputs. {remedy}")
        if study["status/success"][0]:
            for name, value in first.items():
                before = kept[name].asstr()[0] if isinstance(value, str) else kept[name][0]
                if isinstance(value, np.ndarray) and value.ndim:
                    before = before[: len(value)]
                if not agree({name: before}, {name: value}):
                    raise StudyError(f"{where} is of another model: its first run, with nothing changed, has another "
                                     f"{name!r}. {remedy}")

    def put(self, run, result, error):
        self.waiting[run] = result, error

    def write(self, wait=60.0):
        if not self.waiting:
            return
        runs = sorted(self.waiting)
        with self.open(wait) as file:
            study = file[self.group]
            rows = [self.waiting[run] for run in runs]
            for data in study["outputs"].values():
                _fill(data, runs, [None if result is None else result[data.attrs["name"]] for result, _ in rows])
            study["status/success"][runs] = [error is None for _, error in rows]
            study["status/message"][runs] = ["" if error is None else f"{type(error).__name__}: {error}"
                                             for _, error in rows]
        self.waiting = {}


class _Open:
    """A file that stays open."""

    def __init__(self, file):
        self.file = file

    def __enter__(self):
        return self.file

    def __exit__(self, *_):
        pass


def _column(group, name, value, count):
    """A dataset with a row for each run, that can grow with the runs and with the longest row."""
    text = value.dtype.kind in "OU" if isinstance(value, np.ndarray) else True
    shape = () if isinstance(value, str) else value.shape
    # One long trace to a chunk, so that a run is written without reading those beside it.
    chunks = (max(1, 1024 // max(1, int(np.prod(shape)))), *(max(1, size) for size in shape))
    data = group.create_dataset(
        safe_group_name(name), (count, *shape), h5py.string_dtype() if text else float,
        maxshape=(None, *(None for _ in shape[:1]), *shape[1:]), fillvalue=None if text else np.nan, chunks=chunks)
    data.attrs["name"] = name
    return data


def _fill(data, runs, values):
    """Write the rows of ``runs``. A row that is shorter than the longest ends in gaps, and one that failed is all gaps."""
    given = [value for value in values if value is not None]
    if data.ndim > 1 and given:
        longest = max(len(value) for value in given)
        if longest > data.shape[1]:
            data.resize(longest, axis=1)
    if h5py.check_string_dtype(data.dtype):
        rows = np.full((len(runs), *data.shape[1:]), "", dtype=object)
    else:
        rows = np.full((len(runs), *data.shape[1:]), np.nan)
    for row, value in enumerate(values):
        if value is not None:
            rows[(row, slice(len(value))) if data.ndim > 1 else row] = value
    data[runs] = rows


# ---------------------------------------------------------------------------
# The study
# ---------------------------------------------------------------------------

class MonteCarlo(Study):
    """Run a model many times, each time with other values of its uncertain inputs.

    ``inputs`` gives each input a name and a line: a State, how the draw is used (``"factor"``,
    ``"offset"`` or ``"absolute"``), a distribution of ``numpy.random.Generator`` and its
    numbers; or a State, ``"choice"`` and a list of values. ``run`` is a function that solves
    ``network`` and returns the result of a solve with ``history="minimal"``.

    The first of the ``samples`` runs has nothing changed. Every run starts from what ``network``
    holds now. ``workers`` is how many runs are made at the same time, each in a process of its
    own. With a ``filename``, runs are written as they finish, and a study that was stopped, or
    is asked for more samples, goes on.
    """

    def __init__(self, network, inputs: Mapping, run: Callable, samples: int, *, seed: int = 0, workers: int = 1,
                 filename: str | Path | None = None, group: str = "study", overwrite: bool = False) -> None:
        from fullflow.Engine import workers as together

        samples, workers = int(samples), int(workers)
        if samples < 1 or workers < 1:
            raise ValueError("samples and workers must be 1 or more.")
        together.refuse_in_a_worker(workers)
        if not inputs:
            raise StudyError("A study needs one input or more.")
        inputs = [_Input(name, line) for name, line in inputs.items()]
        stand = _Stand(run)
        if network not in stand.networks:
            raise StudyError(f"run() does not use the Network {network.name!r}.")
        places = [stand.place(item) for item in inputs]
        if len(set(places)) < len(places):
            raise StudyError("Two inputs are the same State.")
        stand.drawn = [item.state for item in inputs]
        drawn = {item.name: item.draw(seed, samples) for item in inputs}
        values = list(zip(*drawn.values()))

        try:
            first = stand.fire(values[0])
            path = None if filename is None else hdf5_path(filename)
            file = _File(path, "/".join(safe_group_name(part) for part in group.split("/") if part) or "study")
            about = {"network": network.name, "seed": seed, "inputs": {item.name: item.described() for item in inputs}}
            done = file.begin(about, drawn, first, overwrite)
            file.put(0, first, None)
            left = [number for number in range(1, samples) if not done[number]]
            try:
                self._make(stand, places, values, first, left, min(workers, len(left)), file)
            finally:
                file.write()
        finally:
            stand.reset()
            for item in inputs:
                item.state.value = item.nominal
        super().__init__(file.memory if path is None else path, file.group)
        if self.failed:
            number, message = next(iter(self.failed.items()))
            warnings.warn(f"{len(self.failed)} of {len(done)} runs failed. Run {number}: {message}", stacklevel=2)

    @staticmethod
    def _make(stand, places, values, first, left, workers, file):
        from fullflow.Engine import workers as together

        began = written = time.monotonic()
        made = 0

        def keep(number, result, error):
            nonlocal written, made
            if error is None and result.keys() != first.keys():
                error = StudyError(f"Run {number} returned {sorted(result)}, and the first run {sorted(first)}.")
            if error is not None and _stops(error):
                raise error
            file.put(number, result, error)
            made += 1
            if time.monotonic() - written >= 1.0:
                try:
                    file.write(wait=0.0)
                except OSError:             # somebody looks at the file: these runs are written with the next
                    pass
                written = time.monotonic()

        def handed_out():
            rest = left
            while rest:
                each = (time.monotonic() - began) * workers / made if made else _SHARE
                count = min(max(int(_SHARE / each), 1), max(len(rest) // (4 * workers), 1))
                numbers, rest = rest[:count], rest[count:]
                yield (numbers, [{"values": values[number]} for number in numbers], None,
                       ({"values": values[0]}, None, first))

        if workers <= 1:
            for number in left:
                (result, error), = together.call_all(stand.fire, [{"values": values[number]}], None, None, _stops)
                keep(number, result, error)
        else:
            function = partial(_fire, stand.run, places, stand.held)
            for numbers, results in together.run_jobs(function, handed_out(), workers, _stops):
                for number, (result, error) in zip(numbers, results):
                    keep(number, result, error)
