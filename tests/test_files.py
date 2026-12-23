"""The file of a tracked history holds the same tracks whether they are written from columns or from rows."""

import math

import h5py
import numpy as np
import pytest

pytest.importorskip("llvmlite")

from fullflow import Component, Network, Sequence, State, StateArray, Transient
from fullflow.Exports import HDF5


class Tank(Component):
    """A level that drains through a valve; it tracks numbers of every kind, and a name where ``named``."""

    named = False

    def __init__(self, name, network, level, opening, levels, level_dot=None, flow=None, both=None, full=None,
                 count=None, label=None):
        self.setup()

    def evaluate_states(self):
        level = self.level.value
        flow = self.opening.value * math.sqrt(max(level, 0.0))
        self.level_dot.value = -flow
        self.flow.value = np.float64(flow)
        self.both.value = np.array([level, flow])
        self.full.value = level > 0.5
        self.count.value = int(10.0 * level)
        if self.named:
            self.label.value = "high" if level > 0.5 else "low"
        self.levels.value = np.array([[level, 2.0 * level], [flow, -flow]])

    @property
    def dynamics(self):
        return [(self.level, self.level_dot)]


def valve(t, level, opening):
    if level < 0.3:
        return 0.2
    return opening


def tank(event, named=False):
    network = Network("Tank")
    level, opening = State(1.0), State(1.0)
    if event:
        Sequence("Valve", network, target=opening, inputs=[level, opening], event=True, function=valve)
    else:
        Sequence("Valve", network, target=opening, times=[0.0, 0.5], values=[1.0, 0.4])
    part = Tank("Tank", network, level=level, opening=opening, levels=State(np.zeros((2, 2))), label=State("none"))
    part.named = named
    network.track("level", level)
    network.track("flow", part.flow)
    network.track("both", part.both)
    network.track("levels", part.levels)
    network.track("full", part.full)
    network.track("count", part.count)
    if named:
        network.track("label", part.label)
    return network


def walk(group, path=""):
    for key in group:
        item = group[key]
        yield path + "/" + key, item
        if isinstance(item, h5py.Group):
            yield from walk(item, path + "/" + key)


def same_attributes(first, second):
    one = {key: value for key, value in first.attrs.items() if "utc" not in key}
    two = {key: value for key, value in second.attrs.items() if "utc" not in key}
    if one.keys() != two.keys():
        return False
    for key in one:
        a, b = np.asarray(one[key]), np.asarray(two[key])
        if not (np.array_equal(a, b, equal_nan=True) if a.dtype.kind in "fiub" else np.array_equal(a, b)):
            return False
    return True


def same_files(first, second):
    """Every group, dataset and attribute but the times the files were written at."""
    with h5py.File(first) as one, h5py.File(second) as two:
        a, b = dict(walk(one)), dict(walk(two))
        assert list(a) == list(b)
        for name, item in a.items():
            other = b[name]
            assert type(item) is type(other) and same_attributes(item, other), name
            if isinstance(item, h5py.Dataset) and "metadata" not in name:
                assert item.shape == other.shape and item.dtype == other.dtype, name
                x, y = item[()], other[()]
                if item.dtype.kind in "fiub":
                    assert np.array_equal(x, y, equal_nan=True), name
                else:
                    assert np.array_equal(np.asarray(x, dtype=object), np.asarray(y, dtype=object)), name
    return True


@pytest.mark.parametrize("event", [False, True])
def test_tracks_written_from_columns_are_the_tracks_written_from_rows(event, tmp_path, monkeypatch):
    used = []
    original = HDF5.track_columns

    def columns(records, times):
        found = original(records, times)
        used.append(None if found is None else sorted(found))
        return found

    monkeypatch.setattr(HDF5, "track_columns", columns)
    solver = Transient(tank(event))
    result = solver.solve(dt=0.01, t_final=1.2, history="tracked", verbose=False, filename=str(tmp_path / "columns"))
    # The steps were taken by compiled code, and kept a column at a time: floats, NumPy's
    # floats, arrays of one and of two dimensions, a truth value and a whole number.
    assert solver._cache().__dict__.get("_plain_steps")[1] is not None
    assert used == [["both", "count", "flow", "full", "level", "levels"]]
    monkeypatch.setattr(HDF5, "track_columns", lambda records, times: None)
    solver.save(str(tmp_path / "rows"))
    assert same_files(tmp_path / "columns.h5", tmp_path / "rows.h5")
    with h5py.File(tmp_path / "columns.h5") as file:
        tracks = file["Tank/transient/tracks"]
        assert np.array_equal(tracks["level"][()], np.asarray(result["tracked"]["level"]["values"], dtype=float))
        assert tracks["both"].shape == (len(result["time"]), 2) and tracks["levels"].shape[1:] == (2, 2)
        assert float(np.min(tracks["level"][()])) < 0.5 < float(np.max(tracks["level"][()]))


def test_a_track_that_is_a_name_is_written_from_its_rows(tmp_path, monkeypatch):
    used = []
    original = HDF5.track_columns
    monkeypatch.setattr(HDF5, "track_columns", lambda records, times: used.append(original(records, times)) or used[-1])
    solver = Transient(tank(False, named=True))
    solver.solve(dt=0.01, t_final=1.2, history="tracked", verbose=False, filename=str(tmp_path / "named"))
    assert used == [None]
    with h5py.File(tmp_path / "named.h5") as file:
        labels = file["Tank/transient/tracks/label"][()]
        assert labels[0] in (b"high", "high") and labels[-1] in (b"low", "low")


def test_steps_that_python_took_are_written_from_their_rows(tmp_path, monkeypatch):
    import fullflow.Solvers.transient.lane as lane

    used = []
    original = HDF5.track_columns
    monkeypatch.setattr(HDF5, "track_columns", lambda records, times: used.append(original(records, times)) or used[-1])
    monkeypatch.setattr(lane, "ENABLED", False)
    Transient(tank(False)).solve(dt=0.01, t_final=0.3, history="tracked", verbose=False,
                                  filename=str(tmp_path / "python"))
    assert used == [None]
    with h5py.File(tmp_path / "python.h5") as file:
        assert file["Tank/transient/tracks/level"].shape == (31,)


def test_complex_numbers_are_left_to_the_rows():
    from fullflow.Exports import HDF5

    # Numbers of one kind and one shape make one array.
    assert HDF5._stacked([1.0, 2.0, 3.5]).dtype == float
    assert HDF5._stacked([np.arange(3), np.arange(3) + 0.5]).shape == (2, 3)
    assert HDF5._stacked(np.arange(4.0)).shape == (4,)
    # A complex number is written as the rows always wrote it: as text.
    assert HDF5._stacked([1.0, 2.0 + 1j, 3.0]) is None
    assert HDF5._stacked([np.array([1.0, 2.0]), np.array([1.0 + 1j, 2.0])]) is None
    assert HDF5._stacked(np.array([1.0 + 1j, 2.0])) is None
