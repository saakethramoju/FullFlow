"""A Map reads its tables where they lie, and reads another group of its file when its group State names one."""

import itertools

import h5py
import numpy as np
import pytest

from fullflow import Component, Map, Network, State, SteadyState, Transient
from fullflow.Engine import runtime
from fullflow.Exceptions import MapLoadError


@pytest.fixture(params=["python", "compiled"])
def route(request, monkeypatch):
    if request.param == "compiled":
        pytest.importorskip("llvmlite")
    else:
        monkeypatch.setattr(runtime, "COMPILED", False)
    return request.param


def tables(count, points, scale, outputs=("p", "q"), log=False):
    """Axes and outputs of a map with ``count`` inputs."""
    names = [f"u{k}" for k in range(count)]
    axes = {name: (np.geomspace(0.1, 10.0, points + k) if log and k == 0 else np.linspace(0.0, 1.0, points + k))
            for k, name in enumerate(names)}
    grid = np.meshgrid(*[np.linspace(0.0, 1.0, len(axis)) for axis in axes.values()], indexing="ij")
    made = {}
    for j, name in enumerate(outputs):
        made[name] = scale * (sum(np.sin((1.0 + 0.3 * j + 0.2 * k) * g + k) for k, g in enumerate(grid)) + 2.0 * count)
    return names, axes, made


def write(path, groups):
    """A map file with one group for each (name, axes, outputs, log axis or None)."""
    import json

    with h5py.File(path, "w") as file:
        for name, axes, outputs, log in groups:
            group = file.create_group(name)
            group.attrs["axis_order"] = json.dumps(list(axes))
            for axis, values in axes.items():
                dataset = group.create_dataset(f"axes/{axis}", data=values)
                if axis == log:
                    dataset.attrs["spacing"] = "log"
            for output, values in outputs.items():
                group.create_dataset(f"outputs/{output}", data=values)


class Driven(Component):
    """Inputs that move with x, and y that follows the sum of a Map's outputs."""

    def __init__(self, name, network, x, y, p, q, u0, u1, u2, x_dot=None, y_dot=None):
        self.setup()

    def evaluate_states(self):
        x = self.x.value
        self.u0.value = 0.5 + 0.45 * np.sin(1.0 * x)
        self.u1.value = 0.5 + 0.45 * np.sin(1.37 * x + 1.0)
        self.u2.value = 0.5 + 0.45 * np.sin(1.74 * x + 2.0)
        self.x_dot.value = 1.0
        self.y_dot.value = self.p.value + self.q.value - 0.1 * self.y.value

    @property
    def dynamics(self):
        return [(self.x, self.x_dot), (self.y, self.y_dot)]


def model(path, group):
    """A network whose Map reads ``group``: the name of one, or a State that holds it."""
    network = Network("Driven")
    u = [State(0.5), State(0.5), State(0.5)]
    table = Map.from_hdf5("Table", network, filename=path, group=group,
                          inputs={"u0": u[0], "u1": u[1], "u2": u[2]})
    y = State(0.0)
    Driven("Driven", network, x=State(0.0), y=y, p=table.p, q=table.q, u0=u[0], u1=u[1], u2=u[2])
    network.track("y", y)
    return network, table, y


@pytest.fixture
def file(tmp_path):
    path = str(tmp_path / "maps.h5")
    names, axes, first = tables(3, 9, 1.0)
    _, _, second = tables(3, 9, 2.5)
    _, wider, third = tables(3, 12, 0.7)
    _, _, other = tables(3, 9, 1.0, outputs=("p", "r"))
    write(path, [("nominal", axes, first, None), ("warm", axes, second, None), ("7", axes, second, None),
                 ("finer", wider, third, None), ("other", axes, other, None)])
    return path


# ---- Interpolation ------------------------------------------------------------------------

@pytest.mark.parametrize("count", [1, 2, 3, 4, 5])
@pytest.mark.parametrize("log", [False, True])
def test_a_map_gives_what_scipy_gives(count, log):
    """To the last bit with three inputs or more, where SciPy did the work before; one and two
    inputs have had formulas of their own, which agree with SciPy to rounding."""
    from scipy.interpolate import RegularGridInterpolator

    names, axes, outputs = tables(count, 5, 1.0, log=log)
    network = Network("One")
    inputs = {name: State(0.5) for name in names}
    table = Map("Table", network, inputs=inputs,
                axes={name: ({"values": axis, "spacing": "log"} if log and name == "u0" else axis)
                      for name, axis in axes.items()},
                outputs=outputs, extrapolate=True)
    grid = [np.log(axis) if log and name == "u0" else axis for name, axis in axes.items()]
    reference = RegularGridInterpolator(grid, np.stack(list(outputs.values()), axis=-1),
                                        bounds_error=False, fill_value=None)
    rng = np.random.default_rng(count)
    points = [rng.uniform(-0.2, 1.2, count) for _ in range(40)]
    # On grid points, on the edges, and outside the table.
    points += [np.array([axis[2] for axis in axes.values()]), np.array([axis[0] for axis in axes.values()]),
               np.array([axis[-1] for axis in axes.values()])]
    for point in points:
        point = np.array(point, dtype=float)
        if log:
            point[0] = abs(point[0]) * 5.0 + 0.05 if point[0] not in axes["u0"] else point[0]
        for state, value in zip(inputs.values(), point):
            state.value = float(value)
        table.evaluate_states()
        where = point.copy()
        if log:
            where[0] = np.log(where[0])
        expected = np.asarray(reference(where), dtype=float).reshape(-1)
        found = np.array([table.p.value, table.q.value])
        if count > 2:
            assert found.tobytes() == expected.tobytes(), (count, point)
        else:
            assert found == pytest.approx(expected, rel=1e-13, abs=1e-13), (count, point)


def test_the_scipy_interpolators_are_made_when_asked_for():
    names, axes, outputs = tables(2, 5, 1.0)
    table = Map("Table", Network("One"), inputs={name: State(0.5) for name in names}, axes=axes, outputs=outputs)
    assert table._interpolators is None
    assert float(table.interpolators["p"]([0.3, 0.6])[0]) == pytest.approx(
        np.asarray(table._interpolate((0.3, 0.6)))[0], rel=1e-12)
    assert set(table.interpolators) == {"p", "q"}


# ---- Groups -------------------------------------------------------------------------------

def test_a_plain_group_name_is_read_once_as_before(route, file):
    network, table, y = model(file, "nominal")
    first = Transient(network).solve(dt=0.01, t_final=2.0, history="tracked")["tracked"]["y"]["values"]
    assert "_group_maps" not in network.__dict__ and table._group == "nominal"
    assert np.isfinite(first).all() and first[-1] != 0.0


def test_a_map_reads_the_group_its_state_names_when_a_solve_starts(route, file):
    expected = {}
    for name in ("nominal", "warm", "finer"):
        network, table, y = model(file, name)
        expected[name] = Transient(network).solve(dt=0.01, t_final=2.0, history="tracked")["tracked"]["y"]["values"]
    assert not np.array_equal(expected["nominal"], expected["warm"])

    group = State("nominal")
    network, table, y = model(file, group)
    solver = Transient(network)
    start = network.snapshot()
    for name in ("nominal", "warm", "nominal", "finer", "warm"):
        network.restore(start)
        assert group.value == "nominal"
        group.value = name
        found = solver.solve(dt=0.01, t_final=2.0, history="minimal", store={"group": group, "y": "trace"})
        assert found["group"] == name and table._group == name
        assert np.array_equal(found["y"], expected[name]), name
    # A whole number names the group written with its digits.
    network.restore(start)
    group.value = 7
    assert np.array_equal(solver.solve(dt=0.01, t_final=2.0, history="tracked")["tracked"]["y"]["values"],
                          expected["warm"])


def test_another_group_of_the_same_shape_makes_no_code_again(file):
    pytest.importorskip("llvmlite")
    group = State("nominal")
    network, table, y = model(file, group)
    solver = Transient(network)
    start = network.snapshot()
    solver.solve(dt=0.01, t_final=1.0, history="tracked")
    cache = solver._cache()
    compiled, loop = cache._compiled_transient[1], cache._plain_steps[1]
    assert compiled is not None and loop is not None
    for name in ("warm", "nominal", "warm"):
        network.restore(start)
        group.value = name
        solver.solve(dt=0.01, t_final=1.0, history="tracked")
        assert cache._compiled_transient[1] is compiled and cache._plain_steps[1] is loop, name
    # A group laid out on other axes needs new code, and gets it.
    network.restore(start)
    group.value = "finer"
    solver.solve(dt=0.01, t_final=1.0, history="tracked")
    assert solver._cache()._compiled_transient[1] is not compiled


def test_initialize_and_steady_solves_follow_the_group_too(file):
    group = State("nominal")
    network, table, y = model(file, group)
    solver = Transient(network)
    group.value = "warm"
    solver.initialize()
    assert table._group == "warm"
    group.value = "nominal"
    SteadyState(network).solve(static=True)
    assert table._group == "nominal"


@pytest.mark.parametrize("name, message", [
    ("missing", "could not find HDF5 map group"),
    ("other", "has the outputs"),
    (1.5, "given by its name"),
])
def test_a_group_that_does_not_fit_stops_the_solve(file, name, message):
    group = State("nominal")
    network, table, y = model(file, group)
    solver = Transient(network)
    solver.solve(dt=0.01, t_final=0.1)
    group.value = name
    with pytest.raises(MapLoadError, match=message):
        solver.solve(dt=0.01, t_final=0.2)
    # The Map still holds the tables of the last group that fitted.
    assert table._group == "nominal"


# ---- Tables of a custom component ------------------------------------------------------

class Reads(Component):
    """dx/dt = 1, and y read from a table the component holds as a plain array."""

    def __init__(self, name, network, x, points, x_dot=None, y=None):
        self._grid = np.linspace(0.0, 1.0, int(points))
        self._table = np.sin(np.linspace(0.0, 3.0, int(points)))
        self.setup()

    def evaluate_states(self):
        self.y.value = float(np.interp(0.5 + 0.4 * np.sin(self.x.value), self._grid, self._table))
        self.x_dot.value = 1.0

    @property
    def dynamics(self):
        return [(self.x, self.x_dot)]


@pytest.mark.parametrize("copied", [1 << 30, 1024])
def test_a_table_a_component_holds_is_seen_when_it_is_changed_in_place(route, copied, monkeypatch):
    """Whether the code compares the table with a copy, or, beyond a size, with a hash of it."""
    if route == "compiled":
        from fullflow.Engine.compiler import context

        monkeypatch.setattr(context, "_COPIED_BYTES", copied)

    def last(solver):
        return float(solver.solve(dt=0.01, t_final=1.0, history="tracked")["tracked"]["y"]["values"][-1])

    network = Network("Reads")
    part = Reads("Reads", network, x=State(0.0), points=2000)
    network.track("y", part.y)
    solver = Transient(network)
    start = network.snapshot()
    first = last(solver)
    network.restore(start)
    assert last(solver) == first
    network.restore(start)
    part._table[:] *= 2.0
    assert last(solver) == pytest.approx(2.0 * first, rel=1e-12)
    # A restore puts the table back as it was at the snapshot.
    network.restore(start)
    assert last(solver) == first
