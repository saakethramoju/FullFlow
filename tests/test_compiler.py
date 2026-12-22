"""Compiled evaluation gives the Python values and exact derivatives."""

import math

import numpy as np
import pytest

pytest.importorskip("llvmlite")

from fullflow import Component, Map, Network, Sequence, State, StateArray, Transient

from compiled_check import compare


class Tank(Component):
    """A level that relaxes toward an inflow set by a map."""

    def __init__(self, name, network, level, inflow, level_dot=None):
        self.setup()

    def evaluate_states(self):
        self.level_dot.value = self.inflow.value - 0.5 * self.level.value

    @property
    def dynamics(self):
        return [(self.level, self.level_dot)]


def test_map_of_three_inputs_matches_python():
    network = Network("Three Input Map")
    level = State(0.3)
    speed = State(0.7)
    angle = State(0.2)
    x = np.linspace(0.0, 1.0, 5)
    y = np.linspace(0.0, 2.0, 4)
    z = np.linspace(-1.0, 1.0, 3)
    grid = np.meshgrid(x, y, z, indexing="ij")
    table = np.sin(grid[0] * 3.0) + grid[1] ** 2 * np.cos(grid[2]) + grid[0] * grid[2]
    flow = Map("Flow", network, inputs={"level": level, "speed": speed, "angle": angle},
               axes={"level": x, "speed": y, "angle": z}, outputs={"inflow": table})
    Tank("Tank", network, level=level, inflow=flow.inflow)
    found = compare(network, dt=0.05, t_final=0.2)
    assert found["python"] == {}
    assert found["residual"] <= 1e-15
    assert found["jacobian"] <= 1e-6


class Bottle(Component):
    """A pressure filled through a valve whose opening a Sequence sets."""

    def __init__(self, name, network, pressure, opening, pressure_dot=None):
        self.setup()

    def evaluate_states(self):
        self.pressure_dot.value = self.opening.value * (10.0 - self.pressure.value) - 0.1 * self.pressure.value

    @property
    def dynamics(self):
        return [(self.pressure, self.pressure_dot)]


def test_sequences_compile():
    network = Network("Sequenced Bottle")
    pressure = State(1.0)
    opening = State(0.0)
    Sequence("Valve", network, target=opening, times=[0.0, 0.1, 0.3], values=[0.0, 1.0, 0.5])
    Bottle("Bottle", network, pressure=pressure, opening=opening)
    found = compare(network, dt=0.05, t_final=0.4)
    assert found["python"] == {}
    assert found["residual"] <= 1e-15
    assert found["jacobian"] <= 1e-6


def test_feedback_sequence_compiles():
    network = Network("Feedback Bottle")
    pressure = State(1.0)
    opening = State(0.0)
    Sequence("Controller", network, target=opening, inputs=[pressure], continuous=True,
             function=lambda t, p: min(max(0.2 * (8.0 - p), 0.0), 1.0))
    Bottle("Bottle", network, pressure=pressure, opening=opening)
    found = compare(network, dt=0.05, t_final=0.3)
    assert found["python"] == {}
    assert found["residual"] <= 1e-15
    assert found["jacobian"] <= 1e-6


def first_root(a, b):
    """Bisection with a loop whose test depends on the inputs, and an else clause."""
    low, high = 0.0, a
    while high - low > b:
        middle = 0.5 * (low + high)
        if middle * middle > a:
            high = middle
        else:
            low = middle
        if middle * middle == a:
            break
    else:
        low = low + 1000.0
    return low


def norms(x, y):
    vectors = np.array([[x, y, 1.0], [y, 2.0 * x, x], [0.5, x * y, y]])
    return np.linalg.norm(vectors, axis=1) + np.linalg.norm(vectors, axis=0)


def crosses(x, y):
    a = np.array([[x, y, 1.0], [y, 2.0 * x, x]])
    return np.cross(a, np.array([0.5, x, y])).ravel()


def same(x, y):
    return 1.0 if np.array_equal(np.array([x, 2.0]), np.array([y, 2.0])) else 0.0


STATIONS = np.linspace(0.0, 3.0, 600).reshape(200, 3) ** 1.5 - 1.0


def stations(x, y):
    rows = STATIONS * x + y
    direction = np.array([x, 1.0, y])
    across = rows - np.outer(rows @ direction, direction)
    return np.concatenate([
        rows.sum(axis=0), rows.mean(axis=0), rows.max(axis=0), rows.min(axis=0),
        np.cross(rows, direction).sum(axis=0), np.cross(direction, rows)[7],
        [np.linalg.norm(across, axis=1).sum(), np.outer(rows[:, 0], direction).sum(axis=1).sum()],
        rows.sum(axis=1)[:5],
    ])


@pytest.mark.parametrize("function, inputs, shape", [
    (first_root, [(2.0, 1e-9), (16.0, 1e-3), (0.0, 1.0)], ()),
    (norms, [(1.5, -2.0), (0.0, 0.0)], (3,)),
    (crosses, [(1.5, -2.0)], (6,)),
    (same, [(1.0, 1.0), (1.0, 2.0)], ()),
    (stations, [(1.5, -2.0), (0.3, 0.7)], (25,)),
])
def test_functions_match_python(function, inputs, shape):
    from function_check import compiled

    call = compiled(function, len(inputs[0]), shape)
    for numbers in inputs:
        status, result = call(*numbers)
        assert status == 0
        np.testing.assert_array_equal(result, np.asarray(function(*numbers), dtype=float))


def routines(x, y):
    squares = np.array([x, y, 3.0]) ** 2
    return np.array([
        squares.sum(), x ** y, math.sin(x) + math.cos(x), math.exp(-x) * math.log(x + 2.0),
        math.atan2(y, x), math.tanh(x) - math.atan(y), math.pow(x, 1.5), x ** 3,
        math.copysign(x, -y) + (x + 7.5) % (y + 0.25) - (-x) % 3.0 + math.fmod(x, 0.7),
        # Nothing here depends on the inputs.
        2.0 ** 0.5 + math.sin(0.3) * math.exp(1.25) - math.atan2(1.0, 3.0) + 7.0 ** 2.5,
    ])


def test_math_is_what_python_gives():
    """Compiled code calls the routines Python calls, so the last digit is the same."""
    from function_check import compiled

    text = []
    call = compiled(routines, 2, (10,), text)
    for numbers in [(1.5, 0.7), (0.3, 2.9), (12.25, 1e-3), (1e-9, 1.0), (0.999999, 123.456)]:
        status, result = call(*numbers)
        assert status == 0
        np.testing.assert_array_equal(result, routines(*numbers))
    text = text[0]
    # The routines go by names an optimizer does not know, so it cannot swap one for another.
    assert "fullflow_sin" in text and "fullflow_pow" in text
    assert "@llvm.pow" not in text and "@llvm.sin" not in text and "@llvm.exp" not in text
    # Squares are products, and known numbers were worked out while the code was written.
    assert text.count("@\"fullflow_pow\"(") == 4      # x ** y, x ** 1.5, x ** 3 and the declaration
    assert "fullflow_atan2\"(double 0x" not in text and "fullflow_exp\"(double 0x" not in text


def test_changed_parameter_is_used():
    from fullflow import Transient
    from models import decay

    network, x = decay(x0=1.0, rate=2.0)
    rate = network.component_list[0].rate
    solver = Transient(network)
    solver.solve(dt=0.1, t_final=0.3)
    first = x.value
    rate.value = 4.0
    solver.solve(dt=0.1, t_final=0.6)
    # Backward Euler: each step divides by (1 + rate * dt).
    assert first == pytest.approx(1.0 / 1.2 ** 3, rel=1e-8)
    assert x.value == pytest.approx(first / 1.4 ** 3, rel=1e-8)


def stacked_solve(x, y):
    first = np.array([x, y, 1.0])
    second = np.array([2.0, x * y, -1.0])
    matrix = np.array([[4.0, x, 0.0, 0.0, 0.0, 1.0], [x, 5.0, 1.0, 0.0, 0.0, 0.0],
                       [0.0, 1.0, 6.0, y, 0.0, 0.0], [0.0, 0.0, y, 7.0, 1.0, 0.0],
                       [0.0, 0.0, 0.0, 1.0, 8.0, x], [1.0, 0.0, 0.0, 0.0, x, 9.0]])
    v, w = np.split(np.linalg.solve(matrix, np.r_[first - second, 3.0 * first]), 2)
    return np.concatenate([w, v])


def test_split_and_r_match_python():
    from function_check import compiled

    call = compiled(stacked_solve, 2, (6,))
    for numbers in [(0.5, -1.5), (2.0, 0.25)]:
        status, result = call(*numbers)
        assert status == 0
        np.testing.assert_allclose(result, stacked_solve(*numbers), rtol=1e-14, atol=1e-15)


def same_with_nan(x, y):
    a = np.array([x, np.nan, 2.0])
    b = np.array([y, np.nan, 2.0])
    return 1.0 if np.array_equal(a, b, equal_nan=True) else 0.0


def test_array_equal_with_nan():
    from function_check import compiled

    call = compiled(same_with_nan, 2)
    for numbers in [(1.0, 1.0), (1.0, 2.0), (np.nan, np.nan), (np.nan, 1.0)]:
        assert call(*numbers) == (0, same_with_nan(*numbers))


def largest_change(x, y):
    previous = np.array([x, 1.0, y])
    current = np.array([y, 1.0 + x, 2.0])
    with np.errstate(invalid="ignore", divide="ignore"):
        delta = np.abs(current - previous) / np.maximum(np.abs(current), 1.0)
    return float(np.max(np.where(np.isfinite(delta), delta, np.inf), initial=0.0))


def test_max_with_initial():
    from function_check import compiled

    call = compiled(largest_change, 2)
    for numbers in [(1.0, 1.0), (0.5, -2.0), (np.inf, 1.0)]:
        assert call(*numbers) == (0, largest_change(*numbers))


class Air(Component):
    """Sets a speed from the level, and a drag from a factor another component sets."""

    def __init__(self, name, network, level, factor, speed=None, drag=None):
        self.setup()

    def evaluate_states(self):
        self.speed.value = 2.0 * self.level.value + 0.1
        self.drag.value = self.factor.value * self.speed.value ** 2


class Table(Component):
    """A factor that depends on the speed."""

    def __init__(self, name, network, speed, factor=None):
        self.setup()

    def evaluate_states(self):
        self.factor.value = 0.3 + 0.05 * math.sin(self.speed.value)


class Falling(Component):
    def __init__(self, name, network, level, drag, level_dot=None):
        self.setup()

    def evaluate_states(self):
        self.level_dot.value = -self.drag.value - 0.2 * self.level.value

    @property
    def dynamics(self):
        return [(self.level, self.level_dot)]


def test_components_that_read_each_other_compile():
    network = Network("Mutual Reads")
    level = State(1.0)
    air = Air("Air", network, level=level, factor=State(0.3))
    table = Table("Table", network, speed=air.speed, factor=air.factor)
    Falling("Falling", network, level=level, drag=air.drag)
    found = compare(network, dt=0.05, t_final=0.2)
    assert found["python"] == {}
    assert found["residual"] <= 1e-15
    assert found["jacobian"] <= 1e-6


class Mixture(Component):
    """A rate built from a list of (state, factor, extra) entries."""

    def __init__(self, name, network, level, parts, level_dot=None):
        self.setup()

    def evaluate_states(self):
        total = 0.0
        for state, factor, extra in self.parts:
            total += state.value * factor + (extra.value if isinstance(extra, State) else extra)
        self.level_dot.value = total - 0.5 * self.level.value

    @property
    def dynamics(self):
        return [(self.level, self.level_dot)]


def test_equal_copy_of_a_list_keeps_the_compiled_code():
    from fullflow import Transient
    from fullflow.Solvers.linearization.checkpoints import OperatingCheckpoint

    network = Network("Copied List")
    level = State(1.0)
    other = State(2.0)
    mixture = Mixture("Mixture", network, level=level, parts=[(level, 0.3, 0.0), (other, 0.1, level)])
    solver = Transient(network)
    solver.solve(dt=0.05, t_final=0.1)
    cache = solver._cache()
    compiled = cache._compiled_transient[1]
    assert compiled is not None
    # Restoring a checkpoint, as events do, puts back equal copies of lists and tuples.
    OperatingCheckpoint(network, cache, capture_signature=False).restore()
    assert compiled.load(0.05)
    mixture.parts.value = [(level, 0.3, 0.0), (other, 0.2, level)]
    assert not compiled.load(0.05)


class Reuses(Component):
    """Reads a derived State before and after one of its inputs changes."""

    def __init__(self, name, network, level, gain, product, level_dot=None):
        self.setup()

    def evaluate_states(self):
        self.gain.value = 2.0
        first = self.product.value
        if self.level.value > 0.5:
            extra = 2.0 * self.product.value
        else:
            extra = -self.product.value
        again = self.product.value
        self.gain.value = 3.0 * self.level.value
        second = self.product.value
        self.level_dot.value = 0.1 * (first + extra + again - second) - self.level.value

    @property
    def dynamics(self):
        return [(self.level, self.level_dot)]


def test_derived_value_is_read_again_after_its_input_changes():
    network = Network("Derived Reuse")
    level = State(1.0)
    gain = State(1.0)
    Reuses("Reuses", network, level=level, gain=gain, product=gain * level)
    found = compare(network, dt=0.05, t_final=0.2)
    assert found["python"] == {}
    assert found["residual"] <= 1e-15
    assert found["jacobian"] <= 1e-6


class Stepped(Component):
    """Decays at a rate that doubles after every accepted step."""

    def __init__(self, name, network, level, level_dot=None):
        self.rate = 1.0
        self.setup()

    def evaluate_states(self):
        self.level_dot.value = -self.rate * self.level.value

    def commit_commands(self):
        self.rate *= 2.0

    @property
    def dynamics(self):
        return [(self.level, self.level_dot)]


def test_parameter_changed_between_steps_is_used():
    from fullflow import Transient
    import fullflow.Engine.runtime as runtime

    results = []
    for compiled in (True, False):
        runtime.COMPILED = compiled
        try:
            network = Network("Stepped")
            level = State(1.0)
            Stepped("Stepped", network, level=level)
            Transient(network).solve(dt=0.1, t_final=0.4)
            results.append(level.value)
        finally:
            runtime.COMPILED = True
    assert results[0] == pytest.approx(results[1], rel=1e-12)


class Late(Component):
    """Reads ``boost`` only once the level has fallen, so a first trace misses the dependency."""

    def __init__(self, name, network, level, boost, level_dot=None):
        self.setup()

    def evaluate_states(self):
        rate = -self.level.value
        if self.level.value < 0.8:
            rate += self.boost.value
        self.level_dot.value = rate

    @property
    def dynamics(self):
        return [(self.level, self.level_dot)]


class Booster(Component):
    def __init__(self, name, network, level, boost=None):
        self.setup()

    def evaluate_states(self):
        self.boost.value = 0.3 * self.level.value ** 2


def test_dependency_in_an_untaken_branch_is_found():
    from fullflow import Transient
    import fullflow.Engine.runtime as runtime

    results = []
    for compiled in (True, False):
        runtime.COMPILED = compiled
        try:
            network = Network("Late Read")
            level = State(1.0)
            boost = State(0.0)
            Late("Late", network, level=level, boost=boost)
            Booster("Booster", network, level=level, boost=boost)
            solver = Transient(network)
            solver.solve(dt=0.05, t_final=0.6)
            results.append(level.value)
            if compiled:
                cache = solver._cache()
                program, code = cache._compiled_transient
                # The compiled code reads ``boost`` in the branch the first trace did not take.
                order = [block.components[0].name for block in program.blocks]
                assert order.index("Booster") < order.index("Late")
                assert code.schedule_holds
        finally:
            runtime.COMPILED = True
    # The Python run finds the dependency only when the branch is taken, and solves that step again.
    assert results[0] == pytest.approx(results[1], rel=1e-8)


class Warned(Component):
    """A tank that keeps a note, in a Python object, while its level is in a band."""

    def __init__(self, name, network, level, low, high, level_dot=None):
        self.notes = []
        self.setup()

    def evaluate_states(self):
        if self.low.value < self.level.value < self.high.value:
            self.notes.append(f"in the band at {self.level.value:.3f}")
        self.level_dot.value = 1.0 - 0.5 * self.level.value

    @property
    def dynamics(self):
        return [(self.level, self.level_dot)]


def warned(compiled, low, high, others=0):
    from fullflow.Engine import runtime
    network = Network("Warned Tank")
    tank = Warned("Tank", network, level=State(0.5), low=State(low), high=State(high))
    for index in range(others):
        Warned(f"Other {index}", network, level=State(0.5), low=State(9.0), high=State(9.5))
    saved = runtime.COMPILED
    runtime.COMPILED = compiled
    try:
        solver = Transient(network)
        result = solver.solve(dt=0.1, t_final=1.0)
    finally:
        runtime.COMPILED = saved
    return result["components"]["Tank"]["level_dot"]["final"], tank, solver


def test_branch_that_cannot_compile_returns_to_python():
    """The level is in the band for one step: Python takes that step, and the code stays."""
    python, _, _ = warned(False, 0.75, 0.80)
    value, tank, solver = warned(True, 0.75, 0.80)
    entry = solver._cache().__dict__.get("_compiled_transient")
    assert entry is not None and entry[1] is not None
    assert entry[1].python_steps == {}
    assert entry[1].python_branches
    assert tank.notes
    assert value == pytest.approx(python, rel=1e-12)


def test_a_branch_for_python_that_is_taken_at_every_step_keeps_the_code():
    """The level is in the band from the fourth step on: Python takes those steps, and the code stays for the others."""
    python, _, _ = warned(False, 0.75, 9.0, others=2)
    value, tank, solver = warned(True, 0.75, 9.0, others=2)
    entry = solver._cache().__dict__.get("_compiled_transient")
    assert entry is not None and entry[1] is not None
    assert entry[1].python_steps == {}
    assert entry[1].python_branches
    assert tank.notes
    assert value == pytest.approx(python, rel=1e-12)


class Body(Component):
    """Passes its speed on and takes the drag back: a loop of components, not of values."""

    def __init__(self, name, network, speed, drag, speed_out=None, acceleration=None):
        self.setup()

    def evaluate_states(self):
        self.speed_out.value = self.speed.value
        self.acceleration.value = 9.8 - self.drag.value / 2.0

    @property
    def dynamics(self):
        return [(self.speed, self.acceleration)]


class Drag(Component):
    def __init__(self, name, network, speed, drag=None):
        self.setup()

    def evaluate_states(self):
        v = self.speed.value
        self.drag.value = 0.3 * v * abs(v) if v > 0.0 else 0.0


def test_loop_of_components_without_a_loop_of_values_runs_once():
    network = Network("Falling Body")
    speed, drag = State(1.0), State(0.0)
    body = Body("Body", network, speed=speed, drag=drag)
    Drag("Drag", network, speed=body.speed_out, drag=drag)
    found = compare(network, dt=0.05, t_final=0.3)
    assert found["python"] == {}
    assert found["residual"] <= 1e-15
    assert found["jacobian"] <= 1e-6
    # The block runs as Body, Drag, Body instead of passes until it settles.
    assert list(found["orders"].values()) == [(0, 1, 0)]


class Cells(Component):
    """Grouped equations over an array of States."""

    def __init__(self, name, network, heat):
        self.setup()
        self.temperature = StateArray.full((4,), 300.0)
        self.temperature_rate = State(np.zeros(4))

    def evaluate_states(self):
        self.temperature_rate.value = self.heat.value - 0.2 * (self.temperature.value - 300.0)

    @property
    def dynamics(self):
        return [(self.temperature, self.temperature_rate)]


def test_restored_network_keeps_its_compiled_code():
    network = Network("Cells")
    cells = Cells("Cells", network, heat=State(np.array([1.0, 2.0, 3.0, 4.0])))
    solver = Transient(network)
    start = network.snapshot()
    first = solver.solve(dt=0.1, t_final=1.0, history="tracked")
    compiled = solver._cache()._compiled_transient[1]
    network.restore(start)
    solver.solve(dt=0.1, t_final=1.0, history="tracked")
    assert solver._cache()._compiled_transient[1] is compiled
    assert cells.temperature.value[3] == pytest.approx(300.0 + 20.0 * (1.0 - 1.0 / 1.02 ** 10))


class Spread(Component):
    """Spreads a load over many cells in a local array, larger than the stack holds."""

    def __init__(self, name, network, level, rate=None):
        self.setup()

    def evaluate_states(self):
        cells = np.sqrt(np.arange(200000) + 1.0 + self.level.value)
        self.rate.value = float(np.sum(cells)) / 6.0e7

    @property
    def dynamics(self):
        return [(self.level, self.rate)]


def test_large_local_array_compiles():
    network = Network("Spread")
    Spread("Spread", network, level=State(0.0), rate=State(0.0))
    found = compare(network, dt=0.1, t_final=0.3)
    assert found["python"] == {}
    # The sum is added in NumPy's order, so it matches to the last bit.
    assert found["residual"] == 0.0


class LongArrays(Component):
    """Runs one NumPy operation over arrays far longer than code can be written out for."""

    def __init__(self, name, network, level, rate=None, operation="sum"):
        self.setup()

    def evaluate_states(self):
        x = np.sqrt(np.arange(5000) + 1.0 + self.level.value)
        y = np.cos(np.arange(5000) * 0.01) + self.level.value
        if self.operation == "cumsum":
            value = np.cumsum(x)[-1] + np.cumsum(x)[2500]
        elif self.operation == "diff":
            value = np.sum(np.diff(x) * y[1:])
        elif self.operation == "dot":
            value = np.dot(x, y)
        elif self.operation == "matmul":
            value = np.sum(x.reshape(50, 100) @ y[:100])
        elif self.operation == "norm":
            value = np.linalg.norm(x - y)
        elif self.operation == "concatenate":
            value = np.sum(np.concatenate([x, y[::2], x[:7]]) * np.arange(7507))
        elif self.operation == "builtin sum":
            value = sum(x * y)
        elif self.operation == "argmax":
            value = float(np.argmax(y * x)) + float(np.argmin(y))
        elif self.operation == "rows":
            value = np.sum(x.reshape(25, 200).sum(axis=1) * np.arange(25)) + np.max(x.reshape(25, 200).max(axis=1))
        else:
            value = np.mean(x * y)
        self.rate.value = float(value) * 1.0e-6

    @property
    def dynamics(self):
        return [(self.level, self.rate)]


@pytest.mark.parametrize("operation", ["cumsum", "diff", "dot", "matmul", "norm", "concatenate",
                                       "builtin sum", "argmax", "rows", "mean"])
def test_long_array_operations_compile(operation):
    network = Network("Long")
    LongArrays("Long", network, level=State(0.0), rate=State(0.0), operation=operation)
    found = compare(network, dt=0.1, t_final=0.3)
    assert found["python"] == {}
    # Long dot products add pairwise where NumPy uses BLAS: the same up to round-off.
    assert found["residual"] <= (1e-14 if operation in ("dot", "matmul", "norm") else 0.0)
    assert found["jacobian"] <= 1e-5


class FilledCells(Component):
    """Fills arrays it makes itself, element by element and in place."""

    count = 6

    def __init__(self, name, network, level, rate=None):
        self.setup()

    def evaluate_states(self):
        cells = np.zeros(self.count)
        for i in range(self.count):
            cells[i] = self.level.value * (i % 7) + 1.0
        alias = cells
        cells[0] = 2.0
        weights = np.ones(self.count)
        weights *= 0.5
        weights[1:3] += self.level.value
        self.rate.value = 1.0 - float(np.sum(alias * weights)) / (2.0 * self.count)

    @property
    def dynamics(self):
        return [(self.level, self.rate)]


class ManyCells(FilledCells):
    count = 20000


@pytest.mark.parametrize("kind", [FilledCells, ManyCells])
def test_writes_into_local_arrays_compile(kind):
    network = Network("Cells")
    kind("Cells", network, level=State(0.0), rate=State(0.0))
    found = compare(network, dt=0.1, t_final=0.3)
    assert found["python"] == {}
    assert found["residual"] == 0.0
    assert found["jacobian"] <= 1e-6


class Shared(Component):
    """Changes an array the component holds, which must stay visible between evaluations."""

    def __init__(self, name, network, level, rate=None):
        self.setup()
        self.history = np.zeros(3)

    def evaluate_states(self):
        history = self.history
        history += 1.0
        self.rate.value = -self.level.value + 0.0 * history[0]

    @property
    def dynamics(self):
        return [(self.level, self.rate)]


class Beside(Component):
    """A component that compiles, beside one that does not: code is made while not every component runs in Python."""

    def __init__(self, name, network, amount, amount_dot=None):
        self.setup()

    def evaluate_states(self):
        self.amount_dot.value = -self.amount.value

    @property
    def dynamics(self):
        return [(self.amount, self.amount_dot)]


def test_changing_a_held_array_stays_in_python():
    network = Network("Shared")
    Shared("Shared", network, level=State(1.0), rate=State(0.0))
    Beside("Beside", network, amount=State(1.0))
    found = compare(network, dt=0.1, t_final=0.3)
    assert list(found["python"].values()) == ["Shared.evaluate_states (test_compiler.py, line %d): changing an array the model holds"
                                              % (Shared.evaluate_states.__code__.co_firstlineno + 2)]


@pytest.mark.parametrize("filename", ["tank.py", "/home/me/models/tank.py", "C:\\Users\\me\\models\\tank.py"])
def test_the_reason_names_the_file_without_its_folders(filename):
    """On every system: Windows separates folders another way than Linux and macOS do."""
    from fullflow.Engine.compiler.emit import Unsupported
    from fullflow.Engine.compiler.reader import describe

    namespace = {}
    exec(compile("def evaluate():\n    pass\n", filename, "exec"), namespace)
    error = Unsupported("no reason")
    error.where = (namespace["evaluate"], 2)
    assert describe(error) == "evaluate (tank.py, line 2): no reason"


class TwoNames(Component):
    """Writes in a loop into an array known by two names."""

    def __init__(self, name, network, level, rate=None):
        self.setup()

    def evaluate_states(self):
        cells = np.zeros(100)
        alias = cells
        for i in range(100):
            cells[i] = self.level.value * i
        self.rate.value = -float(np.sum(alias)) * 1e-3

    @property
    def dynamics(self):
        return [(self.level, self.rate)]


def test_two_names_for_an_array_written_in_a_loop_stay_in_python():
    network = Network("TwoNames")
    TwoNames("TwoNames", network, level=State(1.0), rate=State(0.0))
    Beside("Beside", network, amount=State(1.0))
    found = compare(network, dt=0.1, t_final=0.3)
    assert [reason.split(": ")[-1] for reason in found["python"].values()] == \
        ["changing an array with two names inside a branch or loop"]
    assert found["residual"] == 0.0


class Weighted(Component):
    """A level drained through a valve, scaled by a large fixed table."""

    def __init__(self, name, network, level, inflow, opening, weights, level_dot=None):
        self.setup()

    def evaluate_states(self):
        gain = float(np.mean(self.weights.value))
        self.level_dot.value = self.inflow.value - gain * self.opening.value * self.level.value

    @property
    def dynamics(self):
        return [(self.level, self.level_dot)]


def _weighted_network():
    network = Network("Weighted")
    level = State(1.0)
    grid = np.linspace(-1.0, 3.0, 600)
    flow = Map("Flow", network, inputs={"level": level},
               axes={"level": grid}, outputs={"inflow": 0.2 + 0.1 * np.sin(grid)})
    opening = State(0.2)
    Sequence("Valve", network, target=opening, times=[0.0, 0.33, 0.71], values=[0.2, 1.0, 0.5])
    weights = State(np.linspace(0.5, 1.5, 2000))
    Weighted("Tank", network, level=level, inflow=flow.inflow, opening=opening, weights=weights)
    return network, level, weights, flow


def test_fixed_tables_are_shared_between_snapshots(monkeypatch):
    from fullflow.Engine import shared_arrays

    shared = []
    snapshot_copy = shared_arrays.snapshot_copy

    def counted(value, copy):
        result = snapshot_copy(value, copy)
        shared.append(result is not value and shared_arrays._frozen(value) is not None)
        return result

    monkeypatch.setattr(shared_arrays, "snapshot_copy", counted)
    runs = {}
    for smallest in (512, 10 ** 12):
        monkeypatch.setattr(shared_arrays, "SMALLEST", smallest)
        network, level, weights, flow = _weighted_network()
        table = weights.value.copy()
        result = Transient(network).solve(dt=0.05, t_final=1.0)
        runs[smallest] = np.asarray(result["components"]["Tank"]["level"]["values"])
        assert not shared_arrays.active()
        # After the solve the values are the model's own again.
        assert weights.value.flags.writeable and np.array_equal(weights.value, table)
        assert weights.previous is not weights.value and weights.previous.flags.writeable
        assert all(array.flags.writeable for array in flow.outputs.value.values())
        if smallest == 512:
            assert any(shared)
            shared.clear()
        else:
            assert not any(shared)
    assert np.array_equal(runs[512], runs[10 ** 12])


@pytest.mark.parametrize("when", ["before initialize", "after initialize", "between solves"])
def test_a_table_changed_in_place_is_the_table_that_is_solved_with(when):
    def build():
        network, level, weights, flow = _weighted_network()
        network.track("level", level)
        return network, weights

    def final(result):
        return float(result["tracked"]["level"]["values"][-1])

    network, weights = build()
    weights.value[:] *= 3.0
    expected = final(Transient(network).solve(dt=0.01, t_final=1.0, history="tracked"))

    network, weights = build()
    solver = Transient(network)
    start = network.snapshot()
    if when == "before initialize":
        weights.value[:] *= 3.0
        solver.initialize()
    elif when == "after initialize":
        solver.initialize()
        weights.value[:] *= 3.0
    else:
        solver.solve(dt=0.01, t_final=1.0, history="tracked")
        network.restore(start)
        weights.value[:] *= 3.0
    assert final(solver.solve(dt=0.01, t_final=1.0, history="tracked")) == pytest.approx(expected, rel=1e-12)
    # A snapshot taken after the change holds the changed table.
    kept = network.snapshot()
    weights.value[:] = 0.0
    network.restore(kept)
    assert float(weights.value[0]) != 0.0


class Sized(Component):
    """Uses the number of an input State as the size of an array."""

    def __init__(self, name, network, x, cells, x_dot=None):
        self.setup()

    def evaluate_states(self):
        weights = np.ones(int(self.cells.value))
        self.x_dot.value = -float(np.sum(weights)) * self.x.value

    @property
    def dynamics(self):
        return [(self.x, self.x_dot)]


def test_a_number_the_code_needs_while_it_is_read_is_made_part_of_it():
    """Read as it runs, the size of an array cannot be compiled; as part of the code it can."""
    network = Network("Sized")
    x = State(1.0)
    Sized("Sized", network, x=x, cells=State(3.0))
    network.track("x", x)
    solver = Transient(network)
    result = solver.solve(dt=0.01, t_final=0.5, history="tracked")
    compiled = solver._cache()._compiled_transient[1]
    assert compiled is not None and not compiled.python_steps and compiled.fold_numbers
    assert solver._cache()._plain_steps[1] is not None
    assert result["tracked"]["x"]["values"][-1] == pytest.approx(1.0 / 1.03 ** 50, rel=1e-9)


def test_a_loop_carries_its_names_in_the_order_they_were_bound():
    """The names a loop assigns come as a set, in another order at every run; its code must not follow that."""
    from fullflow.Engine.compiler import emit

    names = {"total": 0.0, "count": 0, "other": "text", "largest": -1.0, "flag": False}
    for assigned in ({"flag", "largest", "count", "total"}, {"total", "count", "largest", "flag"},
                     frozenset(["largest", "flag", "total", "count", "missing"])):
        assert list(emit._guess(names, assigned)) == ["total", "count", "largest", "flag"]
    # A name whose type a pass has to find leaves the guess to that pass.
    assert emit._guess(names, {"total", "other"}) is None
    assert emit._guess(names, None) is None


def test_a_formula_rewritten_over_another_state_is_not_taken_for_the_old_one():
    """Two unknowns that hold the same number when a solve starts need not stay equal."""
    import models
    from fullflow.Engine.compiler.context import _same_source

    network, x, v = models.oscillator(frequency=2.0)
    x.value = v.value = 0.5
    # States the network holds are themselves, whatever they hold.
    assert not _same_source(x, v, 0)
    assert _same_source(x, x, 0)
    # Numbers written in a formula belong to the formula alone: the same number is the same value.
    first, second = x * 2.0, x * 2.0
    assert first._expr is not second._expr
    from fullflow.Engine.compiler.context import _same

    assert _same(first._expr, second._expr)
    assert not _same((x * 2.0)._expr, (v * 2.0)._expr)
    assert not _same((x * 2.0)._expr, (x * 3.0)._expr)


from fullflow.Engine import runtime  # noqa: E402


class _Base(Component):
    def __init__(self, name, network, x, x_dot=None, y=None):
        self.gain = 2.0
        self.setup()

    def evaluate_states(self):
        self.y.value = self.gain * (1.0 + self.x.value)
        self.x_dot.value = 1.0

    def scale(self, value):
        return 2.0 * value

    @property
    def offset(self):
        return 0.25

    @property
    def dynamics(self):
        return [(self.x, self.x_dot)]


class _Child(_Base):
    def evaluate_states(self):
        super().evaluate_states()
        self.y.value = super().scale(self.y.value) + super(_Child, self).offset

    def scale(self, value):
        return -value


def _last_y(kind):
    network = Network("N")
    part = kind("P", network, x=State(0.0))
    network.track("y", part.y)
    solver = Transient(network)
    y = float(solver.solve(dt=0.1, t_final=1.0, history="tracked")["tracked"]["y"]["values"][-1])
    return y, solver


def test_a_method_that_calls_the_one_of_its_base_class_is_compiled(monkeypatch):
    found, solver = _last_y(_Child)
    assert not runtime.python_notes(solver._cache())
    monkeypatch.setattr(runtime, "COMPILED", False)
    assert found == pytest.approx(_last_y(_Child)[0], rel=1e-12)
    assert found == pytest.approx(8.25)


def test_a_base_class_given_another_method_is_read_again():
    found, solver = _last_y(_Child)
    original = _Base.scale
    try:
        _Base.scale = lambda self, value: 3.0 * value
        network = solver.network
        network.component_list[0].x.value, network.time.value = 0.0, 0.0
        again = float(solver.solve(dt=0.1, t_final=1.0, history="tracked")["tracked"]["y"]["values"][-1])
    finally:
        _Base.scale = original
    assert again == pytest.approx(12.25)


class _Polynomial(_Base):
    def __init__(self, name, network, x, x_dot=None, y=None):
        self.curve = np.poly1d([1.0, -2.0, 3.0])
        self.row = np.array([0.5, 0.0, -1.0, 2.0])
        self.setup()

    def evaluate_states(self):
        self.y.value = self.curve(self.x.value) + float(np.polyval(self.row, 1.0 + self.x.value))
        self.x_dot.value = 1.0


def test_a_polynomial_of_numpy_is_compiled(monkeypatch):
    found, solver = _last_y(_Polynomial)
    assert not runtime.python_notes(solver._cache())
    monkeypatch.setattr(runtime, "COMPILED", False)
    assert found == pytest.approx(_last_y(_Polynomial)[0], rel=1e-14)


def test_a_model_whose_components_all_run_in_python_gets_no_code():
    """Code that calls back into Python for every component would only be slower than Python."""
    network = Network("Shared")
    Shared("Shared", network, level=State(1.0), rate=State(0.0))
    solver = Transient(network)
    solver.solve(dt=0.1, t_final=0.3, history="tracked")
    cache = solver._cache()
    assert cache.__dict__["_compiled_transient"][1] is None
    notes = runtime.python_notes(cache)
    assert len(notes) == 1 and notes[0][0] == "The whole model"
    assert notes[0][1].startswith("every component runs in Python: Shared.evaluate_states (test_compiler.py, line ")
    assert notes[0][1].endswith("changing an array the model holds")


class Hashed(Component):
    """Reads a State and then calls what code cannot take, in one statement."""

    def __init__(self, name, network, x, x_dot=None, y=None):
        self.setup()

    def evaluate_states(self):
        self.x_dot.value = 1.0
        self.y.value = self.x.value + hash(self.x.value)

    @property
    def dynamics(self):
        return [(self.x, self.x_dot)]


def test_the_reason_names_the_line_of_the_models_own_statement():
    """Not a line of what the statement read on its way, such as the value of a State."""
    network = Network("Hashed")
    Hashed("Hashed", network, x=State(0.0))
    solver = Transient(network)
    solver.solve(dt=0.1, t_final=0.3)
    line = Hashed.evaluate_states.__code__.co_firstlineno + 2
    notes = runtime.python_notes(solver._cache())
    assert notes[0][1] == ("every component runs in Python: "
                           f"Hashed.evaluate_states (test_compiler.py, line {line}): call of 'hash'")
