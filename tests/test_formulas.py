"""Arithmetic of States that a model's own code writes where it is evaluated.

``a / b`` of two States is a State that follows the formula. A model usually
writes such formulas once, where it is built. Written inside a ``dynamics`` or
``balances`` property, or in ``evaluate_states``, the formula is made again at
every evaluation. Compiled code takes it as it takes one made with the model.
"""

import numpy as np
import pytest

from fullflow import Component, Network, State, StateArray, Transient
from fullflow.Engine import runtime


class PointMass(Component):
    """The rate of the velocity is written as a formula, in the property itself."""

    def __init__(self, name, network, mass, force, position, velocity):
        self.setup()

    @property
    def dynamics(self):
        return [(self.position, self.velocity), (self.velocity, self.force / self.mass)]


def point_mass():
    network = Network("Point Mass")
    part = PointMass("Mass", network, mass=State(10.0), force=State(120.0), position=State(0.0), velocity=State(0.0))
    network.track("position", part.position)
    network.track("velocity", part.velocity)
    return network, part


def point_mass_of_three():
    network = Network("Point Mass Of Three")
    part = PointMass("Mass", network, mass=State(10.0), force=StateArray([0.0, 1.0, 120.0]),
                     position=StateArray([0.0, 0.0, 0.0]), velocity=StateArray([0.0, 0.0, 0.0]))
    network.track("position", part.position)
    network.track("velocity", part.velocity)
    return network, part


class Mixed(Component):
    """Formulas with numbers, with one another, and with a power."""

    def __init__(self, name, network, x, a, b):
        self.setup()

    @property
    def dynamics(self):
        return [(self.x, 2.0 * self.a - self.x * self.b + (self.a - 1.0) / (self.b + 0.5) - 0.01 * self.x ** 2)]


def mixed():
    network = Network("Mixed")
    part = Mixed("Mixed", network, x=State(0.5), a=State(1.5), b=State(0.8))
    network.track("x", part.x)
    return network, part


class Balanced(Component):
    """A level that falls, and a flow that an equation written as a formula holds to it."""

    def __init__(self, name, network, level, flow, gain, level_dot=None):
        self.setup()

    def evaluate_states(self):
        self.level_dot.value = -self.flow.value

    @property
    def dynamics(self):
        return [(self.level, self.level_dot)]

    @property
    def balances(self):
        return [(self.flow, self.flow - self.gain * self.level)]


def balanced():
    network = Network("Balanced")
    part = Balanced("Balanced", network, level=State(2.0), flow=State(1.0), gain=State(0.7))
    network.track("level", part.level)
    network.track("flow", part.flow)
    return network, part


class Evaluated(Component):
    """A formula made in ``evaluate_states`` and read at once."""

    def __init__(self, name, network, x, a, b, x_dot=None, y=None):
        self.setup()

    def evaluate_states(self):
        ratio = self.a / self.b
        self.y.value = ratio.value + (self.a * self.x).value
        self.x_dot.value = self.y.value - self.x.value

    @property
    def dynamics(self):
        return [(self.x, self.x_dot)]


def evaluated():
    network = Network("Evaluated")
    part = Evaluated("Evaluated", network, x=State(0.2), a=State(1.5), b=State(0.8))
    network.track("x", part.x)
    network.track("y", part.y)
    return network, part


class Now(State):
    """A State of the model's own whose product is no formula: the number it comes to now."""

    def __mul__(self, other):
        return State(self.value * other.value)


class Own(Component):
    def __init__(self, name, network, x, gain):
        self.setup()

    @property
    def dynamics(self):
        return [(self.x, self.gain * self.x)]


def own():
    network = Network("Own")
    part = Own("Own", network, x=State(1.0), gain=Now(-0.6))
    network.track("x", part.x)
    return network, part


class Signed(Component):
    """A minus sign in front, a magnitude and a root."""

    def __init__(self, name, network, x, a, k):
        self.setup()

    @property
    def dynamics(self):
        return [(self.x, -self.k * self.x + abs(self.a - self.x).sqrt() * 0.1)]


def signed():
    network = Network("Signed")
    part = Signed("Signed", network, x=State(0.5), a=State(1.5), k=State(0.8))
    network.track("x", part.x)
    return network, part


class Lively(Component):
    """The methods of a State that give a live value."""

    def __init__(self, name, network, x, a):
        self.setup()

    @property
    def dynamics(self):
        return [(self.x, State.maximum(self.a, self.x).sin() + self.x.clip(0.1, 2.0).exp() * -0.2
                 + self.a.hypot(self.x) * 0.01 - State.minimum(self.x, 0.3).copysign(self.a) * 0.05
                 + (self.x ** 2).log1p().tanh() * 0.02)]


def lively():
    network = Network("Lively")
    part = Lively("Lively", network, x=State(0.5), a=State(1.5))
    network.track("x", part.x)
    return network, part


class Vector(Component):
    """Products, lengths and sums of groups of States, and an array the component holds."""

    def __init__(self, name, network, x: StateArray[3], a: StateArray[3]):
        self.weights = np.array([1.0, 2.0, 3.0])
        self.setup()

    @property
    def dynamics(self):
        return [(self.x, self.a.cross(self.x) * 0.3 - self.x * self.weights + self.x.dot(self.a) * 0.01
                 - self.x.norm() * 0.02 + self.x.sum() * 0.001 - self.x.mean() * 0.001)]


def vector():
    network = Network("Vector")
    part = Vector("Vector", network, x=[1.0, 0.5, -0.2], a=[0.3, 0.1, 0.7])
    network.track("x", part.x)
    return network, part


class Turned(Component):
    """A matrix of States turned over."""

    def __init__(self, name, network, x: StateArray[2], m: StateArray[2, 2]):
        self.setup()

    @property
    def dynamics(self):
        return [(self.x, self.m.T @ self.x * -1.0)]


def turned():
    network = Network("Turned")
    part = Turned("Turned", network, x=[1.0, 0.5], m=[[1.0, 0.2], [0.4, 2.0]])
    network.track("x", part.x)
    return network, part


class StateSpace(Component):
    """x' = A x + B u, written as a formula of the group of States and two matrices the component holds."""

    def __init__(self, name, network, x: StateArray[2], u: StateArray[1]):
        self.setup()
        self.A = np.array([[0.0, 1.0], [-4.0, -0.4]])
        self.B = np.array([[0.0], [1.0]])

    @property
    def dynamics(self):
        return [(self.x, self.A @ self.x + self.B @ self.u)]


def state_space():
    network = Network("State Space")
    part = StateSpace("Plant", network, x=[1.0, 0.0], u=[0.5])
    network.track("x", part.x)
    return network, part


class Captured(Component):
    """Numbers and arrays that are known only when the code runs, in formulas."""

    def __init__(self, name, network, x, a, xs: StateArray[2], m: StateArray[2, 2]):
        self.setup()

    @property
    def dynamics(self):
        return [(self.x, self.x * (self.a.value * -0.5) + 2 * self.a.value / (self.x + 1.0)),
                (self.xs, self.xs * self.m.value[0] - self.m.value[1] * self.xs * 0.5)]


def captured():
    network = Network("Captured")
    part = Captured("Captured", network, x=State(0.5), a=State(1.5), xs=[1.0, 0.5], m=[[1.0, 0.2], [0.4, 2.0]])
    network.track("x", part.x)
    network.track("xs", part.xs)
    return network, part


MODELS = {
    "a quotient of two States": point_mass, "a quotient of a group and a State": point_mass_of_three,
    "numbers, sums, products and a power": mixed, "a balance": balanced, "in evaluate_states": evaluated,
    "a minus sign, a magnitude and a root": signed, "methods that give a live value": lively,
    "groups of States and an array": vector, "a matrix turned over": turned, "two matrices": state_space,
    "numbers known only as the code runs": captured,
    "a State of the model's own": own,
}
# NumPy hands products of matrices and vectors to a library that may fuse a multiplication with
# an addition: these agree with Python to rounding, and the others to the last digit.
ROUNDED = ("groups of States and an array", "a matrix turned over", "two matrices")


def solve(make, change=None, compiled=True):
    before = runtime.COMPILED
    runtime.COMPILED = compiled
    try:
        network, part = make()
        solver = Transient(network)
        start = network.snapshot()
        found = []
        for again in range(2):
            network.restore(start)
            if again and change is not None:
                change(part)
            result = solver.solve(dt=0.01, t_final=1.0, history="tracked")
            found.append({name: np.array(track["values"], dtype=float) for name, track in result["tracked"].items()})
        entry = solver._cache().__dict__.get("_compiled_transient")
        return found, entry[1] if entry is not None else None, solver
    finally:
        runtime.COMPILED = before


def same(a, b, rounded=False):
    if rounded:
        return a.keys() == b.keys() and all(np.allclose(a[name], b[name], rtol=1e-12, atol=1e-13) for name in a)
    return a.keys() == b.keys() and all(np.array_equal(a[name], b[name]) for name in a)


@pytest.mark.parametrize("kind", list(MODELS))
def test_a_formula_written_where_it_is_evaluated_gives_what_python_gives(kind):
    pytest.importorskip("llvmlite")
    python, _, _ = solve(MODELS[kind], compiled=False)
    found, _, _ = solve(MODELS[kind])
    rounded = kind in ROUNDED
    assert same(python[0], found[0], rounded) and same(python[1], found[1], rounded) and same(found[0], found[1])
    moved = [name for name, values in found[0].items() if not np.array_equal(values[0], values[-1])]
    assert moved, "the model must move"


@pytest.mark.parametrize("kind", [name for name in MODELS if name != "a State of the model's own"])
def test_a_model_that_writes_formulas_where_it_is_evaluated_is_compiled(kind):
    pytest.importorskip("llvmlite")
    _, compiled, solver = solve(MODELS[kind])
    assert compiled is not None, solver._cache().__dict__.get("_compiled_reason")
    assert not compiled.python_steps
    # And its steps are taken by the compiled loop.
    assert solver._cache().__dict__.get("_plain_steps", (None, None))[1] is not None


def heavier(part):
    part.mass.value = 25.0


def test_what_the_states_of_a_formula_hold_is_read_as_the_code_runs():
    pytest.importorskip("llvmlite")
    python, _, _ = solve(point_mass, heavier, compiled=False)
    found, compiled, _ = solve(point_mass, heavier)
    assert compiled is not None
    assert same(python[0], found[0]) and same(python[1], found[1])
    assert not same(found[0], found[1])


def test_a_state_of_the_models_own_decides_its_own_arithmetic():
    """Its product is what its own code gives at each evaluation, not a formula made once."""
    pytest.importorskip("llvmlite")
    found, _, _ = solve(own)
    # dx/dt = -0.6 x by backward Euler.
    expected = 1.0 / (1.0 + 0.6 * 0.01) ** 100
    assert found[0]["x"][-1] == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("kind", [name for name in MODELS if name != "a State of the model's own"])
def test_a_model_of_the_same_make_takes_what_was_kept_of_its_formulas(kind, tmp_path):
    """The formulas the read made are made again, from the same States by the same arithmetic."""
    pytest.importorskip("llvmlite")
    from fullflow.Engine.compiler import cache

    before = cache.FOLDER
    cache.FOLDER = tmp_path / "kept"
    try:
        first, kept, _ = solve(MODELS[kind])
        assert kept.image[0] == "kept", kept.image
        again, taken, _ = solve(MODELS[kind])
        assert taken.image[0] == "taken", taken.image
        assert taken.entry_images and {status for _, status, _ in taken.entry_images} == {"taken"}, taken.entry_images
        assert same(first[0], again[0]) and same(first[1], again[1])
    finally:
        cache.FOLDER = before


class WeightedSum(Component):
    """A State times an array the component holds, in ``evaluate_states``."""

    def __init__(self, name, network, x, a, x_dot=None, y=None):
        self.setup()
        self.weights = np.array([1.0, 2.0, 3.0])

    def evaluate_states(self):
        scaled = self.a * self.weights
        self.y.value = float(np.sum(scaled.value))
        self.x_dot.value = self.y.value - 4.0 * self.x.value

    @property
    def dynamics(self):
        return [(self.x, self.x_dot)]


def weighted_sum():
    network = Network("Weighted Sum")
    part = WeightedSum("Weighted", network, x=State(0.2), a=State(1.5))
    network.track("x", part.y)
    return network, part


def stiffness(k):
    def change(part):
        part.A = np.array([[0.0, 1.0], [-k, -0.4]])
    return change


def stiffness_in_place(k):
    def change(part):
        part.A[1, 0] = -k
    return change


def last_weight(weight):
    def change(part):
        part.weights = np.array([1.0, 2.0, weight])
    return change


# What a study gives the component before each solve, and which solves give the same numbers.
STUDIES = {
    "another matrix, and one it had before": (
        state_space, [None, stiffness(9.0), stiffness(9.0), stiffness(4.0), stiffness(16.0), stiffness(9.0)],
        [(1, 2), (0, 3), (1, 5)], True),
    "a matrix written into the array where it lies": (
        state_space, [None, stiffness_in_place(9.0), stiffness(9.0), stiffness_in_place(16.0), stiffness(9.0)],
        [(1, 2), (1, 4)], True),
    "an array of weights in evaluate_states": (
        weighted_sum, [None, last_weight(30.0), last_weight(30.0), last_weight(3.0)], [(1, 2), (0, 3)], True),
    "the start put back by hand": (
        state_space, [None, stiffness(9.0), stiffness(16.0), stiffness(9.0)], [(1, 3)], False),
}


@pytest.mark.parametrize("kind", list(STUDIES))
def test_a_formula_is_solved_with_the_array_the_component_holds_now(kind):
    """The State that follows the formula holds a copy of the array it was made with: the model's own
    array may be filled with other numbers by a restore, or given up for another."""
    pytest.importorskip("llvmlite")
    make, changes, alike, restores = STUDIES[kind]

    def study(compiled):
        before = runtime.COMPILED
        runtime.COMPILED = compiled
        try:
            network, part = make()
            solver = Transient(network)
            start = network.snapshot()
            begin = {name: getattr(part, name).value for name in ("x", "u") if hasattr(part, name)}
            found = []
            for change in changes:
                if restores:
                    network.restore(start)
                else:
                    network.time.value = 0.0
                    for name, value in begin.items():
                        getattr(part, name).value = value
                if change is not None:
                    change(part)
                result = solver.solve(dt=0.01, t_final=1.0, history="tracked")
                found.append(np.atleast_1d(np.array(result["tracked"]["x"]["values"], dtype=float)[-1]))
            entry = solver._cache().__dict__.get("_compiled_transient")
            return found, entry[1] if entry is not None else None
        finally:
            runtime.COMPILED = before

    (python, _), (found, compiled) = study(False), study(True)
    assert compiled is not None and not compiled.python_steps
    # To rounding: the product of a matrix and a vector is NumPy's in Python.
    assert all(np.allclose(a, b, rtol=1e-12, atol=1e-13) for a, b in zip(python, found))
    assert not np.array_equal(found[0], found[1])
    assert all(np.array_equal(found[one], found[other]) for one, other in alike)


class Gained(Component):
    """A plain number of the component in a formula, as a study may give it for each sample."""

    def __init__(self, name, network, x, source, k):
        self.setup()
        self.gain = 0.5

    @property
    def dynamics(self):
        return [(self.x, 0.0 - self.k * self.x + self.source * self.gain)]


def gained():
    network = Network("Gained")
    part = Gained("Gained", network, x=State(0.2), source=State(1.5), k=State(0.8))
    network.track("x", part.x)
    return network, part


class Sided(Component):
    """The same, on one side of a test on a value of the solve: Python makes a formula there or not."""

    def __init__(self, name, network, x, source, k):
        self.setup()
        self.gain = 0.5

    @property
    def dynamics(self):
        if self.x.value < 0.4:
            return [(self.x, self.source * self.gain - self.k * self.x)]
        return [(self.x, self.source * self.gain - self.k * self.x - (self.x - 0.4) * (self.gain * 0.25))]


def sided():
    network = Network("Sided")
    part = Sided("Sided", network, x=State(0.2), source=State(1.5), k=State(0.8))
    network.track("x", part.x)
    return network, part


def gain(value):
    def change(part):
        part.gain = value
    return change


@pytest.mark.parametrize("kind", ["a number", "a matrix", "on one side of a test"])
def test_a_study_over_what_a_formula_was_given_makes_code_once_more_and_no_more(kind):
    """What a study gives the component for each sample is read as the code runs: a State of the
    code's own stands for it in the formula."""
    pytest.importorskip("llvmlite")
    make, changes = {
        "a number": (gained, [gain(0.5 + 0.1 * sample) for sample in range(12)]),
        "a matrix": (state_space, [stiffness(4.0 + sample) for sample in range(12)]),
        "on one side of a test": (sided, [gain(0.5 + 0.1 * sample) for sample in range(12)]),
    }[kind]

    def study(compiled):
        before = runtime.COMPILED
        runtime.COMPILED = compiled
        try:
            network, part = make()
            solver = Transient(network)
            start = network.snapshot()
            found, codes = [], []
            for change in changes:
                network.restore(start)
                change(part)
                result = solver.solve(dt=0.01, t_final=1.0, history="tracked")
                found.append(np.atleast_1d(np.array(result["tracked"]["x"]["values"], dtype=float)[-1]))
                entry = solver._cache().__dict__.get("_compiled_transient")
                codes.append(entry[1] if entry is not None else None)
            return found, codes
        finally:
            runtime.COMPILED = before

    (python, _), (found, codes) = study(False), study(True)
    assert all(np.allclose(a, b, rtol=1e-12, atol=1e-13) for a, b in zip(python, found))
    assert not np.array_equal(found[0], found[1])
    if kind != "on one side of a test":
        # The first change is seen and the code made once more; then it is the same code at every sample.
        assert codes[2] is not None and not codes[2].python_steps
        assert all(code is codes[2] for code in codes[2:])


class Ramp(Component):
    """A formula of an array that the code made itself, and goes on to fill."""

    def __init__(self, name, network, x: StateArray[3], drive, x_dot: StateArray[3] = None):
        self.setup()

    def evaluate_states(self):
        offset = np.zeros(3)
        shifted = self.x + offset
        # In Python the formula holds this very array, and sees what is written into it here.
        offset[1] = max(0.0, self.network.time.value - 0.3)
        self.x_dot.value = self.drive.value - shifted.value

    @property
    def dynamics(self):
        return [(self.x, self.x_dot)]


def test_a_formula_of_an_array_that_the_code_fills_afterwards_sees_what_is_written():
    pytest.importorskip("llvmlite")

    def ramp():
        network = Network("Ramp")
        part = Ramp("Ramp", network, x=[1.0, 0.5, -0.2], drive=State(1.0))
        network.track("x", part.x)
        return network, part

    python, _, _ = solve(ramp, compiled=False)
    found, _, _ = solve(ramp)
    assert same(python[0], found[0], True) and same(python[1], found[1], True)
    # The second number is held back by what was written after the formula was made.
    assert python[0]["x"][-1][1] < python[0]["x"][-1][0] - 0.05


class Held(Component):
    """Arrays that the component holds in a list, a dictionary and a tuple, a row of a matrix, an
    array of whole numbers without a sign, a part of a group of States and one item of a formula."""

    def __init__(self, name, network, x: StateArray[3], a: StateArray[3], y: StateArray[2]):
        self.listed = [np.array([1.0, 2.0, 3.0]), 4.0]
        self.named = {"weights": np.array([0.5, 0.25, 0.125])}
        self.pair = (np.array([0.1, 0.2, 0.3]), "kept")
        self.matrix = np.array([[1.0, 0.0, 0.5], [0.25, 0.5, 1.0]])
        self.counts = np.array([1, 2, 3], dtype=np.uint8)
        self.setup()

    @property
    def dynamics(self):
        rate = (self.a - self.x * self.listed[0] + self.x * self.named["weights"] - self.a * self.pair[0]
                + self.x * self.matrix[1] - self.a * self.counts * 0.01)
        return [(self.x, rate), (self.y, self.x[0:2] * -1.0 + (self.a * 2.0).at(0) * 0.1)]


def held():
    network = Network("Held")
    part = Held("Held", network, x=[1.0, 0.5, -0.2], a=[0.3, 0.1, 0.7], y=[0.0, 1.0])
    network.track("x", part.x)
    network.track("y", part.y)
    return network, part


def test_arrays_inside_what_a_component_holds_and_parts_of_groups_are_compiled(tmp_path):
    pytest.importorskip("llvmlite")
    from fullflow.Engine.compiler import cache

    python, _, _ = solve(held, compiled=False)
    found, compiled, solver = solve(held)
    assert compiled is not None and not compiled.python_steps, solver._cache().__dict__.get("_compiled_reason")
    assert same(python[0], found[0]) and same(python[1], found[1])
    # A number in one of the arrays is another number of the model.
    def heavier(part):
        part.named["weights"][1] = 2.0

    python, _, _ = solve(held, heavier, compiled=False)
    found, _, _ = solve(held, heavier)
    assert same(python[1], found[1]) and not same(found[0], found[1])
    # And what was read is kept and taken as for any model.
    before = cache.FOLDER
    cache.FOLDER = tmp_path / "kept"
    try:
        first, kept, _ = solve(held)
        again, taken, _ = solve(held)
        assert kept.image[0] == "kept" and taken.image[0] == "taken", (kept.image, taken.image)
        assert same(first[0], again[0])
    finally:
        cache.FOLDER = before
