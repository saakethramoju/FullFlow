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


MODELS = {
    "a quotient of two States": point_mass, "a quotient of a group and a State": point_mass_of_three,
    "numbers, sums, products and a power": mixed, "a balance": balanced, "in evaluate_states": evaluated,
    "a State of the model's own": own,
}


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


def same(a, b):
    return a.keys() == b.keys() and all(np.array_equal(a[name], b[name]) for name in a)


@pytest.mark.parametrize("kind", list(MODELS))
def test_a_formula_written_where_it_is_evaluated_gives_what_python_gives(kind):
    pytest.importorskip("llvmlite")
    python, _, _ = solve(MODELS[kind], compiled=False)
    found, _, _ = solve(MODELS[kind])
    assert same(python[0], found[0]) and same(python[1], found[1]) and same(found[0], found[1])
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


def test_a_matrix_given_again_after_a_restore_is_the_matrix_that_is_solved_with():
    """A study that restores and gives the component another matrix, and a matrix it had before."""
    pytest.importorskip("llvmlite")

    def study(compiled):
        before = runtime.COMPILED
        runtime.COMPILED = compiled
        try:
            network, part = state_space()
            solver = Transient(network)
            start = network.snapshot()
            found = []
            for stiffness in (4.0, 9.0, 9.0, 4.0, 9.0):
                network.restore(start)
                part.A = np.array([[0.0, 1.0], [-stiffness, -0.4]])
                result = solver.solve(dt=0.01, t_final=1.0, history="tracked")
                found.append(np.array(result["tracked"]["x"]["values"], dtype=float)[-1])
            return found
        finally:
            runtime.COMPILED = before

    python, found = study(False), study(True)
    assert all(np.array_equal(a, b) for a, b in zip(python, found))
    assert not np.array_equal(found[0], found[1]) and np.array_equal(found[1], found[2])
