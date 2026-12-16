"""Compiled evaluation gives the Python values and exact derivatives."""

import math

import numpy as np
import pytest

from fullflow import Component, Map, Network, Sequence, State

from compiled_check import compare

jit = pytest.importorskip("llvmlite")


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


@pytest.mark.parametrize("function, inputs, shape", [
    (first_root, [(2.0, 1e-9), (16.0, 1e-3), (0.0, 1.0)], ()),
    (norms, [(1.5, -2.0), (0.0, 0.0)], (3,)),
    (crosses, [(1.5, -2.0)], (6,)),
    (same, [(1.0, 1.0), (1.0, 2.0)], ()),
])
def test_functions_match_python(function, inputs, shape):
    from function_check import compiled

    call = compiled(function, len(inputs[0]), shape)
    for numbers in inputs:
        status, result = call(*numbers)
        assert status == 0
        np.testing.assert_array_equal(result, np.asarray(function(*numbers), dtype=float))
