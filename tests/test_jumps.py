"""A value that jumps within one step.

``Moving`` stands still and then moves at a constant rate, so its rate jumps from zero to
that rate in one step. ``Total`` integrates a total that does not change, of which the rate
is a part: its unknown has to make up for the jump within that step.
"""

import numpy as np
import pytest

from fullflow import Component, Network, State, Transient
from fullflow.Engine import runtime


@pytest.fixture(params=["compiled", "python"])
def route(request, monkeypatch):
    """Steps on compiled code, or as a network that cannot be compiled takes them."""
    if request.param == "compiled":
        pytest.importorskip("llvmlite")
    else:
        monkeypatch.setattr(runtime, "COMPILED", False)
    return request.param


class Moving(Component):
    """Stands still, and then moves at a constant rate."""

    def __init__(self, name: str, network: Network, rate: State, start: State, position: State = None,
                 jump: State = None):
        self.setup()

    def evaluate_states(self):
        self.position.value = self.rate.value * max(self.network.time.value - self.start.value, 0.0)
        self.jump.value = self.position.derivative.value


class Total(Component):
    """The total does not change, so x has to make up for the jump."""

    def __init__(self, name: str, network: Network, jump: State, x: State, weight: State = 14.0,
                 total: State = None):
        self.setup()

    def evaluate_states(self):
        self.total.value = self.weight.value * self.x.value + self.jump.value

    @property
    def dynamics(self):
        return [(self.x, self.total, 0.0)]


def moving(rate, start, x, weight=14.0, name="Jump"):
    network = Network(name)
    part = Moving("Moving", network, rate=rate, start=start)
    total = Total("Total", network, jump=part.jump, x=x, weight=weight)
    network.track("x", total.x)
    return network, total


def track(result, name="x"):
    return np.asarray(result["tracked"][name]["values"], dtype=float)


@pytest.mark.parametrize("x, rate", [(0.0, 200.0), (0.0, -200.0), (0.01, 200.0), (5.0, 200.0),
                                      (-3.0, 4.0e5)])
def test_the_unknown_makes_up_for_a_jump_within_one_step(route, x, rate):
    network, total = moving(rate, 0.5, x)
    result = Transient(network).solve(dt=0.05, t_final=1.0, history="tracked")
    time = np.asarray(result["time"], dtype=float)
    expected = np.where(time > 0.5 + 1e-9, x - rate / 14.0, x)
    np.testing.assert_allclose(track(result), expected, rtol=1e-7, atol=1e-7)
    assert len(time) == 21


def test_a_jump_from_zero_takes_no_shorter_step_and_no_other_solver(route):
    network, total = moving(200.0, 0.5, 0.0)
    solver = Transient(network)
    result = solver.solve(dt=0.05, t_final=1.0, history="tracked")
    np.testing.assert_allclose(np.diff(result["time"]), 0.05, rtol=1e-9)
    assert solver.step_solver.engine_statistics["fallbacks"] == 0


def test_a_jump_in_a_small_unknown_of_a_large_total(route):
    # The total is a thousand, and a millionth of it: the unknown is weighed a millionfold.
    network, total = moving(1000.0, 0.5, 0.0, weight=1.0e6)
    Transient(network).solve(dt=0.05, t_final=1.0)
    assert total.x.value == pytest.approx(-1.0e-3, rel=1e-7)

