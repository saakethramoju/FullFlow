"""``.derivative``: the rate of change of a quantity, tracked or read back into the equations.

Compiled code and Python give the same rates, whatever the history a solve keeps, and
the rates are the ones the model's own solution has.
"""

import numpy as np
import pytest

from fullflow import Balance, Component, Map, Network, State, Transient
from fullflow.Engine import runtime

RATE = 3.0


@pytest.fixture(params=["compiled", "python"])
def route(request, monkeypatch):
    """Steps on compiled code, or as a network that cannot be compiled takes them."""
    if request.param == "compiled":
        pytest.importorskip("llvmlite")
    else:
        monkeypatch.setattr(runtime, "COMPILED", False)
    return request.param


def in_python(monkeypatch, solve):
    """What ``solve`` gives with every step taken in Python."""
    monkeypatch.setattr(runtime, "COMPILED", False)
    try:
        return solve()
    finally:
        monkeypatch.undo()


class Decay(Component):
    """dx/dt = -RATE * x."""

    def __init__(self, name, network, x, x_dot=None):
        self.setup()

    def evaluate_states(self):
        self.x_dot.value = -RATE * self.x.value

    @property
    def dynamics(self):
        return [(self.x, self.x_dot)]


def rates_of_a_decay(history="tracked"):
    network = Network("Decay")
    x, square = State(2.0), State(4.0)
    Decay("Decay", network, x=x)
    Balance("Square", network, variable=square, function=square - x * x)
    network.track("first", (x * x).derivative)
    network.track("second of a formula", (x * x).derivative.derivative)
    network.track("second of an unknown", square.derivative.derivative)
    network.track("third of an integrated State", x.derivative.derivative.derivative)
    result = Transient(network).solve(dt=0.01, t_final=0.1, history=history)
    times = np.asarray(result["time"], dtype=float)
    return times, {name: np.asarray(entry["values"], dtype=float) for name, entry in result["tracked"].items()}


@pytest.mark.parametrize("history", ["tracked", "full"])
def test_a_rate_of_a_rate_is_the_same_on_compiled_steps(history, monkeypatch):
    pytest.importorskip("llvmlite")
    times, found = rates_of_a_decay(history)
    _, expected = in_python(monkeypatch, lambda: rates_of_a_decay(history))
    for name, values in expected.items():
        assert np.max(np.abs(found[name] - values)) <= 1e-9 * np.max(np.abs(values)), name
    # And they are the rates of the decay itself, as closely as steps of this size give them.
    x = 2.0 * np.exp(-RATE * times)
    second = 4.0 * RATE ** 2 * x * x
    assert np.max(np.abs(found["second of a formula"][3:] - second[3:])) < 0.1 * np.max(second)


class Decays(Component):
    """Three States that decay at rates 1, 2 and 3."""

    def __init__(self, name, network, a, b, c, a_dot=None, b_dot=None, c_dot=None):
        self.setup()

    def evaluate_states(self):
        self.a_dot.value = -1.0 * self.a.value
        self.b_dot.value = -2.0 * self.b.value
        self.c_dot.value = -3.0 * self.c.value

    @property
    def dynamics(self):
        return [(self.a, self.a_dot), (self.b, self.b_dot), (self.c, self.c_dot)]


def decays_with_a_map(track_rate):
    network = Network("Edge")
    a, b, c = State(10.0), State(10.0), State(10.0)
    Decays("Decays", network, a=a, b=b, c=c)
    # The Map's input starts at the last point of its axis and falls from there.
    curve = Map("Curve", network, inputs={"alpha": b / 10.0}, axes={"alpha": [0.0, 0.25, 0.5, 0.75, 1.0]},
                outputs={"cd": [0.0, 0.1, 0.4, 0.5, 2.0]})
    network.track("a", a)
    if track_rate:
        network.track("cd rate", curve.cd.derivative)
    result = Transient(network).solve(dt=0.05, t_final=0.2, history="tracked")
    return (np.asarray(result["time"], dtype=float),
            np.asarray(result["tracked"]["a"]["values"], dtype=float))


@pytest.mark.parametrize("track_rate", [False, True])
def test_a_rate_estimate_that_needs_python_leaves_the_network_where_it_was(route, track_rate):
    """The look-ahead steps of a rate may reach beyond a Map's axis; the run still starts at its start."""
    times, a = decays_with_a_map(track_rate)
    assert np.allclose(times, [0.0, 0.05, 0.1, 0.15, 0.2], rtol=0.0, atol=1e-12)
    assert a[-1] == pytest.approx(10.0 / 1.05 ** 4, rel=1e-9)


class Mover(Component):
    """A State that moves at a given speed."""

    def __init__(self, name, network, x, speed, x_dot=None):
        self.setup()

    def evaluate_states(self):
        self.x_dot.value = self.speed.value

    @property
    def dynamics(self):
        return [(self.x, self.x_dot)]


def test_a_tracked_rate_of_a_map_output_at_the_end_of_its_axis_is_solved(route):
    network = Network("One")
    x = State(1.0)
    Mover("Mover", network, x=x, speed=State(-0.5))
    curve = Map("Curve", network, inputs={"alpha": x}, axes={"alpha": [0.0, 0.25, 0.5, 0.75, 1.0]},
                outputs={"cd": [0.0, 0.1, 0.4, 0.5, 2.0]})
    network.track("x", x)
    network.track("cd rate", curve.cd.derivative)
    result = Transient(network).solve(dt=0.05, t_final=0.2, history="tracked")
    assert np.allclose(result["time"], [0.0, 0.05, 0.1, 0.15, 0.2], rtol=0.0, atol=1e-12)
    # cd falls by 1.5 over 0.25 of alpha, and alpha by 0.5 a second.
    assert np.asarray(result["tracked"]["cd rate"]["values"], dtype=float)[1:] == pytest.approx(-3.0, rel=1e-6)


class Spring(Component):
    """A mass on a spring."""

    def __init__(self, name, network, x, v, k=4.0, c=0.3, x_dot=None, v_dot=None):
        self.setup()

    def evaluate_states(self):
        self.x_dot.value = self.v.value
        self.v_dot.value = -self.k.value * self.x.value - self.c.value * self.v.value

    @property
    def dynamics(self):
        return [(self.x, self.x_dot), (self.v, self.v_dot)]


class Label(Component):
    """Runs in Python at every evaluation: it formats a string."""

    def __init__(self, name, network, value, out=None):
        self.text = ""
        self.setup()

    def evaluate_states(self):
        self.text = "x = %.3f" % self.value.value
        self.out.value = 2.0 * self.value.value


@pytest.mark.parametrize("extra", [None, Label])
def test_a_repeat_of_a_model_that_reads_a_rate_is_the_first_solve(extra, route):
    """Also where a component runs in Python, so that the general loop takes the steps on compiled equations:
    whether the equations hold the step size is known before the first step of every solve."""
    network = Network("Lag")
    x, lag = State(1.0), State(0.0)
    Spring("Mass", network, x=x, v=State(0.0))
    Balance("Lag", network, variable=lag, function=0.2 * lag.derivative - (x - lag))
    if extra is not None:
        extra("Extra", network, value=x)
    network.track("lag", lag)
    solver = Transient(network)
    start = network.snapshot()
    found = []
    for _ in range(3):
        network.restore(start)
        found.append(np.asarray(solver.solve(dt=0.01, t_final=1.0, history="tracked")["tracked"]["lag"]["values"]))
    assert np.array_equal(found[1], found[0]) and np.array_equal(found[2], found[0])


class Still(Component):
    """A value worked out from the time, and its rate: a network with no unknown."""

    def __init__(self, name: str, network: Network, gain: State, out: State = None, rate: State = None):
        self.setup()

    def evaluate_states(self):
        self.out.value = self.gain.value * np.sin(self.network.time.value)
        self.rate.value = self.out.derivative.value


@pytest.mark.parametrize("accuracy", [None, 1e-6])
def test_a_network_with_no_unknown_reads_a_rate(accuracy, route):
    """The compiled steps of such a network have no unknown to index with: the solve stopped there."""
    network = Network("Still")
    part = Still("Still", network, gain=3.0)
    Transient(network).solve(dt=0.1, t_final=2.0, accuracy=accuracy, history="tracked")
    assert part.out.value == pytest.approx(3.0 * np.sin(2.0), rel=1e-12)
    # A rate over the last step without an accuracy, and the rate at the end with one.
    assert part.rate.value == pytest.approx(3.0 * np.cos(2.0), rel=0.15 if accuracy is None else 1e-3)
