"""Equations written with the rate of their own unknown, and what reads a rate at the start.

``Balance(variable=q, function=head - R * q - L * q.derivative)`` is the rate equation of
``q``: through a switch and through ``initialize()`` the flow keeps its value and its rate
changes. An equation that a rate only feeds back into weakly is solved for its unknown, as
any other. A Sequence or a Sensor that reads a rate reads the rate the start has.
"""

import math

import numpy as np
import pytest

import fullplot as fplt
from fullflow import Balance, Component, Network, Sensor, Sequence, State, StateArray, Transient
from fullflow.Engine import runtime

R, DT, WHEN = 2.0, 0.05, 0.55


@pytest.fixture(params=["compiled", "python"])
def route(request, monkeypatch):
    """Steps on compiled code, or as a network that cannot be compiled takes them."""
    if request.param == "compiled":
        pytest.importorskip("llvmlite")
    else:
        monkeypatch.setattr(runtime, "COMPILED", False)
    return request.param


class Opens:
    """The head of a line: 1 until ``when``, then 3."""

    def __init__(self, when):
        self.when = when

    def __call__(self, t, head):
        return 3.0 if t > self.when else head


def line(kind, inertia=1.0, start=0.2, initialize=False, t_final=1.0):
    """The flow of a line with inertia whose head a Sequence of ``kind`` raises at ``WHEN``."""
    network = Network("Line")
    flow, head = State(start), State(1.0)
    options = {"event": {"event": True}, "sampled": {"sample_rate": 20}, "accepted": {}, "none": None}[kind]
    if options is not None:
        Sequence("Valve", network, target=head, inputs=[head], function=Opens(WHEN), **options)
    Balance("Momentum", network, variable=flow, function=head - R * flow - inertia * flow.derivative)
    network.track("flow", flow)
    network.track("rate", flow.derivative)
    solver = Transient(network)
    if initialize:
        solver.initialize()
    result = solver.solve(dt=DT, t_final=t_final, history="tracked")
    return (np.asarray(result["time"], dtype=float),
            np.asarray(result["tracked"]["flow"]["values"], dtype=float),
            np.asarray(result["tracked"]["rate"]["values"], dtype=float))


def exact(t, start=0.2, inertia=1.0):
    """The flow with the head raised at ``WHEN``."""
    before = 0.5 + (start - 0.5) * math.exp(-R * min(t, WHEN) / inertia)
    return before if t <= WHEN else 1.5 + (before - 1.5) * math.exp(-R * (t - WHEN) / inertia)


@pytest.mark.parametrize("kind", ["event", "sampled", "accepted"])
def test_an_unknown_with_its_own_rate_in_its_equation_keeps_its_value_through_a_switch(route, kind):
    t, flow, rate = line(kind)
    # The head can move the flow no faster than (3 - R * 0.2) / L = 2.6 a second.
    assert np.max(np.abs(np.diff(flow))) < 2.6 * DT
    # A command from accepted values, or from samples, acts a step late.
    assert flow[-1] == pytest.approx(exact(1.0), abs=0.08)
    after = int(np.argmax(rate > 1.5))
    # Where the head rises the rate is the one the equation gives for the flow there.
    assert rate[after] == pytest.approx((3.0 - R * flow[after]) / 1.0, rel=0.02)


def test_it_keeps_the_value_it_is_given_through_initialize(route):
    t, flow, rate = line("none", initialize=True)
    assert flow[0] == 0.2
    assert rate[0] == pytest.approx((1.0 - R * 0.2) / 1.0, rel=0.02)
    # Without a switch the flow goes on towards 1 / R.
    assert flow[-1] == pytest.approx(0.5 + (0.2 - 0.5) * math.exp(-R * 1.0), abs=0.01)
    again = line("none")
    assert flow == pytest.approx(again[1], rel=1e-9)


def test_both_routes_take_the_switch_alike(monkeypatch):
    pytest.importorskip("llvmlite")
    compiled = line("event")
    monkeypatch.setattr(runtime, "COMPILED", False)
    python = line("event")
    assert np.array_equal(compiled[0], python[0])
    assert compiled[1] == pytest.approx(python[1], rel=1e-9)
    assert compiled[2] == pytest.approx(python[2], rel=1e-7)


def test_an_equation_that_settles_within_a_look_ahead_step_is_solved_for_its_unknown(route):
    """Its unknown is at the new head over the resistance as soon as the head rises, as before."""
    t, flow, rate = line("event", inertia=2.0e-4)
    switched = int(np.argmax(flow > 1.0))
    # The first point kept after the head rose, a hundredth of a step after it.
    assert WHEN < t[switched] < WHEN + 0.02 * DT
    assert flow[switched] == pytest.approx(1.5, abs=1e-3)
    assert flow[switched - 1] == pytest.approx(0.5, abs=1e-3)


def test_a_flow_that_starts_at_rest_keeps_its_value_too(route):
    t, flow, rate = line("event", start=0.5)
    switched = int(np.argmax(rate > 1.0))
    # The first point kept after the head rose: the flow has moved by its rate over the time since.
    assert rate[switched] == pytest.approx(2.0, rel=0.02)
    assert flow[switched] == pytest.approx(0.5 + rate[switched] * (t[switched] - t[switched - 1]), abs=1e-6)


class Follows:
    """What the flow has to be: 0.3 until ``WHEN``, then 0.8."""

    def __call__(self, t, wanted):
        return 0.8 if t > WHEN else wanted


def test_an_unknown_that_cannot_keep_its_value_moves(route):
    """A second equation says what the flow is. Kept where it was, nothing could meet it."""
    network = Network("Line")
    flow, push, wanted = State(0.3), State(0.0), State(0.3)
    Sequence("Program", network, target=wanted, inputs=[wanted], function=Follows(), event=True)
    Balance("Momentum", network, variable=flow, function=1.0 + push - R * flow - 1.0 * flow.derivative)
    Balance("Demand", network, variable=push, function=flow - wanted)
    network.track("flow", flow)
    result = Transient(network).solve(dt=DT, t_final=1.0, history="tracked")
    flow = np.asarray(result["tracked"]["flow"]["values"], dtype=float)
    assert flow[0] == pytest.approx(0.3)
    assert flow[-1] == pytest.approx(0.8)


def test_each_member_of_a_group_keeps_its_value(route):
    network = Network("Lines")
    flows, head = StateArray([State(0.2), State(0.3), State(0.1)]), State(1.0)
    inertia = np.array([1.0, 2.0, 0.5])
    Sequence("Valve", network, target=head, inputs=[head], function=Opens(WHEN), event=True)
    Balance("Momentum", network, variable=flows, function=head - R * flows - inertia * flows.derivative)
    network.track("flows", flows)
    result = Transient(network).solve(dt=DT, t_final=1.0, history="tracked")
    values = np.asarray(result["tracked"]["flows"]["values"], dtype=float)
    assert np.max(np.abs(np.diff(values, axis=0))) < 2.8 / 0.5 * DT
    time = np.asarray(result["time"], dtype=float)
    at = int(np.argmin(np.abs(time - WHEN)))
    # No member is at the new head over the resistance where the head rises.
    assert np.all(values[at + 1] < 1.0)


def test_an_equation_of_the_rate_of_a_rate_keeps_its_unknown(route):
    """m x'' = force - k x, written with the rate of the rate of its unknown."""
    network = Network("Spring")
    x, force = State(0.0), State(0.0)
    Sequence("Push", network, target=force, inputs=[force], function=lambda t, f: 4.0 if t > 0.25 else f, event=True)
    Balance("Motion", network, variable=x, function=force - 4.0 * x - 1.0 * x.derivative.derivative)
    network.track("x", x)
    result = Transient(network).solve(dt=0.01, t_final=1.0, history="tracked")
    x = np.asarray(result["tracked"]["x"]["values"], dtype=float)
    # It does not jump to force / k = 1 where the force comes on; it swings towards it.
    assert np.max(np.abs(np.diff(x))) < 0.05
    assert np.max(x) > 0.5


# ---- What reads a rate at the start -------------------------------------------------------

class Decay(Component):
    """dx/dt = -3 x (1 + gain), from x = 2."""

    def __init__(self, name, network, x, gain, x_dot=None):
        self.setup()

    def evaluate_states(self):
        self.x_dot.value = -3.0 * self.x.value * (1.0 + self.gain.value)

    @property
    def dynamics(self):
        return [(self.x, self.x_dot)]


def settles(t, rate, gain, line):
    return 1.0 if rate > line else gain


def decay(quantity, reader, initialize=False):
    """A decay whose gain a Sequence raises once its rate has passed a line, at t = ln(2) / 3."""
    network = Network("Decay")
    x, gain = State(2.0), State(0.0)
    Decay("Decay", network, x=x, gain=gain)
    rate = (x if quantity == "x" else x * x).derivative
    line_at = -3.0 if quantity == "x" else -6.0
    acts = lambda t, r, g: settles(t, r, g, line_at)
    if reader == "event":
        Sequence("Settled", network, target=gain, inputs=[rate, gain], function=acts, event=True)
    elif reader == "accepted":
        Sequence("Settled", network, target=gain, inputs=[rate, gain], function=acts)
    else:
        trace = fplt.Trace(x=[0.0, 10.0], y=[line_at, line_at], name="Line", role="blueline")
        Sensor("Gauge", network, reading=rate, conditions=trace)
    network.track("gain", gain)
    network.track("rate", rate)
    solver = Transient(network)
    if initialize:
        solver.initialize()
    result = solver.solve(dt=0.02, t_final=0.5, history="tracked")
    return (np.asarray(result["time"], dtype=float),
            {name: np.asarray(entry["values"], dtype=float) for name, entry in result["tracked"].items()},
            result["events"])


@pytest.mark.parametrize("quantity", ["x", "x*x"])
@pytest.mark.parametrize("reader, initialize", [("event", False), ("event", True), ("accepted", False)])
def test_a_sequence_that_reads_a_rate_reads_the_rate_of_the_start(route, quantity, reader, initialize):
    t, values, events = decay(quantity, reader, initialize)
    assert values["gain"][0] == 0.0
    assert values["rate"][0] == pytest.approx(-6.0 if quantity == "x" else -24.0, rel=0.01)
    first = float(t[int(np.argmax(values["gain"] > 0.5))])
    assert 0.22 < first < 0.27
    assert all(record["time"] > 0.2 for record in events["sequence"])


def test_a_sensor_line_on_a_rate_is_passed_where_the_rate_passes_it(route):
    t, values, events = decay("x*x", "sensor")
    fired = [event["time"] for event in events["sensor"]]
    assert len(fired) == 1
    index = int(np.argmin(np.abs(t - fired[0])))
    # The rate of a step is passed the line at the kept time of the event, and not before it.
    assert values["rate"][index] > -6.0 > values["rate"][index - 1]


def test_a_sequence_that_reads_no_rate_starts_as_it_did(route):
    """Its first command comes from what the States hold before anything is evaluated."""
    network = Network("Decay")
    x, gain = State(2.0), State(0.0)
    Decay("Decay", network, x=x, gain=gain)
    Sequence("Low", network, target=gain, inputs=[x, gain], function=lambda t, x, g: 1.0 if x < 1.0 else g, event=True)
    network.track("gain", gain)
    network.track("rate", x.derivative)
    result = Transient(network).solve(dt=0.02, t_final=0.5, history="tracked")
    gain = np.asarray(result["tracked"]["gain"]["values"], dtype=float)
    assert gain[0] == 0.0 and gain[-1] == 1.0
    assert len(result["events"]["sequence"]) == 1
