"""How long a rate takes to feed back into what it is the rate of: where and how it is measured.

The sled of test_short_steps.py reads its acceleration at a point that shifts with that
acceleration. A step of about the feedback time cannot be taken with backward differences,
so the time has to be known wherever such a step comes up: in any units, with or without
``initialize()``, after a switch that changes nothing in that part of the model, next to
another rate that steadies the difference, and for the substeps of a step of a chosen accuracy.
"""

import warnings

import numpy as np
import pytest

from fullflow import Balance, Component, Network, Sequence, State, Transient
from fullflow.Engine import runtime
from fullflow.Solvers import rates

REACH, CURVE, RAMP = 2.0e-4, 5.0e-5, 4.0
DT, KEPT = 0.05, 0.3
# The feedback of the rates at the kept time, with the thrust raised by half.
FEEDBACK = REACH + 2.0 * CURVE * 1.5 * (1.0 + RAMP * KEPT)


@pytest.fixture(params=["compiled", "python"])
def route(request, monkeypatch):
    """Steps on compiled code, or as a network that cannot be compiled takes them."""
    if request.param == "compiled":
        pytest.importorskip("llvmlite")
    else:
        monkeypatch.setattr(runtime, "COMPILED", False)
    return request.param


class Sled(Component):
    """Momentum driven by a thrust that grows with time and that a command raises; and a clock."""

    def __init__(self, name, network, momentum, clock, command, unit, gain, force=None, one=None):
        self.setup()

    def evaluate_states(self):
        self.force.value = (self.unit.value * (1.0 + self.gain.value * self.command.value)
                            * (1.0 + RAMP * self.clock.value))
        self.one.value = 1.0

    @property
    def dynamics(self):
        return [(self.momentum, self.force), (self.clock, self.one)]


class Boost:
    def __init__(self, when):
        self.when = when

    def __call__(self, t, clock, command):
        return 1.0 if clock > self.when else command


def sled(left=None, unit=1.0, gain=0.5, second=0.0):
    """The sled in units ``unit`` times the usual ones, its switch ``left`` before the kept time."""
    network = Network("Sled")
    momentum, clock, command, shift, other = State(1000.0 * unit), State(0.0), State(0.0), State(0.0), State(0.0)
    if left is not None:
        Sequence("Boost", network, target=command, inputs=[clock, command], function=Boost(KEPT - left), event=True)
    body = Sled("Sled", network, momentum=momentum, clock=clock, command=command, unit=unit, gain=gain)
    acceleration = (momentum + shift).derivative
    Balance("Shift", network, variable=shift,
            function=shift - REACH * acceleration - (CURVE / unit) * acceleration * acceleration)
    if second:
        # A lag on another quantity, which steadies its own difference.
        Balance("Other", network, variable=other, function=other + second * (2.0 * momentum + other).derivative)
    network.track("acceleration", acceleration)
    network.track("force", body.force)
    return network


def solve(network, initialize=False, **options):
    solver = Transient(network)
    if initialize:
        solver.initialize()
    result = solver.solve(dt=DT, t_final=0.5, history="tracked", **options)
    return solver, result


def tracks(result):
    return (np.asarray(result["time"], dtype=float),
            np.asarray(result["tracked"]["acceleration"]["values"], dtype=float),
            np.asarray(result["tracked"]["force"]["values"], dtype=float))


def off(result, since=KEPT - 1e-9):
    """How far the acceleration is from the force over it, at the kept points from ``since`` on."""
    t, acceleration, force = tracks(result)
    kept = t >= since
    return float(np.max(np.abs(acceleration - force)[kept] / force[kept]))


@pytest.mark.parametrize("unit", [1.0, 1e-4, 1e4])
@pytest.mark.parametrize("share", [0.9, 1.0])
def test_the_feedback_is_measured_in_any_units(route, unit, share):
    network = sled(share * FEEDBACK, unit=unit)
    solver, result = solve(network)
    context = network.__dict__["_rate_context"]
    assert 0.8 * FEEDBACK < context.feedback < 1.2 * FEEDBACK
    assert off(result) < 5e-3
    assert solver.step_solver.engine_statistics["long_rates"] >= 1


@pytest.mark.parametrize("gain", [1e-4, 0.0])
@pytest.mark.parametrize("initialize", [False, True])
def test_a_switch_that_changes_little_there_leaves_the_feedback_known(route, gain, initialize):
    """The rates hardly change at the switch: there is nothing to measure it by at that point."""
    network = sled(1e-4 * DT, gain=gain)
    solver, result = solve(network, initialize)
    assert network.__dict__["_rate_context"].feedback > 2.0e-4
    assert off(result) < 5e-3
    assert solver.step_solver.engine_statistics["long_rates"] >= 1


def test_a_rate_that_steadies_its_difference_does_not_hide_one_that_does_not(route):
    network = sled(1e-4 * DT, second=2.0e-3)
    solver, result = solve(network)
    assert network.__dict__["_rate_context"].feedback > 2.0e-4
    assert off(result) < 5e-3


def test_a_model_whose_rates_do_not_feed_back_keeps_backward_differences(route):
    """The first-order lag alone: its feedback steadies the difference at every step size."""
    network = Network("Lag")
    momentum, clock, command, other = State(1000.0), State(0.0), State(0.0), State(0.0)
    Sequence("Boost", network, target=command, inputs=[clock, command], function=Boost(KEPT - 1e-3 * DT), event=True)
    Sled("Sled", network, momentum=momentum, clock=clock, command=command, unit=1.0, gain=0.5)
    Balance("Other", network, variable=other, function=other + 2.0e-3 * (2.0 * momentum + other).derivative)
    network.track("other", other)
    solver = Transient(network)
    solver.solve(dt=DT, t_final=0.5, history="tracked")
    assert network.__dict__["_rate_context"].feedback == 0.0
    assert solver.step_solver.engine_statistics["long_rates"] == 0


@pytest.mark.parametrize("accuracy", [1e-3, 1e-5])
@pytest.mark.parametrize("left", [None, 0.6 * DT, FEEDBACK])
def test_steps_of_a_chosen_accuracy_take_no_substep_the_rates_cannot_take(route, accuracy, left):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        solver, result = solve(sled(left), accuracy=accuracy)
    t, acceleration, force = tracks(result)
    # The first point is the start as it was given.
    assert np.max(np.abs(acceleration - force)[1:] / force[1:]) < 0.02
    if left == FEEDBACK:
        # The rest of the step after the switch is too short to be cut in substeps: the run says so.
        assert any(issubclass(item.category, RuntimeWarning) for item in caught)
        assert solver.work_statistics["accuracy_missed_steps"] >= 1


def test_the_first_solve_after_initialize_is_its_repeat():
    """What the first steps of a network's first solve are held to is what every later solve holds them to."""
    pytest.importorskip("llvmlite")
    network = sled(FEEDBACK)
    solver = Transient(network)
    solver.initialize()
    start = network.snapshot()
    runs = []
    for _ in range(3):
        network.restore(start)
        runs.append(tracks(solver.solve(dt=DT, t_final=0.5, history="tracked")))
    for other in runs[1:]:
        for first, again in zip(runs[0], other):
            assert np.array_equal(first, again)


def test_the_rates_at_a_switch_are_the_same_on_both_routes(monkeypatch):
    """A look-ahead step is solved past the tolerance: what that leaves is magnified in a rate."""
    pytest.importorskip("llvmlite")
    compiled = tracks(solve(sled(-0.01 * DT))[1])
    monkeypatch.setattr(runtime, "COMPILED", False)
    python = tracks(solve(sled(-0.01 * DT))[1])
    assert np.array_equal(compiled[0], python[0])
    assert compiled[1] == pytest.approx(python[1], rel=1e-6)


@pytest.mark.parametrize("accuracy", [1e-3, 1e-5, 1e-7])
@pytest.mark.parametrize("left", [None, 0.6 * DT])
def test_steps_of_a_chosen_accuracy_are_the_same_on_both_routes(monkeypatch, accuracy, left):
    """A substep is solved until its unknowns no longer move by anything the answers are combined to reach.

    The large momentum makes the largest entry of the Balance's row say little about its
    unknown: solved to the tolerance on the rows alone, the two routes stopped at different
    points, and what they left decided which steps were taken.
    """
    pytest.importorskip("llvmlite")
    found = {}
    for compiled in (True, False):
        monkeypatch.setattr(runtime, "COMPILED", compiled)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            solver, result = solve(sled(left), accuracy=accuracy)
        work = solver.work_statistics
        found[compiled] = (tracks(result), work["implicit_step_calls"], work.get("accuracy_missed_steps", 0))
    assert found[True][1:] == found[False][1:]
    assert np.array_equal(found[True][0][0], found[False][0][0])
    assert found[True][0][1][1:] == pytest.approx(found[False][0][1][1:], rel=1e-6)


def test_a_rate_that_hardly_moved_does_not_decide_the_feedback():
    """Each rate counts by how far it moved: the second change of one that hardly did is mostly what a tolerance left."""
    context = rates.context_for(Network("Empty"), create=True)
    context.nominal_dt = 0.1
    step = rates.PROBE_FRACTION * context.nominal_dt

    def feedback(first, second):
        context.feedback = None
        count = len(first)
        context.closing(np.array(first), np.array(second), np.ones(count), np.zeros(count), 0.0, [()] * count)
        return context.feedback

    alone = feedback([1e-2], [-1.7e-4])
    assert alone == pytest.approx(step * 0.017 * 2.0 / 3.0, rel=0.05)
    # A rate that moved a thirtieth as far and came back by more than it went.
    assert feedback([1e-2, 3e-4], [-1.7e-4, -3.6e-4]) == pytest.approx(alone, rel=0.1)
    # One that steadies its difference is left out, however far it moved.
    assert feedback([1e-2, 5e-2], [-1.7e-4, 2e-2]) == pytest.approx(alone, rel=1e-12)
    # Nothing turns about: no feedback. Changes too small to go by: nothing is measured.
    assert feedback([1e-2], [1e-3]) == 0.0
    assert feedback([1e-6], [-1e-6]) is None
