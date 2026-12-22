"""What a step is held to must not depend on a step before it, nor on a point that cannot be evaluated.

A row of the equations counts as solved against the largest entry of its row of the
iteration matrix. A matrix that kept the entries of a very short step, or that held rows
standing in for a point the model could not be evaluated at, made every later step count
as solved where it stood.
"""

import numpy as np
import pytest

from fullflow import Balance, Component, Map, Network, Sequence, State, Transient
from fullflow.Engine import runtime
from fullflow.Solvers.transient.operations import _reads_dt

DT = 0.05
R, L, START = 2.0, 1.0, 0.2


@pytest.fixture(params=["compiled", "python"])
def route(request, monkeypatch):
    """Steps on compiled code, or as a network that cannot be compiled takes them."""
    if request.param == "compiled":
        pytest.importorskip("llvmlite")
    else:
        monkeypatch.setattr(runtime, "COMPILED", False)
    return request.param


def tracks(network, t_final):
    solver = Transient(network)
    result = solver.solve(dt=DT, t_final=t_final, history="tracked")
    return (solver, np.asarray(result["time"], dtype=float),
            {name: np.asarray(entry["values"], dtype=float) for name, entry in result["tracked"].items()})


@pytest.mark.parametrize("ramp", [1e-3, 1e-5, 1e-7, 1e-9])
def test_a_step_change_written_as_a_short_ramp_leaves_the_steps_after_it_solved(route, ramp):
    """L q' = head - R q, with the head stepped from 1 to 3 over ``ramp`` seconds at t = 0.3."""
    network = Network("Line")
    flow, head = State(START), State(1.0)
    Sequence("Valve", network, target=head, times=[0.0, 0.3, 0.3 + ramp, 2.0], values=[1.0, 1.0, 3.0, 3.0])
    Balance("Momentum", network, variable=flow, function=head - R * flow - L * flow.derivative)
    network.track("flow", flow)
    network.track("rate", flow.derivative)
    network.track("head", head)
    solver, t, found = tracks(network, 1.0)
    by_hand = [START]
    for i in range(1, len(t)):
        h = t[i] - t[i - 1]
        by_hand.append((by_hand[-1] + h * found["head"][i] / L) / (1.0 + h * R / L))
    # Backward Euler worked out by hand over the same steps, and the Balance at every kept point.
    assert found["flow"] == pytest.approx(np.array(by_hand), abs=1e-6)
    assert np.max(np.abs(found["head"] - R * found["flow"] - L * found["rate"])[1:]) < 1e-5


class Sled(Component):
    def __init__(self, name, network, momentum, clock, command, force=None, one=None):
        self.setup()

    def evaluate_states(self):
        self.force.value = (1.0 + 0.5 * self.command.value) * (1.0 + 4.0 * self.clock.value)
        self.one.value = 1.0

    @property
    def dynamics(self):
        return [(self.momentum, self.force), (self.clock, self.one)]


class Boost:
    def __init__(self, when):
        self.when = when

    def __call__(self, t, clock, command):
        return 1.0 if clock > self.when else command


@pytest.mark.parametrize("after", [5e-7, 5e-8, 5e-9])
def test_a_switch_right_after_a_kept_time_leaves_the_rates_after_it_right(route, after):
    """The sled of test_short_steps.py, whose acceleration feeds back into what it is the rate of."""
    network = Network("Sled")
    momentum, clock, command, shift = State(1000.0), State(0.0), State(0.0), State(0.0)
    Sequence("Boost", network, target=command, inputs=[clock, command], function=Boost(0.3 + after), event=True)
    body = Sled("Sled", network, momentum=momentum, clock=clock, command=command)
    acceleration = (momentum + shift).derivative
    Balance("Shift", network, variable=shift,
            function=shift - 2.0e-4 * acceleration - 5.0e-5 * acceleration * acceleration)
    network.track("acceleration", acceleration)
    network.track("force", body.force)
    solver, t, found = tracks(network, 0.5)
    for when in (0.35, 0.5):
        i = int(np.argmin(np.abs(t - when)))
        assert found["acceleration"][i] == pytest.approx(found["force"][i], rel=0.01)


class Decay(Component):
    def __init__(self, name, network, x, rate, x_dot=None):
        self.setup()

    def evaluate_states(self):
        self.x_dot.value = -self.rate.value * self.x.value

    @property
    def dynamics(self):
        return [(self.x, self.x_dot)]


@pytest.mark.parametrize("top", [1.5, 1.0])
def test_a_map_input_at_the_end_of_its_axis_does_not_loosen_another_equation(route, top):
    """x starts at ``top`` at the latest, the end of the Map's axis; y = x * x is another equation."""
    network = Network("Edge")
    x, y = State(1.0), State(0.0)
    Decay("Decay", network, x=x, rate=0.5)
    curve = Map("Curve", network, inputs={"alpha": x}, axes={"alpha": [0.0, 0.25, 0.5, 0.75, top]},
                outputs={"cd": [0.0, 0.1, 0.4, 0.5, 2.0]})
    Balance("Y", network, variable=y, function=y - x * x)
    network.track("x", x)
    network.track("y", y)
    network.track("cd", curve.cd)
    solver, t, found = tracks(network, 0.5)
    assert np.max(np.abs(found["y"] - found["x"] ** 2)[1:]) < 1e-6


class Opens:
    def __call__(self, t, level, valve):
        return 1.0 if level < 4.2 else valve


class Tank(Component):
    """A level that falls at a rate its own valve doubles."""

    def __init__(self, name, network, level, valve, level_dot=None, held=None):
        self.setup()

    def evaluate_states(self):
        self.level_dot.value = -0.5 * self.level.value * (1.0 + self.valve.value)
        self.held.value = 0.0

    @property
    def dynamics(self):
        return [(self.level, self.level_dot)]


class TankWithStep(Tank):
    """The same, with an equation of its own that holds the step size."""

    def evaluate_states(self):
        self.level_dot.value = -0.5 * self.level.value * (1.0 + self.valve.value)
        self.held.value = self.level.value * self.dt


def tank(kind):
    network = Network("Tank")
    level, valve, meter = State(5.0), State(0.0), State(0.0)
    Sequence("Valve", network, target=valve, inputs=[level, valve], function=Opens(), event=True)
    body = kind("Tank", network, level=level, valve=valve)
    Balance("Meter", network, variable=meter, function=meter - body.held - level)
    network.track("level", level)
    network.track("meter", meter)
    return tracks(network, 1.0)


def test_a_matrix_is_moved_to_another_step_size_where_only_integrated_states_hold_it(monkeypatch):
    monkeypatch.setattr(runtime, "COMPILED", False)
    assert not _reads_dt(Tank)
    solver, t, found = tank(Tank)
    assert solver.step_solver.engine_statistics["rescales"] > 0
    assert found["meter"][1:] == pytest.approx(found["level"][1:], rel=1e-7)


def test_a_component_that_reads_the_step_size_has_its_matrix_made_anew(route):
    assert _reads_dt(TankWithStep)
    solver, t, found = tank(TankWithStep)
    assert solver.step_solver.engine_statistics["rescales"] == 0
    # The meter reads the level and what a step holds of it: the size of each step, and
    # nothing where the valve opens, which takes no time.
    over = np.abs(found["meter"][1:] - found["level"][1:] * (1.0 + np.diff(t)))
    none = np.abs(found["meter"][1:] - found["level"][1:])
    assert np.max(np.minimum(over, none)) < 1e-6
    assert np.count_nonzero(none < 1e-6) == 1


def test_a_model_that_reads_a_rate_has_its_matrix_made_anew(monkeypatch):
    monkeypatch.setattr(runtime, "COMPILED", False)
    network = Network("Meter")
    x, gain, y = State(2.0), State(0.0), State(-24.0)

    class Faster(Component):
        def __init__(self, name, network, x, gain, x_dot=None):
            self.setup()

        def evaluate_states(self):
            self.x_dot.value = -3.0 * self.x.value * (1.0 + self.gain.value)

        @property
        def dynamics(self):
            return [(self.x, self.x_dot)]

    Sequence("Switch", network, target=gain, inputs=[gain], function=lambda t, g: 0.5 if t > 0.27 else g, event=True)
    Faster("Decay", network, x=x, gain=gain)
    power = x * x
    Balance("Meter", network, variable=y, function=y - power.derivative)
    network.track("y", y)
    network.track("rate", power.derivative)
    solver, t, found = tracks(network, 1.0)
    assert solver.step_solver.engine_statistics["rescales"] == 0
    # The unknown is the rate it is defined to equal at every kept point.
    assert found["y"][1:] == pytest.approx(found["rate"][1:], rel=1e-5)


class Faster(Component):
    def __init__(self, name, network, x, gain, x_dot=None):
        self.setup()

    def evaluate_states(self):
        self.x_dot.value = -3.0 * self.x.value * (1.0 + self.gain.value)

    @property
    def dynamics(self):
        return [(self.x, self.x_dot)]


class Late:
    def __init__(self, when):
        self.when = when

    def __call__(self, t, gain):
        return 0.5 if t > self.when else gain


@pytest.mark.parametrize("left", [1e-2, 1e-5, 1e-7])
def test_an_unknown_defined_as_a_rate_is_that_rate_at_the_end_of_a_very_short_step(route, left):
    """A switch located ``left`` seconds before a kept time leaves a step that long."""
    network = Network("Meter")
    x, gain, y = State(2.0), State(0.0), State(-24.0)
    Sequence("Switch", network, target=gain, inputs=[gain], function=Late(0.3 - left), event=True)
    Faster("Decay", network, x=x, gain=gain)
    power = x * x
    Balance("Meter", network, variable=y, function=y - power.derivative)
    network.track("y", y)
    network.track("rate", power.derivative)
    solver, t, found = tracks(network, 1.0)
    assert found["y"][1:] == pytest.approx(found["rate"][1:], rel=1e-5)


@pytest.mark.parametrize("left", [0.6, 1e-4, 1e-5])
@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_a_rate_that_feeds_back_is_right_at_the_end_of_a_very_short_step(route, sign, left):
    """shift = sign * (c a + d a a), a the rate of momentum + shift: a lag (-1) or the sled (+1).

    The switch is located ``left`` steps before the kept time 0.3. With the lag the step that
    is left has a solution, however short it is, and a matrix made with a difference step of
    the usual length says nothing about it.
    """
    network = Network("Sled")
    momentum, clock, command, shift = State(1000.0), State(0.0), State(0.0), State(0.0)
    Sequence("Boost", network, target=command, inputs=[clock, command], function=Boost(0.3 - left * DT), event=True)
    body = Sled("Sled", network, momentum=momentum, clock=clock, command=command)
    acceleration = (momentum + shift).derivative
    Balance("Shift", network, variable=shift,
            function=shift - sign * (2.0e-4 * acceleration + 5.0e-5 * acceleration * acceleration))
    network.track("acceleration", acceleration)
    network.track("force", body.force)
    network.track("shift", shift)
    solver, t, found = tracks(network, 0.6)
    a, force, moved = found["acceleration"], found["force"], found["shift"]
    after = t >= 0.3 - 1e-9
    # Where the acceleration has to be: the force and the lag of the shift, which rises 1.5 times as fast.
    expected = force + sign * (2.0e-4 + 1.0e-4 * force) * 6.0
    assert a[after] == pytest.approx(expected[after], rel=0.01)
    # The Balance as it is written, at every kept point from there on.
    assert np.max(np.abs(moved - sign * (2.0e-4 * a + 5.0e-5 * a * a))[after]) < 1e-6


def test_plain_steps_read_their_own_step_size_after_a_step_taken_in_python(monkeypatch):
    """A component that reads ``self.dt`` reads the step of the loop, not of the step before it."""
    pytest.importorskip("llvmlite")
    from fullflow.Solvers.transient.switching import Leave, Switching

    compiled_solve = Switching._solve
    left = []

    def no_short_step(self, t_new, dt, rtol, *arguments, **options):
        if dt < 0.5 * DT:
            left.append(dt)
            raise Leave("a short step is taken in Python")
        return compiled_solve(self, t_new, dt, rtol, *arguments, **options)

    monkeypatch.setattr(Switching, "_solve", no_short_step)
    solver, t, found = tank(TankWithStep)
    assert left
    over = np.abs(found["meter"][1:] - found["level"][1:] * (1.0 + np.diff(t)))
    none = np.abs(found["meter"][1:] - found["level"][1:])
    assert np.max(np.minimum(over, none)) < 1e-6


def test_a_first_solve_decides_as_its_repeats_do_what_its_steps_are_held_to():
    """The sled, solved, restored and solved again without ``initialize()``: the same numbers."""
    pytest.importorskip("llvmlite")
    network = Network("Sled")
    momentum, clock, command, shift = State(1000.0), State(0.0), State(0.0), State(0.0)
    Sequence("Boost", network, target=command, inputs=[clock, command], function=Boost(0.3 - 5.3e-4), event=True)
    body = Sled("Sled", network, momentum=momentum, clock=clock, command=command)
    acceleration = (momentum + shift).derivative
    Balance("Shift", network, variable=shift,
            function=shift - 2.0e-4 * acceleration - 5.0e-5 * acceleration * acceleration)
    network.track("acceleration", acceleration)
    network.track("shift", shift)
    solver = Transient(network)
    start = network.snapshot()
    runs = []
    for _ in range(3):
        network.restore(start)
        result = solver.solve(dt=DT, t_final=0.5, history="tracked")
        runs.append({name: np.asarray(entry["values"], dtype=float) for name, entry in result["tracked"].items()})
    for name in runs[0]:
        assert np.array_equal(runs[0][name], runs[1][name])
        assert np.array_equal(runs[1][name], runs[2][name])


@pytest.mark.parametrize("accuracy", [None, 1e-5])
def test_steps_that_are_held_more_closely_stay_on_compiled_code(accuracy):
    """Look-ahead steps, a very short step and the substeps of a chosen accuracy: none is handed to Python."""
    pytest.importorskip("llvmlite")
    network = Network("Sled")
    momentum, clock, command, shift = State(1000.0), State(0.0), State(0.0), State(0.0)
    Sequence("Boost", network, target=command, inputs=[clock, command], function=Boost(0.3 - 1e-4 * DT), event=True)
    body = Sled("Sled", network, momentum=momentum, clock=clock, command=command)
    acceleration = (momentum + shift).derivative
    Balance("Shift", network, variable=shift,
            function=shift + 2.0e-4 * acceleration + 5.0e-5 * acceleration * acceleration)
    network.track("acceleration", acceleration)
    solver = Transient(network)
    solver.initialize()
    options = {} if accuracy is None else {"accuracy": accuracy}
    solver.solve(dt=DT, t_final=0.5, history="tracked", **options)
    special = solver._cache().__dict__["_plain_steps"][1].special
    assert special is not None and special.leaves == {}
    assert solver.step_solver.work_statistics["scipy_solves"] == 0
