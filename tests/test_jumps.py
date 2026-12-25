"""A value that jumps within one step, and a start at which something is already changing.

``Moving`` stands still and then moves at a constant rate, so its rate jumps from zero to
that rate in one step. ``Total`` integrates a total that does not change, of which the rate
is a part: its unknown has to make up for the jump within that step.
"""

import math
import warnings

import numpy as np
import pytest

from fullflow import Component, Network, State, Transient
from fullflow.Exceptions import TransientStepError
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


def test_a_jump_from_zero_is_taken_in_the_step_that_was_asked_for(route):
    network, total = moving(200.0, 0.5, 0.0)
    result = Transient(network).solve(dt=0.05, t_final=1.0, history="tracked")
    np.testing.assert_allclose(np.diff(result["time"]), 0.05, rtol=1e-9)


@pytest.mark.parametrize("more", [{"accuracy": 1e-5}, {"rtol": 1e-11}, {"history": "full"}])
def test_a_jump_from_zero_with_other_settings(route, more):
    network, total = moving(200.0, 0.5, 0.0)
    result = Transient(network).solve(dt=0.05, t_final=1.0, **more)
    assert total.x.value == pytest.approx(-200.0 / 14.0, rel=1e-9)
    assert len(result["time"]) == 21


def test_the_step_after_a_jump_is_an_ordinary_one(route):
    # Only the step with the jump needs the other size; the steps after it are solved as any.
    network, total = moving(200.0, 0.5, 0.0)
    solver = Transient(network)
    solver.solve(dt=0.05, t_final=0.55)
    assert solver.step_solver.work_statistics["scipy_solves"] > 0
    solver.solve(dt=0.05, t_final=0.75)
    assert total.x.value == pytest.approx(-200.0 / 14.0, rel=1e-9)
    assert solver.step_solver.work_statistics["scipy_solves"] == 0


def test_a_step_that_no_size_solves_still_says_so(route):
    # Nothing can make up for this jump: the unknown has no part in the total.
    network, total = moving(200.0, 0.5, 0.0, weight=0.0)
    with pytest.raises(TransientStepError, match="Transient timestep failed"):
        Transient(network).solve(dt=0.05, t_final=1.0)


def test_a_jump_in_a_small_unknown_of_a_large_total(route):
    # The total is a thousand, and a millionth of it: the unknown is weighed a millionfold.
    network, total = moving(1000.0, 0.5, 0.0, weight=1.0e6)
    Transient(network).solve(dt=0.05, t_final=1.0)
    assert total.x.value == pytest.approx(-1.0e-3, rel=1e-7)


@pytest.mark.parametrize("x, rate", [(5.0, 160.0), (5.0, 100.0), (-5.0, -160.0), (0.5, 15.0), (5.0, 140.0)])
def test_a_first_guess_on_the_other_side_of_zero_is_solved(route, x, rate):
    # The total was 14 x; the first guess of the step with the jump puts it at 14 x - rate,
    # across zero and no further from it than twice what it was.
    network, total = moving(-rate, 0.5, x)
    result = Transient(network).solve(dt=0.05, t_final=1.0, history="tracked")
    assert total.x.value == pytest.approx(x + rate / 14.0, rel=1e-7, abs=1e-7)
    assert len(result["time"]) == 21


class Draining(Component):
    """A total of an unknown and a rate that falls with both of them."""

    def __init__(self, name: str, network: Network, jump: State, x: State, q: State, k: State, total: State = None,
                 out: State = None):
        self.setup()

    def evaluate_states(self):
        self.total.value = 14.0 * self.x.value + self.jump.value
        self.out.value = -self.q.value * self.jump.value - self.k.value * self.x.value

    @property
    def dynamics(self):
        return [(self.x, self.total, self.out)]


@pytest.mark.parametrize("rate, q, k", [(200.0, 10.0, 1000.0), (200.0, 2.0, 100.0), (30.0, 5.0, 200.0)])
def test_a_jump_whose_change_turns_about_on_the_way_is_solved_as_it_was(route, rate, q, k):
    # The first guess of the step with the jump has the total far from what was stored and
    # its change of the other sign than at the solution. The usual size takes that in its
    # stride, and a size that left the new value out did not: no step is cut short here.
    network = Network("Draining")
    part = Moving("Moving", network, rate=rate, start=0.5)
    total = Draining("Draining", network, jump=part.jump, x=0.0, q=q, k=k)
    network.track("x", total.x)
    network.track("jump", part.jump)
    result = Transient(network).solve(dt=0.05, t_final=1.0, history="tracked")
    x, jump = track(result), track(result, "jump")
    assert len(x) == 21
    expected = (14.0 * x[:-1] + jump[:-1] - jump[1:] - 0.05 * q * jump[1:]) / (14.0 + 0.05 * k)
    np.testing.assert_allclose(x[1:], expected, rtol=1e-7, atol=1e-7)


class Wave(Component):
    """Moves as a sine, and gives its rate."""

    def __init__(self, name: str, network: Network, amplitude: State, phase: State, position: State = None,
                 jump: State = None):
        self.setup()

    def evaluate_states(self):
        self.position.value = self.amplitude.value * math.sin(0.5 * self.network.time.value + self.phase.value)
        self.jump.value = self.position.derivative.value


class Leaking(Component):
    """A total of an unknown and a rate, which falls with the unknown."""

    def __init__(self, name: str, network: Network, jump: State, x: State, k: State, total: State = None,
                 leak: State = None):
        self.setup()

    def evaluate_states(self):
        self.total.value = self.x.value + self.jump.value
        self.leak.value = -self.k.value * self.x.value

    @property
    def dynamics(self):
        return [(self.x, self.total, self.leak)]


@pytest.mark.parametrize("amplitude, phase, k", [(1000.0, 0.3, 2.0), (1000.0, 0.3, 50.0), (1.0e4, math.pi / 2, 2.0),
                                                 (1.0e4, math.pi / 2, 20.0), (1.0e5, math.pi / 2, 2.0), (30.0, 0.3, 2.0)])
def test_a_large_rate_inside_an_integrated_quantity_is_found_at_the_start(route, amplitude, phase, k):
    # The first look ahead for the rate sees it appear in the total all at once: a jump of
    # the total as large as the rate, from a total of 5.
    network = Network("Wave")
    wave = Wave("Wave", network, amplitude=amplitude, phase=phase)
    part = Leaking("Leaking", network, jump=wave.jump, x=5.0, k=k)
    network.track("x", part.x)
    network.track("jump", wave.jump)
    result = Transient(network).solve(dt=0.05, t_final=0.5, history="tracked")
    x, jump = track(result), track(result, "jump")
    assert len(x) == 11
    # Each step keeps the total but for what leaks: x1 + jump1 - (x0 + jump0) = -dt k x1.
    expected = (x[:-1] + jump[:-1] - jump[1:]) / (1.0 + 0.05 * k)
    np.testing.assert_allclose(x[1:], expected, rtol=1e-6, atol=1e-6 * amplitude)
    assert jump[0] == pytest.approx(0.5 * amplitude * math.cos(phase), rel=1e-3, abs=1e-3 * amplitude)


# ---- A value that keeps jumping, in a run of a chosen accuracy ----------------------------

def ramp(rate=25000.0, name="Ramp From Zero"):
    """The total of ``Total`` with a part that a schedule ramps up from zero, and then holds."""
    from fullflow import Sequence

    network = Network(name)
    jump = State(0.0)
    Sequence("Ramp", network, target=jump, times=[0.0, 0.2, 5.0], values=[0.0, 0.2 * rate, 0.2 * rate])
    total = Total("Total", network, jump=jump, x=0.0)
    network.track("x", total.x)
    network.track("jump", jump)
    return network, total


@pytest.mark.parametrize("accuracy", [1e-3, 1e-5, 1e-7])
def test_a_ramp_from_zero_is_followed_as_closely_as_asked(route, accuracy):
    # Every substep inside the ramp starts with the total far from the zero that was stored.
    network, total = ramp()
    solver = Transient(network)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = solver.solve(dt=0.05, t_final=1.0, accuracy=accuracy, history="tracked")
    np.testing.assert_allclose(track(result), -track(result, "jump") / 14.0, rtol=1e-9, atol=1e-9)
    assert total.x.value == pytest.approx(-5000.0 / 14.0, rel=1e-10)
    assert len(result["time"]) == 21
    work = solver.step_solver.work_statistics
    assert work.get("accuracy_missed_steps", 0) == 0
    # A substep takes a few evaluations, and none goes down to the smallest step first.
    assert work["residual_calls"] <= 400
    assert work["scipy_solves"] == 0


def test_a_ramp_from_zero_without_an_accuracy_ends_where_it_should(route):
    network, total = ramp()
    Transient(network).solve(dt=0.05, t_final=1.0)
    assert total.x.value == pytest.approx(-5000.0 / 14.0, rel=1e-9)


@pytest.mark.parametrize("rate", [200.0, 3000.0])
def test_a_jump_from_zero_in_a_run_of_a_chosen_accuracy_takes_few_evaluations(route, rate):
    network, total = moving(rate, 0.5, 0.0)
    solver = Transient(network)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        solver.solve(dt=0.05, t_final=1.0, accuracy=1e-5)
    assert total.x.value == pytest.approx(-rate / 14.0, rel=1e-9)
    assert solver.step_solver.work_statistics["residual_calls"] <= 600


class Tank(Component):
    """A mass that leaves at the rate of an outflow."""

    def __init__(self, name: str, network: Network, outflow: State, mass: State = 160.0, mass_rate: State = None):
        self.setup()

    def evaluate_states(self):
        self.mass_rate.value = -self.outflow.value

    @property
    def dynamics(self):
        return [(self.mass, self.mass_rate)]


class Rocket(Component):
    """Its momentum is that of the vehicle, and of the fluid that moves inside of it."""

    def __init__(self, name: str, network: Network, tank: Component, outflow: State, dry: State = 200.0,
                 velocity: State = 0.0, momentum: State = None):
        self.setup()

    def evaluate_states(self):
        self.momentum.value = ((self.dry.value + self.tank.mass.value) * self.velocity.value
                               - 60.0 * self.tank.mass.derivative.value)

    @property
    def dynamics(self):
        force = 600.0 * self.outflow.value - 9.81 * (self.dry.value + self.tank.mass.value)
        return [(self.velocity, self.momentum, force - self.outflow.value * self.velocity.value)]


def rocket(unit=1.0):
    """The rocket with its masses in units of ``1 / unit`` kilograms."""
    from fullflow import Sequence

    network = Network("Rocket")
    outflow = State(0.0)
    Sequence("Valve", network, target=outflow, times=[0.0, 0.2, 10.0], values=[0.0, 15.0 * unit, 15.0 * unit])
    tank = Tank("Tank", network, outflow=outflow, mass=160.0 * unit)
    return network, tank, Rocket("Rocket", network, tank=tank, outflow=outflow, dry=200.0 * unit)


@pytest.mark.parametrize("accuracy, close", [(1e-3, 1e-4), (1e-5, 1e-6), (1e-7, 1e-7)])
def test_a_momentum_that_starts_between_one_and_two_times_what_it_is_measured_against(route, accuracy, close):
    # As the valve opens, the fluid that starts to move puts the momentum at 60 times the
    # outflow at once, from zero, while gravity changes it the other way by somewhat less.
    network, tank, body = rocket()
    solver = Transient(network)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        solver.solve(dt=0.1, t_final=1.0, accuracy=accuracy)
    # The outflow is 75 t up to 0.2 s and 15 from then on, and the velocity follows
    # (200 + m) v' = 600 u - 9.81 (200 + m) - 60 u', worked out apart from this to twelve digits.
    assert tank.mass.value == pytest.approx(146.5, rel=1e-9)
    assert body.velocity.value == pytest.approx(10.61924676, rel=close)
    work = solver.step_solver.work_statistics
    assert work.get("accuracy_missed_steps", 0) == 0
    assert work["residual_calls"] <= 2500
    assert work["scipy_solves"] == 0


@pytest.mark.parametrize("unit, dt", [(1.0e6, 0.005), (1.0e9, 0.001), (1.0e-6, 0.1), (1.0e3, 0.05)])
def test_the_rocket_in_other_units(route, unit, dt):
    # In milligrams the momentum is a million times the number it is in kilograms, and a size
    # of 1 for its equation would ask for more than rounding leaves.
    network, tank, body = rocket(unit)
    solver = Transient(network)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        solver.solve(dt=dt, t_final=1.0, accuracy=1e-5)
    assert tank.mass.value == pytest.approx(146.5 * unit, rel=1e-9)
    assert body.velocity.value == pytest.approx(10.61924676, rel=1e-6)
    assert solver.step_solver.work_statistics.get("accuracy_missed_steps", 0) == 0


@pytest.mark.parametrize("new, stored, flux, far", [
    (450.0, 0.0, -353.0, True),         # the rocket: between one and two times the change, which goes the other way
    (82.4, -67.6, -17.6, True),
    (1250.0, 0.0, 0.0, True),           # the ramp: nothing says where to go
    (-1250.0, 0.0, 0.0, True),
    (250.0, 100.0, 10.0, True),
    (100.0, 100.0, 2.0, False),         # a first guess that is the stored value
    (95.0, 100.0, 2.0, False),
    (100.0, 100.0, -300.0, False),      # the change sets the size, not the new value
    (0.9, 0.0, 0.0, False),             # below 1 the size is 1
    (1.0, 0.0, 0.0, False),
    (3.0, 0.0, 2.0, True),
])
def test_when_the_new_value_sets_the_size(new, stored, flux, far):
    from fullflow.Solvers.transient.operations import sets_the_size

    assert sets_the_size(new, stored, flux) is far


# ---- A start at which something is already changing ------------------------------------

@pytest.mark.parametrize("starts", [0, 1, 2])
def test_a_start_that_is_already_moving_keeps_its_unknown(route, starts):
    # The rate is 12 from the first instant on, so the total holds it from the start.
    network, total = moving(12.0, 0.0, 5.0, name="Already Moving")
    solver = Transient(network)
    for _ in range(starts):
        solver.initialize()
        assert total.x.value == pytest.approx(5.0, abs=1e-7)
    result = solver.solve(dt=0.05, t_final=1.0, history="tracked")
    np.testing.assert_allclose(track(result), 5.0, atol=1e-7)


def test_initialize_changes_nothing_of_a_run_that_is_already_moving(route):
    tracks = []
    for starts in (0, 1):
        network, total = moving(-30.0, 0.0, 2.0, name="Already Moving")
        solver = Transient(network)
        if starts:
            solver.initialize()
        tracks.append(track(solver.solve(dt=0.05, t_final=1.0, history="tracked")))
    np.testing.assert_allclose(tracks[1], tracks[0], rtol=1e-7, atol=1e-7)
    np.testing.assert_allclose(tracks[0], 2.0, atol=1e-7)


def test_a_second_solve_after_initialize_starts_where_the_first_did(route):
    network, total = moving(12.0, 0.0, 5.0, name="Already Moving")
    solver = Transient(network)
    solver.initialize()
    start = network.snapshot()
    first = track(solver.solve(dt=0.05, t_final=0.5, history="tracked"))
    network.restore(start)
    second = track(solver.solve(dt=0.05, t_final=0.5, history="tracked"))
    assert np.array_equal(first, second)
    np.testing.assert_allclose(first, 5.0, atol=1e-7)


class Carried(Component):
    """An amount that holds what is carried along with a rate, and an unknown beside it that a balance sets."""

    def __init__(self, name: str, network: Network, rate: State, level: State, share: State, amount: State = None,
                 speed: State = None, position: State = None):
        self.setup()

    def evaluate_states(self):
        self.position.value = self.rate.value * self.network.time.value
        self.speed.value = self.position.derivative.value
        self.amount.value = 3.0 * self.level.value + self.share.value + self.speed.value

    @property
    def dynamics(self):
        return [(self.level, self.amount, 0.0)]

    @property
    def balances(self):
        # The share is a quarter of the level.
        return [(self.share, self.share.value - 0.25 * self.level.value)]


@pytest.mark.parametrize("starts", [0, 1, 2])
def test_an_amount_made_of_a_rate_is_kept_as_the_start_gives_it(route, starts):
    # The start is not consistent: the share is given as 0 and has to be a quarter of the level.
    # The amount the start came with, 3 * 4 + 0 + 6 with the rate it has, is what is kept.
    network = Network("Carried")
    part = Carried("Carried", network, rate=6.0, level=4.0, share=0.0)
    solver = Transient(network)
    for _ in range(starts):
        solver.initialize()
    solver.solve(dt=0.05, t_final=0.5)
    if starts:
        assert part.level.value == pytest.approx(12.0 / 3.25, rel=1e-7)
        assert part.share.value == pytest.approx(0.25 * part.level.value, rel=1e-7)
        assert part.amount.value == pytest.approx(18.0, rel=1e-7)


class Sum(Component):
    """The total of ``Total``, with a part that a command sets."""

    def __init__(self, name: str, network: Network, jump: State, offset: State, x: State, total: State = None):
        self.setup()

    def evaluate_states(self):
        self.total.value = 14.0 * self.x.value + self.jump.value + self.offset.value

    @property
    def dynamics(self):
        return [(self.x, self.total, 0.0)]


def high(t, rate):
    return 1.0 if rate > 6.0 else 0.0


@pytest.mark.parametrize("starts", [0, 1, 2])
@pytest.mark.parametrize("kind", ["continuous", "event", "step"])
def test_a_command_that_acts_on_a_rate_is_part_of_the_start(route, kind, starts):
    # The command is 1 from the first instant on, as the rate is 12 from then on: the start
    # is the one given, with that command, however often it is initialized.
    from fullflow import Sequence

    network = Network("Commanded Start")
    part = Moving("Moving", network, rate=12.0, start=0.0, position=0.0)
    offset = State(0.0)
    more = {"continuous": {"continuous": True}, "event": {"event": True}, "step": {}}[kind]
    Sequence("Command", network, target=offset, inputs=[part.position.derivative], function=high, **more)
    total = Sum("Sum", network, jump=part.jump, offset=offset, x=5.0)
    network.track("x", total.x)
    solver = Transient(network)
    for _ in range(starts):
        solver.initialize()
        assert total.x.value == pytest.approx(5.0, abs=1e-7)
    result = solver.solve(dt=0.05, t_final=0.5, history="tracked")
    np.testing.assert_allclose(track(result), 5.0, atol=1e-7)
    assert offset.value == 1.0
    assert total.total.value == pytest.approx(83.0, rel=1e-8)


class Scaled(Component):
    """As ``Carried``, with the rate times the unknown in the amount."""

    def __init__(self, name: str, network: Network, rate: State, level: State, share: State, amount: State = None,
                 speed: State = None, position: State = None):
        self.setup()

    def evaluate_states(self):
        self.position.value = self.rate.value * self.network.time.value
        self.speed.value = self.position.derivative.value
        self.amount.value = self.level.value * (1.0 + self.speed.value) + self.share.value

    @property
    def dynamics(self):
        return [(self.level, self.amount, 0.0)]

    @property
    def balances(self):
        return [(self.share, self.share.value - 0.25 * self.level.value)]


@pytest.mark.parametrize("starts", [0, 1, 2])
def test_an_amount_is_kept_as_the_given_start_has_it_with_its_rate(route, starts):
    # The given start has an amount of 4 * (1 + 6) + 0 = 28 with the rate it has, and that is
    # kept, not what the amount is where the start was first made consistent with no rate.
    network = Network("Scaled")
    part = Scaled("Scaled", network, rate=6.0, level=4.0, share=0.0)
    solver = Transient(network)
    for _ in range(starts):
        solver.initialize()
        assert part.level.value == pytest.approx(28.0 / 7.25, rel=1e-7)
    solver.solve(dt=0.05, t_final=0.5)
    assert part.level.value == pytest.approx(28.0 / 7.25, rel=1e-7)
    assert part.amount.value == pytest.approx(28.0, rel=1e-7)
