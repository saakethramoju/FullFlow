"""A value that jumps within one step, and a start at which something is already changing.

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
