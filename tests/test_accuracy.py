"""``Transient.solve(accuracy=...)``: steps chosen so the error of each stays below the setting."""

import math
import warnings

import numpy as np
import pytest

from fullflow import Component, Network, Sequence, State, Transient

import models


@pytest.fixture(params=["compiled", "python"])
def route(request, monkeypatch):
    """Steps on compiled code, or as a network that cannot be compiled takes them."""
    if request.param == "compiled":
        pytest.importorskip("llvmlite")
    else:
        from fullflow.Engine import runtime

        monkeypatch.setattr(runtime, "COMPILED", False)
    return request.param


def track(result, name):
    return np.asarray(result["tracked"][name]["values"], dtype=float)


def worst(result, name, exact):
    times = np.asarray(result["time"], dtype=float)
    answer = exact(times)
    return float(np.max(np.abs(track(result, name) - answer)) / np.max(np.abs(answer)))


CASES = {
    "decay": (lambda: models.decay(x0=2.0, rate=3.0), "x", lambda t: 2.0 * np.exp(-3.0 * t), 0.1, 2.0),
    "oscillator": (lambda: models.oscillator(frequency=2.0), "x", lambda t: np.cos(2.0 * t), 0.1, 6.0),
    # h' = -k sqrt(h) gives sqrt(h) = sqrt(h0) - k t / 2.
    "draining tank": (lambda: models.draining_tank(h0=4.0, k=0.5), "height",
                      lambda t: (2.0 - 0.25 * t) ** 2, 0.25, 4.0),
    # The pressure is the unknown and the mass is what is stored: p' = -k R T p / V.
    "gas bottle": (lambda: models.gas_bottle(), "pressure",
                   lambda t: 2.0e6 * np.exp(-1.0e-7 * 287.0 * 300.0 / 0.05 * t), 0.5, 10.0),
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_the_error_falls_as_the_setting_is_tightened(name, route):
    build, tracked, exact, dt, t_final = CASES[name]
    errors = []
    for accuracy in (None, 1e-3, 1e-5, 1e-7, 1e-9):
        network = build()[0]
        result = Transient(network).solve(dt=dt, t_final=t_final, history="tracked", accuracy=accuracy)
        # Results are kept at the same times with and without it.
        assert np.allclose(result["time"], np.arange(len(result["time"])) * dt, rtol=0.0, atol=1e-9)
        errors.append(worst(result, tracked, exact))
    plain, rest = errors[0], errors[1:]
    assert rest[0] < 0.1 * plain
    # Each setting is met, and a closer one is no further off than rounding.
    for accuracy, error in zip((1e-3, 1e-5, 1e-7, 1e-9), rest):
        assert error < accuracy, (name, accuracy, error)
    assert all(later <= 1.001 * earlier + 1e-12 for earlier, later in zip(rest, rest[1:])), (name, rest)


def test_an_algebraic_unknown_is_as_accurate_as_the_states_it_follows(route):
    network, x, y, mean = models.stiff_pair(fast=50.0, slow=1.0)
    result = Transient(network).solve(dt=0.1, t_final=2.0, history="tracked", accuracy=1e-7)
    times = np.asarray(result["time"], dtype=float)
    exact = 0.5 * (np.exp(-50.0 * times) + np.exp(-times))
    assert np.max(np.abs(track(result, "mean") - exact)) < 1e-6


def test_a_repeat_gives_the_first_result_exactly(route):
    network, x, v = models.oscillator(frequency=2.0)
    solver = Transient(network)
    start = network.snapshot()
    first = solver.solve(dt=0.1, t_final=3.0, history="tracked", accuracy=1e-6)
    network.restore(start)
    again = solver.solve(dt=0.1, t_final=3.0, history="tracked", accuracy=1e-6)
    for name in ("x", "v"):
        assert np.array_equal(track(first, name), track(again, name))
    # A full history holds the same values.
    network.restore(start)
    full = solver.solve(dt=0.1, t_final=3.0, history="full", accuracy=1e-6)
    assert np.array_equal(track(first, "x"), np.asarray(full["tracked"]["x"]["values"], dtype=float))


class Heater(Component):
    """A room that loses heat to 0 degrees and gains it from a heater that is on or off."""

    def __init__(self, name, network, temperature, power, loss, temperature_dot=None):
        self.setup()

    def evaluate_states(self):
        self.temperature_dot.value = self.power.value - self.loss.value * self.temperature.value

    @property
    def dynamics(self):
        return [(self.temperature, self.temperature_dot)]


def thermostat(event):
    network = Network("Thermostat")
    temperature, power = State(15.0), State(0.0)
    Heater("Room", network, temperature=temperature, power=power, loss=0.5)

    def switch(t, measured, command):
        if measured < 18.0:
            return 20.0
        if measured > 22.0:
            return 0.0
        return command

    Sequence("Thermostat", network, power, function=switch, inputs=[temperature, power], event=event)
    network.track("temperature", temperature)
    network.track("power", power)
    return network


def test_a_located_switch_is_found_as_closely_as_the_steps_are_taken(route):
    """With event=True the heater goes off where the room reaches 22 degrees."""
    network = thermostat(True)
    result = Transient(network).solve(dt=0.25, t_final=3.0, history="tracked", accuracy=1e-7)
    times = np.asarray(result["time"], dtype=float)
    power = track(result, "power")
    # T' = 20 - T / 2 from 15 degrees: T = 40 - 25 exp(-t / 2) reaches 22 at 2 ln(25 / 18).
    expected = 2.0 * math.log(25.0 / 18.0)
    off = times[np.argmax(power == 0.0)]
    assert off == pytest.approx(expected, abs=1e-5)
    before = times <= expected
    exact = 40.0 - 25.0 * np.exp(-0.5 * times[before])
    assert np.max(np.abs(track(result, "temperature")[before] - exact)) < 1e-5


def test_a_command_from_accepted_values_acts_when_results_are_kept(route):
    """Without event or sample_rate the thermostat acts once for each dt, as it does in plain steps."""
    network = thermostat(False)
    result = Transient(network).solve(dt=0.25, t_final=3.0, history="tracked", accuracy=1e-7)
    times = np.asarray(result["time"], dtype=float)
    temperature, power = track(result, "temperature"), track(result, "power")
    # The command kept at each time is held until the next, and the room follows its equation exactly.
    for i in range(len(times) - 1):
        target = 2.0 * power[i]
        expected = target + (temperature[i] - target) * math.exp(-0.5 * (times[i + 1] - times[i]))
        assert temperature[i + 1] == pytest.approx(expected, abs=2e-5), i
    assert 0.0 in power and 20.0 in power


class Talkative(Component):
    def __init__(self, name, network, x, x_dot=None):
        self.setup()

    def evaluate_states(self):
        print("", end="")
        self.x_dot.value = -self.x.value

    @property
    def dynamics(self):
        return [(self.x, self.x_dot)]


def test_a_network_that_is_not_all_compiled_is_solved_as_closely():
    """A component that prints runs in Python, and the steps are then taken in Python too."""
    errors = []
    for accuracy in (1e-3, 1e-6, 1e-9):
        network = Network("Talkative")
        x = State(1.0)
        Talkative("Talkative", network, x=x)
        network.track("x", x)
        result = Transient(network).solve(dt=0.1, t_final=1.0, history="tracked", accuracy=accuracy)
        errors.append(worst(result, "x", lambda t: np.exp(-t)))
        assert errors[-1] < 20.0 * accuracy
    assert errors[2] < errors[1] < errors[0]


def test_both_ways_of_taking_the_steps_give_the_same_answer(monkeypatch):
    pytest.importorskip("llvmlite")
    from fullflow.Engine import runtime

    def solve():
        network, x, v = models.oscillator(frequency=2.0)
        return Transient(network).solve(dt=0.1, t_final=3.0, history="tracked", accuracy=1e-7)

    compiled = solve()
    monkeypatch.setattr(runtime, "COMPILED", False)
    python = solve()
    assert np.array_equal(compiled["time"], python["time"])
    for name in ("x", "v"):
        assert np.max(np.abs(track(compiled, name) - track(python, name))) < 1e-6


def test_a_step_the_compiled_code_does_not_take_is_taken_in_python(monkeypatch):
    """The run goes on with the same accuracy, at the same times."""
    pytest.importorskip("llvmlite")
    from fullflow.Solvers.transient import lane as lane_module

    calls = []
    original = lane_module.Lane.run

    def run(self, t_final, *args, **kwargs):
        calls.append(len(calls))
        if len(calls) in (2, 3):
            return 0
        # Compiled runs stop early here, so that the two ways alternate.
        now = float(self.network.time.value)
        return original(self, min(t_final, now + 0.5), *args, **kwargs)

    monkeypatch.setattr(lane_module.Lane, "run", run)
    network, x, v = models.oscillator(frequency=2.0)
    result = Transient(network).solve(dt=0.1, t_final=3.0, history="tracked", accuracy=1e-7)
    assert len(calls) > 4
    assert np.allclose(result["time"], np.arange(31) * 0.1, rtol=0.0, atol=1e-9)
    assert worst(result, "x", lambda t: np.cos(2.0 * t)) < 2e-6


@pytest.mark.parametrize("value", [0.0, -1e-6, 1.0, 2.0])
def test_the_setting_is_a_fraction(value):
    network, x = models.decay()
    with pytest.raises(ValueError, match="accuracy"):
        Transient(network).solve(dt=0.1, t_final=1.0, accuracy=value)


def test_no_warning_where_the_accuracy_is_reached(route):
    network, x = models.decay()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        solver = Transient(network)
        solver.solve(dt=0.1, t_final=1.0, history="tracked", accuracy=1e-6)
    assert "accuracy_missed_steps" not in solver.work_statistics


class Line:
    """A route for ``Control`` over y' = -rate y, whose substeps are backward Euler steps worked out here.

    A substep shorter than ``floor`` or longer than ``ceiling`` does not converge, and neither
    does one between the two lengths of ``gap``.
    """

    judged = slice(0, 1)

    def __init__(self, rate=1.0, floor=0.0, ceiling=math.inf, shortest=0.0, gap=(math.inf, math.inf)):
        self.rate, self.floor, self.ceiling, self.gap = rate, floor, ceiling, gap
        # The shortest substep that is known to be safe, as where rates feed back: none shorter is asked for.
        self.shortest = shortest
        self.t, self.y = 0.0, np.array([1.0])
        self.solves = self.singles = 0
        self.sizes = []

    def least(self):
        return self.shortest

    @staticmethod
    def by_stages():
        return "its steps are worked out with substeps here"

    @staticmethod
    def smooth():
        return None

    def mark(self):
        self.origin = self.t
        return self.t, self.y.copy()

    def again(self, start):
        self.t, self.y = start[0], start[1].copy()

    back = again

    def unknowns(self):
        return self.y.copy()

    numbers = unknowns

    def _solve(self, h):
        assert h >= self.shortest * (1.0 - 1e-12)
        if not self.floor <= h <= self.ceiling or self.gap[0] < h < self.gap[1]:
            return False
        self.y = self.y / (1.0 + self.rate * h)
        self.solves += 1
        return True

    def substeps(self, start, now, h, end, count):
        for _ in range(count):
            if not self._solve(h):
                return False
        self.t = end
        return True

    def place(self, numbers, end):
        self.sizes.append(end - self.origin)
        self.t, self.y = end, numbers.copy()
        return True

    def single(self, end, h):
        self.singles += 1
        if not self._solve(h):
            return False
        self.t = end
        return True


def control(accuracy):
    from fullflow.Solvers.transient.accurate import Control

    return Control(accuracy)


def test_the_steps_of_a_smooth_stretch_reach_the_accuracy():
    steps, route = control(1e-8), Line()
    assert steps.advance(route, 0.0, 1.0, 1.0, 1e-10)
    assert route.t == 1.0 and abs(route.y[0] - math.exp(-1.0)) < 1e-8
    assert steps.misses == 0 and route.singles == 0 and steps.missed is None and steps.coarsest is None


def test_a_stretch_whose_small_substeps_fail_is_followed_as_closely_as_it_can_be():
    """Substeps below a fifth of the stretch do not converge: five rows is all there is."""
    steps, route = control(1e-8), Line(floor=0.2)
    assert steps.advance(route, 0.0, 1.0, 1.0, 1e-10)
    assert route.t == 1.0
    # Said once, with how closely the stretch was followed; no backward Euler step was needed.
    assert steps.misses == 1 and steps.missed == 0.0 and route.singles == 0
    assert 1e-8 < steps.coarsest <= 1e-2
    error = abs(route.y[0] - math.exp(-1.0))
    assert error <= 2.0 * steps.coarsest
    # One backward Euler step would be this far off.
    assert error < 0.01 * abs(0.5 - math.exp(-1.0))


def test_where_only_the_whole_step_converges_it_is_one_backward_euler_step():
    steps, route = control(1e-6), Line(floor=0.6)
    assert steps.advance(route, 0.0, 1.0, 1.0, 1e-10)
    assert route.y[0] == 0.5 and route.t == 1.0
    assert steps.misses == 1 and route.singles == 1 and steps.coarsest == math.inf
    # What failed once is not tried again at every level: the first row, then the step itself.
    assert route.solves == 2


def test_shorter_steps_are_tried_before_a_stretch_is_one_backward_euler_step():
    """The whole stretch converges as one substep and its halves do not: a quarter of it does, in any number."""
    steps, route = control(1e-6), Line(gap=(0.3, 0.6))
    assert steps.advance(route, 0.0, 1.0, 1.0, 1e-10)
    assert route.t == 1.0 and abs(route.y[0] - math.exp(-1.0)) < 1e-6
    assert steps.misses == 0 and route.singles == 0
    assert max(route.sizes) <= 0.3


def test_no_substep_shorter_than_the_route_allows_is_asked_for():
    """As in a model whose rates feed back: a shorter substep would be solved, to a wrong answer."""
    steps, route = control(1e-6), Line(shortest=0.3)
    assert steps.advance(route, 0.0, 1.0, 1.0, 1e-10)
    assert route.t == 1.0
    # The whole way, in two rows at the most, was not close enough: the run says so.
    assert steps.misses == 1 and min(route.sizes) >= 0.3


def test_a_route_that_allows_short_substeps_is_followed_as_before():
    plain, floored = Line(), Line(shortest=1e-9)
    for route in (plain, floored):
        assert control(1e-6).advance(route, 0.0, 1.0, 1.0, 1e-10)
    assert plain.y[0] == floored.y[0] and plain.solves == floored.solves


def test_a_step_too_large_to_solve_is_cut_and_not_tried_again_at_once():
    steps, route = control(1e-6), Line(ceiling=0.05)
    assert steps.advance(route, 0.0, 1.0, 1.0, 1e-10)
    assert route.t == 1.0 and abs(route.y[0] - math.exp(-1.0)) < 1e-6
    assert steps.misses == 0 and route.singles == 0
    assert max(route.sizes) <= 0.05
    # The size that failed stays out of reach while the steps that follow are taken.
    assert steps.barrier is not None or steps.reach <= 0.05


def test_where_nothing_converges_the_stretch_is_given_up_as_it_was():
    steps, route = control(1e-6), Line(floor=2.0)
    steps.peaks = np.array([3.0])
    assert not steps.advance(route, 0.0, 1.0, 1.0, 1e-10)
    assert route.y[0] == 1.0 and route.solves == 0 and route.singles == 0
    # Nothing was taken, so nothing is said about it, and nothing was learned from it.
    assert steps.peaks[0] == 3.0 and steps.report() == (0, None, None, 0, None, (0, 0))
    assert steps.reach is None and steps.barrier is None


@pytest.mark.parametrize("history", ["tracked", "full"])
def test_after_a_located_switch_the_points_are_back_on_the_times_asked_for(route, history):
    """A switch inside a step leaves the rest of that step to take, whatever is kept of the solve."""
    result = Transient(thermostat(True)).solve(dt=0.25, t_final=3.0, history=history, accuracy=1e-6)
    times = np.asarray(result["time"], dtype=float)
    power = track(result, "power")
    on_the_grid = np.isclose(times / 0.25, np.round(times / 0.25), atol=1e-9)
    # Every time asked for is kept, and every other point is the instant of a switch.
    assert np.all(np.isin(np.round(np.arange(0.0, 3.0 + 1e-9, 0.25), 9), np.round(times, 9)))
    others = np.flatnonzero(~on_the_grid)
    assert 4 <= len(others) <= 8
    assert all(power[index] != power[index - 1] for index in others)


# ---- The same steps, however they are taken ---------------------------------------------------
# A stiff oscillator that starts off its slow curve: no backward Euler step of a second or more
# can be solved from the start by Newton, and the general solver solves one of 20 s to a point
# on the other side of the turn. SciPy's Radau at 1e-11 ends at 1.4845757.
WAYS = ("python", "compiled", "the general solver on compiled rows", "a component in python")


def relaxed(way, monkeypatch, solves=1):
    """The stiff oscillator with its steps taken one way: the tracked values of each solve."""
    from fullflow.Engine import runtime

    if way != "python":
        pytest.importorskip("llvmlite")
    series = []
    with monkeypatch.context() as patch:
        if way == "python":
            patch.setattr(runtime, "COMPILED", False)
        elif way == "the general solver on compiled rows":
            from fullflow.Solvers.transient import lane

            patch.setattr(lane, "ENABLED", False)
        elif way == "first in python":
            patch.setattr(runtime, "COMPILED", False)
        network, a, b = models.relaxation(opaque=way == "a component in python")
        solver, start = Transient(network), network.snapshot()
        for index in range(solves):
            if way == "first in python" and index == 1:
                patch.setattr(runtime, "COMPILED", True)
            network.restore(start)
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                result = solver.solve(dt=20.0, t_final=600.0, history="tracked", accuracy=1e-5)
            assert "accuracy_missed_steps" not in solver.work_statistics
            # Results are kept at the times asked for, and at no other.
            assert np.array_equal(result["time"], np.arange(31) * 20.0)
            series.append(track(result, "a"))
    return series


@pytest.mark.parametrize("way", WAYS)
def test_a_start_that_no_long_step_is_solved_from_is_taken_in_short_ones(way, monkeypatch):
    values = relaxed(way, monkeypatch)[0]
    assert abs(values[-1] - 1.4845757) < 2e-5


@pytest.mark.parametrize("way", WAYS[1:])
def test_every_way_of_taking_the_steps_takes_the_same_ones(way, monkeypatch):
    values, python = relaxed(way, monkeypatch)[0], relaxed("python", monkeypatch)[0]
    assert np.max(np.abs(values - python)) < 1e-7


@pytest.mark.parametrize("way", WAYS[:2])
def test_a_start_further_off_the_slow_curve_is_followed_too(way, monkeypatch):
    """No step longer than a thousandth of the first is solved from it. SciPy's Radau ends at 1.4814832."""
    from fullflow.Engine import runtime

    if way == "python":
        monkeypatch.setattr(runtime, "COMPILED", False)
    else:
        pytest.importorskip("llvmlite")
    network, a, b = models.relaxation(b0=-5.0)
    solver = Transient(network)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = solver.solve(dt=20.0, t_final=600.0, history="tracked", accuracy=1e-5)
    assert np.array_equal(result["time"], np.arange(31) * 20.0)
    assert abs(a.value - 1.4814832) < 2e-5


def test_a_substep_that_is_too_long_does_not_loosen_the_ones_after_it(route):
    """Newton cannot solve the first long substeps at any tolerance: the tolerance stays as it was.

    Loosened for the rest of the run, it left this answer eleven times further off than asked for.
    The amounts at the end are SciPy's, from Radau at 1e-12; its BDF agrees to 2e-11.
    """
    network, amounts = models.robertson()
    solver = Transient(network)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        solver.solve(dt=100.0, t_final=1000.0, history="tracked", accuracy=1e-7)
    exact = (0.336874530661, 2.01370231826e-06, 0.663123455637)
    for amount, answer in zip(amounts, exact):
        assert abs(amount.value - answer) < 1e-7 * max(answer, 1e-3)


def test_where_newton_solves_no_step_the_general_solver_takes_them(monkeypatch):
    """Between two of the times asked for, Newton is made to fail: the answer and the times stay."""
    from fullflow.Engine import newton, runtime
    from fullflow.Solvers.transient import accurate

    monkeypatch.setattr(runtime, "COMPILED", False)
    network, x = models.decay(x0=2.0, rate=3.0)
    original, substep, taken = newton.newton_solve, accurate.AccurateSteps._substep, []

    def failing(fun, start, **options):
        if 0.3 + 1e-9 < float(network.time.value) < 0.5 + 1e-9:
            raise newton.NewtonStalled("made to fail")
        return original(fun, start, **options)

    def watched(self, *args, **options):
        taken.append(self.general)
        return substep(self, *args, **options)

    monkeypatch.setattr(newton, "newton_solve", failing)
    monkeypatch.setattr(accurate.AccurateSteps, "_substep", watched)
    # The substeps are what is looked at.
    monkeypatch.setattr(accurate.AccurateSteps, "by_stages", lambda self: "substeps are asked for")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = Transient(network).solve(dt=0.1, t_final=1.0, history="tracked", accuracy=1e-6)
    assert True in taken and False in taken
    assert np.allclose(result["time"], np.arange(11) * 0.1, rtol=0.0, atol=1e-12)
    assert worst(result, "x", lambda t: 2.0 * np.exp(-3.0 * t)) < 2e-5


def test_a_step_that_had_to_be_made_shorter_leaves_later_results_where_they_were_asked_for(monkeypatch):
    """The first step cannot be taken whole: half of it is kept, and then the times asked for."""
    from fullflow.Engine import runtime
    from fullflow.Exceptions import TransientStepError
    from fullflow.Solvers.transient import accurate

    monkeypatch.setattr(runtime, "COMPILED", False)
    original = accurate.AccurateSteps.run_once

    def run_once(self, *, t_new, dt, **options):
        if t_new < 0.3 and dt > 0.15:
            raise TransientStepError("made to fail")
        return original(self, t_new=t_new, dt=dt, **options)

    monkeypatch.setattr(accurate.AccurateSteps, "run_once", run_once)
    network, x = models.decay(x0=2.0, rate=3.0)
    result = Transient(network).solve(dt=0.2, t_final=1.0, history="tracked", accuracy=1e-6)
    assert np.allclose(result["time"], [0.0, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0], rtol=0.0, atol=1e-12)
    assert worst(result, "x", lambda t: 2.0 * np.exp(-3.0 * t)) < 2e-5


@pytest.mark.parametrize("opaque", [False, True])
def test_a_total_that_a_component_in_python_stores_is_combined_as_any_other_is(opaque):
    """What is integrated is the answer of a step, whichever code gives it: left as the last row had it, it was 1.2 % off."""
    pytest.importorskip("llvmlite")
    network, x = models.leak(opaque=opaque)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = Transient(network).solve(dt=0.05, t_final=1.0, history="tracked", accuracy=1e-5)
    # 14 x' = -40 x - 25000 while the total is raised, and 14 x' = -40 x after it.
    rate, top = 40.0 / 14.0, -625.0 * (1.0 - math.exp(-0.2 * 40.0 / 14.0))

    def exact(t):
        return np.where(t <= 0.2, -625.0 * (1.0 - np.exp(-rate * t)), top * np.exp(-rate * (t - 0.2)))

    assert worst(result, "x", exact) < 2e-5


def test_a_first_solve_ends_where_its_repeats_do(monkeypatch):
    """Python takes a script's first solve and compiled code the ones after."""
    series = relaxed("first in python", monkeypatch, solves=3)
    assert abs(series[0][-1] - 1.4845757) < 2e-5
    assert all(np.max(np.abs(values - series[0])) < 1e-7 for values in series)
