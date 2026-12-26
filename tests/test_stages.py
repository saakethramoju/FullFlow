"""Steps of a chosen accuracy taken by stages: what they cost, what they hold for, and what they leave to substeps."""

import math
import warnings

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from fullflow import Balance, Component, Network, Sequence, State, Transient
from fullflow.Solvers.transient import accurate, stages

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


def solved(network, **options):
    solver = Transient(network)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = solver.solve(history="tracked", **options)
    return solver, result, [item for item in caught if issubclass(item.category, RuntimeWarning)]


def track(result, name):
    return np.asarray(result["tracked"][name]["values"], dtype=float)


def reference(rates, start, times):
    return solve_ivp(rates, (times[0], times[-1]), start, method="Radau", rtol=1e-12, atol=1e-15, t_eval=times).y


def off(found, exact):
    """How far a series is from the exact one, against the largest the exact one gets."""
    return float(np.max(np.abs(found - exact)) / np.max(np.abs(exact)))


# ---- What the steps cost ------------------------------------------------------------------
def test_a_stiff_oscillator_is_followed_through_its_turns(route):
    """Backward Euler substeps took 55,000 evaluations for this run and ended 8 times the accuracy off."""
    network, a, b = models.relaxation(stiffness=1000.0)
    solver, result, said = solved(network, dt=100.0, t_final=3000.0, accuracy=1e-5)
    times = np.asarray(result["time"], dtype=float)
    exact = reference(lambda t, y: [y[1], 1000.0 * (1.0 - y[0] ** 2) * y[1] - y[0]], [2.0, 0.0], times)[0]
    assert off(track(result, "a"), exact) < 1e-5
    assert solver.work_statistics["residual_calls"] < 8000
    assert solver.work_statistics["accuracy_stage_steps"] > 0 and not solver.work_statistics["accuracy_substep_steps"]
    assert not said


def test_a_reaction_with_rates_far_apart_is_followed_with_few_evaluations(route):
    """Backward Euler substeps took 4,861 evaluations for an error of 1e-5, and SciPy's Radau takes 523."""
    network, amounts = models.robertson()
    solver, result, said = solved(network, dt=100.0, t_final=1000.0, accuracy=1e-5)
    times = np.asarray(result["time"], dtype=float)
    exact = reference(lambda t, y: [-0.04 * y[0] + 1e4 * y[1] * y[2], 0.04 * y[0] - 1e4 * y[1] * y[2] - 3e7 * y[1] ** 2,
                                    3e7 * y[1] ** 2], [1.0, 0.0, 0.0], times)
    for index in range(3):
        assert off(track(result, f"y{index + 1}"), exact[index]) < 1e-5
    assert solver.work_statistics["residual_calls"] < 1040
    assert not said


@pytest.mark.parametrize("accuracy", [1e-6, 1e-8, 1e-9])
def test_an_accuracy_below_the_tolerance_of_the_equations_is_reached(route, accuracy):
    """Substeps were solved less closely than these accuracies need, and the run did not say so."""
    network, amounts = models.robertson()
    solver, result, said = solved(network, dt=100.0, t_final=1000.0, accuracy=accuracy)
    times = np.asarray(result["time"], dtype=float)
    exact = reference(lambda t, y: [-0.04 * y[0] + 1e4 * y[1] * y[2], 0.04 * y[0] - 1e4 * y[1] * y[2] - 3e7 * y[1] ** 2,
                                    3e7 * y[1] ** 2], [1.0, 0.0, 0.0], times)
    worst = max(off(track(result, f"y{index + 1}"), exact[index]) for index in range(3))
    assert worst < accuracy or said


def test_a_start_off_the_curve_the_model_settles_on_does_not_stop_the_steps(route):
    """The second unknown starts far from where the first holds it, and the results are kept 20,000 apart.

    Newton solved only steps far shorter, the general solver took the long ones, and the end
    was 13 times the accuracy off after 89,000 evaluations.
    """
    network, a, b = models.relaxation(stiffness=1.0e6)
    solver, result, said = solved(network, dt=20000.0, t_final=600000.0, accuracy=1e-5)
    exact = solve_ivp(lambda t, y: [y[1], 1.0e6 * (1.0 - y[0] ** 2) * y[1] - y[0]], (0.0, 600000.0), [2.0, 0.0],
                      method="Radau", rtol=1e-11, atol=1e-13).y[0][-1]
    assert abs(a.value - exact) / 2.0 < 1e-5
    assert solver.work_statistics["residual_calls"] < 1000 and not solver.work_statistics["scipy_solves"]
    assert not said


class Follower(Component):
    """Follows a sine at a rate that is held between -1 and 1."""

    def __init__(self, name: str, network: Network, x: State, gain: State, rate: State = None):
        self.setup()

    def evaluate_states(self):
        wanted = self.gain.value * (math.sin(2.0 * self.network.time.value) - self.x.value)
        self.rate.value = min(max(wanted, -1.0), 1.0)

    @property
    def dynamics(self):
        return [(self.x, self.rate)]


@pytest.mark.parametrize("gain, x0, dt", [(50.0, 0.5, 0.1), (5000.0, 3.0, 0.5)])
def test_a_rate_with_kinks_is_followed_as_closely_as_asked(route, gain, x0, dt):
    """Three rows of substeps agreed over a kink and were all off: 40 to 60 times the accuracy, with no warning."""
    network, x = Network("Follower"), State(x0)
    Follower("Follower", network, x=x, gain=gain)
    network.track("x", x)
    solver, result, said = solved(network, dt=dt, t_final=10.0, accuracy=1e-5)
    times = np.asarray(result["time"], dtype=float)
    exact = solve_ivp(lambda t, y: [min(max(gain * (np.sin(2.0 * t) - y[0]), -1.0), 1.0)], (0.0, 10.0), [x0],
                      method="Radau", rtol=1e-11, atol=1e-13, t_eval=times, max_step=0.01).y[0]
    assert off(track(result, "x"), exact) < 1e-5 or said


# ---- Rates of quantities that are not integrated ---------------------------------------------
class Dragged(Component):
    """x' = -x - c pull, where pull is the rate of a x^2: x' = -x / (1 + 2 a c x)."""

    def __init__(self, name: str, network: Network, x: State, pull: State, c: State, rate: State = None):
        self.setup()

    def evaluate_states(self):
        self.rate.value = -self.x.value - self.c.value * self.pull.value

    @property
    def dynamics(self):
        return [(self.x, self.rate)]


def dragged(a=0.5, c=0.4):
    """The model above, and an unknown that a Balance holds to the rate it reads."""
    network, x, y = Network("Dragged"), State(2.0), State(0.0)
    pull = (a * x * x).derivative
    Dragged("Dragged", network, x=x, pull=pull, c=c)
    Balance("Pull", network, variable=y, function=y - pull)
    network.track("x", x)
    network.track("y", y)
    return network


def test_a_rate_read_in_the_equations_is_the_slope_of_the_stages(route):
    """A rate over a substep is a backward difference; the stages give the slope of their own curve."""
    a, c = 0.5, 0.4
    solver, result, said = solved(dragged(a, c), dt=0.25, t_final=4.0, accuracy=1e-6)
    times = np.asarray(result["time"], dtype=float)
    exact = reference(lambda t, x: [-x[0] / (1.0 + 2.0 * a * c * x[0])], [2.0], times)[0]
    assert off(track(result, "x"), exact) < 1e-6
    # The unknown that a Balance holds to the rate, from the first kept point on: the start is as it was given.
    pull = 2.0 * a * exact * (-exact / (1.0 + 2.0 * a * c * exact))
    assert off(track(result, "y")[1:], pull[1:]) < 1e-5
    work = solver.work_statistics
    assert work["accuracy_stage_steps"] > 0 and not work["accuracy_substep_steps"]
    assert "accuracy_substeps_reason" not in work and not said


def test_stages_take_the_same_steps_on_compiled_code_and_in_python(monkeypatch):
    pytest.importorskip("llvmlite")
    from fullflow.Engine import runtime

    def both(build, **options):
        compiled = solved(build(), **options)
        monkeypatch.setattr(runtime, "COMPILED", False)
        python = solved(build(), **options)
        monkeypatch.setattr(runtime, "COMPILED", True)
        return compiled, python

    for build, names, options in (
            (lambda: models.relaxation(stiffness=1000.0)[0], ["a"], dict(dt=100.0, t_final=3000.0, accuracy=1e-5)),
            (dragged, ["x", "y"], dict(dt=0.25, t_final=4.0, accuracy=1e-6)),
            (meter, ["total"], dict(dt=0.25, t_final=4.0, accuracy=1e-6))):
        compiled, python = both(build, **options)
        assert compiled[0].work_statistics["accuracy_stage_steps"] == python[0].work_statistics["accuracy_stage_steps"]
        for name in names:
            first, second = track(compiled[1], name), track(python[1], name)
            assert np.max(np.abs(first - second)) <= 1e-9 * np.max(np.abs(first)), name


# ---- What a component carries on from the last accepted step ------------------------------------
class Meter(Component):
    """A level that decays; and what it has lost since a switch came on, carried on from the last accepted step."""

    def __init__(self, name: str, network: Network, level: State, on: State, total: State = None, rate: State = None):
        self.setup()

    def evaluate_states(self):
        self.rate.value = -0.5 * self.level.value
        if self.on.value > 0.5:
            self.total.value = self.total.previous + (self.level.value - self.level.previous)
        else:
            self.total.value = 7.0

    @property
    def dynamics(self):
        return [(self.level, self.rate)]


def meter():
    network, level, on = Network("Meter"), State(4.0), State(0.0)
    body = Meter("Meter", network, level=level, on=on)
    Sequence("Switch", network, on, function=lambda t, level, command: 1.0 if level < 3.0 else command,
             inputs=[level, on], event=True)
    network.track("level", level)
    network.track("total", body.total)
    return network


def test_what_is_carried_on_from_the_last_accepted_step_is_right_at_every_stage(route):
    """``total.previous`` and ``level.previous`` are of the step before, whichever way the step is taken."""
    solver, result, said = solved(meter(), dt=0.25, t_final=4.0, accuracy=1e-6)
    times = np.asarray(result["time"], dtype=float)
    level, total = track(result, "level"), track(result, "total")
    assert off(level, 4.0 * np.exp(-0.5 * times)) < 1e-6
    came_on = 2.0 * math.log(4.0 / 3.0)
    after = times > came_on + 1e-9
    assert np.any(after) and np.all(total[times < came_on - 1e-9] == 7.0)
    assert np.max(np.abs(total[after] - (7.0 + level[after] - 3.0))) < 1e-5
    assert solver.work_statistics["accuracy_stage_steps"] > 0 and not said


# ---- What is left to substeps, and what the run says of it ------------------------------------------
class Stepped(Component):
    """A decay whose component works out its own change over the step."""

    def __init__(self, name: str, network: Network, x: State, rate: State = None, moved: State = None):
        self.setup()

    def evaluate_states(self):
        self.rate.value = -3.0 * self.x.value
        self.moved.value = (self.x.value - self.x.previous) / self.dt if self.dt else 0.0

    @property
    def dynamics(self):
        return [(self.x, self.rate)]


def test_a_component_that_reads_the_step_size_keeps_its_substeps_and_the_statistics_say_so(route):
    network, x = Network("Stepped"), State(2.0)
    Stepped("Stepped", network, x=x)
    network.track("x", x)
    solver, result, said = solved(network, dt=0.1, t_final=2.0, accuracy=1e-6)
    times = np.asarray(result["time"], dtype=float)
    assert off(track(result, "x"), 2.0 * np.exp(-3.0 * times)) < 1e-6
    work = solver.work_statistics
    assert work["accuracy_stage_steps"] == 0 and work["accuracy_substep_steps"] >= len(times) - 1
    assert "step size" in work["accuracy_substeps_reason"]


def test_where_the_stages_get_nowhere_substeps_take_the_steps(route, monkeypatch):
    monkeypatch.setattr(stages.Stages, "attempt", lambda self, *given: None)
    network, x = models.decay(x0=2.0, rate=3.0)
    solver, result, said = solved(network, dt=0.1, t_final=1.0, accuracy=1e-6)
    times = np.asarray(result["time"], dtype=float)
    assert off(track(result, "x"), 2.0 * np.exp(-3.0 * times)) < 1e-6
    work = solver.work_statistics
    assert work["accuracy_stage_steps"] == 0 and work["accuracy_substep_steps"] >= 10


def test_substeps_that_cannot_be_solved_closely_enough_are_told_of_when_the_run_ends(route, monkeypatch):
    """Where the accuracy is close to how closely the equations are solved, the combined answer can be off by more."""
    monkeypatch.setattr(accurate.AccurateSteps, "by_stages", lambda self: "substeps are asked for")
    from fullflow.Solvers.transient import switching

    monkeypatch.setattr(switching.Switching, "by_stages", lambda self: "substeps are asked for")
    # As if no substep could be solved more closely than a tenth of the accuracy.
    monkeypatch.setattr(accurate.Control, "LOOSE", 1.0e-4)
    network, x = models.decay(x0=2.0, rate=3.0)
    solver, result, said = solved(network, dt=0.1, t_final=1.0, accuracy=1e-6)
    assert len(said) == 1 and "too close" in str(said[0].message)
    work = solver.work_statistics
    assert work["accuracy_loose_steps"] >= 10 and work["accuracy_loosest"] == pytest.approx(1e-9)
    assert work["accuracy_substeps_reason"] == "substeps are asked for"


# ---- Bounds, and the general solver on compiled rows ----------------------------------------------
def test_an_unknown_that_comes_to_rest_on_its_bound_does_not_stop_the_steps(route):
    """The tank is empty at t = 8 and stays so: a move of the stages that leads below nothing ends at nothing."""
    network, height = Network("Draining Tank"), State(4.0, bounds=(0.0, None))
    models.DrainingTank("Tank", network, height=height, k=0.5)
    network.track("height", height)
    solver, result, said = solved(network, dt=0.5, t_final=12.0, accuracy=1e-5)
    times = np.asarray(result["time"], dtype=float)
    exact = np.where(times < 8.0, (2.0 - 0.25 * times) ** 2, 0.0)
    assert np.max(np.abs(track(result, "height") - exact)) < 4.0 * 1e-4
    assert np.all(track(result, "height") >= 0.0)
    assert solver.work_statistics["residual_calls"] < 4000


def test_the_general_solver_takes_its_stages_on_compiled_rows(monkeypatch):
    """Where the compiled step loop is not used, the rows of a step by stages are still those of compiled code."""
    pytest.importorskip("llvmlite")
    from fullflow.Solvers.transient import lane

    compiled = solved(dragged(), dt=0.25, t_final=4.0, accuracy=1e-6)
    monkeypatch.setattr(lane, "ENABLED", False)
    general = solved(dragged(), dt=0.25, t_final=4.0, accuracy=1e-6)
    assert general[0].work_statistics["accuracy_stage_steps"] == compiled[0].work_statistics["accuracy_stage_steps"] > 0
    assert general[0].step_solver.engine_statistics["python_points"] == 0
    for name in ("x", "y"):
        first, second = track(compiled[1], name), track(general[1], name)
        assert np.max(np.abs(first - second)) <= 1e-9 * np.max(np.abs(first)), name


# ---- What a reviewer found ---------------------------------------------------------------------
class Lag(Component):
    """x follows a sine with a time constant far shorter than the results are kept at."""

    def __init__(self, name: str, network: Network, x: State, fast: State, rate: State = None):
        self.setup()

    def evaluate_states(self):
        self.rate.value = -self.fast.value * (self.x.value - math.sin(3.0 * self.network.time.value))

    @property
    def dynamics(self):
        return [(self.x, self.rate)]


def test_a_first_step_far_longer_than_the_input_changes_in_is_not_taken_whole(route):
    """The first step of a run was judged a second time, more kindly: one step of 20 was 8,500 times the accuracy off."""
    network, x = Network("Lag"), State(0.0)
    Lag("Lag", network, x=x, fast=30.0)
    network.track("x", x)
    solver, result, said = solved(network, dt=20.0, t_final=20.0, accuracy=1e-5)
    exact = reference(lambda t, y: [-30.0 * (y[0] - np.sin(3.0 * t))], [0.0], np.array([0.0, 20.0]))[0][-1]
    assert abs(x.value - exact) < 1e-5 or said


class Delayed(Component):
    """A rate that reads its State a step ago: right only as the steps get shorter, which substeps make up for."""

    def __init__(self, name: str, network: Network, x: State, rate: State = None):
        self.setup()

    def evaluate_states(self):
        self.rate.value = -self.x.value + 0.5 * self.x.previous

    @property
    def dynamics(self):
        return [(self.x, self.rate)]


def test_a_rate_that_reads_the_step_before_keeps_its_substeps(route):
    """Held through a step by stages, the value of the step before left the answer 180 times the accuracy off."""
    network, x = Network("Delayed"), State(1.0)
    Delayed("Delayed", network, x=x)
    network.track("x", x)
    solver, result, said = solved(network, dt=0.25, t_final=4.0, accuracy=1e-5)
    times = np.asarray(result["time"], dtype=float)
    assert off(track(result, "x"), np.exp(-0.5 * times)) < 1e-5
    work = solver.work_statistics
    assert work["accuracy_stage_steps"] == 0 and "step before" in work["accuracy_substeps_reason"]
    assert work["residual_calls"] < 1500


def test_an_equation_that_sets_the_rate_of_its_own_unknown_comes_to_its_curve(route):
    """s starts at nothing, off the curve it settles on within a hundredth of the first step: 2.5 % off before."""
    tau = 1.0e-4
    network, m, s = Network("Settles"), State(1.0), State(0.0)
    models.Decay("Decay", network, x=m, rate=1.0)
    Balance("Settle", network, variable=s, function=s + tau * (2.0 * m + s).derivative)
    network.track("s", s)
    solver, result, said = solved(network, dt=0.01, t_final=0.1, accuracy=1e-5)
    times = np.asarray(result["time"], dtype=float)
    # s' = -(s + 2 tau m') / tau with m = exp(-t): s = 2 tau / (1 - tau) (exp(-t) - exp(-t / tau)).
    exact = 2.0 * tau / (1.0 - tau) * (np.exp(-times) - np.exp(-times / tau))
    assert np.max(np.abs(track(result, "s") - exact)[1:]) < 1e-5 * 1e-3


def test_steps_that_a_located_switch_put_back_are_not_counted(route, monkeypatch):
    import test_accuracy

    taken = []
    accepted = stages.Stages.accepted
    monkeypatch.setattr(stages.Stages, "accepted", lambda self, route, end: (taken.append(end), accepted(self, route, end))[1])
    solver = Transient(test_accuracy.thermostat(True))
    result = solver.solve(dt=0.25, t_final=3.0, history="tracked", accuracy=1e-6)
    counted = solver.work_statistics["accuracy_stage_steps"]
    # Every result but the first is the end of a step, and the steps of the search are not among them.
    assert len(result["time"]) - 1 <= counted < len(taken)
