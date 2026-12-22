"""A step much shorter than the others: the rest of a step in which a switch was located.

The model is a sled whose speed is read at a point that shifts with its acceleration.
The shift is an unknown of the solve, so the acceleration, which is the rate of change
of the speed that is read, feeds back into what it is the rate of. A backward difference
over a step as short as that feedback has no sensible solution.
"""

import numpy as np
import pytest

from fullflow import Balance, Component, Network, Sequence, State, Transient
from fullflow.Solvers import rates

REACH, CURVE, RAMP = 2.0e-4, 5.0e-5, 4.0
DT, KEPT = 0.05, 0.3
# The acceleration after the switch, at the kept time, and how long it takes to feed back there.
AFTER = 1.5 * (1.0 + RAMP * KEPT)
FEEDBACK = REACH + 2.0 * CURVE * AFTER


@pytest.fixture(params=["compiled", "python"])
def route(request, monkeypatch):
    """Steps on compiled code, or as a network that cannot be compiled takes them."""
    if request.param == "compiled":
        pytest.importorskip("llvmlite")
    else:
        from fullflow.Engine import runtime

        monkeypatch.setattr(runtime, "COMPILED", False)
    return request.param


class Sled(Component):
    """Momentum driven by a thrust that grows with time and that a command raises; and a clock."""

    def __init__(self, name, network, momentum, clock, command, force=None, one=None):
        self.setup()

    def evaluate_states(self):
        self.force.value = (1.0 + 0.5 * self.command.value) * (1.0 + RAMP * self.clock.value)
        self.one.value = 1.0

    @property
    def dynamics(self):
        return [(self.momentum, self.force), (self.clock, self.one)]


class Boost:
    """Raises the command once the clock passes ``when``."""

    def __init__(self, when):
        self.when = when

    def __call__(self, t, clock, command):
        return 1.0 if clock > self.when else command


def sled(left):
    """The sled, with its switch located ``left`` before the kept time."""
    network = Network("Sled")
    momentum, clock, command, shift = State(1000.0), State(0.0), State(0.0), State(0.0)
    Sequence("Boost", network, target=command, inputs=[clock, command], function=Boost(KEPT - left), event=True)
    body = Sled("Sled", network, momentum=momentum, clock=clock, command=command)
    acceleration = (momentum + shift).derivative
    Balance("Shift", network, variable=shift,
            function=shift - REACH * acceleration - CURVE * acceleration * acceleration)
    network.track("acceleration", acceleration)
    network.track("force", body.force)
    return network


def solve(left, history="tracked"):
    network = sled(left)
    solver = Transient(network)
    result = solver.solve(dt=DT, t_final=0.5, history=history)
    return network, solver, result


def at_kept_time(result):
    """(acceleration, force) at the kept time that follows the switch."""
    times = np.asarray(result["time"], dtype=float)
    index = int(np.argmin(np.abs(times - KEPT)))
    assert abs(times[index] - KEPT) < 1e-12
    return (float(result["tracked"]["acceleration"]["values"][index]),
            float(result["tracked"]["force"]["values"][index]))


def test_the_feedback_of_a_rate_is_measured_where_rates_are_probed(route):
    network, solver, result = solve(0.6 * DT)
    context = network.__dict__["_rate_context"]
    # At the switch the acceleration is a little under its value at the kept time.
    assert 0.8 * FEEDBACK < context.feedback < 1.2 * FEEDBACK


@pytest.mark.parametrize("share", [0.5, 0.9, 1.0, 1.1])
def test_a_step_of_about_the_feedback_takes_its_rates_over_a_probe_step(route, share):
    network, solver, result = solve(share * FEEDBACK)
    acceleration, force = at_kept_time(result)
    assert abs(acceleration - force) < 5e-3 * force
    assert solver.step_solver.engine_statistics["long_rates"] >= 1


@pytest.mark.parametrize("share", [0.5, 1.0])
def test_the_history_a_solve_keeps_does_not_change_its_rates(route, share):
    tracked = solve(share * FEEDBACK)[2]
    full = solve(share * FEEDBACK, history="full")[2]
    assert np.array_equal(np.asarray(full["time"]), np.asarray(tracked["time"]))
    for name in ("acceleration", "force"):
        assert np.asarray(full["tracked"][name]["values"], dtype=float) == pytest.approx(
            np.asarray(tracked["tracked"][name]["values"], dtype=float), rel=1e-9), name


def test_a_step_of_many_times_the_feedback_keeps_its_backward_differences(route, monkeypatch):
    left = 6.0 * FEEDBACK
    network, solver, result = solve(left)
    # The same solve with every step left to backward differences.
    monkeypatch.setattr(rates, "FEEDBACK_TIMES", None)
    plain = solve(left)[2]
    assert solver.step_solver.engine_statistics["long_rates"] == 0
    assert np.array_equal(np.asarray(result["time"]), np.asarray(plain["time"]))
    for name in ("acceleration", "force"):
        assert np.array_equal(np.asarray(result["tracked"][name]["values"]),
                              np.asarray(plain["tracked"][name]["values"]))


def test_a_short_step_newton_cannot_solve_takes_its_rates_over_a_probe_step(route, monkeypatch):
    from fullflow.Solvers.transient.operations import TransientStepSolve
    from fullflow.Solvers.transient.switching import Switching

    refused = []
    compiled_solve, engine_solve = Switching._solve, TransientStepSolve._engine_run_once

    def no_compiled_solve(self, t_new, dt, rtol, guess=None, over=0.0, fine=None):
        if dt < 0.1 * DT and not over:
            # As Newton leaves a step it cannot solve.
            refused.append(dt)
            self.why = "too many iterations"
            self.counts = (0, 0, 0)
            return False
        return compiled_solve(self, t_new, dt, rtol, guess, over, fine)

    def no_engine_solve(self, **options):
        context = self.network.__dict__.get("_rate_context")
        if options["dt"] < 0.1 * DT and context is not None and context.over is None:
            refused.append(options["dt"])
            return None
        return engine_solve(self, **options)

    # Backward differences first, whatever the feedback of the rates.
    monkeypatch.setattr(rates, "FEEDBACK_TIMES", None)
    monkeypatch.setattr(Switching, "_solve", no_compiled_solve)
    monkeypatch.setattr(TransientStepSolve, "_engine_run_once", no_engine_solve)
    network, solver, result = solve(3.0 * FEEDBACK)
    assert refused
    acceleration, force = at_kept_time(result)
    # A rate over a probe step follows the change within so short a step only in part.
    assert abs(acceleration - force) < 1e-2 * force
    assert solver.step_solver.engine_statistics["long_rates"] >= 1


def test_rates_are_listed_in_the_order_they_were_made():
    network = sled(0.5 * DT)
    extra = [(State(float(index)) * 2.0).derivative for index in range(6)]
    context = rates.context_for(network, create=True)
    for quantity in extra:
        context.bind(rates._source_of(quantity))
    nodes = [rates._source_of(quantity) for quantity in extra]
    listed = context.ordered({id(node): 0.0 for node in reversed(nodes)})
    assert listed == [id(node) for node in nodes]
    # Whatever order the keys come in, and wherever the nodes lie in memory.
    shuffled = sorted(nodes, key=lambda node: -id(node))
    assert context.ordered({id(node): 0.0 for node in shuffled}) == listed


def test_newton_starts_again_where_a_kept_matrix_led_it_away(monkeypatch):
    """The general step: a failed solve that began with a matrix made elsewhere begins again without it."""
    from fullflow.Engine import newton, runtime
    from fullflow.Solvers.transient.operations import TransientStepSolve

    monkeypatch.setattr(runtime, "COMPILED", False)
    calls = []
    solve_newton = newton.newton_solve

    def led_away(fun, x_start, *, model_getter, **options):
        began = []

        def getter(x, r, force):
            made = model_getter(x, r, force)
            if not began:
                began.append(made[1])
            return made

        found = solve_newton(fun, x_start, model_getter=getter, **options)
        calls.append(began[0] if began else None)
        if began and not began[0] and calls.count(False) == 1:
            # The first solve that begins with a kept matrix fails, as one led away does.
            raise newton.NewtonFailure("line search failed with a current Jacobian")
        return found

    monkeypatch.setattr(newton, "newton_solve", led_away)
    network, solver, result = solve(0.6 * DT)
    # The solve that failed began with a kept matrix; the next one made its own at the start.
    first = calls.index(False)
    assert calls[first + 1] is True
    assert solver.step_solver.engine_statistics["fallbacks"] == 0
    acceleration, force = at_kept_time(result)
    assert abs(acceleration - force) < 5e-3 * force


# ---- A run that begins with a short step ---------------------------------------------------

def heated(first=None, rate=None):
    """A mass heated through a command: C T' = q - T, solved for T by a Balance that reads the rate of T."""
    network = Network("Heated")
    T, command = State(1.0), State(0.0)
    if first is not None:
        Sequence("Heater", network, target=command, times=[0.0, first, 10.0], values=[0.0, 1.0, 1.0])
    elif rate is not None:
        Sequence("Heater", network, target=command, inputs=[T], sample_rate=rate,
                 function=lambda t, T: 1.0 if T < 2.0 else 0.0)
    Balance("Heat", network, variable=T, function=2.0 * T.derivative - (3.0 * (1.0 + command) - T))
    network.track("T", T)
    return network


@pytest.mark.parametrize("kind, dt", [("a breakpoint a millisecond after the start", 0.05),
                                      ("a breakpoint a billionth of a second after the start", 0.05),
                                      ("a controller sampled at a thousand times a second", 0.05),
                                      ("a controller sampled ten times a step", 0.1)])
def test_a_run_whose_first_step_is_short_is_solved(kind, dt, route):
    """The feedback of the rates is asked for before any step of the run was solved."""
    from fullflow.Engine import runtime

    def build():
        if "billionth" in kind:
            return heated(first=1.0e-9)
        if "breakpoint" in kind:
            return heated(first=1.0e-3)
        return heated(rate=1000.0 if "thousand" in kind else 100.0)

    saved = runtime.COMPILED
    runtime.COMPILED = False
    try:
        expected = float(Transient(build()).solve(dt=dt, t_final=0.6, history="tracked")["tracked"]["T"]["values"][-1])
    finally:
        runtime.COMPILED = saved
    network = build()
    solver = Transient(network)
    start = network.snapshot()
    for _ in range(2):
        network.restore(start)
        found = float(solver.solve(dt=dt, t_final=0.6, history="tracked")["tracked"]["T"]["values"][-1])
        assert found == pytest.approx(expected, rel=1e-6)


def test_solves_shorter_than_a_tenth_of_a_step_follow_each_other(route):
    """As a script takes them that steps the model together with another program."""
    network = Network("Heated")
    T = State(1.0)
    Balance("Heat", network, variable=T, function=2.0 * T.derivative - (3.0 - T))
    network.track("T", T)
    solver = Transient(network)
    for k in range(1, 31):
        last = float(solver.solve(dt=0.05, t_final=0.002 * k, history="tracked")["tracked"]["T"]["values"][-1])
    # T' = (3 - T) / 2 from 1: backward Euler over thirty steps of 2 ms.
    assert last == pytest.approx(3.0 - 2.0 / (1.0 + 0.001) ** 30, rel=1e-6)
