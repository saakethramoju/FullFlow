"""Code that has given no step yet in a process is compared with Python before it gives one.

The rows of a step are evaluated both ways at the point the step starts from and at a
point a little way off. They differ by how numbers are rounded, which is little against
the terms a row is made of; code whose rows differ by more is not the model's, and Python
solves the network from there on. It is asked once for each program.
"""

import numpy as np
import pytest

pytest.importorskip("llvmlite")

from fullflow import Component, Network, State, Transient
from fullflow.Engine import runtime
from fullflow.Engine.compiler.program import CompiledTransient
from fullflow.Solvers.transient import operations


class Tank(Component):
    def __init__(self, name, network, level, inflow, level_dot=None, out=None):
        self.setup()

    def evaluate_states(self):
        self.out.value = 0.4 * self.level.value ** 1.5
        self.level_dot.value = self.inflow.value - self.out.value

    @property
    def dynamics(self):
        return [(self.level, self.level_dot)]


def solved(kind=Tank, compiled=True, solves=1):
    saved = runtime.COMPILED
    runtime.COMPILED = compiled
    try:
        network = Network("Agree")
        tank = kind("Tank", network, level=State(1.0), inflow=State(0.3))
        network.track("level", tank.level)
        solver = Transient(network)
        start = network.snapshot()
        for _ in range(solves):
            network.restore(start)
            result = solver.solve(dt=0.01, t_final=1.0, history="tracked")
    finally:
        runtime.COMPILED = saved
    return np.asarray(result["tracked"]["level"]["values"]), solver


def code_of(solver):
    entry = solver._cache().__dict__.get("_compiled_transient")
    return entry[1] if entry is not None else None


@pytest.fixture
def asked(monkeypatch):
    """One entry for each time the rows of a program were compared with Python's."""
    found = []
    original = operations.TransientStepSolve._rows_agree

    def counting(self, cache, compiled, x0):
        verdict = original(self, cache, compiled, x0)
        found.append(verdict)
        return verdict

    monkeypatch.setattr(operations.TransientStepSolve, "_rows_agree", counting)
    return found


def test_code_that_gives_the_rows_of_python_is_asked_once_and_kept(asked):
    python, _ = solved(compiled=False)
    levels, solver = solved(solves=3)
    assert asked == [True]
    assert code_of(solver).agrees is True
    assert solver._cache()._plain_steps[1] is not None
    assert np.allclose(levels, python, rtol=1e-12, atol=0.0)


def test_the_comparison_is_no_part_of_the_work_that_is_counted(monkeypatch):
    _, solver = solved()
    counted = dict(solver.step_solver.work_statistics)
    monkeypatch.setattr(operations, "ASKED", 0)
    _, other = solved()
    assert dict(other.step_solver.work_statistics) == counted


def test_code_whose_rows_are_not_the_rows_of_python_is_given_up(asked, monkeypatch):
    python, _ = solved(compiled=False)
    residual = CompiledTransient.residual

    def other_rows(self, x):
        rows = residual(self, x)
        # The rows of another model, a thousandth of a term away.
        return None if rows is None else rows * 1.001 + 1e-3

    monkeypatch.setattr(CompiledTransient, "residual", other_rows)
    levels, solver = solved(solves=3)
    # Once for code that was read from the model. Where the code came from what an earlier model
    # of this make kept, that is dropped, the model is read, and its own code is asked as well.
    assert asked in ([False], [False, False])
    assert code_of(solver) is None
    assert any("other numbers than Python" in why for _, why in runtime.python_notes(solver._cache()))
    assert np.allclose(levels, python, rtol=1e-12, atol=0.0)


def test_a_model_that_does_not_repeat_its_own_rows_keeps_its_code(asked, monkeypatch):
    """Nothing can be told where Python gives other rows at the same point the second time."""
    python, _ = solved(compiled=False)
    comparing = []
    compare = operations.TransientStepSolve._rows_agree
    residual = operations.TransientStepSolve.residual

    def watched(self, cache, compiled, x0):
        comparing.append(0)
        try:
            return compare(self, cache, compiled, x0)
        finally:
            comparing.pop()

    def drifting(self, x):
        rows = residual(self, x)
        if comparing:
            # As a component that keeps something from one evaluation to the next would give.
            comparing[0] += 1
            rows = rows + 1e-3 * comparing[0]
        return rows

    monkeypatch.setattr(operations.TransientStepSolve, "_rows_agree", watched)
    monkeypatch.setattr(operations.TransientStepSolve, "residual", drifting)
    levels, solver = solved(solves=2)
    assert asked == [None] * operations.ASKED
    code = code_of(solver)
    assert code is not None and code.__dict__.get("agrees") is None
    assert np.allclose(levels, python, rtol=1e-12, atol=0.0)


class Keeps(Component):
    """A tank at rest that keeps its rate, the highest level it has seen and a disk that bursts for good."""

    def __init__(self, name, network, level, inflow, level_dot=None, out=None):
        self.rate = 0.0
        self.peak = 0.0
        self.burst = 0.0
        self.setup()

    def evaluate_states(self):
        level = self.level.value
        if level > 1.0004:
            self.burst = 1.0
        self.peak = max(self.peak, level)
        self.out.value = 0.3 * level ** 1.5 + self.burst
        self.rate = self.inflow.value - self.out.value
        self.level_dot.value = self.rate

    @property
    def dynamics(self):
        return [(self.level, self.level_dot)]


def kept(compiled=True):
    saved = runtime.COMPILED
    runtime.COMPILED = compiled
    try:
        network = Network("Keeps")
        tank = Keeps("Tank", network, level=State(1.0), inflow=State(0.3))
        network.track("level", tank.level)
        result = Transient(network).solve(dt=0.01, t_final=0.2)
    finally:
        runtime.COMPILED = saved
    return tank, result


def test_the_comparison_leaves_what_the_components_keep(asked):
    """It evaluates the model a little way off the start: no number, memory or latch of a component stays there."""
    tank, result = kept()
    assert asked == [True]
    python, expected = kept(compiled=False)
    # The tank is at rest: the rate a component keeps in a plain attribute is zero at the first kept point.
    rates = result["components"]["Tank"]["rate"]["values"]
    assert rates[0] == expected["components"]["Tank"]["rate"]["values"][0] == 0.0
    assert np.array_equal(np.asarray(rates), np.asarray(expected["components"]["Tank"]["rate"]["values"]))
    # The level a thousandth above the start was never seen, and the disk did not burst. What is
    # seen are the points at which the solver itself asks for the rows, a few millionths away.
    assert tank.peak == python.peak == pytest.approx(1.0, abs=1e-4)
    assert tank.burst == python.burst == 0.0
    assert np.array_equal(result["tracked"]["level"]["values"], expected["tracked"]["level"]["values"])


def test_the_comparison_counts_what_a_function_ran(asked):
    """A Lookup goes on counting the runs of its function, and holds the result of the point the network is at."""
    from fullflow import Lookup

    def density(pressure):
        density.runs += 1
        return pressure / 86100.0

    density.runs = 0
    network = Network("Counts")
    level = State(1.0)
    gas = Lookup("Gas", network, density, pressure=level * 1.0e5)
    tank = Tank("Tank", network, level=level, inflow=gas.output * 0.2)
    network.track("level", tank.level)
    Transient(network).solve(dt=0.01, t_final=0.2, history="tracked")
    assert asked == [True]
    assert gas.evaluation_count >= 1
    before = density.runs
    gas.evaluate_states()
    assert density.runs == before
    assert float(gas.output.value) == pytest.approx(float(level.value) * 1.0e5 / 86100.0, rel=1e-12)
