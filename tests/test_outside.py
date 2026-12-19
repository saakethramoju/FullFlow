"""Lookups whose function cannot be read run in Python, called from the compiled steps."""

import math

import numpy as np
import pytest

pytest.importorskip("llvmlite")

from fullflow import Component, Lookup, Network, State, Transient
from fullflow.Engine import runtime
import fullflow.Solvers.transient.lane as lane


class Gas:
    """Stands in for a property package: an object that works out properties for its state."""

    runs = 0

    def __init__(self, name, pressure=1.0, temperature=300.0, share=None):
        if isinstance(name, dict):
            name, share = next(iter(name)), name
        self.name = name
        self.share = {name: 1.0} if share is None else dict(share)
        self.pressure = float(pressure)
        self.temperature = float(temperature)
        Gas.runs += 1

    def update(self, pressure=None, temperature=None):
        if pressure is not None:
            self.pressure = float(pressure)
        if temperature is not None:
            self.temperature = float(temperature)
        Gas.runs += 1

    @property
    def density(self):
        return sum(self.share.values()) * self.pressure / (287.0 * self.temperature)

    @property
    def sound(self):
        return math.sqrt(1.4 * 287.0 * self.temperature)

    @property
    def state(self):
        return {"pressure": self.pressure, "pair": (self.temperature, self.name)}


class Bottle(Component):
    """A pressure filled through a valve and drained by a leak and a vent."""

    def __init__(self, name, network, pressure, opening, leak, vent, pressure_dot=None):
        self.setup()

    def evaluate_states(self):
        self.pressure_dot.value = (self.opening.value * (10.0 - self.pressure.value)
                                   - (self.leak.value + self.vent.value) * self.pressure.value)

    @property
    def dynamics(self):
        return [(self.pressure, self.pressure_dot)]


def several(pressure):
    """A function the compiler reads, giving several values at once."""
    return pressure / 86100.0, 2.0 * pressure, {"half": 0.5 * pressure}


def build(kind):
    network = Network(f"Outside {kind}")
    pressure, opening, leak = State(1.0), State(1.0), State(0.1)
    if kind == "several":
        gas = Lookup("Gas", network, several, pressure=pressure, outputs=("density", "double", "more"))
        vent = gas.density * 2000.0
    else:
        gas = Lookup("Gas", network, Gas, {"air": 1.0}, pressure=pressure, temperature=300.0)
        vent = gas.density * 2000.0
        if kind == "chained":
            # The second Lookup is given the first one's object and one of its names.
            other = Lookup("Other", network, Gas, gas.name, pressure=gas.density * 86100.0,
                           temperature=gas.temperature, share=gas.share)
            vent = other.density * 2000.0
            network.track("other", other.density)
    Bottle("Bottle", network, pressure=pressure, opening=opening, leak=leak, vent=vent)
    network.track("density", gas.density)
    return network, gas


def solve(kind, compiled, history="tracked", monkeypatch=None):
    saved = runtime.COMPILED
    runtime.COMPILED = compiled
    try:
        network, gas = build(kind)
        solver = Transient(network)
        Gas.runs = 0
        result = solver.solve(dt=0.02, t_final=1.0, history=history, verbose=False)
        return result, solver, gas, Gas.runs
    finally:
        runtime.COMPILED = saved


def close(a, b, tolerance=1e-9):
    for name, entry in a["tracked"].items():
        old = np.asarray(entry["values"], dtype=float)
        new = np.asarray(b["tracked"][name]["values"], dtype=float)
        assert np.max(np.abs(new - old)) <= tolerance * max(float(np.max(np.abs(old))), 1e-300), name


@pytest.mark.parametrize("history", ["tracked", "full"])
@pytest.mark.parametrize("kind", ["object", "chained", "several"])
def test_outside_lookup_runs_from_compiled_steps(kind, history):
    python, _, _, python_runs = solve(kind, False, history)
    new, solver, gas, runs = solve(kind, True, history)
    cache = solver._cache()
    compiled = cache._compiled_transient[1]
    assert compiled is not None and not compiled.python_steps
    assert cache._plain_steps[1] is not None
    assert len(compiled.outside) == (2 if kind == "chained" else 1)
    assert np.array_equal(python["time"], new["time"])
    close(python, new)
    if kind != "several":
        # Python is called for new inputs only.
        assert 0 < runs <= python_runs
    if history == "full":
        for name, entry in python["components"]["Bottle"].items():
            old = np.asarray(entry["values"], dtype=float)
            found = np.asarray(new["components"]["Bottle"][name]["values"], dtype=float)
            assert np.max(np.abs(found - old)) <= 1e-9 * max(float(np.max(np.abs(old))), 1e-300), name


def test_outside_lookup_ends_as_python_leaves_it(tmp_path):
    result, solver, gas, _ = solve("object", True, "full")
    network = solver.network
    # The object the function returned holds the final state, and reading it changes nothing.
    assert gas.obj.pressure == pytest.approx(result["components"]["Bottle"]["pressure"]["values"][-1], rel=1e-12)
    assert float(gas.density.value) == pytest.approx(gas.obj.density)
    solver.save(str(tmp_path / "outside"))


def test_outside_lookup_keeps_its_code_for_the_next_solve():
    network, gas = build("chained")
    solver = Transient(network)
    start = network.snapshot()
    first = solver.solve(dt=0.02, t_final=1.0, verbose=False)
    compiled = solver._cache()._compiled_transient[1]
    steps = solver._cache()._plain_steps[1]
    network.restore(start)
    second = solver.solve(dt=0.02, t_final=1.0, verbose=False)
    assert solver._cache()._compiled_transient[1] is compiled
    assert solver._cache()._plain_steps[1] is steps
    assert np.array_equal(first["tracked"]["density"]["values"], second["tracked"]["density"]["values"])


def test_an_error_in_the_function_is_reported():
    network, gas = build("object")
    solver = Transient(network)
    solver.solve(dt=0.02, t_final=0.2, verbose=False)

    def broken(self, pressure=None, temperature=None):
        raise ArithmeticError("no such state")

    saved = Gas.update
    Gas.update = broken
    Gas.__init__, kept = (lambda self, *a, **k: broken(self)), Gas.__init__
    try:
        with pytest.raises(Exception, match="no such state"):
            solver.solve(dt=0.02, t_final=0.4, verbose=False)
    finally:
        Gas.update = saved
        Gas.__init__ = kept


class Friction(Component):
    """A friction factor from the Wright omega function, as the Colebrook relation gives it."""

    def __init__(self, name, network, flow, factor=None):
        self.setup()

    def evaluate_states(self):
        from scipy.special import wrightomega

        reynolds = max(abs(self.flow.value) * 4.0e5, 1.0)
        if reynolds > 2300.0:
            c = 0.5 * math.log(10.0)
            self.factor.value = 1.0 / (wrightomega(math.log(c * reynolds / 2.51)) / c) ** 2
        else:
            self.factor.value = 64.0 / reynolds


class Pipe(Component):
    def __init__(self, name, network, flow, factor, flow_dot=None):
        self.setup()

    def evaluate_states(self):
        self.flow_dot.value = 1.0 - 400.0 * self.factor.value * self.flow.value * abs(self.flow.value)

    @property
    def dynamics(self):
        return [(self.flow, self.flow_dot)]


def test_scipy_special_functions_are_compiled():
    pytest.importorskip("scipy")
    results = {}
    for compiled in (False, True):
        saved = runtime.COMPILED
        runtime.COMPILED = compiled
        try:
            network = Network("Wright")
            flow = State(0.0)
            friction = Friction("Friction", network, flow=flow)
            Pipe("Pipe", network, flow=flow, factor=friction.factor)
            network.track("flow", flow)
            network.track("factor", friction.factor)
            solver = Transient(network)
            results[compiled] = solver.solve(dt=0.01, t_final=1.0, verbose=False)
            if compiled:
                program = solver._cache()._compiled_transient[1]
                assert not program.python_steps and not program.python_branches
                steps = solver._cache()._plain_steps[1]
                assert steps is not None and not (steps.special and steps.special.leaves)
        finally:
            runtime.COMPILED = saved
    close(results[False], results[True])


class Shock(Component):
    """Reads an optional State only on a path that is never taken with the values given."""

    def __init__(self, name, network, flow, speed=None, rate=None):
        self.setup()

    def evaluate_states(self):
        drag = 0.0
        if self.flow.value > 2.0:
            drag = 0.1
        strength = 0.0
        if drag == 0.0 and self.speed.is_assigned:
            sound = self.speed.value
            if sound > 0.0:
                strength = self.flow.value / sound
        self.rate.value = 1.0 - self.flow.value - drag - strength

    @property
    def dynamics(self):
        return [(self.flow, self.rate)]


def test_code_after_a_read_that_always_raises_is_not_read():
    network = Network("Dead")
    flow = State(0.0)
    Shock("Shock", network, flow=flow)
    network.track("flow", flow)
    solver = Transient(network)
    result = solver.solve(dt=0.01, t_final=0.5, verbose=False)
    assert solver._cache()._compiled_transient[1] is not None
    assert solver._cache().__dict__.get("_compiled_reason") is None
    assert result["tracked"]["flow"]["values"][-1] == pytest.approx(1.0 - math.exp(-0.5), rel=2e-2)


def test_linearize_at_a_saved_time_with_a_lookup_input():
    """A Lookup input that is solved for keeps its own value at each saved time."""
    answers = {}
    for compiled in (False, True):
        saved = runtime.COMPILED
        runtime.COMPILED = compiled
        try:
            network = Network("Saved")
            pressure, opening, leak = State(1.0), State(1.0), State(0.1)
            gas = Lookup("Gas", network, Gas, "air", pressure=pressure, temperature=300.0)
            # The bottle integrates the Lookup's own input.
            Bottle("Bottle", network, pressure=gas.pressure, opening=opening, leak=leak,
                   vent=gas.density * 2000.0)
            network.track("pressure", gas.pressure)
            solver = Transient(network)
            solver.solve(dt=0.02, t_final=1.0, verbose=False)
            found = solver.linearize(inputs=[opening], outputs=[gas.pressure], times=[0.2, 0.6])
            answers[compiled] = found
        finally:
            runtime.COMPILED = saved
    assert list(answers[False]) == list(answers[True])
    for time_value in answers[False]:
        first, second = answers[False][time_value], answers[True][time_value]
        for name in ("A", "B", "C", "D"):
            assert np.allclose(getattr(first, name), getattr(second, name), rtol=1e-6, atol=1e-9), name
