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
        # Python is called for new inputs only, and five times where the code is compared with Python.
        assert 0 < runs <= python_runs + 5 * len(compiled.outside)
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


class Sticky:
    """A model that starts each update from its last answer, so the answer keeps a trace of the path."""

    def __init__(self, pressure=1.0):
        self.root = 1.0
        self.update(pressure=pressure)

    def update(self, pressure=None):
        # Two Newton steps toward root**2 = pressure, from wherever the last update ended.
        root = self.root
        for _ in range(2):
            root = 0.5 * (root + pressure / root)
        self.root = root

    @property
    def density(self):
        return self.root


@pytest.mark.parametrize("compiled", [False, True])
def test_a_result_with_memory_repeats_exactly_when_it_can_be_copied(compiled):
    """A snapshot holds a copy of the result, so a repeat starts from the same memory."""
    saved = runtime.COMPILED
    runtime.COMPILED = compiled
    try:
        network = Network("Sticky")
        pressure, opening, leak = State(1.0), State(1.0), State(0.1)
        gas = Lookup("Gas", network, Sticky, pressure=pressure)
        Bottle("Bottle", network, pressure=pressure, opening=opening, leak=leak, vent=gas.density * 0.05)
        network.track("density", gas.density)
        solver = Transient(network)
        solver.solve(dt=0.02, t_final=0.2, verbose=False)
        start = network.snapshot()
        # The first solve goes on with the object itself; the others start from the copy.
        results = [solver.solve(dt=0.02, t_final=1.0, verbose=False)]
        for _ in range(2):
            network.restore(start)
            results.append(solver.solve(dt=0.02, t_final=1.0, verbose=False))
        for other in results[1:]:
            assert np.array_equal(results[0]["tracked"]["density"]["values"], other["tracked"]["density"]["values"])
            assert np.array_equal(results[0]["components"]["Bottle"]["pressure"]["values"],
                                  other["components"]["Bottle"]["pressure"]["values"])
    finally:
        runtime.COMPILED = saved


WARMTH = State(300.0)


def warmed(pressure):
    """Builds its result from a State the Lookup was not given."""
    from types import SimpleNamespace

    return SimpleNamespace(density=pressure / (287.0 * WARMTH.value))


def test_a_function_that_reads_a_state_on_its_own_runs_as_a_python_step():
    from fullflow import Sequence
    from fullflow.Engine.compiler import outside

    assert outside.reads_network(warmed)
    assert outside.reads_network(lambda p: warmed(p))
    assert not outside.reads_network(Gas) and not outside.reads_network(several)
    assert not outside.reads_network(math.sqrt)
    results = {}
    for compiled in (False, True):
        saved = runtime.COMPILED
        runtime.COMPILED = compiled
        try:
            WARMTH.value = 300.0
            network = Network("Warmed")
            pressure, opening, leak = State(1.0), State(1.0), State(0.1)
            Sequence("Warming", network, target=WARMTH, times=[0.0, 1.0], values=[300.0, 450.0])
            gas = Lookup("Gas", network, warmed, pressure=pressure)
            Bottle("Bottle", network, pressure=pressure, opening=opening, leak=leak, vent=gas.density * 2000.0)
            network.track("density", gas.density)
            solver = Transient(network)
            results[compiled] = solver.solve(dt=0.02, t_final=1.0, verbose=False)
            if compiled:
                program = solver._cache()._compiled_transient[1]
                # The memo of inputs cannot stand in for a function that reads more than its inputs.
                assert program.python_steps and not program.outside
                assert any("not among its inputs" in reason for reason in program.python_steps.values())
        finally:
            runtime.COMPILED = saved
    close(results[False], results[True])
    # The last density is the one for the State's last value, not for the value it started with.
    last = results[True]["components"]["Bottle"]["pressure"]["values"][-1]
    assert results[True]["tracked"]["density"]["values"][-1] == pytest.approx(last / (287.0 * 450.0), rel=1e-9)


def test_the_statistics_name_what_ran_in_python(capsys):
    from fullflow.Engine.runtime import python_notes

    network, gas = build("object")
    solver = Transient(network)
    capsys.readouterr()
    solver.solve(dt=0.02, t_final=0.4, verbose=True)
    printed = capsys.readouterr().out
    assert "Evaluated in Python" in printed and "Gas" in printed
    notes = python_notes(solver._cache())
    assert [what for what, _ in notes] == ["Gas"]
    assert "creating a Gas" in notes[0][1] and "called" in notes[0][1]
    # A model the compiler reads whole has nothing to name.
    network, _ = build("several")
    solver = Transient(network)
    solver.solve(dt=0.02, t_final=0.4, verbose=True)
    assert "Evaluated in Python" in capsys.readouterr().out
    plain = Network("Plain")
    pressure = State(1.0)
    Bottle("Bottle", plain, pressure=pressure, opening=State(1.0), leak=State(0.1), vent=State(0.0))
    solver = Transient(plain)
    solver.solve(dt=0.02, t_final=0.4, verbose=True)
    assert "Evaluated in Python" not in capsys.readouterr().out
    assert python_notes(solver._cache()) == []


@pytest.mark.parametrize("kind", ["object", "plain"])
def test_a_quasi_steady_sweep_gives_the_python_answer(kind):
    """``SteadyState.solve(dt=..., t_final=...)`` is a row of steady solves, not a run of time steps."""
    from fullflow import Sequence, SteadyState

    answers = {}
    for compiled in (False, True):
        saved = runtime.COMPILED
        runtime.COMPILED = compiled
        try:
            network = Network(f"Sweep {kind}")
            pressure, opening, leak = State(1.0), State(1.0), State(0.1)
            Sequence("Opening", network, target=opening, times=[0.0, 1.0], values=[1.0, 0.2])
            if kind == "object":
                gas = Lookup("Gas", network, Gas, "air", pressure=pressure, temperature=300.0)
                vent = gas.density * 2000.0
            else:
                vent = State(0.05)
            Bottle("Bottle", network, pressure=pressure, opening=opening, leak=leak, vent=vent)
            network.track("pressure", pressure)
            answers[compiled] = SteadyState(network).solve(dt=0.05, t_final=1.0, verbose=False)
        finally:
            runtime.COMPILED = saved
    old = np.asarray(answers[False]["tracked"]["pressure"]["values"], dtype=float)
    new = np.asarray(answers[True]["tracked"]["pressure"]["values"], dtype=float)
    assert np.max(np.abs(new - old)) <= 1e-9 * np.max(np.abs(old))
    if kind == "plain":
        # At the last time the bottle is at rest: filling balances the leak and the vent.
        assert new[-1] == pytest.approx(10.0 * 0.2 / (0.2 + 0.1 + 0.05), rel=1e-6)


def test_a_result_is_updated_at_once_for_new_inputs():
    """Compiled code that finds inputs new updates the result itself; Python then finds it up to date."""
    _, solver, gas, runs = solve("object", True)
    assert solver._cache()._plain_steps[1] is not None
    # One object was built, and every later run of the package updated it.
    assert gas._build_count == 1
    assert gas._reuse_count >= runs - 2 > 10
    pressure = gas.kwargs["pressure"]
    assert gas.output.value.pressure == pytest.approx(pressure.value, rel=1e-12)
    before = Gas.runs
    gas.evaluate_states()
    assert Gas.runs == before
    assert gas.density.value == pytest.approx(pressure.value / (287.0 * 300.0), rel=1e-12)
    # Other inputs update it once more, with keys again.
    pressure.value = 2.0 * pressure.value
    gas.evaluate_states()
    assert Gas.runs == before + 1
    assert gas.output.value.pressure == pytest.approx(pressure.value, rel=1e-12)


def test_a_result_that_cannot_update_comes_from_its_function():
    """A function that returns a new object each time is called as before, with its memo."""
    import types

    def properties(pressure):
        properties.runs += 1
        return types.SimpleNamespace(density=pressure / 86100.0)

    properties.runs = 0
    network = Network("Outside namespace")
    pressure, opening, leak = State(1.0), State(1.0), State(0.1)
    gas = Lookup("Gas", network, properties, pressure=pressure)
    Bottle("Bottle", network, pressure=pressure, opening=opening, leak=leak, vent=gas.density * 2000.0)
    network.track("density", gas.density)
    start = network.snapshot()
    solver = Transient(network)
    first = solver.solve(dt=0.02, t_final=1.0, history="tracked", verbose=False)
    assert solver._cache()._plain_steps[1] is not None
    assert gas._reuse_count == 0 and properties.runs > 10
    network.restore(start)
    again = solver.solve(dt=0.02, t_final=1.0, history="tracked", verbose=False)
    close(first, again, 0.0)


def searching(level):
    """Stands for a function that iterates until it is done: one the compiler does not read."""
    k = 0
    while True:
        k += 1
        if k > 2:
            break
    return 1.5 * level


class Fed(Component):
    def __init__(self, name, network, level, inflow, level_dot=None):
        self.setup()

    def evaluate_states(self):
        self.level_dot.value = 1.0 - 0.5 * self.inflow.value

    @property
    def dynamics(self):
        return [(self.level, self.level_dot)]


class FedAndNoted(Fed):
    """Keeps what it was given in a list, so it runs in Python."""

    def __init__(self, name, network, level, inflow, level_dot=None):
        self.seen = []
        self.setup()

    def evaluate_states(self):
        self.seen.append(self.inflow.value)
        self.level_dot.value = 1.0 - 0.5 * self.inflow.value


def fed(kind, compiled, solves=3):
    from fullflow.Engine.compiler import program as compiler

    made = []
    original = compiler.CompiledTransient.__init__

    def counting(self, *arguments, **named):
        made.append(1)
        original(self, *arguments, **named)

    saved = runtime.COMPILED
    runtime.COMPILED = compiled
    compiler.CompiledTransient.__init__ = counting
    try:
        network = Network("Fed")
        level = State(1.2)
        law = Lookup("Law", network, searching, level=level)
        kind("Tank", network, level=level, inflow=law)
        # A component that is compiled whatever the tank is.
        Fed("Other", network, level=State(0.3), inflow=State(0.5))
        network.track("level", level)
        solver = Transient(network)
        start = network.snapshot()
        levels, programs = [], []
        for _ in range(solves):
            network.restore(start)
            before = len(made)
            levels.append(np.asarray(solver.solve(dt=0.05, t_final=1.0, history="tracked")["tracked"]["level"]["values"]))
            programs.append(len(made) - before)
    finally:
        runtime.COMPILED = saved
        compiler.CompiledTransient.__init__ = original
    return levels, programs, solver


def test_a_number_from_a_function_that_runs_in_python_is_read_as_a_number():
    """The Lookup itself is given to a component, which reads ``inflow.value``: the component stays compiled."""
    python, _, _ = fed(Fed, False)
    compiled, programs, solver = fed(Fed, True)
    for a, b in zip(python, compiled):
        assert np.allclose(a, b, rtol=1e-12, atol=0.0)
    code = solver._cache()._compiled_transient[1]
    assert code is not None and not code.python_steps and len(code.outside) == 1
    assert programs[1:] == [0, 0]
    assert solver._cache()._plain_steps[1] is not None


def test_a_component_in_python_reads_such_a_function_through_the_lookup():
    """The Lookup then runs in Python at its own place, and code is made once: it was made at every step."""
    python, _, _ = fed(FedAndNoted, False)
    compiled, programs, solver = fed(FedAndNoted, True)
    for a, b in zip(python, compiled):
        assert np.allclose(a, b, rtol=1e-12, atol=0.0)
    code = solver._cache()._compiled_transient[1]
    assert code is not None and len(code.python_steps) == 2 and not code.outside
    assert programs[1:] == [0, 0]
