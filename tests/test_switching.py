"""Steps that switch, sample, start commands or meet Sensor lines on the compiled buffers
give the general solver's results."""

import numpy as np
import pytest

pytest.importorskip("llvmlite")

import fullplot as fplt

from fullflow import Component, Network, Sensor, Sequence, State, Transient
import fullflow.Solvers.transient.lane as lane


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


def valve(t, pressure, opening):
    """Closes above 7 and opens below 5."""
    if pressure > 7.0:
        return 0.0
    if pressure < 5.0:
        return 1.0
    return opening


def build(kind):
    network = Network(f"Bottle {kind}")
    pressure, opening, leak, vent = State(1.0), State(1.0), State(0.1), State(0.0)
    if kind == "sampled":
        Sequence("Valve", network, target=opening, inputs=[pressure, opening], function=valve, sample_rate=10)
    else:
        Sequence("Valve", network, target=opening, inputs=[pressure, opening], function=valve, event=True)
    Bottle("Bottle", network, pressure=pressure, opening=opening, leak=leak, vent=vent)
    rise = (2.0 * pressure).derivative
    # A vent that opens while the pressure rises fast, read by the equations.
    Sequence("Vent", network, target=vent, inputs=[rise], continuous=True,
             function=lambda t, r: min(max(0.01 * r, 0.0), 0.2))
    if kind in ("command", "sensor", "abort"):
        line = fplt.Trace(x=[0.0, 10.0], y=[6.0, 6.0], name="High", role="blueline")
        gauge = Sensor("Gauge", network, reading=pressure, conditions=line)
        program = Sequence("Program", network)
        more = fplt.Trace(x=[0.0, 10.0], y=[0.5, 0.5], name="More Leak", role="command")
        if kind == "command":
            # Starts at a set time, at a step boundary.
            program.command(leak, more, condition=0.6)
        elif kind == "sensor":
            program.command(leak, more, condition=(gauge, "High"))
        else:
            program.abort(condition=(gauge, "High"), message="High pressure")
    network.track("pressure", pressure)
    network.track("rise", rise)
    network.track("vent", vent)
    network.track("leak", leak)
    return network


def solve(kind, enabled, monkeypatch, history="tracked"):
    monkeypatch.setattr(lane, "ENABLED", enabled)
    network = build(kind)
    solver = Transient(network)
    result = solver.solve(dt=0.05, t_final=2.0, history=history)
    return solver, result


@pytest.mark.parametrize("history", ["tracked", "full"])
@pytest.mark.parametrize("kind", ["event", "sampled", "command", "sensor", "abort"])
def test_single_steps_match_the_general_solver(kind, history, monkeypatch):
    python, expected = solve(kind, False, monkeypatch, history)
    compiled, found = solve(kind, True, monkeypatch, history)
    cache = compiled._runtime_cache
    special = cache.__dict__["_plain_steps"][1].special
    assert special is not None
    # Every step after the two that build the code ran on the buffers.
    assert special.leaves == {}
    assert len(found["time"]) == len(expected["time"])
    np.testing.assert_allclose(found["time"], expected["time"], rtol=0.0, atol=1e-9)
    for name, entry in expected["tracked"].items():
        old = np.asarray(entry["values"], dtype=float)
        new = np.asarray(found["tracked"][name]["values"], dtype=float)
        scale = max(float(np.max(np.abs(old))), 1e-300)
        assert np.max(np.abs(new - old)) <= 2e-7 * scale, name
    assert [(e["sequence"], e["value"]) for e in found["events"]["sequence"]] == \
        [(e["sequence"], e["value"]) for e in expected["events"]["sequence"]]
    assert [(e["sensor"], e["trace"]) for e in found["events"]["sensor"]] == \
        [(e["sensor"], e["trace"]) for e in expected["events"]["sensor"]]
    assert (found["events"]["abort"] is None) == (expected["events"]["abort"] is None)
    if kind == "abort":
        assert found["events"]["abort"] is not None
    if history == "full":
        # Every recorded attribute of every component, and the notes linearization reads.
        for owner, attributes in expected["components"].items():
            for name, entry in attributes.items():
                other = found["components"][owner][name]["values"]
                try:
                    old = np.asarray(entry["values"], dtype=float)
                    new = np.asarray(other, dtype=float)
                except (TypeError, ValueError):
                    # Functions, text and the like: the two networks hold their own, of the same kinds.
                    assert [type(value) for value in entry["values"]] == [type(value) for value in other], (owner, name)
                    continue
                assert old.shape == new.shape, (owner, name)
                scale = max(float(np.max(np.abs(old[np.isfinite(old)]), initial=0.0)), 1.0)
                assert np.nanmax(np.abs(new - old), initial=0.0) <= 2e-7 * scale, (owner, name)
        notes = lambda solver: [(round(t, 9), point[1]) for t, point in
                                sorted(solver.history.records.operating_points.items())]
        assert notes(compiled) == notes(python)


@pytest.mark.parametrize("history", ["tracked", "full"])
@pytest.mark.parametrize("enabled", [False, True])
def test_a_run_that_an_abort_stopped_can_be_saved_afterwards(history, enabled, monkeypatch, tmp_path):
    """The abort belongs to the point the run stopped at, also where compiled steps reached it."""
    solver, result = solve("abort", enabled, monkeypatch, history)
    assert result["events"]["abort"] is not None
    solver.save(str(tmp_path / "run.h5"))
    solver._linearization_source.validate()


@pytest.mark.parametrize("kind", ["event", "sampled", "sensor"])
def test_repeat_of_single_steps_is_exact(kind, monkeypatch):
    monkeypatch.setattr(lane, "ENABLED", True)
    network = build(kind)
    solver = Transient(network)
    start = network.snapshot()
    solver.solve(dt=0.05, t_final=2.0, history="tracked")
    network.restore(start)
    first = solver.solve(dt=0.05, t_final=2.0, history="tracked")
    network.restore(start)
    second = solver.solve(dt=0.05, t_final=2.0, history="tracked")
    assert np.array_equal(first["time"], second["time"])
    for name, entry in first["tracked"].items():
        assert np.array_equal(np.asarray(entry["values"]), np.asarray(second["tracked"][name]["values"])), name


class Tank(Component):
    """A pressure and a level, with a valve, a drain and a booster that switch, and a leak a Sensor starts."""

    def __init__(self, name, network, pressure, level, opening, drain, leak, boost, supply,
                 pressure_dot=None, level_dot=None, flow=None):
        self.setup()

    def evaluate_states(self):
        p, h = self.pressure.value, self.level.value
        self.flow.value = (self.opening.value + 0.5 * self.boost.value) * (self.supply.value - p)
        self.pressure_dot.value = self.flow.value - (0.3 + self.leak.value) * p - 0.5 * self.drain.value * p
        self.level_dot.value = 0.8 * p - 1.5 * self.drain.value * h - 0.1 * h

    @property
    def dynamics(self):
        return [(self.pressure, self.pressure_dot), (self.level, self.level_dot)]


def tank():
    network = Network("Tank")
    pressure, level, opening, drain, leak, boost, supply = (
        State(1.0), State(0.2), State(1.0), State(0.0), State(0.1), State(0.0), State(11.0))
    Sequence("Valve", network, target=opening, inputs=[pressure, opening], event=True,
             function=lambda t, p, o: 0.0 if p > 5.5 else 1.0 if p < 5.0 else o)
    Sequence("Drain", network, target=drain, inputs=[level, drain], event=True,
             function=lambda t, h, d: 1.0 if h > 1.6 else 0.0 if h < 1.5 else d)
    Sequence("Boost", network, target=boost, inputs=[level, boost], event=True,
             function=lambda t, h, b: 1.0 if h > 1.6 else 0.0 if h < 0.75 else b)
    Tank("Tank", network, pressure=pressure, level=level, opening=opening, drain=drain, leak=leak,
         boost=boost, supply=supply)
    line = fplt.Trace(x=[0.0, 20.0], y=[5.1, 5.1], name="High", role="blueline")
    gauge = Sensor("Gauge", network, reading=pressure, conditions=line)
    program = Sequence("Program", network)
    program.command(leak, fplt.Trace(x=[0.0, 20.0], y=[0.5, 0.5], name="More Leak", role="command"),
                    condition=(gauge, "High"))
    network.track("pressure", pressure)
    return network, pressure, supply


@pytest.mark.parametrize("history", ["full", "tracked"])
def test_the_step_after_compiled_steps_that_changed_a_command_is_an_ordinary_step(history, monkeypatch):
    """A command a Sensor started inside compiled steps is where the next step starts from, not a switch in it."""
    from fullflow.Engine import runtime

    found = {}
    for compiled in (False, True):
        monkeypatch.setattr(runtime, "COMPILED", compiled)
        network, pressure, supply = tank()
        solver = Transient(network)
        result = solver.solve(dt=0.2, t_final=1.2, history=history, rtol=1e-12)
        found[compiled] = (np.asarray(result["time"], dtype=float),
                           np.asarray(result["tracked"]["pressure"]["values"], dtype=float))
        if history == "full":
            matrix = np.asarray(solver.linearize(inputs=[supply], outputs=[pressure], times=[0.8])[0.8].A)
            found[compiled] += (matrix,)
    assert len(found[True][0]) == len(found[False][0])
    for mine, expected in zip(found[True], found[False]):
        assert mine == pytest.approx(expected, rel=1e-8, abs=1e-10)


# ---- The time among the inputs of a Sequence ------------------------------------------------

IGNITION = 0.1


def inside(since):
    return 0.321 < since < 0.777 or since > 1.234


def windows(on_input):
    """A valve that is half shut inside two windows of time counted from an ignition time."""
    network = Network("Windows")
    pressure, opening = State(2.0), State(1.0)
    if on_input:
        Sequence("Valve", network, target=opening, inputs=[network.time - IGNITION], event=True,
                 function=lambda t, since: 0.5 if inside(since) else 1.0)
    else:
        Sequence("Valve", network, target=opening, event=True,
                 function=lambda t: 0.5 if inside(t - IGNITION) else 1.0)
    Bottle("Bottle", network, pressure=pressure, opening=opening, leak=State(0.3), vent=State(0.0))
    network.track("pressure", pressure)
    return network


@pytest.mark.parametrize("enabled", [True, False])
def test_a_switch_on_the_time_as_an_input_is_found_in_its_own_step(enabled, monkeypatch):
    """The step loop asks whether a switch comes at the time its step starts from, not at the time it ends at."""
    monkeypatch.setattr(lane, "ENABLED", enabled)
    found = {}
    for on_input in (False, True):
        result = Transient(windows(on_input)).solve(dt=0.05, t_final=2.0, history="tracked")
        found[on_input] = (np.asarray(result["time"]), np.asarray(result["tracked"]["pressure"]["values"]))
    times, pressures = found[False]
    # Forty steps, the start, and a point at each of the three switches.
    assert len(times) == 44
    for switch in (0.421, 0.877, 1.334):
        assert np.min(np.abs(times - switch)) < 1e-5
    assert np.array_equal(found[True][0], times)
    assert np.allclose(found[True][1], pressures, rtol=1e-9, atol=0.0)


# ---- A sampled controller that is an object ------------------------------------------------

class Remembering:
    """Keeps its last reading."""

    def __init__(self):
        self.last = 0.0

    def __call__(self, t, pressure):
        self.last = pressure
        return min(max(0.2 * (6.0 - pressure), 0.0), 1.0)


class Noisy:
    """Adds measurement noise to its reading."""

    def __init__(self):
        self.generator = np.random.default_rng(1234)

    def __call__(self, t, pressure):
        reading = pressure + 0.05 * self.generator.standard_normal()
        return min(max(0.2 * (6.0 - reading), 0.0), 1.0)


@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize("controller", [Remembering, Noisy])
def test_a_repeat_with_a_controller_that_changes_itself_is_the_first_solve(controller, enabled, monkeypatch):
    """Code is made again for what the controller changed in itself: the solve that makes it takes
    its steps as the first one did."""
    monkeypatch.setattr(lane, "ENABLED", enabled)
    network = Network("Sampled")
    pressure, opening = State(2.0), State(0.5)
    Sequence("Controller", network, target=opening, inputs=[pressure], sample_rate=50.0, function=controller())
    Bottle("Bottle", network, pressure=pressure, opening=opening, leak=State(0.3), vent=State(0.0))
    network.track("pressure", pressure)
    solver = Transient(network)
    start = network.snapshot()
    runs = []
    for _ in range(4):
        network.restore(start)
        runs.append(np.asarray(solver.solve(dt=0.02, t_final=1.0, history="tracked")["tracked"]["pressure"]["values"]))
    for run in runs[1:]:
        assert np.array_equal(run, runs[0])
