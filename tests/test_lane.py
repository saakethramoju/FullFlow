"""Plain steps solved on the compiled buffers give the steps of the general loop."""

import math

import numpy as np
import pytest

pytest.importorskip("llvmlite")

from fullflow import Component, Network, Sequence, State, Transient
import fullflow.Solvers.transient.lane as lane


class Bottle(Component):
    """A pressure filled through a valve, with a leak a schedule sets."""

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


def build(event):
    network = Network("Lane Bottle")
    pressure, opening, leak, vent = State(1.0), State(1.0), State(0.1), State(0.0)
    if event:
        Sequence("Valve", network, target=opening, inputs=[pressure, opening], event=True,
                 function=valve)
    Sequence("Leak", network, target=leak, times=[0.0, 0.7, 1.4], values=[0.1, 0.4, 0.2])
    Bottle("Bottle", network, pressure=pressure, opening=opening, leak=leak, vent=vent)
    rise = (2.0 * pressure).derivative
    # A vent that opens while the pressure rises fast, read by the leak.
    Sequence("Vent", network, target=vent, inputs=[rise], continuous=True,
             function=lambda t, r: min(max(0.01 * r, 0.0), 0.2))
    network.track("rise", rise)
    network.track("vent", vent)
    return network


@pytest.mark.parametrize("stepper", [False, True])
@pytest.mark.parametrize("event", [False, True])
def test_lane_matches_general_steps(event, stepper, monkeypatch):
    taken = []
    compiled = []
    run = lane.Lane.run

    def counted(self, *args, **kwargs):
        steps = run(self, *args, **kwargs)
        taken.append(steps)
        compiled.append(self.stepper is not None)
        return steps

    monkeypatch.setattr(lane.Lane, "run", counted)
    monkeypatch.setattr(lane, "STEPPER", stepper)
    results = {}
    for enabled in (False, True):
        monkeypatch.setattr(lane, "ENABLED", enabled)
        network = build(event)
        results[enabled] = Transient(network).solve(dt=0.05, t_final=2.0, history="tracked")
    assert sum(taken) > 10
    assert all(compiled) == stepper and any(compiled) == stepper
    a, b = results
    assert np.array_equal(results[a]["time"], results[b]["time"])
    for name, entry in results[False]["tracked"].items():
        old = np.asarray(entry["values"], dtype=float)
        new = np.asarray(results[True]["tracked"][name]["values"], dtype=float)
        scale = max(float(np.max(np.abs(old))), 1e-300)
        assert np.max(np.abs(new - old)) <= 1e-9 * scale, name


class Gauge(Component):
    """Reads a pressure through a formula, kept as an attribute."""

    def __init__(self, name, network, pressure):
        self.reading = 2.0 * pressure + 1.0
        self.setup()

    def evaluate_states(self):
        pass


def _full(network, monkeypatch, enabled, replay):
    monkeypatch.setattr(lane, "ENABLED", enabled)
    monkeypatch.setattr(lane, "REPLAY", replay)
    solver = Transient(network)
    result = solver.solve(dt=0.05, t_final=2.0, history="full")
    return solver, result


def _plain(value):
    """A value with object identities left out, to compare runs of separate networks."""
    if isinstance(value, np.ndarray):
        return ("array", value.dtype.str, value.tolist())
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, dict):
        return sorted((repr(key), _plain(item)) for key, item in value.items())
    if isinstance(value, (set, frozenset)):
        return sorted(repr(item) for item in value)
    if isinstance(value, (int, float, str, bool, type(None))):
        return value
    return type(value).__name__


def _rows(solver):
    return [(row["component_name"], row["attribute"], row["time"], _plain(row["value"]))
            for row in solver.history.records]


def _point(solver, time_value):
    point = solver.history.records.operating_points[time_value][0]
    states = sorted(repr(_plain(values)) for values in point.states.values.values())
    attributes = [(type(obj).__name__, _plain(attrs)) for obj, attrs in point.attributes]
    modes = [flag[1:] for flag in point.modes]
    return point.time, states, attributes, modes


@pytest.mark.parametrize("event", [False, True])
def test_full_history_of_compiled_steps(event, monkeypatch):
    """Records, step diagnostics and operating points match the general solver's."""
    built = {}
    for name, enabled, replay in (("python", False, False), ("replay", True, True), ("block", True, False)):
        network = build(event)
        Gauge("Gauge", network, pressure=network.component_list[-2].pressure)
        built[name] = _full(network, monkeypatch, enabled, replay)
    python, replay, block = (built[name] for name in ("python", "replay", "block"))
    assert block[0].history.records.blocks
    assert _rows(block[0]) == _rows(replay[0])
    for (name, attribute, t, value), (_, _, t2, other) in zip(_rows(block[0]), _rows(python[0])):
        assert t == t2
        if isinstance(value, float):
            assert abs(value - other) <= 1e-9 * max(1.0, abs(other)), (name, attribute, t)
    times = sorted(block[0].history.records.operating_points)
    assert times == sorted(python[0].history.records.operating_points)
    for time_value in times[::7]:
        left, right = _point(block[0], time_value), _point(replay[0], time_value)
        assert left[0] == right[0] and left[3] == right[3]
        assert repr(left[1]) == repr(right[1])
        assert repr(left[2]) == repr(right[2])
    a = [(d.time, d.dt, list(d.x0), list(d.sol.x), d.sol.nfev, d.sol.njev, d.sol.cost, list(d.residual))
         for d in block[0].step_diagnostics]
    b = [(d.time, d.dt, list(d.x0), list(d.sol.x), d.sol.nfev, d.sol.njev, d.sol.cost, list(d.residual))
         for d in replay[0].step_diagnostics]
    assert a == b
    for name in block[1]["components"]["Gauge"]:
        assert np.array_equal(block[1]["components"]["Gauge"][name]["values"],
                              replay[1]["components"]["Gauge"][name]["values"])
    for name, entry in python[1]["tracked"].items():
        for key in ("initial", "final", "min", "max", "time_min", "time_max"):
            assert block[1]["tracked"][name][key] == pytest.approx(entry[key], rel=1e-9, abs=1e-12), (name, key)


def test_linearize_inside_a_compiled_run(monkeypatch):
    """Operating points made from a run of compiled steps linearize like the general solver's."""
    found = {}
    for name, enabled in (("python", False), ("block", True)):
        network = build(False)
        solver, _ = _full(network, monkeypatch, enabled, False)
        if enabled:
            assert solver.history.records.blocks
        bottle = network.component_list[-2]
        result = solver.linearize(inputs=[bottle.opening], outputs=[bottle.pressure], times=[0.5, 1.0, 1.5])
        found[name] = result
    assert list(found["python"]) == list(found["block"])
    for time_value in found["python"]:
        left, right = found["python"][time_value], found["block"][time_value]
        for key in ("A", "B", "C", "D"):
            assert np.allclose(getattr(left, key), getattr(right, key), rtol=1e-7, atol=1e-12), key


def test_rate_probes_on_the_buffers_match_python(monkeypatch):
    from fullflow.Solvers import rates

    used = []
    buffer_samples = rates._buffer_samples

    def counted(*args):
        found = buffer_samples(*args)
        used.append(found is not None)
        return found

    results = {}
    for enabled in (False, True):
        monkeypatch.setattr(rates, "_buffer_samples", counted if enabled else lambda *args: None)
        network = build(True)
        solver = Transient(network)
        solver.solve(dt=0.05, t_final=2.0, history="tracked")
        # Going on finds the probe's compiled code already made.
        results[enabled] = solver.solve(dt=0.05, t_final=4.0, history="tracked")
    assert any(used)
    a, b = results[False], results[True]
    assert np.array_equal(a["time"], b["time"])
    for name, entry in a["tracked"].items():
        old = np.asarray(entry["values"], dtype=float)
        new = np.asarray(b["tracked"][name]["values"], dtype=float)
        scale = max(float(np.max(np.abs(old))), 1e-300)
        assert np.max(np.abs(new - old)) <= 1e-9 * scale, name


def test_event_trials_on_the_buffers_match_python(monkeypatch):
    from fullflow.Solvers.transient import events

    used = []
    event_trials = events.SequenceSwitches._event_trials

    def counted(self, *args):
        trials = event_trials(self, *args)
        if trials is None:
            return None

        def trial(*inner):
            found = trials(*inner)
            used.append(found is not None)
            return found
        return trial

    # With single steps on the buffers the general solver never locates an event itself.
    monkeypatch.setattr(lane, "SWITCHING", False)
    results = {}
    for enabled in (False, True):
        monkeypatch.setattr(events.SequenceSwitches, "_event_trials",
                            counted if enabled else lambda *args: None)
        network = build(True)
        solver = Transient(network)
        solver.solve(dt=0.05, t_final=2.0, history="tracked")
        # Going on finds the compiled code already checked.
        results[enabled] = solver.solve(dt=0.05, t_final=4.0, history="tracked")
    assert any(used)
    a, b = results[False], results[True]
    assert np.array_equal(a["time"], b["time"])
    for name, entry in a["tracked"].items():
        old = np.asarray(entry["values"], dtype=float)
        new = np.asarray(b["tracked"][name]["values"], dtype=float)
        scale = max(float(np.max(np.abs(old))), 1e-300)
        assert np.max(np.abs(new - old)) <= 1e-9 * scale, name


def density(pressure, temperature):
    return pressure / (287.0 * temperature)


def test_a_lookup_keeps_its_compiled_steps_for_the_next_solve():
    from fullflow import Lookup

    network = Network("Lane Lookup")
    pressure, opening, leak, vent = State(1.0), State(1.0), State(0.1), State(0.0)
    gas = Lookup("Gas", network, density, pressure=pressure, temperature=State(300.0))
    Bottle("Bottle", network, pressure=pressure, opening=opening, leak=leak, vent=gas.output)
    network.track("density", gas.output)
    solver = Transient(network)
    start = network.snapshot()
    first = solver.solve(t_final=0.5, dt=0.01, verbose=False)
    compiled = solver._cache()._compiled_transient[1]
    steps = solver._cache()._plain_steps[1]
    assert compiled is not None and steps is not None
    network.restore(start)
    second = solver.solve(t_final=0.5, dt=0.01, verbose=False)
    # The Lookup makes a new empty set of switched-off inputs for each solve.
    assert solver._cache()._compiled_transient[1] is compiled
    assert solver._cache()._plain_steps[1] is steps
    assert np.array_equal(first["tracked"]["density"]["values"], second["tracked"]["density"]["values"])


def test_minimal_history_of_compiled_steps_matches_the_general_solver(monkeypatch):
    """Extremes, their times, and first and last values, found for all steps at once."""
    import models

    words = ("initial", "final", "min", "max", "time_min", "time_max")
    results = {}
    for enabled in (False, True):
        monkeypatch.setattr(lane, "ENABLED", enabled)
        network, x, v = models.oscillator(frequency=2.0)
        results[enabled] = Transient(network).solve(
            dt=0.01, t_final=5.0, history="minimal",
            store={name: {word: (state, word) for word in words} for name, state in (("x", x), ("v", v))})
    for name in ("x", "v"):
        for word in words:
            assert results[True][name][word] == pytest.approx(results[False][name][word], rel=1e-9, abs=1e-12), (name, word)


def test_a_tracked_list_is_left_to_the_general_solver():
    """A value the step loop cannot record does not stop the solve."""
    import models

    network, x, v = models.oscillator(frequency=2.0)
    network.track("both", [x, v])
    result = Transient(network).solve(dt=0.01, t_final=0.5, history="tracked")
    both = result["tracked"]["both"]["values"][-1]
    assert both[0] == pytest.approx(result["tracked"]["x"]["values"][-1])
    assert both[1] == pytest.approx(result["tracked"]["v"]["values"][-1])


class Cells(Component):
    """Two cooling cells whose temperatures are one group of States."""

    def __init__(self, name, network, cells, first_dot=None, second_dot=None):
        self.setup()

    def evaluate_states(self):
        self.first_dot.value = -1.0 * self.cells[0].value
        self.second_dot.value = -2.0 * self.cells[1].value

    @property
    def dynamics(self):
        return [(self.cells[0], self.first_dot), (self.cells[1], self.second_dot)]


def test_a_group_of_states_is_recorded_as_its_array_at_every_step(monkeypatch):
    from fullflow import StateArray

    results = {}
    for enabled in (False, True):
        monkeypatch.setattr(lane, "ENABLED", enabled)
        network = Network("Cells")
        Cells("Cells", network, cells=StateArray([State(3.0), State(5.0)]))
        results[enabled] = Transient(network).solve(dt=0.05, t_final=1.0, history="full")
    old = results[False]["components"]["Cells"]["cells"]
    new = results[True]["components"]["Cells"]["cells"]
    assert len(old["values"]) == len(new["values"]) == 21
    for a, b in zip(old["values"], new["values"]):
        assert isinstance(b, np.ndarray) and b.shape == (2,)
        assert np.allclose(a, b, rtol=1e-12, atol=0.0)
    assert np.array_equal(old["initial"], new["initial"]) and np.allclose(old["final"], new["final"], rtol=1e-12)
    # Backward Euler of T' = -k T.
    assert new["values"][-1] == pytest.approx([3.0 / 1.05 ** 20, 5.0 / 1.1 ** 20], rel=1e-9)


class Latch(Component):
    """A position that follows a command through a steep curve: a jump of the command is a hard step."""

    def __init__(self, name, network, level, position, command, gain, level_dot=None, error=None):
        self.setup()

    def evaluate_states(self):
        away = self.position.value - self.command.value
        self.error.value = math.atan(self.gain.value * away) + 0.05 * away
        self.level_dot.value = self.position.value - self.level.value

    @property
    def dynamics(self):
        return [(self.level, self.level_dot)]

    @property
    def balances(self):
        return [(self.position, self.error)]


def test_a_step_newton_cannot_finish_is_evaluated_by_compiled_code_with_the_same_result(monkeypatch):
    from fullflow.Solvers.transient.operations import TransientStepSolve

    def run():
        network = Network("Latch")
        level, position, command = State(0.0), State(0.0), State(0.0)
        Sequence("Command", network, target=command, times=[0.0, 0.3], values=[0.0, 40.0])
        Latch("Latch", network, level=level, position=position, command=command, gain=State(3000.0))
        network.track("level", level)
        network.track("position", position)
        solver = Transient(network)
        result = solver.solve(dt=0.01, t_final=1.0, history="tracked", verbose=False)
        tracks = {name: np.array(entry["values"], dtype=float) for name, entry in result["tracked"].items()}
        return tracks, dict(solver.work_statistics)

    used = []
    original = TransientStepSolve._settled_rows

    def settled_rows(self, cache):
        compiled = original(self, cache)
        used.append(compiled is not None)
        return compiled

    monkeypatch.setattr(TransientStepSolve, "_settled_rows", settled_rows)
    found, work = run()
    # The jump needs the solver that takes over from Newton, and compiled code evaluated for it.
    assert work["scipy_solves"] > 0 and used and all(used)
    assert found["position"][-1] == pytest.approx(40.0, abs=1e-6)
    monkeypatch.setattr(TransientStepSolve, "_settled_rows", lambda self, cache: None)
    expected, python_work = run()
    assert all(np.array_equal(found[name], expected[name]) for name in expected)
    assert work["residual_calls"] == python_work["residual_calls"]


class Twice(Component):
    """Gives two of its States for the record once more, under names it already holds."""

    def __init__(self, name, network, level, gain, level_dot=None, shown=None):
        self.setup()

    def evaluate_states(self):
        self.level_dot.value = self.gain.value * (1.0 - self.level.value)
        self.shown.value = 2.0 * self.level.value

    @property
    def dynamics(self):
        return [(self.level, self.level_dot)]

    @property
    def export_attributes(self):
        return {"level": self.level, "shown": self.level_dot}


def test_two_rows_under_one_name_are_recorded_step_by_step():
    """A full history holds both values of every step after each other, as Python records them."""
    from fullflow.Engine import runtime

    results = {}
    for compiled in (False, True):
        saved = runtime.COMPILED
        runtime.COMPILED = compiled
        try:
            network = Network("Twice")
            Twice("Tank", network, level=State(0.0), gain=State(1.0))
            solver = Transient(network)
            results[compiled] = solver.solve(dt=0.1, t_final=2.0, history="full")["components"]["Tank"]
        finally:
            runtime.COMPILED = saved
    assert solver._cache()._plain_steps[1] is not None
    for name in ("level", "shown", "level_dot", "gain"):
        python, compiled = results[False][name], results[True][name]
        assert len(python["time"]) == (42 if name in ("level", "shown") else 21)
        assert np.array_equal(python["time"], compiled["time"]), name
        assert np.allclose(python["values"], compiled["values"], rtol=1e-9, atol=1e-12), name
        for field in ("initial", "final", "min", "max", "time_min", "time_max"):
            assert compiled[field] == pytest.approx(python[field], rel=1e-9, abs=1e-12), (name, field)
