"""A minimal history keeps the values ``store`` names: the ones a full history of the same solve has."""

import math

import h5py
import numpy as np
import pytest

import models
from fullflow import Component, Network, Sequence, State, SteadyState, Transient
from fullflow.Engine import runtime
from fullflow.Exceptions import TransientStepError

SINGLE = ("initial", "final", "min", "max", "time_min", "time_max")


@pytest.fixture(params=["python", "compiled"])
def route(request, monkeypatch):
    """Steps taken by Python, or by compiled code where the compiler is installed."""
    if request.param == "compiled":
        pytest.importorskip("llvmlite")
    else:
        monkeypatch.setattr(runtime, "COMPILED", False)
    return request.param


@pytest.fixture
def compiled():
    pytest.importorskip("llvmlite")


class Bottle(Component):
    """A pressure filled through a valve and drained by a leak."""

    def __init__(self, name, network, pressure, opening, leak, pressure_dot=None):
        self.setup()

    def evaluate_states(self):
        self.pressure_dot.value = (self.opening.value * (10.0 - self.pressure.value)
                                   - self.leak.value * self.pressure.value)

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


def bottle():
    network = Network("Bottle")
    pressure, opening, leak = State(1.0), State(1.0), State(0.3)
    Sequence("Valve", network, target=opening, inputs=[pressure, opening], function=valve, event=True)
    Bottle("Bottle", network, pressure=pressure, opening=opening, leak=leak)
    network.track("pressure", pressure)
    network.track("opening", opening)
    return network, pressure, opening


class Pair(Component):
    """A spring and mass whose position and speed are also given as one array."""

    def __init__(self, name, network, x, v, frequency, x_dot=None, v_dot=None, both=None):
        self.setup()

    def evaluate_states(self):
        self.x_dot.value = self.v.value
        self.v_dot.value = -self.frequency.value ** 2 * self.x.value
        self.both.value = np.array([self.x.value, self.v.value])

    @property
    def dynamics(self):
        return [(self.x, self.x_dot), (self.v, self.v_dot)]


def pair():
    network = Network("Pair")
    x, v = State(1.0), State(0.0)
    part = Pair("Spring", network, x=x, v=v, frequency=2.0)
    network.track("both", part.both)
    return network, x, v, part.both


class Stops(Component):
    """dx/dt = 1, and no value once x passes its limit."""

    def __init__(self, name, network, x, limit, x_dot=None):
        self.setup()

    def evaluate_states(self):
        if self.x.value > self.limit.value:
            raise ValueError("x went past its limit")
        self.x_dot.value = 1.0

    @property
    def dynamics(self):
        return [(self.x, self.x_dot)]


class Series(Component):
    """Two orifices in a row; the pressure between them makes the two flows equal."""

    def __init__(self, name, network, inlet, outlet, middle, first, second, flows=None):
        self.setup()

    def evaluate_states(self):
        up = self.inlet.value - self.middle.value
        down = self.middle.value - self.outlet.value
        self.flows.value = np.array([
            self.first.value * math.copysign(math.sqrt(abs(up) + 1e-12), up),
            self.second.value * math.copysign(math.sqrt(abs(down) + 1e-12), down),
        ])

    @property
    def balances(self):
        flows = self.flows.value
        return [(self.middle, flows[0] - flows[1])]


def series():
    network = Network("Series")
    parts = dict(inlet=State(9.0e5), outlet=State(1.0e5), middle=State(5.0e5), first=State(1.0), second=State(0.5))
    part = Series("Series", network, **parts)
    network.track("Middle [Pa]", parts["middle"])
    return network, parts, part


def same(a, b):
    """Equal to the last bit, for numbers and arrays alike."""
    return np.array_equal(np.asarray(a), np.asarray(b), equal_nan=True)


# ---- Transient solves -------------------------------------------------------------------

def test_every_word_gives_what_the_full_history_has(route):
    network, x, v = models.oscillator(frequency=2.0)
    full = Transient(network).solve(dt=0.01, t_final=5.0, history="full")
    network, x, v = models.oscillator(frequency=2.0)
    store = {"x": {word: (x, word) for word in SINGLE + ("trace",)},
             "v": {word: (v, word) for word in SINGLE + ("trace",)}}
    kept = Transient(network).solve(dt=0.01, t_final=5.0, history="minimal", store=store)
    assert same(kept["time"], full["time"])
    for name in ("x", "v"):
        track = full["tracked"][name]
        for word in SINGLE:
            assert kept[name][word] == track[word], (name, word)
        assert same(kept[name]["trace"], track["values"])
    assert kept["history"] == "minimal" and kept["solver"]["success"]
    assert not {"tracked", "components", "balances"} & set(kept)


def test_a_word_alone_is_the_track_of_that_name_and_a_state_alone_keeps_its_last_value(route):
    network, x, v = models.oscillator(frequency=2.0)
    full = Transient(network).solve(dt=0.01, t_final=2.0, history="full")
    network, x, v = models.oscillator(frequency=2.0)
    frequency = network.component_list[0].frequency
    kept = Transient(network).solve(dt=0.01, t_final=2.0, history="minimal", store={
        "inputs": {"frequency": frequency, "gravity": 9.81, "label": State("nominal")},
        "outputs": {"x": "max", "v": "trace", "x at the end": x},
    })
    assert kept["inputs"] == {"frequency": 2.0, "gravity": 9.81, "label": "nominal"}
    assert kept["outputs"]["x"] == full["tracked"]["x"]["max"]
    assert same(kept["outputs"]["v"], full["tracked"]["v"]["values"])
    assert kept["outputs"]["x at the end"] == full["tracked"]["x"]["final"]


def test_groups_have_any_names_and_may_hold_groups_or_be_left_out():
    network, x, v = models.oscillator()
    solver = Transient(network)
    start = network.snapshot()
    nested = solver.solve(dt=0.05, t_final=0.5, history="minimal", store={
        "What I set": {"Start [m]": (x, "initial")},
        "What came out": {"speed": {"largest": (v, "max"), "smallest": (v, "min")}},
    })
    assert nested["What I set"] == {"Start [m]": 1.0}
    assert set(nested["What came out"]["speed"]) == {"largest", "smallest"}
    assert "time" not in nested
    network.restore(start)
    flat = solver.solve(dt=0.05, t_final=0.5, history="minimal", store={"largest": (v, "max"), "x": "final"})
    assert flat["largest"] == nested["What came out"]["speed"]["largest"]
    assert set(flat) == {"largest", "x", "history", "solver", "events"}


@pytest.mark.parametrize("arguments, message", [
    (dict(history="full", store={"x": "max"}), 'store goes with history="minimal"'),
    (dict(history="tracked", store={"x": "max"}), 'store goes with history="minimal"'),
    (dict(history="minimal"), "Pass store"),
    (dict(history="summary"), "history must be"),
    (dict(history="minimal", store={}), "must be a dictionary"),
    (dict(history="minimal", store=["x"]), "must be a dictionary"),
    (dict(history="minimal", store={"x": "largest"}), "Choose one of"),
    (dict(history="minimal", store={"speed": "max"}), "no track of that name"),
    (dict(history="minimal", store={"x": ("x", "max")}), "Pass the State itself"),
    (dict(history="minimal", store={"x": (1.0, 2.0, 3.0)}), "must be a State"),
    (dict(history="minimal", store={"time": "max"}), "every result already has"),
    (dict(history="minimal", store={"solver": {"x": "max"}}), "every result already has"),
    (dict(history="minimal", store={"a b": State(1.0), "a  b": State(2.0)}), "named twice"),
    (dict(history="minimal", store={"group": {}}), "is empty"),
    (dict(history="minimal", store={3: "max"}), "must be text"),
])
def test_what_cannot_be_kept_is_refused_before_the_solve(arguments, message):
    network, x, v = models.oscillator()
    with pytest.raises(ValueError, match=message):
        Transient(network).solve(dt=0.1, t_final=0.2, **arguments)
    assert network.time.value == 0.0


def test_a_value_that_is_not_a_number_has_no_extremes(route):
    network, x, v = models.oscillator()
    flag = State(True)
    with pytest.raises(ValueError, match="is not a number"):
        Transient(network).solve(dt=0.1, t_final=0.2, history="minimal", store={"flag": (flag, "max")})
    network, x, v = models.oscillator()
    kept = Transient(network).solve(dt=0.1, t_final=0.2, history="minimal",
                                    store={"flag": State(True), "flags": (State(False), "trace")})
    assert kept["flag"] is True and kept["flags"] == [False, False, False]


def test_an_array_keeps_each_element_s_own_extremes(route):
    network, x, v, both = pair()
    full = Transient(network).solve(dt=0.01, t_final=4.0, history="full")
    values = np.asarray(full["tracked"]["both"]["values"])
    times = np.asarray(full["time"])
    network, x, v, both = pair()
    kept = Transient(network).solve(dt=0.01, t_final=4.0, history="minimal", store={
        "both": {"trace": (both, "trace"), "min": (both, "min"), "max": (both, "max"),
                 "time_min": (both, "time_min"), "time_max": (both, "time_max"),
                 "initial": (both, "initial"), "final": (both, "final")}})["both"]
    assert same(kept["trace"], values)
    assert same(kept["min"], values.min(axis=0)) and same(kept["max"], values.max(axis=0))
    assert same(kept["time_min"], times[values.argmin(axis=0)])
    assert same(kept["time_max"], times[values.argmax(axis=0)])
    assert same(kept["initial"], values[0]) and same(kept["final"], values[-1])


def test_switches_located_inside_steps_are_among_the_points(route):
    # A tracked history takes the same steps; a full one, on compiled code, differs from both in the last digits.
    network, pressure, opening = bottle()
    tracked = Transient(network).solve(dt=0.05, t_final=8.0, history="tracked")
    assert tracked["solver"]["work"]["localized_switches"] > 2
    network, pressure, opening = bottle()
    kept = Transient(network).solve(dt=0.05, t_final=8.0, history="minimal", store={
        "pressure": {word: (pressure, word) for word in SINGLE + ("trace",)},
        "opening": {"trace": (opening, "trace"), "last": opening}})
    assert same(kept["time"], tracked["time"])
    track = tracked["tracked"]["pressure"]
    for word in SINGLE:
        assert kept["pressure"][word] == track[word], word
    assert same(kept["pressure"]["trace"], track["values"])
    assert same(kept["opening"]["trace"], tracked["tracked"]["opening"]["values"])
    assert kept["opening"]["last"] == tracked["tracked"]["opening"]["final"]
    network, pressure, opening = bottle()
    full = Transient(network).solve(dt=0.05, t_final=8.0, history="full")
    assert same(kept["time"], full["time"])
    assert kept["pressure"]["trace"] == pytest.approx(np.asarray(full["tracked"]["pressure"]["values"]), rel=1e-8)


def test_with_accuracy_the_points_are_the_ones_a_full_history_keeps(route):
    network, x, v = models.oscillator(frequency=2.0)
    full = Transient(network).solve(dt=0.1, t_final=3.0, history="full", accuracy=1e-6)
    network, x, v = models.oscillator(frequency=2.0)
    kept = Transient(network).solve(dt=0.1, t_final=3.0, history="minimal", accuracy=1e-6,
                                    store={"x": "trace", "v max": (v, "max"), "when": (v, "time_max")})
    assert same(kept["time"], full["time"]) and same(kept["x"], full["tracked"]["x"]["values"])
    assert kept["v max"] == full["tracked"]["v"]["max"] and kept["when"] == full["tracked"]["v"]["time_max"]


def test_a_formula_is_kept_and_a_minimal_history_without_traces_does_not_grow(route):
    network, x, v = models.oscillator(frequency=2.0)
    full = Transient(network).solve(dt=0.01, t_final=3.0, history="full")
    energy = 4.0 * np.asarray(full["tracked"]["x"]["values"]) ** 2 + np.asarray(full["tracked"]["v"]["values"]) ** 2
    network, x, v = models.oscillator(frequency=2.0)
    solver = Transient(network)
    kept = solver.solve(dt=0.01, t_final=3.0, history="minimal",
                        store={"energy": (x * x * 4.0 + v * v, "max"), "low": (x * x * 4.0 + v * v, "min")})
    assert kept["energy"] == pytest.approx(energy.max(), rel=1e-13)
    assert kept["low"] == pytest.approx(energy.min(), rel=1e-13)
    held = solver.history.kept
    assert held.points == 301 and not held._times
    assert all(not found.parts for source in held.sources for found in source.kept.values())


def test_a_solve_that_fails_keeps_what_it_reached(route, tmp_path):
    network = Network("Stops")
    x, limit = State(0.0), State(0.55)
    Stops("Stops", network, x=x, limit=limit)
    solver = Transient(network)
    store = {"inputs": {"limit": limit}, "outputs": {"x": (x, "trace"), "largest": (x, "max"), "last": x}}
    with pytest.raises(TransientStepError):
        solver.solve(dt=0.1, t_final=1.0, history="minimal", store=store,
                     filename=str(tmp_path / "runs"), group="run_1")
    kept = solver._last_result
    assert kept["solver"]["success"] is False and "TransientStepError" in kept["solver"]["stop_reason"]
    assert kept["inputs"]["limit"] == 0.55
    assert 0.5 <= kept["outputs"]["largest"] <= 0.55 and kept["outputs"]["last"] == kept["outputs"]["largest"]
    assert len(kept["outputs"]["x"]) == len(kept["time"]) > 5
    solver.save(str(tmp_path / "runs"), group="again")
    with h5py.File(tmp_path / "runs.h5", "r") as file:
        for group in ("run_1", "again"):
            run = file[f"Stops/{group}/transient"]
            assert not run.attrs["success"] and "TransientStepError" in run.attrs["stop_reason"]
            assert run["inputs/limit"][()] == 0.55
            assert same(run["outputs/x"][()], kept["outputs"]["x"]) and same(run["time"][()], kept["time"])


def test_a_solve_that_fails_before_its_first_point_keeps_the_values_it_was_given(tmp_path):
    network = Network("Stops")
    x, limit = State(2.0), State(0.55)
    Stops("Stops", network, x=x, limit=limit)
    with pytest.raises(Exception):
        Transient(network).solve(dt=0.1, t_final=1.0, history="minimal", store={"limit": limit, "x": (x, "initial")},
                                 filename=str(tmp_path / "runs"))
    with h5py.File(tmp_path / "runs.h5", "r") as file:
        run = file["Stops/transient"]
        assert not run.attrs["success"] and run["limit"][()] == 0.55 and run["x"][()] == 2.0


# ---- Files ------------------------------------------------------------------------------

def test_the_file_holds_the_named_values_and_nothing_else(tmp_path):
    network, x, v = models.oscillator(frequency=2.0)
    solver = Transient(network)
    kept = solver.solve(dt=0.01, t_final=1.0, history="minimal", filename=str(tmp_path / "runs"), group="run 7", store={
        "inputs": {"Start [m]": (x, "initial")},
        "outputs": {"Peak speed [m/s]": (v, "max"), "x": "trace", "deeper": {"end": x}},
    })
    with h5py.File(tmp_path / "runs.h5", "r") as file:
        run = file["Oscillator/run_7/transient"]
        assert set(run) == {"inputs", "outputs", "time"}
        assert run.attrs["history"] == "minimal" and run.attrs["kind"] == "transient"
        assert run.attrs["success"] and run.attrs["stop_reason"] == "" and run.attrs["final_time"] == 1.0
        assert run.attrs["accepted_steps"] == 100
        assert set(run["inputs"]) == {"Start_[m]"} and set(run["outputs"]) == {"Peak_speed_[m_s]", "x", "deeper"}
        start = run["inputs/Start_[m]"]
        assert start[()] == 1.0 and start.attrs["name"] == "Start [m]" and start.attrs["statistic"] == "initial"
        assert run["outputs/Peak_speed_[m_s]"][()] == kept["outputs"]["Peak speed [m/s]"]
        assert run["outputs/deeper/end"][()] == kept["outputs"]["deeper"]["end"]
        trace = run["outputs/x"]
        assert same(trace[()], kept["outputs"]["x"]) and same(run["time"][()], kept["time"])
        assert trace.attrs["statistic"] == "trace" and trace.attrs["time_dataset"] == run["time"].name


def test_without_a_trace_no_times_are_written_and_a_run_can_be_saved_afterwards(tmp_path):
    network, x, v = models.oscillator()
    solver = Transient(network)
    solver.solve(dt=0.05, t_final=0.5, history="minimal", store={"out": {"largest": (v, "max")}})
    solver.save(str(tmp_path / "later"), group="case_1")
    solver.save(str(tmp_path / "later"), group="case_2")
    with h5py.File(tmp_path / "later.h5", "r") as file:
        assert set(file["Oscillator"]) == {"case_1", "case_2"}
        assert set(file["Oscillator/case_2/transient"]) == {"out"}


def test_processes_that_save_to_one_file_take_turns(tmp_path):
    import os
    import subprocess
    import sys
    from pathlib import Path

    script = Path(__file__).with_name("turns_check.py")
    done = subprocess.run([sys.executable, str(script), str(tmp_path / "shared"), "3", "25"],
                          capture_output=True, text=True, cwd=str(script.parent), env=dict(os.environ))
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.strip().splitlines()[-1] == "whole 75"


# ---- With compiled steps ------------------------------------------------------------

def test_the_step_loop_of_the_tracks_serves_a_minimal_history_of_tracked_values(compiled):
    network, x, v = models.oscillator(frequency=2.0)
    solver = Transient(network)
    start = network.snapshot()
    tracked = solver.solve(dt=0.01, t_final=2.0, history="tracked")
    cache = solver._cache()
    loop = cache._plain_steps[1]
    assert loop is not None and loop.recorded is None
    network.restore(start)
    kept = solver.solve(dt=0.01, t_final=2.0, history="minimal", store={"x": "max", "v": "trace", "start": (x, "initial")})
    assert cache._plain_steps[1] is loop
    assert kept["x"] == tracked["tracked"]["x"]["max"] and same(kept["v"], tracked["tracked"]["v"]["values"])


def test_a_value_that_is_not_tracked_gets_a_step_loop_that_is_kept(compiled):
    network, x, v = models.oscillator(frequency=2.0)
    solver = Transient(network)
    start = network.snapshot()
    solver.solve(dt=0.01, t_final=1.0, history="tracked")
    cache = solver._cache()
    of_tracks = cache._plain_steps[1]
    loops, results = [], []
    for _ in range(3):
        network.restore(start)
        # The formula is written again for each solve, as a script in a loop would.
        results.append(solver.solve(dt=0.01, t_final=1.0, history="minimal",
                                    store={"energy": (x * x * 4.0 + v * v, "max"), "x": "max"}))
        loops.append(cache._plain_steps[1])
    assert loops[0] is not of_tracks and loops[0].recorded is not None
    assert loops[1] is loops[0] and loops[2] is loops[0]
    assert results[1]["energy"] == results[0]["energy"] == results[2]["energy"]
    network.restore(start)
    solver.solve(dt=0.01, t_final=1.0, history="tracked")
    assert cache._plain_steps[1] is of_tracks
    network.restore(start)
    solver.solve(dt=0.01, t_final=1.0, history="minimal", store={"energy": (x * x * 4.0 + v * v, "max"), "x": "max"})
    assert cache._plain_steps[1] is loops[0]


def test_two_formulas_over_different_states_are_not_taken_for_one(compiled):
    network, x, v = models.oscillator(frequency=2.0)
    solver = Transient(network)
    start = network.snapshot()
    first = solver.solve(dt=0.01, t_final=1.0, history="minimal", store={"a": (x * 2.0, "max")})
    network.restore(start)
    second = solver.solve(dt=0.01, t_final=1.0, history="minimal", store={"a": (v * 2.0, "max")})
    assert first["a"] == 2.0 and second["a"] == 0.0


def test_an_input_nothing_changes_needs_no_place_in_the_step_loop(compiled):
    network, x, v = models.oscillator(frequency=2.0)
    frequency = network.component_list[0].frequency
    solver = Transient(network)
    kept = solver.solve(dt=0.01, t_final=1.0, history="minimal", store={
        "f": frequency, "largest": (frequency, "max"), "all": (frequency, "trace"), "x": "max"})
    assert kept["f"] == 2.0 and kept["largest"] == 2.0
    assert kept["all"].shape == (101,) and set(kept["all"].tolist()) == {2.0}
    assert len(solver._cache()._plain_steps[1].tracked) == 1


def test_a_study_restores_sets_and_solves_on_one_step_loop(compiled):
    network, x, v = models.oscillator(frequency=2.0)
    frequency = network.component_list[0].frequency
    solver = Transient(network)
    solver.initialize()
    start = network.snapshot()
    store = {"inputs": {"frequency": frequency}, "outputs": {"x": "min", "when": (x, "time_min")}}
    seen, loops = {}, set()
    for value in (2.0, 3.0, 2.0, 3.0):
        network.restore(start)
        frequency.value = value
        solver.initialize()
        kept = solver.solve(dt=0.01, t_final=2.0, history="minimal", store=store)
        assert kept["inputs"]["frequency"] == value
        assert seen.setdefault(value, kept["outputs"]) == kept["outputs"]
        loops.add(id(solver._cache()._plain_steps[1]))
    assert len(loops) == 1 and seen[2.0] != seen[3.0]


def test_printing_does_not_change_what_is_kept(route, capsys):
    network, x, v = models.oscillator()
    quiet = Transient(network).solve(dt=0.05, t_final=1.0, history="minimal", store={"x": "trace", "v": "min"})
    network, x, v = models.oscillator()
    loud = Transient(network).solve(dt=0.05, t_final=1.0, history="minimal", store={"x": "trace", "v": "min"},
                                    verbose=True, statistics=True)
    assert capsys.readouterr().out
    assert same(quiet["x"], loud["x"]) and quiet["v"] == loud["v"]


# ---- Steady solves ----------------------------------------------------------------------

def test_a_steady_solve_keeps_the_solved_value_of_each_name(tmp_path):
    network, parts, part = series()
    full = SteadyState(network).solve()
    solved = parts["middle"].value
    assert solved != 5.0e5
    network, parts, part = series()
    kept = SteadyState(network).solve(history="minimal", filename=str(tmp_path / "steady"), group="case 1", store={
        "inputs": {"inlet": parts["inlet"], "first": parts["first"]},
        "outputs": {"Middle [Pa]": "final", "flows": part.flows},
    })
    assert kept["inputs"] == {"inlet": 9.0e5, "first": 1.0}
    assert kept["outputs"]["Middle [Pa]"] == solved
    assert same(kept["outputs"]["flows"], full["components"]["Series"]["flows"]["final"])
    assert kept["history"] == "minimal" and kept["solver"]["success"]
    assert not {"tracked", "components", "balances"} & set(kept)
    with h5py.File(tmp_path / "steady.h5", "r") as file:
        run = file["Series/case_1/steady_state"]
        assert set(run) == {"inputs", "outputs"}
        assert run.attrs["history"] == "minimal" and run.attrs["kind"] == "steady_state" and run.attrs["success"]
        assert run["outputs/Middle_[Pa]"][()] == solved and same(run["outputs/flows"][()], kept["outputs"]["flows"])


@pytest.mark.parametrize("arguments, message", [
    (dict(history="minimal", store={"Middle [Pa]": "max"}), "has one value for each name"),
    (dict(history="minimal"), "Pass store"),
    (dict(store={"a": 1.0}), 'store goes with history="minimal"'),
    (dict(history="tracked"), "only applicable to transient"),
    (dict(history="summary"), "history must be"),
])
def test_a_steady_solve_refuses_what_it_cannot_keep(arguments, message):
    network, parts, part = series()
    with pytest.raises(ValueError, match=message):
        SteadyState(network).solve(**arguments)


def test_a_steady_evaluation_and_a_sweep_in_time_keep_named_values_too():
    network, parts, part = series()
    steady = SteadyState(network)
    once = steady.solve(static=True, history="minimal", store={"flows": part.flows, "inlet": parts["inlet"]})
    assert once["inlet"] == 9.0e5 and once["flows"].shape == (2,) and once["history"] == "minimal"
    network, parts, part = series()
    sweep = SteadyState(network).solve(dt=0.1, t_final=0.5, history="minimal",
                                      store={"middle": {"Middle [Pa]": "trace"}, "largest": (parts["middle"], "max")})
    assert len(sweep["time"]) == 6 and sweep["time"][-1] == pytest.approx(0.5)
    assert sweep["middle"]["Middle [Pa]"].shape == (6,)
    assert sweep["largest"] == sweep["middle"]["Middle [Pa]"].max()


def test_a_steady_solve_that_fails_keeps_the_values_it_was_given(tmp_path):
    network = Network("Stops")
    x, limit = State(2.0), State(0.55)
    Stops("Stops", network, x=x, limit=limit)
    with pytest.raises(Exception):
        SteadyState(network).solve(history="minimal", store={"limit": limit}, filename=str(tmp_path / "steady"))
    with h5py.File(tmp_path / "steady.h5", "r") as file:
        run = file["Stops/steady_state"]
        assert not run.attrs["success"] and "went past its limit" in run.attrs["message"]
        assert run["limit"][()] == 0.55


def test_a_state_that_holds_a_formula_is_followed_through_the_solve(route):
    """``State(a + b)`` holds its formula as its value: nothing writes the State, and it still changes."""
    def solve(history):
        network = Network("Bottle")
        pressure, opening, leak = State(1.0), State(1.0), State(0.3)
        Bottle("Bottle", network, pressure=pressure, opening=opening, leak=leak)
        double = State(pressure + pressure)
        alias = State(pressure)
        network.track("pressure", pressure)
        network.track("double", double)
        solver = Transient(network)
        if history == "minimal":
            return solver.solve(dt=0.1, t_final=1.0, history="minimal", store={
                "double": "trace", "largest": (double, "max"), "least": (double, "min"), "last": double,
                "alias": (alias, "trace"), "first": (alias, "initial")})
        return solver.solve(dt=0.1, t_final=1.0, history="tracked")["tracked"]

    kept, tracked = solve("minimal"), solve("tracked")
    expected = np.asarray(tracked["double"]["values"], dtype=float)
    assert len(set(expected)) == len(expected)
    assert np.array_equal(np.asarray(kept["double"], dtype=float), expected)
    assert kept["largest"] == expected.max() and kept["least"] == expected.min() and kept["last"] == expected[-1]
    assert np.array_equal(np.asarray(kept["alias"], dtype=float), np.asarray(tracked["pressure"]["values"], dtype=float))
    assert kept["first"] == 1.0


@pytest.mark.parametrize("stepper", [True, False])
@pytest.mark.parametrize("history", ["minimal", "tracked"])
def test_a_long_solve_hands_its_steps_over_as_it_goes(compiled, monkeypatch, history, stepper):
    """What a solve holds while it runs does not grow with its length, and the numbers do not change."""
    from fullflow.Solvers.transient import lane

    monkeypatch.setattr(lane, "STEPPER", stepper)
    handed = []
    finish = lane.Lane._finish

    def watched(self, steps, *arguments, **options):
        handed.append(len(steps))
        return finish(self, steps, *arguments, **options)

    monkeypatch.setattr(lane.Lane, "_finish", watched)
    found = {}
    for limit in (lane.HELD_STEPS, 100):
        monkeypatch.setattr(lane, "HELD_STEPS", limit)
        del handed[:]
        network, x, v = models.oscillator(frequency=2.0)
        store = {"store": {"x": (x, "final"), "high": (x, "max"), "when": (v, "time_min"), "v": (v, "trace")}}
        result = Transient(network).solve(dt=0.001, t_final=2.0005, history=history,
                                          **(store if history == "minimal" else {}))
        if history == "minimal":
            found[limit] = [np.asarray(result[name]) for name in ("x", "high", "when", "v", "time")]
        else:
            found[limit] = [np.asarray(result["tracked"][name]["values"]) for name in ("x", "v")] + [
                np.asarray(result["time"])]
        assert sum(handed) >= 1990
        if limit == 100:
            # A run of compiled steps ends within one filling of its table of the limit.
            assert max(handed) <= 100 + 64 and len(handed) >= 12
    for one, other in zip(found[lane.HELD_STEPS], found[100]):
        assert np.array_equal(one, other)


def test_a_full_history_keeps_every_step_of_a_run_together(compiled, monkeypatch):
    from fullflow.Solvers.transient import lane

    handed = []
    finish = lane.Lane._finish

    def watched(self, steps, *arguments, **options):
        handed.append(len(steps))
        return finish(self, steps, *arguments, **options)

    monkeypatch.setattr(lane.Lane, "_finish", watched)
    monkeypatch.setattr(lane, "HELD_STEPS", 100)
    network, x, v = models.oscillator(frequency=2.0)
    full = Transient(network).solve(dt=0.001, t_final=1.0, history="full")
    assert max(handed) > 900
    assert len(full["time"]) == 1001
