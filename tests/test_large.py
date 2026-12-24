"""A model of any size stays on compiled code.

What the solver does to every State after a step, moving its history on, is
one loop in compiled code over where the States lie, not a line written out
for each State: a model has no number of States beyond which it is left to
Python. A model with more unknowns than a dense matrix is good for has its
steps taken on the compiled rows with matrices that keep only the entries a
row can have.
"""

import numpy as np
import pytest

pytest.importorskip("llvmlite")

from fullflow import Component, Network, Sensor, Sequence, State, StateArray, Transient
from fullflow.Engine import runtime
from fullflow.Engine.newton import DENSE_LIMIT
from fullflow.Engine.runtime import python_notes


class Cells(Component):
    """Ten cells that cool, each with an equation of its own."""

    def __init__(self, name: str, network: Network, temperature: StateArray[10], rate: StateArray[10] = None,
                 heating: State = 0.0):
        self.setup()

    def evaluate_states(self):
        self.rate.value = -0.1 * self.temperature.value + self.heating.value

    @property
    def dynamics(self):
        return [(self.temperature[i], self.rate[i]) for i in range(10)]


class Wide(Component):
    """One equation, and thirty States that are worked out from its unknown."""

    def __init__(self, name: str, network: Network, level: State, rate: State = None, shown: StateArray[30] = None,
                 flag: State = None, count: State = None):
        self.setup()

    def evaluate_states(self):
        level = self.level.value
        self.rate.value = -0.3 * level
        self.shown.value = level * np.arange(1.0, 31.0)
        self.flag.value = level > 0.5
        self.count.value = int(10.0 * level)

    @property
    def dynamics(self):
        return [(self.level, self.rate)]


class Summed(Component):
    """Adds up more numbers than a loop inside a component may be written out for."""

    def __init__(self, name: str, network: Network, level: State, rate: State = None):
        self.setup()
        self.weights = [1.0e-3] * 600

    def evaluate_states(self):
        total = 0.0
        for weight in self.weights:
            total += weight * self.level.value
        self.rate.value = -total

    @property
    def dynamics(self):
        return [(self.level, self.rate)]


def cells(groups, extra=None):
    network = Network("Cells")
    parts = [Cells(f"Cells {index}", network, temperature=[300.0 + index] * 10) for index in range(groups)]
    network.track("first", parts[0].temperature[0])
    network.track("last", parts[-1].temperature)
    if extra is not None:
        extra(network, parts)
    return network


def solved(network, compiled, t_final=0.5, **more):
    saved = runtime.COMPILED
    runtime.COMPILED = compiled
    try:
        solver = Transient(network)
        result = solver.solve(dt=0.01, t_final=t_final, history="tracked", verbose=False, **more)
    finally:
        runtime.COMPILED = saved
    return solver, {name: np.asarray(track["values"], dtype=float) for name, track in result["tracked"].items()}


def loop(solver):
    found = solver._cache().__dict__.get("_plain_steps")
    return None if found is None else found[1]


def close(first, second, tolerance):
    assert first.keys() == second.keys()
    for name in first:
        assert first[name].shape == second[name].shape, name
        scale = max(float(np.max(np.abs(second[name]))), 1e-12)
        assert float(np.max(np.abs(first[name] - second[name]))) <= tolerance * scale, name
    return True


def histories(network):
    """What every State of the network holds, and held one and two steps ago."""
    found = []
    for component in network.component_list:
        for value in vars(component).values():
            states = (value,) if isinstance(value, State) else getattr(value, "_flat_members", ())
            for state in states:
                found.append((state._value, state._previous, state._second_previous))
    return found


def test_more_states_than_a_loop_is_written_out_for_stay_in_the_compiled_step_loop():
    def wide():
        network = Network("Wide")
        parts = [Wide(f"Wide {index}", network, level=1.0 + 0.1 * index) for index in range(20)]
        network.track("level", parts[3].level)
        network.track("shown", parts[-1].shown)
        return network

    network = wide()
    solver, tracks = solved(network, True)
    lane = loop(solver)
    # Twenty unknowns and 680 States with a history: the step loop is the compiled one.
    assert len(histories(network)) > 512 and lane is not None and lane.stepper is not None
    assert python_notes(solver._cache()) == []
    reference = wide()
    _, expected = solved(reference, False)
    assert close(tracks, expected, 1e-9)
    # Each State holds what it holds in Python, one and two steps back: numbers, truth values and
    # whole numbers alike.
    mine, theirs = histories(network), histories(reference)
    assert len(mine) == len(theirs)
    for (value, previous, second), (other, other_previous, other_second) in zip(mine, theirs):
        assert type(previous) is type(other_previous) and type(second) is type(other_second)
        assert value == pytest.approx(other, rel=1e-9) and previous == pytest.approx(other_previous, rel=1e-9)
        assert second == pytest.approx(other_second, rel=1e-9)


@pytest.mark.parametrize("groups", [26, pytest.param(100, marks=pytest.mark.slow), pytest.param(300, marks=pytest.mark.slow)])
def test_a_model_of_many_cells_stays_compiled(groups):
    assert 10 * groups > DENSE_LIMIT
    solver, tracks = solved(cells(groups), True)
    assert loop(solver) is not None and python_notes(solver._cache()) == []
    _, expected = solved(cells(groups), False)
    assert close(tracks, expected, 1e-8)
    # Backward Euler by hand: each cell cools by itself.
    by_hand = (300.0 + groups - 1) * (1.0 + 0.1 * 0.01) ** -50
    assert tracks["last"][-1] == pytest.approx(np.full(10, by_hand), rel=1e-7)
    # A second solve gives the first one's numbers.
    network = cells(groups)
    solver = Transient(network)
    start = network.snapshot()
    runs = []
    for _ in range(2):
        network.restore(start)
        result = solver.solve(dt=0.01, t_final=0.3, history="tracked", verbose=False)
        runs.append(np.asarray(result["tracked"]["last"]["values"]))
    assert np.array_equal(runs[0], runs[1])


def heated(t, first):
    return 5.0 if first < 299.0 else 0.0


def with_a_switch(network, parts):
    Sequence("Heater", network, target=parts[0].heating, inputs=[parts[0].temperature[0]], event=True, function=heated)
    network.track("heating", parts[0].heating)


def with_a_rate(network, parts):
    network.track("cooling", parts[1].temperature[0].derivative)
    network.track("all rates", parts[2].temperature.derivative)


def with_a_sensor(network, parts):
    sensor = Sensor("Cold", network, reading=parts[0].temperature[0] - 273.15)
    network.track("reading", sensor.reading)


@pytest.mark.parametrize("extra", [with_a_switch, with_a_rate, with_a_sensor], ids=["a located switch", "rates", "a Sensor"])
def test_a_large_model_works_with_what_a_small_one_has(extra):
    solver, tracks = solved(cells(26, extra), True, t_final=1.0)
    _, expected = solved(cells(26, extra), False, t_final=1.0)
    assert loop(solver) is not None
    assert close(tracks, expected, 1e-6)
    if extra is with_a_switch:
        # The heater came on, at an instant that was located.
        assert tracks["heating"].max() == 5.0 and tracks["heating"][0] == 0.0


def test_a_large_model_works_with_accuracy():
    solver, tracks = solved(cells(26), True, t_final=0.2, accuracy=1e-6)
    _, expected = solved(cells(26), False, t_final=0.2, accuracy=1e-6)
    assert close(tracks, expected, 1e-6)
    # Closer to the cooling itself than a plain step is.
    exact = 325.0 * np.exp(-0.1 * 0.2)
    assert abs(tracks["last"][-1][0] - exact) < 1e-4 * exact


def test_a_loop_inside_a_component_is_written_out_only_so_far():
    network = Network("Summed")
    part = Summed("Summed", network, level=2.0)
    network.track("level", part.level)
    solver, tracks = solved(network, True)
    # The component is left to Python, and says why; the numbers are right.
    notes = python_notes(solver._cache())
    assert len(notes) == 1 and "Summed" in notes[0][1] and "loop too long to unroll" in notes[0][1]
    assert tracks["level"][-1] == pytest.approx(2.0 * (1.0 + 0.6 * 0.01) ** -50, rel=1e-8)


class Follow(Component):
    def __init__(self, name: str, network: Network, value: State, last: State = None, lasts: StateArray[2] = None,
                 pair: StateArray[2] = (1.0, 2.0)):
        self.setup()

    def evaluate_states(self):
        self.last.value = self.value.previous
        self.lasts.value = self.pair.previous


@pytest.mark.parametrize("compiled", [False, True])
def test_previous_is_the_value_itself_before_the_first_step(compiled):
    network = Network("Previous")
    follow = Follow("Follow", network, value=State(5.0))
    network.track("last", follow.last)
    solver, tracks = solved(network, compiled, t_final=0.3)
    assert tracks["last"].tolist() == [5.0] * len(tracks["last"])
    assert follow.last.value == 5.0 and follow.lasts.value.tolist() == [1.0, 2.0]


def test_previous_of_a_state_with_no_value_is_still_an_error():
    assert State(2.0).previous == 2.0
    assert (2.0 * State(3.0)).previous == 6.0
    assert StateArray([1.0, 2.0]).previous.tolist() == [1.0, 2.0]
    for empty in (State(), 2.0 * State()):
        with pytest.raises(ValueError, match="has no previous"):
            empty.previous
    with pytest.raises(ValueError, match="has no previous"):
        StateArray([State(1.0), State()]).previous
    # Once a step was accepted, it is what the State held then.
    state = State(1.0)
    state.store_previous()
    state.value = 2.0
    assert state.previous == 1.0
