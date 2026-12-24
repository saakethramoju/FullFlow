"""The order of the components that a model's code shows is kept, so that a later run reads the model once."""

import numpy as np
import pytest

pytest.importorskip("llvmlite")

from fullflow import Component, Network, State, Transient
from fullflow.Engine import runtime
from fullflow.Engine.compiler import cache as kept
from fullflow.Engine.compiler import program as compiler


class Late(Component):
    """Follows ``source`` once x has passed 0.5: a read that an evaluation at the start does not take."""

    def __init__(self, name, network, x, source, x_dot=None, y=None):
        self.setup()

    def evaluate_states(self):
        if self.x.value > 0.5:
            self.y.value = 2.0 * self.source.value
        else:
            self.y.value = 0.0
        self.x_dot.value = 1.0

    @property
    def dynamics(self):
        return [(self.x, self.x_dot)]


class Source(Component):
    """Gives what ``Late`` reads, and comes after it in the network."""

    def __init__(self, name, network, x, value=None):
        self.setup()

    def evaluate_states(self):
        self.value.value = 3.0 + self.x.value


def model():
    network = Network("Late")
    x, value = State(0.0), State(0.0)
    late = Late("Late", network, x=x, source=value)
    Source("Source", network, x=x, value=value)
    network.track("y", late.y)
    return network


def solve(network):
    return np.asarray(Transient(network).solve(dt=0.01, t_final=1.0, history="tracked")["tracked"]["y"]["values"])


@pytest.fixture
def reads(monkeypatch):
    """Each reading of a model that was given up because its code showed another order."""
    given_up = []
    original = compiler._compiled

    def counting(*arguments, **named):
        try:
            return original(*arguments, **named)
        except compiler.ScheduleMissed:
            given_up.append(1)
            raise

    monkeypatch.setattr(compiler, "_compiled", counting)
    return given_up


def test_a_later_run_of_a_model_reads_it_once(reads, monkeypatch):
    monkeypatch.setattr(runtime, "COMPILED", False)
    expected = solve(model())
    monkeypatch.setattr(runtime, "COMPILED", True)
    assert expected[-1] == pytest.approx(2.0 * (3.0 + 1.0), rel=1e-9)

    first = solve(model())
    assert first == pytest.approx(expected, rel=1e-12, abs=1e-12)
    assert len(reads) >= 1, "the order of this model is only seen in its code"

    del reads[:]
    again = solve(model())
    assert np.array_equal(again, first)
    assert not reads


def test_a_note_that_no_longer_fits_costs_time_and_nothing_else(reads, monkeypatch):
    first = solve(model())
    network = model()
    cache_key = None
    original = kept.note

    def spoiled(key):
        nonlocal cache_key
        if key.endswith("-order"):
            cache_key = key
            # Places that are not in this model, and an order that cannot be.
            return {"reads": {"1": [["x", 0], ["s", 10 ** 6]], "7": [["a", 9, "y"]]}, "writes": {"0": [["x", 0]]}}
        return original(key)

    monkeypatch.setattr(kept, "note", spoiled)
    assert np.array_equal(solve(network), first)
    assert cache_key is not None


def test_code_of_a_model_with_a_note_is_made_once_and_not_again_when_asked_for(monkeypatch):
    solve(model())
    made = []
    original = compiler.CompiledTransient.__init__

    def counting(self, *arguments, **named):
        made.append(1)
        original(self, *arguments, **named)

    monkeypatch.setattr(compiler.CompiledTransient, "__init__", counting)
    network = model()
    solver = Transient(network)
    solver.solve(dt=0.01, t_final=1.0, history="tracked")
    assert len(made) == 1
    cache = solver._cache()
    code = cache._compiled_transient[1]
    key = cache._engine_evaluation[0]
    # Asked for again, as every step asks that Python directs: the code at hand is given.
    assert runtime.built_program(cache, key[3], key[4]) is code
    assert len(made) == 1


class Bus:
    """A plain object two components share: one leaves numbers on it for the other."""

    def __init__(self):
        self.demand = 0.0
        self.supply = 0.0


class Consumer(Component):
    def __init__(self, name, network, level, level_dot=None, flow=None):
        self.bus = None
        self.setup()

    def evaluate_states(self):
        self.flow.value = 0.1 * self.bus.demand
        self.level_dot.value = -self.flow.value

    @property
    def dynamics(self):
        return [(self.level, self.level_dot)]


class Controller(Component):
    def __init__(self, name, network, level, demand=None):
        self.bus = None
        self.setup()

    def evaluate_states(self):
        self.bus.demand = 2.0 * self.level.value
        self.demand.value = self.bus.demand


class Left(Component):
    """Reads what ``Right`` leaves on the bus and leaves something for it: a loop that only the bus shows."""

    def __init__(self, name, network, level, level_dot=None):
        self.bus = None
        self.setup()

    def evaluate_states(self):
        self.bus.demand = 2.0 * self.level.value + 0.2 * self.bus.supply
        self.level_dot.value = -0.1 * self.bus.demand

    @property
    def dynamics(self):
        return [(self.level, self.level_dot)]


class Right(Component):
    def __init__(self, name, network, level, shown=None):
        self.bus = None
        self.setup()

    def evaluate_states(self):
        self.bus.supply = 0.5 * self.level.value + 0.1 * self.bus.demand
        self.shown.value = self.bus.supply


def shared(kinds, compiled, solves=3):
    """(the levels of each solve, the programs made in each, the solver) with ``kinds`` on one bus."""
    made = []
    original = compiler.CompiledTransient.__init__

    def counting(self, *arguments, **named):
        made.append(1)
        original(self, *arguments, **named)

    saved = runtime.COMPILED
    runtime.COMPILED = compiled
    compiler.CompiledTransient.__init__ = counting
    try:
        network = Network("Bus")
        level = State(1.0)
        parts = [kind(kind.__name__, network, level=level) for kind in kinds]
        bus = Bus()
        for part in parts:
            part.bus = bus
        network.track("level", level)
        solver = Transient(network)
        start = network.snapshot()
        levels, programs = [], []
        for _ in range(solves):
            network.restore(start)
            before = len(made)
            levels.append(np.asarray(solver.solve(dt=0.1, t_final=1.0, history="tracked")["tracked"]["level"]["values"]))
            programs.append(len(made) - before)
    finally:
        runtime.COMPILED = saved
        compiler.CompiledTransient.__init__ = original
    return levels, programs, solver


@pytest.mark.parametrize("kinds", [(Controller, Consumer), (Consumer, Controller)])
def test_a_number_left_on_a_shared_object_orders_the_two_components(kinds):
    """The consumer may be made first: it is evaluated after the controller all the same."""
    python, _, _ = shared(kinds, False)
    compiled, programs, solver = shared(kinds, True)
    for a, b in zip(python, compiled):
        assert np.array_equal(a, b)
    # Backward Euler of level' = -0.2 level.
    assert compiled[0][-1] == pytest.approx(1.02 ** -10, rel=1e-12)
    assert programs[1:] == [0, 0]
    assert solver._cache()._plain_steps[1] is not None


def test_a_loop_through_a_shared_object_is_left_to_python():
    """Python does not see such a loop, and what it gives depends on every evaluation it made: no code gives that."""
    python, _, _ = shared((Left, Right), False)
    compiled, programs, solver = shared((Left, Right), True)
    # The code is read until the loop shows, in the first solve, and not again.
    assert programs[1:] == [0, 0]
    entry = solver._cache().__dict__.get("_compiled_transient")
    assert entry is None or entry[1] is None
    assert any("loop" in why for _, why in runtime.python_notes(solver._cache()))
    for a, b in zip(python[1:], compiled[1:]):
        assert np.array_equal(a, b)
    assert compiled[0] == pytest.approx(python[0], rel=1e-9)


class Leaky(Component):
    """A level that falls through a leak which a command opens later."""

    def __init__(self, name, network, level, leak, level_dot=None):
        self.setup()

    def evaluate_states(self):
        self.level_dot.value = -self.leak.value * self.level.value

    @property
    def dynamics(self):
        return [(self.level, self.level_dot)]


def commanded():
    """The Sequence comes after the component that reads what its command writes, and the command starts at 0.5."""
    import fullplot as fplt

    from fullflow import Sequence

    network = Network("Commanded")
    level, leak = State(1.0), State(0.1)
    Leaky("Leaky", network, level=level, leak=leak)
    program = Sequence("Program", network)
    program.command(leak, fplt.Trace(x=[0.0, 10.0], y=[0.8, 0.8], name="More Leak", role="command"), condition=0.5)
    network.track("level", level)
    return network


def test_what_a_sequence_writes_later_orders_the_model_before_it_is_read(reads, monkeypatch):
    """One evaluation at the start shows no write of the command: the Sequence says what it will write."""
    pytest.importorskip("fullplot")
    monkeypatch.setattr(runtime, "COMPILED", False)
    network = commanded()
    expected = np.asarray(Transient(network).solve(dt=0.01, t_final=1.0, history="tracked")["tracked"]["level"]["values"])
    monkeypatch.setattr(runtime, "COMPILED", True)
    network = commanded()
    solver = Transient(network)
    found = np.asarray(solver.solve(dt=0.01, t_final=1.0, history="tracked")["tracked"]["level"]["values"])
    assert found == pytest.approx(expected, rel=1e-12, abs=1e-12)
    assert solver._cache().__dict__.get("_compiled_transient", (None, None))[1] is not None
    # The leak opened: the level fell faster in the second half.
    assert found[-1] < np.exp(-0.1) * 0.9
    assert not reads, "the model was read, ordered again and read a second time"


class Plant(Component):
    """x' = u - k x, and an output y = 2 x + u."""

    def __init__(self, name, network, x, u, k, x_dot=None, y=None):
        self.setup()

    def evaluate_states(self):
        self.y.value = 2.0 * self.x.value + self.u.value
        self.x_dot.value = self.u.value - self.k.value * self.x.value

    @property
    def dynamics(self):
        return [(self.x, self.x_dot)]


def follows(t, y):
    return 0.9 - 0.3 * y


def fed_back():
    """A controller that sets u from the output of the step before."""
    from fullflow import Sequence

    network = Network("Fed Back")
    x, u = State(0.2), State(0.5)
    plant = Plant("Plant", network, x=x, u=u, k=State(0.8), y=State(0.9))
    Sequence("Controller", network, target=u, function=follows, inputs=[plant.y])
    network.track("u", u)
    network.track("y", plant.y)
    return network


def test_a_sequence_that_is_fed_back_starts_from_the_row_python_starts_from(monkeypatch):
    """Putting the model in its order evaluates nothing: an evaluation more would move the command on."""
    def rows():
        result = Transient(fed_back()).solve(dt=0.01, t_final=0.2, history="tracked")["tracked"]
        return {name: np.asarray(track["values"], dtype=float) for name, track in result.items()}

    monkeypatch.setattr(runtime, "COMPILED", False)
    expected = rows()
    monkeypatch.setattr(runtime, "COMPILED", True)
    found = rows()
    for name in expected:
        assert found[name][0] == expected[name][0], name
        assert found[name] == pytest.approx(expected[name], rel=1e-12, abs=1e-12)
