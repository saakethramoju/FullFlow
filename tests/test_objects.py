"""Names, lists and other objects that are not numbers, in States and in plain attributes.

Compiled code works with numbers. A name or an object it takes as fixed when the
code is made, and looks again where each solve starts. That is right while nothing
changes the name during a solve. A component that gives another one a name or an
object at every evaluation is different: the two then run in Python together, and
the rest of the model stays compiled. A study that gives such a value another one
at solve after solve gets new code a few times, and then has the components that
read it run in Python, in place of new code at every solve.
"""

import numpy as np
import pytest

from fullflow import Component, Network, State, SteadyState, Transient
from fullflow.Engine import runtime, steady


@pytest.fixture(params=["python", "compiled"])
def route(request, monkeypatch):
    if request.param == "compiled":
        pytest.importorskip("llvmlite")
    else:
        monkeypatch.setattr(runtime, "COMPILED", False)
    return request.param


@pytest.fixture(autouse=True)
def notes_of_its_own(tmp_path):
    """Each test starts without what an earlier run kept."""
    try:
        from fullflow.Engine.compiler import cache
    except ImportError:
        yield
        return
    before = cache.FOLDER
    cache.FOLDER = tmp_path
    yield
    cache.FOLDER = before


@pytest.fixture
def builds(monkeypatch):
    """One entry for each time code is made for a model."""
    pytest.importorskip("llvmlite")
    from fullflow.Engine.compiler import program as compiler

    made = []
    original = compiler.CompiledTransient.__init__

    def counting(self, *arguments, **named):
        made.append(1)
        original(self, *arguments, **named)

    monkeypatch.setattr(compiler.CompiledTransient, "__init__", counting)
    return made


@pytest.fixture
def code_at_once(monkeypatch):
    """Make code at a network's second steady solve and its first transient one, and keep it."""
    monkeypatch.setattr(steady, "_BUILD_SECONDS", 1e-9)
    monkeypatch.setattr(steady, "_BUILD_SECONDS_AN_ITEM", 0.0)
    monkeypatch.setattr(steady, "_FASTER", float("inf"))
    monkeypatch.setattr(runtime, "EAGER", True)


def code(solver):
    entry = solver._cache().__dict__.get("_compiled_transient")
    return entry[1] if entry is not None else None


# ---- A component gives another one a name -----------------------------------------------

class Regime(Component):
    def __init__(self, name, network, flow, regime=None):
        self.setup()
        self.regime.value = "laminar"

    def evaluate_states(self):
        self.regime.value = "laminar" if abs(self.flow.value) < 1.0 else "turbulent"


class Pipe(Component):
    def __init__(self, name, network, upstream, downstream, regime, flow):
        self.error = 0.0
        self.setup()

    def evaluate_states(self):
        dp = self.upstream.value - self.downstream.value
        if self.regime.value == "laminar":
            needed = 1.0e5 * self.flow.value
        else:
            needed = 0.5e5 * self.flow.value * (1.0 + abs(self.flow.value))
        self.error = dp - needed

    @property
    def balances(self):
        return [(self.flow, self.error)]


def pipe_flows():
    network = Network("Pipe")
    up, flow = State(1.5e5), State(0.5)
    regime = Regime("Regime", network, flow=flow)
    Pipe("Pipe", network, upstream=up, downstream=1.0e5, regime=regime.regime, flow=flow)
    solver = SteadyState(network)
    start = network.snapshot()
    found = []
    for k in range(8):
        network.restore(start)
        up.value = 1.5e5 + 2.5e4 * k        # the flow passes 1.0 at the third value
        solver.solve()
        found.append(float(flow.value))
    return found, network


def test_a_name_given_at_every_evaluation_is_followed_in_a_steady_solve(code_at_once):
    pytest.importorskip("llvmlite")
    compiled, network = pipe_flows()
    rows = steady.rows_for(network)
    # Both components run in Python, so no code is kept for this model.
    assert rows.compiled is None and "set by a component that runs in Python" in rows.reason
    runtime.COMPILED = False
    try:
        python, _ = pipe_flows()
    finally:
        runtime.COMPILED = True
    assert compiled == pytest.approx(python, rel=1e-12)
    assert compiled[-1] == pytest.approx(1.679449, rel=1e-6)


class Properties(Component):
    """Gives the fluid's properties as one dictionary."""

    def __init__(self, name, network, temperature, fluid=None):
        self.setup()
        self.fluid.value = {"density": 1000.0, "viscosity": 1.0e-3}

    def evaluate_states(self):
        self.fluid.value = {"density": 1000.0 - 0.2 * (self.temperature.value - 293.0), "viscosity": 1.0e-3}


class Heated(Component):
    def __init__(self, name, network, temperature, fluid, temperature_dot=None, mass=None):
        self.setup()

    def evaluate_states(self):
        self.mass.value = self.fluid.value["density"] * 0.5
        self.temperature_dot.value = 2000.0 / (self.mass.value * 4180.0)

    @property
    def dynamics(self):
        return [(self.temperature, self.temperature_dot)]


class Bystander(Component):
    """Has nothing to do with the dictionary: dy/dt = -y."""

    def __init__(self, name, network, y, y_dot=None):
        self.setup()

    def evaluate_states(self):
        self.y_dot.value = -self.y.value

    @property
    def dynamics(self):
        return [(self.y, self.y_dot)]


def heated():
    network = Network("Heated Tank")
    temperature = State(293.0)
    properties = Properties("Properties", network, temperature=temperature)
    Heated("Tank", network, temperature=temperature, fluid=properties.fluid)
    Bystander("Bystander", network, y=State(1.0))
    network.track("T", temperature)
    return network


def heat(network, solves=3):
    solver = Transient(network)
    start = network.snapshot()
    found = []
    for _ in range(solves):
        network.restore(start)
        found.append(float(solver.solve(dt=1.0, t_final=50.0, history="tracked")["tracked"]["T"]["values"][-1]))
    return found, solver


def test_an_object_given_at_every_evaluation_makes_code_once(code_at_once, builds):
    compiled, solver = heat(heated())
    # One program, and one more try with the inputs' numbers as part of the code.
    assert len(builds) <= 2
    found = code(solver)
    reasons = list(found.python_steps.values())
    assert len(reasons) == 2 and "set by a component that runs in Python" in reasons[1]
    # The component that neither gives nor reads the dictionary stays compiled.
    assert len(found.steps) == 3
    runtime.COMPILED = False
    try:
        python, _ = heat(heated())
    finally:
        runtime.COMPILED = True
    assert compiled == pytest.approx(python, rel=1e-9)


def test_a_step_in_python_that_reads_another_ones_object_runs_at_every_evaluation(code_at_once):
    """Its input changes with the unknowns although no number it reads does."""
    pytest.importorskip("llvmlite")
    _, solver = heat(heated(), solves=1)
    found = code(solver)
    assert found.python_steps and not found.load_steps
    assert found.differences


# ---- A study gives a name another value at every solve ------------------------------------

class Law(Component):
    """dy/dt = -k y or -k sqrt(y), by a name."""

    def __init__(self, name, network, y, law="sqrt", y_dot=None):
        self.k = 0.5
        self.setup()

    def evaluate_states(self):
        if self.law.value == "sqrt":
            self.y_dot.value = -self.k * max(self.y.value, 0.0) ** 0.5
        else:
            self.y_dot.value = -self.k * self.y.value

    @property
    def dynamics(self):
        return [(self.y, self.y_dot)]


def law_study(names, compiled=True):
    before = runtime.COMPILED
    runtime.COMPILED = compiled
    try:
        network = Network("Law")
        part = Law("Law", network, y=State(1.0))
        Bystander("Bystander", network, y=State(1.0))
        network.track("y", part.y)
        solver = Transient(network)
        start = network.snapshot()
        found = []
        for name in names:
            network.restore(start)
            part.law.value = name
            found.append(float(solver.solve(dt=0.01, t_final=1.0, history="tracked")["tracked"]["y"]["values"][-1]))
        return found, solver
    finally:
        runtime.COMPILED = before


def test_a_name_that_changes_at_every_solve_stops_making_code(code_at_once, builds):
    names = [f"law {k}" if k % 3 else "sqrt" for k in range(12)]
    compiled, solver = law_study(names)
    made = len(builds)
    more, _ = law_study(names[:1])
    assert compiled == pytest.approx(law_study(names, compiled=False)[0], rel=1e-9)
    # New code at the first solves in a row, then the component that reads the name runs in Python.
    found = code(solver)
    assert made <= 12
    assert len(found.python_steps) == 1 and "one solve after another" in list(found.python_steps.values())[0]
    del builds[:]
    network = solver.network
    start = network.snapshot()
    for name in ("a", "b", "c", "sqrt"):
        network.restore(start)
        network.component_list[0].law.value = name
        solver.solve(dt=0.01, t_final=1.0, history="tracked")
    assert not builds


def test_a_name_that_changes_now_and_then_keeps_its_code(code_at_once, builds):
    """Many solves between two changes: each new name is worth new code."""
    names = []
    for name in ("sqrt", "linear", "sqrt", "linear", "sqrt", "linear"):
        names += [name] * 4
    compiled, solver = law_study(names)
    assert compiled == pytest.approx(law_study(names, compiled=False)[0], rel=1e-9)
    assert not code(solver).python_steps


# ---- Whole numbers ----------------------------------------------------------------------

class Gain(Component):
    def __init__(self, name, network, y, y_dot=None):
        self.gain = 0.5
        self.setup()

    def evaluate_states(self):
        self.y_dot.value = -0.1 * self.gain * max(self.y.value, 0.0) ** 0.5

    @property
    def dynamics(self):
        return [(self.y, self.y_dot)]


def gains(values, compiled=True, kind=Gain):
    before = runtime.COMPILED
    runtime.COMPILED = compiled
    try:
        network = Network("Gain")
        part = kind("Gain", network, y=State(1.0))
        network.track("y", part.y)
        solver = Transient(network)
        start = network.snapshot()
        found = []
        for value in values:
            network.restore(start)
            part.gain = value
            found.append(float(solver.solve(dt=0.01, t_final=1.0, history="tracked")["tracked"]["y"]["values"][-1]))
        return found, solver
    finally:
        runtime.COMPILED = before


def test_whole_numbers_and_floats_in_turn_make_code_for_each_once(code_at_once, builds):
    """A whole number is read as a whole number and a float as a float: Python treats them differently."""
    values = (0.5, 1, 2, 5, 10, 20, 0.25, 0.75, 1.5, 2.5, 3, 4.5, 7, 0.1, 8, 0.2)
    compiled, solver = gains(values)
    # The first code, code that reads a whole number, and code that reads a float.
    assert len(builds) == 3
    assert not code(solver).python_steps
    assert compiled == pytest.approx(gains(values, compiled=False)[0], rel=1e-12)


def test_whole_numbers_alone_are_read_as_the_code_runs(code_at_once, builds):
    values = (1, 2, 3, 4, 5, 6, 7, 8)
    compiled, solver = gains(values)
    assert len(builds) == 2
    assert compiled == pytest.approx(gains(values, compiled=False)[0], rel=1e-12)


class Counted(Gain):
    """The gain is used as a count."""

    def evaluate_states(self):
        total = 0.0
        for _ in range(self.gain):
            total += 0.01
        self.y_dot.value = -total * max(self.y.value, 0.0) ** 0.5


def test_a_whole_number_used_as_a_count_is_still_right(code_at_once, builds):
    values = (1, 2, 3, 4, 5, 6, 7, 8, 9)
    compiled, solver = gains(values, kind=Counted)
    assert compiled == pytest.approx(gains(values, compiled=False, kind=Counted)[0], rel=1e-12)
    # The count is read as the code runs, like any whole number.
    assert len(builds) == 2
    assert not code(solver).python_steps


class Asks(Gain):
    """Does something else with a whole number than with a float."""

    def evaluate_states(self):
        gain = self.gain * 2.0 if isinstance(self.gain, int) else self.gain
        self.y_dot.value = -0.1 * gain * max(self.y.value, 0.0) ** 0.5


def test_asking_whether_a_number_is_whole_is_answered_as_in_python(code_at_once):
    pytest.importorskip("llvmlite")
    values = (0.5, 1, 1.5, 2, 3, 2.5, 4, 5, 6.5, 7, 8)
    compiled, _ = gains(values, kind=Asks)
    assert compiled == pytest.approx(gains(values, compiled=False, kind=Asks)[0], rel=1e-12)


def test_a_whole_number_too_large_for_a_float_is_not_read_as_one(code_at_once):
    pytest.importorskip("llvmlite")
    values = (1, 2 ** 60 + 1, 3, 2 ** 61 + 3, 5)

    class Parity(Gain):
        def evaluate_states(self):
            self.y_dot.value = -0.1 * (self.gain % 2) * max(self.y.value, 0.0) ** 0.5

    compiled, _ = gains(values, kind=Parity)
    assert compiled == pytest.approx(gains(values, compiled=False, kind=Parity)[0], rel=1e-12)


# ---- Which object it is ------------------------------------------------------------------

LAMINAR, TURBULENT = object(), object()


class Chooses(Component):
    """Tells one object from another by which object it is."""

    def __init__(self, name, network, x, x_dot=None, y=None):
        self.regime = LAMINAR
        self.setup()

    def evaluate_states(self):
        factor = 2.0 if self.regime is LAMINAR else 3.0
        self.y.value = factor * (1.0 + self.x.value)
        self.x_dot.value = 1.0

    @property
    def dynamics(self):
        return [(self.x, self.x_dot)]


def chosen(change, values, kind=Chooses):
    network = Network("Chooses")
    part = kind("Chooses", network, x=State(0.0))
    network.track("y", part.y)
    solver = Transient(network)
    found = []
    for value in values:
        part.x.value, network.time.value = 0.0, 0.0
        change(part, value)
        found.append(float(solver.solve(dt=0.1, t_final=1.0, history="tracked")["tracked"]["y"]["values"][-1]))
    return found


def test_two_objects_that_hold_nothing_are_told_apart(route, code_at_once):
    def change(part, value):
        part.regime = value

    assert chosen(change, (LAMINAR, TURBULENT, LAMINAR, TURBULENT)) == pytest.approx([4.0, 6.0, 4.0, 6.0])


def curve(gain):
    def f(x):
        return f.gain * x
    f.gain = gain
    return f


class Curved(Chooses):
    def __init__(self, name, network, x, x_dot=None, y=None):
        self.curve = curve(2.0)
        self.setup()

    def evaluate_states(self):
        self.y.value = self.curve(1.0 + self.x.value)
        self.x_dot.value = 1.0


def test_what_a_function_keeps_as_its_own_attribute_counts(route, code_at_once):
    def change(part, value):
        part.curve = curve(value)

    assert chosen(change, (2.0, 3.0, 4.0), kind=Curved) == pytest.approx([4.0, 6.0, 8.0])


class Named:
    def __init__(self, name):
        self.name = name


WATER = Named("water")


class Asked(Chooses):
    """Asks whether what its State holds is one particular object."""

    def __init__(self, name, network, x, fluid, x_dot=None, y=None):
        self.setup()

    def evaluate_states(self):
        factor = 2.0 if self.fluid.value is WATER else 3.0
        self.y.value = factor * (1.0 + self.x.value)
        self.x_dot.value = 1.0


def test_a_copy_that_a_restore_puts_back_is_not_the_object_the_code_asked_for(route, code_at_once):
    """A restore gives a State a copy of the object it held. Python then says that it is not the object."""
    network = Network("Asked")
    part = Asked("Asked", network, x=State(0.0), fluid=WATER)
    network.track("y", part.y)
    solver = Transient(network)
    start = network.snapshot()
    found = []
    for k in range(7):
        if k:
            network.restore(start)
        part.x.value, network.time.value = 0.0, 0.0
        found.append(float(solver.solve(dt=0.1, t_final=1.0, history="tracked")["tracked"]["y"]["values"][-1]))
    # A State holds a copy of what it was given from its first solve on, so the answer is no.
    assert found == pytest.approx([6.0] * 7)
    if route == "compiled":
        # No code is made for each new copy: none of them is the object either.
        assert not code(solver).python_steps
    # Given the very object again, the State holds it until the next restore.
    part.fluid.value = WATER
    part.x.value, network.time.value = 0.0, 0.0
    again = float(solver.solve(dt=0.1, t_final=1.0, history="tracked")["tracked"]["y"]["values"][-1])
    assert again == pytest.approx(4.0 if route == "compiled" else again)


# ---- Objects in a list that a State holds -------------------------------------------------

class Layer:
    def __init__(self, thickness, conductivity):
        self.thickness = thickness
        self.conductivity = conductivity


class Wall(Component):
    def __init__(self, name, network, temperature, layers, heat=None, temperature_dot=None):
        self.setup()

    def evaluate_states(self):
        resistance = 0.0
        held = self.layers.value
        for layer in (held.values() if type(held) is dict else held):
            resistance += layer.thickness / layer.conductivity
        self.heat.value = (300.0 - self.temperature.value) / resistance
        self.temperature_dot.value = self.heat.value / 5000.0

    @property
    def dynamics(self):
        return [(self.temperature, self.temperature_dot)]


LAYERS = {"a list": lambda: [Layer(0.01, 15.0), Layer(0.05, 0.04)],
          "a tuple": lambda: (Layer(0.01, 15.0), Layer(0.05, 0.04)),
          "a dictionary": lambda: {"steel": Layer(0.01, 15.0), "foam": Layer(0.05, 0.04)},
          "a list in a list": lambda: [Layer(0.01, 15.0), Layer(0.05, 0.04)]}


def walls(kind, change=None, compiled=True):
    before = runtime.COMPILED
    runtime.COMPILED = compiled
    try:
        network = Network("Wall")
        wall = Wall("Wall", network, temperature=State(250.0), layers=LAYERS[kind]())
        network.track("T", wall.temperature)
        solver = Transient(network)
        start = network.snapshot()
        found = []
        for k in range(6):
            network.restore(start)
            if change is not None:
                change(wall, k)
            found.append(float(solver.solve(dt=1.0, t_final=20.0, history="tracked")["tracked"]["T"]["values"][-1]))
        return found, solver
    finally:
        runtime.COMPILED = before


@pytest.mark.parametrize("kind", ["a list", "a tuple", "a dictionary"])
def test_objects_in_a_list_that_a_state_holds_make_code_once(kind, code_at_once, builds):
    """A restore puts a copy of every object back. Nothing has changed, and the code still fits."""
    found, solver = walls(kind)
    assert len(builds) == 1
    assert not code(solver).python_steps
    assert found == pytest.approx(walls(kind, compiled=False)[0], rel=1e-12)


@pytest.mark.parametrize("kind", ["a list", "a tuple", "a dictionary"])
def test_a_change_inside_an_object_in_a_list_is_seen(kind, code_at_once):
    pytest.importorskip("llvmlite")

    def change(wall, k):
        held = wall.layers.value
        first = held["steel"] if type(held) is dict else held[0]
        first.thickness = 0.01 * (1 + k % 3)

    found, _ = walls(kind, change)
    expected, _ = walls(kind, change, compiled=False)
    assert len(set(expected)) == 3
    assert found == pytest.approx(expected, rel=1e-12)


def test_two_states_given_one_object_each_hold_their_own_copy(route, code_at_once):
    """As after the first solve in Python: a change through one component reaches that component only."""
    import types

    class Reads(Component):
        def __init__(self, name, network, x, settings, x_dot=None, y=None):
            self.setup()

        def evaluate_states(self):
            self.y.value = self.settings.value.gain * (1.0 + self.x.value)
            self.x_dot.value = 1.0

        @property
        def dynamics(self):
            return [(self.x, self.x_dot)]

    settings = types.SimpleNamespace(gain=1.0)
    network = Network("Two")
    first = Reads("First", network, x=State(0.0), settings=settings)
    second = Reads("Second", network, x=State(0.0), settings=settings)
    network.track("first", first.y)
    network.track("second", second.y)
    solver = Transient(network)
    solver.solve(dt=0.05, t_final=0.5, history="tracked")
    assert first.settings.value is not settings and second.settings.value is not first.settings.value
    first.settings.value.gain = 3.0
    result = solver.solve(dt=0.05, t_final=1.0, history="tracked")
    assert float(result["tracked"]["first"]["values"][-1]) == pytest.approx(6.0)
    assert float(result["tracked"]["second"]["values"][-1]) == pytest.approx(2.0)
    settings.gain = 5.0
    result = solver.solve(dt=0.05, t_final=1.5, history="tracked")
    assert float(result["tracked"]["first"]["values"][-1]) == pytest.approx(7.5)
    assert float(result["tracked"]["second"]["values"][-1]) == pytest.approx(2.5)


# ---- What an object is asked for in other ways ---------------------------------------------

class Settings:
    """Answers for names it holds in a dictionary."""

    def __init__(self, **values):
        self._values = dict(values)

    def __getattr__(self, name):
        try:
            return self._values[name]
        except KeyError:
            raise AttributeError(name) from None


class Low:
    def factor(self):
        return 2.0


class High(Low):
    def factor(self):
        return 3.0


class Quantity(float):
    """A number with a unit."""

    def __new__(cls, value, unit):
        made = super().__new__(cls, value)
        made.unit = unit
        return made


class Helped(Chooses):
    def __init__(self, name, network, x, x_dot=None, y=None):
        self.settings = Settings(gain=2.0)
        self.helper = Low()
        self.pressure = Quantity(2.0, "bar")
        self.setup()

    def evaluate_states(self):
        scale = 1.0 if self.pressure.unit == "bar" else 1.5
        self.y.value = self.settings.gain * self.helper.factor() / 2.0 * scale * (1.0 + self.x.value)
        self.x_dot.value = 1.0


def test_a_name_assigned_on_an_object_that_answered_it_another_way_comes_first(route, code_at_once):
    def change(part, value):
        if value is not None:
            part.settings.gain = value

    assert chosen(change, (None, 3.0, 4.0), kind=Helped) == pytest.approx([4.0, 6.0, 8.0])


def test_an_object_given_another_class_is_read_again(route, code_at_once):
    def change(part, value):
        part.helper.__class__ = value

    assert chosen(change, (Low, High, Low), kind=Helped) == pytest.approx([4.0, 6.0, 4.0])


def test_what_a_number_of_a_class_of_its_own_holds_counts(route, code_at_once):
    def change(part, value):
        part.pressure = Quantity(2.0, value)

    assert chosen(change, ("bar", "psi", "bar"), kind=Helped) == pytest.approx([4.0, 6.0, 4.0])


# ---- Kinds of values that snapshots keep --------------------------------------------------

def test_a_named_tuple_comes_back_from_a_restore_as_a_named_tuple(route, code_at_once):
    import collections

    Limits = collections.namedtuple("Limits", "low high")

    class Clamp(Component):
        def __init__(self, name, network, x, limits, x_dot=None, y=None):
            self.setup()

        def evaluate_states(self):
            limits = self.limits.value
            self.y.value = min(max(self.x.value, limits.low), limits.high)
            self.x_dot.value = 1.0

        @property
        def dynamics(self):
            return [(self.x, self.x_dot)]

    network = Network("Clamp")
    part = Clamp("Clamp", network, x=State(0.0), limits=Limits(0.2, 0.8))
    network.track("y", part.y)
    solver = Transient(network)
    start = network.snapshot()
    for _ in range(3):
        network.restore(start)
        assert type(part.limits.value) is Limits
        result = solver.solve(dt=0.1, t_final=1.0, history="tracked")
        assert float(result["tracked"]["y"]["values"][-1]) == pytest.approx(0.8)


def test_containers_of_a_class_of_their_own_keep_their_class_in_a_snapshot():
    import collections

    from fullflow.Solvers.state_copy import copy_state_value

    class Rows(list):
        pass

    rows = Rows([[1.0], [2.0]])
    rows.unit = "m"
    counts = collections.defaultdict(list, a=[1.0])
    ordered = collections.OrderedDict(b=[2.0], a=[1.0])
    for value in (rows, counts, ordered):
        copied = copy_state_value(value)
        assert type(copied) is type(value) and copied == value and copied is not value
        assert all(a is not b for a, b in zip(copied.values() if isinstance(value, dict) else copied,
                                              value.values() if isinstance(value, dict) else value))
    assert copy_state_value(rows).unit == "m"
    assert copy_state_value(counts).default_factory is list
    assert list(copy_state_value(ordered)) == ["b", "a"]


class Losses(dict):
    """A dictionary class of the model's own."""


class Window:
    """A helper object that keeps the last values in a deque."""

    def __init__(self):
        import collections

        self.values = collections.deque([1.0, 2.0], maxlen=3)


def _held():
    import array
    import collections

    return {
        "a defaultdict": (collections.defaultdict(float, a=1.0), lambda held: held.__setitem__("b", 2.0)),
        "a Counter": (collections.Counter(a=1), lambda held: held.update("b")),
        "a dictionary of its own class": (Losses(a=1.0), lambda held: held.__setitem__("b", 2.0)),
        "a deque": (collections.deque([1.0, 2.0], maxlen=3), lambda held: held.append(9.0)),
        "an array of the array module": (array.array("d", [1.0, 2.0]), lambda held: held.append(9.0)),
        "a bytearray": (bytearray(b"ab"), lambda held: held.extend(b"c")),
        "a helper object with a deque": (Window(), lambda held: held.values.append(9.0)),
        "a list of deques": ([collections.deque([1.0])], lambda held: held[0].append(9.0)),
    }


@pytest.mark.parametrize("kind", list(_held()))
def test_what_a_component_holds_comes_back_from_a_restore_as_it_was(kind):
    """Of the same class, with what it held: a defaultdict keeps its default, a deque its length."""
    held, change = _held()[kind]
    before = repr(held.values) if isinstance(held, Window) else repr(held)

    class Holds(Chooses):
        def __init__(self, name, network, x, x_dot=None, y=None):
            self.held = held
            self.regime = LAMINAR
            self.setup()

    network = Network("Holds")
    part = Holds("Holds", network, x=State(0.0))
    start = network.snapshot()
    change(part.held)
    network.restore(start)
    after = part.held
    assert type(after) is type(held)
    assert (repr(after.values) if isinstance(after, Window) else repr(after)) == before
    # A second change and restore finds the snapshot as it was.
    change(part.held)
    network.restore(start)
    after = part.held
    assert (repr(after.values) if isinstance(after, Window) else repr(after)) == before


class Drains(Component):
    """Reads a loss from a defaultdict by a name it was never given: the default counts."""

    def __init__(self, name, network, level, level_dot=None):
        import collections

        self.losses = collections.defaultdict(lambda: 0.3, inlet=0.1)
        self.setup()

    def evaluate_states(self):
        self.level_dot.value = -(self.losses["inlet"] + self.losses["outlet"]) * self.level.value

    @property
    def dynamics(self):
        return [(self.level, self.level_dot)]


def test_a_model_that_reads_a_defaultdict_solves_again_after_a_restore(route, code_at_once):
    network = Network("Drains")
    part = Drains("Tank", network, level=State(1.0))
    network.track("level", part.level)
    solver = Transient(network)
    start = network.snapshot()
    first = float(solver.solve(dt=0.1, t_final=1.0, history="tracked")["tracked"]["level"]["values"][-1])
    network.restore(start)
    again = float(solver.solve(dt=0.1, t_final=1.0, history="tracked")["tracked"]["level"]["values"][-1])
    assert again == first == pytest.approx(1.04 ** -10, rel=1e-9)


def test_a_path_that_a_component_holds_survives_a_restore(route):
    import pathlib

    class Reads(Chooses):
        def __init__(self, name, network, x, x_dot=None, y=None):
            self.source = pathlib.Path("tables/pump.csv")
            self.regime = LAMINAR
            self.setup()

    network = Network("Reads")
    part = Reads("Reads", network, x=State(0.0))
    solver = Transient(network)
    start = network.snapshot()
    solver.solve(dt=0.1, t_final=0.5, history="tracked")
    network.restore(start)
    assert part.source == pathlib.Path("tables/pump.csv")
    assert float(part.x.value) == 0.0


def holding(held, parts=1):
    """A network of ``parts`` components that all hold ``held`` as a plain attribute."""
    network = Network("Holds")
    found = []
    for number in range(parts):
        part = Chooses(f"Holds {number}", network, x=State(0.0))
        part.held = held
        found.append(part)
    return network, found


def test_an_ordered_dictionary_comes_back_in_its_order():
    import collections

    held = collections.OrderedDict(a=1.0, b=2.0, c=3.0)
    network, (part,) = holding(held)
    start = network.snapshot()
    held.move_to_end("a")
    network.restore(start)
    assert part.held is held and list(held.items()) == [("a", 1.0), ("b", 2.0), ("c", 3.0)]
    held["b"] = 5.0
    held.move_to_end("c", last=False)
    network.restore(start)
    assert list(part.held.items()) == [("a", 1.0), ("b", 2.0), ("c", 3.0)]


@pytest.mark.parametrize("kind", ["a deque", "a list", "a dictionary", "an array"])
def test_what_two_components_share_they_share_after_a_restore(kind):
    """What was changed is filled where it lies: it stays the one object both hold."""
    import collections

    held = {"a deque": collections.deque([1.0, 2.0], maxlen=4), "a list": [1.0, 2.0],
            "a dictionary": {"a": 1.0, "rows": [1.0, 2.0]}, "an array": np.array([1.0, 2.0])}[kind]
    inside = held["rows"] if kind == "a dictionary" else None
    before = repr(held)
    network, (first, second) = holding(held, parts=2)
    start = network.snapshot()
    for again in range(2):
        if kind == "a deque":
            held.append(3.0)
        elif kind == "a list":
            held.append(3.0)
        elif kind == "a dictionary":
            held["rows"].append(3.0)
            held["b"] = 2.0
        else:
            held[0] = 9.0
        network.restore(start)
        assert first.held is held and second.held is held
        assert repr(held) == before
        if inside is not None:
            # The list inside it is the list it was, too.
            assert held["rows"] is inside


class Enters(Component):
    """Puts what enters a pipe at the end of a line, once for each new time."""

    def __init__(self, name, network, entering, time):
        self.line = None
        self.last = -1.0
        self.setup()

    def evaluate_states(self):
        now = self.time.value
        if now > self.last:
            self.last = now
            self.line.append(self.entering.value)


class Leaves(Component):
    """Gives out what the line holds at its front: what entered a transit time ago."""

    def __init__(self, name, network, leaving=None):
        self.line = None
        self.setup()

    def evaluate_states(self):
        self.leaving.value = self.line[0]


class Collects(Component):
    def __init__(self, name, network, level, inflow, level_dot=None):
        self.setup()

    def evaluate_states(self):
        self.level_dot.value = self.inflow.value - 0.5 * self.level.value

    @property
    def dynamics(self):
        return [(self.level, self.level_dot)]


def pipe():
    import collections

    network = Network("Pipe")
    inlet = Enters("Inlet", network, entering=State(2.0), time=network.time)
    outlet = Leaves("Outlet", network)
    line = collections.deque([0.0] * 10, maxlen=10)
    inlet.line = outlet.line = line
    tank = Collects("Tank", network, level=State(0.0), inflow=outlet.leaving)
    network.track("leaving", outlet.leaving)
    return network, inlet, outlet, tank, line


def test_a_line_that_two_components_share_gives_the_same_after_a_restore(route):
    network, inlet, outlet, tank, line = pipe()
    expected = float(Transient(network).solve(dt=0.01, t_final=0.3, history="tracked")["tracked"]["leaving"]["values"][-1])
    assert expected == 2.0
    network, inlet, outlet, tank, line = pipe()
    start = network.snapshot()
    network.restore(start)
    assert inlet.line is line and outlet.line is line
    result = Transient(network).solve(dt=0.01, t_final=0.3, history="tracked")
    assert float(result["tracked"]["leaving"]["values"][-1]) == expected


def test_a_shared_line_stays_shared_through_a_solve_that_steps_back(route):
    """A solve that finds a switch goes back to the step before it; nothing is put in place of what is held."""
    from fullflow import Sequence

    network, inlet, outlet, tank, line = pipe()
    valve = State(1.0)
    Sequence("Valve", network, target=valve, inputs=[tank.level, valve], event=True,
             function=lambda t, level, v: 0.0 if level > 0.02 else v)
    Transient(network).solve(dt=0.01, t_final=0.3, history="tracked")
    assert float(valve.value) == 0.0
    assert inlet.line is line and outlet.line is line


@pytest.mark.parametrize("children", ["a deque", "a list"])
def test_a_tree_whose_nodes_know_their_parent_is_kept_and_put_back(children, route):
    """Something that holds itself is copied once, and compared without going round."""
    import collections

    from fullflow.Solvers.linearization.checkpoints import _copy, _same

    make = collections.deque if children == "a deque" else list
    root = {"name": "root", "parent": None, "children": make()}
    leaf = {"name": "leaf", "parent": root, "children": make()}
    root["children"].append(leaf)
    copied = _copy(root)
    assert copied is not root and copied["children"][0] is not leaf
    assert copied["children"][0]["parent"] is copied
    assert _same(root, copied) and _same(copied, root)

    network, (part,) = holding(root)
    start = network.snapshot()
    leaf["name"] = "another"
    root["children"].append({"name": "late", "parent": root, "children": make()})
    network.restore(start)
    assert part.held is root and len(root["children"]) == 1
    assert root["children"][0] is leaf and leaf["name"] == "leaf" and leaf["parent"] is root
    if children == "a deque":
        # A list that holds itself cannot be written to a result; a deque is kept as it is.
        result = Transient(network).solve(dt=0.1, t_final=0.3)
        assert result["solver"]["success"]


def test_an_array_of_the_array_module_with_a_nan_is_what_it_was(tmp_path):
    """A NaN in it is the NaN that was kept: the model can be saved and linearized."""
    import array

    from fullflow.Solvers.linearization.checkpoints import _same

    held = array.array("d", [1.0, float("nan")])
    assert _same(held, held[:]) and not _same(held, array.array("d", [1.0, 2.0]))
    network = Network("Collects")
    inflow = State(1.0)
    tank = Collects("Tank", network, level=State(0.0), inflow=inflow)
    tank.samples = held
    solver = Transient(network)
    result = solver.solve(dt=0.1, t_final=0.3)
    assert result["solver"]["success"]
    solver.save(str(tmp_path / "saved"))
    assert solver.linearize(inputs=[inflow], outputs=[tank.level]) is not None


class Scaled(__import__("collections").defaultdict):
    """A defaultdict whose constructor takes a number of its own."""

    def __init__(self, scale):
        super().__init__(float)
        self.scale = scale


class Labelled(__import__("collections").defaultdict):
    """A defaultdict that is given a name after it is made."""


class Lasting(__import__("collections").deque):
    """A deque whose constructor takes its length."""

    def __init__(self, length):
        super().__init__(maxlen=length)
        self.length = length


class Sorted(dict):
    """A dictionary that keeps its keys in a list of its own, as a sorted dictionary of a package does."""

    def __init__(self, *arguments, **named):
        super().__init__()
        self.order = []
        for key, value in dict(*arguments, **named).items():
            self[key] = value

    def __setitem__(self, key, value):
        if key not in self:
            self.order.append(key)
            self.order.sort()
        super().__setitem__(key, value)

    def __copy__(self):
        return Sorted(self)


def _of_its_own():
    labelled = Labelled(float, inlet=0.1)
    labelled.unit = "Pa"
    lasting = Lasting(3)
    lasting.append(1.0)
    return {
        "a defaultdict with a constructor of its own": (
            Scaled(2.0), lambda held: held.__setitem__("b", 2.0), lambda held: (held["outlet"], held.scale)),
        "a defaultdict with a name given later": (
            labelled, lambda held: (held.__setitem__("b", 2.0), setattr(held, "unit", "bar")),
            lambda held: (held["outlet"], held.unit)),
        "a deque with a constructor of its own": (
            lasting, lambda held: held.append(9.0), lambda held: (held.length, held.maxlen)),
        "a dictionary that keeps its keys in a list": (
            Sorted(b=2.0, a=1.0), lambda held: held.__setitem__("c", 3.0), lambda held: tuple(held.order)),
    }


def _shown(held):
    return repr((type(held).__name__, list(held.items()) if isinstance(held, dict) else list(held),
                 sorted(getattr(held, "__dict__", {}).items())))


@pytest.mark.parametrize("kind", list(_of_its_own()))
def test_a_container_of_a_class_of_the_models_own_comes_back_with_all_it_holds(kind):
    """Its constructor is not run again, and what it holds beside its items is kept."""
    held, change, use = _of_its_own()[kind]
    used = use(held)
    before = _shown(held)
    network, (part,) = holding(held)
    start = network.snapshot()
    for again in range(2):
        change(part.held)
        network.restore(start)
        assert _shown(part.held) == before
        assert use(part.held) == used
        network.restore(start)


def test_a_long_deque_that_does_not_change_is_kept_once_for_a_run(route):
    """Each kept point of a result names it; a copy at every step would cost the time and the room of one."""
    import collections

    held = collections.deque(float(k) for k in range(2000))
    network, (part,) = holding(held)
    result = Transient(network).solve(dt=0.01, t_final=1.0)
    values = result["components"]["Holds 0"]["held"]["values"]
    assert len(values) == 101 and all(type(value) is collections.deque for value in values)
    assert list(values[0]) == list(held) and values[0] is not held
    assert len({id(value) for value in values}) <= 3


# ---- Numbers in a list or a dictionary ----------------------------------------------------

class Orifice(Component):
    """dy/dt = -cd * area * sqrt(y), with its coefficients in a dictionary and a list."""

    def __init__(self, name, network, y, coefficients, y_dot=None):
        self.areas = [0.2, 0.3, "unused"]
        self.setup()

    def evaluate_states(self):
        held = self.coefficients.value
        k = held["cd"] * self.areas[0] + (0.01 if held["law"] == "sqrt" else 0.0)
        self.y_dot.value = -k * max(self.y.value, 0.0) ** 0.5

    @property
    def dynamics(self):
        return [(self.y, self.y_dot)]


def orifice(changes, compiled=True, restore=True):
    before = runtime.COMPILED
    runtime.COMPILED = compiled
    try:
        network = Network("Orifice")
        part = Orifice("Orifice", network, y=State(1.0), coefficients={"cd": 0.6, "law": "sqrt", "area": 0.2})
        network.track("y", part.y)
        solver = Transient(network)
        start = network.snapshot()
        found = []
        for change in changes:
            if restore:
                network.restore(start)
            else:
                part.y.value, network.time.value = 1.0, 0.0
            change(part)
            found.append(float(solver.solve(dt=0.01, t_final=1.0, history="tracked")["tracked"]["y"]["values"][-1]))
        return found, solver
    finally:
        runtime.COMPILED = before


def entry(k):
    def change(part):
        part.coefficients.value["cd"] = 0.6 + 0.01 * k
    return change


def another(k):
    def change(part):
        part.coefficients.value = {"cd": 0.6 + 0.01 * k, "law": "sqrt", "area": 0.2}
    return change


def listed(k):
    def change(part):
        part.areas[0] = 0.2 + 0.01 * k
    return change


@pytest.mark.parametrize("change", [entry, another, listed],
                         ids=["an entry of a dictionary in a State", "another dictionary", "an item of a list"])
def test_a_number_in_a_list_or_a_dictionary_is_read_as_the_code_runs(change, code_at_once, builds):
    changes = [change(k) for k in range(10)]
    found, solver = orifice(changes)
    expected, _ = orifice(changes, compiled=False)
    assert len(set(expected)) == 10
    assert found == pytest.approx(expected, rel=1e-12)
    # Code once, and once more when the first change was seen.
    assert len(builds) == 2
    assert not code(solver).python_steps


def test_what_is_not_a_number_in_such_a_dictionary_still_counts(code_at_once, builds):
    def law(k):
        def change(part):
            part.coefficients.value["cd"] = 0.6 + 0.01 * k
            part.coefficients.value["law"] = "sqrt" if k < 6 else "linear"
        return change

    changes = [law(k) for k in range(10)]
    found, solver = orifice(changes)
    expected, _ = orifice(changes, compiled=False)
    assert found == pytest.approx(expected, rel=1e-12)
    assert abs(found[6] - found[5]) > 1e-4


def test_a_dictionary_that_gets_another_entry_is_read_again(code_at_once):
    pytest.importorskip("llvmlite")

    def grown(k):
        def change(part):
            part.coefficients.value["cd"] = 0.6 + 0.01 * k
            if k >= 5:
                part.coefficients.value[f"extra {k}"] = 1.0
        return change

    changes = [grown(k) for k in range(9)]
    found, _ = orifice(changes)
    assert found == pytest.approx(orifice(changes, compiled=False)[0], rel=1e-12)


# ---- A choice that comes back ---------------------------------------------------------------

def test_a_name_switched_back_and_forth_gets_code_for_each_choice_once(code_at_once, builds):
    names = ["sqrt", "linear"] * 10 + ["sqrt", "cubic", "linear", "cubic", "sqrt"]
    found, solver = law_study(names)
    assert found == pytest.approx(law_study(names, compiled=False)[0], rel=1e-12)
    assert len(builds) == 3
    assert not code(solver).python_steps


def test_a_name_switched_back_and_forth_in_steady_solves(code_at_once, builds):
    class Leak(Component):
        def __init__(self, name, network, upstream, flow, law="sqrt"):
            self.error = 0.0
            self.setup()

        def evaluate_states(self):
            dp = self.upstream.value - 1.0e5
            if self.law.value == "sqrt":
                self.error = self.flow.value - 1.0e-3 * max(dp, 0.0) ** 0.5
            else:
                self.error = self.flow.value - 2.0e-6 * dp

        @property
        def balances(self):
            return [(self.flow, self.error)]

    def study(compiled):
        before = runtime.COMPILED
        runtime.COMPILED = compiled
        try:
            network = Network("Leak")
            up = State(2.0e5)
            part = Leak("Leak", network, upstream=up, flow=State(0.1))
            solver = SteadyState(network)
            start = network.snapshot()
            found = []
            for k in range(16):
                network.restore(start)
                part.law.value = "sqrt" if k % 2 == 0 else "linear"
                up.value = 2.0e5 + 1.0e4 * k
                solver.solve()
                found.append(float(part.flow.value))
            return found
        finally:
            runtime.COMPILED = before

    found = study(True)
    made = len(builds)
    assert found == pytest.approx(study(False), rel=1e-10)
    assert made == 2


# ---- Numbers of a settings object -----------------------------------------------------------

class Config:
    """What a study gives a component in one object."""

    def __init__(self, gain, law="sqrt", table=None):
        self.gain = gain
        self.law = law
        self.table = np.array([1.0, 2.0, 4.0]) if table is None else table

    def scaled(self, value):
        return self.gain * value


class Configured(Component):
    def __init__(self, name, network, y, config, y_dot=None):
        self.helper = Config(0.25)
        self.setup()

    def evaluate_states(self):
        config = self.config.value
        k = config.scaled(0.1) * float(np.interp(self.y.value, [0.0, 0.5, 1.0], config.table)) + self.helper.gain
        self.y_dot.value = -k * (max(self.y.value, 0.0) ** 0.5 if config.law == "sqrt" else self.y.value)

    @property
    def dynamics(self):
        return [(self.y, self.y_dot)]


def configured(changes, compiled=True):
    before = runtime.COMPILED
    runtime.COMPILED = compiled
    try:
        network = Network("Configured")
        part = Configured("Configured", network, y=State(1.0), config=Config(1.0))
        Bystander("Bystander", network, y=State(1.0))
        network.track("y", part.y)
        solver = Transient(network)
        start = network.snapshot()
        found = []
        for change in changes:
            network.restore(start)
            change(part)
            found.append(float(solver.solve(dt=0.01, t_final=1.0, history="tracked")["tracked"]["y"]["values"][-1]))
        return found, solver
    finally:
        runtime.COMPILED = before


def in_the_state(k):
    def change(part):
        part.config.value.gain = 1.0 + 0.05 * k
    return change


def another_object(k):
    def change(part):
        part.config.value = Config(1.0 + 0.05 * k, table=np.array([1.0, 2.0, 4.0 + 0.1 * k]))
    return change


def another_helper(k):
    def change(part):
        part.helper = Config(0.25 + 0.01 * k)
    return change


@pytest.mark.parametrize("change", [in_the_state, another_object, another_helper],
                         ids=["a number of the object a State holds", "another object in the State",
                              "another object as a plain attribute"])
def test_the_numbers_of_a_settings_object_are_read_as_the_code_runs(change, code_at_once, builds):
    changes = [change(k) for k in range(10)]
    found, solver = configured(changes)
    expected, _ = configured(changes, compiled=False)
    assert len(set(expected)) == 10
    assert found == pytest.approx(expected, rel=1e-12)
    assert len(builds) == 2
    assert not code(solver).python_steps


def test_a_name_in_a_settings_object_still_counts(code_at_once):
    pytest.importorskip("llvmlite")

    def change(k):
        def apply(part):
            part.config.value = Config(1.0 + 0.05 * k, law="sqrt" if k % 4 else "linear")
        return apply

    changes = [change(k) for k in range(12)]
    found, _ = configured(changes)
    assert found == pytest.approx(configured(changes, compiled=False)[0], rel=1e-12)


def test_a_component_that_changes_its_settings_object_stays_right(code_at_once):
    pytest.importorskip("llvmlite")

    class Counts(Configured):
        def evaluate_states(self):
            config = self.config.value
            config.calls = getattr(config, "calls", 0) + 1
            self.y_dot.value = -config.gain * self.y.value

    def study(compiled):
        before = runtime.COMPILED
        runtime.COMPILED = compiled
        try:
            network = Network("Counts")
            part = Counts("Counts", network, y=State(1.0), config=Config(1.0))
            Bystander("Bystander", network, y=State(1.0))
            network.track("y", part.y)
            solver = Transient(network)
            start = network.snapshot()
            found = []
            for k in range(8):
                network.restore(start)
                part.config.value.gain = 1.0 + 0.05 * k
                found.append(float(solver.solve(dt=0.01, t_final=1.0, history="tracked")["tracked"]["y"]["values"][-1]))
            return found
        finally:
            runtime.COMPILED = before

    assert study(True) == pytest.approx(study(False), rel=1e-12)


# ---- An object that code leaves a number on ---------------------------------------------
class Board:
    def __init__(self):
        self.total = 0.0


class Posts(Component):
    """Leaves a number on the object it shares, once its State has grown."""

    def __init__(self, name, network, x, x_dot=None):
        self.setup()

    def evaluate_states(self):
        if self.x.value > 1.5:
            self.bus.total = 2.0 * self.x.value
        self.x_dot.value = 1.0

    @property
    def dynamics(self):
        return [(self.x, self.x_dot)]


class Looks(Component):
    """Reads the number from the object it holds."""

    def __init__(self, name, network, y, y_dot=None):
        self.setup()

    def evaluate_states(self):
        self.y_dot.value = -(0.1 + self.bus.total) * self.y.value

    @property
    def dynamics(self):
        return [(self.y, self.y_dot)]


def test_an_equal_object_in_the_place_of_one_that_code_writes_to_is_another_object(route, code_at_once):
    """Two components share an object; then one of them is given one of its own that holds the same."""
    network = Network("Board")
    writer = Posts("W", network, x=State(1.0))
    reader = Looks("R", network, y=State(1.0))
    writer.bus = reader.bus = Board()
    network.track("y", reader.y)
    start = network.snapshot()
    solver = Transient(network)
    shared = float(solver.solve(dt=0.02, t_final=1.0, history="tracked")["tracked"]["y"]["values"][-1])
    network.restore(start)
    writer.bus.total = 0.0
    reader.bus = Board()
    apart = float(solver.solve(dt=0.02, t_final=1.0, history="tracked")["tracked"]["y"]["values"][-1])
    # What the writer leaves no longer reaches the reader: y falls at the rate 0.1 alone.
    assert apart == pytest.approx(1.0 / 1.002 ** 50, rel=1e-9) and shared < 0.5 * apart


class PostsAlways(Posts):
    """Leaves the number at every evaluation."""

    def evaluate_states(self):
        self.bus.total = 2.0 * self.x.value
        self.x_dot.value = 1.0


@pytest.mark.parametrize("writer", [Posts, PostsAlways], ids=["once it has grown", "always"])
def test_a_shared_object_that_is_given_back_is_shared_again(route, code_at_once, writer):
    """A study gives the reader an object of its own and then the shared one again, in turns."""
    def study(compiled):
        before = runtime.COMPILED
        runtime.COMPILED = compiled
        try:
            network = Network("Board")
            posts = writer("W", network, x=State(1.0))
            looks = Looks("R", network, y=State(1.0))
            posts.bus = looks.bus = Board()
            network.track("y", looks.y)
            start = network.snapshot()
            solver = Transient(network)
            found = []
            for own in (False, True, False, True, False, False, True):
                network.restore(start)
                posts.bus.total = 0.0
                looks.bus = Board() if own else posts.bus
                result = solver.solve(dt=0.02, t_final=1.0, history="tracked")
                found.append(float(result["tracked"]["y"]["values"][-1]))
            # And a model made anew, as at the next run of the script, with the two sharing one.
            network = Network("Board")
            posts = writer("W", network, x=State(1.0))
            looks = Looks("R", network, y=State(1.0))
            posts.bus = looks.bus = Board()
            network.track("y", looks.y)
            result = Transient(network).solve(dt=0.02, t_final=1.0, history="tracked")
            found.append(float(result["tracked"]["y"]["values"][-1]))
            return found
        finally:
            runtime.COMPILED = before

    expected = study(False)
    found = expected if route == "python" else study(True)
    assert found == pytest.approx(expected, rel=1e-9)
    assert expected[0] < 0.5 * expected[1] and expected[0] == pytest.approx(expected[2], rel=1e-12)


class Helper:
    def __init__(self):
        self.gain = 0.5


class Quick(Helper):
    pass


class Slow(Helper):
    pass


class AsksClass(Component):
    """Asks what class the object it holds is of."""

    def __init__(self, name, network, x, x_dot=None):
        self.helper = Quick()
        self.setup()

    def evaluate_states(self):
        rate = 2.0 if isinstance(self.helper, Quick) else 0.25
        if type(self.helper) is Slow:
            rate += 0.125
        self.x_dot.value = -rate * self.helper.gain * self.x.value

    @property
    def dynamics(self):
        return [(self.x, self.x_dot)]


def test_an_object_that_is_given_another_class_is_asked_again(route, code_at_once):
    network = Network("Asks")
    part = AsksClass("Asks", network, x=State(1.0))
    network.track("x", part.x)
    start = network.snapshot()
    solver = Transient(network)
    found = []
    for kind in (Quick, Slow, Quick, Slow):
        network.restore(start)
        part.helper.__class__ = kind
        found.append(float(solver.solve(dt=0.02, t_final=1.0, history="tracked")["tracked"]["x"]["values"][-1]))
    quick, slow = 1.0 / 1.02 ** 50, 1.0 / (1.0 + 0.02 * 0.1875) ** 50
    assert found == pytest.approx([quick, slow, quick, slow], rel=1e-9)


def largest(*values):
    return max(values)


class Tops(Component):
    """Takes the larger of two numbers with Python's own ``max``, through a helper of its module."""

    def __init__(self, name, network, x, x_dot=None):
        self.setup()

    def evaluate_states(self):
        self.x_dot.value = -largest(0.5, self.x.value) * self.x.value

    @property
    def dynamics(self):
        return [(self.x, self.x_dot)]


def test_a_built_in_name_that_the_module_comes_to_define_is_the_modules(route, code_at_once, monkeypatch):
    network = Network("Tops")
    part = Tops("Tops", network, x=State(2.0))
    network.track("x", part.x)
    start = network.snapshot()
    solver = Transient(network)
    before = float(solver.solve(dt=0.02, t_final=1.0, history="tracked")["tracked"]["x"]["values"][-1])
    # The module now has a ``max`` of its own, which gives the smaller of the two.
    monkeypatch.setitem(largest.__globals__, "max", min)
    network.restore(start)
    after = float(solver.solve(dt=0.02, t_final=1.0, history="tracked")["tracked"]["x"]["values"][-1])
    assert after == pytest.approx(2.0 / 1.01 ** 50, rel=1e-9) and before < 0.9 * after
