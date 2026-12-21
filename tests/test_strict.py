"""What compiled code reads as it runs is read the way Python reads it.

A study changes a model between two solves, and compiled code reads what changed
as it runs: a number, the numbers of an object, the items of a list. Python has
rules of its own for each of these: which object a value is, a whole number
against a float, a list that is repeated, a key that is looked up, an attribute
that is set later. In every case here the compiled code gives what Python gives,
leaves the model's own objects as they were, and is made a few times at most.

The same holds for what a snapshot keeps, and for what is read from the text of
a model: private names, ``super()``, ``assert``, two lambdas on one line and the
cells of a notebook.
"""

import ast
import collections
import enum
import fractions
import importlib
import linecache
import os
import random
import sys
import time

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
def in_python(monkeypatch):
    """Runs a study in Python."""

    def run(study, *arguments, **named):
        with monkeypatch.context() as patch:
            patch.setattr(runtime, "COMPILED", False)
            return study(*arguments, **named)

    return run


@pytest.fixture
def both(in_python):
    """Runs a study in Python and then on compiled code, and gives what each found."""
    pytest.importorskip("llvmlite")

    def run(study, *arguments, **named):
        return in_python(study, *arguments, **named), study(*arguments, **named)

    return run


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
    """Make code at a network's second steady solve, and keep it."""
    monkeypatch.setattr(steady, "_BUILD_SECONDS", 1e-9)
    monkeypatch.setattr(steady, "_BUILD_SECONDS_AN_ITEM", 0.0)
    monkeypatch.setattr(steady, "_FASTER", float("inf"))


@pytest.fixture
def load(tmp_path, monkeypatch):
    """Writes a module of the model's own to the test's folder and loads it."""
    monkeypatch.syspath_prepend(str(tmp_path))
    names = []

    def module(name, text):
        (tmp_path / f"{name}.py").write_text(text)
        importlib.invalidate_caches()
        monkeypatch.delitem(sys.modules, name, raising=False)
        names.append(name)
        return importlib.import_module(name)

    yield module
    for name in names:
        sys.modules.pop(name, None)


def all_compiled(solver):
    """Whether code was made for the model and no part of it is evaluated in Python."""
    entry = solver._cache().__dict__.get("_compiled_transient")
    return entry is not None and entry[1] is not None and not runtime.python_notes(solver._cache())


class Drains(Component):
    """A level with its rate, and a flow. What they are, each model says."""

    def __init__(self, name, network, level, flow=None, level_dot=None):
        self.setup()

    @property
    def dynamics(self):
        return [(self.level, self.level_dot)]


class Ramps(Component):
    """A State x with its rate, and an output y. What they are, each model says."""

    def __init__(self, name, network, x, x_dot=None, y=None):
        self.setup()

    @property
    def dynamics(self):
        return [(self.x, self.x_dot)]


def nothing(part):
    pass


def gives(name, values):
    """One change for each of ``values``, which becomes the plain attribute ``name`` of the component."""
    return [lambda part, value=value: setattr(part, name, value) for value in values]


def sweep(kind, changes, *names, start=1.0, dt=0.01, t_final=0.05):
    """Solve a model of one component after each of ``changes``, each made after a restore.

    One row for each solve, with every saved value of each of ``names``.
    """
    network = Network("Sweep")
    part = kind("Part", network, State(start))
    for name in names:
        network.track(name, getattr(part, name))
    solver = Transient(network)
    begin = network.snapshot()
    rows = []
    for change in changes:
        network.restore(begin)
        change(part)
        tracked = solver.solve(dt=dt, t_final=t_final, history="tracked")["tracked"]
        rows.append([np.array(tracked[name]["values"], dtype=float) for name in names])
    return np.array(rows)


def ramp(kind, changes):
    """The same for a component whose x goes from 0 to 1: y at the end of each solve."""
    return sweep(kind, changes, "y", start=0.0, dt=0.1, t_final=1.0)[:, 0, -1]


def once(kind, change=nothing):
    """One solve in which x goes from 0 to 1: y at the end, and the solver."""
    network = Network("Once")
    part = kind("Part", network, x=State(0.0))
    change(part)
    network.track("y", part.y)
    solver = Transient(network)
    return float(solver.solve(dt=0.1, t_final=1.0, history="tracked")["tracked"]["y"]["values"][-1]), solver


# ---- Which object it is -----------------------------------------------------------------

class Regime:
    """The numbers of a flow regime. A pipe has one of two, and asks which."""

    def __init__(self, exponent, factor, resistance):
        self.exponent = exponent
        self.factor = factor
        self.resistance = resistance


LAMINAR = Regime(1.0, 0.02, 1.0e5)
TURBULENT = Regime(0.5, 0.02, 0.8e5)
ROUGH = (TURBULENT,)


class Pipe(Drains):
    """Drains by the numbers of its regime, and twice as fast where that is the turbulent one."""

    def __init__(self, name, network, level, flow=None, level_dot=None):
        self.regime = LAMINAR
        self.setup()

    def doubled(self):
        return self.regime is TURBULENT

    def evaluate_states(self):
        level = max(self.level.value, 0.0)
        self.flow.value = self.regime.factor * level ** self.regime.exponent
        if self.doubled():
            self.flow.value = 2.0 * self.flow.value
        self.level_dot.value = -self.flow.value


class PipeEqual(Pipe):
    def doubled(self):
        return self.regime == TURBULENT


class PipeIn(Pipe):
    def doubled(self):
        return self.regime in ROUGH


@pytest.mark.parametrize("kind", [Pipe, PipeEqual, PipeIn], ids=["is", "==", "in"])
def test_an_object_whose_numbers_are_read_is_still_the_object_it_is(kind, both):
    regimes = (LAMINAR, TURBULENT, LAMINAR, TURBULENT, TURBULENT, LAMINAR)
    python, compiled = both(sweep, kind, gives("regime", regimes), "flow")
    assert compiled == pytest.approx(python, rel=1e-9)
    # Twice the flow in the turbulent regime, here where each solve starts.
    assert python[:, 0, 0] == pytest.approx([0.02, 0.04, 0.02, 0.04, 0.04, 0.02])


class SteadyPipe(Component):
    def __init__(self, name, network, upstream, downstream, flow):
        self.error = 0.0
        self.regime = LAMINAR
        self.setup()

    def evaluate_states(self):
        dp = self.upstream.value - self.downstream.value
        if self.regime is TURBULENT:
            needed = 0.5 * self.regime.resistance * self.flow.value * (1.0 + abs(self.flow.value))
        else:
            needed = self.regime.resistance * self.flow.value
        self.error = dp - needed

    @property
    def balances(self):
        return [(self.flow, self.error)]


def pipe_flows():
    network = Network("Pipe")
    flow = State(0.3)
    pipe = SteadyPipe("Pipe", network, upstream=State(1.5e5), downstream=1.0e5, flow=flow)
    solver = SteadyState(network)
    start = network.snapshot()
    flows = []
    for regime in (LAMINAR, LAMINAR, TURBULENT, TURBULENT, LAMINAR, LAMINAR, TURBULENT, TURBULENT):
        network.restore(start)
        pipe.regime = regime
        solver.solve()
        flows.append(float(flow.value))
    return flows


def test_an_object_is_still_the_object_it_is_in_a_steady_solve(both, code_at_once):
    python, compiled = both(pipe_flows)
    assert compiled == pytest.approx(python, rel=1e-9)
    assert python[:3] == pytest.approx([0.5, 0.5, 0.724744871])


# ---- Objects of which a copy is the object itself -------------------------------------------

class Mode(enum.Enum):
    A = 1
    B = 2


class Single:
    """A settings object of which there is one: a copy of it is the object itself."""

    def __init__(self):
        self.gain = 2.0

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self


class Moded(Drains):
    def __init__(self, name, network, level, flow=None, level_dot=None):
        self.mode = Mode.A
        self.single = Single()
        self.setup()

    def evaluate_states(self):
        k = 0.02 if self.mode is Mode.A else 0.04
        self.flow.value = k * self.single.gain * max(self.level.value, 0.0) ** 0.5
        self.level_dot.value = -self.flow.value


def modes():
    """The first flow of each solve, and what the model's own objects hold after it."""
    network = Network("Moded")
    tank = Moded("Tank", network, level=State(1.0))
    network.track("flow", tank.flow)
    solver = Transient(network)
    start = network.snapshot()
    flows, held = [], []
    for k, mode in enumerate((Mode.A, Mode.B, Mode.A, Mode.B)):
        network.restore(start)
        tank.mode = mode
        tank.single.gain = 2.0 + k
        flows.append(float(solver.solve(dt=0.01, t_final=0.05, history="tracked")["tracked"]["flow"]["values"][0]))
        held.append((repr(Mode.A.value), repr(Mode.B.value), repr(tank.single.gain)))
    return flows, held


def test_a_member_of_an_enum_is_told_from_another_and_keeps_its_value(both):
    (python, before), (compiled, after) = both(modes)
    assert python == pytest.approx([0.04, 0.12, 0.08, 0.2])
    assert compiled == pytest.approx(python, rel=1e-9)
    assert after == before == [("1", "2", repr(2.0 + k)) for k in range(4)]
    assert Mode(2) is Mode.B and Mode.B.value + 1 == 3


class Mixer(Drains):
    def __init__(self, name, network, level, flow=None, level_dot=None):
        self.ratio = fractions.Fraction(1, 2)
        self.setup()

    def evaluate_states(self):
        self.flow.value = 0.02 * float(self.ratio) * max(self.level.value, 0.0) ** 0.5
        self.level_dot.value = -self.flow.value


def test_a_fraction_given_in_place_of_another_is_followed_and_kept(both):
    ratios = [fractions.Fraction(1, 2), fractions.Fraction(1, 3), fractions.Fraction(3, 4), fractions.Fraction(1, 2)]
    python, compiled = both(sweep, Mixer, gives("ratio", ratios), "flow")
    assert compiled == pytest.approx(python, rel=1e-9)
    assert all(type(ratio.numerator) is int and type(ratio.denominator) is int for ratio in ratios)
    assert [str(ratio) for ratio in ratios] == ["1/2", "1/3", "3/4", "1/2"]


class Speed(enum.Enum):
    SLOW = 1
    FAST = 2


class Preset:
    """A value object that is never copied: a copy of it is the object itself."""

    def __init__(self, gain, name):
        self.gain = gain
        self.name = name

    def __copy__(self):
        return self


LOW, HIGH = Preset(0.5, "low"), Preset(2.0, "high")


class Geared(Ramps):
    """Asks for the value of the member of an enum that it holds."""

    def __init__(self, name, network, x, x_dot=None, y=None):
        self.mode = Speed.FAST
        self.setup()

    def evaluate_states(self):
        self.y.value = self.x.value * (3.0 if self.mode.value == 1 else 1.0)
        self.x_dot.value = 1.0


class Tuned(Ramps):
    """Asks for the name and the number of the preset that it holds."""

    def __init__(self, name, network, x, x_dot=None, y=None):
        self.mode = HIGH
        self.setup()

    def evaluate_states(self):
        self.y.value = self.x.value * (3.0 if self.mode.name == "low" else 1.0) * self.mode.gain
        self.x_dot.value = 1.0


@pytest.mark.parametrize("kind, slow, fast", [(Geared, Speed.SLOW, Speed.FAST), (Tuned, LOW, HIGH)],
                         ids=["a member of an enum", "a preset"])
def test_an_object_that_is_its_own_copy_is_read_and_left_as_it_is(kind, slow, fast, both, in_python):
    # Another one at every solve from the third on.
    changes = [nothing, nothing] + gives("mode", [slow if k % 2 else fast for k in range(2, 8)])
    python, compiled = both(sweep, kind, changes, "y", start=0.0, dt=0.05, t_final=1.0)
    assert compiled == pytest.approx(python, rel=1e-9)
    assert len(set(python[:, 0, -1])) == 2
    # Python gives afterwards what it gave before, and the objects hold what they held.
    again = in_python(sweep, kind, changes, "y", start=0.0, dt=0.05, t_final=1.0)
    assert again == pytest.approx(python, rel=1e-12)
    assert [(type(member.value), member.value) for member in Speed] == [(int, 1), (int, 2)]
    assert [(type(preset.gain), preset.gain, preset.name) for preset in (LOW, HIGH)] \
        == [(float, 0.5, "low"), (float, 2.0, "high")]


# ---- Attributes that are set later ----------------------------------------------------------

class Settings:
    def __init__(self):
        self.area = 0.1


class Orifice(Drains):
    """Uses a discharge coefficient of 0.6 until a study gives it another one."""

    def __init__(self, name, network, level, flow=None, level_dot=None):
        self.settings = Settings()
        self.setup()

    def cd(self):
        return getattr(self, "cd_override", 0.6)

    def evaluate_states(self):
        self.flow.value = self.cd() * self.settings.area * max(self.level.value, 0.0) ** 0.5
        self.level_dot.value = -self.flow.value


class OrificeHasattr(Orifice):
    def cd(self):
        return self.cd_override if hasattr(self, "cd_override") else 0.6


class OrificeNone(Orifice):
    cd_override = None

    def cd(self):
        return 0.6 if self.cd_override is None else self.cd_override


class OrificeSettings(Orifice):
    def cd(self):
        return getattr(self.settings, "cd_override", 0.6)


@pytest.mark.parametrize("kind", [OrificeNone, Orifice, OrificeHasattr, OrificeSettings],
                         ids=["None in the class", "getattr with a default", "hasattr",
                              "getattr of a settings object"])
def test_an_attribute_that_is_set_later_is_seen(kind, both):
    def override(value):
        def change(part):
            if value is not None:
                (part.settings if kind is OrificeSettings else part).cd_override = value
        return change

    changes = [override(value) for value in (None, None, 0.7, 0.8, 0.9)]
    python, compiled = both(sweep, kind, changes, "flow")
    assert compiled == pytest.approx(python, rel=1e-9)
    assert python[:, 0, 0] == pytest.approx([0.06, 0.06, 0.07, 0.08, 0.09])


# ---- Whole numbers and truth values ---------------------------------------------------------

class Seeded(Drains):
    """Arithmetic that Python does exactly, with whole numbers larger than a float holds."""

    def __init__(self, name, network, level, flow=None, level_dot=None, draw=None, power=None, digit=None,
                 whole=None):
        self.seed = 3
        self.setup()

    def evaluate_states(self):
        # A draw from the seed, as C's rand() makes it.
        self.draw.value = ((1103515245 * (self.seed * 1000003) + 12345) % 2147483648) / 2147483648
        self.power.value = (3 ** self.seed) % 7
        self.digit.value = (self.seed * 10 ** 15 + 1) % 10
        self.whole.value = 1.0 if np.array([self.seed, 3]).dtype.kind == "i" else 0.0
        self.flow.value = 0.01 * (1.0 + self.draw.value) * max(self.level.value, 0.0) ** 0.5
        self.level_dot.value = -self.flow.value


def test_whole_numbers_stay_exact_beyond_what_a_float_holds(both):
    seeds = (3, 40, 25, 37, 12)
    python, compiled = both(sweep, Seeded, gives("seed", seeds), "draw", "power", "digit", "whole")
    assert compiled == pytest.approx(python, rel=1e-12)
    assert python[:, 1:, -1] == pytest.approx(np.array([[3 ** seed % 7, 1.0, 1.0] for seed in seeds]))


class Powered(Drains):
    def __init__(self, name, network, level, flow=None, level_dot=None, out=None):
        self.n = 3
        self.setup()

    def evaluate_states(self):
        self.out.value = pow(self.n, 3, 7)
        self.flow.value = 0.01 * max(self.level.value, 0.0) ** 0.5
        self.level_dot.value = -self.flow.value


def test_pow_takes_its_modulus(both):
    python, compiled = both(sweep, Powered, [nothing], "out")
    assert python[0, 0, -1] == 6.0
    assert compiled == pytest.approx(python)


class Outlets(Drains):
    """Reads its number of outlets, and then asks whether that is a whole number."""

    def __init__(self, name, network, level, flow=None, level_dot=None, share=None):
        self.n = 3
        self.setup()

    def evaluate_states(self):
        level = max(self.level.value, 0.0)
        self.flow.value = 0.01 * self.n * level ** 0.5
        if isinstance(self.n, int):
            self.share.value = self.n // 2
        else:
            self.share.value = self.n / 2
        self.level_dot.value = -self.flow.value


def test_a_whole_number_read_twice_is_a_whole_number_both_times(both):
    python, compiled = both(sweep, Outlets, gives("n", (3, 5, 7, 2.5, 9)), "share")
    assert compiled == pytest.approx(python, rel=1e-12)
    assert python[:, 0, -1] == pytest.approx([1.0, 2.0, 3.0, 1.25, 4.0])


class Heater(Component):
    def __init__(self, name, network, temperature, power=None, temperature_dot=None):
        self.enabled = True
        self.setup()

    def evaluate_states(self):
        if self.enabled is True:
            self.power.value = 2.0
        elif self.enabled is False:
            self.power.value = 0.5
        else:
            # Neither True nor False: Python never gets here.
            self.power.value = -1.0
        self.temperature_dot.value = self.power.value - 0.1 * self.temperature.value

    @property
    def dynamics(self):
        return [(self.temperature, self.temperature_dot)]


def test_a_flag_that_a_study_flips_is_still_true_or_false_itself(both):
    python, compiled = both(sweep, Heater, gives("enabled", (True, False, True, False, False, True)), "power")
    assert compiled == pytest.approx(python, rel=1e-12)
    assert python[:, 0, -1] == pytest.approx([2.0, 0.5, 2.0, 0.5, 0.5, 2.0])


# ---- Lists and dictionaries that hold values of the solve -----------------------------------

class Weighted(Drains):
    """Makes a list of 2 n weights and a tuple of n + 1 items."""

    def __init__(self, name, network, level, flow=None, level_dot=None, length=None, largest=None, norm=None,
                 last=None):
        self.n = 3
        self.setup()

    def evaluate_states(self):
        weights = [0.5, 1.0] * self.n
        padded = (0.25,) * self.n + (2.0,)
        self.length.value = len(weights)
        self.largest.value = max(weights)
        self.norm.value = float(np.sum(np.array(weights) ** 2))
        self.last.value = padded[-1] + len(padded)
        self.flow.value = 0.01 * max(self.level.value, 0.0) ** 0.5
        self.level_dot.value = -self.flow.value


def test_a_list_times_a_whole_number_is_the_list_repeated(both):
    counts = (3, 4, 2, 5)
    python, compiled = both(sweep, Weighted, gives("n", counts), "length", "largest", "norm", "last")
    assert compiled == pytest.approx(python, rel=1e-12)
    assert python[:, :, -1] == pytest.approx(np.array([[2.0 * n, 1.0, 1.25 * n, 3.0 + n] for n in counts]))


class Staged(Drains):
    """Looks its discharge coefficient up in a dictionary that it makes, by its stage."""

    def __init__(self, name, network, level, flow=None, level_dot=None, cd=None):
        self.stage = 1
        self.setup()

    def looked_up(self):
        return {1: 0.61, 2: 0.65, 3: 0.72}.get(self.stage, 0.6)

    def evaluate_states(self):
        self.cd.value = self.looked_up()
        self.flow.value = 0.1 * self.cd.value * max(self.level.value, 0.0) ** 0.5
        self.level_dot.value = -self.flow.value


class StagedState(Staged):
    """The same with the stage in a State, which holds it as a float."""

    def __init__(self, name, network, level, stage=1.0, flow=None, level_dot=None, cd=None):
        self.setup()

    def looked_up(self):
        cd_of = {1: 0.61, 2: 0.65, 3: 0.72}
        return cd_of.get(self.stage.value, 0.6)


class StagedName(Staged):
    """A table by name, with a default for the stages it does not list."""

    def __init__(self, name, network, level, flow=None, level_dot=None, cd=None):
        self.stage = 1
        self.cd_of = {"stage1": 0.61, "stage2": 0.65, "stage3": 0.72}
        self.setup()

    def looked_up(self):
        key = f"stage{self.stage}"
        return self.cd_of[key] if key in self.cd_of else 0.6


class StagedPair(Staged):
    """A table by (stage, size)."""

    def __init__(self, name, network, level, flow=None, level_dot=None, cd=None):
        self.stage = 1
        self.grid = {(1, 3): 0.61, (2, 3): 0.65, (3, 3): 0.72}
        self.setup()

    def looked_up(self):
        key = (self.stage, 3)
        return self.grid[key] if key in self.grid else 0.6


@pytest.mark.parametrize("kind", [Staged, StagedState, StagedName, StagedPair],
                         ids=["get with a whole number", "get with the value of a State",
                              "a name made from a number", "a tuple with a number"])
def test_a_key_made_from_a_value_of_the_solve_is_looked_up(kind, both):
    def stage(value):
        def change(part):
            if kind is StagedState:
                part.stage.value = value
            else:
                part.stage = value
        return change

    python, compiled = both(sweep, kind, [stage(value) for value in (1, 2, 3, 1, 2)], "cd")
    assert compiled == pytest.approx(python, rel=1e-12)
    assert python[:, 0, -1] == pytest.approx([0.61, 0.65, 0.72, 0.61, 0.65])


class Valves(Drains):
    """Counts the items of a list that a study changes, and uses them as a key."""

    def __init__(self, name, network, level, flow=None, level_dot=None, closed=None, known=None, distinct=None):
        self.gains = [1.0, 0.0, 2.0]
        self.cases = {(1.0, 0.0, 2.0): 0.5, (1.0, 1.0, 2.0): 0.7, (0.0, 0.0, 2.0): 0.9}
        self.setup()

    def evaluate_states(self):
        self.closed.value = self.gains.count(0.0)
        self.known.value = 1.0 if tuple(self.gains) in self.cases else 0.0
        self.distinct.value = len({gain: True for gain in self.gains})
        self.flow.value = 0.01 * sum(self.gains) * max(self.level.value, 0.0) ** 0.5
        self.level_dot.value = -self.flow.value


def test_items_of_a_list_are_counted_and_looked_up_as_the_numbers_they_are(both):
    def middle(value):
        def change(part):
            part.gains[1] = value
        return change

    changes = [middle(value) for value in (0.0, 1.0, 0.0, 2.0, 0.0)]
    python, compiled = both(sweep, Valves, changes, "closed", "known", "distinct")
    assert compiled == pytest.approx(python, rel=1e-12)
    assert python[:, :, -1] == pytest.approx(np.array([[1.0, 1.0, 3.0], [0.0, 1.0, 2.0], [1.0, 1.0, 3.0],
                                                       [0.0, 0.0, 2.0], [1.0, 1.0, 3.0]]))


# ---- Code is made a few times, and only what changed is looked into ------------------------

class Summed(Drains):
    """A gain, and a count of terms that a loop adds."""

    def __init__(self, name, network, level, flow=None, level_dot=None):
        self.terms = 2
        self.gain = 1.0
        self.setup()

    def evaluate_states(self):
        level = max(self.level.value, 0.0)
        flow = 0.02 * self.gain * level ** 0.5
        for k in range(self.terms):
            flow += 0.001 * level / (k + 1)
        self.flow.value = flow
        self.level_dot.value = -flow


def gain_sweep(count_changes):
    network = Network("Summed")
    tank = Summed("Tank", network, level=State(1.0))
    network.track("level", tank.level)
    solver = Transient(network)
    start = network.snapshot()
    levels = []
    for k in range(16):
        network.restore(start)
        if count_changes and k >= 1:
            tank.terms = 3
        tank.gain = 1.0 + 0.01 * k
        levels.append(float(solver.solve(dt=0.01, t_final=0.1, history="tracked")["tracked"]["level"]["values"][-1]))
    return levels, solver


def test_a_swept_gain_stays_compiled_beside_a_count_that_changed(both, builds):
    # The gain alone is swept; then the count is set once and the gain is swept; then the gain
    # alone again, with what the first two studies left in the code folder.
    for count_changes in (False, True, False):
        del builds[:]
        (python, _), (compiled, solver) = both(gain_sweep, count_changes)
        assert compiled == pytest.approx(python, rel=1e-9)
        # Code is made a few times at most, and no solve goes to Python.
        assert len(builds) <= 3
        assert all_compiled(solver)


class Chosen(Drains):
    """A count of terms, and a factor in a dictionary that the component was given."""

    def __init__(self, name, network, level, coefficients=None, flow=None, level_dot=None):
        self.terms = 2
        self.setup()

    def evaluate_states(self):
        level = max(self.level.value, 0.0)
        flow = 0.1 * self.coefficients.value["f"] * level ** 0.5
        for k in range(self.terms):
            flow += 0.01 * level / (k + 1)
        self.flow.value = flow
        self.level_dot.value = -flow


def choices():
    draw = random.Random(1)
    network = Network("Chosen")
    tank = Chosen("Tank", network, level=State(1.0), coefficients={"f": 1.0, "g": 2.0})
    network.track("level", tank.level)
    solver = Transient(network)
    start = network.snapshot()
    levels = []
    for _ in range(300):
        network.restore(start)
        if draw.random() < 0.5:
            tank.terms = draw.choice([1, 2])
        if draw.random() < 0.5:
            tank.coefficients.value["f"] = draw.choice([0.5, 1.0, 1.5])
        levels.append(float(solver.solve(dt=0.01, t_final=0.1, history="tracked")["tracked"]["level"]["values"][-1]))
    return levels, solver


def test_choices_that_come_back_make_code_a_few_times(both, builds):
    """Two counts and three factors in no fixed order: six combinations, each of which comes back many times."""
    (python, _), (compiled, solver) = both(choices)
    assert compiled == pytest.approx(python, rel=1e-9)
    # Code for the combinations at most, and not again each time one of them comes back.
    assert len(builds) <= 8
    assert all_compiled(solver)


class Rising(Ramps):
    def __init__(self, name, network, x, x_dot=None, y=None):
        self.gain = 1.0
        self.setup()

    def evaluate_states(self):
        self.y.value = self.gain * self.x.value
        self.x_dot.value = 1.0 - 0.1 * self.x.value


def rises(another, walks):
    """A study changes one gain before each solve: y of every part, and how many values each solve looked into."""
    network = Network("Rising")
    parts = [Rising(f"P{k}", network, x=State(0.1 * k)) for k in range(6)]
    for k, part in enumerate(parts):
        network.track(f"y{k}", part.y)
        network.track(f"rise{k}", part.x.derivative)
    solver = Transient(network)
    start = network.snapshot()
    answers, looked = [], []
    for k in range(5):
        network.restore(start)
        if k:
            parts[k if another else 0].gain = 1.0 + 0.1 * k
        before = len(walks)
        tracked = solver.solve(dt=0.05, t_final=1.0, history="tracked")["tracked"]
        looked.append(len(walks) - before)
        answers.append([float(tracked[f"y{j}"]["values"][-1]) for j in range(6)])
    return np.array(answers), looked


@pytest.mark.parametrize("another", [False, True], ids=["the same number", "another part's number"])
def test_a_number_that_changed_is_found_without_a_walk_through_the_network(another, both, monkeypatch):
    """A tracked derivative leads to every part of the network. None of that changed."""
    from fullflow.Engine.compiler import context

    walks = []
    original = context._shallow

    def counting(*arguments, **named):
        walks.append(1)
        return original(*arguments, **named)

    monkeypatch.setattr(context, "_shallow", counting)
    (python, _), (compiled, looked) = both(rises, another, walks)
    assert compiled == pytest.approx(python, rel=1e-9)
    # A solve after a change looks into no more than the first one, which made the code.
    assert max(looked[1:]) <= 3 * looked[0]


# ---- Arrays and polynomials -----------------------------------------------------------------

class Tagged(np.ndarray):
    """An array with a scale and a unit of its own."""


def tagged(values, scale):
    made = np.asarray(values, dtype=float).view(Tagged)
    made.scale = scale
    made.unit = "bar"
    return made


class Tabled(Ramps):
    def __init__(self, name, network, x, x_dot=None, y=None):
        self.table = tagged(np.linspace(1.0, 2.0, 5), 1.0)
        self.setup()

    def evaluate_states(self):
        self.y.value = self.x.value * self.table[4] * self.table.scale
        self.x_dot.value = 1.0


def in_place(part, k):
    part.table[4] = 2.0 + k


def with_its_scale(part, k):
    part.table[4] = 2.0 + k
    part.table.scale = 1.0 + k


def another_array(part, k):
    part.table = tagged(np.linspace(1.0, 2.0 + k, 5), 1.0)


def tables(change):
    """Solves that each start where the first did, without a restore: y at the end of each."""
    network = Network("Tabled")
    part = Tabled("Part", network, x=State(0.0))
    network.track("y", part.y)
    solver = Transient(network)
    found = []
    for k in range(8):
        part.x.value, network.time.value = 0.0, 0.0
        if k:
            change(part, k)
        found.append(float(solver.solve(dt=0.1, t_final=1.0, history="tracked")["tracked"]["y"]["values"][-1]))
    return found


@pytest.mark.parametrize("change", [in_place, with_its_scale, another_array],
                         ids=["changed in place", "changed with its scale", "another array"])
def test_an_array_with_attributes_of_its_own_is_followed(change, both):
    python, compiled = both(tables, change)
    assert compiled == pytest.approx(python, rel=1e-12)
    assert len(set(python)) == 8


class Curve(Ramps):
    """y from a polynomial that the component holds, in each of NumPy's two kinds."""

    def __init__(self, name, network, x, x_dot=None, y=None):
        self.curve = np.poly1d([0.5, 1.0, -1.0])
        self.series = np.polynomial.Polynomial([-1.0, 1.0, 0.5])
        self.setup()

    def read(self, x):
        return self.curve(x)

    def evaluate_states(self):
        self.y.value = self.read(self.x.value)
        self.x_dot.value = 1.0


class Slope(Curve):
    def read(self, x):
        return self.curve.deriv()(x)


class Area(Curve):
    def read(self, x):
        return self.curve.integ()(x)


class SeriesSlope(Curve):
    def read(self, x):
        return self.series.deriv()(x)


class SeriesArea(Curve):
    def read(self, x):
        return self.series.integ()(x)


class SeriesRoot(Curve):
    def read(self, x):
        return self.series.roots()[0] * x


def one_coefficient(part):
    part.curve[1] = 7.0


def all_coefficients(part):
    part.curve.coeffs[:] = [3.0, 1.0, 1.0]


def another_curve(part):
    part.curve = np.poly1d([3.0, 1.0, 1.0])


def one_of_the_series(part):
    part.series.coef[1] = 7.0


@pytest.mark.parametrize("kind, change", [
    (Curve, one_coefficient), (Slope, one_coefficient), (Slope, all_coefficients), (Area, one_coefficient),
    (Slope, another_curve), (SeriesSlope, one_of_the_series), (SeriesArea, one_of_the_series),
    (SeriesRoot, one_of_the_series)])
def test_a_polynomial_that_a_study_changes_is_followed(kind, change, both):
    """Also what a method of the polynomial gives: its derivative, its integral, its roots."""
    python, compiled = both(ramp, kind, [nothing, nothing, change, nothing, nothing])
    assert compiled == pytest.approx(python, rel=1e-9)
    assert python[2] != pytest.approx(python[1])


class Line(Component):
    """The pressure drop of a line from the slope of its curve."""

    def __init__(self, name, network, upstream, flow, error=None):
        self.curve = np.poly1d([2.0e4, 1.0e4, 0.0])
        self.setup()

    def evaluate_states(self):
        q = self.flow.value
        self.error.value = self.upstream.value - 1.0e5 - self.curve.deriv()(q) * q

    @property
    def balances(self):
        return [(self.flow, self.error)]


def line_flows():
    network = Network("Line")
    upstream = State(1.5e5)
    line = Line("Line", network, upstream=upstream, flow=State(0.5))
    solver = SteadyState(network)
    start = network.snapshot()
    flows = []
    for k in range(8):
        network.restore(start)
        upstream.value = 1.5e5 + 2.5e4 * k
        if k == 4:
            line.curve[1] = 5.0e4
        solver.solve()
        flows.append(float(line.flow.value))
    return flows


def test_a_polynomial_changed_in_place_is_followed_in_a_steady_solve(both, code_at_once):
    python, compiled = both(line_flows)
    assert compiled == pytest.approx(python, rel=1e-9)
    # The steeper curve lets less through, at a higher pressure.
    assert python[4] < python[3]


# ---- What a snapshot keeps ------------------------------------------------------------------

HELPER = '''
class Spring:
    """A plain helper object of the model."""

    def __init__(self):
        self.preload = 2.0
        self.history = [1.0]
        self.opened = False
'''


class Sprung(Ramps):
    """Holds a helper object whose class a module of the model's own gives."""

    helper = None

    def __init__(self, name, network, x, x_dot=None, y=None):
        self.spring = self.helper()
        self.setup()

    def evaluate_states(self):
        spring = self.spring
        self.y.value = spring.preload * (1.0 + self.x.value) + len(spring.history) + (10.0 if spring.opened else 0.0)
        self.x_dot.value = 1.0


@pytest.mark.parametrize("module", ["valve_model", "regulator", "relief_valve", "results", "enumerations"])
def test_a_restore_puts_a_helper_object_back_whatever_its_module_is_called(module, route, load, monkeypatch):
    monkeypatch.setattr(Sprung, "helper", load(module, HELPER).Spring)
    network = Network("Sprung")
    part = Sprung("Part", network, x=State(0.0))
    network.track("y", part.y)
    solver = Transient(network)
    start = network.snapshot()

    def solve():
        return float(solver.solve(dt=0.1, t_final=1.0, history="tracked")["tracked"]["y"]["values"][-1])

    first = solve()
    # The study tries another setting on the helper, and goes back to where it started.
    part.spring.preload = 5.0
    part.spring.history.append(2.0)
    part.spring.opened = True
    solve()
    network.restore(start)
    assert (part.spring.preload, part.spring.history, part.spring.opened) == (2.0, [1.0], False)
    assert first == pytest.approx(5.0)
    assert solve() == pytest.approx(first)


class Bank(Ramps):
    def __init__(self, name, network, x, counts, x_dot=None, y=None):
        self.setup()

    def evaluate_states(self):
        counts = self.counts.value
        self.y.value = counts["a"] * (1.0 + self.x.value) + counts["b"]
        self.x_dot.value = 1.0


class Vector(tuple):
    """A small vector that takes its items one by one: Vector(5.0, 6.0)."""

    def __new__(cls, *items):
        return super().__new__(cls, items)


class Arm(Bank):
    def evaluate_states(self):
        vector = self.counts.value
        self.y.value = vector[0] * (1.0 + self.x.value) + len(vector)
        self.x_dot.value = 1.0


def held(kind, counts):
    """Three solves from one snapshot: y at the end of each, and what the State holds afterwards."""
    network = Network("Held")
    part = kind("Part", network, x=State(0.0), counts=counts)
    network.track("y", part.y)
    solver = Transient(network)
    start = network.snapshot()
    found = []
    for _ in range(3):
        network.restore(start)
        found.append(float(solver.solve(dt=0.1, t_final=1.0, history="tracked")["tracked"]["y"]["values"][-1]))
    return found, part.counts.value


def test_a_counter_that_a_state_holds_keeps_its_counts(route):
    found, counts = held(Bank, collections.Counter(a=2, b=3))
    assert found == pytest.approx([7.0, 7.0, 7.0])
    assert dict(counts) == {"a": 2, "b": 3}


def test_a_tuple_class_of_the_models_own_that_a_state_holds_keeps_its_items(route):
    found, vector = held(Arm, Vector(5.0, 6.0))
    assert found == pytest.approx([12.0, 12.0, 12.0])
    assert tuple(vector) == (5.0, 6.0)


# ---- What is read from the text of a model --------------------------------------------------

LAWS = '''from fullflow import Component
LAW = {"lam": lambda v: v * 2.0, "tur": lambda v: v * 3.0}


class Pipe(Component):
    def __init__(self, name, network, x, x_dot=None, y=None):
        self.law = LAW["lam"]
        self.setup()

    def evaluate_states(self):
        self.y.value = self.law(1.0 + self.x.value)
        self.x_dot.value = 1.0

    @property
    def dynamics(self):
        return [(self.x, self.x_dot)]
'''

EDITS = {
    "the two laws change places": 'LAW = {"tur": lambda v: v * 3.0, "lam": lambda v: v * 2.0}',
    "a law is put in front": 'LAW = {"new": lambda v: v * 9.0, "lam": lambda v: v * 2.0, "tur": lambda v: v * 3.0}',
    "a number of the law is changed": 'LAW = {"lam": lambda v: v * 5.0, "tur": lambda v: v * 3.0}',
    "names of another width": 'LAW = {"turbulent": lambda v: v * 3.0, "lam": lambda v: v * 2.0}',
}


@pytest.mark.parametrize("number", range(len(EDITS)), ids=list(EDITS))
def test_a_lambda_on_a_line_that_was_edited_runs_as_it_was_loaded(number, both, load, tmp_path):
    """The file is saved with another line of laws and not loaded again: the program runs the law it loaded."""
    # Each case on lines of its own: a function that was read once is not read again.
    text = "#\n" * (3 * number) + LAWS
    module = load(f"laws_{number}", text)
    path = tmp_path / f"laws_{number}.py"
    path.write_text(text.replace(LAWS.splitlines()[1], list(EDITS.values())[number]))
    # A save changes the file's time, also within the second in which it was written first.
    stamp = time.time() + 10
    os.utime(path, (stamp, stamp))
    (python, _), (compiled, _) = both(once, module.Pipe)
    assert python == pytest.approx(4.0)
    assert compiled == pytest.approx(python)


def classes():
    """The classes of one model, made anew for each study, which gives one of them another base class."""

    class Base(Ramps):
        def evaluate_states(self):
            self.y.value = self.law(1.0 + self.x.value)
            self.x_dot.value = 1.0

        def law(self, v):
            return 2.0 * v

    class Logged(Base):
        def law(self, v):
            return super().law(v) + 100.0

    class Plain(Base):
        pass

    class Own(Base):
        def law(self, v):
            return super().law(v) + 1.0

    class Further(Plain):
        def law(self, v):
            return super().law(v) + 1.0

    return Logged, Plain, Own, Further


def rebased(further):
    logged, plain, own, beyond = classes()

    def rebase(part):
        (plain if further else own).__bases__ = (logged,)

    return ramp(beyond if further else own, [nothing, nothing, rebase, nothing, nothing])


@pytest.mark.parametrize("further", [False, True],
                         ids=["of the class that calls super()", "of a class further along"])
def test_super_follows_a_change_of_the_base_classes(further, both):
    python, compiled = both(rebased, further)
    assert compiled == pytest.approx(python, rel=1e-12)
    assert python == pytest.approx([5.0, 5.0, 105.0, 105.0, 105.0])


class Valve(Ramps):
    def __init__(self, name, network, x, x_dot=None, y=None):
        self.__gain = 2.0
        self.setup()

    def evaluate_states(self):
        self.y.value = self.__gain * (1.0 + self.x.value)
        self.x_dot.value = 1.0


class Pump(Ramps):
    def __law(self, v):
        return 2.0 * v

    def evaluate_states(self):
        self.y.value = self.__law(1.0 + self.x.value)
        self.x_dot.value = 1.0


@pytest.mark.parametrize("kind", [Valve, Pump], ids=["a number", "a method"])
def test_a_private_name_is_read_as_python_names_it(kind, both):
    (python, _), (compiled, solver) = both(once, kind)
    assert python == pytest.approx(4.0)
    assert compiled == pytest.approx(python)
    assert all_compiled(solver)


def test_a_private_name_is_not_the_attribute_of_that_name_set_from_outside(both):
    def outside(part):
        # Not inside a class, so Python does not rename it: an attribute called "__gain".
        part.__gain = 5.0

    (python, _), (compiled, _) = both(once, Valve, outside)
    assert python == pytest.approx(4.0)
    assert compiled == pytest.approx(python)


IMPORTS = "import math\nfrom fullflow import Component\n"
CELL = '''def friction(x):
    return math.sqrt(x) * 2.0


class Pipe(Component):
    def __init__(self, name, network, x, x_dot=None, y=None):
        self.setup()

    def evaluate_states(self):
        self.y.value = friction(1.0 + self.x.value)
        self.x_dot.value = 1.0

    @property
    def dynamics(self):
        return [(self.x, self.x_dot)]
'''


@pytest.fixture
def notebook(tmp_path, monkeypatch):
    """Runs the cells of a notebook as IPython does, and gives the names they define."""

    def run(cells):
        names = {"__name__": "__main__"}
        for number, source in enumerate(cells):
            name = str(tmp_path / f"cell_{number}.py")
            # The lines are kept for whoever asks, and every top-level statement is compiled by itself.
            monkeypatch.setitem(linecache.cache, name, (len(source), None, source.splitlines(True), name))
            for node in ast.parse(source, name).body:
                exec(compile(ast.Module([node], []), name, "exec"), names)
        return names

    return run


# The model stands on other lines in the two cases, so that neither finds what the other one read.
@pytest.mark.parametrize("cells", [[IMPORTS, "#\n#\n#\n" + CELL], [IMPORTS + CELL]],
                         ids=["imports in an earlier cell", "imports and model in one cell"])
def test_a_component_written_in_a_notebook_cell_is_compiled(cells, both, notebook):
    (python, _), (compiled, solver) = both(lambda: once(notebook(cells)["Pipe"]))
    assert python == pytest.approx(2.0 * 2.0 ** 0.5)
    assert compiled == pytest.approx(python)
    assert all_compiled(solver)


GUARDED = '''import math


def checked(x):
    assert x > 0.0, "x must be positive"
    return math.sqrt(x) * 2.0


def unchecked(x):
    return math.sqrt(x) * 2.0
'''


def uses(law):
    class Part(Ramps):
        def evaluate_states(self):
            self.y.value = law(1.0 + self.x.value)
            self.x_dot.value = 1.0

    return Part


def several(laws):
    network = Network("Several")
    parts = [uses(law)(f"P{number}", network, x=State(0.0)) for number, law in enumerate(laws)]
    network.track("y", parts[0].y)
    solver = Transient(network)
    return float(solver.solve(dt=0.1, t_final=1.0, history="tracked")["tracked"]["y"]["values"][-1]), solver


@pytest.mark.parametrize("asserts", [0, 1], ids=["no assert", "an assert in one component"])
def test_an_assert_is_compiled_with_the_model_around_it(asserts, both, load):
    # pytest rewrites the asserts of a test file, so the function with the assert is in a file of its own.
    module = load("guarded", GUARDED)
    laws = [module.checked] * asserts + [module.unchecked] * (4 - asserts)
    (python, _), (compiled, solver) = both(several, laws)
    assert python == pytest.approx(2.0 * 2.0 ** 0.5)
    assert compiled == pytest.approx(python)
    assert all_compiled(solver)
