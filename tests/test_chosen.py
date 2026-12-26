"""An expression that gives one of several texts is compiled as one that gives one of several numbers is.

Which text it is, is a number of the solve to the code. Whatever the model does
with the text, the code does for each text it can be, on a way of its own:
comparing it, looking it up, handing it to a function. The steps keep to the
text a State held when they began, and one at which it has become another is
taken in Python, which keeps the State's history.
"""

import enum
import math

import numpy as np
import pytest

from fullflow import Component, Lookup, Network, Sequence, State, SteadyState, Transient
from fullflow.Engine import runtime
from fullflow.Engine.runtime import python_notes

GAINS = {"a": 5.0, "b": 7.0, "c": 9.0}


class Kind(enum.Enum):
    SLOW = 1
    FAST = 2


def pick(label):
    if label == "a":
        return 5.0
    if label == "b":
        return 7.0
    return 9.0


def named(case):
    if case < 0.5:
        return "a"
    elif case < 1.5:
        return "b"
    return "c"


def boom():
    raise ValueError("never asked for")


class Rod(Component):
    """Cools at a rate that the text decides, in the way ``way`` names."""

    def __init__(self, name: str, network: Network, temperature: State, label: State, case: State, way: str,
                 rate: State = None, shown: State = None):
        self.setup()
        self.way = way
        self.gains = GAINS

    def evaluate_states(self):
        way = self.way
        label = self.label.value
        case = self.case.value
        if way == "not read":
            gain = 5.0
        elif way == "equal":
            gain = 5.0 if label == "a" else 7.0
        elif way == "not equal":
            gain = 7.0 if label != "a" else 5.0
        elif way == "looked up":
            gain = self.gains[label]
        elif way == "get":
            gain = self.gains.get(label, 1.0)
        elif way == "branches":
            if label == "a":
                gain = 5.0
            elif label == "b":
                gain = 7.0
            else:
                gain = 9.0
        elif way == "one of":
            gain = 5.0 if label in ("a", "c") else 7.0
        elif way == "a function":
            gain = pick(label)
        elif way == "a method":
            gain = 5.0 if label.upper() == "A" else 7.0
        elif way == "starts with":
            gain = 5.0 if label.startswith("a") else 7.0
        elif way == "its length":
            gain = 5.0 * len(label)
        elif way == "its truth":
            gain = 5.0 if label else 7.0
        elif way == "its kind":
            gain = 5.0 if isinstance(label, str) else 7.0
        elif way == "added to":
            gain = self.gains[label + ""]
        elif way == "written into a text":
            gain = self.gains[f"{label}"]
        elif way == "chosen in the component":
            name = "a" if case < 0.5 else "b"
            gain = self.gains[name]
        elif way == "chosen by a function":
            gain = self.gains[named(case)]
        elif way == "chosen by statements":
            if case < 0.5:
                name = "a"
            else:
                name = "b"
            gain = self.gains[name]
        elif way == "a text or nothing":
            name = None if case < 0.5 else "b"
            gain = 5.0 if name is None else self.gains[name]
        elif way == "a text or a number":
            name = 0 if case < 0.5 else "b"
            gain = 5.0 if name == 0 else self.gains[name]
        elif way == "a member":
            kind = Kind.SLOW if case < 0.5 else Kind.FAST
            gain = 5.0 if kind is Kind.SLOW else 7.0
        elif way == "the number of a member":
            kind = Kind.SLOW if case < 0.5 else Kind.FAST
            gain = 5.0 * kind.value
        elif way == "in a pair":
            name, factor = ("a", 1.0) if case < 0.5 else ("b", 2.0)
            gain = self.gains[name] * factor
        elif way == "through a loop":
            name = "a"
            for limit in (0.5, 1.5):
                if case > limit:
                    name = "b" if name == "a" else "c"
            gain = self.gains[name]
        elif way == "through a loop that is kept":
            name, count = "a", 0.0
            while count < case:
                name = "b" if name == "a" else "c"
                count += 1.0
            gain = self.gains[name]
        elif way == "chosen again":
            other = label if self.temperature.value > 0.0 else "c"
            gain = self.gains[other]
        elif way == "among the items of a tuple":
            gain = 5.0 if "b" in (label, "q") else 7.0
        elif way == "not among the items of a list":
            gain = 5.0 if "b" not in [label, "q"] else 7.0
        elif way == "among the values of a dictionary":
            gain = 5.0 if "b" in {"first": label, "second": "q"}.values() else 7.0
        elif way == "in a pair that is compared":
            gain = 5.0 if (label, 1) == ("b", 1) else 7.0
        elif way == "in pairs inside pairs":
            gain = 5.0 if (label, (label, 2)) != ("b", ("b", 2)) else 7.0
        elif way == "nothing among the items":
            name = None if case < 0.5 else "b"
            gain = 5.0 if None in (name, "q") else 7.0
        elif way == "among chosen items":
            name = "a" if case < 0.5 else "c"
            gain = 5.0 if label in (name, "q") else 7.0
        elif way == "given to a State":
            self.shown.value = label
            gain = 5.0
        else:
            raise ValueError(way)
        self.rate.value = -gain * (self.temperature.value - 300.0) / 50.0

    @property
    def dynamics(self):
        return [(self.temperature, self.rate)]


WAYS = ["not read", "equal", "not equal", "looked up", "get", "branches", "one of", "a function", "a method",
        "starts with", "its length", "its truth", "its kind", "added to", "written into a text",
        "chosen in the component", "chosen by a function", "chosen by statements", "a text or nothing",
        "a text or a number", "a member", "the number of a member", "in a pair", "through a loop",
        "through a loop that is kept", "chosen again", "among the items of a tuple",
        "not among the items of a list", "among the values of a dictionary", "in a pair that is compared",
        "in pairs inside pairs", "nothing among the items", "among chosen items"]
# What stays in Python, with the same numbers.
IN_PYTHON = ["given to a State"]


def rod(way, switch=None, three=False):
    """The network, with the State the text follows: 0 for "a", 1 for "b", and 2 for "c" with ``three``."""
    network = Network("Rod")
    temperature, case = State(900.0), State(0.0)
    label = State("a")
    if three:
        label <<= lambda: "a" if case.value < 0.5 else ("b" if case.value < 1.5 else "c")
    else:
        label <<= lambda: "a" if case.value < 0.5 else "b"
    if switch is not None:
        # The text becomes another one in the middle of a solve.
        Sequence("Case", network, target=case, times=[0.0, switch, switch + 0.1, 100.0], values=[0.0, 0.0, 1.0, 1.0])
    Rod("Rod", network, temperature, label, case, way)
    network.track("temperature", temperature)
    return network, temperature, case, label


def plain(value):
    if isinstance(value, np.ndarray):
        return ("array", value.tolist())
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    if isinstance(value, (int, float, str, bool, type(None))):
        return value
    return type(value).__name__


def rows(solver):
    """Every record of a full history."""
    return [(row["component_name"], row["attribute"], row["time"], plain(row["value"]))
            for row in solver.history.records]


def solved(way, compiled, cases=(0.0, 1.0, 0.0), history="full", switch=None, three=False, **more):
    """What each of the solves leaves, one after the other on one network, and the notes of the last."""
    before = runtime.COMPILED
    runtime.COMPILED = compiled
    try:
        network, temperature, case, label = rod(way, switch, three)
        solver = Transient(network)
        start = network.snapshot()
        found = []
        programs = set()
        for value in cases:
            network.restore(start)
            case.value = value
            result = solver.solve(dt=0.1, t_final=5.0, verbose=False, history=history, **more)
            entry = solver._cache().__dict__.get("_compiled_transient")
            programs.add(id(entry[1]) if entry is not None else None)
            found.append({
                "end": temperature.value, "text": (label.value, label._previous, label._second_previous),
                "series": np.asarray(result["tracked"]["temperature"]["values"], dtype=float),
                "rows": rows(solver) if history == "full" else None})
        notes = python_notes(solver._cache()) if compiled else []
        return found, notes, len(programs)
    finally:
        runtime.COMPILED = before


def same(first, second, tolerance=0.0):
    assert len(first) == len(second)
    for one, other in zip(first, second):
        assert one["text"] == other["text"]
        assert one["series"].shape == other["series"].shape
        if tolerance:
            assert np.allclose(one["series"], other["series"], rtol=tolerance, atol=0.0)
        else:
            assert np.array_equal(one["series"], other["series"])
            assert one["rows"] == other["rows"]
    return True


# ---- The model of the list ----------------------------------------------------------------------

class Bar(Component):
    def __init__(self, name: str, network: Network, temperature: State, label: State, rate: State = None):
        self.setup()

    def evaluate_states(self):
        self.rate.value = -5.0 * (self.temperature.value - 300.0) / 50.0

    @property
    def dynamics(self):
        return [(self.temperature, self.rate)]


def bar(kind):
    network = Network("Bar")
    temperature, case = State(900.0), State(0)
    if kind == "two texts":
        label = State("a")
        label <<= lambda: "a" if case.value == 0 else "b"
    elif kind == "two numbers":
        label = State(1.0)
        label <<= lambda: 1.0 if case.value == 0 else 2.0
    elif kind == "one text from a formula":
        label = State("a")
        label <<= lambda: "a"
    else:
        label = State("a")
    Bar("Bar", network, temperature, label)
    return network, temperature, label


@pytest.mark.parametrize("history", ["full", "tracked"])
@pytest.mark.parametrize("kind", ["two texts", "two numbers", "one text from a formula", "a text that is given"])
def test_a_text_that_an_expression_chooses_keeps_the_steps_on_compiled_code(kind, history):
    """The rod of the list: every step is taken by the compiled loop, whatever the State holds."""
    pytest.importorskip("llvmlite")
    network, temperature, label = bar(kind)
    solver = Transient(network)
    start = network.snapshot()
    ends = []
    for _ in range(3):
        network.restore(start)
        solver.solve(dt=0.1, t_final=100.0, verbose=False, history=history)
        ends.append(temperature.value)
    assert ends == [300.0286277672352] * 3
    assert python_notes(solver._cache()) == []
    assert solver._cache().__dict__["_plain_steps"][1] is not None
    if history == "full":
        # Kept from the steps as they were taken, not by going through them again in Python.
        lane = solver._cache().__dict__["_plain_steps"][1]
        assert lane.derive is not None or not lane.derived
        assert len(lane.derived_slots) == len(lane.derived) and None not in lane.derived_slots.values()
        shown = [row["value"] for row in solver.history.records if row["attribute"] == "label"]
        assert len(shown) == 1001 and set(shown) == {label.value}


# ---- What a model does with the text ----------------------------------------------------------------

@pytest.mark.parametrize("way", WAYS)
def test_what_is_done_with_a_chosen_text_is_compiled_and_gives_what_python_gives(way):
    pytest.importorskip("llvmlite")
    compiled, notes, programs = solved(way, True)
    python, _, _ = solved(way, False)
    assert same(compiled, python)
    assert notes == []
    # The text became another between the solves, and the code is the one that was made first.
    assert programs == 1
    assert compiled[0]["end"] != compiled[1]["end"] or way in ("not read", "its length", "its truth", "its kind")


@pytest.mark.parametrize("way", IN_PYTHON)
def test_a_chosen_text_that_is_kept_is_left_to_python(way):
    pytest.importorskip("llvmlite")
    compiled, notes, _ = solved(way, True)
    python, _, _ = solved(way, False)
    assert same(compiled, python)
    assert any("one of several" in why for _, why in notes)


@pytest.mark.parametrize("way", ["not read", "looked up", "branches", "a function", "chosen by a function"])
def test_one_of_three_texts(way):
    pytest.importorskip("llvmlite")
    compiled, notes, programs = solved(way, True, cases=(0.0, 1.0, 2.0, 1.0), three=True)
    python, _, _ = solved(way, False, cases=(0.0, 1.0, 2.0, 1.0), three=True)
    assert same(compiled, python)
    assert notes == [] and programs == 1
    assert [found["text"][0] for found in compiled] == ["a", "b", "c", "b"]


@pytest.mark.parametrize("history", ["full", "tracked"])
@pytest.mark.parametrize("way", ["not read", "equal", "looked up", "a function", "through a loop", "in a pair"])
def test_a_text_that_becomes_another_in_the_middle_of_a_solve(way, history):
    """The step at which it changes is Python's, and the history of the State is as Python keeps it."""
    pytest.importorskip("llvmlite")
    compiled, notes, _ = solved(way, True, cases=(0.0, 0.0), history=history, switch=2.05)
    python, _, _ = solved(way, False, cases=(0.0, 0.0), history=history, switch=2.05)
    assert same(compiled, python)
    assert compiled[0]["text"] == ("b", "b", "b")
    # Most of the steps were the code's: a few around the change were handed over.
    handed = sum(int(what.split()[0]) for what, why in notes if "taken by the general solver" in why)
    assert 0 < handed <= 4
    if history == "full":
        shown = [row[3] for row in compiled[0]["rows"] if row[1] == "label"]
        assert shown[:21] == ["a"] * 21 and shown[-28:] == ["b"] * 28
        assert shown == sorted(shown) and len(shown) == len(compiled[0]["series"])


def test_a_minimal_history_with_a_chosen_text():
    pytest.importorskip("llvmlite")

    def run(compiled):
        before = runtime.COMPILED
        runtime.COMPILED = compiled
        try:
            network, temperature, case, label = rod("looked up")
            solver = Transient(network)
            start = network.snapshot()
            found = []
            for value in (0.0, 1.0):
                network.restore(start)
                case.value = value
                result = solver.solve(dt=0.1, t_final=5.0, verbose=False, history="minimal",
                                      store={"out": {"trace": (temperature, "trace"), "low": (temperature, "min")}})
                found.append((np.asarray(result["out"]["trace"]), result["out"]["low"]))
            return found, python_notes(solver._cache()) if compiled else []
        finally:
            runtime.COMPILED = before

    (first, second), notes = run(True)
    (one, other), _ = run(False)
    assert notes == []
    assert np.array_equal(first[0], one[0]) and first[1] == one[1]
    assert np.array_equal(second[0], other[0]) and second[1] == other[1]


@pytest.mark.parametrize("switch", [None, 2.05])
def test_a_chosen_text_with_a_chosen_accuracy(switch):
    pytest.importorskip("llvmlite")
    compiled, notes, _ = solved("looked up", True, cases=(0.0, 1.0), history="tracked", switch=switch, accuracy=1e-6)
    python, _, _ = solved("looked up", False, cases=(0.0, 1.0), history="tracked", switch=switch, accuracy=1e-6)
    for one, other in zip(compiled, python):
        # A step of a chosen accuracy leaves no value of two steps ago, on either way.
        assert one["text"] == other["text"] and one["text"][2] is None
        assert abs(one["end"] - other["end"]) <= 1e-6 * abs(other["end"])
    if switch is None:
        assert notes == []


# ---- Given on -----------------------------------------------------------------------------------------

def conductivity(material, temperature):
    return GAINS[material] * (1.0 + 0.0 * temperature)


def unread(material, temperature):
    """Not for the compiler to read: it makes a function of its own."""
    same_text = lambda value: value
    return GAINS[same_text(material)] * (1.0 + 0.0 * temperature)


class Cooled(Component):
    def __init__(self, name: str, network: Network, temperature: State, gain: State, rate: State = None):
        self.setup()

    def evaluate_states(self):
        self.rate.value = -self.gain.value * (self.temperature.value - 300.0) / 50.0

    @property
    def dynamics(self):
        return [(self.temperature, self.rate)]


@pytest.mark.parametrize("function", [conductivity, unread])
def test_a_chosen_text_given_to_a_lookup(function):
    """Also where the function runs in Python: it is called with the text the State holds."""
    pytest.importorskip("llvmlite")

    def run(compiled, chosen=True):
        before = runtime.COMPILED
        runtime.COMPILED = compiled
        try:
            network = Network("Cooled")
            temperature, case = State(900.0), State(0.0)
            label = State("a")
            if chosen:
                label <<= lambda: "a" if case.value < 0.5 else "b"
            look = Lookup("Conductivity", network, function, material=label, temperature=temperature)
            Cooled("Cooled", network, temperature, look.output)
            network.track("temperature", temperature)
            solver = Transient(network)
            start = network.snapshot()
            series = []
            for value in (0.0, 1.0, 0.0):
                network.restore(start)
                case.value = value
                if not chosen:
                    label.value = "a" if value < 0.5 else "b"
                result = solver.solve(dt=0.1, t_final=5.0, verbose=False, history="tracked")
                series.append(np.asarray(result["tracked"]["temperature"]["values"], dtype=float))
            return series, python_notes(solver._cache()) if compiled else []
        finally:
            runtime.COMPILED = before

    series, notes = run(True)
    python, _ = run(False)
    for one, other in zip(series, python):
        assert np.array_equal(one, other)
    assert not np.array_equal(series[0], series[1])
    if function is conductivity:
        assert notes == []
    else:
        given, _ = run(True, chosen=False)
        assert np.array_equal(series[1], given[1])
        # The steps are the code's, and the function is called for the points the code asks it for.
        assert [what for what, _ in notes] == ["Conductivity"]
        called = int(notes[0][1].split("called ")[1].split()[0])
        assert 0 < called <= 4 * 150


class Wall(Component):
    """Steady: what comes in goes out through a wall of the chosen material."""

    def __init__(self, name: str, network: Network, temperature: State, material: State, heat: State = None):
        self.setup()

    def evaluate_states(self):
        conduction = 5.0 if self.material.value == "a" else 7.0
        self.heat.value = 1000.0 - conduction * (self.temperature.value - 300.0)

    @property
    def balances(self):
        return [(self.temperature, self.heat)]


@pytest.mark.parametrize("compiled", [True, False])
def test_a_steady_solve_with_a_chosen_text(compiled, monkeypatch):
    if compiled:
        pytest.importorskip("llvmlite")
        from fullflow.Engine import steady
        monkeypatch.setattr(steady, "_BUILD_SECONDS", 1e-9)
        monkeypatch.setattr(steady, "_FASTER", math.inf)
    monkeypatch.setattr(runtime, "COMPILED", compiled)
    network = Network("Wall")
    temperature, case = State(400.0), State(0.0)
    material = State("a")
    material <<= lambda: "a" if case.value < 0.5 else "b"
    Wall("Wall", network, temperature, material)
    start = network.snapshot()
    ends = []
    for value in (0.0, 1.0, 0.0, 1.0, 0.0, 1.0):
        network.restore(start)
        case.value = value
        SteadyState(network).solve(verbose=False)
        ends.append(temperature.value)
    assert ends == pytest.approx([500.0, 300.0 + 1000.0 / 7.0] * 3, rel=1e-9)


# ---- A side that always raises ----------------------------------------------------------------------------

class Beside(Component):
    """Texts and nothing that are known, beside a value of the solve in what is compared."""

    def __init__(self, name: str, network: Network, x: State, way: str, rate: State = None):
        self.setup()
        self.way = way

    def evaluate_states(self):
        x = self.x.value
        if self.way == "two pairs":
            gain = 2.0 if ("b", x > 1.0) == ("b", True) else 1.0
        elif self.way == "two pairs with nothing":
            gain = 2.0 if (None, x > 1.0) == (None, True) else 1.0
        elif self.way == "two lists that differ":
            gain = 2.0 if ["b", x > 1.0] != ["c", True] else 1.0
        else:
            gain = 2.0 if "b" in ("b", x) else 1.0
        self.rate.value = -gain * x

    @property
    def dynamics(self):
        return [(self.x, self.rate)]


@pytest.mark.parametrize("way", ["two pairs", "two pairs with nothing", "two lists that differ", "among"])
def test_known_texts_beside_values_of_the_solve_are_compared_as_python_compares_them(way):
    """Two equal texts at one place of two tuples were taken for unequal, as a number and a text are:
    the answer was that of Python only while the value beside them made it so."""
    pytest.importorskip("llvmlite")

    def run(compiled):
        before = runtime.COMPILED
        runtime.COMPILED = compiled
        try:
            network = Network("Beside")
            x = State(2.0)
            Beside("Beside", network, x, way)
            network.track("x", x)
            solver = Transient(network)
            result = solver.solve(dt=0.01, t_final=1.0, verbose=False, history="tracked")
            return np.asarray(result["tracked"]["x"]["values"], dtype=float), python_notes(solver._cache())
        finally:
            runtime.COMPILED = before

    series, notes = run(True)
    python, _ = run(False)
    assert np.array_equal(series, python)
    assert notes == []
    if way in ("two pairs", "two pairs with nothing"):
        # The rate changes where x falls below 1: the answer is not the same at every step.
        assert 2.0 / 1.02 ** 100 < series[-1] < 2.0 / 1.01 ** 100


class Guarded(Component):
    """One side of each expression raises whenever it is reached, and is never reached."""

    def __init__(self, name: str, network: Network, x: State, way: str, rate: State = None):
        self.setup()
        self.way = way

    def evaluate_states(self):
        x = self.x.value
        if self.way == "a conditional expression":
            gain = boom() if x > 10.0 else 1.0
        elif self.way == "or":
            gain = 1.0 if (x < 10.0 or boom()) else 2.0
        elif self.way == "and":
            gain = 2.0 if (x > 10.0 and boom()) else 1.0
        else:
            gain = 2.0 if 20.0 < x < boom() else 1.0
        self.rate.value = -gain * x

    @property
    def dynamics(self):
        return [(self.x, self.rate)]


@pytest.mark.parametrize("way", ["a conditional expression", "or", "and", "a comparison in a chain"])
def test_the_side_that_does_not_raise_is_compiled(way):
    """It was left without code, as a place the code could never get to, and the code got there."""
    pytest.importorskip("llvmlite")
    network = Network("Guarded")
    x = State(2.0)
    Guarded("Guarded", network, x, way)
    solver = Transient(network)
    start = network.snapshot()
    for _ in range(2):
        network.restore(start)
        solver.solve(dt=0.01, t_final=1.0, verbose=False)
        assert x.value == pytest.approx(2.0 / 1.01 ** 100, rel=1e-12)
    assert python_notes(solver._cache()) == []


# ---- The value itself ---------------------------------------------------------------------------------------

def test_a_chosen_value_is_not_taken_for_a_value_of_python():
    pytest.importorskip("llvmlite")
    from fullflow.Engine.compiler.emit import Chosen, Unsupported, merge_plan, nameable, same_options

    chosen = Chosen(None, ("a", "b"))
    for use in (lambda: chosen == "a", lambda: chosen != "a", lambda: hash(chosen), lambda: bool(chosen),
                lambda: len(chosen), lambda: list(chosen), lambda: "a" in chosen, lambda: chosen[0],
                lambda: str(chosen), lambda: f"{chosen}", lambda: chosen + "x", lambda: {chosen: 1},
                lambda: chosen in ("a", "b"), lambda: float(chosen), lambda: chosen < "b"):
        with pytest.raises(Unsupported):
            use()
    assert merge_plan(["a", "b"]).options == ("a", "b")
    assert merge_plan(["a", "a"]).kind == "same"
    assert merge_plan(["a", None, "a", Kind.FAST]).options == ("a", None, Kind.FAST)
    # An equal value of another type is another value to Python.
    assert merge_plan([1, "a", 1.0, True]).options == (1, "a", 1.0, True)
    assert merge_plan([chosen, "c"]).options == ("a", "b", "c")
    assert merge_plan([1, 2.0]).kind == "scalar"
    assert merge_plan(["a", object()]).kind == "unbound"
    assert merge_plan(["a", np.float64(1.0)]).kind == "unbound"
    # Zero with another sign is another value, and so is another object that is not a number.
    other = float("nan")
    assert merge_plan(["a", 0.0, -0.0, math.nan, other, math.nan]).options[1:] == (0.0, -0.0, math.nan, other)
    assert [math.copysign(1.0, option) for option in merge_plan(["a", 0.0, -0.0]).options[1:]] == [1.0, -1.0]
    assert nameable("a") and nameable(None) and nameable(Kind.SLOW) and not nameable(("a",)) and not nameable([])
    assert same_options((1, "a"), (1, "a")) and not same_options((1,), (True,)) and not same_options((1,), (1.0,))


def test_a_lambda_is_found_by_what_its_body_holds():
    """A body that is a conditional expression has no instruction of its own on some versions of Python."""
    pytest.importorskip("llvmlite")
    import ast

    from fullflow.Engine.compiler.reader import function_tree

    pair = [lambda x: x + 1.0 if x > 0.0 else 2.0, lambda: (lambda y: y * 2.0 if y else 3.0)]
    first = function_tree(pair[0])
    assert isinstance(first.body, ast.IfExp) and [argument.arg for argument in first.args.args] == ["x"]
    outer = function_tree(pair[1])
    assert isinstance(outer.body, ast.Lambda)
    inner = function_tree(pair[1]())
    assert inner is outer.body and isinstance(inner.body, ast.IfExp)
