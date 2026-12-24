"""What reading a model left behind is kept, and a model of the same make starts from it.

Reading a model to make its code is most of what a first solve takes. What
the read left behind is kept in the folder of compiled code, under the make
of the model. A model of the same make, in this run or a later one, takes it
up without being read, once everything the code assumes was seen to hold for
it. Where anything is not as it was, the model is read, and gives what it
gives with nothing kept.
"""

import collections
import math
import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest

pytest.importorskip("llvmlite")

from fullflow import Component, Network, Sequence, State, StateArray, Transient
from fullflow.Engine.compiler import cache, image
from fullflow.Engine.compiler import program as compiler

SCALE = 2.0
LAW = math.cos


def shape(x):
    return x * x


class Settings:
    def __init__(self, gain):
        self.gain = gain


class OtherSettings(Settings):
    pass


class Cell(Component):
    """A level that falls at a rate worked out from what the component holds and what its module names."""

    def __init__(self, name, network, level, drive, pull=None, rate=None):
        self.gain = 0.7
        self.weights = [1.0, 2.0]
        self.grid = np.linspace(0.0, 4.0, 9)
        self.table = np.sqrt(np.linspace(0.0, 4.0, 9))
        self.settings = Settings(0.25)
        self.law = None
        self.setup()

    def evaluate_states(self):
        x = self.level.value
        pull = self.gain * shape(x) * SCALE + self.weights[0] * x + self.weights[1]
        pull += float(np.interp(x, self.grid, self.table)) + self.settings.gain * LAW(x)
        if self.law is not None:
            pull += self.law(x)
        self.pull.value = pull
        self.rate.value = self.drive.value - pull

    @property
    def dynamics(self):
        return [(self.level, self.rate)]


def cell(law=None, drive=None, level=None, tracked=("level", "pull"), slope=False):
    network = Network("Cell")
    level = State(1.5) if level is None else level
    part = Cell("Cell", network, level=level, drive=State(3.0) if drive is None else drive)
    part.law = law
    for name in tracked:
        network.track(name, getattr(part, name))
    if slope:
        # The rate of a formula, which only what is kept at each step reads.
        network.track("slope", (2.0 * level).derivative)
    return network, part


class Drift(Component):
    """Three positions under one equation."""

    def __init__(self, name, network, position: StateArray[3], rate: StateArray[3], gain):
        self.setup()

    def evaluate_states(self):
        self.rate.value = -self.gain.value * self.position.value

    @property
    def dynamics(self):
        return [(self.position, self.rate)]


def drift():
    network = Network("Drift")
    part = Drift("Drift", network, position=[1.0, 2.0, 3.0], rate=[0.0, 0.0, 0.0], gain=State(0.5))
    network.track("position", part.position)
    return network, part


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


def vent(t, rise):
    return min(max(0.01 * rise, 0.0), 0.2)


def bottle():
    """A valve that switches where it is found to, and a vent that follows the rate of a formula."""
    network = Network("Bottle")
    pressure, opening, leak, venting = State(1.0), State(1.0), State(0.1), State(0.0)
    Sequence("Valve", network, target=opening, inputs=[pressure, opening], function=valve, event=True)
    part = Bottle("Bottle", network, pressure=pressure, opening=opening, leak=leak, vent=venting)
    rise = (2.0 * pressure).derivative
    Sequence("Vent", network, target=venting, inputs=[rise], function=vent, continuous=True)
    network.track("pressure", pressure)
    network.track("rise", rise)
    return network, part


MODELS = {"plain attributes": cell, "a group of States": drift, "switches and a rate": bottle}


@pytest.fixture(autouse=True)
def a_folder_of_its_own(tmp_path):
    """Each test starts with nothing kept."""
    before = cache.FOLDER
    cache.FOLDER = tmp_path / "kept"
    yield cache.FOLDER
    cache.FOLDER = before


def solve(network):
    solver = Transient(network)
    result = solver.solve(dt=0.02, t_final=1.0, history="tracked")
    entry = solver._cache().__dict__.get("_compiled_transient")
    assert entry is not None, getattr(solver, "_compiled_reason", "no code")
    values = {name: np.asarray(track["values"], dtype=float) for name, track in result["tracked"].items()}
    return entry[1], values


def same(a, b):
    return a.keys() == b.keys() and all(np.array_equal(a[name], b[name]) for name in a)


def read(make, *arguments, **named):
    """What a model gives where nothing is kept or taken."""
    before = image.ENABLED
    image.ENABLED = False
    try:
        compiled, values = solve(make(*arguments, **named)[0])
    finally:
        image.ENABLED = before
    assert compiled.image is None
    return values


def text_of_a_read(network):
    """The program text that reading the rows of ``network`` gives, with nothing kept or taken."""
    texts = []
    real = compiler.CompiledTransient._finish

    def finish(self, module, code, context, kept=None, kind="entry"):
        function = real(self, module, code, context, kept, kind)
        texts.append(self._text)
        return function

    before = image.ENABLED
    image.ENABLED = False
    compiler.CompiledTransient._finish = finish
    try:
        solve(network)
    finally:
        compiler.CompiledTransient._finish = real
        image.ENABLED = before
    return texts[0]


def entries(compiled):
    """What became of each entry of the step loop that was asked for: taken, kept or read."""
    return [status for _, status, _ in compiled.entry_images]


@pytest.mark.parametrize("kind", list(MODELS))
def test_a_model_of_the_same_make_takes_what_was_kept(kind):
    make = MODELS[kind]
    first, values = solve(make()[0])
    assert first.image[0] == "kept", first.image
    assert entries(first) and set(entries(first)) == {"kept"}, first.entry_images
    again, values_again = solve(make()[0])
    assert again.image == ("taken", first.image[1])
    # The entries of the step loop with the rows: nothing of the model was read.
    assert entries(again) == ["taken"] * len(entries(first)), again.entry_images
    assert same(values, values_again)
    assert same(values, read(make))


def test_what_a_solve_keeps_at_each_step_decides_which_entries_are_taken():
    first, _ = solve(cell()[0])
    other, values = solve(cell(tracked=("level",))[0])
    # The rows are the same model. What follows another choice of tracked values is read, and kept beside.
    assert other.image[0] == "taken"
    assert "taken" in entries(other) and "kept" in entries(other) and "read" not in entries(other)
    assert same(values, read(cell, tracked=("level",)))
    third, values_again = solve(cell(tracked=("level",))[0])
    assert set(entries(third)) == {"taken"} and same(values, values_again)
    # And the first choice still finds what it kept.
    fourth, _ = solve(cell()[0])
    assert set(entries(fourth)) == {"taken"}


def test_a_rate_that_is_tracked_after_the_rows_were_kept_is_reached():
    solve(cell()[0])
    with_rate, values = solve(cell(slope=True)[0])
    assert with_rate.image[0] == "taken"
    assert "kept" in entries(with_rate) and "read" not in entries(with_rate), with_rate.entry_images
    assert same(values, read(cell, slope=True))
    again, values_again = solve(cell(slope=True)[0])
    assert set(entries(again)) == {"taken"} and same(values, values_again)


class Geared(Component):
    """A level that falls at a rate set by two States the component holds in a list, which have no name."""

    def __init__(self, name, network, level, rate=None):
        self.gears = [State(0.5), State(2.0)]
        self.setup()

    def evaluate_states(self):
        self.rate.value = -(self.gears[0].value + self.gears[1].value) * self.level.value

    @property
    def dynamics(self):
        return [(self.level, self.rate)]


def geared(which):
    network = Network("Geared")
    part = Geared("Geared", network, level=State(1.0))
    network.track("level", part.level)
    network.track("gear", part.gears[which])
    return network, part


def test_an_entry_given_another_state_of_the_model_is_read():
    """Two States without a name look the same from outside: which of them a solve tracks is compared."""
    first, before = solve(geared(0)[0])
    assert set(entries(first)) == {"kept"}
    other, values = solve(geared(1)[0])
    assert other.image[0] == "taken" and "read" not in entries(other)
    assert ("record_all", "kept", "other arguments") in other.entry_images
    assert same(values, read(geared, 1)) and not same(values, before)
    assert values["gear"][-1] == 2.0 and before["gear"][-1] == 0.5


@pytest.mark.parametrize("name", ["a number", "a number in a table", "a function where there was none"])
def test_the_entries_of_a_model_that_holds_something_else_are_its_own(name):
    change = CHANGES[name]
    solve(cell()[0])
    other, values = solve(changed(change)[0])
    assert other.image[0] != "taken" and "taken" not in entries(other)
    again, values_again = solve(changed(change)[0])
    assert again.image[0] == "taken" and set(entries(again)) == {"taken"}
    assert same(values, values_again) and same(values, read(changed, change))


@pytest.mark.parametrize("kind", list(MODELS))
def test_what_is_taken_is_what_a_read_gives(kind):
    make = MODELS[kind]
    first, _ = solve(make()[0])
    taken, _ = solve(make()[0])
    assert taken.image[0] == "taken"
    kept = image.unpack(cache.load(taken.image[1]))
    assert kept is not None and kept[1] == text_of_a_read(make()[0])


def test_other_numbers_in_states_take_what_was_kept():
    first, _ = solve(cell()[0])
    again, values = solve(cell(drive=State(4.5), level=State(0.5))[0])
    assert again.image[0] == "taken"
    assert same(values, read(cell, drive=State(4.5), level=State(0.5)))
    assert not same(values, read(cell))


def a_number(part):
    part.gain = 0.9


def a_number_in_a_list(part):
    part.weights[1] = 2.5


def another_list(part):
    part.weights = [1.5, 2.0, 3.0]


def a_number_in_a_table(part):
    part.table[3] = 1.5


def a_table_of_another_length(part):
    part.grid = np.linspace(0.0, 4.0, 5)
    part.table = np.sqrt(part.grid)


def a_number_of_an_object(part):
    part.settings.gain = 0.5


def an_object_of_another_class(part):
    part.settings = OtherSettings(0.25)


def a_function(part):
    part.law = lambda x: 0.1 * x


def a_kind_of_number(part):
    part.gain = 1


CHANGES = {
    "a number": a_number, "a number in a list": a_number_in_a_list, "another list": another_list,
    "a number in a table": a_number_in_a_table, "a table of another length": a_table_of_another_length,
    "a number of an object": a_number_of_an_object, "an object of another class": an_object_of_another_class,
    "a function where there was none": a_function, "a whole number for a fraction": a_kind_of_number,
}


def changed(change):
    network, part = cell()
    change(part)
    return network, part


@pytest.mark.parametrize("name", list(CHANGES))
def test_a_model_that_holds_something_else_is_read(name):
    change = CHANGES[name]
    first, before = solve(cell()[0])
    assert first.image[0] == "kept"
    other, values = solve(changed(change)[0])
    assert other.image[0] != "taken", other.image
    assert same(values, read(changed, change))
    if name != "an object of another class":
        assert not same(values, before), "the change must change the answer"
    # What the read of the changed model left is what is kept now.
    third, values_again = solve(changed(change)[0])
    assert third.image[0] == "taken" and same(values, values_again)
    # And the model as it was first is read again in its turn.
    fourth, values_before = solve(cell()[0])
    assert fourth.image[0] != "taken" and same(values_before, before)


def test_a_function_given_with_other_code_is_read():
    first, before = solve(cell(law=lambda x: 0.1 * x)[0])
    assert first.image[0] == "kept"
    same_again, values = solve(cell(law=lambda x: 0.1 * x)[0])
    assert same_again.image[0] == "taken" and same(values, before)
    other, values = solve(cell(law=lambda x: 0.2 * x)[0])
    assert other.image[0] != "taken"
    assert same(values, read(cell, law=lambda x: 0.2 * x)) and not same(values, before)


def test_a_number_of_the_module_that_changed_is_read(monkeypatch):
    first, before = solve(cell()[0])
    monkeypatch.setattr(sys.modules[__name__], "SCALE", 3.0)
    other, values = solve(cell()[0])
    assert other.image[0] != "taken"
    assert same(values, read(cell)) and not same(values, before)


def test_a_built_in_function_under_a_name_that_changed_is_read(monkeypatch):
    first, before = solve(cell()[0])
    monkeypatch.setattr(sys.modules[__name__], "LAW", math.sin)
    other, values = solve(cell()[0])
    assert other.image[0] != "taken"
    assert same(values, read(cell)) and not same(values, before)


def test_a_helper_written_again_is_read(monkeypatch):
    first, before = solve(cell()[0])

    def shape(x):
        return x * x * x

    monkeypatch.setattr(sys.modules[__name__], "shape", shape)
    other, values = solve(cell()[0])
    assert other.image[0] != "taken"
    assert same(values, read(cell)) and not same(values, before)


def test_a_method_written_again_is_read(monkeypatch):
    first, before = solve(cell()[0])

    def evaluate_states(self):
        self.pull.value = 0.5 * self.level.value
        self.rate.value = self.drive.value - self.pull.value

    monkeypatch.setattr(Cell, "evaluate_states", evaluate_states)
    other, values = solve(cell()[0])
    assert other.image[0] != "taken"
    assert same(values, read(cell)) and not same(values, before)


class Pair(Component):
    """Two inputs, which a model may give as one State or as two."""

    def __init__(self, name, network, x, a, b, x_dot=None):
        self.setup()

    def evaluate_states(self):
        self.x_dot.value = self.a.value - 0.5 * self.b.value * self.x.value

    @property
    def dynamics(self):
        return [(self.x, self.x_dot)]


def pair(shared):
    network = Network("Pair")
    a = State(2.0)
    b = a if shared else State(2.0)
    part = Pair("Pair", network, x=State(1.0), a=a, b=b)
    # A controller moves ``a`` alone: the answer tells whether the two inputs are one State.
    Sequence("Ramp", network, target=a, inputs=[], function=lambda t: 2.0 + t, continuous=True)
    network.track("x", part.x)
    return network, part


@pytest.mark.parametrize("first", [True, False], ids=["one State, then two", "two States, then one"])
def test_two_inputs_that_are_one_state_are_not_taken_for_two(first):
    kept, before = solve(pair(first)[0])
    assert kept.image[0] == "kept"
    other, values = solve(pair(not first)[0])
    assert other.image[0] != "taken", other.image
    assert same(values, read(pair, not first)) and not same(values, before)


def test_nothing_is_kept_where_the_switch_is_off(monkeypatch):
    monkeypatch.setattr(image, "ENABLED", False)
    first, values = solve(cell()[0])
    again, values_again = solve(cell()[0])
    assert first.image is None and again.image is None and same(values, values_again)


@pytest.mark.parametrize("damage", ["cut short", "other bytes", "empty"])
def test_a_damaged_file_is_read_past(damage, a_folder_of_its_own):
    first, before = solve(cell()[0])
    assert first.image[0] == "kept"
    path = cache.folder() / first.image[1][:2] / first.image[1]
    data = path.read_bytes()
    if damage == "cut short":
        path.write_bytes(data[: len(data) // 2])
    elif damage == "other bytes":
        path.write_bytes(data[:64] + bytes(255 - byte for byte in data[64:]))
    else:
        path.write_bytes(b"")
    again, values = solve(cell()[0])
    assert again.image[0] == "kept" and same(values, before)
    third, values = solve(cell()[0])
    assert third.image[0] == "taken" and same(values, before)


def test_what_another_form_kept_is_not_taken(monkeypatch):
    first, before = solve(cell()[0])
    monkeypatch.setattr(image, "VERSION", image.VERSION + 1)
    again, values = solve(cell()[0])
    assert again.image[0] == "kept" and again.image[1] != first.image[1] and same(values, before)


SCRIPT = '''
import sys

import numpy as np

from fullflow import Component, Network, State, StateArray, Transient
from fullflow.Engine import runtime

runtime.EAGER = True
GAIN = {gain}


class Drift(Component):
    def __init__(self, name, network, position: StateArray[3], rate: StateArray[3], level, level_dot=None):
        self.weights = {weights}
        self.setup()

    def evaluate_states(self):
        self.rate.value = -GAIN * self.position.value
        self.level_dot.value = self.weights[0] - self.weights[1] * self.level.value{extra}

    @property
    def dynamics(self):
        return [(self.position, self.rate), (self.level, self.level_dot)]


network = Network("Drift")
part = Drift("Drift", network, position=[1.0, 2.0, 3.0], rate=[0.0, 0.0, 0.0], level=State(float(sys.argv[1])))
network.track("position", part.position)
network.track("level", part.level)
solver = Transient(network)
result = solver.solve(dt=0.02, t_final=1.0, history="tracked")
compiled = solver._cache()._compiled_transient[1]
print(" ".join(sorted(set(status for _, status, _ in compiled.entry_images))) or "none")
print(compiled.image[0] if compiled.image else "read")
print(" ".join(float(x).hex() for name in ("position", "level")
               for x in np.ravel(np.asarray(result["tracked"][name]["values"], dtype=float)[-1])))
'''


def run(folder, text, level="1.0", seed="0", images=True):
    """One run of a script in ``folder``: what became of the kept rows, and the numbers at the end."""
    path = folder / "model.py"
    path.write_text(text)
    environment = dict(os.environ, PYTHONHASHSEED=seed, PYTHONDONTWRITEBYTECODE="1")
    source = os.path.dirname(os.path.dirname(os.path.abspath(sys.modules["fullflow"].__file__)))
    environment["PYTHONPATH"] = os.pathsep.join(filter(None, [source, os.environ.get("PYTHONPATH")]))
    command = [sys.executable, str(path), level]
    if not images:
        command = [sys.executable, "-c", textwrap.dedent(f"""
            import runpy, sys
            from fullflow.Engine.compiler import image
            image.ENABLED = False
            sys.argv = [{str(path)!r}, {level!r}]
            runpy.run_path({str(path)!r}, run_name="__main__")
        """)]
    done = subprocess.run(command, cwd=folder, env=environment, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr[-2000:]
    lines = done.stdout.strip().splitlines()
    entries_of[0] = lines[-3]
    return lines[-2], lines[-1]


# What became of the entries of the step loop in the last ``run``.
entries_of = [None]


def script(gain="0.5", weights="[1.0, 2.0]", extra=""):
    return SCRIPT.format(gain=gain, weights=weights, extra=extra)


def test_a_later_run_of_a_script_takes_what_the_first_kept(tmp_path):
    first = run(tmp_path, script(), seed="1")
    assert entries_of[0] == "kept"
    again = run(tmp_path, script(), seed="2")
    assert entries_of[0] == "taken"
    third = run(tmp_path, script(), seed="3")
    assert (first[0], again[0], third[0]) == ("kept", "taken", "taken") and entries_of[0] == "taken"
    assert first[1] == again[1] == third[1]
    # Another number in a State is the same code, and another answer.
    other = run(tmp_path, script(), level="2.0", seed="4")
    assert other[0] == "taken" and other[1] != first[1]


@pytest.mark.parametrize("edit", [dict(gain="0.75"), dict(weights="[1.0, 3.0]"), dict(weights="(1.0, 2.0)"),
                                  dict(extra=" + 0.25")],
                         ids=["a number of the module", "a number in a list", "a tuple for a list", "a line of the code"])
def test_a_script_that_was_edited_between_two_runs_is_read(edit, tmp_path):
    first = run(tmp_path, script(), seed="1")
    assert first[0] == "kept"
    edited = run(tmp_path, script(**edit), seed="2")
    assert edited[0] == "kept"
    plain = tmp_path / "plain"
    plain.mkdir()
    # What the edited script gives where nothing is kept at all.
    assert edited[1] == run(plain, script(**edit), seed="3", images=False)[1]
    if edit != dict(weights="(1.0, 2.0)"):
        assert edited[1] != first[1]
    assert run(tmp_path, script(**edit), seed="4") == ("taken", edited[1]) and entries_of[0] == "taken"


# ---- What the solver finds of a model before any of its code is read -----------------------
def faster(self):
    """Another ``evaluate_states``: the one of ``Cell``, and a pull that is half as large again."""
    Cell.evaluate_states(self)
    self.rate.value = self.rate.value - 0.5 * self.pull.value


def slower(self):
    Cell.evaluate_states(self)
    self.rate.value = self.rate.value + 0.25 * self.pull.value


def twin(**body):
    """A class named ``Twin`` in this module, made from ``Cell``: two of them are two classes of one name."""
    return type("Twin", (Cell,), body)


def of_kind(kind):
    network = Network("Cell")
    part = kind("Cell", network, level=State(1.5), drive=State(3.0))
    network.track("level", part.level)
    network.track("pull", part.pull)
    return network, part


@pytest.mark.parametrize("first, second", [
    (dict(), dict(evaluate_states=faster)), (dict(evaluate_states=faster), dict()),
    (dict(evaluate_states=faster), dict(evaluate_states=slower)),
], ids=["a method that hides the one of the base class", "a method that is gone again", "another function under the name"])
def test_a_class_of_the_same_name_with_another_method_is_another_make(first, second):
    """Which function a class holds under ``evaluate_states`` is found by the solver, not by the read."""
    kept, before = solve(of_kind(twin(**first))[0])
    assert kept.image[0] == "kept"
    other, values = solve(of_kind(twin(**second))[0])
    assert other.image[0] != "taken", other.image
    assert same(values, read(of_kind, twin(**second))) and not same(values, before)
    # Each of the two finds what it kept, at its next turn.
    again, values_again = solve(of_kind(twin(**first))[0])
    assert again.image[0] == "taken" and same(values_again, before)


class Bus:
    """What one component leaves for another."""

    def __init__(self):
        self.total = 0.0


class Writer(Component):
    def __init__(self, name, network, x, x_dot=None):
        self.setup()

    def evaluate_states(self):
        if self.x.value > 1.5:
            self.bus.total = 2.0 * self.x.value
        self.x_dot.value = 1.0

    @property
    def dynamics(self):
        return [(self.x, self.x_dot)]


class Reader(Component):
    def __init__(self, name, network, y, y_dot=None):
        self.setup()

    def evaluate_states(self):
        self.y_dot.value = -(0.1 + self.bus.total) * self.y.value

    @property
    def dynamics(self):
        return [(self.y, self.y_dot)]


def bus(shared):
    network = Network("Bus")
    writer = Writer("W", network, x=State(1.0))
    reader = Reader("R", network, y=State(1.0))
    writer.bus = Bus()
    reader.bus = writer.bus if shared else Bus()
    network.track("x", writer.x)
    network.track("y", reader.y)
    return network, reader


@pytest.mark.parametrize("shared", [True, False], ids=["one object, then one each", "one each, then one object"])
def test_an_object_two_components_share_is_not_taken_for_two_that_are_equal(shared):
    kept, before = solve(bus(shared)[0])
    assert kept.image[0] == "kept"
    other, values = solve(bus(not shared)[0])
    assert other.image[0] != "taken", other.image
    assert same(values, read(bus, not shared)) and not same(values, before)


class Regime:
    pass


LAMINAR = Regime()
TURBULENT = Regime()


class Flowing(Component):
    """Falls at a rate that depends on which of two objects its regime is, once the level is below 1.2."""

    def __init__(self, name, network, level, rate=None):
        self.k = 1.0
        self.setup()

    def evaluate_states(self):
        r = 0.5 * self.k
        if self.level.value < 1.2:
            if self.regime is LAMINAR:
                r = 0.7 * self.k
        self.rate.value = -r * self.level.value

    @property
    def dynamics(self):
        return [(self.level, self.rate)]


def flowing(regime, k=1.0):
    network = Network("Flowing")
    part = Flowing("Flowing", network, level=State(1.5))
    part.regime, part.k = regime, k
    network.track("level", part.level)
    return network, part


def test_an_object_that_code_tells_by_which_object_it_is_stays_told_so():
    """Also where the read that is kept was not the first of its process to tell the two apart."""
    solve(flowing(LAMINAR)[0])
    kept, before = solve(flowing(LAMINAR, 1.1)[0])
    assert kept.image[0] == "kept"
    other, values = solve(flowing(TURBULENT, 1.1)[0])
    assert other.image[0] != "taken", other.image
    assert same(values, read(flowing, TURBULENT, 1.1)) and not same(values, before)


class Ordered(Component):
    """Goes through a set it holds: the order of the set decides what comes out."""

    def __init__(self, name, network, level, rate=None):
        self.kinds = {0, 8}
        self.setup()

    def evaluate_states(self):
        total = 0.0
        for kind in self.kinds:
            total = 0.5 * total + kind
        self.rate.value = -0.01 * total * self.level.value

    @property
    def dynamics(self):
        return [(self.level, self.rate)]


def ordered(first, second):
    network = Network("Ordered")
    part = Ordered("Ordered", network, level=State(1.0))
    part.kinds = set()
    part.kinds.add(first)
    part.kinds.add(second)
    network.track("level", part.level)
    return network, part


def test_a_set_counts_in_the_order_it_goes_through_its_items():
    assert list(ordered(0, 8)[1].kinds) != list(ordered(8, 0)[1].kinds), "two sets of the same items in two orders"
    kept, before = solve(ordered(0, 8)[0])
    assert kept.image[0] == "kept"
    other, values = solve(ordered(8, 0)[0])
    assert other.image[0] != "taken", other.image
    assert same(values, read(ordered, 8, 0)) and not same(values, before)


def test_a_set_put_in_the_place_of_one_in_another_order_is_read_again():
    """Within one process too: the two sets are equal, and the code goes through them in two orders."""
    network, part = ordered(0, 8)
    solver = Transient(network)
    start = network.snapshot()
    first = solver.solve(dt=0.02, t_final=1.0, history="tracked")["tracked"]["level"]["values"][-1]
    network.restore(start)
    other = set()
    other.add(8)
    other.add(0)
    part.kinds = other
    second = solver.solve(dt=0.02, t_final=1.0, history="tracked")["tracked"]["level"]["values"][-1]
    expected = read(ordered, 8, 0)["level"][-1]
    assert second == expected and second != first


class Zone:
    def __init__(self):
        self.gain = 0.3


class Zoned(Component):
    """Reads the zone of its name from a dictionary that makes a zone for any name it is asked for."""

    def __init__(self, name, network, level, rate=None):
        self.zones = collections.defaultdict(Zone)
        self.zone = "a"
        self.setup()

    def evaluate_states(self):
        self.rate.value = -self.zones[self.zone].gain * self.level.value

    @property
    def dynamics(self):
        return [(self.level, self.rate)]


def zoned(name, made=()):
    network = Network("Zoned")
    part = Zoned("Zoned", network, level=State(1.0))
    part.zone = name
    for other in made:
        part.zones[other].gain = 0.6
    network.track("level", part.level)
    return network, part


def test_taking_what_was_kept_makes_nothing_in_the_model():
    kept, before = solve(zoned("a", made=("a",))[0])
    assert kept.image[0] == "kept"
    network, part = zoned("b", made=("b",))
    other, values = solve(network)
    # No zone "a" was made in this model by looking for the one the kept model had.
    assert sorted(part.zones) == ["b"]
    assert same(values, read(zoned, "b", made=("b",)))


class Tagged(Component):
    """Works with the number that one of its objects has in this process."""

    def __init__(self, name, network, level, rate=None):
        self.marker = object()
        self.setup()

    def evaluate_states(self):
        self.rate.value = -(0.5 + 1e-18 * id(self.marker)) * self.level.value

    @property
    def dynamics(self):
        return [(self.level, self.rate)]


def tagged():
    network = Network("Tagged")
    part = Tagged("Tagged", network, level=State(1.0))
    network.track("level", part.level)
    return network, part


def test_code_that_works_with_the_number_of_an_object_is_not_kept():
    first, _ = solve(tagged()[0])
    assert first.image[0] == "read" and "number an object has" in first.image[1], first.image
    again, _ = solve(tagged()[0])
    assert again.image[0] == "read"
