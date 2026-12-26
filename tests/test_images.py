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
    """Each test starts with nothing kept, as a process of its own would."""
    before = cache.FOLDER
    cache.FOLDER = tmp_path / "kept"
    image._missed.clear()
    yield cache.FOLDER
    cache.FOLDER = before
    image._missed.clear()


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

    def finish(self, module, code, context, kind="entry"):
        function = real(self, module, code, context, kind)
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
    # What the read of the changed model left is kept beside what the first one left.
    third, values_again = solve(changed(change)[0])
    assert third.image[0] == "taken" and same(values, values_again)
    # And the model as it was first still finds its own.
    fourth, values_before = solve(cell()[0])
    assert fourth.image == ("taken", first.image[1]) and same(values_before, before)
    assert third.image[1] != first.image[1]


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


def gain(value):
    def change(part):
        part.gain = value
    return change


def test_models_of_one_make_that_hold_other_values_each_find_their_own():
    """A script that builds a nominal case and others, in whatever order, finds each of them again."""
    gains = [0.7, 0.9, 1.1, 1.3, 1.5]
    kept = []
    for value in gains:
        image._missed.clear()
        compiled, _ = solve(changed(gain(value))[0])
        assert compiled.image[0] == "kept", compiled.image
        kept.append(compiled.image[1])
    assert len(set(kept)) == len(gains)
    for value, name in list(zip(gains, kept))[::-1] + list(zip(gains, kept)):
        compiled, values = solve(changed(gain(value))[0])
        assert compiled.image == ("taken", name) and set(entries(compiled)) == {"taken"}
        assert same(values, read(changed, gain(value)))
    # What tells them apart may be two things.
    both = lambda part: (gain(0.9)(part), part.weights.__setitem__(1, 5.0))  # noqa: E731
    first, values = solve(changed(both)[0])
    assert first.image[0] == "kept" and first.image[1] not in kept
    again, _ = solve(changed(both)[0])
    assert again.image == ("taken", first.image[1]) and same(values, read(changed, both))
    for value, name in zip(gains, kept):
        compiled, _ = solve(changed(gain(value))[0])
        assert compiled.image == ("taken", name)


def test_a_study_that_builds_a_model_with_other_numbers_for_each_sample_is_left_alone():
    """Neither kept for each sample nor looked up for each: after a few in a row that none of the kept ones fit."""
    statuses = []
    for sample in range(14):
        compiled, values = solve(changed(gain(0.7 + 0.01 * sample))[0])
        statuses.append(compiled.image)
        assert same(values, read(changed, gain(0.7 + 0.01 * sample)))
    assert [status[0] for status in statuses[:1 + image._IN_A_ROW]] == ["kept"] * (1 + image._IN_A_ROW)
    assert all(status[0] == "read" for status in statuses[1 + image._IN_A_ROW:]), statuses
    assert "hold other values each" in statuses[-1][1]
    files = [path for path in cache.FOLDER.rglob("*") if path.is_file() and path.parent.name != "notes"]
    # Once a sample is one that was kept, the models of the make are looked up again.
    compiled, _ = solve(changed(gain(0.7))[0])
    assert compiled.image[0] == "read"
    image._missed.clear()
    compiled, _ = solve(changed(gain(0.7 + 0.01 * image._IN_A_ROW))[0])
    assert compiled.image[0] == "taken"
    assert files == [path for path in cache.FOLDER.rglob("*") if path.is_file() and path.parent.name != "notes"]


def test_the_processes_of_a_folder_keep_a_few_models_of_one_make_an_hour(monkeypatch):
    """A study that starts a process for each sample, each with other numbers."""
    import time

    kept = 0
    for sample in range(image._AN_HOUR + 6):
        # Each as a process of its own.
        image._missed.clear()
        compiled, _ = solve(changed(gain(0.7 + 0.01 * sample))[0])
        kept += compiled.image[0] == "kept"
    assert kept == 1 + image._AN_HOUR
    assert "kept of late" in compiled.image[1]
    # An hour on, one is kept again.
    real = time.time
    monkeypatch.setattr(time, "time", lambda: real() + image._HOUR + 1.0)
    image._missed.clear()
    compiled, _ = solve(changed(gain(2.0))[0])
    assert compiled.image[0] == "kept"


SAME_NAMES = """
    import os
    import sys

    from fullflow import Component, Network, State, Transient
    from fullflow.Engine import runtime
    from fullflow.Engine.compiler import cache

    runtime.EAGER = True
    cache.FOLDER = sys.argv[1]
    KINDS = {"a": 1.0, "b": 2.0, "c": 3.0}


    class Cell(Component):
        def __init__(self, name, network, level, drive, rate=None):
            self.gain = 0.7
            self.kinds = ["b", "a", "c"]
            self.shares = {"b": 0.5, "a": 0.25}
            self.setup()

        def evaluate_states(self):
            pull = sum(KINDS[kind] * self.shares.get(kind, 1.0) for kind in self.kinds) * self.gain
            self.rate.value = self.drive.value - pull * self.level.value

        @property
        def dynamics(self):
            return [(self.level, self.rate - abs(self.drive - self.level).sqrt() * 0.1)]


    # Objects lie elsewhere in memory in every process.
    elsewhere = [bytearray(int(sys.argv[2]) * 37 + size % 211) for size in range(int(sys.argv[2]) * 700)]
    network = Network("Cells")
    drive = State(3.0)
    for number in range(4):
        elsewhere.extend(object() for _ in range(int(sys.argv[2]) * 13))
        part = Cell(f"Cell {number}", network, level=State(1.5 + number), drive=drive)
        drive = part.level
    network.track("level", part.level)
    solver = Transient(network)
    solver.solve(dt=0.02, t_final=1.0, history="tracked")
    assert solver._cache().__dict__["_compiled_transient"][1].image[0] == "kept"
    names = sorted(name for _, _, files in os.walk(sys.argv[1]) for name in files if len(name) == 64)
    print(" ".join(names))
"""


def test_a_model_is_kept_under_the_same_names_by_every_process(tmp_path):
    """What is written of a model is the same whatever order a process goes through its sets in."""
    script = tmp_path / "names.py"
    script.write_text(textwrap.dedent(SAME_NAMES))
    found = []
    for seed in ("1", "2", "3"):
        environment = dict(os.environ, PYTHONHASHSEED=seed, PYTHONDONTWRITEBYTECODE="1")
        done = subprocess.run([sys.executable, str(script), str(tmp_path / f"kept{seed}"), seed],
                              capture_output=True, text=True, env=environment, cwd=tmp_path, timeout=300)
        assert done.returncode == 0, done.stderr[-2000:]
        found.append(done.stdout.split())
    assert found[0] and found[0] == found[1] == found[2]


class Sorted(Component):
    """A table of what each kind of value is worth, with a kind that Python has no built-in name for."""

    WORTH = {float: 1.0, int: 2.0, type(None): 0.0}

    def __init__(self, name, network, level, rate=None):
        self.given = None
        self.setup()

    def evaluate_states(self):
        self.rate.value = -(self.WORTH[type(self.given)] + self.WORTH[float]) * self.level.value

    @property
    def dynamics(self):
        return [(self.level, self.rate)]


def test_a_kind_of_value_that_python_has_no_built_in_name_for_is_found_again():
    def make():
        network = Network("Sorted")
        part = Sorted("Sorted", network, level=State(1.5))
        network.track("level", part.level)
        return network, part

    first, values = solve(make()[0])
    assert first.image[0] == "kept", first.image
    again, values_again = solve(make()[0])
    assert again.image == ("taken", first.image[1]) and same(values, values_again)
    assert same(values, read(make))


IN_WORKERS = """
    import math
    import multiprocessing
    import sys
    from concurrent.futures import ProcessPoolExecutor

    from fullflow import Component, Network, State, Transient
    from fullflow.Engine import runtime
    from fullflow.Engine.compiler import cache

    runtime.EAGER = True
    cache.FOLDER = sys.argv[1]


    class Cell(Component):
        def __init__(self, name, network, level, rate=None):
            self.setup()

        def evaluate_states(self):
            self.rate.value = -math.sqrt(self.level.value)

        @property
        def dynamics(self):
            return [(self.level, self.rate)]


    def case(start):
        network = Network("Cell")
        part = Cell("Cell", network, level=State(start))
        network.track("level", part.level)
        solver = Transient(network)
        result = solver.solve(dt=0.02, t_final=0.5, history="tracked")
        return solver._cache().__dict__["_compiled_transient"][1].image[0], result["tracked"]["level"]["values"][-1]


    if __name__ == "__main__":
        with ProcessPoolExecutor(2, mp_context=multiprocessing.get_context(sys.argv[2])) as pool:
            found = list(pool.map(case, [1.5, 2.5, 3.5, 4.5]))
        print(" ".join(f"{status}:{value!r}" for status, value in found))
"""


@pytest.mark.parametrize("method", ["spawn", "forkserver"])
def test_workers_that_run_the_script_again_take_what_was_kept_of_its_models(tmp_path, method):
    """A worker that is started anew runs the main script again, and its module holds a copy of
    the names the script's functions read."""
    import multiprocessing

    if method not in multiprocessing.get_all_start_methods():
        pytest.skip(f"no {method} here")
    script = tmp_path / "study.py"
    script.write_text(textwrap.dedent(IN_WORKERS))
    runs = []
    for _ in range(2):
        done = subprocess.run([sys.executable, str(script), str(tmp_path / "kept"), method], capture_output=True,
                              text=True, cwd=tmp_path, timeout=300,
                              env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
        assert done.returncode == 0, done.stderr[-2000:]
        runs.append([found.split(":") for found in done.stdout.split()])
    assert {status for status, _ in runs[0]} <= {"kept", "taken"} and "kept" in {status for status, _ in runs[0]}
    assert {status for status, _ in runs[1]} == {"taken"}
    assert [value for _, value in runs[0]] == [value for _, value in runs[1]]


HELD = '''
import collections
import datetime
import enum
import fractions
import sys

import numpy as np

from fullflow import Component, Network, State, Transient
from fullflow.Engine import runtime

runtime.EAGER = True
Point = collections.namedtuple("Point", "{fields}")
MARK = object()


class Color(enum.Enum):
    RED = {red}
    BLUE = 2.5


class Mode(enum.IntEnum):
    SLOW = 1
    FAST = {fast}


class Cell(Component):
    def __init__(self, name, network, level, rate=None):
        self.kind = sys.argv[2]
        self.point = Point(1.0, 2.0)
        self.color = Color.RED
        self.mode = Mode.FAST
        self.mark = {mark}
        self.day = datetime.date(2024, 1, {day})
        self.z = 1.0 + {imag}j
        self.share = fractions.Fraction(1, {parts})
        self.setup()

    def evaluate_states(self):
        r = 0.5
        if self.kind == "field":
            r += self.point.x * 0.01
        elif self.kind == "member":
            r += self.color.value * 0.01
        elif self.kind == "number":
            if self.mode == 2:
                r += 0.01
        elif self.kind == "marker":
            if self.mark is MARK:
                r += 0.01
        elif self.kind == "date":
            r += self.day.day * 0.001
        elif self.kind == "complex":
            r += self.z.imag * 0.001
        elif self.kind == "fraction":
            r += float(self.share) * 0.01
        self.rate.value = -r * self.level.value

    @property
    def dynamics(self):
        return [(self.level, self.rate)]


network = Network("Held")
part = Cell("Cell", network, level=State(float(sys.argv[1])))
network.track("level", part.level)
solver = Transient(network)
result = solver.solve(dt=0.02, t_final=1.0, history="tracked")
compiled = solver._cache()._compiled_transient[1]
print(" ".join(sorted(set(status for _, status, _ in compiled.entry_images))) or "none")
print(compiled.image[0] if compiled.image else "read")
print(float(np.asarray(result["tracked"]["level"]["values"], dtype=float)[-1]).hex())
'''


def held(**edit):
    values = dict(fields="x y", red="1.5", fast="2", mark="MARK", day="2", imag="2.0", parts="4")
    values.update(edit)
    return HELD.format(**values)


# The kind of value the code reads, and an edit of the script that gives it another.
HELD_KINDS = {
    "field": dict(fields="y x"), "member": dict(red="9.5"), "number": dict(fast="3"), "marker": dict(mark="object()"),
    "date": dict(day="7"), "complex": dict(imag="5.0"), "fraction": dict(parts="8"),
}


@pytest.mark.parametrize("kind", list(HELD_KINDS))
def test_values_of_the_standard_library_that_a_model_holds_are_kept_and_an_edit_of_one_is_seen(kind, tmp_path):
    """A field of a named tuple, members of enumerations, a marker told by ``is``, a date, a complex
    number and a fraction: taken at a later run, and read where the script gives another."""
    def once(text, images=True):
        path = tmp_path / "model.py"
        path.write_text(text)
        environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        source = os.path.dirname(os.path.dirname(os.path.abspath(sys.modules["fullflow"].__file__)))
        environment["PYTHONPATH"] = os.pathsep.join(filter(None, [source, os.environ.get("PYTHONPATH")]))
        command = [sys.executable, str(path), "1.0", kind]
        if not images:
            command = [sys.executable, "-c", textwrap.dedent(f"""
                import runpy, sys
                from fullflow.Engine.compiler import image
                image.ENABLED = False
                sys.argv = [{str(path)!r}, "1.0", {kind!r}]
                runpy.run_path({str(path)!r}, run_name="__main__")
            """)]
        done = subprocess.run(command, cwd=tmp_path, env=environment, capture_output=True, text=True, timeout=300)
        assert done.returncode == 0, done.stderr[-2000:]
        lines = done.stdout.strip().splitlines()
        return lines[-2], lines[-1]

    first = once(held())
    again = once(held())
    assert (first[0], again[0]) == ("kept", "taken") and first[1] == again[1]
    edited = once(held(**HELD_KINDS[kind]))
    assert edited[0] != "taken"
    assert edited[1] == once(held(**HELD_KINDS[kind]), images=False)[1] and edited[1] != first[1]
    # Both are kept now, each for the script that holds it.
    assert once(held(**HELD_KINDS[kind]))[0] == "taken" and once(held()) == ("taken", first[1])


MADE = '''
import enum
import sys

import numpy as np

from fullflow import Component, Network, State, Transient
from fullflow.Engine import runtime

runtime.EAGER = True
{extra}


class Base:
    scale = 1.0


class Kind{bases}:
    def __init__(self):
        self.gain = 0.5
{methods}


class Stage(enum.Enum):
{members}


class Cell(Component):
    def __init__(self, name, network, level, rate=None):
        self.kind = Kind()
        self.setup()

    def evaluate_states(self):
        r = 0.5
        if self.level.value > 2.0:
            # Asked only once the level has risen: the first step shows nothing of it.
            if isinstance(self.kind, Base):
                r += 0.25
            if self.kind:
                r += 0.125
            if self.kind == 3:
                r += 0.0625
            r += 0.01 * len(list(Stage)) + 0.001 * [stage.value for stage in Stage][0]
            r += 0.03 * max(0.5, 1.5)
        self.rate.value = 4.0 - r * self.kind.gain * self.level.value

    @property
    def dynamics(self):
        return [(self.level, self.rate)]


network = Network("Made")
part = Cell("Cell", network, level=State(float(sys.argv[1])))
network.track("level", part.level)
solver = Transient(network)
result = solver.solve(dt=0.02, t_final=1.0, history="tracked")
compiled = solver._cache()._compiled_transient[1]
print(" ".join(sorted(set(status for _, status, _ in compiled.entry_images))) or "none")
print(compiled.image[0] if compiled.image else "read")
print(float(np.asarray(result["tracked"]["level"]["values"], dtype=float)[-1]).hex())
'''


def made(**edit):
    values = dict(extra="", bases="(Base)", methods="    pass", members="    A = 1\n    B = 2")
    values.update(edit)
    return MADE.format(**values)


# An edit of the script that leaves every number and every line of the components as they were.
MADE_EDITS = {
    "a class it was made from is gone": dict(bases=""),
    "a class says whether it is true": dict(methods="    def __bool__(self):\n        return False"),
    "a class says what it equals": dict(methods="    def __eq__(self, other):\n        return True\n\n    __hash__ = None"),
    "the members of an enumeration in another order": dict(members="    B = 2\n    A = 1"),
    "one more member of an enumeration": dict(members="    A = 1\n    B = 2\n    C = 3"),
    "a name of Python's that the script defines": dict(extra="def max(*values):\n    return min(values)"),
}


@pytest.mark.parametrize("edit", list(MADE_EDITS))
def test_a_script_whose_classes_are_made_another_way_is_read(edit, tmp_path):
    """What code does with an object depends on how its class is made, where no line of the code changes."""
    first = run(tmp_path, made(), seed="1")
    again = run(tmp_path, made(), seed="2")
    assert (first[0], again[0]) == ("kept", "taken") and first[1] == again[1]
    edited = run(tmp_path, made(**MADE_EDITS[edit]), seed="3")
    assert edited[0] != "taken"
    assert edited[1] == run(tmp_path, made(**MADE_EDITS[edit]), images=False)[1] and edited[1] != first[1]


def test_what_was_kept_and_gives_other_numbers_than_python_is_dropped_and_the_model_read(monkeypatch):
    """The comparison with Python at the first step is the last word on what was kept."""
    from fullflow.Solvers.transient import operations

    first, values = solve(cell()[0])
    assert first.image[0] == "kept"
    name = first.image[1]
    real = operations.TransientStepSolve._rows_agree
    asked = []

    def refused_once(self, cache, compiled, x0):
        asked.append(compiled.image)
        if len(asked) == 1:
            return False
        return real(self, cache, compiled, x0)

    monkeypatch.setattr(operations.TransientStepSolve, "_rows_agree", refused_once)
    again, values_again = solve(cell()[0])
    # What was taken was refused: it is gone from the folder, and the model was read and kept anew.
    assert asked[0] == ("taken", name) and len(asked) == 2
    assert again.image[0] == "kept" and same(values, values_again)
    third, values_third = solve(cell()[0])
    assert third.image[0] == "taken" and same(values, values_third)
    # Code that was read from the model itself and is refused is given up, and nothing is kept of it.
    monkeypatch.setattr(operations.TransientStepSolve, "_rows_agree", lambda self, cache, compiled, x0: False)
    network = cell()[0]
    solver = Transient(network)
    result = solver.solve(dt=0.02, t_final=1.0, history="tracked")
    assert solver._cache().__dict__.get("_compiled_transient", (None, None))[1] is None
    # To what the tolerance leaves: these are Python's numbers.
    assert all(np.allclose(values[name], np.asarray(track["values"], dtype=float), rtol=1e-6)
               for name, track in result["tracked"].items())
    monkeypatch.setattr(operations.TransientStepSolve, "_rows_agree", real)
    after, _ = solve(cell()[0])
    assert after.image[0] == "kept"


# ---- The function a Lookup calls -------------------------------------------------------------

def even(temperature):
    return 5.0 + 0.0 * temperature


def stepped(temperature):
    """The same as ``even`` where a solve starts, and another value below 880."""
    return 5.0 + 0.0 * temperature if temperature > 880.0 else 7.0 + 0.0 * temperature


class Cooled(Component):
    def __init__(self, name, network, temperature, gain, rate=None):
        self.setup()

    def evaluate_states(self):
        self.rate.value = -self.gain.value * (self.temperature.value - 300.0) / 50.0

    @property
    def dynamics(self):
        return [(self.temperature, self.rate)]


def cooled(function):
    from fullflow import Lookup

    network = Network("Cooled")
    temperature = State(900.0)
    look = Lookup("Conductivity", network, function, temperature=temperature)
    Cooled("Cooled", network, temperature, look.output)
    network.track("temperature", temperature)
    return network, look


def test_a_lookup_with_another_function_is_another_model():
    """Which function a Lookup calls is part of what the code assumes: the code of one that calls
    another function was taken, wherever the two gave the same at the start of the solve."""
    first, values = solve(cooled(even)[0])
    assert first.image[0] == "kept", first.image
    other, other_values = solve(cooled(stepped)[0])
    assert other.image[0] == "kept", other.image
    assert same(other_values, read(cooled, stepped))
    assert not same(values, other_values)
    # Each finds its own again.
    again, again_values = solve(cooled(even)[0])
    assert again.image[0] == "taken" and same(again_values, values)
    again, again_values = solve(cooled(stepped)[0])
    assert again.image[0] == "taken" and same(again_values, other_values)
