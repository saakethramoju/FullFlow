"""What a model's own code changes between two solves is read as the compiled code runs.

A study changes a model before each solve. Where it changes States, the code reads
their values as it runs. Components also hold plain attributes: a number, a table,
or what they worked out once and kept. Code takes these as fixed when it is first
made. Once one of them is seen to have changed, the next code reads it as it runs,
and no code is made for it again.
"""

import numpy as np
import pytest

from fullflow import Component, Network, State, SteadyState, Transient
from fullflow.Engine import runtime


@pytest.fixture(params=["python", "compiled"])
def route(request, monkeypatch):
    if request.param == "compiled":
        pytest.importorskip("llvmlite")
    else:
        monkeypatch.setattr(runtime, "COMPILED", False)
    return request.param


@pytest.fixture(autouse=True)
def notes_of_its_own(tmp_path):
    """What a study was seen to change is kept for the next run of its script. Each test starts without."""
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


def code(solver):
    entry = solver._cache().__dict__.get("_compiled_transient")
    return entry[1] if entry is not None else None


def last(solver):
    return float(solver.solve(dt=0.01, t_final=1.0, history="tracked")["tracked"]["y"]["values"][-1])


def in_python(make, changes):
    """What a model gives in Python for each of ``changes``, each made after a restore."""
    before = runtime.COMPILED
    runtime.COMPILED = False
    try:
        network, part = make()
        solver = Transient(network)
        start = network.snapshot()
        answers = []
        for change in changes:
            network.restore(start)
            change(part)
            answers.append(last(solver))
        return answers
    finally:
        runtime.COMPILED = before


def study(make, changes, builds):
    """Solve after each of ``changes``; the answers, the solver, and how often code was made after the second solve."""
    network, part = make()
    solver = Transient(network)
    start = network.snapshot()
    answers = []
    for number, change in enumerate(changes):
        if number == 2:
            del builds[:]
        network.restore(start)
        change(part)
        answers.append(last(solver))
    return answers, solver, len(builds)


class Reads(Component):
    """dx/dt = gain, and y read from a table the component holds as a plain array."""

    def __init__(self, name, network, x, points, x_dot=None, y=None):
        self._grid = np.linspace(0.0, 1.0, int(points))
        self._table = np.sin(np.linspace(0.0, 3.0, int(points)))
        self.gain = 1.0
        self.upright = True
        self.setup()

    def evaluate_states(self):
        y = float(np.interp(0.5 + 0.4 * np.sin(self.x.value), self._grid, self._table))
        self.y.value = y if self.upright else -y
        self.x_dot.value = self.gain

    @property
    def dynamics(self):
        return [(self.x, self.x_dot)]


def reads(points=400):
    network = Network("Reads")
    part = Reads("Reads", network, x=State(0.0), points=points)
    network.track("y", part.y)
    return network, part


def nothing(part):
    pass


def gain(value):
    def change(part):
        part.gain = value
    return change


def flipped(value):
    def change(part):
        part.upright = value
    return change


def table_in_place(scale):
    def change(part):
        part._table[:] = scale * np.sin(np.linspace(0.0, 3.0, part._table.size))
    return change


def another_table(scale):
    def change(part):
        part._table = scale * np.sin(np.linspace(0.0, 3.0, part._table.size))
    return change


def test_a_table_changed_where_it_lies_makes_code_once_more_without_a_restore(builds):
    """A study that fills the table a component holds before each solve, and puts nothing back in between."""
    network, part = reads()
    solver = Transient(network)
    found = []
    for k in range(8):
        if k == 2:
            del builds[:]
        part.x.value = 0.0
        network.time.value = 0.0
        table = part._table
        part._table[:] = (1.0 + 0.1 * k) * np.sin(np.linspace(0.0, 3.0, part._table.size))
        found.append(last(solver))
        assert part._table is table
    assert builds == []
    expected = [(1.0 + 0.1 * k) * found[0] for k in range(8)]
    assert found == pytest.approx(expected, rel=1e-12)
    assert any(name == "_table" for _, name in solver._cache().__dict__["_varying_attributes"])


@pytest.mark.parametrize("changes", [
    [nothing] + [gain(1.0 + 0.1 * k) for k in range(1, 8)],
    [nothing] + [flipped(k % 2 == 0) for k in range(1, 8)],
    [nothing] + [table_in_place(1.0 + 0.1 * k) for k in range(1, 8)],
    [nothing] + [another_table(1.0 + 0.1 * k) for k in range(1, 8)],
    [nothing] + [lambda part, k=k: (gain(1.0 + 0.1 * k)(part), another_table(2.0 - 0.1 * k)(part)) for k in range(1, 8)],
], ids=["a number", "a switch", "a table changed in place", "another table", "a number and a table"])
def test_what_changes_before_each_solve_makes_code_once_more_and_never_again(changes, builds):
    expected = in_python(reads, changes)
    assert len(set(expected)) >= 2, "the changes must change the answer"
    found, solver, made = study(reads, changes, builds)
    assert found == pytest.approx(expected, rel=1e-12)
    # The first change made code again, with what changed read as the code runs. No later one did.
    assert made == 0
    compiled = code(solver)
    assert compiled is not None and not compiled.python_steps
    assert not solver._cache().__dict__.get("_compiled_rebuilds")


def test_a_model_that_never_changes_reads_nothing_as_it_runs(builds):
    network, part = reads()
    solver = Transient(network)
    start = network.snapshot()
    first = last(solver)
    made = len(builds)
    for _ in range(3):
        network.restore(start)
        assert last(solver) == first
    assert len(builds) == made
    assert not solver._cache().__dict__.get("_varying_attributes")


def test_a_later_run_of_the_script_reads_what_changed_from_its_first_solve(builds):
    changes = [nothing] + [lambda part, k=k: (gain(1.0 + 0.1 * k)(part), another_table(2.0 - 0.1 * k)(part))
                           for k in range(1, 5)]
    expected = in_python(reads, changes)
    found, solver, made = study(reads, changes, builds)
    assert found == pytest.approx(expected, rel=1e-12)
    # Another run of the same script: a new model and a new solver, with the notes the first run left.
    del builds[:]
    network, part = reads()
    solver = Transient(network)
    start = network.snapshot()
    answers = []
    for number, change in enumerate(changes):
        if number == 1:
            del builds[:]
        network.restore(start)
        change(part)
        answers.append(last(solver))
    assert answers == pytest.approx(expected, rel=1e-12)
    # The first solve made code that reads the number and the table as it runs: the first change made none.
    assert not builds
    assert {name for _, name in solver._cache().__dict__["_varying_attributes"]} == {"gain", "_table"}


def test_a_note_that_no_longer_fits_the_model_does_no_harm(monkeypatch):
    pytest.importorskip("llvmlite")
    from fullflow.Engine.compiler import cache as kept

    original = kept.note

    def spoiled(key):
        if key.endswith("-reads"):
            # A name the component does not have, a component that is not there, nonsense, and a real one.
            return {"reads": [[0, "missing"], [99, "gain"], [0, "points"], [0, "gain"]]}
        return original(key)

    monkeypatch.setattr(kept, "note", spoiled)
    changes = [nothing] + [gain(1.0 + 0.1 * k) for k in range(1, 4)]
    expected = in_python(reads, changes)
    network, part = reads()
    solver = Transient(network)
    start = network.snapshot()
    for change, answer in zip(changes, expected):
        network.restore(start)
        change(part)
        assert last(solver) == pytest.approx(answer, rel=1e-12)
    monkeypatch.setattr(kept, "note", lambda key: {"reads": "nonsense"} if key.endswith("-reads") else original(key))
    network, part = reads()
    assert last(Transient(network)) == pytest.approx(expected[0], rel=1e-12)


def test_a_restore_brings_back_the_table_of_the_snapshot(route):
    network, part = reads()
    solver = Transient(network)
    start = network.snapshot()
    first = last(solver)
    for scale in (2.0, 3.0, 0.5):
        network.restore(start)
        table_in_place(scale)(part)
        assert last(solver) == pytest.approx(scale * first, rel=1e-12)
        network.restore(start)
        assert last(solver) == first


def test_a_table_of_another_shape_is_another_table(route):
    network, part = reads()
    solver = Transient(network)
    start = network.snapshot()
    first = last(solver)
    answers = []
    for points in (400, 150, 900, 150, 400):
        network.restore(start)
        part._grid = np.linspace(0.0, 1.0, points)
        part._table = 2.0 * np.sin(np.linspace(0.0, 3.0, points))
        answers.append(last(solver))
    # A finer table gives nearly the same number, and the same table gives the same one.
    assert answers == pytest.approx([2.0 * first] * 5, rel=1e-3)
    assert answers[0] == answers[4] and answers[1] == answers[3]
    assert answers[0] != answers[1] != answers[2]


class Counts(Component):
    """dx/dt = 1, and y the sum of the first ``terms`` powers of x: a number the code needs while it is read."""

    def __init__(self, name, network, x, x_dot=None, y=None):
        self.terms = 3.0
        self.setup()

    def evaluate_states(self):
        total = 0.0
        for power in range(int(self.terms)):
            total += self.x.value ** power
        self.y.value = total
        self.x_dot.value = 1.0

    @property
    def dynamics(self):
        return [(self.x, self.x_dot)]


def counts():
    network = Network("Counts")
    part = Counts("Counts", network, x=State(0.0))
    network.track("y", part.y)
    return network, part


def test_a_number_the_code_needs_fixed_still_gives_the_right_answers(route):
    """Such a number cannot be read as the code runs. Code is made for it a few times, then Python solves."""
    def terms(value):
        def change(part):
            part.terms = value
        return change

    changes = [nothing] + [terms(float(k)) for k in (2, 5, 4, 6, 1, 7, 3, 8)]
    expected = [sum(1.0 ** power for power in range(k)) for k in (3, 2, 5, 4, 6, 1, 7, 3, 8)]
    network, part = counts()
    solver = Transient(network)
    start = network.snapshot()
    for change, answer in zip(changes, expected):
        network.restore(start)
        change(part)
        assert last(solver) == pytest.approx(answer, rel=1e-9)


class Remembers(Component):
    """Works a table out from its cells and keeps it until the direction changes, as a component does
    whose table takes long to make. dx/dt = 1, and y is read from what was kept."""

    def __init__(self, name, network, x, direction, cells, x_dot=None, y=None):
        self._cells = np.linspace(0.5, 2.0, int(cells)) ** 2
        self._kept_for = None
        self._kept = None
        self.made = 0
        self.setup()

    def evaluate_states(self):
        direction = np.asarray(self.direction.value, dtype=float)
        direction = direction / np.linalg.norm(direction)
        if not np.array_equal(direction, self._kept_for):
            # Sorting and running sums of a size the numbers decide: nothing compiled code does.
            order = np.argsort(-self._cells * direction[0], kind="stable")
            levels = np.r_[0.0, np.cumsum(self._cells[order])]
            self._kept = (levels, np.linspace(0.0, 1.0, levels.size) ** 2, float(levels[-1]))
            self._kept_for = direction.copy()
            self.made += 1
        levels, heights, total = self._kept
        fill = (0.5 + 0.4 * np.sin(self.x.value)) * total
        self.y.value = float(np.interp(fill, levels, heights)) + total
        self.x_dot.value = 1.0

    @property
    def dynamics(self):
        return [(self.x, self.x_dot)]


def remembers(cells=300):
    network = Network("Remembers")
    part = Remembers("Remembers", network, x=State(0.0), direction=State(np.array([1.0, 2.0, 2.0])), cells=cells)
    network.track("y", part.y)
    return network, part


def other_cells(scale, in_place):
    def change(part):
        cells = scale * np.linspace(0.5, 2.0, part._cells.size) ** 2
        if in_place:
            part._cells[:] = cells
        else:
            part._cells = cells
        # What was kept was worked out from the cells as they were.
        part._kept_for = None
        part._kept = None
    return change


@pytest.mark.parametrize("in_place", [True, False], ids=["cells changed in place", "other cells"])
def test_what_a_component_worked_out_and_kept_is_read_as_the_code_runs(in_place, builds):
    changes = [nothing] + [other_cells(1.0 + 0.2 * k, in_place) for k in range(1, 8)]
    expected = in_python(remembers, changes)
    assert len(set(expected)) > 2
    found, solver, made = study(remembers, changes, builds)
    assert found == pytest.approx(expected, rel=1e-12)
    assert made == 0
    compiled = code(solver)
    assert compiled is not None and not compiled.python_steps
    assert not solver._cache().__dict__.get("_compiled_rebuilds")


def test_two_components_that_hold_one_table_both_see_it_change(builds):
    def make():
        network = Network("Two")
        first = Reads("First", network, x=State(0.0), points=400)
        second = Reads("Second", network, x=State(0.3), points=400)
        second._table = first._table
        total = State(first.y + second.y)
        network.track("y", total)
        return network, first

    changes = [nothing] + [table_in_place(1.0 + 0.1 * k) for k in range(1, 6)]
    expected = in_python(make, changes)
    found, solver, made = study(make, changes, builds)
    assert found == pytest.approx(expected, rel=1e-12)
    assert made == 0


class Level(Component):
    """A steady model: the unknown x makes gain * x equal the table read at x."""

    def __init__(self, name, network, x, points, y=None):
        self._grid = np.linspace(0.0, 4.0, int(points))
        self._table = 1.0 + np.cos(np.linspace(0.0, 1.0, int(points)))
        self.gain = 1.0
        self.setup()

    def evaluate_states(self):
        self.y.value = float(np.interp(self.x.value, self._grid, self._table))

    @property
    def balances(self):
        return [(self.x, self.gain * self.x.value - self.y.value)]


def test_steady_solves_read_what_changes_as_the_code_runs(monkeypatch):
    pytest.importorskip("llvmlite")
    from fullflow.Engine import steady

    # Make compiled rows at a network's second solve, as a long study would somewhere on its way.
    monkeypatch.setattr(steady, "_BUILD_SECONDS", 1e-9)
    monkeypatch.setattr(steady, "_BUILD_SECONDS_AN_ITEM", 0.0)
    monkeypatch.setattr(steady, "_FASTER", float("inf"))

    def solve(compiled, changes):
        before = runtime.COMPILED
        runtime.COMPILED = compiled
        try:
            network = Network("Level")
            part = Level("Level", network, x=State(1.0), points=200)
            start = network.snapshot()
            answers = []
            for gain, scale in changes:
                network.restore(start)
                part.gain = gain
                part._table = scale * (1.0 + np.cos(np.linspace(0.0, 1.0, 200)))
                SteadyState(network).solve(verbose=False)
                answers.append(float(part.x.value))
            return answers, network
        finally:
            runtime.COMPILED = before

    changes = [(1.0, 1.0), (1.0, 1.0)] + [(1.0 + 0.1 * k, 1.0 + 0.05 * k) for k in range(1, 8)]
    expected, _ = solve(False, changes)
    found, network = solve(True, changes)
    assert found == pytest.approx(expected, rel=1e-10)
    rows = steady.rows_for(network)
    assert rows.compiled is not None and rows.rebuilds == 0
    assert {name for _, name in rows.varying_attributes} == {"gain", "_table"}


# ---- Where the same thing is reached another way --------------------------------------------

def compiled_and_python(run):
    """What ``run()`` gives on compiled code and in Python, each on a model of its own."""
    pytest.importorskip("llvmlite")
    before = runtime.COMPILED
    try:
        runtime.COMPILED = False
        expected = run()
        runtime.COMPILED = True
        found = run()
    finally:
        runtime.COMPILED = before
    return found, expected


class Slotted:
    """A helper that cannot be weakly referenced."""

    __slots__ = ("table",)

    def __init__(self, table):
        self.table = table


class ReadsHelper(Component):
    """dx/dt = 1, and y read from a table that a helper object holds."""

    def __init__(self, name, network, x, x_dot=None, y=None):
        self._grid = np.linspace(0.0, 1.0, 400)
        self.helper = None      # given after the component is made, so that it is the object the test changes
        self.setup()

    def evaluate_states(self):
        self.y.value = float(np.interp(0.5 + 0.4 * np.sin(self.x.value), self._grid, self.helper.table))
        self.x_dot.value = 1.0

    @property
    def dynamics(self):
        return [(self.x, self.x_dot)]


@pytest.mark.parametrize("kind", ["a namespace", "slots"])
def test_a_table_on_a_helper_that_cannot_be_weakly_referenced_is_followed(kind):
    import types

    def run():
        table = np.sin(np.linspace(0.0, 3.0, 400))
        helper = types.SimpleNamespace(table=table) if kind == "a namespace" else Slotted(table)
        network = Network("Reads")
        part = ReadsHelper("Reads", network, x=State(0.0))
        part.helper = helper
        network.track("y", part.y)
        solver = Transient(network)
        answers = []
        for k in range(5):
            network.time.value = 0.0
            part.x.value = 0.0
            if k:
                helper.table = (1.0 + 0.1 * k) * np.sin(np.linspace(0.0, 3.0, 400))
            answers.append(last(solver))
        return answers

    found, expected = compiled_and_python(run)
    assert len(set(expected)) == 5
    assert found == pytest.approx(expected, rel=1e-12)


class Remembered(Component):
    """dx/dt = 1. y is the sum of what the last evaluation left in ``_memory``, plus x."""

    def __init__(self, name, network, x, x_dot=None, y=None):
        self._memory = np.ones(8)
        self.remember = False
        self.setup()

    def evaluate_states(self):
        self.y.value = float(np.sum(self._memory)) + self.x.value
        if self.remember:
            self._memory = np.ones(8) * self.x.value
        self.x_dot.value = 1.0

    @property
    def dynamics(self):
        return [(self.x, self.x_dot)]


def test_a_table_the_code_goes_on_to_store_is_read_as_it_was_stored():
    """First a study changes the table, so it is read where it lies. Then the code writes it too."""
    def run():
        network = Network("Net")
        part = Remembered("Part", network, x=State(0.0))
        network.track("y", part.y)
        solver = Transient(network)
        start = network.snapshot()
        answers = []
        for k in range(5):
            network.restore(start)
            if k in (1, 2):
                part._memory = np.ones(8) * (1 + k)
            if k >= 3:
                part.remember = True
            answers.append(float(solver.solve(dt=0.1, t_final=1.0, history="tracked")["tracked"]["y"]["values"][-1]))
        return answers

    found, expected = compiled_and_python(run)
    assert expected == pytest.approx([9.0, 17.0, 25.0, 9.0, 9.0])
    assert found == pytest.approx(expected, rel=1e-12)


def test_a_note_about_a_table_does_no_harm_to_a_model_that_writes_it():
    def run(remember):
        network = Network("Net")
        part = Remembered("Part", network, x=State(0.0))
        part.remember = remember
        network.track("y", part.y)
        solver = Transient(network)
        start = network.snapshot()
        answers = []
        for k in range(3):
            network.restore(start)
            if not remember and k:
                part._memory = np.ones(8) * (1 + k)
            answers.extend(solver.solve(dt=0.1, t_final=1.0, history="tracked")["tracked"]["y"]["values"])
        return answers

    pytest.importorskip("llvmlite")
    run(False)                      # leaves the note: this model's table was seen to change
    found, expected = compiled_and_python(lambda: run(True))
    assert found == pytest.approx(expected, rel=1e-12)
    assert expected[10] != expected[0]


import types as _types

settings = _types.ModuleType("settings")
settings.GAIN = 2.0
settings.TABLE = np.linspace(1.0, 2.0, 5)


class Late(Component):
    """Reads a value its class holds, values a module holds, and a tuple of arrays. Its order in the
    network has to be found from its code, so that a later solve has code kept from an earlier one."""

    SCALE = 2.0

    def __init__(self, name, network, x, source, x_dot=None, y=None):
        self._kept = (np.linspace(0.0, 4.0, 5), np.linspace(1.0, 2.0, 5))
        self.setup()

    def evaluate_states(self):
        grid, values = self._kept
        if self.x.value > 0.5:
            self.y.value = (self.SCALE * self.source.value * float(np.interp(self.x.value, grid, values))
                            + settings.GAIN * float(np.interp(self.x.value, grid, settings.TABLE)))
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


@pytest.mark.parametrize("what", ["a value of the class", "a number of a module", "a table of a module, in place",
                                  "another table of a module", "an array inside a tuple, in place"])
def test_values_held_outside_the_component_are_seen_to_change(what):
    def run():
        Late.SCALE, settings.GAIN, settings.TABLE = 2.0, 2.0, np.linspace(1.0, 2.0, 5)
        network = Network("Late")
        x, value = State(0.0), State(0.0)
        late = Late("Late", network, x=x, source=value)
        Source("Source", network, x=x, value=value)
        network.track("y", late.y)
        solver = Transient(network)
        answers = []
        for k in range(7):
            network.time.value = 0.0
            x.value = 0.0
            if k and what == "a value of the class":
                Late.SCALE = 2.0 + k
            if k and what == "a number of a module":
                settings.GAIN = 2.0 + k
            if k and what == "a table of a module, in place":
                settings.TABLE[:] = np.linspace(1.0, 2.0 + k, 5)
            if k and what == "another table of a module":
                settings.TABLE = np.linspace(1.0, 2.0 + k, 5)
            if k and what == "an array inside a tuple, in place":
                late._kept[1][:] = np.linspace(1.0, 2.0 + k, 5)
            answers.append(last(solver))
        return answers

    try:
        found, expected = compiled_and_python(run)
    finally:
        Late.SCALE, settings.GAIN, settings.TABLE = 2.0, 2.0, np.linspace(1.0, 2.0, 5)
    assert len(set(expected)) == 7
    assert found == pytest.approx(expected, rel=1e-12)


class Shortens(Component):
    """Has code of its own that the solver calls between steps: it makes the reader's tuple shorter."""

    def __init__(self, name, network, x, out=None):
        self.setup()

    def evaluate_states(self):
        self.out.value = 2.0 * self.x.value

    def set_transient_context(self, *, dt):
        super().set_transient_context(dt=dt)
        if self.active and float(self.clock.value) > 0.5:
            self.reader._kept = self.reader._kept[:2]


class ReadsTuple(Component):
    def __init__(self, name, network, x, x_dot=None, y=None):
        self._kept = (np.linspace(0.0, 2.0, 5), np.linspace(1.0, 2.0, 5), 0.5)
        self.setup()

    def evaluate_states(self):
        kept = self._kept
        offset = kept[2] if len(kept) > 2 else -1.0
        self.y.value = float(np.interp(self.x.value, kept[0], kept[1])) + offset
        self.x_dot.value = 1.0

    @property
    def dynamics(self):
        return [(self.x, self.x_dot)]


def test_a_kept_tuple_made_shorter_during_a_solve_is_followed():
    def run():
        network = Network("Shorter")
        x = State(0.0)
        reader = ReadsTuple("Reader", network, x=x)
        director = Shortens.__new__(Shortens)
        director.clock, director.reader, director.active = network.time, reader, False
        director.__init__("Director", network, x=x)
        network.track("y", reader.y)
        solver = Transient(network)
        start = network.snapshot()
        answers = []
        for k in range(4):
            network.restore(start)
            director.active = k == 3
            if k:
                reader._kept = (np.linspace(0.0, 2.0, 5), np.linspace(1.0, 2.0 + k, 5), 0.5 * (k + 1))
            answers.append(float(solver.solve(dt=0.05, t_final=1.0, history="tracked")["tracked"]["y"]["values"][-1]))
        return answers

    found, expected = compiled_and_python(run)
    assert expected == pytest.approx([2.0, 3.0, 4.0, 2.0])
    assert found == pytest.approx(expected, rel=1e-12)


class Changes(Component):
    """Has code of its own that the solver calls between steps: it changes what another component holds."""

    def __init__(self, name, network, x, out=None):
        self.setup()

    def evaluate_states(self):
        self.out.value = 2.0 * self.x.value

    def set_transient_context(self, *, dt):
        super().set_transient_context(dt=dt)
        scale = 1.0 + float(self.clock.value) + self.study
        if self.what == "a number":
            self.reader.gain = scale
        elif self.what == "a table in place":
            self.reader._table[:] = scale * np.sin(np.linspace(0.0, 3.0, 400))
        else:
            self.reader._table = scale * np.sin(np.linspace(0.0, 3.0, 400))


@pytest.mark.parametrize("what", ["a number", "a table in place", "another table"])
def test_what_one_components_own_code_changes_in_another_is_followed(what):
    def run():
        network = Network("Foreign")
        reader = Reads("Reads", network, x=State(0.2), points=400)
        director = Changes.__new__(Changes)
        director.clock, director.reader, director.study, director.what = network.time, reader, 0.0, what
        director.__init__("Director", network, x=reader.x)
        network.track("y", reader.y)
        solver = Transient(network)
        start = network.snapshot()
        answers = []
        for k in range(4):
            network.restore(start)
            director.study = 0.1 * k
            answers.extend(solver.solve(dt=0.05, t_final=1.0, history="tracked")["tracked"]["y"]["values"])
        return answers

    found, expected = compiled_and_python(run)
    assert found == pytest.approx(expected, rel=1e-12)


class Settles(Component):
    """In time: x' = table(x) - x. Steady: the x at which that is zero."""

    def __init__(self, name, network, x, table, x_dot=None, y=None):
        self._grid = np.linspace(0.0, 4.0, 50)
        self._table = table
        self.setup()

    def evaluate_states(self):
        self.y.value = float(np.interp(self.x.value, self._grid, self._table))
        self.x_dot.value = self.y.value - self.x.value

    @property
    def dynamics(self):
        return [(self.x, self.x_dot)]


def test_two_programs_that_read_one_table_each_follow_it(monkeypatch):
    """A network solved in time and steady has two compiled programs. A study goes back and forth
    between two arrays; each program has to read the one that is there when it runs."""
    pytest.importorskip("llvmlite")
    from fullflow.Engine import steady

    monkeypatch.setattr(steady, "_BUILD_SECONDS", 1e-9)
    monkeypatch.setattr(steady, "_BUILD_SECONDS_AN_ITEM", 0.0)
    monkeypatch.setattr(steady, "_FASTER", float("inf"))
    first = 1.0 + np.cos(np.linspace(0.0, 1.0, 50))
    second = 2.0 * first

    def run():
        network = Network("Level")
        part = Settles("Level", network, x=State(1.0), table=first)
        network.track("x", part.x)
        transient = Transient(network)

        def in_time():
            network.time.value = 0.0
            part.x.value = 1.0
            return float(transient.solve(dt=0.05, t_final=0.5, history="tracked",
                                         rtol=1e-12)["tracked"]["x"]["values"][-1])

        def at_rest():
            part.x.value = 1.0
            SteadyState(network).solve(verbose=False)
            return float(part.x.value)

        answers = []
        for table in (first, first, 0.5 * first, 3.0 * first, first):
            part._table = table
            answers += [in_time(), at_rest()]
        part._table = second
        answers.append(in_time())           # only the code for solves in time sees the second table
        part._table = first
        answers.append(at_rest())           # the steady code, with the first table again
        return answers

    found, expected = compiled_and_python(run)
    assert found == pytest.approx(expected, rel=1e-10)


def test_two_networks_that_share_one_helper_each_follow_its_table():
    import types

    first = np.sin(np.linspace(0.0, 3.0, 400))

    def run():
        helper = types.SimpleNamespace(table=first)
        solvers = []
        for name in ("One", "Two"):
            network = Network(name)
            part = ReadsHelper("Reads", network, x=State(0.0))
            part.helper = helper
            network.track("y", part.y)
            solvers.append((network, part, Transient(network)))
        answers = []

        def solve(which):
            network, part, solver = solvers[which]
            network.time.value = 0.0
            part.x.value = 0.0
            answers.append(last(solver))

        for table in (first, 0.5 * first, 3.0 * first, first):
            helper.table = table
            solve(0), solve(1)
        helper.table = 2.0 * first
        solve(0)                            # only the first network's code sees this table
        helper.table = first
        solve(1)
        return answers

    found, expected = compiled_and_python(run)
    assert found == pytest.approx(expected, rel=1e-12)


def test_a_table_whose_numbers_moved_in_memory_is_followed():
    """An array made longer and shorter again in place is the same object with its numbers elsewhere."""
    def run():
        network, part = reads()
        solver = Transient(network)
        start = network.snapshot()
        answers = [last(solver)]
        for k in range(1, 5):
            network.restore(start)
            if k == 1:
                part._table = 1.1 * np.sin(np.linspace(0.0, 3.0, 400))     # read where it lies from here on
            else:
                table = part._table
                table.resize(400 * 4000, refcheck=False)
                table.resize(400, refcheck=False)
                table[:] = (1.0 + 0.1 * k) * np.sin(np.linspace(0.0, 3.0, 400))
            answers.append(last(solver))
        return answers

    found, expected = compiled_and_python(run)
    assert len(set(expected)) == 5
    assert found == pytest.approx(expected, rel=1e-12)


def test_a_sensor_line_moved_between_solves_is_followed():
    """The line is read by the code that follows an accepted step, not by the equations."""
    fplt = pytest.importorskip("fullplot")
    from fullflow import Sensor, Sequence

    class Bottle(Component):
        """A pressure filled from a supply and drained by a leak."""

        def __init__(self, name, network, pressure, leak, pressure_dot=None):
            self.setup()

        def evaluate_states(self):
            self.pressure_dot.value = (10.0 - self.pressure.value) - self.leak.value * self.pressure.value

        @property
        def dynamics(self):
            return [(self.pressure, self.pressure_dot)]

    def run():
        network = Network("Bottle")
        pressure, leak = State(1.0), State(0.1)
        Bottle("Bottle", network, pressure=pressure, leak=leak)
        line = fplt.Trace(x=[0.0, 10.0], y=[6.0, 6.0], name="High", role="blueline")
        gauge = Sensor("Gauge", network, reading=pressure, conditions=line)
        program = Sequence("Program", network)
        more = fplt.Trace(x=[0.0, 10.0], y=[0.5, 0.5], name="More Leak", role="command")
        program.command(leak, more, condition=(gauge, "High"))
        network.track("pressure", pressure)
        solver = Transient(network)
        start = network.snapshot()
        answers = []
        for level in (6.0, 5.0, 4.0, 3.0, 5.5, 4.5):
            network.restore(start)
            line.y[:] = level
            answers.append(float(solver.solve(dt=0.05, t_final=2.0, history="tracked")["tracked"]["pressure"]["values"][-1]))
        return answers

    found, expected = compiled_and_python(run)
    assert len(set(expected)) == 6
    assert found == pytest.approx(expected, rel=1e-9)


# ---- What only Python can do, and values held in unusual places ------------------------------

class Crosses(Component):
    """A branch only Python can run changes a plain number once, in the step where x passes 0.5."""

    def __init__(self, name, network, x, x_dot=None, y=None):
        self.scale = 2.0
        self.setup()

    def evaluate_states(self):
        x = self.x.value
        if x > 0.5 and self.x.previous <= 0.5:
            sorted([x, 1.0])                    # sorting: only Python does it
            self.scale = 3.0
        self.y.value = self.scale * x
        self.x_dot.value = 1.0

    @property
    def dynamics(self):
        return [(self.x, self.x_dot)]


def test_what_a_branch_only_python_takes_changes_is_seen_in_the_same_solve():
    def run():
        network = Network("Branch")
        part = Crosses("Reads", network, x=State(0.0))
        network.track("y", part.y)
        solver = Transient(network)
        start = network.snapshot()
        answers = []
        for _ in range(3):
            network.restore(start)
            part.scale = 2.0
            answers.extend(solver.solve(dt=0.1, t_final=1.0, history="tracked", rtol=1e-12)["tracked"]["y"]["values"])
        return answers

    found, expected = compiled_and_python(run)
    assert expected[:11] == pytest.approx([0.0, 0.2, 0.4, 0.6, 0.8, 1.5, 1.8, 2.1, 2.4, 2.7, 3.0])
    assert found == pytest.approx(expected, rel=1e-10)


def test_what_a_branch_only_python_takes_changes_is_seen_by_the_code_that_follows_a_step():
    """The number is a limit that only an event Sequence's function reads."""
    from fullflow import Sequence

    class Bottle(Component):
        def __init__(self, name, network, pressure, opening, pressure_dot=None):
            self.high = 7.0
            self.setup()

        def evaluate_states(self):
            p = self.pressure.value
            if p > 6.0 and self.pressure.previous <= 6.0:
                sorted([p, 1.0])
                self.high = 6.5
            self.pressure_dot.value = self.opening.value * (10.0 - p) - 0.1 * p

        @property
        def dynamics(self):
            return [(self.pressure, self.pressure_dot)]

    def run():
        network = Network("Branch")
        pressure, opening = State(1.0), State(1.0)
        bottle = Bottle.__new__(Bottle)

        def valve(t, p, o):
            return 0.0 if p > bottle.high else (1.0 if p < 5.0 else o)

        Sequence("Valve", network, target=opening, inputs=[pressure, opening], function=valve, event=True)
        bottle.__init__("Bottle", network, pressure=pressure, opening=opening)
        network.track("pressure", pressure)
        solver = Transient(network)
        start = network.snapshot()
        peaks = []
        for _ in range(3):
            network.restore(start)
            bottle.high = 7.0
            values = solver.solve(dt=0.05, t_final=2.0, history="tracked", rtol=1e-12)["tracked"]["pressure"]["values"]
            peaks.append(float(np.max(values)))
        return peaks

    found, expected = compiled_and_python(run)
    assert expected == pytest.approx([6.5, 6.5, 6.5], abs=1e-6)
    assert found == pytest.approx(expected, rel=1e-8)


class Latch(Component):
    """The class holds the first value of a plain attribute; the component's own code reads it and then stores it."""

    tripped = False

    def __init__(self, name, network, x, x_dot=None, y=None):
        self.setup()

    def evaluate_states(self):
        was = self.tripped
        if self.x.value > 0.5:
            self.tripped = True
        self.y.value = 2.0 if was else 1.0
        self.x_dot.value = 1.0

    @property
    def dynamics(self):
        return [(self.x, self.x_dot)]


def test_a_value_the_class_holds_and_the_code_then_stores_is_read_as_it_was_stored():
    def run():
        network = Network("Latch")
        part = Latch("Latch", network, x=State(0.0))
        network.track("y", part.y)
        solver = Transient(network)
        start = network.snapshot()
        answers = []
        for _ in range(3):
            network.restore(start)
            answers.extend(solver.solve(dt=0.1, t_final=1.0, history="tracked", rtol=1e-12)["tracked"]["y"]["values"])
        return answers

    found, expected = compiled_and_python(run)
    assert set(expected) == {1.0, 2.0}
    assert found == expected


class ReadsKept(Component):
    def __init__(self, name, network, x, x_dot=None, y=None):
        self._kept = (np.linspace(0.0, 4.0, 5), np.ma.masked_array(np.linspace(1.0, 2.0, 5)))
        self.setup()

    def evaluate_states(self):
        grid, values = self._kept
        self.y.value = self.x.value * values[4]
        self.x_dot.value = 1.0

    @property
    def dynamics(self):
        return [(self.x, self.x_dot)]


def test_an_array_of_another_array_class_inside_a_tuple_counts_by_its_numbers():
    def run():
        network = Network("Sub")
        part = ReadsKept("Reads", network, x=State(0.0))
        network.track("y", part.y)
        solver = Transient(network)
        answers = []
        for k in range(4):
            network.time.value = 0.0
            part.x.value = 0.0
            if k:
                part._kept[1][4] = 2.0 + k
            answers.append(float(solver.solve(dt=0.1, t_final=1.0, history="tracked")["tracked"]["y"]["values"][-1]))
        return answers

    found, expected = compiled_and_python(run)
    assert expected == pytest.approx([2.0, 3.0, 4.0, 5.0])
    assert found == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("how", ["a class made from Sequence", "one object given code of its own"])
def test_code_of_its_own_on_a_sequence_or_on_one_object_is_called_between_steps(how):
    from fullflow import Sequence

    class Ramp(Sequence):
        def commit_commands(self):
            super().commit_commands()
            self.reader.gain = 1.0 + float(self.clock.value)

    def run():
        network = Network("Ramp")
        reader = Reads("Reads", network, x=State(0.2), points=400)
        if how == "a class made from Sequence":
            ramp = Ramp("Ramp", network)
            ramp.reader, ramp.clock = reader, network.time
        else:
            original = reader.set_transient_context

            def with_a_ramp(*, dt):
                original(dt=dt)
                reader.gain = 1.0 + float(network.time.value)

            reader.set_transient_context = with_a_ramp
        network.track("x", reader.x)
        solver = Transient(network)
        answers = []
        for _ in range(3):
            network.time.value = 0.0
            reader.x.value = 0.2
            reader.gain = 1.0
            answers.append(float(solver.solve(dt=0.05, t_final=1.0, history="tracked", rtol=1e-12)["tracked"]["x"]["values"][-1]))
        return answers

    found, expected = compiled_and_python(run)
    assert expected[0] > 1.3              # the ramp was there: dx/dt = 1 alone ends at 1.2
    assert found == pytest.approx(expected, rel=1e-9)


class ReadsSettings(Component):
    def __init__(self, name, network, x, settings, x_dot=None, y=None):
        self.setup()

    def evaluate_states(self):
        self.y.value = self.settings.value.gain * self.x.value
        self.x_dot.value = 1.0

    @property
    def dynamics(self):
        return [(self.x, self.x_dot)]


def test_an_object_a_state_holds_is_the_same_after_a_restore_and_another_once_it_is_changed(builds):
    import types

    network = Network("Helper")
    part = ReadsSettings("Reads", network, x=State(0.0), settings=types.SimpleNamespace(gain=2.0))
    network.track("y", part.y)
    solver = Transient(network)
    start = network.snapshot()
    network.restore(start)
    first = last(solver)
    made = len(builds)
    for _ in range(4):
        network.restore(start)          # puts back an equal copy of the object
        assert last(solver) == first
    assert len(builds) == made
    network.restore(start)
    part.settings.value.gain = 3.0
    assert last(solver) == pytest.approx(1.5 * first, rel=1e-12)


def test_a_numpy_truth_value_is_read_as_the_code_runs(builds):
    def flag(up):
        def change(part):
            part.upright = np.float64(1.0 if up else 0.0) > 0.5         # numpy.bool_
        return change

    changes = [flag(k % 2 == 0) for k in range(8)]
    expected = in_python(reads, changes)
    assert len(set(expected)) == 2
    found, solver, made = study(reads, changes, builds)
    assert found == pytest.approx(expected, rel=1e-12)
    assert made == 0
    assert not solver._cache().__dict__.get("_compiled_rebuilds")


class Chooses(Component):
    """A switch a module holds chooses which equation the component gives."""

    def __init__(self, name, network, x, x_dot=None, slow_dot=None):
        self.setup()

    def evaluate_states(self):
        self.x_dot.value = 1.0 - 0.5 * self.x.value
        self.slow_dot.value = 0.25 - 0.5 * self.x.value

    @property
    def dynamics(self):
        if settings.FAST:
            return [(self.x, self.x_dot)]
        return [(self.x, self.slow_dot)]


def test_a_switch_that_chooses_the_equations_gets_code_for_each_choice():
    def run():
        settings.FAST = True
        network = Network("Chooses")
        part = Chooses("Chooses", network, x=State(0.2))
        network.track("x", part.x)
        solver = Transient(network)
        start = network.snapshot()
        answers = []
        for k in range(6):
            network.restore(start)
            if k == 2:
                settings.FAST = False
            answers.append(float(solver.solve(dt=0.05, t_final=1.0, history="tracked", rtol=1e-12)["tracked"]["x"]["values"][-1]))
        entry = solver._cache().__dict__.get("_compiled_transient")
        return answers, entry is not None and entry[1] is not None

    try:
        (found, has_code), (expected, _) = compiled_and_python(run)
    finally:
        settings.FAST = True
    assert len(set(expected)) == 2
    assert found == pytest.approx(expected, rel=1e-9)
    assert has_code


def test_a_number_a_module_works_out_when_asked_is_an_assumption_that_holds(builds):
    import types

    lazy = types.ModuleType("lazy")
    held = {"GAIN": 2.0}
    lazy.__getattr__ = lambda name: held[name]          # GAIN is not in the module's dictionary

    class ReadsLazy(Component):
        def __init__(self, name, network, x, x_dot=None, y=None):
            self.setup()

        def evaluate_states(self):
            self.y.value = lazy.GAIN * self.x.value
            self.x_dot.value = 1.0

        @property
        def dynamics(self):
            return [(self.x, self.x_dot)]

    network = Network("Lazy")
    part = ReadsLazy("Reads", network, x=State(0.0))
    network.track("y", part.y)
    solver = Transient(network)
    answers = []
    for k in range(5):
        network.time.value = 0.0
        part.x.value = 0.0
        if k == 3:
            held["GAIN"] = 5.0
        if k == 1:
            del builds[:]
        answers.append(float(solver.solve(dt=0.05, t_final=1.0, history="tracked")["tracked"]["y"]["values"][-1]))
        if k == 2:
            assert not builds, "nothing changed, and nothing may be made again"
    assert answers == pytest.approx([2.0, 2.0, 2.0, 5.0, 5.0], rel=1e-12)
    assert code(solver) is not None


class Banded(Component):
    """Keeps a table for a band of x and stores the band at every evaluation; a new band sorts, which only Python does."""

    def __init__(self, name, network, x, x_dot=None, y=None):
        self._kept_for = 0.0
        self._table = np.linspace(1.0, 2.0, 5)
        self.setup()

    def evaluate_states(self):
        x = self.x.value
        band = 0.0
        if x > 0.26:
            band = 1.0
        if x > 0.51:
            band = 2.0
        if x > 0.76:
            band = 3.0
        if band != self._kept_for:
            self._table = np.sort((1.0 + band) * np.linspace(1.0, 2.0, 5))
        self._kept_for = band
        self.y.value = float(np.interp(0.3, np.linspace(0.0, 1.0, 5), self._table))
        self.x_dot.value = 1.0

    @property
    def dynamics(self):
        return [(self.x, self.x_dot)]


def test_a_component_that_keeps_a_table_for_a_key_it_stores_makes_code_in_its_first_solve_only(builds):
    def solves():
        network = Network("Memo")
        part = Banded("Memo", network, x=State(0.0))
        network.track("y", part.y)
        solver = Transient(network)
        answers, made = [], []
        for _ in range(5):
            network.time.value = 0.0
            part.x.value = 0.0
            part._kept_for, part._table = 0.0, np.linspace(1.0, 2.0, 5)
            before = len(builds)
            answers.extend(solver.solve(dt=0.05, t_final=1.0, history="tracked")["tracked"]["y"]["values"])
            made.append(len(builds) - before)
        return answers, made

    before = runtime.COMPILED
    runtime.COMPILED = False
    try:
        expected, _ = solves()
    finally:
        runtime.COMPILED = before
    found, made = solves()
    assert found == pytest.approx(expected, rel=1e-12)
    assert made[0] >= 1 and made[1:] == [0, 0, 0, 0]


def test_where_a_component_has_code_of_its_own_tables_are_read_where_they_lie():
    """Such code may change a table at any step, so every step looks; a table read in place costs nothing to look at."""
    pytest.importorskip("llvmlite")

    class Quiet(Component):
        def __init__(self, name, network, x, out=None):
            self.setup()

        def evaluate_states(self):
            self.out.value = 2.0 * self.x.value

        def set_transient_context(self, *, dt):
            super().set_transient_context(dt=dt)

    network = Network("Hooked")
    reader = Reads("Reads", network, x=State(0.0), points=400)
    Quiet("Quiet", network, x=reader.x)
    network.track("y", reader.y)
    solver = Transient(network)
    first = last(solver)
    compiled = code(solver)
    assert compiled is not None
    names = {entry[1] for function in compiled.functions for entry in function.tables}
    assert {"_grid", "_table"} <= names
    network.time.value = 0.0
    reader.x.value = 0.0
    assert last(solver) == first


# ---- Objects that States hold, and what Python would look up first -----------------------------

def test_an_object_that_leads_back_to_itself_is_compared_without_end(builds):
    import types

    settings = types.SimpleNamespace(gain=2.0, names=["inlet", "outlet"], limits={"low": 0.0, "high": 1.0},
                                     kinds={"a", "b"})
    settings.children = (types.SimpleNamespace(scale=1.0, parent=settings),)
    settings.report = settings.__repr__                    # a method of the object itself
    network = Network("Helper")
    part = ReadsSettings("Reads", network, x=State(0.0), settings=settings)
    network.track("y", part.y)
    solver = Transient(network)
    start = network.snapshot()
    network.restore(start)
    first = last(solver)
    made = len(builds)
    for _ in range(8):
        network.restore(start)          # equal copies of the list, the dictionary, the set and the objects
        assert last(solver) == first
    assert len(builds) == made
    assert not solver._cache().__dict__.get("_compiled_rebuilds")
    network.restore(start)
    part.settings.value.children[0].parent.gain = 5.0       # the object itself, reached the long way round
    assert last(solver) == pytest.approx(2.5 * first, rel=1e-12)


def test_a_steady_solve_looks_again_after_a_point_python_evaluated(monkeypatch):
    pytest.importorskip("llvmlite")
    from fullflow.Engine import steady

    monkeypatch.setattr(steady, "_BUILD_SECONDS", 1e-9)
    monkeypatch.setattr(steady, "_BUILD_SECONDS_AN_ITEM", 0.0)
    monkeypatch.setattr(steady, "_FASTER", float("inf"))

    class Once(Component):
        """The first iterate above 0.5 runs code only Python can run, which gives the table other numbers."""

        def __init__(self, name, network, x, y=None):
            self.done = False
            self.table = np.array([2.0, 2.0])
            self.setup()

        def remake(self, x):
            "%s" % x                                    # only Python does it
            self.table = np.array([3.0, 3.0])
            self.done = True

        def evaluate_states(self):
            x = self.x.value
            if x > 0.5 and not self.done:
                self.remake(x)
            self.y.value = self.table[1] * x

        @property
        def balances(self):
            return [(self.x, self.y.value - 1.2)]

    def run():
        network = Network("Latch")
        part = Once("Latch", network, x=State(0.3))
        start = network.snapshot()
        answers = []
        for _ in range(5):
            network.restore(start)
            part.done, part.table = False, np.array([2.0, 2.0])
            SteadyState(network).solve(verbose=False)
            answers.append(float(part.x.value))
        return answers

    found, expected = compiled_and_python(run)
    assert expected == pytest.approx([0.4] * 5)
    assert found == pytest.approx(expected, rel=1e-9)


class ChoosesTwice(Component):
    """A switch that one line reads as a number and the equations need fixed."""

    def __init__(self, name, network, x, x_dot=None, slow_dot=None, gain=None):
        self.fast = True
        self.setup()

    def evaluate_states(self):
        self.gain.value = 2.0 if self.fast else 1.0
        self.x_dot.value = 1.0 - 0.5 * self.x.value
        self.slow_dot.value = 0.25 - 0.5 * self.x.value

    @property
    def dynamics(self):
        if self.fast:
            return [(self.x, self.x_dot)]
        return [(self.x, self.slow_dot)]


def test_a_value_read_as_the_code_runs_in_one_place_and_needed_fixed_in_another(builds):
    def solves(count):
        network = Network("Chooses")
        part = ChoosesTwice("Chooses", network, x=State(0.2))
        network.track("x", part.x)
        solver = Transient(network)
        start = network.snapshot()
        answers = []
        for k in range(count):
            network.restore(start)
            if k >= 3:
                part.fast = False
            answers.append(float(solver.solve(dt=0.01, t_final=2.0, history="tracked", rtol=1e-12)["tracked"]["x"]["values"][-1]))
        return answers, solver

    before = runtime.COMPILED
    runtime.COMPILED = False
    try:
        expected, _ = solves(6)
    finally:
        runtime.COMPILED = before
    found, solver = solves(6)
    assert found == pytest.approx(expected, rel=1e-9)
    assert code(solver) is not None and not code(solver).python_steps
    # A later run of the script, with the note that the switch changes: it has code from its first solve.
    del builds[:]
    again, solver = solves(3)
    assert again == pytest.approx(expected[:3], rel=1e-9)
    assert code(solver) is not None and not code(solver).python_steps


class Curved(Component):
    """Calls a method of its class and reads a value its class gives through a descriptor."""

    class Seven:
        def __get__(self, obj, kind=None):
            return 7.0

    offset = Seven()

    def __init__(self, name, network, x, x_dot=None, y=None):
        self.setup()

    def curve(self, x):
        return 2.0 * x

    def evaluate_states(self):
        self.y.value = self.curve(1.0 + self.x.value) + self.offset
        self.x_dot.value = 1.0

    @property
    def dynamics(self):
        return [(self.x, self.x_dot)]


def steeper(x):
    return 3.0 * x


def helper_gain():
    return 2.0


class CallsHelper(Component):
    def __init__(self, name, network, x, x_dot=None, y=None):
        self.setup()

    def evaluate_states(self):
        self.y.value = helper_gain() * self.x.value
        self.x_dot.value = 1.0

    @property
    def dynamics(self):
        return [(self.x, self.x_dot)]


@pytest.mark.parametrize("case", ["a function of its own from the start", "a function of its own before the third solve",
                                  "a value of its own from the start", "a value of its own before the third solve",
                                  "the method of the class written again"])
def test_what_an_object_holds_itself_comes_before_what_its_class_gives(case):
    original = Curved.curve

    def run():
        Curved.curve = original
        network = Network("Reads")
        part = Curved("Reads", network, x=State(0.0))
        network.track("y", part.y)
        if case == "a function of its own from the start":
            part.curve = steeper
        if case == "a value of its own from the start":
            part.offset = 1.0
        solver = Transient(network)
        start = network.snapshot()
        answers = []
        for k in range(4):
            network.restore(start)
            if k == 2 and case == "a function of its own before the third solve":
                part.curve = steeper
            if k == 2 and case == "a value of its own before the third solve":
                part.offset = 1.0
            if k == 2 and case == "the method of the class written again":
                Curved.curve = lambda self, x: 3.0 * x
            answers.append(float(solver.solve(dt=0.1, t_final=1.0, history="tracked")["tracked"]["y"]["values"][-1]))
        return answers

    try:
        found, expected = compiled_and_python(run)
    finally:
        Curved.curve = original
    assert len(set(expected)) >= 1 and found == pytest.approx(expected, rel=1e-12)
    assert expected[0] == pytest.approx({"a function of its own from the start": 13.0, "a value of its own from the start": 5.0}.get(case, 11.0))


def test_a_function_written_again_under_its_name_is_the_one_that_is_called():
    """As in a notebook, where a cell that defines a helper is run again."""
    def run():
        globals()["helper_gain"] = lambda: 2.0
        network = Network("Calls")
        part = CallsHelper("Calls", network, x=State(0.0))
        network.track("y", part.y)
        solver = Transient(network)
        answers = []
        for k in range(4):
            network.time.value = 0.0
            part.x.value = 0.0
            if k == 2:
                globals()["helper_gain"] = lambda: 5.0
            answers.append(last(solver))
        return answers

    original = globals()["helper_gain"]
    try:
        found, expected = compiled_and_python(run)
    finally:
        globals()["helper_gain"] = original
    assert expected == pytest.approx([2.0, 2.0, 5.0, 5.0])
    assert found == pytest.approx(expected, rel=1e-12)


# ---- Equal copies that are not equal, and changes made where they are hard to see ---------------

class TableLatch(Component):
    """x' = 1.2 - scale x. A branch only Python can run changes the table in place, once."""

    def __init__(self, name, network, x, y=None, x_dot=None):
        self.done = False
        self.table = np.array([2.0, 2.0])
        self.setup()

    def remake(self, x):
        "%s" % x                             # only Python does it
        self.table[:] = 3.0
        self.done = True

    def evaluate_states(self):
        x = self.x.value
        if x > 0.5 and not self.done:
            self.remake(x)
        self.y.value = self.table[1] * x
        self.x_dot.value = 1.2 - self.y.value

    @property
    def dynamics(self):
        return [(self.x, self.x_dot)]


def test_a_table_a_python_branch_changes_in_place_is_seen_at_every_run_of_the_script():
    """The first run notes that ``done`` changes. A later run reads it as its code runs, and has to
    find the changed table by itself."""
    def run():
        answers = []
        for _ in range(3):                  # three runs of the script: a new model each, the notes kept
            network = Network("Latch")
            part = TableLatch("Latch", network, x=State(0.3))
            network.track("y", part.y)
            result = Transient(network).solve(dt=0.05, t_final=2.0, history="tracked", rtol=1e-12)
            answers.append(float(result["tracked"]["y"]["values"][-1]))
        return answers

    found, expected = compiled_and_python(run)
    assert expected[0] == pytest.approx(1.204942, abs=1e-6)
    assert found == pytest.approx(expected, rel=1e-9)


class Hybrid:
    """A value in a slot, and a dictionary for everything else."""

    __slots__ = ("k", "__dict__")

    def __init__(self, k, gain):
        self.k, self.gain = k, gain


def _by_order(settings):
    total = 0.0
    for name, gain in settings.gains.items():
        total = 2.0 * total + gain
    return total


class ReadsHow(Component):
    """Reads its settings object the way ``read`` says."""

    def __init__(self, name, network, x, x_dot=None, y=None):
        self.settings = None
        self.read = None
        self.setup()

    def evaluate_states(self):
        self.y.value = self.read(self.settings) * (1.0 + self.x.value)
        self.x_dot.value = 1.0

    @property
    def dynamics(self):
        return [(self.x, self.x_dot)]


def _settings_cases():
    import collections
    import math
    import types

    Pair = collections.namedtuple("Pair", "a b")

    class Gains(dict):
        pass

    class Row(list):
        pass

    space = types.SimpleNamespace
    return {
        "items of a dictionary in another order": (
            _by_order, lambda: space(gains={"a": 1.0, "b": 2.0, "c": 3.0}), lambda: space(gains={"c": 3.0, "b": 2.0, "a": 1.0}), None),
        "a value in a slot": (lambda s: s.k * s.gain, lambda: Hybrid(3.0, 2.0), lambda: Hybrid(5.0, 2.0), None),
        "0.0 and -0.0": (lambda s: math.atan2(s.bias, -1.0), lambda: space(bias=0.0), lambda: space(bias=-0.0), None),
        "0.0 and -0.0 in a list": (lambda s: math.atan2(s.row[0], -1.0), lambda: space(row=[0.0]), lambda: space(row=[-0.0]), None),
        "an ordered dictionary changed in place": (
            lambda s: s.gains["a"], lambda: space(gains=collections.OrderedDict(a=2.0)), None, lambda s: s.gains.update(a=3.0)),
        "a dictionary with a default changed in place": (
            lambda s: s.gains["a"], lambda: space(gains=collections.defaultdict(float, a=2.0)), None, lambda s: s.gains.update(a=3.0)),
        "a class made from dict changed in place": (
            lambda s: s.gains["a"], lambda: space(gains=Gains(a=2.0)), None, lambda s: s.gains.update(a=3.0)),
        "a class made from list changed in place": (
            lambda s: s.row[0], lambda: space(row=Row([2.0])), None, lambda s: s.row.__setitem__(0, 3.0)),
        "a list in a named tuple changed in place": (
            lambda s: s.pair.a[0], lambda: space(pair=Pair([2.0], 1.0)), None, lambda s: s.pair.a.__setitem__(0, 3.0)),
        "a list nine lists deep changed in place": (
            lambda s: s.deep[0][0][0][0][0][0][0][0][0], lambda: space(deep=[[[[[[[[[2.0]]]]]]]]]), None,
            lambda s: s.deep[0][0][0][0][0][0][0][0].__setitem__(0, 3.0)),
    }


@pytest.mark.parametrize("case", sorted(_settings_cases()))
def test_another_object_in_the_place_of_one_is_only_the_same_when_everything_in_it_is(case):
    read, first, second, change = _settings_cases()[case]

    def run():
        network = Network("Reads")
        part = ReadsHow("Reads", network, x=State(0.0))
        part.read, part.settings = read, first()
        network.track("y", part.y)
        solver = Transient(network)
        answers = []
        for k in range(4):
            part.x.value, network.time.value = 0.0, 0.0
            if k == 2:
                if second is not None:
                    part.settings = second()
                else:
                    change(part.settings)
            answers.append(last(solver))
        return answers

    found, expected = compiled_and_python(run)
    assert expected[0] == expected[1] != expected[2] == expected[3]
    assert found == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("field", ["numbers", "a dataclass with slots", "a date", "a path", "a deque",
                                   "an object without fields", "an ordered dictionary", "a fraction"])
def test_an_equal_copy_of_an_object_with_fields_of_many_kinds_makes_no_code(field, builds):
    import collections
    import dataclasses
    import datetime
    import fractions
    import pathlib
    import types

    @dataclasses.dataclass(slots=True)
    class Slots:
        a: float = 1.0

    extra = {"numbers": 1.0, "a dataclass with slots": Slots(), "a date": datetime.date(2026, 1, 2),
             "a path": pathlib.Path("tables/a.h5"), "a deque": collections.deque([1.0, 2.0]),
             "an object without fields": object(), "an ordered dictionary": collections.OrderedDict(a=1.0),
             "a fraction": fractions.Fraction(1, 3)}[field]
    network = Network("Helper")
    part = ReadsSettings("Reads", network, x=State(0.0), settings=types.SimpleNamespace(gain=2.0, extra=extra))
    network.track("y", part.y)
    solver = Transient(network)
    start = network.snapshot()
    network.restore(start)
    first = last(solver)
    made = len(builds)
    for _ in range(6):
        network.restore(start)
        assert last(solver) == first
    assert len(builds) == made


def test_a_study_that_changes_an_object_a_state_holds_keeps_its_code():
    """A restore puts a copy in the State and the study changes the copy: code is made for each
    change, and the solves stay on compiled code."""
    pytest.importorskip("llvmlite")
    import types

    network = Network("Helper")
    part = ReadsSettings("Reads", network, x=State(0.0), settings=types.SimpleNamespace(gain=2.0))
    network.track("y", part.y)
    solver = Transient(network)
    start = network.snapshot()
    for k in range(10):
        network.restore(start)
        part.settings.value.gain = 2.0 + 0.5 * k
        assert last(solver) == pytest.approx(2.0 + 0.5 * k, rel=1e-12)
        assert code(solver) is not None
        assert solver.step_solver.engine_statistics["compiled_jacobians"] >= 1


class Shape:
    """A helper with a method, a static method and a property."""

    def curve(self, x):
        return 2.0 * x

    @staticmethod
    def scale(x):
        return 2.0 * x

    @property
    def gain(self):
        return 2.0


class Narrow(Shape):
    pass


class Meta(type):
    @property
    def gain(cls):
        return cls._gain


class Params(metaclass=Meta):
    _gain = 2.0


class Loose:
    """Gives names it has not got from a dictionary it keeps."""

    def __init__(self):
        self.store = {"other": 2.0}

    def __getattr__(self, name):
        return self.__dict__["store"][name]


class Curve:
    def __call__(self, x):
        return 2.0 * x


def _method_cases():
    def thrice(x):
        return 3.0 * x

    return {
        "a static method asked of the class": (lambda part, x: Shape.scale(x), lambda part: setattr(Shape, "scale", staticmethod(thrice))),
        "a method asked of the class": (lambda part, x: Shape.curve(part.helper, x), lambda part: setattr(Shape, "curve", lambda self, x: 3.0 * x)),
        "a method given to the nearer class": (lambda part, x: part.helper.curve(x), lambda part: setattr(Narrow, "curve", lambda self, x: 3.0 * x)),
        "a property given to the nearer class": (lambda part, x: part.helper.gain * x, lambda part: setattr(Narrow, "gain", property(lambda self: 3.0))),
        "a property of the class of a class": (lambda part, x: Params.gain * x, lambda part: setattr(Params, "_gain", 3.0)),
        "a name an object gives from its own dictionary": (lambda part, x: part.loose.other * x, lambda part: part.loose.store.update(other=3.0)),
        "the way an object is called": (lambda part, x: part.call(x), lambda part: setattr(Curve, "__call__", lambda self, x: 3.0 * x)),
    }


@pytest.mark.parametrize("case", sorted(_method_cases()))
def test_a_method_written_again_is_found_however_it_is_reached(case):
    use, change = _method_cases()[case]
    kept = {(kind, name): kind.__dict__[name] for kind, name in
            ((Shape, "scale"), (Shape, "curve"), (Shape, "gain"), (Params, "_gain"), (Curve, "__call__"))}

    def clean():
        for (kind, name), value in kept.items():
            setattr(kind, name, value)
        for name in ("curve", "gain"):
            if name in Narrow.__dict__:
                delattr(Narrow, name)

    def run():
        clean()
        network = Network("Reads")
        part = ReadsHow("Reads", network, x=State(0.0))
        part.helper, part.loose, part.call = Narrow(), Loose(), Curve()
        part.settings, part.read = part, lambda settings: use(settings, 2.0)
        network.track("y", part.y)
        solver = Transient(network)
        answers = []
        for k in range(4):
            part.x.value, network.time.value = 0.0, 0.0
            if k == 2:
                change(part)
            answers.append(last(solver))
        return answers

    try:
        found, expected = compiled_and_python(run)
    finally:
        clean()
    assert expected == pytest.approx([8.0, 8.0, 12.0, 12.0])
    assert found == pytest.approx(expected, rel=1e-12)


class Options:
    """A settings object of the model's own: one number of each object, one of the class."""

    scale = 1.0

    def __init__(self, gain):
        self.gain = gain


class Drained(Component):
    def __init__(self, name, network, level, flow=None, level_dot=None):
        self.options = Options(1.0)
        self.setup()

    def evaluate_states(self):
        options = self.options
        self.flow.value = 0.1 * options.gain * options.scale * max(self.level.value, 0.0)
        self.level_dot.value = -self.flow.value

    @property
    def dynamics(self):
        return [(self.level, self.level_dot)]


def test_an_object_that_is_replaced_and_a_number_of_its_class_that_changes_settle_together(builds):
    """Each alone settled after two programs; both together got new code at every solve."""
    def run(compiled):
        saved = runtime.COMPILED
        runtime.COMPILED = compiled
        Options.scale = 1.0
        try:
            network = Network("Options")
            tank = Drained("Tank", network, level=State(1.0))
            network.track("level", tank.level)
            solver = Transient(network)
            start = network.snapshot()
            found, programs = [], []
            for k in range(8):
                network.restore(start)
                if k:
                    tank.options = Options(1.0 + 0.1 * k)
                    Options.scale = 1.0 + 0.01 * k
                before = len(builds)
                found.append(float(solver.solve(dt=0.01, t_final=1.0, history="tracked")["tracked"]["level"]["values"][-1]))
                programs.append(len(builds) - before)
        finally:
            runtime.COMPILED = saved
            Options.scale = 1.0
        return found, programs

    python, _ = run(False)
    compiled, programs = run(True)
    assert compiled == pytest.approx(python, rel=1e-12)
    assert programs[4:] == [0, 0, 0, 0]


class Sets(Component):
    """Leaves a number on its class as it is evaluated."""

    duty = 0.0

    def __init__(self, name, network, level, level_dot=None):
        self.setup()

    def evaluate_states(self):
        Sets.duty = 0.5 * self.level.value
        self.level_dot.value = -0.1 * self.level.value

    @property
    def dynamics(self):
        return [(self.level, self.level_dot)]


class ReadsIt(Component):
    def __init__(self, name, network, level, reading=None):
        self.setup()

    def evaluate_states(self):
        self.reading.value = Sets.duty + self.level.value


@pytest.mark.parametrize("first", ["the one that sets it", "the one that reads it"])
def test_a_number_a_component_leaves_on_its_class_makes_code_a_few_times_at_most(first, builds):
    """The component that sets it runs in Python, and the other reads the number after it has run.

    Made the other way round, the reader comes first and reads what the evaluation before
    left: Python settles that at every step, and goes on alone after a few orders were tried.
    """
    def run(compiled):
        saved = runtime.COMPILED
        runtime.COMPILED = compiled
        Sets.duty = 0.0
        try:
            network = Network("Duty")
            level = State(1.0)
            if first == "the one that sets it":
                Sets("Pump", network, level=level)
                meter = ReadsIt("Meter", network, level=level)
            else:
                meter = ReadsIt("Meter", network, level=level)
                Sets("Pump", network, level=level)
            network.track("reading", meter.reading)
            solver = Transient(network)
            start = network.snapshot()
            found, programs = [], []
            for _ in range(4):
                network.restore(start)
                before = len(builds)
                found.append(np.asarray(solver.solve(dt=0.05, t_final=1.0, history="tracked")["tracked"]["reading"]["values"]))
                programs.append(len(builds) - before)
        finally:
            runtime.COMPILED = saved
            Sets.duty = 0.0
        return found, programs

    python, _ = run(False)
    compiled, programs = run(True)
    for a, b in zip(python, compiled):
        assert np.allclose(a, b, rtol=1e-12, atol=0.0)
    assert programs[0] <= 2 * (runtime._ORDERS + 1) and programs[1:] == [0, 0, 0]
