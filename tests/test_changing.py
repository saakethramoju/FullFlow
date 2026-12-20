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
