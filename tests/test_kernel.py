"""The loop that takes steps is one program for every model.

The step code of ``Solvers/transient/stepping.py`` is read once, into a program that
reads what it has to know of a model as it runs. It is kept with the package as it
was read, in ``Solvers/transient/stepping.code``, so that no model waits for it to be
read. After a change to ``stepping.py`` or to a file of ``Engine/compiler``, write
it out again:

    python -c "from fullflow.Engine.compiler import kernel; kernel.write()"

The program that is kept is used only while those files are the ones it was read
from. With other files the step code is read where it is first needed, which costs
that solve about a tenth of a second and gives the same numbers.
"""

import sys
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("llvmlite")

import models
from fullflow import Component, Network, State, StateArray, Transient
from fullflow.Engine.compiler import background, cache, jit, kernel, program
from fullflow.Solvers.transient import stepping


@pytest.fixture
def fresh(tmp_path, monkeypatch):
    """Nothing kept, and no program taken yet, as in a new process in a new folder."""
    monkeypatch.setattr(cache, "FOLDER", tmp_path / "kept")
    monkeypatch.setattr(kernel, "_program", None)
    monkeypatch.setattr(kernel, "_usable", True)
    yield tmp_path


def tracks(result):
    return {name: np.asarray(track["values"], dtype=float) for name, track in result["tracked"].items()}


def same(a, b):
    return a.keys() == b.keys() and all(np.array_equal(a[name], b[name]) for name in a)


def decay_tracks(rate=3.0, **named):
    network, _ = models.decay(rate=rate)
    return tracks(Transient(network).solve(dt=0.01, t_final=1.0, history="tracked", verbose=False, **named))


def loop_of(solver):
    return solver._cache().__dict__["_plain_steps"][1]


# ---- The program that is kept with the package -------------------------------------------

def test_the_program_kept_with_the_package_is_read_from_the_files_as_they_are():
    """Fails after a change to the step code or the compiler: write the program out again, as said above."""
    assert kernel._unpack(kernel.kept_file().read_bytes(), kernel.sources()) is not None


def test_the_program_kept_with_the_package_is_what_reading_gives():
    import json

    data = kernel.kept_file().read_bytes()
    head = json.loads(data[len(kernel._MARK):].partition(b"\n")[0])
    if tuple(head["python"]) != sys.version_info[:2]:
        pytest.skip("written on another Python, whose reading may number its values otherwise")
    kept = kernel._unpack(data, kernel.sources())
    assert kept is not None and kept == kernel.read()


def test_a_program_of_other_files_or_of_other_bytes_is_not_taken():
    data = kernel.kept_file().read_bytes()
    assert kernel._unpack(data) is not None
    assert kernel._unpack(data, "0" * 64) is None
    assert kernel._unpack(data[:-9]) is None
    assert kernel._unpack(b"") is None and kernel._unpack(None) is None
    assert kernel._unpack(b"x" + data) is None
    # What it says of the room for the loop's own arrays, and of what it calls, is part of it.
    import json

    head, _, body = data[len(kernel._MARK):].partition(b"\n")
    for change in (lambda said: said["sites"].__setitem__(4, [1]), lambda said: said["links"].reverse()):
        said = json.loads(head)
        change(said)
        assert kernel._unpack(kernel._MARK + json.dumps(said).encode() + b"\n" + body) is None


def test_no_model_waits_for_the_step_code_to_be_read(fresh, monkeypatch):
    read = []
    monkeypatch.setattr(kernel, "read", lambda: read.append(1))
    entries = []
    entry = program.CompiledTransient.entry

    def watched(self, function, arguments):
        entries.append(function.__name__)
        return entry(self, function, arguments)

    monkeypatch.setattr(program.CompiledTransient, "entry", watched)
    decay_tracks()
    assert not read
    assert not {"run", "attempt", "settle"} & set(entries)


def test_without_the_kept_program_the_step_code_is_read_once_and_kept_in_the_folder(fresh, monkeypatch):
    usual = decay_tracks()
    monkeypatch.setattr(kernel, "kept_file", lambda: fresh / "none")
    monkeypatch.setattr(kernel, "_program", None)
    reads = []
    real = kernel.read
    monkeypatch.setattr(kernel, "read", lambda: reads.append(1) or real())
    assert same(usual, decay_tracks())
    assert reads == [1]
    # Another process in the same folder takes it from there.
    monkeypatch.setattr(kernel, "_program", None)
    assert same(usual, decay_tracks())
    assert reads == [1]


def test_a_kept_program_that_llvm_does_not_take_is_read_instead(fresh, monkeypatch):
    """As with an LLVM that reads another form of program text than the one the program was written in."""
    usual = decay_tracks()
    _, links, sites = kernel.program()
    other = fresh / "stepping.code"
    other.write_bytes(kernel._pack((f'target triple = "{jit.triple()}"\nthis is no program', links, sites),
                                   kernel.sources()))
    monkeypatch.setattr(kernel, "kept_file", lambda: other)
    monkeypatch.setattr(kernel, "_program", None)
    assert "no program" in kernel.program()[0]
    assert same(usual, decay_tracks())
    assert "no program" not in kernel.program()[0] and not kernel._usable


# ---- Every model its own plan and its own rows ---------------------------------------------

def test_two_models_in_one_process_each_call_their_own_rows():
    alone = decay_tracks(3.0), decay_tracks(0.5)
    first, _ = models.decay(rate=3.0)
    second, _ = models.decay(rate=0.5)
    solvers = Transient(first), Transient(second)
    starts = first.snapshot(), second.snapshot()
    for _ in range(3):
        for solver, start, expected in zip(solvers, starts, alone):
            solver.network.restore(start)
            assert same(expected, tracks(solver.solve(dt=0.01, t_final=1.0, history="tracked", verbose=False)))
    assert loop_of(solvers[0]).stepper is not loop_of(solvers[1]).stepper


def test_two_models_keep_their_own_rows_on_the_faster_code(monkeypatch):
    """One build of the step program is made for everyone who asks, and each gets code of its own from it."""
    monkeypatch.setattr(program.Function, "cost", lambda self: 0.0)
    alone = decay_tracks(3.0), tracks(Transient(models.oscillator()[0]).solve(
        dt=0.01, t_final=1.0, history="tracked", verbose=False))
    first, _ = models.decay(rate=3.0)
    second = models.oscillator()[0]
    solvers = Transient(first), Transient(second)
    starts = first.snapshot(), second.snapshot()

    def both():
        for solver, start, expected in zip(solvers, starts, alone):
            solver.network.restore(start)
            assert same(expected, tracks(solver.solve(dt=0.01, t_final=1.0, history="tracked", verbose=False)))

    both()
    both()
    assert background.wait()
    both()
    both()
    loops = [loop_of(solver) for solver in solvers]
    steppers = [loop.stepper for loop in loops]
    assert all(stepper.library.thorough for stepper in steppers)
    # Code that is loaded is pointed at one model's functions: no two functions share it.
    libraries = [function.library for loop in loops for function in (loop.stepper, loop.attempt, loop.settler)
                 if function is not None]
    assert len({id(library) for library in libraries}) == len(libraries)
    for loop in loops:
        plain = loop.compiled.plain
        assert loop.stepper.links["plain"] == program.ctypes.cast(plain.call, program.ctypes.c_void_p).value


class Pair(Component):
    def __init__(self, name: str, network: Network, x: State, y: State, dx: State = None, dy: State = None):
        self.setup()

    def evaluate_states(self):
        self.dx.value = -2.0 * self.x.value + self.y.value
        self.dy.value = self.x.value - 3.0 * self.y.value * abs(self.y.value)

    @property
    def dynamics(self):
        return [(self.x, self.dx), (self.y, self.dy)]


def pair():
    network = Network("Pair")
    x, y = State(1.0), State(0.5)
    Pair("Pair", network, x=x, y=y)
    network.track("x", x)
    return network, x, y


def test_two_step_loops_of_one_model_each_read_their_own_plan():
    """What is followed decides what a loop records: a model solved two ways has two loops on one program."""
    network, x, y = pair()
    solver = Transient(network)
    start = network.snapshot()

    def tracked():
        network.restore(start)
        return tracks(solver.solve(dt=0.02, t_final=1.0, history="tracked", verbose=False))

    def stored():
        network.restore(start)
        result = solver.solve(dt=0.02, t_final=1.0, history="minimal", verbose=False,
                              store={"out": {"y": (y, "trace"), "x": (x, "trace")}})
        return {name: np.asarray(result["out"][name], dtype=float) for name in ("x", "y")}

    first = tracked()
    kept = stored()
    one = loop_of(solver)
    assert same(first, tracked())
    other = loop_of(solver)
    assert one is not other and one.compiled is other.compiled
    assert one.stepper.given is not other.stepper.given
    for _ in range(2):
        again = stored()
        assert np.array_equal(again["y"], kept["y"]) and np.array_equal(again["x"], kept["x"])
        assert same(first, tracked())
    assert np.array_equal(kept["x"][-len(first["x"]):], first["x"][-len(kept["x"]):])


# ---- What the cells hold ---------------------------------------------------------------------

def test_the_cells_hold_each_plan_and_its_tables():
    network, _, _ = pair()
    solver = Transient(network)
    solver.solve(dt=0.02, t_final=0.2, history="tracked", verbose=False)
    loop = loop_of(solver)
    cells = loop.stepper.given[kernel.PLAN]
    layout = kernel.Cells(stepping)
    plan = loop.plan

    def cell(record, name):
        base = 0 if record is plan else layout.records["single" if record is plan.single else "settle"]
        return int(cells[base + layout.fields[name][1]])

    assert cell(plan, "n") == 2 and cell(plan, "m") == 2
    assert cell(plan, "max_iterations") == plan.max_iterations
    assert cell(plan.single, "max_iterations") == plan.single.max_iterations != plan.max_iterations
    start = cell(plan, "unknowns")
    assert list(cells[start:start + 2]) == list(plan.unknowns)
    assert np.array([cell(plan, "rebuild_cost")], dtype=np.int64).view(np.float64)[0] == plan.rebuild_cost
    # Every array the loop shares with Python starts where the layout has it.
    for name, slot in loop.work_slots.items():
        assert int(cells[layout.work + layout.arrays[name][0]]) == slot.offset
    # The loop's own arrays lie one after the other, each as long as the largest plan asks for.
    sites = kernel.program()[2]
    starts = [int(cells[layout.sites + index]) for index in range(len(sites))]
    lengths = [int(np.prod([item if isinstance(item, int) else getattr(plan, item) for item in shape]))
               for shape in sites]
    assert starts == [sum(max(length, 1) for length in lengths[:index]) for index in range(len(sites))]
    assert len(loop.stepper.given[kernel.SCRATCH]) >= starts[-1] + lengths[-1]


def test_every_field_the_code_reads_is_one_the_plan_names():
    names = {name for name, _ in stepping.FIELDS}
    assert len(names) == len(stepping.FIELDS)
    assert not names & set(stepping.RECORDS) and not names & set(stepping.CALLS)
    assert len({name for name, _ in stepping.WORK}) == len(stepping.WORK)


# ---- Sums as NumPy adds them -------------------------------------------------------------------

@pytest.mark.parametrize("count", [65, 72, 79, 127, 128, 129, 130, 143, 144, 199, 200, 247, 248])
def test_a_long_sum_is_added_in_numpy_s_order(count):
    """The Python solver adds the products of a matrix and a vector so; the loop gives the same digits."""
    numbers = np.random.default_rng(count).normal(size=count) * 10.0 ** np.random.default_rng(1).uniform(-8, 8, count)
    assert stepping._sum(SimpleNamespace(n=count), numbers) == numbers.sum()
    assert count <= stepping.LARGEST


class Chain(Component):
    def __init__(self, name: str, network: Network, level: StateArray, rate: StateArray = None, push: State = 0.0):
        self.setup()

    def evaluate_states(self):
        x = self.level.value
        left = np.concatenate(([self.push.value], x[:-1]))
        right = np.concatenate((x[1:], [0.2]))
        self.rate.value = -0.8 * x * np.abs(x) + 3.0 * (left - x) + 1.5 * (right - x) * (right - x)

    @property
    def dynamics(self):
        return [(self.level[i], self.rate[i]) for i in range(len(self.level))]


@pytest.mark.parametrize("count", [3, 70, 140])
def test_a_model_of_any_size_up_to_the_largest_takes_its_steps_in_the_loop(count):
    """Short, between 64 and 128, and above: the three ways the loop adds the products of an update."""
    network = Network("Chain")
    level = StateArray([1.0 + 0.5 * np.sin(0.7 * i) for i in range(count)])
    Chain("Chain", network, level=level, push=State(2.0))
    network.track("last", level[count - 1])
    solver = Transient(network)
    start = network.snapshot()
    first = tracks(solver.solve(dt=0.02, t_final=0.6, history="tracked", verbose=False))
    assert loop_of(solver).stepper is not None
    assert solver.work_statistics["scipy_solves"] == 0
    network.restore(start)
    assert same(first, tracks(solver.solve(dt=0.02, t_final=0.6, history="tracked", verbose=False)))
    # Backward Euler on the same steps, solved to rounding by NumPy.
    x = np.array([1.0 + 0.5 * np.sin(0.7 * i) for i in range(count)])

    def rate(x):
        left = np.concatenate(([2.0], x[:-1]))
        right = np.concatenate((x[1:], [0.2]))
        return -0.8 * x * np.abs(x) + 3.0 * (left - x) + 1.5 * (right - x) * (right - x)

    for _ in range(30):
        new = x.copy()
        for _ in range(60):
            residual = new - x - 0.02 * rate(new)
            jacobian = np.empty((count, count))
            for j in range(count):
                moved = new.copy()
                moved[j] += 1e-7
                jacobian[:, j] = ((moved - x - 0.02 * rate(moved)) - residual) / 1e-7
            new = new - np.linalg.solve(jacobian, residual)
        x = new
    assert abs(first["last"][-1] - x[-1]) < 1e-6 * max(abs(x[-1]), 1.0)
