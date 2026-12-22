"""Code that a value of the solve may or may not run: what it changes, what it raises, what it leaves to Python.

Where a test on a value of the solve decides which way the code goes, both ways are
read and compiled. A list the function made is one object while it is read, so a change
of it on one way must not show on the other. A way that cannot be compiled is left to
Python, which takes the whole step when the model goes that way; the others stay
compiled. And what a ``try`` catches while the code is read is caught as Python
catches it: after everything that came before it, and only where Python gets there.
"""

import numpy as np
import pytest

pytest.importorskip("llvmlite")

from fullflow import Component, Network, State, Transient
from fullflow.Engine import runtime
from fullflow.Solvers.transient import operations


class Clock(Component):
    def __init__(self, name, network, x, x_dot=None):
        self.setup()

    def evaluate_states(self):
        self.x_dot.value = 1.0

    @property
    def dynamics(self):
        return [(self.x, self.x_dot)]


# ---- what a function made, changed on one side of a test ----
class Appended(Component):
    def __init__(self, name, network, x, out=None):
        self.setup()

    def evaluate_states(self):
        items = [1.0]
        if self.x.value > 0.45:
            items.append(2.0 * self.x.value)
        self.out.value = float(sum(items))


class Keyed(Component):
    def __init__(self, name, network, x, out=None):
        self.setup()

    def evaluate_states(self):
        found = {"a": 1.0}
        if self.x.value > 0.45:
            found["b"] = 3.0 * self.x.value
        self.out.value = float(sum(found.values()))


class Advanced(Component):
    def __init__(self, name, network, x, out=None):
        self.setup()

    def evaluate_states(self):
        numbers = iter((1.0, 2.0, 4.0))
        total = next(numbers)
        if self.x.value > 0.45:
            total += next(numbers)
        self.out.value = total + next(numbers)


class Gathered(Component):
    """A list made before a loop that is kept as a loop, and appended to in it."""

    def __init__(self, name, network, x, out=None):
        self.setup()

    def evaluate_states(self):
        items = []
        count = 0
        while count < 3.0 * self.x.value:
            items.append(1.0)
            count += 1
        self.out.value = float(len(items)) + count


class BothSides(Component):
    """Each side makes and changes a list of its own."""

    def __init__(self, name, network, x, out=None):
        self.setup()

    def evaluate_states(self):
        if self.x.value > 0.45:
            items = [self.x.value]
            items.append(2.0)
        else:
            items = [3.0]
            items.append(self.x.value)
            items.append(1.0)
        self.out.value = float(sum(items))


# ---- a side that is left to Python ----
class Noted(Component):
    def __init__(self, name, network, x, low, high, out=None):
        self.notes = []
        self.setup()

    def evaluate_states(self):
        if self.low.value < self.x.value < self.high.value:
            self.notes.append(self.x.value)
        self.out.value = 1.0 + self.x.value


class NotedInside(Component):
    """The list lies inside a dictionary the component holds."""

    def __init__(self, name, network, x, low, high, out=None):
        self.log = {"notes": [], "kind": "plain"}
        self.setup()

    def evaluate_states(self):
        if self.low.value < self.x.value < self.high.value:
            self.log["notes"].append(self.x.value)
        self.out.value = 1.0 + self.x.value


class Early(Component):
    """A return on a side that then turns out not to compile."""

    def __init__(self, name, network, x, out=None):
        self.notes = []
        self.setup()

    def evaluate_states(self):
        if self.x.value > 0.35:
            if self.x.value > 0.65:
                self.out.value = 5.0
                return
            self.notes.append("between")
        self.out.value = 1.0 + self.x.value


class Broken(Component):
    """A break on a side that then turns out not to compile."""

    def __init__(self, name, network, x, out=None):
        self.notes = []
        self.setup()

    def evaluate_states(self):
        total = 0.0
        for index in range(4):
            if self.x.value > 0.35:
                if self.x.value > 0.65 + 0.1 * index:
                    total += 10.0
                    break
                self.notes.append("between")
            total += 1.0 + self.x.value
        self.out.value = total


# ---- try ----
class TryStore(Component):
    def __init__(self, name, network, x, out=None):
        self.table = {"a": 1.0}
        self.setup()

    def evaluate_states(self):
        self.out.value = 0.0
        try:
            self.out.value = 5.0 + self.x.value
            y = self.table["missing"]
            self.out.value = y
        except KeyError:
            pass


class TryName(Component):
    def __init__(self, name, network, x, out=None):
        self.table = {"a": 1.0}
        self.setup()

    def evaluate_states(self):
        value = 1.0
        try:
            value = 2.0 * self.x.value
            y = self.table["missing"]
            value = y
        except KeyError:
            pass
        self.out.value = value


class TryBreak(Component):
    def __init__(self, name, network, x, out=None):
        self.table = {"a": 1.0}
        self.setup()

    def evaluate_states(self):
        total = 0.0
        for index in range(4):
            try:
                if self.x.value > 0.25 + 0.2 * index:
                    break
                value = self.table["missing"]
            except KeyError:
                value = 1.0
            total += value
        self.out.value = total


class TryFirst(Component):
    def __init__(self, name, network, x, out=None):
        self.table = {"a": 1.0}
        self.setup()

    def evaluate_states(self):
        try:
            value = self.table["missing"]
        except KeyError:
            value = 3.0 * self.x.value
        finally:
            scale = 2.0
        self.out.value = scale * value


class TryList(Component):
    """A list of the function's own is changed before the statement that raises."""

    def __init__(self, name, network, x, out=None):
        self.table = {"a": 1.0}
        self.setup()

    def evaluate_states(self):
        items = [1.0]
        try:
            items.append(self.x.value)
            items.append(self.table["missing"])
        except KeyError:
            items.append(10.0)
        self.out.value = float(sum(items))


class TrySide(Component):
    """The statement that raises lies on one side of a test on a value of the solve."""

    def __init__(self, name, network, x, out=None):
        self.table = {"a": 1.0}
        self.setup()

    def evaluate_states(self):
        try:
            if self.x.value > 0.45:
                y = self.table["missing"]
            else:
                y = 1.0
        except KeyError:
            y = 2.0
        self.out.value = y


class TryArm(Component):
    def __init__(self, name, network, x, out=None):
        self.table = {"a": 1.0}
        self.setup()

    def evaluate_states(self):
        try:
            y = 1.0 if self.x.value < 0.45 else self.table["missing"]
        except KeyError:
            y = 2.0
        self.out.value = y


class TryAnd(Component):
    def __init__(self, name, network, x, out=None):
        self.table = {"a": 1.0}
        self.setup()

    def evaluate_states(self):
        try:
            y = 1.0 if (self.x.value > 0.45 and self.table["missing"] > 0.0) else 3.0
        except KeyError:
            y = 2.0
        self.out.value = y


class TryCallee(Component):
    """The function called returns on a test, and raises after it."""

    def __init__(self, name, network, x, out=None):
        self.table = {"a": 1.0}
        self.setup()

    def pick(self):
        if self.x.value < 0.45:
            return 1.0
        return self.table["missing"]

    def evaluate_states(self):
        try:
            y = self.pick()
        except KeyError:
            y = 2.0
        self.out.value = y


class TryLoop(Component):
    """A loop inside the try leaves on a test, and raises on a later turn."""

    def __init__(self, name, network, x, out=None):
        self.table = {0: 1.0, 1: 2.0}
        self.setup()

    def evaluate_states(self):
        total = 0.0
        try:
            for index in range(4):
                if self.x.value > 0.25 + 0.2 * index:
                    break
                total += self.table[index]
        except KeyError:
            total += 100.0
        self.out.value = total


class TryWhile(Component):
    """A loop that is kept as a loop raises in its body."""

    def __init__(self, name, network, x, out=None):
        self.table = {"a": 1.0}
        self.setup()

    def evaluate_states(self):
        total = 0.0
        try:
            count = 0
            while count < 3.0 * self.x.value - 1.0:
                total += self.table["missing"]
                count += 1
        except KeyError:
            total = 50.0
        self.out.value = total


class SideRaises(Component):
    """No try: Python raises where it takes the side."""

    def __init__(self, name, network, x, out=None):
        self.table = {"a": 1.0}
        self.setup()

    def evaluate_states(self):
        if self.x.value > 2.0:
            self.out.value = self.table["missing"]
        else:
            self.out.value = 1.0 + self.x.value


def solved(kind, compiled, steps=10, dt=0.1, solves=1, **numbers):
    """(the track of ``out``, the part, the solver) after ``solves`` solves of one ``kind`` beside a clock."""
    saved = runtime.COMPILED
    runtime.COMPILED = compiled
    try:
        network = Network("Check")
        x = State(0.0)
        Clock("Clock", network, x=x)
        part = kind("Part", network, x=x, **{name: State(value) for name, value in numbers.items()})
        network.track("out", part.out)
        solver = Transient(network)
        start = network.snapshot()
        for _ in range(solves):
            network.restore(start)
            result = solver.solve(dt=dt, t_final=dt * steps, history="tracked")
    finally:
        runtime.COMPILED = saved
    return np.array(result["tracked"]["out"]["values"]), part, solver


def code_of(solver):
    entry = solver._cache().__dict__.get("_compiled_transient")
    return entry[1] if entry is not None else None


def handed_back(solver):
    """Steps the compiled step loop tried and handed back to the general solver."""
    found = solver._cache().__dict__.get("_plain_steps")
    special = getattr(found[1] if found else None, "special", None)
    return sum(special.leaves.values()) if special is not None else 0


def same_as_python(kind, **options):
    python, _, _ = solved(kind, False, **options)
    compiled, part, solver = solved(kind, True, **options)
    assert np.array_equal(python, compiled), (python, compiled)
    return part, solver


# ---- What a function made, changed on one way only -------------------------------------
@pytest.mark.parametrize("kind", [Appended, Keyed, Advanced])
def test_a_change_on_one_side_of_a_test_does_not_show_on_the_other(kind):
    """The side that changes the list goes to Python; the other side stays compiled."""
    _, solver = same_as_python(kind)
    code = code_of(solver)
    assert code is not None and not code.python_steps and code.python_branches


def test_a_list_appended_to_in_a_loop_that_is_kept_as_a_loop_grows_with_every_turn():
    same_as_python(Gathered)


def test_each_side_may_change_a_list_of_its_own():
    same_as_python(BothSides)


# ---- A side that is left to Python -----------------------------------------------------
def test_a_side_left_to_python_for_a_few_steps_leaves_the_others_compiled():
    part, solver = same_as_python(Noted, steps=100, dt=0.01, low=0.25, high=0.3)
    code = code_of(solver)
    assert code is not None and not code.python_steps and code.python_branches
    assert part.notes
    # The steps outside the band ran on the compiled step loop.
    assert handed_back(solver) <= 8


def test_a_side_left_to_python_at_every_step_is_not_tried_at_every_step():
    """Every try costs the work of handing the step back: after three in a row, Python takes more and more steps untried."""
    part, solver = same_as_python(Noted, steps=400, dt=0.0025, low=-1.0, high=9.0)
    assert code_of(solver) is not None and part.notes
    most = 3 + 400 // operations.REST + 8
    assert handed_back(solver) <= most
    assert solver.step_solver.engine_statistics["python_points"] <= 4 * most


def test_the_code_is_tried_again_once_the_model_has_left_the_side():
    """In the band for the first quarter of the solve, and on the compiled step loop after it."""
    _, solver = same_as_python(Noted, steps=800, dt=0.00125, low=-1.0, high=0.25)
    lane = solver._cache().__dict__["_plain_steps"][1]
    assert lane.failed == 0 and lane.rest == 0
    assert handed_back(solver) <= 3 + 200 // operations.REST + 8


@pytest.mark.parametrize("kind", [Noted, NotedInside])
def test_what_python_changes_on_its_side_does_not_put_the_code_out_of_date(kind):
    """The list grows whenever Python takes the side. The code never reads it, and is kept."""
    saved = runtime.COMPILED
    runtime.COMPILED = True
    try:
        network = Network("Check")
        x = State(0.0)
        Clock("Clock", network, x=x)
        part = kind("Part", network, x=x, low=State(0.25), high=State(0.45))
        solver = Transient(network)
        codes = []
        # The first solve ends before the band, the second goes through it, and the third
        # starts with the list as the second left it.
        for end in (0.2, 1.0, 2.0):
            solver.solve(dt=0.1, t_final=end, history="tracked")
            codes.append(code_of(solver))
    finally:
        runtime.COMPILED = saved
    assert codes[0] is not None and codes[1] is codes[0] and codes[2] is codes[0]
    assert len(part.notes if kind is Noted else part.log["notes"]) >= 2


@pytest.mark.parametrize("kind", [Early, Broken])
def test_a_return_or_a_break_on_a_side_that_goes_to_python_is_not_kept(kind):
    """The side returns, or leaves its loop, before the statement that cannot be compiled."""
    _, solver = same_as_python(kind)
    code = code_of(solver)
    assert code is not None and not code.python_steps and code.python_branches


def test_a_side_that_raises_while_it_is_read_is_left_to_python():
    """Python raises there only when the model takes the side, which this solve never does."""
    _, solver = same_as_python(SideRaises)
    code = code_of(solver)
    assert code is not None and not code.python_steps and code.python_branches


# ---- try --------------------------------------------------------------------------------
@pytest.mark.parametrize("kind", [TryStore, TryName, TryBreak, TryFirst, TryList])
def test_what_came_before_the_error_is_kept_as_python_keeps_it(kind):
    """A State stored, a name given, a loop left, a list changed: all before the statement that raises."""
    _, solver = same_as_python(kind)
    code = code_of(solver)
    assert code is not None and not code.python_steps and not code.python_branches


def test_an_error_on_one_side_of_a_test_is_caught_only_on_that_side():
    _, solver = same_as_python(TrySide)
    code = code_of(solver)
    assert code is not None and not code.python_steps and code.python_branches


@pytest.mark.parametrize("kind", [TryArm, TryAnd, TryCallee, TryLoop, TryWhile])
def test_an_error_that_python_raises_on_some_ways_only_is_left_to_python(kind):
    """In a conditional expression, after ``and``, after a return on a test, in a loop: Python runs the component."""
    _, solver = same_as_python(kind)
    code = code_of(solver)
    assert code is None or code.python_steps


class Watch(Component):
    """Logs the times at which a pressure is above a limit."""

    def __init__(self, name, network, pressure, limit, time, factor=None):
        self.exceeded = []
        self.setup()

    def evaluate_states(self):
        if self.pressure.value > self.limit.value:
            self.exceeded.append(self.time.value)
            self.factor.value = 1.5
        else:
            self.factor.value = 1.0


class Lagging(Component):
    """A pressure that follows a command with a lag; its leak is scaled by a factor."""

    def __init__(self, name, network, pressure, command, factor, pressure_dot=None):
        self.setup()

    def evaluate_states(self):
        self.pressure_dot.value = (20.0 * (self.command.value - self.pressure.value)
                                   - 0.1 * self.factor.value * self.pressure.value)

    @property
    def dynamics(self):
        return [(self.pressure, self.pressure_dot)]


def test_short_visits_to_python_do_not_add_up_to_a_solve_in_python(monkeypatch):
    """Above its limit for two steps in every forty: the steps between two visits do not count as a row of them."""
    from fullflow import Sequence
    from fullflow.Solvers.transient import lane

    pulses = 30
    times, values, t = [0.0], [1.0], 0.0
    for _ in range(pulses):
        times += [t + 0.36, t + 0.37, t + 0.41, t + 0.42]
        values += [1.0, 9.0, 9.0, 1.0]
        t += 0.42
    network = Network("Pulses")
    pressure, command = State(1.0), State(1.0)
    Sequence("Command", network, target=command, times=times, values=values)
    watch = Watch("Watch", network, pressure=pressure, limit=5.0, time=network.time)
    Lagging("Bottle", network, pressure=pressure, command=command, factor=watch.factor)
    network.track("pressure", pressure)
    taken = [0]
    run = lane.Lane.run

    def counted(self, *arguments, **named):
        steps = run(self, *arguments, **named)
        taken[0] += steps
        return steps

    monkeypatch.setattr(lane.Lane, "run", counted)
    solver = Transient(network)
    solver.solve(dt=0.01, t_final=t, history="tracked")
    steps = round(t / 0.01)
    assert watch.exceeded
    # All but the steps of each visit, the one after it and one of rest.
    assert taken[0] >= steps - 5 * pulses
