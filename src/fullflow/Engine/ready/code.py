"""The code of a model as lists of operations, in place of code that is made for it.

``Code`` stands where ``compiler.program.CompiledTransient`` stands: it lays the
model's numbers out in the same buffers, gives the same rows, and makes the
same entries for the step loop and for the steps that Python directs. Nothing
is compiled for it. Each class is read once (``reader``), its operations are
given to each component by saying where its numbers lie, and the evaluator
that comes with the package runs them (``engine.c``).

A model that holds something this cannot take raises ``Refused`` while it is
made, and is left to the code that there was before.
"""

from __future__ import annotations

import ctypes
import functools
import math
import operator
import struct
import time
import types
import weakref

import numpy as np

from fullflow.Solvers import clock as _clock
from fullflow.Engine import interrupts
from fullflow.Engine.commands import CommandNumber, numbers_of
from fullflow.Engine.compiler import drivers
from fullflow.Engine.compiler.layout import CHOICE, Layout
from fullflow.Engine.expressions import BinaryExpression, ValueReference
from fullflow.System.Component import Component
from fullflow.System.State import State, resolve_numeric
from fullflow.System.StateArray import StateArray

from . import library, memories, native, ops
from .fold import folded
from .native import CALLED
from .reader import (VALUE, Later, Loop, Unread, arrays, array_of, at, chosen_options, fits, holds, is_states,
                     numbers_taken, read, read_function, read_law, read_script, step)

depends = Later("depends")
# The buffers a function is given, in their order; ``compiler.kernel.BUFFERS`` is the same list.
BUFFERS = ("values", "values_t", "previous", "second", "x", "x_t", "out", "out_t", "scalars",
           "held_out", "keep_values", "keep_previous", "keep_second", "work", "plan", "scratch")
_NO_PLAN = np.zeros(1, dtype=np.int64)
_NO_SCRATCH = np.zeros(1)

_FORMULA = {operator.add: ops.ADD, operator.sub: ops.SUB, operator.mul: ops.MUL, operator.truediv: ops.DIV,
            operator.pow: ops.POW}
# ``math.floor``, ``ceil`` and ``trunc`` give whole numbers, which Python works with in another way.
_MATH = {getattr(math, name): number for name, number in ops.MATH_NUMBER.items()
         if hasattr(math, name) and name not in ("floor", "ceil", "trunc")}
# What a class may not have of its own, beside its evaluation and its equations.
_PLAIN = ("pre_evaluation", "set_transient_context", "_apply_due_commands", "_commit_commands",
          "_clear_command_pending", "_export_attributes", "__getattribute__", "__getattr__", "__setattr__")
_CHOSEN = "a State that holds one of several texts, read as a number"
# What is read of a class: its evaluation, the rates it declares and its other equations.
_READ = ("evaluate_states", "dynamics", "balances")


def _defined(kind, name):
    """What the classes of ``kind`` hold under ``name``, as it lies there: no object is asked for it."""
    for base in kind.__mro__:
        if name in base.__dict__:
            return base.__dict__[name]
    return None


def _bits(value):
    """A number as its eight bytes: a number that is none keeps its sign, and zero its own."""
    return struct.pack("<d", float(value))


def _unchanged(now, before):
    """Whether one of the things that decided the operations is still what it was.

    A number of another kind or another sign of zero is another one: a function may tell them apart. Of
    anything that is no plain value only the object itself counts, as an array does not say in one word
    whether it equals another.
    """
    if now is before:
        return True
    kind = type(now)
    if kind is not type(before):
        return False
    if kind is float:
        return _bits(now) == _bits(before)
    if kind is tuple:
        return len(now) == len(before) and all(map(_unchanged, now, before))
    return kind in (int, str, bytes) and now == before


def _lambdas():
    """The code of the formulas that ``State`` makes with a function of its own: of one value, its negative, its size."""
    probe = State(1.0)
    return probe.sqrt()._expr.__code__, (-probe)._expr.__code__, abs(probe)._expr.__code__


_UNARY, _NEGATIVE, _ABSOLUTE = _lambdas()


@functools.cache
def _array_lambdas():
    """The code of the formulas that ``State`` makes of an array, and of what a member of a ``StateArray`` follows."""
    probe = State(np.ones((2, 2)))
    group = StateArray.full((2,), 1.0).derive_from(State(np.ones(2)))
    return {probe.T._expr.__code__: "T", probe.norm()._expr.__code__: "norm", probe.sum()._expr.__code__: "sum",
            probe.mean()._expr.__code__: "mean", probe.at(0)._expr.__code__: "at",
            group._flat_members[0]._expr.__code__: "member"}


_PRODUCTS = {np.dot: lambda to, a, b: arrays.matmul(to, a, b, dot=True),
             np.matmul: lambda to, a, b: arrays.matmul(to, a, b), np.cross: lambda to, a, b: arrays.cross(to, a, b)}


def _cells_of(function):
    """What a function has of the function around it, by name."""
    return dict(zip(function.__code__.co_freevars, (cell.cell_contents for cell in function.__closure__ or ())))


def _source_of(member):
    """What the members of a ``StateArray`` follow, by the formula of one of them: (the array, which number of it)."""
    cells = _cells_of(member)
    return _cells_of(cells["values"])["source"], (member.__defaults__ or (cells.get("index"),))[0]


class Refused(Exception):
    """This model is left to the code that there was before; the message says why."""


class Missed(Refused):
    """A component reads what a later one gives; ``trace`` holds what the order of the components did not follow."""

    def __init__(self, trace):
        super().__init__("a component that reads what a later one gives")
        self.trace = trace


class Entry:
    """One of a model's lists of operations, or one of the step loop's functions for it."""

    __slots__ = ("number", "loop", "given", "called")

    def __init__(self, number=None, loop=None, given=None, called=None):
        self.number, self.loop, self.given = number, loop, given
        self.called = called               # which list the loop calls by each of its names


class _Assumes:
    """Stands where the assumptions of an entry stand: this code reads every number as it runs."""

    guards = {}
    known_reads = frozenset()

    @staticmethod
    def guards_hold(every=True):
        return True


class _Outside(ctypes.Structure):
    _fields_ = [("inputs", ctypes.c_int64), ("outputs", ctypes.c_int64), ("into", ctypes.c_void_p),
                ("out", ctypes.c_void_p), ("memo", ctypes.c_void_p), ("stamps", ctypes.c_int64 * 2),
                ("clock", ctypes.c_int64)]


_PYTHON = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_int64)


class _Row:
    """Where the numbers of an array that a State holds lie."""

    __slots__ = ("start", "stop", "shape")

    def __init__(self, start, stop, shape):
        self.start, self.stop, self.shape = start, stop, shape


class _InPython:
    """A method of a component that the evaluator cannot read, run in Python where its inputs are new."""

    what = "it runs"

    def __init__(self, component, number, found, why):
        self.component, self.number, self.why = component, number, why
        self.reads, self.gives = list(found.reads.values()), list(found.gives.values())
        # The States that follow a formula, and the rates it reads: each is given its number while it
        # runs, in place of its formula.
        self.formulas, self.rates = list(found.formulas.values()), list(found.rates.values())
        self._followed = self.formulas + [state.derivative for state in self.rates]
        self.attributes, self.fixed = found.attributes, list(found.fixed.values())
        self._arrays = [component.__dict__[name] for name in found.arrays]
        self.outputs = []
        for state in self.gives:
            size = int(np.prod(state._array_shape)) if state._array_shape else None
            self.outputs.extend([("gives", id(state))] if size is None else
                                [("gives", id(state), index) for index in range(size)])
        # The States that it gives on some ways only: on the others each keeps what the run holds for it,
        # so that is read as well.
        self.kept_on = list(found.kept_on.values())
        self.kept_places = frozenset()      # where those lie among the values
        self.reads_given = not found.gives.keys().isdisjoint(found.reads)
        self.places = ()        # where what it reads lies among the values
        self.taken = ()         # for each State that it reads: (a place among those, its kind) or a ``_Row`` of them
        self.out = ()           # where what it gives goes
        self.homes = ()         # where the States that it gives lie among the values, for each place of ``out``
        self.kept, self.whole, self.first, self.sources = {}, False, [], []
        self.calls = 0

    def give(self, values):
        """Run it for the numbers that ``values`` holds; 1 where it gives a number wherever it gives one.

        The States it reads and gives hold what they held before once it has run:
        the network keeps the point that the operations were last given back, as
        Python keeps the accepted point where a try fails.
        """
        before = [(state, state._value, state._expr) for state in self.reads + self.gives + self._followed]
        locked = [array for array in self._arrays if array.flags.writeable]
        places = self.places
        try:
            for array in locked:
                array.flags.writeable = False
            for state, taken in zip(self.reads, self.taken):
                if type(taken) is _Row:
                    state._value = values[list(places[taken.start:taken.stop])].reshape(taken.shape)
                    state._value.flags.writeable = False
                else:
                    state._value = taken[1](values[places[taken[0]]])
            for state, place in zip(self._followed, places[len(places) - len(self._followed):]):
                state._expr, state._value = None, float(values[place])
            self.calls += 1
            return self._run(values)
        finally:
            for array in locked:
                array.flags.writeable = True
            for state, value, formula in before:
                state._value, state._expr = value, formula

    def _run(self, values):
        out, homes, at = self.out, self.homes, 0
        given = []
        for state in self.gives:
            # What the run holds for it: a call that gives it nothing leaves that.
            shape = state._array_shape
            if shape:
                size = int(np.prod(shape))
                state._value = values[list(homes[at:at + size])].reshape(shape)
                given.append((state, _Row(at, at + size, shape)))
                at += size
            else:
                if type(state._value) in (float, bool):
                    state._value = type(state._value)(values[homes[at]])
                given.append((state, at))
                at += 1
        self.component.evaluate_states()
        for state, to in given:
            number = state._value
            if type(to) is _Row:
                if type(number) is not np.ndarray or number.shape != to.shape or number.dtype != np.float64:
                    return 0
                values[list(out[to.start:to.stop])] = number.ravel()
            elif type(number) in (float, bool, np.float64):
                values[out[to]] = number
            else:
                return 0
        return 1


class _EquationsInPython(_InPython):
    """A ``dynamics`` or ``balances`` that the evaluator cannot read, run in Python for the rates it declares."""

    writes = ()             # as what reading one leaves: it gives no State a value

    def __init__(self, component, number, found, why, balances):
        from fullflow.Solvers import equations

        super().__init__(component, number, found, why)
        self.what = "its balances run" if balances else "its dynamics runs"
        self._entries = equations._balance_entries if balances else equations._dynamic_entries
        self._entries_now = self._entries(component)
        # The States of each equation: the variable, and the one that is integrated.
        self.entries = [entry[:-1] if len(entry) == 3 else (entry[0], entry[0]) for entry in self._entries_now]
        self._entries_now = None
        self.outputs = [(self.what, index) for index in range(len(self.entries))]

    def _run(self, values):
        found = self._entries(self.component)
        if len(found) != len(self.entries):
            return 0
        for entry, (variable, state), place in zip(found, self.entries, self.out):
            if entry[0] is not variable or entry[-2] is not state:
                return 0
            number = entry[-1]
            if type(number) is not float:
                if not isinstance(number, (State, int, float, np.floating, np.integer)):
                    return 0
                number = resolve_numeric(number)
            values[place] = number
        return 1


class _Texts(tuple):
    """The texts a State can hold: called with the place of one among them, it gives that one."""

    __slots__ = ()

    def __call__(self, place):
        return self[int(place)]


class _Called:
    """A Lookup whose function the evaluator calls in Python: what it is called with, and how often it was."""

    def __init__(self, component, number):
        self.component = component
        self.number = number
        self.args = []          # each positional input: ("fixed", what it is) or ("number", which of ``sources``, its kind)
        self.kwargs = []        # (name, the same) of each input that is given by name
        self.sources = []       # what gives each number: a State, or an output of another Lookup
        self.first = []         # the Lookups that are called before it: it was given what they give as it was
        self.kept = {}          # what must stay as it was: output, or the way to a part of one -> a name, or a ``_Shape``
        self.outputs = []       # the outputs that are read as numbers, each by its name or by the way to a part of it
        self.kinds = {}         # output -> the kind of number it is where that is no float: Python tells them apart
        self.plain = True       # whether its inputs are taken as they are given, with no priority among them
        self.settled = True     # whether no positional input holds a number: the result is built for what they are
        self.places = ()        # where its inputs lie among the values
        self.out = ()           # where its outputs go
        self.followed = ()      # the inputs whose fallback is given their number at each evaluation
        self.whole = False      # whether another Lookup is given its result itself
        self.known = False      # whether all of this has been found out
        self.at = None          # (its inputs, evaluations of the Lookup, its result) of the last call
        self.calls = 0
        self._short = None      # (its places, its positional inputs, its inputs by name, which of them are numbers)
        self._built = None      # (the numbers of its positional inputs, the Lookup's structure) of its last ordinary evaluation

    def _planned(self):
        """How its inputs are put together, worked out once for its places: most are numbers, or never change."""
        places = self.places
        if all(how[0] == "fixed" for how in self.args) and all(how[0] in ("fixed", "number") for _, how in self.kwargs):
            self._short = (places, [how[1] for how in self.args],
                           {name: how[1] if how[0] == "fixed" else None for name, how in self.kwargs},
                           [(name, places[how[1]], how[2]) for name, how in self.kwargs if how[0] == "number"])
        else:
            self._short = (places, None, None, None)
        return self._short

    def run(self, values):
        """What the function gives for the inputs that ``values`` holds, as ``compiler.outside.Outside.run`` calls it."""
        component = self.component
        places = self.places
        short = self._short
        if short is None or short[0] is not places:
            short = self._planned()
        _, args, kwargs, numbers = short
        if numbers is None:
            args = [_built(how, values, places) for how in self.args]
            kwargs = {name: _built(how, values, places) for name, how in self.kwargs}
        else:
            args, kwargs = args[:], kwargs.copy()
            for name, place, kind in numbers:
                kwargs[name] = kind(values[place])
        if component._is_evaluating:
            raise RuntimeError(f"{component.name} is evaluated while it is being evaluated.")
        settled, positional = self.settled, None
        if not settled and short[1] is None:
            # Positional numbers that are those the result was last built for, as the Lookup's structure says.
            positional = self._positional(values, places)
            built = self._built
            settled = positional is not None and built is not None and built[0] == positional \
                and built[1] is component._last_structure_key
        object.__setattr__(component, "_is_evaluating", True)
        try:
            # The result is updated at once for inputs that are new, where no positional input has changed.
            if not (settled and component._update_again(kwargs)):
                component._evaluate_resolved(self.plain, args, kwargs)
                if positional is not None:
                    self._built = (positional, component._last_structure_key)
        finally:
            object.__setattr__(component, "_is_evaluating", False)
        self.calls += 1
        result = component.output.value
        if self.whole:
            self.at = ([values[place] for place in places], component._evaluation_count, result)
        return result

    def _positional(self, values, places):
        """The numbers of its positional inputs as a tuple, or None where one of them is no number or plain value."""
        found = self.__dict__.get("_numbers")
        if found is None:
            found = []

            def walk(how):
                kind = how[0]
                if kind == "number":
                    found.append(how)
                    return True
                if kind == "fixed":
                    return True
                if kind is dict:
                    return all(walk(part) for _, part in how[1])
                if kind in (tuple, list):
                    return all(walk(part) for part in how[1])
                # A result of another Lookup, which can be another object for the same numbers.
                return False

            found = self._numbers = tuple(found) if self.plain and all(walk(how) for how in self.args) else ()
            if not found:
                found = self._numbers = False
        if not found:
            return None
        return tuple(how[2](values[places[how[1]]]) for how in found)

    def bring(self, values):
        """``run``, where the Lookup does not hold what ``values`` give already."""
        at, component = self.at, self.component
        if at is not None and at[1] == component._evaluation_count and at[2] is component.output.value \
                and at[0] == [values[place] for place in self.places]:
            return at[2]
        return self.run(values)


class _Shape(tuple):
    """How an output holds its parts: (dict, its keys), or (tuple or list, how many)."""

    def __new__(cls, kind, detail):
        return super().__new__(cls, (kind, detail))


def _stays(now, expected):
    """Whether ``now`` is still the name ``expected``, or still holds its parts as the ``_Shape`` says."""
    if type(expected) is _Shape:
        kind, detail = expected
        if type(now) is _Shape:
            return now == expected
        return type(now) is kind and (tuple(now) == detail if kind is dict else len(now) == detail)
    return type(now) is type(expected) and now == expected


def _reached(component, result, key):
    """The output of ``component`` under ``key`` in what its function gave: a name, or the way to a part."""
    if type(key) is not tuple:
        return component._extract_output_value(result, key)
    if not key:
        # What the function gave, whole.
        return result
    value = component._extract_output_value(result, key[0])
    for step in key[1:]:
        value = value[step]
    return value


def _numbered(how):
    """Whether an input that is given as ``how`` holds a number that the operations work out."""
    if how[0] in ("fixed", "number"):
        return how[0] == "number"
    if how[0] == "result":
        return bool(how[1].sources)
    return any(_numbered(part[1] if how[0] is dict else part) for part in how[1])


def _built(how, values, places):
    """An input that is given as ``how``, with its numbers read from ``values``."""
    kind = how[0]
    if kind == "fixed":
        return how[1]
    if kind == "number":
        return how[2](values[places[how[1]]])
    if kind == "result":
        return how[1].bring(values)
    if kind is dict:
        return {name: _built(part, values, places) for name, part in how[1]}
    return kind(_built(part, values, places) for part in how[1])


class _Model(ctypes.Structure):
    _fields_ = [("code", ctypes.c_void_p), ("called", ctypes.c_void_p * CALLED), ("python", ctypes.c_void_p),
                ("step", ctypes.c_int64), ("tables", ctypes.c_void_p), ("lengths", ctypes.c_void_p),
                ("calls", ctypes.c_void_p), ("widths", ctypes.c_void_p), ("outside", ctypes.c_void_p),
                ("functions", ctypes.c_void_p), ("native", ctypes.c_void_p), ("fast", ctypes.c_void_p * CALLED),
                ("natives", ctypes.c_int64), ("starts", ctypes.c_void_p), ("blocks", ctypes.c_void_p),
                ("turn", ctypes.c_int64), ("director", ctypes.c_void_p), ("told", ctypes.c_void_p),
                ("nominal", ctypes.c_double), ("close", ctypes.c_double), ("looked", ctypes.c_int64)]


class _Block(ctypes.Structure):
    _fields_ = [(name, ctypes.c_int64) for name in ("reads", "before", "gives")] \
        + [(name, ctypes.c_void_p) for name in ("read", "past", "give", "memo")] \
        + [(name, ctypes.c_int64) for name in ("stamp", "open", "rest", "missed")]


class _Writer:
    """Writes one list of operations.

    A formula is worked out where it is first read, and again only after
    something it reads was given another value: Python works it out at every
    read, from the same numbers.
    """

    def __init__(self, code, accepted=False):
        self.code = code
        self.accepted = accepted    # rates read what the accepted step stored
        self.parts = []
        self.rows = []
        self.count = 0
        self.written = {}           # id(State) -> the count of operations when it was last given a value
        self.made = {}              # id(formula State) -> (its place, the count when it was worked out, what it reads)

    def add(self, op, a=0, b=0, c=0, d=0):
        self.rows.append((op, a, b, c, d))
        self.count += 1

    def extend(self, array):
        if self.rows:
            self.parts.append(np.array(self.rows, dtype=np.int32).reshape(-1, 5))
            self.rows = []
        self.parts.append(array)
        self.count += len(array)

    def each(self, op, columns, extra=None):
        for row in arrays.spread(op, columns, extra):
            self.add(*row)

    def wrote(self, state):
        self.written[id(state)] = self.count

    def inside(self, ahead=1):
        """A writer for operations that are skipped on some ways: what they work out is not kept for later."""
        other = _Writer(self.code, self.accepted)
        # As many more than here as operations come before them: the one that decides whether they run.
        other.count = self.count + ahead
        other.written = self.written
        other.made = dict(self.made)
        return other

    def body(self):
        """The operations written so far, as they would be put inside another list."""
        self.extend(np.zeros((0, 5), dtype=np.int32))
        return np.concatenate(self.parts) if self.parts else np.zeros((0, 5), dtype=np.int32)

    def unless(self, place, inner):
        """Put the operations of ``inner`` here, skipped where the number at ``place`` is nothing."""
        body = inner.body()
        self.add(ops.JZ, place, len(body))
        self.extend(body)

    def either(self, place, first, second):
        """Put the operations of ``first`` here where the number at ``place`` is something, else those of ``second``."""
        body, other = first.body(), second.body()
        self.add(ops.JZ, place, len(body) + 1)
        self.extend(body)
        self.add(ops.JMP, len(other))
        self.extend(other)

    def fail_unless(self, place, status):
        """Stop with ``status`` where the number at ``place`` is nothing."""
        self.add(ops.JNZ, place, 1)
        self.add(ops.FAIL, status)

    def finish(self):
        self.add(ops.HALT)
        self.extend(np.zeros((0, 5), dtype=np.int32))
        return np.ascontiguousarray(np.concatenate(self.parts), dtype=np.int32)


class _Beside:
    """Writes the operations that work out the array ``key``, in places that stay its own."""

    def __init__(self, code, writer, key):
        self.code, self.writer, self.key, self.blocks = code, writer, key, 0
        self.add, self.each, self.constant = writer.add, writer.each, code.constant

    def block(self, count):
        self.blocks += 1
        return self.code.own_block((self.key, self.blocks, count), count)


class Code:
    """A model's rows and step entries as lists of operations for the evaluator."""

    # Network snapshots need not look inside.
    _holds_no_states = True
    _loop_buffers = None
    stale = False
    stopped = 0
    steady = False
    ready = True

    def __init__(self, cache, program):
        self.engine = library.engine()
        if self.engine is None:
            raise Refused("the library of the evaluator is not built for this system")
        self.cache = cache
        self.program = program
        self.network = cache.network
        self.unknowns = tuple(program.unknowns)
        if program.unknown_writers:
            raise Refused("a component writes a solver unknown")
        self.layout = Layout()
        self.layout.live_buffers = lambda: self.__dict__.get("buffers")
        self.component_drivers = {}
        self.entry_contexts = []
        self.contexts = (_Assumes(),)
        self.formula_entry = None
        self.consistency_compared = False
        self.agrees = None
        self.asked = 0
        self._programs = []                 # each list of operations, kept alive
        self._constants = {}                # number, as its bits -> its place
        self._read_before = {}              # class -> whether its methods are read, or it is known by what it is
        self._read_for = {}                 # id(component) -> what reading each of ``_READ`` left for it
        self._facts = []                    # (what reading left, the component it was read for) where facts decided it
        self.globals = []                   # (namespace, name, value) of each number of a module that was read
        self._formulas = {}                 # id(State) -> (the State, the formula it followed, or None)
        self._classes = {}                  # class -> what it held under each name that decides how it is read
        self._dynamic_leaves = {}           # id(component) -> what its equations read
        self._own = {}                      # id(formula State), or a name -> a place of the code's own for it
        self.law_places = {}                # index of a sampled Sequence -> (time, command) places of its law
        self.law_active = {}                # the same -> where what says whether it is on was measured, or -1
        self.law_memories = {}              # the same -> (where its memory lies, how many numbers, their shape)
        self.law_keepers = {}               # the same -> the first number of its command, whose law runs for all
        self._own_places = set()
        self._called = {}                   # which list the step loop calls by each of its names, as last pointed
        self._temporaries = math.inf        # the room for the temporaries of any one function, once it is kept
        self._taken = []                    # (what reading a method left, the method) of everything that was used
        self._tables = []                   # (owner, name, index, shape) of each table that is read where it lies
        self._table_numbers = {}
        self._pointed = {}                  # the arrays that the evaluator looks numbers up in: held while it does
        self._main = None                   # what writes the operations that give the rows
        self._given_arrays = set()          # the States that a component gives an array
        self._spans = []                    # for each: (where it begins among the values, or -1; its length; its width)
        self._lookups = {}                  # id(Lookup) -> what it is called with
        self._in_python = {}                # id(component) -> (what it reads, what it gives, why), where Python runs it
        self._functions = []                # the name of each routine of SciPy that the operations call
        self._hops = set()                  # the steps from one object to the next that are noted in ``_same``
        self._kinds = []                    # (State, whether it held a truth value when it was given its place)
        self._numbers_read = {}             # (id(object), name) of a plain number -> the first component that read it
        self._numbers_given = {}            # the same -> the component that gives it
        self._numbers_fixed = set()         # the same, of each that was read as the number it is now
        self._refreshed = []                # the Lookups and Maps, which Python evaluates where steps end
        self._fixed = []                    # (owner, name, object, its items) that the operations were written for
        self._same = []                     # (owner, name, value) of what must stay the object or the flag it was
        self._sequences = {}                # id(Sequence) -> "table", "function", "feedback", "event" or "sampled"
        self._acting = set()                # ids of the Sequences that may hold their command through a step
        self._apart = {}                    # id(Map of several inputs) -> what holds how its table is laid out
        self._commands = {}                 # (id(Sequence), which of its commands) -> the tables of its trace, and their length
        self._held_together = []            # (a tuple, list or dictionary that a Lookup is given, its items) as they must stay
        self._rows_kept = {}                # (id(object), name) of a list, tuple or dictionary that is read -> what it held
        self._row_ids = set()               # the id of each of those, and of the ones in them, as they lie there now
        self._entries = {}                  # (id(object), name, the way from there) of a number in one -> what reads it
        self._scripts = {}                  # id(function of the script) -> (what holds the objects it names, its reading)
        self._named = []                    # (names of a file, name, object), or (cell, None, object): what must stay
        self._traces = {}                   # (id(trace), "x" or "y") -> what holds its numbers in a row
        self._alike = []                    # (owner, name, its numbers) of each array that the operations have a copy of
        self._sampled = {}                  # id(trace) -> the tables of its samples, as a Sensor reads them
        self._inputs_of = {}                # the number of the table of such a Map -> how many inputs it has
        self._short = False                 # whether ``shorten`` has gone over the lists
        self._blocks = ()                   # the blocks of the rows that are left out where their numbers are the same
        self._stopped = None
        self._callback = _PYTHON(self._python)
        self._native = native.Native(self)  # machine code made from the lists, for long solves
        from fullflow.Solvers.state_copy import output_owners

        self._results = output_owners(cache)
        self.context = self.network.__dict__.get("_rate_context")
        self._view = None
        self._rates = {}                    # id(node) -> where its stored rate, its history and its choice lie
        self.steps = self._schedule()
        self._reserve()
        # A steady solve has no steps in time: its rows are the rates and the other equations.
        self.steady = not hasattr(cache, "transient_items")
        items = () if self.steady else cache.transient_items
        fixed = {id(item.variable) for item in items if not item.force_steady and item.variable is item.state}
        # The equations that a solve at one instant has beside those that are no rates: an integrated
        # State that is no unknown of its own is held at what it was, and one held steady has no rate.
        self.consistency_indices = tuple(i for i, item in enumerate(items)
                                         if id(item.variable) not in fixed or item.force_steady)
        self.consistency_inputs = _Holder()
        self.consistency_inputs.references = np.zeros(max(len(items), 1))
        # What the step loop weighs a new matrix at, as ``CompiledTransient`` says it: the numbers
        # of a solve follow from when a matrix is made anew.
        self.lanes = max(1, min(8, len(self.unknowns)))
        self.jacobian_cost = 2 * -(-len(self.unknowns) // self.lanes)
        self.consistency_rows = 0
        self.plain = self._rows()
        self._allocate()

    # ---- What is read before anything is laid out ------------------------------------------
    def _schedule(self):
        """The components in the order they are evaluated: each by itself, or those of a loop with what settles them."""
        steps = []
        for number, block in enumerate(self.program.blocks):
            if block.cyclic:
                # With how it is settled, as ``EvaluationProgram`` made it.
                steps.append((tuple(block.components), self.program._namespace[f"b{number}"]))
            else:
                steps.append((tuple(block.components), None))
        return tuple(steps)

    def _special(self, component):
        """"lookup", "map", "sequence" or "sensor" for a component that the evaluator knows by what it is, else None."""
        kind = type(component)
        found = _SPECIAL.get(kind)
        if found is None:
            from fullflow.System.Components.Lookup import Lookup
            from fullflow.System.Components.Maps import Map
            from fullflow.System.Components.Sensor import Sensor
            from fullflow.System.Components.Sequence import Sequence

            if kind is Lookup:
                found = "lookup"
            elif kind is Map:
                found = "map"
            elif kind is Sequence:
                found = "sequence"
            elif kind is Sensor:
                found = "sensor"
            elif isinstance(component, (Lookup, Map, Sequence, Sensor)):
                found = "refused"
            else:
                found = "component"
            _SPECIAL[kind] = found
        if found == "refused":
            raise Refused(f"{kind.__name__} is not taken yet")
        return None if found == "component" else found

    def _plain(self, component):
        """Whether the methods of ``component`` are read, and not known by what it is; refuses what cannot be taken.

        Asked of every component before the first is read: reading takes longer
        than finding that a model is left.
        """
        kind = type(component)
        plain = self._read_before.get(kind)
        if plain is None:
            plain = self._special(component) is None
            if plain:
                if not isinstance(component, Component):
                    raise Refused(f"{kind.__name__} is no component")
                for name in _PLAIN:
                    if _defined(kind, name) is not _defined(Component, name):
                        raise Refused(f"{kind.__name__} has {name} of its own")
                # As they lie in the class: what an object would give for them says less.
                self._classes[kind] = tuple(_defined(kind, name) for name in _PLAIN + _READ)
            self._read_before[kind] = plain
        if plain:
            held = component.__dict__
            if "evaluate_states" in held or "dynamics" in held or "balances" in held:
                raise Refused(f"{kind.__name__} has a method that one of its components was given for itself")
        return plain

    def _methods(self, component):
        """What reading ``evaluate_states``, ``dynamics`` and ``balances`` left for ``component``, None for one it has not."""
        found = self._read_for.get(id(component))
        if found is not None:
            return found
        kind = type(component)
        if not self._plain(component):
            found = self._read_for[id(component)] = (None, None, None)
            return found
        evaluates, declares, balances = self._classes[kind][-3:]
        try:
            evaluate = dynamics = equations = None
            if isinstance(getattr(kind, "constraints", None), property):
                # The held equations, written out for this component as plain code.
                from fullflow.System import constraints

                written = constraints.written_out(component)
                if isinstance(written, str):
                    raise Unread(written)
                declares, balances = property(written[0]), property(written[1])
            if evaluates is not _defined(Component, "evaluate_states"):
                if type(evaluates) is not types.FunctionType:
                    raise Unread("an evaluation that is no plain method")
                try:
                    evaluate = read(evaluates, component)
                except Unread as reason:
                    # Python runs it by itself, where all it reads and gives is known.
                    self._python_part(component, evaluates, reason)
                lagged = sorted(name for name in evaluate.lagged if type(at(component, name)) is State) \
                    if evaluate is not None else ()
                if lagged:
                    # Python then finds a new order for the components at every step, and goes on alone.
                    raise Unread(f"it reads {lagged[0]} before it gives it a value")
            if declares is not _defined(Component, "dynamics"):
                if type(declares) is not property or type(declares.fget) is not types.FunctionType:
                    raise Unread("dynamics that are no property")
                dynamics = self._equations_of(component, declares, False)
                if dynamics.writes or dynamics.gives:
                    raise Unread("dynamics that give values")
            if balances is not _defined(Component, "balances"):
                if type(balances) is not property or type(balances.fget) is not types.FunctionType:
                    raise Unread("balances that are no property")
                equations = self._equations_of(component, balances, True)
                if equations.writes or equations.gives:
                    raise Unread("balances that give values")
        except Unread as reason:
            raise Refused(f"{kind.__name__}: {reason}") from None
        found = self._read_for[id(component)] = (evaluate, dynamics, equations)
        if evaluate is not None:
            self._take(evaluate, evaluates, component)
        if dynamics is not None and type(dynamics) is not _EquationsInPython:
            self._take(dynamics, declares.fget, component)
        if equations is not None and type(equations) is not _EquationsInPython:
            self._take(equations, balances.fget, component)
        return found

    def _equations_of(self, component, declared, balances):
        """What reading ``declared``, the ``dynamics`` or ``balances`` of ``component``, leaves, or what runs it in Python."""
        try:
            return read(declared.fget, component, entries=True)
        except Unread as reason:
            name = "balances" if balances else "dynamics"
            if getattr(type(component), name, None) is not declared:
                raise
            # Python runs it by itself, where all it reads is known.
            found = self._found_in_python(component, declared.fget, reason, True)
            try:
                record = _EquationsInPython(component, len(self._lookups), found, str(reason), balances)
            except Exception:   # noqa: BLE001 - the solver says what is wrong with the equations
                raise reason from None
            self._lookups[(name, id(component))] = record
            return record

    def _found_in_python(self, component, function, reason, equations=False):
        """What ``function`` of ``component`` reads and gives, where Python can run it by itself; ``reason`` where it cannot."""
        from .in_python import Unfit, parts

        try:
            found = parts(component, function, equations)
        except Unfit as unfit:
            raise Unread(f"{reason}; the rest runs in Python with it because of this: {unfit}") from None
        # Its own values are read in Python: the code must not take one of them as its own to change.
        for name in found.attributes:
            self._same.append((component, name, getattr(component, name)))
        for name in found.arrays:
            self._same.append((component, name, component.__dict__[name]))
            self._alike.append((component, name, np.array(component.__dict__[name])))
        for state in found.fixed.values():
            self._same.append((state, "_value", state._value))
        for owner, name, value in found.kept:
            if type(owner) is dict or name is None:
                # A name of a module, or of a function around the method.
                self._named.append((owner, name, value))
            else:
                self._same.append((owner, name, value))
        return found

    def _python_part(self, component, function, reason):
        """Note that ``component`` runs in Python, for ``reason``; Unread with it where it cannot."""
        self._in_python[id(component)] = (self._found_in_python(component, function, reason), str(reason))

    def _python_inputs(self, writer, record):
        """Put the numbers that ``record`` reads where they stay until it is called."""
        places, taken = [], []
        for state in record.reads:
            if state._array_shape:
                slot = self.array_slot(state)
                if slot.kind != "f":
                    raise Refused("an array of something other than floats, read in Python")
                taken.append(_Row(len(places), len(places) + slot.size, slot.shape))
                places.extend(range(slot.offset, slot.offset + slot.size))
            else:
                slot = self.state_slot(state)
                taken.append((len(places), bool if slot.kind == "b" else float))
                places.append(slot.offset)
        kept = []
        for state in record.kept_on:
            slot = self.array_slot(state) if state._array_shape else self.state_slot(state)
            kept.extend(range(slot.offset, slot.offset + slot.size))
        if not record.reads_given:
            # One that reads what it gives as well takes what the last call left: that is left to Python.
            record.kept_places = frozenset(kept)
        places.extend(kept)
        gives = {id(state) for state in record.gives}
        for state in record.formulas:
            if state._array_shape or not gives.isdisjoint(self._leaves(state)):
                raise Refused("a formula of an array, or of what the component gives, read in Python")
            place = self.value(writer, state)
            kept = self.own(("read in Python", id(record), id(state)))
            writer.add(ops.MOV, kept, place)
            places.append(kept)
        for state in record.rates:
            # The rate as the step has it, from the solver's memory: given to Python as the rate's value.
            rate = state.derivative
            place, _ = self.rate(writer, self._state_of(rate._expr), rate._expr)
            places.append(place)
        places = tuple(places)
        if record.places and places != record.places:
            raise Refused("the inputs of a component in Python lie in other places from one read to the next")
        record.places, record.taken = places, taken

    def _run_in_python(self, writer, component):
        """``component`` called in Python where its inputs are new, and what it gives put where it is read."""
        record = self._lookups.get(id(component))
        if record is None:
            found, why = self._in_python[id(component)]
            record = self._lookups[id(component)] = _InPython(component, len(self._lookups), found, why)
        self._python_inputs(writer, record)
        writer.add(ops.OUTSIDE, record.number)
        names, homes = iter(record.outputs), []
        for state in record.gives:
            slot = self.array_slot(state) if state._array_shape else self.state_slot(state)
            self.layout.write(slot)
            for place in range(slot.offset, slot.offset + slot.size):
                writer.add(ops.MOV, place, self.own(("outside", id(component), next(names))))
                homes.append(place)
            writer.wrote(state)
        record.homes = tuple(homes)

    def _note(self, code, function):
        """Note that the operations of ``code`` stand for ``function`` as it is now."""
        if not any(found is code for found, _, _ in self._taken):
            self._taken.append((code, function, function.__code__))

    def _take(self, code, function, component=None):
        """Note that the operations of ``code`` are used for ``function`` and for ``component`` as they are now."""
        if code.temporaries > self._temporaries:
            # It would write over the numbers of the model that come after its own.
            raise Refused("code that needs more room than was kept for it")
        self._note(code, function)
        if component is not None and code.facts:
            for kind, path, _ in code.facts:
                if kind == "text" and id(at(component, path)) in self._results:
                    raise Refused("a text that a Lookup's function gives")
                if kind == "row":
                    # What is in it must stay as it is, also what the operations do not read.
                    if type(path) is tuple and path[-1] == VALUE and id(at(component, path[:-1])) in self._results:
                        raise Refused("a list or a dictionary that a Lookup's function gives")
                    self._at(component, path if type(path) is tuple else (path,))
            self._facts.append((code, component))

    # ---- Maps ------------------------------------------------------------------------------
    def table(self, owner, name, index=None, deep=False):
        """The number of the table ``owner.name`` (or item ``index`` of what lies there), read where it lies.

        ``deep`` for the table of a Map of several inputs, which has a direction for each of them.
        """
        key = (id(owner), name, index)
        number = self._table_numbers.get(key)
        if number is None:
            array = getattr(owner, name) if index is None else getattr(owner, name)[index]
            if type(array) is not np.ndarray or array.dtype != np.float64 or not array.flags.c_contiguous \
                    or (array.ndim not in (1, 2) and not deep) or array.size == 0:
                raise Refused("a table that is no array of numbers in a row")
            number = self._table_numbers[key] = len(self._tables)
            self._tables.append((owner, name, index, array.shape))
            self._spans.append((-1, array.shape[0], array.shape[1] if array.ndim == 2 else 1))
        return number

    def _looked_up(self, component, what, where):
        """The number of a table that the code of a class looks up numbers in; see ``ClassCode.tables``."""
        kind, held, shape = what
        rows = shape[0], math.prod(shape[1:])
        start = int(where[held]) if kind == "block" else None
        if kind == "state":
            state = self._at(component, held)
            if id(state) in self._given_arrays:
                # A component gives it: it lies among the values.
                start = self.array_slot(state).offset
        if start is not None:
            key = ("block", start, shape)
            if key not in self._table_numbers:
                self._table_numbers[key] = len(self._tables)
                self._tables.append((None, None, None, shape))
                self._spans.append((start,) + rows)
            return self._table_numbers[key]
        if kind == "listed":
            # A list of floats that a State holds: a copy, which each load brings up to date.
            state = self._at(component, held[:-1])
            key = (id(state), "_value", shape, "listed")
            if key not in self._table_numbers:
                owner = _Listed(state, shape[0])
                if not owner.fresh():
                    raise Refused("a list that is no list of floats any more")
                self._table_numbers[key] = len(self._tables)
                self._tables.append((owner, "numbers", None, shape))
                self._spans.append((-1,) + rows)
            return self._table_numbers[key]
        if kind == "known":
            key, owner, name = ("known", held, shape), None, "numbers"
        else:
            owner, name = (state, "_value") if kind == "state" else self._holder(component, held)
            key = (id(owner), name, shape, "rows")
        if key in self._table_numbers:
            return self._table_numbers[key]
        if kind == "known":
            owner = _Holder()
            owner.numbers = np.frombuffer(held, dtype=np.float64).copy()
        array = getattr(owner, name)
        if type(array) is not np.ndarray or array.size != math.prod(shape):
            raise Refused("an array that is no array of numbers any more")
        if array.dtype != np.float64 or not array.flags.c_contiguous:
            holder = _Holder()
            self._alike.append((owner, name, np.array(array)))
            holder.numbers = np.ascontiguousarray(array, dtype=np.float64)
            owner, name, array = holder, "numbers", holder.numbers
        number = self._table_numbers[key] = len(self._tables)
        self._tables.append((owner, name, None, array.shape))
        self._spans.append((-1,) + rows)
        return number

    def _map(self, writer, component):
        """``drivers.map_outputs``: the outputs of a Map at its inputs as they are now."""
        if component._logarithmic is None:
            raise Refused("a Map that was not made from a table")
        if "evaluate_states" in component.__dict__:
            raise Refused("a Map with an evaluation of its own")
        inputs = component.inputs
        extrapolate = component.extrapolate
        if type(inputs) is not State or type(inputs._value) is not dict or type(extrapolate) is not State \
                or extrapolate._expr is not None or type(extrapolate._value) is not bool:
            raise Refused("a Map whose inputs are no dictionary of States")
        self._fixed.append((inputs, "_value", inputs._value, tuple(inputs._value.items())))
        slot = self.layout.find(extrapolate, "_value")
        if slot is None:
            slot = self.layout.slot(extrapolate, "_value", "b", ())
        gives = {id(component.__dict__.get(name)) for name in component._combined_output_names}
        count = len(component.input_names)
        if type(component._axes) is not tuple or len(component._axes) != count or len(component._logarithmic) != count \
                or not 1 <= count <= 16 or component._limits.shape != (count, 2):
            raise Refused("a Map whose table has other inputs than the Map")
        # Every input is read before the first output is given, each as ``Map._point`` takes it.
        points = [self.own(("point", id(component), index)) for index in range(count)]
        cells = [self.own(("cell", id(component), index)) for index in range(2 * count)]
        if cells != list(range(cells[0], cells[0] + 2 * count)):
            raise Refused("the numbers of a Map do not lie in a row")
        for index, name in enumerate(component.input_names):
            source = self._read(writer, inputs._value[name], gives, late=False)
            limits = self.table(component, "_limits", index if count > 1 else None)
            writer.add(ops.RANGE_LOG if component._logarithmic[index] else ops.RANGE, points[index], source,
                       limits, slot.offset)
        for index in range(count):
            writer.add(ops.CELL, cells[2 * index], points[index], self.table(component, "_axes", index))
        values = self.table(component, "_table", deep=True)
        table = component._table
        if table.ndim != count + 1 or table.shape[-1] != len(component._combined_output_names) \
                or any(len(axis) != size or size < 2 for axis, size in zip(component._axes, table.shape)):
            raise Refused("a Map whose table has other inputs than the Map")
        if count > 1 or component._smooth:
            # How far apart the numbers of each input lie in the table, which follows from its shape.
            holder = self._apart.get(id(component))
            if holder is None:
                holder = self._apart[id(component)] = _Holder()
                holder.apart = np.array([math.prod(table.shape[index + 1:]) for index in range(count)], dtype=float)
            if self.table(holder, "apart") != values + 1 or component._smooth and any(
                    self.table(component, "_axes", index) != values - count + index for index in range(count)):
                raise Refused("the tables of a Map do not follow each other")
            self._inputs_of[values] = count
        for column, name in enumerate(component._combined_output_names):
            output = self.state_slot(component.__dict__.get(name))
            self.layout.write(output)
            kind = ops.SMOOTH if component._smooth else ops.LERP if count == 1 else ops.LERPN
            writer.add(kind, output.offset, cells[0], values, column)
            writer.wrote(component.__dict__[name])
        if component not in self._refreshed:
            self._refreshed.append(component)

    # ---- Sequences ---------------------------------------------------------------------------
    def clock(self):
        """Where the time lies."""
        return self.state_slot(self.network.time).offset

    def number(self, owner, name, kind="f"):
        """The slot of a number of the solver's own that ``owner`` holds, read into the buffers when a solve starts."""
        slot = self.layout.find(owner, name)
        if slot is None:
            slot = self.layout.slot(owner, name, kind, ())
        return slot.offset

    def optional(self, owner, name):
        """The slot of ``owner.name``, a number or None: None is read as a number that is none."""
        from fullflow.Engine.compiler.layout import OptionalNumber

        key = (id(owner), name)
        view = self.layout.views.get(key)
        if view is None:
            view = self.layout.views[key] = OptionalNumber(owner, name)
        slot = self.layout.find(view, "value")
        if slot is None:
            slot = self.layout.slot(view, "value", "f", ())
        return slot.offset

    def _function_of(self, component):
        held = getattr(component, "function", None)
        function = held._value if type(held) is State and held._expr is None else None
        if function is None:
            raise Refused("a Sequence whose function is not held as it was given")
        return function

    @staticmethod
    def _arrays_given(sequence):
        """What the function of ``sequence`` is given arrays for, as ``read_function`` takes it."""
        shapes = sequence._input_shapes() if sequence is not None and sequence._function_sequence else ()
        if not any(shapes):
            return ()
        # Python gives it an array of its own for a StateArray, and the one that a State holds for a State.
        return (None, *(None if shape is None else (shape, type(item) is StateArray)
                        for item, shape in zip(sequence._law_inputs, shapes)))

    def _function_code(self, function, sequence=None):
        """The reading of ``function``: of one that ``sequence`` calls, for the arrays among its inputs."""
        try:
            return read_function(function, self._arrays_given(sequence))
        except Unread as reason:
            raise Refused(f"{getattr(function, '__qualname__', function)}: {reason}") from None

    def _checked(self, component, early=False):
        """What kind of Sequence ``component`` is, once: this takes one that follows a table or a function.

        ``early`` only for what is seen without reading its function.
        """
        kind = self._sequences.get(id(component))
        if kind is None:
            if early:
                return None
            if any(name in component.__dict__ for name in ("evaluate_states", "_apply_due_commands", "_apply_command")):
                raise Refused("a Sequence with an evaluation of its own")
            # An abort is looked for between the steps, by whoever takes them.
            self._fixed.append((component, "_command_entries", component._command_entries,
                                tuple(component._command_entries)))
            if not component._has_primary_sequence:
                self._same.append((component, "_has_primary_sequence", False))
                self._sequences[id(component)] = "commands"
                self.component_drivers[id(component)] = (drivers.sequence, (component,))
                return "commands"
            target = component.target
            if type(target) is StateArray:
                # Each number of its command is set as by a Sequence of one number.
                self._same.append((component, "target", target))
                if component._table_sequence:
                    self._same.append((component, "values", component.values))
                for number in numbers_of(component):
                    self._checked(number)
                self._sequences[id(component)] = "array"
                self.component_drivers[id(component)] = (drivers.sequence, (component,))
                return "array"
            if type(target) is not State or target._expr is not None:
                raise Refused("a Sequence whose target is no State with a number of its own")
            flags = ["_event_enabled", "_sample_enabled", "_function_sequence", "_table_sequence",
                     "_has_primary_sequence", "_continuous_feedback"]
            if component._function_sequence and not (component._event_enabled or component._sample_enabled) \
                    and (component._step_held or (not component._continuous_feedback and any(
                        type(item) in (State, StateArray) for item in component._input_list))):
                # It acts on what was kept last, once for each step or once for each time results are
                # kept at: which of the two is read as the steps run, as a solve with ``adaptive`` sets it.
                self._acting.add(id(component))
            else:
                flags.append("_step_held")
            self._same.extend((component, name, getattr(component, name)) for name in flags)
            self._same.append((component, "target", target))
            self._fixed.append((component, "_input_list", component._input_list, tuple(component._input_list)))
            if component._sample_enabled:
                kind = "sampled"
            elif component._function_sequence:
                kind = "event" if component._event_enabled else "feedback" if component._continuous_feedback \
                    else "function"
                function = self._function_of(component)
                self._same.append((component.function, "_value", function))
                code = self._function_code(function, component)
                self._given_floats(component, code)
                if code.powers and any(type(item) not in (State, StateArray) for item in component._input_list):
                    # The code that is made for a model knows such an input, and may take another
                    # operation for a power of it.
                    raise Refused("a power in a function that is given a plain number")
            else:
                kind = "table"
                for name in ("times", "values"):
                    self._same.append((component, name, getattr(component, name)))
            self._sequences[id(component)] = kind
            self.component_drivers[id(component)] = (drivers.sequence, (component,))
        return kind

    def _sequence(self, writer, component):
        """``drivers.sequence``: the value a Sequence commands, as ``Sequence._apply_due_commands`` sets it."""
        kind = self._checked(component)
        inner = writer.inside()
        clock = self.clock()
        numbers = () if kind == "commands" else numbers_of(component)
        if kind == "array" and self._checked(numbers[0]) in ("function", "feedback"):
            self._commands_together(inner, numbers)
        else:
            for number in numbers:
                self._primary(inner, number)
        for index, entry in enumerate(component._command_entries):
            self._command(inner, component, index, entry, clock, True)
        writer.unless(self.number(component, "_active_in_transient", "b"), inner)
        for number in numbers:
            writer.wrote(number.target)
        for entry in component._command_entries:
            writer.wrote(entry.target)

    def _target(self, component):
        """The slot of the target of a Sequence, which its command is written to."""
        target = self.state_slot(component.target)
        truth = self._checked(component) in ("event", "function", "feedback") \
            and self._function_code(self._function_of(component), component).truth
        if (target.kind == "b") != truth:
            # Python would make the State hold the other kind from here on.
            raise Refused("a Sequence whose target holds a truth value and is given a number, "
                          "or the other way about")
        self.layout.write(target)
        return target

    def _primary(self, inner, component):
        """The command that follows the table or the function of a Sequence of one number."""
        kind = self._checked(component)
        clock, target = self.clock(), self._target(component)
        if kind == "sampled":
            inner.add(ops.MOV, target.offset, self.optional(component, "_sample_command"))
        elif kind == "event":
            command = self.optional(component, "_event_command")
            kept = self.own(("command", id(component)))
            inner.add(ops.MOV, kept, command)
            # None so far: what the function asks for, with the values as they are.
            missing = self.own(("missing", id(component)))
            inner.add(ops.NE, missing, command, command)
            asked = inner.inside()
            inputs = [place for item in component._input_list for place in self._feedback(asked, component, item)]
            asked.add(ops.MOV, kept, self._command_for(asked, component, [clock] + inputs))
            inner.unless(missing, asked)
            inner.add(ops.MOV, target.offset, kept)
        elif kind in ("function", "feedback"):
            asked = inner.inside(3) if id(component) in self._acting else inner
            asked.add(ops.MOV, target.offset, self._command_for(
                asked, component, [clock] + self._asked_with(asked, component)))
            if asked is not inner:
                # Held through the step: the command that was kept last. ``_accept_step`` gives the next one.
                held = inner.inside()
                held.add(ops.PAST, target.offset, self.before_slot(component.target).offset)
                inner.either(self.number(component, "_step_held", "b"), held, asked)
        else:
            inner.add(ops.INTERP, target.offset, clock, self.table(component.times, "_value"),
                      self.table(component.values, "_value"))

    def _commands_together(self, inner, numbers):
        """``_primary`` for the numbers of one command that a function gives: the function is called once."""
        first = numbers[0]
        targets = [self._target(number) for number in numbers]
        acting = [id(number) in self._acting for number in numbers]
        asked = inner.inside(len(numbers) + 2) if acting[0] else inner
        found = self._called_for_all(asked, first, [self.clock()] + self._asked_with(asked, first))
        if not {target.offset for target in targets}.isdisjoint(found):
            # It gives back what it read of its own target: all of that is read before any of it is set.
            kept = [self.own(("command", id(number))) for number in numbers]
            for place, given in zip(kept, found):
                asked.add(ops.MOV, place, given)
            found = kept
        for target, place in zip(targets, found):
            asked.add(ops.MOV, target.offset, place)
        if acting[0]:
            held = inner.inside()
            for number, target in zip(numbers, targets):
                held.add(ops.PAST, target.offset, self.before_slot(number.target).offset)
            holds = [self.number(number, "_step_held", "b") for number in numbers]
            inner.either(holds[0], held, asked)

    def _is_finite(self, writer, place, into):
        """Put at ``into`` whether the number at ``place`` is finite."""
        difference = self.own("finite difference")
        writer.add(ops.SUB, difference, place, place)
        writer.add(ops.EQ, into, difference, difference)
        return into

    def _same_time(self, writer, first, second, into):
        """``Sequence._same_command_time``: put at ``into`` whether two times are the same but for rounding."""
        from fullflow.System.Components.Sequence import _COMMAND_TIME_EPS

        size, other, apart = (self.own(("same time", name)) for name in ("size", "other", "apart"))
        # ``math.isclose(a, b, rel_tol=0.0, abs_tol=eps * max(1.0, abs(a), abs(b)))``.
        writer.add(ops.ABS, size, first)
        writer.add(ops.MAX2, size, self.constant(1.0), size)
        writer.add(ops.ABS, other, second)
        writer.add(ops.MAX2, size, size, other)
        writer.add(ops.MUL, size, self.constant(float(_COMMAND_TIME_EPS)), size)
        writer.add(ops.SUB, apart, second, first)
        writer.add(ops.ABS, apart, apart)
        writer.add(ops.LE, apart, apart, size)
        # A time that is without end is close to no other, and to itself.
        writer.add(ops.LT, size, size, self.constant(math.inf))
        writer.add(ops.MUL, apart, apart, size)
        writer.add(ops.EQ, other, first, second)
        writer.add(ops.MAX2, into, apart, other)
        return into

    def _trace(self, component, entry):
        """The numbers of the tables that hold the times and the values of a command's trace."""
        trace = entry.trace
        try:
            x, y = component._trace_arrays_for(trace, component.name)
        except Exception as error:   # noqa: BLE001 - Python says what is wrong with the trace
            raise Refused(f"a command whose trace cannot be read: {type(error).__name__}") from None
        tables = []
        for name, array in (("x", x), ("y", y)):
            if array is getattr(trace, name, None) and array.flags.c_contiguous:
                # Read where it lies.
                self._same.append((trace, name, array))
                tables.append(self.table(trace, name))
            else:
                tables.append(self._copied(trace, name, array))
        return tables, len(x)

    def _copied(self, trace, name, array, chosen=None):
        """The table of the numbers of ``trace.name``, held in a row here: the trace must go on holding the same."""
        holder = self._traces.get((id(trace), name, chosen is None))
        if holder is None:
            holder = self._traces[(id(trace), name, chosen is None)] = _Holder()
            self._alike.append((trace, name, np.array(array)))
            holder.numbers = np.ascontiguousarray(array if chosen is None else array[chosen], dtype=np.float64)
        return self.table(holder, "numbers")

    # ---- Sensors ---------------------------------------------------------------------------
    def _samples_of(self, trace):
        """The tables of the times and the samples of ``trace``, as ``Trace.value_at`` looks among them."""
        found = self._sampled.get(id(trace))
        if found is not None:
            return found
        try:
            x, y = np.asarray(trace.x, dtype=float), np.asarray(trace.y, dtype=float)
            if x.ndim != 1 or x.shape != y.shape:
                raise Refused("a trace whose times and values do not belong together")
            finite = np.isfinite(x)
            kept, samples = x[finite], y[finite]
            if not len(kept):
                raise Refused("a trace with no time that is a number")
            if type(trace).__module__ != "fullflow.plotting.traces":
                # A trace of another kind may look among its samples in another way.
                points = np.concatenate([kept, 0.5 * (kept[1:] + kept[:-1]), [kept[0] - 1.0, kept[-1] + 1.0]])
                expected = samples[np.clip(np.searchsorted(kept, points, side="right") - 1, 0, len(kept) - 1)]
                expected = np.where((points >= kept[0]) & (points <= kept[-1]), expected, np.nan)
                if not np.array_equal(np.asarray(trace(points), dtype=float), expected, equal_nan=True):
                    raise Refused("a trace that is sampled in a way of its own")
        except Refused:
            raise
        except Exception as error:   # noqa: BLE001 - Python says what is wrong with the trace
            raise Refused(f"a trace that cannot be read: {type(error).__name__}") from None
        found = self._sampled[id(trace)] = (self._copied(trace, "x", x, finite), self._copied(trace, "y", y, finite))
        return found

    def _finite_or_none(self, writer, place, into):
        """``Sensor._finite_number``: put at ``into`` the number at ``place``, or no number where it is not finite."""
        flag = self._is_finite(writer, place, self.own("sensor finite"))
        writer.add(ops.MOV, into, place)
        writer.add(ops.JNZ, flag, 1)
        writer.add(ops.MOV, into, self.constant(math.nan))
        return into

    def _sensor(self, writer, component):
        """``Sensor.evaluate_states``: the sample of its data at this time, and how far the reading is from it."""
        if any(name in component.__dict__ for name in ("evaluate_states", "_check_conditions", "residual")):
            raise Refused("a Sensor with an evaluation of its own")
        data, variable = component.data, component.variable
        self._same.extend((component, name, component.__dict__.get(name)) for name in ("data", "variable", "conditions"))
        outputs = [component.data_value, component.variable_value, component.active, component.error]
        gives = {id(state) for state in outputs}
        measured = None
        if type(variable) is State:
            self._followed(variable)
        if component._has_variable:
            if data is not None:
                raise Refused("a Sensor that holds a value to its data")
            measured = self._read(writer, variable, gives)
        elif type(variable) is State and variable._expr is None:
            # Nobody gave it a value so far.
            self._same.append((variable, "_value", None))
        target, reading = self.own(("target", id(component))), None
        if data is not None:
            reading = self._read(writer, component.reading, gives)
            times, samples = self._samples_of(data)
            writer.add(ops.PRIOR, target, self.clock(), times, samples)
        else:
            writer.add(ops.MOV, target, self.constant(math.nan))
        slots = [self.state_slot(state) for state in outputs]
        if [slot.kind for slot in slots] != ["f", "f", "b", "f"]:
            raise Refused("a Sensor whose outputs hold something else than it gives them")
        for state, slot in zip(outputs, slots):
            self.layout.write(slot)
        sample, value, active, error = (slot.offset for slot in slots)
        writer.add(ops.MOV, sample, target)
        if measured is None:
            writer.add(ops.MOV, value, self.constant(math.nan))
        else:
            self._finite_or_none(writer, measured, value)
        # Only a Sensor with both data and a variable is active, and that one is not taken here.
        writer.add(ops.MOV, active, self.constant(0.0))
        if reading is None:
            writer.add(ops.MOV, error, self.constant(math.nan))
        else:
            difference = self.own("sensor difference")
            writer.add(ops.SUB, difference, reading, target)
            self._finite_or_none(writer, difference, error)
        for state in outputs:
            writer.wrote(state)

    def _conditions(self, writer, component):
        """``Sensor._check_conditions``: stops where one is crossed, which Python then makes an event of."""
        conditions = component.conditions
        self._same.append((component, "conditions", conditions))
        if not conditions:
            return
        own = lambda name: self.own(("condition", name))   # noqa: E731
        reading = self._finite_or_none(writer, self.value(writer, component.reading), own("reading"))
        for condition in conditions:
            self._same.extend(((condition, "trace", condition.trace), (condition, "trigger_all", condition.trigger_all)))
            times, samples = self._samples_of(condition.trace)
            line, known, flag = own("line"), own("known"), own("flag")
            writer.add(ops.PRIOR, line, self.clock(), times, samples)
            before, line_before = self.number(condition, "previous_reading"), self.number(condition, "previous_line_value")
            was_active, triggered = self.number(condition, "was_active", "b"), self.number(condition, "triggered", "b")
            self._is_finite(writer, reading, known)
            for place in (line, before, line_before):
                self._is_finite(writer, place, flag)
                writer.add(ops.MUL, known, known, flag)
            crossed, size = own("crossed"), own("size")
            writer.add(ops.MOV, crossed, self.constant(0.0))
            inner = writer.inside()
            inner.add(ops.MOV, size, self.constant(1.0))
            for place in (reading, line, before, line_before):
                inner.add(ops.ABS, flag, place)
                inner.add(ops.MAX2, size, size, flag)
            inner.add(ops.MUL, size, self.constant(1.0e-12), size)
            old, now, touched = own("old"), own("now"), own("touched")
            inner.add(ops.SUB, old, before, line_before)
            inner.add(ops.SUB, now, reading, line)
            inner.add(ops.MUL, crossed, old, now)
            inner.add(ops.LT, crossed, crossed, self.constant(0.0))
            inner.add(ops.ABS, old, old)
            inner.add(ops.GT, touched, old, size)
            inner.add(ops.MUL, crossed, crossed, touched)
            inner.add(ops.ABS, now, now)
            inner.add(ops.LE, touched, now, size)
            inner.add(ops.MAX2, crossed, crossed, touched)
            inner.add(ops.NOT, flag, was_active)
            inner.add(ops.MUL, flag, flag, crossed)
            if not condition.trigger_all:
                inner.add(ops.NOT, touched, triggered)
                inner.add(ops.MUL, flag, flag, touched)
            inner.add(ops.JZ, flag, 1)
            inner.add(ops.FAIL, ops.ERROR)
            writer.unless(known, inner)
            for name, place in (("previous_reading", reading), ("previous_line_value", line), ("was_active", crossed)):
                slot = self.layout.find(condition, name)
                self.layout.write(slot)
                writer.add(ops.MOV, slot.offset, place)

    def _command(self, writer, component, index, entry, time, gives):
        """``drivers.sequence_command``: what a command gives its target at ``time``.

        With ``gives`` the target is given it, as the evaluation of a Sequence
        does. Without, the evaluation stops where an active command has no value,
        as ``drivers.commands_present`` does at a point that is kept.
        """
        key = (id(component), index)
        if key not in self._commands:
            target = entry.target
            if type(target) is not State or target._expr is not None:
                raise Refused("a command whose target is no State with a number of its own")
            if entry.missing not in ("hold", "skip", "error") and type(entry.missing) is not str:
                raise Refused("a command with a way of its own for a value that is missing")
            for name in ("target", "trace", "missing", "condition_terms", "transform", "scale", "offset"):
                self._same.append((entry, name, getattr(entry, name)))
            self._commands[key] = self._trace(component, entry)
        (times, values), length = self._commands[key]
        own = lambda name: self.own(("command", id(entry), name))   # noqa: E731
        boundary = self.optional(component, "_command_left_boundary")
        activation, active = self.optional(entry, "activation_time"), self.number(entry, "is_active", "b")
        first, last = own("first"), own("last")
        # The first and the last time of the trace: what a table gives before its start and after its end.
        writer.add(ops.INTERP, first, self.constant(-math.inf), times, times)
        writer.add(ops.INTERP, last, self.constant(math.inf), times, times)
        known, at_boundary, begins, skip, start = (own(name) for name in ("known", "at boundary", "begins", "skip", "start"))
        writer.add(ops.EQ, known, activation, activation)
        # At the left side of the instant at which this command starts, it is not there yet.
        writer.add(ops.EQ, skip, boundary, boundary)
        self._same_time(writer, time, boundary, at_boundary)
        writer.add(ops.MUL, skip, skip, at_boundary)
        writer.add(ops.MUL, skip, skip, known)
        if entry.condition_terms:
            writer.add(ops.MUL, skip, skip, active)
        writer.add(ops.ADD, start, activation, first)
        writer.add(ops.MAX2, start, activation, start)
        self._same_time(writer, start, boundary, begins)
        writer.add(ops.MUL, skip, skip, begins)
        # Whether it acts at this time, and since when.
        acts, since = own("acts"), own("since")
        writer.add(ops.MOV, since, activation)
        if entry.condition_terms:
            writer.add(ops.MUL, acts, active, known)
        else:
            writer.add(ops.JNZ, known, 1)
            writer.add(ops.MOV, since, self.constant(0.0))
            writer.add(ops.GE, acts, time, since)
            writer.add(ops.MAX2, acts, active, acts)
            self._same_time(writer, time, since, begins)
            writer.add(ops.MAX2, acts, acts, begins)
        writer.add(ops.NOT, skip, skip)
        writer.add(ops.MUL, acts, acts, skip)
        inner = writer.inside()
        # ``Sequence._sample_command_trace``: the trace at the time since the command began.
        local, moved, raw, flag, finite = (own(name) for name in ("local", "moved", "raw", "flag", "finite"))
        inner.add(ops.SUB, local, time, since)
        inner.add(ops.MOV, moved, local)
        inner.add(ops.LT, flag, local, first)
        self._same_time(inner, local, first, begins)
        inner.add(ops.MUL, flag, flag, begins)
        inner.add(ops.JZ, flag, 1)
        inner.add(ops.MOV, moved, first)
        inner.add(ops.GT, flag, local, last)
        self._same_time(inner, local, last, begins)
        inner.add(ops.MUL, flag, flag, begins)
        inner.add(ops.JZ, flag, 1)
        inner.add(ops.MOV, moved, last)
        # Inside the trace, at a time that is a number: else there is no value.
        inner.add(ops.GE, flag, moved, first)
        inner.add(ops.LE, finite, moved, last)
        inner.add(ops.MUL, flag, flag, finite)
        self._is_finite(inner, local, finite)
        inner.add(ops.MUL, flag, flag, finite)
        if length == 1:
            inner.add(ops.EQ, finite, moved, first)
            inner.add(ops.MUL, flag, flag, finite)
        inner.add(ops.MOV, raw, self.constant(math.nan))
        inner.add(ops.JZ, flag, 1)
        inner.add(ops.INTERP, raw, moved, times, values)
        # ``Sequence._converted_command_value``: a value that is missing stays missing.
        value = own("value")
        scale, offset = self._input(inner, entry.scale), self._input(inner, entry.offset)
        inner.add(ops.MUL, value, scale, raw)
        inner.add(ops.ADD, value, offset, value)
        self._is_finite(inner, raw, flag)
        self._is_finite(inner, scale, finite)
        inner.add(ops.MUL, flag, flag, finite)
        self._is_finite(inner, offset, finite)
        inner.add(ops.MUL, flag, flag, finite)
        if entry.transform is not None:
            if type(entry.transform) is not types.FunctionType:
                raise Refused("a command whose transform is no plain function")
            changed = inner.inside()
            changed.add(ops.MOV, value, self._called_with(changed, entry.transform, [value]))
            inner.unless(flag, changed)
        self._is_finite(inner, value, finite)
        inner.add(ops.MUL, flag, flag, finite)
        if not gives:
            inner.fail_unless(flag, ops.ERROR)
        else:
            slot = self.state_slot(entry.target)
            if slot.kind != "f":
                raise Refused("a command whose target holds a truth value")
            self.layout.write(slot)
            found, missing = inner.inside(), inner.inside()
            found.add(ops.MOV, slot.offset, value)
            if entry.missing == "hold":
                kept = missing.inside()
                kept.add(ops.MOV, slot.offset, self.optional(entry, "last_value"))
                missing.unless(self.number(entry, "has_last_value", "b"), kept)
            elif entry.missing != "skip":
                # ``Sequence._handle_missing_command`` raises an error.
                missing.add(ops.FAIL, ops.ERROR)
            inner.either(flag, found, missing)
        writer.unless(acts, inner)

    def _feedback(self, writer, component, item):
        """``drivers.feedback_input`` where the Sequence holds no command yet: its own target as it was a step ago.

        The places of its numbers: several for an array. So do ``_before`` and ``_inputs`` give them.
        """
        if item is self._whole_target(component):
            return self._before(writer, component, "own", item)
        return self._inputs(writer, item)

    @staticmethod
    def _whole_target(component):
        """What the Sequence sets, of which ``component`` may be one number."""
        return component.sequence.target if type(component) is CommandNumber else component.target

    def _before(self, writer, component, index, item):
        """``Sequence._previous_input_value``: what an input was at the last step that was kept."""
        if type(item) is StateArray:
            before = [self.before_slot(state).offset for state in item._flat_members]
        elif type(item) is State:
            slot = self.before_slot(item)
            if item._array_shape and slot.kind != "f":
                raise Refused("the history of an array of something other than floats")
            before = range(slot.offset, slot.offset + slot.size)
        else:
            return self._inputs(writer, item)
        places = [self.own(("before", id(component), index, number)) for number in range(len(before))]
        for place, source in zip(places, before):
            writer.add(ops.PAST, place, source)
        return places

    def _inputs(self, writer, item):
        """The places of the numbers of an input: of each of its numbers where it holds an array."""
        if type(item) is StateArray:
            # Truth values together are an array of another kind.
            self._float_only(item._flat_members)
            return [self._input(writer, state) for state in item._flat_members]
        if type(item) is State and item._array_shape:
            cells, _ = self.array_value(writer, item)
            if cells.kind != "f":
                raise Refused("an array of something other than floats, given to a Sequence")
            return cells.at.ravel().tolist()
        return [self._input(writer, item)]

    def _given_floats(self, component, code):
        """Refuse a truth value among the inputs that the function ``code`` takes as a float."""
        numbers = [number for item in component._input_list for number in (
            item._flat_members if type(item) is StateArray else
            [None] * math.prod(item._array_shape) if type(item) is State and item._array_shape else (item,))]
        for origin in code.floats:
            if origin[0] == "argument" and 1 <= origin[1] <= len(numbers):
                self._float_only(numbers[origin[1] - 1])

    def _asked_with(self, writer, component):
        """``drivers.sequenced_value``: the places of what the function of a Sequence is given beside the time.

        One that feeds back reads the values as they are now, but for its own
        command, which is the one that was kept last. Any other reads what was
        kept last of all of them.
        """
        if self._checked(component) == "feedback":
            return [place for item in component._input_list for place in self._feedback(writer, component, item)]
        return [place for index, item in enumerate(component._input_list)
                for place in self._before(writer, component, index, item)]

    def _commit_held(self, writer, component):
        """``drivers.commit_held``: a command that is held through each step is given anew, and kept."""
        numbers = numbers_of(component) if self._checked(component) == "array" else (component,)
        if id(numbers[0]) not in self._acting:
            return
        inner = writer.inside()
        asked = [self.clock()] + self._asked_with(inner, numbers[0])
        if type(numbers[0]) is CommandNumber:
            # The whole command is worked out from what was kept last before any number of it is kept.
            found = self._called_for_all(inner, numbers[0], asked)
            kept = [self.own(("kept", id(number))) for number in numbers]
            for place, given in zip(kept, found):
                inner.add(ops.MOV, place, given)
            found = kept
        else:
            found = [self._command_for(inner, component, asked)]
        holds = [self.number(number, "_step_held", "b") for number in numbers]
        for number, place in zip(numbers, found):
            target = self.state_slot(number.target)
            inner.add(ops.MOV, target.offset, place)
            inner.wrote(number.target)
            before, second = self.before_slot(number.target), self.before_slot(number.target, "_second_previous")
            for slot in (target, before, second):
                self.layout.write(slot)
            inner.add(ops.SHIFT, 0, target.offset, before.offset, second.offset)
        writer.unless(holds[0], inner)

    def _input(self, writer, item):
        """``Sequence._read``: the value of an input, which is a State or a number that was given."""
        if type(item) is float:
            return self.constant(item)
        if type(item) in (int, bool):
            return self.constant(float(item))
        return self.value(writer, item)

    def _command_for(self, writer, component, places):
        """The place of the command that the function of a Sequence gives for the numbers at ``places``."""
        if type(component) is CommandNumber:
            return self._called_for_all(writer, component, places)[component.place]
        return self._called_with(writer, self._function_of(component), places, sequence=component)

    def _called_for_all(self, writer, component, places):
        """The places of the whole command that the function gives of which ``component`` is one number."""
        return self._called_with(writer, self._function_of(component), places, component._shape, component)

    def _called_with(self, writer, function, places, shape=None, sequence=None):
        """Write the operations of ``function`` for the numbers at ``places``; the place of what it gives,
        or the places of the array of ``shape``."""
        code = self._function_code(function, sequence)
        where = self._placed(writer, function, code, places, shape)
        return int(where[code.result]) if shape is None else where[code.result].tolist()

    def _placed(self, writer, function, code, places, shape=None):
        """Write the operations ``code`` of ``function`` for the numbers at ``places``; where each place of it lies."""
        if code.shape != shape:
            raise Refused(f"{function.__qualname__} gives back another number of values than are set with it")
        if code.arguments != len(places):
            raise Refused(f"{function.__qualname__} takes other values than it is given")
        room = self._temporary_start
        if code.temporaries > self._temporaries:
            # The room was made for the components: a law that works with more numbers has room of its own.
            room = int(self.own_block(("temporaries", code.temporaries), code.temporaries)[0])
        self._note(code, function)
        where = np.full(len(code.places), -1, dtype=np.int64)
        for index, place in enumerate(code.places):
            kind = place[0]
            if kind == "argument":
                where[index] = places[place[1]]
            elif kind == "constant":
                where[index] = self._constant(place[1])
            elif kind == "global":
                where[index] = self.global_place(code.names_of(place[2]), place[1])
            elif kind == "temporary":
                where[index] = room + place[1]
            else:
                raise Refused(f"{function.__qualname__} reads something that is no number")
        self._write(writer, code, code.code, where, {})
        return where

    def _finite(self, writer, place, status=ops.ERROR):
        """Stop with ``status`` where the number at ``place`` is not finite."""
        difference, same = self.own("finite difference"), self.own("finite")
        writer.add(ops.SUB, difference, place, place)
        writer.add(ops.EQ, same, difference, difference)
        writer.fail_unless(same, status)

    def _probe_inputs(self, writer, component):
        """``Sequence._event_probe_inputs``: its inputs now, with its own target as the command it holds."""
        places = []
        for index, item in enumerate(component._input_list):
            if item is not self._whole_target(component):
                places.extend(self._inputs(writer, item))
                continue
            of = numbers_of(component.sequence) if type(component) is CommandNumber else (component,)
            for number in of:
                command = self.optional(number, "_event_command")
                place, missing = self.own(("probe", id(number), index)), self.own(("missing", id(number)))
                writer.add(ops.MOV, place, command)
                writer.add(ops.NE, missing, command, command)
                asked = writer.inside()
                asked.add(ops.MOV, place, self._input(asked, number.target))
                writer.unless(missing, asked)
                places.append(place)
        return places

    def _request(self, writer, component, time, places):
        """``Sequence._event_request_from_inputs``: what its function asks for, which must be a finite number."""
        found = self._command_for(writer, component, [time] + list(places))
        place = self.own(("request", id(component)))
        writer.add(ops.MOV, place, found)
        self._finite(writer, place)
        return place

    def _holds(self, writer, component, time):
        """``drivers.event_holds``: stop when an event Sequence asks for another command at this point."""
        requested = self._request(writer, component, time, self._probe_inputs(writer, component))
        close = self.own("close")
        writer.add(ops.CLOSE, close, requested, self.optional(component, "_event_command"))
        writer.fail_unless(close, ops.ERROR)

    def _array(self, owner, name, size):
        """The slot of the array ``owner.name`` of ``size`` numbers."""
        slot = self.layout.find(owner, name)
        if slot is None:
            slot = self.layout.slot(owner, name, "f", (size,))
        if slot.size != size:
            raise Refused("an array of the step loop of another length than its Sequence reads")
        return slot

    def _predict_events(self, sequences, memory):
        """``drivers.predict_events``: stop where an event Sequence would ask for another command inside the step."""
        # Asked where the last step was accepted, before the next begins: a rate is the one that step
        # stored. A difference over the step would read the history that was moved here, and give zero.
        writer = _Writer(self, accepted=True)
        now, dt, time = (self.number(memory, name) for name in ("now", "dt", "time"))
        elapsed, end = self.own("elapsed"), self.own("end time")
        writer.add(ops.SUB, elapsed, now, time)
        for index, component in enumerate(sequences):
            if self._checked(component) != "event":
                raise Refused("a Sequence that is no event Sequence among them")
            values = self._probe_inputs(writer, component)
            old = self._array(memory, f"guards_{index}", len(values))
            for value in values:
                self._finite(writer, value)
            ends = []
            for position, value in enumerate(values):
                change, place = self.own("change"), self.own(("end", id(component), position))
                writer.add(ops.SUB, change, value, old.offset + position)
                writer.add(ops.MUL, change, change, dt)
                writer.add(ops.DIV, change, change, elapsed)
                writer.add(ops.ADD, place, value, change)
                ends.append(place)
            for place in ends:
                self._finite(writer, place)
            writer.add(ops.ADD, end, now, dt)
            requested = self._request(writer, component, end, ends)
            close = self.own("close")
            writer.add(ops.CLOSE, close, requested, self.optional(component, "_event_command"))
            writer.fail_unless(close, ops.ERROR)
            self.layout.write(old)
            for position, value in enumerate(values):
                writer.add(ops.MOV, old.offset + position, value)
        self.layout.write(self.layout.find(memory, "time"))
        writer.add(ops.MOV, time, now)
        return self._program(writer)

    def _event_inputs(self, sequences, memory):
        """``drivers.event_inputs``: the guard inputs of each event Sequence at the current point."""
        writer = _Writer(self)
        for index, component in enumerate(sequences):
            self._checked(component)
            values = self._probe_inputs(writer, component)
            slot = self._array(memory, f"inputs_{index}", len(values))
            self.layout.write(slot)
            for position, value in enumerate(values):
                writer.add(ops.MOV, slot.offset + position, value)
        return self._program(writer)

    def _sample_inputs(self, sequences, memory):
        """``drivers.sample_inputs``: what each sampled Sequence measures at the current point."""
        writer = _Writer(self)
        for index, component in enumerate(sequences):
            self._checked(component)
            values = [place for item in component._input_list for place in self._inputs(writer, item)]
            slot = self._array(memory, f"samples_{index}", len(values))
            self.layout.write(slot)
            for position, value in enumerate(values):
                writer.add(ops.MOV, slot.offset + position, value)
        return self._program(writer)

    def _sample_law(self, component, memory, index):
        """``lane.sample_law``: the command the law of sampled Sequence ``index`` gives for what it measured.

        The time of the sample is put at ``law_places[index][0]`` before, and the command is at
        ``law_places[index][1]`` after. A command that is not finite stops it: Python then calls the law.
        A law with a memory reads it at ``law_memories[index]`` and leaves the new one behind it; whoever
        accepts the sample takes that over. Where a law sets a ``StateArray``, the first number of the
        command has it run, once and with one memory for all of them.
        """
        self._checked(component)
        writer = _Writer(self)
        measured = self.layout.find(memory, f"samples_{index}")
        if component._has_active:
            if measured is None or not measured.size:
                raise Refused("what a sampled Sequence measures is not held")
            self.law_active[index] = measured.offset + measured.size - 1
        keeper = index - (component.place if type(component) is CommandNumber else 0)
        if keeper != index:
            if keeper not in self.law_places:
                raise Refused("a law that sets several numbers and is not run")
            time, command = self.law_places[keeper]
            self.law_places[index] = (time, command + component.place)
            self.law_memories[index] = (-1, 0, self.law_memories[keeper][2])
            self.law_keepers[index] = keeper
            return self._program(writer)
        function = self._function_of(component)
        given = component._law_inputs
        names = ("dt",) * bool(component._sample_pass_dt) + ("memory",) * bool(component._sample_pass_memory)
        shape = memories.shape_of(component._sample_memory) if "memory" in names else "none"
        if shape is None or len(memories.kinds(shape)) > memories.LARGEST:
            raise Refused("a law with a memory that is no row of numbers")
        try:
            code, shape = read_law(function, 1 + len(given), names, shape, self._arrays_given(component))
        except Unread as reason:
            raise Refused(f"{getattr(function, '__qualname__', function)}: {reason}") from None
        held = self.law_memories.get(index)
        if held is not None and held[2] != shape:
            raise Refused("a law with a memory of another shape than before")
        count = component._input_count()
        if measured is None or measured.size != count:
            raise Refused("what a sampled Sequence measures is not held")
        count -= component._has_active
        size = 1 if component._shape is None else math.prod(component._shape)
        time = self.own(("law time", id(component)))
        commands = self.own_block(("law", id(component)), size).tolist()
        places = [time] + [measured.offset + position for position in range(count)]
        if any(place[0] not in ("argument", "constant", "global", "temporary") for place in code.places):
            raise Refused(f"{function.__qualname__} takes other values than it is given")
        if "dt" in names:
            places.append(self.number(component, "_sample_period"))
        numbers = len(memories.kinds(shape)) if shape is not None else 0
        # What it holds, what the last sample gave, and what was held before that.
        kept = self.own_block(("law memory", id(component)), 3 * numbers).tolist()
        places.extend(kept[:numbers])
        self._same.append((component.function, "_value", function))
        self._given_floats(component, code)
        if code.powers and any(type(item) not in (State, StateArray) for item in given):
            raise Refused("a power in a function that is given a plain number")
        where = self._placed(writer, function, code, places, component._shape)
        results = [int(where[place]) for place in np.ravel(code.result)]
        for result in results:
            self._finite(writer, result)
        for command, result in zip(commands, results):
            writer.add(ops.MOV, command, result)
        for k in range(numbers):
            writer.add(ops.MOV, kept[numbers + k], int(where[code.memory[0][k]]))
        self.law_places[index] = (time, commands[0])
        self.law_memories[index] = (kept[0] if kept else -1, numbers, shape)
        self.law_keepers[index] = index
        return self._program(writer)

    def _predict_instant(self, sequences, memory):
        """``drivers.predict_instant``: where between two points an event Sequence first asks for another command."""
        writer = _Writer(self)
        left, right = self.number(memory, "low_time"), self.number(memory, "high_time")
        least = self.own("least")
        writer.add(ops.MOV, least, self.constant(2.0))
        half, one = self.constant(0.5), self.constant(1.0)
        for index, component in enumerate(sequences):
            if self._checked(component) != "event":
                raise Refused("a Sequence that is no event Sequence among them")
            size = component._input_count()
            low_values, high_values = self._array(memory, f"low_{index}", size), self._array(memory, f"high_{index}", size)
            bend_values = self._array(memory, f"bend_{index}", size)
            command = self.optional(component, "_event_command")
            used = writer.inside()
            first, last = self.own("first close"), self.own("last close")
            asked = self._request(used, component, left, [low_values.offset + k for k in range(size)])
            used.add(ops.CLOSE, first, asked, command)
            asked = self._request(used, component, right, [high_values.offset + k for k in range(size)])
            used.add(ops.CLOSE, last, asked, command)
            used.add(ops.NOT, last, last)
            used.add(ops.MUL, first, first, last)
            search = used.inside()
            low, high, left_count = self.own("low"), self.own("high"), self.own("passes")
            fraction, time, close = self.own("fraction"), self.own("instant"), self.own("close")
            search.add(ops.MOV, low, self.constant(0.0))
            search.add(ops.MOV, high, one)
            search.add(ops.MOV, left_count, self.constant(24.0))
            loop = search.inside()
            loop.add(ops.ADD, fraction, low, high)
            loop.add(ops.MUL, fraction, fraction, half)
            values = []
            share, bent = self.own("share"), self.own("bent")
            loop.add(ops.SUB, share, one, fraction)
            loop.add(ops.MUL, share, fraction, share)
            for k in range(size):
                place = self.own(("between", k))
                loop.add(ops.SUB, place, high_values.offset + k, low_values.offset + k)
                loop.add(ops.MUL, place, fraction, place)
                loop.add(ops.ADD, place, low_values.offset + k, place)
                loop.add(ops.MUL, bent, share, bend_values.offset + k)
                loop.add(ops.ADD, place, place, bent)
                values.append(place)
            loop.add(ops.SUB, time, right, left)
            loop.add(ops.MUL, time, fraction, time)
            loop.add(ops.ADD, time, left, time)
            asked = self._request(loop, component, time, values)
            loop.add(ops.CLOSE, close, asked, command)
            loop.add(ops.JZ, close, 2)
            loop.add(ops.MOV, low, fraction)
            loop.add(ops.JMP, 1)
            loop.add(ops.MOV, high, fraction)
            body = loop.body()
            search.extend(body)
            search.add(ops.SUB, left_count, left_count, one)
            search.add(ops.JNZ, left_count, -(len(body) + 2))
            search.add(ops.LT, close, high, least)
            search.add(ops.JZ, close, 1)
            search.add(ops.MOV, least, high)
            used.unless(first, search)
            writer.unless(self.number(memory, f"use_{index}"), used)
        self.layout.write(self.layout.slot(memory, "fraction", "f", ()))
        writer.add(ops.MOV, self.layout.find(memory, "fraction").offset, least)
        return self._program(writer)

    def _event_asks(self, sequences, memory):
        """``lane.event_asks``: whether each event Sequence asks for another command with the inputs it is given."""
        writer = _Writer(self)
        for index, component in enumerate(sequences):
            if self._checked(component) != "event":
                raise Refused("a Sequence that is no event Sequence among them")
            size = component._input_count()
            time = self.number(memory, f"ask_time_{index}")
            inputs = self._array(memory, f"asks_{index}", size)
            change = self.number(memory, f"change_{index}")
            requested = self._request(writer, component, time, [inputs.offset + k for k in range(size)])
            close = self.own("close")
            writer.add(ops.CLOSE, close, requested, self.optional(component, "_event_command"))
            writer.add(ops.NOT, change, close)
            # And the command it asks for, which a switch taken in the steps by stages commits.
            writer.add(ops.MOV, self.number(memory, f"asked_{index}"), requested)
        return self._program(writer)

    def director(self):
        """The class that takes the steps that are no plain ones on this code."""
        from .lane import Steps

        return Steps

    # ---- Functions that run in Python --------------------------------------------------------
    def _lookup(self, component):
        """What a Lookup is called with, where the evaluator can call it in Python; see ``compiler.outside``."""
        found = self._lookups.get(id(component))
        if found is not None and not found.known:
            raise Refused("Lookups that are given what each other give")
        if found is None:
            from fullflow.System.Components.Lookup import _ATOMS, _INPUT_METHODS, Lookup, LookupAttribute

            if component._output_states \
                    or not component.cache or not component.reuse_existing \
                    or "evaluate_states" in component.__dict__ \
                    or any(getattr(type(component), name) is not getattr(Lookup, name) for name in _INPUT_METHODS):
                raise Refused("a Lookup with outputs of its own")
            passed, followed = self._passed(component)
            from fullflow.Engine.compiler.reach import _holds_network, reads_alone

            if reads_alone(component.callable):
                # Its last results cannot stand in for it: the same inputs may give another result.
                raise Refused("a Lookup whose function can read the network on its own")
            self._same.append((component, "callable", component.callable))
            self._fixed.append((component, "args", component.args, tuple(component.args)))
            self._fixed.append((component, "kwargs", component.kwargs, tuple(component.kwargs.items())))
            found = self._lookups[id(component)] = _Called(component, len(self._lookups))

            def given(raw, depth=0):
                kind = type(raw)
                if kind in _ATOMS:
                    return ("fixed", raw)
                if kind is LookupAttribute:
                    other = self._lookup(raw.lookup)
                    if raw.lookup._input_is_active(raw.name):
                        # What that Lookup was given under the name: Python reads the input itself.
                        return given(raw.lookup.kwargs[raw.name], depth)
                    return self._handed(found, other, raw.name, self._output_now(raw))
                if kind in (tuple, list, dict) and depth < 4:
                    # What holds several inputs together, taken apart as ``_resolve_lookup_value`` takes it.
                    items = tuple(raw.items()) if kind is dict else tuple(raw)
                    if kind is dict and any(type(name) not in _ATOMS for name in raw):
                        raise Refused("a Lookup input with names that are no plain names")
                    self._held_together.append((raw, items))
                    if kind is dict:
                        return (dict, [(name, given(item, depth + 1)) for name, item in items])
                    return (kind, [given(item, depth + 1) for item in items])
                if kind is Lookup:
                    # Its result, for what it is given now: the function that gave it may change it in place.
                    other = self._lookup(raw)
                    other.whole = True
                    if other not in found.first:
                        found.first.append(other)
                    found.sources.extend(other.sources)
                    return ("result", other)
                if kind is not State:
                    if _holds_network(raw) or (callable(raw) and reads_alone(raw)):
                        raise Refused(f"a Lookup input of the kind {kind.__name__}")
                    return ("fixed", raw)
                found.sources.append(raw)
                options = chosen_options(raw)
                if options is not None:
                    # The function is given the text whose place among them the values hold.
                    return ("number", len(found.sources) - 1, _Texts(options))
                return ("number", len(found.sources) - 1, float)

            found.args = [given(raw) for raw in component.args]
            found.kwargs = [(name, given(component.kwargs[name])) for name in passed]
            found.followed = followed
            found.known = True
            found.plain = component._plain_inputs()
            found.settled = found.plain and not any(_numbered(how) for how in found.args)
            self.layout.outside_reasons[id(component)] = "the evaluator calls the function of every Lookup"
            self._refreshed.append(component)
        return found

    def _passed(self, component):
        """The names of the inputs that a Lookup's function is called with, and of those that a fallback follows."""
        fallbacks = component._input_fallback_states
        self._same.append((component, "priority", component.priority))
        self._fixed.append((component, "_input_fallback_states", fallbacks, tuple(fallbacks.items())))
        if component._plain_inputs():
            return tuple(component.kwargs), ()
        settled = component._settled_inputs()
        if settled is None:
            raise Refused("a Lookup whose inputs are not settled")
        return settled

    @property
    def outside(self):
        """The Lookups whose function runs in Python, called from the operations."""
        return [record for record in self._lookups.values() if record.outputs or record.kept or record.whole]

    def _handed(self, found, other, key, now, depth=0):
        """How an output of the Lookup ``other``, or a part of one, is given to the Lookup ``found``.

        Number by number, as ``compiler.outside`` gives it. A name and the way
        that numbers are held together are taken as they are now: ``other`` is called first, and the evaluation stops where they are
        no longer that.
        """
        from fullflow.System.Components.Lookup import _ATOMS

        kind = type(now)
        if kind in (float, bool, int):
            if key in other.kept or other.kinds.setdefault(key, kind) is not kind:
                raise Refused("a Lookup output that is one thing here and another there")
            found.sources.append((other, key))
            return ("number", len(found.sources) - 1, kind)
        path = key if type(key) is tuple else (key,)
        if kind in (str, bytes, type(None)):
            expected, parts = now, None
        elif depth < 4 and kind in (tuple, list):
            expected = _Shape(kind, len(now))
            parts = [self._handed(found, other, path + (index,), item, depth + 1) for index, item in enumerate(now)]
        elif depth < 4 and kind is dict and all(type(name) in _ATOMS for name in now):
            expected = _Shape(dict, tuple(now))
            parts = [(name, self._handed(found, other, path + (name,), item, depth + 1)) for name, item in now.items()]
        else:
            raise Refused(f"a Lookup that is given an output of the kind {kind.__name__}")
        if not _stays(other.kept.setdefault(key, expected), expected):
            raise Refused("a Lookup output that is one thing here and another there")
        if other not in found.first:
            found.first.append(other)
        return ("fixed", now) if parts is None else (kind, parts)

    @staticmethod
    def _output_now(attribute):
        try:
            return attribute.lookup._get_output(attribute.name)
        except Exception as error:
            raise Refused(f"a Lookup output that cannot be read now: {type(error).__name__}") from None

    def _output(self, writer, attribute):
        """(the place, what it reads) of an output of a Lookup, with its function called where the inputs are new."""
        record = self._lookup(attribute.lookup)
        component = record.component
        name = attribute.name
        if component._input_is_active(name):
            # What it was given under that name: Python reads the input itself.
            raw = component.kwargs[name]
            if type(raw) in (int, bool):
                raise Refused("a whole number that a Lookup was given, read back")
            return self._operand(writer, raw)
        now = self._output_now(attribute)
        if type(now) not in (float, np.float64) or record.kinds.setdefault(name, type(now)) is not type(now):
            raise Refused(f"a Lookup output of the kind {type(now).__name__}")
        return self._part(writer, record, name)

    def _whole_output(self, writer, output):
        """(the place, what it reads) of what a Lookup's function gave, read whole as a number."""
        lookup = self._results[id(output)]
        if self._special(lookup) != "lookup":
            raise Refused("the result of a Lookup read as a number")
        record = self._lookup(lookup)
        now = output._value
        if type(now) not in (float, np.float64) or record.kinds.setdefault((), type(now)) is not type(now):
            raise Refused(f"the result of a Lookup of the kind {type(now).__name__}, read as a number")
        place, reads = self._part(writer, record, ())
        # The State that holds what it gave holds this number too, as Python has it, also for its history.
        slot = self.layout.find(output, "_value") or self.layout.slot(output, "_value", "f", ())
        self.layout.write(slot)
        writer.add(ops.MOV, slot.offset, place)
        return slot.offset, reads

    def _part(self, writer, record, key):
        """(the place, what it reads) of the number that a Lookup gives under ``key``: a name, or the way to a part."""
        if key not in record.outputs:
            record.outputs.append(key)
        return self.own(("outside", id(record.component), key)), self._asked(writer, record)

    def _asked(self, writer, record):
        """Write the call of a Lookup's function, which runs where its inputs are new; what its results read."""
        key = ("outside", id(record.component))
        asked = len(record.outputs) + len(record.kept)
        made = writer.made.get(key)
        if made is not None and all(writer.written.get(leaf, -1) < made[1] for leaf in made[2]) and made[0] == asked:
            return made[2]
        reads = set()
        places = []
        for source in record.sources:
            if type(source) is State and source._expr is None:
                places.append(self.state_slot(source).offset)
                reads.add(id(source))
            else:
                where, leaves = self.formula(writer, source) if type(source) is State else self._part(writer, *source)
                places.append(where)
                reads |= leaves
        for other in record.first:
            reads |= self._asked(writer, other)
        if record.places and tuple(places) != tuple(record.places):
            raise Refused("the inputs of a Lookup lie in other places from one read to the next")
        record.places = tuple(places)
        writer.add(ops.OUTSIDE, record.number)
        reads = frozenset(reads)
        writer.made[key] = (asked, writer.count, reads)
        return reads

    def _python(self, index):
        """Run the Lookup ``index`` in Python for the inputs the values hold; 1 when it gave its outputs."""
        clock = _clock.ACTIVE
        if clock is None:
            return self._python_now(index)
        record = self._outside_list[index]
        if isinstance(record, _InPython):
            key = ("component", id(record.component))
            clock.name(key, record.component)
            clock.why[key] = f"{record.what} in Python: {record.why}"
            clock.enter(key)
        else:
            clock.enter(clock.lookup(record.component)[0])
        try:
            return self._python_now(index)
        finally:
            clock.leave()

    def _python_now(self, index):
        try:
            if interrupts.arrived and interrupts.held(self):
                # Ctrl-C is held back: the operations stop here, and it is given once they have returned.
                return 0
            record = self._outside_list[index]
            component = record.component
            values = self.buffers["values"]
            if isinstance(record, _InPython):
                return record.give(values)
            result = record.run(values)
            if record.kept:
                for key, expected in record.kept.items():
                    if not _stays(_reached(component, result, key), expected):
                        return 0
            clock = _clock.ACTIVE
            if clock is not None:
                # Reading an output may work it out: the time is the package's.
                began = _clock.now()
                try:
                    return self._outputs(record, component, result, values)
                finally:
                    clock.add(clock.lookup(component)[1], _clock.now() - began, len(record.outputs))
            return self._outputs(record, component, result, values)
        except Exception:    # noqa: BLE001 - Python evaluates the point, and says what is wrong with it
            return 0
        except BaseException as stopped:    # noqa: BLE001 - Ctrl-C and the like: given on once the code has returned
            self._stopped = stopped
            return 0

    @staticmethod
    def _outputs(record, component, result, values):
        """Put the outputs that the Lookup gave into the values; 1 when each is a number of its kind."""
        kinds = record.kinds
        for key, place in zip(record.outputs, record.out):
            if type(key) is str:
                number = component._extract_output_value(result, key)
            else:
                number = _reached(component, result, key)
            if type(number) is not kinds.get(key, float):
                return 0
            values[place] = number
            if type(number) is int and int(values[place]) != number:
                # Too large for a float to hold it.
                return 0
        return 1

    def _reserve(self):
        """Room at the start of the values for the numbers that the code names and for what it works with.

        Every class is read first: how many of each there are is then known, and
        nothing has to be moved once places are given out.
        """
        constants, temporaries = {_bits(value) for value in (0.0, 1.0, 2.0, 0.5, 24.0)}, 0
        for component in self.cache.component_list:
            if not self._plain(component):
                # What is known by what it is says at once whether it is taken.
                special = self._special(component)
                if special == "map" and component._logarithmic is None:
                    raise Refused("a Map that was not made from a table")
                if special == "sequence":
                    self._checked(component, early=True)
        for component in self.cache.component_list:
            codes = [code for code in self._methods(component) if type(code) is not _EquationsInPython]
            if self._special(component) == "sequence" and component._function_sequence:
                try:
                    codes.append(self._function_code(self._function_of(component), component))
                except (Refused, Unread):
                    # Python calls a law of samples that cannot be read.
                    if not component._sample_enabled:
                        raise
            if self._special(component) == "sequence" and component._command_entries:
                from fullflow.System.Components.Sequence import _COMMAND_TIME_EPS

                constants.update(_bits(value) for value in (math.inf, -math.inf, math.nan, float(_COMMAND_TIME_EPS)))
                for entry in component._command_entries:
                    constants.update(_bits(value) for value in (entry.scale, entry.offset)
                                     if type(value) in (float, int, bool))
                    if type(entry.transform) is types.FunctionType:
                        codes.append(self._function_code(entry.transform))
            if self._special(component) == "sensor":
                constants.update(_bits(value) for value in (math.nan, 1.0e-12))
            for code in codes:
                if code is None:
                    continue
                self._given_arrays.update(id(self._at(component, place[1])) for place in code.places
                                          if place[0] == "element" and place[2] == 0 and place[1] in code.writes)
                temporaries = max(temporaries, code.temporaries)
                constants.update(place[1] for place in code.places if place[0] == "constant")
                for place in code.places:
                    if place[0] == "global":
                        # A number of the module is named in the code as a number of its own.
                        names = code.names_of(place[2])
                        value = None if names is None else names.get(place[1])
                        if type(value) in (int, float):
                            constants.add(_bits(float(value)))
        for found, _ in self._in_python.values():
            # An array that Python gives changes as one that the operations give does.
            self._given_arrays.update(found.gives)
        for block in self.program.blocks:
            if block.cyclic:
                constants.update(_bits(value) for value in (self.program.tolerance, float(self.program.max_passes)))
        self._constant_start = 0
        self._constant_room = len(constants) + 24
        self._temporary_start = self._constant_room
        self._temporaries = temporaries + 4
        self.layout.sizes["values"] = self._first_slot = self._constant_room + self._temporaries
        for key in sorted(constants):
            self._constant(key)

    # ---- Places ----------------------------------------------------------------------------
    def constant(self, value):
        """The place of a number that the code names."""
        return self._constant(_bits(value))

    def _constant(self, key):
        place = self._constants.get(key)
        if place is None:
            if len(self._constants) >= self._constant_room:
                raise Refused("more numbers named in the code than there is room for")
            place = self._constants[key] = self._constant_start + len(self._constants)
        return place

    def _followed(self, state):
        """What ``state`` follows now. The operations are written for that, and fit no longer once it follows another."""
        key = id(state)
        if key not in self._formulas:
            self._formulas[key] = (state, state._expr)
        return state._expr

    def state_slot(self, state):
        """The slot of a State that holds a number of its own."""
        if type(state) is not State or self._followed(state) is not None:
            raise Refused("a value that is no State with a number of its own")
        if id(state) in self._results:
            # Read through ``_whole_output``, which calls the Lookup's function where its inputs are new.
            raise Refused("the result of a Lookup read as a number")
        slot = self.layout.find(state, "_value")
        if slot is None:
            if type(state._value) not in (float, bool):
                raise Refused("a State that holds no number")
            if id(state) in self._results:
                # What a Lookup's function gave: no number of the model's own, and not read as one.
                raise Refused("the result of a Lookup read as a number")
            if state._lower_bound != -math.inf or state._upper_bound != math.inf or state._keep_feasible:
                if not any(state is unknown for unknown in self.unknowns):
                    raise Refused("a State with bounds that is no unknown")
            # A truth value stays one: it lies among the numbers as 1 or 0.
            slot = self.layout.slot(state, "_value", "b" if type(state._value) is bool else "f", ())
            self._kinds.append((state, slot.kind == "b"))
        return slot

    def before_slot(self, state, name="_previous"):
        """The slot of what a State was a step ago, or two; one that follows a formula keeps such values too."""
        slot = self.layout.find(state, name)
        if slot is None:
            if type(state) is not State:
                raise Refused("the history of something that is no State")
            if state._array_shape:
                return self.layout.slot(state, name, "f", state._array_shape)
            kind = "f"
            if self._followed(state) is None and id(state) not in self._results:
                kind = self.state_slot(state).kind
            slot = self.layout.slot(state, name, kind, ())
        return slot

    def view(self):
        if self._view is None:
            from fullflow.Engine.compiler.rates import rate_view

            self._view = rate_view(self.context)
        return self._view

    def step_slot(self):
        """Where the time a rate is taken over lies."""
        return self.layout.slot(self.view(), "h", "f", ())

    def rate_slots(self, node, chosen=True):
        """Where the stored rate of ``node`` lies; its history follows it, and then which of the two it reads.

        A rate that a component declares is read from its equations: it has no choice to make.
        """
        base = self._rates.get(id(node))
        if base is None:
            view, key = self.view(), id(node)
            known = self.layout.slot(view, f"known_{key}", "f", ())
            history = self.layout.slot(view, f"history_{key}", "f", ())
            if history.offset != known.offset + 1:
                raise Refused("the numbers of a rate do not lie in a row")
            if chosen:
                mode = self.layout.slot(view, f"mode_{key}", "f", ())
                if mode.offset != known.offset + 2:
                    raise Refused("the numbers of a rate do not lie in a row")
            base = self._rates[key] = known.offset
        return base

    def declared(self, node):
        """The integrated State's own equation where ``node`` is its rate, else None."""
        return self.context.direct.get(id(node.source))

    # ---- Values ----------------------------------------------------------------------------
    def value(self, writer, source):
        """The place where the value of ``source`` lies once what ``writer`` has written so far has run."""
        if type(source).__name__ == "LookupAttribute":
            return self._output(writer, source)[0]
        if type(source) is not State:
            raise Refused(f"a value of the kind {type(source).__name__}")
        if source._expr is None:
            if id(source) in self._results:
                return self._whole_output(writer, source)[0]
            return self.state_slot(source).offset
        if chosen_options(source) is not None:
            raise Refused(_CHOSEN)
        return self.formula(writer, source)[0]

    def _keeps_to(self, writer, state):
        """Stop the steps, for Python to go on, where ``state`` holds another of its texts than when they began.

        Python keeps the history of such a State as that of any text. While it
        holds one, that is the same at every step, and Python writes it once the
        steps end.
        """
        options = chosen_options(state)
        key = (id(state), CHOICE)
        found = self.layout.choices.get(key)
        slot = self.layout.find(state, CHOICE)
        if slot is None or found is None or found[2] is not slot:
            slot = self.layout.slot(state, CHOICE, "f", (), buffer="work")
            self.layout.choices[key] = (state, options, slot)
        elif found[1] != options:
            raise Refused("a State that holds one of several texts, and of others where it is read again")
        index, _ = self.formula(writer, state)
        held, now = self.own(("held", id(state))), self.own(("now", id(state)))
        # Which it held lies there as its place among them and one more.
        writer.add(ops.WORK_GET, held, slot.offset)
        writer.add(ops.ADD, now, index, self.constant(1.0))
        writer.add(ops.EQ, now, now, held)
        writer.fail_unless(now, ops.PYTHON)
        self.layout.held.add(id(state))

    def formula(self, writer, state):
        """(the place, what it reads) of a State that follows a formula, worked out where that is needed."""
        made = writer.made.get(id(state))
        if made is not None and all(writer.written.get(leaf, -1) < made[1] for leaf in made[2]):
            return made[0], made[2]
        if not state._array_shape and self._of_arrays(state._expr):
            cells, reads = self.array_value(writer, state)
            if cells.at.ndim:
                raise Refused("a formula of an array where a number is read")
            return int(cells.at), reads
        if state._lower_bound != -math.inf or state._upper_bound != math.inf or state._keep_feasible \
                or state._array_shape is not None:
            raise Refused("a formula with bounds or of an array")
        expression = self._followed(state)
        kind = type(expression)
        if kind is ValueReference:
            source = expression.source
            if type(source) is not State:
                raise Refused(f"a State that follows a {type(source).__name__}")
            if source._expr is None:
                return self.state_slot(source).offset, frozenset((id(source),))
            return self.formula(writer, source)
        if isinstance(expression, BinaryExpression):
            operation = _FORMULA.get(expression.operation)
            if operation is None:
                raise Refused(f"a formula with {getattr(expression.operation, '__name__', expression.operation)}")
            left, read_left = self._operand(writer, expression.left)
            right, read_right = self._operand(writer, expression.right)
            place = self._formula_slot(state)
            writer.add(operation, place, left, right)
            reads = read_left | read_right
        elif kind is type(_lambdas) and expression.__code__ in (_UNARY, _NEGATIVE, _ABSOLUTE):
            cells = dict(zip(expression.__code__.co_freevars, (cell.cell_contents for cell in expression.__closure__)))
            source, reads = self._operand(writer, cells["self"])
            place = self._formula_slot(state)
            if expression.__code__ is _NEGATIVE:
                writer.add(ops.NEG, place, source)
            elif expression.__code__ is _ABSOLUTE:
                writer.add(ops.ABS, place, source)
            else:
                number = _MATH.get(cells["func"])
                if number is None:
                    raise Refused(f"a formula with {getattr(cells['func'], '__name__', cells['func'])}")
                writer.add(ops.MATH, place, source, number)
        elif getattr(expression, "_fullflow_derivative", False):
            place, reads = self.rate(writer, state, expression)
        elif kind is type(_lambdas) and expression.__code__ in _lookup_lambdas():
            # ``LookupAttribute._binary_state``: an output of a Lookup and another value, in the order it reads them.
            cells = dict(zip(expression.__code__.co_freevars, (cell.cell_contents for cell in expression.__closure__)))
            operation = _FORMULA.get(cells["op"])
            if operation is None:
                raise Refused(f"a formula with {getattr(cells['op'], '__name__', cells['op'])}")
            first = expression.__code__ is _lookup_lambdas()[0]
            if first:
                left, read_left = self._operand(writer, cells["self"])
                right, read_right = self._operand(writer, cells["other"])
            else:
                left, read_left = self._operand(writer, cells["other"])
                right, read_right = self._operand(writer, cells["self"])
            place = self._formula_slot(state)
            writer.add(operation, place, left, right)
            reads = read_left | read_right
        elif kind is type(_lambdas) and expression.__code__ in _lookup_states():
            # ``Lookup._attribute_state``: an output of a Lookup, as a State.
            cells = dict(zip(expression.__code__.co_freevars, (cell.cell_contents for cell in expression.__closure__)))
            return self._output(writer, cells["self"]._attribute_for(cells["name"]))
        elif kind is types.FunctionType:
            # A function of the script. Worked out at every read: it may read numbers that are no States.
            return self._script(writer, expression)
        else:
            raise Refused(f"a formula of the kind {kind.__name__}")
        writer.made[id(state)] = (place, writer.count, reads)
        return place, reads

    # ---- Arrays ----------------------------------------------------------------------------
    @staticmethod
    def _of_arrays(expression):
        """Whether a formula works with arrays, whatever it gives."""
        if isinstance(expression, BinaryExpression):
            return expression.operation in _PRODUCTS or any(
                is_states(side) or type(side) is State and bool(side._array_shape)
                for side in (expression.left, expression.right))
        return type(expression) is types.FunctionType and expression.__code__ in _array_lambdas()

    def array_slot(self, state):
        """The slot of a State that holds an array of its own."""
        if type(state) is not State or self._followed(state) is not None or not state._array_shape:
            raise Refused("a value that is no State with an array of its own")
        slot = self.layout.find(state, "_value")
        if slot is None:
            if id(state) in self._results:
                raise Refused("the result of a Lookup read as an array")
            if array_of(state) != (state._array_shape, "f") or state._value.dtype != np.float64:
                raise Refused("a State that holds an array of something other than floats")
            slot = self.layout.slot(state, "_value", "f", state._array_shape)
        return slot

    def own_block(self, key, count):
        """Places among the values that follow each other, as ``own`` gives one."""
        found = self._own.get(key)
        if found is None:
            start = self.layout.sizes["values"]
            self.layout.sizes["values"] += count
            found = self._own[key] = np.arange(start, start + count, dtype=np.int64)
            self._own_places.update(found.tolist())
        return found

    def array_value(self, writer, source):
        """(the numbers, what they follow from) of a State, a ``StateArray`` or a number, as ``_math_value`` gives it."""
        if type(source) is StateArray:
            places, reads = [], frozenset()
            for state in source._flat_members:
                place, more = self._operand(writer, state)
                places.append(place)
                reads |= more
            return arrays.Cells(np.array(places, dtype=np.int64).reshape(source.shape)), reads
        if type(source) is not State:
            raise Refused(f"a formula of a {type(source).__name__}")
        expression = self._followed(source)
        if expression is None:
            if not source._array_shape:
                place, reads = self._operand(writer, source)
                return arrays.Cells(place), reads
            slot = self.array_slot(source)
            return arrays.Cells(np.arange(slot.offset, slot.offset + slot.size).reshape(slot.shape)), \
                frozenset((id(source),))
        if not source._array_shape and not self._of_arrays(expression):
            place, reads = self.formula(writer, source)
            return arrays.Cells(place), reads
        made = writer.made.get(("array", id(source)))
        if made is not None and all(writer.written.get(leaf, -1) < made[1] for leaf in made[2]):
            return made[0], made[2]
        try:
            cells, reads = self._array_formula(writer, source, expression)
        except arrays.Left as reason:
            raise Refused(str(reason)) from None
        if cells.shape != (source._array_shape or ()):
            raise Refused("a formula that gives an array of another shape than it did")
        writer.made["array", id(source)] = (cells, writer.count, reads)
        return cells, reads

    def _array_formula(self, writer, state, expression):
        to = _Beside(self, writer, ("array", id(state)))
        if type(expression) is ValueReference:
            return self.array_value(writer, expression.source)
        if isinstance(expression, BinaryExpression):
            left, first = self.array_value(writer, expression.left)
            right, second = self.array_value(writer, expression.right)
            worked = _PRODUCTS.get(expression.operation)
            if worked is None:
                operation = _FORMULA.get(expression.operation)
                if operation not in (ops.ADD, ops.SUB, ops.MUL, ops.DIV):
                    raise Refused("a formula of arrays with this operation")
                return arrays.binary(to, operation, left, right), first | second
            return worked(to, left, right), first | second
        if type(expression) is not types.FunctionType:
            raise Refused("a formula of an array of this kind")
        code = expression.__code__
        if code is _NEGATIVE or code is _ABSOLUTE:
            cells, reads = self.array_value(writer, _cells_of(expression)["self"])
            return arrays.negative(to, cells) if code is _NEGATIVE else arrays.math1(to, "fabs", cells), reads
        kind = _array_lambdas().get(code)
        if kind is None:
            place, reads = self._script(writer, expression)
            return arrays.Cells(place), reads
        if kind == "member":
            source, index = _source_of(expression)
            cells, reads = self.array_value(writer, source)
            return cells.view(cells.at[index]), reads
        given = _cells_of(expression)
        cells, reads = self.array_value(writer, given["self"])
        if kind == "T":
            return cells.view(cells.at.T), reads
        if kind == "at":
            return cells.view(cells.at[given["index"]]), reads
        if given.get("keepdims"):
            raise Refused("a norm that keeps its axes")
        axis = given.get("axis")
        return arrays.norm(to, cells, axis) if kind == "norm" else arrays.reduce(to, kind, cells, axis), reads

    def _sources_of_array(self, expression):
        """What a formula of arrays is worked out from."""
        if isinstance(expression, BinaryExpression):
            return expression.left, expression.right
        return (_source_of(expression)[0],) if _array_lambdas()[expression.__code__] == "member" \
            else (_cells_of(expression)["self"],)

    def _script_code(self, function):
        """(what holds the objects that a function of the script names, what reading it left)."""
        found = self._scripts.get(id(function))
        if found is None:
            holder, named = _Holder(), []
            names = function.__globals__
            for name in function.__code__.co_names:
                held = names.get(name, self)
                if held is not self and held is not None and type(held) not in (int, float, bool, str) \
                        and not isinstance(held, (types.ModuleType, types.BuiltinFunctionType, types.FunctionType,
                                                  np.ufunc, type)):
                    holder.__dict__[name] = held
                    named.append((names, name, held))
            for name, cell in zip(function.__code__.co_freevars, function.__closure__ or ()):
                try:
                    holder.__dict__[name] = cell.cell_contents
                except ValueError:
                    raise Refused(f"{function.__qualname__} names something that has no value yet") from None
                named.append((cell, None, cell.cell_contents))
            try:
                code = read_script(function, holder)
            except Unread as reason:
                raise Refused(f"{function.__qualname__}: {reason}") from None
            if code.writes or code.gives:
                raise Refused(f"{function.__qualname__}: a function of the script that gives values")
            found = self._scripts[id(function)] = (holder, code)
            self._named.extend(named)
            self._take(code, function, holder)
        return found

    def _script(self, writer, function):
        """(the place, what it reads) of what a function of the script gives, which is given nothing itself."""
        holder, code = self._script_code(function)
        where = self._give(writer, holder, code, function)
        if code.shape is not None:
            places = self.own_block(("script", id(function)), len(code.result))
            writer.each(ops.MOV, [places, where[code.result]])
            return places.reshape(code.shape), self._script_reads(holder, code)
        place = self.own(("script", id(function)))
        writer.add(ops.MOV, place, int(where[code.result]))
        return place, self._script_reads(holder, code)

    def _script_reads(self, holder, code):
        """The ids of the States with numbers of their own that a function of the script is worked out from."""
        reads = set()
        for name in code.reads:
            held = self._at(holder, name)
            if type(held) is State:
                reads |= self._leaves(held)
            elif type(held).__name__ == "LookupAttribute":
                for raw in held.lookup.kwargs.values():
                    if type(raw) is State:
                        reads |= self._leaves(raw)
        return frozenset(reads)

    def _operand(self, writer, source):
        if type(source) is float:
            return self.constant(source), frozenset()
        if type(source) in (int, bool):
            raise Refused("a whole number in a formula of a Lookup output")
        if type(source).__name__ == "LookupAttribute":
            return self._output(writer, source)
        if type(source) is not State:
            raise Refused(f"a formula of a {type(source).__name__}")
        if source._expr is None:
            if type(source._value).__name__ == "LookupAttribute" and self._followed(source) is None:
                # ``State._math_value``: a State that was given an output of a Lookup is that output, as a float.
                if (id(source), "_value") not in self._hops:
                    self._hops.add((id(source), "_value"))
                    self._same.append((source, "_value", source._value))
                return self._output(writer, source._value)
            if id(source) in self._results:
                return self._whole_output(writer, source)
            return self.state_slot(source).offset, frozenset((id(source),))
        if chosen_options(source) is not None:
            raise Refused(_CHOSEN)
        return self.formula(writer, source)

    def _formula_slot(self, state):
        """A place of its own for what a formula State gives, kept from one list of operations to the next."""
        return self.own(id(state))

    def own(self, key):
        """A place among the values that is no slot of the model: nothing is read into it or given back from it."""
        place = self._own.get(key)
        if place is None:
            place = self._own[key] = self.layout.sizes["values"]
            self.layout.sizes["values"] += 1
            self._own_places.add(place)
        return place

    def rate(self, writer, state, node):
        """(the place, what it reads) of ``source.derivative``, as ``RateContext.rate`` gives it inside a step."""
        context = self.context
        if context is None or node.context is not context or context.linear is not None or context.mode == "steady":
            raise Refused("a rate that this network does not hold")
        source = node.source
        if source is context.time:
            return self.constant(1.0), frozenset()
        inner = getattr(source, "_expr", None)
        if getattr(inner, "_fullflow_derivative", False) and inner.source is context.time:
            return self.constant(0.0), frozenset()
        item = context.direct.get(id(source))
        if item is not None:
            if item.force_steady:
                raise Refused("a rate of a State that is held steady")
            # The rate its component declares, read from its equations as they stand now.
            return self._declared(writer, item)
        base = self.rate_slots(node)
        if writer.accepted:
            return base, frozenset()
        value, reads = self._operand(writer, source)
        place = self._formula_slot(state)
        self.step_slot()
        writer.add(ops.RATE, place, value, base)
        return place, reads

    def _declared(self, writer, item):
        """The place of the rate that ``item``'s component declares for it, with its equations worked out here."""
        owner = item.owner
        place = self._dynamics(writer, owner)[item.derivative_index]
        if self._worked_out(place):
            # Kept apart: the next operations may use the room it was worked out in.
            kept = self.own(("rate", id(item.state)))
            writer.add(ops.MOV, kept, place)
            place = kept
        return place, self._dynamic_reads(owner, self._methods(owner)[1])

    # ---- Components ------------------------------------------------------------------------
    def _give(self, writer, component, code, function):
        """Write the operations of ``code`` for ``component``; where each of its places lies.

        Every formula it reads is worked out before its own operations, also those
        of the lists it goes through. Python works a formula out where it is read:
        that is the same number unless the component itself gives a value to
        something the formula reads, which is refused.
        """
        gives = {id(self._at(component, name)) for name in code.writes}
        if len(gives) < len(code.writes) and any(
                type(name) is tuple and name[-1][0] == "member" or self._at(component, name)._array_shape
                for name in code.writes):
            # What it read of an array under one name would follow what it gives under the other.
            raise Refused("a component that gives the numbers of an array under two names")
        for name in code.floats:
            self._float_only(self._at(component, name))
        for name in code.fixed:
            owner, last = self._holder(component, name)
            if (id(owner), last) in self._numbers_given:
                raise Refused("a plain number that is an exponent and is given a value")
            self._numbers_fixed.add((id(owner), last))
        where = np.full(len(code.places), -1, dtype=np.int64)
        found = {}
        for index, place in enumerate(code.places):
            kind = place[0]
            if kind == "element":
                if place[1] not in found:
                    held = self._at(component, place[1])
                    if place[1] in code.writes:
                        slot = self.array_slot(held)
                        self.layout.write(slot)
                        found[place[1]] = np.arange(slot.offset, slot.offset + slot.size)
                    else:
                        cells, reads = self.array_value(writer, held)
                        if id(held) in gives or place[1] in code.late and not gives.isdisjoint(reads):
                            raise Refused("a component that reads a formula of what it gives")
                        if cells.kind != "f":
                            raise Refused("an array of something other than floats")
                        found[place[1]] = cells.at.ravel()
                where[index] = found[place[1]][place[2]]
            elif kind == "state":
                held = self._at(component, place[1])
                if place[1] in code.writes:
                    slot = self.state_slot(held)
                    if (slot.kind == "b") != (place[1] in code.truths):
                        # Python would make the State hold the other kind from here on.
                        raise Refused("a State that holds a truth value and is given a number, or the other way about")
                    self.layout.write(slot)
                    where[index] = slot.offset
                elif place[1] in code.reads:
                    where[index] = self._read(writer, held, gives, place[1] in code.late)
            elif kind == "number":
                where[index] = self.number_slot(component, place[1])
                owner, name = self._holder(component, place[1])
                key = (id(owner), name)
                if place[1] in code.gives:
                    self.layout.write(self.layout.find(owner, name))
                    # Given back to the model as the kind of number that Python would leave there.
                    (self.layout.numpy.add if place[1] in code.numpy else self.layout.numpy.discard)(key)
                    if key in self._numbers_fixed:
                        raise Refused("a plain number that is an exponent and is given a value")
                    if self._numbers_given.setdefault(key, component) is not component \
                            or self._numbers_read.get(key, component) is not component:
                        # Python then goes by what the last evaluation left there.
                        raise Refused("a plain number that two components give, or that one reads before "
                                      "another gives it")
                elif key not in self._numbers_given:
                    self._numbers_read.setdefault(key, component)
            elif kind == "constant":
                where[index] = self._constant(place[1])
            elif kind == "global":
                where[index] = self.global_place(code.names_of(place[2]), place[1])
            elif kind == "before":
                where[index] = self.before_slot(self._at(component, place[1])).offset
            elif kind == "clock":
                where[index] = self.clock()
            elif kind == "clock before":
                where[index] = self.before_slot(self.network.time).offset
            elif kind == "temporary":
                where[index] = self._temporary_start + place[1]
        items = {}
        self._items(writer, component, code.code, gives, items)
        self._write(writer, code, code.code, where, items, component)
        for name in code.writes:
            writer.wrote(self._at(component, name))
        return where

    def _read(self, writer, source, gives, late=True):
        """The place of a value that a component reads.

        A formula is worked out before the operations of the component. That is
        the number Python reads unless the component has given a value to
        something the formula reads by then: ``late`` says that it may have.
        """
        if type(source) is State and source._expr is None:
            if id(source) in gives:
                # Python then finds a new order for the components at every step, and goes on alone.
                raise Refused("a component that reads under one name what it gives under another")
            if id(source) in self._results:
                place, reads = self._whole_output(writer, source)
                if late and not gives.isdisjoint(reads):
                    raise Refused("a component that reads a formula of what it gives")
                return place
            return self.state_slot(source).offset
        if type(source).__name__ == "LookupAttribute":
            place, reads = self._output(writer, source)
        elif type(source) is not State:
            raise Refused(f"a value of the kind {type(source).__name__}")
        else:
            place, reads = self.formula(writer, source)
        if late and not gives.isdisjoint(reads) and self._worked_out(place):
            raise Refused("a component that reads a formula of what it gives")
        return place

    def _worked_out(self, place):
        """Whether ``place`` holds a number that operations put there, and not a State's own number."""
        return place in self._own_places or self._temporary_start <= place < self._first_slot

    def _items(self, writer, component, stretch, gives, found):
        """The places of the States in the lists that the loops of ``stretch`` go through."""
        for part in stretch.parts:
            if not isinstance(part, Loop):
                continue
            lists = []
            for name in part.lists:
                held = self._at(component, name)
                items = held._value if type(held) is State and self._followed(held) is None else None
                if type(items) not in (list, tuple):
                    raise Refused(f"{type(component).__name__}.{name} holds no list")
                self._fixed.append((held, "_value", items, tuple(items)))
                lists.append(items)
            if len({len(items) for items in lists}) > 1:
                raise Refused("lists of different lengths")
            found[id(part)] = [tuple(self._read(writer, item, gives) for item in items) for items in zip(*lists)]
            self._items(writer, component, part.body, gives, found)

    def _write(self, writer, code, stretch, where, items, component=None):
        for part in stretch.parts:
            if isinstance(part, Loop):
                for places in items[id(part)]:
                    where[list(part.items)] = places
                    self._write(writer, code, part.body, where, items, component)
                continue
            moved = part.copy()
            for op, columns in ops.TABLED_NUMBERS.items():
                looked = np.nonzero(part[:, 0] == op)[0]
                for row in looked:
                    for column in columns:
                        moved[row, column + 1] = self._looked_up(component, code.tables[part[row, column + 1]], where)
            flags = _MOVED[part[:, 0]]
            for column in range(4):
                chosen = flags[:, column]
                moved[chosen, column + 1] = where[part[chosen, column + 1]]
            # What a State was a step ago lies among the values of the step before.
            past = part[:, 0] == ops.PAST
            moved[past, 2] = where[part[past, 2]]
            called = part[:, 0] == ops.SPECIAL
            if called.any():
                moved[called, 3] = [self._routine(code.specials[number]) for number in part[called, 3]]
            if (moved[:, 1:][flags] < 0).any() or (moved[past, 2] < 0).any():
                raise Refused("a place that was given no number")
            if (part[:, 0] == ops.EACH).any():
                moved = self._spread(code, moved, where)
            writer.extend(moved)

    @staticmethod
    def _spread(code, rows, where):
        """``rows`` with the operations for each row of a table of places written out, and the jumps over them longer."""
        found, begins = [], [0]
        for row in rows:
            if row[0] == ops.EACH:
                places = where[code.groups[row[1]]]
                if (places < 0).any():
                    raise Refused("a place that was given no number")
                more = int(row[3]) if row[2] in (ops.NMATH, ops.NMAX2, ops.NMIN2) else None
                found.append(np.array(arrays.spread(int(row[2]), places, more),
                                      dtype=np.int32).reshape(-1, 5))
            else:
                found.append(row[None, :].copy())
            begins.append(begins[-1] + len(found[-1]))
        for index, row in enumerate(rows):
            if row[0] in (ops.JMP, ops.JZ, ops.JNZ):
                column = 1 if row[0] == ops.JMP else 2
                found[index][0, column] = begins[index + 1 + row[column]] - begins[index + 1]
        return np.concatenate(found)

    def _float_only(self, held, depth=0):
        """Refuse a State that holds a truth value where the operations were written for a float.

        Python works with a truth value as with a whole number, which has no
        negative zero and stays whole in a sum or a product.
        """
        if type(held) is State and held._expr is None:
            if type(held._value) is bool:
                raise Refused("a State that holds a truth value where a float is another number")
            if type(held._value) in (list, tuple) and depth < 2:
                for item in held._value:
                    self._float_only(item, depth + 1)

    def _at(self, component, path):
        """What lies at ``path`` from ``component``; each object on the way there must stay the one it is."""
        if type(path) is str:
            found = at(component, path)
            if (id(component), path) not in self._hops and (type(found) is State or type(found) is StateArray):
                # Another State in its place is one that these operations do not read.
                self._hops.add((id(component), path))
                self._same.append((component, path, found))
            return found
        held = component
        for name in path:
            found = step(held, name) if type(name) is tuple else at(held, (name,))
            if type(name) is tuple:
                if name == VALUE:
                    self._keep_row(held, "_value", found)
            elif type(found) in (list, tuple, dict):
                self._keep_row(held, name, found)
            elif name != "derivative" and type(found) is not float and (id(held), name) not in self._hops:
                self._hops.add((id(held), name))
                self._same.append((held, name, found))
            held = found
        return held

    def _keep_row(self, owner, name, held):
        """Note that the list, tuple or dictionary ``held``, which is ``owner.name``, must keep the items that it has.

        Another one that holds the same stands for it as well: a restore puts copies back.
        """
        if (id(owner), name) not in self._rows_kept:
            self._rows_kept[(id(owner), name)] = (owner, name, _as_it_is(held))
            _still_holds(held, self._rows_kept[(id(owner), name)][2], self._row_ids)

    def _holder(self, component, name):
        """(the object that holds it, its name there) of what lies at ``name`` from ``component``."""
        if type(name) is str:
            return component, name
        if type(name[-1]) is tuple:
            # A number in a list or a dictionary.
            start = len(name) - 1
            while type(name[start]) is tuple and name[start] != VALUE:
                start -= 1
            owner = self._at(component, name[:start]) if start else component
            attribute = "_value" if name[start] == VALUE else name[start]
            key = (id(owner), attribute, name[start + 1:])
            entry = self._entries.get(key)
            if entry is None:
                self._at(component, name[:start + 1])
                entry = self._entries[key] = _Number(owner, attribute, name[start + 1:])
            return entry, "value"
        owner = self._at(component, name[:-1]) if len(name) > 1 else component
        return owner, name[-1]

    def number_slot(self, component, name):
        """The slot of a plain number that ``component`` holds, read into the buffers when a solve starts."""
        owner, name = self._holder(component, name)
        slot = self.layout.find(owner, name)
        if slot is None:
            value = owner.value if type(owner) is _Number else getattr(owner, "__dict__", {}).get(name)
            if type(value) not in (float, np.float64):
                raise Refused(f"{type(component).__name__}.{name} is no plain number")
            slot = self.layout.slot(owner, name, "f", ())
        return slot.offset

    def _routine(self, name):
        """The number of SciPy's routine ``name`` among the functions that this model calls where they lie."""
        if name not in self._functions:
            from fullflow.Engine import special

            if special.address(name, 1) is None:
                raise Refused(f"{name} is not found in SciPy")
            self._functions.append(name)
        return self._functions.index(name)

    def global_place(self, namespace, name):
        value = None if namespace is None else namespace.get(name)
        if type(value) not in (int, float) or type(value) is bool:
            raise Refused(f"{name} is no number")
        self.globals.append((namespace, name, value))
        return self.constant(float(value))

    def _dynamics(self, writer, owner, balances=False):
        """Write the equations of ``owner``; the place of each rate it declares, in their order.

        With ``balances``, of what each of its other equations leaves. The places
        are good until other operations are written: what works with numbers of
        its own uses the same room for every component.
        """
        code = self._methods(owner)[2 if balances else 1]
        if code is None:
            raise Refused(f"{type(owner).__name__} declares no {'equations' if balances else 'rates'}")
        if type(code) is _EquationsInPython:
            self._python_inputs(writer, code)
            writer.add(ops.OUTSIDE, code.number)
            return [self.own(("outside", id(owner), name)) for name in code.outputs]
        declared = type(owner).balances if balances else type(owner).dynamics
        where = self._give(writer, owner, code, declared.fget)
        places = []
        for variable, state, given in code.entries:
            if given[0] == "state":
                held = self._at(owner, given[1])
                if type(held) is State:
                    places.append(self._read(writer, held, set()))
                else:
                    places.append(self.number_slot(owner, given[1]))
            else:
                places.append(int(where[given[1]]))
        return places

    def _dynamic_reads(self, owner, code):
        """What the equations of ``owner`` read: the States, and what the formulas among them read."""
        found = self._dynamic_leaves.get(id(owner))
        if found is None:
            if type(code) is _EquationsInPython:
                leaves = set().union(*(self._leaves(state) for state in code.reads + code.formulas))
                found = self._dynamic_leaves[id(owner)] = frozenset(leaves)
                return found
            leaves = set()
            names = set(code.reads) | {given[1] for _, _, given in code.entries if given[0] == "state"}
            for name in names:
                held = self._at(owner, name)
                if type(held) is State:
                    leaves |= self._leaves(held)
            found = self._dynamic_leaves[id(owner)] = frozenset(leaves)
        return found

    def _leaves(self, state, depth=0):
        """The ids of the States with numbers of their own that ``state`` is worked out from."""
        if depth > 64:
            raise Refused("formulas that are too deep")
        if type(state) is StateArray:
            return set().union(*(self._leaves(member, depth + 1) for member in state._flat_members))
        expression = state._expr
        if expression is None:
            return {id(state)}
        if type(expression) is ValueReference:
            return self._leaves(expression.source, depth + 1) if type(expression.source) in (State, StateArray) else set()
        if type(expression) is types.FunctionType and expression.__code__ in _array_lambdas():
            return set().union(*(self._leaves(source, depth + 1) for source in self._sources_of_array(expression)
                                 if type(source) in (State, StateArray)))
        if isinstance(expression, BinaryExpression):
            return self._leaves(expression.left, depth + 1) | self._leaves(expression.right, depth + 1)
        if getattr(expression, "_fullflow_derivative", False):
            source = expression.source
            item = self.context.direct.get(id(source)) if self.context is not None else None
            if item is not None:
                return set(self._dynamic_reads(item.owner, self._methods(item.owner)[1]))
            return self._leaves(source, depth + 1) if type(source) is State else set()
        closure = getattr(expression, "__closure__", None)
        if type(expression) is types.FunctionType and expression.__code__ not in (
                (_UNARY, _NEGATIVE, _ABSOLUTE) + tuple(_lookup_lambdas()) + tuple(_lookup_states())):
            return set(self._script_reads(*self._script_code(expression)))
        if closure:
            cells = dict(zip(expression.__code__.co_freevars, (cell.cell_contents for cell in closure)))
            found = set()
            for held in (cells.get("self"), cells.get("other")):
                if type(held) is State:
                    found |= self._leaves(held, depth + 1)
                elif type(held).__name__ in ("LookupAttribute", "Lookup"):
                    lookup = held if type(held).__name__ == "Lookup" else held.lookup
                    for raw in lookup.kwargs.values():
                        if type(raw) is State:
                            found |= self._leaves(raw, depth + 1)
            return found
        return set()

    # ---- The rows --------------------------------------------------------------------------
    def _rows(self):
        """The list of operations that gives the rows of a step at the unknowns it is given."""
        cache = self.cache
        writer = self._main = _Writer(self)
        for index, state in enumerate(self.unknowns):
            slot = self.state_slot(state)
            self.layout.write(slot)
            writer.add(ops.TAKE, slot.offset, index)
            writer.wrote(state)
        self._loops = []
        self._ranges = []                   # for each component: (its first operation, the one after its last, it)
        for components, block in self.steps:
            if block is None:
                self._step(writer, components[0])
            else:
                self._loop(writer, components, block)
        if self.steady:
            return self._steady_rows(writer)
        row = held = 0
        items = cache.transient_items
        for item in items:
            code = self._methods(item.owner)[1]
            if code is None or len(code.entries) <= item.derivative_index:
                raise Refused(f"the rates of {type(item.owner).__name__} are not the ones that were read")
            if type(code) is _EquationsInPython:
                variable, state = code.entries[item.derivative_index]
                if variable is not item.variable or state is not item.state:
                    raise Refused(f"the rates of {type(item.owner).__name__} are not the ones that were read")
                continue
            variable, state, _ = code.entries[item.derivative_index]
            if at(item.owner, variable) is not item.variable or at(item.owner, state) is not item.state:
                raise Refused(f"the rates of {type(item.owner).__name__} are not the ones that were read")
        references = None
        if any(not items[index].force_steady for index in self.consistency_indices):
            references = self.layout.slot(self.consistency_inputs, "references", "f", (len(items),)).offset
        owner, rates = None, None
        for index, item in enumerate(items):
            if item.owner is not owner:
                # The equations of one component are worked out once, and its rows follow at once.
                owner = item.owner
                # What each integrated State is, before the room that the rates are worked out in is used.
                stored = {id(other.state): self.value(writer, other.state) for other in items if other.owner is owner}
                rates = self._dynamics(writer, owner)
            rate = rates[item.derivative_index]
            if item.force_steady:
                writer.add(ops.GIVE, row, rate)
            else:
                writer.add(ops.ROW, row, stored[id(item.state)], self.before_slot(item.state).offset, rate)
            row += 1
            if index in self.consistency_indices:
                if item.force_steady:
                    writer.add(ops.HELD, held, rate)
                else:
                    # ``(state - reference) / max(abs(reference), 1.0)``: the State stays what it was.
                    difference, size = self.own("held difference"), self.own("held size")
                    writer.add(ops.SUB, difference, stored[id(item.state)], references + index)
                    writer.add(ops.ABS, size, references + index)
                    writer.add(ops.MAX2, size, size, self.constant(1.0))
                    writer.add(ops.DIV, difference, difference, size)
                    writer.add(ops.HELD, held, difference)
                held += 1
        for component in cache.algebraic_residual_owners:
            if self._special(component) == "sensor":
                # Its equation holds a value to its data, and a Sensor that does so is not taken.
                continue
            for place in self._dynamics(writer, component, balances=True):
                writer.add(ops.GIVE, row, place)
                writer.add(ops.HELD, held, place)
                row += 1
                held += 1
        for balance in cache.balance_residual_owners:
            place = self._balance(writer, balance)
            writer.add(ops.GIVE, row, place)
            writer.add(ops.HELD, held, place)
            row += 1
            held += 1
        self.rows = row
        self.consistency_rows = held
        if row != len(self.unknowns):
            raise Refused("as many rows as unknowns are needed")
        entry = self._program(writer)
        self._in_order(self._programs[entry.number])
        return entry

    def _steady_rows(self, writer):
        """The rows of a steady solve, as ``collect_residuals`` gives them: the rates and other equations
        of each component in its turn, then each ``Balance``."""
        from fullflow.Solvers.equations import _balance_entries, _dynamic_entries

        cache = self.cache
        row = 0
        for component in cache.active_component_list:
            if cache._is_sensor_anchor_owner(component):
                raise Refused("a Sensor that holds a component's equations")
            _, declares, equations = self._methods(component)
            for code, kind, entries in ((declares, False, _dynamic_entries), (equations, True, _balance_entries)):
                count = len(entries(component))
                if code is None:
                    if count:
                        raise Refused(f"the equations of {type(component).__name__} are not the ones that were read")
                    continue
                if len(code.entries) != count:
                    raise Refused(f"the equations of {type(component).__name__} are not the ones that were read")
                for place in self._dynamics(writer, component, balances=kind):
                    writer.add(ops.GIVE, row, place)
                    row += 1
        for balance in cache.balance_list:
            writer.add(ops.GIVE, row, self._balance(writer, balance))
            row += 1
        self.rows = row
        if row != len(self.unknowns):
            raise Refused("as many rows as unknowns are needed")
        entry = self._program(writer)
        self._in_order(self._programs[entry.number])
        return entry

    def serve(self, cache, program):
        """Evaluate for ``cache``, another view of the network these operations were written for."""
        self.cache = cache
        self.program = program
        cache._compiled_transient = (program, self)

    def _step(self, writer, component):
        """Write what stands for the evaluation of ``component``, and note where."""
        start = writer.count
        self._write_step(writer, component)
        if writer is self._main:
            self._ranges.append((start, writer.count, component))

    def _write_step(self, writer, component):
        special = self._special(component)
        if special == "map":
            self._map(writer, component)
        elif special == "lookup":
            # Its function is called where its outputs are read.
            for name in self._lookup(component).followed:
                place, _ = self._operand(writer, component.kwargs[name])
                fallback = component._input_fallback_states[name]
                slot = self.state_slot(fallback)
                self.layout.write(slot)
                writer.add(ops.MOV, slot.offset, place)
                writer.wrote(fallback)
        elif special == "sequence":
            self._sequence(writer, component)
        elif special == "sensor":
            self._sensor(writer, component)
        else:
            code = self._methods(component)[0]
            if code is not None:
                self._give(writer, component, code, type(component).evaluate_states)
            elif id(component) in self._in_python:
                self._run_in_python(writer, component)

    def _loop(self, writer, components, block):
        """``drivers.cyclic``: components that read what each other gives, until what they give stays as it is.

        Components can form a loop while the numbers they work out do not. Where
        no number follows from itself, the components are taken in the order
        that settles each number, some of them more than once, and no pass is
        needed. Else they are taken in passes, as ``CyclicBlock`` takes them.
        """
        start = writer.count
        order = self._settling_order(components)
        if order is not None:
            for index in order:
                self._step(writer, components[index])
            self._loops.append((start, writer.count))
            return
        places = []
        for state in block.writes:
            if type(state) is not State or state._expr is not None or type(state._value) not in (float, bool):
                raise Refused("components in a loop that give something that is no number")
            places.append(self.state_slot(state).offset)
        kept = [self.own(("settled", id(state))) for state in block.writes]
        count, change, part, size, flag = (self.own(("loop", name)) for name in ("count", "change", "part", "size", "flag"))
        zero, one = self.constant(0.0), self.constant(1.0)
        for place, old in zip(places, kept):
            writer.add(ops.MOV, old, place)
        writer.add(ops.MOV, count, zero)
        # A formula that was worked out before is worked out again inside: a pass gives what it reads other numbers.
        for state in block.writes:
            writer.wrote(state)
        body = writer.count
        for component in components:
            self._step(writer, component)
        # ``_change`` of each number, and the largest of them: a number that is none counts as one that stays.
        writer.add(ops.MOV, change, zero)
        for place, old in zip(places, kept):
            writer.add(ops.SUB, part, place, old)
            writer.add(ops.ABS, part, part)
            writer.add(ops.ABS, size, place)
            writer.add(ops.MAX2, size, size, one)
            writer.add(ops.DIV, part, part, size)
            writer.add(ops.EQ, flag, part, part)
            writer.add(ops.JNZ, flag, 1)
            writer.add(ops.MOV, part, zero)
            writer.add(ops.MAX2, change, change, part)
        writer.add(ops.LT, flag, change, self.constant(float(block.tolerance)))
        writer.add(ops.JNZ, flag, len(places) + 4)
        for place, old in zip(places, kept):
            writer.add(ops.MOV, old, place)
        writer.add(ops.ADD, count, count, one)
        writer.add(ops.LT, flag, count, self.constant(float(block.max_passes)))
        writer.add(ops.JNZ, flag, body - writer.count - 1)
        writer.add(ops.FAIL, ops.ERROR)
        self._loops.append((start, writer.count))

    def _settling_order(self, components):
        """The order of ``components``, by their places, that leaves every number settled; None where one follows from itself."""
        from fullflow.Engine.schedule import one_pass_schedule

        records = {record.number: record for record in self._lookups.values()}

        def outside(number):
            record = records.get(number)
            if record is None:
                records.update((found.number, found) for found in self._lookups.values())
                record = records[number]
            return record.places, [self.own(("outside", id(record.component), name)) for name in record.outputs]

        def is_slot(place):
            return place >= self._first_slot and place not in self._own_places

        members = []
        for component in components:
            # Written by itself: every formula it reads is worked out in its own operations.
            probe = _Writer(self)
            self._step(probe, component)
            rows = probe.body()
            try:
                members.append(depends.follows(rows, is_slot, outside, self._inputs_of, self._spans.__getitem__))
            except depends.Opaque:
                # Each number it gives is taken to follow from each that it reads.
                kinds = rows[:, 0]
                reads = {int(place) for column in range(4) for place in rows[_READS[kinds, column], column + 1]
                         if is_slot(place)}
                given = {int(place) for place in rows[_GIVES[kinds], 1]}
                for _, gives, taken in self._several(rows):
                    reads.update(filter(is_slot, taken))
                    given.update(gives)
                members.append({place: reads for place in given if is_slot(place)})
        order = one_pass_schedule(members)
        if order is not None:
            # Those that give nothing still run once, on the settled numbers.
            order += tuple(index for index in range(len(members)) if index not in order)
        return order

    def _balance(self, writer, balance):
        """The place of what the equation of a ``Balance`` leaves, as ``_append_residuals`` takes it."""
        from fullflow.System.Balance import Balance

        residual = balance.__dict__.get("_residual")
        if type(balance) is not Balance or type(balance.__dict__.get("variable")) is not State:
            raise Refused("a Balance of an array")
        self._same.append((balance, "_residual", residual))
        if type(residual) is types.FunctionType and residual.__code__ is _balance_code():
            # Made for a State that was given as the equation: the value of that State.
            return self.value(writer, residual.__closure__[0].cell_contents)
        if type(residual) is not types.FunctionType:
            raise Refused("a Balance whose equation is no plain function")
        return self._script(writer, residual)[0]

    def _several(self, rows):
        """(which it is, the places it gives, those it reads) of each operation on several numbers."""
        kinds = rows[:, 0]
        chosen = _OF_SEVERAL[kinds]
        chosen[1:] |= kinds[:-1] == ops.MANY
        for index in np.nonzero(chosen)[0]:
            pair = [tuple(int(value) for value in row) for row in rows[max(index - 1, 0):index + 1]]
            gives, reads, _ = depends.touched(pair, len(pair) - 1, self._spans.__getitem__)
            yield int(index), gives, {place for places in reads for place in places}

    def _in_order(self, rows):
        """Refuse a model whose rows read the number of a State before the operation that gives it.

        Python puts the components in the order that one evaluation showed: who
        read what, and who gave it. Code can read more than that evaluation
        showed, on a way it did not take. A component may then stand before the
        one that gives what it reads, and read what the last evaluation left.
        ``Missed`` says what the evaluation did not show: the components are
        put in order again with it.
        """
        kinds = rows[:, 0]
        first = np.full(self.layout.sizes["values"] + 1, len(rows), dtype=np.int64)
        given = np.nonzero(_GIVES[kinds])[0][::-1]
        # Gone through from the last, so that the first operation that gives to a place is the one kept.
        first[rows[given, 1]] = given
        several = list(self._several(rows))
        for index, gives, _ in several:
            first[gives] = np.minimum(first[gives], index)
        own = np.zeros(len(first), dtype=bool)
        states = {}
        for slot in self.layout.slots.values():
            if slot.name == "_value" and slot.buffer == "values" and type(slot.owner) is State:
                own[slot.offset:slot.offset + slot.size] = True
                states[slot.offset] = slot
        # Components in a loop read what the others of the loop give: only what is given after the loop is too late.
        bound = np.arange(len(rows))
        for start, stop in self._loops:
            bound[start:stop] = stop
        for column in range(4):
            reading = np.nonzero(_READS[kinds, column])[0]
            places = rows[reading, column + 1]
            before = first[places]
            if (own[places] & (before < len(rows)) & (before >= bound[reading])).any():
                raise Missed(self._unseen(rows, several, first, states))
        for index, _, reads in several:
            for place in reads:
                if own[place] and bound[index] <= first[place] < len(rows):
                    raise Missed(self._unseen(rows, several, first, states))
        outside = np.nonzero(kinds == ops.OUTSIDE)[0]
        if len(outside):
            records = {record.number: record for record in self._lookups.values()}
            for row in outside:
                record = records[int(rows[row, 1])]
                # What it gives itself on some ways only, it reads as the run holds it.
                kept = record.kept_places if isinstance(record, _InPython) else ()
                for place in record.places:
                    if own[place] and row <= first[place] < len(rows) and place not in kept:
                        raise Refused("a function that reads what a later component gives")

    def _unseen(self, rows, several, first, states):
        """The States that components read and give on ways that the evaluation did not take, as a trace of them."""
        from fullflow.Engine.trace import Trace

        found, traced = Trace(), self.program.trace
        starts = np.array(sorted(states), dtype=np.int64)

        def owners(places):
            places = np.unique(np.fromiter(places, dtype=np.int64))
            at = np.searchsorted(starts, places, side="right") - 1
            slots = [(states[int(starts[index])], place) for index, place in zip(at, places) if index >= 0]
            return {slot.owner for slot, place in slots if place < slot.offset + slot.size}

        kinds = rows[:, 0]
        for start, stop, component in self._ranges:
            part, kind = rows[start:stop], kinds[start:stop]
            gives = set(part[_GIVES[kind], 1].tolist())
            reads = set()
            for column in range(4):
                reading = np.nonzero(_READS[kind, column])[0]
                places = part[reading, column + 1]
                # What it gave itself before is no reading of what another one gives.
                reads.update(places[~((first[places] >= start) & (first[places] < reading + start))].tolist())
            for index, given, taken in several:
                if start <= index < stop:
                    gives.update(given)
                    reads.update(place for place in taken if not start <= first[place] < index)
            # What an earlier one gives is given once more here: the order of the two stays what it is.
            gives = {place for place in gives if first[place] >= start}
            for places, target, known in ((reads, found.reads, traced.reads), (gives, found.writes, traced.writes)):
                more = owners(places) - known.get(id(component), set())
                if more:
                    target[id(component)] = more
        return found

    def _program(self, writer):
        entry = Entry(number=len(self._programs))
        rows = writer.finish()
        self._programs.append(folded(rows) if self._short and len(rows) >= native.LARGE else rows)
        return entry

    # ---- Entries ---------------------------------------------------------------------------
    def entry(self, function, arguments):
        """``function(*arguments)`` of ``compiler.drivers`` as a list of operations, run by ``call_entry``."""
        maker = self._makers.get(getattr(function, "__name__", None))
        if maker is None:
            raise self._failure(f"the entry {getattr(function, '__name__', function)} is not taken yet")
        try:
            entry = maker(self, *arguments)
        except Refused as reason:
            raise self._failure(str(reason)) from None
        finally:
            self._allocate()
        self.entry_contexts.append(_Assumes())
        return entry

    @staticmethod
    def _failure(reason):
        from fullflow.Engine.compiler.layout import CompileFailure

        return CompileFailure(reason)

    def _apply_commands(self, sequences):
        """``lane._apply_commands``: the command of each Sequence at the time the values hold."""
        writer = _Writer(self)
        for component in sequences:
            self._sequence(writer, component)
        return self._program(writer)

    def _accept_step(self, clock, events, states, rates, nodes, sequences, sensors, tracked, recorder):
        """``drivers.accept_step``: histories, then the rates, as the solver keeps them after a step."""
        if events or tracked:
            raise Refused("a step that is accepted in one piece")
        for component in sequences:
            self._checked(component)
        writer = _Writer(self)
        for state in states:
            if type(state) is State and state._array_shape:
                cells, _ = self.array_value(writer, state)
                before, second = self.before_slot(state), self.before_slot(state, "_second_previous")
                self.layout.write(before)
                self.layout.write(second)
                order = np.arange(before.size)
                writer.each(ops.SHIFT, [0 * order, cells.at.ravel(), before.offset + order, second.offset + order])
                continue
            if type(state) is State and state._expr is None and type(state._value) not in (float, bool):
                # What holds no number, as the result of a Lookup: Python keeps its history when the steps end.
                continue
            if type(state) is State and chosen_options(state) is not None:
                self._keeps_to(writer, state)
                continue
            value = self.value(writer, state)
            before, second = self.before_slot(state), self.before_slot(state, "_second_previous")
            self.layout.write(before)
            self.layout.write(second)
            writer.add(ops.SHIFT, 0, value, before.offset, second.offset)
        # Every rate is read before any is stored: the rate of a rate reads the one below it.
        found = []
        for node in nodes:
            place, _ = self.rate(writer, self._state_of(node), node)
            source = self.value(writer, node.source)
            base = self.rate_slots(node, chosen=self.declared(node) is None)
            found.append((place, source, base))
        for place, source, base in found:
            writer.add(ops.MOV, base, place)
            writer.add(ops.MOV, base + 1, source)
        for node in nodes:
            key = id(node)
            self.layout.write(self.layout.find(self.view(), f"known_{key}"))
            self.layout.write(self.layout.find(self.view(), f"history_{key}"))
        if rates is not None:
            # ``drivers.end_trial``: from here on a rate is the one the step stored. A difference over
            # the step would read the history that was just moved to this point, and give zero.
            writer.accepted = True
        for component in sequences:
            self._commit_held(writer, component)
        # ``drivers.commands_present``: a command that is active and has no value here stops the steps.
        for component in sequences:
            for index, entry in enumerate(component._command_entries):
                self._command(writer, component, index, entry, self.clock(), False)
        for sensor in sensors:
            self._conditions(writer, sensor)
        return self._program(writer)

    def _state_of(self, node):
        """The State that holds ``node`` as its formula, where one is at hand; a stand-in else."""
        source = node.source
        state = getattr(source, "_derivative", None)
        if type(state) is State and state._expr is node:
            return state
        return self.__dict__.setdefault("_stand_ins", {}).setdefault(id(node), State._derived(node))

    def _record_all(self, rates, recorder, sources):
        """``drivers.record_all``: the value of each source at an accepted point, into the recorder."""
        writer = _Writer(self, accepted=True)
        for index, source in enumerate(sources):
            if self._record_array(writer, recorder, index, source):
                continue
            if type(source) is State and chosen_options(source) is not None:
                # A text is not kept by the code: the State holds the same one through the steps.
                self._keeps_to(writer, source)
                continue
            place = self._kept_value(writer, source)
            slot = self.layout.find(recorder, f"value_{index}")
            if slot is None:
                held = type(getattr(recorder, f"value_{index}", None))
                if held not in (float, bool, np.float64):
                    raise Refused("a recorded value that is no number")
                slot = self.layout.slot(recorder, f"value_{index}", "b" if held is bool else "f", ())
            self.layout.write(slot)
            writer.add(ops.MOV, slot.offset, place)
        return self._program(writer)

    def _record_array(self, writer, recorder, index, source):
        """Write the operations that keep an array at a point; whether ``source`` is one."""
        if type(source) is not StateArray and not (type(source) is State and source._array_shape):
            return False
        cells, _ = self.array_value(writer, source)
        slot = self.layout.find(recorder, f"value_{index}")
        if slot is None:
            held = getattr(recorder, f"value_{index}", None)
            if type(held) is not np.ndarray or held.shape != cells.shape or held.dtype != np.float64:
                raise Refused("a recorded array that is no array of floats")
            slot = self.layout.slot(recorder, f"value_{index}", "f", cells.shape)
        self.layout.write(slot)
        writer.each(ops.MOV, [np.arange(slot.offset, slot.offset + slot.size), cells.at.ravel()])
        return True

    def _kept_value(self, writer, source):
        """The place of a value that is kept at a point: that of a State, or a plain number that is tracked as it is."""
        if type(source) in (float, bool):
            return self.constant(float(source))
        return self.value(writer, source)

    def _record_values(self, recorder, sources):
        writer = _Writer(self)
        for index, source in enumerate(sources):
            if self._record_array(writer, recorder, index, source):
                continue
            place = self._kept_value(writer, source)
            slot = self.layout.find(recorder, f"value_{index}")
            if slot is None:
                held = type(getattr(recorder, f"value_{index}", None))
                slot = self.layout.slot(recorder, f"value_{index}", "b" if held is bool else "f", ())
            self.layout.write(slot)
            writer.add(ops.MOV, slot.offset, place)
        return self._program(writer)

    def _accept_in_parts(self, clock, events, commit, sensing, record):
        writer = _Writer(self)
        time = self.clock()
        for component in events:
            if self._checked(component) != "event":
                raise Refused("a Sequence that is no event Sequence among them")
            self._holds(writer, component, time)
        writer.add(ops.CALL, commit.number)
        if sensing is not None:
            writer.add(ops.CALL, sensing.number)
        writer.add(ops.CALL, record.number)
        return self._program(writer)

    def _staged_laws(self, sequences, memory, sampling):
        """``lane.staged_laws``: ``sampling``, then the law of each sampled Sequence, at ``law_places``."""
        laws = [self._sample_law(component, memory, index) for index, component in enumerate(sequences)]
        writer = _Writer(self)
        writer.add(ops.CALL, sampling.number)
        for law in laws:
            writer.add(ops.CALL, law.number)
        return self._program(writer)

    def _holds_then(self, events, then):
        """``lane.holds_then``: a stop where an event Sequence asks for another command now, else ``then``."""
        writer = _Writer(self)
        time = self.clock()
        for component in events:
            if self._checked(component) != "event":
                raise Refused("a Sequence that is no event Sequence among them")
            self._holds(writer, component, time)
        writer.add(ops.CALL, then.number)
        return self._program(writer)

    def _watched_record(self, record, states, jumpers=()):
        """``lane.watched_record``: ``record``, and a stop where Python has something to do at the point.

        That is where one of ``states`` is 1, as an abort waits for, or where the target of one of
        ``jumpers`` is 1 after it was 0 at an earlier point: its values jump. Python takes such a step.
        """
        writer = _Writer(self)
        writer.add(ops.CALL, record.number)
        zero, one = self.constant(0.0), self.constant(1.0)
        for state in states:
            slot = self.layout.find(state, "_value") if type(state) is State else None
            if slot is None or slot.size != 1 or slot.buffer != "values":
                raise Refused("an abort waits for a State that the code does not hold")
            other = self.own(("not one", id(state)))
            writer.add(ops.NE, other, slot.offset, one)
            writer.fail_unless(other, ops.ERROR)
        for component in jumpers:
            target = self.layout.find(component.target, "_value") if type(component.target) is State else None
            if target is None or target.size != 1 or target.buffer != "values":
                raise Refused("a jump follows a target that the code does not hold")
            # ``Sequence._jumps_due``: armed where the target is 0, due where it is 1 and armed.
            armed = self.layout.find(component, "_jump_armed")
            if armed is None:
                armed = self.layout.slot(component, "_jump_armed", "b", ())
            self.layout.write(armed)
            is_zero, is_one = self.own(("is zero", id(component))), self.own(("is one", id(component)))
            due = self.own(("jump due", id(component)))
            writer.add(ops.EQ, is_one, target.offset, one)
            writer.add(ops.MUL, due, is_one, armed.offset)
            writer.add(ops.NOT, due, due)
            writer.fail_unless(due, ops.ERROR)
            writer.add(ops.EQ, is_zero, target.offset, zero)
            writer.add(ops.MAX2, armed.offset, armed.offset, is_zero)
        return self._program(writer)

    def _restart_rates(self, context, nodes):
        """``drivers.restart_rates``: the current point becomes each derivative's history."""
        writer = _Writer(self)
        for node in nodes:
            base = self.rate_slots(node, chosen=self.declared(node) is None)
            writer.add(ops.MOV, base + 1, self.value(writer, node.source))
            self.layout.write(self.layout.find(self.view(), f"history_{id(node)}"))
        return self._program(writer)

    _makers = {
        "_apply_commands": _apply_commands, "accept_step": _accept_step, "record_all": _record_all,
        "record_values": _record_values, "accept_in_parts": _accept_in_parts, "restart_rates": _restart_rates,
        "predict_events": _predict_events, "event_inputs": _event_inputs, "sample_inputs": _sample_inputs,
        "predict_instant": _predict_instant, "event_asks": _event_asks, "sample_law": _sample_law,
        "watched_record": _watched_record, "holds_then": _holds_then, "staged_laws": _staged_laws,
    }

    # ---- The buffers -----------------------------------------------------------------------
    def _allocate(self):
        sizes = self.layout.sizes
        n, m = len(self.unknowns), self.rows
        old = self.__dict__.get("buffers")
        if old is not None and all(len(old[name]) >= max(sizes[name], 1)
                                   for name in ("values", "previous", "second", "work")):
            self._point()
            return
        self.buffers = {
            "values": np.zeros(max(sizes["values"], 1)),
            "values_t": _NO_SCRATCH,
            "previous": np.zeros(max(sizes["previous"], 1)),
            "second": np.zeros(max(sizes["second"], 1)),
            "x": np.zeros(max(n, 1)),
            "x_t": _NO_SCRATCH,
            "out": np.zeros(max(m, 1)),
            "out_t": _NO_SCRATCH,
            "scalars": np.zeros(4),
            "held_out": np.zeros(max(self.consistency_rows, 1)),
            "keep_values": np.zeros(max(sizes["values"], 1)),
            "keep_previous": np.zeros(max(sizes["previous"], 1)),
            "keep_second": np.zeros(max(sizes["second"], 1)),
            "work": np.zeros(max(sizes["work"], 1)),
        }
        if old is not None:
            for name, data in old.items():
                if name in self.buffers and name not in ("values_t", "x_t", "out_t"):
                    self.buffers[name][:len(data)] = data
        given = self._loop_buffers or {}
        self.buffers["plan"] = given.get("plan", _NO_PLAN)
        self.buffers["scratch"] = given.get("scratch", _NO_SCRATCH)
        values = self.buffers["values"]
        for key, place in self._constants.items():
            values[place:place + 1] = np.frombuffer(key, dtype=np.float64)
        self._point()

    def _point(self):
        """Tell the evaluator where the buffers and the lists of operations lie."""
        count = len(self._programs)
        self._table = (ctypes.c_void_p * max(count, 1))(*(array.ctypes.data for array in self._programs))
        calls = self.__dict__.get("calls")
        if calls is None or len(calls) < count:
            self.calls = np.zeros(max(count, 8) * 2, dtype=np.int64)
        step = self.layout.find(self._view, "h") if self._view is not None else None
        called = (ctypes.c_void_p * CALLED)()
        for place in range(CALLED):
            number = self._called.get(place)
            called[place] = None if number is None else self._programs[number].ctypes.data
        self._point_outside()
        if self._functions:
            from fullflow.Engine import special

            self._routines = (ctypes.c_void_p * len(self._functions))(
                *(special.address(name, 1) for name in self._functions))
        count = max(len(self._tables), 1)
        self._table_pointers = (ctypes.c_void_p * count)()
        self._table_lengths = np.zeros(count, dtype=np.int64)
        self._table_widths = np.ones(count, dtype=np.int64)
        self._table_starts = np.full(count, -1, dtype=np.int64)
        for number, (start, length, width) in enumerate(self._spans):
            self._table_starts[number], self._table_lengths[number], self._table_widths[number] = start, length, width
        self._model = _Model(ctypes.addressof(self._table), called,
                             ctypes.cast(self._callback, ctypes.c_void_p),
                             -1 if step is None else step.offset,
                             ctypes.addressof(self._table_pointers), self._table_lengths.ctypes.data,
                             self.calls.ctypes.data, self._table_widths.ctypes.data,
                             ctypes.addressof(self._outside_records) if self._lookups else None,
                             ctypes.addressof(self._routines) if self._functions else None,
                             starts=self._table_starts.ctypes.data,
                             blocks=self._point_blocks() if self._blocks else None, turn=1)
        self._point_tables()
        self._native.point(self._model)
        self.pointers = (ctypes.c_void_p * (len(BUFFERS) + 1))(
            *(self.buffers[name].ctypes.data for name in BUFFERS), ctypes.addressof(self._model))
        self.address = ctypes.addressof(self.pointers)

    @property
    def unshortened(self):
        """How many operations the rows have that ``shorten`` has not gone over; 0 where it has, or where they are few."""
        count = 0 if self._short else len(self._programs[self.plain.number])
        return count if count >= native.LARGE else 0

    def shorten(self):
        """Take out of the lists what they work out for nothing, or one by one: see ``passes``, ``same`` and ``fold``.

        This takes a while, so only long solves have it done: ``native`` says when.
        """
        self._short = True
        kept = list(self._programs)
        changed = [number for number, rows in enumerate(kept) if len(rows) >= native.LARGE]
        before = self._tried(changed)
        try:
            self._rewrite(changed)
        except Exception:
            # A solve goes on without it.
            self._programs, self._blocks = kept, []
        self._point()
        if before is not None and self._tried(changed) != before:
            # Never seen, and not to be found out by its results.
            self._programs, self._blocks = kept, []
            self._point()

    def _rewrite(self, changed):
        """The lists numbered ``changed`` made shorter, and the blocks in the one of the components."""
        from . import passes, same

        written = self._programs[self.plain.number]
        view = self.layout.find(self._view, "h") if self._view is not None else None
        step = None if view is None else view.offset
        low, high = self._temporary_start, self._first_slot
        table = self._spans.__getitem__
        rows, where, twice = passes.shortened(written, table, self._inputs_of, step)
        self._blocks = found = same.blocks(rows, [(int(where[start]), int(where[stop])) for start, stop, _ in self._ranges],
                                           table, self._inputs_of, step, lambda place: low <= place < high, twice)
        self._programs[self.plain.number] = same.guarded(rows, found)
        for number in changed:
            self._programs[number] = folded(self._programs[number])

    def _tried(self, numbers):
        """What the lists ``numbers`` give for the numbers at hand, which are then put back; None where one runs Python."""
        kinds = np.concatenate(self._programs)[:, 0]
        if np.isin(kinds, (ops.OUTSIDE, ops.PYSTEP)).any():
            return None
        # The arrays of the step loop are large, and few lists write there.
        used = [name for name in BUFFERS if name not in ("work", "scratch", "plan")
                or name == "work" and (kinds == ops.WORK_PUT).any()]
        kept = [(self.buffers[name], self.buffers[name].copy()) for name in used]
        calls, found = self.calls.copy(), []
        for number in numbers:
            stopped = self.engine.call(self.address, number)
            # What components work in is read by nothing after them, and may have been left out.
            self.buffers["values"][self._temporary_start:self._first_slot] = 0.0
            found.append((stopped, *(np.where(np.isnan(array), np.nan, array).tobytes() for array, _ in kept)))
            for array, held in kept:
                array[...] = held
        self.calls[...] = calls
        return found

    def note_steps(self, t, t_final, now):
        """Steps from ``t`` to ``t_final`` begin or go on, and ``now()`` tells where they are."""
        self._native.begin(t, t_final, now)

    def _point_blocks(self):
        """Tell the evaluator what each block that may be left out reads and gives; none of them holds anything yet."""
        self._block_memos = [np.zeros(len(block.reads) + len(block.before) + len(block.gives) + 1)
                             for block in self._blocks]
        self._block_records = (_Block * max(len(self._blocks), 1))(*(
            _Block(len(block.reads), len(block.before), len(block.gives), block.reads.ctypes.data,
                   block.before.ctypes.data, block.gives.ctypes.data, memo.ctypes.data)
            for block, memo in zip(self._blocks, self._block_memos)))
        return ctypes.addressof(self._block_records)

    def _point_outside(self):
        """Tell the evaluator where each function that runs in Python finds its inputs and leaves its results."""
        records = sorted(self._lookups.values(), key=lambda record: record.number)
        self._outside_list = records
        self._outside_records = (_Outside * max(len(records), 1))()
        self._outside_kept = []
        for record in records:
            if isinstance(record, _InPython) and (
                    any((id(record.component), name) in self.layout.written for name in record.attributes)
                    or any((id(state), "_value") in self.layout.written for state in record.fixed)):
                raise Refused(f"{record.component.name}: a number of its own that the code changes, read in Python")
        for record, told in zip(records, self._outside_records):
            record.out = [self.own(("outside", id(record.component), name)) for name in record.outputs]
            into = np.array(record.places, dtype=np.int64)
            out = np.array(record.out, dtype=np.int64)
            memo = np.zeros(2 * (len(into) + len(out)) + 1)
            self._outside_kept.append((into, out, memo))
            told.inputs, told.outputs = len(into), len(out)
            told.into, told.out, told.memo = into.ctypes.data, out.ctypes.data, memo.ctypes.data
            told.stamps[0] = told.stamps[1] = told.clock = 0

    def _point_tables(self):
        """Point the evaluator at the tables as they lie now; False where one has another shape than it had."""
        for number, (owner, name, index, shape) in enumerate(self._tables):
            if owner is None:
                continue
            if type(owner) is _Listed and not owner.fresh():
                return False
            array = getattr(owner, name, None)
            if index is not None and type(array) in (tuple, np.ndarray) and len(array) > index:
                array = array[index]
            if type(array) is not np.ndarray or array.shape != shape or array.dtype != np.float64 \
                    or not array.flags.c_contiguous:
                return False
            self._table_pointers[number] = array.ctypes.data
            self._pointed[number] = array
        return True

    def give(self, loop):
        """Point the step loop at the buffers and the lists of ``loop``, an entry that ``step_code`` made."""
        if loop.given is not self._loop_buffers:
            self._loop_buffers = loop.given
            for name, array in loop.given.items():
                self.buffers[name] = array
                self.pointers[BUFFERS.index(name)] = array.ctypes.data
        if loop.called is not self._called:
            # Another function of the loop, or another user of it, calls other lists by the same names.
            self._called = loop.called
            for place, number in loop.called.items():
                self._model.called[place] = None if number is None else self._programs[number].ctypes.data
            self._native.point(self._model)

    def cells(self, plan, starts):
        """What the step loop reads of this model; see ``kernel.fill``."""
        from fullflow.Solvers.transient import stepping

        return library.fill(stepping, plan, starts)

    def step_code(self, name, callees, given):
        """The step loop's function ``name`` for these buffers. Its code is the same for every model."""
        from fullflow.Solvers.transient import stepping

        # The last of them, ``onward``, is the library's own.
        entries = [callees.get(callee) for callee in stepping.CALLS[:CALLED]]
        loop = Entry(loop=name, given=given, called={place: None if entry is None else entry.number
                                                     for place, entry in enumerate(entries)})
        self._called = loop.called
        self._loop_buffers = given
        self._allocate()
        for name, array in given.items():
            self.buffers[name] = array
            self.pointers[BUFFERS.index(name)] = array.ctypes.data
        return loop

    # ---- Running ---------------------------------------------------------------------------
    def call_entry(self, entry):
        """Run an entry; False when it stopped with a status."""
        return self._call(entry) == 0

    def _call(self, entry):
        native = self._native
        if native.open:
            native.calls += 1
            if native.asked is not None:
                native.look()
            elif native.calls <= native.FIRST or not native.calls & native.EVERY:
                # The first calls are timed, and then one in so many for all of them: timing each would
                # cost a short call half again.
                started = time.perf_counter()
                try:
                    return self._call_now(entry)
                finally:
                    native.spent(native.weight() * (time.perf_counter() - started))
        return self._call_now(entry)

    def _call_now(self, entry):
        engine = self.engine
        if entry.loop is not None:
            if entry.called is not self._called or entry.given is not self._loop_buffers:
                self.give(entry)
            function, given = engine.loops[entry.loop], (self.address,)
        else:
            function, given = engine.call, (self.address, entry.number)
        clock = _clock.ACTIVE
        if clock is not None:
            clock.enter(_clock.COMPILED)
        try:
            if not self._lookups:
                return function(*given)
            # These operations call back into Python. Ctrl-C that arrives meanwhile would be raised
            # at the first line of such a call, where nothing can catch it: it is held back, the next
            # call back stops the operations, and the interrupt is given once they have returned.
            try:
                interrupts.hold(self)
                status = function(*given)
            finally:
                interrupts.release(self)
        finally:
            if clock is not None:
                clock.leave()
        self.go_on()
        return status

    def go_on(self):
        """Let what stopped a call back into Python go on its way, now that the library has returned."""
        if self._stopped is not None:
            stopped, self._stopped = self._stopped, None
            raise stopped

    def load(self, dt, every=True):
        """Read the network's current values into the buffers; False if they are not what the code takes."""
        if not self.assumptions_hold(every):
            return False
        if self._tables and not self._point_tables():
            self.stale = True
            return False
        self.buffers["scalars"][0] = dt
        return bool(self.layout.gather(self.buffers))

    def residual(self, x):
        """Rows at ``x``, or None when Python must evaluate this point."""
        self.buffers["x"][:len(x)] = x
        self.stopped = self._call(self.plain)
        if self.stopped:
            return None
        return self.buffers["out"][:self.rows].copy()

    def derivatives(self, x, values, x_lanes):
        """The rows at ``x`` and how they change, or None where some operation on the way has no known derivative.

        ``values`` and ``x_lanes`` are how the values and the unknowns change with each
        of their columns, lane by lane; they are changed in place. Gives the rows and
        their derivatives, one row of lanes for each. The values are left as an
        evaluation at ``x`` leaves them, and the derivatives of the values in ``values``.
        """
        derive = self.engine.derive
        entry = self.plain
        if derive is None or entry.loop is not None:
            return None
        lanes = values.shape[1]
        buffers = self.buffers
        buffers["x"][:len(x)] = x
        out = np.zeros((len(buffers["out"]), lanes))
        previous = np.zeros((len(buffers["previous"]), lanes))
        second = np.zeros((len(buffers["second"]), lanes))
        work = np.zeros((len(buffers["work"]), lanes))
        held = (values, previous, second, x_lanes, out, work)
        pointers = (ctypes.c_void_p * len(held))(*(array.ctypes.data for array in held))
        if any(not array.flags.c_contiguous or array.dtype != np.float64 for array in held):
            return None
        if derive(self.address, entry.number, ctypes.addressof(pointers), lanes):
            return None
        return buffers["out"][:self.rows].copy(), out[:self.rows]

    def held_residual(self, x):
        """Consistency rows at ``x``, or None when Python must evaluate this point.

        ``load`` must have read the point with dt = 0, and ``consistency_inputs``
        must hold the references.
        """
        self.buffers["x"][:len(x)] = x
        if self._call(self.plain):
            return None
        return self.buffers["held_out"][:self.consistency_rows].copy()

    def store(self):
        """Write the values of the last evaluation back into the States."""
        self.layout.scatter(self.buffers)
        self.refresh_caches()
        # Sequences leave their bookkeeping to one evaluation in Python here.
        for components, _ in self.steps:
            for component in components:
                if id(component) in self._sequences:
                    component.evaluate_states()
        return True

    def assumptions_hold(self, every=True):
        """Whether the model is still the one this code was written for.

        Numbers are read as the code runs. What is looked at is what decided the
        code itself: the numbers of modules that it names.
        """
        if self.stale:
            return False
        for namespace, name, value in self.globals:
            if not _unchanged(namespace.get(name), value):
                self.stale = True
                return False
        if every and not self._still():
            self.stale = True
            return False
        return True

    def _still(self):
        """Whether everything that decided the operations is what it was when they were written."""
        # The lists and dictionaries that say which States a component reads.
        for owner, name, held, items in self._fixed:
            now = getattr(owner, name, None)
            if now is not held and type(now) is not type(held):
                return False
            found = tuple(now.items()) if type(now) is dict else tuple(now)
            if len(found) != len(items) or not all(map(_unchanged, found, items)):
                return False
        for owner, name, value in self._same:
            now = getattr(owner, name, None)
            if now is not value and not (type(now) is bool and now == value):
                return False
        for owner, name, numbers in self._alike:
            now = getattr(owner, name, None)
            if type(now) is not np.ndarray or now.shape != numbers.shape or now.dtype != numbers.dtype \
                    or now.tobytes() != numbers.tobytes():
                return False
        for names, name, held in self._named:
            try:
                now = names.get(name, None) if name is not None else names.cell_contents
            except ValueError:
                return False
            if now is not held:
                return False
        if self._rows_kept:
            ids = set()
            for owner, name, kept in self._rows_kept.values():
                if not _still_holds(getattr(owner, name, None), kept, ids):
                    return False
            self._row_ids = ids
        for held, items in self._held_together:
            now = tuple(held.items()) if type(held) is dict else tuple(held)
            if len(now) != len(items) or not all(map(_unchanged, now, items)):
                return False
        # What each State follows: a formula, another one, or a number of its own.
        for state, expression in self._formulas.values():
            if state._expr is not expression:
                return False
        # What the classes were read with: the modules and functions their names stood for,
        # and the code of the methods and functions themselves.
        for code, function, compiled in self._taken:
            if function.__code__ is not compiled or not holds(code, function):
                return False
            if (function.__defaults__ is not None or function.__kwdefaults__ is not None) \
                    and not any(kind == "function" and rest[0]() is function for kind, *rest in code.assumes):
                # It was read without values of its own, and has some now.
                return False
        # What each class holds under the names that decide how it is read, and that no
        # component was given one of them for itself.
        for kind, found in self._classes.items():
            for name, held in zip(_PLAIN + _READ, found):
                if _defined(kind, name) is not held:
                    return False
        # A State that held a float holds no truth value now, and the other way about.
        for state, truth in self._kinds:
            if (type(state._value) is bool) is not truth:
                return False
        # What each component is, where that decided how its class was read.
        for code, component in self._facts:
            if not fits(code, component):
                return False
        read = self._read_before
        for component in self.cache.component_list:
            if type(component) not in read:
                return False
            held = component.__dict__
            if "evaluate_states" in held or "dynamics" in held or "balances" in held:
                return False
        return True

    def guards_hold(self, every=True):
        return self.assumptions_hold(every)

    def reads(self, owner, name=None, law=False):
        """Whether the operations read ``owner.name``, as a number or as something that decided them.

        With no name: whether they were written for what ``owner``, a list or a
        dictionary, holds. ``law`` says that ``owner`` is a law that is an object,
        which is nothing to operations that read no law.
        """
        mark = (len(self.layout.slots), len(self._same), len(self._fixed), len(self._facts), len(self.globals),
                len(self._rows_kept), len(self._taken), len(self._alike))
        found = self.__dict__.get("_reads")
        if found is None or found[0] != mark:
            names = set(self.layout.slots)
            names.update(self._numbers_read)
            names.update(self._numbers_given)
            names.update(self._numbers_fixed)
            names.update((id(source), key) for source, key, _ in self._same)
            names.update((id(source), key) for source, key, _, _ in self._fixed)
            names.update((id(namespace), key) for namespace, key, _ in self.globals)
            names.update(self._rows_kept)
            for code, component in self._facts:
                for kind, path, _ in code.facts:
                    if kind == "text":
                        names.add((id(at(component, path)), "_value"))
                    if type(path) is str:
                        names.add((id(component), path))
                    elif path and type(path[-1]) is not tuple:
                        names.add((id(at(component, path[:-1]) if len(path) > 1 else component), path[-1]))
            held = {id(kept) for _, _, kept, _ in self._fixed}
            held.update(id(value) for _, _, value in self._same)
            # Arrays of a file, or of a function around one that was read, and those of a trace.
            held.update(id(value) for code, _, _ in self._taken for value in numbers_taken(code))
            names.update((id(source), key) for source, key, _ in self._alike)
            held.update(id(getattr(source, key, None)) for source, key, _ in self._alike)
            found = self._reads = (mark, names, held)
        if name is None:
            return id(owner) in found[2] or id(owner) in self._row_ids
        return (id(owner), name) in found[1]

    def refresh_caches(self, stepped=False):
        """Evaluate each Lookup and Map in Python at the values the network holds now.

        The operations follow the values without the caches these components keep,
        and without the objects that functions run in Python return. Both are
        brought up to date here; the values stay the ones the operations gave.
        """
        if not self._refreshed:
            return
        for component in self._refreshed:
            try:
                component.evaluate_states()
            except Exception:    # noqa: BLE001 - reading the component reports the error
                pass
        keys = self.__dict__.get("_refreshed_keys")
        if keys is None or keys[0] != len(self.layout.written):
            owned = set()
            for component in self._refreshed:
                for value in list(vars(component).values()) + list(getattr(component, "_output_states", {}).values()) \
                        + list(getattr(component, "_input_fallback_states", {}).values()):
                    if isinstance(value, State):
                        owned.add(id(value))
            keys = self._refreshed_keys = (len(self.layout.written), tuple(
                key for key in self.layout.written if key[0] in owned and key[1] == "_value"))
        if keys[1]:
            self.layout.scatter(self.buffers, keys[1])

    def forget_outside(self):
        """Empty the memos of the functions that run in Python: a new solve may find them changed."""
        for told in self.__dict__.get("_outside_records", ()):
            told.stamps[0] = told.stamps[1] = 0

    def unchanging(self, states):
        """The States of ``states`` that nothing changes while solving."""
        trace = self.program.trace
        changing = {id(item) for items in trace.writes.values() for item in items}
        changing |= {id(state) for state in self.unknowns}
        changing.add(id(self.network.time))
        changing.update(key[0] for key in self.layout.written if key[1] == "_value")
        return [state for state in states if type(state) is State and state._expr is None and id(state) not in changing]

    def stored_ranges(self, buffer):
        """(start, stop) runs of ``buffer`` that the code stores to."""
        spans = sorted((slot.offset, slot.offset + slot.size) for slot in
                       (self.layout.slots.get(key) for key in self.layout.written)
                       if slot is not None and slot.buffer == buffer)
        ranges = []
        for start, stop in spans:
            if ranges and start <= ranges[-1][1]:
                ranges[-1][1] = max(ranges[-1][1], stop)
            else:
                ranges.append([start, stop])
        return tuple((start, stop) for start, stop in ranges)

    def difference_jacobian(self, x, rows, upper, shorter=1.0):
        """d rows / d x by differences of the rows, as ``CompiledTransient.difference_jacobian``; None where it cannot."""
        from fullflow.Solvers.transient.stepping import _DIFFERENCE

        x = np.asarray(x, dtype=float)
        matrix = np.zeros((len(rows), len(x)))
        for j in range(len(x)):
            h = _DIFFERENCE * shorter * max(abs(x[j]), 1.0)
            if x[j] + h > upper[j]:
                h = -h
            moved = x.copy()
            moved[j] = x[j] + h
            h = moved[j] - x[j]
            found = self.residual(moved)
            if found is None:
                moved[j] = x[j] - h
                h = moved[j] - x[j]
                found = self.residual(moved)
                if found is None:
                    return None
            column = (found - rows) / h
            if not np.all(np.isfinite(column)):
                return None
            matrix[:, j] = column
        return matrix


class _Number:
    """A number in a list or a dictionary that ``owner.name`` is, read where it lies when a solve starts."""

    __slots__ = ("owner", "name", "way", "__weakref__")
    _holds_no_states = True

    def __init__(self, owner, name, way):
        self.owner, self.name, self.way = owner, name, way

    @property
    def value(self):
        held = getattr(self.owner, self.name)
        for name in self.way:
            held = step(held, name)
        return held


class _Any:
    """Stands for a number or an array that is read as the code runs, whichever it is."""

    __slots__ = ("kind",)

    def __init__(self, kind):
        self.kind = kind


_ANY = {kind: _Any(kind) for kind in (float, np.ndarray)}


def _as_it_is(held):
    """What a list, tuple or dictionary holds, with each float left open: those are read as the code runs."""
    kind = type(held)
    if kind is dict:
        return kind, tuple(held), tuple(map(_as_it_is, held.values()))
    if kind in (list, tuple):
        return kind, None, tuple(map(_as_it_is, held))
    return None, _ANY[kind] if kind in _ANY else held, None


def _still_holds(now, kept, ids):
    """Whether ``now`` holds what ``_as_it_is`` found; the id of each list, tuple and dictionary goes into ``ids``."""
    kind, keys, items = kept
    if kind is None:
        return type(now) is keys.kind if type(keys) is _Any else _unchanged(now, keys)
    if type(now) is not kind or len(now) != len(items) or (kind is dict and tuple(now) != keys):
        return False
    ids.add(id(now))
    return all(_still_holds(item, part, ids) for item, part in zip(now.values() if kind is dict else now, items))


class _Holder:
    """Numbers of the code's own, which a layout gives slots as it gives them to those of the model."""

    _holds_no_states = True


class _Listed:
    """The numbers of a list of floats that a State holds, as a table that the operations look up."""

    __slots__ = ("state", "numbers")

    def __init__(self, state, count):
        self.state, self.numbers = state, np.zeros(count)

    def fresh(self):
        """Copy the list as it is now; False where it is no list of as many floats any more."""
        now = self.state._value
        if type(now) is not list or len(now) != len(self.numbers) or not all(type(item) is float for item in now):
            return False
        self.numbers[:] = now
        return True


_MOVED = np.array(ops.MOVED, dtype=bool)
_GIVES = np.array(ops.GIVES, dtype=bool)
_OF_SEVERAL = np.zeros(len(_GIVES), dtype=bool)
_OF_SEVERAL[[ops.SUM, ops.RUN, ops.SOLVE, ops.PUT, *ops.TABLED_NUMBERS]] = True
_READS = np.array(ops.READS, dtype=bool)
# class -> what the evaluator knows it by; a class that is gone leaves nothing here.
_SPECIAL = weakref.WeakKeyDictionary()
_lookup_codes = None
_lookup_state_codes = None
_balance_lambda = None


def _balance_code():
    """The code of the function that a ``Balance`` makes of a State that it is given as its equation."""
    global _balance_lambda
    if _balance_lambda is None:
        from fullflow.System.Balance import Balance

        _balance_lambda = next(item for item in Balance.__init__.__code__.co_consts
                               if isinstance(item, types.CodeType))
    return _balance_lambda


def _lookup_states():
    """The code of the formulas that give an output of a Lookup as a State; see ``Lookup._attribute_state``."""
    global _lookup_state_codes
    if _lookup_state_codes is None:
        import types

        from fullflow.System.Components.Lookup import Lookup

        _lookup_state_codes = tuple(item for item in Lookup._attribute_state.__code__.co_consts
                                    if isinstance(item, types.CodeType))
    return _lookup_state_codes


def _lookup_lambdas():
    """The code of the formulas that an output of a Lookup makes with another value: on its left, on its right."""
    global _lookup_codes
    if _lookup_codes is None:
        from fullflow.System.Components.Lookup import LookupAttribute

        probe = LookupAttribute.__new__(LookupAttribute)
        _lookup_codes = (LookupAttribute._binary_state(probe, 1.0, operator.add)._expr.__code__,
                         LookupAttribute._rbinary_state(probe, 1.0, operator.add)._expr.__code__)
    return _lookup_codes


def _made_of_another(cache):
    """What to write where the value of a State is another State, as ``State(expression)`` makes it; None for none.

    Nothing that reads it can be taken: it holds no number.
    """
    for component in cache.component_list:
        for name, held in getattr(component, "__dict__", {}).items():
            if type(held) is State and held._expr is None and isinstance(held._value, State):
                return (f"{type(component).__name__}: {component.name}.{name} holds another State in place of a number. "
                        "Let it follow the expression with <<=, or give it the expression's value")
    return None


def code_for(cache, program):
    """The code of the evaluator for ``cache``, or None with the reason kept in ``cache._ready_reason``."""
    try:
        return Code(cache, program)
    except Missed:
        raise
    except Refused as reason:
        cache._ready_reason = _made_of_another(cache) or str(reason)
    except Exception as error:   # noqa: BLE001 - a model this cannot take is left to the code there was before
        cache._ready_reason = f"{type(error).__name__}: {error}"
    return None
