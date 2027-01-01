"""Reads a method of a component class into operations, once for the class.

What it leaves knows no component: its operations work on places of its own,
each of which says what it stands for. ``code.Code`` gives them to a component
by saying where each of them lies among the model's values.

A method is read as Python would run it. What its text asks of the component
that cannot change while a model is solved, such as whether an input is
assigned, is looked up on the component it is read for and kept as a fact. A
class is read once for each set of facts, and a component takes the reading
whose facts are its own.

Only what gives the same numbers as Python is read. Anything else raises
``Unread``, and the component is left to the code that there was before.
"""

from __future__ import annotations

import ast
import builtins
import enum
import math
import struct
import sys
import types
import weakref

import numpy as np

from fullflow.Engine import sources
from fullflow.Engine.routines import numpy_zero_ties
from fullflow.Solvers import said

from . import memories, ops
from .values import (  # noqa: F401 - ``code`` takes some of them from here
    Later, Unread, VALUE, _Again, _Careful, _MISSING, _NONE, _SELF, _Stop, _Value, _is_number, _is_state, _item,
    _items, _join, _kind, _like, _one_of, _one_truth, _one_whole, _origins, _same, _truth, _varies, _whole, array_of,
    is_states,
)

arrays, grids = Later("arrays"), Later("grids")

# ``math.floor``, ``ceil`` and ``trunc`` give whole numbers, which Python works with in another way.
_MATH = {getattr(math, name): name for name in ops.MATH_NAMES
         if hasattr(math, name) and name not in ("floor", "ceil", "trunc")}
_BINARY = {ast.Add: ops.ADD, ast.Sub: ops.SUB, ast.Mult: ops.MUL, ast.Div: ops.DIV}
_COMPARE = {ast.Lt: ops.LT, ast.LtE: ops.LE, ast.Gt: ops.GT, ast.GtE: ops.GE, ast.Eq: ops.EQ, ast.NotEq: ops.NE}
_KNOWN = {ast.Lt: lambda a, b: a < b, ast.LtE: lambda a, b: a <= b, ast.Gt: lambda a, b: a > b,
          ast.GtE: lambda a, b: a >= b, ast.Eq: lambda a, b: a == b, ast.NotEq: lambda a, b: a != b}
# The functions of NumPy for one number, each with the function of the C library that it is.
_NUMPY = {
    np.sqrt: "sqrt", np.exp: "exp", np.expm1: "expm1", np.log: "log", np.log10: "log10", np.log2: "log2",
    np.log1p: "log1p", np.sin: "sin", np.cos: "cos", np.tan: "tan", np.arcsin: "asin", np.arccos: "acos",
    np.arctan: "atan", np.sinh: "sinh", np.cosh: "cosh", np.tanh: "tanh", np.arcsinh: "asinh",
    np.arccosh: "acosh", np.arctanh: "atanh", np.floor: "floor", np.ceil: "ceil", np.trunc: "trunc",
    np.degrees: "degrees", np.radians: "radians", np.rad2deg: "degrees", np.deg2rad: "radians",
    np.sign: "sign", np.cbrt: "cbrt", np.fabs: "fabs", np.abs: "fabs",
}
# Where a function of NumPy says that it is from: one that is none of these is not looked for in ``grids``.
_FROM_NUMPY = ("numpy", "numpy.linalg")
# What the code may write to make an array.
# What an expression gives on a way on which the evaluation ends with an error.
_RAISED = ("raised",)
# What a text is asked that gives the same for the same text, and changes nothing.
_TEXT_METHODS = frozenset({"upper", "lower", "casefold", "capitalize", "title", "swapcase", "strip", "lstrip", "rstrip",
                           "startswith", "endswith", "isdigit", "isalpha", "isalnum", "isupper", "islower", "isspace",
                           "replace", "split", "find", "count", "index", "removeprefix", "removesuffix", "zfill",
                           "center", "ljust", "rjust", "partition", "rpartition", "join", "format"})
_MAKES = (ast.Call, ast.BinOp, ast.UnaryOp, ast.Attribute, ast.Subscript, ast.IfExp, ast.Name)
# How many functions may be read inside each other, and how many in all for one method.
_DEEP = 24
_CALLS = 2000
# How many times one method is read again, each time with more care.
_AGAIN = 64
# How many items a loop may go through that is written out once for each of them, and how many
# operations one method may come to.
# The largest array of a script whose numbers are taken as they are: each solve looks at them again, which takes
# about a millisecond for this many.
_NUMBERS = 2**20
_ROUNDS = 512
_LONG = 100_000
# How many readings of one method are kept, each for other facts.
_READINGS = 32


class Loop:
    """A stretch of operations taken once for each item of the lists that some inputs hold."""

    def __init__(self, lists, items, body):
        self.lists = lists      # the names of the inputs that hold the lists
        self.items = items      # the place that stands for the item of each list in turn
        self.body = body        # Stretch


class Stretch:
    """Operations in a row, and the loops between them."""

    def __init__(self):
        self.parts = []         # arrays of operations, and Loops
        self._rows = []

    def add(self, op, a=0, b=0, c=0, d=0):
        self._rows.append((op, a, b, c, d))
        return len(self._rows) - 1

    def set(self, index, column, value):
        row = list(self._rows[index])
        row[column] = value
        self._rows[index] = tuple(row)

    def __len__(self):
        return len(self._rows)

    def close(self):
        if self._rows:
            self.parts.append(np.array(self._rows, dtype=np.int32).reshape(-1, 5))
            self._rows = []

    def loop(self, loop):
        self.close()
        self.parts.append(loop)


class ClassCode:
    """What reading one method leaves: its operations, what each place stands for, and what it gives."""

    def __init__(self):
        self.places = []        # ("state", name) | ("number", name) | ("constant", value) | ("global", name, module)
        #                         | ("temporary", k) | ("item", k) | ("argument", k) | ("before", name)
        #                         | ("clock",) | ("clock before",) | ("element", name, k)
        self._found = {}
        self.code = Stretch()
        self.reads = set()      # names of the inputs whose values are read
        self.writes = []        # names of the inputs whose values are given, in the order they are
        self.gives = []         # names of the plain numbers of the component that are given
        self.truths = set()     # names of the inputs that are given what a comparison gave
        self.floats = set()     # names of the inputs that are read as floats: a truth value would give other numbers
        self.fixed = []         # names of the plain numbers that were read as the numbers they are now
        self.lists = set()      # names of the inputs that hold lists of States
        self.temporaries = 0
        self.items = 0
        self.entries = None     # of ``dynamics``: (variable name, state name, place or ("state", name))
        self.lagged = set()     # names of what is read before the method gives it a value
        self.late = set()       # names of the inputs that are read once the method has given a State a value
        self.numpy = set()      # names of the plain numbers that are given one of NumPy's numbers
        self.result = None      # of a function: the place of what it gives back
        self.arguments = 0      # of a function: how many values it is called with
        self.powers = False     # whether it takes a power with an exponent that the run of the model gives
        self.truth = False      # of a function: whether what it gives back is a truth value
        self.memory = None      # of a law that keeps a memory: (its shape, the places of the numbers of the new one)
        self.assumes = []       # what was taken as it was found: see ``holds``
        self.facts = []         # what the component it was read for is: see ``fits``
        self.modules = []       # a function of each file whose code was read, the method's own first
        self.compiled = None    # the code of the method as it was when it was read
        self.groups = []        # tables of places: an operation is done once for each row, see ``ops.EACH``
        self.tables = []        # what is looked up by a number: ("held", name, shape) | ("known", numbers, shape)
        #                         | ("block", place, shape)
        self.shape = None       # of a function that gives back an array: its shape, with ``result`` the places
        self.specials = []      # the names of the functions of SciPy that are called where they lie
        self.options = None     # of a function of the script that gives back one of the texts it names: those texts

    def place(self, *what):
        found = self._found.get(what)
        if found is None:
            found = self._found[what] = len(self.places)
            self.places.append(what)
        return found

    def temporary(self):
        self.temporaries += 1
        return self.place("temporary", self.temporaries - 1)

    def module(self, function):
        """The number of the file that ``function`` is written in."""
        namespace = function.__globals__
        for index, found in enumerate(self.modules):
            if found().__globals__ is namespace:
                return index
        # Not the names themselves: they would hold on to every model that the file made.
        self.modules.append(weakref.ref(function))
        return len(self.modules) - 1

    def names_of(self, module):
        """The names of the file with the number ``module``, or None once nothing of it is left."""
        function = self.modules[module]()
        return None if function is None else function.__globals__


class _Way:
    """How often the ways of a loop or of a function that is being read have parted since it began."""

    __slots__ = ("parted", "loop", "repeats")

    def __init__(self, loop=False, repeats=False):
        self.parted = 0
        self.loop = loop            # a loop that is written out: its ways meet again at the end of each pass
        self.repeats = repeats      # a loop whose operations are written once and run many times


class _Raised(Exception):
    """What reading knows that Python raises here, inside a ``try``."""

    def __init__(self, kind):
        self.kind = kind


class _Settled(Exception):
    """An item of what ``any`` or ``all`` goes through decides it: Python goes no further."""


class _Plain:
    """A number, a text or None, held as it is."""

    __slots__ = ("value",)

    def __init__(self, value):
        self.value = value

    def __call__(self):
        return self.value


def _ref(thing):
    """``thing`` held without keeping it: what is read of a class may hold on to no model, and to no file's names."""
    if thing is None or type(thing) in (bool, int, float, str):
        return _Plain(thing)
    try:
        return weakref.ref(thing)
    except TypeError:
        return _Plain(thing)


def _sides(value):
    """(whether ``value`` is a truth value where it counts as true, and where it does not)."""
    return value.sides if value.sides is not None else (_truth(value), _truth(value))


def _defined(kind, name):
    """What the classes of ``kind`` hold under ``name``, as it lies there: no object is asked for it."""
    for base in kind.__mro__:
        if name in base.__dict__:
            return base.__dict__[name]
    return _MISSING


def _is_component(held):
    from fullflow.System.Component import Component

    return isinstance(held, Component)


def _holds_row(held):
    """Whether ``held`` is a State that holds a list, a tuple or a dictionary, and follows nothing."""
    return _is_state(held) and held._expr is None and type(held._value) in (list, tuple, dict)


def _signature(held):
    """(the kind of a list, tuple or dictionary, how many items it has or its keys); None for anything else."""
    kind = type(held)
    if kind is dict:
        return kind, tuple(held)
    return (kind, len(held)) if kind in (list, tuple) else None


def _frozen(held, room=None):
    """What a list or a dictionary of a file holds, where it is numbers, texts and more of them; None for any other.

    Two of them are alike where every number is the same to the bit.
    """
    room = [_ROUNDS] if room is None else room
    kind = type(held)
    room[0] -= 1
    if room[0] < 0:
        return None
    if held is None or kind in (int, bool, str):
        return kind, held
    if kind is float:
        return kind, struct.pack("<d", held)
    if kind not in (list, tuple, dict) or len(held) > room[0]:
        return None
    if kind is dict and not all(_plain_key(key) for key in held):
        return None
    items = tuple(_frozen(item, room) for item in (held.values() if kind is dict else held))
    return None if None in items else (kind, tuple(held) if kind is dict else None, items)


def _flat(held):
    """Whether ``held`` is a State that holds a row of nothing but States and outputs of Lookups."""
    return _holds_row(held) and type(held._value) is not dict \
        and all(_is_state(item) or type(item).__name__ == "LookupAttribute" for item in held._value)


def step(held, name):
    """What one step of a path that is no name leads to from ``held``."""
    if name == VALUE:
        return held._value if _holds_row(held) else _MISSING
    key = name[1]
    if name[0] == "member":
        return held._flat_members[key] if is_states(held) and key < held.size else _MISSING
    if type(held) is dict:
        return held.get(key, _MISSING)
    return held[key] if type(held) in (list, tuple) and type(key) is int and key < len(held) else _MISSING


def at(component, path):
    """What lies at ``path`` from ``component``: a name of its own, or names that lead from one object to the next."""
    if type(path) is str:
        return component.__dict__.get(path, _MISSING)
    held = component
    for name in path:
        if type(name) is tuple:
            held = step(held, name)
        elif name == "derivative" and (_is_state(held) or is_states(held)):
            held = held.derivative
        elif type(held).__name__ == "Lookup" and name not in held.__dict__ and not name.startswith("_") \
                and type(held).__module__ == "fullflow.System.Components.Lookup":
            # What a Lookup gives or was given under a name stands where a State could.
            held = held._attribute_for(name)
        else:
            held = getattr(held, "__dict__", {}).get(name, _MISSING)
        if held is _MISSING:
            return _MISSING
    return held


_output_states = None


def output_kind(held, depth=0):
    """The kind of number that reading ``held`` gives where it is an output of a Lookup, or a State that stands for one.

    What the Lookup holds as its result now says it: a function of another
    package may give one of NumPy's numbers. None for anything else.
    """
    global _output_states
    try:
        if _is_state(held):
            expression = held._expr
            if type(expression).__name__ == "ValueReference" and depth < 8:
                return output_kind(expression.source, depth + 1)
            if type(expression) is not types.FunctionType:
                return None
            if _output_states is None:
                from fullflow.System.Components.Lookup import Lookup

                _output_states = tuple(item for item in Lookup._attribute_state.__code__.co_consts
                                       if isinstance(item, types.CodeType))
            if expression.__code__ not in _output_states:
                return None
            cells = dict(zip(expression.__code__.co_freevars, (cell.cell_contents for cell in expression.__closure__)))
            lookup, name = cells["self"], cells["name"]
        elif type(held).__name__ == "LookupAttribute":
            lookup, name = held.lookup, held.name
        else:
            return None
        if lookup._input_is_active(name):
            return None
        result = lookup.output._value
        kind = type(lookup._extract_output_value(result, name)) if result is not None else None
    except Exception:   # noqa: BLE001 - no result yet, or one without this output
        return None
    return kind if kind in (float, np.float64) else None


def _held(component, path):
    """What ``component`` holds at ``path``: its own, or else what its class holds under that name."""
    held = at(component, path)
    return _defined(type(component), path) if held is _MISSING and type(path) is str else held


def _is_numpys(held):
    return getattr(held, "__module__", None) in _FROM_NUMPY


class _Row(tuple):
    """The items that a loop goes through, as they are where the loop begins.

    ``now`` gives one as it is when the loop comes to it: the code may have put
    another one into the list or the dictionary meanwhile, which is among ``sources``.
    """

    def __new__(cls, items, now=None, sources=()):
        found = super().__new__(cls, items)
        found.now = now or found.__getitem__
        found.sources = sources
        return found


class _Reader:
    """Reads a method or a function. What it does with arrays is in ``Grids``, which it takes on with the first array."""

    def __init__(self, function, own, owner, arguments=(), component=None, careful=False, mixed=(), written_out=False):
        self.function = function
        self.globals = function.__globals__
        self.closure = _cells(function)   # what the names of the functions around it stand for
        self.trying = 0         # how many ``try`` statements the statement being read lies in
        self.attempts = []      # where each of those began: see ``reached``
        self.called = []        # ``sometimes`` where each function being read was called
        self.lazy = 0           # how many generators the expression being read lies in
        # The class the method is written in: a name that begins with two underscores is its own.
        self.owner = owner
        self.component = component
        self.result = ClassCode()
        self.module = self.result.module(function)
        self.stretch = self.result.code
        self.names = {} if own is None else {own: _Value(thing=_SELF)}
        # A function that is no method: each of its arguments is a number, in a place of its own.
        for index, name in enumerate(arguments):
            self.names[name] = _Value(place=self.result.place("argument", index), varies=True,
                                      origin=(("argument", index),))
        self.result.arguments = len(arguments)
        self.homes = {}         # local name -> the place it keeps
        self.returned = None    # what the one ``return`` gives, where there is no other way out
        self.exits = []         # the jumps of the other ways out, to where the function ends
        self.outs = None        # [what is given back on those ways, the places it is put in, what each is on each way]
        self.stopped = False    # a ``return`` or a ``raise`` was read: nothing follows it on this way
        self.depth = 0          # how many branches and loops the statement being read lies in
        self.base = 0           # ``depth`` where the function being read began
        self.loops = 0          # how many loops the statement being read lies in
        self.level = 0          # ``loops`` where the function being read began
        self.inlined = 0        # how many functions are being read inside the first
        self.reading = []       # those functions
        self.calls = 0          # how many functions were read inside it in all
        self.sometimes = 0      # how many parts of an expression that are worked out on some ways only lie around
        self.sure = set()       # the plain numbers that are given a value on every way that comes to here
        self.careful = careful  # every number is read into a place of its own: see ``together``
        self.mixed = mixed      # (loop, name) of each name that is whole in one pass of the loop and a float in another
        self.written = 0        # how many times a State or a plain number was given a value so far
        self.gave = False       # whether a State was given a value so far
        self.holds = None       # of a function of a script: the names of its file that stand for objects of the model
        self.rounds = []        # for each loop around: [the jumps of ``break``, those of ``continue``, ``loops`` there,
        #                         and for one that is written out, what the names were at each of them]
        self.began = 0          # how many of those loops the function being read began in
        self.ends = []          # ``sure`` at each return of the function that is being read
        self.locals = set(function.__code__.co_varnames)
        self.once = set()       # local names that are given a value in one place only
        self.unsure = set()     # local names that have a value on some ways only
        self.first = {}         # name of an input -> whether its value was first read or first given
        self.written_out = written_out  # every loop is written out, once for each item that it goes through
        self.looped = False     # whether a loop was read that is not written out
        self.repeats = 0        # how many loops around are run many times from operations that are written once
        self.counters = set()   # local names that only loops give a value
        self.ways = []          # a ``_Way`` for each loop and each function around
        self.decided = {}       # place of a test -> what it gave, on the way that is being read
        self.tests = {}         # place of a test that asks for another -> (that one, whether both are the same)
        self.rows = {}          # path -> what the list, tuple or dictionary there holds
        self.going = []         # the lists and dictionaries of the code's own that a loop is going through
        self.handed = []        # the dictionaries whose items were asked for all at once
        self.outer = []         # the places of the local names of the functions around the one being read
        self.points = {}        # the places of arrays without axes -> what holds each of them
        self.lost = False       # whether a place may hold one that is not among those
        self.picked = None      # the numbers that were chosen last out of an array by a list, which are a copy
        self.item_homes = set()  # the places of the numbers that those hold and that are given others
        self.law = False        # whether this is the law of a sampled ``Sequence``, which may give back its memory
        self.dynamics = False   # whether this is a ``dynamics``, which gives back equations
        self.remembers = False  # whether it gives back its memory beside its command
        self.commands = False   # whether this is the function of a ``Sequence``, which may give back a row of numbers
        self.equations = None   # that function, while what it gives back is being read
        self.site = None        # the part of the code that is being worked out, for the arrays it makes
        self.array_homes = {}   # local name -> (the array that keeps the numbers of what it is given, its shape)
        self.gridded = set()    # the States whose values are part of an array that was read
        self.written_paths = set()  # ``result.writes``, to look among them
        self._facts = set()

    def memory(self, shape):
        """The memory of ``shape`` that a law is given: each number an argument of its own, after those before it."""
        if shape == "none":
            return _Value(thing=_NONE)
        if memories.is_number(shape):
            index = self.result.arguments
            self.result.arguments += 1
            return _Value(place=self.result.place("argument", index), varies=True,
                          numpy=shape in (memories.NUMPY, memories.NUMPY_TRUTH),
                          truth=shape in (memories.TRUTH, memories.NUMPY_TRUTH),
                          whole={memories.WHOLE: True, memories.EITHER: None}.get(shape, False),
                          mixed=shape == memories.ANY)
        if shape[0] is np.ndarray:
            start = self.result.arguments
            self.result.arguments += len(shape[1])
            return self.given_array(range(start, self.result.arguments), shape[2], ("memory", start))
        parts = [self.memory(part) for part in shape[1]]
        if shape[0] is dict:
            return self.new_dict(dict(zip(shape[2], parts)))
        return self.new_list(parts) if shape[0] is list else _Value(thing=("tuple", tuple(parts)))

    def memory_shape(self, value):
        """The shape of the memory ``value``, as ``memories.shape_of`` gives it; None where it is no row of numbers."""
        if value.thing is _NONE:
            return "none"
        if _is_number(value):
            return _kind_of_number(value)
        kind = _kind(value)
        if kind == "array":
            cells = self.cells(value)
            return (np.ndarray, (memories.FLOAT,) * cells.at.size, cells.shape) if cells.kind == "f" else None
        if kind not in ("tuple", "list", "dict"):
            return None
        items = value.thing[1]
        parts = tuple(self.memory_shape(item) for item in (items.values() if kind == "dict" else items))
        if None in parts:
            return None
        return (dict, parts, tuple(items)) if kind == "dict" else (tuple if kind == "tuple" else list, parts)

    def remembered(self, value, shape, kinds):
        """The numbers of the new memory ``value``, which must be of ``shape``; what each of them is goes to ``kinds``."""
        if memories.is_number(shape):
            kind = _kind_of_number(value) if _is_number(value) else None
            if kind is None:
                raise Unread("a memory that is a number after one sample and something else after another")
            kinds.append(kind)
            return [self.number(value)]
        if shape == "none":
            if value.thing is not _NONE:
                raise Unread("a memory that begins as None")
            return []
        kind = _kind(value)
        if shape[0] is np.ndarray:
            cells = self.cells(value) if kind == "array" else None
            if cells is None or cells.kind != "f" or cells.shape != shape[2]:
                raise Unread("a memory that is an array of floats after one sample and something else after another")
            kinds.extend(shape[1])
            return cells.at.ravel().tolist()
        if kind != {tuple: "tuple", list: "list", dict: "dict"}[shape[0]] or len(value.thing[1]) != len(shape[1]):
            raise Unread("a memory of one shape after one sample and of another after the next")
        items = value.thing[1]
        if shape[0] is dict:
            if tuple(items) != shape[2]:
                raise Unread("a memory with other names after a sample")
            items = items.values()
        return [place for item, part in zip(items, shape[1]) for place in self.remembered(item, part, kinds)]

    # ---- Places --------------------------------------------------------------------------
    def __getattr__(self, name):
        for key, held in vars(grids.Grids).items():
            if key not in vars(_Reader) and not key.startswith("__"):
                setattr(_Reader, key, held)
        return object.__getattribute__(self, name)

    def is_array(self, value):
        return _kind(value) in ("array", "states")

    def written_state(self, path):
        """A State is given another number here: an array that was read of it holds the one before."""
        if path in self.gridded and "copy" not in self.mixed:
            raise _Again("copy")

    def constant(self, value):
        # A Python whole number must not lose a digit on its way into the evaluator.
        if type(value) is int and abs(value) >= 2**53:
            raise Unread("a whole number outside the exact range of the evaluator")
        # By its bits: a number that is none keeps its sign.
        return self.result.place("constant", struct.pack("<d", float(value)))

    def number(self, value):
        """The place of ``value``, which is a place already or a number known now."""
        if value.place is not None:
            return value.place
        if value.known is not None and type(value.known) in (int, float, bool):
            return self.constant(value.known)
        if _kind(value) == "input":
            # A plain number that the component holds, read as the code runs.
            self.first.setdefault(value.thing[1], "read")
            return self.result.place("number", value.thing[1])
        raise Unread("a value that is no number")

    def counted(self, *values):
        """Whether arithmetic with ``values`` is NumPy's: it is where one of them is one of NumPy's numbers."""
        for value in values:
            if not _is_number(value):
                raise Unread("a value that is no number")
            if _truth(value) is not False and value.numpy is not False:
                # NumPy adds two truth values as "or", and takes no difference of them.
                raise Unread("arithmetic with a truth value of NumPy")
        return any(value.numpy for value in values)

    # ---- Arithmetic with a State itself -------------------------------------------------------
    def of_state(self, value):
        """Whether ``value`` is a State of one number, or a formula of such States, as Python's arithmetic takes it."""
        kind = _kind(value)
        if kind == "formula":
            return True
        if kind != "state" or self.component is None:
            return False
        held = at(self.component, value.thing[1])
        return _is_state(held) and array_of(held) is None

    def formula(self, operation, *operands):
        """What arithmetic with a State itself gives: a State in Python, whose number is worked out where it is asked for.

        Its States are read there, as Python reads them; a number among the operands is the one it was here.
        """
        for item in operands:
            if not self.of_state(item) and (not _is_number(item) or self.is_array(item) or item.known is not None
                                            and type(item.known) not in (int, float, bool)):
                raise Unread("arithmetic of a State with something that is no number")
        # Python makes a State of each number here, which keeps what the number is now.
        operands = tuple(item if self.of_state(item) else self.settled(item) for item in operands)
        return _Value(thing=("formula", operation, operands, self.written), varies=True)

    def figured(self, value, seen=None):
        """The number of ``value``, a State or a formula of States, as Python works it out where it is asked for.

        Python takes each State and each number in it as a float. A formula that is part of the formula
        more than once, as ``r`` in ``r * r - a``, is worked out once: ``seen`` holds those of this
        asking, by their identity, so that formulas built on one another give code that grows as they do.
        """
        if seen is None:
            seen = {}
        found = seen.get(id(value))
        if found is not None:
            return found[1]
        kind = _kind(value)
        if kind == "state":
            path = value.thing[1]
            held = at(self.component, path)
            self.fact("unbounded", path, _unbounded(held))
            if not _unbounded(held):
                raise Unread("the value of a State with bounds, which are looked at each time")
            value = self.attribute(value, "value")
        if kind != "formula":
            if not _is_number(value) or self.is_array(value) or value.known is not None \
                    and type(value.known) not in (int, float, bool):
                raise Unread("arithmetic with a State and something that is no number")
            if value.known is not None:
                return _Value(known=float(value.known), named=value.named)
            return _Value(place=self.number(value), varies=value.varies)
        _, operation, operands, written = value.thing
        # A number that was given another value since the formula was made: read again with care.
        self.held([item for item in operands if _kind(item) not in ("state", "formula")], written)
        numbers = [self.figured(item, seen) for item in operands]
        if operation in ("-", "abs"):
            (number,) = numbers
            if number.known is not None:
                found = _Value(known=-number.known if operation == "-" else abs(number.known), named=number.named)
            else:
                place = self.result.temporary()
                self.stretch.add(ops.NEG if operation == "-" else ops.ABS, place, self.number(number))
                found = _Value(place=place, varies=number.varies)
        elif operation == "**":
            found = self.power(*numbers)
        else:
            found = self.operated(operation, *numbers)
        # The formula itself is kept with it, so that its identity is not given to another meanwhile.
        seen[id(value)] = (value, found)
        return found

    def given_equations(self, value):
        """``value``, which ``dynamics`` or ``balances`` gives back, with the number of each formula of States in it."""
        kind = _kind(value)
        if kind == "formula":
            return self.figured(value)
        if kind == "tuple":
            return _Value(thing=("tuple", tuple(self.given_equations(item) for item in value.thing[1])))
        if kind == "list":
            return _Value(thing=("list", [self.given_equations(item) for item in value.thing[1]]) + value.thing[2:])
        return value

    def with_states(self, *values):
        """Whether Python's arithmetic with ``values`` gives a formula of States: one is a State or a formula of them,
        and each of the others a number."""
        return any(self.of_state(value) for value in values) and all(
            self.of_state(value) or _is_number(value) and not self.is_array(value)
            and (value.known is None or type(value.known) in (int, float, bool)) for value in values)

    def valued(self, value):
        """``value``, or what its ``value`` gives where it is a State of one number or a formula of such States."""
        if _kind(value) == "formula":
            return self.figured(value)
        if _kind(value) == "state" and self.of_state(value):
            return self.attribute(value, "value")
        return value

    def moved(self, value):
        """``value`` in a place of its own, which keeps the number when what it was read from is given another."""
        kept = self.result.temporary()
        self.stretch.add(ops.MOV, kept, self.number(value))
        if value.place in self.points:
            self.points[kept] = self.points[value.place]
        return _like(kept, (value,), value.varies)

    def mingled(self, *values):
        """Note that a place now holds one of ``values``, of which one may be an array without axes."""
        self.lost = self.lost or any(value.place in self.points for value in values)

    def live(self, value):
        """Whether ``value`` is read where a State or a plain number lies, and so follows what that is given."""
        if _kind(value) == "input":
            return True
        if value.place is not None:
            return value.place in self.item_homes \
                or self.result.places[value.place][0] in ("state", "number", "item", "element")
        items = _items(value)
        return items is not None and any(self.live(item) for item in items)

    def held(self, values, written):
        """Python has ``values`` as the numbers they were; stop where one of them was given another since ``written``.

        A method that is called between the two can do that: ``self.k + self.bump()``.
        The method is then read again with every number read into a place of its own.
        """
        if self.written != written and any(self.live(value) for value in values):
            raise _Careful

    def together(self, nodes):
        """The values of ``nodes``, each as it was when Python worked it out."""
        values = []
        for node in nodes:
            written = self.written
            value = self.expression(node)
            self.held(values, written)
            values.append(value)
        return values

    def settled(self, value):
        """``value`` with the numbers that a row of values holds kept in places of their own.

        A row that is given a name holds the numbers that there were: what its
        names and States are given later does not change it.
        """
        kind = _kind(value)
        if kind == "tuple":
            return _Value(thing=("tuple", tuple(self.settled(item) for item in value.thing[1])))
        if kind in ("list", "dict", "states"):
            # The numbers in it were settled as it was made, or put into it.
            return value
        if kind == "row":
            # A list that the model holds, and that the code does not change: the name stands for
            # that list, as in Python, and its numbers are read where they lie.
            return value
        if kind == "array":
            return self.shared(value)
        if kind == "zipped":
            raise Unread("what gives its items once, kept for later")
        if value.place in self.points:
            self.points[value.place].add(object())
        if (value.place is not None and value.place in self.homes.values()) or self.live(value):
            return self.moved(value)
        return value

    def shared(self, value):
        """``value``, an array that something else may hold from here on."""
        box = value.thing[1]
        if box.name is not None:
            # The name that keeps it may be given another array.
            box.closed = "an array under two names"
            return self.array(arrays.copied(self, self.cells(value)), closed=box.closed)
        box.taken = True
        return value

    def floats(self, *values):
        """Note that the States that ``values`` were read from are taken to hold floats, and no truth values."""
        for value in values:
            self.result.floats.update(value.origin)

    def fact(self, kind, name, value):
        """Keep what was found on the component: the reading is good for the components of which it is true."""
        key = (kind, name, id(value))
        if key not in self._facts:
            self._facts.add(key)
            self.result.facts.append((kind, name, _ref(value)))

    def assume(self, kind, name, held, module=None):
        """Keep what a name of a file stood for: the reading is good while it still does."""
        self.result.assumes.append((kind, self.module if module is None else module, name, _ref(held)))

    def mark(self, index):
        """Where a jump lies that is told later how far it goes."""
        return (self.stretch, len(self.stretch.parts), index)

    def land(self, mark, column):
        """Let the jump at ``mark`` go to here."""
        stretch, parts, index = mark
        if stretch is not self.stretch or len(stretch.parts) != parts:
            # The operations of a loop are written once for each item: no jump goes over them.
            raise Unread("a loop on one way only")
        stretch.set(index, column, len(stretch) - index - 1)

    # ---- Statements ----------------------------------------------------------------------
    def body(self, statements):
        for statement in statements:
            if self.stopped:
                # Python never reaches what follows a return or a raise.
                return
            try:
                self.statement(statement)
            except _Stop:
                self.stopped = True
            except (KeyError, IndexError, ValueError, ArithmeticError) as error:
                if self.trying:
                    self.raising(type(error))
                raise

    def statement(self, node):
        kind = type(node)
        if kind is ast.Expr:
            if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                return
            if type(node.value) is ast.Call:
                self.expression(node.value)
                return
            raise Unread("an expression that stands alone")
        if kind is ast.Pass:
            return
        if kind is ast.Assign:
            if said.text_given(node) and self.component is not None and said.says(self.component):
                owner = self.names.get(node.targets[0].value.id)
                if owner is not None and owner.thing is _SELF:
                    # What a component says is heard in Python when the solve ends.
                    return
            value = self.expression(node.value)
            if len(node.targets) > 1:
                value = self.held_apart(value)
            for target in node.targets:
                self.assign(target, value)
            return
        if kind is ast.AnnAssign:
            if node.value is None:
                return
            return self.assign(node.target, self.expression(node.value))
        if kind is ast.AugAssign:
            self.picked = None
            current = self.expression(node.target)
            # ``r[[0, 2]] += x``: a copy of those numbers is changed, and put back.
            picked = _kind(current) == "array" and self.picked is current.thing[1]
            written = self.written
            given = self.expression(node.value)
            self.held([current], written)
            if _kind(current) == "list" and type(node.op) is ast.Add:
                return self.change(current, "extend", [given])
            if _kind(current) == "list":
                raise Unread("a list that is changed where it lies")
            if _kind(current) == "array":
                value = self.power(current, given) if type(node.op) is ast.Pow \
                    else self.operated(node.op, current, given)
                if type(node.target) is ast.Attribute:
                    return self.assign(node.target, value)
                if picked:
                    if value.thing[2].shape != current.thing[2].shape or value.thing[1].kind != current.thing[1].kind:
                        raise Unread("an array that is changed to another shape or kind of number")
                    return self.assign(node.target, value)
                self.changed_where_it_lies(current, value)
                return
            pointed = self.points.get(current.place) if current.numpy is not False else None
            if pointed is not None and (len(pointed) > 1 or self.repeats) or self.lost and current.numpy is not False:
                raise Unread("a change of an array without axes, which something else may hold")
            operation = _BINARY.get(type(node.op))
            if (operation is not None or type(node.op) is ast.Pow) and self.with_states(current, given):
                # A State has no arithmetic in place: Python makes a formula, as it does for ``current op given``.
                value = self.formula(node.op if operation is not None else "**", current, given)
            elif type(node.op) is ast.Pow:
                value = self.power(current, given)
            elif operation is None:
                raise Unread("this kind of assignment")
            else:
                value = self.binary(operation, current, given)
            return self.assign(node.target, value if pointed is None else self.point(value))
        if kind is ast.If:
            return self.branch(node)
        if kind is ast.For:
            return self.loop(node)
        if kind is ast.Return:
            return self.give_back(node)
        if kind in (ast.Break, ast.Continue):
            if len(self.rounds) <= self.began or self.loops > self.rounds[-1][2]:
                raise Unread("a break or a continue in a loop over the lists that inputs hold")
            # To the end of the loop, or of this pass of it.
            mark = self.mark(self.stretch.add(ops.JMP, 0))
            if self.rounds[-1][3]:
                mark = (mark, self.standing())
            self.rounds[-1][0 if kind is ast.Break else 1].append(mark)
            self.way_left()
            self.stopped = True
            return
        if kind is ast.Raise:
            if self.trying:
                # Inside a ``try``: what it raises decides which of its handlers goes on.
                self.raising(self.raised_kind(node))
            # The evaluation ends with an error, as where the code that is made for a model gets here.
            self.stretch.add(ops.FAIL, ops.ERROR)
            self.stopped = True
            return
        if kind is ast.Try:
            return self.attempt(node)
        if kind in (ast.Import, ast.ImportFrom):
            return self.imports(node)
        raise Unread(f"a statement of the kind {kind.__name__}")

    def raised_kind(self, node):
        """The class of what a ``raise`` inside a ``try`` raises, where reading knows it."""
        if node.exc is None or node.cause is not None:
            raise Unread("a raise inside a try that raises again or names a cause")
        target = node.exc.func if type(node.exc) is ast.Call else node.exc
        kind = self.exception_class(target)
        if kind is None or not issubclass(kind, Exception):
            raise Unread("a raise inside a try of something that reading cannot tell")
        return kind

    def exception_class(self, node):
        """The class of errors that ``node`` names, a name of Python's or of the model's own; else None."""
        if type(node) not in (ast.Name, ast.Attribute):
            return None
        if type(node) is ast.Name and node.id not in self.names and node.id not in self.closure \
                and node.id not in self.globals:
            held = getattr(builtins, node.id, None)
            if isinstance(held, type) and issubclass(held, BaseException):
                self.assume("builtin", node.id, held)
                return held
            return None
        try:
            found = self.expression(node)
        except Unread:
            return None
        return found.thing if isinstance(found.thing, type) and issubclass(found.thing, BaseException) else None

    def caught(self, handler):
        """The classes that ``handler`` catches, where reading knows them."""
        if handler.type is None:
            return (BaseException,)
        names = handler.type.elts if type(handler.type) is ast.Tuple else [handler.type]
        found = []
        for name in names:
            kind = self.exception_class(name)
            if kind is None:
                raise Unread("an except of something that reading cannot tell")
            found.append(kind)
        if handler.name is not None and any(type(item) is ast.Name and item.id == handler.name
                                            for item in ast.walk(ast.Module(body=handler.body, type_ignores=[]))):
            raise Unread("an except whose error is named and read")
        return tuple(found)

    def reached(self):
        """Where the statement being read lies, for ``raising``: what decides whether Python gets here."""
        return (self.depth, self.loops, self.sometimes + sum(self.called), self.lazy,
                tuple(way.parted for way in self.ways))

    def raising(self, kind):
        """Raise ``_Raised(kind)`` where Python raises it whenever it gets to the ``try`` around it.

        Where a test, a way left before, ``and``, ``or``, a loop or a generator lies between
        the two, only the run of the model can tell whether Python raises it.
        """
        depth, loops, sometimes, lazy, parted = self.attempts[-1]
        now = self.reached()
        if now[:4] != (depth, loops, sometimes, lazy) or now[4][:len(parted)] != parted or any(now[4][len(parted):]):
            raise Unread("a try whose body raises on some ways only")
        raise _Raised(kind)

    def attempt(self, node):
        """``try``: where reading knows that the body raises, the handler that catches it; else the body.

        The handler of an error that only the run of the model can raise, as a division
        by a number that may be zero, is left to Python.
        """
        handlers = [(self.caught(handler), handler) for handler in node.handlers]
        where = (self.depth, self.loops, self.sometimes, self.lazy, len(self.ways),
                 tuple(way.parted for way in self.ways))
        start, parts = len(self.stretch), len(self.stretch.parts)
        raised = None
        self.trying += 1
        self.attempts.append(self.reached())
        try:
            self.then_finally(node.body, () if handlers or node.orelse else node.finalbody)
        except _Raised as error:
            raised = error.kind
        except (KeyError, IndexError, ValueError, ArithmeticError) as error:
            # A number or an item that reading knows, of which Python raises the same.
            raised = type(error)
        finally:
            self.trying -= 1
            self.attempts.pop()
        if raised is None:
            if handlers and self.may_raise(start, parts, [kinds for kinds, _ in handlers]):
                raise Unread("a try whose handler the run of the model may reach")
            if handlers or node.orelse:
                self.then_finally(node.orelse, node.finalbody)
            return
        now = (self.depth, self.loops, self.sometimes, self.lazy, len(self.ways),
               tuple(way.parted for way in self.ways))
        if now != where:
            raise Unread("a try whose body raises on some ways only")
        handler = next((handler for kinds, handler in handlers if issubclass(raised, kinds)), None)
        if handler is None:
            # The error goes on, after the finally: to a try around this one, or to the end of the evaluation.
            self.stopped = False
            self.then_finally((), node.finalbody)
            if self.trying:
                self.raising(raised)
            if not self.stopped:
                self.stretch.add(ops.FAIL, ops.ERROR)
                self.stopped = True
            return
        # The body stopped there, and the handler goes on.
        self.stopped = False
        self.then_finally(handler.body, node.finalbody)

    def then_finally(self, statements, final):
        """``statements``, and then ``final``, which runs before the way out that ends them."""
        if not final:
            return self.body(statements)
        last = statements[-1] if statements else None
        leaves = type(last) in (ast.Return, ast.Break, ast.Continue)
        if leaves:
            given = {name.id for item in final for name in ast.walk(item)
                     if type(name) is ast.Name and type(name.ctx) is ast.Store}
            value = getattr(last, "value", None)
            if value is not None and not (type(value) is ast.Constant or type(value) is ast.Name
                                          and value.id not in given):
                raise Unread("a return of something that a finally may change")
        try:
            self.body(statements[:-1] if leaves else statements)
        except (_Raised, KeyError, IndexError, ValueError, ArithmeticError):
            # An error that goes on to a try around this one: the finally runs first.
            self.stopped = False
            self.body(final)
            raise
        if self.stopped:
            raise Unread("a way out of a try that has a finally")
        self.body(final)
        if leaves and not self.stopped:
            self.statement(last)

    def may_raise(self, start, parts, caught):
        """Whether an operation that was written since ``start`` can raise what one of ``caught`` catches."""
        if len(self.stretch.parts) != parts:
            return True
        places = self.result.places
        for op, a, b, c, d in self.stretch._rows[start:]:
            if op in (ops.DIV, ops.MOD) and not (op == ops.MOD and d & 2):
                divisor = places[c] if c < len(places) else None
                if divisor is not None and divisor[0] == "constant" and struct.unpack("<d", divisor[1])[0] != 0.0:
                    continue
                kinds = (ZeroDivisionError,)
            elif op == ops.POW:
                kinds = (ZeroDivisionError, ValueError, OverflowError)
            elif op in (ops.ROOT, ops.MATH):
                kinds = (ValueError, OverflowError)
            elif op == ops.FAIL:
                kinds = {ops.ZERO_DIVISION: (ZeroDivisionError,), ops.VALUE_ERROR: (ValueError,),
                         ops.OVERFLOW_ERROR: (OverflowError,), ops.INDEX_ERROR: (IndexError,),
                         ops.PYTHON: ()}.get(a, (Exception,))
            elif op in (ops.FETCH, ops.PUT):
                kinds = (IndexError,)
            elif op in (ops.OUTSIDE, ops.CALL, ops.SPECIAL, ops.SOLVE):
                kinds = (Exception,)
            else:
                continue
            if any(issubclass(kind, handled) for kind in kinds for handled in caught):
                return True
        return False

    def imports(self, node):
        """``import`` inside a function: the names stand for what the modules hold, which are loaded already."""
        if self.depth > self.base:
            raise Unread("an import on one way only")
        for item in node.names:
            if type(node) is ast.Import:
                # ``import a.b`` gives the name ``a``; ``import a.b as c`` gives ``a.b`` the name ``c``.
                wanted = item.name if item.asname else item.name.split(".")[0]
                held = sys.modules.get(wanted)
                if held is None:
                    raise Unread(f"an import of {wanted}, which is not loaded")
                self.result.assumes.append(("loaded", wanted, None, _ref(held)))
                name = item.asname or wanted
            else:
                module = sys.modules.get(node.module) if not node.level else None
                held = getattr(module, item.name, _MISSING) if module is not None else _MISSING
                if held is _MISSING:
                    raise Unread(f"an import from {node.module}, which is not loaded or does not hold {item.name}")
                self.result.assumes.append(("loaded", node.module, None, _ref(module)))
                self.result.assumes.append(("attribute", _ref(module), item.name, _ref(held)))
                name = item.asname or item.name
            self.unsure.discard(name)
            self.names[name] = self.of_module(held, name)

    def of_module(self, held, name):
        """What stands for ``held``, which a module holds under ``name``."""
        if type(held) in (int, float):
            return _Value(known=held, named=True)
        if isinstance(held, (types.ModuleType, types.BuiltinFunctionType, types.FunctionType, np.ufunc, type)) \
                or held is np.r_ or _is_numpys(held) and grids.is_function(held):
            return _Value(thing=held)
        if type(held) is tuple or isinstance(held, enum.Enum):
            return self.kept(held)
        raise Unread(f"the name {name}, which is no number, module or function")

    def give_back(self, node):
        """``return``: the one way out of a function, or one of several."""
        if self.loops > self.level:
            raise Unread("a return inside a loop")
        if self.dynamics and not self.outer:
            self.equations = self.function
        value = _Value(thing=_NONE) if node.value is None else self.expression(node.value)
        if self.dynamics and not self.outer:
            # Python asks for the number of each formula of States among the equations as soon as they are given.
            value = self.given_equations(value)
        self.equations = None
        self.stopped = True
        self.ends.append(set(self.sure))
        if self.depth == self.base and not self.exits and not self.pending():
            self.returned = value
            return
        self.leave(value)
        self.way_left()

    def pending(self):
        """Whether some way left a pass of a loop that this function goes through: what follows it is still read."""
        return any(around[0] or around[1] for around in self.rounds[self.began:])

    def way_left(self):
        """Note that a way was left here: what follows is not run on every way through the loop or function."""
        if self.ways:
            self.ways[-1].parted += 1

    def standing(self):
        return dict(self.names), set(self.unsure), set(self.sure)

    def here(self):
        """Where a list or a dictionary is made: see ``always``."""
        return self.depth, self.loops, len(self.ways), tuple(way.parted if way.loop else None for way in self.ways)

    def always(self, made):
        """Whether what is read now is run whenever what was read at ``made`` was, and as often."""
        depth, loops, count, parted = made
        return depth == self.depth and loops == self.loops \
            and all(before is None or way.parted == before for way, before in zip(self.ways, parted)) \
            and not any(way.parted for way in self.ways[count:])

    def repeated(self, made):
        """Whether what is read now is run many times for one time that what was read at ``made`` is."""
        return self.loops != made[1] or any(way.repeats for way in self.ways[made[2]:])

    def leave(self, value):
        """Put what a function gives back on one of its ways where every way puts it, and go to its end."""
        if self.commands and not self.inlined and not _is_number(value) and value.thing is not _NONE:
            # The commands for the numbers of a StateArray: a list on one way and an array on another are the same.
            parts = value.thing[1] if self.remembers and _kind(value) == "tuple" else (value,)
            if not _is_number(parts[0]) and parts[0].thing is not _NONE:
                command = self.array(self.command_cells(parts[0]), fresh=False, varies=True)
                value = _Value(thing=("tuple", (command,) + tuple(parts[1:]))) if self.remembers else command
        texts = self.texts_in(value)
        if texts is not None and (self.outs is None or self.outs[0] == ("texts",)):
            # One of several texts: where it lies is which of them it is.
            if self.outs is None:
                self.outs = [("texts",), [self.result.temporary()], [[]], []]
            options = self.outs[3]
            options.extend(text for text in texts if text not in options)
            home = self.outs[1][0]
            self.stretch.add(ops.MOV, home, self.index_of(value, options))
            self.outs[2][0].append(_Value(place=home, varies=True))
            if self.depth > self.base or self.pending():
                self.exits.append(self.mark(self.stretch.add(ops.JMP, 0)))
            return
        shape, parts = self.shape(value)
        if self.outs is None:
            self.outs = [shape, [self.result.temporary() for _ in parts], [[] for _ in parts]]
        elif self.outs[0] != shape:
            raise Unread("a function that gives back one thing on one way and another on the other")
        for home, part, found in zip(self.outs[1], parts, self.outs[2]):
            self.stretch.add(ops.MOV, home, self.number(part))
            found.append(part)
        if self.depth > self.base or self.pending():
            self.exits.append(self.mark(self.stretch.add(ops.JMP, 0)))

    def shape(self, value):
        """What ``value`` is made of, with each number left open, and the numbers in their order."""
        if value.thing is _NONE:
            return ("none",), []
        if _is_number(value):
            self.mingled(value)
            return ("number",), [value]
        if _kind(value) == "array":
            cells = self.cells(value)
            value.thing[1].closed = value.thing[1].closed or "an array that is one of several"
            return ("array", cells.shape, cells.kind), [self.single(cells.view(place), value.thing[1].varies)
                                                        for place in cells.at.flat]
        if _kind(value) == "states":
            return ("states", value.thing[1], value.thing[2].shape, value.thing[2].tobytes()), []
        items = _items(value)
        if items is not None:
            shapes, numbers = ["tuple" if not self.law or _kind(value) == "tuple" else "list"], []
            for item in items:
                shape, found = self.shape(item)
                shapes.append(shape)
                numbers.extend(found)
            return tuple(shapes), numbers
        if _kind(value) == "dict":
            shapes, numbers = ["dict"], []
            for key, item in value.thing[1].items():
                shape, found = self.shape(item)
                shapes.append((key, shape))
                numbers.extend(found)
            return tuple(shapes), numbers
        if _kind(value) in ("state", "text", "member"):
            return value.thing, []
        raise Unread("a function that gives back something that is no number on one way only")

    def shaped(self, shape, places, found):
        """The value of ``shape`` whose numbers lie at ``places``, which are used up from the front."""
        if shape == ("none",):
            return _Value(thing=_NONE)
        if shape == ("number",):
            given = found.pop(0)
            return _like(places.pop(0), given, all(_varies(part) for part in given))
        if shape[0] == "array":
            count = math.prod(shape[1])
            at, given = np.array(places[:count], dtype=np.int64).reshape(shape[1]), found[:count]
            del places[:count], found[:count]
            return self.array(arrays.Cells(at, shape[2]), fresh=False, closed="an array that is one of several",
                              varies=any(part.varies for parts in given for part in parts))
        if shape[0] == "states":
            return _Value(thing=("states", shape[1], np.frombuffer(shape[3], dtype=np.int64).reshape(shape[2])))
        if shape[0] == "tuple":
            return _Value(thing=("tuple", tuple(self.shaped(item, places, found) for item in shape[1:])))
        if shape[0] == "list":
            return self.new_list([self.shaped(item, places, found) for item in shape[1:]])
        if shape[0] == "dict":
            return self.new_dict({key: self.shaped(item, places, found) for key, item in shape[1:]})
        return _Value(thing=shape)

    def finish(self):
        """What the function that was read gives back, with every way out brought to here.

        ``_Stop`` where every way through it ends the evaluation with an error.
        """
        if not self.stopped:
            self.ends.append(set(self.sure))
        if self.ends:
            # Where the ways out of the function meet again, a number is given if every one of them gave it.
            self.sure = set.intersection(*self.ends)
        if not self.exits and self.outs is None:
            if self.returned is not None:
                return self.returned
            if self.stopped:
                raise _Stop
            return _Value(thing=_NONE)
        if not self.stopped:
            # The end is reached without a return on some way: Python gives None there.
            self.leave(_Value(thing=_NONE))
        for mark in self.exits:
            self.land(mark, 1)
        if self.outs[0] == ("texts",):
            options = tuple(self.outs[3])
            if len(options) == 1:
                return self.kept(options[0])
            return self.one_of_texts(_Value(place=self.outs[1][0], varies=True), options)
        shape, places, found = self.outs[:3]
        return self.shaped(shape, list(places), [list(given) for given in found])

    def texts_in(self, value, depth=0):
        """The texts that ``value`` is one of, where it is a text or one of several; None else."""
        value = self.resolved(value)
        if _kind(value) == "text":
            return [value.thing[1]]
        if _kind(value) == "choice" and depth < _DEEP:
            first, second = self.texts_in(value.thing[2], depth + 1), self.texts_in(value.thing[3], depth + 1)
            if first is not None and second is not None:
                return first + [text for text in second if text not in first]
        return None

    def bind(self, name, value):
        """Give the local name the value, in a place of its own that it keeps on every way through the code."""
        self.unsure.discard(name)
        if value.thing is not None and _kind(value) != "input":
            if self.repeats and (self.names.get(name) is not None or _kind(value) == "array"):
                raise Unread(f"{name}, which stands for something that is no number and is given a value in a loop")
            if _kind(value) == "array":
                return self.bind_array(name, value)
            self.names[name] = self.settled(value)
            return
        if value.known is not None and type(value.known) is not bool and not value.named \
                and self.depth == self.base and name in self.once:
            # A number that the code names, under a name of its own: it is that number wherever it is read.
            self.names[name] = value
            return
        home = self.homes.get(name)
        if home is None:
            home = self.homes[name] = self.result.temporary()
        source = self.number(value)
        if source != home:
            self.stretch.add(ops.MOV, home, source)
            pointed = self.points.get(value.place)
            if pointed is not None or home in self.points:
                pointed = set() if pointed is None else pointed
                if home in self.points and self.depth > self.base:
                    # Another way through the code left another one there.
                    pointed |= self.points[home] | {object()}
                pointed.add(home)
                self.points[home] = pointed
        self.names[name] = _like(home, (value,), _varies(value))

    def held_apart(self, value):
        """``value`` with each number that giving one of several targets could change kept in a place of its own."""
        if _kind(value) == "tuple":
            return _Value(thing=("tuple", tuple(self.held_apart(item) for item in value.thing[1])))
        if _kind(value) == "array":
            return self.shared(value)
        if value.place is None and _kind(value) != "input":
            return value
        place = self.number(value)
        if place in self.homes.values() or place in self.item_homes \
                or self.result.places[place][0] in ("state", "number"):
            return self.moved(value)
        return value

    def assign(self, target, value):
        kind = type(target)
        if kind is ast.Name:
            return self.bind(target.id, value)
        if kind in (ast.Tuple, ast.List):
            if _kind(self.resolved(value)) == "choice" and not any(type(item) is ast.Starred for item in target.elts):
                # One of several rows: each name is one of their items, which the same test chooses.
                value = self.resolved(value)
                count = len(target.elts)

                def part(index):
                    def ask(side):
                        items = _items(self.row(side))
                        if items is None or len(items) != count:
                            raise Unread("several names given something other than as many values")
                        return items[index]
                    return self.over_each([value], ask)
                parts = [part(index) for index in range(count)]
                for item, found in zip(target.elts, parts):
                    self.assign(item, found)
                return
            # Python works every value out before it gives the first: ``a, b = b, a``.
            for item, part in zip(*self.matched(target, _items(self.row(value)))):
                self.assign(item, part)
            return
        if kind is ast.Subscript:
            owner = self.expression(target.value)
            if self.is_array(owner):
                return self.put_part(owner, self.selection(target.slice), value)
            if any(type(part) is ast.Slice for part in ast.walk(target.slice)):
                raise Unread("a slice of something other than an array that is given values")
            return self.put(owner, self.expression(target.slice), value)
        if kind is ast.Attribute:
            owner = self.expression(target.value)
            if _kind(owner) == "states" and target.attr == "value":
                return self.give_states(owner.thing, value)
            if _kind(owner) == "state" and target.attr == "value":
                name = owner.thing[1]
                held = at(self.component, name)
                if self.is_array(value) or _is_state(held) and array_of(held) is not None:
                    if not self.is_array(value) or not _is_state(held):
                        raise Unread("a State that holds a number and is given an array, or the other way about")
                    return self.give_array(name, held, self.states_value(value) if _kind(value) == "states" else value)
                if _holds_row(held):
                    raise Unread("a State that holds a list, a tuple or a dictionary and is given a number")
                self.written_state(name)
                if _kind(self.resolved(value)) in ("choice", "text"):
                    raise Unread("a State that is given a text, or one of several")
                self.counted(value)
                # A State holds a truth value as one, and any other number as a float.
                truth = _truth(value)
                if truth is None:
                    # Python would make the State hold the one or the other, with the way that the code took.
                    raise Unread(f"{target.attr}, which is given a truth value on one way and a number on another")
                if name in self.result.writes and truth != (name in self.result.truths):
                    raise Unread(f"{target.attr}, which is given a truth value in one place and a number in another")
                if truth:
                    self.result.truths.add(name)
                self.stretch.add(ops.MOV, self.result.place("state", name), self.number(value))
                self.written += 1
                self.gave = True
                if self.first.setdefault(name, "given") == "read":
                    # What it read there is what its last evaluation left.
                    self.result.lagged.add(name)
                if name not in self.result.writes:
                    self.result.writes.append(name)
                return
            name = None
            if owner.thing is _SELF:
                name = self.own_name(target.attr)
            elif _kind(owner) == "state" and not _is_state(at(self.component, owner.thing[1])):
                name = _join(owner.thing[1], target.attr)
            if name is not None:
                held = at(self.component, name)
                self.fact("kind", name, type(held))
                if type(held) not in (float, np.float64):
                    raise Unread(f"{target.attr}, which is given a value and holds no plain number")
                numpy = self.counted(value)
                if _whole(value) is not False:
                    # Python would make it hold a whole number or a truth value from here on.
                    raise Unread(f"{target.attr}, a plain number that is given a whole number or a truth value")
                if value.numpy is None or (name in self.result.gives and numpy != (name in self.result.numpy)):
                    # Python would make it hold the one or the other, with the way that the code took.
                    raise Unread(f"{target.attr}, a plain number that is one of NumPy's on one way and not on another")
                if numpy:
                    self.result.numpy.add(name)
                self.floats(value)
                self.sure.add(name)
                self.written += 1
                self.stretch.add(ops.MOV, self.result.place("number", name), self.number(value))
                if self.first.setdefault(name, "given") == "read":
                    self.result.lagged.add(name)
                if name in self.result.fixed:
                    raise Unread("a power whose exponent is a number that the component gives a value")
                if name not in self.result.gives:
                    self.result.gives.append(name)
                return
        raise Unread("a value given to something other than a name, a number of the component or the value of a State")

    def matched(self, target, items):
        """The names of ``target`` with a value for each of them; one with a star takes those that are left."""
        stars = [index for index, item in enumerate(target.elts) if type(item) is ast.Starred]
        count = len(target.elts)
        if items is None or len(stars) > 1 or (len(items) < count - 1 if stars else len(items) != count):
            raise Unread("several names given something other than as many values")
        items = [self.held_apart(part) for part in items]
        if not stars:
            return target.elts, items
        first, last = stars[0], len(items) - (count - stars[0] - 1)
        names = [item.value if type(item) is ast.Starred else item for item in target.elts]
        return names, items[:first] + [self.new_list(items[first:last])] + items[last:]

    def listed(self, node):
        """The name of the input whose ``.value`` ``node`` is, or None."""
        if type(node) is ast.Attribute and node.attr == "value":
            owner = self.expression(node.value)
            if _kind(owner) == "state":
                flat = _flat(at(self.component, owner.thing[1]))
                self.fact("flat", owner.thing[1], flat)
                return owner.thing[1] if flat else None
        return None

    # ---- Loops that are written out, and what they go through --------------------------------
    def row(self, value):
        """``value``, or the list, tuple or dictionary that it holds where it is a State that holds one."""
        if _kind(value) == "state" and _holds_row(at(self.component, value.thing[1])):
            return self.attribute(value, "value")
        if self.is_array(value):
            if value.thing[2].ndim and len(value.thing[2]) > _ROUNDS:
                raise Unread(f"a loop over more than {_ROUNDS} items")
            return _Value(thing=("tuple", self.elements(value)))
        return value

    def through(self, node):
        """The values that a loop over what ``node`` gives goes through: a ``_Row``."""
        value = self.row(self.expression(node))
        kind = _kind(value)
        if kind == "zipped" and type(node) is not ast.Call:
            raise Unread("what gives its items once, gone through under a name")
        items = self.gone_through(value)
        if items is None:
            raise Unread("a loop over something that the code does not name item by item")
        if len(items) > _ROUNDS:
            raise Unread(f"a loop over more than {_ROUNDS} items")
        return items

    def gone_through(self, value):
        """The items of ``value`` as a loop asks for them, or None: see ``_Row``."""
        kind = _kind(value)
        if kind == "zipped":
            return value.thing[1] if isinstance(value.thing[1], _Row) else _Row(value.thing[1])
        if kind == "dict":
            return _Row(self.names_in(value), sources=(value.thing[1],))
        if kind == "list":
            held = value.thing[1]
            return _Row(held, lambda index: held[index], (held,))
        items = _items(value)
        return None if items is None else _Row(items)

    def names_in(self, value):
        """The keys of a dictionary, as values."""
        return tuple(self.kept(key) for key in value.thing[1])

    def passes(self, node, items):
        """``for``: the operations of a pass, once for each of ``items``."""
        gone = items.sources
        self.rounds.append([[], [], self.loops, True])
        way = _Way(loop=True)
        self.ways.append(way)
        self.going.extend(gone)
        decided = self.decided
        try:
            for index in range(len(items)):
                self.pass_with(node.target, items.now(index))
                self.body(node.body)
                continues = self.rounds[-1][1]
                self.gather(continues)
                self.rounds[-1][1] = []
                self.decided = decided
                if len(self.stretch) > _LONG:
                    raise Unread(f"loops that come to more than {_LONG} operations")
                if self.stopped:
                    break
                if not self.rounds[-1][0]:
                    # Every way that went on is here again.
                    way.parted = 0
        finally:
            del self.going[len(self.going) - len(gone):]
            self.ways.pop()
            breaks = self.rounds.pop()[0]
        if node.orelse and not self.stopped:
            # A ``break`` or a ``continue`` in it is one of the loop around. The ways that ``break`` took go past it.
            self.depth += bool(breaks)
            self.body(node.orelse)
            self.depth -= bool(breaks)
        self.gather(breaks)
        self.decided = decided

    def gather(self, left):
        """Let every way that was ``left`` before go on from here, beside the one that comes to here by itself."""
        for mark, standing in left:
            self.land(mark, 1)
            if self.stopped:
                self.names, self.unsure, self.sure = standing
                self.stopped = False
            else:
                self.meet(standing)

    def pass_with(self, target, item):
        """Give the names that a loop counts with what they are in this pass."""
        if _kind(item) == "tuple":
            item = self.settled(item)
        if type(target) is ast.Name and target.id in self.counters:
            # Nothing else gives it a value: it is that number, or that thing, wherever it is read.
            self.unsure.discard(target.id)
            self.names[target.id] = self.shared(item) if _kind(item) == "array" \
                else self.moved(item) if self.live(item) and _items(item) is None else item
            return
        if type(target) in (ast.Tuple, ast.List):
            for part, given in zip(*self.matched(target, _items(self.row(item)))):
                self.pass_with(part, given)
            return
        self.assign(target, item)

    def comprehend(self, generators, give):
        """Go through the loops of a comprehension, and call ``give`` for each item that they keep."""
        if not generators:
            return give()
        first, rest = generators[0], generators[1:]
        if first.is_async:
            raise Unread("a loop that waits")
        for item in self.through(first.iter):
            self.pass_with(first.target, item)
            tests = [self.truth(test) for test in first.ifs]
            if any(test.known is None for test in tests):
                raise Unread("a comprehension that leaves items out as the model runs")
            if all(test.known for test in tests):
                self.comprehend(rest, give)
            if len(self.stretch) > _LONG:
                raise Unread(f"loops that come to more than {_LONG} operations")

    def comprehension(self, node, give):
        """Read a comprehension; ``give`` is called where each of its items is worked out, with the names it has there.

        The names that it goes through its loops with are its own: what the
        function around it has under them stays as it is.
        """
        own = {name.id for part in node.generators for name in ast.walk(part.target) if type(name) is ast.Name}
        names, unsure, counters = self.names, self.unsure, self.counters
        self.names = {name: held for name, held in names.items() if name not in own}
        self.unsure, self.counters = unsure - own, counters | own
        try:
            self.comprehend(node.generators, give)
        finally:
            self.names, self.unsure, self.counters = names, unsure, counters

    # ---- Lists and dictionaries --------------------------------------------------------------
    def new_list(self, items, node=None):
        """A list that the code makes: it can be added to, on the ways on which it is surely there."""
        items = [self.settled(item) for item in items]
        return self.at_home(_Value(thing=("list", items, self.here(), id(node))), range(len(items)))

    def new_dict(self, items, node=None):
        items = {key: self.settled(item) for key, item in items.items()}
        return self.at_home(_Value(thing=("dict", items, self.here(), id(node))), list(items))

    def at_home(self, value, keys):
        """``value`` with its numbers in places that they keep, where an earlier reading found that they need them."""
        _, items, _, node = value.thing
        if ("homes", node) in self.mixed:
            for key in keys:
                if _is_number(items[key]):
                    self.home_of(items, key, items[key])
        return value

    def home_of(self, items, key, value):
        """Put the number ``value`` into a place that the item ``key`` of ``items`` keeps from here on."""
        old = items.get(key) if type(items) is dict else items[key]
        home = old.place if old is not None and old.place in self.item_homes else self.result.temporary()
        self.item_homes.add(home)
        source = self.number(value)
        if source != home:
            self.stretch.add(ops.MOV, home, source)
        self.mingled(value)
        items[key] = _like(home, (value,), value.varies)
        self.written += 1

    def key_of(self, index):
        """The key or the number of an item that reading knows."""
        if index.known is not None:
            return index.known
        if _kind(index) == "text":
            return index.thing[1]
        if index.thing is _NONE:
            return None
        items = _items(index)
        if items is not None and _kind(index) == "tuple":
            return tuple(self.key_of(item) for item in items)
        raise Unread("an item whose number or name only the run of the model gives")

    def item(self, owner, index):
        """``owner[index]``."""
        if self.choice_in(index) is not None or _kind(self.resolved(owner)) == "choice":
            return self.over_each([owner, index], self.item)
        if _kind(owner) == "state":
            held = at(self.component, owner.thing[1])
            if is_states(held):
                # A ``StateArray`` that the component holds: its States are taken by their places.
                owner = self.group(owner.thing[1], held)
            elif _is_state(held) and array_of(held) is not None:
                # ``State.__getitem__``: an item of what the State holds now.
                owner = self.attribute(owner, "value")
        if self.is_array(owner):
            return self.part(owner, self.chosen(index))
        owner = self.row(owner)
        if self.known_of(index) is _MISSING and _kind(index) != "tuple":
            return self.listed_item(owner, index)
        kind, key = _kind(owner), self.key_of(index)
        if kind == "dict":
            if key not in owner.thing[1]:
                if self.trying and not self.lazy:
                    self.raising(KeyError)
                raise Unread(f"the item {key!r}, which a dictionary does not have")
            found = owner.thing[1][key]
        else:
            items = _items(owner)
            if items is None or type(key) is not int:
                raise Unread("an item of something other than values that the code names")
            found = items[key]
        return self.moved(found) if self.careful and found.place in self.item_homes else found

    def listed_item(self, owner, index):
        """``owner[index]`` by a number that the run of the model gives, of a list of floats that a State holds."""
        path = next((path for path, row in self.rows.items() if row is owner), None)
        items = _items(owner) if _kind(owner) == "row" else None
        if path is None or path[-1] != VALUE or not items or len(items) > _ROUNDS \
                or not all(_kind(item) == "input" and item.numpy is False for item in items) \
                or _whole(index) is not True or _truth(index) is not False:
            raise Unread("an item whose number or name only the run of the model gives")
        held = at(self.component, path[:-1])._value
        if not all(type(item) is float for item in held):
            raise Unread("an item whose number or name only the run of the model gives")
        number = self.table(("listed", path, (len(items),)))
        place = self.result.temporary()
        self.stretch.add(ops.FETCH, place, self.number(index), number)
        return _Value(place=place, numpy=False, truth=False, whole=False, varies=True)

    def put(self, owner, index, value):
        """``owner[index] = value``, for a list or a dictionary that the code made itself."""
        kind, key = _kind(owner), self.key_of(index)
        if kind not in ("list", "dict") or owner.thing[2] is None:
            raise Unread("an item given to something that the code did not make itself")
        _, items, made, node = owner.thing
        if kind == "dict" and key not in items and any(items is gone for gone in self.going):
            raise Unread("an item added to what a loop is going through")
        if kind == "list":
            if type(key) is not int or not -len(items) <= key < len(items):
                raise Unread("an item given to a list that does not have it")
            key %= len(items)
        old = items[key] if kind == "list" or key in items else None
        if old is not None and any(items is gone for gone in self.handed) \
                and (_whole(old), old.numpy, _truth(old)) != (_whole(value), value.numpy, _truth(value)):
            raise Unread("an item that is made another kind of number while the others are gone through")
        if self.always(made):
            if _is_number(value):
                if old is None or not _is_number(old):
                    items[key] = self.settled(value)
                    self.written += 1
                else:
                    self.home_of(items, key, value)
            else:
                items[key] = self.settled(value)
            return
        if old is None or not _is_number(old) or not _is_number(value):
            raise Unread("an item that a list or a dictionary has on some ways only")
        if old.place not in self.item_homes:
            # Read again, with a place for it from where the list or the dictionary is made.
            raise _Again(("homes", node))
        self.mingled(value)
        found = _like(old.place, (old, value), old.varies and value.varies)
        if self.repeated(made) and (found.numpy, found.truth, found.whole, found.varies) \
                != (old.numpy, old.truth, old.whole, old.varies):
            raise Unread("an item that a loop makes another kind of number")
        self.stretch.add(ops.MOV, old.place, self.number(value))
        items[key] = found
        self.written += 1

    def held_row(self, path, held):
        """What the list, tuple or dictionary ``held`` holds that lies at ``path``, and that no solve changes."""
        found = self.rows.get(path)
        if found is not None:
            return found
        if len(held) > _ROUNDS:
            raise Unread(f"a list of more than {_ROUNDS} items")
        if type(held) is dict and not all(_plain_key(key) for key in held):
            raise Unread("a dictionary whose keys are no names or numbers")
        self.fact("row", path, _signature(held))
        if type(held) is dict:
            items = {key: self.held_item(_join(path, _item(key)), item) for key, item in held.items()}
            found = _Value(thing=("dict", items, None, None))
        else:
            items = tuple(self.held_item(_join(path, _item(index)), item) for index, item in enumerate(held))
            found = _Value(thing=("tuple" if type(held) is tuple else "row", items))
        self.rows[path] = found
        return found

    def held_item(self, path, held):
        kind = type(held)
        if kind in (list, tuple, dict):
            return self.held_row(path, held)
        if held is None or kind in (bool, int, str):
            self.fact("is", path, held)
            return self.kept(held)
        self.fact("kind", path, kind)
        if kind in (float, np.float64):
            # Read as the code runs, as one that lies on the component itself.
            return _Value(thing=("input", path), numpy=kind is np.float64)
        if kind is np.ndarray:
            return self.held_array(path, held)
        if is_states(held):
            return self.group(path, held)
        if not getattr(kind, "_fullflow_state_like", False) and not _is_component(held):
            # A restore puts a copy of such an object into the row.
            raise Unread(f"a list or a dictionary that holds a {kind.__name__}")
        return _Value(thing=("state", path))

    def own_name(self, name):
        """``name`` as Python looks it up on an object: one that begins with two underscores belongs to the class."""
        if self.owner is not None and name.startswith("__") and not name.endswith("__"):
            return "_" + self.owner.lstrip("_") + name
        return name

    def branch(self, node):
        test = self.truth(node.test)
        fills = [self.fills_again(way) for way in (node.body, node.orelse)]
        if test.known is not None:
            # Decided by what the component is: Python takes this way at every evaluation.
            if fills[not test.known]:
                return self.to_python()
            return self.body(node.body if test.known else node.orelse)
        if ("keep", id(node)) in self.mixed and not self.lasting(test.place):
            test = self.moved(test)
        skip = self.mark(self.stretch.add(ops.JZ, test.place, 0))
        before, unsure, sure = self.standing()
        known, (root, sense) = self.decided, self.tests.get(test.place, (test.place, True))
        self.depth += 1
        self.decided = {**known, root: sense}
        self.body(node.body) if not fills[0] else self.to_python()
        taken, taken_stopped = (self.names, self.unsure, self.sure), self.stopped
        self.names, self.unsure, self.stopped, self.sure = dict(before), set(unsure), False, sure
        self.decided = {**known, root: not sense}
        if node.orelse:
            # A way that ended with a return has gone to the end of the function already.
            leave = None if taken_stopped else self.mark(self.stretch.add(ops.JMP, 0))
            self.land(skip, 2)
            self.body(node.orelse) if not fills[1] else self.to_python()
            if leave is not None:
                self.land(leave, 1)
        else:
            self.land(skip, 2)
        self.depth -= 1
        other_stopped = self.stopped
        self.stopped = taken_stopped and other_stopped
        if other_stopped:
            # What follows is reached on the other way only, with the names as that way left them.
            self.names, self.unsure, self.sure = taken
            self.decided = {**known, root: sense}
        elif not taken_stopped:
            self.decided = known
            self.meet(taken, test, node)

    def fills_again(self, statements):
        """Whether a way gives the component another array, or something else that it keeps for the next evaluation."""
        found = False
        for statement in statements:
            for target in getattr(statement, "targets", ()):
                if type(target) is ast.Attribute and type(target.value) is ast.Name \
                        and self.names.get(target.value.id) is not None \
                        and self.names[target.value.id].thing is _SELF:
                    held = self.component.__dict__.get(self.own_name(target.attr), _MISSING)
                    if type(held) in (np.ndarray, tuple, list, dict, type(None)):
                        self.fact("type", self.own_name(target.attr), type(held))
                        found = True
        return found

    def to_python(self):
        """Python does the evaluation that comes to here, and what was kept is looked at once more after it."""
        self.stretch.add(ops.FAIL, ops.PYTHON)
        self.stopped = True

    def lasting(self, place):
        """Whether ``place`` is one that is given a number once."""
        return self.result.places[place][0] == "temporary" and place not in self.homes.values() \
            and place not in self.item_homes and not any(place in homes for homes in self.outer)

    def meet(self, taken, test=None, node=None):
        """Go on with the names as they are where this way meets the one that left them as ``taken`` says.

        ``test`` is something on that way and nothing on this one, where one
        test tells them apart.
        """
        names, unsure, sure = taken
        self.sure = self.sure & sure
        self.unsure = unsure | self.unsure
        merged = {}
        for name in {**names, **self.names}:
            first, second = names.get(name), self.names.get(name)
            if first is None or second is None:
                # Python stops where it is read on the way that gave it nothing.
                merged[name] = first if first is not None else second
                self.unsure.add(name)
            elif first is second:
                merged[name] = first
            elif first.place is not None and first.place == second.place:
                # A name keeps one place on every way, so what either way gave it is found there.
                varies = first.varies and second.varies
                if test is not None and test.varies:
                    varies = first.varies or second.varies
                merged[name] = _like(first.place, (first, second), varies)
            elif name in self.unsure:
                merged[name] = first
            elif _kind(first) == "array" and _kind(second) == "array" and not self.alike(first, second):
                hint = ("array", id(self.function), name)
                if hint in self.mixed or first.thing[2].shape != second.thing[2].shape \
                        or first.thing[1].kind != second.thing[1].kind:
                    raise Unread(f"{name}, an array of one shape on one way and of another on the other")
                raise _Again(hint)
            else:
                merged[name] = self.one_of(first, second, test, node)
        self.names = merged

    def one_of(self, first, second, test, node):
        """What is ``first`` where ``test`` is something and ``second`` where it is nothing."""
        if self.alike(first, second):
            return first
        if test is None:
            return _Value(thing=("mixed",))
        if not self.lasting(test.place):
            # Read again, with what the test gave kept in a place of its own.
            if ("keep", id(node)) in self.mixed:
                return _Value(thing=("mixed",))
            raise _Again(("keep", id(node)))
        return _Value(thing=("choice", test.place, first, second))

    def alike(self, first, second):
        """Whether two values are the same number that the code names, or stand for the same thing."""
        if first is second:
            return True
        if first.known is not None:
            return type(first.known) is type(second.known) and self.constant(first.known) == self.constant(second.known)
        if first.place is not None or second.place is not None or type(first.thing) is not type(second.thing):
            return False
        if first.thing is second.thing:
            return True
        if _kind(first) in ("array", "states") and _kind(first) == _kind(second):
            same = first.thing[1] is second.thing[1] if _kind(first) == "array" else first.thing[1] == second.thing[1]
            return same and np.array_equal(first.thing[2], second.thing[2])
        return _kind(first) in ("state", "text", "member") and first.thing == second.thing

    def resolved(self, value):
        """``value``, or the one of two that it is on the way that is being read."""
        while _kind(value) == "choice" and value.thing[1] in self.decided:
            value = value.thing[2 if self.decided[value.thing[1]] else 3]
        return value

    def counted_loop(self, node, numbers):
        """``for i in range(...)`` with whole numbers that reading knows: the passes stay a loop.

        The operations of one pass are written once, and a count takes them as
        often as Python does. What a pass gives a name is what the next one finds
        there, so every name that the loop gives a value keeps a place of its own
        from before the first pass.
        """
        self.looped = True
        start, stop, step = numbers
        passes = len(range(start, stop, step))
        if any(abs(value) >= 2**53 for value in (start, stop, step, start + passes * step)):
            raise Unread("a loop with whole numbers outside the exact range of the evaluator")
        if type(node.target) is not ast.Name:
            raise Unread("a loop that counts with something other than one name")
        if not passes:
            # Python takes no pass, and gives the name that counts no value.
            return
        given = {item.id for part in node.body for item in ast.walk(part)
                 if type(item) is ast.Name and type(item.ctx) is not ast.Load}
        given.discard(node.target.id)
        for name in sorted(given):
            found = self.names.get(name)
            if found is None or name in self.unsure:
                continue
            if name in self.counters:
                # What it is where a pass begins, the pass before it decides.
                self.unsure.add(name)
                continue
            if not _is_number(found):
                raise Unread(f"{name}, which stands for something that is no number and is given a value in a loop")
            # In a place of its own, as a number that the run of the model gives: a later pass finds another there.
            home = self.homes.get(name)
            if home is None:
                home = self.homes[name] = self.result.temporary()
            source = self.number(found)
            if source != home:
                self.stretch.add(ops.MOV, home, source)
            self.names[name] = _Value(place=home, numpy=found.numpy, truth=_truth(found),
                                      whole=self.entering(node, name, found), origin=found.origin)
        before = dict(self.names)
        count, counts = self.result.temporary(), self.result.temporary()
        self.stretch.add(ops.MOV, count, self.constant(start))
        top = self.stretch.add(ops.MOV, counts, count)
        begun = self.mark(top)
        self.unsure.discard(node.target.id)
        self.names[node.target.id] = _Value(place=counts, whole=True)
        self.rounds.append([[], [], self.loops, False])
        self.ways.append(_Way(repeats=True))
        self.depth += 1
        self.repeats += 1
        sure, unsure, decided = set(self.sure), set(self.unsure), self.decided
        self.body(node.body)
        self.depth -= 1
        self.repeats -= 1
        self.decided = decided
        self.ways.pop()
        breaks, continues, _, _ = self.rounds.pop()
        self.stopped = False
        for mark in continues:
            self.land(mark, 1)
        self.stretch.add(ops.ADD, count, count, self.constant(step))
        again = self.result.temporary()
        self.stretch.add(ops.LT if step > 0 else ops.GT, again, count, self.constant(stop))
        back = self.stretch.add(ops.JNZ, again, 0)
        if begun[0] is not self.stretch or len(self.stretch.parts) != begun[1]:
            # The operations of a loop over lists are written once for each item: no jump goes back over them.
            raise Unread("a loop over the lists that inputs hold inside a loop that counts")
        self.stretch.set(back, 2, top - back - 1)
        for mark in breaks:
            self.land(mark, 1)
        if breaks or continues:
            # A pass that was left early gave no value to what follows where it left.
            self.sure = sure
            self.unsure = unsure | {name for name in self.names if name not in before}
        for name in given | {node.target.id}:
            found, old = self.names.get(name), before.get(name)
            if found is None or found.place is None:
                continue
            if old is not None:
                self.same_kind(node, name, old, found)
            self.names[name] = _Value(place=found.place, numpy=found.numpy, truth=found.truth, whole=found.whole,
                                      origin=found.origin)

    def entering(self, node, name, found):
        """Whether ``name`` is a whole number where a pass of the loop ``node`` begins."""
        # None for one that an earlier reading found whole in one pass and a float in another.
        return None if (id(node), name) in self.mixed else _whole(found)

    def same_kind(self, node, name, old, found):
        """A pass of a loop was read with what ``name`` was before the loop: the passes may not make it another."""
        if found.numpy != old.numpy or found.truth != old.truth:
            raise Unread(f"{name}, which a loop makes another kind of number")
        if _whole(old) is not None and _whole(found) != _whole(old):
            # Read once more, with the name as a number that is whole in one pass and a float in another.
            raise _Again((id(node), name))
        # A State whose value it takes in a pass is one it may hold at the start of the next.
        self.result.floats.update(origin for origin in found.origin if origin not in old.origin)

    def loop(self, node):
        """``for a, b in zip(self.x.value, self.y.value)``: once for each State of the lists the inputs hold."""
        iterated = node.iter
        if node.orelse and not self.written_out:
            self.looped = True
            raise Unread("a loop with an else")
        if type(iterated) is ast.Call and type(iterated.func) is ast.Name and iterated.func.id == "range" \
                and "range" not in self.names and "range" not in self.globals and not iterated.keywords \
                and 1 <= len(iterated.args) <= 3 and not self.written_out and type(node.target) is ast.Name:
            numbers = [self.expression(item).known for item in iterated.args]
            if all(type(number) is int for number in numbers):
                self.assume("builtin", "range", builtins.range)
                numbers = ([0] + numbers if len(numbers) == 1 else numbers) + ([1] if len(numbers) < 3 else [])
                if numbers[2] == 0:
                    raise Unread("a loop that counts in steps of nothing")
                return self.counted_loop(node, numbers)
        if type(iterated) is ast.Call and type(iterated.func) is ast.Name and iterated.func.id == "zip" \
                and "zip" not in self.names and not iterated.keywords:
            sources = iterated.args
            targets = node.target.elts if type(node.target) is ast.Tuple else ()
        else:
            sources, targets = [iterated], [node.target]
        lists = []
        if not self.written_out and len(targets) == len(sources) and all(type(item) is ast.Name for item in targets):
            lists = [self.listed(source) for source in sources]
        if not lists or None in lists:
            return self.passes(node, self.through(iterated))
        self.looped = True
        self.result.lists.update(lists)
        outer, inner = self.stretch, Stretch()
        # What a pass gives a name is what the next pass finds in it: reading the passes once
        # cannot tell whether such a number is one that the run of the model gives.
        given = {item.id for part in node.body for item in ast.walk(part)
                 if type(item) is ast.Name and type(item.ctx) is not ast.Load}
        for name in given:
            found = self.names.get(name)
            if name in self.counters:
                self.unsure.add(name)
            elif found is not None and found.place is not None:
                self.names[name] = _Value(place=found.place, numpy=found.numpy, truth=found.truth,
                                          whole=self.entering(node, name, found), origin=found.origin,
                                          varies=found.varies and name not in given)
        before, unsure = dict(self.names), set(self.unsure)
        items = []
        for target in targets:
            place = self.result.place("item", self.result.items)
            self.result.items += 1
            items.append(place)
            self.names[target.id] = _Value(thing=("item", place, lists[len(items) - 1]))
            self.unsure.discard(target.id)
        # A name keeps its place, so each pass goes on from what the last one left in it.
        self.stretch = inner
        self.depth += 1
        self.loops += 1
        self.repeats += 1
        self.ways.append(_Way(repeats=True))
        sure, decided = set(self.sure), self.decided
        self.body(node.body)
        self.sure, self.decided = sure, decided
        self.ways.pop()
        self.repeats -= 1
        self.loops -= 1
        self.depth -= 1
        # A pass that ends with an error ends the evaluation; where the lists are empty there is no pass.
        self.stopped = False
        inner.close()
        self.stretch = outer
        outer.loop(Loop(tuple(lists), tuple(items), inner))
        # Where the lists are empty no pass is made: a name that the loop first gave a value has
        # none then, and one that had a value keeps it. The name of an item stands for nothing after it.
        self.unsure |= unsure
        self.unsure.update(name for name in self.names if name not in before)
        self.unsure.update(target.id for target in targets)
        for name, found in list(self.names.items()):
            old = before.get(name)
            if old is None or found is old:
                continue
            if found.place is None:
                self.unsure.add(name)
                continue
            self.same_kind(node, name, old, found)
            if found.varies and not old.varies:
                self.names[name] = _Value(place=found.place, numpy=found.numpy, truth=found.truth, whole=found.whole,
                                          origin=found.origin)

    # ---- Expressions ---------------------------------------------------------------------
    def expression(self, node):
        try:
            if type(node) not in _MAKES:
                return self.resolved(self.worked_out(node))
            # An array that is made here is known by where the code makes it.
            around, self.site = self.site, (id(self.function), node.lineno, node.col_offset, node.end_lineno,
                                            node.end_col_offset, type(node))
            try:
                return self.resolved(self.worked_out(node))
            finally:
                self.site = around
        except (KeyError, IndexError, ValueError, ArithmeticError) as error:
            # A number or an item that reading knows, of which Python raises the same, here.
            if self.trying:
                self.raising(type(error))
            raise

    def worked_out(self, node):
        kind = type(node)
        if kind is ast.Constant:
            if type(node.value) in (int, float, bool):
                return _Value(known=node.value)
            if node.value is None:
                return _Value(thing=_NONE)
            if type(node.value) is str:
                return _Value(thing=("text", node.value))
            raise Unread("a constant that is no number")
        if kind is ast.Name:
            return self.name(node.id)
        if kind is ast.Attribute:
            return self.attribute(self.expression(node.value), node.attr)
        if kind in (ast.Tuple, ast.List):
            if any(type(item) is ast.Starred for item in node.elts):
                raise Unread("a star among values")
            items = self.together(node.elts)
            if kind is ast.Tuple:
                return _Value(thing=("tuple", tuple(items)))
            return self.new_list(items, node)
        if kind is ast.Dict:
            if None in node.keys:
                raise Unread("a dictionary with the items of another")
            values = self.together([part for pair in zip(node.keys, node.values) for part in pair])
            return self.new_dict({self.key_of(key): value for key, value in zip(values[::2], values[1::2])}, node)
        if kind is ast.ListComp:
            items = []
            self.comprehension(node, lambda: items.append(self.settled(self.expression(node.elt))))
            return self.new_list(items, node)
        if kind is ast.DictComp:
            items = {}

            def give():
                key, value = self.together([node.key, node.value])
                items[self.key_of(key)] = self.settled(value)

            self.comprehension(node, give)
            return self.new_dict(items, node)
        if kind is ast.GeneratorExp:
            # Its items are worked out where it stands: what is done with them follows at once.
            items = []
            # Python works them out one by one, as they are asked for: an error that one of them would
            # raise is raised only where it is asked for, which a try cannot tell here.
            self.lazy += 1
            self.comprehension(node, lambda: items.append(self.settled(self.expression(node.elt))))
            self.lazy -= 1
            return _Value(thing=("zipped", tuple(items)))
        if kind is ast.Subscript:
            if any(type(part) is ast.Slice for part in ast.walk(node.slice)):
                owner = self.expression(node.value)
                if self.is_array(owner):
                    return self.part(owner, self.selection(node.slice))
                rows, chosen = self.row(owner), self.selection(node.slice)
                if _items(rows) is None or len(chosen) != 1:
                    raise Unread("a slice of something other than values that the code names")
                rows, items = _kind(rows), _items(rows)[chosen[0]]
                return _Value(thing=("tuple", items)) if rows == "tuple" else self.new_list(items, node)
            owner, index = self.together([node.value, node.slice])
            if owner.thing is np.r_:
                items = _items(index) if _kind(index) == "tuple" else (index,)
                return self.numpy_call(np.hstack, [_Value(thing=("tuple", items))], {})
            return self.item(owner, index)
        if kind is ast.UnaryOp:
            if type(node.op) is ast.Not:
                return self.truth(node)
            operand = self.expression(node.operand)
            if _kind(operand) == "array":
                known = self.known_of(operand)
                if known is not _MISSING:
                    return self.from_known(-known if type(node.op) is ast.USub else ~known
                                           if type(node.op) is ast.Invert else +known)
                if type(node.op) is ast.UAdd:
                    return self.worked(arrays.copied, operand)
                if type(node.op) is ast.Invert and operand.thing[1].kind != "b":
                    raise Unread("this operation of one value")
                return self.worked(arrays.negative if type(node.op) is ast.USub else arrays.turned, operand)
            if type(node.op) is ast.USub and self.with_states(operand):
                return self.formula("-", operand)
            if type(node.op) is ast.USub:
                if operand.known is not None:
                    return _Value(known=-operand.known, named=operand.named)
                numpy = self.counted(operand)
                whole = _whole(operand)
                if whole is None:
                    raise Unread("the sign of a number that is whole on one way and a float on another")
                self.floats(operand)
                place = self.result.temporary()
                self.stretch.add(ops.NEG, place, self.number(operand))
                if whole:
                    # Python has no negative zero among whole numbers.
                    self.stretch.add(ops.ADD, place, place, self.constant(0.0))
                return _Value(place=place, varies=_varies(operand), numpy=numpy, whole=whole)
            if type(node.op) is ast.UAdd:
                self.counted(operand)
                return operand
            raise Unread("this operation of one value")
        if kind is ast.BinOp:
            left, right = self.together([node.left, node.right])
            if self.choice_in(left) is not None or self.choice_in(right) is not None:
                return self.over_each([left, right], lambda one, other: self.power(one, other)
                                      if type(node.op) is ast.Pow else self.operated(node.op, one, other))
            if type(node.op) is ast.Pow:
                return self.power(left, right)
            return self.operated(node.op, left, right)
        if kind is ast.Compare:
            return self.compare(node)
        if kind is ast.BoolOp:
            return self.either(node)
        if kind is ast.IfExp:
            test = self.truth(node.test)
            if test.known is not None:
                return self.expression(node.body if test.known else node.orelse)
            return self.whichever(node, test)
        if kind is ast.Call:
            return self.call(node)
        if kind is ast.JoinedStr:
            return self.joined_text(node)
        raise Unread(f"an expression of the kind {kind.__name__}")

    def joined_text(self, node):
        """An f-string of values that reading knows, for each of them where one is one of several."""
        parts = []
        for part in node.values:
            if type(part) is ast.Constant:
                parts.append(part.value)
                continue
            if part.format_spec is not None and not all(type(item) is ast.Constant for item in part.format_spec.values):
                raise Unread("an f-string with a format that is worked out")
            spec = "".join(item.value for item in part.format_spec.values) if part.format_spec is not None else ""
            parts.append((self.expression(part.value), part.conversion, spec))
        given = [part[0] for part in parts if type(part) is tuple]

        def text(*values):
            values, pieces = list(values), []
            for part in parts:
                if type(part) is str:
                    pieces.append(part)
                    continue
                value = values.pop(0)
                held = self.known_of(value)
                if held is _MISSING or not (held is None or type(held) in (str, int, float, bool)):
                    raise Unread("an f-string of something that reading cannot know")
                held = {115: str, 114: repr, 97: ascii}.get(part[1], lambda item: item)(held)
                pieces.append(format(held, part[2]))
            return self.kept("".join(pieces))
        return self.over_each(given, text)

    def operated(self, operator, left, right):
        """``left operator right`` for every operator but the power."""
        if _kind(left) == "text" and _kind(right) == "text" and type(operator) is ast.Add:
            return self.kept(left.thing[1] + right.thing[1])
        if type(operator) in _BINARY and self.with_states(left, right):
            return self.formula(operator, left, right)
        if self.equations is self.function:
            # Arithmetic with States gives a formula, whose number is asked for as soon as the equations are given.
            left, right = (self.attribute(side, "value") if _kind(side) in ("state", "states")
                           else self.figured(side) if _kind(side) == "formula" else side for side in (left, right))
        operation = _BINARY.get(type(operator))
        if type(operator) in (ast.Mod, ast.FloorDiv) and not self.is_array(left) and not self.is_array(right):
            return self.divided(type(operator) is ast.FloorDiv, left, right)
        if operation is None:
            if self.is_array(left) or self.is_array(right):
                if "states" in (_kind(left), _kind(right)):
                    raise Unread("arithmetic with a StateArray, which gives a formula")
                if type(operator) is ast.MatMult:
                    first, second = self.known_of(left), self.known_of(right)
                    if first is not _MISSING and second is not _MISSING:
                        return self.from_known(first @ second)
                    return self.worked(arrays.matmul, left, right)
                if type(operator) in (ast.BitAnd, ast.BitOr):
                    return self.worked(lambda to, a, b: arrays.both(to, a, b, type(operator) is ast.BitOr), left, right)
            raise Unread(f"the operation {type(operator).__name__}")
        return self.binary(operation, left, right)

    def whichever(self, node, test):
        """``a if test else b`` where the run of the model decides."""
        if ("keep", id(node)) in self.mixed and not self.lasting(test.place):
            test = self.moved(test)
        skip = self.mark(self.stretch.add(ops.JZ, test.place, 0))
        self.sometimes += 1
        sure, known, (root, sense) = set(self.sure), self.decided, self.tests.get(test.place, (test.place, True))
        self.decided = {**known, root: sense}
        first = self.expression(node.body)
        if first.thing is _RAISED:
            # Python goes on only where the test fails.
            leave = self.mark(self.stretch.add(ops.JMP, 0))
            self.land(skip, 2)
            self.decided = {**known, root: not sense}
            second = self.expression(node.orelse)
            self.decided = known
            self.sometimes -= 1
            self.sure = sure
            self.land(leave, 1)
            return second
        shape = parts = None
        if not self.apart(first):
            # What either way gives lies in the same places: one number, or as many as a row of them holds.
            shape, parts = self.shape(first)
        places = [self.result.temporary() for _ in parts or ()]
        for place, part in zip(places, parts or ()):
            self.stretch.add(ops.MOV, place, self.number(part))
        leave = self.mark(self.stretch.add(ops.JMP, 0))
        self.land(skip, 2)
        self.decided = {**known, root: not sense}
        second = self.expression(node.orelse)
        self.decided = known
        self.sometimes -= 1
        # What a function that is called on one way gives a number is not given on the other.
        self.sure = sure
        if second.thing is _RAISED:
            # Python goes on only where the test holds.
            self.land(leave, 1)
            return first
        other, others = (None, None) if self.apart(second) else self.shape(second)
        if other != shape or shape is None:
            # One thing on one way and another on the other: which it is, the test says wherever that is asked.
            if shape is not None and first.known is None:
                first = self.shaped(shape, places, [[part] for part in parts])
            second = self.settled(second)
            self.land(leave, 1)
            return self.one_of(first, second, test, node)
        self.mingled(*others)
        for place, part in zip(places, others):
            self.stretch.add(ops.MOV, place, self.number(part))
        self.land(leave, 1)
        if shape != ("number",):
            return self.shaped(shape, places, [list(pair) for pair in zip(parts, others)])
        a, b = _varies(first), _varies(second)
        return _like(places[0], (first, second), (a and b) or (test.varies and (a or b)))

    def apart(self, value):
        """Whether ``value`` is something other than numbers and None, alone or in a row."""
        if value.thing is _NONE or _is_number(value) or self.is_array(value):
            return False
        items = _items(value) if _kind(value) == "tuple" else None
        return items is None or any(self.apart(item) for item in items)

    def name(self, name):
        found = self.names.get(name)
        if found is not None:
            if name in self.unsure:
                raise Unread(f"{name}, which has a value on some ways only")
            if _kind(found) == "mixed":
                raise Unread(f"{name} is one thing on one way and another on the other")
            return found
        if name in self.locals:
            raise Unread(f"{name}, which is read before it has a value")
        if self.holds is not None and not self.inlined and name in self.holds:
            # An object of the model that the script names: read as a component reads what it holds.
            return self.own(name)
        if name in self.closure:
            return self.of_cell(name)
        if name in self.globals:
            held = self.globals[name]
            if type(held) in (int, float):
                # Read when a component is given the code: a script may change it between solves.
                return _Value(place=self.result.place("global", name, self.module))
            if type(held) is np.ndarray and held.ndim and held.size <= _NUMBERS:
                # The numbers are taken as they are: they are looked at again before each solve.
                self.result.assumes.append(("numbers", self.module, name, held.copy()))
                found = self.known_array(held.copy())
                found.thing[1].closed = "an array of a file"
                return found
            if type(held) in (list, dict) and (frozen := _frozen(held)) is not None:
                # Gains and tables of a script: looked at again as well.
                self.result.assumes.append(("numbers", self.module, name, frozen))
                return self.of_file(held)
            self.assume("global", name, held)
            if held is None or type(held) in (bool, str):
                return self.kept(held)
            return self.of_module(held, name)
        if name in _BUILTINS:
            self.assume("builtin", name, getattr(builtins, name))
            return _Value(thing=getattr(builtins, name))
        raise Unread(f"the name {name}")

    def of_cell(self, name):
        """What a name of a function around this one stands for: taken as it is, and looked at again before each solve."""
        index, held = self.closure[name]
        if type(held) is np.ndarray and held.ndim and held.size <= _NUMBERS:
            self.result.assumes.append(("cell", weakref.ref(self.function), index, _Plain(held.copy())))
            found = self.known_array(held.copy())
            found.thing[1].closed = "an array of a function around this one"
            return found
        if type(held) in (list, dict) and (frozen := _frozen(held)) is not None:
            self.result.assumes.append(("cell", weakref.ref(self.function), index, _Plain(frozen)))
            return self.of_file(held)
        self.result.assumes.append(("cell", weakref.ref(self.function), index, _ref(held)))
        if held is None or type(held) in (bool, str):
            return self.kept(held)
        return self.of_module(held, name)

    def of_file(self, held):
        """What stands for a list or a dictionary that ``_frozen`` took as it is: the code reads it only."""
        if type(held) is dict:
            return _Value(thing=("dict", {key: self.of_file(item) for key, item in held.items()}, None, None))
        if type(held) in (list, tuple):
            return _Value(thing=("row" if type(held) is list else "tuple", tuple(map(self.of_file, held))))
        return self.kept(held)

    def kept(self, held):
        """What stands for ``held``, an object of Python's that the code or the component holds as it is."""
        if held is None:
            return _Value(thing=_NONE)
        if type(held) in (int, float, bool):
            return _Value(known=held)
        if type(held) is str:
            return _Value(thing=("text", held))
        if type(held) is tuple:
            return _Value(thing=("tuple", tuple(self.kept(item) for item in held)))
        if isinstance(held, enum.Enum):
            return _Value(thing=("member", held))
        raise Unread(f"a value of the kind {type(held).__name__}")

    def type_of(self, value):
        """The class of ``value``, as ``type`` gives it."""
        if self.equations is self.function:
            raise Unread("the kind of something among the equations")
        kind = _kind(value)
        if value.known is not None:
            return type(value.known)
        if value.thing is _NONE:
            return type(None)
        if kind in ("state", "input", "states"):
            return type(at(self.component, value.thing[1]))
        if kind == "array":
            return np.ndarray
        if kind in _TYPES:
            return _TYPES[kind]
        if value.place is not None and value.truth is False and _whole(value) is False and value.numpy is not None:
            self.floats(value)
            return np.float64 if value.numpy else float
        raise Unread("the class of something that reading cannot tell")

    def attribute(self, owner, name):
        if _kind(owner) == "choice":
            return self.over_each([owner], lambda side: self.attribute(side, name))
        if _kind(owner) == "text":
            if name not in _TEXT_METHODS:
                raise Unread(f"the method {name} of a text")
            return _Value(thing=("text method", owner.thing[1], name))
        if _kind(owner) == "member":
            if name not in ("name", "value"):
                raise Unread(f"{name} of a member of an Enum")
            return self.kept(getattr(owner.thing[1], name))
        thing = owner.thing
        if thing is _SELF:
            return self.own(self.own_name(name))
        kind = _kind(owner)
        if kind == "formula":
            if name not in ("value", "_numeric_value"):
                raise Unread(f"{name} of a formula of States")
            return self.figured(owner)
        if kind in ("array", "states"):
            return self.array_attribute(owner, name)
        if kind == "state":
            path = thing[1]
            if name == "value":
                held = at(self.component, path)
                if _is_state(held) and array_of(held) is not None:
                    return self.state_array(path, held)
                if _is_state(held) and held._expr is None and not held.is_assigned:
                    # Python stops here with an error: what comes after on this way is not reached.
                    self.fact("assigned", path, False)
                    self.stretch.add(ops.FAIL, ops.ERROR)
                    return _Value(place=self.constant(0.0), varies=True)
                if _holds_row(held):
                    return self.held_row(_join(path, VALUE), held._value)
                text = text_of(held)
                if text is not None:
                    self.fact("text", path, text)
                    return self.kept(text)
                options = chosen_options(held)
                if options is not None:
                    # One of several texts: the code reads which of them it is, a number that its function gives.
                    self.fact("chosen", path, options)
                    self.result.reads.add(path)
                    self.first.setdefault(path, "read")
                    if self.gave or self.loops or self.repeats:
                        self.result.late.add(path)
                    return self.one_of_texts(_Value(place=self.result.place("state", path), varies=True), options)
                self.result.reads.add(path)
                self.first.setdefault(path, "read")
                if self.gave or self.loops or self.repeats:
                    # In a loop, a pass may have given one before this is read again.
                    self.result.late.add(path)
                # What a function of another package gives may be one of NumPy's numbers.
                kind = output_kind(at(self.component, path))
                numpy = kind is np.float64
                if kind is not None:
                    self.fact("output", path, kind)
                found = _Value(place=self.result.place("state", path), varies=True, origin=(path,), numpy=numpy)
                return self.moved(found) if self.careful else found
            held = at(self.component, path)
            if not _is_state(held):
                found = getattr(held, "__dict__", {}).get(name, _MISSING)
                if found is _MISSING and not type(held).__name__ == "Lookup":
                    found = _defined(type(held), name)
                    if found is not _MISSING and _defined(type(held), "__getattr__") is _MISSING:
                        return self.of_class(owner, _join(path, name), found, name)
                return self.inside(_join(path, name), found, name)
            if name == "is_assigned":
                self.fact("assigned", path, bool(held.is_assigned))
                return _Value(known=bool(held.is_assigned))
            if name == "previous" and array_of(held) is not None:
                raise Unread("what an array was at the last step")
            if name == "previous":
                # What it was at the last step that was kept.
                place = self.result.temporary()
                self.stretch.add(ops.PAST, place, self.result.place("before", path))
                return _Value(place=place, varies=True, origin=(path,))
            if name == "_numeric_value" and array_of(held) is None:
                self.fact("unbounded", path, _unbounded(held))
                if not _unbounded(held):
                    raise Unread("the value of a State with bounds, which are looked at each time")
                found = self.attribute(owner, "value")
                if not _is_number(found):
                    raise Unread("numeric_value of something that is no number")
                return _Value(place=self.number(found), varies=found.varies, origin=found.origin)
            if name == "derivative":
                # Its rate, which stands where a State could.
                return _Value(thing=("state", _join(path, name)))
            raise Unread(f"{name} of an input")
        if kind == "item" and name == "value":
            self.result.late.add(thing[2])
            found = _Value(place=thing[1], varies=True, origin=(thing[2],))
            return self.moved(found) if self.careful else found
        if kind == "input":
            raise Unread(f"{name} of a number")
        if kind == "list" and name in ("append", "extend"):
            return _Value(thing=("change", name, owner))
        if kind == "dict" and name in ("items", "keys", "values", "get"):
            return _Value(thing=("ask", name, owner))
        if kind == "network" and name == "time":
            return _Value(thing=("time",))
        if kind == "time":
            if name == "value":
                return _Value(place=self.result.place("clock"), varies=True)
            if name == "previous":
                place = self.result.temporary()
                self.stretch.add(ops.PAST, place, self.result.place("clock before"))
                return _Value(place=place, varies=True)
        if isinstance(thing, types.ModuleType):
            held = getattr(thing, name, _MISSING)
            if type(held) is np.ndarray and held.ndim and held.size <= _NUMBERS:
                # The numbers of another file, taken as those of this one are.
                self.result.assumes.append(("held", _ref(thing), name, held.copy()))
                found = self.known_array(held.copy())
                found.thing[1].closed = "an array of a file"
                return found
            if type(held) in (list, dict) and (frozen := _frozen(held)) is not None:
                self.result.assumes.append(("held", _ref(thing), name, frozen))
                return self.of_file(held)
            if held is not _MISSING:
                self.result.assumes.append(("attribute", _ref(thing), name, _ref(held)))
                return self.of_module(held, f"{thing.__name__}.{name}")
        if isinstance(thing, type):
            # What a class holds for all of its objects: a function, or a number.
            held = _defined(thing, self.own_name(name))
            if type(held) is staticmethod:
                held = held.__func__
            if held is not _MISSING and type(getattr(thing, name, None)) is type(held):
                self.result.assumes.append(("attribute", _ref(thing), name, _ref(held)))
                return self.of_module(held, f"{thing.__name__}.{name}")
        raise Unread(f"the attribute {name}")

    def of_class(self, owner, path, found, name):
        """What the class of an object that the component holds gives it: a method, a property, or a number."""
        self.fact("class", path, found)
        if type(found) is types.FunctionType:
            return _Value(thing=("method", found, owner))
        if type(found) is staticmethod and type(found.__func__) is types.FunctionType:
            return _Value(thing=found.__func__)
        if type(found) is property and type(found.fget) is types.FunctionType:
            return self.inline(found.fget, [owner], {})
        if found is None or type(found) in (int, float, bool, str, tuple):
            return self.kept(found)
        raise Unread(f"{name} of an object, which its class holds")

    def inside(self, path, held, name):
        """What an object that the component holds, holds itself at ``path``."""
        kind = type(held)
        self.fact("kind", path, kind)
        if held is _MISSING:
            raise Unread(f"{name} of an input, which does not hold it as a State or a number")
        if kind in (float, np.float64):
            found = _Value(thing=("input", path), numpy=kind is np.float64)
            return self.moved(found) if self.careful else found
        if held is None or kind in (bool, int, str):
            self.fact("is", path, held)
            return self.kept(held)
        if kind in (list, tuple, dict):
            return self.held_row(path, held)
        if kind is np.ndarray:
            return self.held_array(path, held)
        if is_states(held):
            return self.group(path, held)
        return _Value(thing=("state", path))

    def own(self, name):
        """What the component holds under ``name``, as far as the code asks for it."""
        component = self.component
        if component is None:
            raise Unread(f"the attribute {name}")
        held = component.__dict__.get(name, _MISSING)
        if held is _MISSING:
            found = _defined(type(component), name)
            if type(found) is types.FunctionType:
                self.fact("method", name, found)
                return _Value(thing=("method", found))
            if type(found) is staticmethod and type(found.__func__) is types.FunctionType:
                self.fact("method", name, found)
                return _Value(thing=found.__func__)
            if type(found) is property and type(found.fget) is types.FunctionType:
                self.fact("method", name, found)
                return self.inline(found.fget, [_Value(thing=_SELF)], {})
            self.fact("is", name, found)
            if found is not None and type(found) not in (int, float, bool, str, tuple):
                raise Unread(f"{name}, which the component does not hold as a State or a number")
            # A number, a text or None that the class holds for all of its components.
            return self.kept(found)
        kind = type(held)
        if held is None or kind in (bool, int, str):
            self.fact("is", name, held)
            return self.kept(held)
        if kind in (list, tuple, dict):
            return self.held_row(name, held)
        if kind is np.ndarray:
            return self.held_array(name, held)
        if is_states(held):
            return self.group(name, held)
        self.fact("kind", name, kind)
        if kind in (float, np.float64):
            # The size of the step at hand is a number that the run of the model gives.
            found = _Value(thing=("input", name), varies=name == "_transient_dt", numpy=kind is np.float64)
            return self.moved(found) if self.careful else found
        if kind.__name__ == "Network" and name == "network":
            return _Value(thing=("network",))
        # A State, or what stands where one could: its value is asked for where the code is given to a component.
        return _Value(thing=("state", name))

    def binary(self, operation, left, right):
        if self.is_array(left) or self.is_array(right):
            first, second = self.known_of(left), self.known_of(right)
            if first is not _MISSING and second is not _MISSING and operation != ops.DIV:
                return self.from_known({ops.ADD: lambda: first + second, ops.SUB: lambda: first - second,
                                        ops.MUL: lambda: first * second}[operation]())
            return self.array_binary(operation, left, right)
        if left.known is not None and right.known is not None and type(left.known) is not bool \
                and type(right.known) is not bool:
            # Python works it out the same way when the file is read, or when the line runs.
            a, b = left.known, right.known
            if operation == ops.DIV and b == 0:
                # Python stops here with an error: what comes after on this way is not reached.
                self.stretch.add(ops.FAIL, ops.ZERO_DIVISION)
                return _Value(place=self.constant(0.0))
            return _Value(known={ops.ADD: a + b, ops.SUB: a - b, ops.MUL: a * b,
                                 ops.DIV: a / b if operation == ops.DIV else None}[operation],
                          named=left.named or right.named)
        if operation == ops.ADD and _items(left) is not None and _items(right) is not None \
                and (_kind(left) == "tuple") == (_kind(right) == "tuple"):
            # Two rows of values, one after the other.
            if _kind(left) == "tuple":
                return _Value(thing=("tuple", _items(left) + _items(right)))
            return self.new_list(_items(left) + _items(right))
        for row, count in ((left, right), (right, left)):
            if operation == ops.MUL and _items(row) is not None and type(count.known) is int \
                    and len(_items(row)) * count.known <= _ROUNDS:
                # A row of values, as many times.
                more = _items(row) * count.known
                return _Value(thing=("tuple", more)) if _kind(row) == "tuple" else self.new_list(more)
        numpy = self.counted(left, right)
        if numpy and operation == ops.DIV:
            # NumPy divides by zero without an error.
            operation = ops.NDIV
        kinds = (_whole(left), _whole(right))
        whole = True if kinds == (True, True) else None
        if False in kinds or operation in (ops.DIV, ops.NDIV):
            whole = False
        if operation not in (ops.DIV, ops.NDIV):
            # Whole numbers stay whole in Python: a State that is taken for a float here may hold no truth value.
            for value, other in ((left, right), (right, left)):
                if value.origin and (_whole(other) is not False or other.origin):
                    self.floats(value)
        if operation == ops.MUL and whole is None:
            raise Unread("a product of numbers that are whole on one way and floats on another")
        place = self.result.temporary()
        self.stretch.add(operation, place, self.number(left), self.number(right))
        if whole is not False:
            arrays.exact_whole(self, place)
            if operation == ops.MUL:
                # Python has no negative zero among whole numbers.
                self.stretch.add(ops.ADD, place, place, self.constant(0.0))
        return _Value(place=place, varies=_varies(left) or _varies(right), numpy=numpy, whole=whole)

    def divided(self, floored, left, right):
        """``left % right``, or ``left // right`` where ``floored``, of two numbers, as Python works them out."""
        if left.known is not None and right.known is not None and type(left.known) in (int, float) \
                and type(right.known) in (int, float):
            if right.known == 0:
                # Python stops here with an error: what comes after on this way is not reached.
                self.stretch.add(ops.FAIL, ops.ZERO_DIVISION)
                return _Value(place=self.constant(0.0))
            return _Value(known=left.known // right.known if floored else left.known % right.known,
                          named=left.named or right.named)
        numpy = self.counted(left, right)
        kinds = (_whole(left), _whole(right))
        whole = True if kinds == (True, True) else False if False in kinds else None
        if whole is None:
            # A whole number has no negative zero, and a float does.
            raise Unread("a remainder of numbers that are whole on one way and floats on another")
        for value, other in ((left, right), (right, left)):
            if value.origin and (_whole(other) is not False or other.origin):
                self.floats(value)
        place = self.result.temporary()
        self.stretch.add(ops.MOD, place, self.number(left), self.number(right), int(floored) | (2 if numpy else 0))
        if whole:
            # Python has no negative zero among whole numbers.
            self.stretch.add(ops.ADD, place, place, self.constant(0.0))
        return _Value(place=place, varies=_varies(left) or _varies(right), numpy=numpy, whole=whole)

    def power(self, base, exponent):
        """``base ** exponent``: the power of the C library, which Python takes too.

        An exponent of 1 that is known is the number itself. An exponent that the
        component or a module holds as a plain number is kept as a fact, and the
        code is read again for another.
        """
        if self.with_states(base, exponent):
            return self.formula("**", base, exponent)
        if self.equations is self.function:
            base, exponent = (self.figured(side) if _kind(side) == "formula" else side for side in (base, exponent))
        if self.is_array(base) or self.is_array(exponent):
            return self.array_power(base, exponent)
        numpy = self.counted(base, exponent)
        if (base.known is None or exponent.known is None) and _whole(base) is not False \
                and _whole(exponent) is not False:
            # Python keeps a power of whole numbers whole, or not, with the sign of the exponent:
            # also where the code names the base, as in ``2 ** i``.
            raise Unread("a power of whole numbers")
        self.floats(base, exponent)
        place = self.result.temporary()
        if exponent.place is not None and self.result.places[exponent.place][0] == "global":
            _, name, module = self.result.places[exponent.place]
            held = self.result.names_of(module)[name]
            self.assume("value", name, held, module)
            exponent = _Value(known=held)
        elif _kind(exponent) == "input" and not exponent.varies:
            held = at(self.component, exponent.thing[1])
            self.fact("is", exponent.thing[1], held)
            if exponent.thing[1] in self.result.gives:
                raise Unread("a power whose exponent is a number that the component gives a value")
            if exponent.thing[1] not in self.result.fixed:
                self.result.fixed.append(exponent.thing[1])
            exponent = _Value(known=held)
        if exponent.known is not None:
            if base.known is not None:
                # Python works it out the same way when the file is read, or when the line runs.
                if type(base.known) is bool or type(exponent.known) is bool:
                    raise Unread("a power of a truth value")
                known = base.known ** exponent.known
                if type(known) not in (int, float):
                    raise Unread("a power that is no real number")
                return _Value(known=known, named=base.named or exponent.named)
            return _Value(place=self.known_power(place, self.number(base), exponent.known, numpy),
                          varies=_varies(base), numpy=numpy)
        self.stretch.add(ops.NPOW if numpy else ops.POW, place, self.number(base), self.number(exponent))
        self.result.powers = True
        return _Value(place=place, varies=True, numpy=numpy)

    def known_power(self, place, base, exponent, numpy=False):
        """``base ** exponent`` for an exponent that the code names, as Python works it out."""
        if type(exponent) is bool:
            raise Unread("a truth value as an exponent")
        if exponent == 1:
            self.stretch.add(ops.MOV, place, base)
        else:
            # Python and NumPy take the power of the C library also for a square or a root, and it
            # can differ from ``x * x`` and from the root in the last digit.
            self.stretch.add(ops.NPOW if numpy else ops.POW, place, base, self.constant(exponent))
        return place

    def known_truth(self, value):
        """Whether ``value`` counts as true, where reading can tell; None where the run of the model decides."""
        if value.known is not None:
            return bool(value.known)
        if value.thing is _NONE:
            return False
        if _kind(value) == "text":
            return bool(value.thing[1])
        items = value.thing[1] if _kind(value) == "dict" else _items(value)
        if items is not None:
            return bool(items)
        if value.place is not None or _kind(value) == "input":
            return None
        raise Unread("the truth of something that is no number")

    def truth(self, node):
        """Read ``node`` as a test: a number that is nothing where the test fails, or what reading can tell."""
        if type(node) is ast.UnaryOp and type(node.op) is ast.Not:
            inner = self.truth(node.operand)
            if inner.known is not None:
                return _Value(known=not inner.known)
            return self.turned(inner)
        value = self.either(node, test=True) if type(node) is ast.BoolOp else self.valued(self.expression(node))
        if _kind(value) == "choice":
            return self.asked(value, self.known_truth)
        known = self.known_truth(value)
        if known is not None:
            return _Value(known=known)
        return _like(self.number(value), (value,), _varies(value))

    def turned(self, test):
        """``not test``, which knows of the test that it asks."""
        place = self.result.temporary()
        self.stretch.add(ops.NOT, place, test.place)
        root, sense = self.tests.get(test.place, (test.place, True))
        self.tests[place] = (root, not sense)
        return _Value(place=place, varies=test.varies, truth=True)

    def asked(self, value, ask):
        """What ``ask`` gives for something that is one of several things: known where it gives the same for all."""
        def answered(side):
            found = ask(side)
            if found is None:
                raise Unread("a question to one of two things that only the run of the model answers")
            return _Value(known=found)
        return self.over_each([value], answered)

    def choice_in(self, value, depth=0):
        """The test of the first of several things that ``value`` is or holds, on the way being read; None else."""
        value = self.resolved(value)
        kind = _kind(value)
        if kind == "choice":
            return value.thing[1]
        if kind in ("tuple", "list", "zipped") and depth < _DEEP:
            for item in (value.thing[1] if kind == "zipped" else _items(value)):
                found = self.choice_in(item, depth + 1)
                if found is not None:
                    return found
        return None

    def deep_resolved(self, value, depth=0):
        """``value``, with what it holds that is one of two things taken as it is on the way being read."""
        value = self.resolved(value)
        kind = _kind(value)
        if kind in ("tuple", "list", "zipped") and depth < _DEEP:
            items = [self.deep_resolved(item, depth + 1) for item in value.thing[1]]
            if any(new is not old for new, old in zip(items, value.thing[1])):
                if kind != "list":
                    return _Value(thing=(kind, tuple(items)))
                return _Value(thing=("list", items) + value.thing[2:])
        return value

    def over_each(self, values, ask):
        """What ``ask`` gives for ``values``, of which some are or hold one of several things: for each of them.

        Each is asked for on a way of its own, where the test that chooses
        between them is known. What the answers are, the test says wherever that
        is asked: a number, or again one of several things.
        """
        values = [self.deep_resolved(value) for value in values]
        for value in values:
            test = self.choice_in(value)
            if test is not None:
                break
        else:
            return ask(*values)
        root, sense = self.tests.get(test, (test, True))
        known, answers = self.decided, []
        for side in (True, False):
            self.decided = {**known, test: side, root: sense is side}
            start, parts = len(self.stretch), len(self.stretch.parts)
            try:
                answers.append(self.over_each(values, ask))
            finally:
                self.decided = known
            # The operations of every way are run on every way: none may stop the evaluation.
            if len(self.stretch.parts) != parts or any(row[0] in (ops.FAIL, ops.CALL, ops.PYSTEP)
                                                       for row in self.stretch._rows[start:]):
                raise Unread("something that may stop the evaluation, done for each of several things")
        return self.joined_ways(test, *answers)

    def joined_ways(self, test, one, other):
        """What is ``one`` where ``test`` is something and ``other`` where it is nothing."""
        if self.alike(one, other):
            return one
        if type(one.known) is bool and type(other.known) is bool:
            flag = _Value(place=test, varies=True, truth=True)
            if not one.known:
                return self.turned(flag)
            kept = self.moved(flag)
            self.tests[kept.place] = self.tests.get(test, (test, True))
            return kept
        if _is_number(one) and _is_number(other):
            place = self.result.temporary()
            self.stretch.add(ops.MOV, place, self.number(other))
            self.stretch.add(ops.PICK, place, test, self.number(one))
            return _like(place, (one, other), True)
        return _Value(thing=("choice", test, one, other))

    def one_of_texts(self, index, options):
        """One of ``options``: the one whose place among them ``index`` holds."""
        if self.careful:
            index = self.moved(index)
        value = self.kept(options[-1])
        for place, option in reversed(list(enumerate(options[:-1]))):
            test = self.result.temporary()
            self.stretch.add(ops.EQ, test, index.place, self.constant(place))
            value = _Value(thing=("choice", test, self.kept(option), value))
        return value

    def index_of(self, value, options):
        """The place of the number that says which of ``options`` ``value`` is."""
        value = self.resolved(value)
        if _kind(value) == "text":
            if value.thing[1] not in options:
                raise Unread("a function that gives back a text it does not name")
            return self.constant(options.index(value.thing[1]))
        if _kind(value) == "choice":
            _, test, first, second = value.thing
            one, other = self.index_of(first, options), self.index_of(second, options)
            if one == other:
                return one
            place = self.result.temporary()
            self.stretch.add(ops.MOV, place, other)
            self.stretch.add(ops.PICK, place, test, one)
            return place
        raise Unread("a function that gives back one of several texts, or something else")

    def compare(self, node):
        """``a < b``, and ``a < b < c``, which goes on only while each comparison holds."""
        left = self.expression(node.left)
        result, leaves, varies, numpy = None, [], False, False
        last = len(node.ops) - 1
        for index, (operation, item) in enumerate(zip(node.ops, node.comparators)):
            sure, written = set(self.sure), self.written
            if index:
                self.sometimes += 1
            try:
                right = self.expression(item)
            finally:
                if index:
                    self.sometimes -= 1
                    self.sure = sure
            if right.thing is _RAISED:
                if not index:
                    return right
                # Python goes on only where a comparison before this one failed.
                self.stretch.add(ops.MOV, result, self.constant(0.0))
                break
            self.held([left], written)
            given = right
            if type(operation) in (ast.Lt, ast.LtE, ast.Gt, ast.GtE) and (self.of_state(left) or self.of_state(right)):
                # Python compares the floats of a State and of what it is compared with.
                left, right = (self.figured(side) for side in (left, right))
            if type(operation) in (ast.Eq, ast.NotEq) and not last and _kind(left) in ("tuple", "list") \
                    and _kind(right) in ("tuple", "list") and (self.known_of(left) is _MISSING
                                                                      or self.known_of(right) is _MISSING):
                found = self.rows_equal(left, right)
                return found if type(operation) is ast.Eq else self.not_of(found)
            if self.choice_in(left) is not None or self.choice_in(right) is not None:
                if last:
                    raise Unread("one of two things in a chain of comparisons")

                def compared(one, other, operation=type(operation)):
                    found = self.known_comparison(operation, one, other)
                    if found is None:
                        raise Unread("a question to one of two things that only the run of the model answers")
                    return _Value(known=found)
                return self.over_each([left, right], compared)
            if (self.is_array(left) or self.is_array(right)) and type(operation) in _COMPARE:
                if last or "states" in (_kind(left), _kind(right)):
                    raise Unread("a comparison of arrays in a chain, or of a StateArray")
                first, second = self.known_of(left), self.known_of(right)
                if first is not _MISSING and second is not _MISSING:
                    return self.from_known(_KNOWN[type(operation)](first, second))
                return self.worked(lambda to, a, b: arrays.compare(to, _COMPARE[type(operation)], a, b), left, right)
            known = self.known_comparison(type(operation), left, right)
            if known is None:
                if result is None:
                    result = self.result.temporary()
                code = _COMPARE.get(type(operation))
                if code is None:
                    raise Unread(f"the comparison {type(operation).__name__}")
                self.stretch.add(code, result, self.number(left), self.number(right))
                varies = varies or _varies(left) or _varies(right)
                numpy = numpy or bool(left.numpy) or bool(right.numpy)
                if index < last:
                    leaves.append(self.mark(self.stretch.add(ops.JZ, result, 0)))
            elif not known:
                if result is None:
                    return _Value(known=False)
                self.stretch.add(ops.MOV, result, self.constant(0.0))
                break
            left = given
        for leave in leaves:
            self.land(leave, 2)
        if result is None:
            return _Value(known=True)
        # A chain is Python's "and" of its comparisons: what it gives is NumPy's where the last one was.
        return _Value(place=result, varies=varies, numpy=None if numpy and len(node.ops) > 1 else numpy, truth=True)

    def rows_equal(self, left, right, depth=0):
        """``left == right`` of two tuples or lists, item by item, as Python compares them."""
        if _kind(left) != _kind(right) or len(_items(left)) != len(_items(right)):
            return _Value(known=False)
        tests = []
        for one, other in zip(_items(left), _items(right)):
            one, other = self.resolved(one), self.resolved(other)
            if _kind(one) in ("tuple", "list") and _kind(other) in ("tuple", "list") and depth < _DEEP:
                found = self.rows_equal(one, other, depth + 1)
            elif self.choice_in(one) is not None or self.choice_in(other) is not None:
                found = self.over_each([one, other], lambda a, b: self.rows_equal(
                    _Value(thing=("tuple", (a,))), _Value(thing=("tuple", (b,))), depth + 1))
            elif _is_number(one) and _is_number(other) and (one.place is not None or other.place is not None):
                if not (_truth(one) and _truth(other)) and not any(
                        value.known is not None and value.known == value.known for value in (one, other)):
                    # Python finds a number equal to itself where it is the same object, also one that is none.
                    raise Unread("whether two numbers of the solve in two rows are equal")
                place = self.result.temporary()
                self.stretch.add(ops.EQ, place, self.number(one), self.number(other))
                found = _Value(place=place, varies=True, truth=True)
            else:
                found = _Value(known=self.known_equal(one, other))
            if found.known is False:
                return found
            if found.known is None:
                tests.append(found)
        return self.any_of(tests, False) if tests else _Value(known=True)

    def not_of(self, value):
        """``not value`` of a truth value."""
        if value.known is not None:
            return _Value(known=not value.known)
        return self.turned(value)

    def known_comparison(self, operation, left, right):
        """What a comparison gives where reading can tell, else None."""
        if operation in (ast.Is, ast.IsNot) and "member" in (_kind(left), _kind(right)):
            same = _kind(left) == _kind(right) == "member" and left.thing[1] is right.thing[1]
            return same if operation is ast.Is else not same
        if operation in (ast.Is, ast.IsNot):
            if isinstance(left.thing, type) and isinstance(right.thing, type) \
                    or type(left.known) is bool and type(right.known) is bool:
                same = left.thing is right.thing and left.known is right.known
            elif left.thing is not _NONE and right.thing is not _NONE:
                raise Unread("whether two things are one and the same")
            else:
                same = left.thing is _NONE and right.thing is _NONE
            return same if operation is ast.Is else not same
        if operation in (ast.In, ast.NotIn):
            right = self.row(right)
            if _kind(right) == "dict":
                return (self.key_of(left) in right.thing[1]) is (operation is ast.In)
            items = tuple(right.thing[1]) if _kind(right) == "zipped" else _items(right)
            if items is None:
                raise Unread("whether something is among values that the code does not name")
            found = any(self.known_equal(left, item) for item in items)
            return found if operation is ast.In else not found
        if left.known is not None and right.known is not None:
            return bool(_KNOWN[operation](left.known, right.known))
        if operation in (ast.Eq, ast.NotEq) and not (_is_number(left) and _is_number(right)):
            same = self.known_equal(left, right)
            return same if operation is ast.Eq else not same
        if not (_is_number(left) and _is_number(right)):
            raise Unread("a comparison of something that is no number")
        return None

    def known_equal(self, left, right):
        """Whether two values that reading knows are equal, as ``==`` says it."""
        for one, other in ((left, right), (right, left)):
            if one.place is not None and (_kind(other) in ("text", "member", "tuple", "list")
                                          or other.thing is _NONE):
                # A number of the solve is equal to none of those.
                return False
        sides = []
        for value in (left, right):
            if value.known is not None:
                sides.append(value.known)
            elif value.thing is _NONE:
                sides.append(None)
            elif _kind(value) in ("text", "tuple") and self.known_of(value) is not _MISSING:
                sides.append(self.known_of(value))
            else:
                raise Unread("whether something that reading cannot know is equal to another")
        return sides[0] == sides[1]

    def either(self, node, test=False):
        """``a or b`` is ``a`` where that is something and ``b`` where it is not; ``a and b`` the other way about.

        As a ``test``, one that reading knows decides it on every way that comes
        so far: what stands before it is still worked out, for the errors it may end with.
        """
        both = type(node.op) is ast.And
        result, leaves, given = None, [], []
        last = len(node.values) - 1
        for index, item in enumerate(node.values):
            sure = set(self.sure)
            if leaves:
                self.sometimes += 1
            try:
                value = self.expression(item)
            finally:
                if leaves:
                    self.sometimes -= 1
                    self.sure = sure
            if value.thing is _RAISED:
                if not given:
                    return value
                # Python goes on only where it stopped before this one: with what came before.
                break
            if test:
                # Only whether it counts as true is asked: of a State, that of its value.
                value = self.valued(value)
            known = self.known_truth(value)
            if known is not None:
                if index < last and known == both:
                    # Python goes on to the next one, every time.
                    continue
                if result is None:
                    return value
                if test and known != both:
                    # Whatever came before, the test fails with ``and`` and holds with ``or``.
                    for leave in leaves:
                        self.land(leave, 2)
                    return _Value(known=known)
                # Python stops here, every time it comes this far.
                self.stretch.add(ops.MOV, result, self.number(value))
                given.append(value)
                break
            if result is None:
                result = self.result.temporary()
            given.append(value)
            self.stretch.add(ops.MOV, result, self.number(value))
            if index < last:
                leaves.append(self.mark(self.stretch.add(ops.JZ if both else ops.JNZ, result, 0)))
        for leave in leaves:
            self.land(leave, 2)
        # ``and`` gives the first that counts as false, or the last; ``or`` the first that counts as true, or the last.
        sides = [_sides(value) for value in given]
        ends = self.known_truth(given[-1])
        if both:
            falsy = _same([side[1] for side in sides[:-1]] + ([sides[-1][1]] if ends is not True else []))
            truthy = sides[-1][0] if ends is not False else falsy
        else:
            truthy = _same([side[0] for side in sides[:-1]] + ([sides[-1][0]] if ends is not False else []))
            falsy = sides[-1][1] if ends is not True else truthy
        self.mingled(*given)
        found = _like(result, given, all(_varies(value) for value in given))
        found.truth, found.sides = (truthy if truthy == falsy else None), (truthy, falsy)
        return found

    def change(self, owner, name, arguments):
        """``list.append`` and ``list.extend``, on the ways on which the list is surely there."""
        _, items, made, _ = owner.thing
        if not self.always(made):
            raise Unread("a list that is added to on some ways only")
        if any(items is gone for gone in self.going):
            raise Unread("a list that is added to while a loop goes through it")
        if len(arguments) != 1:
            raise Unread(f"{name} with other than one value")
        if name == "append":
            items.append(self.settled(arguments[0]))
        else:
            more = arguments[0].thing[1] if _kind(arguments[0]) == "zipped" else _items(arguments[0])
            if more is None:
                raise Unread("a list that is given more of something other than values that the code names")
            items.extend(self.settled(item) for item in more)
        return _Value(thing=_NONE)

    def ask(self, owner, name, arguments):
        """``items``, ``keys``, ``values`` and ``get`` of a dictionary whose keys reading knows."""
        items = owner.thing[1]
        if name == "get":
            if len(arguments) not in (1, 2):
                raise Unread("get with other than one or two values")
            if self.key_of(arguments[0]) in items:
                return self.item(owner, arguments[0])
            return arguments[1] if len(arguments) == 2 else _Value(thing=_NONE)
        if arguments:
            raise Unread(f"{name} with a value")
        self.handed.append(items)
        keys = self.names_in(owner)
        if name == "keys":
            return _Value(thing=("zipped", keys))
        values = tuple(items.values())
        names = list(items)
        if name == "values":
            return _Value(thing=("zipped", _Row(values, lambda index: items[names[index]], (items,))))
        return _Value(thing=("zipped", _Row(
            tuple(_Value(thing=("tuple", pair)) for pair in zip(keys, values)),
            lambda index: _Value(thing=("tuple", (keys[index], items[names[index]]))), (items,))))

    def some(self, node, function):
        """``any`` or ``all`` of what a comprehension gives, which goes no further than the item that decides it."""
        wanted = function is any
        result, leaves = self.result.temporary(), []
        surrounding, sure, varies = self.sometimes, set(self.sure), False
        self.stretch.add(ops.MOV, result, self.constant(not wanted))

        def give():
            nonlocal varies
            test = self.truth(node.elt)
            if test.known is not None:
                if test.known is wanted:
                    self.stretch.add(ops.MOV, result, self.constant(wanted))
                    raise _Settled
                return
            varies = varies or test.varies
            self.stretch.add(ops.NE, result, test.place, self.constant(0.0))
            leaves.append(self.mark(self.stretch.add(ops.JNZ if wanted else ops.JZ, result, 0)))
            self.sometimes = surrounding + 1

        known = not wanted
        try:
            self.comprehension(node, give)
        except _Settled:
            known = wanted
        finally:
            self.sometimes = surrounding
        self.sure = sure
        if not leaves:
            return _Value(known=known)
        for leave in leaves:
            self.land(leave, 2)
        return _Value(place=result, varies=varies, truth=True)

    def total(self, items, total):
        """``sum``: Python adds its own floats with a running correction of what their rounding lost, from 3.12 on."""
        def python(value, whole):
            if value.numpy is None or _truth(value) is None or _whole(value) is None:
                raise Unread("a sum of numbers that are of one kind on one way and of another on the other")
            return not value.numpy and _whole(value) is whole

        plain = sys.version_info < (3, 12)
        error = None
        for index, item in enumerate(items):
            if not _is_number(item) or not _is_number(total):
                raise Unread("a sum of something that is no number")
            if plain or not python(total, False):
                total = self.binary(ops.ADD, total, item)
                continue
            if not python(item, False):
                if python(item, True) and sys.version_info < (3, 14):
                    # A whole number among the floats is added as it is.
                    total = self.binary(ops.ADD, total, item)
                    continue
                if not python(item, True):
                    # One of NumPy's numbers ends the correction for the rest.
                    total = self.binary(ops.ADD, self.corrected(total, error), item)
                    error = None
                    plain = True
                    continue
            self.floats(item)
            if error is None:
                error = self.result.temporary()
                self.stretch.add(ops.MOV, error, self.constant(0.0))
            first, second = self.number(total), self.number(item)
            moved, one, other, lost = (self.result.temporary() for _ in range(4))
            self.stretch.add(ops.ADD, moved, first, second)
            self.stretch.add(ops.ABS, one, first)
            self.stretch.add(ops.ABS, other, second)
            self.stretch.add(ops.GE, one, one, other)
            self.stretch.add(ops.JZ, one, 3)
            self.stretch.add(ops.SUB, lost, first, moved)
            self.stretch.add(ops.ADD, lost, lost, second)
            self.stretch.add(ops.JMP, 2)
            self.stretch.add(ops.SUB, lost, second, moved)
            self.stretch.add(ops.ADD, lost, lost, first)
            self.stretch.add(ops.ADD, error, error, lost)
            total = _Value(place=moved, varies=_varies(total) or _varies(item))
        return self.corrected(total, error)

    def corrected(self, total, error):
        """A sum with what its additions lost, where that is a finite number other than nothing."""
        if error is None:
            return total
        place, finite = self.result.temporary(), self.result.temporary()
        self.stretch.add(ops.MOV, place, self.number(total))
        self.stretch.add(ops.JZ, error, 4)
        self.stretch.add(ops.SUB, finite, error, error)
        self.stretch.add(ops.EQ, finite, finite, finite)
        self.stretch.add(ops.JZ, finite, 1)
        self.stretch.add(ops.ADD, place, place, error)
        return _Value(place=place, varies=total.varies)

    def is_a(self, value, kinds):
        """``isinstance(value, kinds)``."""
        if isinstance(kinds.thing, type):
            return issubclass(self.type_of(value), kinds.thing)
        items = _items(kinds)
        if items is None:
            raise Unread("isinstance with something that is no class")
        return any(self.is_a(value, item) for item in items)

    def call(self, node):
        function = self.expression(node.func).thing
        if any(item.arg is None for item in node.keywords):
            raise Unread("a call with two stars")
        if function in (any, all) and len(node.args) == 1 and type(node.args[0]) is ast.GeneratorExp:
            return self.some(node.args[0], function)
        values = self.together([item.value if type(item) is ast.Starred else item for item in node.args]
                               + [item.value for item in node.keywords])
        arguments = []
        for item, value in zip(node.args, values):
            if type(item) is ast.Starred:
                more = value.thing[1] if _kind(value) == "zipped" else _items(self.row(value))
                if more is None:
                    raise Unread("a call with a star before something that the code does not name item by item")
                arguments.extend(more)
            else:
                arguments.append(value)
        named = {item.arg: value for item, value in zip(node.keywords, values[len(node.args):])}
        if type(function) is tuple and function[0] == "choice":
            return self.over_each([_Value(thing=function)] + arguments,
                                  lambda chosen, *given: self.dispatched(node, chosen.thing, list(given), named))
        if type(function) is not types.FunctionType and not (type(function) is tuple and function[0] == "method") \
                and any(self.choice_in(value) is not None for value in arguments):
            return self.over_each(arguments, lambda *given: self.dispatched(node, function, list(given), named))
        return self.dispatched(node, function, arguments, named)

    def dispatched(self, node, function, arguments, named):
        """The call of ``function`` with ``arguments`` and ``named``, which reading has worked out."""
        if type(function) is tuple and function[0] == "text method":
            known = [self.known_of(value) for value in arguments + list(named.values())]
            if any(item is _MISSING or not (item is None or type(item) in (str, int, bool)) for item in known):
                raise Unread(f"the method {function[2]} of a text, with something that reading cannot know")
            found = getattr(function[1], function[2])(*known[:len(arguments)],
                                                      **dict(zip(named, known[len(arguments):])))
            return self.kept(found)
        if type(function) is types.FunctionType and function.__module__ == "fullflow.System.State" \
                and function.__name__ == "is_state_like" and len(arguments) == 1:
            return self.answer(arguments[0], lambda side: not _is_number(side) and bool(
                getattr(self.type_of(side), "_fullflow_state_like", False)))
        if _is_numpys(function) and grids.is_function(function):
            return self.numpy_call(function, arguments, named)
        if type(function) is types.FunctionType:
            return self.inline(function, arguments, named)
        if type(function) is tuple and function[0] == "method":
            return self.inline(function[1], [function[2] if len(function) > 2 else _Value(thing=_SELF)] + arguments, named)
        if type(function) is tuple and function[0] == "ask array":
            return self.array_method(node, function[2], function[1], arguments, named)
        if named:
            raise Unread("a call with names")
        if type(function) is tuple:
            if function[0] == "change":
                return self.change(function[2], function[1], arguments)
            if function[0] == "ask":
                return self.ask(function[2], function[1], arguments)
            raise Unread("a call of something that is no function")
        if function is isinstance and len(arguments) == 2:
            return self.answer(arguments[0], lambda side: self.is_a(side, arguments[1]))
        if function is type and len(arguments) == 1:
            return _Value(thing=self.type_of(arguments[0]))
        if function is hasattr and len(arguments) == 2 and _kind(arguments[1]) == "text":
            return self.answer(arguments[0], lambda side: self.has(side, arguments[1].thing[1]))
        if function is getattr and len(arguments) in (2, 3) and _kind(arguments[1]) == "text" \
                and arguments[0].thing is _SELF:
            if len(arguments) == 2 or self.has(arguments[0], arguments[1].thing[1]):
                return self.attribute(arguments[0], arguments[1].thing[1])
            return arguments[2]
        if function is getattr and len(arguments) == 3 and _kind(arguments[1]) == "text" \
                and (_kind(arguments[0]) != "state" or _is_state(at(self.component, arguments[0].thing[1]))):
            # ``getattr(x, "value", x)``, for a State or for the number or list that may stand in its place.
            return self.over_each(arguments, lambda side, name, other:
                                  self.attribute(side, name.thing[1]) if self.has(side, name.thing[1]) else other)
        if function is getattr and len(arguments) in (2, 3) and _kind(arguments[1]) == "text" \
                and _kind(arguments[0]) == "state":
            # What an object holds under a name, or what is given for an object that does not hold it.
            path, name = arguments[0].thing[1], arguments[1].thing[1]
            held = at(self.component, path)
            found = _MISSING if _is_state(held) else getattr(held, "__dict__", {}).get(name, _MISSING)
            if found is not _MISSING:
                return self.inside(_join(path, name), found, name)
            if len(arguments) == 2 or _is_state(held) or hasattr(held, name):
                raise Unread(f"getattr of {name}, which the object does not hold as a State or a number")
            self.fact("kind", _join(path, name), type(_MISSING))
            return arguments[2]
        if function in (zip, list, tuple, dict, enumerate, reversed, sum, len, max, min, any, all):
            # What a State holds, or a dictionary, gives its items or its keys.
            arguments = [self.row(argument) for argument in arguments]
            rows = [self.gone_through(argument) for argument in arguments]
        if function is range and arguments and all(type(item.known) is int for item in arguments) \
                and len(arguments) <= 3:
            numbers = range(*(item.known for item in arguments))
            if len(numbers) > _ROUNDS:
                raise Unread(f"a loop over more than {_ROUNDS} items")
            return _Value(thing=("zipped", tuple(_Value(known=number) for number in numbers)))
        if function is zip:
            # Only where something takes it at once: by itself it gives its items once.
            if not rows or any(row is None for row in rows):
                raise Unread("zip of something that the code does not name item by item")
            return _Value(thing=("zipped", _Row(
                tuple(_Value(thing=("tuple", parts)) for parts in zip(*rows)),
                lambda index: _Value(thing=("tuple", tuple(row.now(index) for row in rows))),
                tuple(source for row in rows for source in row.sources))))
        if function in (list, tuple, dict) and len(arguments) <= 1:
            given = arguments[0] if arguments else _Value(thing=("tuple", ()))
            items = rows[0] if arguments else ()
            if items is None or (_kind(given) == "zipped" and type(node.args[0]) not in (ast.Call, ast.GeneratorExp)):
                raise Unread(f"{function.__name__} of something that the code does not name item by item")
            if function is dict:
                pairs = given.thing[1].items() if _kind(given) == "dict" else [
                    (self.key_of(pair[0]), pair[1]) for pair in (_items(item) or () for item in items) if len(pair) == 2]
                if len(pairs) != len(items):
                    raise Unread("a dictionary made of something other than pairs")
                return self.new_dict(dict(pairs), node)
            if function is list:
                return self.new_list(items, node)
            return _Value(thing=("tuple", tuple(self.settled(item) for item in items)))
        if function in (enumerate, reversed) and len(arguments) in (1, 2) and rows[0] is not None:
            if function is reversed and len(arguments) == 1:
                row = rows[0]
                return _Value(thing=("zipped", _Row(tuple(reversed(row)), lambda index: row.now(len(row) - 1 - index),
                                                    row.sources)))
            start = arguments[1].known if len(arguments) == 2 else 0
            if function is enumerate and type(start) is int:
                row = rows[0]

                def numbered(index):
                    return _Value(thing=("tuple", (_Value(known=start + index), row.now(index))))
                return _Value(thing=("zipped", _Row(map(numbered, range(len(row))), numbered, row.sources)))
        if function is len and len(arguments) == 1 and _kind(arguments[0]) == "text":
            return _Value(known=len(arguments[0].thing[1]))
        if function is len and len(arguments) == 1 and rows[0] is not None and _kind(arguments[0]) != "zipped":
            return _Value(known=len(rows[0]))
        if function is sum and len(arguments) in (1, 2) and rows[0] is not None:
            return self.total(rows[0], arguments[1] if len(arguments) == 2 else _Value(known=0))
        if function in (any, all) and len(arguments) == 1 and rows[0] is not None:
            return self.any_of(rows[0], function is any)
        if function in (max, min) and len(arguments) == 1 and rows[0] is not None:
            arguments = list(rows[0])
            if len(arguments) == 1:
                return arguments[0]
        if function is abs and len(arguments) == 1 and self.with_states(arguments[0]):
            return self.formula("abs", arguments[0])
        if any(self.of_state(item) for item in arguments):
            # Python takes a State as its float here, and as what its value is there.
            if function is float or _MATH.get(function) is not None \
                    or function in (math.isfinite, math.isnan, math.isinf, math.atan2, math.hypot):
                arguments = [self.figured(item) if self.of_state(item) else item for item in arguments]
            elif function in (int, bool) or isinstance(function, np.ufunc):
                arguments = [self.valued(item) for item in arguments]
        if isinstance(function, np.ufunc):
            if any(self.is_array(item) or _items(item) is not None for item in arguments) or function not in _NUMPY \
                    and function not in (np.maximum, np.minimum) and function in grids._UFUNCS:
                return self.array_ufunc(function, arguments)
            return self.of_numpy(function, arguments)
        if function is abs and len(arguments) == 1 and _kind(arguments[0]) == "array":
            return self.array_ufunc(np.abs, arguments)
        if function is np.float64 and len(arguments) == 1 and _is_number(arguments[0]):
            return self.numpy_number(arguments[0])
        if function in (float, bool, int) and len(arguments) == 1 and _kind(arguments[0]) == "array" \
                and arguments[0].thing[2].size == 1:
            arguments = [self.element(arguments[0].thing[1], arguments[0].thing[2].flat[0])]
        if function is int and len(arguments) == 1 and _is_number(arguments[0]) and _whole(arguments[0]) is True \
                and _truth(arguments[0]) is False:
            given = arguments[0]
            return given if given.known is not None else _Value(place=self.number(given), whole=True, varies=given.varies)
        if function is int and len(arguments) == 1 and _is_number(arguments[0]) and _whole(arguments[0]) is False \
                and _truth(arguments[0]) is False:
            return self.truncated(arguments[0])
        if function is round and len(arguments) == 1 and _is_number(arguments[0]) and _whole(arguments[0]) is False \
                and _truth(arguments[0]) is False and arguments[0].known is None:
            return self.rounded(arguments[0])
        if function is bool and len(arguments) == 1 and _is_number(arguments[0]):
            place = self.result.temporary()
            self.stretch.add(ops.NE, place, self.number(arguments[0]), self.constant(0.0))
            return _Value(place=place, truth=True, varies=arguments[0].varies)
        numpy = self.counted(*arguments)
        name = _MATH.get(function) if function is not None else None
        place = self.result.temporary()
        varies = any(_varies(item) for item in arguments)
        if function in (math.isfinite, math.isnan, math.isinf) and len(arguments) == 1:
            given = self.number(arguments[0])
            if function is math.isnan:
                self.stretch.add(ops.NE, place, given, given)
                return _Value(place=place, varies=varies, truth=True)
            # A number that is finite is the only one whose difference from itself is itself.
            difference = self.result.temporary()
            self.stretch.add(ops.SUB, difference, given, given)
            if function is math.isfinite:
                self.stretch.add(ops.EQ, place, difference, difference)
            else:
                same = self.result.temporary()
                self.stretch.add(ops.EQ, same, given, given)
                self.stretch.add(ops.NE, place, difference, difference)
                self.stretch.add(ops.MUL, place, place, same)
            return _Value(place=place, varies=varies, truth=True)
        if name is not None and len(arguments) == 1:
            if numpy:
                # What ``math`` raises for one of NumPy's numbers is left to Python.
                raise Unread(f"math.{name} of one of NumPy's numbers")
            self.stretch.add(ops.MATH, place, self.number(arguments[0]), ops.MATH_NUMBER[name])
            return _Value(place=place, varies=varies)
        if function is math.atan2 and len(arguments) == 2 or function is math.hypot and len(arguments) >= 2:
            operation = ops.ATAN2 if function is math.atan2 else ops.HYPOT
            self.stretch.add(operation, place, self.number(arguments[0]), self.number(arguments[1]))
            for item in arguments[2:]:
                self.stretch.add(operation, place, place, self.number(item))
            return _Value(place=place, varies=varies)
        if function is abs and len(arguments) == 1:
            self.stretch.add(ops.ABS, place, self.number(arguments[0]))
            return _Value(place=place, varies=varies, numpy=numpy, whole=_whole(arguments[0]),
                          origin=arguments[0].origin)
        if function is float and len(arguments) == 1:
            if arguments[0].known is not None:
                return _Value(known=float(arguments[0].known), named=arguments[0].named)
            return _Value(place=self.number(arguments[0]), varies=arguments[0].varies)
        if function in (max, min) and len(arguments) >= 2:
            # The first unless a later one is larger, as Python goes through them.
            self.mingled(*arguments)
            operation = ops.MAX2 if function is max else ops.MIN2
            self.stretch.add(operation, place, self.number(arguments[0]), self.number(arguments[1]))
            for item in arguments[2:]:
                self.stretch.add(operation, place, place, self.number(item))
            return _like(place, arguments, varies)
        raise Unread(f"a call of {getattr(function, '__name__', function)!r}")

    def rounded(self, given):
        """``round`` of a float to a whole number: to the nearest, and to the even one of two as near."""
        number = self.number(given)
        below, over, half, up = (self.result.temporary() for _ in range(4))
        self.stretch.add(ops.NMATH, below, number, ops.MATH_NUMBER["floor"])
        self.stretch.add(ops.SUB, over, number, below)
        # 1 where the whole number below is odd, for a number halfway between two.
        self.stretch.add(ops.MUL, half, below, self.constant(0.5))
        self.stretch.add(ops.NMATH, up, half, ops.MATH_NUMBER["floor"])
        self.stretch.add(ops.NE, half, half, up)
        self.stretch.add(ops.EQ, up, over, self.constant(0.5))
        self.stretch.add(ops.MUL, half, half, up)
        self.stretch.add(ops.GT, up, over, self.constant(0.5))
        self.stretch.add(ops.ADD, up, up, half)
        self.stretch.add(ops.ADD, below, below, up)
        return self.truncated(_Value(place=below, whole=False, varies=given.varies))

    def truncated(self, given):
        """``int`` of a float: toward zero, with Python's errors for one that is none or too large."""
        if given.known is not None:
            if given.known != given.known or given.known in (math.inf, -math.inf):
                self.stretch.add(ops.FAIL, ops.VALUE_ERROR if given.known != given.known else ops.OVERFLOW_ERROR)
                return _Value(place=self.constant(0.0))
            return _Value(known=int(given.known))
        number = self.number(given)
        test = self.result.temporary()
        for error, first in ((ops.VALUE_ERROR, number), (ops.OVERFLOW_ERROR, None)):
            if first is None:
                # A number that is no number less itself is one that is too large.
                first = self.result.temporary()
                self.stretch.add(ops.SUB, first, number, number)
            self.stretch.add(ops.NE, test, first, first)
            skip = self.mark(self.stretch.add(ops.JZ, test, 0))
            self.stretch.add(ops.FAIL, error)
            self.land(skip, 2)
        place = self.result.temporary()
        self.stretch.add(ops.MATH, place, number, ops.MATH_NUMBER["trunc"])
        arrays.exact_whole(self, place)
        # A whole number has no negative zero.
        self.stretch.add(ops.ADD, place, place, self.constant(0.0))
        return _Value(place=place, whole=True, varies=given.varies)

    def answer(self, value, ask):
        """What ``ask`` gives for ``value``, which may be one of two things."""
        return self.asked(value, ask) if _kind(value) == "choice" else _Value(known=ask(value))

    def has(self, value, name):
        """``hasattr`` of something of the model."""
        if _kind(value) == "states":
            kinds = (type(at(self.component, value.thing[1])),)
        elif value.known is not None or value.thing is _NONE:
            kinds = (type(value.known),)
        elif _is_number(value):
            kinds = float, np.float64, int, bool
        else:
            kinds = {"array": (np.ndarray,), "tuple": (tuple,), "list": (list,), "row": (list,), "dict": (dict,),
                     "text": (str,)}.get(_kind(value))
        if kinds is not None:
            told = {hasattr(kind, name) for kind in kinds}
            if len(told) == 1:
                return told.pop()
        path = () if value.thing is _SELF else value.thing[1] if _kind(value) == "state" else None
        if path is None:
            raise Unread(f"whether something has {name}")
        held = at(self.component, path)
        if name == "value" and _is_state(held) and (held._expr is not None or held.is_assigned):
            if held._expr is None:
                self.fact("assigned", path, True)
            return True
        found = _has(held, name)
        if found is None:
            raise Unread(f"whether something that works out what it holds has {name}")
        self.fact("has", path, (name, found))
        return found

    def any_of(self, items, wanted):
        """``any`` or ``all`` of numbers that are worked out already."""
        tests = []
        for item in items:
            known = self.known_truth(item)
            if known is None:
                tests.append(item)
            elif known is wanted:
                return _Value(known=wanted)
        if not tests:
            return _Value(known=not wanted)
        place, one = self.result.temporary(), self.result.temporary()
        self.stretch.add(ops.MOV, place, self.constant(not wanted))
        for test in tests:
            self.stretch.add(ops.NE, one, self.number(test), self.constant(0.0))
            self.stretch.add(ops.MAX2 if wanted else ops.MIN2, place, place, one)
        return _Value(place=place, varies=any(test.varies for test in tests), truth=True)

    def of_numpy(self, function, arguments):
        """A function of NumPy or of SciPy for single numbers: what it gives is one of NumPy's numbers."""
        self.counted(*arguments)
        if any(_whole(item) is not False for item in arguments):
            # NumPy gives a whole number for some of them.
            raise Unread(f"{function.__name__} of a whole number")
        self.floats(*arguments)
        place = self.result.temporary()
        varies = any(_varies(item) for item in arguments)
        name = _NUMPY.get(function)
        if name is not None and len(arguments) == 1:
            # The function of the C library, with none of the errors that Python's ``math`` raises.
            self.stretch.add(ops.NMATH, place, self.number(arguments[0]), ops.MATH_NUMBER[name])
            return _Value(place=place, varies=varies, numpy=True)
        if function in (np.maximum, np.minimum) and len(arguments) == 2:
            self.stretch.add(ops.NMAX2 if function is np.maximum else ops.NMIN2, place,
                             self.number(arguments[0]), self.number(arguments[1]), numpy_zero_ties(function))
            return _Value(place=place, varies=varies, numpy=True)
        if len(arguments) == 1:
            from fullflow.Engine import special

            if special.is_special(function) and special.address(function.__name__, 1) is not None:
                # SciPy's own routine, called where it lies.
                if function.__name__ not in self.result.specials:
                    self.result.specials.append(function.__name__)
                self.stretch.add(ops.SPECIAL, place, self.number(arguments[0]),
                                 self.result.specials.index(function.__name__))
                return _Value(place=place, varies=varies, numpy=True)
        raise Unread(f"a call of {getattr(function, '__name__', function)!r}")

    # ---- Functions of the model's own ----------------------------------------------------
    def inline(self, function, arguments, named):
        """Read ``function`` where it is called, with the values it is called with; what it gives back."""
        self.calls += 1
        if self.inlined >= _DEEP or self.calls > _CALLS or function in self.reading:
            raise Unread(f"{function.__name__}, a function that calls itself, or calls too many others")
        try:
            tree = sources.function_tree(function)
        except sources.NoSource as reason:
            raise Unread(str(reason)) from None
        values = self.called_with(function, tree.args, arguments, named)
        self.result.assumes.append(("function", weakref.ref(function), function.__code__, function.__defaults__,
                                    function.__kwdefaults__))
        if any(_kind(value) == "zipped" for value in values.values()):
            raise Unread(f"{function.__name__}, which is given what gives its items once")
        given, once, counters = _given_both(tree)
        values = {name: self.shared(value) if _kind(value) == "array" and value.thing[1].name is not None else value
                  for name, value in values.items()}
        reaches = any(_reaches(value) for value in values.values())
        saved = (self.function, self.globals, self.closure, self.module, self.owner, self.names, self.homes, self.once,
                 self.unsure, self.locals, self.base, self.level, self.exits, self.outs, self.returned,
                 self.stopped, self.sometimes, self.ends, self.began, self.counters, self.decided, self.array_homes)
        self.array_homes = {}
        self.outer.append(self.homes.values())
        self.ways.append(_Way())
        sometimes = self.sometimes
        parts = function.__qualname__.split(".")
        self.function, self.globals, self.closure = function, function.__globals__, _cells(function)
        self.module = self.result.module(function)
        self.owner = parts[-2] if len(parts) > 1 and parts[-2] != "<locals>" else None
        self.names, self.homes, self.unsure = {}, {}, set()
        self.locals = set(function.__code__.co_varnames)
        self.once = once - set(values)
        self.counters = counters - set(values)
        self.called.append(self.sometimes)
        self.base, self.level, self.sometimes = self.depth, self.loops, 0
        self.exits, self.outs, self.returned, self.stopped, self.ends = [], None, None, False, []
        self.began = len(self.rounds)
        self.inlined += 1
        self.reading.append(function)
        try:
            for name, value in values.items():
                if reaches and self.live(value) and _items(value) is None:
                    # What the function is given is what there was when it was called.
                    value = self.moved(value)
                if name in given:
                    self.bind(name, value)
                else:
                    self.names[name] = value
            if type(tree) is ast.Lambda:
                return self.expression(tree.body)
            self.body(tree.body)
            return self.finish()
        except _Stop:
            if sometimes:
                # The evaluation ends here on this way of the expression around it, which goes on on its others.
                return _Value(thing=_RAISED)
            raise
        finally:
            self.called.pop()
            self.inlined -= 1
            self.reading.pop()
            self.outer.pop()
            self.ways.pop()
            (self.function, self.globals, self.closure, self.module, self.owner, self.names, self.homes, self.once,
             self.unsure, self.locals, self.base, self.level, self.exits, self.outs, self.returned,
             self.stopped, self.sometimes, self.ends, self.began, self.counters, self.decided,
             self.array_homes) = saved

    def called_with(self, function, given, arguments, named):
        """The value of each name that ``function`` takes, for a call with ``arguments`` and ``named``."""
        if given.kwarg:
            raise Unread(f"{function.__name__}, a function that takes any number of values")
        names = [item.arg for item in given.posonlyargs + given.args]
        by_name = names[len(given.posonlyargs):] + [item.arg for item in given.kwonlyargs]
        if len(arguments) > len(names) and not given.vararg:
            raise Unread(f"a call of {function.__name__} with more values than it takes")
        values = dict(zip(names, arguments))
        for name, value in named.items():
            if name in values or name not in by_name:
                raise Unread(f"a call of {function.__name__} with a name that it does not take")
            values[name] = value
        defaults = function.__defaults__ or ()
        for name, default in zip(names[len(names) - len(defaults):], defaults):
            if name not in values:
                values[name] = self.kept(default)
        for name, default in (function.__kwdefaults__ or {}).items():
            if name not in values:
                values[name] = self.kept(default)
        if any(name not in values for name in names + by_name):
            raise Unread(f"a call of {function.__name__} that leaves out a value")
        if given.vararg:
            values[given.vararg.arg] = _Value(thing=("tuple", tuple(self.settled(item)
                                                                    for item in arguments[len(names):])))
        return values

    # ---- What ``dynamics`` gives ---------------------------------------------------------
    def entries(self, value):
        items = _items(value)
        if items is None:
            raise Unread("dynamics that do not end with a list of their equations")
        found = []
        for item in items:
            parts = _items(item)
            if parts is None or len(parts) not in (2, 3):
                raise Unread("an equation that is no pair")
            if _kind(parts[0]) == "states":
                found.extend(self.group_entries(parts))
                continue
            names = [part.thing[1] if _kind(part) in ("state", "input") else None for part in parts[:-1]]
            if None in names:
                raise Unread("an equation for something other than an input")
            rate = parts[-1]
            if _kind(rate) == "formula":
                rate = self.figured(rate)
            if _kind(rate) in ("state", "input"):
                given = ("state", rate.thing[1])
            else:
                self.counted(rate)
                given = ("place", self.number(rate))
            found.append((names[0], names[-1], given))
        return found

    def group_entries(self, parts):
        """The equations of a ``StateArray``: one for each of its States."""
        shape = parts[0].thing[2].shape
        if any(_kind(part) != "states" or part.thing[2].shape != shape for part in parts[:-1]):
            raise Unread("equations of a StateArray for States of another shape")
        names = [[self.member(part.thing[1], index) for index in part.thing[2].flat] for part in parts[:-1]]
        rate = parts[-1]
        if _kind(rate) == "states":
            if rate.thing[2].shape != shape:
                raise Unread("equations of a StateArray whose rates have another shape")
            given = [("state", self.member(rate.thing[1], index)) for index in rate.thing[2].flat]
            self.result.reads.update(name for _, name in given)
        elif _kind(rate) == "state":
            held = at(self.component, rate.thing[1])
            if not _is_state(held) or array_of(held) is None or array_of(held)[0] != shape:
                raise Unread("equations of a StateArray whose rates have another shape")
            given = [("place", int(place)) for place in self.cells(self.state_array(rate.thing[1], held)).at.flat]
        else:
            cells = self.cells(rate)
            if cells.shape != shape:
                raise Unread("equations of a StateArray whose rates have another shape")
            given = [("place", int(place)) for place in cells.at.flat]
        return list(zip(names[0], names[-1], given))


def _reaches(value):
    """Whether a function that is given ``value`` can give values to the States and numbers of the component."""
    thing = value.thing
    if thing is _SELF:
        return True
    if type(thing) is tuple:
        if thing[0] in ("state", "item", "method", "states"):
            return True
        if thing[0] in ("tuple", "list", "row"):
            return any(_reaches(item) for item in thing[1])
        if thing[0] == "dict":
            return any(_reaches(item) for item in thing[1].values())
        if thing[0] == "choice":
            return _reaches(thing[2]) or _reaches(thing[3])
    return False


def _cells(function):
    """Name -> (its number, what it holds) of what ``function`` reads of the functions around it."""
    found = {}
    for index, (name, cell) in enumerate(zip(function.__code__.co_freevars, function.__closure__ or ())):
        try:
            found[name] = (index, cell.cell_contents)
        except ValueError:
            # It has no value yet: reading it is left to Python.
            pass
    return found


def _same_held(held, kept):
    """Whether ``held`` is what was read as ``kept``: the same object, or the same number to the bit."""
    if held is kept:
        return True
    if type(held) in (list, dict):
        return _frozen(held) == kept
    if type(held) is not type(kept):
        return False
    if type(held) is np.ndarray:
        return held.dtype == kept.dtype and held.shape == kept.shape and held.tobytes() == kept.tobytes()
    if type(held) in (int, bool, str):
        return held == kept
    if type(held) is float:
        return struct.pack("<d", held) == struct.pack("<d", kept)
    return False


def holds(found, function=None):
    """Whether what ``found`` took as it was is still so: the modules and functions that its names stood for."""
    for assumed in found.assumes:
        kind = assumed[0]
        if kind == "cell":
            function = assumed[1]()
            try:
                held = function.__closure__[assumed[2]].cell_contents
            except (AttributeError, IndexError, TypeError, ValueError):
                return False
            if not _same_held(held, assumed[3]()):
                return False
            continue
        if kind == "function":
            held = assumed[1]()
            if held is None or held.__code__ is not assumed[2] or held.__defaults__ is not assumed[3] \
                    or held.__kwdefaults__ is not assumed[4]:
                return False
            continue
        if kind == "held":
            if not _same_held(getattr(assumed[1](), assumed[2], None), assumed[3]):
                return False
            continue
        value = assumed[3]() if kind != "numbers" else None
        if kind == "loaded":
            if value is None or sys.modules.get(assumed[1]) is not value:
                return False
            continue
        if kind == "attribute":
            owner = assumed[1]()
            held = getattr(owner, assumed[2], None) if owner is not None else None
            if owner is None or held is not value and not (type(held) is type(value) and type(held) in (int, float)
                                                           and held == value):
                return False
            continue
        namespace = found.names_of(assumed[1])
        if namespace is None:
            return False
        if kind == "numbers":
            if not _same_held(namespace.get(assumed[2]), assumed[3]):
                return False
        elif kind == "global":
            if assumed[2] not in namespace or namespace[assumed[2]] is not value:
                return False
        elif kind == "builtin":
            if assumed[2] in namespace or getattr(builtins, assumed[2], None) is not value:
                return False
        else:
            held = namespace.get(assumed[2])
            if type(held) is not type(value) or held != value:
                return False
    return True


def numbers_taken(found):
    """The arrays and lists whose numbers ``found`` took as they were: see ``name``."""
    for assumed in found.assumes:
        if assumed[0] == "numbers":
            yield (found.names_of(assumed[1]) or {}).get(assumed[2])
        elif assumed[0] == "held":
            yield getattr(assumed[1](), assumed[2], None)
        elif assumed[0] == "cell":
            try:
                yield assumed[1]().__closure__[assumed[2]].cell_contents
            except (AttributeError, IndexError, TypeError, ValueError):
                pass


def chosen_options(held):
    """The texts that a State which follows a function of the script can hold, in the order the function names them.

    None for any other State: one whose function gives back anything but one of
    the texts that it names.
    """
    if not _is_state(held) or held._array_shape or type(held._expr) is not types.FunctionType:
        return None
    return _options(held._expr.__code__, held._expr)


_OPTIONS = {}


def _options(code, function):
    found = _OPTIONS.get(code, _MISSING)
    if found is _MISSING:
        try:
            definition = sources.function_tree(function)
        except sources.NoSource:
            definition = None
        found = None if definition is None else _texts_given(definition)
        _OPTIONS[code] = found
    return found


def _texts_given(definition):
    """The texts that ``definition`` gives back, where it gives back nothing else; None else."""
    if type(definition) is ast.Lambda:
        ends = [definition.body]
    else:
        ends, waiting = [], list(definition.body)
        while waiting:
            node = waiting.pop(0)
            if type(node) in (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef):
                continue
            if type(node) is ast.Return:
                ends.append(node.value)
                continue
            waiting.extend(ast.iter_child_nodes(node))
    found = []

    def texts(node):
        if type(node) is ast.Constant and type(node.value) is str:
            if node.value not in found:
                found.append(node.value)
            return True
        if type(node) is ast.IfExp:
            return texts(node.body) and texts(node.orelse)
        return False

    if not ends or not all(node is not None and texts(node) for node in ends):
        return None
    return tuple(found)


def text_of(held):
    """The text that a State holds which follows nothing, as the name of a choice; None for anything else."""
    if _is_state(held) and held._expr is None and type(held._value) is str:
        return held._value
    return None


def _plain_key(key):
    return type(key) in (str, int, float, bool, type(None)) or type(key) is tuple and all(map(_plain_key, key))


def _has(held, name):
    """Whether ``held`` has ``name``; None where it would have to run code of its own to say it."""
    kind = type(held)
    if held is _MISSING or _is_state(held) or _defined(kind, "__getattr__") is not _MISSING \
            or _defined(kind, "__getattribute__") is not object.__getattribute__:
        return None
    if name in getattr(held, "__dict__", {}):
        return True
    found = _defined(kind, name)
    return found is not _MISSING if type(found) is not property else None


def _unbounded(state):
    return state._lower_bound == -math.inf and state._upper_bound == math.inf and not state._keep_feasible


def fits(found, component):
    """Whether ``component`` is what the code was read for: every fact that was kept of it is true of this one."""
    for kind, name, kept in found.facts:
        value = kept()
        if kind == "kind":
            if type(at(component, name)) is not value:
                return False
        elif kind == "assigned":
            held = at(component, name)
            if not (_is_state(held) or is_states(held)) or bool(held.is_assigned) is not value:
                return False
        elif kind == "type":
            if type(at(component, name)) is not value:
                return False
        elif kind == "unbounded":
            held = at(component, name)
            if not _is_state(held) or _unbounded(held) is not value:
                return False
        elif kind == "array":
            if array_of(at(component, name)) != value:
                return False
        elif kind == "class":
            held = at(component, name[:-1])
            if held is _MISSING or name[-1] in getattr(held, "__dict__", {}) or _defined(type(held), name[-1]) is not value:
                return False
        elif kind == "method":
            if name in component.__dict__ or _defined(type(component), name) is not value:
                return False
        elif kind == "output":
            if output_kind(at(component, name)) is not value:
                return False
        elif kind == "text":
            if text_of(at(component, name)) != value:
                return False
        elif kind == "chosen":
            if chosen_options(at(component, name)) != value:
                return False
        elif kind == "row":
            if _signature(at(component, name)) != value:
                return False
        elif kind == "flat":
            if _flat(at(component, name)) is not value:
                return False
        elif kind == "has":
            if _has(at(component, name), value[0]) is not value[1]:
                return False
        else:
            held = _held(component, name)
            if held is not value and (type(held) is not type(value) or held != value):
                return False
    return True


def _given(definition):
    """The local names of a function that its code gives a value."""
    return {node.id for node in ast.walk(definition) if type(node) is ast.Name and type(node.ctx) is not ast.Load}


def _given_both(definition):
    """The local names of a function that its code gives a value: all, those that it gives one in one place only,
    and those that only loops and comprehensions give one."""
    counts, counted = {}, {}
    for node in ast.walk(definition):
        if type(node) is ast.Name and type(node.ctx) is not ast.Load:
            counts[node.id] = counts.get(node.id, 0) + 1
        elif type(node) in (ast.For, ast.comprehension):
            for name in ast.walk(node.target):
                if type(name) is ast.Name:
                    counted[name.id] = counted.get(name.id, 0) + 1
    return (set(counts), {name for name, count in counts.items() if count == 1},
            {name for name, count in counts.items() if counted.get(name) == count})


def _given_once(definition):
    """The local names of a function that are given a value in one place only."""
    return _given_both(definition)[1]


# The functions of Python that are read, and the classes of what a value stands for.
_BUILTINS = ("abs", "min", "max", "float", "len", "sum", "list", "tuple", "zip", "getattr", "range", "enumerate",
             "reversed", "any", "all", "dict", "isinstance", "hasattr", "type", "int", "str", "bool", "round")
_TYPES = {"text": str, "tuple": tuple, "list": list, "row": list, "dict": dict}

# What reading can stop at, beside ``Unread``: the code is then left as one that cannot be read.
_STOPS = (SyntaxError, IndexError, AttributeError, KeyError, TypeError, ValueError, RecursionError, ArithmeticError)


def _kind_of_number(value):
    """What kind of number ``memories`` has ``value`` as; None where it has none."""
    whole, truth, numpy = _whole(value), _truth(value), value.known is None and value.numpy
    if truth is None or numpy is None or (numpy and not truth and whole is not False):
        return None
    if numpy:
        return memories.NUMPY_TRUTH if truth else memories.NUMPY
    if truth or whole is not False:
        return memories.TRUTH if truth else memories.WHOLE if whole else memories.EITHER
    # A float that one way through the law leaves as it was given and another makes NumPy's.
    return memories.ANY if value.mixed else memories.FLOAT


class _Left:
    """Why some code was not read. Kept in place of the error itself, which would hold on to whoever asked."""

    __slots__ = ("why", "facts", "shape", "compiled", "given")

    def __init__(self, why, facts=(), shape=None):
        self.why = why
        self.shape = shape      # of a law: that of the memory it gave back, where it was given one of another
        self.facts = facts      # what the component it was read for is: another may be read
        self.compiled = None    # the code that was not read


# function -> what reading it left, or why it was not read: one for each set of facts. By the function
# itself: two files with the same text hold functions with equal code, and other names around them.
_read = weakref.WeakKeyDictionary()
# The same of the laws that sampled controllers follow, for each way that they are called.
_laws = weakref.WeakKeyDictionary()


def _tree(function):
    try:
        return sources.function_tree(function)
    except sources.NoSource as reason:
        raise Unread(str(reason)) from None


def _kept(function, component, given=()):
    """The reading of ``function`` that is good for ``component``, and all the readings there are of it."""
    readings = _read.get(function)
    if readings is None:
        readings = _read[function] = []
    code = function.__code__
    for found in list(readings):
        if found.compiled is not code or (type(found) is ClassCode and not holds(found)):
            # The function was given other code, or a name that it reads stands for something else now.
            readings.remove(found)
        elif found.given == given and (component is None or fits(found, component)):
            return found, readings
    if len(readings) >= _READINGS:
        raise Unread("code that was read for many kinds of component already")
    return None, readings


def _keep(readings, found, function, given=()):
    found.compiled = function.__code__
    found.given = given
    readings.append(found)


def _values_of_its_own(function, given, names):
    """What those of the arguments ``names`` hold that are not given, as the axis of a law made for each in a loop."""
    keeps = dict(zip([item.arg for item in given.args][::-1], (function.__defaults__ or ())[::-1]))
    keeps.update(function.__kwdefaults__ or {})
    kept = {name: keeps[name] for name in names if name in keeps}
    if not all(type(value) in (int, float, bool, str) for value in kept.values()):
        raise Unread("a function with a value of its own that is no number and no text")
    return kept


def _keeps(reader, function, kept):
    """Have ``reader`` take these arguments at the values they keep, as long as the function has them."""
    if kept:
        reader.result.assumes.append(("function", weakref.ref(function), function.__code__, function.__defaults__,
                                      function.__kwdefaults__))
        for name, value in kept.items():
            reader.names[name] = reader.kept(value)


def _function(function, arrays_given, *how):
    """Read a function of numbers and of arrays, as ``read_function`` says; the reader that read it."""
    definition = _tree(function)
    given = definition.args
    if given.vararg or given.kwarg or given.posonlyargs:
        raise Unread("a function with arguments that are no plain ones")
    every = [item.arg for item in given.args + given.kwonlyargs]
    kept = _values_of_its_own(function, given, every)
    row = [name for name in every if name not in kept]
    if type(definition) is not ast.Lambda and definition.decorator_list:
        raise Unread("a function with a decorator")
    reader = _Reader(function, None, None, row, None, *how)
    reader.commands = True
    if arrays_given:
        reader.given_arrays(row, arrays_given)
    _keeps(reader, function, kept)
    try:
        if type(definition) is ast.Lambda:
            value = reader.expression(definition.body)
        else:
            names = set(every)
            reader.once = _given_once(definition) - names
            reader.counters = _given_both(definition)[2] - names
            for name in names & _given(definition):
                # A value that the function is given and gives another: it keeps a place of its own.
                reader.bind(name, reader.names[name])
            reader.body(definition.body)
            value = reader.finish()
        return _commanded(reader, value)
    except (Unread, _Stop) + _STOPS as error:
        error.looped = reader.looped
        raise


def _commanded(reader, value):
    """``reader``, with ``value`` as the command that the function it read gives back."""
    if _kind(value) in ("array", "choice") or _items(value) is not None:
        # A command for each number of a StateArray.
        cells = reader.command_cells(value)
        if not cells.at.ndim:
            raise Unread("a function that gives back an array without axes")
        reader.result.shape, reader.result.result = cells.shape, cells.at.ravel()
        return reader
    if not _is_number(value):
        raise Unread("a function that gives back something that is no number")
    reader.counted(value)
    if _truth(value) is None:
        raise Unread("a function that gives back a truth value on one way and a number on another")
    reader.result.truth = _truth(value)
    # Given back as it was read: an input that holds a truth value would make the target hold one.
    reader.floats(value)
    reader.result.result = reader.number(value)
    return reader


def _law(function, count, names, shape, arrays_given, *how):
    """Read the law of a sampled ``Sequence``; the reader that read it.

    It is given ``count`` values in a row, of which ``arrays_given`` says which are arrays, and, under ``names``,
    its period and its memory, which is of ``shape``.
    """
    definition = _tree(function)
    given = definition.args
    if given.vararg or given.kwarg or given.posonlyargs:
        raise Unread("a function with arguments that are no plain ones")
    if type(definition) is not ast.Lambda and definition.decorator_list:
        raise Unread("a function with a decorator")
    every = [item.arg for item in given.args + given.kwonlyargs]
    row = [item.arg for item in given.args[:count]]
    kept = _values_of_its_own(function, given, [name for name in every[count:] if name not in names])
    if len(row) != count or sorted(set(every[count:]) - set(kept)) != sorted(names):
        raise Unread("a law that takes other values than it is given")
    plain = row + [name for name in names if name != "memory"]
    reader = _Reader(function, None, None, plain, None, *how)
    reader.law = reader.commands = True
    if arrays_given:
        reader.given_arrays(plain, arrays_given)
    _keeps(reader, function, kept)
    if "memory" in names:
        reader.remembers = True
        reader.names["memory"] = reader.memory(shape)
    try:
        if type(definition) is ast.Lambda:
            value = reader.expression(definition.body)
        else:
            reader.once = _given_once(definition) - set(every)
            reader.counters = _given_both(definition)[2] - set(every)
            for name in set(every) & _given(definition):
                reader.bind(name, reader.names[name])
            reader.body(definition.body)
            value = reader.finish()
        if "memory" in names:
            if _kind(value) != "tuple" or len(value.thing[1]) != 2:
                raise Unread("a law that gives back something other than its command and its memory")
            value, memory = value.thing[1]
            kinds = []
            try:
                reader.result.memory = reader.remembered(memory, shape, kinds), kinds
            except Unread as error:
                error.shape = reader.memory_shape(memory)
                raise
        return _commanded(reader, value)
    except (Unread, _Stop) + _STOPS as error:
        error.looped = reader.looped
        raise


def _script(function, holder, *how):
    """Read a function of a script that is given nothing and names objects of the model; the reader that read it.

    ``holder`` holds those objects under their names, as a component holds its
    inputs, and they are read the same way: what the function asks of them that
    no solve changes is kept as a fact.
    """
    definition = _tree(function)
    given = definition.args
    if given.args or given.vararg or given.kwarg or given.kwonlyargs or given.posonlyargs:
        raise Unread("a function of the script that is given values")
    if type(definition) is not ast.Lambda and definition.decorator_list:
        raise Unread("a function with a decorator")
    reader = _Reader(function, None, None, (), holder, *how)
    reader.holds = holder.__dict__
    try:
        if type(definition) is ast.Lambda:
            value = reader.expression(definition.body)
        else:
            reader.once, reader.counters = _given_both(definition)[1:]
            reader.body(definition.body)
            value = reader.finish()
        if _kind(value) == "state" and _is_state(at(holder, value.thing[1])):
            raise Unread("a function of the script that gives back a State and not its value")
        options = _options(function.__code__, function)
        if options is not None:
            # One of the texts it names: what is given back is which of them it is.
            reader.result.options = options
            reader.result.result = reader.index_of(value, options)
            return reader
        if _kind(value) == "array":
            cells = reader.cells(value)
            if cells.kind != "f":
                raise Unread("a function that gives back an array of something other than floats")
            reader.result.shape, reader.result.result = cells.shape, cells.at.ravel()
            return reader
        if not _is_number(value):
            raise Unread("a function that gives back something that is no number")
        reader.counted(value)
        if _truth(value) is None:
            raise Unread("a function that gives back a truth value on one way and a number on another")
        reader.result.truth = _truth(value)
        reader.result.result = reader.number(value)
    except (Unread, _Stop) + _STOPS as error:
        error.facts, error.looped = reader.result.facts, reader.looped
        raise
    return reader


def read_script(function, holder):
    """What reading a function of a script leaves, for the objects that ``holder`` holds under the names it reads."""
    if not isinstance(function, types.FunctionType):
        raise Unread("a function that is no plain function of Python")
    found, readings = _kept(function, holder)
    if found is None:
        found = _reading(_script, function, holder)
        _keep(readings, found, function)
    if type(found) is _Left:
        raise Unread(found.why)
    return found


def _method(function, component, entries, *how):
    """Read a method for ``component``; the reader that read it, which holds the facts also where it stops."""
    if function.__closure__ or function.__defaults__ or function.__kwdefaults__:
        raise Unread("a method with values of its own")
    parts = function.__qualname__.split(".")
    if len(parts) < 2 or parts[-2] == "<locals>":
        raise Unread("a method that is not written inside its class")
    definition = _tree(function)
    if type(definition) is ast.Lambda or definition.args.args[1:] or definition.args.vararg \
            or definition.args.kwarg or definition.args.kwonlyargs or definition.args.posonlyargs \
            or not definition.args.args or definition.decorator_list not in ([], ) and not entries:
        raise Unread("a method with arguments or decorators of its own")
    reader = _Reader(function, definition.args.args[0].arg, parts[-2], (), component, *how)
    reader.dynamics = entries
    try:
        reader.once, reader.counters = _given_both(definition)[1:]
        reader.body(definition.body)
        value = reader.finish()
        # A plain number that is given a value on some ways only keeps, on the others, what an
        # earlier evaluation left in its slot, as it keeps it on the component in Python.
        if entries:
            reader.result.entries = reader.entries(value)
        elif value.thing is not _NONE:
            raise Unread("a value that the method gives back")
    except (Unread, _Stop) + _STOPS as error:
        error.facts, error.looped = reader.result.facts, reader.looped
        raise
    return reader


def _reading(read, *given):
    """What ``read`` leaves, or why it left the code unread.

    Read once more, with every number read into a place of its own, where the
    code gives a State or a number another value while something still holds
    what was read there.
    """
    careful, mixed, written_out = False, set(), False
    try:
        for _ in range(_AGAIN):
            try:
                reader = read(*given, careful, mixed, written_out)
            except _Careful:
                careful = True
            except (Unread,) + _STOPS as error:
                if written_out or not getattr(error, "looped", False):
                    raise
                # Once more, with every loop written out: its items are then known one by one.
                written_out = True
            except _Again as again:
                mixed.add(again.hint)
            else:
                reader.result.code.close()
                return reader.result
        raise Unread("loops that keep making names other kinds of numbers")
    except Unread as reason:
        return _Left(str(reason), getattr(reason, "facts", ()), getattr(reason, "shape", None))
    except _Stop as error:
        return _Left("code that only raises", getattr(error, "facts", ()))
    except _STOPS as error:
        return _Left(f"{type(error).__name__}: {error}", getattr(error, "facts", ()))


def read_function(function, given=()):
    """What reading a function of numbers leaves, read once: its operations, and the place of what it gives back.

    For the function of a ``Sequence``: every argument is a number, and so is what it returns, or
    an array or a list of numbers where it sets a ``StateArray``. ``given`` says of each argument
    that is an array (its shape, whether it is the function's own to change), and None of any other.
    """
    if not isinstance(function, types.FunctionType):
        raise Unread("a function that is no plain function of Python")
    found, readings = _kept(function, None, given)
    if found is None:
        found = _reading(lambda which, *how: _function(which, given, *how), function)
        _keep(readings, found, function, given)
    if type(found) is _Left:
        raise Unread(found.why)
    return found


def read_law(function, count, names, shape, given=()):
    """What reading the law of a sampled ``Sequence`` leaves, and the shape its memory keeps; see ``_law``.

    ``given`` says which of its values are arrays, as for ``read_function``.
    """
    if not isinstance(function, types.FunctionType):
        raise Unread("a function that is no plain function of Python")
    readings = _laws.setdefault(function, {})
    for _ in range(5):
        key = count, names, shape, given
        found = readings.get(key)
        if found is None or found.compiled is not function.__code__ or (type(found) is ClassCode and not holds(found)):
            if len(readings) >= _READINGS:
                readings.clear()
            found = readings[key] = _reading(_law, function, count, names, shape, given)
            found.compiled = function.__code__
        if type(found) is _Left:
            if found.shape in (None, shape) or len(memories.kinds(found.shape)) > memories.LARGEST:
                raise Unread(found.why)
            # As one that is given None at its first sample: Python calls it until it has what it goes on with.
            shape = found.shape
            continue
        if found.memory is None:
            return found, None
        was, now = memories.kinds(shape), found.memory[1]
        both = [memories.together(a, b) for a, b in zip(was, now)]
        if None in both:
            raise Unread("a memory that is one kind of number after one sample and another after the next")
        if both == was:
            return found, shape
        shape = memories.with_kinds(shape, both)
    raise Unread("a memory whose numbers keep changing what they are")


def read(function, component, entries=False):
    """What reading ``function`` leaves for ``component``; ``entries`` for a ``dynamics`` that ends with its equations.

    Read once for all the components of which the same facts are true.
    """
    if not isinstance(function, types.FunctionType):
        raise Unread("a method that is no plain function")
    found, readings = _kept(function, component)
    if found is None:
        found = _reading(_method, function, component, entries)
        _keep(readings, found, function)
    if type(found) is _Left:
        raise Unread(found.why)
    return found
