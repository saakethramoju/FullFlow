"""What reading a model leaves behind, kept between runs so that a later run need not read the model again.

Reading the code of a model takes most of the time before a first step: every
component is gone through as Python would run it, and the program text that
comes out is made into machine code. The machine code is kept in the folder of
kept code under the digest of the program text, so a later run loads it; but to
know the program text, the model had to be read again.

Here the rest is kept too: where each value lies in the buffers, what the code
took as fixed, the tables it reads where they lie and the numbers it carries.
A later run that builds the same model is given all of that without reading.

"The same model" is decided as it is inside one process, where code is used
again for as long as everything it took as fixed still holds. Each object the
reading touched is named by the way to it from where the reading started: an
attribute of a component, an item of a list, a name in a module. A later run
goes the same ways in its own model, and what it finds there has to be of the
same class, has to be another object wherever it was another object before,
and has to hold what the code took as fixed, value by value. One difference,
and the model is read as before. The functions the code was read from are
compared by what they do, so an edit that changes no code changes nothing here
and any other edit is seen.

What cannot be named or compared this way is not kept, and the model is read
at every run, as before there was any of this.
"""

from __future__ import annotations

import array
import collections
import ctypes
import functools
import hashlib
import json
import operator
import re
import struct
import sys
import time
import types
import zlib

import numpy as np

from fullflow.System.Component import Component
from fullflow.System.State import State

from . import cache, formulas, jit
from . import context as cx
from .context import (Absent, Context, Field, Guard, ItemKinds, NumberKind, OptionalNumber, Own, Path, Slot,
                      TableShape, _MISSING, _Namespace, _digest, _shallow, check)
from .rates import RateView

# Bumped whenever what is kept changes its form: what an older FullFlow kept is then read past.
VERSION = 1
# False reads every model as before there were images.
ENABLED = True
# How many characters of a reason are kept for whoever asks why a model was read.
_REASON = 200

# What a read counts by value: the same number or name is the same wherever it lies.
_VALUES = (type(None), bool, int, float, str, bytes, complex)
# Values of the standard library that nothing can change, by the module and the name of their
# class: each counts by what it prints as. A class made from one of them is not among them.
_PRINTED = frozenset((("datetime", "date"), ("datetime", "datetime"), ("datetime", "time"),
                      ("datetime", "timedelta"), ("fractions", "Fraction"), ("decimal", "Decimal")))
# Flags of a code object that say where in a file it was compiled; see ``reader._same_code``.
_PLACE = 0x8000000 | 0x20000 | 0x40000 | 0x80000 | 0x100000 | 0x200000 | 0x400000 | 0x1000000
# No object lies this near the start of the memory of a process on any system, so a whole
# number below it under which a dictionary holds something is no number of an object.
_NO_OBJECT = 65536
# A list of more plain values than this is written down by a digest.
_LONG = 256
_PLAIN_ITEMS = (float, int, bool, str, type(None))
# Kinds of dictionary views: what one shows changes with its dictionary.
_VIEWS = (type({}.keys()), type({}.values()), type({}.items()))
# What is program text and is found by its name: a way to one of these through the attribute
# that holds it would say nothing, since whatever lies there now would be the one meant.
_NAMED = (type, types.ModuleType, types.BuiltinFunctionType, np.ufunc, functools._lru_cache_wrapper)
# The steps that lead to something by its name or its class, whatever an attribute holds now.
_SURE = ("r", "n", "m", "g", "dtype", "type", "mro", "own")
# What a class holds in the place of a plain attribute, made by the interpreter itself.
_DESCRIPTORS = (types.GetSetDescriptorType, types.MemberDescriptorType, types.MethodDescriptorType,
                types.WrapperDescriptorType, types.ClassMethodDescriptorType)
# Names that a view of the rates makes from the number of an object; see ``rates.RateView``.
_PREFIXES = ("case", "mode", "known", "history", "accepted")
_NUMBERED = re.compile(r"^(case|mode|known|history|accepted)_(\d+)$")


class Unkept(Exception):
    """What a read left behind cannot be kept, or what was kept does not fit the model at hand."""


def _is_named(value) -> bool:
    return isinstance(value, _NAMED) or type(value).__name__ == "_ArrayFunctionDispatcher"


def _is_printed(value) -> bool:
    """Whether ``value`` is one of the values that count by what they print as; see ``_PRINTED``."""
    kind = type(value)
    return (kind.__module__, kind.__name__) in _PRINTED


def _is_value(value) -> bool:
    """Whether ``value`` is a number, a name or another value that nothing can change."""
    return isinstance(value, _VALUES) or _is_printed(value)


def _field_place(value):
    """The place a named tuple's class reads a field from, where ``value`` is what it holds for the field; else None."""
    kind = type(value)
    if kind.__name__ != "_tuplegetter" or kind.__module__ not in ("collections", "_collections"):
        return None
    try:
        return int(value.__reduce__()[1][0])
    except Exception:  # noqa: BLE001
        return None


def _is_member(value) -> bool:
    """Whether ``value`` is a member of an enumeration that its class has under its name."""
    enum = sys.modules.get("enum")
    if enum is None or not isinstance(value, enum.Enum):
        return False
    name = getattr(value, "_name_", None)
    return isinstance(name, str) and getattr(type(value), "_member_map_", {}).get(name) is value


def _member(value):
    """(the class, the name, the plain value) of a member of an enumeration that is a number or a name itself; else None."""
    enum = sys.modules.get("enum")
    if enum is None or not isinstance(value, enum.Enum) or not isinstance(value, (int, float, str)):
        return None
    kind, name = type(value), getattr(value, "_name_", None)
    if not isinstance(name, str) or getattr(kind, "_member_map_", {}).get(name) is not value:
        return None
    for plain in (bool, int, float, str):
        if isinstance(value, plain):
            return kind, name, plain(value) if plain is not str else str.__str__(value)
    return None


def _kind(value) -> str:
    """The class of ``value`` by where it is defined."""
    kind = type(value)
    return f"{getattr(kind, '__module__', '?')}.{getattr(kind, '__qualname__', kind.__name__)}"


_HEAP_TYPE = 1 << 9


def _own_class(kind) -> bool:
    """Whether the class ``kind`` is one of the model's own: written in Python, in no installed package."""
    if not kind.__flags__ & _HEAP_TYPE:
        return False
    module = sys.modules.get(getattr(kind, "__module__", None))
    names = getattr(module, "__dict__", None)
    # A class of a module that is gone, or of none, is the model's own.
    return names is None or not cx._installed_namespace(names)


def _made(kind, known=None) -> str:
    """How the class ``kind`` is made, where code may depend on it; "" for a class of Python or of a package.

    The classes it is made from, in their order, and what each of the model's
    own holds that decides what Python does with its objects: its functions,
    properties and other such things by their names, and the members of an
    enumeration in their order. Code that asks ``isinstance``, goes through an
    enumeration, compares or calls an object was read with the classes as they
    were then, and assumed nothing about them by itself.
    """
    if known is not None and id(kind) in known:
        return known[id(kind)]
    found = ""
    try:
        mro = kind.__mro__
        if any(_own_class(base) for base in mro):
            parts = [[_kind_of(base) for base in mro], _kind_of(type(kind))]
            for base in mro:
                if not _own_class(base):
                    continue
                held = sorted(name for name, value in vars(base).items()
                              if isinstance(value, type) or callable(value) or hasattr(type(value), "__get__"))
                parts.append([_kind_of(base), [[name, type(vars(base)[name]).__name__] for name in held],
                              list(getattr(base, "_member_names_", ()))
                              if isinstance(getattr(base, "_member_names_", None), list) else []])
            found = hashlib.blake2b(json.dumps(parts).encode(), digest_size=6).hexdigest()
    except Exception:  # noqa: BLE001 - a class that cannot say how it is made is told by its name alone
        found = ""
    if known is not None:
        known[id(kind)] = found
    return found


def _signed(value, known=None) -> str:
    """The class of ``value`` by where it is defined and by how it is made; see ``_made``.

    For a class itself, how that class is made.
    """
    made = _made(value if isinstance(value, type) else type(value), known)
    return f"{_kind(value)}#{made}" if made else _kind(value)


def code_digest(code) -> str:
    """A digest of what a code object does, wherever in a file it was compiled."""
    digest = hashlib.blake2b(digest_size=16)

    def add(code):
        for part in (code.co_code, repr(code.co_names), repr(code.co_varnames), repr(code.co_freevars),
                     repr(code.co_cellvars), repr((code.co_argcount, code.co_posonlyargcount, code.co_kwonlyargcount,
                                                   code.co_flags | _PLACE)),
                     getattr(code, "co_exceptiontable", b"")):
            digest.update(part if isinstance(part, bytes) else part.encode())
            digest.update(b"\0")
        for item in code.co_consts:
            if isinstance(item, types.CodeType):
                digest.update(b"code(")
                add(item)
                digest.update(b")")
            elif isinstance(item, frozenset):
                # What ``x in {...}`` holds: written in the order of its items' own text, since
                # the order a set goes through its items is another one in every process.
                digest.update(("frozenset:" + repr(sorted(f"{type(part).__name__}:{part!r}" for part in item))
                               + "\0").encode())
            else:
                digest.update(f"{type(item).__name__}:{item!r}\0".encode())

    add(code)
    return digest.hexdigest()


# The functions the solver itself looks up on a component before any of its code is read.
_CALLED = ("evaluate_states", "apply_commands", "_apply_command")


def _calls(component):
    """What the solver will call of ``component``, by what each function does and where it is from.

    Which function a component's class holds under these names is found by the
    solver, not by the read, so nothing the read assumes says it. It is part
    of the make: a class of the same name with another method is another make.
    """
    found = []
    held = getattr(component, "__dict__", {})
    for name in _CALLED:
        if name in held:
            raise Unkept("a component that holds a function of its own under a name its class has")
        function = getattr(type(component), name, None)
        if isinstance(function, types.FunctionType):
            if function.__closure__:
                raise Unkept("a method that was made by another function")
            found.append([name, function.__module__, function.__qualname__, code_digest(function.__code__)])
        elif function is None:
            found.append([name, None])
        else:
            raise Unkept("a method that is no plain function")
    return found


def _array_digest(array) -> str:
    data = np.ascontiguousarray(array)
    return hashlib.blake2b(data.view(np.uint8), digest_size=16).hexdigest()


def _inner(owner):
    """The object of the model that an owner of a slot or of an assumption stands for."""
    if type(owner) is _Namespace:
        return owner.namespace
    if type(owner) in (Own, Absent, NumberKind, ItemKinds, TableShape, OptionalNumber):
        return owner.owner
    return owner


def _small(key) -> bool:
    """Whether ``key`` is a whole number too small to be the number of an object in any process."""
    return type(key) is int and -_NO_OBJECT < key < _NO_OBJECT


def _plain_key(key, depth=0) -> bool:
    """Whether a key says the same in every process: a name, a small number, or a tuple of such."""
    if type(key) is str or key is None or type(key) is bool or _small(key):
        return True
    if type(key) is tuple and depth < 4:
        return all(_plain_key(item, depth + 1) for item in key)
    return False


def _listed(key):
    """A tuple of plain keys as lists, as a file holds it."""
    return [_listed(item) if type(item) is tuple else item for item in key]


def _tupled(key):
    """The tuple that ``_listed`` wrote."""
    return tuple(_tupled(item) if type(item) is list else item for item in key)


class Ways:
    """The objects a read touched, each with the way to it from where the read started.

    A way is the number of the object it leads on from and one step: an
    attribute, an item, a name. The objects are numbered in the order they
    were found, so that each way leads on from an object with a lower number.
    """

    def __init__(self, roots=()):
        self.numbers = {}       # id(object) -> its number
        self.rows = []          # [the number it is reached from or -1, the step, its class]
        self.objects = []
        self._waiting = set()   # dictionaries with keys that may be the numbers of objects not yet found
        self._of_class = {}     # id(class) -> the number of an object of it
        self.formulas = {}      # the number of a State made again on its way -> what a context lists of it
        self._classes = {}      # id(class) -> how it is made, as found while these ways were gone
        for name, root in roots:
            if root is not None:
                self._give(root, -1, ["r", name])
        for number in range(len(self.objects)):
            self._inside(number)

    # ---- Finding the ways, where a read is kept ---------------------------------------------
    def _give(self, value, parent, step, held=False):
        """Number ``value`` if it has no number yet; its number where it was given one here, else None.

        ``held`` says that the code read something of ``value`` itself, as the
        parts of a complex number: a number or another value that nothing can
        change gets a number of its own only then.
        """
        if isinstance(value, (np.generic, types.CodeType)) or id(value) in self.numbers:
            return None
        if _is_value(value) and not held:
            return None
        if step[0] not in _SURE and (_is_named(value) or _field_place(value) is not None or isinstance(
                value, (property, staticmethod, classmethod, types.DynamicClassAttribute) + _DESCRIPTORS)):
            # Found by its name, or told by what it is made of: not by where it lies.
            return None
        number = len(self.objects)
        self.numbers[id(value)] = number
        self.rows.append([parent, step, _signed(value, self._classes)])
        self.objects.append(value)
        # An object leads to its class, where the class is not found by its name.
        self._of_class.setdefault(id(type(value)), number)
        return number

    def _inside(self, number, depth=0):
        """Number what lies inside object ``number`` where the way there needs no assumption."""
        value = self.objects[number]
        found = []
        if isinstance(value, (tuple, list)):
            found = [(item, ["i", index]) for index, item in enumerate(value)]
        elif isinstance(value, dict):
            # By name, by a small number, or by a tuple of such. A large number is the number of an
            # object in this process: what lies under it is reached once that object has a way to it.
            for key, item in value.items():
                if type(key) is str or _small(key):
                    found.append((item, ["k", key]))
                elif type(key) is tuple and _plain_key(key):
                    found.append((item, ["kt", _listed(key)]))
                elif type(key) is int and key in self.numbers:
                    found.append((item, ["kid", self.numbers[key]]))
                elif type(key) is int:
                    self._waiting.add(number)
        elif isinstance(value, np.ndarray):
            if value.dtype.hasobject and value.size <= 65536:
                found = [(item, ["flat", index]) for index, item in enumerate(value.flat)]
        elif getattr(type(value), "_fullflow_state_array", False):
            # The States of a group, as the group itself lists them.
            found = [(value._flat_members, ["a", "_flat_members"])]
        elif isinstance(value, types.MethodType):
            found = [(value.__self__, ["a", "__self__"]), (value.__func__, ["a", "__func__"])]
        elif isinstance(value, types.FunctionType):
            found = [(cell, ["c", index]) for index, cell in enumerate(value.__closure__ or ())]
        for item, step in found:
            given = self._give(item, number, step)
            if given is not None and depth < 8:
                self._inside(given, depth + 1)

    def _by_name(self, value):
        """Number a module, a class, a function or a kind of number that is found by its name; its number or None."""
        step = None
        try:
            if isinstance(value, types.ModuleType):
                if sys.modules.get(value.__name__) is value:
                    step = ["m", value.__name__]
            elif isinstance(value, dict):
                name = value.get("__name__")
                if isinstance(name, str) and getattr(sys.modules.get(name), "__dict__", None) is value:
                    step = ["g", name]
                elif isinstance(name, str) and name in sys.modules:
                    # The names a script was run with where its module holds a copy of them, as
                    # in a worker that was started anew and ran the main script again: the
                    # functions of the script still read these. Found through one of them.
                    function = _reads_names(sys.modules[name], value)
                    if function is not None:
                        step = ["gf", name, function]
            elif isinstance(value, np.dtype):
                if np.dtype(value.str) is value:
                    step = ["dtype", value.str]
            elif _is_member(value):
                # A member of an enumeration, under its name in its class.
                kind = type(value)
                name = f"{kind.__qualname__}.{value._name_}"
                if "<locals>" not in name and _named(kind.__module__, name) is value:
                    step = ["n", kind.__module__, name]
            else:
                # A property is found under the name of the function it reads with.
                named = value.fget if isinstance(value, (property, types.DynamicClassAttribute)) else value
                module = getattr(named, "__module__", None)
                name = getattr(named, "__qualname__", None)
                if isinstance(module, str) and isinstance(name, str) and "<locals>" not in name:
                    found = _named(module, name)
                    if found is value:
                        step = ["n", module, name]
                    elif isinstance(value, type) and module == "builtins":
                        # A kind that Python has no name for among its built-in names, as that of
                        # ``None`` or of a function: ``types`` has it under one.
                        for other in sorted(vars(types)):
                            if vars(types)[other] is value:
                                step = ["n", "types", other]
                                break
                    else:
                        # The function behind a property, or the one a wrapper stands for.
                        for part in ("fget", "fset", "fdel", "__wrapped__", "func"):
                            if getattr(found, part, None) is value:
                                step = ["n", module, name, part]
                                break
        except Exception:
            step = None
        parent = -1
        if step is None and isinstance(value, type):
            # A class that its module no longer has under its name, as where an object of it took
            # the name: the class of an object that was found, or one that such a class is made from.
            if id(value) in self._of_class:
                parent, step = self._of_class[id(value)], ["type"]
            else:
                for number, other in enumerate(self.objects):
                    if isinstance(other, type) and value in other.__mro__:
                        parent, step = number, ["mro", other.__mro__.index(value)]
                        break
        if step is None and isinstance(value, (types.FunctionType, property)):
            # A function or a property that a class holds, where the class is not found by its name either.
            name = getattr(value.fget if isinstance(value, property) else value, "__name__", None)
            for number in list(self._of_class.values()) if name is not None else ():
                for klass in type(self.objects[number]).__mro__:
                    part = _held_as(klass.__dict__.get(name), value)
                    if part is not None:
                        holder = self._by_name(klass)
                        if holder is not None:
                            parent, step = holder, ["own", name] + ([part] if part else [])
                        break
                if step is not None:
                    break
        if step is None:
            return None
        number = self._give(value, parent, step)
        if number is not None and step[0] not in ("m", "g"):
            # Not into a module: what it holds under its names is found when the code is seen to have read it.
            self._inside(number)
        return self.numbers.get(id(value))

    def learn(self, contexts):
        """Number what the assumptions of ``contexts`` lead to, until nothing new is found."""
        # What the code read something of.
        owners = {id(_inner(guard.owner)) for context in contexts for guard in context.guards.values()}
        for _ in range(64):
            before = len(self.objects)
            for context in contexts:
                for guard in context.guards.values():
                    owner = _inner(guard.owner)
                    number = self.numbers.get(id(owner))
                    if number is None:
                        number = self._by_name(owner)
                        if number is None:
                            continue
                    wrapped = type(guard.owner) in (Own, Absent, NumberKind, ItemKinds, TableShape) \
                        or isinstance(guard.owner, RateView)
                    value = guard.value
                    if wrapped or value is _MISSING:
                        continue
                    if _is_value(value):
                        if id(value) in owners and type(guard.owner) is not _Namespace:
                            # A value that the code read a part of, as ``z.imag``: reached through
                            # the attribute that holds it, where what it is counts as well.
                            self._give(value, number, ["a", guard.name], True)
                        continue
                    if id(value) not in self.numbers and self._by_name(value) is None:
                        # What the attribute holds is reached through it.
                        step = ["k", guard.name] if type(guard.owner) is _Namespace else ["a", guard.name]
                        given = self._give(value, number, step)
                        if given is not None:
                            self._inside(given)
                # A State that follows a formula, made while the code was read: made again by the
                # same function, of what that was given, wherever the ways are gone again.
                for made, function, given, named in getattr(context, "formulas", ()):
                    if id(made) in self.numbers:
                        continue
                    kind, name = formulas.makers()[function]
                    written = [formulas.recipe(record, self.numbers) for record in given]
                    also = {key: formulas.recipe(record, self.numbers) for key, record in named.items()}
                    states = [part[1] for part in written if part is not None and part[0] == "o"]
                    if not states or any(part is None for part in written) or any(
                            part is None for part in also.values()):
                        # Something it was given has no number, or none yet.
                        continue
                    found = self._give(made, states[0], ["f", kind, name, written, also])
                    if found is not None:
                        # A State of the code's own that stands for something it was given: found
                        # by its place among what the function was given, whether or not the
                        # code went on to read the formula.
                        for place, record in list(enumerate(given)) + list(named.items()):
                            if record[0] == "p":
                                self._give(record[1], found, ["fp", place])
                        self._inside(found)
            for number in sorted(self._waiting):
                self._waiting.discard(number)
                self._inside(number)
            if len(self.objects) == before:
                return

    def number(self, value) -> int:
        """The number of ``value``."""
        number = self.numbers.get(id(value))
        if number is None:
            number = self._by_name(value)
        if number is None:
            raise Unkept(f"no way to a {_kind(value)}")
        return number

    # ---- Going the ways, where a read is taken up again -------------------------------------
    @classmethod
    def followed(cls, rows, roots):
        """The objects that the ways of ``rows`` lead to from ``roots``, of the classes they had."""
        ways = cls()
        ways.follow(rows, roots)
        return ways

    def follow(self, rows, roots):
        """Go the ways of ``rows`` from ``roots`` and from the objects found so far, numbering on from them."""
        named = dict(roots)
        for parent, step, kind in rows:
            number = len(self.objects)
            try:
                if parent < 0:
                    value = _start(step, named)
                elif step[0] == "kid":
                    # Under the number that the object has in this process.
                    value = _item(self.objects[parent], id(self.objects[step[1]]))
                elif step[0] == "f":
                    value, self.formulas[number] = _formula(step, self.objects)
                elif step[0] == "fp":
                    _, given, also = self.formulas[parent]
                    how, value = given[step[1]] if type(step[1]) is int else also[step[1]]
                    if how != "p":
                        raise Unkept("a State of the code's own where none was")
                else:
                    value = _step(self.objects[parent], step)
            except Unkept:
                raise
            except Exception as error:
                raise Unkept(f"the way {step} leads nowhere ({type(error).__name__})") from None
            if _signed(value, self._classes) != kind:
                other = Unkept(f"a {_kind(value)} where a {kind.partition('#')[0]} was"
                               if _kind(value) != kind.partition("#")[0] else f"a {_kind(value)} that is made another way")
                # Which object it is, for telling the models of a make apart; see ``_names``.
                other.told = (["kind", number], "")
                raise other
            if not isinstance(value, (tuple, frozenset, str, bytes, np.dtype)) and not _is_value(value):
                other = self.numbers.get(id(value))
                if other is not None:
                    # Two objects before, one now: the code kept them apart.
                    raise Unkept(f"one {kind} where two were")
                self.numbers[id(value)] = number
            self.rows.append([parent, step, kind])
            self.objects.append(value)

    def more(self, roots):
        """Number what further ``roots`` lead to, after the objects found so far."""
        first = len(self.objects)
        for name, root in roots:
            if root is not None:
                self._give(root, -1, ["r", name])
        for number in range(first, len(self.objects)):
            self._inside(number)

    def back(self, count):
        """Forget the objects numbered ``count`` and above."""
        for number in range(count, len(self.objects)):
            if self.numbers.get(id(self.objects[number])) == number:
                del self.numbers[id(self.objects[number])]
        del self.objects[count:], self.rows[count:]
        self._of_class = {kind: number for kind, number in self._of_class.items() if number < count}
        self._waiting = {number for number in self._waiting if number < count}
        self.formulas = {number: listed for number, listed in self.formulas.items() if number < count}


def _formula(step, objects):
    """(the State that follows a formula, as it was made while the code was read; what a context lists of it)."""
    try:
        function = formulas.function_of(step[1], step[2])
        given = [formulas.given_again(written, objects) for written in step[3]]
        named = {name: formulas.given_again(written, objects) for name, written in step[4].items()}
        made = formulas.make(function, [value for value, _ in given],
                             {name: value for name, (value, _) in named.items()})
    except formulas.NotMade as error:
        raise Unkept(str(error)) from None
    if made is NotImplemented:
        raise Unkept("arithmetic that gives nothing")
    return made, (function, [record for _, record in given], {name: record for name, (_, record) in named.items()})


def _formulas(ways, first=0):
    """The States that follow a formula on the ways numbered ``first`` and above, as a context lists them."""
    return [(ways.objects[number],) + ways.formulas[number] for number in sorted(ways.formulas) if number >= first]


def _held_as(held, function):
    """How a class holds ``function`` under a name: "" as it is, the part of a property, or None if it does not."""
    if isinstance(held, (staticmethod, classmethod)):
        held = held.__func__
    if held is function:
        return ""
    for part in ("fget", "fset", "fdel", "__wrapped__", "func"):
        if held is not None and getattr(held, part, None) is function:
            return part
    return None


def _named(module, name):
    """What ``module`` has under the dotted ``name``; a function as its class holds it."""
    found = sys.modules.get(module)
    if found is None:
        return None
    for part in name.split("."):
        if isinstance(found, type):
            held = None
            for klass in found.__mro__:
                if part in klass.__dict__:
                    held = klass.__dict__[part]
                    break
            if isinstance(held, (staticmethod, classmethod)):
                held = held.__func__
            found = held if held is not None else getattr(found, part, None)
        else:
            found = getattr(found, part, None)
        if found is None:
            return None
    return found


def _reads_names(module, names):
    """The dotted name of a function of ``module`` that reads its globals from ``names``; None if there is none."""
    for name in sorted(vars(module)):
        held = vars(module)[name]
        if isinstance(held, types.FunctionType):
            if held.__globals__ is names and held.__qualname__ == name:
                return name
        elif isinstance(held, type) and held.__module__ == module.__name__ and held.__qualname__ == name:
            for part in sorted(vars(held)):
                function = vars(held)[part]
                if isinstance(function, (staticmethod, classmethod)):
                    function = function.__func__
                if isinstance(function, types.FunctionType) and function.__globals__ is names \
                        and _named(module.__name__, f"{name}.{part}") is function:
                    return f"{name}.{part}"
    return None


def _start(step, roots):
    kind = step[0]
    if kind == "r":
        if step[1] not in roots or roots[step[1]] is None:
            raise Unkept(f"nothing to start from under {step[1]}")
        return roots[step[1]]
    if kind == "m":
        return sys.modules[step[1]]
    if kind == "g":
        return sys.modules[step[1]].__dict__
    if kind == "gf":
        found = _named(step[1], step[2])
        if not isinstance(found, types.FunctionType) or found.__globals__.get("__name__") != step[1]:
            raise Unkept(f"no function {step[1]}.{step[2]}")
        return found.__globals__
    if kind == "dtype":
        return np.dtype(step[1])
    if kind == "n":
        found = _named(step[1], step[2])
        if found is not None and len(step) > 3:
            found = getattr(found, step[3], None)
        if found is None:
            raise Unkept(f"no {step[1]}.{step[2]}")
        return found
    raise Unkept(f"no start of the kind {kind}")


def _item(value, key):
    """``value[key]`` of a dictionary, without having one that makes missing items make this one."""
    if not isinstance(value, dict):
        raise Unkept("no dictionary to take an item of")
    if not dict.__contains__(value, key):
        raise Unkept("a dictionary without the item that was there")
    return dict.__getitem__(value, key)


def _attribute(value, name):
    """``value.name`` where the object or its class holds it: a class that answers for any name is not asked."""
    held = getattr(value, "__dict__", None)
    if type(held) is dict and name in held and not isinstance(value, type):
        return held[name]
    for klass in (value.__mro__ if isinstance(value, type) else type(value).__mro__):
        if name in klass.__dict__:
            return getattr(value, name)
    if isinstance(value, (types.MethodType, types.FunctionType, types.CellType, functools.partial, property,
                          types.DynamicClassAttribute)) or type(value).__module__.startswith("fullflow."):
        return getattr(value, name)
    raise Unkept(f"nothing under {name} any more")


def _step(value, step):
    kind = step[0]
    if kind == "a":
        return _attribute(value, step[1])
    if kind == "i":
        if not isinstance(value, (tuple, list)):
            raise Unkept("no list to take an item of")
        return value[step[1]]
    if kind == "k":
        return _item(value, step[1])
    if kind == "kt":
        return _item(value, _tupled(step[1]))
    if kind == "kid":
        raise Unkept("a step that needs the objects found so far")
    if kind == "c":
        return value.__closure__[step[1]]
    if kind == "own":
        held = value.__dict__[step[1]]
        if isinstance(held, (staticmethod, classmethod)):
            held = held.__func__
        return getattr(held, step[2]) if len(step) > 2 else held
    if kind == "type":
        return type(value)
    if kind == "mro":
        return value.__mro__[step[1]]
    if kind == "flat":
        if not isinstance(value, np.ndarray) or not value.dtype.hasobject:
            raise Unkept("no array of objects to take an item of")
        return value.flat[step[1]]
    raise Unkept(f"no step of the kind {kind}")


# ---- What a value is, written so that another process can compare ----------------------------
def mark(value, ways, depth=0, own=False):
    """``value`` as numbers, names and lists that say the same in every process.

    A number or a name by itself, an array by a digest of its numbers, a code
    object by a digest of what it does, a list by its items, and any other
    object by its number among the objects the read touched. ``own`` says
    that the value is one FullFlow itself keeps: only there does a large whole
    number stand for the object whose number it is in this process. In a
    value of the model it is a number like any other, which the code may
    have worked with.
    """
    if value is _MISSING:
        return ["missing"]
    kind = type(value)
    if value is None or kind is bool or kind is str:
        return ["l", value]
    if kind is int:
        if own and not _small(value) and value in ways.numbers:
            # The number of an object in this process, as a signature made of such numbers holds it.
            return ["id", ways.numbers[value]]
        return ["l", value] if -2**53 < value < 2**53 else ["I", str(value)]
    if kind is float:
        return ["f", value.hex()]
    if kind is bytes:
        return ["b", value.hex()]
    if kind is complex:
        return ["x", value.real.hex(), value.imag.hex()]
    if _is_printed(value):
        return ["v", _kind(value), repr(value)]
    member = _member(value)
    if member is not None:
        # A member of an enumeration that is a number or a name itself: which one, and what it is worth.
        return ["member", _kind(value), member[1], mark(member[2], ways, depth + 1)]
    place = _field_place(value)
    if place is not None:
        return ["field", place]
    if depth > 12:
        raise Unkept("a value that holds too much inside itself")
    if kind is Field:
        return ["F", str.__str__(value)]
    if kind is Path:
        return ["P", [mark(item, ways, depth + 1, own) for item in value]]
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            if value.size > 65536:
                raise Unkept("a large array of objects")
            return ["N", list(value.shape), [mark(item, ways, depth + 1, own) for item in value.flat]]
        return ["n", value.dtype.str, list(value.shape), _array_digest(value)]
    if isinstance(value, np.generic):
        return ["g", value.dtype.str, value.tobytes().hex()]
    if isinstance(value, np.dtype):
        return ["dt", value.str]
    if isinstance(value, types.CodeType):
        return ["c", code_digest(value)]
    # What holds other values counts by what it holds, item by item, whatever class it is of: the
    # code read the items from it as it lay there, with nothing assumed of each by itself.
    held = None
    if isinstance(value, (tuple, list, collections.deque)):
        kinds = set(map(type, value)) if len(value) > _LONG else None
        if kinds == {float}:
            # A long list of floats by a digest of their bits, which tells 0.0 from -0.0.
            held = ["floats", len(value), hashlib.blake2b(np.array(value, dtype=np.float64).tobytes(),
                                                          digest_size=16).hexdigest()]
        elif kinds and kinds.issubset(_PLAIN_ITEMS):
            # A long list of numbers and names by a digest of what it prints as, which tells 1 from 1.0 as well.
            held = ["long", len(value), hashlib.blake2b(repr(list(value)).encode(), digest_size=16).hexdigest()]
        else:
            held = [mark(item, ways, depth + 1, own) for item in value]
        if isinstance(value, collections.deque):
            held = [value.maxlen, held]
    elif isinstance(value, (dict, types.MappingProxyType)):
        held = [[_key(key, ways, depth, own), mark(item, ways, depth + 1, own)] for key, item in value.items()]
    elif isinstance(value, (set, frozenset)):
        # In the order the set goes through its items: code that goes through them depends on it,
        # and it is another order in another process wherever the items are names.
        held = [mark(item, ways, depth + 1, own) for item in value]
    elif isinstance(value, _VIEWS):
        held = [mark(item, ways, depth + 1, own) for item in value]
    elif isinstance(value, array.array):
        held = [value.typecode, hashlib.blake2b(value.tobytes(), digest_size=16).hexdigest()]
    elif isinstance(value, bytearray):
        held = bytes(value).hex()
    elif isinstance(value, range):
        held = [value.start, value.stop, value.step]
    elif isinstance(value, slice):
        held = [mark(part, ways, depth + 1, own) for part in (value.start, value.stop, value.step)]
    if held is not None:
        if kind is tuple:
            return ["t", held]
        if kind is list:
            return ["L", held]
        if kind is dict:
            return ["D", held]
        return ["C", _kind(value), held]
    if isinstance(value, (int, float, str, bytes)):
        # A number or a name of a class of its own, as a truth value of NumPy's or a unit.
        raise Unkept(f"a {_kind(value)}")
    if isinstance(value, types.MethodType):
        return ["M", mark(value.__func__, ways, depth + 1), mark(value.__self__, ways, depth + 1)]
    if isinstance(value, functools.partial):
        return ["partial", mark(value.func, ways, depth + 1), mark(value.args, ways, depth + 1),
                mark(value.keywords, ways, depth + 1)]
    if isinstance(value, (property, types.DynamicClassAttribute)):
        return ["property" if isinstance(value, property) else "dynamic"] + [
            mark(part, ways, depth + 1, own) for part in (value.fget, value.fset, value.fdel)]
    if isinstance(value, (staticmethod, classmethod)):
        return [type(value).__name__, mark(value.__func__, ways, depth + 1)]
    if isinstance(value, _DESCRIPTORS):
        return ["descriptor", type(value).__name__, _kind_of(getattr(value, "__objclass__", None)),
                getattr(value, "__name__", "")]
    if isinstance(value, (types.MethodWrapperType, types.BuiltinMethodType)) \
            and not isinstance(getattr(value, "__self__", None), (types.ModuleType, type(None))):
        # A method of a built-in kind, bound to its object.
        return ["bound", value.__name__, mark(value.__self__, ways, depth + 1)]
    if isinstance(value, operator.itemgetter):
        return ["itemgetter", repr(value)]
    if _is_named(value):
        number = ways._by_name(value)
        if number is None or ways.rows[number][1][0] not in _SURE:
            raise Unkept(f"a {_kind(value)} that is not found by its name")
        return ["o", number]
    # Anything else is an object that is told from others by which object it is: the one at the
    # end of its way. What the code read of it, it assumed attribute by attribute, and its
    # class is looked at where the way is gone again.
    if not (isinstance(value, (State, Component, types.FunctionType, types.CellType)) or type(value) is object
            or type(value).__module__.startswith("fullflow.") or cx._fields(value) is not None):
        raise Unkept(f"a {_kind(value)}, which is not told by its attributes")
    number = ways.numbers.get(id(value))
    if number is None:
        number = ways._by_name(value)
    if number is None:
        raise Unkept(f"a {_kind(value)} that nothing leads to")
    return ["o", number]


def _kind_of(kind) -> str:
    return f"{getattr(kind, '__module__', '?')}.{getattr(kind, '__qualname__', '?')}"


def _code_mark(function):
    """What a function does and where it is from: the code is read with the names of its own module."""
    return ["code", code_digest(function.__code__), str(function.__module__), str(function.__qualname__),
            str(function.__globals__.get("__name__"))]


def _key(key, ways, depth, own=False):
    """``mark`` for the key of a dictionary; see ``mark`` for ``own``."""
    if own and type(key) is int and not _small(key):
        number = ways.numbers.get(key)
        if number is not None:
            return ["id", number]
        if not -2**31 < key < 2**31:
            raise Unkept("a dictionary with a large number for a key")
    return mark(key, ways, depth + 1, own)


def _own(owner) -> bool:
    """Whether what ``owner`` holds is FullFlow's own to keep: where numbers of objects are written, they are that."""
    # The solvers and the engine: not a State or a Component, which hold what the model gave them.
    return type(_inner(owner)).__module__.startswith(("fullflow.Solvers.", "fullflow.Engine."))


def _same_mark(a, b) -> bool:
    return json.dumps(a) == json.dumps(b)


# ---- Keeping a read ------------------------------------------------------------------------
def _owner(owner, ways):
    """How to get the owner of a slot or of an assumption again."""
    kind = type(owner)
    if kind is _Namespace:
        return ["ns", ways.number(owner.namespace)]
    if kind is Own:
        return ["Own", ways.number(owner.owner), owner.name]
    if kind is Absent:
        return ["Absent", ways.number(owner.owner), owner.name]
    if kind is NumberKind:
        return ["NumberKind", ways.number(owner.owner), owner.name]
    if kind is ItemKinds:
        return ["ItemKinds", ways.number(owner.owner), owner.name]
    if kind is TableShape:
        return ["TableShape", ways.number(owner.owner), owner.name, mark(owner.index, ways)]
    if kind is OptionalNumber:
        return ["OptionalNumber", ways.number(owner.owner), owner.name]
    if kind.__module__.startswith("fullflow.Engine.compiler.context"):
        raise Unkept(f"an owner of the kind {kind.__name__}")
    return ["o", ways.number(owner)]


def _name(owner, name, ways):
    """A name as it is, or the object whose number a view of the rates made it from."""
    if isinstance(owner, RateView):
        found = _NUMBERED.match(name)
        if found is not None:
            number = ways.numbers.get(int(found.group(2)))
            if number is None:
                raise Unkept("a rate of something that nothing leads to")
            return [found.group(1), number]
    return name


def _rate_value(value, ways):
    """What a view of the rates gave, with the numbers of objects in it named by the objects."""
    if type(value) is tuple:
        items = []
        for item in value:
            if type(item) is int and item in ways.numbers:
                items.append(["id", ways.numbers[item]])
            else:
                items.append(mark(item, ways))
        return ["rate", items]
    return mark(value, ways)


def describe(compiled, contexts, ways, slots, text, before=None):
    """What the read that made ``contexts`` left behind, as a dictionary of plain values.

    ``slots`` are the keys of the slots it made, in their order. ``before`` is
    how far the layout had grown where the read began in a layout that held
    something already: what is written down is then what the read added.
    """
    layout = compiled.layout
    if layout.outside or layout.outside_list or layout.network_readers:
        raise Unkept("a function that runs in Python")
    if compiled.python_steps or compiled.load_steps:
        raise Unkept("a component that runs in Python")
    if compiled.cache.__dict__.get("_varying_attributes") or compiled.cache.__dict__.get("_widened"):
        raise Unkept("values that are read as the code runs")
    if any(context.varying_reads for context in contexts):
        raise Unkept("values that are read as the code runs")
    if any(getattr(context, "numbered", False) for context in contexts):
        raise Unkept("code that asks for the number an object has in this process")
    if layout.choices or layout.held:
        raise Unkept("a State that holds one of several texts, which the code that runs decides")
    ways.learn(contexts)
    # A slot is named by its place among all the slots of the layout, in the order they were made.
    place = {key: index for index, key in enumerate(layout.slots)}
    kept_slots = []
    logged = set(layout.slot_log)
    for key in slots:
        slot = layout.slots[key]
        try:
            how = _owner(slot.owner, ways)
        except Unkept as why:
            labels = getattr(slot.owner, "labels", ())
            raise Unkept(f"{why}, which holds {slot.name} in the buffers ({', '.join(labels[:2])})") from None
        kept_slots.append([how, _name(slot.owner, slot.name, ways), slot.kind, list(slot.shape),
                           slot.buffer, slot.offset, key in logged, key in layout.soft, key in layout.any_number])

    def spot(key):
        if key not in place:
            raise Unkept("a place in the buffers that is gone")
        return place[key]

    guards = []
    for context in contexts:
        found = []
        for key, guard in context.guards.items():
            owner = guard.owner
            if isinstance(owner, RateView):
                value = _rate_value(guard.value, ways)
            elif guard.name == "__code__" and isinstance(owner, types.FunctionType):
                value = _code_mark(owner)
            else:
                try:
                    value = mark(guard.value, ways, 0, _own(owner))
                except Unkept as why:
                    raise Unkept(f"{why} under {guard.name} of a {_kind(_inner(owner))}") from None
            try:
                tail = [_name(owner, part, ways) if type(part) is str else mark(part, ways) for part in key[1:]]
                found.append([tail, _owner(owner, ways), _name(owner, guard.name, ways), value,
                              guard.digest is not None])
            except Unkept as why:
                raise Unkept(f"{why}, which holds {guard.name}") from None
        guards.append(found)

    def keys(found, context):
        """Keys of attributes, each with the object it is an attribute of."""
        kept = []
        for key in found:
            guard = context.guards.get(key)
            owner = _inner(guard.owner) if guard is not None else layout.owners.get(key[0])
            if owner is None or id(owner) != key[0]:
                owner = next((other for other in ways.objects if id(other) == key[0]), None)
            if owner is None:
                raise Unkept("an attribute of something that nothing leads to")
            kept.append([ways.number(owner), [_name(owner, part, ways) if type(part) is str else mark(part, ways)
                                              for part in key[1:]]])
        # They are a set, which goes through its items in another order in every process: what is
        # written is the same for the same model, and so are the names made from it.
        kept.sort(key=lambda item: json.dumps(item, sort_keys=True, default=str))
        return kept

    written, writes, views = layout.written_log, layout.writes.items(), list(layout.views.values())
    if before is not None:
        written = written[before.written:]
        writes = [(key, count - before.writes.get(key, 0)) for key, count in writes
                  if count != before.writes.get(key, 0)]
        views = views[before.views:]
    record = {
        "version": VERSION,
        "ways": ways.rows,
        "slots": kept_slots,
        "written": [spot(key) for key in written if key in place],
        "writes": [[spot(key), count] for key, count in writes],
        "views": [[ways.number(view.owner), view.name] for view in views],
        "sizes": dict(layout.sizes),
        "guards": guards,
        "known": [keys(context.known_reads, context) for context in contexts],
        "source": [keys(context.source_reads, context) for context in contexts],
        "tables": [[[_owner(owner, ways), name, mark(index, ways)] for owner, name, index, _ in context.tables]
                   for context in contexts],
        "links": [list(context.links) for context in contexts],
        "constants": [len(context.constants) for context in contexts],
        "in_place": [bool(context.in_place) for context in contexts],
        "text": len(text),
    }
    return record


def pack(record, text, constants) -> bytes:
    """A record, the program text and the arrays the code carries, as bytes."""
    parts = [zlib.compress(text.encode(), 1)] + [np.ascontiguousarray(data, dtype=float).tobytes() for data in constants]
    head = json.dumps({"record": record, "shapes": [list(data.shape) for data in constants],
                       "sizes": [len(part) for part in parts]}, separators=(",", ":")).encode()
    return struct.pack("<I", len(head)) + head + b"".join(parts)


def unpack(data):
    """(record, text, constants) from ``pack``; None when the bytes are not what it wrote."""
    try:
        (size,) = struct.unpack_from("<I", data)
        head = json.loads(data[4:4 + size])
        position = 4 + size
        parts = []
        for length in head["sizes"]:
            parts.append(data[position:position + length])
            position += length
        if position != len(data) or len(parts) != len(head["shapes"]) + 1:
            return None
        record = head["record"]
        if not isinstance(record, dict) or record.get("version") != VERSION:
            return None
        text = zlib.decompress(parts[0]).decode()
        constants = []
        for shape, part in zip(head["shapes"], parts[1:]):
            array = np.frombuffer(part, dtype=float).reshape(shape).copy()
            array.setflags(write=False)
            constants.append(array)
        return record, text, constants
    except (ValueError, KeyError, TypeError, struct.error, zlib.error, UnicodeDecodeError, RecursionError):
        return None


# ---- Taking a read up again ----------------------------------------------------------------
class Taken:
    """A kept read, fitted to the model at hand: everything is looked at first, and only then is anything changed."""


    def __init__(self, compiled, record, ways):
        self.compiled = compiled
        self.record = record
        self.ways = ways
        self.layout = compiled.layout
        self._owners = {}

    def owner(self, how):
        """The owner of a slot or of an assumption that ``how`` says how to get."""
        key = json.dumps(how)
        found = self._owners.get(key)
        if found is not None:
            return found
        kind = how[0]
        inner = self.ways.objects[how[1]]
        if kind == "o":
            found = inner
        elif kind == "ns":
            found = _Namespace(inner)
        elif kind == "Own":
            found = Own(inner, how[2])
        elif kind == "Absent":
            found = Absent(inner, how[2])
        elif kind == "NumberKind":
            found = NumberKind(inner, how[2])
        elif kind == "ItemKinds":
            found = ItemKinds(inner, how[2])
        elif kind == "TableShape":
            found = TableShape(inner, how[2], unmark(how[3], self.ways))
        elif kind == "OptionalNumber":
            views = self.layout.views
            found = views.get((id(inner), how[2]))
            if found is None:
                found = OptionalNumber(inner, how[2])
        else:
            raise Unkept(f"no owner of the kind {kind}")
        self._owners[key] = found
        return found

    def name(self, name):
        if isinstance(name, list):
            return f"{name[0]}_{id(self.ways.objects[name[1]])}"
        return name

    def part(self, kept):
        """One part of a key after its first: a name, a numbered name, or a value."""
        if isinstance(kept, str):
            return kept
        if len(kept) == 2 and isinstance(kept[0], str) and isinstance(kept[1], int) and kept[0] in _PREFIXES:
            return self.name(kept)
        return unmark(kept, self.ways)

    def guard(self, kept):
        """The assumption ``kept`` says, made on the model at hand; ``Unkept`` where it does not hold there."""
        tail, how, name, value, digested = kept
        owner = self.owner(how)
        name = self.name(name)
        inner = _inner(owner)
        key = (id(inner),) + tuple(self.part(part) for part in tail)
        try:
            now = owner.get(name) if type(owner) is _Namespace else getattr(owner, name, _MISSING)
        except Exception as error:
            raise Unkept(f"{name} cannot be asked for ({type(error).__name__})") from None
        if value[0] == "o":
            # An object: the very one that its own way leads to. One that only equals it will not
            # do here: where two components held one object and now hold one each, the code
            # still has one place for what both of them read.
            expected = self.ways.objects[value[1]]
            guard = Guard(owner, name, expected, None)
            if not _holds(guard) or (_as_it_is(owner) and now is not expected):
                other = Unkept(f"another object under {name} of a {_kind(inner)}")
                # Which attribute it is, and which object it held; see ``_names``.
                other.told = (how, name, value[1])
                raise other
            return key, guard
        if value[0] == "rate":
            expected = tuple(id(self.ways.objects[item[1]]) if item[0] == "id" else unmark(item, self.ways)
                             for item in value[1])
            guard = Guard(owner, name, expected, None)
            if not _holds(guard):
                raise Unkept(f"another rate under {name}")
            return key, guard
        try:
            found = _code_mark(owner) if value[0] == "code" else mark(now, self.ways, 0, _own(owner))
        except Unkept:
            other = Unkept(f"another kind of value under {name} of a {_kind(inner)}")
            other.told = (how, name)
            raise other from None
        if not _same_mark(found, value):
            other = Unkept(f"another value under {name} of a {_kind(inner)}")
            # Which attribute it is, for telling the models of this make apart; see ``_names``.
            other.told = (how, name)
            raise other
        digest = None
        if digested:
            # Made as reading makes it; see ``Context._guard``.
            if isinstance(now, np.ndarray):
                digest = _digest(now)
            else:
                digest = _shallow(now, 0, {} if isinstance(owner, State) else None)
        return key, Guard(owner, name, now, digest)


def _as_it_is(owner) -> bool:
    """Whether an assumption about ``owner`` is about what one of its attributes holds, and not about a view of it."""
    return type(owner) not in (Own, Absent, NumberKind, ItemKinds, TableShape, OptionalNumber) \
        and not isinstance(owner, RateView)


def _holds(guard) -> bool:
    try:
        return bool(check(guard))
    except Exception:
        return False


def unmark(kept, ways):
    """The value that ``mark`` wrote down, for the kinds that a key or a table's place is made of."""
    kind = kept[0]
    if kind == "l":
        return kept[1]
    if kind == "I":
        return int(kept[1])
    if kind == "f":
        return float.fromhex(kept[1])
    if kind == "b":
        return bytes.fromhex(kept[1])
    if kind == "F":
        return Field(kept[1])
    if kind == "P":
        return Path(unmark(item, ways) for item in kept[1])
    if kind == "t":
        return tuple(unmark(item, ways) for item in kept[1])
    if kind == "o":
        return ways.objects[kept[1]]
    if kind == "missing":
        return _MISSING
    raise Unkept(f"no value of the kind {kind} to make again")


# ---- The rows of a model -------------------------------------------------------------------
_stamped = None


def _stamp() -> str:
    """A mark of FullFlow's own files as they are now: another one after any of them was changed."""
    global _stamped
    if _stamped is None:
        import os

        import fullflow

        found = []
        top = os.path.dirname(os.path.abspath(fullflow.__file__))
        for folder, _, files in os.walk(top):
            for name in files:
                if name.endswith(".py"):
                    try:
                        status = os.stat(os.path.join(folder, name))
                    except OSError:
                        continue
                    found.append((os.path.relpath(os.path.join(folder, name), top), status.st_size, status.st_mtime_ns))
        _stamped = hashlib.sha256(repr(sorted(found)).encode()).hexdigest()
    return _stamped


def dropped(compiled) -> bool:
    """Remove what was kept under the name that the rows of ``compiled`` were taken from or kept under.

    True where they had been taken. Called for code that gave other numbers
    than Python: nothing starts from what was kept of it again.
    """
    found = compiled.image
    if found is None or found[0] not in ("taken", "kept"):
        return False
    cache.remove(found[1])
    return found[0] == "taken"


def rows_key(compiled):
    """The name under which the rows of a model of this make are kept, or None where none are."""
    if not ENABLED or compiled.steady or cache.folder() is None:
        return None
    try:
        import scipy

        program, held = compiled.program, compiled.cache
        make = [[[_kind(component), _calls(component)] for component in block.components] + [bool(block.cyclic)]
                for block in program.blocks]
        parts = ["rows", VERSION, _stamp(), jit.identity(), list(sys.version_info[:3]), np.__version__,
                 scipy.__version__, bool(compiled.fold_numbers), len(compiled.unknowns), make,
                 str(getattr(getattr(held, "network", None), "name", ""))]
        return hashlib.sha256(json.dumps(parts).encode()).hexdigest()
    except Exception:
        return None


def _roots(compiled):
    """Where the reading of the rows of ``compiled`` starts from, by name."""
    from fullflow.Solvers import rates

    from .rates import rate_view

    held, program = compiled.cache, compiled.program
    network = getattr(held, "network", None)
    context = rates.context_for(network) if network is not None else None
    return [
        ("cache", held), ("network", network),
        ("components", [list(block.components) for block in program.blocks]),
        ("blocks", [program._namespace.get(f"b{number}") if block.cyclic else None
                    for number, block in enumerate(program.blocks)]),
        ("unknowns", list(compiled.unknowns)),
        ("inputs", compiled.consistency_inputs),
        ("items", list(getattr(held, "transient_items", ()))),
        ("rates", context), ("view", rate_view(context) if context is not None else None),
        ("nodes", list(context.nodes) if context is not None else []),
        # What each derivative is taken of: a formula has no other name.
        ("sources", [node.source for node in context.nodes] if context is not None else []),
    ]


def _constants(context, ways):
    """Each array the code carries: the array of the model it is a copy of, or the numbers themselves."""
    kept, blobs = [], []
    sources = getattr(context, "constant_sources", None) or [None] * len(context.constants)
    for data, source in zip(context.constants, sources):
        number = ways.numbers.get(id(source)) if source is not None else None
        if number is not None and source.shape == data.shape and source.dtype.kind in "biuf":
            kept.append(["way", number, _array_digest(source)])
        else:
            kept.append(["blob", len(blobs)])
            blobs.append(data)
    return kept, blobs


# Models of one make may hold other values each: a script builds a nominal case and another
# one, or a number in it is edited between two runs. Where a kept model did not fit because an
# attribute held another value, that attribute is noted for the make as one that tells its
# models apart, and each model is kept under a name made of the make and of what the model
# holds there: a model then finds its own among those kept, whatever the others hold. At
# most this many attributes are noted for a make.
_TELLS = 4
# A study that builds a model with other numbers for every sample would keep each of them, and
# look for each. After this many models of a make in a row for which nothing kept fits, a
# process leaves the models of that make alone; and the processes that use a folder keep a
# model of a make of which others are kept this many times an hour between them.
_IN_A_ROW = 4
_AN_HOUR = 8
_HOUR = 3600.0
# The make -> how many of its models in a row nothing kept fit, in this process.
_missed = {}
# The steps of a way that need nothing but the object they start from.
_PLAIN_STEPS = frozenset(("r", "a", "i", "k", "kt", "c", "own", "type", "mro", "flat", "n", "m", "g", "dtype"))


def _others(key):
    """The name of the note about the models kept for the make ``key``."""
    return f"{key[:40]}-kept"


def _plain_way(rows) -> bool:
    """Whether ``rows`` are a way as a note may hold it: steps that need nothing but the object they start from."""
    return (isinstance(rows, list) and bool(rows)
            and all(isinstance(row, list) and len(row) == 3 and type(row[0]) is int and row[0] < place
                    and isinstance(row[1], list) and row[1] and row[1][0] in _PLAIN_STEPS
                    and isinstance(row[2], str) for place, row in enumerate(rows)))


def _tells(key):
    """What tells the models of the make ``key`` apart, as its note has it.

    Each is [the way to an object, how, a name of it], and with "is" the way
    to another object as a fourth. ``how`` says what counts: what the object
    holds under the name ("o", or "ns" for a dictionary of names), what kind of
    object the way leads to ("kind"), or whether what it holds under the name
    is that other object ("is", "isns").
    """
    note = cache.note(_others(key)) or {}
    found = []
    tells = note.get("tells")
    for tell in tells[:_TELLS] if isinstance(tells, list) else ():
        try:
            rows, how, name = tell[:3]
            fine = (how in ("o", "ns", "kind", "is", "isns") and isinstance(name, str) and _plain_way(rows)
                    and len(tell) == (4 if how in ("is", "isns") else 3)
                    and (how not in ("is", "isns") or _plain_way(tell[3])))
        except (TypeError, ValueError):
            fine = False
        if fine:
            found.append(list(tell))
    return found


def _names(key, compiled):
    """The names under which a model like ``compiled`` may be kept, the one to keep it under first.

    The first says what the model holds in every attribute noted for its make;
    the others say it of fewer of them, as models kept before the last ones
    were noted are named. The last is the make itself.
    """
    held = []
    roots = None
    for tell in _tells(key):
        rows, how, name = tell[:3]
        try:
            if roots is None:
                roots = _roots(compiled)
            if how == "kind":
                # What kind of object the way leads to in this model.
                ways = Ways.followed(rows[:-1], roots)
                parent, step, _ = rows[-1]
                held.append(["kind", _signed(_start(step, dict(roots)) if parent < 0
                                             else _step(ways.objects[parent], step))])
                continue
            ways = Ways.followed(rows, roots)
            owner = ways.objects[-1]
            now = _item(owner, name) if how in ("ns", "isns") else getattr(owner, name, _MISSING)
            if how in ("is", "isns"):
                # Whether it is the object that another way leads to.
                held.append(["is", now is Ways.followed(tell[3], roots).objects[-1]])
            else:
                held.append(mark(now, ways, 0, False))
        except Exception:  # noqa: BLE001 - the model has no such way, or holds what has no mark: it says so
            held.append(["?"])
    names = [hashlib.sha256((key + json.dumps(held[:count], sort_keys=True)).encode()).hexdigest()
             for count in range(len(held), 0, -1)]
    return names + [key]


def _way(kept, number):
    """The way to object ``number`` of the ways ``kept``, with nothing else of them; None if it needs more."""
    chain = []
    while number >= 0:
        chain.append(number)
        number = kept[number][0]
    chain.reverse()
    place = {number: index for index, number in enumerate(chain)}
    rows = [[place.get(kept[number][0], -1), kept[number][1], kept[number][2]] for number in chain]
    return rows if _plain_way(rows) else None


def _tell(key, record, told):
    """Note for the make ``key`` that its models differ in what ``told`` names, by a kept read ``record``."""
    how, name = told[:2]
    if how[0] not in ("o", "ns", "kind") or not isinstance(name, str):
        return
    tells = _tells(key)
    if len(tells) >= _TELLS:
        return
    rows = _way(record["ways"], how[1])
    if rows is None:
        return
    tell = [rows, how[0], name]
    if len(told) > 2:
        other = _way(record["ways"], told[2])
        if other is None or how[0] == "kind":
            return
        tell = [rows, "is" if how[0] == "o" else "isns", name, other]
    if tell in tells:
        return
    note = cache.note(_others(key)) or {}
    note["tells"] = tells + [tell]
    cache.keep_note(_others(key), note)


def _place(key, compiled, missed):
    """The name to keep the model ``compiled`` of the make ``key`` under, or None where it is not to be kept.

    ``missed`` says that models of the make are kept and none of them fit
    this one.
    """
    if missed:
        if _missed.get(key, 0) > _IN_A_ROW:
            return None
        note = cache.note(_others(key)) or {}
        now = time.time()
        times = [stamp for stamp in note.get("times", ())
                 if type(stamp) in (int, float) and 0.0 <= now - stamp < _HOUR] \
            if isinstance(note.get("times"), list) else []
        if len(times) >= _AN_HOUR:
            return None
        note["times"] = times + [now]
        cache.keep_note(_others(key), note)
    return _names(key, compiled)[0]


def keep_rows(compiled, context, text, pinned):
    """Keep what reading the rows of ``compiled`` left behind. Not keeping it is no error.

    ``pinned`` are the numbers of the objects that were told from others by which
    object they are before the rows were read; see ``context.pin``.
    """
    key = rows_key(compiled)
    if key is None:
        return
    # With why what was kept before did not fit, where there was something.
    before = compiled.image[1] if compiled.image is not None else None
    name = _place(key, compiled, compiled.image is not None and compiled.image[0] == "read")
    if name is None:
        compiled.image = ("read", f"not kept: other models of its make were kept of late; {before}"[:_REASON])
        return
    try:
        from . import drivers

        ways = Ways(_roots(compiled))
        layout = compiled.layout
        slots = list(layout.slots)
        record = describe(compiled, [context], ways, slots, text)
        place = {slot_key: index for index, slot_key in enumerate(slots)}
        steps = {id(step[2][0]): index for index, step in enumerate(compiled.steps) if step[1] is drivers.cyclic}
        constants, blobs = _constants(context, ways)
        record["constants"] = constants
        record["program"] = {
            "rows": compiled.rows, "unknowns": len(compiled.unknowns), "steps": len(compiled.steps),
            "fold": bool(compiled.fold_numbers), "fixed": len(compiled.fixed),
            "step_writes": [[index, sorted(place[k] for k in found)] for index, found in compiled.step_writes.items()],
            "step_io": [[index, sorted(place[k] for k in reads), sorted(place[k] for k in writes)]
                        for index, (reads, writes) in compiled.step_io.items()],
            "step_sure": [[index, sorted(place[k] for k in found)] for index, found in compiled.step_sure.items()],
            "consistency": [compiled.consistency_rows, compiled.consistency_reason],
            "orders": [[steps[block], None if order is None else list(order)]
                       for block, order in compiled._orders.items()],
            "branches": [str(why) for why in compiled.python_branches],
        }
        record["pinned"] = _pinned(ways, pinned)
        data = pack(record, text, blobs)
    except Unkept as why:
        compiled.image = ("read", f"not kept: {why}"[:_REASON])
        return
    except Exception as error:  # noqa: BLE001 - whatever cannot be written down is read again at the next run
        compiled.image = ("read", f"not kept: {type(error).__name__}: {error}"[:_REASON])
        return
    if cache.save(name, data):
        compiled.image = ("kept", name, before)
        _begin(compiled, ways, data)
    else:
        compiled.image = ("read", "the folder of kept code takes nothing")


def pinned_now():
    """What ``_newly_pinned`` compares with: the objects told from others by which object they are, so far."""
    return set(cx._pinned)


def _newly_pinned(before):
    found = []
    for key, held in list(cx._pinned.items()):
        if key in before:
            continue
        value = held() if isinstance(held, cx.weakref.ReferenceType) else held
        if value is not None:
            found.append(value)
    return found


def _pinned(ways, before):
    """The numbers of the objects that code told from others by which object they are.

    Those this read told apart must each have a way to them. Those an earlier
    read of the process told apart count as well where a way leads to them:
    the code of this read was made knowing them for what they are.
    """
    numbers = {ways.number(found) for found in _newly_pinned(before)}
    for held in list(cx._pinned.values()):
        value = held() if isinstance(held, cx.weakref.ReferenceType) else held
        if value is not None and id(value) in ways.numbers:
            numbers.add(ways.numbers[id(value)])
    return sorted(numbers)


def take_rows(compiled):
    """The context of the rows of ``compiled`` from what an earlier run kept, with the program made ready.

    None where there is nothing kept, or where what is kept does not fit the
    model: the rows are then read. Nothing of ``compiled`` is changed before
    everything was seen to fit.
    """
    key = rows_key(compiled)
    if key is None:
        return None
    if compiled.cache.__dict__.get("_read_anew"):
        # What was kept gave other numbers than Python: this network is read, and kept from that.
        return None
    if _missed.get(key, 0) > _IN_A_ROW:
        compiled.image = ("read", "the models of its make hold other values each")
        return None
    why = None
    # The model's own among those kept for its make, by what it holds where they differ.
    for name in _names(key, compiled):
        data = cache.load(name)
        found = unpack(data) if data is not None else None
        if found is None:
            continue
        record, text, blobs = found
        try:
            fitted = _fit_rows(compiled, record, blobs)
        except Unkept as reason:
            why = why or str(reason)[:_REASON]
            told = getattr(reason, "told", None)
            if told is not None:
                try:
                    _tell(key, record, told)
                except Exception:  # noqa: BLE001 - a note that is not written costs a later run a read
                    pass
            continue
        except Exception as error:  # noqa: BLE001 - nothing was changed yet: the rows are read
            why = why or f"{type(error).__name__}: {error}"[:_REASON]
            continue
        try:
            context = _apply_rows(compiled, record, text, *fitted)
        except Exception as error:  # noqa: BLE001
            # Half done: the caller starts again from an empty layout, and reads.
            compiled.image = ("failed", f"{type(error).__name__}: {error}"[:_REASON])
            return None
        compiled.image = ("taken", name)
        _missed.pop(key, None)
        _begin(compiled, fitted[0].ways, data)
        return context
    if why is not None:
        compiled.image = ("read", why)
        _missed[key] = _missed.get(key, 0) + 1
    return None


def _fit_rows(compiled, record, blobs):
    """Everything of ``record`` made for the model at hand, with nothing of it put in place yet."""
    from fullflow.Engine.runtime import solver_hooks

    from .library import _lapack, _special_address

    program = record["program"]
    layout = compiled.layout
    if (program["rows"] is None or program["unknowns"] != len(compiled.unknowns)
            or program["steps"] != len(compiled.steps) or program["fold"] != bool(compiled.fold_numbers)):
        raise Unkept("another number of unknowns or of steps")
    if layout.slots or any(layout.sizes.values()) or compiled.python_steps:
        raise Unkept("a layout that is in use")
    if compiled.cache.__dict__.get("_varying_attributes") or compiled.cache.__dict__.get("_widened") \
            or compiled.unreadable:
        raise Unkept("values that are read as the code runs")
    if record["in_place"] != [bool(solver_hooks(compiled.cache))]:
        raise Unkept("another answer to whether tables are read where they lie")
    ways = Ways.followed(record["ways"], _roots(compiled))
    taken = Taken(compiled, record, ways)
    # The assumptions, each made on the model at hand.
    guards = {}
    for kept in record["guards"][0]:
        key, guard = taken.guard(kept)
        if key in guards:
            raise Unkept("two assumptions about one thing")
        guards[key] = guard
    # The slots, where they lay.
    slots, sizes = [], dict.fromkeys(layout.sizes, 0)
    seen = set()
    for how, name, kind, shape, buffer, offset, logged, soft, any_number in record["slots"]:
        owner = taken.owner(how)
        name = taken.name(name)
        key = (id(owner), name)
        if key in seen or buffer not in sizes or offset < sizes[buffer]:
            raise Unkept("slots that do not lie as they lay")
        seen.add(key)
        slot = Slot(buffer, offset, kind, tuple(shape), owner, name)
        sizes[buffer] = offset + slot.size
        slots.append((key, slot, logged, soft, any_number))
    if any(sizes[buffer] > record["sizes"].get(buffer, -1) for buffer in sizes):
        raise Unkept("buffers of another size")
    places = [key for key, *_ in slots]

    def spot(kept):
        if isinstance(kept, int):
            return places[kept]
        owner = taken.owner(kept[0])
        key = (id(owner), taken.name(kept[1]))
        if key not in seen:
            raise Unkept("a place in the buffers that is not there")
        return key

    written = [spot(kept) for kept in record["written"]]
    writes = [(spot(kept), int(count)) for kept, count in record["writes"]]
    views = [taken.owner(["OptionalNumber", number, name]) for number, name in record["views"]]
    # States the code took as fixed, less the ones it turned out to write.
    stored = {key[0] for key in written if key[1] == "_value"}
    if len(compiled.fixed - stored) != program["fixed"]:
        raise Unkept("another number of States that nothing changes")
    # Tables, links and the arrays the code carries.
    tables = []
    for how, name, index in record["tables"][0]:
        owner = taken.owner(how)
        index = unmark(index, ways)
        value = getattr(owner, name)
        if index is not None:
            value = cx.item_of(value, index)
        if not cx.lies_ready(value):
            raise Unkept("a table that no longer lies ready to be read")
        tables.append((owner, name, index, value))
    links = {}
    for name in record["links"][0]:
        if name.startswith("lapack_"):
            address = _lapack(name[len("lapack_"):])
        elif name.startswith("special_"):
            routine, _, count = name[len("special_"):].rpartition("_")
            address = _special_address(routine, int(count))
        else:
            address = None
        if not address:
            raise Unkept(f"nothing to link {name} with")
        links[name] = address
    constants = []
    for kept in record["constants"]:
        if kept[0] == "way":
            source = ways.objects[kept[1]]
            if not isinstance(source, np.ndarray) or source.dtype.kind not in "biuf" \
                    or _array_digest(source) != kept[2]:
                raise Unkept("an array with other numbers than the code carries")
            data = np.array(source, dtype=float, order="C", copy=True)
            data.setflags(write=False)
        else:
            data = blobs[kept[1]]
        constants.append(data)

    def keys(found):
        return {(id(ways.objects[number]),) + tuple(taken.part(part) for part in tail) for number, tail in found}

    known, source = keys(record["known"][0]), keys(record["source"][0])
    pinned = [ways.objects[number] for number in record.get("pinned", ())]
    return taken, guards, slots, sizes, written, writes, views, tables, links, constants, known, source, pinned, places


def _apply_rows(compiled, record, text, taken, guards, slots, sizes, written, writes, views, tables, links,
                constants, known, source, pinned, places):
    """Put what ``_fit_rows`` made in place: the layout, the context, the code and what the program knows of its steps."""
    from . import drivers
    from .program import Function

    layout = compiled.layout
    program = record["program"]
    for key, slot, logged, soft, any_number in slots:
        layout.slots[key] = slot
        layout.owners[id(slot.owner)] = slot.owner
        if logged:
            layout.slot_log.append(key)
        if soft:
            layout.soft.add(key)
        if any_number:
            layout.any_number.add(key)
    for buffer in layout.sizes:
        layout.sizes[buffer] = max(sizes[buffer], int(record["sizes"].get(buffer, 0)))
    for key in written:
        if key not in layout.written:
            layout.written.add(key)
            layout.written_log.append(key)
    for key, count in writes:
        layout.writes[key] = count
    for view in views:
        layout.views[(id(view.owner), view.name)] = view
    context = Context(layout, {})
    context.fixed = compiled.fixed
    context.unreadable = compiled.unreadable
    context.marks = compiled.cache.__dict__.get("_varying_attributes") or {}
    context.widened = compiled.cache.__dict__.get("_widened") or {}
    context.varying = context.marks or None
    context.in_place = bool(record["in_place"][0])
    context.guards = guards
    context.known_reads = known
    context.source_reads = source
    context.constants = constants
    context.tables = list(tables)
    context._table_places = {(id(owner), name, index): place for place, (owner, name, index, _) in enumerate(tables)}
    context.links = dict(links)
    context.formulas = _formulas(taken.ways)
    context.release()
    # The code: the kept machine code of this very text, or made from the text where that is gone.
    library_code = jit.Library(text, quick=True, tidy=True)
    compiled._link(library_code, constants, links, False, tables)
    function = compiled._made(Function(library_code, "run", constants, links, False, tables, "rows"))
    for place, (owner, name, index, _) in enumerate(tables):
        key = (id(owner), name, index)
        readers = compiled.table_readers.setdefault(key, [])
        readers.append((function, place))
        guards[key + ("table",)].owner.readers = readers
    # What the program knows of its steps.
    stored = {key[0] for key in layout.written if key[1] == "_value"}
    compiled.fixed -= stored
    compiled.rows = program["rows"]
    for index, found in program["step_writes"]:
        compiled.step_writes[index] = {places[k] for k in found}
    for index, reads, stores in program["step_io"]:
        compiled.step_io[index] = ({places[k] for k in reads}, {places[k] for k in stores})
    for index, found in program["step_sure"]:
        compiled.step_sure[index] = frozenset(places[k] for k in found)
    compiled.consistency_rows, compiled.consistency_reason = program["consistency"]
    compiled.consistency_compared = False
    for index, order in program["orders"]:
        compiled._orders[id(compiled.steps[index][2][0])] = None if order is None else tuple(order)
    compiled.python_branches.extend(program["branches"])
    for value in pinned:
        cx.pin(value)
    compiled.plain = function
    return context


# ---- The entries of a program --------------------------------------------------------------
# An entry is read into the layout the rows and the entries before it left, and is kept for
# that layout: under a name made from everything that was kept or taken before it, in its
# order, so that the slots it found there are the slots it finds again, at their places.
def _layout_now(layout):
    """How far ``layout`` has grown."""
    return [len(layout.slots), sorted(layout.sizes.items()), len(layout.written_log), sum(layout.writes.values()),
            len(layout.views), len(layout.soft), len(layout.any_number), len(layout.slot_log)]


def _laid_out(layout, before, now):
    """What ``layout`` grew by since ``before``, as text that is the same in every run; None where it cannot be told.

    Slots are told by their name, kind, shape and place, which is all that code
    read later needs of them: it finds them where they lie. Anything else that
    changed, a view of an optional number or which slots only entries use, is
    not told, and what follows is then read at every run.
    """
    if before[4:7] != now[4:7] or len(layout.slots) < before[0] or len(layout.written_log) < before[2]:
        return None
    logged = set(layout.slot_log)
    place = {key: index for index, key in enumerate(layout.slots)}
    slots = []
    for key in list(layout.slots)[before[0]:]:
        slot = layout.slots[key]
        if not isinstance(slot.name, str) or _NUMBERED.match(slot.name):
            return None
        slots.append([slot.name, slot.kind, list(slot.shape), slot.buffer, slot.offset, key in logged])
    written = []
    for key in layout.written_log[before[2]:]:
        if key not in place:
            return None
        written.append(place[key])
    try:
        return json.dumps([slots, written, now[1], now[3]], separators=(",", ":"))
    except (TypeError, ValueError):
        return None


def _begin(compiled, ways, data):
    """From here on the entries of ``compiled`` are kept and taken: its rows are the ones ``data`` describes."""
    compiled._kept = [ways, hashlib.sha256(data).hexdigest(), _layout_now(compiled.layout)]


def _went_on(compiled, data):
    kept = compiled._kept
    kept[1] = hashlib.sha256((kept[1] + hashlib.sha256(data).hexdigest()).encode()).hexdigest()
    kept[2] = _layout_now(compiled.layout)


class Before:
    """How far a program had come before an entry was read into it."""

    __slots__ = ("count", "written", "writes", "views", "branches", "pinned")

    def __init__(self, compiled):
        layout = compiled.layout
        self.count = len(layout.slots)
        self.written = len(layout.written_log)
        self.writes = dict(layout.writes)
        self.views = len(layout.views)
        self.branches = len(compiled.python_branches)
        self.pinned = pinned_now()


def _shape(value, depth=0):
    """What an argument of an entry looks like, without the objects it is made of: for the name of what is kept."""
    kind = type(value)
    if value is None or kind is bool or kind is int or kind is str:
        return value
    if kind is float:
        return value.hex()
    if isinstance(value, (tuple, list)):
        if depth > 2 or len(value) > 64:
            return [kind.__name__, len(value)]
        return [kind.__name__, [_shape(item, depth + 1) for item in value]]
    if isinstance(value, np.ndarray):
        return ["array", value.dtype.str, list(value.shape)]
    if isinstance(value, State):
        return ["State", [str(label) for label in value.labels[:2]]]
    if isinstance(value, Component):
        return [_kind(value), str(getattr(value, "name", ""))]
    return _kind(value)


def _entry_roots(compiled, arguments):
    """Where the reading of an entry starts from: what it is given, and the rates of the network as they are now."""
    from fullflow.Solvers import rates

    network = getattr(compiled.cache, "network", None)
    context = rates.context_for(network) if network is not None else None
    nodes = list(context.nodes) if context is not None else []
    # A rate that was bound after the rows were read is reached from here, with what it is the rate of.
    return [("arguments", list(arguments)), ("nodes", nodes), ("sources", [node.source for node in nodes])]


def entry_key(compiled, function, arguments):
    """The name under which an entry of ``compiled`` is kept, or None where entries are not kept."""
    kept = getattr(compiled, "_kept", None)
    compiled.__dict__.pop("_unfit", None)
    if not ENABLED or kept is None:
        return None
    layout = compiled.layout
    now = _layout_now(layout)
    if now != kept[2]:
        # The layout grew between two entries, as where the solver lays out the arrays of its
        # step loop: what was added becomes part of the name of everything that comes after it.
        added = _laid_out(layout, kept[2], now)
        if added is None:
            compiled._kept = None
            return None
        kept[1] = hashlib.sha256((kept[1] + added).encode()).hexdigest()
        kept[2] = now
    if layout.outside or layout.outside_list or layout.network_readers or compiled.python_steps \
            or compiled.load_steps or compiled.unreadable or compiled.cache.__dict__.get("_varying_attributes") \
            or compiled.cache.__dict__.get("_widened"):
        return None
    try:
        made = json.dumps(["entry", VERSION, kept[1], getattr(function, "__module__", "?"),
                           getattr(function, "__qualname__", "?"), [_shape(value) for value in arguments]],
                          separators=(",", ":"))
    except (TypeError, ValueError):
        return None
    return hashlib.sha256(made.encode()).hexdigest()


def _note(compiled, function, status, why=None):
    """Write down what became of one entry: with why what was kept did not fit, where it was read for that."""
    why = why if why is not None else compiled.__dict__.pop("_unfit", None)
    compiled.__dict__.pop("_unfit", None)
    compiled.entry_images.append((getattr(function, "__name__", "?"), status, None if why is None else str(why)[:_REASON]))


def keep_entry(compiled, key, function, arguments, context, compiled_function, text, before):
    """Keep what reading one entry of ``compiled`` added to it. Not keeping it is no error."""
    kept = compiled._kept
    if kept is None:
        return
    ways = kept[0]
    base = len(ways.rows)
    try:
        if text is None or compiled_function.python:
            raise Unkept("code that calls back into Python")
        layout = compiled.layout
        ways.more(_entry_roots(compiled, arguments))
        slots = list(layout.slots)[before.count:]
        record = describe(compiled, [context], ways, slots, text, before)
        constants, blobs = _constants(context, ways)
        record["constants"] = constants
        links = []
        for name, address in context.links.items():
            if name.startswith(("lapack_", "special_")):
                links.append([name])
                continue
            callee = next((other for other in compiled.functions
                           if ctypes.cast(other.call, ctypes.c_void_p).value == address), None)
            if callee is None:
                raise Unkept(f"nothing found that {name} calls")
            links.append([name, ways.number(callee)])
        record["entry"] = {
            "base": base, "count": before.count, "kind": compiled_function.kind, "links": links,
            "arguments": mark(ways.objects[base], ways),
            "branches": [str(why) for why in compiled.python_branches[before.branches:]],
        }
        record["pinned"] = _pinned(ways, before.pinned)
        data = pack(record, text, blobs)
    except Unkept as why:
        compiled._kept = None
        _note(compiled, function, "read", f"not kept: {why}")
        return
    except Exception as error:  # noqa: BLE001 - whatever cannot be written down is read again at the next run
        compiled._kept = None
        _note(compiled, function, "read", f"not kept: {type(error).__name__}: {error}")
        return
    if cache.save(key, data):
        _went_on(compiled, data)
        _note(compiled, function, "kept")
    else:
        compiled._kept = None
        _note(compiled, function, "read", "the folder of kept code takes nothing")


def take_entry(compiled, key, function, arguments):
    """The entry of ``compiled`` that an earlier run kept as ``key``, put in place; None where it is read."""
    data = cache.load(key)
    found = unpack(data) if data is not None else None
    if found is None:
        return None
    record, text, blobs = found
    ways = compiled._kept[0]
    base = len(ways.rows)
    try:
        fitted = _fit_entry(compiled, record, blobs, arguments)
        # What can go wrong with the code goes wrong before anything of the program is changed.
        library_code = jit.Library(text, quick=True)
        compiled._link(library_code, fitted["constants"], fitted["links"], False, fitted["tables"])
    except Unkept as why:
        ways.back(base)
        compiled._unfit = str(why)
        return None
    except Exception as error:  # noqa: BLE001 - nothing was changed yet: the entry is read
        ways.back(base)
        compiled._unfit = f"{type(error).__name__}: {error}"
        return None
    made = _apply_entry(compiled, record, library_code, fitted)
    _went_on(compiled, data)
    _note(compiled, function, "taken")
    return made


def _fit_entry(compiled, record, blobs, arguments):
    """Everything of the kept entry ``record`` made for the program at hand, with nothing of it put in place yet."""
    from .library import _lapack, _special_address
    from .program import Function

    entry = record.get("entry")
    layout = compiled.layout
    ways = compiled._kept[0]
    if not isinstance(entry, dict) or entry["base"] != len(ways.rows) or entry["count"] != len(layout.slots):
        raise Unkept("an entry of a program that had come another way")
    ways.follow(record["ways"][entry["base"]:], _entry_roots(compiled, arguments))
    if not _same_mark(mark(ways.objects[entry["base"]], ways), entry["arguments"]):
        raise Unkept("other arguments")
    taken = Taken(compiled, record, ways)
    guards = {}
    for kept in record["guards"][0]:
        key, guard = taken.guard(kept)
        if key in guards:
            raise Unkept("two assumptions about one thing")
        guards[key] = guard
    # The slots it made, after the ones that were there.
    slots, sizes = [], dict(layout.sizes)
    places = list(layout.slots)
    seen = set(places)
    for how, name, kind, shape, buffer, offset, logged, _, any_number in record["slots"]:
        owner = taken.owner(how)
        name = taken.name(name)
        key = (id(owner), name)
        if key in seen or buffer not in sizes or offset != sizes[buffer]:
            raise Unkept("slots that do not lie as they lay")
        seen.add(key)
        slot = Slot(buffer, offset, kind, tuple(shape), owner, name)
        sizes[buffer] = offset + slot.size
        slots.append((key, slot, logged, any_number))
        places.append(key)
    if any(sizes[buffer] != record["sizes"].get(buffer, -1) for buffer in sizes):
        raise Unkept("buffers of another size")
    written = [places[kept] for kept in record["written"]]
    writes = [(places[kept], int(count)) for kept, count in record["writes"]]
    views = [taken.owner(["OptionalNumber", number, name]) for number, name in record["views"]]
    tables = []
    for how, name, index in record["tables"][0]:
        owner = taken.owner(how)
        index = unmark(index, ways)
        value = getattr(owner, name)
        if index is not None:
            value = cx.item_of(value, index)
        if not cx.lies_ready(value):
            raise Unkept("a table that no longer lies ready to be read")
        tables.append((owner, name, index, value))
    links = {}
    for name, *callee in entry["links"]:
        if name.startswith("lapack_"):
            address = _lapack(name[len("lapack_"):])
        elif name.startswith("special_"):
            routine, _, count = name[len("special_"):].rpartition("_")
            address = _special_address(routine, int(count))
        else:
            called = ways.objects[callee[0]]
            if not isinstance(called, Function) or not any(called is other for other in compiled.functions):
                raise Unkept(f"nothing to link {name} with")
            address = ctypes.cast(called.call, ctypes.c_void_p).value
        if not address:
            raise Unkept(f"nothing to link {name} with")
        links[name] = address
    constants = []
    for kept in record["constants"]:
        if kept[0] == "way":
            source = ways.objects[kept[1]]
            if not isinstance(source, np.ndarray) or source.dtype.kind not in "biuf" \
                    or _array_digest(source) != kept[2]:
                raise Unkept("an array with other numbers than the code carries")
            numbers = np.array(source, dtype=float, order="C", copy=True)
            numbers.setflags(write=False)
        else:
            numbers = blobs[kept[1]]
        constants.append(numbers)

    def keys(found):
        return {(id(ways.objects[number]),) + tuple(taken.part(part) for part in tail) for number, tail in found}

    return {
        "guards": guards, "slots": slots, "sizes": sizes, "written": written, "writes": writes, "views": views,
        "tables": tables, "links": links, "constants": constants, "known": keys(record["known"][0]),
        "source": keys(record["source"][0]), "pinned": [ways.objects[number] for number in record.get("pinned", ())],
        "kind": entry["kind"], "branches": entry["branches"], "in_place": bool(record["in_place"][0]),
        "formulas": _formulas(ways, entry["base"]),
    }


def _apply_entry(compiled, record, library_code, fitted):
    """Put what ``_fit_entry`` made in place, as reading the entry would have left it."""
    from .program import Function

    layout = compiled.layout
    for key, slot, logged, any_number in fitted["slots"]:
        layout.slots[key] = slot
        layout.owners[id(slot.owner)] = slot.owner
        if logged:
            layout.slot_log.append(key)
        # Slots that only an entry uses; see ``Layout.soft``.
        layout.soft.add(key)
        if any_number:
            layout.any_number.add(key)
    layout.sizes.update(fitted["sizes"])
    for key in fitted["written"]:
        if key not in layout.written:
            layout.written.add(key)
            layout.written_log.append(key)
    for key, count in fitted["writes"]:
        layout.writes[key] = layout.writes.get(key, 0) + count
    for view in fitted["views"]:
        layout.views[(id(view.owner), view.name)] = view
    tables, guards = fitted["tables"], fitted["guards"]
    context = Context(layout, {})
    context.fixed = compiled.fixed
    context.unreadable = compiled.unreadable
    context.marks = compiled.cache.__dict__.get("_varying_attributes") or {}
    context.widened = compiled.cache.__dict__.get("_widened") or {}
    context.varying = context.marks or None
    context.in_place = fitted["in_place"]
    context.guards = guards
    context.known_reads = fitted["known"]
    context.source_reads = fitted["source"]
    context.constants = fitted["constants"]
    context.tables = list(tables)
    context._table_places = {(id(owner), name, index): place for place, (owner, name, index, _) in enumerate(tables)}
    context.links = dict(fitted["links"])
    context.formulas = fitted["formulas"]
    context.release()
    function = compiled._made(Function(library_code, "run", fitted["constants"], fitted["links"], False, tables,
                                       fitted["kind"]))
    for place, (owner, name, index, _) in enumerate(tables):
        key = (id(owner), name, index)
        readers = compiled.table_readers.setdefault(key, [])
        readers.append((function, place))
        guards[key + ("table",)].owner.readers = readers
    compiled.python_branches.extend(fitted["branches"])
    for value in fitted["pinned"]:
        cx.pin(value)
    compiled._allocate()
    compiled.entry_contexts.append(context)
    return function

