"""Where compiled code finds State values and what it may assume about objects.

Every State value and previous value the code touches gets a slot in shared
float buffers. Everything else read while compiling is assumed to stay as it
was; those assumptions are recorded as guards and checked before the code runs.
"""

from __future__ import annotations

import array
import collections
import enum
import functools
import hashlib
import sys
import types
import weakref

import numpy as np
from llvmlite import ir

from fullflow.System.State import State
from fullflow.Engine import shared_arrays
from fullflow.Engine.expressions import BinaryExpression, ValueReference

from .emit import Array, Scalar, Unsupported
from .reader import LocalDict, LocalList, Super, python_method
from .layout import RUNTIME_ATTRIBUTES, Layout, _Namespace, _SLOT_ATTRIBUTES, _WHOLE, number_kind, value_kind


# Numbers held as plain attributes that code can read as it runs, in place of taking them as fixed.
# Each is read as what it is: a whole number as a whole number, a float as a float. The code
# assumes which of them it has; see ``NumberKind``.
_READ_NUMBERS = (bool, float, int, np.float64, np.bool_)
# Those of them that the solver changes at events.
_EVENT_NUMBERS = (bool, float, np.float64, np.bool_)
def lies_ready(value):
    """Whether compiled code can read ``value`` where it lies: a contiguous array of floats."""
    return (type(value) is np.ndarray and value.dtype == np.float64 and value.flags.c_contiguous
            and value.ndim > 0 and value.size > 0)


def read_number(value, whole=True):
    """Whether code can read the plain number ``value`` as it runs; a whole number only with ``whole``."""
    kind = type(value)
    if kind is int:
        return whole and -_WHOLE <= value <= _WHOLE
    return kind in _READ_NUMBERS


# How many levels of lists, dictionaries and objects inside one another are read as the code runs.
_INSIDE = 2
_NOT_RECORDS = frozenset((str, bytes, type(None), bool, int, float, complex))


def item_kinds(value, whole=True, lists=None, depth=0):
    """What each item of a tuple of tables and numbers is, or None for anything else.

    Such a tuple is what a component keeps when it works something out once and uses
    it until its inputs change. Code can read each item as it runs. A whole number
    counts only with ``whole``.

    With ``lists``, a list and a dictionary with names for keys count too, as a study
    gives a component its coefficients in one: ("list", kinds) and ("dict", names,
    kinds). An item of theirs that is neither a table nor a number is taken as fixed
    and stands in the kinds as ("=", its contents), found with ``lists(item)``.
    """
    kind = type(value)
    if kind is tuple:
        if not value:
            return None
        kinds = []
        for item in value:
            if lies_ready(item):
                kinds.append("table")
            elif read_number(item, whole):
                kinds.append(number_kind(item)[0])
            else:
                return None
        return tuple(kinds)
    if lists is None:
        return None
    names = None
    if kind is list:
        items = value
    elif kind is dict:
        if not all(type(key) is str for key in value):
            return None
        items = value.values()
    else:
        # An object that holds numbers under names of its own, as a settings object does. Not one
        # that code writes to, or tells from others by which object it is: what is read from that
        # one is what another part of the model left on it, and no other object stands for it.
        fields = _fields(value) if plain_record(kind) and id(value) not in _pinned else None
        if not fields:
            return None
        names, items = tuple(fields), fields.values()
    if not items or len(items) > 256:
        return None
    kinds, read = [], False
    for item in items:
        if lies_ready(item):
            kinds.append("table")
        elif read_number(item, whole):
            kinds.append(number_kind(item)[0])
        else:
            # A list, a dictionary, a tuple or an object of numbers inside it is read the same
            # way, a few levels down: a study that makes the whole thing anew for each sample
            # makes these anew with it.
            inner = None
            if depth < _INSIDE:
                if type(item) is tuple:
                    inner = item_kinds(item, whole)
                    inner = None if inner is None else ("tuple", inner)
                elif type(item) in (list, dict) or (type(item) not in _NOT_RECORDS and plain_record(type(item))):
                    inner = item_kinds(item, whole, lists, depth + 1)
            if inner is None:
                kinds.append(("=", lists(item)))
                continue
            kinds.append(inner)
        read = True
    if not read:
        # Nothing in it that code could read as it runs.
        return None
    if names is not None:
        return ("object", kind, tuple(Field(name) for name in names), tuple(kinds))
    return ("list", tuple(kinds)) if kind is list else ("dict", tuple(value), tuple(kinds))


class Field(str):
    """The name of an attribute, where an item is found under it and not by a position or a key."""

    __slots__ = ()


class Path(tuple):
    """The way to an item that lies inside an item: the place of each on the way down."""

    __slots__ = ()


def item_of(value, index):
    """``value[index]``, or the attribute of ``value`` that a ``Field`` names; a ``Path`` is followed step by step."""
    if type(index) is Path:
        for step in index:
            value = item_of(value, step)
        return value
    if type(index) is Field:
        return getattr(value, index)
    return value[index]


_RECORDS = {}


def plain_record(kind):
    """Whether objects of the class ``kind`` are nothing but the attributes they hold.

    That is so for a class written in Python on top of ``object`` alone, and for
    ``types.SimpleNamespace``. It is not so for a class made from a list, a number or
    an array, which holds more than its attributes; for a member of an ``Enum``,
    which is one of a kind; or for a class that says itself how its objects are
    made or copied.
    """
    found = _RECORDS.get(kind)
    if found is None:
        if kind is types.SimpleNamespace:
            found = True
        else:
            found = all(base.__flags__ & _HEAP_TYPE for base in kind.__mro__[:-1]) \
                and not issubclass(kind, (enum.Enum, BaseException)) \
                and type(kind) is type \
                and all(name not in base.__dict__ for base in kind.__mro__[:-1]
                        for name in ("__new__", "__copy__", "__deepcopy__", "__reduce__", "__reduce_ex__",
                                     "__getstate__", "__setstate__", "__getattribute__"))
        _RECORDS[kind] = found
    return found


class Own:
    """Whether an object holds a value of its own under a name that its class gives."""

    __slots__ = ("owner", "name")


    @property
    def held(self):
        return self.name in getattr(self.owner, "__dict__", ())


class NumberKind:
    """Whether the plain number ``owner.name`` is a whole number ('i'), a float ('f') or a truth value ('b')."""

    __slots__ = ("owner", "name")


    @property
    def kind(self):
        value = getattr(self.owner, self.name, None)
        found = number_kind(value)
        if found is None or found[1] or (found[0] == "i" and not -_WHOLE <= value <= _WHOLE):
            # Not a number, or a whole number too large for the buffers to hold exactly.
            return None
        # A truth value of NumPy is not the object True, which code may ask for.
        return "numpy b" if type(value) is np.bool_ else found[0]

    @property
    def number(self):
        """Whether it is a number at all, of any of the three kinds."""
        return self.kind is not None


class ItemKinds:
    """What the items of the tuple, the list or the dictionary ``owner.name`` are; see ``item_kinds``."""

    __slots__ = ("owner", "name")


    @property
    def kinds(self):
        return item_kinds(getattr(self.owner, self.name, None), lists=fixed_items(self.owner))


def fixed_items(owner):
    """How the items of a list that ``owner`` holds are told from others where they are taken as fixed.

    By what they hold where a State is the owner, which gets copies of them at
    a restore; else an object among them by which object it is.
    """
    if isinstance(owner, State):
        return lambda item: _shallow(item, 0, {})
    return _shallow


class TableShape:
    """The shape of a table that compiled code reads where it lies; None once it is no such table.

    Asking for the shape also points the code at the array that is there now. The shape
    is asked for whenever the code is checked against the model, which is before the code
    runs. ``readers`` are the compiled functions of one program that read the table, each
    with its number for it: every one is compared with the array and with where its
    numbers lie, so that neither another array nor the same array moved goes unseen.
    """

    __slots__ = ("owner", "name", "index", "readers")


    @property
    def shape(self):
        value = getattr(self.owner, self.name, None)
        if self.index is not None:
            try:
                value = item_of(value, self.index)
            except (TypeError, IndexError, KeyError, AttributeError):
                return None
        if not lies_ready(value):
            return None
        if self.readers:
            address = value.__array_interface__["data"][0]
            for function, place in self.readers:
                held = function.tables[place][3]
                if (held is not value or function.addresses[place] != address) and held.shape == value.shape:
                    function.point(place, value)
        return value.shape


class Guard:
    __slots__ = ("owner", "name", "value", "digest")

    def __init__(self, owner, name, value, digest=None):
        self.owner = owner
        self.name = name
        self.value = value
        self.digest = digest


# Arrays up to this many bytes are kept as a copy, which compares several times faster than a
# hash; the compiled code reads the same copy. Only beyond it is a hash kept in its place.
_COPIED_BYTES = 1 << 30


# id(array) -> (array, its digest): one array read through several attributes keeps one copy.
_digests = {}
# Arrays found unchanged during the check under way: id(array) -> the copy it was compared with.
_unchanged = {}


def _digest(array):
    if array.dtype.hasobject:
        return (array.shape, tuple(map(id, array.ravel())))
    known = _digests.get(id(array))
    if known is not None and known[0] is array and _array_matches(array, known[1]):
        return known[1]
    data = np.ascontiguousarray(array)
    if data.nbytes <= _COPIED_BYTES:
        digest = (array.shape, array.dtype.str, data.tobytes())
    else:
        digest = (array.shape, array.dtype.str, hashlib.blake2b(data.view(np.uint8), digest_size=16).digest())
    if array.nbytes >= 4096:
        if len(_digests) > 4096:
            _digests.clear()
        _digests[id(array)] = (array, digest)
    return digest


def _array_matches(array, digest):
    """``_digest(array) == digest`` without copying the array."""
    if array.dtype.hasobject or type(digest) is not tuple or len(digest) != 3:
        return _digest_now(array) == digest
    if digest[0] != array.shape or digest[1] != array.dtype.str:
        return False
    held = digest[2]
    size = array.nbytes
    memcmp = shared_arrays.memcmp
    if _unchanged.get(id(array)) is held:
        # Reached through another attribute and compared already during this check.
        return True
    if memcmp is None or size > _COPIED_BYTES or len(held) != size or not array.flags.c_contiguous:
        if _digest_now(array) != digest:
            return False
    elif size < 256:
        return array.tobytes() == held
    elif memcmp(array.__array_interface__["data"][0], held, size) != 0:
        return False
    _unchanged[id(array)] = held
    return True


def _digest_now(array):
    if array.dtype.hasobject:
        return (array.shape, tuple(map(id, array.ravel())))
    data = np.ascontiguousarray(array)
    if data.nbytes <= _COPIED_BYTES:
        return (array.shape, array.dtype.str, data.tobytes())
    return (array.shape, array.dtype.str, hashlib.blake2b(data.view(np.uint8), digest_size=16).digest())


# Objects that the code told from others by which object they are: id -> the object, or a
# weak reference to it where it can have one.
_pinned = {}
_VALUES = (float, int, str, bool, bytes, complex, type(None), type(Ellipsis), type(NotImplemented))


def one_of_many(value):
    """Whether there can be an equal copy of ``value`` that is another object: not so for None, a number or a class."""
    return not (type(value) in _VALUES or isinstance(value, (np.generic, type, types.ModuleType,
                                                             types.BuiltinFunctionType, State)))


def pin(value):
    """Remember that the code told ``value`` from other objects by which object it is.

    An equal copy stands for the object the code was read with wherever only what the
    object holds matters. Where the code asks whether it is one particular object, as
    ``regime is LAMINAR`` does, a copy gives another answer than the object: from then
    on only the object itself stands for it.
    """
    if not one_of_many(value):
        return
    key = id(value)
    if key in _pinned:
        return
    try:
        _pinned[key] = weakref.ref(value, lambda _, key=key: _pinned.pop(key, None))
    except TypeError:
        _pinned[key] = value


# Set for a class that a program made, whose objects can be given another class.
_HEAP_TYPE = 1 << 9

# Marks the key of an object that counts by its attributes; see ``_shallow``.
_OBJECT = "attributes of"


# Kinds of dictionary views: what one shows changes with its dictionary.
_VIEWS = (type({}.keys()), type({}.values()), type({}.items()))
# Containers of the standard library that count by what they hold, beside lists, tuples,
# dictionaries, sets and arrays.
_HOLDERS = (collections.deque, array.array, bytearray, types.MappingProxyType) + _VIEWS
# Everything whose contents the code may read: a change of them is seen by the assumption
# that is made when they are read.
_FOLLOWED = (list, tuple, dict, set, frozenset, np.ndarray, np.generic, str, bytes, range) + _HOLDERS


def followed(value):
    """Whether a change of what ``value`` holds is seen where an attribute or a State gives it."""
    return isinstance(value, _FOLLOWED)


def _holder(value, depth, objects):
    """``_shallow`` for the containers of ``_HOLDERS``."""
    kind = type(value)
    if isinstance(value, collections.deque):
        return (kind, value.maxlen, tuple(_shallow(item, depth + 1, objects) for item in value))
    if isinstance(value, array.array):
        return (kind, value.typecode, value.tobytes())
    if isinstance(value, bytearray):
        return (kind, bytes(value))
    if isinstance(value, types.MappingProxyType):
        return (kind, tuple((_shallow(k, depth + 1, objects), _shallow(v, depth + 1, objects))
                            for k, v in value.items()))
    return (kind, tuple(_shallow(item, depth + 1, objects) for item in value))


def _matches(value, digest, depth=0):
    """``_shallow(value, depth) == digest`` without building the key again."""
    kind = type(value)
    if kind is float:
        return type(digest) is str and value.hex() == digest
    if kind in (int, str, bool, bytes, type(None)):
        return type(digest) is tuple and digest == (kind, value)
    if depth < _DEEP:
        if isinstance(value, (list, tuple)):
            if type(digest) is not tuple or len(digest) != 2 or digest[0] is not kind:
                return False
            items = digest[1]
            if type(items) is not tuple or len(items) != len(value):
                return False
            for item, held in zip(value, items):
                if not _matches(item, held, depth + 1):
                    return False
            return True
        if isinstance(value, dict):
            if type(digest) is not tuple or len(digest) != 2 or digest[0] is not kind:
                return False
            items = digest[1]
            if type(items) is not tuple or len(items) != len(value):
                return False
            for (key, item), held in zip(value.items(), items):
                if type(held) is not tuple or len(held) != 2 or not _matches(key, held[0], depth + 1) \
                        or not _matches(item, held[1], depth + 1):
                    return False
            return True
        if isinstance(value, (set, frozenset)):
            if type(digest) is not tuple or len(digest) != 2 or type(digest[1]) is not tuple:
                return False
            by_attributes = any(type(item) is tuple and len(item) == 4 and item[0] is _OBJECT for item in digest[1])
            return _shallow(value, depth, {} if by_attributes else None) == digest
        if isinstance(value, np.ndarray):
            return _array_matches(value, digest)
        if isinstance(value, np.generic):
            return type(digest) is tuple and digest == (kind, value.tobytes())
        if isinstance(value, _HOLDERS):
            if type(digest) is not tuple or not digest or digest[0] is not kind:
                return False
            if isinstance(value, (array.array, bytearray)):
                return digest == _holder(value, depth, None)
            if isinstance(value, types.MappingProxyType):
                items = digest[1]
                return (type(items) is tuple and len(items) == len(value) and all(
                    type(held) is tuple and len(held) == 2 and _matches(key, held[0], depth + 1)
                    and _matches(item, held[1], depth + 1) for (key, item), held in zip(value.items(), items)))
            if isinstance(value, collections.deque) and (len(digest) != 3 or digest[1] != value.maxlen):
                return False
            items = digest[-1]
            return (type(items) is tuple and len(items) == len(value)
                    and all(_matches(item, held, depth + 1) for item, held in zip(value, items)))
        if type(digest) is tuple and len(digest) == 4 and digest[0] is _OBJECT:
            # An object that a State holds counts by its attributes.
            if digest[1] is not kind or (_pinned and id(value) in _pinned) or _plain_part(value) != digest[3]:
                return False
            pair = (id(value), id(digest))
            if pair in _comparing:
                return True
            fields = _fields(value)
            if fields is None or len(fields) != len(digest[2]):
                return False
            _comparing.add(pair)
            try:
                for (name, item), held in zip(fields.items(), digest[2]):
                    if held[0] != name or not _matches(item, held[1], depth + 1):
                        return False
            finally:
                _comparing.discard(pair)
            return True
    return type(digest) is int and digest == id(value)


# How far down a list of lists, or an object of objects, is looked into.
_DEEP = 24


def _same(a, b, depth=0):
    """Whether ``b`` can stand for ``a``, the value the code was read with.

    The same object can, and so can an equal copy: a restore puts back copies of the
    lists, the dictionaries and the objects that States hold, a script may make a
    function again under its name, and a component may be given an equal tuple at
    every solve. What the code read from the first one is still so of the second
    while everything in the two is the same, in the same order.
    """
    if a is b:
        return True
    if type(a) is not type(b):
        return False
    if _pinned and (id(a) in _pinned or id(b) in _pinned):
        # The code asked which object this is: no copy stands for it.
        return False
    if type(a) is ValueReference:
        # ``state <<= formula`` makes the formula again each time a component runs in Python.
        return _same_source(a.source, b.source, depth)
    if isinstance(a, BinaryExpression):
        return (a.operation is b.operation and _same_source(a.left, b.left, depth)
                and _same_source(a.right, b.right, depth))
    if isinstance(a, float):
        # By its bits: -0.0 is another number than 0.0, and one NaN is as good as another.
        if a.hex() != b.hex():
            return False
        if type(a) is float:
            return True
    elif isinstance(a, (int, str, bool, bytes, type(None))):
        if a != b:
            return False
        if type(a) in _VALUES:
            return True
    if isinstance(a, (float, int, str, bytes)):
        # A number or a name of a class of the model's own, which can hold more, such as a unit.
        mine, other = _fields(a), _fields(b)
        if mine is None or other is None:
            return mine is None and other is None
        return mine.keys() == other.keys() and all(_same(mine[key], other[key], depth + 1) for key in mine)
    if isinstance(a, np.ndarray):
        # An array counts by its contents, bit for bit: the code holds its own reading of them.
        return (a.shape == b.shape and a.dtype == b.dtype and not a.dtype.hasobject
                and np.ascontiguousarray(a).tobytes() == np.ascontiguousarray(b).tobytes())
    if isinstance(a, np.generic):
        return a.tobytes() == b.tobytes()
    if type(a) is object:
        # Nothing but which object it is tells one of these from another, and the code
        # did not ask which: it would have been kept as that very object above.
        return True
    # What is left holds other values. Two that are met again on the way down are being
    # compared already: they lead back to themselves.
    if depth > _DEEP:
        return False
    pair = (id(a), id(b))
    if pair in _comparing:
        return True
    _comparing.add(pair)
    try:
        if isinstance(a, types.FunctionType):
            return _same_function(a, b, depth)
        if isinstance(a, types.MethodType):
            return a.__func__ is b.__func__ and _same(a.__self__, b.__self__, depth + 1)
        if isinstance(a, (types.MethodWrapperType, types.BuiltinMethodType)):
            # A method of a built-in kind, bound to its object.
            return (a.__name__ == b.__name__ and getattr(a, "__self__", None) is not None
                    and _same(a.__self__, getattr(b, "__self__", None), depth + 1))
        if isinstance(a, functools.partial):
            return (_same(a.func, b.func, depth + 1) and _same(a.args, b.args, depth + 1)
                    and _same(a.keywords, b.keywords, depth + 1))
        if isinstance(a, (tuple, list, collections.deque)):
            if len(a) != len(b) or not all(_same(x, y, depth + 1) for x, y in zip(a, b)):
                return False
        elif isinstance(a, dict):
            # In their order too: code that goes through the items depends on it.
            if len(a) != len(b) or not all(_same(key, other, depth + 1) and _same(value, item, depth + 1)
                                           for (key, value), (other, item) in zip(a.items(), b.items())):
                return False
        elif isinstance(a, (set, frozenset)):
            if _shallow(a) != _shallow(b):
                return False
        if type(a) in (tuple, list, dict, set, frozenset):
            return True
        # An object, or a list, a tuple or a dictionary of a class of the model's own: its attributes.
        mine, other = _fields(a), _fields(b)
        if mine is None or other is None:
            if isinstance(a, (tuple, list, dict, set, frozenset, collections.deque)):
                return mine is None and other is None
            # A value of a kind that says itself when two of it are equal, such as a date or a fraction.
            if type(a).__eq__ is object.__eq__:
                return False
            try:
                return bool(a == b)
            except Exception:
                return False
        return mine.keys() == other.keys() and all(_same(mine[key], other[key], depth + 1) for key in mine)
    finally:
        _comparing.discard(pair)


# Pairs of values ``_same`` is comparing now, by their ids.
_comparing = set()


def _same_function(a, b, depth):
    """Whether two functions are the same text over the same values, as when a script defines one again."""
    if a.__code__ != b.__code__ or a.__globals__ is not b.__globals__ or a.__name__ != b.__name__:
        return False
    if not _same(a.__defaults__, b.__defaults__, depth + 1) or not _same(a.__kwdefaults__, b.__kwdefaults__, depth + 1):
        return False
    # What a function keeps as attributes of itself, which its code can read.
    if (a.__dict__ or b.__dict__) and not _same(a.__dict__, b.__dict__, depth + 1):
        return False
    mine, other = a.__closure__ or (), b.__closure__ or ()
    if len(mine) != len(other):
        return False
    for first, second in zip(mine, other):
        try:
            if not _same(first.cell_contents, second.cell_contents, depth + 1):
                return False
        except ValueError:
            return False
    return True


def _fields(value):
    """The attributes an object holds itself, by name; None for what is not just its attributes."""
    from fullflow.System.Component import Component

    kind = type(value)
    if isinstance(value, (State, Component, type, types.ModuleType, types.FunctionType, types.MethodType,
                          BaseException)) or kind.__module__ == "numpy":
        return None
    try:
        held = getattr(value, "__dict__", None)
        if hasattr(value, "evaluate_states"):
            return None
    except Exception:
        return None
    if held is not None and type(held) is not dict:
        return None
    found = dict(held) if held else {}
    slots = False
    for klass in kind.__mro__:
        names = klass.__dict__.get("__slots__")
        if names is None:
            continue
        slots = True
        for name in (names,) if isinstance(names, str) else names:
            if name in ("__dict__", "__weakref__"):
                continue
            if name.startswith("__") and not name.endswith("__"):
                name = "_" + klass.__name__.lstrip("_") + name
            try:
                found[name] = getattr(value, name)
            except Exception:
                found[name] = _MISSING
    if (held is None and not slots) or len(found) > 256:
        return None
    return found


def _same_source(a, b, depth):
    """Whether two States of a formula stand for the same value.

    They do when they are one State, when both are formulas of the same shape,
    or when both are a number written in the formula, which is a State of its
    own that is made again with the formula. Such a State belongs to nothing
    but its formula. Two States that components, balances or tracks hold are
    never taken for one, however equal their numbers are now: a solve can
    change one and not the other.
    """
    if a is b:
        return True
    if type(a) is not State or type(b) is not State or depth > 64:
        return False
    if a._expr is not None and b._expr is not None:
        return _same(a._expr, b._expr, depth + 1)
    if a._expr is not None or b._expr is not None:
        return False
    if a._labels or b._labels or a._iteration_observer is not None or b._iteration_observer is not None:
        return False
    if type(a._value) is float:
        # By its bits, as ``_same`` compares floats.
        if type(b._value) is not float or a._value.hex() != b._value.hex():
            return False
    elif type(a._value) is not int or type(b._value) is not int or a._value != b._value:
        return False
    return (a._lower_bound == b._lower_bound and a._upper_bound == b._upper_bound
            and a._keep_feasible == b._keep_feasible)


class Context:
    """Answers the reader's questions about objects, and records what it assumed."""

    def __init__(self, layout, buffers):
        self.layout = layout
        self.buffers = buffers          # name -> (pointer, tangent pointer or None)
        self.guards = {}
        self.refused = []       # what the model holds and the code being read would change; see ``reset``
        self.node = None
        self.known_values = {}          # (id(owner), name) -> value written while compiling
        self.memo = {}                  # id(State) -> (slots read, their store counts, arrays, block, value)
        self.reading = []               # sets of slots read by the derived values being computed
        self.apart = []                 # (where an array lies, a copy of some of its numbers that NumPy would show)
        self.branch_depth = 0
        self.constants = []             # arrays whose data the code reads
        # Whether the code asked for the number an object has in this process: such code is this
        # process's own, and is not kept for another.
        self.numbered = False
        # States made by arithmetic of States while the code was read: (the State that was made,
        # the State whose method made it, the name of the method, what it was given).
        self.formulas = []
        self.tables = []                # (owner, name, index, array) of arrays read where they lie
        self._table_places = {}
        self.links = {}                 # routine name -> address, set when the code is loaded
        self.fixed = set()              # ids of States read as known values
        self.known_reads = set()        # attributes read as fixed values
        self.source_reads = set()       # those of them that a module or a class holds
        # Float and bool attributes that ``runtime_numbers(owner, name)`` names are read when the code runs.
        self.runtime_numbers = None
        # Plain attributes that were seen to get other numbers between two solves, as
        # (id(owner), name) -> owner: their numbers and tables are read when the code runs
        # too. ``varying_reads`` counts the reads that were made so. With ``in_place`` every
        # table is read where it lies, seen to change or not. ``marks`` are the same attributes
        # whether or not they are read so at the moment: ``varying`` is None while code that
        # needs them fixed is read.
        self.varying = None
        self.marks = {}
        # Numbers that a step in Python was seen to give as whole numbers and as fractions; see ``number_slot``.
        # The keys of those reads in their order, and the marked values that the code being
        # read takes as fixed all the same because it cannot read them as it runs.
        self.fixed_marks = ()
        self.in_place = False
        # What must not be taken as fixed, as (id(owner), name) -> why: a value that a component
        # running in Python changes while the model is solved, or that got another value at the
        # start of one solve after another and cannot be read as the code runs. Code that needs
        # one of these is not compiled.
        self.unreadable = {}
        # ids of the objects that States hold, and of what is inside them.
        # Objects made for the reader in place of ones whose numbers are read as the code runs.
        self.stand_ins = {}
        # The objects of the model that the stand-ins were made for; see ``set_attribute``.
        self._given = {}                # id(array) -> (an array given to a State or an attribute, the place of that)
        self._places = {}               # id of a part that is a copy -> (it, where its array lies, its places there)
        self._several = {}              # id -> an array that is one of several, which the way the code took decides
        self._loaded = {}               # id of an array read from a State -> the region of the code where it was
        self._shared = set()            # places of States and attributes that hold one array with another
        self.code = None


    # ---- Reader hooks ------------------------------------------------------------
    def at(self, node):
        self.node = node

    def mark(self):
        layout = self.layout
        return (dict(self.known_values), self.branch_depth, len(layout.slot_log), len(layout.written_log),
                len(self.guards), len(self.refused))

    def reset(self, mark):
        known, depth, slots, written, guards, refused = mark
        layout = self.layout
        # What the discarded code would change, Python changes when it runs that code. What
        # only the discarded code assumed of it is dropped: the code that is kept does not read
        # it, and would be out of date after every such change.
        changed = self.refused[refused:]
        del self.refused[refused:]
        if changed:
            for key in list(self.guards)[guards:]:
                if any(_holds_object(self.guards[key].value, item) for item in changed):
                    del self.guards[key]
        # Slots made by discarded code are forgotten; their space stays unused.
        for key in layout.slot_log[slots:]:
            layout.slots.pop(key, None)
        del layout.slot_log[slots:]
        for key in layout.written_log[written:]:
            layout.written.discard(key)
        del layout.written_log[written:]
        self.known_values = dict(known)
        self.branch_depth = depth
        self.forget_values()


    def enter_branch(self, test):
        self.branch_depth += 1

    def leave_branch(self):
        self.branch_depth -= 1


    def guard_code(self, function):
        """Assume that ``function`` still runs the code that was read.

        A tool that loads an edited file again can give the same function other
        code and other default values, as a notebook's autoreload does.
        """
        key = (id(function), "__code__")
        if key in self.guards:
            return
        self.guards[key] = Guard(function, "__code__", function.__code__, None)
        self.source_reads.add(key)
        for name in ("__defaults__", "__kwdefaults__"):
            value = getattr(function, name, None)
            if value:
                self.source_reads.add((id(function), name))
                # Found to have other values at the start of a solve, they count as a plain value
                # that a study changes; see ``default_value``.
                self.known_reads.add((id(function), name))
                if self._defaults_read(function, name, value) is None:
                    self._guard(function, name, value)


    def guard_global(self, namespace, name, value):
        if isinstance(value, (types.ModuleType, types.BuiltinFunctionType)):
            # Modules and built-in routines are taken as fixed where an installed package names
            # them. A module of the model's own may choose among them under a name, as
            # ``LAW = math.cos`` does, and a study may give the name another: there it is
            # assumed to be the one that was read.
            if _installed_namespace(namespace):
                return
            key = (id(namespace), name)
            if key not in self.guards:
                self._assume(key, Guard(_Namespace(namespace), name, value, None))
                self.source_reads.add(key)
            return
        self._guard(_Namespace(namespace), name, value)

    def guard_no_global(self, namespace, name):
        """Assume that a module of the model's own gives nothing under ``name``, which the code
        took from Python's built-in names: a script may come to define a ``max`` of its own."""
        if _installed_namespace(namespace):
            return
        key = (id(namespace), name)
        if key not in self.guards:
            self._assume(key, Guard(_Namespace(namespace), name, _MISSING, None))
            self.source_reads.add(key)

    def global_value(self, reader, namespace, name, value):
        """A global, or what a module holds under ``name``: taken as fixed, or read as the code
        runs once it was seen to get another value between two solves."""
        key = (id(namespace), name)
        holder = self.varying.get(key) if self.varying else None
        if type(holder) is _Namespace and key not in self.fixed_marks:
            kinds = None
            if read_number(value):
                self._read_as_it_runs(key)
                return self.number_slot(reader, holder, name, value)
            if lies_ready(value):
                self._read_as_it_runs(key)
                return self.table(reader, holder, name)
            kinds = item_kinds(value)
            if kinds is not None:
                self._read_as_it_runs(key)
                return self.items(reader, holder, name, kinds)
        self.guard_global(namespace, name, value)
        return value


    def _guard(self, owner, name, value):
        key = (id(owner) if not isinstance(owner, _Namespace) else id(owner.namespace), name)
        if key in self.guards:
            return
        digest = None
        # A restore puts a copy of every object back into a State, and the same objects into a component's list.
        objects = {} if isinstance(owner, State) else None
        if isinstance(value, np.ndarray):
            digest = _digest(value)
        elif isinstance(value, (list, dict, set, frozenset) + _HOLDERS) and not isinstance(value, (LocalList, LocalDict)):
            digest = _shallow(value, 0, objects)
        elif isinstance(value, tuple) and _holds_containers(value):
            # A restored network holds equal copies of the lists and dictionaries inside.
            digest = _shallow(value, 0, objects)
        self._assume(key, Guard(owner, name, value, digest))

    def _assume(self, key, guard):
        """Record an assumption the code is made on, unless it is one that cannot be made."""
        why = self.unreadable.get(key) if self.unreadable else None
        if why is not None:
            raise Unsupported(why[0])
        self.guards[key] = guard

    # ---- Attributes ------------------------------------------------------------------
    def get_attribute(self, reader, owner, name):
        if type(owner) is Super:
            return self.super_attribute(reader, owner, name)
        key = (id(owner), name)
        if key in self.known_values:
            return self.known_values[key]
        if isinstance(owner, State):
            if name in _SLOT_ATTRIBUTES:
                return self.state_slot(reader, owner, name)
            if name == "value" and owner._expr is not None:
                return self.derived_value(reader, owner)
        if name in RUNTIME_ATTRIBUTES and name in getattr(owner, "__dict__", {}):
            return self.attribute_slot(reader, owner, name)
        slot = self.layout.find(owner, name)
        if slot is not None and not isinstance(owner, State):
            if key not in self.marks or key in self.layout.written:
                return self.load_slot(reader, slot)
            # The slot was made to read, as the code runs, a value that was seen to change. Code
            # that needs the value fixed is read again without it, and so has to know of this read.
            if self.varying is not None and key not in self.fixed_marks:
                self._read_as_it_runs(key)
                if slot.shape:
                    return self.load_slot(reader, slot)
                return self.number_slot(reader, owner, name, None)
        return self.lookup(reader, owner, name)


    def lookup(self, reader, owner, name):
        """Python's attribute lookup, running properties and ``__getattr__`` through the reader."""
        if isinstance(owner, (types.ModuleType,)):
            try:
                value = getattr(owner, name)
            except AttributeError:
                self._absent(owner, name)
                raise
            if isinstance(value, (types.ModuleType, types.BuiltinFunctionType)):
                # Modules and built-in routines are taken as fixed where an installed package holds
                # them; a module of the model's own can be given another under the name.
                if not _installed_namespace(vars(owner)) and (id(owner), name) not in self.guards:
                    self._assume((id(owner), name), Guard(owner, name, value, None))
                    self.source_reads.add((id(owner), name))
                return value
            if isinstance(value, (types.FunctionType, type)):
                # The module can be given another function or class under the name.
                self._guard(owner, name, value)
                self.source_reads.add((id(owner), name))
                return value
            # A number or a table a module holds can get another value. It is asked of the module,
            # which may work it out when asked.
            return self.held(reader, owner, name, value, source=True)
        if isinstance(owner, type):
            try:
                value = getattr(owner, name)
            except AttributeError:
                self._absent(owner, name)
                raise
            for klass in owner.__mro__:
                if name in klass.__dict__:
                    if _plain_value(klass.__dict__[name]):
                        return self.held(reader, owner, name, value, source=True)
                    break
            if isinstance(value, (types.FunctionType, types.MethodType, type, float, int, str, bytes, bool,
                                  type(None), np.ndarray, np.generic, tuple)) or self._found_again(owner, name, value):
                # A method asked of the class, or what the class of the class works out: the class
                # can be given another. So can it be given another built-in function, partial or
                # bound method, which is told from the first by which object it is. A value that
                # is another object each time it is asked for cannot be compared and is taken as fixed.
                self._guard(owner, name, value)
                self.source_reads.add((id(owner), name))
            return value
        kind = type(owner)
        self._of_its_class(owner, kind)
        descriptor = _MISSING
        for klass in kind.__mro__:
            if name in klass.__dict__:
                descriptor = klass.__dict__[name]
                if isinstance(descriptor, (property, types.FunctionType, staticmethod, classmethod)):
                    # The class can be given another method under the name, and so can a class
                    # between it and the object's own.
                    self.found(kind, name, descriptor)
                break
        if isinstance(descriptor, property):
            if isinstance(descriptor.fget, types.FunctionType):
                return reader.inline(descriptor.fget, [owner], {})
            if descriptor.fget is None:
                raise AttributeError(name)
            raise Unsupported(f"built-in property {name}")
        instance = getattr(owner, "__dict__", None)
        # What the object holds itself comes before a method or a plain value of its class, as in
        # Python. Only a class attribute that also takes assignments, like a property, comes first.
        own = instance is not None and name in instance
        if not own:
            if isinstance(descriptor, (types.FunctionType, staticmethod, classmethod)):
                self._no_own(owner, name, instance)
                if isinstance(descriptor, types.FunctionType):
                    return types.MethodType(descriptor, owner)
                if isinstance(descriptor, staticmethod):
                    return descriptor.__func__
                return types.MethodType(descriptor.__func__, kind)
        if descriptor is not _MISSING and hasattr(type(descriptor), "__get__") and not isinstance(
                descriptor, (types.MemberDescriptorType, types.GetSetDescriptorType)) and \
                (hasattr(type(descriptor), "__set__") or hasattr(type(descriptor), "__delete__")):
            if python_method(descriptor, "__get__") is not None:
                return reader.inline(python_method(descriptor, "__get__"), [descriptor, owner, kind], {})
        if isinstance(descriptor, types.MemberDescriptorType) or own:
            try:
                value = getattr(owner, name)
            except AttributeError:
                value = _MISSING
            if value is not _MISSING:
                if (self.runtime_numbers is not None and type(value) in _EVENT_NUMBERS
                        and self.runtime_numbers(owner, name)):
                    return self.attribute_slot(reader, owner, name)
                if isinstance(owner, (LocalList, LocalDict)):
                    return value
                return self.held(reader, owner, name, value)
        if descriptor is not _MISSING:
            if python_method(descriptor, "__get__") is not None:
                self._no_own(owner, name, instance)
                return reader.inline(python_method(descriptor, "__get__"), [descriptor, owner, kind], {})
            try:
                value = getattr(owner, name)
            except AttributeError:
                # A name the class knows and the object has nothing under yet.
                self._absent(owner, name)
                raise
            if name == "__dict__" and type(value) is dict:
                # What the object holds, asked for as a whole: it counts by its contents.
                self._guard(owner, name, value)
                return value
            if _plain_value(descriptor):
                # A value the class holds: the class can be given another, and so can the object.
                # A stand-in is another object at every reading, and has nothing of its own
                # under the name: there the value is asked of the class that holds it.
                return self.held(reader, klass if id(owner) in self.stand_ins else owner, name, value, source=True)
            if self._found_again(klass, name, descriptor):
                # A built-in function, a partial or a bound method that the class holds: the class
                # can be given another, and the object one of its own.
                self._no_own(owner, name, instance)
                key = (id(klass), name)
                if key not in self.guards:
                    self._assume(key, Guard(klass, name, descriptor, None))
                    self.source_reads.add(key)
            return value
        getattr_function = python_method(owner, "__getattr__")
        if getattr_function is not None:
            # Asked only while neither the object nor its class holds the name.
            self._no_own(owner, name, instance)
            self.found(kind, name, None)
            return reader.inline(getattr_function, [owner, name], {})
        try:
            return getattr(owner, name)
        except AttributeError:
            # The model may give the object this name later: ``getattr(self, "limit", None)``.
            self._absent(owner, name)
            raise


    def found(self, kind, name, value):
        """Assume that looking ``name`` up on the class ``kind`` still finds the method or property
        it found: the class that holds it can be given another, and so can a class nearer ``kind``."""
        key = (id(kind), name)
        if key not in self.guards:
            self._assume(key, Guard(kind, name, getattr(kind, name, _MISSING), None))
            self.source_reads.add(key)


    def held(self, reader, owner, name, value, source=False):
        """The plain value ``owner.name``: taken as fixed and assumed, or read as the code runs.

        It is read as the code runs once it was seen to get another value between two
        solves, where it is a number, a table or a tuple of these. A table is read so
        from the start where a component has code of its own that runs between steps.
        ``source`` says that a module or a class holds the value, as program text does.
        """
        if isinstance(value, (Scalar, Array)):
            # What a stand-in holds; see ``_stand_in``.
            return value
        key = (id(owner), name)
        if source:
            self.source_reads.add(key)
        marked = bool(self.varying) and key in self.varying and key not in self.fixed_marks
        if marked and read_number(value):
            self._read_as_it_runs(key)
            return self.number_slot(reader, owner, name, value)
        if marked or self.in_place:
            kinds = None if lies_ready(value) else item_kinds(value, whole=marked,
                                                              lists=fixed_items(owner) if marked else None)
            if kinds is not None or lies_ready(value):
                self._read_as_it_runs(key)
                # Code that goes on to store the attribute is read again, from a slot.
                self.known_reads.add(key)
                if kinds is None:
                    return self.table(reader, owner, name)
                return self.items(reader, owner, name, kinds)
        self._guard(owner, name, value)
        self.known_reads.add(key)
        return value


    def table(self, reader, owner, name, index=None):
        """The array ``owner.name``, or its item ``index``, read where it lies.

        The code keeps no copy and assumes only the array's shape, so another
        array of that shape can take its place without new code.
        """
        value = getattr(owner, name)
        if index is not None:
            value = item_of(value, index)
        if not lies_ready(value):
            raise Unsupported("a table that is not a contiguous array of floats")
        key = (id(owner), name, index)
        place = self._table_places.get(key)
        if place is None:
            self._assume(key + ("table",), Guard(TableShape(owner, name, index), "shape", value.shape, None))
            place = self._table_places[key] = len(self.tables)
            self.tables.append((owner, name, index, value))
        pointer = self.constant_pointer(reader.code, place, "table")
        return Array("f", value.shape, pointer, None, readonly=True)

    def items(self, reader, owner, name, kinds):
        """The tuple ``owner.name`` of tables and numbers, each read as the code runs.

        The code assumes how many items there are, what each is and the shape of
        each table: another tuple of that make can take its place without new code.
        A list and a dictionary are read the same way; see ``item_kinds``.
        """
        key = (id(owner), name, "items")
        if key not in self.guards:
            self._assume(key, Guard(ItemKinds(owner, name), "kinds", kinds, None))
        return self._items(reader, owner, name, kinds, None, getattr(owner, name))


    def linked(self, code, name, address, kind):
        """The routine at ``address`` as a pointer set when the code is loaded.

        The code names the routine, never its address, so the same model gives
        the same code in every process.
        """
        self.links[name] = address
        module = code.module
        try:
            variable = module.get_global(name)
        except KeyError:
            variable = ir.GlobalVariable(module, kind.as_pointer(), name)
            variable.initializer = ir.Constant(kind.as_pointer(), None)
        return code.builder.load(variable)


_NAMESPACES = {}


def _installed_namespace(namespace) -> bool:
    """Whether ``namespace`` holds the names of a module of an installed package, or of Python itself."""
    key = id(namespace)
    found = _NAMESPACES.get(key)
    if found is None or found[0] is not namespace:
        from .reader import _is_installed

        filename = namespace.get("__file__")
        if isinstance(filename, str):
            installed = _is_installed(filename)
        else:
            # Modules written in C have no file of Python code; a script, a notebook and a
            # module made as the program runs are the model's own.
            name = namespace.get("__name__")
            module = sys.modules.get(name) if isinstance(name, str) else None
            installed = module is not None and name != "__main__" and (
                name in sys.builtin_module_names or isinstance(getattr(module, "__file__", None), str)
                and _is_installed(module.__file__))
        if len(_NAMESPACES) > 4096:
            _NAMESPACES.clear()
        found = _NAMESPACES[key] = (namespace, installed)
    return found[1]


# Globals with these names are not read through a ``_Namespace``: it has attributes of its own by them.
_OWN_NAMES = frozenset(("namespace", "get"))


def check(guard):
    owner = guard.owner
    current = owner.get(guard.name) if isinstance(owner, _Namespace) else getattr(owner, guard.name, _MISSING)
    if guard.digest is not None:
        # Containers count by their contents, not by which object holds them.
        if type(current) is not type(guard.value):
            return False
        if shared_arrays.verified(guard, current):
            return True
        if isinstance(current, np.ndarray):
            holds = _array_matches(current, guard.digest)
        else:
            holds = _matches(current, guard.digest)
        if holds:
            shared_arrays.mark_verified(guard, current)
        return holds
    return _same(current, guard.value)


def _plain_value(value):
    """Whether a class holds ``value`` as a value: not a method, a property or another class."""
    return not (hasattr(type(value), "__get__")
                or isinstance(value, (type, types.ModuleType, types.BuiltinFunctionType)))


def _holds_containers(value, depth=0):
    """True for a tuple with a list, dictionary, set or array somewhere inside: it counts by its contents."""
    for item in value:
        if isinstance(item, (list, dict, set, frozenset, np.ndarray) + _HOLDERS):
            return True
        if isinstance(item, tuple) and depth < _DEEP and _holds_containers(item, depth + 1):
            return True
    return False


def _holds_object(value, item, depth=0):
    """Whether ``value`` is the object ``item`` or holds it as far down as ``_shallow`` looks."""
    if value is item:
        return True
    if depth >= _DEEP:
        return False
    if isinstance(value, dict):
        return any(_holds_object(inner, item, depth + 1) for inner in value.values())
    if isinstance(value, (list, tuple, collections.deque)):
        return any(_holds_object(inner, item, depth + 1) for inner in value)
    return False


def _shallow(value, depth=0, objects=None):
    """A key for a container's contents: numbers by value, other objects by identity.

    Checkpoint restores put back equal copies of lists and tuples, which must
    still count as unchanged. Kinds made from list, tuple, dictionary and set
    count as these do.

    With ``objects``, a dictionary to work in, an object inside counts by its
    attributes. That is for what a State holds: a restore puts back a copy of
    every object in it, where a component's own list gets the same objects back.
    """
    kind = type(value)
    if kind is float:
        return value.hex()
    if kind in (int, str, bool, bytes, type(None)):
        return (kind, value)
    if depth < _DEEP:
        if isinstance(value, (list, tuple)):
            return (kind, tuple(_shallow(item, depth + 1, objects) for item in value))
        if isinstance(value, dict):
            return (kind, tuple((_shallow(k, depth + 1, objects), _shallow(v, depth + 1, objects))
                                for k, v in value.items()))
        if isinstance(value, (set, frozenset)):
            # In the order the set goes through its items, which code that goes through them
            # depends on: two sets of the same items can be in two orders.
            return (kind, tuple(_shallow(item, depth + 1, objects) for item in value))
        if isinstance(value, np.ndarray):
            return _digest(value)
        if isinstance(value, np.generic):
            return (kind, value.tobytes())
        if isinstance(value, _HOLDERS):
            return _holder(value, depth, objects)
        if objects is not None and not (_pinned and id(value) in _pinned):
            found = objects.get(id(value))
            if found is not None:
                # Met before on the way down, also where it leads back to itself.
                return found
            fields = _fields(value)
            if fields is not None:
                objects[id(value)] = id(value)
                found = objects[id(value)] = (_OBJECT, kind, tuple(
                    (name, _shallow(item, depth + 1, objects)) for name, item in fields.items()), _plain_part(value))
                return found
    return id(value)


def _plain_part(value):
    """The number or the name inside an object of a class made from float, int, str or bytes; None for others."""
    if isinstance(value, float):
        return float(value).hex()
    if isinstance(value, int):
        return int(value)
    if isinstance(value, str):
        return str.__getitem__(value, slice(None))
    if isinstance(value, bytes):
        return bytes(value)
    return None


class _Missing:
    pass


_MISSING = _Missing()
