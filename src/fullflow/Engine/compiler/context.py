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
import math
import sys
import types
import weakref

import numpy as np
from llvmlite import ir

from fullflow.System.State import State
from fullflow.Engine import shared_arrays
from fullflow.Engine.expressions import BinaryExpression, ValueReference

from .emit import D, DP, I64, Array, Chosen, Scalar, Unsupported, _place, same_options
from .reader import LocalDict, LocalList, Super, _regions, python_method, runtime
from . import outside


_KIND = {float: "f", bool: "b", int: "i"}
_FLOATS = frozenset((float,))
# Numbers held as plain attributes that code can read as it runs, in place of taking them as fixed.
# Each is read as what it is: a whole number as a whole number, a float as a float. The code
# assumes which of them it has; see ``NumberKind``.
_READ_NUMBERS = (bool, float, int, np.float64, np.bool_)
# Whole numbers the code can hold: the buffers keep every number as a float.
_WHOLE = 2 ** 53
# Those of them that the solver changes at events.
_EVENT_NUMBERS = (bool, float, np.float64, np.bool_)
# Attributes the solver changes between steps; they are read from slots.
RUNTIME_ATTRIBUTES = frozenset({"_transient_dt"})
_SLOT_ATTRIBUTES = {"_value": "values", "_previous": "previous", "_second_previous": "second"}


class Slot:
    __slots__ = ("buffer", "offset", "kind", "shape", "size", "owner", "name")

    def __init__(self, buffer, offset, kind, shape, owner, name):
        self.buffer = buffer
        self.offset = offset
        self.kind = kind
        self.shape = tuple(shape)
        self.size = math.prod(self.shape)
        self.owner = owner
        self.name = name


# The name of the slot that says which of its options a State held when the buffers were filled.
CHOICE = "_choice"


def value_kind(value):
    """(kind, shape) of a number or numeric array, or None."""
    kind = _KIND.get(type(value))
    if kind is not None:
        return kind, ()
    if isinstance(value, np.ndarray) and value.dtype.kind in "biuf":
        return {"b": "b", "i": "i", "u": "i", "f": "f"}[value.dtype.kind], value.shape
    if isinstance(value, np.floating):
        return "f", ()
    return None


class Layout:
    """Slots in the value, previous and attribute buffers."""

    def __init__(self):
        self.slots = {}          # (id(owner), name) -> Slot
        self.owners = {}         # id(owner) -> owner, kept alive
        self.sizes = {"values": 0, "previous": 0, "second": 0, "work": 0}
        self.written = set()     # slot keys stored by compiled code
        self.slot_log = []       # slot keys in the order they were made
        self.written_log = []    # keys in the order they joined ``written``
        self.writes = {}         # key -> how many stores the code has made to it so far
        self.step_log = None     # keys stored to by the step being compiled
        # Of those, the keys it stores to on every way through it: stored where the code is read
        # in the stretch the step began in; see ``reader._regions``.
        self.sure_log = None
        self.sure_region = None
        self.views = {}          # (id(owner), name) -> OptionalNumber
        # Lookups whose function runs in Python: (id(component), how its inputs are built) -> Outside.
        self.outside = {}
        self.outside_list = []   # the same, by number
        self.outside_outputs = {}    # id(output State) -> the Lookup
        self.outside_reasons = {}    # id(Lookup) -> why its function could not be read
        self.network_readers = set() # ids of Lookups whose function can read States on its own
        self.live_buffers = None     # gives the buffers in use, once there are any
        # Slots only extra entries use: one that no longer fits does not stop
        # the residual, it only marks those entries unusable.
        self.soft = set()
        self.soft_failed = False
        # Keys of the float slots that a step in Python gives: a whole number or a truth value
        # is taken there as the float it equals, as Python takes the one for the other.
        self.any_number = set()
        # States whose value is one of several texts, where the steps of the code keep to the one
        # the State held when the buffers were filled: key of its slot -> (the State, its options, the slot).
        self.choices = {}
        # Ids of the States that follow a formula and hold one text through the steps of the code:
        # a full history takes what such a State holds where the steps end.
        self.held = set()

    def slot(self, owner, name, kind, shape, buffer=None, kept=False):
        """The slot of ``owner.name``; ``buffer`` "work" for arrays the solver itself fills and reads.

        A ``kept`` slot stays when the code that asked for it is discarded.
        """
        key = (id(owner), name)
        slot = self.slots.get(key)
        if slot is not None:
            return slot
        buffer = buffer or _SLOT_ATTRIBUTES.get(name, "values")
        slot = Slot(buffer, self.sizes[buffer], kind, shape, owner, name)
        self.sizes[buffer] += slot.size
        self.slots[key] = slot
        if not kept:
            self.slot_log.append(key)
        self.owners[id(owner)] = owner
        return slot

    def write(self, slot):
        key = (id(slot.owner), slot.name)
        self.writes[key] = self.writes.get(key, 0) + 1
        if self.step_log is not None:
            self.step_log.add(key)
            if self.sure_log is not None and self.sure_region == _regions[-1]:
                self.sure_log.add(key)
        if key not in self.written:
            self.written.add(key)
            self.written_log.append(key)

    def find(self, owner, name):
        return self.slots.get((id(owner), name))

    def forget_outside(self, record=None):
        """Empty the memo of ``record``, or of every function that runs in Python."""
        buffers = self.live_buffers() if self.live_buffers is not None else None
        if buffers is None:
            return
        for item in (self.outside_list if record is None else (record,)):
            item.forget(self, buffers)

    def buffers(self):
        return {name: np.zeros(max(size, 1)) for name, size in self.sizes.items()}

    def _plan(self):
        """Slots of single floats, moved together, and the other slots, for gather and scatter."""
        mark = (len(self.slots), len(self.written), len(self.soft))
        plan = self.__dict__.get("_moves")
        if plan is not None and plan[0] == mark:
            return plan[1]

        def split(keys):
            floats, rest = {}, []
            for key in keys:
                slot = self.slots[key]
                if slot.buffer == "work":
                    continue
                if slot.shape or slot.kind != "f":
                    rest.append((key, slot))
                else:
                    # Slots only extra entries use may hold None: kept apart, they slow no others.
                    floats.setdefault((slot.buffer, key in self.soft), []).append(slot)
            groups = tuple((buffer, np.array([slot.offset for slot in group], dtype=np.intp),
                            tuple((slot.owner, slot.name) for slot in group),
                            tuple(((id(slot.owner), slot.name), slot) for slot in group))
                           for (buffer, _), group in floats.items())
            return groups, tuple(rest)

        plan = (split(self.slots), split(self.written))
        self._moves = (mark, plan)
        return plan

    def gather(self, buffers):
        """Copy current Python values into the buffers; False if a type changed."""
        self.soft_failed = False
        (groups, rest), _ = self._plan()
        for buffer, offsets, pairs, items in groups:
            try:
                found = [getattr(owner, name) for owner, name in pairs]
            except (AttributeError, TypeError, ValueError, LookupError):
                found = None
            if found is not None and _FLOATS.issuperset(map(type, found)):
                buffers[buffer][offsets] = found
            elif not self._gather(buffers, items):
                return False
        self._choose(buffers)
        return self._gather(buffers, rest)

    def _choose(self, buffers):
        """Say which of its options each State of ``choices`` holds now: its place among them and one more.

        Zero stands for a value that is none of them, and for a slot that was never filled:
        the code then takes no step.
        """
        work = buffers["work"]
        for key, (state, options, slot) in self.choices.items():
            if self.slots.get(key) is not slot:
                # Of code that was read and not kept.
                continue
            try:
                place = _place(state.value, options)
            except Exception:  # noqa: BLE001 - a value that cannot be worked out now is none of them
                place = None
            work[slot.offset] = 0.0 if place is None else place + 1.0

    def _gather(self, buffers, items):
        soft = self.soft
        for key, slot in items:
            if slot.buffer == "work":
                continue
            try:
                value = getattr(slot.owner, slot.name)
            except (AttributeError, TypeError, ValueError, LookupError):
                value = None
            target = buffers[slot.buffer]
            if slot.shape:
                if isinstance(value, np.ndarray) and value.shape == slot.shape:
                    target[slot.offset:slot.offset + slot.size] = value.ravel()
                    continue
            else:
                found = number_kind(value)
                if found is not None and found[0] == slot.kind and not found[1] \
                        and (slot.kind != "i" or -_WHOLE <= value <= _WHOLE):
                    target[slot.offset] = value
                    continue
                if found is not None and not found[1] and key in self.any_number and slot.kind == "f" \
                        and -_WHOLE <= value <= _WHOLE:
                    target[slot.offset] = value
                    continue
            if value is None and slot.name == "_second_previous":
                # No second previous value yet: NaN until two steps have been accepted.
                target[slot.offset:slot.offset + slot.size] = np.nan
                continue
            if value is None and slot.name == "_previous" and self._stand_in(target, slot):
                continue
            if key not in soft:
                return False
            self.soft_failed = True
        return True

    def _stand_in(self, target, slot):
        """Before the first accepted point, a previous value stands in as the current one.

        The code was read with the same stand-in. True when the State has a
        value of the slot's kind to stand in.
        """
        owner = slot.owner
        if not getattr(owner, "is_assigned", False):
            return False
        try:
            value = owner.value
        except (AttributeError, TypeError, ValueError):
            return False
        if slot.shape:
            if not isinstance(value, np.ndarray) or value.shape != slot.shape:
                return False
            target[slot.offset:slot.offset + slot.size] = value.ravel()
            return True
        found = value_kind(value)
        if found is None or found[1]:
            return False
        if found[0] != slot.kind and not (slot.kind == "f" and (id(owner), slot.name) in self.any_number):
            return False
        target[slot.offset] = value
        return True

    def gather_slots(self, buffers, slots):
        """Copy the current Python values of ``slots`` into the buffers."""
        for slot in slots:
            value = getattr(slot.owner, slot.name)
            target = buffers[slot.buffer]
            if slot.shape:
                target[slot.offset:slot.offset + slot.size] = np.asarray(value, dtype=float).ravel()
            else:
                target[slot.offset] = value

    def scatter(self, buffers, keys=None):
        """Write the stored values back into the Python objects."""
        if keys is None:
            _, (groups, rest) = self._plan()
            for buffer, offsets, pairs, _ in groups:
                for (owner, name), number in zip(pairs, buffers[buffer][offsets].tolist()):
                    if number != number and name == "_second_previous":
                        number = None
                    setattr(owner, name, number)
            keys = (key for key, _ in rest)
        for key in keys:
            slot = self.slots[key]
            if slot.buffer == "work":
                continue
            source = buffers[slot.buffer]
            if slot.shape:
                dtype = {"f": float, "i": np.int64, "b": bool}[slot.kind]
                held = source[slot.offset:slot.offset + slot.size]
                if slot.name == "_second_previous" and np.isnan(held).all():
                    value = None
                else:
                    value = held.astype(dtype).reshape(slot.shape)
            else:
                number = float(source[slot.offset])
                if number != number and slot.name == "_second_previous":
                    value = None
                else:
                    value = number if slot.kind == "f" else (bool(number) if slot.kind == "b" else int(number))
            owner = slot.owner
            if key not in self.written and not isinstance(owner, State):
                # A number that code only reads, on an object or on a class: it goes where it is
                # kept, which may be the class the object is of.
                put(owner, slot.name, value)
            else:
                setattr(owner, slot.name, value)


class OptionalNumber:
    """``owner.name``, a number or None, read as a float (NaN for None)."""

    __slots__ = ("owner", "name")

    def __init__(self, owner, name):
        self.owner = owner
        self.name = name

    @property
    def value(self):
        value = getattr(self.owner, self.name)
        return float("nan") if value is None else float(value)


def number_kind(value):
    """``value_kind`` that also knows a NumPy truth value, which a comparison of NumPy numbers gives."""
    found = value_kind(value)
    if found is None and isinstance(value, np.bool_):
        return "b", ()
    return found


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

    def __init__(self, owner, name):
        self.owner = owner
        self.name = name

    @property
    def held(self):
        return self.name in getattr(self.owner, "__dict__", ())


class NumberKind:
    """Whether the plain number ``owner.name`` is a whole number ('i'), a float ('f') or a truth value ('b')."""

    __slots__ = ("owner", "name")

    def __init__(self, owner, name):
        self.owner = owner
        self.name = name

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


class Absent:
    """Whether an object, a class or a module has nothing under a name."""

    __slots__ = ("owner", "name")

    def __init__(self, owner, name):
        self.owner = owner
        self.name = name

    @property
    def absent(self):
        try:
            getattr(self.owner, self.name)
        except AttributeError:
            return True
        except Exception:
            return False
        return False


class ItemKinds:
    """What the items of the tuple, the list or the dictionary ``owner.name`` are; see ``item_kinds``."""

    __slots__ = ("owner", "name")

    def __init__(self, owner, name):
        self.owner = owner
        self.name = name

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


class ItemNumber:
    """The number at ``index`` of the tuple or the list ``owner.name``, or under that name in the dictionary."""

    __slots__ = ("owner", "name", "index")

    def __init__(self, owner, name, index):
        self.owner = owner
        self.name = name
        self.index = index

    @property
    def value(self):
        return item_of(getattr(self.owner, self.name), self.index)


class TableShape:
    """The shape of a table that compiled code reads where it lies; None once it is no such table.

    Asking for the shape also points the code at the array that is there now. The shape
    is asked for whenever the code is checked against the model, which is before the code
    runs. ``readers`` are the compiled functions of one program that read the table, each
    with its number for it: every one is compared with the array and with where its
    numbers lie, so that neither another array nor the same array moved goes unseen.
    """

    __slots__ = ("owner", "name", "index", "readers")

    def __init__(self, owner, name, index):
        self.owner = owner
        self.name = name
        self.index = index
        self.readers = ()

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


class _Every:
    """Stands for the ids of all objects."""

    def __contains__(self, key):
        return True

    def __len__(self):
        return 0

    def add(self, key):
        pass


_EVERY = _Every()

# Set for a class that a program made, whose objects can be given another class.
_HEAP_TYPE = 1 << 9
# Class -> whether the code assumes that an object of it stays of it; see ``Context._of_its_class``.
_CLASS_ASSUMED = {}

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
        self.no_runtime_errors = []
        self.node = None
        self.known_values = {}          # (id(owner), name) -> value written while compiling
        self.memo = {}                  # id(State) -> (slots read, their store counts, arrays, block, value)
        self.outside_done = {}          # id(Lookup) -> the same, for a function that runs in Python
        self.reading = []               # sets of slots read by the derived values being computed
        self.array_writes = 0
        self.branch_depth = 0
        self.constants = []             # arrays whose data the code reads
        self.constant_sources = []      # for each of them, the array of the model it is a copy of
        # Whether the code asked for the number an object has in this process: such code is this
        # process's own, and is not kept for another.
        self.numbered = False
        # States made by arithmetic of States while the code was read: (the State that was made,
        # the State whose method made it, the name of the method, what it was given).
        self.formulas = []
        self.tables = []                # (owner, name, index, array) of arrays read where they lie
        self._table_places = {}
        self.links = {}                 # routine name -> address, set when the code is loaded
        self.entry_names = {}           # address of a compiled function this code calls -> its name here
        self.tangent_slots = None       # slot keys that may carry a tangent; None means all
        self.fixed = set()              # ids of States read as known values
        self._changing = None           # guards checked at every step
        self._every = None              # (guard count, all guards split for checking)
        self.read_log = None            # keys the step being compiled reads before storing to them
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
        self.widened = {}
        self.varying_reads = 0
        # The keys of those reads in their order, and the marked values that the code being
        # read takes as fixed all the same because it cannot read them as it runs.
        self.varying_keys = []
        self.fixed_marks = ()
        self.in_place = False
        # What must not be taken as fixed, as (id(owner), name) -> why: a value that a component
        # running in Python changes while the model is solved, or that got another value at the
        # start of one solve after another and cannot be read as the code runs. Code that needs
        # one of these is not compiled.
        self.unreadable = {}
        # ids of the objects that States hold, and of what is inside them.
        self.state_objects = set()
        # Objects made for the reader in place of ones whose numbers are read as the code runs.
        self.stand_ins = {}
        # The objects of the model that the stand-ins were made for; see ``set_attribute``.
        self.stood_for = {}
        self._roots = {}                # id(array) -> (the array, where its numbers lie); see ``root_of``
        self._given = {}                # id(array) -> (an array given to a State or an attribute, the place of that)
        self._shared = set()            # places of States and attributes that hold one array with another
        self.code = None

    def release(self):
        """Forget what only reading needed, so the objects of the program text can go."""
        self.buffers = None
        self.memo = {}
        self.known_values = {}
        self.outside_done = {}
        self.reading = []
        self.node = None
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
            self._every = self._changing = None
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

    def forget_values(self):
        """Values computed so far are not used again: other code may have changed what they read."""
        self.memo.clear()
        self.outside_done.clear()

    def enter_branch(self, test):
        self.branch_depth += 1

    def leave_branch(self):
        self.branch_depth -= 1

    def is_view(self, owner, name):
        return None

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

    def _defaults_read(self, function, name, value):
        """What the default values ``function.name`` are, where they are read as the code runs; else None."""
        key = (id(function), name)
        if not self.varying or key not in self.varying or key in self.fixed_marks:
            return None
        return item_kinds(value, lists=_shallow)

    def default_value(self, reader, function, name, place):
        """The default value of an argument of ``function``: item ``place`` of its ``__defaults__``,
        or what its ``__kwdefaults__`` hold under that name.

        Taken as fixed, or read as the code runs once a study was seen to give the function
        other defaults.
        """
        value = getattr(function, name)
        kinds = self._defaults_read(function, name, value)
        if kinds is None:
            return value[place]
        self._read_as_it_runs((id(function), name))
        return self.items(reader, function, name, kinds)[place]

    def guard_closure(self, cell, value):
        self._guard(cell, "cell_contents", value)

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

    def _read_as_it_runs(self, key):
        """Note that the value under ``key``, which was seen to change, is read as the code runs."""
        self.varying_reads += 1
        self.varying_keys.append(key)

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
        if type(owner) is outside.Result:
            return outside.output(self, reader, owner, name)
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

    def super_attribute(self, reader, found, name):
        """``super().name``: what the first class after the method's own gives the object under ``name``."""
        instance = found.instance
        kind = type(instance)
        self._of_its_class(instance, kind)
        order = kind.__mro__
        # The class can be given other base classes, which changes whose turn it is.
        self._guard(kind, "__mro__", order)
        self.source_reads.add((id(kind), "__mro__"))
        after = order[order.index(found.start) + 1:]
        for position, klass in enumerate(after):
            if name not in klass.__dict__:
                continue
            descriptor = klass.__dict__[name]
            # A class on the way can be given the name, and this one another value under it.
            for passed in after[:position + 1]:
                self.found(passed, name, None)
            if isinstance(descriptor, types.FunctionType):
                return types.MethodType(descriptor, instance)
            if isinstance(descriptor, staticmethod):
                return descriptor.__func__
            if isinstance(descriptor, classmethod):
                return types.MethodType(descriptor.__func__, kind)
            if isinstance(descriptor, property):
                if isinstance(descriptor.fget, types.FunctionType):
                    return reader.inline(descriptor.fget, [instance], {})
                raise Unsupported(f"built-in property {name}")
            if _plain_value(descriptor):
                return self.held(reader, klass, name, descriptor, source=True)
            raise Unsupported(f"super().{name}")
        raise Unsupported(f"super().{name}")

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

    @staticmethod
    def _found_again(owner, name, value) -> bool:
        """Whether asking the class ``owner`` for ``name`` once more gives ``value`` again, or what can stand for it."""
        try:
            again = getattr(owner, name)
        except Exception:
            return False
        if again is value:
            return True
        try:
            return bool(_same(again, value))
        except Exception:
            return False

    def _absent(self, owner, name):
        """Assume that ``owner`` still has nothing under ``name``."""
        key = (id(owner), name, "absent")
        if key not in self.guards:
            self._assume(key, Guard(Absent(owner, name), "absent", True, None))

    def found(self, kind, name, value):
        """Assume that looking ``name`` up on the class ``kind`` still finds the method or property
        it found: the class that holds it can be given another, and so can a class nearer ``kind``."""
        key = (id(kind), name)
        if key not in self.guards:
            self._assume(key, Guard(kind, name, getattr(kind, name, _MISSING), None))
            self.source_reads.add(key)

    def _of_its_class(self, owner, kind):
        """Assume that ``owner`` is still of the class its attributes were looked up in.

        An object of a class of the model's own can be given another class.
        Objects of FullFlow that are not components are left out.
        """
        needed = _CLASS_ASSUMED.get(kind)
        if needed is None:
            needed = _CLASS_ASSUMED[kind] = bool(kind.__flags__ & _HEAP_TYPE) and not (
                kind.__module__.startswith("fullflow.") and not hasattr(kind, "evaluate_states"))
        if not needed:
            return
        key = (id(owner), "__class__")
        if key not in self.guards:
            self.guards[key] = Guard(owner, "__class__", kind, None)

    def _no_own(self, owner, name, instance):
        """Assume that ``owner`` holds nothing of its own under ``name``, which its class gives.

        A model's object may be given a function or a value of its own under the name of a
        method of its class. Objects of FullFlow that are not components are left out.
        """
        if instance is None:
            return
        kind = type(owner)
        if kind.__module__.startswith("fullflow.") and not hasattr(kind, "evaluate_states"):
            return
        key = (id(owner), name, "own")
        if key not in self.guards:
            self._assume(key, Guard(Own(owner, name), "held", False, None))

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

    def set_attribute(self, reader, owner, name, value, direct=False):
        if id(owner) in self.stand_ins or id(owner) in self.stood_for:
            # Its numbers are read from a place of their own, filled where a solve starts: what
            # is written here would not reach whoever reads them.
            raise Unsupported(f"changing a {type(owner).__name__} whose numbers change between solves")
        if isinstance(owner, State) and name in _SLOT_ATTRIBUTES:
            if name != "_value":
                raise Unsupported("changing the history of a State")
            return self.store_state(reader, owner, value)
        if name in RUNTIME_ATTRIBUTES:
            raise Unsupported(f"setting {name} while evaluating")
        for klass in (() if direct else type(owner).__mro__):
            if name in klass.__dict__:
                descriptor = klass.__dict__[name]
                if isinstance(descriptor, property):
                    if not isinstance(descriptor.fset, types.FunctionType):
                        raise Unsupported(f"setting property {name}")
                    reader.inline(descriptor.fset, [owner, value], {})
                    return
                break
        setter = None if direct else python_method(owner, "__setattr__")
        if setter is not None:
            reader.inline(setter, [owner, name, value], {})
            return
        key = (id(owner), name)
        found = ((value.dtype, value.shape) if isinstance(value, Array) else (value.kind, ())) \
            if runtime(value) else value_kind(value)
        slot = self.layout.find(owner, name)
        if found is not None and not isinstance(owner, (types.ModuleType, type)):
            # A number kept on an object between evaluations lives in a slot.
            if slot is None:
                slot = self.layout.slot(owner, name, *found)
            if (slot.kind, slot.shape) != found:
                raise Unsupported(f"attribute {name} changes type while evaluating")
            # Whoever reads the number reads it from this object: another one that holds the
            # same, put in its place for one of them, is another object to write to.
            pin(owner)
            self.store_slot(reader, slot, value)
            if slot.shape:
                self.gave(slot, value)
            return
        current = self.known_values.get(key, getattr(owner, name, _MISSING))
        if slot is None and not runtime(value) and _same(current, value):
            return
        raise Unsupported(f"setting attribute {name} of a {type(owner).__name__} while evaluating")

    def mutate_known(self, reader, owner, name, args, kwargs):
        self.refuse(owner, f"changing a {type(owner).__name__} while evaluating")

    def refuse(self, owner, why):
        """Code that changes ``owner``, which the model holds, is left to Python; see ``reset``."""
        self.refused.append(owner)
        raise Unsupported(why)

    # ---- State slots --------------------------------------------------------------------
    def state_slot(self, reader, state, name):
        layout = self.layout
        if name == "_value" and id(state) in layout.outside_outputs:
            # What a function that runs in Python returned for its inputs here.
            return outside.itself(self, reader, outside.current(self, reader, layout.outside_outputs[id(state)]))
        slot = layout.find(state, name)
        if slot is None and name == "_value" and id(state) in self.fixed:
            # Nothing changes this State while solving: its value is part of the code.
            value = state._value
            self._guard(state, name, value)
            self._held_by_state(value)
            return value
        if slot is None:
            value = getattr(state, name)
            found = value_kind(value)
            if found is None:
                key = (id(state), name)
                if name == "_value" and self.varying and key in self.varying and key not in self.fixed_marks:
                    # A list or a dictionary of numbers that a study changes: each number is read as the code runs.
                    kinds = item_kinds(value, lists=fixed_items(state))
                    if kinds is not None:
                        self._read_as_it_runs(key)
                        return self.items(reader, state, name, kinds)
                # None, strings and other objects are taken as fixed.
                self._guard(state, name, value)
                self._held_by_state(value)
                return value
            if name != "_value" and found[0] != "f" and (id(state), "_value") in layout.any_number:
                # A step in Python gives this State whole numbers and fractions in turn: its
                # history holds floats, as its value does.
                found = ("f", found[1])
                layout.any_number.add((id(state), name))
            slot = layout.slot(state, name, *found)
        return self.load_slot(reader, slot)

    def _held_by_state(self, value, depth=0):
        """Remember the objects that a State holds, and those inside them.

        A State keeps a copy of what it is given: a restore puts back another copy.
        Where the code asks whether such an object is one particular other object and
        it is not, no later copy is either; see ``Library.told_apart``.
        """
        if not one_of_many(value) or isinstance(value, np.ndarray) or id(value) in self.state_objects:
            return
        if len(self.state_objects) > 4096:
            # Too many to follow: the next question about any object is left to Python.
            self.state_objects = _EVERY
            return
        self.state_objects.add(id(value))
        if depth >= 4:
            return
        if isinstance(value, (list, tuple, set, frozenset)):
            items = value
        elif isinstance(value, dict):
            items = list(value) + list(value.values())
        else:
            fields = _fields(value)
            items = fields.values() if fields else ()
        for item in items:
            self._held_by_state(item, depth + 1)

    def load_slot(self, reader, slot, read=True):
        """The slot as a scalar or array; ``read`` False when only its place is wanted, for a store."""
        code = reader.code
        if read and (self.reading or self.read_log is not None):
            key = (id(slot.owner), slot.name)
            for found in self.reading:
                found.add(key)
            if self.read_log is not None and key not in self.layout.step_log:
                self.read_log.add(key)
        pointer, tangents = self.buffers[slot.buffer]
        b = code.builder
        where = b.gep(pointer, [I64(slot.offset)]) if slot.offset else pointer
        tangent = None
        if code.width and tangents is not None and slot.kind == "f" and self._has_tangent(slot):
            tangent = b.gep(tangents, [I64(slot.offset * code.width)]) if slot.offset else tangents
        array = Array(slot.kind, slot.shape, where, tangent, readonly=slot.buffer not in ("values", "work"))
        if slot.shape:
            self._roots[id(array)] = (array, (id(slot.owner), slot.name))
            return array
        scalar = code.load(array, 0)
        scalar.numpy = False
        return scalar

    def _has_tangent(self, slot):
        if slot.buffer != "values":
            return False
        return self.tangent_slots is None or (id(slot.owner), slot.name) in self.tangent_slots

    def keeps_to(self, reader, state, chosen):
        """Stop the code, for Python to go on, where ``state`` holds another of its options than
        when the buffers were filled.

        The history of such a State is Python's to keep. It keeps it right after a stretch of
        steps in which the State held one value, so the code makes sure of that: a step at which
        the value has become another is not taken by it.
        """
        layout, code = self.layout, reader.code
        key = (id(state), CHOICE)
        found = layout.choices.get(key)
        slot = layout.find(state, CHOICE)
        if slot is None or found is None or found[2] is not slot:
            slot = layout.slot(state, CHOICE, "f", (), buffer="work")
            layout.choices[key] = (state, chosen.options, slot)
        elif not same_options(found[1], chosen.options):
            raise Unsupported("a State that is one of several values, and of others where it is read again")
        held = self.load_slot(reader, slot, read=False)
        now = code.as_float(Scalar("i", code.builder.add(chosen.which.value, I64(1))))
        code.fail(code.compare("!=", now, held).value, "python")
        layout.held.add(id(state))

    def store_state(self, reader, state, value):
        code = reader.code
        layout = self.layout
        if isinstance(value, Chosen):
            raise Unsupported("giving a State a value that is one of several, which the code that runs decides")
        if type(value) is outside.Result:
            # Kept in the memo of the function that returned it.
            return
        slot = layout.find(state, "_value")
        found = None
        if runtime(value):
            found = (value.dtype, value.shape) if isinstance(value, Array) else (value.kind, ())
        else:
            found = value_kind(value)
            if found is None:
                current = self.known_values.get((id(state), "_value"), state._value)
                if slot is None and _same(current, value):
                    return
                raise Unsupported("storing a value that is not a number in a State")
        if slot is None:
            slot = layout.slot(state, "_value", *found)
        if found != (slot.kind, slot.shape):
            raise Unsupported("a State changes type while evaluating")
        self.store_slot(reader, slot, value)
        if slot.shape:
            self.gave(slot, value)

    def store_slot(self, reader, slot, value):
        code = reader.code
        if slot.shape:
            target = self.load_slot(reader, slot, read=False)
            source = value if runtime(value) else reader.library.constant_array(reader, np.asarray(value))
            if source.pointer is not target.pointer:
                if source.size <= 16:
                    for i in range(source.size):
                        code.store(target, i, code.load(source, i))
                else:
                    code.copy_into(target, source)
        else:
            pointer, tangents = self.buffers["values"]
            where = code.builder.gep(pointer, [I64(slot.offset)]) if slot.offset else pointer
            t = None
            if code.width and tangents is not None and slot.kind == "f" and self._has_tangent(slot):
                t = code.builder.gep(tangents, [I64(slot.offset * code.width)]) if slot.offset else tangents
            target = Array(slot.kind, (), where, t)
            scalar = value if runtime(value) else reader.library.scalar_constant(reader, value)
            code.store(target, 0, scalar)
        self.layout.write(slot)

    def number_slot(self, reader, owner, name, value):
        """The plain number ``owner.name``, read as the code runs.

        It is read as what it is now: a whole number, a float or a truth value. Python
        does other things with each of them, so the code assumes which one it has, and
        a study that gives a float where a whole number was gets code for the float.
        """
        slot = self.layout.find(owner, name)
        wide = (id(owner), name) in self.widened
        if slot is None:
            slot = self.layout.slot(owner, name, "f" if wide else number_kind(value)[0], ())
        view = NumberKind(owner, name)
        if wide and slot.kind == "f":
            # A step in Python was seen to give it whole numbers and fractions in turn: it is
            # read as the float it equals, whichever it is, and only has to be a number.
            self.layout.any_number.add((id(owner), name))
            key = (id(owner), name, "number")
            if key not in self.guards:
                if not view.number:
                    raise Unsupported(f"{name} is not a number")
                self._assume(key, Guard(view, "number", True, None))
            return self.load_slot(reader, slot)
        key = (id(owner), name, "kind")
        if key not in self.guards:
            kind = view.kind
            if kind is None or kind.split()[-1] != slot.kind:
                raise Unsupported(f"{name} is another kind of number than the code reads")
            self._assume(key, Guard(view, "kind", kind, None))
        scalar = self.load_slot(reader, slot)
        if self.guards[key].value == "numpy b":
            scalar.numpy = True
        return scalar

    def attribute_slot(self, reader, owner, name, arrays=False):
        slot = self.layout.find(owner, name)
        if slot is None:
            found = number_kind(getattr(owner, name))
            if found is None or (found[1] and not arrays):
                raise Unsupported(f"attribute {name} is not a number")
            slot = self.layout.slot(owner, name, *found)
        return self.load_slot(reader, slot)

    def optional_slot(self, reader, owner, name):
        """A number that may be None, as a float that is NaN for None."""
        views = self.layout.views
        view = views.get((id(owner), name))
        if view is None:
            view = views[(id(owner), name)] = OptionalNumber(owner, name)
        try:
            view.value
        except (TypeError, ValueError):
            raise Unsupported(f"attribute {name} is not a number or None") from None
        slot = self.layout.find(view, "value") or self.layout.slot(view, "value", "f", ())
        return self.load_slot(reader, slot)

    def derived_value(self, reader, state):
        """The value of a derived State, computed once while nothing it reads changes.

        A value is used again while none of the slots it read has been stored
        to, no array has been changed in place, and the block that computed it
        dominates the current one.
        """
        code = reader.code
        writes = self.layout.writes
        entry = self.memo.get(id(state))
        if entry is not None:
            keys, counts, arrays, block, value = entry
            if (arrays == self.array_writes and code.dominates(block)
                    and all(writes.get(key, 0) == count for key, count in zip(keys, counts))):
                for found in self.reading:
                    found.update(keys)
                if self.read_log is not None:
                    self.read_log.update(key for key in keys if key not in self.layout.step_log)
                # Each read of a derived State gives a new array in Python.
                return reader.library.copy(reader, value) if isinstance(value, Array) else value
        found = set()
        self.reading.append(found)
        try:
            value = self.lookup(reader, state, "value")
        finally:
            self.reading.pop()
        for outer in self.reading:
            outer.update(found)
        keys = tuple(found)
        self.memo[id(state)] = (keys, tuple(writes.get(key, 0) for key in keys), self.array_writes,
                                code.builder.block, value)
        return value

    # ---- Arrays --------------------------------------------------------------------------
    # ---- Arrays that two hold -------------------------------------------------------------
    # In Python a State that is given an array holds that very array: what is written into it
    # afterwards, through the name it was made under or through the State, is seen through
    # both. The code keeps a State's numbers in a place of their own, so the two would part.
    # Each array is therefore followed to where its numbers lie (``root_of``): the place of
    # a State or an attribute, or the array itself where the code made it. An array that was
    # given away may no longer be written into, and neither may the place of a State while a
    # name still stands for the array it was given, or while another State holds the same
    # array: such code is left to Python.
    def note_view(self, base, view):
        self._roots[id(view)] = (view, self.root_of(base))

    def note_joined(self, joined, arrays):
        """``joined`` is one of ``arrays``, whichever way the code took."""
        roots = []
        for array in arrays:
            root = self.root_of(array)
            if not any(root is other for other in roots):
                roots.append(root)
        if len(roots) == 1 and (isinstance(roots[0], tuple) or roots[0] is _SEVERAL):
            self._roots[id(joined)] = (joined, roots[0])
        elif len(roots) > 1 and any(isinstance(root, tuple) or root is _SEVERAL or self.was_given(root)
                                    for root in roots):
            self._roots[id(joined)] = (joined, _SEVERAL)

    def root_of(self, array):
        """Where the numbers of ``array`` lie: (id(owner), name) of a State's or an attribute's place,
        ``_SEVERAL`` where the way the code took decides, else the array itself."""
        found = self._roots.get(id(array))
        if found is not None and found[0] is array:
            return found[1]
        return array

    def was_given(self, array) -> bool:
        """Whether a State or an attribute was given ``array`` and may still hold it."""
        found = self._given.get(id(array))
        return found is not None and found[0] is array

    def gave(self, slot, value):
        """The State or the attribute of ``slot`` was given the array ``value``."""
        key = (id(slot.owner), slot.name)
        root = self.root_of(value)
        # It no longer holds what it was given before.
        for place in [place for place, entry in self._given.items() if entry[1] == key]:
            del self._given[place]
        if isinstance(root, tuple) or root is _SEVERAL:
            if root != key:
                # The array of another State or attribute: the two hold one array from here on.
                self._shared.add(key)
                self._shared.add(root)
            return
        known = self._given.get(id(root))
        if known is not None and known[0] is root and known[1] != key:
            self._shared.update((key, known[1]))
        self._given[id(root)] = (root, key)

    def may_overlap(self, a, b):
        return a.pointer is b.pointer

    def wrote_array(self, reader, array):
        self.array_writes += 1
        if not self._given and not self._shared:
            return
        root = self.root_of(array)
        if root is _SEVERAL or (isinstance(root, tuple) and root in self._shared) or _SEVERAL in self._shared:
            raise Unsupported("writing into an array that two States hold, or a State and an attribute")
        if isinstance(root, tuple):
            for held, key in self._given.values():
                if key == root and reader.names(held):
                    raise Unsupported("writing into the array of a State while a name of the function "
                                      "stands for the array it was given")
        elif self.was_given(root):
            raise Unsupported("changing an array after it was given to a State or kept as an attribute")

    def constant_array(self, reader, value):
        """A read-only array whose data stay in the NumPy array."""
        kind = value.dtype.kind
        if kind not in "biuf":
            raise Unsupported(f"array of {value.dtype}")
        # The code keeps its own copy: the original may change while it runs. The copy the
        # array is compared with at the start of a solve serves, when it is one of floats.
        known = _digests.get(id(value))
        if (known is not None and known[0] is value and value.dtype == np.float64
                and type(known[1]) is tuple and len(known[1]) == 3 and type(known[1][2]) is bytes
                and len(known[1][2]) == value.nbytes and known[1][0] == value.shape):
            data = np.frombuffer(known[1][2], dtype=float).reshape(value.shape)
        else:
            data = np.array(value, dtype=float, order="C", copy=True)
            data.setflags(write=False)
        code = reader.code
        index = len(self.constants)
        self.constants.append(data)
        self.constant_sources.append(value)
        pointer = self.constant_pointer(code, index)
        dtype = {"b": "b", "i": "i", "u": "i", "f": "f"}[kind]
        return Array(dtype, value.shape, pointer, None, readonly=True)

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

    def _items(self, reader, owner, name, kinds, way, held):
        """``items`` for what lies at ``way`` inside ``owner.name``, which is ``held``; None for ``owner.name`` itself."""
        if kinds[0] == "list":
            places, each, make = range(len(kinds[1])), kinds[1], list
        elif kinds[0] == "dict":
            places, each, make = kinds[1], kinds[2], lambda items: dict(zip(kinds[1], items))
        elif kinds[0] == "object":
            places, each, make = kinds[2], kinds[3], lambda items: self._stand_in(held, kinds[2], items)
        elif kinds[0] == "tuple":
            places, each, make = range(len(kinds[1])), kinds[1], tuple
        else:
            places, each, make = range(len(kinds)), kinds, tuple
        found = []
        views = self.layout.views
        for place, kind in zip(places, each):
            index = place if way is None else Path(way + (place,))
            if kind == "table":
                found.append(self.table(reader, owner, name, index))
                continue
            if type(kind) is tuple and kind[0] == "=":
                # Neither a table nor a number: as it is, and assumed with the kinds.
                found.append(item_of(held, place))
                continue
            if type(kind) is tuple:
                # A list, a dictionary, a tuple or an object inside: read in its turn.
                found.append(self._items(reader, owner, name, kind, (place,) if way is None else way + (place,),
                                         item_of(held, place)))
                continue
            view = views.get((id(owner), name, index))
            if view is None:
                view = views[(id(owner), name, index)] = ItemNumber(owner, name, index)
            slot = self.layout.find(view, "value") or self.layout.slot(view, "value", kind, ())
            found.append(self.load_slot(reader, slot))
        return make(found)

    def _stand_in(self, value, names, items):
        """An object like ``value`` that holds ``items`` under ``names``: what the reader reads in its place.

        Its numbers are the ones the code reads as it runs. It is a new object of the
        same class, made without running any code of the class, and nothing the model
        holds: code that would change it, or that asks which object it is, is not compiled.
        """
        kind = type(value)
        if not plain_record(kind):
            raise Unsupported(f"reading a {kind.__name__} whose numbers change between solves")
        try:
            made = types.SimpleNamespace() if kind is types.SimpleNamespace else object.__new__(kind)
            for name, item in zip(names, items):
                object.__setattr__(made, str(name), item)
        except Exception:
            raise Unsupported(f"reading a {kind.__name__} whose numbers change between solves") from None
        self.stand_ins[id(made)] = made
        self.stood_for[id(value)] = value
        return made

    def constant_pointer(self, code, index, kind="constant"):
        name = f"{kind}_{index}"
        module = code.module
        try:
            variable = module.get_global(name)
        except KeyError:
            variable = ir.GlobalVariable(module, DP, name)
            variable.initializer = ir.Constant(DP, None)
        return code.builder.load(variable)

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

    def index_table(self, code, flat):
        table = np.asarray(flat, dtype=np.int64)
        name = f"index_{len(code.module.globals)}"
        array_type = ir.ArrayType(I64, len(table))
        variable = ir.GlobalVariable(code.module, array_type, name)
        variable.initializer = ir.Constant(array_type, [int(v) for v in table])
        variable.global_constant = True
        variable.linkage = "internal"
        return code.builder.bitcast(variable, I64.as_pointer())

    # ---- Guards ---------------------------------------------------------------------------
    def guards_hold(self, every=True):
        """True while every assumption still holds.

        With ``every`` False only the assumptions the solver itself can change
        between steps are checked; the rest are checked once per solve.
        """
        if every:
            if self._every is None or self._every[0] != len(self.guards):
                self._every = (len(self.guards), split_guards(self.guards.values()))
            return guards_hold(self._every[1])
        if self._changing is None:
            self._changing = split_guards(guard for guard in self.guards.values() if _changes_between_steps(guard))
        return guards_hold(self._changing)


def split_guards(guards):
    """Guards sorted by how they are checked.

    Float values of States are compared together; attributes are usually still the object
    that was read; names in a module's globals, and names an object must not hold itself,
    are looked up in their dictionary; the rest are compared one by one.
    """
    owners, values, rest, objects, names, zeros = [], [], [], [], [], []
    for guard in guards:
        value = guard.value
        owner = guard.owner
        if (type(owner) is State and guard.name == "_value" and guard.digest is None
                and type(value) is float and value == value):
            if value == 0.0:
                # 0.0 and -0.0 are equal and are not the same number.
                zeros.append((len(values), math.copysign(1.0, value)))
            owners.append(owner)
            values.append(value)
        elif guard.digest is not None:
            rest.append(guard)
        elif type(owner) is _Namespace:
            names.append((owner.namespace, guard.name, value, guard))
        elif type(owner) is Own and type(getattr(owner.owner, "__dict__", None)) is dict:
            names.append((owner.owner.__dict__, owner.name, _MISSING, guard))
        else:
            objects.append((owner, guard.name, value, guard))
    return owners, values, rest, objects, names, zeros


def guards_hold(split):
    """True while every guard of a ``split_guards`` result still holds."""
    owners, values, rest, objects, names, zeros = split
    # An array reached through several attributes is compared once.
    _unchanged.clear()
    if owners:
        current = [owner._value for owner in owners]
        if current != values or not set(map(type, current)) <= _FLOAT:
            return False
        for index, sign in zeros:
            if math.copysign(1.0, current[index]) != sign:
                return False
    try:
        for owner, name, value, guard in objects:
            # Most attributes are still the object that was read; the others are compared.
            if getattr(owner, name, _MISSING) is not value and not check(guard):
                return False
        for held, name, value, guard in names:
            if held.get(name, _MISSING) is not value and not check(guard):
                return False
        return all(check(guard) for guard in rest)
    except Exception:
        # An object of the model's own failed when it was asked for what it held: it no longer fits.
        return False


_FLOAT = {float}


def _changes_between_steps(guard):
    """Whether the solver may change what ``guard`` assumed between two steps of one solve.

    Values of States, the rate rules, and components that act between steps
    can change; other attributes change only when the model's own code runs
    outside a solve, or through component writes, which are slots.
    """
    from fullflow.System.Component import Component
    from .rates import RateView

    owner = guard.owner
    if isinstance(owner, State):
        return guard.name == "_value"
    if isinstance(owner, RateView):
        return True
    if isinstance(owner, (TableShape, ItemKinds, NumberKind)):
        # A table changes when the object that holds it does.
        owner = owner.owner
    if isinstance(owner, Component):
        kind = type(owner)
        return (kind.set_transient_context is not Component.set_transient_context
                or any(hasattr(kind, name) for name in ("apply_commands", "commit_commands", "clear_command_pending")))
    return False


# Where the numbers of an array lie that is one array on one way through the code and another on another.
_SEVERAL = "several"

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


class _Namespace:
    """A module's globals, so they can be guarded, and read as the code runs, like attributes."""

    def __init__(self, namespace):
        self.__dict__["namespace"] = namespace

    def get(self, name):
        return self.namespace.get(name, _MISSING)

    def __getattr__(self, name):
        try:
            return self.__dict__["namespace"][name]
        except KeyError:
            raise AttributeError(name) from None

    def __setattr__(self, name, value):
        # A global is given a value as an attribute is: the module's own dictionary takes it.
        self.__dict__["namespace"][name] = value


# Globals with these names are not read through a ``_Namespace``: it has attributes of its own by them.
_OWN_NAMES = frozenset(("namespace", "get"))


def home(owner, name):
    """Where the value ``owner.name`` is kept: ``owner`` itself, or the class that gives it the value.

    A number of a class is read through every class made from it and through
    every object of them. Given back through one of those, it would stay there
    as a number of its own and hide what the class holds from then on.
    """
    if type(owner) is _Namespace:
        return owner
    if isinstance(owner, type):
        for kind in owner.__mro__:
            if name in vars(kind):
                return kind
        return owner
    held = getattr(owner, "__dict__", None)
    if held is not None and name in held:
        return owner
    for kind in type(owner).__mro__:
        found = vars(kind).get(name, _MISSING)
        if found is not _MISSING:
            # A slot or a property gives the object a value of its own under the name.
            return owner if hasattr(type(found), "__set__") else kind
    return owner


def put(owner, name, value, own=False):
    """Give ``owner.name`` the value it held, past what a class does when one of its attributes is set.

    It goes where the value is kept (``home``), unless ``own`` says that the object has it for itself.
    """
    if not own:
        owner = home(owner, name)
    if type(owner) is _Namespace:
        owner.namespace[name] = value
    elif isinstance(owner, type):
        type.__setattr__(owner, name, value)
    else:
        object.__setattr__(owner, name, value)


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
