"""The slots of a model's numbers in the buffers that code works on.

Every State value and previous value the code touches gets a slot in shared
float buffers, and so does each number of the solver's own that it reads as it
runs. This file needs none of the compiler, so that code which is ready before
a model is can lay a model out without it.
"""

from __future__ import annotations

import math

import numpy as np

from fullflow.System.State import State


class CompileFailure(Exception):
    """The network cannot be compiled; the reason names the place."""


def _last_region():
    from .reader import _regions

    return _regions[-1]


def _same_option(first, second) -> bool:
    """Whether two known values are one option: equal, of one type, and for floats of one sign."""
    if type(first) is not type(second):
        return False
    if type(first) is float:
        # A value that is not a number is told from another such value by which object it is.
        return first is second or (first == second and math.copysign(1.0, first) == math.copysign(1.0, second))
    return first is second or first == second


def same_options(first, second) -> bool:
    return len(first) == len(second) and all(_same_option(a, b) for a, b in zip(first, second))


def _place(option, options):
    """Where ``option`` is among ``options``, or None; an equal value of another type is another option."""
    for place, other in enumerate(options):
        if _same_option(other, option):
            return place
    return None


class _Namespace:
    """A module's globals, so they can be guarded, and read as the code runs, like attributes."""

    def __init__(self, namespace):
        self.__dict__["namespace"] = namespace

    def __setattr__(self, name, value):
        # A global is given a value as an attribute is: the module's own dictionary takes it.
        self.__dict__["namespace"][name] = value


# Stands for a name that a class does not have.
_ABSENT = object()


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
        found = vars(kind).get(name, _ABSENT)
        if found is not _ABSENT:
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


_KIND = {float: "f", bool: "b", int: "i"}
# One of NumPy's numbers is taken as the float it is.
_FLOATS = frozenset((float, np.float64))
# Whole numbers the code can hold: the buffers keep every number as a float.
_WHOLE = 2 ** 53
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
        self.outside_reasons = {}    # id(Lookup) -> why its function could not be read
        self.live_buffers = None     # gives the buffers in use, once there are any
        # Slots only extra entries use: one that no longer fits does not stop
        # the residual, it only marks those entries unusable.
        self.soft = set()
        self.soft_failed = False
        # Keys of those that the last gather could not fill: the model holds something else
        # there than the number they were made for, and keeps it. See ``scatter``.
        self.unfilled = set()
        # Keys of the float slots that a step in Python gives: a whole number or a truth value
        # is taken there as the float it equals, as Python takes the one for the other.
        self.any_number = set()
        # Keys of the float slots whose number the model holds as one of NumPy's: it is given back as one.
        self.numpy = set()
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
            if self.sure_log is not None and self.sure_region == _last_region():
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
        if self.unfilled:
            self.unfilled = set()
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
            self.unfilled.add(key)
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
        """Write the stored values back into the Python objects.

        A slot that could not be filled holds nothing of the model's: what the
        model has there is no number of the slot's kind, and is left as it is.
        """
        unfilled = self.unfilled
        if keys is None:
            _, (groups, rest) = self._plan()
            for buffer, offsets, pairs, _ in groups:
                numbers = buffers[buffer][offsets].tolist()
                if unfilled:
                    kept = [index for index, (owner, name) in enumerate(pairs) if (id(owner), name) not in unfilled]
                    pairs, numbers = [pairs[index] for index in kept], [numbers[index] for index in kept]
                numpy = self.numpy
                for (owner, name), number in zip(pairs, numbers):
                    if number != number and name == "_second_previous":
                        number = None
                    elif numpy and (id(owner), name) in numpy:
                        number = np.float64(number)
                    setattr(owner, name, number)
            keys = (key for key, _ in rest)
        for key in keys:
            slot = self.slots[key]
            if slot.buffer == "work" or (unfilled and key in unfilled):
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
                    if key in self.numpy:
                        value = np.float64(value)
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
