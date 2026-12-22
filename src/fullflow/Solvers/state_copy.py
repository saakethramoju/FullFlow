"""Shared value-copy helpers for restorable solver state."""

import weakref
from collections import OrderedDict, defaultdict, deque
from copy import copy, deepcopy
from dataclasses import fields, is_dataclass
from functools import lru_cache
from types import ModuleType, FunctionType, MethodType
from typing import Any

import numpy as np

from fullflow.System.State import State, is_state_like
from fullflow.System.StateArray import StateArray
from fullflow.System.Component import Component
from fullflow.Engine import shared_arrays


def snapshot_triplet(value, previous, second_previous, copy_value):
    """Copy distinct objects while preserving aliases between time levels."""
    current = copy_value(value)
    prior = current if previous is value else copy_value(previous)
    if second_previous is value:
        older = current
    elif second_previous is previous:
        older = prior
    else:
        older = copy_value(second_previous)
    return current, prior, older


@lru_cache(maxsize=256)
def _class_field_names(cls):
    names = [field.name for field in fields(cls)] if is_dataclass(cls) else []
    for owner in cls.__mro__:
        slots = owner.__dict__.get("__slots__", ())
        if isinstance(slots, str):
            slots = (slots,)
        for name in slots:
            if name in ("__dict__", "__weakref__"):
                continue
            if name.startswith("__") and not name.endswith("__"):
                name = f"_{owner.__name__.lstrip('_')}{name}"
            if name not in names:
                names.append(name)
    return tuple(names)


def field_names(obj):
    """Return instance fields, including inherited slots and dataclass fields."""
    declared = _class_field_names(type(obj))
    if not declared:
        names = getattr(obj, "__dict__", None)
        if names is None:
            return ()
        names = tuple(names)
        if "_fullflow_equation_layouts" not in names:
            return names
        return tuple(name for name in names if name != "_fullflow_equation_layouts")
    names = list(vars(obj)) if hasattr(obj, "__dict__") else []
    names.extend(name for name in _class_field_names(type(obj))
                 if name not in names and hasattr(obj, name))
    return tuple(name for name in names if name != "_fullflow_equation_layouts")


_SCALAR_TYPES = frozenset((float, int, bool, str, bytes, type(None), complex))
_UNSET = object()


class OutputPin:
    """Snapshot of a ``Lookup`` output object, copied only before it changes in place.

    Every pin a Lookup owns is copied before the Lookup computes a new output, and
    a pin of an object is copied before the object is updated in place through the
    Lookup, so an unmaterialized pin still holds the captured contents.
    """

    __slots__ = ("target", "copy", "owner", "__weakref__")

    def __init__(self, target: Any) -> None:
        self.target = target
        self.copy = _UNSET
        self.owner = None

    def materialize(self) -> None:
        if self.copy is _UNSET:
            try:
                self.copy = deepcopy(self.target)
            except Exception:
                self.copy = self.target

    def captured(self) -> Any:
        return self.target if self.copy is _UNSET else self.copy

    def lost(self) -> bool:
        """True when the object changed in place after the snapshot and could not be copied first.

        The snapshot then holds the object as it is now, not as it was.
        """
        return self.copy is self.target


# Unmaterialized pins by id(target). A pin holds its target, so the id is not reused
# while a pin in the set is alive.
_PINS: dict[int, "weakref.WeakSet[OutputPin]"] = {}
# Unmaterialized pins by id(owning Lookup).
_OWNED: dict[int, "weakref.WeakSet[OutputPin]"] = {}


def _members(table: dict, key: int) -> "weakref.WeakSet[OutputPin]":
    members = table.get(key)
    if members is None:
        if len(table) >= 4096:
            for stale in [stale for stale, entries in table.items() if not entries]:
                del table[stale]
        members = table[key] = weakref.WeakSet()
    return members


def _pin(value: Any, owner: Any = None) -> OutputPin:
    pin = _find_pin(value)
    if owner is not None:
        _members(_OWNED, id(owner)).add(pin)
        pin.owner = owner
    return pin


def _find_pin(value: Any) -> OutputPin:
    pins = _members(_PINS, id(value))
    for pin in pins:
        if pin.target is value:
            return pin
    pin = OutputPin(value)
    pins.add(pin)
    return pin


def adopt_copy(value: Any, copied: Any) -> None:
    """Give unmaterialized pins of ``value`` an equal copy that is never changed in place."""
    pins = _PINS.pop(id(value), None)
    if pins:
        for pin in tuple(pins):
            if pin.target is value and pin.copy is _UNSET:
                pin.copy = copied


def release_owned(owner: Any) -> None:
    """Copy every pin ``owner`` holds before it computes a new output."""
    pins = _OWNED.pop(id(owner), None)
    if pins:
        for pin in tuple(pins):
            if pin.copy is _UNSET:
                release_pins(pin.target)
                pin.materialize()


def release_pins(value: Any) -> None:
    """Copy every pin of ``value`` before ``value`` is changed in place."""
    pins = _PINS.pop(id(value), None)
    if pins:
        for pin in tuple(pins):
            if pin.target is value:
                pin.materialize()


def _deep_copied(value: Any) -> bool:
    """True when :func:`copy_state_value` copies ``value`` with ``deepcopy``."""
    if type(value) in _SCALAR_TYPES:
        return False
    if type(value) is np.ndarray and not value.dtype.hasobject:
        return False
    return not (isinstance(value, (Component, dict, list, tuple, set, frozenset)) or is_state_like(value))


def output_owners(cache) -> dict[int, Any]:
    """Map ``id(lookup.output)`` to its Lookup for a runtime cache's network."""
    owners = cache.__dict__.get("_output_owners")
    if owners is None or owners[0] != cache.version:
        from fullflow.System.Components.Lookup import Lookup

        owners = (cache.version, {id(component.output): component
                                  for component in cache.component_list if isinstance(component, Lookup)})
        cache._output_owners = owners
    return owners[1]


def _pin_or_copy(value: Any, owner: Any = None) -> Any:
    return _pin(value, owner) if _deep_copied(value) else copy_state_value(value)


def snapshot_state(state: State, owners: dict[int, Any] | None):
    """Snapshot a State's value triplet, pinning the objects of a Lookup output.

    The Lookup changes only its current output object in place; earlier values
    held as transient history are replaced, never changed.
    """
    owner = owners.get(id(state)) if owners else None
    if owner is not None:
        return snapshot_triplet(state._value, state._previous, state._second_previous,
                                lambda value: _pin_or_copy(value, owner))
    if shared_arrays.active():
        return snapshot_triplet(state._value, state._previous, state._second_previous,
                                lambda value: shared_arrays.snapshot_copy(value, copy_state_value))
    return snapshot_triplet(state._value, state._previous, state._second_previous, copy_state_value)


def restore_state(state, value, previous, second_previous) -> None:
    """Put a snapshot's value triplet back into ``state``."""
    copy = shared_arrays.restore_copies(state, copy_state_value) if shared_arrays.active() else copy_state_value
    state._value, state._previous, state._second_previous = snapshot_triplet(
        value, previous, second_previous, copy)


def stale_owners(values) -> list:
    """Lookups whose result a restore of ``values`` (State -> triplet) could not put back.

    Such a result changed in place after the snapshot and cannot be copied, so it
    holds what later inputs gave it, while the Lookup's restored memory of its
    inputs says otherwise.
    """
    found = []
    for triplet in values.values():
        pin = triplet[0]
        if type(pin) is OutputPin and pin.owner is not None and pin.lost():
            found.append(pin.owner)
    return found


def copy_state_value(value: Any) -> Any:
    """Return a restorable copy of a network value."""
    if type(value) in (float, int, bool, str, bytes, type(None), complex):
        return value
    if type(value) is OutputPin:
        try:
            return deepcopy(value.captured())
        except Exception:
            return value.captured()
    if type(value) is np.ndarray and not value.dtype.hasobject:
        return value.copy(order="K")
    if isinstance(value, Component) or is_state_like(value):
        return value

    kind = type(value)
    if kind is dict:
        return {
            copy_state_value(key): copy_state_value(item)
            for key, item in tuple(value.items())
        }

    if kind is list:
        return [copy_state_value(item) for item in tuple(value)]

    if kind is tuple:
        return tuple(copy_state_value(item) for item in value)

    if kind is set:
        return {copy_state_value(item) for item in tuple(value)}

    if kind is frozenset:
        return frozenset(
            copy_state_value(item)
            for item in tuple(value)
        )

    if isinstance(value, (dict, list, tuple, set, frozenset)):
        # A kind made from one of these, such as a named tuple: a copy of the same kind, or
        # where that cannot be made, the plain dictionary, list or tuple of its items.
        copied = _copy_of_its_kind(value)
        if copied is not None:
            return copied
        if isinstance(value, OrderedDict):
            return OrderedDict((copy_state_value(key), copy_state_value(item))
                               for key, item in OrderedDict.items(value))
        if isinstance(value, dict):
            return {copy_state_value(key): copy_state_value(item) for key, item in dict.items(value)}
        if isinstance(value, list):
            return [copy_state_value(item) for item in list.__iter__(value)]
        if isinstance(value, tuple):
            return tuple(copy_state_value(item) for item in tuple.__iter__(value))
        if isinstance(value, frozenset):
            return frozenset(copy_state_value(item) for item in frozenset.__iter__(value))
        return {copy_state_value(item) for item in set.__iter__(value)}

    try:
        return deepcopy(value)
    except Exception:
        return value


def empty_like(value, base):
    """An empty container of the class of ``value``, a class made from ``base``; None if it cannot be made.

    ``base`` is dict, OrderedDict, list, set or deque. The class's own way of copying is
    asked first. Where the class cannot be made that way, as one whose constructor
    takes arguments of its own, it is made without its constructor and given what a
    defaultdict or a deque holds beside its items. What else the object holds is for
    the caller to copy: ``own_fields`` names it.
    """
    kind = type(value)
    made = None
    try:
        made = copy(value)
        base.clear(made)
    except Exception:
        made = None
    if made is None or type(made) is not kind or made is value:
        try:
            made = base.__new__(kind)
            if base is deque:
                deque.__init__(made, (), value.maxlen)
            elif isinstance(value, defaultdict):
                made.default_factory = value.default_factory
        except Exception:
            return None
        if type(made) is not kind:
            return None
    if base is deque and made.maxlen != value.maxlen:
        return None
    return made


def own_fields(value, base) -> tuple:
    """The names of what a container of a class made from ``base`` holds beside its items."""
    if type(value) is base or type(value) in (defaultdict, deque, OrderedDict):
        return ()
    return field_names(value)


def _copy_of_its_kind(value):
    """A copy of a container of a class made from dict, list, tuple or set, with its items copied; None if it cannot be made."""
    kind = type(value)
    try:
        if isinstance(value, tuple):
            items = [copy_state_value(item) for item in tuple.__iter__(value)]
            # The items go in as the tuple holds them, whatever the class asks for when one is made.
            copied = tuple.__new__(kind, items)
            if getattr(value, "__dict__", None):
                copied.__dict__.update(value.__dict__)
            same = tuple.__len__(copied) == tuple.__len__(value)
        elif isinstance(value, frozenset):
            copied = frozenset.__new__(kind, [copy_state_value(item) for item in frozenset.__iter__(value)])
            if getattr(value, "__dict__", None):
                copied.__dict__.update(value.__dict__)
            same = frozenset.__len__(copied) == frozenset.__len__(value)
        else:
            # The same class with what else it holds, such as the default of a defaultdict. Its
            # items are put in the way a plain dictionary, list or set takes them: a class may
            # do something else with what it is given, as a Counter counts it.
            if isinstance(value, dict):
                # An ordered dictionary keeps its order beside its items: both go through its own methods.
                base = OrderedDict if isinstance(value, OrderedDict) else dict
                copied = empty_like(value, base)
                if copied is None:
                    return None
                items = [(copy_state_value(key), copy_state_value(item)) for key, item in base.items(value)]
                for key, item in items:
                    base.__setitem__(copied, key, item)
            elif isinstance(value, list):
                base = list
                copied = empty_like(value, base)
                if copied is None:
                    return None
                list.extend(copied, [copy_state_value(item) for item in list.__iter__(value)])
            else:
                base = set
                copied = empty_like(value, base)
                if copied is None:
                    return None
                set.update(copied, [copy_state_value(item) for item in set.__iter__(value)])
            for name in own_fields(value, base):
                # What the object holds beside its items, where its own copy left it out or shares it.
                item = getattr(value, name)
                mine = getattr(copied, name, _UNSET)
                if mine is _UNSET or mine is item:
                    setattr(copied, name, copy_state_value(item))
            same = base.__len__(copied) == base.__len__(value)
    except Exception:
        return None
    if type(copied) is not kind or copied is value or not same:
        return None
    return copied


class NetworkStateSnapshot:
    """Capture and restore State values before independent transient runs."""

    def __init__(self, states: list[State], owners: dict[int, Any] | None = None) -> None:
        self.states = states
        values = {}
        scalars = _SCALAR_TYPES
        for state in states:
            value, previous, second_previous = state._value, state._previous, state._second_previous
            if type(value) in scalars and type(previous) in scalars and type(second_previous) in scalars:
                values[state] = (value, previous, second_previous)
            else:
                values[state] = snapshot_state(state, owners)
        self.values = values

    @classmethod
    def capture(cls, network, owners: dict[int, Any] | None = None) -> "NetworkStateSnapshot":
        """Capture a restorable snapshot of the network state."""
        states: list[State] = []
        seen_objects: set[int] = set()
        seen_states: set[int] = set()

        def visit(value: Any) -> None:
            """Visit nested values while collecting checkpoint data."""
            value_id = id(value)
            if value_id in seen_objects:
                return
            seen_objects.add(value_id)

            if isinstance(value, StateArray):
                for member in value._members.flat:
                    visit(member)
                return
            if isinstance(value, State):
                if value_id not in seen_states:
                    seen_states.add(value_id)
                    states.append(value)
                if value._expr is None:
                    visit(value._value)
                return

            if isinstance(value, (type, ModuleType, FunctionType, MethodType)):
                return
            if getattr(type(value), "_holds_no_states", False):
                return

            if isinstance(value, dict):
                for item in tuple(value.values()):
                    visit(item)
                return

            if isinstance(value, (list, tuple, set, frozenset)):
                for item in tuple(value):
                    visit(item)
                return

            for name in field_names(value):
                try:
                    item = getattr(value, name)
                except (AttributeError, TypeError):
                    continue
                visit(item)

        visit(network)
        return cls(states, owners)

    def restore(self) -> None:
        """Restore the captured network and solver state."""
        scalars = _SCALAR_TYPES
        sharing = shared_arrays.active()
        for state, triplet in self.values.items():
            value, previous, second_previous = triplet
            if type(value) in scalars and type(previous) in scalars and type(second_previous) in scalars:
                state._value, state._previous, state._second_previous = triplet
            elif not (sharing and shared_arrays.holds(state, triplet)):
                restore_state(state, value, previous, second_previous)


def array_state_change(previous, current):
    """Compare copied array fields during component fixed-point evaluation."""
    import numpy as np

    if not isinstance(previous, np.ndarray) or previous.shape != current.shape:
        return float('inf')
    if np.array_equal(previous, current, equal_nan=True):
        return 0.0
    with np.errstate(invalid='ignore', divide='ignore'):
        delta = np.abs(current - previous) / np.maximum(np.abs(current), 1.)
    return float(np.max(np.where(np.isfinite(delta), delta, np.inf), initial=0.))
