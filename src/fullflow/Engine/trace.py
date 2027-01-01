"""Dependency tracing of component evaluations.

A traced evaluation runs every component once with instrumented State reads
and writes. Reads through derived States are attributed to the reading
component transitively, so the result is the set of base States each
component reads and the set of States it writes.

Plain (non-State, non-callable) instance attributes of components are traced
too, as ``Attribute`` keys: a component that stores a computed number in
``self.rate`` and exposes it through ``dynamics`` or another component's read
creates a dependency the same way a State would. Attributes order the schedule
and shape the Jacobian sparsity; they never enter settle or verification tests.
"""

from __future__ import annotations

import weakref
from contextlib import contextmanager

import numpy as np

from fullflow.System.Component import Component
from fullflow.System.State import State, is_state_like
from fullflow.System.StateArray import StateArray
from fullflow.Engine.expressions import ScalarExpression


class _Frame:
    __slots__ = ("reads", "writes", "owner", "rate_reads", "history", "before", "unkept", "ident", "held")

    def __init__(self, owner=None):
        self.reads = set()
        self.writes = set()
        # Reads made while evaluating a declared rate for a `.derivative`.
        self.rate_reads = set()
        # Enclosing component frame; reads of States it already wrote are internal.
        self.owner = self if owner is None else owner
        # Whether a State was asked for what it held before this step, or for its rate; see ``watching``.
        self.history = False
        # For a watched call: what each State and attribute held before its first write in the call.
        self.before = None
        # For a watched call: an attribute that was given a function, a State or a component.
        self.unkept = None
        # For a traced call: the id of the component, and the attributes of its own that hold
        # an array or another object it may write into without the trace seeing it.
        self.ident = None
        self.held = None


class Trace:
    """Reads and writes recorded per traced owner."""

    def __init__(self):
        self.reads: dict[int, set] = {}
        self.writes: dict[int, set] = {}
        self.rate_reads: dict[int, set] = {}
        # Attributes of its own that a component read and may have written into; see ``written_into``.
        self.held: dict[int, set] = {}
        self.order: list = []

    def merge(self, other: "Trace") -> None:
        for key, value in other.reads.items():
            self.reads.setdefault(key, set()).update(value)
        for key, value in other.rate_reads.items():
            self.rate_reads.setdefault(key, set()).update(value)
        for key, value in other.writes.items():
            self.writes.setdefault(key, set()).update(value)
        for key, value in other.held.items():
            self.held.setdefault(key, set()).update(value)

    def written_into(self) -> None:
        """Take an attribute of a component as written by it where another one reads it.

        What it holds may be written into, ``self.rho[0] = ...`` or a property object
        it updates, and no read or write of the attribute itself shows that. What
        Lookup, Map, Sensor and Sequence hold for themselves is known as it is.
        """
        from fullflow.System.Components.Lookup import Lookup
        from fullflow.System.Components.Maps import Map
        from fullflow.System.Components.Sensor import Sensor, SensorCondition
        from fullflow.System.Components.Sequence import Sequence

        known = (Lookup, Map, Sensor, SensorCondition, Sequence)
        readers: dict = {}
        for key, items in self.reads.items():
            for item in items:
                if type(item) is Attribute:
                    readers.setdefault(item, set()).add(key)
        for key, items in self.held.items():
            items.difference_update([item for item in items if isinstance(item._owner(), known)])
            for item in items:
                if readers.get(item, set()) - {key}:
                    self.writes.setdefault(key, set()).add(item)
                    self.reads[key].discard(item)


_stack: list[_Frame] = []
_active = False


class Attribute:
    """Traced key for one plain instance attribute of one component."""

    __slots__ = ("_owner", "name", "__weakref__")

    def __init__(self, owner, name):
        self._owner = weakref.ref(owner)
        self.name = name

    def __repr__(self):
        owner = self._owner()
        return f"Attribute({getattr(owner, 'name', owner)!r}.{self.name})"


_attributes: dict[tuple[int, str], Attribute] = {}


def _attribute(owner, name):
    key = (id(owner), name)
    entry = _attributes.get(key)
    if entry is None or entry._owner() is not owner:
        try:
            entry = Attribute(owner, name)
        except TypeError:
            return None
        _attributes[key] = entry
    return entry


def _plain(value) -> bool:
    return not (callable(value) or isinstance(value, (State, StateArray, Component))
                or is_state_like(value))


_ABSENT = object()


def _component_setattr(self, name, value):
    if _stack:
        owner = _stack[-1].owner
        if owner.before is not None and (id(self), name) not in owner.before:
            # A watched call: what it changes is put back afterwards, whatever kind of value it is.
            try:
                held = object.__getattribute__(self, "__dict__").get(name, _ABSENT)
            except AttributeError:
                held = getattr(self, name, _ABSENT)
            owner.before[(id(self), name)] = (self, name, held)
        if _plain(value):
            key = _attribute(self, name)
            if key is not None:
                owner.writes.add(key)
        elif owner.before is not None and owner.unkept is None \
                and object.__getattribute__(self, "__dict__").get(name, _ABSENT) is not value:
            # What it is to use from now on, kept as a function, a State or a component: nothing
            # carries that from one watched call to the next.
            owner.unkept = name
    object.__setattr__(self, name, value)


def _component_getattribute(self, name):
    value = object.__getattribute__(self, name)
    if _stack and name[:2] != "__" and _plain(value):
        if name in object.__getattribute__(self, "__dict__"):
            key = _attribute(self, name)
            if key is not None:
                top = _stack[-1]
                owner = top.owner
                if key not in owner.writes:
                    top.reads.add(key)
                    if owner.ident == id(self) and not isinstance(value, _UNCHANGING):
                        owner.held.add(key)
    return value


# What is never written into.
_UNCHANGING = (int, float, complex, str, bytes, tuple, frozenset, range, type(None), np.generic)


def _make_getter(original):
    def value(self):
        stack = _stack
        if self._expr is None:
            if stack:
                top = stack[-1]
                if self not in top.owner.writes:
                    top.reads.add(self)
            return original(self)
        frame = _Frame(stack[-1].owner if stack else None)
        stack.append(frame)
        try:
            result = original(self)
        finally:
            stack.pop()
        expression = self._expr
        if isinstance(expression, ScalarExpression):
            written = frame.owner.writes
            frame.reads.update(state for state, inner, _ in expression.reads
                               if inner is None and state not in written)
        if stack:
            stack[-1].reads.update(frame.reads)
        return result
    return value


def _make_setter(original):
    def value(self, new_value):
        if _stack:
            owner = _stack[-1].owner
            if owner.before is not None and (id(self), "_value") not in owner.before:
                owner.before[(id(self), "_value")] = (self, "_value", self._value)
            owner.writes.add(self)
        return original(self, new_value)
    return value


def _make_array_getter(original):
    def value(self):
        if _stack:
            top = _stack[-1]
            written = top.owner.writes
            for member in self._flat_members:
                if member._expr is None and member not in written:
                    top.reads.add(member)
        return original(self)
    return value


# The instrumented forms of ``State.value`` and ``StateArray.value``, made once for the
# properties as they are: (State's, its instrumented form, StateArray's, its instrumented form).
_forms = None
# How many callers follow the plain attributes of components, and what was put on ``Component`` for it.
_following = [0, None]


def _states_on():
    """Instrument State and StateArray value access; what to give ``_states_off``."""
    global _forms
    state_property = State.__dict__["value"]
    array_property = StateArray.__dict__["value"]
    if _forms is None or _forms[0] is not state_property or _forms[2] is not array_property:
        _forms = (state_property,
                  property(_make_getter(state_property.fget), _make_setter(state_property.fset)),
                  array_property,
                  property(_make_array_getter(array_property.fget), array_property.fset))
    State.value = _forms[1]
    StateArray.value = _forms[3]
    return state_property, array_property


def _states_off(before):
    State.value, StateArray.value = before


def follow_components():
    """Follow the plain attributes of components until ``unfollow_components``; calls may be nested."""
    _following[0] += 1
    if _following[0] == 1:
        patch_setattr = "__setattr__" not in Component.__dict__
        patch_getattribute = "__getattribute__" not in Component.__dict__
        if patch_setattr:
            Component.__setattr__ = _component_setattr
        if patch_getattribute:
            Component.__getattribute__ = _component_getattribute
        _following[1] = (patch_setattr, patch_getattribute)


def unfollow_components():
    _following[0] -= 1
    if _following[0] == 0:
        patch_setattr, patch_getattribute = _following[1]
        if patch_setattr:
            del Component.__setattr__
        if patch_getattribute:
            del Component.__getattribute__
        _following[1] = None


@contextmanager
def instrumented():
    """Temporarily instrument State and StateArray value access."""
    global _active
    if _active:
        yield
        return
    before = _states_on()
    follow_components()
    _active = True
    try:
        yield
    finally:
        unfollow_components()
        _states_off(before)
        _active = False
        _stack.clear()


# ---- A component that runs in Python while compiled code takes the steps --------------------
# The steps are then taken on the buffers of the compiled code, and the network's own objects
# stay as they were when the run began. Such a component is given the values it reads from
# the buffers before each call, and is watched: what it reads and writes must be what its
# trace showed, and what a State held at the step before, or its rate, is not there to be read.
#
# The plain attributes of components are followed for as long as the steps are taken that
# way (``follow_components``). The States are followed only while compiled code runs
# (``watch_on``): compiled code takes what the State classes hold as part of the program,
# so they are as they were whenever the code is asked whether it still fits.

_HISTORY = ("previous", "second_previous", "derivative")
_watching = None
# What is put in place while States are watched, made once: {name: (the property as it was,
# its marking form)} and (``DerivativeNode.__call__`` as it was, its marking form).
_marked = None


class HistoryRead(Exception):
    """A watched call asked a State for what it held before the step, or for its rate."""


def _marking(original):
    def getter(self):
        if _stack:
            # Marked, in case the caller goes on after the error, and stopped before the
            # history is touched: working out a rate leaves its marks on the rates.
            _stack[-1].owner.history = True
            raise HistoryRead("what a State held before the step is not there to be read")
        return original(self)
    return getter


def watch_on():
    """Follow what is read and written of States until ``watch_off``, and mark where their history is read."""
    global _watching, _marked
    if _watching is not None:
        _watching[0] += 1
        return
    from fullflow.Solvers.rates import DerivativeNode

    before = _states_on()
    properties = {name: State.__dict__[name] for name in _HISTORY}
    rate = DerivativeNode.__call__
    if _marked is None or _marked[1][0] is not rate or any(
            _marked[0][name][0] is not original for name, original in properties.items()):
        _marked = ({name: (original, property(_marking(original.fget))) for name, original in properties.items()},
                   (rate, _marking(rate)))
    for name, (_, form) in _marked[0].items():
        setattr(State, name, form)
    # A rate is worked out from what the State held before, wherever the component got hold of it.
    DerivativeNode.__call__ = _marked[1][1]
    _watching = [1, before]


def watch_off():
    global _watching
    if _watching is None:
        return
    _watching[0] -= 1
    if _watching[0]:
        return
    from fullflow.Solvers.rates import DerivativeNode

    for name, (original, _) in _marked[0].items():
        setattr(State, name, original)
    DerivativeNode.__call__ = _marked[1][0]
    _states_off(_watching[1])
    _watching = None


def traced_call(trace: Trace, key, function, *args):
    """Call ``function`` and record its reads and writes under ``key``."""
    frame = _Frame()
    frame.ident = key
    frame.held = set()
    _stack.append(frame)
    try:
        return function(*args)
    finally:
        _stack.pop()
        # An attribute a component both reads and writes is its own persistent
        # data (a counter, a history), not an input.
        frame.reads.difference_update(
            [r for r in frame.reads if type(r) is Attribute and r in frame.writes])
        trace.reads.setdefault(key, set()).update(frame.reads)
        if frame.rate_reads:
            trace.rate_reads.setdefault(key, set()).update(frame.rate_reads)
        trace.writes.setdefault(key, set()).update(frame.writes)
        if frame.held:
            trace.held.setdefault(key, set()).update(frame.held)
        if _stack:
            outer = _stack[-1]
            outer.reads.update(r for r in frame.reads if r not in outer.owner.writes)


@contextmanager
def component_frames(trace: Trace, components):
    """Attribute nested ``evaluate_states`` calls to their own component."""
    patched = []
    for component in components:
        bound = component.evaluate_states
        if "evaluate_states" in getattr(component, "__dict__", {}):
            continue

        def wrapper(bound=bound, key=id(component)):
            return traced_call(trace, key, bound)

        try:
            object.__setattr__(component, "evaluate_states", wrapper)
        except (AttributeError, TypeError):
            continue
        patched.append(component)
    try:
        yield
    finally:
        for component in patched:
            try:
                object.__delattr__(component, "evaluate_states")
            except AttributeError:
                pass


def rate_reads(function, *args):
    """Call ``function`` and also record its reads as reads through a declared rate."""
    if not _stack:
        return function(*args)
    outer = _stack[-1]
    frame = _Frame(outer.owner)
    _stack.append(frame)
    try:
        return function(*args)
    finally:
        _stack.pop()
        outer.reads.update(frame.reads)
        outer.owner.rate_reads.update(frame.reads)


def read_set(function, *args):
    """Base States read by ``function``; tracing must be active."""
    frame = _Frame()
    _stack.append(frame)
    try:
        function(*args)
    finally:
        _stack.pop()
    return frame.reads
