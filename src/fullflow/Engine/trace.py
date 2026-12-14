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

from fullflow.System.Component import Component
from fullflow.System.State import State, is_state_like
from fullflow.System.StateArray import StateArray
from fullflow.Engine.expressions import ScalarExpression


class _Frame:
    __slots__ = ("reads", "writes", "owner", "rate_reads")

    def __init__(self, owner=None):
        self.reads = set()
        self.writes = set()
        # Reads made while evaluating a declared rate for a `.derivative`.
        self.rate_reads = set()
        # Enclosing component frame; reads of States it already wrote are internal.
        self.owner = self if owner is None else owner


class Trace:
    """Reads and writes recorded per traced owner."""

    def __init__(self):
        self.reads: dict[int, set] = {}
        self.writes: dict[int, set] = {}
        self.rate_reads: dict[int, set] = {}
        self.order: list = []

    def merge(self, other: "Trace") -> None:
        for key, value in other.reads.items():
            self.reads.setdefault(key, set()).update(value)
        for key, value in other.rate_reads.items():
            self.rate_reads.setdefault(key, set()).update(value)
        for key, value in other.writes.items():
            self.writes.setdefault(key, set()).update(value)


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


def _component_setattr(self, name, value):
    if _stack and _plain(value):
        key = _attribute(self, name)
        if key is not None:
            _stack[-1].owner.writes.add(key)
    object.__setattr__(self, name, value)


def _component_getattribute(self, name):
    value = object.__getattribute__(self, name)
    if _stack and name[:2] != "__" and _plain(value):
        if name in object.__getattribute__(self, "__dict__"):
            key = _attribute(self, name)
            if key is not None:
                top = _stack[-1]
                if key not in top.owner.writes:
                    top.reads.add(key)
    return value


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
            _stack[-1].owner.writes.add(self)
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


@contextmanager
def instrumented():
    """Temporarily instrument State and StateArray value access."""
    global _active
    if _active:
        yield
        return
    state_property = State.__dict__["value"]
    array_property = StateArray.__dict__["value"]
    State.value = property(_make_getter(state_property.fget), _make_setter(state_property.fset))
    StateArray.value = property(_make_array_getter(array_property.fget), array_property.fset)
    patch_setattr = "__setattr__" not in Component.__dict__
    patch_getattribute = "__getattribute__" not in Component.__dict__
    if patch_setattr:
        Component.__setattr__ = _component_setattr
    if patch_getattribute:
        Component.__getattribute__ = _component_getattribute
    _active = True
    try:
        yield
    finally:
        State.value = state_property
        StateArray.value = array_property
        if patch_setattr:
            del Component.__setattr__
        if patch_getattribute:
            del Component.__getattribute__
        _active = False
        _stack.clear()


def traced_call(trace: Trace, key, function, *args):
    """Call ``function`` and record its reads and writes under ``key``."""
    frame = _Frame()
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
