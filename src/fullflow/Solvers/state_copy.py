"""Shared value-copy helpers for restorable solver state."""

from copy import deepcopy
from dataclasses import fields, is_dataclass
from functools import lru_cache
from types import ModuleType, FunctionType, MethodType
from typing import Any

import numpy as np

from fullflow.System.State import State, is_state_like
from fullflow.System.StateArray import StateArray
from fullflow.System.Component import Component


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
    names = list(vars(obj)) if hasattr(obj, "__dict__") else []
    names.extend(name for name in _class_field_names(type(obj))
                 if name not in names and hasattr(obj, name))
    return tuple(name for name in names if name != "_fullflow_equation_layouts")


def copy_state_value(value: Any) -> Any:
    """Return a restorable copy of a network value."""
    if type(value) in (float, int, bool, str, bytes, type(None), complex):
        return value
    if type(value) is np.ndarray and not value.dtype.hasobject:
        return value.copy(order="K")
    if isinstance(value, Component) or is_state_like(value):
        return value

    if isinstance(value, dict):
        return {
            copy_state_value(key): copy_state_value(item)
            for key, item in tuple(value.items())
        }

    if isinstance(value, list):
        return [copy_state_value(item) for item in tuple(value)]

    if isinstance(value, tuple):
        return tuple(copy_state_value(item) for item in value)

    if isinstance(value, set):
        return {copy_state_value(item) for item in tuple(value)}

    if isinstance(value, frozenset):
        return frozenset(
            copy_state_value(item)
            for item in tuple(value)
        )

    try:
        return deepcopy(value)
    except Exception:
        return value


class NetworkStateSnapshot:
    """Capture and restore State values before independent transient runs."""

    def __init__(self, states: list[State]) -> None:
        self.states = states
        self.values = {
            state: snapshot_triplet(
                state._value, state._previous, state._second_previous,
                copy_state_value,
            )
            for state in states
        }

    @classmethod
    def capture(cls, network) -> "NetworkStateSnapshot":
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
                if value._derivative_ref is not None:
                    visit(value._derivative_ref)
                if getattr(value._expr, "_fullflow_rate_reference", False):
                    visit(value._expr.source)
                if value._expr is None:
                    visit(value._value)
                return

            if isinstance(value, (type, ModuleType, FunctionType, MethodType)):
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
        from fullflow.Solvers.derivatives import graph_states, RateReference
        graph = graph_states(network)
        if any(isinstance(state._expr, RateReference) for state in graph):
            for state in graph:
                visit(state)
        return cls(states)

    def restore(self) -> None:
        """Restore the captured network and solver state."""
        for state, (value, previous, second_previous) in self.values.items():
            state._value, state._previous, state._second_previous = snapshot_triplet(
                value, previous, second_previous, copy_state_value,
            )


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
