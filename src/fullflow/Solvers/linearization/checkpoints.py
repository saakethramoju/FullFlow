"""Capture and restore solver operating points for linearization."""

from __future__ import annotations

import array
from collections import OrderedDict, deque
from copy import copy

import numpy as np

from fullflow.Engine import shared_arrays

from fullflow.System.State import State, _is_state_like_type, is_state_like
from fullflow.System.Component import Component
from fullflow.Solvers.state_copy import (
    NetworkStateSnapshot, _SCALAR_TYPES, field_names as _field_names, output_owners, release_pins,
    stale_owners,
)


_DIAGNOSTIC_ATTRIBUTES = {
    "_attribute_cache",
    "_output_states",
    "_build_count",
    "_cache_hits",
    "_defer_count",
    "_evaluation_count",
    "_last_error",
    "_reuse_count",
}


_ATOMIC = frozenset((str, int, float, bool, type(None), bytes))
_FOREIGN_MODULES = ('numpy', 'scipy', 'fullplot', 'builtins')
# Values of the standard library that never change once made: kept as they are, like a number.
_FIXED_MODULES = frozenset(('pathlib', 'pathlib_abc', 'datetime', 'decimal', '_decimal', '_pydecimal', 'fractions',
                            'uuid', 'ipaddress', 'zoneinfo', 're', 'enum'))
_MODE_NAMES: dict[str, bool] = {}
_SIGNATURE_TYPES = (str, int, float, bool, type(None), bytes, complex, np.number,
                    np.ndarray, list, tuple, dict, set, frozenset)
_SIGNATURE_EXACT = frozenset(_SIGNATURE_TYPES)
_CAPTURED_TYPES = (str, int, float, bool, type(None), bytes, np.ndarray, list, tuple, dict, set, frozenset,
                   deque, array.array, bytearray, Component)


def _frozen(value) -> bool:
    """True for scalars and tuples of them, which a checkpoint can share."""
    kind = type(value)
    if kind in _ATOMIC:
        return True
    if kind is not tuple:
        return False
    for item in value:
        if type(item) not in _ATOMIC and not _frozen(item):
            return False
    return True


def _copy(value, array_cache=None):
    """Return a checkpoint-safe copy, reusing unchanged array snapshots."""
    kind = type(value)
    if kind in _ATOMIC or kind is State:
        return value
    if kind is list or kind is tuple:
        shared = True
        for item in value:
            item_kind = type(item)
            if item_kind is State:
                shared = False
            elif item_kind not in _ATOMIC:
                break
        else:
            if kind is list:
                return list(value)
            return value if shared else tuple(list(value))
    if kind is tuple and _frozen(value):
        return value
    if kind is list and all(type(item) in _ATOMIC for item in value):
        return list(value)
    if isinstance(value, (str, int, float, bool, type(None), bytes)):
        return value
    if isinstance(value, Component) or is_state_like(value):
        return value
    if isinstance(value, np.ndarray):
        if array_cache is not None and value.nbytes >= 4096:
            key = id(value)
            previous, current = array_cache
            prior = current.get(key, previous.get(key))
            if prior is not None and prior[0] is value:
                try:
                    equal = shared_arrays.same_arrays(prior[1], value)
                except (TypeError, ValueError):
                    try:
                        equal = np.array_equal(prior[1], value)
                    except (TypeError, ValueError):
                        equal = False
                if equal:
                    current[key] = prior
                    return prior[1]
            copied = value.copy()
            current[key] = (value, copied)
            return copied
        return value.copy()
    if kind is OrderedDict:
        return OrderedDict((_copy(k, array_cache), _copy(v, array_cache)) for k, v in tuple(value.items()))
    if isinstance(value, dict):
        items = [(_copy(k, array_cache), _copy(v, array_cache)) for k, v in tuple(dict.items(value))]
        if kind is not dict:
            # A class made from the dictionary: the same class with what else it holds, as the
            # default of a defaultdict. Its items go in as a plain dictionary takes them: a
            # class may do something else with what it is given, as a Counter counts it.
            try:
                copied = copy(value)
                dict.clear(copied)
                for key, item in items:
                    dict.__setitem__(copied, key, item)
                if type(copied) is kind and copied is not value:
                    return copied
            except Exception:
                pass
        return dict(items)
    if isinstance(value, (list, tuple, set, frozenset)):
        items = [_copy(v, array_cache) for v in tuple(value)]
        if isinstance(value, tuple) and hasattr(value, "_fields"):
            # A named tuple takes its items one by one.
            return type(value)(*items)
        return type(value)(items)
    if isinstance(value, deque):
        items = [_copy(v, array_cache) for v in tuple(value)]
        if kind is deque:
            return deque(items, value.maxlen)
        try:
            copied = copy(value)
            deque.clear(copied)
            deque.extend(copied, items)
            return copied if type(copied) is kind and copied is not value else value
        except Exception:
            return value
    if kind is array.array or kind is bytearray:
        return value[:]
    return value


def _same(actual, expected, _active=None):
    """Compare numerical contents while preserving State and Component identity."""
    if is_state_like(expected) or isinstance(expected, Component):
        return actual is expected
    if isinstance(expected, np.ndarray):
        if not isinstance(actual, np.ndarray) or actual.dtype != expected.dtype:
            return False
        try:
            return np.array_equal(actual, expected, equal_nan=True)
        except TypeError:
            return np.array_equal(actual, expected)
    if isinstance(expected, dict):
        return isinstance(actual, dict) and actual.keys() == expected.keys() and all(
            _same(actual[key], value, _active) for key, value in expected.items()
        )
    if isinstance(expected, (list, tuple)):
        return type(actual) is type(expected) and len(actual) == len(expected) and all(
            _same(left, right, _active) for left, right in zip(actual, expected)
        )
    if isinstance(expected, (set, frozenset)):
        return type(actual) is type(expected) and actual == expected
    if isinstance(expected, deque):
        return (type(actual) is type(expected) and actual.maxlen == expected.maxlen and len(actual) == len(expected)
                and all(_same(left, right, _active) for left, right in zip(tuple(actual), tuple(expected))))
    if type(expected) is array.array:
        return type(actual) is array.array and actual.typecode == expected.typecode and actual == expected
    if type(expected) is bytearray:
        return type(actual) is bytearray and actual == expected
    if isinstance(expected, (float, complex, np.number)) and np.isnan(expected):
        return isinstance(actual, (int, float, complex, np.number)) and bool(np.isnan(actual))
    if isinstance(expected, (str, int, float, bool, type(None), bytes, complex, np.number)):
        return actual == expected
    if actual is expected:
        return True
    kind = type(expected)
    if type(actual) is not kind or kind.__eq__ is not object.__eq__:
        return False
    # An object without value comparison matches a copy with the same fields.
    names = _field_names(expected)
    if not names or _field_names(actual) != names:
        return False
    key = (id(actual), id(expected))
    if _active is None:
        _active = set()
    elif key in _active:
        return True
    _active.add(key)
    try:
        for name in names:
            try:
                left, right = getattr(actual, name), getattr(expected, name)
            except AttributeError:
                return False
            try:
                if not _same(left, right, _active):
                    return False
            except (ValueError, TypeError, RecursionError):
                return False
        return True
    finally:
        _active.discard(key)


class OperatingCheckpoint:
    """Capture accepted State values and mutable component history."""

    def __init__(self, network, cache=None, *, capture_signature=True):
        self.network = network
        self.version = network.version
        self.time = float(network.time.value)
        # The runtime cache is tied to Network.version. Discover the State
        # graph once per network structure; snapshot its values at every step.
        state_refs = None
        if cache is not None and cache.version == network.version:
            if getattr(cache, "_checkpoint_state_version", None) == network.version:
                state_refs = getattr(cache, "_checkpoint_state_refs", None)
        owners = output_owners(cache) if cache is not None and cache.version == network.version else None
        if state_refs is None:
            self.states = NetworkStateSnapshot.capture(network, owners)
            if cache is not None and cache.version == network.version:
                cache._checkpoint_state_refs = tuple(self.states.states)
                cache._checkpoint_state_version = network.version
        else:
            self.states = NetworkStateSnapshot(list(state_refs), owners)
        self.proxies = []
        if cache is not None:
            known = {id(state) for state in self.states.states}
            for item in cache.snapshot_mutable_states(exclude_state_ids=known):
                if item[0] == "state":
                    _, state, value, previous, second_previous = item
                    if state not in self.states.values:
                        self.states.states.append(state)
                        self.states.values[state] = (value, previous, second_previous)
                else:
                    self.proxies.append(item)
        self.cache = cache
        self.attributes = []
        self._array_cache = None
        if cache is not None:
            if getattr(cache, "_checkpoint_array_cache_version", None) != network.version:
                cache._checkpoint_array_cache = {}
                cache._checkpoint_array_cache_version = network.version
            self._array_cache = (cache._checkpoint_array_cache, {})
        self._capture_attributes()
        if self._array_cache is not None:
            cache._checkpoint_array_cache = self._array_cache[1]
            self._array_cache = None
        self.signature = self._signature() if capture_signature else None
        self.modes = self.mode_signature() if capture_signature else None

    def _capture_attributes(self):
        """Capture mutable attributes needed to restore the operating point."""
        seen = set()
        network = self.network
        array_cache = self._array_cache
        attributes = self.attributes
        scalar_types = _SCALAR_TYPES
        state_like = _is_state_like_type
        passive = _SCALAR_TYPES | {State}

        def visit(obj, depth):
            """Visit nested values while collecting checkpoint data."""
            kind = type(obj)
            if kind in scalar_types:
                return
            if depth > 4 or id(obj) in seen or (state_like(kind) and not isinstance(obj, Component)) or obj is network:
                return
            seen.add(id(obj))
            if isinstance(obj, (list, tuple, set, frozenset)):
                if depth < 4:
                    for item in tuple(obj):
                        if type(item) not in passive:
                            visit(item, depth + 1)
                return
            if isinstance(obj, dict):
                if depth < 4:
                    for item in tuple(obj.values()):
                        if type(item) not in passive:
                            visit(item, depth + 1)
                return
            if depth and getattr(kind, '__module__', '').startswith(_FOREIGN_MODULES):
                return
            if depth and any(getattr(base, '__module__', '').split('.')[0] in _FIXED_MODULES
                             for base in kind.__mro__[:-1]):
                return
            names = _field_names(obj)
            if not names:
                return
            static = getattr(kind, "_checkpoint_static", None)
            if static:
                names = [name for name in names if name not in static]
            attrs = {}
            for name in names:
                try:
                    value = getattr(obj, name)
                except Exception:
                    continue
                value_kind = type(value)
                if value_kind in scalar_types:
                    attrs[name] = value
                    continue
                if value is network or (state_like(value_kind) and not isinstance(value, Component)):
                    continue
                if isinstance(value, _CAPTURED_TYPES):
                    attrs[name] = _copy(value, array_cache)
                visit(value, depth + 1)
            attributes.append((obj, attrs))

        for component in network.component_list:
            visit(component, 0)
        for balance in network.balance_list:
            visit(balance, 0)

    def _signature(self):
        """Return the checkpoint signature used for validation."""
        values = []
        captured = self.states.values
        for state in self.states.states:
            raw = captured[state][0]
            if type(raw) in _SIGNATURE_EXACT or isinstance(raw, _SIGNATURE_TYPES):
                values.append((state, raw, state._expr, state.bounds))
        return values

    def mode_signature(self):
        """Return the signature of the active discrete operating mode."""
        flags = []
        for state in self.states.states:
            if isinstance(state._value, (bool, str)):
                flags.append((id(state), state._value))
        mode_names = _MODE_NAMES
        for obj, attrs in self.attributes:
            for name in attrs:
                is_mode = mode_names.get(name)
                if is_mode is None:
                    is_mode = mode_names[name] = (
                        name in ('is_active', 'is_triggered', 'has_aborted')
                        or name.startswith('_active') or name.endswith(('_enabled', '_active')))
                if is_mode:
                    value = getattr(obj, name, None)
                    if isinstance(value, bool):
                        flags.append((id(obj), name, value))
        return tuple(flags)

    def captured_modes(self):
        """``mode_signature`` from the captured values instead of the live ones."""
        flags = []
        for state in self.states.states:
            if isinstance(self.states.values[state][0], (bool, str)):
                flags.append((id(state), self.states.values[state][0]))
        mode_names = _MODE_NAMES
        for obj, attrs in self.attributes:
            for name, value in attrs.items():
                is_mode = mode_names.get(name)
                if is_mode is None:
                    is_mode = mode_names[name] = (
                        name in ('is_active', 'is_triggered', 'has_aborted')
                        or name.startswith('_active') or name.endswith(('_enabled', '_active')))
                if is_mode and isinstance(value, bool):
                    flags.append((id(obj), name, value))
        return tuple(flags)

    def validate(self):
        """Validate that the checkpoint still matches the network."""
        if self.signature is None:
            raise ValueError('Rollback-only checkpoints cannot be validated for linearization.')
        if self.network.version != self.version:
            raise ValueError('Network structure changed since the successful solve.')
        if not np.isclose(float(self.network.time.value), self.time, rtol=0, atol=1e-12):
            raise ValueError('Network time changed since the successful solve.')
        for state, expected, expression, bounds in self.signature:
            if not _same(state._value, expected) or state._expr is not expression or state.bounds != bounds:
                label = getattr(state, 'label', 'State')
                raise ValueError(f'{label} changed since the successful solve. Solve again.')
        for obj, attributes in self.attributes:
            for name, expected in attributes.items():
                if name in _DIAGNOSTIC_ATTRIBUTES:
                    continue
                if not _same(getattr(obj, name, None), expected):
                    raise ValueError(f'{type(obj).__name__}.{name} changed since the successful solve. Solve again.')
        if self.mode_signature() != self.modes:
            raise ValueError('A component operating mode changed since the successful solve.')

    def restore(self):
        """Restore the captured network and solver state."""
        if self.network.version != self.version:
            raise ValueError('Cannot restore a checkpoint after the network structure changes.')
        self.states.restore()
        if self.cache is not None and self.proxies:
            self.cache.restore_mutable_states(self.proxies)
        for obj, _ in self.attributes:
            release_pins(obj)
        for obj, attrs in reversed(self.attributes):
            frozen = bool(getattr(getattr(type(obj), "__dataclass_params__", None), "frozen", False))
            for name, value in attrs.items():
                try:
                    if frozen:
                        object.__setattr__(obj, name, _copy(value))
                    else:
                        setattr(obj, name, _copy(value))
                except (AttributeError, TypeError):
                    # A name that takes no value, such as a property: fine while it still gives what was kept.
                    if not _same(getattr(obj, name, None), value):
                        raise
        # A result that could not be copied is still as its last update left it: the Lookup
        # brings it to the restored inputs at its next evaluation.
        for owner in stale_owners(self.states.values):
            owner._result_moved()


def discrete_signature(cache):
    """Return a signature for the cache's discrete state."""
    values = tuple(
        (id(state), state._value)
        for state in getattr(cache, "all_state_refs", ())
        if isinstance(state, State) and isinstance(state._value, (bool, str))
    )
    history = tuple(
        (id(entry), getattr(entry, "is_active", None), getattr(entry, "is_triggered", None),
         getattr(entry, "has_aborted", None))
        for component in cache.component_list
        for name in ("_command_entries", "_abort_entries")
        for entry in getattr(component, name, ())
    )
    return values + history
