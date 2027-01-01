"""Capture and restore solver operating points for linearization."""

from __future__ import annotations

import array
from collections import Counter, OrderedDict, defaultdict, deque

import numpy as np

from fullflow.Engine import shared_arrays

from fullflow.System.State import State, _is_state_like_type, is_state_like
from fullflow.System.Component import Component
from fullflow.Solvers.state_copy import (
    KEPT_KINDS, NetworkStateSnapshot, _SCALAR_TYPES, empty_like, field_names as _field_names, output_owners,
    own_fields, release_pins, stale_owners,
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
    # Whether a Lookup brings its result to its inputs again. The inputs are compared themselves.
    "_last_input_key",
    # The same for the kind of its inputs, with the identity of each object given to it: a restore
    # gives an object back as a copy, which holds the same and is another object.
    "_last_structure_key",
    "_memo",
    "_updated_for",
    "dirty",
}


_ATOMIC = frozenset((str, int, float, bool, type(None), bytes))
_ABSENT = object()
_PLAIN_CONTAINERS = frozenset((dict, list, tuple, set, frozenset, deque, OrderedDict))
_STANDS_FOR = {shared_arrays._SharedDict: dict, shared_arrays._SharedList: list}
# What stands once in the rows of a result for the steps it does not change in.
_KEPT_ONCE = (deque, array.array, bytearray)
# What a restore fills where it lies. Each keeps nothing but its items (and the default of a defaultdict).
_FILLED = frozenset((np.ndarray, list, dict, OrderedDict, defaultdict, Counter, set, deque, array.array, bytearray))
_FOREIGN_MODULES = ('numpy', 'scipy', 'fullflow.plotting', 'builtins')
_SOLVER_MODULES = ('fullflow.Solvers.', 'fullflow.Engine.', 'fullflow.Exports.')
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


def _copy(value, array_cache=None, memo=None):
    """Return a checkpoint-safe copy, reusing unchanged array snapshots.

    ``memo`` holds the copies made so far of the lists, dictionaries and deques inside
    one value, by ``id``: one that is held twice in it is copied once, and one that
    holds itself, as a tree whose nodes know their parent, is copied as it is.
    """
    kind = type(value)
    if kind in _ATOMIC or kind is State:
        return value
    if memo is not None and kind is not tuple:
        made = memo.get(id(value))
        if made is not None:
            return made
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
                copied = list(value)
                if memo is not None:
                    memo[id(value)] = copied
                return copied
            return value if shared else tuple(list(value))
    if kind is tuple and _frozen(value):
        return value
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
    if memo is None:
        memo = {}
    if isinstance(value, dict):
        # An ordered dictionary keeps its order beside its items: both are taken and given
        # through its own methods.
        base = OrderedDict if isinstance(value, OrderedDict) else dict
        copied = None
        if kind is not base:
            # A class made from the dictionary: the same class with what else it holds, as the
            # default of a defaultdict. Its items go in as a plain dictionary takes them: a
            # class may do something else with what it is given, as a Counter counts it.
            copied = empty_like(value, base)
        if copied is None:
            copied = base()
        memo[id(value)] = copied
        for key, item in tuple(base.items(value)):
            base.__setitem__(copied, _copy(key, array_cache, memo), _copy(item, array_cache, memo))
        _copy_fields(copied, value, base, array_cache, memo)
        return copied
    if isinstance(value, list):
        copied = [] if kind is list else empty_like(value, list)
        if copied is None:
            return type(value)([_copy(v, array_cache, memo) for v in tuple(value)])
        memo[id(value)] = copied
        list.extend(copied, [_copy(v, array_cache, memo) for v in tuple(value)])
        _copy_fields(copied, value, list, array_cache, memo)
        return copied
    if isinstance(value, (tuple, set, frozenset)):
        items = [_copy(v, array_cache, memo) for v in tuple(value)]
        if kind in (tuple, set, frozenset):
            return kind(items)
        if isinstance(value, tuple):
            if hasattr(value, "_fields"):
                # A named tuple takes its items one by one.
                return kind(*items)
            # The items go in as the tuple holds them, whatever the class asks for when one is made.
            copied = tuple.__new__(kind, items)
        elif isinstance(value, frozenset):
            copied = frozenset.__new__(kind, items)
        else:
            copied = empty_like(value, set)
            if copied is None:
                return kind(items)
            set.update(copied, items)
        _copy_fields(copied, value, None, array_cache, memo)
        return copied
    if isinstance(value, deque) or kind is array.array or kind is bytearray:
        if array_cache is not None:
            # One that holds what it held at the checkpoint before is kept once, as an array is.
            key = id(value)
            previous, current = array_cache
            prior = current.get(key, previous.get(key))
            if prior is not None and prior[0] is value:
                try:
                    equal = _same(value, prior[1])
                except Exception:
                    equal = False
                if equal:
                    current[key] = prior
                    return prior[1]
        if kind is array.array or kind is bytearray:
            copied = value[:]
        else:
            copied = deque(maxlen=value.maxlen) if kind is deque else empty_like(value, deque)
            if copied is None:
                return value
            memo[id(value)] = copied
            if _plain_items(value):
                deque.extend(copied, value)
            else:
                deque.extend(copied, [_copy(v, array_cache, memo) for v in tuple(value)])
            _copy_fields(copied, value, deque, array_cache, memo)
        if array_cache is not None:
            array_cache[1][id(value)] = (value, copied)
        return copied
    return value


def _plain_items(value) -> bool:
    """Whether a list or a deque holds nothing but numbers, names and None."""
    return _ATOMIC.issuperset(map(type, value))


def _copy_fields(copied, value, base, array_cache, memo) -> None:
    """Give ``copied`` a copy of what the container ``value``, of a class made from ``base``, holds beside its items."""
    if type(copied) is not type(value):
        return
    for name in own_fields(value, base):
        try:
            item = getattr(value, name)
        except Exception:
            continue
        mine = getattr(copied, name, _ABSENT)
        if mine is _ABSENT or mine is item:
            # Left out or shared by the class's own way of copying.
            made = _copy(item, array_cache, memo)
            if made is not mine:
                try:
                    setattr(copied, name, made)
                except Exception:
                    pass


def _same(actual, expected, _active=None):
    """Compare numerical contents while preserving State and Component identity."""
    if is_state_like(expected) or isinstance(expected, Component):
        return actual is expected
    if isinstance(expected, np.ndarray):
        if actual is expected:
            return True
        if not isinstance(actual, np.ndarray) or actual.dtype != expected.dtype:
            return False
        try:
            return np.array_equal(actual, expected, equal_nan=True)
        except TypeError:
            return np.array_equal(actual, expected)
    if isinstance(expected, (dict, list, tuple, deque)):
        # Two that hold themselves, as trees whose nodes know their parent, are met once.
        key = (id(actual), id(expected))
        if _active is None:
            _active = set()
        elif key in _active:
            return True
        _active.add(key)
        try:
            return _same_items(actual, expected, _active)
        finally:
            _active.discard(key)
    if isinstance(expected, (set, frozenset)):
        return (type(actual) is type(expected) and actual == expected
                and _same_fields(actual, expected, None, _active))
    if type(expected) is array.array:
        if type(actual) is not array.array or actual.typecode != expected.typecode or len(actual) != len(expected):
            return False
        if expected.typecode in "fd":
            # A NaN is the NaN it was.
            return bool(np.array_equal(np.frombuffer(actual, dtype=expected.typecode),
                                       np.frombuffer(expected, dtype=expected.typecode), equal_nan=True))
        return actual == expected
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


def _same_items(actual, expected, _active) -> bool:
    """Whether two dictionaries, lists, tuples or deques hold the same."""
    # A dictionary or a list of tables that a snapshot shares stands for a plain one.
    kind = _STANDS_FOR.get(type(expected), type(expected))
    other = _STANDS_FOR.get(type(actual), type(actual))
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or len(actual) != len(expected):
            return False
        base = OrderedDict if isinstance(expected, OrderedDict) else dict
        if kind is not base and (other is not kind or not _same_fields(actual, expected, base, _active)):
            # A class made from the dictionary is that class, with what else it holds.
            return False
        if base is OrderedDict:
            # Its order is part of what it holds.
            if not isinstance(actual, OrderedDict) or list(OrderedDict.keys(actual)) != list(OrderedDict.keys(expected)):
                return False
            return all(_same(OrderedDict.__getitem__(actual, key), value, _active)
                       for key, value in OrderedDict.items(expected))
        return dict.keys(actual) == dict.keys(expected) and all(
            _same(dict.__getitem__(actual, key), value, _active) for key, value in dict.items(expected)
        )
    if other is not kind or len(actual) != len(expected):
        return False
    if isinstance(expected, deque):
        if actual.maxlen != expected.maxlen or not _same_fields(actual, expected, deque, _active):
            return False
        if len(expected) > 16 and _plain_items(expected) and deque.__eq__(actual, expected) is True:
            # Numbers are compared as a whole. A NaN that is another NaN is found item by item.
            return True
        return all(_same(left, right, _active) for left, right in zip(tuple(actual), tuple(expected)))
    if kind is not list and kind is not tuple:
        if not _same_fields(actual, expected, list if isinstance(expected, list) else None, _active):
            return False
    if isinstance(expected, list) and len(expected) > 16 and _plain_items(expected) \
            and list.__eq__(actual, expected) is True:
        return True
    return all(_same(left, right, _active) for left, right in zip(actual, expected))


def _same_fields(actual, expected, base, _active) -> bool:
    """Whether two containers of one class hold the same beside their items."""
    kind = type(expected)
    if kind in _PLAIN_CONTAINERS:
        return True
    if isinstance(expected, defaultdict):
        try:
            if actual.default_factory != expected.default_factory:
                return False
        except Exception:
            return False
    if hasattr(expected, "_fields") and isinstance(expected, tuple):
        return True
    names = own_fields(expected, base)
    if set(own_fields(actual, base)) != set(names):
        return False
    for name in names:
        try:
            if not _same(getattr(actual, name), getattr(expected, name), _active):
                return False
        except Exception:
            return False
    return True


def captured(network, array_cache=None, lookups=True, roots=None, kept=None) -> list:
    """What the components and Balances of ``network``, and the objects they hold, hold in plain attributes.

    One (object, {name: value}) for each: a number or a name as it is, a list, a
    dictionary, an array and the like as a copy. ``put_back`` gives them back.
    Without ``lookups`` every ``Lookup`` is left out with what only it holds: what it
    keeps says which inputs its result is for, and goes with the result.
    ``roots`` are the components to start from in place of all of them; what
    another component holds is then left out. ``kept`` holds one copy of a plain
    list, tuple or dictionary for the points at which it is the same.
    """
    seen = set()
    attributes = []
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
        if depth and roots is not None and isinstance(obj, Component):
            return
        seen.add(id(obj))
        if isinstance(obj, (list, tuple, set, frozenset, deque)):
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
        if depth and getattr(kind, '__module__', '').startswith(_SOLVER_MODULES):
            # A solver, a result or a writer that a component holds: it is not part of the model,
            # and what it keeps changes as the solver works.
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
        # The names of what a component or a Balance held as a table when the run first came by; None
        # the first time. What it holds may be made anew at every step, so only its own tables count.
        tables = kept.owners.get(id(obj)) if kept is not None and not depth else ()
        found = [] if tables is None else None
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
            if value_kind in KEPT_KINDS and (found is not None or name in tables):
                made = kept.copy((id(obj), name), value)
                if made is not None:
                    # Numbers and texts only: there is nothing in it to visit.
                    attrs[name] = made
                    if found is not None:
                        found.append(name)
                    continue
            if isinstance(value, _CAPTURED_TYPES):
                try:
                    attrs[name] = _copy(value, array_cache)
                except RecursionError:
                    # Something that holds itself, as a tree whose nodes know their parent: it stays as it is.
                    pass
            visit(value, depth + 1)
        if found is not None:
            kept.owners[id(obj)] = frozenset(found)
        attributes.append((obj, attrs))

    if roots is not None:
        for component in roots:
            visit(component, 0)
        return attributes
    for component in network.component_list:
        if lookups or not hasattr(type(component), "_result_moved"):
            visit(component, 0)
    for balance in network.balance_list:
        visit(balance, 0)
    return attributes


def _unchanged(now, kept) -> bool:
    """Whether ``now`` holds what ``kept`` holds; an array is compared byte by byte."""
    if now is kept:
        return True
    try:
        if type(kept) is np.ndarray and type(now) is np.ndarray:
            return shared_arrays.same_arrays(now, kept)
        return bool(_same(now, kept))
    except Exception:
        return False


def _refill(now, kept, memo=None) -> bool:
    """Fill the list, dictionary, set, deque or array ``now`` with what ``kept`` holds; False when it cannot be filled.

    It stays the object it is, so that two components that share it still share it,
    and so does what it holds wherever that can be filled in turn. ``memo`` holds the
    object that stands, or will stand, where each kept one was, by the ``id`` of the kept one.
    """
    kind = type(kept)
    if type(now) is not kind or kind not in _FILLED:
        # A class of the model's own may keep more than its items in step with them: it gets a copy.
        return False
    if memo is None:
        memo = {}
    try:
        if kind is np.ndarray:
            if now.shape != kept.shape or now.dtype != kept.dtype or not now.flags.writeable:
                return False
            now[...] = kept
        elif kind is array.array or kind is bytearray:
            now[:] = kept
        elif kind is set:
            items = [_copy(item, None, memo) for item in tuple(kept)]
            now.clear()
            now.update(items)
        elif kind is deque:
            if now.maxlen != kept.maxlen:
                return False
            memo[id(kept)] = now
            held = tuple(now)
            items = [_placed(held[i] if i < len(held) else _ABSENT, item, memo) for i, item in enumerate(tuple(kept))]
            now.clear()
            now.extend(items)
        elif kind is list:
            memo[id(kept)] = now
            held = tuple(now)
            now[:] = [_placed(held[i] if i < len(held) else _ABSENT, item, memo) for i, item in enumerate(tuple(kept))]
        else:
            base = OrderedDict if kind is OrderedDict else dict
            memo[id(kept)] = now
            items = [(_copy(key, None, memo), _placed(base.get(now, key, _ABSENT), item, memo))
                     for key, item in tuple(base.items(kept))]
            base.clear(now)
            for key, item in items:
                base.__setitem__(now, key, item)
            if kind is defaultdict:
                now.default_factory = kept.default_factory
    except Exception:
        return False
    return True


def _placed(now, kept, memo):
    """What stands where ``kept`` was held: the object held now where it holds, or can be filled with, what was kept; else a copy."""
    if type(kept) in _ATOMIC:
        return kept
    made = memo.get(id(kept))
    if made is not None:
        return made
    if now is not _ABSENT and (_unchanged(now, kept) or _refill(now, kept, memo)):
        return now
    return _copy(kept, None, memo)


def put_back(attributes) -> None:
    """Give the objects of ``attributes`` back what they held: (object, {name: what it held}) of each.

    What an object holds now is left where it holds what it held then, and a list, a
    dictionary, a set, a deque or an array that was changed is filled where it lies.
    Two components that share one of these go on sharing it. Anything else gets a
    copy of what was kept.
    """
    for obj, attrs in reversed(attributes):
        frozen = bool(getattr(getattr(type(obj), "__dataclass_params__", None), "frozen", False))
        for name, value in attrs.items():
            try:
                now = getattr(obj, name)
            except Exception:
                now = _ABSENT
            if now is value or (now is not _ABSENT and type(value) not in _ATOMIC
                                and (_unchanged(now, value) or _refill(now, value))):
                continue
            try:
                if frozen:
                    object.__setattr__(obj, name, _copy(value))
                else:
                    setattr(obj, name, _copy(value))
            except (AttributeError, TypeError):
                # A name that takes no value, such as a property: fine while it still gives what was kept.
                if not _same(getattr(obj, name, None), value):
                    raise


def held_objects(cache, compiled) -> list:
    """(State, what it holds, what it held one and two steps before) for the States that no evaluation gives a value.

    A restore of the States puts copies into them. These hold the same after it as
    before, and ``give_back`` gives them the very objects again: a model may ask
    which object a State holds.
    """
    given = {id(state) for state in cache.iteration_variables}
    given.update(id(state) for state in compiled.program.written)
    given.update(key[0] for key in compiled.layout.written if key[1] == "_value")
    states = getattr(cache, "all_state_refs", None) or getattr(cache, "state_refs", ())
    return [(state, state._value, state._previous, state._second_previous)
            for state in states if type(state) is State and id(state) not in given]


def give_back(held) -> None:
    """Give each State of ``held_objects`` the objects it held."""
    for state, value, previous, second in held:
        if state._value is not value:
            state._value = value
        if state._previous is not previous:
            state._previous = previous
        if state._second_previous is not second:
            state._second_previous = second


class OperatingCheckpoint:
    """Capture accepted State values and mutable component history."""

    def __init__(self, network, cache=None, *, capture_signature=True, kept=None):
        self.network = network
        self.version = network._version
        self.time = float(network.time.value)
        # The runtime cache is tied to Network.version. Discover the State
        # graph once per network structure; snapshot its values at every step.
        state_refs = None
        if cache is not None and cache.version == network._version:
            if getattr(cache, "_checkpoint_state_version", None) == network._version:
                state_refs = getattr(cache, "_checkpoint_state_refs", None)
        owners = output_owners(cache) if cache is not None and cache.version == network._version else None
        if state_refs is None:
            self.states = NetworkStateSnapshot.capture(network, owners, kept)
            if cache is not None and cache.version == network._version:
                cache._checkpoint_state_refs = tuple(self.states.states)
                cache._checkpoint_state_version = network._version
        else:
            self.states = NetworkStateSnapshot(list(state_refs), owners, kept)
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
            if getattr(cache, "_checkpoint_array_cache_version", None) != network._version:
                cache._checkpoint_array_cache = {}
                cache._checkpoint_array_cache_version = network._version
            self._array_cache = (cache._checkpoint_array_cache, {})
        self._capture_attributes(kept)
        if self._array_cache is not None:
            cache._checkpoint_array_cache = self._array_cache[1]
            self._array_cache = None
        self.signature = self._signature() if capture_signature else None
        self.modes = self.mode_signature() if capture_signature else None

    def _capture_attributes(self, kept=None):
        """Capture mutable attributes needed to restore the operating point."""
        self.attributes.extend(captured(self.network, self._array_cache, kept=kept))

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
        if self.network._version != self.version:
            raise ValueError('Network structure changed since the successful solve.')
        if not np.isclose(float(self.network.time.value), self.time, rtol=0, atol=1e-12):
            raise ValueError('Network time changed since the successful solve.')
        for state, expected, expression, bounds in self.signature:
            if not _same(state._value, expected) or state._expr is not expression or state.bounds != bounds:
                label = getattr(state, '_label', 'State')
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
        if self.network._version != self.version:
            raise ValueError('Cannot restore a checkpoint after the network structure changes.')
        self.states.restore()
        if self.cache is not None and self.proxies:
            self.cache.restore_mutable_states(self.proxies)
        for obj, _ in self.attributes:
            release_pins(obj)
        put_back(self.attributes)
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
