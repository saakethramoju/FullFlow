"""Large values of States that stay fixed while one transient solve runs.

The compiled code proves that no component changes these values in place, so
snapshots hold one read-only copy instead of copying them again, and restores
put back values the States already hold with the same contents.
"""

import ctypes
import sys

import numpy as np


def _memory_compare():
    """The C library's memcmp, or None where it cannot be reached."""
    try:
        library = ctypes.CDLL("msvcrt") if sys.platform == "win32" else ctypes.CDLL(None)
        compare = library.memcmp
        compare.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t)
        compare.restype = ctypes.c_int
        return compare
    except (OSError, AttributeError):
        return None


memcmp = _memory_compare()


def same_arrays(value, other) -> bool:
    """True when two arrays have the same shape, type and contents; NaN equals NaN.

    Arrays laid out alike are compared byte by byte, which reads each once.
    """
    if value.shape != other.shape or value.dtype != other.dtype:
        return False
    if value is other:
        return True
    if (memcmp is not None and value.nbytes >= 256 and not value.dtype.hasobject
            and value.flags.c_contiguous and other.flags.c_contiguous):
        if memcmp(value.__array_interface__["data"][0], other.__array_interface__["data"][0],
                  value.nbytes) == 0:
            return True
        if value.dtype.kind not in "fc":
            return False
        # -0.0 and 0.0 differ in bytes but not in value.
    return bool(np.array_equal(value, other, equal_nan=value.dtype.kind in "fc"))


# Values with fewer numbers than this are copied as before.
SMALLEST = 512

# id(value) -> (value, read-only copy of its contents). The registry holds what
# the States held at the last check, and what was registered since.
_registry: dict[int, tuple] = {}
_active = {"owner": None, "states": {}, "fixed": set(), "epoch": 0}
# id(guard) -> the shared value it was last found to hold
_verified: dict[int, object] = {}


class _SharedDict(dict):
    """A snapshot of a shared dict: its own dict, holding the read-only copy's items."""

    __slots__ = ("frozen",)


class _SharedList(list):
    """A snapshot of a shared list: its own list, holding the read-only copy's items."""

    __slots__ = ("frozen",)


def active() -> bool:
    return bool(_registry)


def _size(value, depth=0):
    """How many numbers ``value`` holds, or None when it cannot be shared."""
    kind = type(value)
    if kind is np.ndarray:
        return value.size if value.dtype.kind in "biufc" else None
    if kind in (float, int, bool, str, type(None)):
        return 0
    if depth > 8:
        return None
    if kind is dict:
        items = value.values()
        if not all(type(key) in (str, int, float, bool) for key in value):
            return None
    elif kind is list or kind is tuple:
        items = value
    else:
        return None
    total = 0
    for item in items:
        size = _size(item, depth + 1)
        if size is None:
            return None
        total += size
    return total


def _freeze(value):
    kind = type(value)
    if kind is np.ndarray:
        frozen = value.copy()
        frozen.flags.writeable = False
        return frozen
    if kind is dict:
        return {key: _freeze(item) for key, item in value.items()}
    if kind is list:
        return [_freeze(item) for item in value]
    if kind is tuple:
        return tuple(_freeze(item) for item in value)
    return value


def _equal(value, frozen):
    kind = type(value)
    if kind is not type(frozen):
        return False
    if kind is np.ndarray:
        return same_arrays(value, frozen)
    if kind is dict:
        return value.keys() == frozen.keys() and all(_equal(value[key], frozen[key]) for key in value)
    if kind is list or kind is tuple:
        return len(value) == len(frozen) and all(_equal(a, b) for a, b in zip(value, frozen))
    if kind is float:
        return value == frozen or (value != value and frozen != frozen)
    return value == frozen


def _frozen(value):
    """The read-only copy registered for ``value``, or None."""
    entry = _registry.get(id(value))
    if entry is not None and entry[0] is value:
        return entry[1]
    return None


def start(owner, states) -> None:
    """Share the values of ``states``, which nothing changes in place until ``finish``.

    Called again with the same owner, it keeps only the values the States hold
    now, and registers those that hold the shared contents, such as copies a
    restore put back.
    """
    if _active["owner"] is not owner:
        finish()
        _active["owner"] = owner
        _active["epoch"] += 1
        kept = _active["states"]
        states = tuple(states)
        _active["fixed"] = {id(state) for state in states}
        # The copies of the last time this owner shared are used again for values still the same.
        before = getattr(owner, "_shared_copies", None) or {}
        copies = {}
        same = {}
        for state in states:
            value = state._value
            if type(value) is not tuple:
                prior = before.get(id(state))
                if prior is not None and prior[0] is state and type(value) is type(prior[1]) \
                        and _equal(value, prior[1]):
                    kept[state] = prior[1]
                    same[id(value)] = (value, prior[1])
                else:
                    size = _size(value)
                    if size is not None and size >= SMALLEST:
                        kept[state] = _freeze(value)
                        same[id(value)] = (value, kept[state])
                if state in kept:
                    copies[id(state)] = (state, kept[state])
        try:
            owner._shared_copies = copies
        except AttributeError:
            pass
        _registry.update(same)
    held = {}
    for state, frozen in _active["states"].items():
        for item in (state._value, state._previous, state._second_previous):
            if id(item) in held:
                continue
            known = _frozen(item)
            if known is frozen or (known is None and type(item) is type(frozen) and _equal(item, frozen)):
                held[id(item)] = (item, frozen)
    _registry.clear()
    _registry.update(held)


def finish():
    """Stop sharing. Returns the States whose values changed in place after all."""
    changed = []
    # A State's three time levels are often one array, and States may share one: each is compared once.
    same = {}
    for state, frozen in _active["states"].items():
        for item in (state._value, state._previous, state._second_previous):
            if _frozen(item) is not frozen:
                continue
            key = (id(item), id(frozen))
            if key not in same:
                same[key] = _equal(item, frozen)
            if not same[key]:
                changed.append(state)
                break
    _registry.clear()
    _verified.clear()
    _active["owner"] = None
    _active["states"] = {}
    _active["fixed"] = set()
    _active["epoch"] += 1
    return changed


def sharing(owner):
    """A number for the current sharing by ``owner``, or None when it is not sharing."""
    return _active["epoch"] if _active["owner"] is owner else None


def _unchanged(guard, value):
    if _frozen(value) is not None or (id(guard.owner) in _active["fixed"] and guard.name == "_value"):
        return True
    # While sharing, nothing changes in place what a component or another object holds either.
    if _active["owner"] is None:
        return False
    try:
        return not hasattr(guard.owner, "_second_previous")
    except Exception:
        # An object of the model's own that fails when it is asked for a name it has not got.
        return True


def forget_verified() -> None:
    """Python ran the model's own code, which may change in place what a component holds:
    what was found unchanged is compared again."""
    if _verified:
        _verified.clear()


def verified(guard, value) -> bool:
    """True when ``guard`` was found to hold for ``value``, which nothing changes while sharing."""
    return _verified.get(id(guard)) is value and _unchanged(guard, value)


def mark_verified(guard, value) -> None:
    if _unchanged(guard, value):
        _verified[id(guard)] = value


def snapshot_copy(value, copy):
    """A new object holding the shared copy of ``value``, or ``copy(value)``."""
    frozen = _frozen(value)
    if frozen is None:
        return copy(value)
    if type(frozen) is np.ndarray:
        return frozen.view()
    shared = _SharedDict(frozen) if type(frozen) is dict else _SharedList(frozen)
    shared.frozen = frozen
    return shared


def history_copy(value, copy):
    """``copy(value)``, shared like ``value`` is."""
    result = copy(value)
    frozen = _frozen(value)
    if frozen is not None:
        _registry[id(result)] = (result, frozen)
    return result


def alike(value, other) -> bool:
    """True when two different objects both hold the same shared contents."""
    if value is other:
        return False
    frozen = _frozen(value)
    return frozen is not None and _frozen(other) is frozen


def holds(state, snapshot) -> bool:
    """True when a fixed ``state`` already holds the contents of its ``snapshot`` triplet."""
    if id(state) not in _active["fixed"]:
        return False
    for live, kept in zip((state._value, state._previous, state._second_previous), snapshot):
        if live is kept:
            continue
        kind = type(kept)
        if kind is np.ndarray:
            frozen = kept.base
        elif kind is _SharedDict or kind is _SharedList:
            frozen = kept.frozen
        else:
            return False
        if frozen is None or _frozen(live) is not frozen:
            return False
    return True


def restore_copies(state, copy):
    """A copy function for restoring ``state`` that reuses values it already holds.

    A value the State holds that has the snapshot's contents is put back once,
    so the restore makes no two of its values the same object.
    """
    spare = {}
    seen = set()
    for item in (state._value, state._previous, state._second_previous):
        if id(item) in seen:
            continue
        seen.add(id(item))
        frozen = _frozen(item)
        if frozen is not None:
            spare.setdefault(id(frozen), []).append(item)
    if not spare:
        return copy

    def restored(value):
        kind = type(value)
        if kind is np.ndarray:
            frozen = value.base
        elif kind is _SharedDict or kind is _SharedList:
            frozen = value.frozen
        else:
            return copy(value)
        items = spare.get(id(frozen)) if frozen is not None else None
        return items.pop() if items else copy(value)
    return restored


def mixes(places, sources):
    """Whether NumPy gives some of ``places`` of an array their numbers before it has read all of ``sources``.

    Both are rows of places of one array, as in ``a[1, :] = a[:, 1]``.
    """
    if not np.isin(sources, places).any():
        return False
    found = []
    for order in (range(len(places)), range(len(places) - 1, -1, -1)):
        held = {int(place): int(place) for place in np.concatenate((places, sources))}
        for index in order:
            held[int(places[index])] = held[int(sources[index])]
        found.append([held[int(place)] for place in places])
    if found[0] == sources.tolist() == found[1]:
        return False
    # It goes about equal steps in the right order, and copies what goes the other way first.
    steps = [set(np.diff(part).tolist()) for part in (places, sources)]
    return any(len(part) > 1 for part in steps) or steps[0] != steps[1] and min(steps[0]) * min(steps[1]) > 0
