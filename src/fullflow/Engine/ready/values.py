"""What an expression of a component's method gives while it is read, and what is asked of it."""

from __future__ import annotations

from importlib import import_module

import numpy as np


class Later:
    """A module that is loaded when something of it is asked for: most models have no array."""

    def __init__(self, name):
        self.name = name

    def __getattr__(self, name):
        return getattr(import_module(f"{__package__}.{self.name}"), name)


class Unread(Exception):
    """This code is left to the code that there was before; the message says why."""


class _Value:
    """What an expression gives while it is read: a place, a number known now, or an object that is no number."""

    __slots__ = ("place", "known", "thing", "named", "varies", "numpy", "truth", "sides", "whole", "origin", "mixed")

    def __init__(self, place=None, known=None, thing=None, named=False, varies=False, numpy=False, truth=False,
                 sides=None, whole=False, origin=(), mixed=False):
        self.place, self.known, self.thing = place, known, thing
        # A number known now that a module holds under a name: a script can give the name another.
        self.named = named
        # A number that the run of the model gives: no reading of the code can know it.
        self.varies = varies
        # One of NumPy's numbers, which divide by zero and take roots of negative numbers without an
        # error. None for a truth value that is NumPy's on one way and Python's on another.
        self.numpy = numpy
        # What a comparison gave: NumPy adds two of those as "or", and a State holds one as it is.
        # None for what is a truth value on one way through the code and another number on another.
        self.truth = truth
        # Of what ``and`` or ``or`` gave: whether it is a truth value where it counts as true, and where it does not.
        self.sides = sides
        # A whole number in Python, which has no negative zero. None where the way that the code took decides it.
        self.whole = whole
        # The States whose value this number is, as it was read: one that holds a truth value is no float.
        self.origin = origin
        # A float that is NumPy's on one way through the code and Python's on another. The code that is made
        # for a model takes it as Python's; the memory of a law is kept as either, see ``memories.ANY``.
        self.mixed = mixed


def _varies(value):
    """Whether ``value`` is surely a number that the run of the model gives.

    The value of a State is one. A plain number that a component holds is not:
    the code that is made for a model knows it when it is made.
    """
    return value.varies


_SELF = object()
_NONE = object()
_MISSING = object()


class _Careful(Exception):
    """A number was read where it lies, and given another value before what read it was done with it."""


class _Again(Exception):
    """A loop makes a name another kind of number than it was read with: read again, with the name as either."""

    def __init__(self, hint):
        self.hint = hint


class _Stop(Exception):
    """What is being read ends the evaluation with an error, on every way through it."""


def _kind(value):
    """The first word of what ``value`` stands for where that is a tuple, else None."""
    thing = value.thing
    return thing[0] if type(thing) is tuple else None


def _is_number(value):
    """Whether ``value`` is a number: a place, one known now, or a plain number that the component holds."""
    return value.place is not None or value.known is not None or _kind(value) == "input"


def _items(value):
    """The values that ``value`` holds in a row, as a tuple or a list does; None for anything else."""
    kind = _kind(value)
    if kind in ("tuple", "row"):
        # A "row" is a list that the model holds: the code reads it, and does not change it.
        return value.thing[1]
    if kind == "list":
        return tuple(value.thing[1])
    return None


def _truth(value):
    """Whether ``value`` is a truth value: True, False, or None where the way that the code took decides it."""
    return True if type(value.known) is bool else value.truth


def _one_truth(values):
    """Whether what is one of ``values`` is a truth value; None where it is one for some of them only."""
    found = {_truth(value) for value in values}
    return found.pop() if len(found) == 1 else None


def _whole(value):
    """Whether Python has ``value`` as a whole number or a truth value; None where the way the code took decides."""
    if value.known is not None:
        return type(value.known) in (int, bool)
    if value.truth is True or value.whole is True:
        return True
    return None if value.truth is None or value.whole is None else False


def _one_whole(values):
    found = {_whole(value) for value in values}
    return found.pop() if len(found) == 1 else None


def _origins(values):
    found = ()
    for value in values:
        found += tuple(name for name in value.origin if name not in found)
    return found


def _like(place, values, varies):
    """A number at ``place`` that is one of ``values``, whichever the way that the code took makes it."""
    return _Value(place=place, varies=varies, numpy=_one_of(values), truth=_one_truth(values),
                  whole=_one_whole(values), origin=_origins(values), mixed=_mixed(values))


def _mixed(values):
    """Whether a number that is one of ``values`` is NumPy's for some of them and Python's for others."""
    return any(value.mixed for value in values) or len({bool(value.known is None and value.numpy)
                                                        for value in values}) > 1


def _same(kinds):
    found = set(kinds)
    return found.pop() if len(found) == 1 else None


def _one_of(values):
    """Whether a number that is one of ``values`` is NumPy's, as the code that is made for a model takes it."""
    found = {value.numpy for value in values}
    if len(found) == 1:
        return found.pop()
    return None if _one_truth(values) is True else False


def _is_state(held):
    return type(held).__name__ == "State" and type(held).__module__ == "fullflow.System.State"


def _join(path, name):
    return (path if type(path) is tuple else (path,)) + (name,)


# Steps of a path beside the names: from a State to the list, tuple or dictionary that it holds as its
# value, and from one of those to one of its items.
VALUE = ("value",)


def _item(key):
    return ("item", key)


def is_states(held):
    return type(held).__name__ == "StateArray" and type(held).__module__ == "fullflow.System.StateArray"


def array_of(held):
    """(the shape, the kind of number) of an array of the model, or of the one that a State holds; None for no array."""
    if is_states(held):
        return "states", held.shape
    if _is_state(held):
        shape = held._array_shape
        if not shape:
            return None
        if held._expr is not None:
            return shape, "f"
        held = held._value
    if type(held) is not np.ndarray or not held.ndim:
        return None
    return held.shape, kind_of(held)


def kind_of(array):
    """"f", "i" or "b" for an array whose numbers a float holds as they are and works with as NumPy does, or None."""
    dtype = array.dtype
    if dtype == np.float64:
        return "f"
    if dtype == np.int64:
        return "i" if not array.size or -2**53 <= array.min() and array.max() <= 2**53 else None
    return "b" if dtype == np.bool_ else None
