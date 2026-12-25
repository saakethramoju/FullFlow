"""States that follow a formula, made where code is read.

Arithmetic of States, and the methods of a State that give a live value, make a
State which follows a formula. Nothing of that State depends on what the States
hold, so it is made where the code is read, as Python makes it at every
evaluation of a property that writes such a formula. It is evaluated there once,
as a formula made with the model has been long ago.

What such a function is given besides States is a number or an array. Where it
is known when the code is read, the State that is made holds it: an array as a
copy of its own, since the model may fill its array with other numbers or put
another in its place. Where it is known only when the code runs, as a number
that a study gives a component for each sample, a State of the code's own stands
for it (``placed``), and the code gives that State the number wherever it comes
by. What is kept between runs names a State made here by the function that made
it and by what the function was given (``recipe``, ``given_again``).
"""

from __future__ import annotations

import numpy as np

from fullflow.System.State import State

# The functions of State and of StateArray that make a State which follows a formula, by the
# names the two classes have them under.
NAMES = tuple(f"__{side}{name}__" for side in ("", "r") for name in (
    "add", "sub", "mul", "truediv", "matmul", "pow")) + (
    "__neg__", "__abs__", "T", "dot", "cross", "norm", "sum", "mean", "maximum", "minimum", "clip", "fmod",
    "hypot", "copysign", "sqrt", "exp", "expm1", "log", "log10", "log2", "log1p", "sin", "cos", "tan", "asin",
    "acos", "atan", "sinh", "cosh", "tanh", "asinh", "acosh", "atanh", "degrees", "radians", "floor", "ceil",
    "trunc", "at", "__getitem__")
# Those of them that pick out a part: of a State a live selection, of a group some of its States.
PICKS = ("at", "__getitem__")
# An array that is written out in what is kept holds this many numbers at most,
_WRITTEN = 64
# and one that the code gives a State of its own at every evaluation this many.
PLACED = 4096
_NUMBERS = (int, float, bool)
_NUMPY_NUMBERS = (np.float64, np.int64, np.bool_)
_found = None


class NotMade(Exception):
    """The function is not one that makes a formula, or was given what is not known where the code is read."""


def _classes():
    from fullflow.System.StateArray import StateArray

    return {"State": State, "StateArray": StateArray}


def _function(held):
    """The function behind what a class holds under a name: a method, a property or a static method."""
    if isinstance(held, property):
        return held.fget
    return getattr(held, "__func__", held)


def makers():
    """{function: (the name of its class, its name there)} for the functions that make a formula."""
    global _found
    if _found is None:
        found = {}
        for kind, klass in _classes().items():
            for name in NAMES:
                held = vars(klass).get(name)
                if held is not None:
                    found[_function(held)] = (kind, name)
        _found = found
    return _found


def function_of(kind, name):
    """The function that the class named ``kind`` has under ``name``, if it is one that makes a formula."""
    klass = _classes().get(kind)
    held = vars(klass).get(name) if klass is not None and name in NAMES else None
    if held is None:
        raise NotMade(f"{kind}.{name} makes no formula")
    return _function(held)


def is_state(value) -> bool:
    """Whether ``value`` is a State or a group of States of FullFlow's own classes, whose arithmetic is known."""
    kind = type(value)
    return kind is State or (getattr(kind, "_fullflow_state_array", False)
                             and kind.__module__ == "fullflow.System.StateArray")


def _plain(value) -> bool:
    """Whether ``value`` says how a formula is made and not what it works on: an axis, a place, nothing."""
    if value is None or type(value) in _NUMBERS:
        return True
    if type(value) is tuple:
        return all(_plain(item) for item in value)
    if type(value) is slice:
        return all(part is None or type(part) is int for part in (value.start, value.stop, value.step))
    return False


def operand(value, tied):
    """(what the function is given for ``value``, what tells how to give it again).

    ``tied(array)`` says whether the code is made for the numbers that the
    array ``value`` holds: then a copy of it stands for it.
    """
    if is_state(value):
        return value, ("o", value)
    if _plain(value):
        return value, ("l", value)
    if type(value) in _NUMPY_NUMBERS:
        return value, ("n", value)
    if type(value) is np.ndarray and value.dtype.kind in "biuf" and tied(value):
        # A copy that nothing of the model reaches.
        return np.array(value, order="C", copy=True), ("a", value)
    raise NotMade(f"a formula of a {type(value).__name__} that is not known where the code is read")


def placed(shape=()):
    """(a State of the code's own that stands for what is known only when the code runs, what tells of it).

    ``shape`` is that of an array of floats; () is a number.
    """
    state = State(np.zeros(shape) if shape else 0.0)
    return state, ("p", state)


def make(function, given, named):
    """The State that ``function`` makes of ``given`` and ``named``, evaluated once where that can be done."""
    try:
        made = function(*given, **named)
    except Exception as error:  # noqa: BLE001 - what Python would raise here is for the code that is read to meet
        raise NotMade(f"{type(error).__name__}: {error}") from None
    if made is NotImplemented:
        return made
    if not is_state(made):
        raise NotMade("no State was made")
    try:
        # Its first evaluation settles what kind of value it gives, as the first evaluation of a
        # formula made with the model has done long ago.
        made.value
    except Exception:  # noqa: BLE001 - a formula that cannot be evaluated yet is read as it is
        pass
    return made


# ---- What is kept between runs -------------------------------------------------------------
def _written(value):
    """A number or what says how a formula is made, as text can hold it."""
    if type(value) is tuple:
        return ["t", [_written(item) for item in value]]
    if type(value) is slice:
        return ["s", value.start, value.stop, value.step]
    return ["l", value]


def _read(written):
    if written[0] == "t":
        return tuple(_read(item) for item in written[1])
    if written[0] == "s":
        return slice(written[1], written[2], written[3])
    if written[0] == "l" and (written[1] is None or type(written[1]) in _NUMBERS):
        return written[1]
    raise NotMade("something that is no number")


def recipe(record, numbers):
    """How to give again what ``record`` tells of, with objects by their numbers in ``numbers``; None if there is no way."""
    how, value = record
    if how == "o":
        number = numbers.get(id(value))
        return None if number is None else ["o", number]
    if how == "p":
        held = value._value
        return ["p", list(held.shape) if isinstance(held, np.ndarray) else []]
    if how == "l":
        return _written(value)
    if how == "n":
        return ["n", value.dtype.str, value.item()]
    number = numbers.get(id(value))
    if number is not None:
        # The array of the model that the copy was made of: its numbers are looked at again.
        return ["ao", number]
    if value.size <= _WRITTEN:
        return ["al", value.dtype.str, list(value.shape), value.ravel().tolist()]
    return None


def given_again(written, objects):
    """(what the function is given, what tells how to give it again) for what ``recipe`` wrote."""
    how = written[0]
    if how == "o":
        value = objects[written[1]]
        if not is_state(value):
            raise NotMade("a formula of something that is no State")
        return value, ("o", value)
    if how == "p":
        shape = tuple(written[1])
        if not all(type(size) is int and size > 0 for size in shape) or int(np.prod(shape, dtype=np.int64)) > PLACED:
            raise NotMade("a State of another shape")
        return placed(shape)
    if how == "n":
        kind = np.dtype(written[1]).type
        if kind not in _NUMPY_NUMBERS:
            raise NotMade("a number of another kind")
        value = kind(written[2])
        return value, ("n", value)
    if how == "ao":
        value = objects[written[1]]
        if type(value) is not np.ndarray or value.dtype.kind not in "biuf":
            raise NotMade("a formula of something that is no array of numbers")
        return np.array(value, order="C", copy=True), ("a", value)
    if how == "al":
        if np.dtype(written[1]).kind not in "biuf" or len(written[3]) > _WRITTEN:
            raise NotMade("an array of another kind")
        value = np.array(written[3], dtype=np.dtype(written[1])).reshape(written[2])
        return np.array(value, order="C", copy=True), ("a", value)
    value = _read(written)
    return value, ("l", value)
