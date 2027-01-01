"""The memory that a sampled law keeps from one sample to the next, as numbers in a row.

A law is given the memory and gives back the new one. Where every sample leaves one of the
same shape, the evaluator keeps its numbers in the buffers and runs the law on them.
"""

from __future__ import annotations

import numpy as np

# A memory of more numbers than this is left to Python.
LARGEST = 64

# What a number in a memory is: a float, a whole number, a truth value, or a float after one
# sample and a whole number after another, as a sum that is set back to ``0``.
FLOAT, WHOLE, TRUTH, EITHER = "float", "whole", "truth", "either"
# The numbers of NumPy, as what is taken out of an array is, and a float that is NumPy's after some samples only.
NUMPY, NUMPY_TRUTH, ANY = "float64", "bool_", "any float"
_KINDS = {float: FLOAT, int: WHOLE, bool: TRUTH, np.float64: NUMPY, np.bool_: NUMPY_TRUTH}
_NUMBERS = (FLOAT, WHOLE, TRUTH, EITHER, NUMPY, NUMPY_TRUTH, ANY)
_TAKES = {EITHER: (FLOAT, WHOLE), ANY: (FLOAT, NUMPY)}
_MADE = {TRUTH: bool, WHOLE: int, NUMPY: np.float64, NUMPY_TRUTH: np.bool_}


def together(was, now):
    """The kind of a number that is ``was`` before a sample and ``now`` after it; None where no kind is both."""
    if was == now or now in _TAKES.get(was, ()):
        return was
    if {was, now} <= {FLOAT, WHOLE, EITHER}:
        return EITHER
    if (was == NUMPY and now == FLOAT) or (was in (FLOAT, NUMPY) and now == ANY):
        return ANY
    # What it is given at the start is Python's, and what it holds from the first sample on is NumPy's.
    return now if (was, now) in ((FLOAT, NUMPY), (WHOLE, NUMPY), (TRUTH, NUMPY_TRUTH)) else None


def shape_of(memory):
    """What ``memory`` is made of, with each number left open; None where it holds anything else."""
    kind = type(memory)
    if kind in _KINDS:
        return _KINDS[kind]
    if memory is None:
        return "none"
    if kind is np.ndarray:
        # An array of floats; one of whole numbers can turn into one of floats at the next sample.
        return (kind, (FLOAT,) * memory.size, memory.shape) if memory.dtype == np.float64 and memory.shape else None
    if kind in (tuple, list):
        parts = tuple(shape_of(item) for item in memory)
        return None if None in parts else (kind, parts)
    if kind is dict:
        if any(type(key) not in (str, int) for key in memory):
            return None
        parts = tuple(shape_of(item) for item in memory.values())
        return None if None in parts else (kind, parts, tuple(memory))
    return None


def is_number(shape):
    return shape in _NUMBERS


def kinds(shape):
    """The kind of each number of a memory of ``shape``, in order."""
    if is_number(shape):
        return [shape]
    if shape == "none":
        return []
    return [kind for part in shape[1] for kind in kinds(part)]


def with_kinds(shape, given):
    """``shape`` with the kinds ``given`` for its numbers, which are used up from the front."""
    if is_number(shape):
        return given.pop(0)
    if shape == "none":
        return shape
    return (shape[0], tuple(with_kinds(part, given) for part in shape[1])) + shape[2:]


def numbers(memory, shape):
    """The numbers of ``memory``, or None where it is no memory of ``shape``."""
    found = []
    return found if _gather(memory, shape, found) else None


def _gather(memory, shape, found):
    if is_number(shape):
        kind = _KINDS.get(type(memory))
        if kind is None or (kind != shape and kind not in _TAKES.get(shape, ())) \
                or (kind == WHOLE and abs(memory) >= 2**53):
            return False
        found.append(float(memory))
        return True
    if shape == "none":
        return memory is None
    if type(memory) is not shape[0]:
        return False
    if shape[0] is np.ndarray:
        found.extend(memory.ravel().tolist())
        return memory.dtype == np.float64 and memory.shape == shape[2]
    if len(memory) != len(shape[1]):
        return False
    if shape[0] is dict:
        if tuple(memory) != shape[2]:
            return False
        memory = memory.values()
    return all(_gather(item, part, found) for item, part in zip(memory, shape[1]))


def rebuilt(shape, values):
    """The memory of ``shape`` that holds ``values``."""
    return _rebuilt(shape, iter(values))


def _rebuilt(shape, values):
    if is_number(shape):
        value = float(next(values))
        return _MADE[shape](value) if shape in _MADE else value
    if shape == "none":
        return None
    parts = [_rebuilt(part, values) for part in shape[1]]
    if shape[0] is np.ndarray:
        return np.array(parts, dtype=float).reshape(shape[2])
    return dict(zip(shape[2], parts)) if shape[0] is dict else shape[0](parts)
