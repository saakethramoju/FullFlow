"""Arithmetic with arrays, written out as operations on the places where their numbers lie.

An array is a grid of places, one for each of its numbers. A slice, a
transpose or another shape is then another grid of the same places, and only
what works with the numbers gives operations.

``to`` is whoever the operations are written for: the reader of a class, or
the writer of a model's list. It has

- ``block(n)``: the places of ``n`` numbers of its own, one after the other
- ``constant(value)``: the place of a number that the code names
- ``add(op, a, b, c, d)``: one operation
- ``each(op, columns, extra)``: one operation for each row of ``columns``

Each function gives the numbers that NumPy gives, added up in its order.
"""

from __future__ import annotations

import math

import numpy as np

from fullflow.Engine.routines import numpy_zero_ties

from . import ops
from .values import kind_of

# How many numbers are added one by one before one operation adds all of them.
_FEW = 8


class Left(Exception):
    """This is not written out here; the message says why."""


def spread(op, columns, extra=None):
    """The operations for each row of ``columns``: those whose places are evenly apart are done by one."""
    columns = np.asarray(columns, dtype=np.int64)
    width, count = columns.shape
    rows, index = [], 0
    rest = [] if extra is None else [extra]
    apart = np.diff(columns, axis=1)
    while index < count:
        last = index + 1
        while last < count and (apart[:, last - 1] == apart[:, index]).all():
            last += 1
        # Of a history the last two lie as far apart as each other.
        even = width < 4 or last - index == 1 or apart[2, index] == apart[3, index]
        if last - index > 2 and even:
            strides = apart[:, index].tolist()[:3]
            rows.append((ops.MANY, last - index, *strides, *(0,) * (3 - len(strides))))
        else:
            last = index + 1
        first = columns[:, index].tolist() + rest
        rows.append((op, *first, *(0,) * (4 - len(first))))
        index = last
    return rows


class Cells:
    """The numbers of an array: a grid of their places, and "f", "i" or "b" for what they are."""

    __slots__ = ("at", "kind")

    def __init__(self, at, kind="f"):
        self.at, self.kind = np.asarray(at, dtype=np.int64), kind

    @property
    def shape(self):
        return self.at.shape

    def view(self, at):
        return Cells(at, self.kind)


def constants(to, array):
    """The numbers of an array that is known now."""
    array = np.asarray(array)
    kind = kind_of(array)
    if kind is None:
        raise Left(f"an array of {array.dtype}")
    return Cells(np.array([to.constant(float(value)) for value in array.ravel()], dtype=np.int64).reshape(array.shape),
                 kind)


def _new(to, shape):
    return to.block(math.prod(shape)).reshape(shape)


def _broadcast(*cells):
    try:
        shape = np.broadcast_shapes(*(item.shape for item in cells))
    except ValueError as error:
        raise Left(str(error)) from None
    return shape, [np.broadcast_to(item.at, shape).ravel() for item in cells]


def _worked(to, op, kind, *cells, extra=None):
    shape, columns = _broadcast(*cells)
    out = _new(to, shape)
    to.each(op, [out.ravel()] + columns, extra)
    return Cells(out, kind)


def copied(to, cells):
    return _worked(to, ops.MOV, cells.kind, cells)


def in_a_row(to, cells):
    """The first place of the numbers, copied to places that follow each other."""
    return copied(to, Cells(cells.at.ravel(), cells.kind)).at


def _joined(*cells):
    return "f" if any(item.kind == "f" for item in cells) else "i"


def _no_truth(*cells):
    if any(item.kind == "b" for item in cells):
        raise Left("arithmetic with truth values of NumPy")


def exact_whole(to, place):
    """Above this size a double cannot distinguish consecutive whole numbers."""
    test = int(to.block(1)[0])
    to.add(ops.ABS, test, place)
    to.add(ops.LT, test, test, to.constant(float(2**53)))
    to.add(ops.JNZ, test, 1)
    to.add(ops.FAIL, ops.PYTHON)


def _whole(to, cells):
    """Whole numbers have no negative zero."""
    if cells.kind == "i":
        flat = cells.at.ravel()
        to.each(ops.ADD, [flat, flat, np.full(flat.shape, to.constant(0.0))])
    return cells


def binary(to, op, left, right):
    """``+``, ``-``, ``*`` and ``/`` by the operation that Python's numbers take for it."""
    _no_truth(left, right)
    if op == ops.DIV:
        return _worked(to, ops.NDIV, "f", left, right)
    found = _worked(to, op, _joined(left, right), left, right)
    if found.kind == "i":
        for place in found.at.flat:
            exact_whole(to, int(place))
    return _whole(to, found) if op == ops.MUL else found


def negative(to, cells):
    _no_truth(cells)
    return _whole(to, _worked(to, ops.NEG, cells.kind, cells))


def power(to, base, exponent, known=None):
    """``base ** exponent``; ``known`` for an exponent that the code names."""
    _no_truth(base, exponent)
    if known in (0.5, -1) and base.kind == "f" and base.at.ndim:
        # NumPy takes the root of an array, and one over it, where the code names these two exponents.
        return math1(to, "sqrt", base) if known == 0.5 else binary(to, ops.DIV, Cells(to.constant(1.0)), base)
    if known is not None and base.kind == "f":
        if known == 2:
            return _worked(to, ops.MUL, "f", base, base)
        if known == 1:
            return _worked(to, ops.MOV, "f", base)
    if base.kind != "f" and exponent.kind != "f":
        raise Left("a power of whole numbers")
    return _worked(to, ops.NPOW, "f", base, exponent)


def compare(to, op, left, right):
    return _worked(to, op, "b", left, right)


def math1(to, name, cells):
    """A function of NumPy for one number, for each of them."""
    if cells.kind == "b" and name != "fabs":
        raise Left(f"{name} of truth values")
    if name == "fabs":
        return _worked(to, ops.ABS, cells.kind, cells)
    stays = name in ("floor", "ceil", "trunc", "sign")
    return _worked(to, ops.NMATH, cells.kind if stays else "f", cells, extra=ops.MATH_NUMBER[name])


def two(to, op, left, right):
    """A function of NumPy for two numbers that gives a float, for each pair of them."""
    _no_truth(left, right)
    return _worked(to, op, "f", left, right)


def larger(to, left, right, op=ops.NMAX2, ties=None):
    """``numpy.maximum``, or ``numpy.minimum`` by ``op``."""
    _no_truth(left, right)
    return _worked(to, op, _joined(left, right), left, right, extra=_ties(op) if ties is None else ties)


def _ties(op):
    return numpy_zero_ties(np.maximum if op == ops.NMAX2 else np.minimum)


def clip(to, cells, lower, upper):
    if lower is not None:
        cells = larger(to, cells, lower, ties=3)
    return larger(to, cells, upper, ops.NMIN2, ties=3) if upper is not None else cells


def turned(to, cells):
    """``~`` of truth values, or ``numpy.logical_not``."""
    return _worked(to, ops.NOT, "b", cells)


def both(to, left, right, either=False):
    if left.kind != "b" or right.kind != "b":
        raise Left("a choice between numbers that are no truth values")
    return _worked(to, ops.MAX2 if either else ops.MUL, "b", left, right)


def where(to, test, first, second):
    if first.kind != second.kind and "f" not in (first.kind, second.kind):
        raise Left("a choice between whole numbers and truth values")
    shape, (tests, ones, others) = _broadcast(test, first, second)
    out = _new(to, shape)
    to.each(ops.MOV, [out.ravel(), others])
    to.each(ops.PICK, [out.ravel(), tests, ones])
    return Cells(out, "f" if "f" in (first.kind, second.kind) else first.kind)


def finite(to, cells):
    if cells.kind != "f":
        return constants(to, np.ones(cells.shape, dtype=bool))
    difference = _worked(to, ops.SUB, "f", cells, cells)
    return _worked(to, ops.EQ, "b", difference, difference)


def missing(to, cells):
    return _worked(to, ops.NE, "b", cells, cells)


def close(to, left, right, relative, absolute, equal_nan=False):
    """``numpy.isclose``."""
    apart = math1(to, "fabs", binary(to, ops.SUB, left, right))
    limit = binary(to, ops.ADD, absolute, binary(to, ops.MUL, relative, math1(to, "fabs", right)))
    inside = both(to, compare(to, ops.LE, apart, limit), finite(to, right))
    found = both(to, inside, compare(to, ops.EQ, left, right), either=True)
    if equal_nan:
        found = both(to, found, both(to, missing(to, left), missing(to, right)), either=True)
    return found


# ---- Sums and what is like them ----------------------------------------------------------------
def _chain(to, op, places, ties=0, whole=False):
    """The numbers at ``places`` taken together by ``op``, from the first on; the place of what that gives."""
    total = to.block(1)[0]
    if len(places) == 1:
        to.add(ops.MOV, total, places[0])
        return total
    to.add(op, total, places[0], places[1], ties)
    if whole:
        exact_whole(to, int(total))
    for place in places[2:]:
        to.add(op, total, total, place, ties)
        if whole:
            exact_whole(to, int(total))
    return total


def _pairwise(to, places):
    """The sum of the numbers at ``places`` in the order in which NumPy adds up a row."""
    if len(places) < _FEW:
        return _chain(to, ops.ADD, places)
    row, total = in_a_row(to, Cells(places)), to.block(1)[0]
    to.add(ops.SUM, total, row[0], len(row), 1)
    return total


def _in_order(to, places):
    """The sum of the numbers at ``places``, one after the other."""
    if len(places) < _FEW:
        return _chain(to, ops.ADD, places)
    row, total = in_a_row(to, Cells(places)), to.block(1)[0]
    to.add(ops.RUN, total, row[0], len(row), 1)
    return total


def _sum(to, places, kind, strided):
    if kind == "i":
        return _chain(to, ops.ADD, places, whole=True)
    total = (_in_order if strided else _pairwise)(to, places)
    if kind == "f":
        to.add(ops.ADD, total, to.constant(0.0), total)
    return total


def reduce(to, name, cells, axis=None):
    """``numpy.sum`` and the functions like it; a single number comes back as an array without axes."""
    size = cells.at.size
    if axis is None:
        groups, shape = cells.at.ravel()[None, :], ()
        steady = True
    else:
        if type(axis) is not int or not -cells.at.ndim <= axis < cells.at.ndim:
            raise Left(f"{name} over several axes")
        axis %= cells.at.ndim
        moved = np.moveaxis(cells.at, axis, -1)
        shape = moved.shape[:-1]
        groups = moved.reshape(-1, moved.shape[-1])
        # Whether the numbers of one sum follow each other in the array.
        steady = axis == cells.at.ndim - 1 or math.prod(cells.shape[axis + 1:]) == 1
    count = groups.shape[1]
    kind = cells.kind
    if not count and name not in ("sum", "all", "any", "prod"):
        raise Left(f"{name} of nothing")
    if not count or not len(groups):
        known = getattr(np, name)(np.zeros(cells.shape, dtype={"f": float, "i": np.int64, "b": bool}[kind]), axis=axis)
        return constants(to, known)
    if name in ("sum", "mean"):
        if axis is not None and axis != cells.at.ndim - 1 and kind == "f" and size > 16:
            # NumPy adds the rows, one after the other.
            out = _new(to, shape)
            to.each(ops.MOV, [out.ravel(), groups[:, 0]])
            for index in range(1, count):
                to.each(ops.ADD, [out.ravel(), out.ravel(), groups[:, index]])
        else:
            out = np.array([_sum(to, group, "f" if name == "mean" and kind == "i" else kind, count > 1 and not steady) for group in groups]).reshape(shape)
        found = Cells(out, "f" if kind == "f" else "i")
        return found if name == "sum" else _worked(to, ops.NDIV, "f", found, constants(to, float(count)))
    if name == "prod":
        out = np.array([_chain(to, ops.MUL, [to.constant(1.0)] + list(group), whole=kind == "i") for group in groups]).reshape(shape)
        return _whole(to, Cells(out, "f" if kind == "f" else "i"))
    if name in ("max", "min"):
        op = ops.NMAX2 if name == "max" else ops.NMIN2
        return Cells(np.array([_chain(to, op, group, _ties(op)) for group in groups]).reshape(shape), kind)
    if name in ("all", "any"):
        if kind != "b":
            cells = _worked(to, ops.NE, "b", Cells(groups), constants(to, 0.0))
            groups = cells.at
        op = ops.MUL if name == "all" else ops.MAX2
        return Cells(np.array([_chain(to, op, group) for group in groups]).reshape(shape), "b")
    raise Left(f"the reduction {name}")


def largest(to, name, cells):
    """``numpy.argmax`` or ``argmin`` of a row: the first of its largest numbers, or the first that is none."""
    flat = cells.at.ravel()
    if not len(flat):
        raise Left(f"{name} of nothing")
    best, index, better, nan, seen, other = (to.block(1)[0] for _ in range(6))
    to.add(ops.MOV, best, flat[0])
    to.add(ops.MOV, index, to.constant(0.0))
    to.add(ops.NE, seen, best, best)
    for number, place in enumerate(flat[1:], 1):
        to.add(ops.GT if name == "argmax" else ops.LT, better, place, best)
        to.add(ops.NE, nan, place, place)
        to.add(ops.MAX2, better, better, nan)
        to.add(ops.NOT, other, seen)
        to.add(ops.MUL, better, better, other)
        to.add(ops.MAX2, seen, seen, nan)
        to.add(ops.PICK, best, better, place)
        to.add(ops.PICK, index, better, to.constant(float(number)))
    return Cells(np.array(index), "i")


def running(to, cells):
    """``numpy.cumsum`` of a row."""
    flat = cells.at.ravel()
    out = to.block(len(flat))
    if len(flat):
        to.add(ops.MOV, out[0], flat[0])
    for index in range(1, len(flat)):
        to.add(ops.ADD, out[index], out[index - 1], flat[index])
        if cells.kind == "i":
            exact_whole(to, int(out[index]))
    return Cells(out, "f" if cells.kind == "f" else "i")


# ---- Linear algebra ----------------------------------------------------------------------------
def _products(to, first, second, kind):
    """The sum of the products of two rows of places, as NumPy's ``dot`` adds them."""
    if not len(first):
        return to.constant(0.0)
    if len(first) == 1:
        place = to.block(1)[0]
        to.add(ops.MUL, place, first[0], second[0])
        if kind == "i":
            exact_whole(to, int(place))
        return place
    products = to.block(len(first))
    to.each(ops.MUL, [products, first, second])
    if kind == "i":
        for place in products:
            exact_whole(to, int(place))
        return _chain(to, ops.ADD, products, whole=True)
    # Up to 64 are added in order, more as a sum is.
    return _pairwise(to, products) if len(first) > 64 else _in_order(to, products)


def matmul(to, left, right, dot=False):
    if dot and (not left.at.ndim or not right.at.ndim):
        return binary(to, ops.MUL, left, right)
    if not 1 <= left.at.ndim <= 2 or not 1 <= right.at.ndim <= 2:
        raise Left("a product of stacks of matrices")
    if left.kind == "b" and right.kind == "b":
        raise Left("a product of two arrays of truth values")
    rows = left.at if left.at.ndim == 2 else left.at[None, :]
    columns = right.at if right.at.ndim == 2 else right.at[:, None]
    if rows.shape[1] != columns.shape[0]:
        raise Left("a product of arrays whose shapes do not fit")
    kind = _joined(left, right)
    out = np.array([[_products(to, row, columns[:, index], kind) for index in range(columns.shape[1])] for row in rows],
                   dtype=np.int64).reshape(rows.shape[0], columns.shape[1])
    shape = left.shape[:left.at.ndim - 1] + right.shape[1:]
    return _whole(to, Cells(out.reshape(shape), kind))


def outer(to, left, right):
    return binary(to, ops.MUL, Cells(left.at.reshape(-1, 1), left.kind), Cells(right.at.reshape(1, -1), right.kind))


def cross(to, left, right):
    if left.at.ndim == right.at.ndim == 1 and left.at.size == right.at.size == 2:
        a, b = left.at, right.at
        return binary(to, ops.SUB, binary(to, ops.MUL, left.view(a[0]), right.view(b[1])),
                      binary(to, ops.MUL, left.view(a[1]), right.view(b[0])))
    if left.shape[-1:] != (3,) or right.shape[-1:] != (3,):
        raise Left("a cross product of something other than vectors of three numbers")
    on, after = [1, 2, 0], [2, 0, 1]
    return binary(to, ops.SUB, binary(to, ops.MUL, left.view(left.at[..., on]), right.view(right.at[..., after])),
                  binary(to, ops.MUL, left.view(left.at[..., after]), right.view(right.at[..., on])))


def norm(to, cells, axis=None, order=None):
    _no_truth(cells)
    if type(axis) is int and cells.at.ndim > 1 and order in (None, 2):
        return math1(to, "sqrt", reduce(to, "sum", binary(to, ops.MUL, cells, cells), axis))
    if axis is not None and not (cells.at.ndim == 1 and axis in (0, -1)):
        raise Left("a norm over several axes")
    flat = cells.at.ravel()
    if order is None or (order == 2 and cells.at.ndim == 1) or order == "fro":
        return math1(to, "sqrt", Cells(np.array(_products(to, flat, flat, "f"))))
    raise Left(f"a norm of the order {order}")


def trace(to, cells):
    if cells.at.ndim != 2:
        raise Left("the trace of something other than a matrix")
    return Cells(np.array(_chain(to, ops.ADD, np.diagonal(cells.at), whole=cells.kind == "i")), cells.kind)


def solve(to, matrix, given):
    """``numpy.linalg.solve``; a matrix that cannot be solved ends the evaluation with an error."""
    count = matrix.shape[0] if matrix.at.ndim == 2 else 0
    if not 0 < count <= 12 or matrix.shape != (count, count) or given.at.ndim not in (1, 2) \
            or given.shape[0] != count:
        raise Left("a system of equations of this shape")
    rows = in_a_row(to, matrix)
    columns = []
    for column in (given.at.T if given.at.ndim == 2 else given.at[None, :]):
        right, out = in_a_row(to, Cells(column)), to.block(count)
        to.add(ops.SOLVE, out[0], rows[0], right[0], count)
        columns.append(out)
    out = np.array(columns)
    return Cells(out.T if given.at.ndim == 2 else out[0])
