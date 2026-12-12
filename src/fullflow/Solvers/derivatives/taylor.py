"""Online Taylor coefficients of smooth scalar and array operations.

Each node holds the coefficients ``c[k] = x^(k)(t) / k!`` of one quantity and
extends them on demand from lower-order coefficients of its operands.
"""

from __future__ import annotations

import math
import operator

import numpy as np

from fullflow.Exceptions import DerivativeError
from fullflow.System.expressions import fractional_part, integral_part


class CoefficientCycle(DerivativeError):
    """A coefficient depends on itself or on an unresolved implicit rate."""


class Node:
    __slots__ = ('c', 'busy')
    constant = False

    def __init__(self):
        self.c = []
        self.busy = False

    def __getitem__(self, order):
        c = self.c
        if order < len(c):
            return c[order]
        if self.busy:
            raise CoefficientCycle('A derivative depends on itself through the governing equations.')
        self.busy = True
        try:
            while len(c) <= order:
                c.append(self.next(len(c)))
        finally:
            self.busy = False
        return c[order]

    def next(self, k):
        raise NotImplementedError


class Constant(Node):
    __slots__ = ()
    constant = True

    def __init__(self, value):
        super().__init__()
        self.c.append(value)

    def next(self, k):
        return np.zeros_like(self.c[0]) if np.ndim(self.c[0]) else 0.0


class Time(Node):
    __slots__ = ('rate',)

    def __init__(self, value, rate=1.0):
        super().__init__()
        self.c.append(value)
        self.rate = rate

    def next(self, k):
        return self.rate if k == 1 else 0.0


class Linear(Node):
    """A linear map applied to every coefficient."""

    __slots__ = ('operation', 'a')

    def __init__(self, operation, a):
        super().__init__()
        self.operation = operation
        self.a = a

    def next(self, k):
        return self.operation(self.a[k])


class Scaled(Node):
    __slots__ = ('scale', 'offset', 'a')

    def __init__(self, a, scale=1.0, offset=0.0):
        super().__init__()
        self.a = a
        self.scale = scale
        self.offset = offset

    def next(self, k):
        value = self.scale * self.a[k]
        return value + self.offset if k == 0 else value


class Sum(Node):
    __slots__ = ('operation', 'a', 'b')

    def __init__(self, operation, a, b):
        super().__init__()
        self.operation = operation
        self.a = a
        self.b = b

    def next(self, k):
        return self.operation(self.a[k], self.b[k])


class Product(Node):
    """Any bilinear operation, including matrix, dot and cross products."""

    __slots__ = ('operation', 'a', 'b')

    def __init__(self, operation, a, b):
        super().__init__()
        self.operation = operation
        self.a = a
        self.b = b

    def next(self, k):
        op, a, b = self.operation, self.a, self.b
        if k == 0 or a.constant:
            return op(a[0], b[k])
        if b.constant:
            return op(a[k], b[0])
        result = op(a[0], b[k])
        for j in range(1, k + 1):
            result = result + op(a[j], b[k - j])
        return result


class Quotient(Node):
    __slots__ = ('a', 'b')

    def __init__(self, a, b):
        super().__init__()
        self.a = a
        self.b = b

    def next(self, k):
        value = self.a[k]
        if k and not self.b.constant:
            for j in range(1, k + 1):
                value = value - self.b[j] * self.c[k - j]
        return value / self.b[0]


class Chain(Node):
    """Coefficients of ``f(a)`` from a node holding ``f'(a)``."""

    __slots__ = ('operation', 'a', 'slope')

    def __init__(self, operation, a, slope=None):
        super().__init__()
        self.operation = operation
        self.a = a
        self.slope = self if slope is None else slope

    def next(self, k):
        if k == 0:
            return self.operation(self.a[0])
        a, slope = self.a, self.slope
        result = k * a[k] * slope[0]
        for j in range(1, k):
            result = result + j * a[j] * slope[k - j]
        return result / k


class ConstantPower(Node):
    """``a**p`` for a constant exponent, using ``a c' = p a' c``."""

    __slots__ = ('a', 'p')

    def __init__(self, a, p):
        super().__init__()
        self.a = a
        self.p = p

    def next(self, k):
        a, p = self.a, self.p
        a0 = a[0]
        if k == 0:
            return operator.pow(a0, p)
        a[k]
        total = 0.0
        for j in range(1, k + 1):
            total = total + (j * p - (k - j)) * a.c[j] * self.c[k - j]
        if np.ndim(a0) == 0 and np.ndim(p) == 0:
            if a0 != 0.0:
                return total / (k * a0)
            return self._at_zero(k, a.c, p)
        zero = np.broadcast_to(np.asarray(a0) == 0.0, np.shape(total))
        result = np.asarray(total) / np.where(zero, 1.0, k * np.asarray(a0))
        if np.any(zero):
            parts = [np.broadcast_to(c, zero.shape) for c in a.c[:k + 1]]
            power = np.broadcast_to(p, zero.shape)
            for index in zip(*np.nonzero(zero)):
                result[index] = self._at_zero(k, [c[index] for c in parts], power[index])
        return result

    @staticmethod
    def _at_zero(k, coefficients, p):
        if p > k or not any(coefficients[1:k + 1]):
            return 0.0
        raise DerivativeError('A fractional or negative power is not differentiable at zero.')


class Absolute(Node):
    """Absolute value on the branch entered as time increases."""

    __slots__ = ('a',)

    def __init__(self, a):
        super().__init__()
        self.a = a

    def next(self, k):
        sign = 0.0
        for j in range(k + 1):
            sign = np.where(sign == 0.0, np.sign(self.a[j]), sign)
            if np.all(sign):
                break
        result = sign * self.a[k]
        return float(result) if np.ndim(result) == 0 else result


class Extremum(Node):
    """Maximum or minimum on the branch entered as time increases."""

    __slots__ = ('largest', 'a', 'b')

    def __init__(self, operation, a, b):
        super().__init__()
        self.largest = operation is max
        self.a = a
        self.b = b

    def next(self, k):
        for j in range(k + 1):
            a, b = self.a[j], self.b[j]
            if a != b:
                return self.a[k] if (a > b) == self.largest else self.b[k]
        return self.a[k]


class Shifted(Node):
    __slots__ = ('a', 'shift')

    def __init__(self, a, shift):
        super().__init__()
        self.a = a
        self.shift = shift

    def next(self, k):
        return self.a[k + self.shift]


class Norm(Node):
    """Euclidean norm, continued through isolated zeros of the operand."""

    __slots__ = ('a', 'axis', 'keepdims', 'shift', 'root')

    def __init__(self, a, axis=None, keepdims=False):
        super().__init__()
        self.a = a
        self.axis = axis
        self.keepdims = keepdims
        self.shift = 0
        self.root = None

    def next(self, k):
        if k == 0:
            return np.linalg.norm(self.a[0], axis=self.axis, keepdims=self.keepdims)
        if self.root is None:
            while self.shift <= k and not np.any(self.a[self.shift]):
                self.shift += 1
            if self.shift > k:
                return 0.0 * self.c[0]
            a = Shifted(self.a, self.shift) if self.shift else self.a
            squares = Linear(lambda x: np.sum(x, axis=self.axis, keepdims=self.keepdims),
                             Product(operator.mul, a, a))
            self.root = ConstantPower(squares, 0.5)
        return self.root[k - self.shift] if k >= self.shift else 0.0 * self.c[0]


class Stacked(Node):
    __slots__ = ('members', 'shape')

    def __init__(self, members, shape):
        super().__init__()
        self.members = members
        self.shape = shape

    def next(self, k):
        return np.array([member[k] for member in self.members], dtype=float).reshape(self.shape)


def _square_plus(a, square, offset):
    return Scaled(Product(operator.mul, a, a), square, offset)


def _inverse_root(a, square, offset):
    return ConstantPower(_square_plus(a, square, offset), -0.5)


def _self_slope(operation, a, square, offset):
    node = Chain(operation, a)
    node.slope = _square_plus(node, square, offset)
    return node


def _conjugate(operation, partner, a, sign):
    node = Chain(operation, a)
    other = Chain(partner, a)
    node.slope = Scaled(other, sign) if sign != 1.0 else other
    other.slope = Scaled(node, -1.0) if operation in (math.sin, math.cos) and sign == 1.0 else node
    return node


def _exponential_minus_one(a):
    node = Chain(math.expm1, a)
    node.slope = Scaled(node, 1.0, 1.0)
    return node


def _logarithm(operation, scale):
    return lambda a: Chain(operation, a, Quotient(Constant(scale), a))


_UNARY = {
    math.sqrt: lambda a: ConstantPower(a, 0.5),
    math.exp: lambda a: Chain(math.exp, a),
    math.expm1: _exponential_minus_one,
    math.log: _logarithm(math.log, 1.0),
    math.log10: _logarithm(math.log10, 1.0 / math.log(10.0)),
    math.log2: _logarithm(math.log2, 1.0 / math.log(2.0)),
    math.log1p: lambda a: Chain(math.log1p, a, Quotient(Constant(1.0), Scaled(a, 1.0, 1.0))),
    math.sin: lambda a: _conjugate(math.sin, math.cos, a, 1.0),
    math.cos: lambda a: _conjugate(math.cos, math.sin, a, -1.0),
    math.sinh: lambda a: _conjugate(math.sinh, math.cosh, a, 1.0),
    math.cosh: lambda a: _conjugate(math.cosh, math.sinh, a, 1.0),
    math.tan: lambda a: _self_slope(math.tan, a, 1.0, 1.0),
    math.tanh: lambda a: _self_slope(math.tanh, a, -1.0, 1.0),
    math.asin: lambda a: Chain(math.asin, a, _inverse_root(a, -1.0, 1.0)),
    math.acos: lambda a: Chain(math.acos, a, Scaled(_inverse_root(a, -1.0, 1.0), -1.0)),
    math.atan: lambda a: Chain(math.atan, a, Quotient(Constant(1.0), _square_plus(a, 1.0, 1.0))),
    math.asinh: lambda a: Chain(math.asinh, a, _inverse_root(a, 1.0, 1.0)),
    math.acosh: lambda a: Chain(math.acosh, a, _inverse_root(a, 1.0, -1.0)),
    math.atanh: lambda a: Chain(math.atanh, a, Quotient(Constant(1.0), _square_plus(a, -1.0, 1.0))),
    math.degrees: lambda a: Scaled(a, math.degrees(1.0)),
    math.radians: lambda a: Scaled(a, math.radians(1.0)),
}


class PiecewiseConstant(Node):
    __slots__ = ('operation', 'a')

    def __init__(self, operation, a):
        super().__init__()
        self.operation = operation
        self.a = a

    def next(self, k):
        return float(self.operation(self.a[0])) if k == 0 else 0.0


class Remainder(Node):
    """Truncated remainder with its current integer quotient."""

    __slots__ = ('a', 'b')

    def __init__(self, a, b):
        super().__init__()
        self.a = a
        self.b = b

    def next(self, k):
        if k == 0:
            return math.fmod(self.a[0], self.b[0])
        return self.a[k] - math.trunc(self.a[0] / self.b[0]) * self.b[k]


def unary(operation, a):
    """Return a node for a scalar function, or ``None`` when it has no rule."""
    if a.constant:
        return Constant(operation(a[0]))
    rule = _UNARY.get(operation)
    if rule is not None:
        return rule(a)
    if operation in (math.floor, math.ceil, math.trunc, integral_part):
        return PiecewiseConstant(operation, a)
    if operation is fractional_part:
        return Sum(operator.sub, a, PiecewiseConstant(integral_part, a))
    return None


def power(a, b):
    if b.constant:
        p = b[0]
        if np.ndim(p) == 0:
            p = float(p)
            if p.is_integer() and 1.0 <= p <= 64.0:
                exponent = int(p)
                result, square = None, a
                while exponent:
                    if exponent & 1:
                        result = square if result is None else Product(operator.mul, result, square)
                    exponent >>= 1
                    if exponent:
                        square = Product(operator.mul, square, square)
                return result if result is not a else Scaled(a)
            if p == 0.0:
                return Constant(operator.pow(a[0], 0.0))
        return ConstantPower(a, p)
    if np.any(np.asarray(a[0]) <= 0.0):
        raise DerivativeError('A variable exponent requires a positive base.')
    logarithm = Chain(np.log, a, Quotient(Constant(1.0), a))
    return Chain(np.exp, Product(operator.mul, b, logarithm))


def _copysign(a, b):
    return Product(operator.mul, Absolute(a), Constant(math.copysign(1.0, b[0])))


_BINARY = {
    operator.add: lambda a, b: Sum(operator.add, a, b),
    operator.sub: lambda a, b: Sum(operator.sub, a, b),
    operator.mul: lambda a, b: Product(operator.mul, a, b),
    operator.truediv: Quotient,
    operator.pow: power,
    np.matmul: lambda a, b: Product(np.matmul, a, b),
    np.dot: lambda a, b: Product(np.dot, a, b),
    np.cross: lambda a, b: Product(np.cross, a, b),
    math.hypot: lambda a, b: Norm(Stacked((a, b), (2,))),
    math.copysign: _copysign,
    math.fmod: Remainder,
}


def binary(operation, a, b):
    """Return a node for a binary operation, or ``None`` when it has no rule."""
    rule = _BINARY.get(operation)
    if rule is None:
        return None
    if a.constant and b.constant:
        return Constant(operation(a[0], b[0]))
    return rule(a, b)
