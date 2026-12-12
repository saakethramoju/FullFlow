"""Live expression operations with explicit operands."""

import math
import operator

import numpy as np


_SCALAR_OPERATIONS = (operator.add, operator.sub, operator.mul, operator.truediv)


class ValueReference:
    __slots__ = ('source',)

    def __init__(self, source):
        self.source = source

    def __deepcopy__(self, memo):
        return self

    def __call__(self):
        return self.source.value


class BinaryExpression:
    __slots__ = ('operation', 'left', 'right', 'cost')

    def __init__(self, operation, left, right, cost=1):
        self.operation = operation
        self.left = left
        self.right = right
        self.cost = cost

    def __deepcopy__(self, memo):
        return self

    def __call__(self):
        return self.operation(self.left._math_value(), self.right._math_value())


class ScalarExpression(BinaryExpression):
    """Evaluate a shared scalar expression graph in dependency order."""

    __slots__ = ('reads', 'instructions', 'size')

    def __init__(self, operation, left, right, cost, reads, instructions, size):
        super().__init__(operation, left, right, cost)
        self.reads = reads
        self.instructions = instructions
        self.size = size

    def __call__(self):
        values = [None] * self.size
        for state, expression, index in self.reads:
            if (state._expr is not expression or state._array_shape is not None
                    or state._lower_bound != -math.inf or state._upper_bound != math.inf
                    or state._keep_feasible):
                return super().__call__()
            if expression is None:
                value = state._value
                if type(value) is not float:
                    return super().__call__()
                values[index] = value
        for index, operation, left, right in self.instructions:
            values[index] = operation(values[left], values[right])
        return values[-1]


def binary_expression(operation, left, right, state_type):
    """Prepare a scalar graph only when shared operations justify the guards."""
    def cost(state):
        expression = state._expr if type(state) is state_type else None
        return expression.cost if isinstance(expression, BinaryExpression) else 0

    work = min(1_000_000, 1 + cost(left) + cost(right))
    if work < 32 or operation not in _SCALAR_OPERATIONS:
        return BinaryExpression(operation, left, right, work)

    reads = []
    instructions = []
    indexes = {}
    active = set()

    def visit(state):
        if type(state) is not state_type:
            raise TypeError
        identity = id(state)
        if identity in indexes:
            return indexes[identity]
        if identity in active:
            raise ValueError
        active.add(identity)
        expression = state._expr
        if (state._array_shape is not None or state._lower_bound != -math.inf
                or state._upper_bound != math.inf or state._keep_feasible):
            raise TypeError
        if expression is None:
            if state._value is not None and type(state._value) is not float:
                raise TypeError
            index = len(indexes)
        elif isinstance(expression, BinaryExpression) and expression.operation in _SCALAR_OPERATIONS:
            a = visit(expression.left)
            b = visit(expression.right)
            index = len(indexes)
            instructions.append((index, expression.operation, a, b))
        else:
            raise TypeError
        indexes[identity] = index
        reads.append((state, expression, index))
        active.remove(identity)
        return index

    try:
        a, b = visit(left), visit(right)
    except (TypeError, ValueError, RecursionError):
        return BinaryExpression(operation, left, right, work)
    if work < 4 * (len(instructions) + 1):
        return BinaryExpression(operation, left, right, work)
    index = len(indexes)
    instructions.append((index, operation, a, b))
    return ScalarExpression(operation, left, right, work, tuple(reads), tuple(instructions), index + 1)


class UnaryExpression:
    """Apply a scalar math function to a live operand."""

    __slots__ = ('operation', 'source')

    def __init__(self, operation, source):
        self.operation = operation
        self.source = source

    def __deepcopy__(self, memo):
        return self

    def __call__(self):
        return self.operation(self.source.numeric_value)


class LinearExpression:
    """Apply a linear array operation to a live operand."""

    __slots__ = ('operation', 'source')

    def __init__(self, operation, source):
        self.operation = operation
        self.source = source

    def __deepcopy__(self, memo):
        return self

    def __call__(self):
        return self.operation(self.source._math_value())


class SelectionExpression:
    """Select part of a live value without exposing its storage."""

    __slots__ = ('source', 'index')

    def __init__(self, source, index):
        self.source = source
        self.index = index

    def __deepcopy__(self, memo):
        return self

    def __call__(self):
        return self.select(self.source.value)

    def select(self, value):
        value = value[self.index]
        return value.copy() if isinstance(value, np.ndarray) else value


class ElementExpression:
    """Read one element of a validated live array."""

    __slots__ = ('source', 'shape', 'index')

    def __init__(self, source, shape, index):
        self.source = source
        self.shape = shape
        self.index = index

    def __deepcopy__(self, memo):
        return self

    def __call__(self):
        return numeric_array(self.source.value, self.shape)[self.index].item()


class NormExpression:
    __slots__ = ('source', 'axis', 'keepdims')

    def __init__(self, source, axis, keepdims):
        self.source = source
        self.axis = axis
        self.keepdims = keepdims

    def __deepcopy__(self, memo):
        return self

    def __call__(self):
        return np.linalg.norm(self.source._math_value(), axis=self.axis, keepdims=self.keepdims)


class AbsoluteExpression:
    __slots__ = ('source',)

    def __init__(self, source):
        self.source = source

    def __deepcopy__(self, memo):
        return self

    def __call__(self):
        return abs(self.source._math_value())


class ExtremumExpression:
    """Select the larger or smaller of two scalar operands."""

    __slots__ = ('operation', 'left', 'right')

    def __init__(self, operation, left, right):
        self.operation = operation
        self.left = left
        self.right = right

    def __deepcopy__(self, memo):
        return self

    def __call__(self):
        return self.operation(self.left.numeric_value, self.right.numeric_value)


def numeric_array(value, shape):
    """Validate the shape and dtype of a grouped value."""
    array = np.asarray(value)
    if array.shape != shape:
        raise ValueError(f"StateArray shape must be {shape}; got {array.shape}.")
    if array.dtype.kind not in "biuf":
        raise TypeError("StateArray requires numeric values.")
    return array


def fractional_part(value):
    return math.modf(value)[0]


def integral_part(value):
    return math.modf(value)[1]


class HistoryReference:
    """Accepted value supplied by a solver while it evaluates a local trajectory."""

    __slots__ = ('read',)

    def __init__(self, read):
        self.read = read
