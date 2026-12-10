"""Live expression operations with explicit operands."""

import math
import operator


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
    __slots__ = ('source', 'function', 'tangent', 'scalar', 'linear')

    def __init__(self, source, function, tangent, scalar=False, linear=False):
        self.source = source
        self.function = function
        self.tangent = tangent
        self.scalar = scalar
        self.linear = linear

    def __deepcopy__(self, memo):
        return self

    def __call__(self):
        return self.function(self.source.numeric_value if self.scalar else self.source._math_value())


def series_product(a, b, operation=operator.mul):
    return [sum(operation(a[j], b[k-j]) for j in range(k+1)) for k in range(len(a))]


def series_divide(a, b):
    result = [a[0]/b[0]]
    for k in range(1, len(a)):
        result.append((a[k]-sum(b[j]*result[k-j] for j in range(1, k+1)))/b[0])
    return result


def series_exp(a):
    import numpy as np
    result = [np.exp(a[0])]
    for k in range(1, len(a)):
        result.append(sum(j*a[j]*result[k-j] for j in range(1, k+1))/k)
    return result


def series_log(a):
    import numpy as np
    d = series_divide([(k+1)*v for k, v in enumerate(a[1:])], a[:-1]) if len(a)>1 else []
    return [np.log(a[0]), *(v/(k+1) for k, v in enumerate(d))]


def series_power(a, b):
    import numpy as np
    if np.ndim(b[0]) == 0 and all(np.all(v == 0) for v in b[1:]) and float(b[0]).is_integer():
        exponent = int(b[0])
        one = [np.ones_like(a[0]), *(np.zeros_like(v) for v in a[1:])]
        result, base = one, a
        n = abs(exponent)
        while n:
            if n & 1:
                result = series_product(result, base)
            n >>= 1
            if n:
                base = series_product(base, base)
        return series_divide(one, result) if exponent < 0 else result
    return series_exp(series_product(b, series_log(a)))


def series_sincos(a, hyperbolic=False):
    import numpy as np
    s = [(np.sinh if hyperbolic else np.sin)(a[0])]
    c = [(np.cosh if hyperbolic else np.cos)(a[0])]
    sign = 1 if hyperbolic else -1
    for k in range(1, len(a)):
        s.append(sum(j*a[j]*c[k-j] for j in range(1, k+1))/k)
        c.append(sign*sum(j*a[j]*s[k-j] for j in range(1, k+1))/k)
    return s, c


def expression_series(expression, series, order):
    """Propagate factorial-scaled Taylor coefficients through known operations."""
    import numpy as np
    if isinstance(expression, ValueReference):
        return series(expression.source, order)
    if isinstance(expression, BinaryExpression):
        a, b = series(expression.left, order), series(expression.right, order)
        op = expression.operation
        if op in (operator.add, operator.sub):
            return [op(x, y) for x, y in zip(a, b)]
        if op in (operator.mul, np.matmul, np.dot, np.cross):
            return series_product(a, b, op)
        if op is operator.truediv:
            return series_divide(a, b)
        if op is operator.pow:
            return series_power(a, b)
    if isinstance(expression, UnaryExpression):
        a = series(expression.source, order)
        func = expression.function
        if expression.linear:
            return [func(v) for v in a]
        if func in (math.exp, math.expm1):
            result = series_exp(a)
            if func is math.expm1:
                result[0] = np.expm1(a[0])
            return result
        if func in (math.log, math.log2, math.log10, math.log1p):
            if func is math.log1p:
                return series_log([a[0]+1, *a[1:]])
            factor = {math.log: 1., math.log2: np.log(2.), math.log10: np.log(10.)}[func]
            return [v/factor for v in series_log(a)]
        if func in (math.sin, math.cos, math.tan, math.sinh, math.cosh, math.tanh):
            s, c = series_sincos(a, func in (math.sinh, math.cosh, math.tanh))
            return s if func in (math.sin, math.sinh) else c if func in (math.cos, math.cosh) else series_divide(s, c)
        if func is math.sqrt:
            return series_power(a, [.5, *([0.]*order)])
        if func in (math.asin, math.acos, math.atan, math.asinh, math.acosh, math.atanh):
            if not order:
                return [func(a[0])]
            b = series_product(a[:-1], a[:-1])
            if func in (math.asin, math.acos, math.atanh):
                b = [-v for v in b]
                b[0] += 1.
            elif func is math.acosh:
                b[0] -= 1.
            else:
                b[0] += 1.
            exponent = -1. if func in (math.atan, math.atanh) else -.5
            gradient = series_power(b, [exponent, *([0.]*(order-1))])
            derivative = series_product(gradient, [(k+1)*v for k, v in enumerate(a[1:])])
            sign = -1 if func is math.acos else 1
            return [func(a[0]), *(sign*v/(k+1) for k, v in enumerate(derivative))]
        if func in (math.degrees, math.radians):
            return [func(v) for v in a]
        if order == 1:
            return [func(a[0]), expression.tangent(a[0], a[1])]
    return None
