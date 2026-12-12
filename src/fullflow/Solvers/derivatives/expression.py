"""Derivative references and traversal of live State expressions."""

from __future__ import annotations

from functools import partial
from types import BuiltinFunctionType, FunctionType, MethodType, ModuleType

import numpy as np

from fullflow.Exceptions import DerivativeError, UnassignedStateError
from fullflow.System.Balance import Balance
from fullflow.System.Component import Component
from fullflow.System.expressions import (
    AbsoluteExpression, BinaryExpression, ElementExpression, ExtremumExpression,
    LinearExpression, NormExpression, SelectionExpression, UnaryExpression, ValueReference,
)
from fullflow.System.State import State, is_state_like
from fullflow.System.StateArray import StateArray


class RateUnavailable(DerivativeError, UnassignedStateError):
    """No solved operating point supplies the requested derivative."""


_SINGLE = (UnaryExpression, LinearExpression, SelectionExpression, ElementExpression,
           NormExpression, AbsoluteExpression, ValueReference)
_DOUBLE = (BinaryExpression, ExtremumExpression)


def operands(expression):
    """Return the operands of a recognized expression, or ``None`` if it is opaque."""
    if isinstance(expression, _DOUBLE):
        return expression.left, expression.right
    if isinstance(expression, _SINGLE):
        return (expression.source,)
    if isinstance(expression, DerivativeExpression):
        return (expression.root,)
    return None


class DerivativeExpression:
    """The ``order``-th time derivative of a State or StateArray."""

    __slots__ = ('root', 'order', 'implicit', '_owner', '_key')
    _fullflow_derivative = True
    created = False

    def __init__(self, root, order):
        self.root = root
        self.order = order
        self.implicit = None
        self._owner = None
        self._key = None
        DerivativeExpression.created = True

    @classmethod
    def of(cls, source):
        expression = getattr(source, '_expr', None)
        if isinstance(expression, DerivativeExpression):
            return cls(expression.root, expression.order + 1)
        if isinstance(source, StateArray):
            # A group of derivatives differentiates its common source group.
            whole = getattr(source._whole_array_source, '_expr', None)
            if isinstance(whole, DerivativeExpression):
                return cls(whole.root, whole.order + 1)
        return cls(source, 1)

    def __reduce__(self):
        return DerivativeExpression, (self.root, self.order)

    def __call__(self):
        try:
            return self.system().read(self)
        except AttributeError as error:
            # State attribute forwarding would hide the original failure.
            raise DerivativeError(f'A State derivative could not be evaluated: {error}') from error

    def system(self):
        """Return the rate system that owns the differentiated quantity."""
        from .system import binding_count

        owner = self._owner
        if owner is not None and owner[1] == binding_count():
            return owner[0]
        system = locate(self.root)
        if system is None:
            raise RateUnavailable('A State derivative requires a solved network operating point.')
        self._owner = system, binding_count()
        return system

    def key(self, known):
        """Identity of the differentiated quantity, stable for recreated expressions."""
        if self._key is None:
            self._key = fingerprint(self.root, known), self.order
        return self._key


def fingerprint(source, known):
    """Describe an expression by its operations and persistent leaf States."""
    expression = getattr(source, '_expr', None)
    if isinstance(source, StateArray) or expression is None:
        if type(source) is State and type(source._value) is float and id(source) not in known:
            return 'constant', source._value
        if type(source) is State and is_state_like(source._value):
            return fingerprint(source._value, known)
        return 'state', id(source)
    children = operands(expression)
    if children is None:
        return 'state', id(source)
    parts = tuple(fingerprint(child, known) for child in children)
    if isinstance(expression, DerivativeExpression):
        return 'derivative', expression.order, parts
    detail = getattr(expression, 'index', None)
    operation = getattr(expression, 'operation', None)
    if isinstance(expression, NormExpression):
        detail = expression.axis, expression.keepdims
    if isinstance(operation, FunctionType):
        operation = operation.__code__, tuple(repr(cell.cell_contents) for cell in operation.__closure__ or ())
    return type(expression).__name__, operation, repr(detail), parts


_SKIPPED = (str, bytes, bool, int, float, complex, type(None), type, ModuleType,
            BuiltinFunctionType, np.generic)


def walk(roots, *, networks=False):
    """Yield State-like objects reachable through expressions, components and callables."""
    from fullflow.Solvers.state_copy import field_names
    from fullflow.System.Network import Network

    stack = list(reversed(roots))
    seen = set()
    while stack:
        item = stack.pop()
        if isinstance(item, _SKIPPED) or id(item) in seen:
            continue
        seen.add(id(item))
        if isinstance(item, State):
            yield item
            if item._expr is None:
                stack.append(item._value)
            else:
                children = operands(item._expr)
                stack.extend((item._expr,) if children is None else children)
        elif isinstance(item, StateArray):
            stack.extend(item._flat_members)
            if item._whole_array_source is not None:
                stack.append(item._whole_array_source)
        elif isinstance(item, Network):
            if networks:
                stack.extend((item.time, item.component_list, item.balance_list, item.tracked_state_list))
        elif isinstance(item, FunctionType):
            for cell in item.__closure__ or ():
                try:
                    stack.append(cell.cell_contents)
                except ValueError:
                    continue
            stack.append(item.__defaults__)
            stack.append(item.__kwdefaults__)
            for name in _global_names(item.__code__):
                value = item.__globals__.get(name)
                if is_state_like(value) or isinstance(value, (Component, Balance, FunctionType)):
                    stack.append(value)
        elif isinstance(item, MethodType):
            stack.extend((item.__self__, item.__func__))
        elif isinstance(item, partial):
            stack.extend((item.func, item.args, item.keywords))
        elif isinstance(item, np.ndarray):
            if item.dtype.hasobject:
                stack.extend(item.flat)
        elif isinstance(item, dict):
            stack.extend(item.values())
        elif isinstance(item, (list, tuple, set, frozenset)):
            stack.extend(item)
        elif getattr(type(item), '__module__', '').split('.')[0] not in ('numpy', 'scipy', 'fullplot', 'builtins'):
            if is_state_like(item) and not isinstance(item, Component):
                yield item
            for name in field_names(item):
                try:
                    stack.append(getattr(item, name))
                except Exception:
                    continue


def _global_names(code):
    names = set(code.co_names)
    for constant in code.co_consts:
        if hasattr(constant, 'co_names'):
            names |= _global_names(constant)
    return names


def locate(root):
    """Find the most recently bound rate system that owns part of an expression."""
    from .system import bound_systems

    systems = bound_systems()
    if not systems:
        return None
    for state in walk((root,)):
        for system in systems:
            if system.owns(state):
                return system
    return None
