"""Conversion of live State expressions into Taylor coefficient nodes."""

from __future__ import annotations

import math

import numpy as np

from fullflow.Exceptions import DerivativeError
from fullflow.System.expressions import (
    AbsoluteExpression, BinaryExpression, ElementExpression, ExtremumExpression,
    LinearExpression, NormExpression, SelectionExpression, UnaryExpression, ValueReference,
)
from fullflow.System.State import State, is_state_like
from fullflow.System.StateArray import StateArray

from . import taylor
from .expression import DerivativeExpression


def numeric(value, label='State'):
    """Return a float or float array, rejecting discrete and non-numeric values."""
    if type(value) is float:
        return value
    array = np.asarray(value)
    if array.dtype.kind not in 'iuf':
        raise DerivativeError(f'{label} is not a continuous numeric quantity and has no time derivative.')
    return float(array) if array.ndim == 0 else array.astype(float)


class Integrated(taylor.Node):
    """An integrated quantity whose rate is declared by a component."""

    __slots__ = ('evaluation', 'owner', 'index', 'positions', 'shape', 'rate')

    def __init__(self, value, evaluation, owner, index, positions=None, shape=()):
        super().__init__()
        self.c.append(value)
        self.evaluation = evaluation
        self.owner = owner
        self.index = index
        self.positions = positions
        self.shape = shape
        self.rate = None

    def next(self, k):
        if self.rate is None:
            self.rate = self.evaluation.rate(self.owner, self.index)
        value = self.rate[k - 1]
        if self.positions is not None:
            value = np.ravel(value)[self.positions]
            value = value.reshape(self.shape) if self.shape else float(value)
        return value / k


class Differentiated(taylor.Node):
    __slots__ = ('a', 'order')

    def __init__(self, a, order):
        super().__init__()
        self.a = a
        self.order = order

    def next(self, k):
        return self.a[k + self.order] * math.perm(k + self.order, self.order)


class Unresolved(taylor.Node):
    """A quantity whose higher coefficients require the coupled rate system."""

    __slots__ = ()

    def __init__(self, value=None):
        super().__init__()
        if value is not None:
            self.c.append(value)

    def next(self, k):
        raise taylor.CoefficientCycle('This derivative requires the coupled network rates.')


class Evaluation:
    """Taylor coefficients of live quantities at one operating point."""

    def __init__(self, system, structure):
        self.system = system
        self.structure = structure
        self.direct = structure.direct
        self.nodes = {}
        self.entries = {}

    def node(self, source):
        kind = type(source)
        if kind is float or kind is int:
            return taylor.Constant(float(source))
        found = self.nodes.get(id(source))
        if found is not None:
            return found[1]
        node = self.group(source) if isinstance(source, StateArray) else self.state(source)
        self.nodes[id(source)] = source, node
        return node

    def state(self, source):
        structure = self.structure
        identity = id(source)
        if source is structure.time:
            return self.time()
        direct = self.direct.get(identity)
        if direct is not None:
            return Integrated(self.value(source), self, *direct)
        index = structure.unknown.get(identity)
        if index is not None:
            return self.unknown(source, index)
        if not isinstance(source, State):
            connected = getattr(source, 'source', None)
            return self.node(connected) if is_state_like(connected) else self.opaque(source)
        expression = source._expr
        if expression is None:
            if type(source._value) is not float and is_state_like(source._value):
                return self.node(source._value)
            if structure.is_constant(source):
                return taylor.Constant(numeric(source.value, source._diagnostic_name()))
            return self.opaque(source)
        node = self.expression(expression)
        return self.opaque(source) if node is None else node

    def expression(self, expression):
        """Build a recognized expression, or return ``None`` for an opaque callable."""
        kind = type(expression)
        if isinstance(expression, BinaryExpression):
            return taylor.binary(expression.operation, self.node(expression.left), self.node(expression.right))
        if kind is DerivativeExpression:
            return self.derivative(expression)
        if kind is ValueReference:
            return self.node(expression.source)
        if kind is UnaryExpression:
            return taylor.unary(expression.operation, self.node(expression.source))
        if kind is LinearExpression:
            return taylor.Linear(expression.operation, self.node(expression.source))
        if kind is ElementExpression:
            index = expression.index
            return taylor.Linear(lambda value: float(value[index]), self.node(expression.source))
        if kind is SelectionExpression:
            source = expression.source
            if isinstance(source, State) and source._expr is None and not isinstance(source._value, np.ndarray):
                return None
            return taylor.Linear(expression.select, self.node(source))
        if kind is AbsoluteExpression:
            return taylor.Absolute(self.node(expression.source))
        if kind is ExtremumExpression:
            return taylor.Extremum(expression.operation, self.node(expression.left), self.node(expression.right))
        if kind is NormExpression:
            return taylor.Norm(self.node(expression.source), expression.axis, expression.keepdims)
        return None

    def group(self, source):
        whole = source._whole_array_source
        if whole is not None and all(
            member._expr is expression
            for member, expression in zip(source._flat_members, source._whole_array_expressions)
        ):
            return self.node(whole)
        if self.direct:
            entry = self.structure.group_entry(source)
            if entry is not None:
                owner, index, positions = entry
                return Integrated(self.value(source), self, owner, index, positions, source.shape)
        members = [self.node(member) for member in source._flat_members]
        if all(member.constant for member in members):
            return taylor.Constant(numeric(source.value))
        return taylor.Stacked(members, source.shape)

    def rate(self, owner, index):
        """Return the node of one declared dynamic rate."""
        entry = self.dynamic_entries(owner)[index]
        return self.quantity('rate', owner, index, entry[-1])

    def quantity(self, kind, owner, index, source):
        """Return the node of a State, number or callable appearing in an equation."""
        if isinstance(source, ValueReference):
            source = source.source
        if not is_state_like(source) and callable(source):
            source = source()
        if is_state_like(source) and self.structure.is_persistent(kind, owner, index, source):
            return self.node(source)
        return self.opaque_entry(kind, owner, index, source)

    def dynamic_entries(self, owner):
        entries = self.entries.get(id(owner))
        if entries is None:
            active = self.system.active_owners
            if id(owner) in active:
                raise taylor.CoefficientCycle('Component rates depend on their own derivatives.')
            active.add(id(owner))
            try:
                entries = self.entries[id(owner)] = owner.dynamics
            finally:
                active.discard(id(owner))
        return entries

    def time(self):
        return taylor.Time(numeric(self.structure.time.value))

    def value(self, source):
        """Return the operating value of an integrated quantity."""
        return numeric(source.value)

    def unknown(self, source, index):
        return Unresolved(numeric(source.value))

    def opaque(self, source):
        return self._assigned(numeric(source.value))

    def opaque_entry(self, kind, owner, index, value):
        return self._assigned(entry_value(value))

    def _assigned(self, value):
        if self.structure.history and self.system.active is None:
            # Component code may have used a difference over the last timestep.
            return Unresolved()
        return Unresolved(value)

    def derivative(self, expression):
        return Differentiated(self.node(expression.root), expression.order)


def entry_value(value):
    """Return the numeric content of an equation entry as a scalar or flat array."""
    if not is_state_like(value) and callable(value):
        value = value()
    if is_state_like(value):
        value = value.value
    if isinstance(value, (list, tuple)):
        return np.concatenate([np.ravel(entry_value(item)) for item in value]) if value else np.empty(0)
    return np.empty(0) if value is None else numeric(value, 'Equation value')
