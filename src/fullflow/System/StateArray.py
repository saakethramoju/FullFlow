"""Live, fixed-shape groups of scalar State references."""

import operator
import weakref
from types import GenericAlias

import numpy as np

from .State import State, is_state_like
from fullflow.Engine.expressions import BinaryExpression, ValueReference
from fullflow.Exceptions import UnassignedStateError

__all__ = ["StateArray"]

# StateArrays whose members derive from one whole-array source.
WHOLE_ARRAY_DERIVED = weakref.WeakSet()


class StateArray:
    """Group existing scalar States without introducing solver variables."""

    _fullflow_state_like = True
    _fullflow_state_array = True
    __array_priority__ = 1000

    # StateArray[3] and StateArray[3, 3] give the size of a constructor input
    __class_getitem__ = classmethod(GenericAlias)

    def __init__(self, members):
        def unpack(value):
            if isinstance(value, np.generic) or (isinstance(value, np.ndarray) and value.ndim == 0):
                value = value.item()
            if isinstance(value, State):
                return (), [value]
            if isinstance(value, StateArray):
                return value.shape, list(value._members.flat)
            if isinstance(value, (int, float)):
                return (), [State(value)]
            if not isinstance(value, (list, tuple, np.ndarray)):
                raise TypeError("StateArray members must be numbers or scalar States.")
            children = [unpack(child) for child in value]
            shape = children[0][0] if children else ()
            if any(child_shape != shape for child_shape, _ in children):
                raise ValueError("StateArray cannot contain ragged shapes.")
            return (len(children),) + shape, [s for _, states in children for s in states]

        shape, states = unpack(members)
        self._members = np.empty(shape, dtype=object)
        for index, state in zip(np.ndindex(shape), states):
            self._members[index] = state
        self._members.flags.writeable = False
        self._flat_members = tuple(self._members.flat)
        self._whole_array_source = None
        self._whole_array_expressions = ()
        self._derivative = None
        try:
            self.value
        except UnassignedStateError:
            pass

    @classmethod
    def full(cls, shape, value):
        array = np.empty(shape, dtype=object)
        if np.ndim(value) != 0 or np.asarray(value).dtype.kind not in 'biuf':
            raise TypeError("StateArray.full requires a numeric scalar value.")
        for index in np.ndindex(array.shape):
            array[index] = State(value)
        return cls(array)

    @classmethod
    def from_input(cls, value, shape=None):
        """Make a StateArray from anything a constructor input can be given."""
        if shape is not None:
            shape = (shape,) if isinstance(shape, int) else tuple(shape)

        if value is None:
            if shape is None:
                raise TypeError("needs a value, or a size such as StateArray[3].")
            members = np.empty(shape, dtype=object)
            for index in np.ndindex(shape):
                members[index] = State()
            return cls(members)

        as_state = getattr(type(value), "as_state", None)
        if callable(as_state) and not isinstance(value, (State, StateArray)):
            value = as_state(value)

        if is_state_like(value) and not isinstance(value, StateArray):
            # One State that holds an array, or an expression such as 2 * velocity: follow it
            try:
                given = np.shape(value.value)
            except UnassignedStateError:
                given = None
            if given is None:
                if shape is None:
                    raise TypeError("needs a size, such as StateArray[3], to follow a State with no value yet.")
                if not getattr(value, "is_derived", True):
                    raise TypeError("was given one empty State. Give it a StateArray, or leave it out.")
            elif shape is None:
                shape = given
            elif given != shape:
                raise ValueError(f"has to have the shape {shape}, and was given {given}.")
            try:
                return cls.from_input(None, shape).derive_from(value)
            except (TypeError, ValueError) as exc:
                error = TypeError if isinstance(exc, TypeError) else ValueError
                raise error(f"cannot follow what it was given. {exc}") from exc

        if isinstance(value, StateArray):
            array = value
        else:
            try:
                array = cls(value)
            except (TypeError, ValueError) as exc:
                error = TypeError if isinstance(exc, TypeError) else ValueError
                raise error(f"cannot be made into a StateArray. {exc}") from exc
        if shape is not None and array.shape != shape:
            raise ValueError(f"has to have the shape {shape}, and was given {array.shape}.")
        return array

    @property
    def shape(self):
        return self._members.shape

    @property
    def size(self):
        return self._members.size

    @property
    def value(self):
        source = self._whole_array_source
        if source is not None and all(
            member._expr is expression
            for member, expression in zip(self._flat_members, self._whole_array_expressions)
        ):
            try:
                array = np.asarray(source.value)
            except UnassignedStateError:
                pass
            else:
                if array.shape != self.shape:
                    raise ValueError(f"StateArray shape must be {self.shape}; got {array.shape}.")
                if array.dtype.kind not in "biuf":
                    raise TypeError("StateArray requires numeric values.")
                return array.copy()
        values = []
        for state in self._flat_members:
            if type(state) is State and state._expr is None and state._array_shape is None:
                value = state._value
                if type(value) is float or type(value) is bool:
                    values.append(value)
                    continue
            value = state.value
            if type(value) not in (float, bool) and (
                np.ndim(value) != 0 or np.asarray(value).dtype.kind not in 'biuf'
            ):
                raise TypeError("StateArray members must contain numeric scalar values.")
            values.append(value)
        return np.asarray(values).reshape(self.shape)

    @property
    def derivative(self):
        """Live, read-only time derivatives of the members, in the same layout."""
        if self.__dict__.get("_derivative") is None:
            from fullflow.Solvers.rates import of_one_vector
            members = np.empty(self.shape, dtype=object)
            for index in np.ndindex(self.shape):
                members[index] = self._members[index].derivative
            of_one_vector([member._expr for member in members.flat])
            self._derivative = StateArray(members)
        return self._derivative

    @property
    def previous(self):
        """Values from the most recently accepted transient step."""
        return np.asarray([state.previous for state in self._members.flat]).reshape(self.shape)

    @property
    def second_previous(self):
        """Values from one accepted step before ``previous``."""
        return np.asarray([state.second_previous for state in self._members.flat]).reshape(self.shape)

    @value.setter
    def value(self, value):
        values = np.asarray(value)
        if values.shape != self.shape:
            raise ValueError(f"StateArray shape must be {self.shape}; got {values.shape}.")
        if values.dtype.kind not in 'biuf':
            raise TypeError("StateArray requires numeric values.")
        assignments = {}
        for state, number in zip(self._members.flat, values.flat):
            if state.is_derived:
                raise AttributeError(
                    f"Cannot assign to derived StateArray members: {state._diagnostic_name()} "
                    "follows a State or an expression, and can only be read."
                )
            state._validate_bounds(float(number))
            previous = assignments.get(state)
            if previous is not None and previous != number:
                raise ValueError("Repeated StateArray members require identical assigned values.")
            assignments[state] = number
        for state, number in assignments.items():
            state.value = number

    @property
    def is_assigned(self):
        return all(state.is_assigned for state in self._members.flat)

    @property
    def is_derived(self):
        return any(state.is_derived for state in self._members.flat)

    def derive_from(self, source):
        """Derive each member from the matching element of a live array expression."""
        if source is self:
            raise ValueError("StateArray cannot derive from itself.")

        members = list(self._members.flat)
        if len(set(map(id, members))) != len(members):
            raise ValueError("Cannot derive a StateArray with repeated members.")
        if any(getattr(member._expr, "_fullflow_derivative", False) for member in members):
            raise AttributeError("State derivatives are read-only.")

        if isinstance(source, StateArray):
            if source.shape != self.shape:
                raise ValueError(f"StateArray shape must be {self.shape}; got {source.shape}.")
            source_ids = {id(member) for member in source._members.flat}
            if any(id(member) in source_ids for member in members):
                raise ValueError("StateArray cannot derive from overlapping members.")
        elif not is_state_like(source):
            source = State(np.asarray(source))

        def values():
            array = np.asarray(source.value)
            if array.shape != self.shape:
                raise ValueError(f"StateArray shape must be {self.shape}; got {array.shape}.")
            if array.dtype.kind not in "biuf":
                raise TypeError("StateArray requires numeric values.")
            return array

        try:
            values()
        except UnassignedStateError:
            pass

        previous = [member._expr for member in members]
        for index, member in zip(np.ndindex(self.shape), members):
            member.derive_from(lambda index=index: values()[index].item())

        try:
            self.value
        except UnassignedStateError:
            pass
        except Exception as exc:
            for member, expression in zip(members, previous):
                member._expr = expression
            if isinstance(exc, RecursionError):
                raise ValueError("StateArray derivation contains a circular dependency.") from exc
            raise

        self._whole_array_source = source
        self._whole_array_expressions = tuple(member._expr for member in members)
        WHOLE_ARRAY_DERIVED.add(self)
        return self

    def __ilshift__(self, source):
        return self.derive_from(source)

    def at(self, index):
        selected = self._members[index]
        return selected if isinstance(selected, State) else StateArray(selected)

    def __getitem__(self, index):
        return self.at(index)

    def __len__(self):
        return len(self._members)

    def __iter__(self):
        return (self.at(i) for i in range(len(self)))

    def __array__(self, dtype=None, copy=None):
        return np.array(self.value, dtype=dtype, copy=True)

    def _math_value(self):
        return self.value

    def _expression(self):
        return State._derived(ValueReference(self))

    def _math_operand(self):
        # Exact StateArrays already validate the shape and dtype of every read.
        return self if type(self) is StateArray else self._expression()

    def _binary_expression(self, other, operation, *, reflected=False):
        left = self._math_operand()
        right = State._coerce(other)
        if reflected:
            left, right = right, left
        return State._derived(BinaryExpression(operation, left, right))

    @property
    def T(self):
        return State.T.fget(self._math_operand())

    def dot(self, other):
        return self._binary_expression(other, np.dot)

    def cross(self, other):
        return self._binary_expression(other, np.cross)

    def norm(self, axis=None, keepdims=False):
        return State.norm(self._math_operand(), axis=axis, keepdims=keepdims)

    def sum(self, axis=None):
        return State.sum(self._math_operand(), axis=axis)

    def mean(self, axis=None):
        return State.mean(self._math_operand(), axis=axis)

    def __add__(self, other): return self._binary_expression(other, operator.add)
    def __radd__(self, other): return other + self._expression()
    def __sub__(self, other): return self._binary_expression(other, operator.sub)
    def __rsub__(self, other): return other - self._expression()
    def __mul__(self, other):
        try:
            return self._binary_expression(other, operator.mul)
        except (TypeError, ValueError):
            if hasattr(other, "__rmul__"):
                return other.__rmul__(self._expression())
            raise
    def __rmul__(self, other): return other * self._expression()
    def __truediv__(self, other): return self._binary_expression(other, operator.truediv)
    def __rtruediv__(self, other): return other / self._expression()
    def __neg__(self): return State.__neg__(self._math_operand())
    def __matmul__(self, other): return self._binary_expression(other, np.matmul)
    def __rmatmul__(self, other): return self._binary_expression(other, np.matmul, reflected=True)
    def __pow__(self, other): return self._binary_expression(other, operator.pow)
    def __rpow__(self, other): return self._binary_expression(other, operator.pow, reflected=True)
    def __abs__(self): return State.__abs__(self._math_operand())
