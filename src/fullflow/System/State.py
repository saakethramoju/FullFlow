from __future__ import annotations

import math
import operator
from functools import lru_cache
from numbers import Real
from typing import Any, Callable, Protocol, runtime_checkable
from collections.abc import Iterable, Mapping

import numpy as np

from fullflow.Exceptions import DerivativeError, UnassignedStateError
from fullflow.Engine.expressions import binary_expression, ValueReference
from fullflow.Engine import shared_arrays


__all__ = [
    "State",
    "is_state_like",
    "resolve_value",
    "resolve_numeric",
    "is_assignable_state_like",
    "label_state_refs",
]

# Names that a State of 5.0.1 had, and that only the solver uses now. Without this, a State
# would look them up on its value, and say that a float has no such attribute.
_HIDDEN = {
    "add_label": "", "clear_previous": "", "code": "", "label": "", "labels": "", "store_previous": "",  # the old name
    "numeric_value": ": read float(state.value)",  # the old name
}


@runtime_checkable
class StateLike(Protocol):
    """Protocol implemented by objects that behave like FullFlow states."""

    @property
    def value(self) -> Any: ...

    @value.setter
    def value(self, value: Any) -> None: ...

    @property
    def is_assigned(self) -> bool: ...

    @property
    def _numeric_value(self) -> float: ...

    @property
    def lower_bound(self) -> float: ...

    @property
    def upper_bound(self) -> float: ...

    @property
    def has_bounds(self) -> bool: ...

    @property
    def keep_feasible(self) -> bool: ...


@lru_cache(maxsize=512)
def _is_state_like_type(value_type: type) -> bool:
    if bool(getattr(value_type, "_fullflow_state_like", False)):
        return True

    return any(
        "value" in getattr(cls, "__dict__", {})
        and "is_assigned" in getattr(cls, "__dict__", {})
        for cls in value_type.__mro__
    )


def is_state_like(value: Any) -> bool:
    """Return True for State and State-compatible proxy objects."""
    return _is_state_like_type(type(value))


def resolve_value(value: Any) -> Any:
    """Return the underlying value for State-like inputs; otherwise unchanged."""
    return value.value if is_state_like(value) else value


def resolve_numeric(value: Any) -> float:
    """Return a float from a State-like or plain numeric value."""
    if is_state_like(value):
        return float(value._numeric_value)
    return float(value)


def is_assignable_state_like(value: Any) -> bool:
    """Return True for State-like objects the solver may assign."""
    if not is_state_like(value):
        return False

    if type(value) is State:
        value._let_go()
    try:
        return not bool(value.is_derived)
    except Exception:
        return True


# Label of a State -> what to do where it is read before it has a value, as a Map says for its outputs.
UNASSIGNED_HINTS: dict[str, str] = {}


class StateValueOperations:
    """Value forwarding shared by states and lookup attributes."""

    __slots__ = ()

    def __int__(self) -> int:
        return int(self.value)

    def __bool__(self) -> bool:
        return bool(self.value)

    def __iter__(self):
        return iter(self.value)

    def __len__(self) -> int:
        return len(self.value)

    def __contains__(self, item: Any) -> bool:
        return item in self.value

    def __getitem__(self, key: Any) -> Any:
        return self.value[key]


class State(StateValueOperations):
    """Scalar or fixed-shape numeric array container used by FullFlow networks."""

    _fullflow_state_like = True
    __array_priority__ = 1000

    __slots__ = (
        "_value",
        "_array_shape",
        "_expr",
        "_previous",
        "_second_previous",
        "_lower_bound",
        "_upper_bound",
        "_keep_feasible",
        "_code",
        "_labels",
        "_iteration_observer",
        "_derivative",
    )

    def __init__(
        self,
        value: Any = None,
        *,
        bounds: tuple[float | None, float | None] | None = None,
        keep_feasible: bool = False,
    ) -> None:
        """Create a state with an optional initial value and solver bounds."""
        self._array_shape = None
        self._value: Any = None
        self._expr: Callable[[], Any] | None = None
        self._previous: Any = None
        self._second_previous: Any = None
        self._lower_bound, self._upper_bound = self._normalize_bounds(bounds)
        self._keep_feasible = bool(keep_feasible)
        self._code = hex(id(self))
        self._labels: list[str] = []
        self._iteration_observer = None
        self._derivative = None

        if value is not None:
            self.value = value
            if is_state_like(self._value):
                # ``State(a + b)`` follows its expression until it is given a value of its own.
                self._expr = ValueReference(self._value, loose=True)

    @classmethod
    def _derived(cls, expr: Callable[[], Any]) -> "State":
        state = cls()
        state._expr = expr
        return state

    @classmethod
    def from_iterable(cls, value: Any) -> Any:
        """Recursively convert values inside an iterable/container into States."""

        def is_container(item: Any) -> bool:
            if isinstance(item, (str, bytes, bytearray, np.ndarray)):
                return False

            if isinstance(item, Mapping):
                return True

            if isinstance(item, (list, tuple, set, frozenset)):
                return True

            return isinstance(item, Iterable)

        if is_state_like(value):
            try:
                resolved = value.value
            except Exception:
                return value

            if is_container(resolved):
                return cls.from_iterable(resolved)

            return value

        if isinstance(value, np.ndarray):
            return cls(value)

        if isinstance(value, Mapping):
            return {
                key: cls.from_iterable(item)
                for key, item in tuple(value.items())
            }

        if isinstance(value, list):
            return [
                cls.from_iterable(item)
                for item in tuple(value)
            ]

        if isinstance(value, tuple):
            return tuple(
                cls.from_iterable(item)
                for item in value
            )

        if isinstance(value, set):
            return {
                cls.from_iterable(item)
                for item in value
            }

        if isinstance(value, frozenset):
            return frozenset(
                cls.from_iterable(item)
                for item in value
            )

        if isinstance(value, (str, bytes, bytearray)):
            return cls(value)

        if isinstance(value, Iterable):
            return [
                cls.from_iterable(item)
                for item in value
            ]

        return cls(value)

    @staticmethod
    def _normalize_bounds(
        bounds: tuple[float | None, float | None] | None,
    ) -> tuple[float, float]:
        if bounds is None:
            return -math.inf, math.inf

        if not isinstance(bounds, tuple) or len(bounds) != 2:
            raise ValueError("bounds must be None or a (lower, upper) tuple.")

        lower, upper = bounds
        lower = -math.inf if lower is None else float(lower)
        upper = math.inf if upper is None else float(upper)

        if math.isnan(lower) or math.isnan(upper):
            raise ValueError("State bounds cannot be NaN.")

        if lower > upper:
            raise ValueError(
                f"Invalid bounds: lower bound {lower} is greater than upper bound {upper}."
            )

        return lower, upper

    def _add_label(self, label: str) -> "State":
        """Attach a non-unique diagnostic label to this State."""
        label = str(label)

        if label and label not in self._labels:
            self._labels.append(label)

        return self

    @property
    def _all_labels(self) -> tuple[str, ...]:
        """Non-unique diagnostic labels attached by components, balances, and tracking."""
        return tuple(self._labels)

    @property
    def _label(self) -> str:
        """Primary diagnostic label, falling back to the internal identity code."""
        if self._labels:
            return self._labels[0]

        return self._code

    def _hint(self) -> str:
        """What to do about a read of this State before it has a value, where its maker says."""
        for label in self._labels:
            hint = UNASSIGNED_HINTS.get(label)
            if hint is not None:
                return f" {hint}"
        return ""

    def _diagnostic_name(self) -> str:
        if not self._labels:
            return self._code

        if len(self._labels) == 1:
            return f"{self._labels[0]} [{self._code}]"

        extra = ", ".join(self._labels[1:4])

        if len(self._labels) > 4:
            extra += ", ..."

        return f"{self._labels[0]} [{self._code}; also: {extra}]"

    def _validate_bounds(self, value: float) -> None:
        if math.isnan(value) and self._requires_numeric_value():
            raise ValueError(f"State {self._diagnostic_name()} cannot be NaN when bounded.")
        if value < self._lower_bound:
            raise ValueError(
                f"State {self._diagnostic_name()} value {value} is below "
                f"the lower bound of {self._lower_bound}."
            )
        if value > self._upper_bound:
            raise ValueError(
                f"State {self._diagnostic_name()} value {value} is above "
                f"the upper bound of {self._upper_bound}."
            )

    def _requires_numeric_value(self) -> bool:
        return self.has_bounds or self.keep_feasible

    def _as_numeric(self, value: Any) -> float:
        try:
            numeric_value = float(value)
        except Exception as exc:
            raise TypeError(
                f"State {self._diagnostic_name()} contains non-numeric value "
                f"{type(value).__name__!r} and cannot be used in numeric math."
            ) from exc

        return numeric_value

    def _validate_array(self, value: Any) -> Any:
        if isinstance(value, np.ndarray):
            if value.dtype.kind not in "biufc":
                raise TypeError("State arrays must have a numeric dtype.")
            if self._array_shape is None:
                self._array_shape = value.shape
            elif value.shape != self._array_shape:
                raise ValueError(f"State array shape must remain {self._array_shape}; got {value.shape}.")
        elif self._array_shape is not None:
            raise ValueError(f"State array shape must remain {self._array_shape}; assign a numeric ndarray.")
        return value

    def _math_value(self):
        value = self.value
        if (type(value) is float and self._lower_bound == -math.inf
                and self._upper_bound == math.inf and not self._keep_feasible):
            return value
        if isinstance(value, np.ndarray):
            return value
        numeric = self._as_numeric(value)
        self._validate_bounds(numeric)
        return numeric

    @property
    def value(self) -> Any:
        if self._expr is not None:
            try:
                value = self._expr()
                if type(value) is float and self._array_shape is None and type(self) is State:
                    return value
                return self._validate_array(value)
            except UnassignedStateError:
                if self._value is not None:
                    return self._value
                raise

        if self._value is None:
            raise UnassignedStateError(f"State {self._diagnostic_name()} has no assigned value.{self._hint()}")

        if self._array_shape is not None:
            self._validate_array(self._value)
        return self._value

    @value.setter
    def value(self, value: Any) -> None:
        if self._expr is not None:
            self._let_go()
            if self._expr is not None:
                raise AttributeError("Cannot assign to a derived State.")

        if isinstance(value, np.ndarray):
            if self._requires_numeric_value():
                raise TypeError("Array-valued States do not support scalar bounds.")
            self._validate_array(value)
        elif self._array_shape is not None:
            self._validate_array(value)
        if isinstance(value, bool):
            pass
        elif isinstance(value, (int, float)):
            value = float(value)
            if self._lower_bound != -math.inf or self._upper_bound != math.inf or self._keep_feasible:
                self._validate_bounds(value)
        elif isinstance(value, Real):
            value = float(value)
            self._validate_bounds(value)
        elif self._requires_numeric_value():
            value = self._as_numeric(value)
            self._validate_bounds(value)

        self._value = value
        observer = self._iteration_observer
        if observer is not None and observer.active:
            observer.record(self)

    def _let_go(self) -> None:
        """Follow no longer what the State was made from: whoever calls gives it a value of its own."""
        if type(self._expr) is ValueReference and self._expr.loose:
            self._expr = None

    def set(self, value: Any) -> "State":
        raise AttributeError("state.set(value) is state.value = value now.")

    def derive_from(self, source: Any) -> "State":
        """Make this State derive its value from another State-like object or callable."""
        if source is self:
            raise ValueError("A State cannot derive from itself.")
        if getattr(self._expr, "_fullflow_derivative", False):
            raise AttributeError("State derivatives are read-only.")

        if is_state_like(source):
            self._expr = ValueReference(source)
        elif callable(source):
            self._expr = source
        else:
            source = State(source)
            self._expr = ValueReference(source)

        return self

    def __ilshift__(self, source: Any) -> "State":
        """In-place shorthand for ``derive_from``."""
        return self.derive_from(source)

    @property
    def derivative(self) -> "State":
        """Live, read-only time derivative: the integrator's derivative operator."""
        if self._derivative is None:
            from fullflow.Solvers.rates import derivative_state
            self._derivative = derivative_state(self)
        return self._derivative

    @property
    def previous(self) -> Any:
        """Value from the most recently accepted transient step; the State's own value before the first one."""
        if self._previous is None:
            return self._before_history()

        return self._previous

    def _before_history(self) -> Any:
        """What ``previous`` is while no step was accepted yet: the value the run starts from."""
        if self._expr is None:
            if self._value is not None:
                return self._value
        else:
            from fullflow.Engine import trace

            # Read past what is followed: a value of the step before is no input of this evaluation.
            trace._stack.append(trace._Frame())
            try:
                return self.value
            except UnassignedStateError:
                pass
            finally:
                trace._stack.pop()
        raise ValueError(
            f"State {self._diagnostic_name()} has no previous. "
            "Transient history has not been initialized."
        )

    @property
    def second_previous(self) -> Any:
        """Value from one accepted transient step before ``previous``."""
        if self._second_previous is None:
            raise ValueError(
                f"State {self._diagnostic_name()} has no second_previous. "
                "Transient history has not been initialized for two accepted steps."
            )

        return self._second_previous

    def _store_previous(self) -> None:
        """Store the current value as transient history."""
        if self.is_assigned:
            self._second_previous = self._previous
            value = self.value
            self._previous = shared_arrays.history_copy(value, np.ndarray.copy) if isinstance(value, np.ndarray) else value

    def _clear_previous(self) -> None:
        """Clear stored transient history."""
        self._previous = None
        self._second_previous = None

    @property
    def _numeric_value(self) -> float:
        value = self.value
        if isinstance(value, np.ndarray) and value.ndim > 0:
            raise TypeError(
                f"State {self._diagnostic_name()} holds an array of shape {value.shape}, and one number is needed here. "
                "clip, maximum, sqrt and the other functions of a State take one number. For an array, let a State "
                "follow the NumPy function: limited <<= lambda: np.clip(state.value, 0.0, 1.0). "
                "What a solver finds is one number too: use a StateArray for several.")
        if (type(value) is float and self._lower_bound == -math.inf
                and self._upper_bound == math.inf and not self._keep_feasible):
            return value
        numeric = self._as_numeric(value)
        self._validate_bounds(numeric)
        return numeric

    @property
    def is_numeric(self) -> bool:
        try:
            self._numeric_value
            return True
        except Exception:
            return False

    @property
    def is_derived(self) -> bool:
        return self._expr is not None and not (type(self._expr) is ValueReference and self._expr.loose)

    @property
    def is_assigned(self) -> bool:
        return self._expr is not None or self._value is not None

    @property
    def bounds(self) -> tuple[float, float]:
        return self._lower_bound, self._upper_bound

    @property
    def lower_bound(self) -> float:
        return self._lower_bound

    @property
    def upper_bound(self) -> float:
        return self._upper_bound

    @property
    def has_bounds(self) -> bool:
        return self._lower_bound != -math.inf or self._upper_bound != math.inf

    @property
    def keep_feasible(self) -> bool:
        return self._keep_feasible

    def is_within_bounds(self, value: Any = None) -> bool:
        numeric_value = self._numeric_value if value is None else self._as_numeric(value)
        return self._lower_bound <= numeric_value <= self._upper_bound

    def set_bounds(
        self,
        bounds: tuple[float | None, float | None] | None,
        *,
        keep_feasible: bool | None = None,
    ) -> "State":
        """Update bounds in place and return ``self`` for chaining."""
        if isinstance(self._value, np.ndarray) and (bounds is not None or keep_feasible):
            raise TypeError("Array-valued States do not support scalar bounds.")
        lower, upper = self._normalize_bounds(bounds)
        feasible = self._keep_feasible if keep_feasible is None else bool(keep_feasible)
        if self._value is not None and isinstance(self._value, Real):
            value = float(self._value)
            if math.isnan(value) and (lower != -math.inf or upper != math.inf or feasible):
                raise ValueError(f"State {self._diagnostic_name()} cannot be NaN when bounded.")
            if value < lower or value > upper:
                raise ValueError(f"State {self._diagnostic_name()} value {value} is outside bounds ({lower}, {upper}).")
        self._lower_bound, self._upper_bound = lower, upper
        self._keep_feasible = feasible
        return self

    def _value_string_for_display(self) -> str:
        if self.is_derived:
            try:
                return f"{self.value} <derived>"
            except Exception:
                return "<derived>"

        if self._value is None:
            return "<uninitialized>"

        return str(self._value)

    def __float__(self) -> float:
        return self._numeric_value

    def __index__(self) -> int:
        return int(self.value)

    def __setitem__(self, key: Any, value: Any) -> None:
        if self.is_derived:
            raise AttributeError("Cannot assign to a derived State.")
        current = self.value
        if isinstance(current, np.ndarray):
            current = current.copy()
        current[key] = value
        self.value = current

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        if name in _HIDDEN:
            raise AttributeError(f"State.{name} is for FullFlow itself since 6.0.0{_HIDDEN[name]}. See \"What only "
                                 "the solver calls is out of sight\" in the CHANGELOG.")

        try:
            value = self.value
        except Exception as exc:
            raise AttributeError(name) from exc

        return getattr(value, name)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.value(*args, **kwargs)

    def __array__(self, dtype=None):
        import numpy as np

        return np.asarray(self.value, dtype=dtype)

    def __format__(self, format_spec: str) -> str:
        return format(self._numeric_value, format_spec)

    def __str__(self) -> str:
        value = self._value_string_for_display()
        if self.has_bounds:
            return f"State(label={self._label!r}, code={self._code}, value={value}, bounds={self.bounds})"
        return f"State(label={self._label!r}, code={self._code}, value={value})"

    def __repr__(self) -> str:
        return str(self)

    @staticmethod
    def _coerce(other: Any) -> "State":
        return other if isinstance(other, State) or getattr(type(other), "_fullflow_state_array", False) else State(other)

    def _binary(self, other: Any, op: Callable[[float, float], float]) -> "State":
        other = self._coerce(other)
        return State._derived(binary_expression(op, self, other, State))

    def _rbinary(self, other: Any, op: Callable[[float, float], float]) -> "State":
        other = self._coerce(other)
        return State._derived(binary_expression(op, other, self, State))

    def __add__(self, other: Any) -> "State":
        return self._binary(other, operator.add)

    def __radd__(self, other: Any) -> "State":
        return self._rbinary(other, operator.add)

    def __sub__(self, other: Any) -> "State":
        return self._binary(other, operator.sub)

    def __rsub__(self, other: Any) -> "State":
        return self._rbinary(other, operator.sub)

    def __mul__(self, other: Any) -> "State":
        try:
            return self._binary(other, operator.mul)
        except (TypeError, ValueError):
            if hasattr(other, "__rmul__"):
                return other.__rmul__(self)
            raise

    def __rmul__(self, other: Any) -> "State":
        return self._rbinary(other, operator.mul)

    def __truediv__(self, other: Any) -> "State":
        return self._binary(other, operator.truediv)

    def __rtruediv__(self, other: Any) -> "State":
        return self._rbinary(other, operator.truediv)

    def __matmul__(self, other: Any) -> "State":
        return self._binary(other, np.matmul)

    def __rmatmul__(self, other: Any) -> "State":
        return self._rbinary(other, np.matmul)

    @property
    def T(self) -> "State":
        """Return a live transpose."""
        return State._derived(lambda: np.asarray(self._math_value()).T)

    def dot(self, other: Any) -> "State":
        """Return a live dot product."""
        return self._binary(other, np.dot)

    def cross(self, other: Any) -> "State":
        """Return a live vector cross product."""
        return self._binary(other, np.cross)

    def norm(self, axis=None, keepdims=False) -> "State":
        """Return a live Euclidean or Frobenius norm."""
        return State._derived(
            lambda: np.linalg.norm(self._math_value(), axis=axis, keepdims=keepdims)
        )

    def sum(self, axis=None) -> "State":
        """Return a live sum over the selected axes."""
        return State._derived(lambda: np.sum(self._math_value(), axis=axis))

    def mean(self, axis=None) -> "State":
        """Return a live mean over the selected axes."""
        return State._derived(lambda: np.mean(self._math_value(), axis=axis))

    def at(self, index) -> "State":
        """Return a live selection without exposing mutable source storage."""
        def selected():
            value = self.value[index]
            return value.copy() if isinstance(value, np.ndarray) else value
        result = State._derived(selected)
        try:
            result.value
        except DerivativeError:
            pass
        return result

    def __pow__(self, other: Any) -> "State":
        return self._binary(other, operator.pow)

    def __rpow__(self, other: Any) -> "State":
        return self._rbinary(other, operator.pow)

    def __neg__(self) -> "State":
        return State._derived(lambda: -self._math_value())

    def __abs__(self) -> "State":
        return State._derived(lambda: abs(self._math_value()))

    def _compare(self, other: Any, op: Callable[[float, float], bool]) -> bool:
        return op(self._numeric_value, resolve_numeric(other))

    def __lt__(self, other: Any) -> bool:
        return self._compare(other, lambda a, b: a < b)

    def __le__(self, other: Any) -> bool:
        return self._compare(other, lambda a, b: a <= b)

    def __gt__(self, other: Any) -> bool:
        return self._compare(other, lambda a, b: a > b)

    def __ge__(self, other: Any) -> bool:
        return self._compare(other, lambda a, b: a >= b)

    def _unary(self, func: Callable[[float], float]) -> "State":
        return State._derived(lambda: func(self._numeric_value))

    def sqrt(self) -> "State": return self._unary(math.sqrt)

    def exp(self) -> "State": return self._unary(math.exp)

    def expm1(self) -> "State": return self._unary(math.expm1)

    def log(self) -> "State": return self._unary(math.log)

    def log10(self) -> "State": return self._unary(math.log10)

    def log2(self) -> "State": return self._unary(math.log2)

    def log1p(self) -> "State": return self._unary(math.log1p)

    def sin(self) -> "State": return self._unary(math.sin)

    def cos(self) -> "State": return self._unary(math.cos)

    def tan(self) -> "State": return self._unary(math.tan)

    def asin(self) -> "State": return self._unary(math.asin)

    def acos(self) -> "State": return self._unary(math.acos)

    def atan(self) -> "State": return self._unary(math.atan)

    def sinh(self) -> "State": return self._unary(math.sinh)

    def cosh(self) -> "State": return self._unary(math.cosh)

    def tanh(self) -> "State": return self._unary(math.tanh)

    def asinh(self) -> "State": return self._unary(math.asinh)

    def acosh(self) -> "State": return self._unary(math.acosh)

    def atanh(self) -> "State": return self._unary(math.atanh)

    def degrees(self) -> "State": return self._unary(math.degrees)

    def radians(self) -> "State": return self._unary(math.radians)

    def floor(self) -> "State": return self._unary(math.floor)

    def ceil(self) -> "State": return self._unary(math.ceil)

    def trunc(self) -> "State": return self._unary(math.trunc)

    @staticmethod
    def maximum(a: Any, b: Any) -> "State":
        a = State._coerce(a)
        b = State._coerce(b)
        return State._derived(lambda: max(a._numeric_value, b._numeric_value))

    @staticmethod
    def minimum(a: Any, b: Any) -> "State":
        a = State._coerce(a)
        b = State._coerce(b)
        return State._derived(lambda: min(a._numeric_value, b._numeric_value))

    def clip(self, lower: Any = None, upper: Any = None) -> "State":
        result = self
        if lower is not None:
            result = State.maximum(result, lower)
        if upper is not None:
            result = State.minimum(result, upper)
        return result

    def modf(self) -> tuple["State", "State"]:
        return (
            State._derived(lambda: math.modf(self._numeric_value)[0]),
            State._derived(lambda: math.modf(self._numeric_value)[1]),
        )

    def fmod(self, other: Any) -> "State":
        return self._binary(other, math.fmod)

    def hypot(self, other: Any) -> "State":
        return self._binary(other, math.hypot)

    def copysign(self, other: Any) -> "State":
        return self._binary(other, math.copysign)


def label_state_refs(value: Any, label: str, seen: set[int] | None = None) -> None:
    """Attach a diagnostic label to State objects inside a value/container."""
    if seen is None:
        seen = set()

    value_id = id(value)

    if value_id in seen:
        return

    seen.add(value_id)

    if getattr(type(value), "_fullflow_state_array", False):
        for index in np.ndindex(value.shape):
            suffix = ",".join(map(str, index))
            label_state_refs(value.at(index), f"{label}[{suffix}]", seen)
        return

    if isinstance(value, State):
        value._add_label(label)

        try:
            inner_value = value.value
        except Exception:
            return

        if inner_value is not value:
            label_state_refs(inner_value, label, seen)

        return

    as_state = getattr(type(value), "as_state", None)

    if callable(as_state):
        try:
            state = as_state(value)
        except Exception:
            return

        if state is not value:
            label_state_refs(state, label, seen)

        return

    if isinstance(value, Mapping):
        for key, item in tuple(value.items()):
            label_state_refs(item, f"{label}.{key}", seen)
        return

    if isinstance(value, list):
        for index, item in enumerate(tuple(value)):
            label_state_refs(item, f"{label}[{index}]", seen)
        return

    if isinstance(value, tuple):
        for index, item in enumerate(value):
            label_state_refs(item, f"{label}[{index}]", seen)
        return

    if isinstance(value, (set, frozenset)):
        for item in value:
            label_state_refs(item, f"{label}[]", seen)
        return
