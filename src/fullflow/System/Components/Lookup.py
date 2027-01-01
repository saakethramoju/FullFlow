from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping
import inspect
import math
import operator
from typing import Any, Callable, Generic, TypeVar, TYPE_CHECKING

import numpy as np

from fullflow.Solvers import clock as _clock
from fullflow.System import Component, State
from fullflow.System.State import StateValueOperations as _StateValueOperations, label_state_refs

if TYPE_CHECKING:
    from fullflow.System import Network


T = TypeVar("T")

_UPDATE_ACCEPTS_SOLVE_CACHE: dict[type, bool] = {}
# Whether a kind of result is a Mapping, whose ``update`` changes entries and computes nothing.
_MAPPINGS: dict[type, bool] = {}


def _mapping(obj: Any) -> bool:
    kind = type(obj)
    found = _MAPPINGS.get(kind)
    if found is None:
        found = isinstance(obj, Mapping)
        if len(_MAPPINGS) < 4096:
            _MAPPINGS[kind] = found
    return found


def _updated(obj: Any, update: Callable[..., Any], kwargs: dict[str, Any], lookup: Any) -> Any:
    """``obj`` brought to the inputs ``kwargs`` by its own ``update``, and ``solve`` where it has one."""
    clock = _clock.ACTIVE
    if clock is None:
        return _bring(obj, update, kwargs)
    began = _clock.now()
    try:
        return _bring(obj, update, kwargs)
    finally:
        clock.add(clock.lookup(lookup)[1], _clock.now() - began)


def _bring(obj: Any, update: Callable[..., Any], kwargs: dict[str, Any]) -> Any:
    update_type = type(obj)
    accepts_solve = _UPDATE_ACCEPTS_SOLVE_CACHE.get(update_type)
    if accepts_solve is None:
        try:
            accepts_solve = "solve" in inspect.signature(update).parameters
        except (TypeError, ValueError):
            accepts_solve = False
        _UPDATE_ACCEPTS_SOLVE_CACHE[update_type] = accepts_solve

    if accepts_solve and "solve" not in kwargs:
        kwargs = dict(kwargs, solve=False)

    _release_pins(obj)
    # ``**`` hands the function a dictionary of its own: ``kwargs`` stays as it is.
    update_result = update(**kwargs)

    if update_result is not None:
        obj = update_result

    solve = getattr(obj, "solve", None)

    if callable(solve):
        try:
            solve_result = solve()

            if solve_result is not None:
                obj = solve_result

        except TypeError:
            pass

    return obj

_MISSING = object()
_UNAVAILABLE = object()

_ATOMS = frozenset((float, int, bool, str, bytes, type(None), np.float64))


def _atomic(value: Any) -> bool:
    """True for scalars and plain containers of scalars: no States, Components or objects."""
    kind = type(value)
    if kind in _ATOMS:
        return True
    if kind is list or kind is tuple:
        for item in value:
            if type(item) not in _ATOMS and not _atomic(item):
                return False
        return True
    if kind is dict:
        for key, item in value.items():
            if type(key) not in _ATOMS or (type(item) not in _ATOMS and not _atomic(item)):
                return False
        return True
    return False


def _inert_input(value: Any) -> bool:
    """True when an unresolved input can reference no Lookup."""
    kind = type(value)
    if kind in _ATOMS:
        return True
    if kind is State:
        return value._expr is not None or type(value._value) in _ATOMS
    if kind is list or kind is tuple:
        for item in value:
            if not _inert_input(item):
                return False
        return True
    if kind is dict:
        for key, item in value.items():
            if type(key) not in _ATOMS or not _inert_input(item):
                return False
        return True
    return False


# Sort orders by ``repr`` of all-string key tuples.
_REPR_ORDER: dict[tuple, tuple] = {}


def _repr_sorted_items(value: dict) -> list:
    """``sorted(value.items(), key=lambda item: repr(item[0]))``."""
    keys = tuple(value)
    for key in keys:
        if type(key) is not str:
            return sorted(value.items(), key=lambda item: repr(item[0]))
    order = _REPR_ORDER.get(keys)
    if order is None:
        order = tuple(sorted(keys, key=repr))
        if len(_REPR_ORDER) < 4096:
            _REPR_ORDER[keys] = order
    return [(key, value[key]) for key in order]


def _fingerprint(lookup: Any, value: Any, exact: bool) -> Any:
    """``lookup._fingerprint_value(value)`` for a Lookup that does not override it."""
    kind = type(value)
    if kind is float:
        if exact and value - value == 0.0:
            return value
    elif kind is str:
        return value
    elif kind is dict:
        return tuple((_fingerprint(lookup, key, exact), _fingerprint(lookup, item, exact))
                     for key, item in _repr_sorted_items(value))
    return lookup._fingerprint_value(value)


def _structure(lookup: Any, value: Any, positional: bool, exact: bool) -> Any:
    """``lookup._structure_fingerprint(value, positional)`` for a Lookup that does not override it."""
    kind = type(value)
    if kind is str:
        return value
    if kind is float:
        return _fingerprint(lookup, value, exact) if positional else "<numeric>"
    if kind is dict:
        return tuple((_structure(lookup, key, True, exact), _structure(lookup, item, positional, exact))
                     for key, item in _repr_sorted_items(value))
    return lookup._structure_fingerprint(value, positional=positional)


# Lookup classes whose input resolution and cache keys are Lookup's own.
_PLAIN_INPUT_TYPES: dict[type, bool] = {}
_INPUT_METHODS = ("_resolve_args_kwargs", "_get_input", "_value", "_input_key", "_structure_key",
                  "_fingerprint_value", "_structure_fingerprint", "_is_identity_like")


_COPIES: list = []


def _copies():
    """``fullflow.Solvers.state_copy``, which cannot be imported before this module."""
    if not _COPIES:
        from fullflow.Solvers import state_copy

        _COPIES.append(state_copy)
    return _COPIES[0]


def _release_pins(obj: Any) -> None:
    """Let snapshots that reference ``obj`` copy it before it changes in place."""
    copies = _COPIES[0] if _COPIES else _copies()
    if copies._PINS:
        copies.release_pins(obj)


def _release_owned(lookup: Any, args: list[Any], kwargs: dict[str, Any]) -> None:
    """Let snapshots of ``lookup``'s outputs, and of the objects it receives, copy them
    before its callable runs."""
    copies = _COPIES[0] if _COPIES else _copies()
    if copies._OWNED:
        copies.release_owned(lookup)
    if copies._PINS:
        for value in (*args, *kwargs.values()):
            if type(value) not in _ATOMS:
                copies.release_pins(value)


def _resolve_lookup_value(x: Any) -> Any:
    kind = type(x)
    if kind in _ATOMS:
        return x
    if kind is State:
        return x.value
    if kind is dict:
        return {
            _resolve_lookup_value(k): _resolve_lookup_value(v)
            for k, v in x.items()
        }

    if isinstance(x, State):
        return x.value

    if isinstance(x, LookupAttribute):
        return x.value

    if isinstance(x, Lookup):
        if not x._is_evaluating:
            x.evaluate_states()
        return x.value

    if isinstance(x, tuple):
        return tuple(_resolve_lookup_value(v) for v in x)

    if isinstance(x, list):
        return [_resolve_lookup_value(v) for v in x]

    if isinstance(x, dict):
        return {
            _resolve_lookup_value(k): _resolve_lookup_value(v)
            for k, v in x.items()
        }

    return x


class LookupAttribute(_StateValueOperations):
    """State-like proxy for one input or output attribute of a ``Lookup``."""

    _fullflow_state_like = True
    _fullflow_assignable_state_like = True
    __slots__ = ("lookup", "name", "_live_state")

    def __init__(self, lookup: "Lookup", name: str):
        self.lookup = lookup
        self.name = name
        self._live_state = None

    @property
    def is_input(self) -> bool:
        return self.lookup._input_is_active(self.name)

    @property
    def is_output(self) -> bool:
        return not self.is_input

    @property
    def value(self) -> Any:
        if self.is_input:
            return self.lookup._get_input(self.name)

        return self.lookup._get_output(self.name)

    @value.setter
    def value(self, new_value: Any) -> None:
        # Callable inputs remain assignable through their lookup attributes.
        if self.is_input or self.name in self.lookup.kwargs:
            self.lookup._set_input(self.name, new_value)
            return

        # Priority attributes can become solver inputs after the first evaluation.
        for group in self.lookup.priority:
            if group and self.name == group[0] and self.lookup._accepts_input(self.name):
                self.lookup._set_input(self.name, new_value)
                return

        # Other assignments seed outputs without adding callable inputs.
        self.lookup._set_output_guess(self.name, new_value)

    @property
    def _numeric_value(self) -> float:
        return float(self.value)

    @property
    def is_assigned(self) -> bool:
        if self.is_input:
            return self.lookup._input_is_assigned(self.name)

        return self.lookup._output_is_assigned(self.name)

    @property
    def is_numeric(self) -> bool:
        try:
            float(self.value)
            return True
        except Exception:
            return False

    @property
    def is_derived(self) -> bool:
        """Return True when this attribute is not directly assignable."""
        if self.lookup._input_is_active(self.name):
            current = self.lookup.kwargs.get(self.name, _MISSING)

            if isinstance(current, State):
                return bool(current.is_derived)

            as_state = getattr(type(current), "as_state", None)
            if callable(as_state):
                try:
                    state = as_state(current)
                except Exception:
                    return False
                try:
                    return bool(state.is_derived)
                except Exception:
                    return False

            return False

        for group in self.lookup.priority:
            if group and self.name == group[0] and self.lookup._accepts_input(self.name):
                return False

        return True

    def _constraint_state(self) -> State | None:
        """Return the backing State that should provide solver constraints."""
        if self.name in self.lookup.kwargs:
            current = self.lookup.kwargs[self.name]

            if isinstance(current, State):
                current._add_label(f"{self.lookup.name}:{self.name}")
                return current

        state = self.lookup._output_states.get(self.name)

        if state is not None:
            return state

        return self.lookup._input_fallback_states.get(self.name)

    @property
    def lower_bound(self) -> float:
        state = self._constraint_state()

        if state is None:
            return -math.inf

        return state.lower_bound

    @property
    def upper_bound(self) -> float:
        state = self._constraint_state()

        if state is None:
            return math.inf

        return state.upper_bound

    @property
    def bounds(self) -> tuple[float, float]:
        state = self._constraint_state()

        if state is None:
            return self.lower_bound, self.upper_bound

        return state.bounds

    @property
    def has_bounds(self) -> bool:
        state = self._constraint_state()
        return bool(state is not None and state.has_bounds)

    @property
    def keep_feasible(self) -> bool:
        state = self._constraint_state()
        return bool(state is not None and state.keep_feasible)

    def as_state(self) -> State:
        return self.lookup._attribute_state(self.name)

    @property
    def derivative(self) -> State:
        """Live, read-only time derivative of this attribute."""
        current = self.lookup.kwargs.get(self.name) if self.is_input else None
        if isinstance(current, (State, LookupAttribute)):
            return current.derivative
        if self._live_state is None:
            self._live_state = State._derived(lambda: self.value)
        return self._live_state.derivative

    def set(self, value: Any) -> "LookupAttribute":
        self.value = value
        return self

    _resolve = staticmethod(_resolve_lookup_value)

    def _binary_state(self, other: Any, op: Callable[[Any, Any], Any]) -> State:
        return State._derived(lambda: op(self.value, self._resolve(other)))

    def _rbinary_state(self, other: Any, op: Callable[[Any, Any], Any]) -> State:
        return State._derived(lambda: op(self._resolve(other), self.value))

    def __add__(self, other: Any) -> State:
        return self._binary_state(other, operator.add)

    def __radd__(self, other: Any) -> State:
        return self._rbinary_state(other, operator.add)

    def __sub__(self, other: Any) -> State:
        return self._binary_state(other, operator.sub)

    def __rsub__(self, other: Any) -> State:
        return self._rbinary_state(other, operator.sub)

    def __mul__(self, other: Any) -> State:
        return self._binary_state(other, operator.mul)

    def __rmul__(self, other: Any) -> State:
        return self._rbinary_state(other, operator.mul)

    def __truediv__(self, other: Any) -> State:
        return self._binary_state(other, operator.truediv)

    def __rtruediv__(self, other: Any) -> State:
        return self._rbinary_state(other, operator.truediv)

    def __floordiv__(self, other: Any) -> State:
        return self._binary_state(other, operator.floordiv)

    def __rfloordiv__(self, other: Any) -> State:
        return self._rbinary_state(other, operator.floordiv)

    def __mod__(self, other: Any) -> State:
        return self._binary_state(other, operator.mod)

    def __rmod__(self, other: Any) -> State:
        return self._rbinary_state(other, operator.mod)

    def __pow__(self, other: Any) -> State:
        return self._binary_state(other, operator.pow)

    def __rpow__(self, other: Any) -> State:
        return self._rbinary_state(other, operator.pow)

    def __neg__(self) -> State:
        return State._derived(lambda: -self.value)

    def __pos__(self) -> State:
        return State._derived(lambda: +self.value)

    def __abs__(self) -> State:
        return State._derived(lambda: abs(self.value))

    def __eq__(self, other: Any) -> bool:
        return self.value == self._resolve(other)

    def __ne__(self, other: Any) -> bool:
        return self.value != self._resolve(other)

    def __lt__(self, other: Any) -> bool:
        return self.value < self._resolve(other)

    def __le__(self, other: Any) -> bool:
        return self.value <= self._resolve(other)

    def __gt__(self, other: Any) -> bool:
        return self.value > self._resolve(other)

    def __ge__(self, other: Any) -> bool:
        return self.value >= self._resolve(other)

    def __float__(self) -> float:
        return float(self.value)

    def __format__(self, format_spec: str) -> str:
        return format(self.value, format_spec)

    def __repr__(self) -> str:
        try:
            return repr(self.value)
        except Exception:
            return f"{self.lookup.name}.{self.name}"

    def __str__(self) -> str:
        try:
            return str(self.value)
        except Exception:
            return f"{self.lookup.name}.{self.name}"

    def __setitem__(self, key: Any, value: Any) -> None:
        current = self.value
        if not self.is_input:
            _release_pins(self.lookup.output.value)
        current[key] = value
        self.value = current

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)

        try:
            value = self.value
        except Exception as exc:
            raise AttributeError(name) from exc

        return getattr(value, name)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.value(*args, **kwargs)

    def __array__(self, dtype=None):
        return np.asarray(self.value, dtype=dtype)


# Methods of a Lookup in 5.0.1 that only the solver uses now. A Lookup reads any other name as an
# output, so a script of 5.0.1 that calls one is told so where the output is not there.
_HIDDEN_METHODS = frozenset((
    "TRANSIENT_ONLY", "accepts_input", "active_in_solver", "attribute_state", "build_count", "cache_hits",  # the old name
    "cache_info", "clear_cache", "defer_count", "evaluation_count", "export_attributes", "get_input",  # the old name
    "get_output", "has_input", "initialize_attribute", "initialize_component", "input", "input_fallback_state",  # the old name
    "input_is_active", "input_is_assigned", "input_state", "mark_dirty", "output_is_assigned", "output_state",  # the old name
    "reuse_count", "set_arg", "set_input", "set_output_guess",  # the old name
))


def _not_available(lookup, name):
    """What a Lookup says of an output it cannot give."""
    if name in _HIDDEN_METHODS:
        return (f"{lookup!r}.{name} is no output of its result, and Lookup.{name} is for FullFlow itself since "
                "6.0.0. Give an input as lookup.<input> = value, and read a result as lookup.<output>.value "
                "or lookup.output.value.")
    return (f"{lookup!r}.{name} is not available yet. "
            "Evaluate the lookup first, place it earlier in the network, "
            "return a mapping/object with that output name, "
            "or use outputs=(...) for tuple/list returns.")


class Lookup(Component, Generic[T]):
    """Wrap a Python callable, class, property package, or external model as a FullFlow component.

    Use it to bring in fluid property libraries, existing Python models, or any code
    that is not a FullFlow component, with its inputs and outputs wired to states.
    Objects it returns should only be changed through the Lookup itself."""


    _INTERNAL_ATTRS = {
        "name",
        "network",
        "callable",
        "args",
        "kwargs",
        "output",
        "dirty",
        "evaluate_on_set",
        "strict_inputs",
        "strict_outputs",
        "wrap_errors",
        "evaluate_in_pre_evaluation",
        "defer_until_inputs_available",
        "cache",
        "cache_tol",
        "reuse_existing",
        "memo_size",
        "priority",
        "_memo",
        "_signature",
        "_accepted_keywords",
        "_accepts_var_keyword",
        "_output_states",
        "_declared_output_names",
        "_input_fallback_states",
        "_last_input_key",
        "_last_structure_key",
        "_updated_for",
        "_last_priority",
        "_inactive_priority_inputs",
        "_evaluation_count",
        "_build_count",
        "_reuse_count",
        "_cache_hits",
        "_defer_count",
        "_last_error",
        "_is_evaluating",
        "_attribute_cache",
    }

    def __init__(
        self,
        name: str,
        network: Network,
        callable_: Callable[..., T],
        *args: Any,
        priority: (
            tuple[str, ...]
            | list[tuple[str, ...]]
            | tuple[tuple[str, ...], ...]
            | None
        ) = None,
        outputs: tuple[str, ...] | list[str] | None = None,
        **kwargs: Any,
    ):
        # Internal defaults keep property lookup construction concise.
        output: State | None = None
        evaluate_on_set = False
        strict_inputs = False
        strict_outputs = False
        wrap_errors = False
        evaluate_in_pre_evaluation = True
        defer_until_inputs_available = True
        cache = True
        cache_tol = 0.0
        reuse_existing = True
        memo_size = 1
        output_guesses: dict[str, Any] = {}
        input_guesses: dict[str, Any] = {}
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "network", network)
        object.__setattr__(self, "callable", callable_)
        object.__setattr__(self, "args", tuple(args))
        object.__setattr__(self, "kwargs", dict(kwargs))
        object.__setattr__(self, "priority", self._normalize_priority(priority))

        _output_state = output if output is not None else State()
        _output_state._add_label(f"{name}:output")
        object.__setattr__(self, "output", _output_state)

        for index, arg in enumerate(self.args):
            label_state_refs(arg, f"{self.name}:args[{index}]")

        for key, value in self.kwargs.items():
            label_state_refs(value, f"{self.name}:{key}")


        object.__setattr__(self, "dirty", True)
        object.__setattr__(self, "evaluate_on_set", bool(evaluate_on_set))
        object.__setattr__(self, "strict_inputs", bool(strict_inputs))
        object.__setattr__(self, "strict_outputs", bool(strict_outputs))
        object.__setattr__(self, "wrap_errors", bool(wrap_errors))
        object.__setattr__(self, "evaluate_in_pre_evaluation", bool(evaluate_in_pre_evaluation))
        object.__setattr__(self, "defer_until_inputs_available", bool(defer_until_inputs_available))

        object.__setattr__(self, "cache", bool(cache))
        object.__setattr__(self, "cache_tol", float(cache_tol))
        object.__setattr__(self, "reuse_existing", bool(reuse_existing))
        object.__setattr__(self, "memo_size", max(1, int(memo_size)))
        object.__setattr__(self, "_memo", OrderedDict())

        object.__setattr__(self, "_last_input_key", None)
        object.__setattr__(self, "_last_structure_key", None)
        # Keyword inputs ``_update_again`` left the result at, until an evaluation takes them up.
        object.__setattr__(self, "_updated_for", None)
        object.__setattr__(self, "_last_priority", {})
        object.__setattr__(self, "_inactive_priority_inputs", set())
        object.__setattr__(self, "_evaluation_count", 0)
        object.__setattr__(self, "_build_count", 0)
        object.__setattr__(self, "_reuse_count", 0)
        object.__setattr__(self, "_cache_hits", 0)
        object.__setattr__(self, "_defer_count", 0)
        object.__setattr__(self, "_last_error", None)
        object.__setattr__(self, "_is_evaluating", False)
        object.__setattr__(self, "_attribute_cache", {})

        output_guesses = output_guesses or {}
        input_guesses = input_guesses or {}

        output_states = {}

        for key, value in output_guesses.items():
            key = str(key)
            state = value if isinstance(value, State) else State(value)
            state._add_label(f"{self.name}:{key}")
            output_states[key] = state

        object.__setattr__(self, "_output_states", output_states)
        object.__setattr__(
            self,
            "_declared_output_names",
            tuple(str(name) for name in (outputs or ())),
        )

        input_fallback_states = {}

        for key, value in input_guesses.items():
            key = str(key)
            state = value if isinstance(value, State) else State(value)
            state._add_label(f"{self.name}:{key}")
            input_fallback_states[key] = state

        object.__setattr__(self, "_input_fallback_states", input_fallback_states)

        self._inspect_callable_signature()

        # Do not call Component.setup().
        # Lookup must preserve raw args/kwargs dependency objects.
        self._initialize_component(name, network)

    @property
    def value(self) -> T:
        return self.output.value

    @property
    def obj(self) -> T:
        return self.output.value

    def __call__(self) -> T:
        return self.output.value

    _value = staticmethod(_resolve_lookup_value)

    @staticmethod
    def _is_dynamic_input(x: Any) -> bool:
        if isinstance(x, (State, Lookup, LookupAttribute)):
            return True

        if isinstance(x, tuple):
            return any(Lookup._is_dynamic_input(v) for v in x)

        if isinstance(x, list):
            return any(Lookup._is_dynamic_input(v) for v in x)

        if isinstance(x, dict):
            return any(
                Lookup._is_dynamic_input(k)
                or Lookup._is_dynamic_input(v)
                for k, v in x.items()
            )

        return False

    @staticmethod
    def _normalize_priority(
        priority: (
            tuple[str, ...]
            | list[tuple[str, ...]]
            | tuple[tuple[str, ...], ...]
            | None
        ),
    ) -> tuple[tuple[str, ...], ...]:
        """Normalize priority input selection into tuple-of-tuples form."""
        if priority is None:
            return ()

        if not priority:
            return ()

        # A flat tuple defines one mutually exclusive priority group.
        if all(isinstance(item, str) for item in priority):
            return (tuple(str(item) for item in priority),)

        # Nested tuples define independent priority groups.
        return tuple(
            tuple(str(name) for name in group)
            for group in priority
        )

    def _priority_candidate_value(self, name: str) -> Any:
        """Resolve one candidate from a priority group."""
        if name in self.kwargs:
            return self._get_input(name)

        if not self._accepts_input(name):
            raise AttributeError(
                f"{self.name!r} has no available priority input or output named {name!r}."
            )

        state = self._output_states.get(name)

        if state is not None and state.is_assigned:
            return state.value

        if self.output.is_assigned:
            try:
                return self._read_output(self.output.value, name)
            except Exception:
                pass

        raise AttributeError(
            f"{self.name!r} priority candidate {name!r} is not available yet."
        )

    def _seed_priority_inputs_from_output(self) -> None:
        """Seed preferred priority inputs from the current lookup result."""
        if not self.priority:
            return

        try:
            obj = self.output.value
        except Exception:
            return

        for group in self.priority:
            if not group:
                continue

            preferred = group[0]

            if not self._accepts_input(preferred):
                continue

            try:
                value = self._read_output(obj, preferred)
            except Exception:
                continue

            current = self.kwargs.get(preferred, _MISSING)

            if isinstance(current, State):
                if not current.is_assigned:
                    current.value = value
                continue

            if current is _MISSING:
                state = State(value)
                state._add_label(f"{self.name}:{preferred}")
                self.kwargs[preferred] = state
                continue

            fallback = self._input_fallback_states.get(preferred)

            if fallback is not None and not fallback.is_assigned:
                fallback.value = value

    def _resolve_args_kwargs(self) -> tuple[list[Any], dict[str, Any]]:
        args = [self._value(arg) for arg in self.args]

        if not self.priority:
            kwargs = {
                key: self._get_input(key)
                for key in self.kwargs
            }
            object.__setattr__(self, "_last_priority", {})
            object.__setattr__(self, "_inactive_priority_inputs", set())
            return args, kwargs

        priority_names: set[str] = set()
        selected_inputs: dict[str, Any] = {}
        selected_report: dict[str, str] = {}

        for group_index, group in enumerate(self.priority):
            # Exclude every mutually exclusive name from normal keyword handling.
            group_names = tuple(group)
            priority_names.update(group_names)

            chosen_name = None
            chosen_value = None

            for name in group_names:
                try:
                    chosen_value = self._priority_candidate_value(name)
                except Exception:
                    continue

                chosen_name = name
                break

            if chosen_name is not None:
                selected_inputs[chosen_name] = chosen_value
                selected_report[f"group_{group_index}"] = chosen_name

        kwargs = {
            key: self._get_input(key)
            for key in self.kwargs
            if key not in priority_names
        }
        kwargs.update(selected_inputs)

        inactive_priority_inputs = {
            name
            for name in priority_names
            if name in self.kwargs and name not in selected_inputs
        }

        object.__setattr__(self, "_last_priority", selected_report)
        object.__setattr__(self, "_inactive_priority_inputs", inactive_priority_inputs)

        return args, kwargs

    def _inspect_callable_signature(self) -> None:
        accepted_keywords: set[str] = set()
        accepts_var_keyword = False
        try:
            signature = inspect.signature(self.callable)
        except (TypeError, ValueError):
            signature = None

        if signature is not None:
            for parameter in signature.parameters.values():
                if parameter.kind == parameter.VAR_KEYWORD:
                    accepts_var_keyword = True
                elif parameter.kind in {
                    parameter.POSITIONAL_OR_KEYWORD,
                    parameter.KEYWORD_ONLY,
                }:
                    accepted_keywords.add(parameter.name)

        object.__setattr__(self, "_signature", signature)
        object.__setattr__(self, "_accepted_keywords", accepted_keywords)
        object.__setattr__(self, "_accepts_var_keyword", accepts_var_keyword)

    def _accepts_input(self, name: str) -> bool:
        if name in self.kwargs:
            return True

        return self._accepts_var_keyword or name in self._accepted_keywords

    def _has_input(self, name: str) -> bool:
        return name in self.kwargs

    def _input_is_active(self, name: str) -> bool:
        """Return True when a raw keyword input is currently active."""
        return name in self.kwargs and name not in self._inactive_priority_inputs

    def _input_is_assigned(self, name: str) -> bool:
        if name not in self.kwargs:
            return False

        try:
            self._get_input(name)
            return True
        except Exception:
            return False

    def _get_input(self, name: str) -> Any:
        if name not in self.kwargs:
            raise AttributeError(
                f"{self.name!r} has no callable input named {name!r}."
            )

        try:
            value = self._value(self.kwargs[name])
        except Exception as exc:
            fallback = self._input_fallback_states.get(name)

            if fallback is not None and fallback.is_assigned:
                return fallback.value

            raise ValueError(
                f"{self.name!r}.{name} is not available yet and has no "
                "input fallback / initial guess."
            ) from exc

        fallback = self._input_fallback_states.get(name)

        if fallback is not None:
            try:
                fallback.value = value
            except Exception:
                pass

        return value

    def _set_input(self, name: str, value: Any) -> None:
        if not self._accepts_input(name):
            raise AttributeError(
                f"{self.name!r} cannot accept {name!r} as an input for "
                f"{getattr(self.callable, '__name__', repr(self.callable))}."
            )

        current = self.kwargs.get(name, _MISSING)

        old_value_available = False
        old_value = None

        if current is not _MISSING:
            try:
                old_value = self._get_input(name)
                old_value_available = True
            except Exception:
                pass

        old_storage_key = self._storage_key(current)
        old_value_key = self._safe_resolved_key(current)

        new_is_dynamic = self._is_dynamic_input(value)

        if new_is_dynamic and old_value_available:
            fallback = self._input_fallback_states.get(name)

            if fallback is None:
                fallback = State(old_value)
                fallback._add_label(f"{self.name}:{name}")
                self._input_fallback_states[name] = fallback
            else:
                try:
                    fallback.value = old_value
                except Exception:
                    pass

        elif not new_is_dynamic:
            fallback = self._input_fallback_states.get(name)

            if fallback is not None:
                try:
                    fallback.value = value
                except Exception:
                    pass

        if (
            current is not _MISSING
            and isinstance(current, State)
            and not new_is_dynamic
        ):
            current.value = value
        elif (
            current is _MISSING
            and not new_is_dynamic
            and name in self._output_states
        ):
            # Preserve constraints when an output guess becomes a solver input.
            state = self._output_states[name]
            state.value = value
            self.kwargs[name] = state
        else:
            self.kwargs[name] = value

        new_storage_key = self._storage_key(self.kwargs.get(name, _MISSING))
        new_value_key = self._safe_resolved_key(self.kwargs.get(name, _MISSING))

        changed = (
            old_storage_key != new_storage_key
            or old_value_key != new_value_key
        )

        label_state_refs(self.kwargs.get(name, _MISSING), f"{self.name}:{name}")

        if changed:
            self.dirty = True

        if changed and self.evaluate_on_set:
            self.evaluate_states()

    def update(self, **kwargs: Any) -> "Lookup[T]":
        for name, value in kwargs.items():
            self._set_input(name, value)

        return self

    def _attribute_for(self, name: str) -> LookupAttribute:
        attribute = self._attribute_cache.get(name)
        if attribute is None:
            attribute = LookupAttribute(self, name)
            self._attribute_cache[name] = attribute
        return attribute

    def _attribute_state(self, name: str) -> State:
        """Return a ``State`` view of a lookup input or output."""
        for group in self.priority:
            if name not in group:
                continue

            if name == group[0] and self._accepts_input(name):
                return self._input_state(name)

            state = self._output_states.get(name)

            if state is not None:
                state._add_label(f"{self.name}:{name}")
                return state

            state = State._derived(lambda: self._attribute_for(name).value)
            state._add_label(f"{self.name}:{name}")
            return state

        if self._input_is_active(name):
            return self._input_state(name)

        state = self._output_states.get(name)

        if state is not None:
            state._add_label(f"{self.name}:{name}")
            return state

        state = State._derived(lambda: self._get_output(name))
        state._add_label(f"{self.name}:{name}")
        return state

    def _input_state(self, name: str, default: Any = None) -> State:
        if self._has_input(name):
            current = self.kwargs[name]

            if isinstance(current, State):
                current._add_label(f"{self.name}:{name}")
                return current

            # Keep state-like inputs linked instead of taking a numeric snapshot.
            as_state = getattr(type(current), "as_state", None)

            if callable(as_state):
                state = as_state(current)
                label_state_refs(state, f"{self.name}:{name}")
                self.kwargs[name] = state
                self.dirty = True
                return state

            try:
                state = State(self._get_input(name))
            except Exception:
                state = State() if default is None else State(default)

            state._add_label(f"{self.name}:{name}")
            self.kwargs[name] = state
            self.dirty = True
            return state

        if not self._accepts_input(name):
            raise AttributeError(f"{self.name!r} cannot accept {name!r} as an input.")

        if default is None:
            try:
                default = self._get_output(name)
            except Exception:
                pass

        state = State() if default is None else State(default)
        state._add_label(f"{self.name}:{name}")
        self.kwargs[name] = state
        self.dirty = True
        return state

    def _output_state(self, name: str, default: Any = _MISSING) -> State:
        # Internal fallback for ordered tuple and list outputs.
        if name not in self._output_states:
            if default is _MISSING:
                self._output_states[name] = State()
            else:
                self._output_states[name] = State(default)

        self._output_states[name]._add_label(f"{self.name}:{name}")
        return self._output_states[name]

    def _set_output_guess(self, name: str, value: Any) -> None:
        if isinstance(value, State):
            value._add_label(f"{self.name}:{name}")
            self._output_states[name] = value
            return

        self._output_state(name).value = value

    def _sequence_output_names(self) -> tuple[str, ...]:
        """Return the declared output order used for tuple/list results."""
        names: list[str] = []

        for name in self._declared_output_names:
            if name not in names:
                names.append(name)

        for name in self._output_states.keys():
            if name not in names:
                names.append(name)

        return tuple(names)

    def _read_output(self, obj: Any, name: str) -> Any:
        """``_extract_output_value``, timed as the package's own where a clock runs: it may work the output out."""
        clock = _clock.ACTIVE
        if clock is None:
            return self._extract_output_value(obj, name)
        began = _clock.now()
        try:
            return self._extract_output_value(obj, name)
        finally:
            clock.add(clock.lookup(self)[1], _clock.now() - began)

    def _extract_output_value(self, obj: Any, name: str) -> Any:
        """Read one named output from any common callable return type."""
        try:
            return getattr(obj, name)
        except Exception:
            pass

        if isinstance(obj, Mapping):
            try:
                return obj[name]
            except Exception:
                pass

        try:
            return obj[name]
        except Exception:
            pass

        if isinstance(obj, (tuple, list)):
            names = self._sequence_output_names()

            if name in names:
                index = names.index(name)

                if index < len(obj):
                    return obj[index]

        sequence_names = self._sequence_output_names()

        if len(sequence_names) == 1 and name == sequence_names[0]:
            return obj

        if name in {"value", "result", "output"}:
            return obj

        raise AttributeError(name)

    def _output_is_assigned(self, name: str) -> bool:
        try:
            obj = self.output.value
            self._read_output(obj, name)
            return True
        except Exception:
            pass

        state = self._output_states.get(name)
        return bool(state is not None and state.is_assigned)

    def _get_output(self, name: str) -> Any:
        if not self._is_evaluating:
            self.evaluate_states()
        try:
            obj = self.output.value
            value = self._read_output(obj, name)
        except Exception as exc:
            state = self._output_states.get(name)

            if state is not None and state.is_assigned:
                return state.value

            if not self._is_evaluating:
                try:
                    self.evaluate_states()
                    obj = self.output.value
                    value = self._read_output(obj, name)
                except Exception as eval_exc:
                    self._last_error = eval_exc
                    raise ValueError(_not_available(self.name, name)) from eval_exc
            else:
                raise ValueError(_not_available(self.name, name)) from exc

        if name in self._output_states:
            try:
                self._output_states[name].value = value
            except Exception:
                pass

        return value

    def state(self, name: str, default: Any = _MISSING) -> State:
        if default is not _MISSING and not self._accepts_input(name):
            self._output_state(name, default)

        return self._attribute_state(name)

    def _input_key(self, args: list[Any], kwargs: dict[str, Any]) -> Any:
        if _inert_input(self.args) and _inert_input(self.kwargs):
            return (
                (),
                tuple(self._fingerprint_value(arg) for arg in args),
                tuple(
                    (key, self._fingerprint_value(value))
                    for key, value in sorted(kwargs.items())
                ),
            )
        dependencies = []
        seen = set()

        def visit(value):
            if id(value) in seen:
                return
            seen.add(id(value))
            if isinstance(value, LookupAttribute):
                value = value.lookup
            if isinstance(value, Lookup):
                dependencies.append((id(value), value._evaluation_count))
            elif isinstance(value, State) and value._expr is None:
                visit(value._value)
            elif isinstance(value, dict):
                for item in value.values():
                    visit(item)
            elif isinstance(value, (list, tuple)):
                for item in value:
                    visit(item)

        visit(self.args)
        visit(self.kwargs)
        return (
            tuple(dependencies),
            tuple(self._fingerprint_value(arg) for arg in args),
            tuple(
                (key, self._fingerprint_value(value))
                for key, value in sorted(kwargs.items())
            ),
        )

    def _structure_key(self, args: list[Any], kwargs: dict[str, Any]) -> Any:
        return (
            getattr(self.callable, "__module__", None),
            getattr(self.callable, "__qualname__", repr(self.callable)),
            tuple(self._structure_fingerprint(arg, positional=True) for arg in args),
            tuple(
                (key, self._structure_fingerprint(value, positional=False))
                for key, value in sorted(kwargs.items())
                if self._is_identity_like(value)
            ),
        )

    def _safe_resolved_key(self, value: Any) -> Any:
        if value is _MISSING:
            return _MISSING

        try:
            resolved = self._value(value)
        except Exception:
            return _UNAVAILABLE

        return self._fingerprint_value(resolved)

    def _storage_key(self, value: Any) -> Any:
        if value is _MISSING:
            return _MISSING

        if isinstance(value, State):
            return ("State", id(value))

        if isinstance(value, Lookup):
            return ("Lookup", id(value))

        if isinstance(value, LookupAttribute):
            return ("LookupAttribute", id(value.lookup), value.name)

        if isinstance(value, tuple):
            return ("tuple", tuple(self._storage_key(v) for v in value))

        if isinstance(value, list):
            return ("list", tuple(self._storage_key(v) for v in value))

        if isinstance(value, dict):
            return (
                "dict",
                tuple(
                    (self._storage_key(k), self._storage_key(v))
                    for k, v in sorted(value.items(), key=lambda item: repr(item[0]))
                ),
            )

        return ("plain", type(value).__name__)

    def _fingerprint_value(self, value: Any) -> Any:
        kind = type(value)
        if kind is float:
            if value - value == 0.0 and self.cache_tol <= 0.0:
                return value
        elif kind is str:
            return value
        if value is None:
            return None

        if isinstance(value, (str, bytes, bool)):
            return value

        if isinstance(value, (int, float, np.number)):
            v = float(value)

            if math.isnan(v):
                return ("nan",)

            if math.isinf(v):
                return ("inf", 1 if v > 0.0 else -1)

            if self.cache_tol > 0.0:
                return round(v / self.cache_tol)

            return v

        if isinstance(value, tuple):
            return tuple(self._fingerprint_value(v) for v in value)

        if isinstance(value, list):
            return tuple(self._fingerprint_value(v) for v in value)

        if isinstance(value, dict):
            return tuple(
                (self._fingerprint_value(k), self._fingerprint_value(v))
                for k, v in sorted(value.items(), key=lambda item: repr(item[0]))
            )

        if isinstance(value, np.ndarray):
            return (
                "ndarray",
                value.shape,
                str(value.dtype),
                value.tobytes(),
            )

        if hasattr(value, "cache_key") and callable(value.cache_key):
            try:
                return ("cache_key", value.cache_key())
            except Exception:
                pass

        try:
            hash(value)
        except Exception:
            return ("object", type(value).__name__, id(value))

        if hasattr(value, "__dict__"):
            return ("object", type(value).__name__, id(value))

        return ("hashable", type(value).__name__, value)

    def _is_identity_like(self, value: Any) -> bool:
        if isinstance(value, (int, float, np.number)):
            return False

        return True

    def _structure_fingerprint(self, value: Any, positional: bool) -> Any:
        kind = type(value)
        if kind is str:
            return value
        if kind is float:
            return self._fingerprint_value(value) if positional else "<numeric>"
        if value is None:
            return None

        if isinstance(value, (str, bytes, bool)):
            return value

        if isinstance(value, (int, float, np.number)):
            if positional:
                return self._fingerprint_value(value)
            return "<numeric>"

        if isinstance(value, tuple):
            return tuple(
                self._structure_fingerprint(v, positional=positional)
                for v in value
            )

        if isinstance(value, list):
            return tuple(
                self._structure_fingerprint(v, positional=positional)
                for v in value
            )

        if isinstance(value, dict):
            return tuple(
                (
                    self._structure_fingerprint(k, positional=True),
                    self._structure_fingerprint(v, positional=positional),
                )
                for k, v in sorted(value.items(), key=lambda item: repr(item[0]))
            )

        return ("object", type(value).__name__, id(value))

    def _update_again(self, kwargs: dict[str, Any]) -> bool:
        """Update the result in place for new keyword inputs; False when it cannot be.

        For a caller that knows two things already: these inputs are not the
        last ones, and the positional inputs are what the result was built for.
        Keys and the memo are not worked out; they are marked as out of date,
        so the next ordinary evaluation updates the result once more.
        """
        if not self.reuse_existing or self._last_structure_key is None or self._output_states \
                or self.priority or self._input_fallback_states:
            return False
        output = self.output
        if not output.is_assigned:
            return False
        obj = output.value
        update = getattr(obj, "update", None)
        if update is None or not callable(update) or _mapping(obj):
            # A result with nothing to update comes from the function each time.
            return False
        _release_owned(self, (), kwargs)
        try:
            result = _updated(obj, update, kwargs, self)
        except Exception:
            # The ordinary route decides what an update that fails means.
            return False
        if result is not obj:
            output.value = result
        own = self.__dict__
        own["_last_input_key"] = None
        if own["_memo"]:
            own["_memo"].clear()
        own["dirty"] = True
        # What the result now holds, for an ordinary evaluation of the same inputs.
        own["_updated_for"] = kwargs
        own["_reuse_count"] += 1
        own["_evaluation_count"] += 1
        own["_last_error"] = None
        return True

    def _result_put_back(self) -> None:
        """A restore gave the result back as earlier inputs left it: the inputs are compared again.

        What is kept for each input stays valid, so the next evaluation finds it there.
        """
        object.__setattr__(self, "_last_input_key", None)
        object.__setattr__(self, "_updated_for", None)

    def _result_moved(self) -> None:
        """The result holds what other inputs gave it: update it at the next evaluation.

        The structure it was built for is kept, so it is updated, not built again.
        """
        self._last_input_key = None
        self._memo.clear()
        self.dirty = True
        object.__setattr__(self, "_updated_for", None)

    def _cache_info(self) -> dict[str, Any]:
        """Return diagnostic information about lookup or runtime-cache activity."""
        return {
            "name": self.name,
            "callable": getattr(self.callable, "__name__", repr(self.callable)),
            "cache": self.cache,
            "reuse_existing": self.reuse_existing,
            "memo_size": self.memo_size,
            "priority": self.priority,
            "last_priority": self._last_priority,
            "inactive_priority_inputs": tuple(sorted(self._inactive_priority_inputs)),
            "memo_entries": len(self._memo),
            "dirty": self.dirty,
            "evaluation_count": self._evaluation_count,
            "build_count": self._build_count,
            "reuse_count": self._reuse_count,
            "cache_hits": self._cache_hits,
            "defer_count": self._defer_count,
            "last_error": None if self._last_error is None else repr(self._last_error),
        }

    def _memo_key(self, structure_key: Any, input_key: Any) -> Any:
        return structure_key, input_key

    def _get_memoized(self, structure_key: Any, input_key: Any) -> Any:
        key = self._memo_key(structure_key, input_key)
        try:
            result = self._memo.pop(key)
        except KeyError:
            return _MISSING
        self._memo[key] = result
        return result

    def _remember_result(self, structure_key: Any, input_key: Any, result: Any) -> None:
        if not self.cache:
            return
        key = self._memo_key(structure_key, input_key)
        self._memo[key] = result
        while len(self._memo) > self.memo_size:
            self._memo.popitem(last=False)

    def pre_evaluation(self) -> None:
        """Run pre-residual bookkeeping before component evaluation."""
        if self.evaluate_in_pre_evaluation:
            self.evaluate_states()

    def evaluate_states(self) -> None:
        clock = _clock.ACTIVE
        if clock is None or self._is_evaluating:
            return self._evaluate_states()
        clock.enter(clock.lookup(self)[0])
        try:
            return self._evaluate_states()
        finally:
            clock.leave()

    def _evaluate_states(self) -> None:
        if self._is_evaluating:
            return

        object.__setattr__(self, "_is_evaluating", True)

        try:
            try:
                plain = self._plain_inputs()
                if plain:
                    args, kwargs = self._resolve_plain()
                else:
                    args, kwargs = self._resolve_args_kwargs()
            except Exception as exc:
                self._last_error = exc

                if self.defer_until_inputs_available:
                    self._defer_count += 1
                    self.dirty = True
                    return

                raise

            self._evaluate_resolved(plain, args, kwargs)
        finally:
            object.__setattr__(self, "_is_evaluating", False)

    def _evaluate_resolved(self, plain: bool, args: list[Any], kwargs: dict[str, Any]) -> None:
        """Set the output for inputs that are already resolved."""
        if plain:
            component_input, input_key, structure_key = self._plain_keys(args, kwargs)
        else:
            component_input = not (_atomic(args) and _atomic(kwargs)) and (
                next(Component._component_references((args, kwargs)), None) is not None)
            input_key = self._input_key(args, kwargs)
            structure_key = self._structure_key(args, kwargs)

        updated_for = self._updated_for
        if updated_for is not None:
            object.__setattr__(self, "_updated_for", None)
            if (plain and not component_input and updated_for == kwargs
                    and structure_key == self._last_structure_key and self.output.is_assigned):
                # ``_update_again`` left the result at these very inputs: only the keys are missing.
                self._last_input_key = input_key
                self._last_error = None
                self._refresh_output_states()
                self._seed_priority_inputs_from_output()
                self.dirty = False
                return

        if (
            self.cache
            and not component_input
            and not self.dirty
            and self.output.is_assigned
            and input_key == self._last_input_key
            and structure_key == self._last_structure_key
        ):
            self._cache_hits += 1
            self._refresh_output_states()
            self._seed_priority_inputs_from_output()
            return

        if self.cache and not component_input:
            memoized_result = self._get_memoized(structure_key, input_key)
            if memoized_result is not _MISSING:
                self.output.value = memoized_result
                self._last_input_key = input_key
                self._last_structure_key = structure_key
                self._cache_hits += 1
                self._last_error = None
                self._refresh_output_states()
                self._seed_priority_inputs_from_output()
                self.dirty = False
                return

        _release_owned(self, args, kwargs)
        can_reuse = (
            self.reuse_existing
            and self.output.is_assigned
            and structure_key == self._last_structure_key
        )

        if can_reuse:
            try:
                result = self._update_existing_output(args, kwargs)
                self._reuse_count += 1
            except NotImplementedError:
                result = self._call_new(args, kwargs)
                self._build_count += 1
            except Exception:
                result = self._call_new(args, kwargs)
                self._build_count += 1
        else:
            result = self._call_new(args, kwargs)
            self._build_count += 1

        self.output.value = result
        if not component_input:
            self._remember_result(structure_key, input_key, result)
        self._last_input_key = input_key
        self._last_structure_key = structure_key
        self._evaluation_count += 1
        self._last_error = None
        self._refresh_output_states()
        self._seed_priority_inputs_from_output()
        self.dirty = False

    def _plain_inputs(self) -> bool:
        """True when inputs resolve without priority groups or input fallbacks."""
        if self.priority or self._input_fallback_states:
            return False
        cls = type(self)
        plain = _PLAIN_INPUT_TYPES.get(cls)
        if plain is None:
            plain = _PLAIN_INPUT_TYPES[cls] = all(
                getattr(cls, name) is getattr(Lookup, name) for name in _INPUT_METHODS)
        return plain

    def _resolve_plain(self) -> tuple[list[Any], dict[str, Any]]:
        """Resolve inputs exactly as :meth:`_resolve_args_kwargs` does without priority."""
        atoms = _ATOMS
        args = []
        for raw in self.args:
            kind = type(raw)
            if kind in atoms:
                args.append(raw)
            elif kind is State:
                args.append(raw.value)
            else:
                args.append(_resolve_lookup_value(raw))

        kwargs = {}
        for name, raw in self.kwargs.items():
            kind = type(raw)
            if kind in atoms:
                kwargs[name] = raw
                continue
            try:
                kwargs[name] = raw.value if kind is State else _resolve_lookup_value(raw)
            except Exception as exc:
                raise ValueError(
                    f"{self.name!r}.{name} is not available yet and has no "
                    "input fallback / initial guess."
                ) from exc

        if self._last_priority:
            object.__setattr__(self, "_last_priority", {})
        if self._inactive_priority_inputs:
            object.__setattr__(self, "_inactive_priority_inputs", set())
        return args, kwargs

    def _settled_inputs(self) -> tuple[tuple[str, ...], tuple[str, ...]] | None:
        """The names of the keyword inputs that :meth:`_resolve_args_kwargs` passes on, where they stay the same.

        Of each priority group the first input with a value is chosen. Once
        that is one the Lookup was given, or was seeded with, it stays that.
        The second tuple names those whose fallback is given their number at
        each evaluation, as :meth:`_get_input` does. None while an input is still
        read from the Lookup's own result, or has only its fallback.
        """
        if any(getattr(type(self), name) is not getattr(Lookup, name) for name in _INPUT_METHODS):
            return None
        grouped, chosen = set(), []
        for group in self.priority:
            grouped.update(group)
            for name in group:
                try:
                    self._priority_candidate_value(name)
                except Exception:   # noqa: BLE001 - this one has no value: the next of the group is asked
                    if name in self.kwargs:
                        # Python chooses it as soon as somebody gives it one.
                        return None
                    continue
                given = self.kwargs.get(name)
                if type(given) is not State or not given.is_assigned:
                    return None
                chosen.append(name)
                break
        if {name for name in grouped if name in self.kwargs and name not in chosen} \
                != set(self._inactive_priority_inputs):
            return None
        names = tuple(name for name in self.kwargs if name not in grouped) + tuple(dict.fromkeys(chosen))
        followed = []
        for name in names:
            fallback = self._input_fallback_states.get(name)
            if fallback is None or type(self.kwargs[name]) in _ATOMS:
                continue
            try:
                value = self._value(self.kwargs[name])
            except Exception:   # noqa: BLE001 - Python takes the fallback
                return None
            if isinstance(value, (int, float, np.number)):
                if type(value) is not float or type(fallback._value) is not float:
                    return None
                followed.append(name)
        return names, tuple(followed)

    def _plain_keys(self, args: list[Any], kwargs: dict[str, Any]) -> tuple[bool, Any, Any]:
        """Return the component-input flag, :meth:`_input_key` and :meth:`_structure_key`."""
        atoms = _ATOMS
        component_input = False
        for value in args:
            if type(value) not in atoms:
                component_input = True
                break
        else:
            for value in kwargs.values():
                if type(value) not in atoms:
                    component_input = True
                    break
        if component_input:
            component_input = not (_atomic(args) and _atomic(kwargs)) and (
                next(Component._component_references((args, kwargs)), None) is not None)

        raw_kwargs = self.kwargs
        inert = True
        for raw in (*self.args, *raw_kwargs.values()):
            kind = type(raw)
            if kind in atoms:
                continue
            if kind is State:
                if raw._expr is None and type(raw._value) not in atoms:
                    inert = False
                    break
            elif not _inert_input(raw):
                inert = False
                break
        if inert:
            for name in raw_kwargs:
                if type(name) not in atoms:
                    inert = False
                    break

        names = sorted(kwargs)
        exact = self.cache_tol <= 0.0
        if inert:
            values = []
            for value in args:
                kind = type(value)
                if (kind is float and exact and value - value == 0.0) or kind is str:
                    values.append(value)
                else:
                    values.append(_fingerprint(self, value, exact))
            items = []
            for name in names:
                value = kwargs[name]
                kind = type(value)
                if (kind is float and exact and value - value == 0.0) or kind is str:
                    items.append((name, value))
                else:
                    items.append((name, _fingerprint(self, value, exact)))
            input_key = ((), tuple(values), tuple(items))
        else:
            input_key = self._input_key(args, kwargs)

        positional = []
        for value in args:
            kind = type(value)
            if kind is str or (kind is float and exact and value - value == 0.0):
                positional.append(value)
            else:
                positional.append(_structure(self, value, True, exact))
        identity = []
        for name in names:
            value = kwargs[name]
            kind = type(value)
            if kind is float:
                continue
            if kind is str:
                identity.append((name, value))
            elif self._is_identity_like(value):
                identity.append((name, _structure(self, value, False, exact)))
        function = self.callable
        qualname = getattr(function, "__qualname__", _MISSING)
        if qualname is _MISSING:
            qualname = repr(function)
        structure_key = (getattr(function, "__module__", None), qualname, tuple(positional), tuple(identity))
        return component_input, input_key, structure_key

    def _call_new(self, args: list[Any], kwargs: dict[str, Any]) -> Any:
        clock = _clock.ACTIVE
        if clock is None:
            return self._called(args, kwargs)
        began = _clock.now()
        try:
            return self._called(args, kwargs)
        finally:
            clock.add(clock.lookup(self)[1], _clock.now() - began)

    def _called(self, args: list[Any], kwargs: dict[str, Any]) -> Any:
        if self.wrap_errors:
            try:
                return self.callable(*args, **kwargs)
            except Exception as exc:
                self._last_error = exc
                callable_name = getattr(self.callable, "__name__", repr(self.callable))
                raise RuntimeError(
                    f"{self.name}: failed to evaluate {callable_name}."
                ) from exc

        return self.callable(*args, **kwargs)

    def _update_existing_output(self, args: list[Any], kwargs: dict[str, Any]) -> Any:
        obj = self.output.value

        # Mapping.update modifies entries; it does not recompute a physical model.
        if _mapping(obj):
            raise NotImplementedError

        update = getattr(obj, "update", None)

        if update is None or not callable(update):
            raise NotImplementedError

        return _updated(obj, update, kwargs, self)

    def _refresh_output_states(self) -> None:
        if not self._output_states:
            return

        try:
            obj = self.output.value
        except Exception:
            return

        for name, state in self._output_states.items():
            try:
                state.value = self._read_output(obj, name)
            except Exception:
                pass

    def __getattr__(self, name: str) -> LookupAttribute:
        if name.startswith("_") or name == "as_state":
            raise AttributeError(name)

        attribute = self._attribute_cache.get(name)
        if attribute is None:
            attribute = LookupAttribute(self, name)
            self._attribute_cache[name] = attribute
        return attribute

    def __setattr__(self, name: str, value: Any) -> None:
        if (
            name in self._INTERNAL_ATTRS
            or name.startswith("_")
            or "kwargs" not in self.__dict__
        ):
            object.__setattr__(self, name, value)
            return

        if name in self.kwargs or self._accepts_input(name):
            self._set_input(name, value)
            return

        if self.strict_inputs:
            raise AttributeError(
                f"{self.name!r} has no input named {name!r}. "
                "Use strict_inputs=False or return a mapping/object with "
                "that output name."
            )

        self._set_output_guess(name, value)

    def __dir__(self) -> list[str]:
        names = set(super().__dir__())
        names.update(self.kwargs.keys())
        names.update(self._output_states.keys())
        names.update(self._declared_output_names)
        names.update(self._input_fallback_states.keys())

        try:
            output_value = self.output.value
            names.update(dir(output_value))

            if isinstance(output_value, Mapping):
                names.update(str(key) for key in output_value.keys())

        except Exception:
            pass

        try:
            names.update(dir(self.callable))
        except Exception:
            pass

        return sorted(names)

    @property
    def wrapped_signature(self):
        return self._signature

    @property
    def wrapped_doc(self) -> str | None:
        return inspect.getdoc(self.callable)

    def help(self) -> None:
        """Print or display help for the wrapped callable or component object."""
        callable_name = getattr(self.callable, "__name__", repr(self.callable))
        print(f"{self.name}: {callable_name}")

        if self._signature is not None:
            print(self._signature)

        doc = inspect.getdoc(self.callable)
        if doc:
            print()
            print(doc)

    def _printed_attributes(self) -> dict[str, Any]:
        """What it calls, what it calls it with, and what comes out."""
        printed: dict[str, Any] = {"function": self.callable}
        for index, value in enumerate(self.args):
            printed[f"input {index + 1}"] = value
        printed.update(self.kwargs)
        names = tuple(self._declared_output_names) or tuple(self._output_states)
        for name in names:
            printed.setdefault(name, LookupAttribute(self, name))
        if not names:
            printed.setdefault("output", State._derived(self._whole_output))
        return printed

    def _whole_output(self) -> Any:
        if not self._is_evaluating:
            self.evaluate_states()
        return self.output.value

    @property
    def ignored_export_attributes(self) -> set[str]:
        return super().ignored_export_attributes | {
            "callable",
            "args",
            "kwargs",
            "output",
            "dirty",
            "evaluate_on_set",
            "strict_inputs",
            "strict_outputs",
            "wrap_errors",
            "evaluate_in_pre_evaluation",
            "defer_until_inputs_available",
            "cache",
            "cache_tol",
            "reuse_existing",
            "memo_size",
            "priority",
            "_memo",
            "_signature",
            "_accepted_keywords",
            "_accepts_var_keyword",
            "_output_states",
            "_declared_output_names",
            "_input_fallback_states",
            "_last_input_key",
            "_last_structure_key",
            "_updated_for",
        "_updated_for",
            "_last_priority",
            "_inactive_priority_inputs",
            "_evaluation_count",
            "_build_count",
            "_reuse_count",
            "_cache_hits",
            "_defer_count",
            "_last_error",
            "_attribute_cache",
        }

    def __repr__(self) -> str:
        try:
            value_repr = repr(self.output.value)
        except Exception:
            value_repr = "<unevaluated>"

        callable_name = getattr(self.callable, "__name__", repr(self.callable))

        return (
            f"{self.__class__.__name__}("
            f"name={self.name!r}, "
            f"callable={callable_name}, "
            f"dirty={self.dirty}, "
            f"evals={self._evaluation_count}, "
            f"builds={self._build_count}, "
            f"reuses={self._reuse_count}, "
            f"cache_hits={self._cache_hits}, "
            f"value={value_repr})"
        )

# Alternative public names.
CallableLookup = Lookup
CallableLookupAttribute = LookupAttribute

__all__ = [
    "Lookup",
    "LookupAttribute",
    "CallableLookup",
    "CallableLookupAttribute",
]
