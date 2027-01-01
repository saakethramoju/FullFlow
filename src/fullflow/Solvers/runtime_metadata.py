"""Network metadata shared by the steady-state and transient solvers."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Mapping
from typing import Any

import numpy as np

from fullflow.Exceptions import SensorDataStop
from fullflow.System.State import State, is_state_like
from fullflow.System.StateArray import StateArray
from .equations import component_balances


# What a cache keeps about compiled code. The code holds memory of this process, so a copy of
# a cache, as a copy of its network makes one, starts without it and makes its own when it pays.
_COMPILED = ("_compiled_transient", "_compiled_reason", "_compiled_rebuilds", "_checked_compiled",
             "_plain_steps", "_plain_steps_reason", "_lanes", "_early_steps", "_varying_states",
             "_varying_attributes", "_entries_checked", "_unfit_entries", "_unfit_solve", "_changes",
             "_asked_again", "_engine_others", "_owns_copies", "_set_aside", "_widened", "_no_slot")


# What holds no reference to another object of the network.
_PLAIN_LINKS = frozenset((float, int, bool, str, bytes, type(None), np.float64, np.bool_, np.int64))


class RuntimeMetadata:
    """Shared network metadata and sensor balance handling."""

    def _links(self) -> tuple:
        """Which objects every component, balance and State holds, by identity.

        Numbers and text are left out: they change no reference. Two equal
        results mean that walking the network finds the same States and
        Components as before. It looks wherever the walks it stands for look:
        into a State of any class, into whatever is made from a dictionary, a
        list, a tuple or a set, and as deep as they go.
        """
        tokens = []
        add = tokens.append
        seen = set()
        plain = _PLAIN_LINKS

        def state(value):
            add(id(value))
            if id(value) in seen:
                return
            seen.add(id(value))
            expression = getattr(value, "_expr", None)
            if expression is not None:
                add(id(expression))
            else:
                held = getattr(value, "_value", None)
                if type(held) not in plain:
                    walk(held)

        def walk(value):
            kind = type(value)
            if kind in plain:
                return
            if kind is State:
                state(value)
            elif kind is dict:
                if id(value) in seen:
                    add(id(value))
                    return
                seen.add(id(value))
                add(len(value))
                for key, item in value.items():
                    walk(key)
                    walk(item)
            elif kind is list or kind is tuple or kind is set or kind is frozenset:
                if kind is list or kind is set:
                    if id(value) in seen:
                        add(id(value))
                        return
                    seen.add(id(value))
                add(len(value))
                for item in value:
                    walk(item)
            elif kind is np.ndarray:
                if value.dtype.hasobject:
                    for item in value.flat:
                        walk(item)
            elif isinstance(value, StateArray):
                add(id(value))
                for member in value._members.flat:
                    walk(member)
            elif is_state_like(value):
                state(value)
            elif isinstance(value, (Mapping, list, tuple, set, frozenset, deque)):
                # A kind made from a dictionary, a list, a tuple or a set: which kind it is, and what it holds.
                add(id(kind))
                if id(value) in seen:
                    add(id(value))
                    return
                seen.add(id(value))
                add(len(value))
                if isinstance(value, Mapping):
                    for key, item in tuple(value.items()):
                        walk(key)
                        walk(item)
                else:
                    for item in tuple(value):
                        walk(item)
            else:
                add(id(value))

        network = self.network
        for owner in (*network.component_list, *network.balance_list):
            add(id(owner))
            for value in owner.__dict__.values():
                walk(value)
        add(id(network.time))
        add(network._version)
        return tuple(tokens)

    def __getstate__(self):
        state = dict(self.__dict__)
        for name in _COMPILED:
            state.pop(name, None)
        return state

    def is_current(self) -> bool:
        """Return ``True`` if the cache matches the current network version."""
        return self.version == self.network._version

    def ensure_current(self) -> RuntimeMetadata:
        """Refresh in-place if the network structure changed, then return self."""
        if not self.is_current():
            self.refresh()
        return self

    @staticmethod
    def _is_sensor_anchor_owner(component: Any) -> bool:
        """Return True for Sensor-like components that can act as balances."""
        if getattr(type(component), "_is_anchor", None) is None:
            return False
        try:
            return bool(component._is_anchor)
        except Exception:
            return False

    @staticmethod
    def _sensor_extend_enabled(component: Any) -> bool:
        """Return whether a sensor extends solver iteration."""
        try:
            return bool(component._extend_enabled)
        except Exception:
            try:
                value = component.extend
                if is_state_like(value):
                    value = value.value
                return bool(value)
            except Exception:
                return True

    @staticmethod
    def _set_sensor_state(component: Any, name: str, value: Any) -> None:
        """Set a sensor state while preserving its type."""
        state = getattr(component, name, None)
        if is_state_like(state):
            state.value = value

    @staticmethod
    def _finite_number(value: Any) -> float:
        """Return a finite scalar value or NaN."""
        try:
            number = float(value)
        except Exception:
            return math.nan
        return number if math.isfinite(number) else math.nan

    def _component_balance_equations(self, component: Any, normalize=component_balances):
        """Return algebraic balances active for the current solve."""
        if not self._is_sensor_anchor_owner(component):
            return normalize(component)
        component_id = id(component)
        if component_id in self._direct_sensor_balance_owner_ids:
            return []
        if component_id in self._active_sensor_balance_owner_ids:
            return normalize(component)
        return []

    @staticmethod
    def _state_paths(value: Any, target: Any, prefix: str) -> list[str]:
        """Find object paths that reference a target state."""
        paths: list[str] = []
        seen: set[int] = set()

        def collect(item: Any, path: str) -> None:
            """Collect matching states or paths from nested values."""
            item_id = id(item)
            if item_id in seen:
                return
            seen.add(item_id)

            if item is target:
                paths.append(path)
                return

            if isinstance(item, StateArray):
                for index in np.ndindex(item.shape):
                    suffix = ",".join(map(str, index))
                    collect(item.at(index), f"{path}[{suffix}]")
                return
            if is_state_like(item):
                try:
                    collect(item.value, path)
                except Exception:
                    pass
                return

            if isinstance(item, dict):
                for key, child in tuple(item.items()):
                    collect(child, f"{path}.{key}")
                return

            if isinstance(item, (list, tuple)):
                for index, child in enumerate(tuple(item)):
                    collect(child, f"{path}[{index}]")
                return

        collect(value, prefix)
        return paths

    @classmethod
    def state_label(cls, owner: Any, state: Any) -> str:
        """Best-effort ``owner:attribute`` label for diagnostics."""
        for attr_name, attr_value in tuple(owner.__dict__.items()):
            paths = cls._state_paths(attr_value, state, f"{owner.name}:{attr_name}")
            if paths:
                return paths[0]

        return f"{owner.name}:<unknown>"

    def find_variable_labels(self, target: Any) -> list[str]:
        """Return every owner attribute that references ``target``."""
        return self.labels_of([target])[0]

    def labels_of(self, targets) -> list[list[str]]:
        """``find_variable_labels`` of each of ``targets``, from one walk through the owners.

        Each list is the one that walking for that target alone gives, in the same order:
        the walk goes the same way whichever State it looks for, and stops at each one it
        finds only for that State.
        """
        found: dict[int, list[str]] = {id(target): [] for target in targets}

        def collect(item: Any, path: str, seen: set[int]) -> None:
            item_id = id(item)
            if item_id in seen:
                return
            seen.add(item_id)
            paths = found.get(item_id)
            if paths is not None:
                paths.append(path)
                if not is_state_like(item) and not isinstance(item, StateArray):
                    return
                # A walk for another State goes on into this one, as through any State or array.
            if isinstance(item, StateArray):
                for index in np.ndindex(item.shape):
                    suffix = ",".join(map(str, index))
                    collect(item.at(index), f"{path}[{suffix}]", seen)
                return
            if is_state_like(item):
                try:
                    value = item.value
                except Exception:
                    return
                collect(value, path, seen)
                return
            if isinstance(item, dict):
                for key, child in tuple(item.items()):
                    collect(child, f"{path}.{key}", seen)
                return
            if isinstance(item, (list, tuple)):
                for index, child in enumerate(tuple(item)):
                    collect(child, f"{path}[{index}]", seen)
                return

        for owner in self.component_list + self.balance_list:
            for attr_name, attr_value in tuple(owner.__dict__.items()):
                collect(attr_value, f"{owner.name}.{attr_name}", set())
        return [found[id(target)] or [str(target)] for target in targets]

    @property
    def iteration_values(self) -> list[float]:
        """Current numeric values of all iteration variables in solver order."""
        return [state._numeric_value for state in self.iteration_variables]

    @property
    def lower_bounds(self) -> list[float]:
        """Lower bounds aligned with ``iteration_values``."""
        return [state.lower_bound for state in self.iteration_variables]

    @property
    def upper_bounds(self) -> list[float]:
        """Upper bounds aligned with ``iteration_values``."""
        return [state.upper_bound for state in self.iteration_variables]

    @property
    def keep_feasible(self) -> list[bool]:
        """SciPy keep-feasible flags aligned with ``iteration_values``."""
        return [state.keep_feasible for state in self.iteration_variables]

    def snapshot_iteration_variables(self) -> tuple[tuple[Any, Any], ...]:
        """Capture assigned iteration values so derived-state passes can restore them."""
        return tuple(
            (state, state.value)
            for state in self.iteration_variables
            if state.is_assigned
        )

    def run_pre_evaluation(self) -> None:
        """Run all component ``pre_evaluation()`` hooks in network order."""
        for pre_evaluation in self.pre_evaluation_callables:
            pre_evaluation()

    def _collect_state_refs(self) -> tuple[Any, ...]:
        """Collect non-iteration states reachable from the network."""
        return self._discover_state_refs(self.iteration_ids)

    def _discover_state_refs(self, excluded_ids, *, include_time=False) -> tuple[Any, ...]:
        """Collect unique state references in network order."""
        refs: list[Any] = []
        seen: set[int] = set()

        def add_state(state: Any) -> None:
            """Add a unique state reference to the collection."""
            state_id = id(state)
            if state_id in excluded_ids or state_id in seen:
                return
            seen.add(state_id)
            refs.append(state)

        def collect(value: Any) -> None:
            """Collect matching states or paths from nested values."""
            if isinstance(value, StateArray):
                for member in value._members.flat:
                    collect(member)
                return
            if is_state_like(value):
                add_state(value)
                try:
                    collect(value.value)
                except Exception:
                    pass
                return

            if isinstance(value, dict):
                for key, item in tuple(value.items()):
                    collect(key)
                    collect(item)
                return

            if isinstance(value, (list, tuple, set, frozenset)):
                for item in tuple(value):
                    collect(item)
                return

        if include_time:
            collect(self.network.time)
        for owner in self.component_list + self.balance_list:
            attributes = getattr(owner, "__dict__", {}) if include_time else owner.__dict__
            for value in tuple(attributes.values()):
                collect(value)

        return tuple(refs)

    def _sensor_balance_membership(self, time_value: float, *, stop_on_missing: bool = True) -> tuple[set[int], set[int]]:
        """Update sensor readings and return the active and direct balance owners."""
        active_ids: set[int] = set()
        direct_ids: set[int] = set()

        for component in self.component_list:
            if not self._is_sensor_anchor_owner(component):
                continue

            component_id = id(component)
            target = self._finite_number(component._target_value(time_value))
            has_target = math.isfinite(target)

            variable = getattr(component, "variable", None)
            reading = getattr(component, "reading", None)
            variable_value = self._finite_number(getattr(variable, "_numeric_value", math.nan))

            self._set_sensor_state(component, "data_value", target if has_target else math.nan)
            self._set_sensor_state(component, "variable_value", variable_value)

            if not has_target:
                self._set_sensor_state(component, "active", False)
                self._set_sensor_state(component, "error", math.nan)
                if stop_on_missing and not self._sensor_extend_enabled(component):
                    raise SensorDataStop(
                        f"Sensor {component.name!r} has no finite Trace value at "
                        f"time {float(time_value):.9g}."
                    )
                continue

            if variable is reading:
                variable.value = target
                direct_ids.add(component_id)
                self._set_sensor_state(component, "active", True)
                self._set_sensor_state(component, "variable_value", target)
                self._set_sensor_state(component, "error", 0.0)
                continue

            active_ids.add(component_id)
            self._set_sensor_state(component, "active", True)
            try:
                self._set_sensor_state(component, "error", self._finite_number(reading.value - target))
            except Exception:
                self._set_sensor_state(component, "error", math.nan)

        return active_ids, direct_ids
