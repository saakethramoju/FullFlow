"""Runtime network view used by the steady-state solver."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
import copy
import math
from typing import Any

import numpy as np

from fullflow.System.Component import Component
from fullflow.System.StateArray import StateArray
from fullflow.Solvers.state_copy import array_state_change, output_owners, restored_results
from fullflow.System.State import (
    State,
    is_assignable_state_like,
    is_state_like,
    resolve_value,
    resolve_numeric,
)
from fullflow.Solvers.runtime_metadata import RuntimeMetadata
from fullflow.Solvers.balance_filtering import filter_user_balances
from fullflow.Exceptions import FullFlowConfigurationError, SolverSetupError
from fullflow.Solvers.equations import (
    _balance_entries,
    _dynamic_entries,
    balance_object_equations,
    component_dynamics,
    evaluate_components_for_equation_discovery,
    validate_group_ownership,
)


# How many ways of holding its objects are remembered of a network that was looked through.
_KEPT_LINKS = 4


@dataclass(frozen=True, slots=True)
class IterationItem:
    """One solver-controlled state plus diagnostic metadata."""

    state: Any
    label: str
    owner_kind: str


class RuntimeCache(RuntimeMetadata):
    """Cached solver metadata for one ``Network`` instance."""

    def __init__(self, network, ignore_balances=None, evaluated=None) -> None:
        self.network = network
        self.ignore_balances = ignore_balances
        self._active_sensor_balance_owner_ids: set[int] = set()
        self._direct_sensor_balance_owner_ids: set[int] = set()
        self.version = -1
        self.refresh(evaluated)

    def refresh(self, evaluated=None) -> None:
        """Rebuild all cached lists, labels, and validation checks.

        ``evaluated`` is given where the components were evaluated a moment ago
        to see which equations they declare, as ``again`` does: what the network
        held before that. They are not evaluated a second time then.
        """
        self.network._validate_component_references()
        # Which objects the network holds as it is now, before its components are evaluated.
        links = self._links() if evaluated is None else evaluated
        self.component_list = tuple(self.network.component_list)
        self.active_component_list = tuple(
            component
            for component in self.component_list
            if component._active_in_solver("steady")
        )
        self.balance_list, self.ignored_balance_list = filter_user_balances(
            self.network.balance_list,
            self.ignore_balances,
        )

        # Evaluate once before collecting equations created during evaluation.
        if evaluated is None:
            evaluate_components_for_equation_discovery(
                self.active_component_list,
                solve_mode="steady",
            )

        validate_group_ownership(self.active_component_list + self.balance_list)

        self.component_dynamic_items = tuple(self._dynamic_iteration_items())
        self.component_balance_items = tuple(self._component_balance_iteration_items())
        self.balance_items = tuple(self._balance_iteration_items())

        self.component_items = self.component_dynamic_items + self.component_balance_items
        self._validate_no_component_balance_overlap()

        self.iteration_items = self.component_items + self.balance_items
        self.iteration_variables = tuple(item.state for item in self.iteration_items)
        self.iteration_ids = {id(state) for state in self.iteration_variables}
        self.iteration_labels = tuple(item.label for item in self.iteration_items)

        # Cache evaluation methods used by every residual call.
        self.pre_evaluation_callables = tuple(
            component.pre_evaluation for component in self.active_component_list
        )
        self.evaluate_state_callables = tuple(
            component.evaluate_states for component in self.active_component_list
        )

        # Track derived states for fixed-point convergence checks.
        self.state_refs = self._collect_state_refs()
        self.version = self.network._version
        # What the next cache of this network compares with, to take over what was found here:
        # the network as it was given, and as evaluating its components left it. A study that
        # restores a snapshot before each solve moves between these two.
        self._links_seen = [links]
        after = self._links()
        if after != links:
            self._links_seen.append(after)
        self._names_seen = tuple(getattr(owner, "name", None) for owner in self.component_list + self.balance_list)
        # The lists above were made with no Sensor balance in force.
        self._built_for = (set(), set())

    # What ``refresh`` finds by looking through everything the network reaches.
    _FOUND = ("component_list", "active_component_list", "balance_list", "ignored_balance_list",
              "component_dynamic_items", "component_balance_items", "balance_items", "component_items",
              "iteration_items", "iteration_variables", "iteration_labels", "state_refs", "version",
              "_links_seen", "_names_seen")

    def again(self):
        """A new cache of the same network with what this one found, or None where the network is looked through anew.

        A study solves one network again and again. While no component, balance
        or State has been given another object to hold, and the components
        declare the equations they declared, looking through the network finds
        what it found: the States it reaches, the unknowns in their order, and
        their labels. The components are still evaluated once, as for a new
        cache, since they may make their equations as they are evaluated.
        """
        network = self.network
        if not self.is_current() or self._built_for != (set(), set()):
            return None
        components = tuple(network.component_list)
        active = tuple(component for component in components if component._active_in_solver("steady"))
        balances, ignored = filter_user_balances(network.balance_list, self.ignore_balances)

        def same(found, kept):
            return len(found) == len(kept) and all(a is b for a, b in zip(found, kept))

        if not (same(components, self.component_list) and same(active, self.active_component_list)
                and same(balances, self.balance_list) and same(ignored, self.ignored_balance_list)):
            return None
        if tuple(getattr(owner, "name", None) for owner in components + tuple(balances)) != self._names_seen:
            return None
        links = self._links()
        if links not in self._links_seen:
            return None
        evaluate_components_for_equation_discovery(active, solve_mode="steady")
        # From here on the components have been evaluated as a new cache evaluates them: one
        # that looks through the network after all does not evaluate them again.
        self.evaluated = links
        try:
            validate_group_ownership(self.active_component_list + self.balance_list)
        except FullFlowConfigurationError:
            # Whatever is wrong is said by the cache that looks through the network.
            return None
        if self._links() not in self._links_seen:
            # Evaluating gave something another object to hold than it did before.
            return None
        unknowns = (
            ([equation.variable for component in active for equation in component_dynamics(component)],
             self.component_dynamic_items),
            ([equation.variable for component in active
              for equation in self._component_balance_equations(component)], self.component_balance_items),
            ([equation.variable for balance in balances for equation in balance_object_equations(balance)],
             self.balance_items),
        )
        for found, items in unknowns:
            if len(found) != len(items) or any(state is not item.state for state, item in zip(found, items)):
                return None
        new = RuntimeCache.__new__(RuntimeCache)
        new.network = network
        new.ignore_balances = self.ignore_balances
        new._active_sensor_balance_owner_ids = set()
        new._direct_sensor_balance_owner_ids = set()
        for name in self._FOUND:
            setattr(new, name, getattr(self, name))
        new.iteration_ids = set(self.iteration_ids)
        new.pre_evaluation_callables = tuple(component.pre_evaluation for component in active)
        new.evaluate_state_callables = tuple(component.evaluate_states for component in active)
        new._built_for = (set(), set())
        new._links_seen = list(self._links_seen)
        return new

    def found_again(self, before) -> None:
        """Take note that looking through the network found what the cache ``before`` had found.

        The network then holds other objects than ``before`` had seen it hold,
        and they lead to the same States and the same unknowns: either way of
        holding them is known from now on, up to a few.
        """
        def same(found, kept):
            return len(found) == len(kept) and all(a is b for a, b in zip(found, kept))

        if (before.__dict__.get("_built_for") == (set(), set()) and self._built_for == (set(), set())
                and same(self.component_list, before.component_list)
                and same(self.balance_list, before.balance_list)
                and same(self.iteration_variables, before.iteration_variables)
                and same(self.state_refs, before.state_refs)
                and self.iteration_labels == before.iteration_labels):
            seen = [links for links in before._links_seen if links not in self._links_seen] + self._links_seen
            self._links_seen = seen[-_KEPT_LINKS:]

    def configure_sensor_balances(self, time_value: float, *, stop_on_missing: bool = True) -> None:
        """Freeze the active Sensor-balance set for one steady solve."""
        active_ids, direct_ids = self._sensor_balance_membership(
            time_value, stop_on_missing=stop_on_missing,
        )
        self._active_sensor_balance_owner_ids = active_ids
        self._direct_sensor_balance_owner_ids = direct_ids
        if (active_ids, direct_ids) == self.__dict__.get("_built_for"):
            # The lists were made for these very Sensor balances: they are the lists to use.
            return
        self._rebuild_iteration_metadata()
        self._built_for = (set(active_ids), set(direct_ids))

    def _rebuild_iteration_metadata(self) -> None:
        """Rebuild algebraic and iteration lists after sensor activation changes."""
        self.component_balance_items = tuple(self._component_balance_iteration_items())
        self.balance_items = tuple(self._balance_iteration_items())
        self.component_items = self.component_dynamic_items + self.component_balance_items
        self._validate_no_component_balance_overlap()
        self.iteration_items = self.component_items + self.balance_items
        self.iteration_variables = tuple(item.state for item in self.iteration_items)
        self.iteration_ids = {id(state) for state in self.iteration_variables}
        self.iteration_labels = tuple(item.label for item in self.iteration_items)
        self.state_refs = self._collect_state_refs()

    def _dynamic_iteration_items(self) -> list[IterationItem]:
        """Collect steady-state unknowns from component dynamics."""
        items: list[IterationItem] = []

        for component in self.active_component_list:
            for equation in component_dynamics(component):
                if type(equation.variable) is State and equation.variable._array_shape:
                    raise SolverSetupError(
                        f"{self.state_label(component, equation.variable)} holds an array: it is integrated "
                        "in a transient, and a steady solve takes States that hold one number. "
                        "Use a StateArray for a steady solve.")
                items.append(
                    IterationItem(
                        state=equation.variable,
                        label=self.state_label(component, equation.variable),
                        owner_kind="dynamic",
                    )
                )

        return items

    def _component_balance_iteration_items(self) -> list[IterationItem]:
        """Collect steady-state unknowns from component algebraic balances."""
        items: list[IterationItem] = []

        for component in self.active_component_list:
            for equation in self._component_balance_equations(component):
                items.append(
                    IterationItem(
                        state=equation.variable,
                        label=self.state_label(component, equation.variable),
                        owner_kind="component balance",
                    )
                )

        return items

    def _balance_iteration_items(self) -> list[IterationItem]:
        """Collect steady-state unknowns from user Balance objects."""
        items: list[IterationItem] = []

        for balance in self.balance_list:
            for equation in balance_object_equations(balance):
                items.append(
                    IterationItem(
                        state=equation.variable,
                        label=self.state_label(balance, equation.variable),
                        owner_kind="balance",
                    )
                )

        return items

    def _validate_no_component_balance_overlap(self) -> None:
        """Reject States solved by both a component and a Balance."""
        component_ids = {id(item.state) for item in self.component_items}
        balance_ids = {id(item.state) for item in self.balance_items}
        overlap_ids = component_ids & balance_ids

        if not overlap_ids:
            return

        from fullflow.Solvers.check import _name

        lines = []
        for item in self.component_items:
            if id(item.state) in overlap_ids:
                balances = ", ".join(b.label for b in self.balance_items if b.state is item.state)
                lines.append(
                    f"{item.label} and {balances} both set {_name(item.state)}. "
                    "Choose a different unknown for the Balance or remove it."
                )
        raise SolverSetupError("\n".join(lines))

    def collect_residual_labels(self) -> list[str]:
        """Build labels matching the current residual vector order."""
        labels: list[str] = []

        for component in self.active_component_list:
            labels.extend(
                f"{component.name}.dynamic[{i}]"
                for i, _ in enumerate(component_dynamics(component))
            )
            labels.extend(
                f"{component.name}.balance[{i}]"
                for i, _ in enumerate(self._component_balance_equations(component))
            )

        for balance in self.balance_list:
            labels.extend(
                f"{balance.name}.balance[{i}]"
                for i, _ in enumerate(balance_object_equations(balance))
            )

        return labels

    def assign_iteration_values(self, values: Iterable[float]) -> None:
        """Write a solver vector back into the iteration States."""
        values = list(values)
        if len(values) != len(self.iteration_variables):
            raise SolverSetupError(
                f"Length mismatch: got {len(values)} iteration values "
                f"but expected {len(self.iteration_variables)}."
            )

        for value, state in zip(values, self.iteration_variables):
            state.value = value

    @staticmethod
    def restore_iteration_variables(snapshot: tuple[tuple[Any, Any], ...]) -> None:
        """Restore a snapshot created by :meth:`snapshot_iteration_variables`."""
        for state, value in snapshot:
            state.value = value

    def collect_state_values_compact(self, out: list[float | None] | None = None) -> list[float | None]:
        """Collect state values into a reusable compact array."""
        refs = self.state_refs
        if out is None or len(out) != len(refs):
            out = [None] * len(refs)
        for index, state in enumerate(refs):
            try:
                if type(state) is State and state._expr is None:
                    raw = state._value
                else:
                    raw = state.value if state.is_assigned else None
                if isinstance(raw, np.ndarray):
                    out[index] = raw.copy()
                    continue
                value = float(raw) if raw is not None else None
                out[index] = value if value is not None and math.isfinite(value) else None
            except (TypeError, ValueError, OverflowError, AttributeError):
                out[index] = None
        return out

    @staticmethod
    def max_state_change_compact(old: list[float | None], new: list[float | None]) -> float:
        """Return the largest change between compact state arrays."""
        change = 0.0
        for before, after in zip(old, new):
            if isinstance(after, np.ndarray):
                change = max(change, array_state_change(before, after))
                continue
            if after is None:
                if before is not None:
                    return math.inf
                continue
            if before is None:
                change = max(change, abs(after))
            else:
                change = max(change, abs(after - before) / max(abs(after), 1.0))
        return change

    def snapshot_mutable_states(self, exclude_state_ids=None):
        """Capture mutable states, optionally skipping previously copied States."""
        snapshot = []
        seen = set()
        for state in (*self.iteration_variables, *self.state_refs):
            if id(state) in seen:
                continue
            seen.add(id(state))
            if exclude_state_ids is not None and id(state) in exclude_state_ids:
                continue
            if isinstance(state, State):
                snapshot.append(("state", state, self._copy_value(state._value),
                                 self._copy_value(state._previous),
                                 self._copy_value(state._second_previous)))
            elif is_assignable_state_like(state):
                try:
                    snapshot.append(("proxy", state, self._copy_value(state.value)))
                except (TypeError, ValueError, AttributeError):
                    continue
        return snapshot

    @staticmethod
    def _copy_value(value):
        """Return a safe copy of a mutable state value."""
        if isinstance(value, Component):
            return value
        if is_state_like(value):
            return value
        if type(value) in (float, int, bool, str, bytes, type(None), complex):
            return value
        if isinstance(value, dict):
            return {
                RuntimeCache._copy_value(k): RuntimeCache._copy_value(v)
                for k, v in tuple(value.items())
            }
        if isinstance(value, list):
            return [RuntimeCache._copy_value(item) for item in tuple(value)]
        if isinstance(value, tuple):
            return tuple(RuntimeCache._copy_value(item) for item in value)
        if isinstance(value, set):
            return {RuntimeCache._copy_value(item) for item in tuple(value)}
        try:
            from fullflow.Solvers.state_copy import own_copy

            return own_copy(value)
        except Exception:
            return value

    def restore_mutable_states(self, snapshot) -> None:
        """Restore mutable state values from a snapshot."""
        owners = output_owners(self)
        for item in snapshot:
            if item[0] == "state":
                _, state, value, previous, second_previous = item
                before = state._value
                state._value = RuntimeCache._copy_value(value)
                if owners:
                    restored_results(owners, state, before)
                state._previous = RuntimeCache._copy_value(previous)
                state._second_previous = RuntimeCache._copy_value(second_previous)
            else:
                _, state, value = item
                state.value = RuntimeCache._copy_value(value)

    @staticmethod
    def _append_residuals(residual_source: Any, append) -> None:
        """Append normalized residual values from a source."""
        if type(residual_source) is float:
            append(residual_source)
            return
        if is_state_like(residual_source):
            append(resolve_numeric(residual_source))
            return
        if callable(residual_source):
            residual_source = residual_source()
        if residual_source is None:
            return
        if isinstance(residual_source, (list, tuple)):
            for value in residual_source:
                if callable(value):
                    value = value()
                append(float(resolve_value(value)))
            return
        append(float(resolve_value(residual_source)))

    def collect_residuals(self) -> np.ndarray:
        """Evaluate and flatten all component and balance residuals."""
        residuals: list[float] = []
        append = residuals.append

        for component in self.active_component_list:
            try:
                self._component_rows(component, append)
            except Exception as error:
                original = str(error).splitlines()[0]
                raise SolverSetupError(
                    f"Failed while evaluating equations for component `{component.name}` "
                    f"of type `{type(component).__name__}`.\n\n"
                    "A State used inside this component's dynamics or balances is probably unassigned.\n\n"
                    "Likely fixes:\n"
                    "  - Give the missing State an initial value\n"
                    "  - Connect it to another component that computes it\n"
                    "  - Make it a dynamics or balances solve variable\n"
                    "  - Where flows meet (a junction), add the equation that holds there, as a Balance or a "
                    "component that solves for the State, and give the State a guess\n"
                    "  - Put conservation derivatives in dynamics and algebraic targets in balances\n\n"
                    f"Original error: {original}"
                ) from None

        self._balance_rows(append)
        return np.array(residuals, dtype=float)

    def _component_rows(self, component, append) -> None:
        """Append the rows of one component."""
        append_residuals = self._append_residuals
        # Steady state drives dynamic derivatives to zero.
        for entry in _dynamic_entries(component):
            append_residuals(entry[-1], append)

        # Algebraic balances are non-storage equations.
        for _, residual in self._component_balance_equations(component, _balance_entries):
            append_residuals(residual, append)

    def _balance_rows(self, append) -> None:
        """Append the rows of the user's Balance objects."""
        append_residuals = self._append_residuals
        for balance in self.balance_list:
            # Retain the normalizer's variable read before retrieving the residual.
            _variable, residual = balance.variable, balance._residual
            if isinstance(_variable, StateArray):
                for equation in balance_object_equations(balance):
                    append_residuals(equation.residual, append)
            else:
                append_residuals(residual, append)
