"""Cached network metadata and State operations for transient solves."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
import math
from numbers import Real
from typing import Any

import numpy as np

from fullflow.System.Component import Component
from fullflow.Engine import shared_arrays
from fullflow.Solvers.workspace import CompactStatePlan
from fullflow.System.StateArray import StateArray
from fullflow.Solvers.state_copy import (
    _SCALAR_TYPES,
    array_state_change, copy_state_value, output_owners, snapshot_state, adopt_copy,
    restore_state, restored_results,
)
from fullflow.System.State import (
    State,
    is_assignable_state_like,
    is_state_like,
    resolve_numeric,
)
from fullflow.Solvers.runtime_metadata import RuntimeMetadata

# Values that hold no other object.
from fullflow.Solvers.balance_filtering import filter_user_balances
from fullflow.Exceptions import FullFlowConfigurationError, SolverSetupError
from fullflow.Solvers.equations import (
    _balance_entries,
    _dynamic_entries,
    balance_object_equations,
    component_balances,
    component_dynamics,
    evaluate_components_for_equation_discovery,
    validate_group_ownership,
)


@dataclass(frozen=True, slots=True)
class TransientItem:
    """One dynamic equation owned by one component."""

    variable: Any
    state: Any
    derivative_index: int
    variable_label: str
    state_label: str
    derivative_label: str
    owner: Any
    force_steady: bool = False
    # How many numbers the State holds where it holds an array, each an unknown and a row; None for one.
    size: int | None = None

    @property
    def label(self) -> str:
        """Compact diagnostic label for this dynamic equation."""
        if self.variable is self.state:
            return self.variable_label
        return f"{self.variable_label} -> {self.state_label}"


@dataclass(frozen=True, slots=True)
class IterationItem:
    """One algebraic solver-controlled State plus diagnostic metadata."""

    state: Any
    label: str
    owner_kind: str
    owner: Any


# Sets of links a cache remembers as checked.
_KEPT_LINKS = 4


def array_size(state: Any) -> int | None:
    """How many numbers a State holds where it holds an array; None where it holds one."""
    if type(state) is not State or not state._array_shape:
        return None
    return math.prod(state._array_shape)


class TransientRuntimeCache(RuntimeMetadata):
    """Cached solver metadata for one transient ``Network`` instance."""

    def __init__(
        self,
        network,
        ignore_balances=None,
        force_steady=None,
        force_steady_exceptions=None,
    ) -> None:

        self.network = network
        self.ignore_balances = ignore_balances
        self.force_steady = force_steady
        self.force_steady_exceptions = force_steady_exceptions
        self._active_sensor_balance_owner_ids: set[int] = set()
        self._direct_sensor_balance_owner_ids: set[int] = set()
        self._sensor_balance_configured = False
        self.version = -1
        self.refresh()

    def refresh(self) -> None:
        """Rebuild transient items, algebraic items, callables, and bounds."""
        self.network._validate_component_references()
        self.component_list = tuple(self.network.component_list)
        self.balance_list, self.ignored_balance_list = filter_user_balances(
            self.network.balance_list,
            self.ignore_balances,
        )


        self._transient_context_hooks = tuple(
            component.set_transient_context for component in self.component_list
        )
        self._apply_command_hooks = self._collect_component_hooks("_apply_due_commands")
        self._commit_command_hooks = self._collect_component_hooks("_commit_commands")
        self._clear_command_hooks = self._collect_component_hooks("_clear_command_pending")


        self.set_transient_context(dt=0.0)
        self.apply_sequence_commands(float(self.network.time.value))


        evaluate_components_for_equation_discovery(
            self.component_list,
            solve_mode="transient",
        )

        validate_group_ownership(self.component_list + self.balance_list)

        self._cache_component_transient_lists()

        self.transient_items = tuple(self._collect_transient_items())
        self.transient_variables = tuple(item.variable for item in self.transient_items)
        self.transient_states = tuple(item.state for item in self.transient_items)
        self.transient_history_states = tuple(
            self._collect_transient_history_states()
        )

        self.algebraic_component_items = tuple(
            self._collect_algebraic_component_items()
        )
        self.balance_items = tuple(self._collect_balance_items())

        self._validate_no_transient_state_overlap()

        raw_iteration_items = (
            self.transient_iteration_items
            + self.algebraic_component_items
            + self.balance_items
        )
        self.iteration_items = self._deduplicate_iteration_items(raw_iteration_items)
        self.iteration_variables = tuple(item.state for item in self.iteration_items)
        self.iteration_ids = {id(state) for state in self.iteration_variables}
        self.iteration_labels = tuple(item.label for item in self.iteration_items)
        self.iteration_count = len(self.iteration_variables)
        self._lay_out_arrays()

        self.pre_evaluation_callables = tuple(
            component.pre_evaluation for component in self.component_list
        )
        self.evaluate_state_callables = tuple(
            component.evaluate_states for component in self.component_list
        )


        self.algebraic_residual_owners = tuple(
            component for component in self.component_list
            if getattr(type(component), "balances", None) is not Component.balances
        )
        self.balance_residual_owners = self.balance_list


        self.state_refs = self._collect_state_refs()
        self._setup_settling_groups()


        self.all_state_refs = self._collect_all_state_refs()
        self._history_state_refs = self._states_with_history()
        self.version = self.network._version

    def prepare_reused_run(self) -> bool:
        """Validate the equation layout before reusing cached solver metadata."""
        if not self.is_current():
            return False
        if any(self._is_sensor_anchor_owner(item) for item in self.component_list):
            return False
        if (len(self.component_list) != len(self.network.component_list)
                or any(a is not b for a, b in zip(self.component_list, self.network.component_list))):
            return False

        # While no component, balance or State has been given another object to hold, the
        # checks that walk every object the network reaches have nothing new to find.
        # A study that restores a snapshot before each run moves between a few sets of
        # links, such as the restored network and the one a solve leaves: each is kept.
        links = self._links()
        checked = self.__dict__.setdefault("_checked_links", [])
        linked = links in checked
        if not linked:
            self.network._validate_component_references()
        self.set_transient_context(dt=0.0)
        self.apply_sequence_commands(float(self.network.time.value))
        try:
            evaluate_components_for_equation_discovery(self.component_list, solve_mode="transient")
        except FullFlowConfigurationError:
            # A restored network may hold no value yet for what the last solve computed: the
            # layout is found again as for a first solve.
            return False
        validate_group_ownership(self.component_list + self.balance_list)

        for component in self.component_list:
            equations = component_dynamics(component)
            old_variables = self._transient_variable_lists.get(id(component), ())
            old_states = self._transient_state_lists.get(id(component), ())
            if (len(equations) != len(old_variables)
                    or any(eq.variable is not var or eq.state is not state
                           for eq, var, state in zip(equations, old_variables, old_states))):
                return False

        component_equations = [
            (component, eq.variable)
            for component in self.component_list
            for eq in component_balances(component)
        ]
        previous_components = [(item.owner, item.state) for item in self.algebraic_component_items]
        if (len(component_equations) != len(previous_components)
                or any(owner is not old_owner or state is not old_state
                       for (owner, state), (old_owner, old_state)
                       in zip(component_equations, previous_components))):
            return False

        from fullflow.Solvers.equations import balance_object_equations
        balance_equations = [
            (balance, eq.variable)
            for balance in self.balance_list
            for eq in balance_object_equations(balance)
        ]
        previous_balances = [(item.owner, item.state) for item in self.balance_items]
        if (len(balance_equations) != len(previous_balances)
                or any(owner is not old_owner or state is not old_state
                       for (owner, state), (old_owner, old_state)
                       in zip(balance_equations, previous_balances))):
            return False

        if not linked:
            # A replaced State may affect convergence even if it is not an unknown.
            current_states = self._collect_all_state_refs()
            if (len(current_states) != len(self.all_state_refs)
                    or any(a is not b for a, b in zip(current_states, self.all_state_refs))):
                return False
            # Evaluating may itself link States; what holds now is what the next run starts from.
            for found in (links, self._links()):
                if found not in checked:
                    checked.append(found)
            del checked[:-_KEPT_LINKS]
        if self._active_sensor_balance_owner_ids or self._direct_sensor_balance_owner_ids \
                or not self._sensor_balance_configured:
            self._active_sensor_balance_owner_ids.clear()
            self._direct_sensor_balance_owner_ids.clear()
            self._sensor_balance_configured = False
        # With no Sensor balance in force the lists just checked are the ones to use again.
        return True

    def configure_sensor_balances(self, time_value: float, *, stop_on_missing: bool = True) -> None:
        """Freeze the active Sensor-balance set for one nonlinear solve."""
        active_ids, direct_ids = self._sensor_balance_membership(
            time_value, stop_on_missing=stop_on_missing,
        )
        membership_changed = (
            not self._sensor_balance_configured
            or active_ids != self._active_sensor_balance_owner_ids
            or direct_ids != self._direct_sensor_balance_owner_ids
        )
        self._active_sensor_balance_owner_ids = active_ids
        self._direct_sensor_balance_owner_ids = direct_ids
        self._sensor_balance_configured = True
        if membership_changed:
            self._rebuild_iteration_metadata()

    def _rebuild_iteration_metadata(self) -> None:
        """Rebuild algebraic and iteration lists after sensor activation changes."""
        from fullflow.Solvers.rates import listing

        with listing(self.network):
            self.algebraic_component_items = tuple(
                self._collect_algebraic_component_items()
            )
            self.balance_items = tuple(self._collect_balance_items())

        self._validate_no_transient_state_overlap()

        raw_iteration_items = (
            self.transient_iteration_items
            + self.algebraic_component_items
            + self.balance_items
        )
        self.iteration_items = self._deduplicate_iteration_items(raw_iteration_items)
        self.iteration_variables = tuple(item.state for item in self.iteration_items)
        self.iteration_ids = {id(state) for state in self.iteration_variables}
        self.iteration_labels = tuple(item.label for item in self.iteration_items)
        self.iteration_count = len(self.iteration_variables)
        self._lay_out_arrays()

        self.state_refs = self._collect_state_refs()
        self._setup_settling_groups()
        self.all_state_refs = self._collect_all_state_refs()
        self._history_state_refs = self._states_with_history()

    def _cache_component_transient_lists(self) -> None:
        """Cache dynamic variable/state lists once per network version."""
        self._transient_variable_lists: dict[int, list[Any]] = {}
        self._transient_state_lists: dict[int, list[Any]] = {}
        self.dynamic_component_ids: set[int] = set()

        for component in self.component_list:
            dynamic_equations = component_dynamics(component)
            variables = [equation.variable for equation in dynamic_equations]
            states = [equation.state for equation in dynamic_equations]

            component_id = id(component)
            self._transient_variable_lists[component_id] = variables
            self._transient_state_lists[component_id] = states

            if variables:
                self.dynamic_component_ids.add(component_id)

    @property
    def transient_iteration_items(self) -> tuple[IterationItem, ...]:
        """Transient variables represented as iteration items for SciPy."""
        return tuple(
            IterationItem(
                state=item.variable,
                label=item.variable_label,
                owner_kind="transient",
                owner=item.owner,
            )
            for item in self.transient_items
        )

    @staticmethod
    def _as_list(value: Any) -> list[Any]:
        """Normalize component property outputs to a list."""
        if value is None:
            return []
        if isinstance(value, list):
            return value
        if isinstance(value, tuple):
            return list(value)
        raise SolverSetupError("dynamics and balances must return a list or tuple.")

    @staticmethod
    def _component_label(component: Any) -> str:
        """Return a compact component diagnostic label."""
        return f"{component.name} ({type(component).__name__})"

    @staticmethod
    def _normalize_force_steady_string(value: str) -> str:
        """Normalize string controls and reject unsupported strings."""
        normalized = value.strip().lower()
        if normalized == "all":
            return normalized
        raise SolverSetupError(
            "force_steady must be None, 'all', or an iterable of Component objects. "
            f"Got string {value!r}."
        )

    @staticmethod
    def _is_component_iterable(value: Any) -> bool:
        """Return True for iterable selector containers, excluding strings."""
        return isinstance(value, Iterable) and not isinstance(value, (str, bytes))

    def _normalize_component_iterable(self, value: Any, *, argument_name: str) -> tuple[Any, ...]:
        """Return a tuple of Component objects from a user selector."""
        if value is None:
            return ()

        if isinstance(value, (str, bytes)) or not self._is_component_iterable(value):
            raise SolverSetupError(
                f"{argument_name} must be an iterable of Component objects. "
                f"Got {type(value).__name__}."
            )

        components = tuple(value)
        for item in components:
            if not isinstance(item, Component):
                raise SolverSetupError(
                    f"{argument_name} must contain only Component objects. "
                    f"Got {type(item).__name__}: {item!r}."
                )

        return components

    def _validate_selected_components(self, components: tuple[Any, ...], *, argument_name: str) -> None:
        """Reject components that are not in the network or have no dynamics."""
        if not components:
            return

        network_component_ids = {id(component) for component in self.component_list}
        missing = [component for component in components if id(component) not in network_component_ids]
        if missing:
            lines = [
                f"{argument_name} contains components that are not registered with network {self.network.name!r}:",
            ]
            lines.extend(f"  - {self._component_label(component)}" for component in missing)
            raise SolverSetupError("\n".join(lines))

        nondynamic = [component for component in components if not self._component_is_dynamic(component)]
        if nondynamic:
            lines = [
                f"{argument_name} contains components with no dynamic equations:",
            ]
            lines.extend(f"  - {self._component_label(component)}" for component in nondynamic)
            raise SolverSetupError("\n".join(lines))

    def _force_steady_component_ids(self) -> set[int]:
        """Return component IDs whose dynamics should use derivative = 0."""
        force_steady = self.force_steady
        exceptions = self.force_steady_exceptions

        if isinstance(force_steady, str):
            force_steady = self._normalize_force_steady_string(force_steady)

        if force_steady is None:
            if exceptions is not None:
                raise SolverSetupError(
                    "force_steady_exceptions can only be used when force_steady='all'."
                )
            return set()

        if force_steady == "all":
            exception_components = self._normalize_component_iterable(
                exceptions,
                argument_name="force_steady_exceptions",
            )
            self._validate_selected_components(
                exception_components,
                argument_name="force_steady_exceptions",
            )
            exception_ids = {id(component) for component in exception_components}
            return {
                id(component)
                for component in self.component_list
                if self._component_is_dynamic(component) and id(component) not in exception_ids
            }

        if exceptions is not None:
            raise SolverSetupError(
                "force_steady_exceptions can only be used when force_steady='all'."
            )

        selected_components = self._normalize_component_iterable(
            force_steady,
            argument_name="force_steady",
        )
        self._validate_selected_components(
            selected_components,
            argument_name="force_steady",
        )
        return {id(component) for component in selected_components}

    def _component_transient_variables(self, component: Any) -> list[Any]:
        """Return a component's transient iteration variables."""
        return self._transient_variable_lists[id(component)]

    def _component_transient_states(self, component: Any) -> list[Any]:
        """Return a component's integrated transient states."""
        return self._transient_state_lists[id(component)]

    def _component_transient_derivatives(self, component: Any) -> list[Any]:
        """Read current derivatives without rebuilding equation metadata."""
        component_id = id(component)
        variables = self._transient_variable_lists[component_id]
        states = self._transient_state_lists[component_id]
        equations = component.dynamics
        if isinstance(equations, (list, tuple)) and len(equations) == len(variables):
            derivatives = []
            for index, equation in enumerate(equations):
                if not isinstance(equation, tuple) or not equation or equation[0] is not variables[index]:
                    break
                if len(equation) == 2 and states[index] is variables[index]:
                    derivatives.append(equation[1])
                elif len(equation) == 3 and equation[1] is states[index]:
                    derivatives.append(equation[2])
                else:
                    break
            else:
                return derivatives
        # Preserve the general validator for dynamically altered/malformed equations.
        return [entry[-1] for entry in _dynamic_entries(component)]

    def _component_is_dynamic(self, component: Any) -> bool:
        """Return whether a component contributes transient dynamics."""
        return id(component) in self.dynamic_component_ids

    @staticmethod
    def _is_valid_derivative(value: Any) -> bool:
        """Return True for supported derivative objects."""
        if type(value) is float or type(value) is int:
            return True
        if is_state_like(value):
            return True
        if isinstance(value, bool):
            return False
        return isinstance(value, Real)

    def _validate_derivative(self, component: Any, derivative: Any, index: int) -> None:
        """Validate one component transient derivative."""
        if self._is_valid_derivative(derivative):
            return
        raise SolverSetupError(
            f"{component.name}: dynamics derivative[{index}] must be a State "
            f"or a numeric value. Got {type(derivative).__name__}."
        )

    def _collect_transient_items(self) -> list[TransientItem]:
        """Collect dynamic unknowns, integrated states, and derivatives."""
        items: list[TransientItem] = []
        force_steady_ids = self._force_steady_component_ids()

        for component in self.component_list:
            variables = self._component_transient_variables(component)
            states = self._component_transient_states(component)

            if not variables and states:
                raise SolverSetupError(
                    f"{component.name}: dynamic integrated states were provided, but "
                    "dynamic variables is empty."
                )

            if len(variables) != len(states):
                raise SolverSetupError(
                    f"{component.name}: dynamic variables and dynamic integrated states "
                    "must have the same length. Got "
                    f"{len(variables)} variables and {len(states)} states."
                )

            for index, (variable, state) in enumerate(zip(variables, states)):
                if not is_assignable_state_like(variable):
                    raise SolverSetupError(
                        f"{component.name}: dynamic variable {index} must be an "
                        "assignable, non-derived State."
                    )

                if not is_state_like(state):
                    raise SolverSetupError(
                        f"{component.name}: dynamic integrated state {index} must be a State."
                    )

                if not callable(getattr(state, "_store_previous", None)):
                    raise SolverSetupError(
                        f"{component.name}: dynamic integrated state {index} must support "
                        "_store_previous(). Use a State for dynamic integrated states."
                    )

                if not callable(getattr(state, "_clear_previous", None)):
                    raise SolverSetupError(
                        f"{component.name}: dynamic integrated state {index} must support "
                        "_clear_previous(). Use a State for dynamic integrated states."
                    )

                variable_label = self.state_label(component, variable)
                state_label = self.state_label(component, state)
                size = array_size(variable)
                if size is not None or array_size(state) is not None:
                    if array_size(state) != size or (state is not variable and size is not None):
                        raise SolverSetupError(
                            f"{component.name}: dynamics[{index}]: a State that holds an array is "
                            f"integrated as (state, rate); {variable_label} and {state_label} differ.")

                items.append(
                    TransientItem(
                        variable=variable,
                        state=state,
                        derivative_index=index,
                        variable_label=variable_label,
                        state_label=state_label,
                        derivative_label=f"{component.name}:dynamics[{index}]",
                        owner=component,
                        force_steady=id(component) in force_steady_ids,
                        size=size,
                    )
                )

        return items

    def _lay_out_arrays(self) -> None:
        """Where an integrated State holds an array, give each of its numbers a place among the unknowns.

        ``wide`` is None where every unknown is one number, and then nothing else changes.
        Otherwise it holds, for each State among ``iteration_variables``, where its numbers
        begin and end, and how many it holds or None; ``iteration_count`` counts numbers.
        """
        sizes = {id(item.variable): item.size for item in self.transient_items if item.size is not None}
        self.wide = None
        self.transient_rows = len(self.transient_items)
        if not sizes:
            return
        for item in self.transient_items:
            if item.size is not None and item.force_steady:
                raise SolverSetupError(f"{item.state_label} holds an array, and cannot be held steady.")
        layout, start = [], 0
        for state in self.iteration_variables:
            size = sizes.get(id(state))
            stop = start + (1 if size is None else size)
            layout.append((state, start, stop, size))
            start = stop
        self.wide = tuple(layout)
        self.iteration_count = start
        self.transient_rows = sum(1 if item.size is None else item.size for item in self.transient_items)

    def transient_row_mask(self) -> np.ndarray:
        """For each row of the integrated equations, whether it is held steady."""
        return np.repeat(np.array([bool(item.force_steady) for item in self.transient_items], dtype=bool),
                         [1 if item.size is None else item.size for item in self.transient_items])

    def _collect_transient_history_states(self) -> list[Any]:
        """Collect integrated States whose previous values define BE residuals."""
        states: list[Any] = []
        seen: set[int] = set()

        def add(state: Any, owner: Any) -> None:
            """Add a unique transient-history state and its owner."""
            if not is_state_like(state):
                raise SolverSetupError(f"{owner.name}: dynamic integrated state must be State-like.")
            if not callable(getattr(state, "_store_previous", None)):
                raise SolverSetupError(f"{owner.name}: dynamic integrated state must support _store_previous().")
            state_id = id(state)
            if state_id in seen:
                return
            seen.add(state_id)
            states.append(state)

        for item in self.transient_items:
            add(item.state, item.owner)

        return states

    def _collect_algebraic_component_items(self) -> list[IterationItem]:
        """Collect variables from component algebraic balances."""
        items: list[IterationItem] = []

        for component in self.component_list:
            for equation in self._component_balance_equations(component):
                items.append(
                    IterationItem(
                        state=equation.variable,
                        label=self.state_label(component, equation.variable),
                        owner_kind="component balance",
                        owner=component,
                    )
                )

        return items

    def _collect_balance_items(self) -> list[IterationItem]:
        """Collect variables from user Balance objects."""
        items: list[IterationItem] = []

        for balance in self.balance_list:
            for equation in balance_object_equations(balance):
                items.append(
                    IterationItem(
                        state=equation.variable,
                        label=self.state_label(balance, equation.variable),
                        owner_kind="balance",
                        owner=balance,
                    )
                )

        return items

    @staticmethod
    def _deduplicate_iteration_items(items: tuple[IterationItem, ...]) -> tuple[IterationItem, ...]:
        """Return solver unknowns with shared State objects kept only once."""
        unique: list[IterationItem] = []
        seen: set[int] = set()

        for item in items:
            state_id = id(item.state)
            if state_id in seen:
                continue
            seen.add(state_id)
            unique.append(item)

        return tuple(unique)

    def _validate_no_transient_state_overlap(self) -> None:
        """Reject multiple integration equations for the same dynamic integrated state."""
        owners_by_state: dict[int, list[str]] = {}

        for item in self.transient_items:
            owners_by_state.setdefault(id(item.state), []).append(item.label)

        conflicts = [labels for labels in owners_by_state.values() if len(labels) > 1]
        if not conflicts:
            return

        lines = [
            "Transient state overlap detected.",
            "",
            "Each integrated transient State can appear in only one dynamic equation.",
            "Conflicting dynamic integrated states:",
        ]
        for labels in conflicts:
            lines.extend(f"  - {label}" for label in labels)
            lines.append("")
        raise SolverSetupError("\n".join(lines).rstrip())

    def _current_derivative(
        self,
        item: TransientItem,
        derivatives: list[Any] | None = None,
    ) -> Any:
        """Read and validate a current derivative from its owner's equation list."""
        if derivatives is None:
            derivatives = self._component_transient_derivatives(item.owner)

        if len(derivatives) <= item.derivative_index:
            raise SolverSetupError(
                f"{item.owner.name}: dynamics derivative changed length during the solve. "
                f"Expected at least {item.derivative_index + 1} entries."
            )

        derivative = derivatives[item.derivative_index]
        self._validate_derivative(item.owner, derivative, item.derivative_index)
        return derivative

    def collect_residual_labels(self) -> list[str]:
        """Build labels matching the current transient residual vector order."""
        labels: list[str] = []

        for item in self.transient_items:
            suffix = "steady" if item.force_steady else "integration"
            if item.size is not None:
                labels.extend(f"{item.state_label}[{k}].{suffix}" for k in range(item.size))
                continue
            labels.append(f"{item.state_label}.{suffix}")

        for owner in self.algebraic_residual_owners:
            equations = self._component_balance_equations(owner)
            labels.extend(
                f"{owner.name}.balance[{i}]" for i in range(len(equations))
            )

        for balance in self.balance_residual_owners:
            equations = balance_object_equations(balance)
            labels.extend(
                f"{balance.name}.balance[{i}]" for i in range(len(equations))
            )

        return labels

    def dynamic_mode_rows(self) -> list[dict[str, Any]]:
        """Return dynamic-equation mode rows for diagnostics or metadata."""
        return [
            {
                "component": item.owner.name,
                "component_type": type(item.owner).__name__,
                "index": item.derivative_index,
                "variable": item.variable_label,
                "state": item.state_label,
                "mode": "steady" if item.force_steady else "dynamic",
            }
            for item in self.transient_items
        ]

    def dynamic_mode_summary(self) -> dict[str, Any]:
        """Return a compact HDF5-friendly summary of dynamic equation modes."""
        rows = self.dynamic_mode_rows()
        return {
            "force_steady_count": sum(row["mode"] == "steady" for row in rows),
            "dynamic_count": sum(row["mode"] == "dynamic" for row in rows),
            "dynamic_modes": "\n".join(
                f"{row['component']}.dynamic[{row['index']}]: {row['mode']}"
                for row in rows
            ),
        }

    def iteration_value_array(self) -> np.ndarray:
        """Current numeric unknown vector for SciPy."""
        if self.wide is not None:
            return np.concatenate([np.ravel(np.asarray(state.value, dtype=float)) if size is not None
                                   else np.array([state._numeric_value], dtype=float)
                                   for state, _, _, size in self.wide])
        return np.fromiter(
            (state._numeric_value for state in self.iteration_variables),
            dtype=float,
            count=self.iteration_count,
        )

    def lower_bound_array(self) -> np.ndarray:
        """Lower State bounds as a NumPy array aligned with the unknown vector."""
        if self.wide is not None:
            return self._spread(state.lower_bound for state in self.iteration_variables)
        return np.fromiter(
            (state.lower_bound for state in self.iteration_variables),
            dtype=float,
            count=self.iteration_count,
        )

    def upper_bound_array(self) -> np.ndarray:
        """Upper State bounds as a NumPy array aligned with the unknown vector."""
        if self.wide is not None:
            return self._spread(state.upper_bound for state in self.iteration_variables)
        return np.fromiter(
            (state.upper_bound for state in self.iteration_variables),
            dtype=float,
            count=self.iteration_count,
        )

    def keep_feasible_array(self) -> np.ndarray:
        """SciPy keep-feasible flags aligned with the unknown vector."""
        if self.wide is not None:
            return self._spread((state.keep_feasible for state in self.iteration_variables), bool)
        return np.fromiter(
            (state.keep_feasible for state in self.iteration_variables),
            dtype=bool,
            count=self.iteration_count,
        )

    def iteration_values(self) -> list:
        """The value of each State among ``iteration_variables``: a copy of the array of one that holds one."""
        found = self.iteration_value_array()
        if self.wide is None:
            return list(found)
        return [found[start] if size is None else found[start:stop].copy() for _, start, stop, size in self.wide]

    def integrated_values(self) -> np.ndarray:
        """The numbers of the integrated States that are not held steady, one after another."""
        return np.concatenate([np.ravel(np.asarray(item.state.value, dtype=float))
                               for item in self.transient_items if not item.force_steady] or [np.zeros(0)])

    def _spread(self, flags, dtype=float) -> np.ndarray:
        """One value for each State, repeated for each number that it holds."""
        return np.repeat(np.fromiter(flags, dtype=dtype, count=len(self.wide)),
                         [stop - start for _, start, stop, _ in self.wide])

    def assign_iteration_values(self, values: Iterable[float]) -> None:
        """Write a SciPy vector back into transient/algebraic/balance States."""
        if self.wide is not None:
            values = np.asarray(values, dtype=float)
            if len(values) != self.iteration_count:
                raise SolverSetupError(
                    f"Length mismatch: got {len(values)} iteration values "
                    f"but expected {self.iteration_count}."
                )
            for state, start, stop, size in self.wide:
                state.value = (values[start] if size is None
                               else values[start:stop].reshape(state._array_shape).copy())
            return
        try:
            value_count = len(values)  # type: ignore[arg-type]
        except TypeError:
            values = tuple(values)
            value_count = len(values)

        if value_count != self.iteration_count:
            raise SolverSetupError(
                f"Length mismatch: got {value_count} iteration values "
                f"but expected {self.iteration_count}."
            )

        for value, state in zip(values, self.iteration_variables):
            state.value = value

    _snapshot_value = staticmethod(copy_state_value)

    def snapshot_mutable_states(self, exclude_state_ids=None) -> tuple[tuple[Any, ...], ...]:
        """Capture mutable State values, optionally skipping previously copied States."""
        snapshot: list[tuple[Any, ...]] = []
        owners = output_owners(self)
        scalars = _SCALAR_TYPES

        for state in self.all_state_refs:
            if exclude_state_ids is not None and id(state) in exclude_state_ids:
                continue
            if isinstance(state, State):
                value, previous, second_previous = state._value, state._previous, state._second_previous
                if type(value) in scalars and type(previous) in scalars and type(second_previous) in scalars:
                    snapshot.append(("state", state, value, previous, second_previous))
                else:
                    snapshot.append(("state", state, *snapshot_state(state, owners)))
                continue

            if not is_assignable_state_like(state):
                continue

            try:
                if not state.is_assigned:
                    continue
                value = copy_state_value(state.value)
            except Exception:
                continue

            snapshot.append(("proxy", state, value))

        return tuple(snapshot)

    def restore_mutable_states(self, snapshot: tuple[tuple[Any, ...], ...]) -> None:
        """Restore a snapshot created by :meth:`snapshot_mutable_states`."""
        owners = output_owners(self)
        for item in snapshot:
            kind = item[0]

            if kind == "state":
                _, state, value, previous, second_previous = item
                before = state._value
                restore_state(state, value, previous, second_previous)
                if owners:
                    restored_results(owners, state, before)
                continue

            _, state, value = item

            if not is_assignable_state_like(state):
                continue

            state.value = copy_state_value(value)

    @staticmethod
    def restore_iteration_variables(snapshot: tuple[tuple[Any, Any], ...]) -> None:
        """Restore the trial vector, skipping assignments that cannot change a State."""
        for state, value in snapshot:
            if (
                type(state) is State
                and type(value) is float
                and state._expr is None
                and not (value < state._lower_bound or value > state._upper_bound)
            ):
                current = state._value
                if current is value:
                    continue
                if type(current) is float and current == value:
                    if value != 0.0 or math.copysign(1.0, current) == math.copysign(1.0, value):
                        continue
            state.value = value

    def _collect_component_hooks(self, method_name: str) -> tuple[tuple[Any, Any], ...]:
        """Cache any callable class hook without class/type-specific branching."""
        hooks = []
        for component in self.component_list:
            method = getattr(type(component), method_name, None)
            if callable(method):
                hooks.append((component, method))
        return tuple(hooks)

    def apply_sequence_commands(self, time_value: float | None = None) -> None:
        """Apply Sequence command traces before physical model evaluation."""
        if time_value is None:
            try:
                time_value = float(self.network.time.value)
            except Exception:
                time_value = 0.0

        current_time = float(time_value)
        for component, _apply_due_commands in self._apply_command_hooks:
            _apply_due_commands(component, current_time)

    def commit_sequence_commands(self) -> None:
        """Commit command samples after a timestep is accepted."""
        for component, _commit_commands in self._commit_command_hooks:
            _commit_commands(component)

    def clear_sequence_command_pending(self) -> None:
        """Clear unaccepted command samples after a failed timestep."""
        for component, clear_pending in self._clear_command_hooks:
            clear_pending(component)

    def set_transient_context(self, *, dt: float) -> None:
        """Pass timestep context to every component before evaluation."""
        for set_context in self._transient_context_hooks:
            set_context(dt=dt)
        rates = self.network.__dict__.get("_rate_context")
        if rates is not None:
            rates.set_step(dt, self)

    def _states_with_history(self) -> tuple[Any, ...]:
        """States whose accepted previous values should be available next step."""
        states: list[Any] = []
        seen: set[int] = set()

        for state in self.transient_history_states + self.all_state_refs:
            if not is_state_like(state):
                continue
            if not callable(getattr(state, "_store_previous", None)):
                continue
            state_id = id(state)
            if state_id in seen:
                continue
            seen.add(state_id)
            states.append(state)

        return tuple(states)

    def store_previous_values(self) -> None:
        """Store accepted values after initialization or an accepted timestep."""
        for state in self._history_state_refs:
            state._store_previous()
        rates = self.network.__dict__.get("_rate_context")
        if rates is not None:
            rates.accept()

    def replace_previous_values(self, formulas=None) -> None:
        """Replace the accepted value at the same time without shifting history.

        ``formulas`` may give the current values of formula States, by id.
        """
        owners = output_owners(self)
        for state in self._history_state_refs:
            if type(state) is State:
                if state._expr is None:
                    if type(state._value) is float and state._array_shape is None:
                        state._previous = state._value
                        continue
                elif formulas is not None:
                    value = formulas.get(id(state))
                    if value is not None:
                        state._previous = value
                        continue
            if isinstance(state, State) and state.is_assigned:
                value = state.value
                if not shared_arrays.alike(state._previous, value):
                    state._previous = shared_arrays.history_copy(value, copy_state_value)
                if id(state) in owners and state._previous is not value:
                    # Transient history is replaced, never changed in place.
                    adopt_copy(value, state._previous)
        rates = self.network.__dict__.get("_rate_context")
        if rates is not None:
            rates.restart()

    def clear_previous_values(self) -> None:
        """Clear stored accepted-step history."""
        for state in self._history_state_refs:
            state._clear_previous()

    def _derivative_value(
        self,
        item: TransientItem,
        derivatives: list[Any] | None = None,
    ) -> float:
        """Return a derivative evaluated at the current nonlinear trial state."""
        if item.size is not None:
            if derivatives is None:
                derivatives = self._component_transient_derivatives(item.owner)
            return self._wide_derivative(item, derivatives).reshape(item.state._array_shape)
        derivative = self._current_derivative(item, derivatives)
        return derivative if type(derivative) is float else resolve_numeric(derivative)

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
                append(resolve_numeric(value))
            return
        if callable(residual_source):
            residual_source = residual_source()
        append(resolve_numeric(residual_source))

    def collect_residuals(self, dt: float) -> np.ndarray:
        """Collect transient, algebraic, and balance residuals.

        With a ``dt`` below zero, the row of an integrated State is its rate of change
        itself: what a method that takes its steps by stages works with.
        """
        if self.wide is not None:
            return self._wide_rows(dt)[0]
        residuals: list[float] = []
        append = residuals.append
        owner = None
        derivatives = None

        # Discovery collects each owner's equations consecutively in network order.
        for item in self.transient_items:
            if item.owner is not owner:
                owner = item.owner
                derivatives = self._component_transient_derivatives(owner)
            derivative = self._derivative_value(item, derivatives)
            if item.force_steady:
                append(derivative)
                continue

            state = float(item.state.value)
            previous = float(item.state.previous)
            flux = dt * derivative
            scale = max(abs(state), abs(previous), abs(flux), 1.0)
            append(((state - previous - flux) / scale) / dt if dt > 0.0 else derivative)

        self._collect_algebraic_residuals(append)
        return np.asarray(residuals, dtype=float)

    def collect_held_residuals(self, dt: float, sizes=None):
        """``collect_residuals`` with each integrated equation measured against a size that is given; and the sizes.

        Without ``sizes``, each is what ``collect_residuals`` measures against at what the
        network holds: the largest of the new value, the stored one, the change and 1.
        Given again for the evaluations that follow, they do not move with the guess, where
        those of ``collect_residuals`` give every guess that puts an integrated value far
        from what was stored about the same error.
        """
        if self.wide is not None:
            return self._wide_rows(dt, sizes, held=True)
        residuals: list[float] = []
        append = residuals.append
        made = [] if sizes is None else None
        owner = None
        derivatives = None
        for position, item in enumerate(self.transient_items):
            if item.owner is not owner:
                owner = item.owner
                derivatives = self._component_transient_derivatives(owner)
            derivative = self._derivative_value(item, derivatives)
            if item.force_steady:
                append(derivative)
                if made is not None:
                    made.append(1.0)
                continue
            state = float(item.state.value)
            previous = float(item.state.previous)
            flux = dt * derivative
            if made is not None:
                made.append(max(abs(state), abs(previous), abs(flux), 1.0))
                size = made[-1]
            else:
                size = sizes[position]
            append(((state - previous - flux) / size) / dt)
        self._collect_algebraic_residuals(append)
        return np.asarray(residuals, dtype=float), (sizes if made is None else made)

    def collect_consistency_residuals(self, references, indices) -> np.ndarray:
        """Preserve integrated quantities while satisfying algebraic equations."""
        if self.wide is not None:
            return self._wide_rows(0.0, indices=indices, references=references)[0]
        residuals = []
        owner = None
        derivatives = None
        for i in indices:
            item = self.transient_items[i]
            if item.force_steady:
                if item.owner is not owner:
                    owner = item.owner
                    derivatives = self._component_transient_derivatives(owner)
                residuals.append(self._derivative_value(item, derivatives))
            else:
                reference = references[i]
                residuals.append((float(item.state.value) - reference) / max(abs(reference), 1.0))
        self._collect_algebraic_residuals(residuals.append)
        return np.asarray(residuals, dtype=float)

    def _wide_derivative(self, item: TransientItem, derivatives: list[Any]) -> np.ndarray:
        """The rate of each number of an integrated State, as ``collect_residuals`` reads it."""
        if item.size is None:
            return np.array([self._derivative_value(item, derivatives)], dtype=float)
        if len(derivatives) <= item.derivative_index:
            raise SolverSetupError(
                f"{item.owner.name}: dynamics derivative changed length during the solve. "
                f"Expected at least {item.derivative_index + 1} entries."
            )
        derivative = derivatives[item.derivative_index]
        if is_state_like(derivative):
            derivative = derivative.value
        try:
            rates = np.asarray(derivative, dtype=float)
        except (TypeError, ValueError):
            raise SolverSetupError(
                f"{item.owner.name}: dynamics derivative[{item.derivative_index}] of {item.state_label} "
                f"must be numbers. Got {type(derivative).__name__}.") from None
        if rates.size == 1:
            return np.full(item.size, float(rates.reshape(())))
        if rates.size != item.size:
            raise SolverSetupError(
                f"{item.owner.name}: dynamics derivative[{item.derivative_index}] gives {rates.size} rates "
                f"for the {item.size} numbers of {item.state_label}.")
        return rates.reshape(item.size)

    def _wide_rows(self, dt: float, sizes=None, held=False, indices=None, references=None):
        """``collect_residuals``, ``collect_held_residuals`` and ``collect_consistency_residuals``
        where a State holds an array: its rows are worked out together, each as for one number."""
        parts, made = [], []
        owner = None
        derivatives = None
        row = 0
        chosen = None if indices is None else set(indices)
        for position, item in enumerate(self.transient_items):
            count = 1 if item.size is None else item.size
            if chosen is not None and position not in chosen:
                row += count
                continue
            if item.owner is not owner:
                owner = item.owner
                derivatives = self._component_transient_derivatives(owner)
            if chosen is not None and not item.force_steady:
                reference = np.ravel(np.asarray(references[position], dtype=float))
                state = np.ravel(np.asarray(item.state.value, dtype=float))
                parts.append((state - reference) / np.maximum(np.abs(reference), 1.0))
                row += count
                continue
            derivative = self._wide_derivative(item, derivatives)
            if item.force_steady:
                parts.append(derivative)
                made.append(np.ones(count))
                row += count
                continue
            state = np.ravel(np.asarray(item.state.value, dtype=float))
            previous = np.ravel(np.asarray(item.state.previous, dtype=float))
            flux = dt * derivative
            if sizes is None:
                size = np.maximum(np.maximum(np.abs(state), np.abs(previous)), np.maximum(np.abs(flux), 1.0))
                made.append(size)
            else:
                size = sizes[row:row + count]
            parts.append(((state - previous - flux) / size) / dt if dt > 0.0 or held else derivative)
            row += count
        algebraic: list[float] = []
        self._collect_algebraic_residuals(algebraic.append)
        parts.append(np.asarray(algebraic, dtype=float))
        rows = np.concatenate(parts)
        if not held:
            return rows, None
        return rows, (sizes if sizes is not None else np.concatenate(made) if made else np.zeros(0))

    def _collect_algebraic_residuals(self, append) -> None:
        append_residuals = self._append_residuals
        for component in self.algebraic_residual_owners:
            for _, residual in self._component_balance_equations(component, _balance_entries):
                append_residuals(residual, append)

        for balance in self.balance_residual_owners:
            if isinstance(balance.variable, StateArray):
                for equation in balance_object_equations(balance):
                    append_residuals(equation.residual, append)
            else:
                append_residuals(balance._residual, append)

    def validate_residual_count(self, residuals: np.ndarray) -> None:
        """Fail early if there are fewer equations than unknowns."""
        if len(residuals) < len(self.iteration_variables):
            error = SolverSetupError("There are fewer equations than unknowns.")
            error._attempt = (self, {})
            raise error

    def _collect_all_state_refs(self) -> tuple[Any, ...]:
        return self._discover_state_refs((), include_time=True)

    def _setup_settling_groups(self) -> None:
        self._settling_plan = CompactStatePlan(self.state_refs, self.component_list + self.balance_list)

    def _collect_state_values_compact(self) -> list[float | None]:
        """Snapshot non-iteration States in cached reference order."""
        result = [None] * len(self.state_refs)
        self._settling_plan.fill(result)
        return result

    def _collect_state_values_compact_change(
        self,
        previous_values: list[float | None],
        output_values: list[float | None],
    ) -> float:
        """Update a reusable snapshot while calculating the fixed-point change."""
        self._settling_plan.fill(output_values)
        max_change = 0.0
        for value, previous in zip(output_values, previous_values):
            if value is None:
                continue
            if isinstance(value, np.ndarray):
                max_change = max(max_change, array_state_change(previous, value))
                continue
            if previous is None:
                change = abs(value)
            else:
                scale = max(abs(value), 1.0)
                change = abs(value - previous) / scale
            if change > max_change:
                max_change = change
        return max_change
