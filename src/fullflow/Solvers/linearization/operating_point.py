"""Evaluate and validate nonlinear operating points for linearization."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np

from fullflow.Engine.scipy_parts import optimize

from fullflow.Solvers.equations import (
    component_dynamics,
    component_balances,
    balance_object_equations,
)
from fullflow.Solvers.state_copy import NetworkStateSnapshot
from fullflow.System.State import is_assignable_state_like, is_state_like


class OperatingPointError(RuntimeError):
    """An operating point cannot be evaluated consistently."""


def _number(value):
    """Convert a state-like value to a finite scalar."""
    if is_state_like(value):
        value = value.value
    elif callable(value):
        value = value()
    result = float(value)
    if not np.isfinite(result):
        raise OperatingPointError(f"Non-finite equation value: {result!r}.")
    return result


def _flat_values(nodes):
    """Values of the quantities whose rates ``nodes`` give, as one flat array."""
    parts = []
    for node in nodes:
        value = node.source.value
        if is_state_like(value):
            value = value.value
        array = np.asarray(value, dtype=float).ravel()
        if not np.all(np.isfinite(array)):
            raise OperatingPointError("Non-finite value of a quantity whose rate is read.")
        parts.append(array)
    return np.concatenate(parts) if parts else np.zeros(0)


from .checkpoints import OperatingCheckpoint as EvaluationSnapshot


class _DeclaredRate:
    """Current rate of a State whose dynamics declare it as a plain value."""

    def __init__(self, owner, state):
        self.owner = owner
        self.state = state

    @property
    def value(self):
        for eq in component_dynamics(self.owner):
            if eq.state is self.state:
                return _number(eq.derivative)
        raise OperatingPointError("A dynamic State is no longer declared by its component.")


@dataclass(frozen=True)
class OperatingPointResult:
    time: float
    states: tuple[str, ...]
    algebraic: tuple[str, ...]
    x: np.ndarray
    xdot: np.ndarray
    z: np.ndarray
    residuals: np.ndarray
    outputs: np.ndarray


class OperatingPointEvaluator:
    """Evaluate frozen storage states with active algebraic balances satisfied."""

    def __init__(self, solver):
        self.solver = solver
        self.network = solver.network
        self.transient = hasattr(solver, "step_solver")
        self._check_source()
        self.cache = solver._cache()
        self.version = self.network._version
        self.components = tuple(self.cache.active_component_list if not self.transient else self.cache.component_list)
        self.dynamic = tuple(
            eq for component in self.components for eq in component_dynamics(component)
        )
        self.balances = tuple(
            eq for component in self.components
            for eq in self._component_balances(component)
        ) + tuple(
            eq for balance in self.cache.balance_list
            for eq in balance_object_equations(balance)
        )
        self.variables = tuple(eq.variable for eq in self.dynamic + self.balances)
        self.states = tuple(eq.state for eq in self.dynamic)
        self.state_labels = tuple(self.cache.state_label(eq.owner, eq.state) for eq in self.dynamic)
        self.balance_labels = tuple(self.cache.state_label(eq.owner, eq.variable) for eq in self.balances)
        self._validate_equations()
        self._equation_keys = tuple(
            (id(eq.owner), id(eq.variable), id(eq.state) if hasattr(eq, "state") else None)
            for eq in self.dynamic + self.balances
        )
        self._trial_snapshot = None
        self._trial_inputs = {}
        self.snapshot = EvaluationSnapshot(self.network, self.cache)
        self.mode_signature = self.snapshot.modes
        self._dependencies = self._trace_dependencies()
        self._moved_by = {}
        try:
            from fullflow.Solvers.rates import SuppliedRates

            with self._linear_rates(supplied=SuppliedRates()):
                self.solver.evaluator.run(max_passes=12, tolerance=1e-10)
            if self.snapshot.mode_signature() != self.mode_signature:
                raise OperatingPointError("An operating mode changed during baseline evaluation.")
            self.x0 = np.array([_number(state) for state in self.states], dtype=float)
            self.w0 = np.array([_number(variable) for variable in self.variables], dtype=float)
            self.time = float(self.network.time.value)
        finally:
            self.snapshot.restore()

    def _declared_rates(self):
        return {
            id(eq.state): eq.derivative if is_state_like(eq.derivative) else _DeclaredRate(eq.owner, eq.state)
            for eq in self.dynamic
        }

    def _trace_dependencies(self):
        """States each component reads and writes, or None when tracing fails."""
        from fullflow.Engine.program import trace_components
        from fullflow.Solvers.rates import linearizing

        try:
            with linearizing(self.network, self._declared_rates(), moved=frozenset()):
                return trace_components(self.components)
        except Exception:
            return None
        finally:
            self.snapshot.restore()

    def _moved(self, inputs):
        """Everything whose rate is not known to be 0 at the operating point.

        That is whatever the solve variables, dynamic states and ``inputs`` can
        change and, in a transient, whatever follows time or a Sequence command.
        """
        trace = self._dependencies
        if trace is None:
            return None
        key = frozenset(map(id, inputs))
        moved = self._moved_by.get(key)
        if moved is None:
            moved = set(self.variables) | set(self.states) | set(inputs)
            if self.transient:
                moved.add(self.network.time)
                for sequence in self.network._sequence_components():
                    moved.add(sequence.target)
                    moved.update(entry.target for entry in sequence._command_list)
            changed = True
            while changed:
                changed = False
                for component in self.components:
                    writes = trace.writes.get(id(component), ())
                    if (writes and not moved.issuperset(writes)
                            and not moved.isdisjoint(trace.reads.get(id(component), ()))):
                        moved.update(writes)
                        changed = True
            moved = self._moved_by[key] = frozenset(moved)
        return moved

    @contextmanager
    def _linear_rates(self, inputs=(), supplied=None):
        """Declared rates follow perturbations and constant quantities have rate 0.

        Rates of other changing quantities come from ``supplied``; without it they
        are unsupported.
        """
        from fullflow.Exceptions import DerivativeError
        from fullflow.Solvers.rates import linearizing

        try:
            with linearizing(self.network, self._declared_rates(), moved=self._moved(inputs),
                             supplied=supplied):
                yield
        except DerivativeError as error:
            raise OperatingPointError(str(error)) from error

    def _check_source(self):
        """Validate that a solved operating point is available."""
        source = getattr(self.solver, "_linearization_source", None)
        if source is None:
            raise OperatingPointError("A successful solve is required before linearization.")
        try:
            source.validate()
        except ValueError as error:
            raise OperatingPointError(str(error)) from error
        if self.transient:
            rows = self.solver.step_diagnostics
            if not rows:
                raise OperatingPointError("Transient requires an accepted timestep before analysis.")
        elif getattr(self.solver, "_last_success_kind", None) not in ("solve", "forced_steady_time_sweep"):
            if not (
                getattr(self.solver, "_last_success_kind", None) == "static"
                and not self.solver._cache().iteration_variables
            ):
                raise OperatingPointError("SteadyState requires a successful nonlinear solve before analysis.")


    def _component_balances(self, component):
        """Return the balances owned by a component."""
        method = getattr(self.cache, "_component_balance_equations", None)
        return method(component) if method is not None else component_balances(component)

    def _validate_equations(self):
        """Validate the operating-point equation structure."""
        ids = [id(variable) for variable in self.variables]
        if len(ids) != len(set(ids)):
            raise OperatingPointError("Dynamic and algebraic equations share a solve variable.")
        if len({id(state) for state in self.states}) != len(self.states):
            raise OperatingPointError("The same conserved state is integrated more than once.")
        for variable in self.variables:
            if not is_assignable_state_like(variable):
                raise OperatingPointError("Operating-point solve variables must be writable States.")
        if set(ids) != {id(v) for v in self.cache.iteration_variables}:
            raise OperatingPointError("Active equation variables do not match the solver's iteration variables.")

    def _check_configuration(self):
        """Validate the solver configuration for linearization."""
        if self.network._version != self.version:
            raise OperatingPointError("Network structure changed. Solve again before analysis.")
        if tuple(self.cache.iteration_variables) != self.variables:
            raise OperatingPointError("Solver equation ordering changed. Solve again before analysis.")

    def _equations(self):
        """Assemble the operating-point equations and variables."""
        dynamics = tuple(eq for c in self.components for eq in component_dynamics(c))
        balances = tuple(eq for c in self.components for eq in self._component_balances(c)) + tuple(
            eq for b in self.cache.balance_list for eq in balance_object_equations(b)
        )
        keys = tuple(
            (id(eq.owner), id(eq.variable), id(eq.state) if hasattr(eq, "state") else None)
            for eq in dynamics + balances
        )
        if keys != self._equation_keys:
            raise OperatingPointError("The active equation set changed during evaluation.")
        return dynamics, balances

    def evaluate_raw(self, variables=None, inputs=None, outputs=None, rates=None, time=None):
        """Evaluate physical states, derivatives, balances and outputs at fixed coordinates.

        With ``rates`` (a ``SuppliedRates``) the values of the quantities whose rates
        were read are returned as a fifth array, and outputs are evaluated with the
        supplied rates. ``time`` replaces the network time.
        """
        self._check_configuration()
        variables = self.w0 if variables is None else np.asarray(variables, dtype=float)
        if variables.shape != self.w0.shape:
            raise OperatingPointError("Invalid iteration-coordinate vector.")
        inputs = {} if inputs is None else dict(inputs)
        outputs = () if outputs is None else tuple(outputs)
        try:
            self.snapshot.restore()
            if time is not None:
                self.network.time.value = float(time)
            for state, value in inputs.items():
                state.value = float(value)
            for state, value in zip(self.variables, variables):
                state.value = float(value)
            if rates is not None:
                rates.declared.clear()
            with self._linear_rates(inputs, rates):
                self.solver.evaluator.run(max_passes=12, tolerance=1e-10)
                if rates is not None:
                    self._settle(rates)
                for state, value in inputs.items():
                    if not np.isclose(_number(state), float(value), rtol=1e-12, atol=0):
                        raise OperatingPointError("An evaluated component overwrote a prescribed input.")
                dynamics, balances = self._equations()
                if self.snapshot.mode_signature() != self.mode_signature:
                    raise OperatingPointError("An operating mode changed during a perturbation.")
                x = np.asarray([_number(eq.state) for eq in dynamics])
                f = np.asarray([_number(eq.derivative) for eq in dynamics])
                g = np.asarray([_number(eq.residual) for eq in balances])
                if rates is not None:
                    y = np.asarray([_number(item) for item in outputs])
                    q = _flat_values(rates.nodes)
                    return x, f, g, y, q
            return x, f, g, np.asarray([_number(item) for item in outputs])
        except OperatingPointError:
            raise
        except Exception as error:
            raise OperatingPointError(f"Equation evaluation failed: {error}") from error
        finally:
            self.snapshot.restore()

    def _settle(self, rates):
        """Evaluate again until every declared rate read equals its owner's final value."""
        for _ in range(12):
            if not rates.stale():
                return
            rates.declared.clear()
            self.solver.evaluator.run(max_passes=12, tolerance=1e-10)
        raise OperatingPointError("The rates of integrated States read by the equations did not settle.")

    def _residual(self, w, x):
        """Evaluate operating-point residuals for trial variables."""
        self._trial_snapshot.restore()
        for state, value in zip(self.variables, w):
            state.value = float(value)
        with self._linear_rates(self._trial_inputs):
            self.solver.evaluator.run(max_passes=12, tolerance=1e-10)
            for state, expected in self._trial_inputs.items():
                if _number(state) != expected:
                    raise OperatingPointError("An evaluated component overwrote a prescribed input.")
            dynamics, balances = self._equations()
            if self.snapshot.mode_signature() != self.mode_signature:
                raise OperatingPointError("An operating mode changed during a perturbation.")
            stored = [(_number(eq.state) - target) / max(abs(target), 1.0) for eq, target in zip(dynamics, x)]
            residuals = [_number(eq.residual) for eq in balances]
        return np.asarray(stored + residuals, dtype=float)

    def evaluate(
        self,
        states: Sequence[float] | None = None,
        inputs: Mapping | None = None,
        outputs: Sequence | None = None,
    ) -> OperatingPointResult:
        """Resolve algebraic variables without advancing the conserved states."""
        self._check_configuration()
        target = np.array(self.x0 if states is None else states, dtype=float)
        if target.shape != self.x0.shape or not np.all(np.isfinite(target)):
            raise OperatingPointError("Invalid conserved-state vector.")
        inputs = {} if inputs is None else dict(inputs)
        outputs = () if outputs is None else tuple(outputs)
        if any(not is_assignable_state_like(state) for state in inputs):
            raise OperatingPointError("Inputs must be independent writable States.")
        registered = {id(s) for s in self.cache.iteration_variables}
        registered.update(id(s) for s in getattr(self.cache, "state_refs", ()))
        registered.update(id(s) for s in self.states)
        if any(id(state) not in registered for state in inputs):
            raise OperatingPointError("Every input must belong to the active network.")
        if any(id(state) in {id(v) for v in self.variables + self.states} for state in inputs):
            raise OperatingPointError("An input cannot also be a dynamic state or solver variable.")
        try:
            self.snapshot.restore()
            for state, value in inputs.items():
                state.value = float(value)
            self._trial_snapshot = EvaluationSnapshot(self.network, self.cache)
            self._trial_inputs = {state: _number(state) for state in inputs}
            w0 = self.w0.copy()
            baseline_residuals = self._residual(w0, target)
            if len(baseline_residuals) != len(w0):
                raise OperatingPointError("Frozen operating point requires matching numbers of equations and variables.")
            bounds = (
                np.asarray([v.lower_bound for v in self.variables], dtype=float),
                np.asarray([v.upper_bound for v in self.variables], dtype=float),
            )
            if len(w0):
                if np.any(w0 < bounds[0]) or np.any(w0 > bounds[1]):
                    raise OperatingPointError("Current solve variables violate their bounds.")
                sol = optimize.least_squares(
                    lambda w: self._residual(w, target),
                    w0, bounds=bounds, method="trf", jac="3-point",
                    ftol=1e-12, xtol=1e-12, gtol=1e-12,
                    max_nfev=200,
                )
                if not sol.success:
                    raise OperatingPointError(f"Algebraic solve failed: {sol.message}")
                residuals = self._residual(sol.x, target)
            else:
                residuals = self._residual([], target)
            if np.any(np.abs(residuals) > 1e-6):
                raise OperatingPointError(f"Operating-point residual too large: {np.max(np.abs(residuals)):.4g}.")
            dynamics, balances = self._equations()
            if self.snapshot.mode_signature() != self.mode_signature:
                raise OperatingPointError("An operating mode changed during a perturbation.")
            derivatives = np.asarray([_number(eq.derivative) for eq in dynamics], dtype=float)
            values = np.asarray([_number(item) for item in outputs], dtype=float)
            z = np.asarray([_number(eq.variable) for eq in balances], dtype=float)
            return OperatingPointResult(
                self.time, self.state_labels, self.balance_labels,
                target.copy(), derivatives, z, residuals.copy(), values,
            )
        except OperatingPointError:
            raise
        except Exception as error:
            raise OperatingPointError(f"Operating-point evaluation failed: {error}") from error
        finally:
            self.snapshot.restore()
            self._trial_snapshot = None
            self._trial_inputs = {}
