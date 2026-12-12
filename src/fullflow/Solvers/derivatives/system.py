"""Rate evaluation bound to the equations of one network."""

from __future__ import annotations

import math
import weakref
from contextlib import contextmanager

import numpy as np

from fullflow.Exceptions import DerivativeError, FullFlowConfigurationError
from fullflow.Solvers.evaluation import DerivedStateEvaluator
from fullflow.System.Component import Component
from fullflow.System.expressions import HistoryReference
from fullflow.System.State import State, is_state_like
from fullflow.System.StateArray import StateArray

from .coupled import CoupledRates, RatesChanged
from .evaluation import Evaluation
from .expression import DerivativeExpression, RateUnavailable, operands, walk
from .taylor import CoefficientCycle


_bound = weakref.WeakSet()
_bindings = [0]


def binding_count():
    return _bindings[0]


def bound_systems():
    """Return live rate systems, most recently bound first."""
    return sorted(_bound, key=lambda system: -system.binding)


def rate_system(network):
    """Return the rate system owned by a network."""
    system = network.__dict__.get('_rates')
    if system is None:
        system = network._rates = RateSystem(network)
    return system


def _same(a, b):
    if a is b:
        return True
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return isinstance(a, np.ndarray) and isinstance(b, np.ndarray) and np.array_equal(a, b)
    return type(a) is type(b) and a == b


class _WriteObserver:
    active = True

    def __init__(self):
        self.written = set()

    def record(self, state):
        self.written.add(id(state))


class Structure:
    """Equation layout of one solver cache, prepared when a derivative is first read."""

    def __init__(self, system, cache):
        self.cache = cache
        self.time = system.network.time
        self.known = system.known
        self.transient = hasattr(cache, 'transient_items')
        self.variables = tuple(cache.iteration_variables)
        self.components = tuple(
            cache.component_list if self.transient else cache.active_component_list
        )
        self.evaluates = any(
            type(component).evaluate_states is not Component.evaluate_states
            for component in self.components
        )
        self.direct = {}
        self.entry_sizes = {}
        self.integrated = []
        self.forced = []
        self._groups = {}
        self._persistent = {}
        self._constants = {}
        self._collect_dynamics(system)
        self.unknown = {
            id(state): index for index, state in enumerate(self.variables)
            if id(state) not in self.direct
        }
        # State common to successive operating points of the coupled solve.
        self.expanded = False
        self.feedback = {}
        self.leaves = {}
        self.accepted_errors = {}
        self.matrices = None
        self.stale = 0
        self.previous = None
        # Components that hold commands keep accepted values; others difference them.
        self.frozen = False
        self.callables = tuple(
            self._holding(component.evaluate_states) if self._holds_history(component)
            else component.evaluate_states
            for component in self.components
        ) if self.transient else None
        self.history = ()
        self.recursive = frozenset()
        self.assigns_equations = False
        self.written = self._trace_writes(system)
        self.inputs = tuple(
            state for identity, state in self.known.items()
            if type(state) is State and state._expr is None and identity not in self.written
            and state is not self.time
        )

    def _collect_dynamics(self, system):
        """Map integrated quantities to entries of their component's ``dynamics``."""
        if self.transient:
            forced = {id(item.owner) for item in self.cache.transient_items if item.force_steady}
        else:
            forced = {id(component) for component in self.components}
        for owner in self.components:
            if type(owner).dynamics is Component.dynamics:
                continue
            for index, entry in enumerate(owner.dynamics or ()):
                variable = entry[0]
                state = entry[1] if len(entry) == 3 else variable
                if id(owner) in forced:
                    self.forced.append((owner, index))
                    continue
                self.integrated.append((owner, index, state))
                if isinstance(state, StateArray):
                    self.entry_sizes[id(owner), index] = state.size
                    for position, member in enumerate(state._flat_members):
                        self.direct[id(member)] = owner, index, position
                else:
                    self.direct[id(state)] = owner, index

    def _holds_history(self, component):
        return (callable(getattr(type(component), 'apply_commands', None))
                or self.cache._is_sensor_anchor_owner(component))

    def _holding(self, evaluate_states):
        def evaluate():
            previous, self.frozen = self.frozen, True
            try:
                evaluate_states()
            finally:
                self.frozen = previous
        return evaluate

    def evaluate_equations(self):
        """Run equation properties, which can also assign States."""
        for component in self.components:
            component.dynamics
            component.balances

    def set_timestep(self, dt):
        for set_context in self.cache._transient_context_hooks:
            set_context(dt=dt)

    def _trace_history(self):
        """Find States whose accepted values are used by component evaluation."""
        states = {id(state): state for state in self.known.values() if type(state) is State}
        read, shift = {}, [0.0]

        def reference(state, stored):
            def previous():
                if self.frozen:
                    return stored
                read[id(state)] = state
                value = state.value
                if state is self.time:
                    return value - 1.0
                return value + shift[0] * (1.0 + abs(value)) if shift[0] else value
            return HistoryReference(previous)

        def evaluate():
            for evaluate_states in self.callables:
                try:
                    evaluate_states()
                except Exception:
                    continue

        for state in states.values():
            state._previous = reference(state, state._previous)
        self.set_timestep(1.0)
        evaluate()
        self.history = tuple(read.values())
        if not read:
            return
        recursive = set()
        for amount in (1e3, -1e3, 1e-6, -1e-6):
            shift[0] = 0.0
            evaluate()
            before = {key: np.copy(state.value) for key, state in read.items()}
            shift[0] = amount
            evaluate()
            recursive |= {key for key, state in read.items()
                          if state is not self.time and not np.array_equal(state.value, before[key])}
            for key, state in read.items():
                if state._expr is None:
                    state.value = float(before[key]) if np.ndim(before[key]) == 0 else before[key]
        self.recursive = frozenset(recursive)

    def _trace_writes(self, system):
        """Find States assigned by command and component evaluation."""
        cache = self.cache
        plain = [state for state in self.known.values() if type(state) is State and state._expr is None]
        observer = _WriteObserver()
        previous = [(state, state._iteration_observer) for state in plain]
        checkpoint = system.checkpoint()
        discovering, system.discovering = system.discovering, True
        try:
            for state in plain:
                state._iteration_observer = observer
            if self.transient:
                cache.apply_sequence_commands(float(self.time.value))
            system.settle(cache)
            settled = set(observer.written)
            self.evaluate_equations()
            self.assigns_equations = observer.written != settled
            if self.transient:
                self._trace_history()
            written = observer.written
        except Exception:
            # Sampling identifies constants when a complete trace is unavailable.
            written = {id(state) for state in plain}
        finally:
            for state, value in previous:
                state._iteration_observer = value
            system.discovering = discovering
            checkpoint.restore()
        return written - {id(state) for state in self.variables}

    def outputs(self):
        """Return numeric States assigned by component evaluation."""
        for identity in self.written:
            state = self.known.get(identity)
            value = getattr(state, '_value', None)
            if state._expr is None and (type(value) is float or (
                    type(value) is np.ndarray and value.dtype.kind == 'f')):
                yield state

    def is_constant(self, state):
        """Return whether an assigned State is fixed during network evaluation."""
        identity = id(state)
        if identity in self.written:
            return False
        found = self._constants.get(identity)
        if found is None:
            if identity not in self.known:
                for system in _bound:
                    if system.cache is not self.cache and system.varies(state):
                        raise DerivativeError('A derivative cannot combine States solved by different networks.')
            self._constants[identity] = state, state._value
            return True
        if _same(found[1], state._value):
            return True
        self.written.add(identity)
        return False

    def group_entry(self, group):
        """Return the rate entry shared by every member of a StateArray."""
        found = self._groups.get(id(group))
        if found is None:
            entries = [self.direct.get(id(member)) for member in group._flat_members]
            entry = None
            if entries and entries[0] is not None and len(entries[0]) == 3 and all(
                item is not None and len(item) == 3 and item[0] is entries[0][0] and item[1] == entries[0][1]
                for item in entries
            ):
                positions = np.asarray([item[2] for item in entries])
                entry = entries[0][0], entries[0][1], positions
            found = self._groups[id(group)] = group, entry
        return found[1]

    def is_persistent(self, kind, owner, index, source):
        """Check that an equation entry has no opaque operand recreated on each read."""
        key = kind, id(owner), index
        found = self._persistent.get(key)
        if found is None:
            found = self._persistent[key] = self._has_persistent_operands(source)
        return found

    def _has_persistent_operands(self, source):
        stack = [source]
        while stack:
            item = stack.pop()
            if isinstance(item, StateArray):
                stack.extend(item._flat_members)
                continue
            if id(item) in self.known:
                continue
            expression = getattr(item, '_expr', None)
            if not isinstance(item, State):
                return False
            if expression is not None:
                children = operands(expression)
                if children is None:
                    return False
                stack.extend(children)
            elif is_state_like(item._value):
                stack.append(item._value)
        return True


class RateSystem:
    """Evaluate State derivatives for the solver most recently bound to a network."""

    def __init__(self, network):
        self.network = network
        self.cache = None
        self.binding = 0
        self.discovering = False
        self.active_owners = set()
        self.active = None
        self.reads = None
        self.simultaneous = False
        self.statistics = dict.fromkeys(
            ('network_samples', 'matrix_builds', 'factorizations', 'operating_points', 'iterations'), 0)
        self._known = None
        self._structure = None
        self._solution = None
        self._shared = None

    def __reduce__(self):
        # Solver bindings are rebuilt by the next solve of a copied network.
        return type(None), ()

    @contextmanager
    def discovery(self, cache):
        """Provide provisional rates while ``cache`` collects its equations, then use it."""
        previous = self.discovering
        self.discovering = True
        self.bind(self.cache)
        try:
            yield
        finally:
            self.discovering = previous
        self.bind(cache)

    def bind(self, cache):
        """Evaluate rates with the equations of one solver cache."""
        _bindings[0] += 1
        self.binding = _bindings[0]
        self.cache = cache
        self._known = None
        self.invalidate()
        _bound.add(self)

    def invalidate(self):
        """Discard the equation layout after the active equations change."""
        self._structure = None
        self._solution = None
        self.simultaneous = False

    def couple(self):
        """Solve rates read by component evaluation together with its outputs.

        Returns ``False`` when no rate was read or the rates are already coupled.
        """
        if self.reads != self.binding or self.simultaneous or self.active is not None or self.discovering:
            return False
        self.simultaneous = True
        self._solution = None
        return True

    def advance(self):
        """Discard coefficients when an accepted point or command mode changes."""
        self._solution = None

    @property
    def known(self):
        if self._known is None:
            self._known = {id(state): state for state in walk((self.network,), networks=True)}
            if self.cache is not None:
                for state in self.cache.iteration_variables:
                    self._known.setdefault(id(state), state)
        return self._known

    def owns(self, state):
        return id(state) in self.known

    def varies(self, state):
        """Return whether a solve of this network changes a State."""
        structure = self._structure
        identity = id(state)
        if structure is None or identity not in self.known:
            return False
        return identity in structure.written or any(state is variable for variable in structure.variables)

    @property
    def structure(self):
        cache = self.cache
        if cache is None:
            raise RateUnavailable('A State derivative requires a solved network operating point.')
        if not cache.is_current() and not self.discovering:
            checkpoint = self.checkpoint(current=False)
            cache.ensure_current()
            checkpoint.version = self.network.version
            checkpoint.restore()
        if self._structure is None:
            self._structure = Structure(self, cache)
        return self._structure

    def checkpoint(self, current=True):
        from fullflow.Solvers.linearization.checkpoints import OperatingCheckpoint

        return OperatingCheckpoint(self.network, self.cache if current else None, capture_signature=False)

    def settle(self, cache, callables=None):
        """Evaluate components at the assigned States until their outputs stop changing."""
        evaluator = DerivedStateEvaluator(lambda: cache)
        transient = hasattr(cache, 'transient_items')
        original = cache.evaluate_state_callables
        if callables is not None:
            cache.evaluate_state_callables = callables
        try:
            change = evaluator.run(50, 1e-10, cache, transient=transient)
            # Changes at rounding level do not decrease with further passes.
            if change > 1e-13:
                try:
                    evaluator.run(20, 1e-14, cache, transient=transient)
                except FullFlowConfigurationError:
                    pass
        finally:
            cache.evaluate_state_callables = original

    @contextmanager
    def fixed_point(self):
        """Share coefficients between reads while the network values do not change."""
        if self._shared is not None or not DerivativeExpression.created:
            yield
            return
        self._shared = [None]
        try:
            yield
        finally:
            self._shared = None

    def read(self, expression):
        if self.discovering:
            return self._provisional(expression)
        if self.active is not None:
            return self.active.live_rate(expression)
        self.reads = self.binding
        if expression.implicit != self.binding and not self.simultaneous:
            try:
                return self.explicit(expression)
            except CoefficientCycle:
                expression.implicit = self.binding
        return self._coupled(expression)

    def explicit(self, expression):
        """Evaluate a derivative that needs only declared rates and live expressions."""
        shared = self._shared
        if shared is None or self.active is not None:
            evaluation = Evaluation(self, self.structure)
        else:
            evaluation = shared[0]
            if evaluation is None:
                evaluation = shared[0] = Evaluation(self, self.structure)
        order = expression.order
        return self.finish(evaluation.node(expression.root)[order], order)

    def _coupled(self, expression):
        structure = self.structure
        if self.simultaneous:
            structure.expanded = True
        point = self._point(structure)
        solution = self._solution
        if solution is None or solution.point != point or solution.structure is not structure:
            solution = self._solution = CoupledRates(self, structure, point)
            self.statistics['operating_points'] += 1
        owners, self.active_owners = self.active_owners, set()
        try:
            for _ in range(64):
                self.active = solution
                try:
                    value = solution.derivative_value(expression)
                    return self.finish(value, expression.order)
                except RatesChanged:
                    solution.restore()
                    solution = self._solution = CoupledRates(self, structure, point)
                except Exception:
                    # A signal raised inside a component may have been replaced.
                    if not solution.changed:
                        self._solution = None
                        raise
                    solution.restore()
                    solution = self._solution = CoupledRates(self, structure, point)
            raise DerivativeError(
                'Derivative references used by the equations changed during evaluation. '
                'Create them once before solving.'
            )
        finally:
            solution.restore()
            self.active = None
            self.active_owners = owners

    def _point(self, structure):
        values = [float(structure.time.value)]
        for state in structure.variables:
            values.append(float(state.value))
        for state in structure.inputs:
            value = state._value
            if isinstance(value, np.ndarray) and not value.dtype.hasobject:
                values.append((value.shape, value.tobytes()))
            elif type(value) in (float, bool, str, int):
                values.append(value)
        return tuple(values)

    def _provisional(self, expression):
        """Return a correctly shaped rate while the equations are being collected."""
        value = expression.root.value
        shape = np.shape(value)
        return np.zeros(shape) if shape else 0.0

    @staticmethod
    def finish(value, order):
        value = value * math.factorial(order)
        if np.ndim(value) == 0:
            value = float(value)
            if math.isfinite(value):
                return value
        else:
            value = np.array(value, dtype=float)
            if np.all(np.isfinite(value)):
                return value
        raise DerivativeError('A State derivative is not finite at the current operating point.')
