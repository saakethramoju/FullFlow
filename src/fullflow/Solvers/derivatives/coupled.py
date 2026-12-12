"""Taylor coefficients of coupled, implicit and opaque network quantities.

Solver unknowns ``y(t)`` satisfy algebraic rows ``g(y, t) = 0`` and flow rows
``d/dt phi(y, t) = psi(y, t)``. Differentiating the rows at a fixed point gives
one linear system per order. Its matrix depends only on the operating point, so
every order shares the same partial derivatives:

    g_k = 0                       with respect to y_k
    phi_k - psi_(k-1) / k = 0     with respect to y_k and y_(k-1)

Rates read by opaque component code become additional unknowns. Structural
offsets determine which differentiated rows resolve each unknown, so algebraic
constraints on integrated quantities are handled as well.
"""

from __future__ import annotations

import math
from functools import partial

import numpy as np
from scipy import linalg, sparse
from scipy.optimize import linear_sum_assignment
from scipy.sparse.linalg import splu

from fullflow.Exceptions import DerivativeError
from fullflow.Solvers.equations import _as_list
from fullflow.System.Component import Component
from fullflow.System.StateArray import StateArray
from fullflow.System.expressions import HistoryReference

from . import taylor
from .evaluation import Evaluation, entry_value, numeric
from .sampling import curve_coefficient, directional_derivative, forward_coefficient


_EPS = np.finfo(float).eps


class RatesChanged(DerivativeError):
    """The set of implicit rates grew; evaluation must restart."""


class _OrderRequired(Exception):
    """An unknown coefficient must be resolved before evaluation can continue.

    ``index`` and ``order`` name the coefficient when one unknown is demanded;
    ``None`` requests every unknown through the next stage.
    """

    def __init__(self, index=None, order=None):
        super().__init__()
        self.index = index
        self.order = order


class Unknown(taylor.Node):
    """A solver variable or implicit rate stored in the coupled solution."""

    __slots__ = ('solution', 'index', 'shape')

    def __init__(self, solution, index, shape=None):
        super().__init__()
        self.solution = solution
        self.index = index
        self.shape = shape

    def __getitem__(self, order):
        solution = self.solution
        if np.any(solution.resolved[self.index] <= order) and solution.unresolved is None:
            raise _OrderRequired(self.index, order)
        value = solution.coefficient(order, self.index)
        if self.shape is None:
            return float(value)
        return value.reshape(self.shape) if self.shape else float(value[0])


class Sampled(taylor.Node):
    """Coefficients of one opaque quantity sampled along the network trajectory."""

    __slots__ = ('evaluation', 'key', 'shape')

    def __init__(self, evaluation, key, shape):
        super().__init__()
        self.evaluation = evaluation
        self.key = key
        self.shape = shape

    def next(self, k):
        leaf = self.evaluation.structure.leaves[self.key]
        part = self.evaluation.sample(k, leaf)[leaf.slice]
        if not leaf.demanded and (self.shape or math.isnan(part[0])) and np.any(np.isnan(part)):
            self.evaluation.demand(leaf)
            part = self.evaluation.sample(k, leaf)[leaf.slice]
        return part.reshape(self.shape) if self.shape else float(part[0])


class Leaf:
    """An opaque quantity read at every sampled point."""

    __slots__ = ('kind', 'owner', 'index', 'slice', 'size', 'demanded')

    def __init__(self, kind, owner, index, size, demanded=True):
        self.kind = kind
        self.owner = owner
        self.index = index
        self.size = size
        self.slice = None
        self.demanded = demanded


class TrajectoryEvaluation(Evaluation):
    """Coefficients along the local solution trajectory."""

    def __init__(self, solution):
        super().__init__(solution.system, solution.structure)
        self.solution = solution
        self.samples = {}
        self.partial_samples = {}
        if self.structure.expanded:
            self.direct = {}

    def time(self):
        return taylor.Time(self.solution.time)

    def value(self, source):
        # Sampling leaves the network displaced until the solution is restored.
        base = self.solution.base
        if isinstance(source, StateArray):
            return np.array([base[id(member)] for member in source._flat_members]).reshape(source.shape)
        return base[id(source)]

    def unknown(self, source, index):
        return Unknown(self.solution, self.solution.positions[index])

    def state(self, source):
        if self.structure.expanded:
            index = self.solution.variable_index.get(id(source))
            if index is not None:
                return Unknown(self.solution, index)
        return super().state(source)

    def _leaf(self, key, kind, owner, index, value):
        leaves = self.structure.leaves
        if key not in leaves:
            self._register(key, Leaf(kind, owner, index, int(np.size(value))))
            if len(leaves) == 1:
                # Component outputs share the samples of the first demanded quantity.
                for state in self.structure.outputs():
                    if ('state', id(state)) not in leaves:
                        self._register(('state', id(state)),
                                       Leaf('state', state, None, int(np.size(state._value)), False))
            self._clear()
        return Sampled(self, key, np.shape(value))

    def _register(self, key, leaf):
        start = sum(item.size for item in self.structure.leaves.values())
        leaf.slice = slice(start, start + leaf.size)
        self.structure.leaves[key] = leaf

    def _clear(self):
        self.solution.samples.clear()
        self.solution.keyed.clear()
        self.solution.responses.clear()
        self.samples.clear()
        self.partial_samples.clear()

    def demand(self, leaf):
        leaf.demanded = True
        self._clear()

    def opaque(self, source):
        return self._leaf(('state', id(source)), 'state', source, None, numeric(source.value))

    def opaque_entry(self, kind, owner, index, value):
        return self._leaf((kind, id(owner), index), kind, owner, index, entry_value(value))

    def sample(self, order, leaf=None):
        solution = self.solution
        if (leaf is not None and solution.settled_variables > order
                and not solution.is_resolved(order) and not solution.depends_on_rates(order, leaf)):
            # Rates that do not affect this quantity need not be resolved first.
            if order not in self.partial_samples:
                self.partial_samples[order] = solution.sample(order, self, partial_rates=True)
            return self.partial_samples[order]
        return solution.sample(order, self)


class EquationEvaluation(TrajectoryEvaluation):
    """Coefficients of the governing equations, including implicit rates."""

    def derivative(self, expression):
        structure = self.structure
        if not structure.expanded:
            return super().derivative(expression)
        return self.solution.rate_node(expression)

    def rows(self):
        """Return ``(phi, psi)`` node pairs; algebraic rows have no ``phi``."""
        structure = self.structure
        cache = structure.cache
        result = [(None, self.rate(owner, index)) for owner, index in structure.forced]
        if structure.expanded:
            result.extend((self.node(state), self.rate(owner, index))
                          for owner, index, state in structure.integrated)
            result.extend((self.node(source), Unknown(self.solution, position, shape))
                          for source, position, shape in self.solution.rates.values())
        for component in structure.components:
            if type(component).balances is Component.balances:
                continue
            if cache._is_sensor_anchor_owner(component) and (
                id(component) not in cache._active_sensor_balance_owner_ids
                or id(component) in cache._direct_sensor_balance_owner_ids
            ):
                continue
            for index, entry in enumerate(_as_list(component.balances, property_name='balances')):
                result.append((None, self.quantity('balance', component, index, entry[1])))
        for balance in cache.balance_list:
            result.append((None, self.quantity('residual', balance, 0, balance._residual)))
        return result


class PartialEvaluation(EquationEvaluation):
    """First-order response to one perturbation of the unknowns at fixed time."""

    def __init__(self, solution, direction, one_sided=False):
        super().__init__(solution)
        self.direction = direction
        self.one_sided = one_sided

    def time(self):
        return taylor.Constant(self.solution.time)

    def unknown(self, source, index):
        return _Seed(self.solution, self.solution.positions[index], self.direction)

    def state(self, source):
        identity = id(source)
        if self.structure.expanded:
            index = self.solution.variable_index.get(identity)
            if index is not None:
                return _Seed(self.solution, index, self.direction)
        elif identity in self.direct:
            if identity in self.solution.variable_index:
                return taylor.Constant(self.value(source))
            return TrajectoryEvaluation.state(self, source) if source._expr is None else self.expression(source._expr)
        return super().state(source)

    def group(self, source):
        members = [self.node(member) for member in source._flat_members]
        if all(member.constant for member in members):
            return taylor.Constant(numeric(source.value))
        return taylor.Stacked(members, source.shape)

    def derivative(self, expression):
        if self.structure.expanded:
            source, position, shape = self.solution.rate_record(expression)
            return _Seed(self.solution, position, self.direction, shape)
        # An explicit rate is an ordinary function of the perturbed point.
        key = 'derivative', expression.key(self.structure.known)
        return self._leaf(key, 'derivative', expression, None, self.solution.live_rate(expression))

    def rows(self):
        rows = super().rows()
        if not self.structure.expanded:
            return rows
        start = len(self.structure.forced) + len(self.structure.integrated)
        for offset, (source, position, shape) in enumerate(self.solution.rates.values()):
            rows[start + offset] = rows[start + offset][0], _Seed(self.solution, position, self.direction, shape)
        return rows

    def sample(self, order, leaf=None):
        if order == 0:
            return self.solution.sample(0, self)
        if order not in self.samples:
            self.samples[order] = self.solution.sample_direction(self.direction, self.one_sided)
        return self.samples[order]


class _Seed(taylor.Node):
    __slots__ = ('solution', 'index', 'direction', 'shape')

    def __init__(self, solution, index, direction, shape=None):
        super().__init__()
        self.solution = solution
        self.index = index
        self.direction = direction
        self.shape = shape

    def next(self, k):
        if k > 1:
            raise DerivativeError('A partial derivative requires only first-order coefficients.')
        value = (self.direction if k else self.solution.y[0])[self.index]
        if self.shape is None:
            return float(value)
        return value.reshape(self.shape) if self.shape else float(value[0])


class Factor:
    """Scaled dense or sparse factorization of one differentiated system."""

    def __init__(self, matrix):
        rows, columns = matrix.shape
        self.row = np.max(np.abs(matrix), axis=1, initial=0.0)
        self.row[self.row == 0.0] = 1.0
        scaled = matrix / self.row[:, None]
        self.column = np.max(np.abs(scaled), axis=0, initial=0.0)
        self.singular = bool(np.any(self.column == 0.0)) or not np.all(np.isfinite(scaled))
        if self.singular:
            return
        scaled = scaled / self.column
        self.kind = 'dense'
        if rows != columns:
            self.kind = 'least_squares'
            self.matrix = scaled
            values = linalg.svdvals(scaled)
            self.singular = rows < columns or values[-1] <= 1e-13 * values[0]
        elif rows >= 200 and np.count_nonzero(scaled) < 0.1 * scaled.size:
            self.kind = 'sparse'
            try:
                self.lu = splu(sparse.csc_matrix(scaled))
                self.singular = not np.all(np.isfinite(self.lu.solve(np.ones(rows))))
            except RuntimeError:
                self.singular = True
        else:
            factor = linalg.lapack.dgetrf(scaled)
            self.lu = factor[0], factor[1]
            norm = np.max(np.sum(np.abs(scaled), axis=0), initial=0.0)
            condition = linalg.lapack.dgecon(factor[0], norm)[0]
            self.singular = factor[2] != 0 or not condition > 1e-14

    def solve(self, right):
        right = right / self.row
        if self.kind == 'sparse':
            result = self.lu.solve(right)
        elif self.kind == 'dense':
            result = linalg.lu_solve(self.lu, right, check_finite=False)
        else:
            result = linalg.lstsq(self.matrix, right, check_finite=False)[0]
        return result / self.column


class CoupledRates:
    """Resolve the coefficients of every unknown at one operating point."""

    def __init__(self, system, structure, point):
        self.system = system
        self.structure = structure
        self.point = point
        self.changed = False
        self.snapshot = None
        self.offset = None
        self.time = float(structure.time.value)
        self.samples = {}
        self.keyed = {}
        self.responses = {}
        self.unverified, self.verified = set(), set()
        self.radius = 0.0
        variables = structure.variables
        values = np.asarray([float(state.value) for state in variables], dtype=float)
        self.base = {id(state): value for state, value in zip(variables, values.tolist())}
        if structure.expanded:
            self.variable_index = {id(state): index for index, state in enumerate(variables)}
            self.positions = None
            self.count = len(variables)
        else:
            self.variable_index = {id(state): None for state in variables}
            self.positions = {index: position for position, index in enumerate(structure.unknown.values())}
            values = values[list(self.positions)]
            self.count = len(values)
        self.rates = {}
        previous = structure.previous
        guesses = [values]
        size = self.count
        if structure.expanded:
            for key, (source, shape, guess) in structure.feedback.items():
                length = int(np.prod(shape, dtype=int))
                self.rates[key] = source, np.arange(size, size + length), shape
                size += length
                guesses.append(guess)
        self.y = [np.concatenate(guesses)]
        self.size = size
        self.scale = np.where(self.y[0] == 0.0, 1.0, np.abs(self.y[0]))
        self.resolved = np.zeros(size, dtype=int)
        self.resolved[:self.count] = 1
        self.settled = self.resolved.copy()
        self.previous = previous if previous is not None and len(previous[0]) == size else None
        self.stage = None
        # Orders read by the rows under solution before every unknown reaches them.
        self.unresolved = None
        # Without integrated quantities, rates vanish until time enters explicitly.
        self.at_rest = not structure.integrated
        self.evaluation = TrajectoryEvaluation(self)
        self._equations = None

    # Derivative reads -----------------------------------------------------

    def derivative_value(self, expression):
        order = expression.order
        record = None
        if self.structure.expanded:
            record = self.rates.get(expression.key(self.structure.known))
        if record is not None:
            # A derivative that is itself an unknown rate needs only its own closure.
            node, read, scale = Unknown(self, record[1], record[2]), 0, 1.0 / math.factorial(order)
        else:
            node, read, scale = self.evaluation.node(expression.root), order, 1.0
        for _ in range(64 + 8 * expression.order):
            demand = None
            try:
                value = node[read]
                return value * scale if record is not None else value
            except _OrderRequired as required:
                demand = required
            except taylor.CoefficientCycle:
                if self.structure.expanded:
                    raise
                self._expand()
            try:
                if demand is not None and demand.index is not None:
                    self.resolve(demand.index, demand.order)
                else:
                    self.resolve_stage()
            except (taylor.CoefficientCycle, _OrderRequired) as error:
                if self.structure.expanded:
                    raise DerivativeError(
                        'The governing equations do not determine a derivative that they contain.'
                    ) from error
                self._expand()
        raise DerivativeError('The requested derivative order could not be resolved from the network equations.')

    def live_rate(self, expression):
        """Return a derivative read by component code at a sampled point."""
        if not self.structure.expanded:
            try:
                return self.system.explicit(expression)
            except taylor.CoefficientCycle:
                self._expand(expression)
        source, position, shape = self.rate_record(expression)
        coefficients = self.y
        offset = self.offset
        if offset is None:
            value = coefficients[0][position]
        else:
            step, order, direction = offset
            if direction is not None:
                value = coefficients[0][position] + step * direction[position]
            else:
                value = 0.0
                for k in range(order, -1, -1):
                    value = value * step + self.coefficient(k, position)
        return np.reshape(value, shape) if shape else float(value[0])

    def coefficient(self, order, index):
        """Return current coefficients, noting any that later stages resolve."""
        if self.unresolved is not None and np.any(self.resolved[index] <= order):
            self.unresolved.add(order)
        if order < len(self.y):
            return self.y[order][index]
        return np.zeros(np.shape(self.y[0][index]))

    def rate_record(self, expression):
        record = self.rates.get(expression.key(self.structure.known))
        if record is None:
            self._expand(expression)
        return record

    def rate_node(self, expression):
        source, position, shape = self.rate_record(expression)
        return Unknown(self, position, shape)

    def _expand(self, expression=None):
        """Treat a derivative read by the equations as an unknown rate."""
        structure = self.structure
        structure.expanded = True
        structure.matrices = None
        structure.previous = None
        if expression is not None:
            source, order = expression.root, expression.order
            chain = [source]
            for _ in range(order):
                chain.append(chain[-1].derivative)
            shape = np.shape(source.value)
            for level in range(1, order + 1):
                reference = chain[level]
                if isinstance(reference, StateArray):
                    reference = reference._whole_array_source
                key = reference._expr.key(structure.known)
                if key not in structure.feedback:
                    guess = np.zeros(int(np.prod(shape, dtype=int)))
                    structure.feedback[key] = chain[level - 1], shape, guess
        self.changed = True
        raise RatesChanged('Implicit rates were added to the coupled system.')

    # Sampling ---------------------------------------------------------------

    def restore(self):
        if self.snapshot is not None:
            self.snapshot.restore()
            self.snapshot = None
        self.offset = None

    def _use_trajectory_history(self):
        """Supply accepted values that agree with the local rates.

        A backward difference in component code then returns the rate itself.
        """
        self.held = {id(state): state.value for state in self.structure.history
                     if id(state) in self.structure.recursive}
        for state in self.structure.history:
            state._previous = HistoryReference(partial(self._previous_value, state, state._previous))

    def _previous_value(self, state, stored):
        if self.structure.frozen:
            if stored is None:
                raise ValueError(f'State {state._diagnostic_name()} has no previous.')
            return stored
        if id(state) in self.held:
            return self.held[id(state)]
        return state.value - self.timestep * self.live_rate(state.derivative._expr)

    def _read(self, values, time, offset):
        """Evaluate the network at one displaced point and read every leaf."""
        system, structure = self.system, self.structure
        cache = structure.cache
        if self.snapshot is None:
            self.snapshot = system.checkpoint()
            if structure.history:
                self._use_trajectory_history()
        system.statistics['network_samples'] += 1
        self.offset = offset
        cache.assign_iteration_values(values)
        structure.time.value = time
        if structure.transient:
            structure.frozen = True
            try:
                cache.apply_sequence_commands(time)
            finally:
                structure.frozen = False
            if structure.history:
                self.timestep = cache.transient_dt or 1.0
                if structure.recursive:
                    # Recursive components advance from the operating point to each sample.
                    self.timestep = offset[0] if offset[2] is None else 1e-3 * self.timestep
                structure.set_timestep(self.timestep)
        if structure.evaluates:
            system.settle(cache, structure.callables)
        if structure.assigns_equations:
            structure.evaluate_equations()
        result = np.empty(sum(leaf.size for leaf in structure.leaves.values()))
        entries = {}
        for leaf in structure.leaves.values():
            kind = leaf.kind
            if not leaf.demanded:
                value = leaf.owner._value
                result[leaf.slice] = np.ravel(value) if np.size(value) == leaf.size else np.nan
                continue
            if kind == 'state':
                value = leaf.owner.value
            elif kind == 'derivative':
                value = system.explicit(leaf.owner)
            else:
                source = entries.get((kind, id(leaf.owner)))
                if source is None:
                    if kind == 'rate':
                        source = leaf.owner.dynamics
                    elif kind == 'balance':
                        source = leaf.owner.balances
                    else:
                        source = ((None, leaf.owner._residual),)
                    entries[kind, id(leaf.owner)] = source
                value = entry_value(source[leaf.index][-1])
            result[leaf.slice] = np.ravel(value)
        if self.changed:
            raise RatesChanged('Implicit rates were added to the coupled system.')
        return result

    def _all_values(self, order, evaluation):
        """Return coefficients of every solver variable through ``order``."""
        structure = self.structure
        rows = []
        for k in range(order + 1):
            if structure.expanded:
                rows.append(self.coefficient(k, slice(0, self.count)))
                continue
            row = np.empty(len(structure.variables))
            for index, state in enumerate(structure.variables):
                row[index] = evaluation.node(state)[k]
            rows.append(row)
        return np.asarray(rows)

    def is_resolved(self, order):
        """Return whether every unknown has converged through ``order``."""
        return not len(self.settled) or int(np.min(self.settled)) > order

    @property
    def settled_variables(self):
        return int(np.min(self.settled[:self.count])) if self.count else math.inf

    def depends_on_rates(self, order, leaf):
        """Check whether a quantity responds to rates not yet resolved at ``order``."""
        if order == 0 or not self.is_resolved(order - 1):
            return True
        for index in np.flatnonzero(self.settled[self.count:] <= order) + self.count:
            response = self.responses.get(index)
            if response is None or len(response) < leaf.slice.stop:
                direction = np.zeros(self.size)
                direction[index] = 1.0
                response = self.responses[index] = self.sample_direction(direction, True)
            if np.any(response[leaf.slice]):
                return True
        return False

    def sample(self, order, evaluation, partial_rates=False):
        """Return the ``order``-th coefficient of all opaque quantities."""
        found = self.samples.get(order)
        if found is None:
            found = evaluation.samples.get(order)
        if found is not None and not partial_rates:
            return found
        complete = self.is_resolved(order)
        if not complete and evaluation is self.evaluation and not partial_rates:
            raise _OrderRequired
        curve = self._all_values(order, evaluation)
        known = [self.sample(k, evaluation) for k in range(order)]
        # Samples are determined by the curve and the rates that component code reads.
        key = (order, curve.tobytes(), b''.join(row[self.count:].tobytes() for row in self.y[:order + 1]))
        result = self.keyed.get(key)
        if result is not None:
            if order:
                self.radius = self._radius(curve)
        # Reading lower orders can register new quantities and clear samples.
        elif order == 0 and not self.structure.recursive:
            result = self._read(curve[0], self.time, (0.0, 0, None))
        else:
            def read(step):
                time = self.time + step
                step = time - self.time
                values = curve[order]
                for row in curve[order - 1::-1]:
                    values = values * step + row
                return self._read(values, time, (step, order, None)), step

            self.radius = self._radius(curve)
            if self.structure.recursive:
                step = self.structure.cache.transient_dt or 1e-3
                result = forward_coefficient(read, order, min(self.radius, 10.0 * step))
            else:
                demanded = np.zeros(len(known[0]), dtype=bool)
                # Elements of one quantity share its scale, which bounds their rounding errors.
                magnitude = np.abs(np.asarray(known[0], dtype=float))
                variation = getattr(self.structure.matrices, 'variation', None)
                if variation is not None and len(variation) == len(magnitude):
                    magnitude = np.maximum(magnitude, variation)
                for leaf in self.structure.leaves.values():
                    demanded[leaf.slice] = leaf.demanded
                    magnitude[leaf.slice] = np.max(magnitude[leaf.slice], initial=0.0)
                result = curve_coefficient(
                    read, known, order, self.radius, demanded, self.structure.accepted_errors, magnitude)
        self.keyed[key] = result
        if partial_rates:
            return result
        if complete:
            self.samples[order] = result
        else:
            evaluation.samples[order] = result
        return result

    def _radius(self, curve):
        """Estimate the time over which the local trajectory changes by its own size."""
        dt = getattr(self.structure.cache, 'transient_dt', 0.0)
        shortest, longest = (100.0 * dt, 1000.0 * dt) if dt > 0.0 else (1e-2, 1.0)
        radius = longest
        for k in range(1, len(curve)):
            moving = (curve[k] != 0.0) & (curve[0] != 0.0)
            if np.any(moving):
                ratio = np.min(np.abs(curve[0][moving] / curve[k][moving]))
                radius = min(radius, float(ratio) ** (1.0 / k))
        return max(radius, shortest)

    def sample_direction(self, direction, one_sided=False):
        """Return the response of opaque quantities to a perturbation of the unknowns.

        A one-sided difference reuses the center sample. It suffices to tell whether
        there is a response and for the matrices of the stage iterations.
        """
        structure = self.structure
        if not sum(leaf.size for leaf in structure.leaves.values()):
            return np.empty(0)
        active = direction != 0.0
        size = float(np.min(np.where(self.y[0][active] == 0.0, 1e-3, self.scale[active])
                            / np.abs(direction[active])))

        def read(step):
            values = self.y[0] + step * direction
            if structure.expanded:
                variables = values[:self.count]
            else:
                variables = np.asarray(tuple(self.base.values()))
                variables[list(self.positions)] = values
            return self._read(variables, self.time, (step, 0, direction))

        def center():
            return self.sample(0, self.evaluation if self.is_resolved(0) else self._equations)

        return directional_derivative(read, center, 1e-5 * size, one_sided)

    # Coupled equations --------------------------------------------------------

    def _new_equations(self):
        evaluation = self._equations = EquationEvaluation(self)
        return evaluation

    def _residual(self, offsets, rows):
        """Evaluate differentiated rows at their current orders."""
        evaluation = self._new_equations()
        sizes = self.structure.matrices.sizes
        result = np.empty(len(rows))
        start = 0
        wanted = {}
        for position, row in enumerate(rows):
            wanted.setdefault((row, int(offsets[row])), position)
        for (phi, psi), size in zip(evaluation.rows(), sizes):
            orders = {int(offsets[row]) for row in range(start, start + size) if (row, int(offsets[row])) in wanted}
            for order in orders:
                if phi is None:
                    value = np.ravel(psi[order])
                else:
                    value = np.ravel(phi[order]) - np.ravel(psi[order - 1]) / order
                for row in range(start, start + size):
                    position = wanted.get((row, order))
                    if position is not None:
                        result[position] = value[row - start]
            start += size
        return result

    @staticmethod
    def _row_size(phi, psi):
        return int(np.size(psi[0] if phi is None else phi[0]))

    def _matrices(self):
        """Differentiate the rows with respect to each unknown at fixed time."""
        self.system.statistics['matrix_builds'] += 1
        self._new_equations()
        columns = [self._slopes(direction, True) for direction in np.eye(self.size)]
        upper = np.column_stack([column[0] for column in columns])
        lower = np.column_stack([column[1] for column in columns])
        if not (np.all(np.isfinite(upper)) and np.all(np.isfinite(lower))):
            raise DerivativeError('The network rate equations are not finite at this operating point.')
        flow, sizes = columns[0][2:4]
        layout = Layout(upper, lower, np.repeat(flow, sizes), sizes, self,
                        self._identities(self._equations.rows(), sizes))
        # Typical change of each opaque quantity, a scale for its rounding errors.
        responses = [np.abs(column[4]) * self.scale[k] for k, column in enumerate(columns)
                     if column[4] is not None and len(column[4])]
        if responses:
            layout.variation = np.max(responses, axis=0)
        return layout

    @staticmethod
    def _identities(rows, sizes):
        """Find rows whose ``phi`` or ``psi`` part is exactly a vector of unknowns."""
        assigned, rated = [], []
        for (phi, psi), size in zip(rows, sizes):
            for found, node in ((assigned, phi), (rated, psi)):
                indices = _unknown_indices(node)
                if phi is None or indices is None or len(indices) != size:
                    indices = np.full(size, -1)
                found.append(indices)
        if not assigned:
            return np.empty(0, dtype=int), np.empty(0, dtype=int)
        return np.concatenate(assigned).astype(int), np.concatenate(rated).astype(int)

    def _slopes(self, direction, one_sided=False):
        """Return the response of both row parts, and of opaque quantities, to one perturbation."""
        upper, lower, flow = [], [], []
        evaluation = PartialEvaluation(self, direction, one_sided)
        for phi, psi in evaluation.rows():
            lower.append(np.ravel(np.asarray(psi[1], dtype=float)))
            upper.append(np.zeros(len(lower[-1])) if phi is None else np.ravel(np.asarray(phi[1], dtype=float)))
            flow.append(phi is not None)
        sizes = [len(slope) for slope in lower]
        response = evaluation.samples.get(1)
        if not lower:
            return np.empty(0), np.empty(0), np.empty(0, dtype=bool), np.empty(0, dtype=int), response
        return np.concatenate(upper), np.concatenate(lower), np.asarray(flow), np.asarray(sizes), response

    def _confirm_order(self, rows, orders, unresolved):
        """Check that coefficients left to later stages do not affect the solved rows.

        Their influence can appear after the matrices were built, for example when
        a gain leaves zero. The structure is then determined again.
        """
        layout = self.structure.matrices
        weight = self.scale * (1.0 + np.arange(self.size) * 0.6180339887498949 % 1.0)
        for order in sorted(unresolved):
            later = self.resolved <= order
            if not np.any(later):
                continue
            upper, lower = self._slopes(np.where(later, weight, 0.0), True)[:2]
            flow = layout.flow[rows]
            for slopes, matrix, selected in (
                (lower, layout.lower, orders == order + flow),
                (upper, layout.upper, flow & (orders == order)),
            ):
                chosen = rows[selected]
                size = np.max(np.abs(matrix[chosen]) * self.scale, axis=1, initial=0.0)
                if np.any(np.abs(slopes[chosen]) > 1e-6 * size):
                    self._remember()
                    self.structure.matrices = None
                    self.changed = True
                    raise RatesChanged('The coupled rate equations changed structure.')

    def _confirm_exact(self):
        """Check at this point that ``phi`` of rows solved with exact rate coefficients ignores the rate."""
        pending = self.unverified - self.verified
        if not pending:
            return
        self.verified |= pending
        pairs = np.asarray(sorted(pending), dtype=int)
        layout = self.structure.matrices
        direction = np.zeros(self.size)
        direction[pairs[:, 1]] = self.scale[pairs[:, 1]] * (1.0 + pairs[:, 1] * 0.6180339887498949 % 1.0)
        upper = self._slopes(direction, True)[0]
        rows = pairs[:, 0]
        size = np.max(np.abs(layout.upper[rows]) * self.scale, axis=1, initial=0.0)
        size = np.maximum(size, np.max(np.abs(layout.lower[rows]) * self.scale, axis=1, initial=0.0))
        if np.any(np.abs(upper[rows]) > 1e-6 * size):
            self._remember()
            self.structure.matrices = None
            self.changed = True
            raise RatesChanged('The coupled rate equations changed structure.')

    def _prepare(self):
        """Reuse or build the partial derivatives shared by every order."""
        structure = self.structure
        if not structure.expanded:
            if structure.integrated and any(
                id(member) not in {id(variable) for variable in structure.variables}
                for _, _, state in structure.integrated
                for member in (state._flat_members if isinstance(state, StateArray) else (state,))
            ):
                # Storage is a function of other solve variables.
                self._expand()
        if structure.matrices is None:
            if not structure.expanded and not self._equation_count():
                raise DerivativeError('The network has no equations for the requested rate.')
            structure.matrices = self._matrices()
            self.fresh = True

    def _equation_count(self):
        return sum(self._row_size(phi, psi) for phi, psi in self._new_equations().rows())

    def resolve_stage(self):
        """Resolve the next group of unknown coefficients."""
        structure = self.structure
        if self.at_rest and self._rest_stage():
            return
        self.fresh = False
        self._prepare()
        layout = structure.matrices
        if self.stage is None:
            self.stage = layout.first_stage(self.count)
        stage = self.stage
        if layout.match is None or not self._solve_partial(stage):
            self._solve_stage(stage)
        self.stage = stage + 1

    def resolve(self, index, order):
        """Resolve one demanded coefficient and only the coefficients it depends on.

        Earlier stages are resolved completely. Within the demanded stage, the
        structural pattern of the stage matrix selects the unknowns that the
        demanded one depends on; they are solved block by block in dependency
        order. Rows that assign an unknown with an exactly known coefficient need
        no iteration.
        """
        structure = self.structure
        if self.at_rest and self._rest_stage():
            return
        self.fresh = False
        self._prepare()
        layout = structure.matrices
        if structure.stale >= 8 and self.stage is None:
            # Repeatedly slow convergence: rebuild the partial derivatives at this point.
            structure.stale = 0
            self._refresh()
            layout = structure.matrices
        if self.stage is None:
            self.stage = layout.first_stage(self.count)
        indices = np.atleast_1d(np.asarray(index, dtype=int))
        target = int(np.max(order - layout.offsets[indices]))
        stage = self.stage
        if stage < target or layout.match is None or not self._solve_partial(stage, indices, order):
            self._solve_stage(stage)
            self.stage = stage + 1

    def _solve_partial(self, stage, demanded=None, order=None):
        """Solve the part of ``stage`` that the demanded unknowns depend on, or all of it."""
        layout = self.structure.matrices
        selected, orders = layout.unknowns(stage, self.count)
        if not len(selected):
            return False
        row_orders = stage + layout.row_offsets + layout.flow
        rows = layout.match[selected]
        if np.any(rows < 0) or not np.array_equal(
                np.sort(rows), np.flatnonzero(layout.active & (row_orders >= 1))):
            return False
        if demanded is None:
            start = list(range(len(selected)))
        else:
            position = {int(unknown): k for k, unknown in enumerate(selected)}
            start = [position.get(int(unknown)) for unknown in demanded]
            if any(k is None or orders[k] != order for k in start):
                return False
        matrix = layout.stage_matrix(rows, selected, orders, row_orders)
        scaled = np.abs(matrix) * self.scale[selected]
        largest = np.max(scaled, axis=1, initial=0.0)[:, None]
        pattern = (scaled > 1e-10 * largest) & (largest > 0.0)
        pending = [k for k in start if self.resolved[selected[k]] <= orders[k]]
        needed, stack = set(pending), list(pending)
        while stack:
            for k in np.flatnonzero(pattern[stack.pop()]):
                k = int(k)
                if k not in needed and self.resolved[selected[k]] <= orders[k]:
                    needed.add(k)
                    stack.append(k)
        if not needed:
            return True
        while len(self.y) <= int(np.max(orders)):
            self.y.append(np.zeros(self.size))
        previous = self.previous
        for k in needed:
            unknown, level = selected[k], orders[k]
            if previous is not None and level < len(previous):
                self.y[level][unknown] = previous[level][unknown]
        unresolved = set()
        for level in _levels(_blocks(sorted(needed), pattern), pattern):
            if not self._solve_level(level, selected, orders, rows, matrix, row_orders, unresolved):
                return False
        if unresolved:
            solved = rows[sorted(needed)]
            self._confirm_order(solved, row_orders[solved], unresolved)
        self._confirm_exact()
        self._settle()
        self._remember()
        return True

    def _solve_level(self, blocks, selected, orders, rows, matrix, row_orders, unresolved):
        """Solve mutually independent blocks together; ``False`` defers to the full stage."""
        layout = self.structure.matrices
        exact, implicit = [], []
        for block in blocks:
            coefficient = None
            k = block[0]
            if len(block) == 1:
                coefficient, unverified = layout.exact_coefficient(
                    int(rows[k]), int(selected[k]), int(orders[k]), int(row_orders[rows[k]]))
                if unverified:
                    self.unverified.add((int(rows[k]), int(selected[k])))
            if coefficient is None:
                implicit.extend(block)
            else:
                exact.append((block[0], coefficient))
        members = [k for k, _ in exact] + implicit
        unknowns, levels = selected[members], orders[members]
        guess = np.asarray([self.y[level][unknown] for unknown, level in zip(unknowns, levels)])
        count = len(exact)
        coefficients = np.asarray([coefficient for _, coefficient in exact])
        memory = factor = None
        if implicit:
            key = (tuple(unknowns[count:]), tuple(rows[implicit]), tuple(row_orders[rows[implicit]]))
            memory = layout.secants.get(key)
            if memory is None:
                memory = layout.secants[key] = _Secant(matrix[np.ix_(implicit, implicit)])
            factor = memory.factor()
            if factor.singular:
                return False
        scale = self.scale[unknowns[count:]]
        weight = 1.0 / scale ** 2
        last = math.inf
        previous = step = None
        for iteration in range(24):
            self.system.statistics['iterations'] += 1
            self._assign(unknowns, levels, guess)
            self.unresolved = set()
            try:
                residual = self._residual(row_orders, rows[members if iteration == 0 else implicit])
            finally:
                unresolved |= self.unresolved
                self.unresolved = None
            if not np.all(np.isfinite(residual)):
                raise DerivativeError('The differentiated network equations are not finite.')
            if iteration == 0:
                guess[:count] -= residual[:count] / coefficients
                residual = residual[count:]
            if not implicit or not np.any(residual):
                self._assign(unknowns, levels, guess)
                return True
            if previous is not None:
                memory.update(-step, residual - previous, weight)
                factor = memory.factor()
                if factor.singular:
                    return False
            previous = residual
            step = factor.solve(residual)
            guess[count:] -= step
            change = float(np.max(np.abs(step) / scale))
            size = float(np.max(np.abs(guess[count:]) / scale))
            effect = float(np.max(np.abs(step) * self.radius ** levels[count:] / scale))
            if iteration and last < math.inf:
                # Steps at the sampling noise level do not measure the contraction.
                if change < last or change > 1e-6 * size:
                    memory.contraction = change / last
                memory.trusted = 0
            # The remaining error of an affine stage is about the contraction times the step.
            # A contraction measured at earlier points is relied on a few times before it is measured again.
            remaining = change
            if memory.contraction <= 0.1 and (iteration or memory.trusted < 4):
                remaining = change * max(memory.contraction, 1e-6)
            if remaining <= 1e-9 * size or change <= 1e-300 or 0.0 < effect <= 1e-13:
                if not iteration and remaining < change:
                    memory.trusted += 1
                self._assign(unknowns, levels, guess)
                return True
            if iteration and change > 0.1 * last:
                noisy = iteration >= 4 and (change <= 1e-4 * size or 0.0 < effect <= 1e-6)
                if change <= 1e-6 * size or 0.0 < effect <= 1e-8 or noisy:
                    self._assign(unknowns, levels, guess)
                    return True
                if change > 0.5 * last:
                    return False
                # Linear convergence: the partial derivatives are from an earlier point.
                self.structure.stale += 1
            last = change
        return False

    def _rest_stage(self):
        """Accept zero coefficients at an equilibrium without explicit time dependence."""
        initial = self.resolved.copy()
        order = len(self.y)
        self.y.append(np.zeros(self.size))
        self.resolved[:] = order + 1
        rates = self.y[0][self.count:].copy()
        self.y[0][self.count:] = 0.0
        evaluation = self._new_equations()
        for phi, psi in evaluation.rows():
            if phi is None and np.any(psi[order]):
                self.at_rest = False
                self.y.pop()
                self.y[0][self.count:] = rates
                self.resolved[:] = initial
                if order > 1:
                    # Restart with the general stages, which order unknowns differently.
                    del self.y[1:]
                    self.resolved[:] = 0
                    self.resolved[:self.count] = 1
                    self.settled = self.resolved.copy()
                    self.samples.clear()
                return False
        self._settle()
        return True

    def _solve_stage(self, stage):
        structure = self.structure
        layout = structure.matrices
        unknowns, orders = layout.unknowns(stage, self.count)
        if not len(unknowns):
            return
        top = int(np.max(orders))
        while len(self.y) <= top:
            self.y.append(np.zeros(self.size))
        previous = self.previous
        guess = np.zeros(len(unknowns))
        if previous is not None:
            for position, (unknown, order) in enumerate(zip(unknowns, orders)):
                if order < len(previous):
                    guess[position] = previous[order][unknown]
        self._assign(unknowns, orders, guess)
        scale = self.scale[unknowns]
        last = math.inf
        accepted = False
        for iteration in range(24):
            self.system.statistics['iterations'] += 1
            factor, rows, offsets = structure.matrices.factor(stage, unknowns, orders, self)
            self.unresolved = set() if structure.expanded else None
            try:
                residual = self._residual(offsets, rows)
            finally:
                unresolved, self.unresolved = self.unresolved, None
            if not np.all(np.isfinite(residual)):
                raise DerivativeError('The differentiated network equations are not finite.')
            if factor.singular:
                if self.fresh:
                    self._singular(stage)
                self._refresh()
                last = math.inf
                continue
            if not np.any(residual):
                accepted = True
                break
            step = factor.solve(residual)
            guess = guess - step
            self._assign(unknowns, orders, guess)
            change = float(np.max(np.abs(step) / scale))
            size = float(np.max(np.abs(guess) / scale))
            # Change of the unknowns over the sampled part of the trajectory.
            effect = float(np.max(np.abs(step) * self.radius ** orders / scale))
            if change <= 1e-9 * size or change <= 1e-300 or 0.0 < effect <= 1e-13:
                accepted = True
                break
            if iteration and change > 0.1 * last:
                noisy = iteration >= 4 and (change <= 1e-4 * size or 0.0 < effect <= 1e-6)
                if change <= 1e-6 * size or 0.0 < effect <= 1e-8 or noisy:
                    # Opaque evaluations limit the attainable accuracy.
                    accepted = True
                    break
                if not self.fresh:
                    self._refresh()
                    change = math.inf
            last = change
        if not accepted:
            raise DerivativeError('The differentiated network equations did not converge.')
        self.resolved[unknowns] = np.maximum(self.resolved[unknowns], orders + 1)
        if unresolved:
            self._confirm_order(rows, offsets[rows], unresolved)
        self._settle()
        self._remember()

    def _settle(self):
        """Keep the coefficients and samples of a converged stage."""
        self.settled = self.resolved.copy()
        for order, values in self._equations.samples.items():
            if self.is_resolved(order):
                self.samples.setdefault(order, values)

    def _assign(self, unknowns, orders, values):
        for unknown, order, value in zip(unknowns, orders, values):
            self.y[order][unknown] = value
            self.resolved[unknown] = order + 1

    def _refresh(self):
        self.structure.matrices = self._matrices()
        self.fresh = True

    def _singular(self, stage):
        if not self.structure.expanded and self.structure.integrated:
            self._expand()
        raise DerivativeError(
            'The network rate equations are singular at this operating point; '
            'the requested derivative is not determined.'
        )

    def _remember(self):
        self.structure.previous = [row.copy() for row in self.y]
        for (key, record), (source, position, shape) in zip(self.structure.feedback.items(), self.rates.values()):
            if np.all(self.resolved[position] > 0):
                self.structure.feedback[key] = record[0], record[1], self.y[0][position].copy()


class _Secant:
    """Stage block matrix corrected by secant updates as the operating point moves."""

    __slots__ = ('matrix', 'contraction', 'trusted', '_factor')

    def __init__(self, matrix):
        self.matrix = np.array(matrix, dtype=float)
        self.contraction = 1.0
        self.trusted = 0
        self._factor = None

    def factor(self):
        if self._factor is None:
            self._factor = Factor(self.matrix)
        return self._factor

    def update(self, step, change, weight):
        """Broyden update from the residual change over one step."""
        weighted = weight * step
        size = float(step @ weighted)
        if not size > 0.0 or not np.all(np.isfinite(change)):
            return
        correction = np.outer(change - self.matrix @ step, weighted / size)
        if np.all(np.isfinite(correction)):
            self.matrix = self.matrix + correction
            self._factor = None


class Layout:
    """Partial derivatives and structural offsets of the coupled rows."""

    def __init__(self, upper, lower, flow, sizes, solution, identities=None):
        self.upper = upper
        self.lower = lower
        self.flow = flow
        self.variation = None
        self.sizes = sizes
        self.factors = {}
        rows, columns = lower.shape
        self.row_offsets = np.zeros(rows, dtype=int)
        self.offsets = np.zeros(columns, dtype=int)
        self.active = np.ones(rows, dtype=bool)
        self.match = None
        self.secants = {}
        # Unknown assigned with unit coefficient by phi, or by psi, of each row; -1 otherwise.
        self.assigned, self.rated = identities if identities is not None else (
            np.full(rows, -1), np.full(rows, -1))
        if solution.structure.expanded:
            self._find_offsets(solution)
        elif rows >= columns and columns:
            weighted = np.abs(lower) * solution.scale
            largest = np.max(weighted, axis=1, initial=0.0)[:, None]
            signature = np.where((weighted > 1e-10 * largest) & (largest > 0.0), 0, -1)
            row_index, column_index = linear_sum_assignment(-signature)
            if rows == columns and np.all(signature[row_index, column_index] == 0):
                self.match = np.full(columns, -1)
                self.match[column_index] = row_index

    def _find_offsets(self, solution):
        """Match unknowns to rows and count the required differentiations."""
        def pattern(matrix):
            weighted = np.abs(matrix) * solution.scale
            largest = np.max(weighted, axis=1, initial=0.0)[:, None]
            return (weighted > 1e-10 * largest) & (largest > 0.0)

        rows, columns = self.lower.shape
        if rows < columns:
            solution._singular(None)
        missing = -10 ** 6
        signature = np.where(pattern(self.upper), 1, np.where(pattern(self.lower), 0, missing))
        row_index, column_index = linear_sum_assignment(-signature)
        if np.any(signature[row_index, column_index] == missing):
            solution._singular(None)
        self.active[:] = False
        self.active[row_index] = True
        used = signature[row_index]
        c = np.zeros(columns, dtype=int)
        for _ in range(2 * columns + 4):
            d = np.max(np.where(used == missing, missing, used + c[:, None]), axis=0)
            updated = d[column_index] - used[np.arange(columns), column_index]
            if np.array_equal(updated, c):
                break
            c = updated
        else:
            raise DerivativeError(
                'An algebraic equation determines the derivative of its own solve variable. '
                'Declare that rate in a component dynamics property.'
            )
        self.offsets = np.maximum(d, 0)
        self.row_offsets[row_index] = c
        self.match = np.full(columns, -1)
        self.match[column_index] = row_index

    def first_stage(self, count):
        lowest = np.ones(len(self.offsets), dtype=int)
        lowest[count:] = 0
        return int(np.min(lowest - self.offsets)) if len(lowest) else 1

    def unknowns(self, stage, count):
        orders = stage + self.offsets
        lowest = np.ones(len(orders), dtype=int)
        lowest[count:] = 0
        selected = np.flatnonzero(orders >= lowest)
        return selected, orders[selected]

    def stage_matrix(self, rows, unknowns, orders, row_orders):
        """Matrix of the selected rows with respect to the selected unknown orders."""
        difference = orders[None, :] - row_orders[rows][:, None]
        upper = self.upper[np.ix_(rows, unknowns)]
        lower = self.lower[np.ix_(rows, unknowns)]
        flow = self.flow[rows][:, None]
        return np.where(flow, np.where(difference == 0, upper, 0.0)
                        - np.where(difference == -1, lower / row_orders[rows][:, None], 0.0),
                        np.where(difference == 0, lower, 0.0))

    def exact_coefficient(self, row, unknown, order, row_order):
        """Return the coefficient of ``unknown`` in ``row`` when the row structure fixes it.

        The second value tells whether ``phi`` may still respond to the unknown, which
        holds only while its partial derivative stays zero.
        """
        if self.assigned[row] == unknown and order == row_order:
            return 1.0, False
        if (self.rated[row] == unknown and self.flow[row] and order == row_order - 1
                and not self.upper[row, unknown]):
            return -1.0 / row_order, not 0 <= self.assigned[row] != unknown
        return None, False

    def factor(self, stage, unknowns, orders, solution):
        """Factor the rows that determine the selected unknown orders."""
        row_orders = stage + self.row_offsets + self.flow
        rows = np.flatnonzero(self.active & (row_orders >= 1))
        # Row scaling depends on the order only when flow rows use psi.
        key = (tuple(unknowns), tuple(rows), tuple(row_orders[rows]) if np.any(self.flow) else None)
        found = self.factors.get(key)
        if found is None:
            solution.system.statistics['factorizations'] += 1
            matrix = self.stage_matrix(rows, unknowns, orders, row_orders)
            if solution.structure.expanded and len(rows) > len(unknowns):
                chosen = self._independent(matrix, self.flow[rows])
                rows, matrix = rows[chosen], matrix[chosen]
            found = self.factors[key] = Factor(matrix), rows
        return found[0], found[1], row_orders

    @staticmethod
    def _independent(matrix, flow):
        """Keep declared rates, then the best-conditioned algebraic rows."""
        size = np.max(np.abs(matrix), axis=1)
        remaining = matrix / np.where(size == 0.0, 1.0, size)[:, None]
        chosen = []
        for candidates in (np.flatnonzero(flow), np.flatnonzero(~flow)):
            candidates = list(candidates)
            while candidates and len(chosen) < matrix.shape[1]:
                norms = np.linalg.norm(remaining[candidates], axis=1)
                best = int(np.argmax(norms))
                if norms[best] <= 1e-10:
                    break
                row = candidates.pop(best)
                chosen.append(row)
                unit = remaining[row] / norms[best]
                remaining = remaining - np.outer(remaining @ unit, unit)
        return np.sort(np.asarray(chosen, dtype=int))


def _unknown_indices(node):
    """Return the unknown indices that a node reproduces exactly, or ``None``."""
    if isinstance(node, Unknown):
        return np.atleast_1d(np.asarray(node.index, dtype=int))
    if isinstance(node, taylor.Stacked) and all(
            isinstance(member, Unknown) and np.ndim(member.index) == 0 for member in node.members):
        return np.asarray([member.index for member in node.members], dtype=int)
    return None


def _levels(blocks, pattern):
    """Group dependency-ordered blocks into levels of mutually independent blocks."""
    depth, result = {}, []
    for block in blocks:
        inside = set(block)
        level = 0
        for k in block:
            for dependency in np.flatnonzero(pattern[k]):
                dependency = int(dependency)
                if dependency not in inside and dependency in depth:
                    level = max(level, depth[dependency] + 1)
        for k in block:
            depth[k] = level
        if level == len(result):
            result.append([])
        result[level].append(block)
    return result


def _blocks(nodes, pattern):
    """Strongly connected blocks of ``pattern`` among ``nodes``, dependencies first."""
    index, low, stack, onstack, result = {}, {}, [], set(), []
    counter = [0]
    members = set(nodes)
    for root in nodes:
        if root in index:
            continue
        work = [(root, iter(np.flatnonzero(pattern[root])))]
        index[root] = low[root] = counter[0]
        counter[0] += 1
        stack.append(root)
        onstack.add(root)
        while work:
            node, successors = work[-1]
            advanced = False
            for successor in successors:
                successor = int(successor)
                if successor not in members:
                    continue
                if successor not in index:
                    index[successor] = low[successor] = counter[0]
                    counter[0] += 1
                    stack.append(successor)
                    onstack.add(successor)
                    work.append((successor, iter(np.flatnonzero(pattern[successor]))))
                    advanced = True
                    break
                if successor in onstack:
                    low[node] = min(low[node], index[successor])
            if advanced:
                continue
            work.pop()
            if work:
                low[work[-1][0]] = min(low[work[-1][0]], low[node])
            if low[node] == index[node]:
                block = []
                while True:
                    member = stack.pop()
                    onstack.discard(member)
                    block.append(member)
                    if member == node:
                        break
                result.append(sorted(block))
    return result
