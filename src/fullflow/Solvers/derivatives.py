"""Instantaneous rates from component equations and local network sensitivities."""
from __future__ import annotations

from contextvars import ContextVar
from dis import get_instructions
from functools import wraps, lru_cache
from types import FunctionType, MethodType
import operator
import math

import numpy as np
from scipy.optimize import least_squares

from fullflow.Exceptions import DerivativeError, FullFlowStateError, UnassignedStateError, MapRangeError, SensorDataStop
from fullflow.Solvers.sensitivities import SensitivityError, SensitivityFactor, coefficient_samples, local_difference
from fullflow.Solvers.jacobian import JacobianStructure
from fullflow.System.expressions import BinaryExpression, ValueReference, UnaryExpression, expression_series


class _RateDependencyError(DerivativeError):
    pass


class _AnalyticalRateError(DerivativeError):
    pass


_context = ContextVar('fullflow_rate_context', default=None)


class RateReference:
    __slots__ = ('source', 'result', 'root', 'order')
    _fullflow_rate_reference = True

    def __init__(self, source, result):
        self.source = source
        self.result = result
        parent = getattr(source, '_expr', None)
        self.root = parent.root if isinstance(parent, RateReference) else source
        self.order = parent.order+1 if isinstance(parent, RateReference) else 1

    def __call__(self):
        context = _context.get()
        if context is not None:
            return context(self)
        value = self.result._value
        if value is None:
            raise UnassignedStateError('State derivative requires a solved network operating point.')
        return value.copy() if isinstance(value, np.ndarray) else value


def derivative_of(source):
    from fullflow.System.State import State
    result = source._derivative_ref
    if result is None:
        result = State()
        result._expr = RateReference(source, result)
        source._derivative_ref = result
    context = _context.get()
    if getattr(context, '_discovery', False):
        context(result._expr)
    return result


def _numeric(value):
    from fullflow.System.State import is_state_like
    if is_state_like(value):
        value = value.value
    elif callable(value):
        value = value()
        if is_state_like(value):
            value = value.value
    array = np.asarray(value)
    if array.dtype.kind not in 'iuf' or not np.all(np.isfinite(array)):
        raise DerivativeError('Instantaneous derivatives require finite real numeric quantities.')
    return np.asarray(array, dtype=float)


def _zero(ref):
    try:
        value = np.asarray(ref.source.value)
        return np.zeros(value.shape) if value.ndim else 0.0
    except Exception:
        return 0.0


@lru_cache(maxsize=1024)
def _global_names(code):
    return tuple(instruction.argval for instruction in get_instructions(code)
                 if instruction.opname in ('LOAD_GLOBAL', 'LOAD_NAME'))


def graph_states(network, *, include_tracks=True, include_cached=True):
    """Follow State expressions and callable captures without walking external libraries."""
    from fullflow.System.State import State, is_state_like
    from fullflow.System.StateArray import StateArray
    from fullflow.System.Component import Component
    from fullflow.System.Balance import Balance
    seen = set()
    states = []

    def visit(obj):
        key = id(obj)
        if key in seen:
            return
        seen.add(key)
        if isinstance(obj, State):
            states.append(obj)
            if include_cached:
                visit(obj._derivative_ref)
            visit(obj._expr)
            if isinstance(obj._value, (dict, list, tuple)):
                visit(obj._value)
        elif isinstance(obj, StateArray):
            for member in obj._members.flat:
                visit(member)
            visit(obj._whole_array_source)
        elif is_state_like(obj):
            visit(getattr(obj, "_rate_state", None))
        elif isinstance(obj, RateReference):
            visit(obj.source)
            visit(obj.result)
        elif isinstance(obj, (ValueReference, UnaryExpression)):
            visit(obj.source)
        elif isinstance(obj, BinaryExpression):
            visit(obj.left)
            visit(obj.right)
        elif isinstance(obj, (Component, Balance)):
            for name, value in vars(obj).items():
                if name != 'network':
                    visit(value)
            for name in ('dynamics', 'balances', 'evaluate_states', 'pre_evaluation'):
                method = getattr(type(obj), name, None)
                if isinstance(method, property):
                    method = method.fget
                if isinstance(method, FunctionType):
                    visit(method)
        elif isinstance(obj, dict):
            for value in obj.values():
                visit(value)
        elif isinstance(obj, (tuple, list, set, frozenset)):
            for value in obj:
                visit(value)
        elif isinstance(obj, MethodType):
            visit(obj.__self__)
            visit(obj.__func__)
        elif isinstance(obj, FunctionType):
            for cell in obj.__closure__ or ():
                try:
                    visit(cell.cell_contents)
                except ValueError:
                    pass
            visit(obj.__defaults__)
            visit(obj.__kwdefaults__)
            for name in _global_names(obj.__code__):
                value = obj.__globals__.get(name)
                if isinstance(value, (State, StateArray, Component, Balance)):
                    visit(value)

    visit(network.time)
    visit(network.component_list)
    visit(network.balance_list)
    if include_tracks:
        visit(network.tracked_state_list)
    return states


def requests(network):
    return tuple(state._expr for state in graph_states(network)
                 if isinstance(state._expr, RateReference))


def with_rate_guess(method):
    @wraps(method)
    def wrapped(cache, *args, **kwargs):
        refs = getattr(cache, 'rate_requests', ())
        if not refs or _context.get() is not None:
            return method(cache, *args, **kwargs)
        def read(ref):
            return _zero(ref) if ref.result._value is None else ref.result._value
        token = _context.set(read)
        try:
            return method(cache, *args, **kwargs)
        finally:
            _context.reset(token)
    return wrapped


def derivative_discovery(method):
    @wraps(method)
    def wrapped(cache, *args, **kwargs):
        found = {}

        def discover(ref):
            found[id(ref)] = ref
            return _zero(ref)

        discover._discovery = True
        token = _context.set(discover)
        try:
            result = method(cache, *args, **kwargs)
            active = dict(found)
            for state in graph_states(cache.network, include_tracks=False, include_cached=False):
                if isinstance(state._expr, RateReference):
                    active[id(state._expr)] = state._expr
            for ref in requests(cache.network):
                found[id(ref)] = ref
            cache.rate_requests = tuple(found.values())
            cache.active_rate_requests = tuple(active.values())
            # These references also belong to the rollback state, even when only tracked.
            if cache.rate_requests and hasattr(cache, 'all_state_refs'):
                cache.all_state_refs = tuple({id(state): state for state in (*cache.all_state_refs,
                    *(ref.result for ref in cache.rate_requests))}.values())
                cache._history_state_refs = cache._states_with_history()
            return result
        finally:
            _context.reset(token)
    return wrapped


def _equations(cache, transient):
    from fullflow.Solvers.equations import component_dynamics
    if transient:
        dynamic = [(item.variable, item.state, cache._derivative_value(item), item.force_steady)
                   for item in cache.transient_items]
        algebraic = []
        cache._collect_algebraic_residuals(algebraic.append)
    else:
        dynamic = [(eq.variable, eq.state, float(_numeric(eq.derivative)), False)
                   for component in cache.active_component_list
                   for eq in component_dynamics(component)]
        from fullflow.Solvers.equations import balance_object_equations
        algebraic = [float(_numeric(eq.residual)) for component in cache.active_component_list
                     for eq in cache._component_balance_equations(component)]
        algebraic += [float(_numeric(eq.residual)) for balance in cache.balance_list
                      for eq in balance_object_equations(balance)]
    forced = [rate for _, _, rate, steady in dynamic if steady]
    dynamic = [entry for entry in dynamic if not entry[3]]
    return dynamic, np.r_[forced, algebraic]


def _expression_rate(source, rate, value):
    from fullflow.System.StateArray import StateArray
    if isinstance(source, StateArray):
        return np.asarray([rate(s) for s in source._members.flat]).reshape(source.shape)
    expr = getattr(source, '_expr', None)
    if isinstance(expr, ValueReference):
        return rate(expr.source)
    if isinstance(expr, UnaryExpression):
        return expr.tangent(value(expr.source), rate(expr.source))
    if isinstance(expr, BinaryExpression):
        a, b = value(expr.left), value(expr.right)
        da, db = rate(expr.left), rate(expr.right)
        op = expr.operation
        if op is operator.add:
            return da + db
        if op is operator.sub:
            return da - db
        if op is operator.mul:
            return da * b + a * db
        if op is operator.truediv:
            return (da * b - a * db) / b**2
        if op is np.matmul:
            return da @ b + a @ db
        if op is np.dot:
            return np.dot(da, b) + np.dot(a, db)
        if op is np.cross:
            return np.cross(da, b) + np.cross(a, db)
        if op is operator.pow:
            if np.all(db == 0):
                return b * np.where(b == 0, 1., a)**(b-1) * da
            if np.any(a <= 0):
                raise ValueError("Variable exponents require a positive base.")
            return a**b * (db*np.log(a) + b*da/a)
    return None


class RateEvaluator:
    def __init__(self, cache, plain, transient, *, refs=None, require_coordinates=False, numerical_outputs=False):
        self.cache = cache
        self.network = cache.network
        self.plain = plain
        self.transient = transient
        self.refs = cache.rate_requests if refs is None else tuple(refs)
        self.require_coordinates = require_coordinates
        self.numerical_outputs = numerical_outputs
        self.eliminate_direct = False
        self.w = tuple(cache.iteration_variables)
        self.w0 = np.asarray([float(s.value) for s in self.w])
        self.t0 = float(self.network.time.value)
        self.shapes = [np.shape(_zero(ref)) for ref in self.refs]
        self.sizes = [int(np.prod(shape, dtype=int)) for shape in self.shapes]
        self.offsets = np.cumsum([0, *self.sizes])
        self.indices = {id(ref): i for i, ref in enumerate(self.refs)}
        self.q = np.zeros(self.offsets[-1])
        for i, ref in enumerate(self.refs):
            if ref.result._value is not None:
                previous = np.asarray(ref.result._value)
                if previous.shape == self.shapes[i] and np.all(np.isfinite(previous)):
                    self.q[self.offsets[i]:self.offsets[i+1]] = previous.ravel()
        self.states = graph_states(self.network)

    def read(self, ref):
        i = self.indices.get(id(ref))
        if i is None:
            raise DerivativeError('Declare derivative references before initializing the network.')
        value = self.q[self.offsets[i]:self.offsets[i+1]].reshape(self.shapes[i])
        return value.copy() if value.ndim else float(value)

    def checkpoint(self):
        from fullflow.Solvers.linearization.checkpoints import OperatingCheckpoint
        from fullflow.Solvers.state_copy import NetworkStateSnapshot
        result = OperatingCheckpoint(self.network, self.cache, capture_signature=False)
        known = set(result.states.states)
        extras = [state for state in self.states if state not in known]
        extra = NetworkStateSnapshot(extras)
        result.states.states.extend(extras)
        result.states.values.update(extra.values)
        result.modes = result.mode_signature()
        return result

    def sample(self, w, t, q, *, outputs=True):
        if not self.eliminate_direct:
            return self._sample(w, t, q, outputs=outputs)
        q = np.array(q, dtype=float, copy=True)
        pairs = [(self.offsets[i], self.direct[id(ref.source)])
                 for i, ref in enumerate(self.refs)
                 if id(ref.source) in self.direct and self.sizes[i] == 1]
        if not pairs:
            return self._sample(w, t, q, outputs=outputs)
        indices, rows = map(np.asarray, zip(*pairs))

        def residual(values):
            q[indices] = values
            _, rates, _ = self._sample(w, t, q, outputs=False)
            return values - rates[rows]

        # Substitute registered rates before differentiating storage or balances.
        initial = q[indices].copy()
        delta = residual(initial)
        target = initial - delta
        scale = np.maximum(1., np.abs(target))
        if np.max(np.abs(residual(target)/scale), initial=0.) > 1e-10:
            solved = least_squares(lambda values: residual(values)/scale, target,
                                   ftol=1e-12, xtol=1e-12, gtol=1e-12, max_nfev=50)
            target = solved.x
            if np.max(np.abs(residual(target)/scale), initial=0.) > 1e-10:
                raise _RateDependencyError('Registered rates could not be eliminated consistently.')
        # A singular direct-rate subsystem must not be treated as an independent input.
        center = residual(target)
        jac = np.empty((len(indices), len(indices)))
        for i in range(len(indices)):
            trial = target.copy()
            h = np.cbrt(np.finfo(float).eps)*max(1., abs(target[i]))
            trial[i] += h
            jac[:, i] = (residual(trial)-center)/h
        SensitivityFactor(jac)
        q[indices] = target
        return self._sample(w, t, q, outputs=outputs)

    def _sample(self, w, t, q, *, outputs=True):
        self.snapshot.restore()
        self.q = np.asarray(q, dtype=float)
        for state, value in zip(self.w, w):
            state.value = float(value)
        self.network.time.value = float(t)
        if self.transient:
            self.cache.apply_sequence_commands(float(t))
        for component in self.cache.component_list:
            prepare = getattr(type(component), '_rate_sample', None)
            if prepare is not None:
                prepare(component, float(t), id(component) in self.cache._direct_sensor_balance_owner_ids)
        self.cache.run_pre_evaluation()
        self.plain()
        if any(not np.isclose(float(state.value), value, rtol=1e-13, atol=0.)
               for state, value in zip(self.w, w)):
            raise DerivativeError('A component overwrote an independent sensitivity coordinate.')
        dynamic, algebraic = _equations(self.cache, self.transient)
        signature = tuple((id(a), id(b)) for a, b, _, _ in dynamic)
        if hasattr(self, 'signature') and self.signature != signature:
            raise DerivativeError('Equation structure changed during derivative evaluation.')
        self.signature = signature
        x = np.asarray([float(_numeric(s)) for _, s, _, _ in dynamic])
        f = np.asarray([r for _, _, r, _ in dynamic])
        for i in tuple(getattr(self, 'valid_explicit_sources', ())):
            try:
                if not np.allclose(_numeric(self.explicit_sources[i]), f[i], rtol=16*np.finfo(float).eps, atol=0.):
                    self.valid_explicit_sources.discard(i)
            except (ValueError, TypeError, ArithmeticError):
                self.valid_explicit_sources.discard(i)
        for key in tuple(getattr(self, 'constant_candidates', ())):
            state, value = self.constant_candidates[key]
            try:
                if not np.array_equal(_numeric(state), value):
                    del self.constant_candidates[key]
            except (ValueError, TypeError, ArithmeticError):
                del self.constant_candidates[key]
        y = np.concatenate([_numeric(s).ravel() for s in self.leaves]) if outputs and self.leaves else np.empty(0)
        if not np.all(np.isfinite(np.r_[x, algebraic, f, y])):
            raise DerivativeError('Non-finite derivative sensitivity sample.')
        return np.r_[x, algebraic, y], f, dynamic

    def prepare_leaves(self, dynamic):
        self.direct = {id(s): i for i, (_, s, _, _) in enumerate(dynamic)}
        self.variables = {id(s): i for i, s in enumerate(self.w)}
        self.leaves = []
        self.rules = {}
        self.series_rules = {}
        for component in self.cache.component_list:
            series_provider = getattr(type(component), '_rate_series', None)
            if series_provider is not None:
                self.series_rules.update((id(state), rule) for state, rule in series_provider(component))
            provider = getattr(type(component), '_rate_rules', None)
            if provider is not None:
                for state, dependencies, gradient in provider(component):
                    self.rules[id(state)] = (dependencies, gradient)
        seen = set()

        def visit(source):
            from fullflow.System.StateArray import StateArray
            key = id(source)
            if key in seen or key in self.direct or key in self.variables or source is self.network.time:
                return
            seen.add(key)
            if self.numerical_outputs:
                self.leaves.append(source)
                return
            expr = getattr(source, '_expr', None)
            if isinstance(expr, RateReference):
                raise _RateDependencyError('Differentiated outputs depend on other instantaneous rates.')
            if key in self.rules:
                for dependency in self.rules[key][0]:
                    visit(dependency)
                return
            if isinstance(source, StateArray):
                for member in source._members.flat:
                    visit(member)
                return
            if isinstance(expr, (ValueReference, UnaryExpression)):
                visit(expr.source)
                return
            if isinstance(expr, BinaryExpression) and expr.operation in (operator.add, operator.sub,
                    operator.mul, operator.truediv, operator.pow, np.matmul, np.dot, np.cross):
                visit(expr.left)
                visit(expr.right)
                return
            self.leaves.append(source)

        for ref in self.refs:
            if not _rate_depth(ref.source):
                visit(ref.source)
        shapes = [np.shape(_numeric(s)) for s in self.leaves]
        ends = np.cumsum([0, *(int(np.prod(shape, dtype=int)) for shape in shapes)])
        self.leaf_slices = {id(s): (slice(ends[i], ends[i+1]), shapes[i]) for i, s in enumerate(self.leaves)}

    def sensitivities(self, q, base, *, dense=False):
        # Perturb independent coordinates, not accepted-step history.
        eps = np.cbrt(np.finfo(float).eps)
        invalid = (ValueError, ArithmeticError, FullFlowStateError, MapRangeError, SensorDataStop)
        jac = None
        structure = None
        if len(self.w) >= 12 and not self.eliminate_direct:
            key = (self.cache.version, self.transient, self.signature,
                   tuple(map(id, self.w)), tuple(map(id, self.leaves)), base.size)
            stored = getattr(self.cache, '_rate_sensitivity_structure', None)
            if stored is None or stored[0] != key:
                stored = (key, JacobianStructure())
                self.cache._rate_sensitivity_structure = stored
            structure = stored[1]
            steps = eps * np.maximum(1., np.abs(self.w0))
            interior = all(state.lower_bound <= value-step and value+step <= state.upper_bound
                           for state, value, step in zip(self.w, self.w0, steps))
            # Relearn periodically; a sparse pattern is a hint, not an equation contract.
            if (not dense and not getattr(self, "_dense_sensitivity", False)
                    and interior and structure.groups
                    and structure.colored_builds - getattr(structure, "_rate_last_dense", 0) < 15):
                try:
                    jac = structure.central_sensitivity(
                        self.w0, base, lambda w: self.sample(w, self.t0, q)[0], steps)
                except invalid:
                    structure.rejections += 1
                    structure.groups = ()
        self.used_coloring = jac is not None
        if jac is None:
            jac = np.empty((base.size, len(self.w)))
            for i, state in enumerate(self.w):
                h = eps * max(1., abs(self.w0[i]))
                plus = state.upper_bound - self.w0[i]
                minus = self.w0[i] - state.lower_bound

                def at(delta):
                    w = self.w0.copy()
                    w[i] += delta
                    if w[i] == self.w0[i]:
                        raise SensitivityError('Perturbation is below coordinate precision.')
                    return self.sample(w, self.t0, q)[0]

                failure = None
                for _ in range(4):
                    try:
                        if min(plus, minus) >= h:
                            jac[:, i] = local_difference(at, base, h)
                        else:
                            side, room = (1, plus) if plus >= minus else (-1, minus)
                            jac[:, i] = local_difference(at, base, min(h, room), side)
                        break
                    except invalid as error:
                        failure = error
                        h *= .5
                else:
                    for side, room in ((1, plus), (-1, minus)):
                        try:
                            jac[:, i] = local_difference(at, base, min(h, room), side)
                            break
                        except invalid as error:
                            failure = error
                    else:
                        raise DerivativeError(f'No valid local perturbation for {state.label}: {failure}') from failure
            if structure is not None:
                structure.observe(jac, exact_support=True)
                structure.dense_builds += 1
                # Reset the refresh interval after a dense build.
                structure._rate_last_dense = structure.colored_builds
        h = eps * max(1., abs(self.t0))
        at_time = lambda delta: self.sample(self.w0, self.t0+delta, q)[0]
        failure = None
        for _ in range(4):
            try:
                time_rate = local_difference(at_time, base, h, 1)
                break
            except invalid as error:
                failure = error
                h *= .5
        else:
            if isinstance(failure, (MapRangeError, SensorDataStop)) and self.t0 > 0:
                time_rate = local_difference(at_time, base, min(h, self.t0), -1)
            else:
                raise DerivativeError(f'No valid time sensitivity: {failure}') from failure
        for row, (_, state, _, _) in enumerate(self.sample(self.w0, self.t0, q)[2]):
            if id(state) in self.variables:
                jac[row] = 0.
                jac[row, self.variables[id(state)]] = 1.
                time_rate[row] = 0.
        return jac, time_rate

    def predicted(self, q, base, jac, time_rate, n):
        current, f, dynamic = self.sample(self.w0, self.t0, q)
        rows = self.equation_count
        # Storage and algebraic equations must not depend on unresolved rates.
        if not np.allclose(current, base, rtol=2e-10, atol=2e-11):
            raise _RateDependencyError('Rate-dependent storage, balances, or differentiated outputs require an extended rate formulation.')
        rhs = np.r_[f, np.zeros(rows-n)] - time_rate[:rows]
        try:
            wdot = self.factor.solve(rhs[:, None])[:, 0]
        except SensitivityError as error:
            raise DerivativeError(str(error)) from error
        self.last_wdot = wdot
        out = jac[rows:] @ wdot + time_rate[rows:]
        memo = {}
        active = set()

        def rate(source):
            key = id(source)
            if key in memo:
                return memo[key]
            if key in active:
                raise DerivativeError('Cyclic analytical rate dependency.')
            active.add(key)
            if key in self.direct:
                value = f[self.direct[key]]
            elif key in self.variables:
                value = wdot[self.variables[key]]
            elif source is self.network.time:
                value = 1.
            elif key in self.leaf_slices:
                section, shape = self.leaf_slices[key]
                value = out[section].reshape(shape)
            else:
                try:
                    if key in self.rules:
                        dependencies, gradient = self.rules[key]
                        value = sum(a*rate(b) for a, b in zip(gradient(), dependencies))
                    else:
                        with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
                            value = _expression_rate(source, rate, _numeric)
                    if value is None or not np.all(np.isfinite(value)):
                        raise ValueError('Analytical rate is unavailable or non-finite.')
                except (ValueError, TypeError, ArithmeticError) as error:
                    raise _AnalyticalRateError(str(error)) from error
            memo[key] = value
            active.remove(key)
            return value
        explicit = None
        results = []
        for ref in self.refs:
            if _rate_depth(ref.source):
                if explicit is None:
                    explicit = ExplicitRates(self)
                result = explicit.series(ref.source, 1)[1]
            else:
                result = rate(ref.source)
            results.append(np.asarray(result).ravel())
        return np.concatenate(results) if results else np.empty(0)

    def run(self):
        try:
            try:
                return self._run()
            except DerivativeError:
                if not getattr(self, 'used_coloring', False):
                    raise
                self._dense_sensitivity = True
                return self._run()
        except _RateDependencyError:
            if self.eliminate_direct or not any(id(ref.source) in self.direct for ref in self.refs):
                raise
            self.eliminate_direct = True
            return self._run()

    def _run(self):
        self.used_coloring = False
        original = self.checkpoint()
        self.snapshot = original
        token = _context.set(self.read)
        try:
            self.leaves = []
            _, _, dynamic = self.sample(self.w0, self.t0, self.q)
            self.prepare_leaves(dynamic)
            q0 = self.q.copy()
            base, f, _ = self.sample(self.w0, self.t0, q0)
            n = len(f)
            if any(_rate_depth(ref.source) for ref in self.refs):
                sources = _equation_sources(self.cache, self.transient)
                self.explicit_sources = sources[-n:] if n else []
                self.valid_explicit_sources = set(range(len(self.explicit_sources)))
                self.constant_candidates = {}
                for state in self.states:
                    if id(state) in self.variables or id(state) in self.direct or state is self.network.time or state._expr is not None:
                        continue
                    try:
                        self.constant_candidates[id(state)] = (state, _numeric(state).copy())
                    except (ValueError, TypeError, ArithmeticError):
                        pass
            direct_only = (not self.require_coordinates and
                           all(id(ref.source) in self.direct for ref in self.refs))
            self.equation_count = len(base) - sum(s.stop-s.start for s, _ in self.leaf_slices.values())
            if not direct_only and self.equation_count < len(self.w):
                raise DerivativeError('Rate recovery requires sufficiently many independent equations.')
            if direct_only:
                def predict(q):
                    _, f, _ = self.sample(self.w0, self.t0, q, outputs=False)
                    return np.asarray([f[self.direct[id(ref.source)]] for ref in self.refs])
            else:
                # Unresolved rate-dependent storage or balances need more equations.
                for ref in self.refs:
                    i = self.indices.get(id(ref))
                    if i is None:
                        continue
                    for j in range(self.offsets[i], self.offsets[i+1]):
                        probe = q0.copy()
                        probe[j] += 1e-4 * max(1., abs(probe[j]))
                        changed = self.sample(self.w0, self.t0, probe)[0]
                        if not np.allclose(changed, base, rtol=2e-10, atol=2e-11):
                            raise _RateDependencyError('Rate-dependent storage, balances, or differentiated outputs require an extended rate formulation.')
                jac, time_rate = self.sensitivities(q0, base)
                try:
                    self.factor = SensitivityFactor(jac[:self.equation_count])
                except SensitivityError:
                    if not self.used_coloring:
                        raise
                    jac, time_rate = self.sensitivities(q0, base, dense=True)
                    self.factor = SensitivityFactor(jac[:self.equation_count])
                def predict(q):
                    return self.predicted(q, base, jac, time_rate, n)
            def checked(q):
                value = np.asarray(predict(q), dtype=float)
                if value.shape != q0.shape or not np.all(np.isfinite(value)):
                    raise DerivativeError('Non-finite rate or inconsistent derivative shape.')
                return value
            target = checked(q0)
            scale = np.maximum(1., np.abs(target))
            def residual(q):
                return (q-checked(q))/scale
            if np.max(np.abs(residual(target)), initial=0.) > 1e-8:
                solved = least_squares(residual, target, ftol=1e-10, xtol=1e-10, gtol=1e-10, max_nfev=50)
                target = solved.x
                if np.max(np.abs(residual(target)), initial=0.) > 1e-8:
                    raise DerivativeError('Coupled instantaneous rates did not converge.')
            active = {id(ref) for ref in getattr(self.cache, 'active_rate_requests', ())}
            indices = [j for i, ref in enumerate(self.refs) if id(ref) in active
                       for j in range(self.offsets[i], self.offsets[i+1])]
            if indices:
                center = residual(target)[indices]
                jacobian = np.empty((len(indices), len(indices)))
                for col, j in enumerate(indices):
                    step = np.cbrt(np.finfo(float).eps)*max(1., abs(target[j]))
                    trial = target.copy()
                    trial[j] += step
                    try:
                        jacobian[:, col] = (residual(trial)[indices]-center)/step
                    except (ValueError, ArithmeticError, FullFlowStateError, MapRangeError):
                        trial[j] = target[j]-step
                        jacobian[:, col] = (center-residual(trial)[indices])/step
                SensitivityFactor(jacobian)
            if not direct_only:
                checked(target)
            self.sample(self.w0, self.t0, target)
            for ref in self.refs:
                ref.result._value = self.read(ref)
        except Exception:
            original.restore()
            raise
        finally:
            _context.reset(token)


def _rate_depth(source):
    from fullflow.System.StateArray import StateArray
    expr = getattr(source, '_expr', None)
    if isinstance(expr, RateReference):
        return 1 + _rate_depth(expr.source)
    if isinstance(expr, (ValueReference, UnaryExpression)):
        return _rate_depth(expr.source)
    if isinstance(expr, BinaryExpression):
        return max(_rate_depth(expr.left), _rate_depth(expr.right))
    if isinstance(source, StateArray):
        return max((_rate_depth(s) for s in source._members.flat), default=0)
    return 0


class _OpaqueSeries(ValueError):
    pass


def _equation_sources(cache, transient):
    from fullflow.Solvers.equations import component_dynamics, balance_object_equations, _balance_entries
    if transient:
        dynamic = [(item.state, cache._current_derivative(item), item.force_steady) for item in cache.transient_items]
        balances = [residual for owner in cache.algebraic_residual_owners
                    for _, residual in cache._component_balance_equations(owner, _balance_entries)]
        balances += [eq.residual for owner in cache.balance_residual_owners for eq in balance_object_equations(owner)]
    else:
        dynamic = [(eq.state, eq.derivative, False) for owner in cache.active_component_list for eq in component_dynamics(owner)]
        balances = [eq.residual for owner in cache.active_component_list for eq in cache._component_balance_equations(owner)]
        balances += [eq.residual for owner in cache.balance_list for eq in balance_object_equations(owner)]
    return ([s for s, _, steady in dynamic if not steady] + [r for _, r, steady in dynamic if steady]
            + balances + [r for _, r, steady in dynamic if not steady])


def _known_series(source, order, leaves, known, memo):
    from fullflow.System.State import is_state_like
    from fullflow.System.StateArray import StateArray
    key = id(source), order
    if key in memo:
        return memo[key]
    if not is_state_like(source):
        if not isinstance(source, (int, float, np.number, np.ndarray)):
            raise _OpaqueSeries
        value = _numeric(source)
        return [value, *(np.zeros_like(value) for _ in range(order))]
    if id(source) in leaves:
        result = leaves[id(source)](order)
    elif isinstance(source, StateArray):
        parts = [_known_series(member, order, leaves, known, memo) for member in source._members.flat]
        result = [np.asarray([part[k] for part in parts]).reshape(source.shape) for k in range(order+1)]
    elif getattr(source, '_expr', None) is None and id(source) not in known:
        value = _numeric(source)
        result = [value, *(np.zeros_like(value) for _ in range(order))]
    else:
        result = expression_series(getattr(source, '_expr', None),
            lambda s, n: _known_series(s, n, leaves, known, memo), order)
        if result is None:
            raise _OpaqueSeries
    if not all(np.all(np.isfinite(v)) for v in result):
        raise _OpaqueSeries
    memo[key] = result
    return result


class ExplicitRates:
    """Resolve higher rates of explicit, independent governing expressions."""
    def __init__(self, evaluator):
        self.evaluator = evaluator
        dynamic = _equations(evaluator.cache, evaluator.transient)[0]
        sources = _equation_sources(evaluator.cache, evaluator.transient)
        n = len(dynamic)
        self.sources = {id(s): (i, r) for i, ((_, s, _, _), r) in enumerate(zip(dynamic, sources[-n:] if n else []))}
        self.known = {id(state) for state in evaluator.states}
        self.memo = {}
        self.active = set()

    def series(self, source, order):
        from fullflow.System.State import is_state_like
        from fullflow.System.StateArray import StateArray
        key = id(source), order
        if key in self.memo:
            return self.memo[key]
        if key in self.active or any(identity == id(source) and level <= order for identity, level in self.active):
            raise _RateDependencyError('Cyclic higher-order governing rate dependency.')
        self.active.add(key)
        try:
            expr = getattr(source, '_expr', None)
            if order == 0:
                result = [_numeric(source)]
            elif isinstance(expr, RateReference):
                parent = self.series(expr.source, order+1)
                result = [(k+1)*parent[k+1] for k in range(order+1)]
            elif id(source) in self.sources:
                i, rate_source = self.sources[id(source)]
                if order > 1 and i not in self.evaluator.valid_explicit_sources:
                    raise _RateDependencyError('Higher-order governing rate is not an explicit live expression.')
                rate = self.series(rate_source, order-1)
                result = [_numeric(source), *(v/(k+1) for k, v in enumerate(rate))]
            elif source is self.evaluator.network.time:
                result = [float(source.value), 1., *([0.]*(order-1))]
            elif isinstance(source, StateArray):
                entries = [self.series(member, order) for member in source._members.flat]
                result = [np.asarray([entry[k] for entry in entries]).reshape(source.shape) for k in range(order+1)]
            elif not is_state_like(source) or (expr is None and (id(source) not in self.known or id(source) in self.evaluator.constant_candidates)):
                value = _numeric(source)
                result = [value, *(np.zeros_like(value) for _ in range(order))]
            else:
                result = expression_series(expr, self.series, order)
                if result is None:
                    raise _RateDependencyError('Higher-order governing rate depends on an opaque or implicit equation.')
            if not all(np.all(np.isfinite(v)) for v in result):
                raise _RateDependencyError('Explicit higher-order rate is non-finite.')
            self.memo[key] = result
            return result
        finally:
            self.active.remove(key)


class TaylorRates:
    """Recover Taylor coefficients of a regular local network solution."""
    def __init__(self, cache, plain, transient):
        self.cache = cache
        self.plain = plain
        self.transient = transient
        self.refs = cache.rate_requests
        self.active = tuple(getattr(cache, 'active_rate_requests', ()))
        self.base = RateEvaluator(cache, plain, transient, refs=self.active, require_coordinates=True)
        self.memo = {}
        self.in_progress = set()

    def sample(self, delta, reader, coefficients):
        w = np.polynomial.polynomial.polyval(delta, np.asarray(coefficients))
        t = self.base.t0 + delta
        self.checkpoint.restore()
        if self.active:
            for state, value in zip(self.base.w, w):
                state.value = float(value)
            self.base.network.time.value = float(t)
            local = RateEvaluator(self.cache, self.plain, self.transient, refs=self.active, require_coordinates=True)
            local.run()
            return reader(local)
        token = _context.set(self.base.read)
        try:
            self.base.sample(w, t, self.q)
            return reader(self.base)
        finally:
            _context.reset(token)

    def coefficients(self, order, reader, coordinates=None):
        coordinates = self.w if coordinates is None else coordinates
        scale = max(1./max(1., abs(self.base.t0)), np.max(np.abs(self.w[1])/np.maximum(1., np.abs(self.w[0])), initial=0.))
        h = np.finfo(float).eps**(1./(order+8))/scale
        failure = None
        for _ in range(4):
            for side in (0, 1, -1):
                try:
                    return coefficient_samples(order, lambda d: self.sample(d, reader, coordinates), h, side)
                except (ValueError, ArithmeticError, FullFlowStateError, MapRangeError, SensorDataStop, SensitivityError, np.linalg.LinAlgError) as error:
                    failure = error
            h *= .5
        raise DerivativeError(f'Unable to recover Taylor coefficient of order {order}: {failure}') from failure

    def equations(self, evaluator):
        dynamic, algebraic = _equations(self.cache, self.transient)
        x = np.asarray([float(_numeric(s)) for _, s, _, _ in dynamic])
        f = np.asarray([r for _, _, r, _ in dynamic])
        return np.r_[x, algebraic, f]

    def equation_coefficients(self, order):
        self.checkpoint.restore()
        sources = _equation_sources(self.cache, self.transient)
        count = self.base.equation_count + len(self.dynamic)
        if len(sources) != count:
            return self.coefficients(order, self.equations)
        declarative = _declarative_network(self.cache, self.transient)
        known = set() if declarative else {id(state) for state in self.base.states}
        leaves = {id(state): (lambda n, i=i: [self.w[k][i] if k < len(self.w) else 0. for k in range(n+1)])
                  for i, state in enumerate(self.base.w)}
        leaves[id(self.base.network.time)] = lambda n: [self.base.t0, *([1.] if n else []), *([0.]*max(0,n-1))]
        candidates = {}
        memo = {}
        for i, source in enumerate(sources):
            try:
                candidates[i] = _known_series(source, order, leaves, known, memo)
            except (_OpaqueSeries, ValueError, ArithmeticError, TypeError):
                pass
        if declarative and len(candidates) == count:
            return np.stack([candidates[i] for i in range(count)], axis=1)
        valid = set(candidates)

        def reader(evaluator):
            actual = self.equations(evaluator)
            for i in tuple(valid):
                try:
                    # Equation properties may construct expressions from current numeric values.
                    if not np.allclose(_numeric(sources[i]), actual[i], rtol=16*np.finfo(float).eps, atol=0.):
                        valid.discard(i)
                except (ValueError, ArithmeticError, TypeError):
                    valid.discard(i)
            return actual

        result = self.coefficients(order, reader)
        for i in valid:
            result[:, i] = candidates[i]
        return result

    def advance(self, order):
        n = len(self.dynamic)
        m = len(self.base.w)
        rows = self.base.equation_count
        for k in range(len(self.w), order+1):
            if self.active:
                result = self.coefficients(k-1, lambda evaluator: np.r_[evaluator.last_wdot, self.equations(evaluator)[rows:]])
                rate = result[k-1, :m]
                f = result[k-1, m:]
                self.w.append(rate/k)
            else:
                result = self.equation_coefficients(k)
                low = result[k, :rows].copy()
                for row, (_, state, _, _) in enumerate(self.dynamic):
                    if id(state) in self.base.variables:
                        low[row] = 0.
                f = result[k-1, rows:]
                rhs = np.r_[f/k, np.zeros(rows-n)]-low
                self.w.append(self.base.factor.solve(rhs[:, None])[:, 0])
            self.f.append(f/k)

    def series(self, source, order):
        key = id(source), order
        if key in self.memo:
            return self.memo[key]
        if key in self.in_progress:
            raise DerivativeError('Cyclic derivative dependency.')
        self.in_progress.add(key)
        try:
            return self._series(source, order)
        finally:
            self.in_progress.remove(key)

    def _series(self, source, order):
        from fullflow.System.StateArray import StateArray
        key = id(source), order
        if order >= len(self.w):
            self.advance(order)
        expr = getattr(source, '_expr', None)
        if id(source) in self.direct:
            i = self.direct[id(source)]
            result = [self.x[i], *(self.f[k-1][i] for k in range(1, order+1))]
        elif id(source) in self.base.variables:
            i = self.base.variables[id(source)]
            result = [self.w[k][i] for k in range(order+1)]
        elif source is self.base.network.time:
            result = [self.base.t0, *([1.] if order else []), *([0.]*max(0, order-1))]
        elif id(source) in self.base.series_rules:
            self.checkpoint.restore()
            result = self.base.series_rules[id(source)](self.series, order)
        elif isinstance(expr, RateReference):
            parent = self.series(expr.source, order+1)
            result = [(k+1)*parent[k+1] for k in range(order+1)]
        elif isinstance(source, StateArray):
            entries = [self.series(member, order) for member in source._members.flat]
            result = [np.asarray([entry[k] for entry in entries]).reshape(source.shape) for k in range(order+1)]
        else:
            self.checkpoint.restore()
            try:
                with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
                    result = expression_series(expr, self.series, order)
            except (ValueError, TypeError, ArithmeticError):
                result = None
            if result is None or not all(np.all(np.isfinite(v)) for v in result):
                if order == 0:
                    result = [_numeric(source)]
                elif order == 1 and id(source) in self.base.rules:
                    deps, gradient = self.base.rules[id(source)]
                    result = [_numeric(source), sum(g*self.series(dep, 1)[1] for g, dep in zip(gradient(), deps))]
                else:
                    result = self.output_coefficients(source, order)
        self.memo[key] = result
        return result

    def output_coefficients(self, source, order):
        self.checkpoint.restore()
        dependencies = {}
        active = set(map(id, self.active))

        def discover(ref):
            if id(ref) in active:
                return ref.result._value
            if id(ref) not in dependencies:
                token = _context.set(None)
                try:
                    dependencies[id(ref)] = self.series(ref.result, order)
                finally:
                    self.checkpoint.restore()
                    _context.reset(token)
            return dependencies[id(ref)][0]

        token = _context.set(discover)
        try:
            _numeric(source)
        finally:
            _context.reset(token)

        def reader(evaluator):
            delta = float(self.base.network.time.value)-self.base.t0
            def read(ref):
                if id(ref) in active:
                    return evaluator.read(ref)
                if id(ref) in dependencies:
                    return np.polynomial.polynomial.polyval(delta, np.asarray(dependencies[id(ref)]))
                raise DerivativeError('Derivative dependency changed during local evaluation.')
            token = _context.set(read)
            try:
                return _numeric(source)
            finally:
                _context.reset(token)

        return self.coefficients(order, reader, self.w[:order+1])

    def run(self):
        self.base.run()
        self.checkpoint = self.base.checkpoint()
        self.q = self.base.q.copy()
        self.dynamic = _equations(self.cache, self.transient)[0]
        self.direct = {id(s): i for i, (_, s, _, _) in enumerate(self.dynamic)}
        self.x = [float(_numeric(s)) for _, s, _, _ in self.dynamic]
        self.w = [self.base.w0, self.base.last_wdot]
        self.f = [np.asarray([r for _, _, r, _ in self.dynamic])]
        active = set(map(id, self.active))
        order = max((1+_rate_depth(ref.source) for ref in self.refs if id(ref) not in active), default=1)
        try:
            self.advance(order)
            results = []
            for ref in self.refs:
                try:
                    value = ref.result._value if id(ref) in active else self.series(ref.source, 1)[1]
                    if id(ref) in active:
                        value = self.q[self.base.offsets[self.base.indices[id(ref)]]:self.base.offsets[self.base.indices[id(ref)]+1]].reshape(self.base.shapes[self.base.indices[id(ref)]])
                    result = np.asarray(value, dtype=float)
                    if not np.all(np.isfinite(result)):
                        raise DerivativeError('Non-finite instantaneous derivative.')
                except (ValueError, TypeError, ArithmeticError, np.linalg.LinAlgError) as error:
                    raise DerivativeError(f'Unable to calculate derivative of {ref.root.label} (order={ref.order}): {error}') from error
                results.append(result)
        finally:
            self.checkpoint.restore()
        for ref, result in zip(self.refs, results):
            ref.result._value = result.copy() if result.ndim else float(result)


@lru_cache(maxsize=256)
def _declarative_attributes(code):
    """Recognize straight-line equation construction without numeric reads or callbacks."""
    instructions = tuple(get_instructions(code))
    attrs = set()
    owner = code.co_varnames[0]
    loads = {'LOAD_FAST', 'LOAD_FAST_BORROW', 'LOAD_FAST_CHECK'}
    for i, ins in enumerate(instructions):
        op = ins.opname
        if op in loads:
            if ins.argval == owner and (i+1 == len(instructions) or instructions[i+1].opname != 'LOAD_ATTR'):
                return None
        elif op == 'LOAD_ATTR':
            if not i or instructions[i-1].opname not in loads or instructions[i-1].argval != owner:
                return None
            attrs.add(ins.argval)
        elif op in ('LOAD_CONST', 'LOAD_SMALL_INT'):
            if type(ins.argval) not in (int, float):
                return None
        elif op == 'BINARY_OP':
            if ins.argrepr not in ('+', '-', '*', '/', '**'):
                return None
        elif op in ('LOAD_FAST_LOAD_FAST', 'LOAD_FAST_BORROW_LOAD_FAST_BORROW'):
            if not isinstance(ins.argval, tuple) or owner in ins.argval:
                return None
        elif op not in ('RESUME', 'NOP', 'STORE_FAST', 'BUILD_LIST', 'BUILD_TUPLE',
                        'UNARY_NEGATIVE', 'RETURN_VALUE', 'CACHE', 'EXTENDED_ARG'):
            return None
    return frozenset(attrs)


def _declarative_value(value, seen):
    from fullflow.System.State import State
    if type(value) in (int, float):
        return True
    if type(value) is not State:
        return False
    key = id(value)
    if key in seen:
        return True
    seen.add(key)
    expr = value._expr
    if expr is None:
        return type(value._value) in (float, int, np.ndarray)
    if isinstance(expr, ValueReference):
        return _declarative_value(expr.source, seen)
    if isinstance(expr, BinaryExpression):
        return (expr.operation in (operator.add, operator.sub, operator.mul, operator.truediv,
                                   operator.pow, np.matmul, np.dot, np.cross) and
                _declarative_value(expr.left, seen) and _declarative_value(expr.right, seen))
    if isinstance(expr, UnaryExpression):
        return (expr.function in (operator.neg, math.exp, math.expm1, math.log, math.log2, math.log10,
                    math.log1p, math.sqrt, math.sin, math.cos, math.tan, math.sinh, math.cosh, math.tanh,
                    math.asin, math.acos, math.atan, math.asinh, math.acosh, math.atanh) and
                _declarative_value(expr.source, seen))
    return False


def _declarative_network(cache, transient):
    from inspect import getattr_static
    from fullflow.System.Component import Component
    if not transient or getattr(cache, 'active_rate_requests', ()):
        return False
    if cache.balance_list or cache._apply_command_hooks:
        return False
    seen = set()
    for component in cache.component_list:
        cls = type(component)
        if (cls.__getattribute__ is not object.__getattribute__ or hasattr(cls, '__getattr__') or
                any(getattr(getattr(component, name), '__func__', None) is not getattr(Component, name) for name in
                    ('evaluate_states', 'pre_evaluation', 'set_transient_context', 'active_in_solver'))):
            return False
        for name in ('dynamics', 'balances'):
            prop = getattr(cls, name)
            if prop is getattr(Component, name):
                continue
            if type(prop) is not property or type(prop.fget) is not FunctionType:
                return False
            attrs = _declarative_attributes(prop.fget.__code__)
            if attrs is None:
                return False
            for name in attrs:
                value = vars(component).get(name)
                if getattr_static(component, name) is not value or not _declarative_value(value, seen):
                    return False
    return True


def _explicit_network(cache, transient):
    from fullflow.System.State import State
    if not _declarative_network(cache, transient) or cache.algebraic_residual_owners:
        return False
    items = cache.transient_items
    return (len(items) == len(cache.iteration_variables) and
            len({id(item.state) for item in items}) == len(items) and
            all(not item.force_steady and item.variable is item.state and type(item.state) is State
                for item in items))


def defer_diagnostic_rates(cache):
    return bool(getattr(cache, 'rate_requests', ())) and _declarative_network(cache, True)


def _explicit_diagnostics(cache):
    """Propagate rates directly when all equations are independent explicit ODEs."""
    from fullflow.System.State import State
    from fullflow.System.StateArray import StateArray
    sources = {}
    owner = None
    for item in cache.transient_items:
        if item.owner is not owner:
            owner = item.owner
            rates = cache._component_transient_derivatives(owner)
        source = cache._current_derivative(item, rates)
        if _rate_depth(source):
            raise _OpaqueSeries
        sources[id(item.state)] = source
    memo = {}
    active = set()

    def series(source, order):
        key = id(source)
        prior = memo.get(key)
        if prior is not None and len(prior) > order:
            return prior[:order+1]
        if (key, order) in active:
            raise _OpaqueSeries
        active.add((key, order))
        try:
            expr = getattr(source, '_expr', None)
            if key in sources:
                value = _numeric(source)
                rate = series(sources[key], order-1) if order else []
                result = [value, *(v/(k+1) for k, v in enumerate(rate))]
            elif source is cache.network.time:
                result = [float(source.value), *([1.] if order else []), *([0.]*max(0, order-1))]
            elif type(source) is StateArray:
                entries = [series(member, order) for member in source._members.flat]
                result = [np.asarray([entry[k] for entry in entries]).reshape(source.shape) for k in range(order+1)]
            elif type(source) is State and isinstance(expr, RateReference):
                parent = series(expr.root, order+expr.order)
                result = [parent[k+expr.order]*math.prod(range(k+1, k+expr.order+1)) for k in range(order+1)]
            elif (type(source) is State and expr is None or
                    type(source) in (int, float, np.ndarray) or isinstance(source, np.number)):
                value = _numeric(source)
                result = [value, *(np.zeros_like(value) for _ in range(order))]
            elif type(source) is State:
                result = expression_series(expr, series, order)
                if result is None:
                    raise _OpaqueSeries
            else:
                raise _OpaqueSeries
            if not all(np.all(np.isfinite(v)) for v in result):
                raise _OpaqueSeries
            if len(result) > len(memo.get(key, ())):
                memo[key] = result
            return result
        finally:
            active.remove((key, order))

    refs = sorted(cache.rate_requests, key=lambda ref: ref.order, reverse=True)
    results = []
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        for ref in refs:
            value = np.asarray(series(ref.root, ref.order)[ref.order]*math.factorial(ref.order), dtype=float)
            if not np.all(np.isfinite(value)):
                raise _OpaqueSeries
            results.append(value)
    for ref, result in zip(refs, results):
        ref.result._value = result.copy() if result.ndim else float(result)


def evaluate_rates(cache, plain, transient):
    refs = cache.rate_requests
    try:
        if _explicit_network(cache, transient):
            try:
                _explicit_diagnostics(cache)
            except (ValueError, TypeError, ArithmeticError, RecursionError, FullFlowStateError):
                pass
            else:
                return plain()
        active = set(map(id, getattr(cache, 'active_rate_requests', ())))
        if any(_rate_depth(ref.source) and id(ref) not in active for ref in refs):
            return TaylorRates(cache, plain, transient).run()
        try:
            return RateEvaluator(cache, plain, transient).run()
        except _AnalyticalRateError:
            return RateEvaluator(cache, plain, transient, numerical_outputs=True).run()
        except _RateDependencyError:
            return TaylorRates(cache, plain, transient).run()
    except (_RateDependencyError, _AnalyticalRateError, SensitivityError, np.linalg.LinAlgError) as error:
        raise DerivativeError(str(error)) from error
