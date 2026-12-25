"""Time derivatives as the derivative operator of the active integrator.

``quantity.derivative`` is a derived State whose expression is a
``DerivativeNode``. During a backward Euler step it evaluates

    D[q] = (q - q_n) / h

at the current trial point, with ``q_n`` the value of ``q`` at the last
accepted step. Integrated States return their declared rate, ``network.time``
returns 1, and every derivative is 0 in a steady-state solve. Zero-duration
evaluations (initialization, reconciliation) and accepted points use stored
rates: at an accepted step the operator value at that step, after
initialization or a reconciliation the rates of uncommitted probe steps.
"""

from __future__ import annotations

import math
from contextlib import contextmanager
import itertools
import weakref

import numpy as np

from fullflow.Exceptions import DerivativeError, UnassignedStateError

_trace = None


def _trace_module():
    global _trace
    if _trace is None:
        from fullflow.Engine import trace
        _trace = trace
    return _trace


_nodes: "weakref.WeakSet[DerivativeNode]" = weakref.WeakSet()
_serials = itertools.count()


def _serial(node):
    return node.serial
_contexts: list = []
_active = [None]

# Probe step as a fraction of the nominal step size.
PROBE_FRACTION = 0.1
# A step shorter than a probe step can measure its rates of change over a probe step; see
# ``RateContext.long_step``. It does so once Newton could not solve it with backward
# differences. With a number here it also does so from the start where the step is shorter
# than that many times the feedback of the rates (``RateContext.feedback``), over which a
# backward difference is not to be trusted.
FEEDBACK_TIMES = 4.0
# A first change of the rates below this says nothing about how the next one compares.
_MEASURABLE = 1e-4
_FLOOR = 1e-4
_BUMP = 1e-3
_PROBE_ITERATIONS = 30
_MIXING_DEPTH = 6
_RATE_TOLERANCE = 1e-10
_RATE_NOISE = 1e-5


class RatesUnavailable(DerivativeError, UnassignedStateError):
    """No solved operating point supplies the requested derivative."""


class DerivativeNode:
    """Expression of ``source.derivative``."""

    __slots__ = ("source", "context", "serial", "__weakref__")
    _fullflow_derivative = True

    def __init__(self, source):
        self.source = source
        self.context = None
        # Derivatives are bound in the order they were made, the same in every run.
        self.serial = next(_serials)
        _nodes.add(self)

    def __call__(self):
        context = self.context
        if context is None:
            context = _locate(self)
        return context.rate(self)

    def __reduce__(self):
        return DerivativeNode, (self.source,)


def derivative_state(source):
    from fullflow.System.State import State
    return State._derived(DerivativeNode(source))


def _numeric(value):
    if type(value) is float:
        return value
    if isinstance(value, np.ndarray):
        if value.dtype.kind not in "biuf":
            raise DerivativeError("A derivative requires a numeric quantity.")
        return value.astype(float)
    if isinstance(value, (bool, np.bool_)) or value is None or isinstance(value, (str, bytes)):
        raise DerivativeError(f"A derivative requires a numeric quantity, got {type(value).__name__}.")
    try:
        return float(value)
    except (TypeError, ValueError):
        array = np.asarray(value)
        if array.dtype.kind not in "biuf":
            raise DerivativeError("A derivative requires a numeric quantity.") from None
        return array.astype(float)


def _current(source):
    return _numeric(source.value)


def _zero_like(value):
    return np.zeros_like(value) if isinstance(value, np.ndarray) else 0.0


def _source_of(state):
    """Node whose value a derived State holds, or None."""
    expression = getattr(state, "_expr", None)
    return expression if type(expression) is DerivativeNode else None


def _same(a, b) -> bool:
    try:
        return bool(np.array_equal(np.asarray(a, dtype=float), np.asarray(b, dtype=float), equal_nan=True))
    except (TypeError, ValueError):
        return False


def _locate(node):
    """Bind ``node`` to the context of the network it reads."""
    inner = _source_of(node.source)
    if inner is not None:
        context = inner.context or _locate(inner)
        context.bind(node)
        return context
    context = _active[0]
    if context is not None and context.solving:
        context.bind(node)
        return context
    for candidate in reversed(_contexts):
        context = candidate()
        if context is not None and context.reads_network(node):
            context.bind(node)
            return context
    raise RatesUnavailable("A State derivative requires a solved network operating point.")


def context_for(network, create=False):
    context = network.__dict__.get("_rate_context")
    if context is None and create:
        context = network._rate_context = RateContext(network)
        _contexts[:] = [ref for ref in _contexts if ref() is not None]
        _contexts.append(weakref.ref(context))
    return context


class RateContext:
    """Derivative histories and stored rates of one network."""

    def __init__(self, network):
        self.network = network
        self.time = network.time
        self.mode = "transient"
        self.solving = False
        self.nodes = []
        self.bound = set()
        self.history = {}
        self.known = {}
        self.h = None
        self.trial = False
        self.cache = None
        self.direct = {}
        self.state_ids = frozenset()
        self.allow_unknown = False
        self.used_unknown = False
        self.nominal_dt = None
        self.linear = None
        # In a linearization: the States that can change (None: unknown).
        self.moved = None
        self.fixed = {}
        # In a linearization: rates supplied for changing quantities (None: unsupported).
        self.supplied = None
        # Steps for which a chained node of order m still reports its probe rate.
        self.hold = {}
        # The time a trial step's rates are measured over, where the step itself is too
        # short for it; see ``long_step``.
        self.over = None
        # How long a rate takes to feed back into what it is the rate of, as last measured
        # where the rates were probed; 0.0 where it does not, None before it is measured.
        # See ``closing``.
        self.feedback = None
        # The time of the point it was last measured at.
        self.measured_at = None
        self._orders = None
        # Whether a rate was taken over the step of a trial in this run: the equations then
        # hold the step size other than as the time States are integrated over.
        self.stepped = False
        self.evaluating = set()

    # Binding --------------------------------------------------------------
    def bind(self, node):
        if id(node) not in self.bound:
            self.bound.add(id(node))
            self.nodes.append(node)
            node.context = self

    def reads_network(self, node) -> bool:
        from fullflow.Engine.trace import instrumented, read_set

        if not self.state_ids:
            from fullflow.Solvers.state_copy import NetworkStateSnapshot
            ids = {id(state) for state in NetworkStateSnapshot.capture(self.network).states}
            ids.add(id(self.time))
            self.state_ids = frozenset(ids)
        base = node.source
        inner = _source_of(base)
        while inner is not None:
            base = inner.source
            inner = _source_of(base)
        if base is self.time:
            return True
        try:
            with instrumented():
                reads = read_set(lambda: base.value)
        except Exception:
            return False
        return any(id(state) in self.state_ids for state in reads)

    def adopt(self):
        """Bind every existing derivative of a quantity that reads this network."""
        for node in sorted(_nodes, key=_serial):
            if node.context is None and self.reads_network(node):
                self.bind(node)

    # Configuration --------------------------------------------------------
    def configure(self, cache):
        """Direct rates and network membership for a transient runtime cache."""
        items = getattr(cache, "transient_items", None)
        if items is None:
            # The cache is still being built.
            return
        self.cache = cache
        direct = {}
        for item in items:
            direct[id(item.state)] = item
        self.direct = direct
        ids = {id(state) for state in getattr(cache, "all_state_refs", ())}
        ids.add(id(self.time))
        self.state_ids = frozenset(ids)

    def set_step(self, dt, cache):
        self.mode = "transient"
        if cache is not self.cache:
            self.configure(cache)
        if dt > 0.0:
            self.h = float(dt)
            self.trial = True
        else:
            self.trial = False

    # Evaluation -----------------------------------------------------------
    def rate(self, node):
        if node.context is not self:
            self.bind(node)
        source = node.source
        if source is self.time:
            return 1.0
        inner = _source_of(source)
        if inner is not None and inner.source is self.time:
            return 0.0
        if self.linear is not None:
            rate = self.linear.get(id(source))
            if rate is not None and self.supplied is not None:
                value = _numeric(_current(rate))
                self.supplied.declared[id(rate)] = (rate, value)
                return value
            if rate is None:
                if self._held_fixed(source):
                    return _zero_like(_current(source))
                if self.supplied is not None:
                    return self.supplied.read(node, self)
                raise DerivativeError(
                    "linearize() does not support governing equations that read the .derivative "
                    "of a quantity that can change, other than an integrated State: one that "
                    "depends on the linearized states, solver variables or inputs (an implicit "
                    "DAE), or on a time schedule or Sequence command.")
            return _numeric(_current(rate))
        if self.mode == "steady":
            return _zero_like(_current(source))
        item = self.direct.get(id(source))
        if item is not None:
            if item.force_steady:
                return _zero_like(_current(source))
            key = id(node)
            if key in self.evaluating:
                raise DerivativeError("A declared rate reads the derivative of its own State.")
            self.evaluating.add(key)
            try:
                tracer = _trace_module()
                if tracer._stack:
                    return _numeric(tracer.rate_reads(self.cache._derivative_value, item))
                return _numeric(self.cache._derivative_value(item))
            except (AttributeError, UnassignedStateError) as error:
                # The declaring component has not been evaluated yet, as after a restore.
                if self.allow_unknown:
                    self.used_unknown = True
                    return _zero_like(_current(source))
                raise DerivativeError(f"The declared rate of a State could not be read: {error}") from error
            finally:
                self.evaluating.discard(key)
        if self.trial:
            if id(node) in self.hold:
                # After a start, order m holds its probe rate for m - 1 steps so
                # chained differences never mix probe rates with backward ones.
                return self.known[id(node)]
            history = self.history.get(id(node))
            if history is None:
                raise DerivativeError(
                    "A State derivative has no accepted history in this run; create "
                    "the .derivative before solving.")
            self.stepped = True
            if self.over is not None and id(node) in self.known:
                return (_current(source) - self._start(id(node), history)) / self.over
            return (_current(source) - history) / self.h
        rate = self.known.get(id(node))
        if rate is not None and not self.solving:
            point = self.history.get(id(node))
            if point is None or not _same(_current(source), point):
                raise DerivativeError(
                    "The network changed after its last solve; solve again to read this rate.")
        if rate is None:
            if self.allow_unknown:
                self.used_unknown = True
                return _zero_like(_current(source))
            if not self.solving:
                raise RatesUnavailable("A State derivative requires a solved network operating point.")
            raise DerivativeError("No rate is available for this State derivative at this point.")
        return rate

    def operating_rate(self, node):
        """Rate stored at the accepted operating point, else 0."""
        source_value = _current(node.source)
        if self.mode != "steady":
            rate = self.known.get(id(node))
            if rate is not None and np.shape(rate) == np.shape(source_value):
                return np.array(rate, dtype=float) if np.ndim(rate) else float(rate)
        return _zero_like(source_value)

    def _held_fixed(self, source):
        """True when nothing that can change affects ``source``; its rate is 0."""
        moved = self.moved
        if moved is None:
            return False
        if not moved:
            return True
        inner = _source_of(source)
        if inner is not None:
            # A rate changes exactly when the quantity it is the rate of changes.
            return inner.source is not self.time and self._held_fixed(inner.source)
        fixed = self.fixed.get(id(source))
        if fixed is None:
            from fullflow.Engine.trace import instrumented, read_set

            try:
                with instrumented():
                    reads = read_set(lambda: source.value)
            except Exception:
                return False
            fixed = self.fixed[id(source)] = moved.isdisjoint(reads)
        return fixed

    def difference_terms(self, node):
        """``(history, h)`` when ``rate(node)`` is ``(value(source) - history) / h`` here, else None."""
        if node.context is not self:
            self.bind(node)
        source = node.source
        if source is self.time:
            return None
        inner = _source_of(source)
        if inner is not None and inner.source is self.time:
            return None
        if (self.linear is not None or self.mode == "steady" or id(source) in self.direct
                or not self.trial or id(node) in self.hold):
            return None
        history = self.history.get(id(node))
        if history is None:
            return None
        self.stepped = True
        if self.over is not None and id(node) in self.known:
            return self._start(id(node), history), self.over
        return history, self.h

    def long_step(self, dt):
        """The time to measure rates over in a step of ``dt`` that is too short for it, or None.

        A backward difference over a very short step divides by that step everything
        the accepted point leaves open. Where a rate of change feeds back into the
        quantity it is the rate of, the equations of such a step have no sensible
        solution: Newton fails on them, or finds one that throws the unknowns far from
        where they were an instant before. The rates of the step are then measured over
        the step a probe takes, from a start that lies back along the stored rate:

            (value - (history - (probe step - dt) * stored rate)) / probe step

        For a step as long as a probe step this is the backward difference itself. A
        rate so measured follows a change within the step only in part, so backward
        differences stay the rule: this is used where Newton cannot solve the step with
        them, and for a step that ``fed_back`` finds too short for them.

        None when the step is not shorter than a probe step, or a rate has no stored
        value to go back along.
        """
        nominal = self.nominal_dt
        if (not self.nodes or self.mode != "transient" or self.linear is not None
                or not nominal or not math.isfinite(nominal) or nominal <= 0.0):
            return None
        span = PROBE_FRACTION * nominal
        if not 0.0 < dt < span:
            return None
        for node in self.nodes:
            key = id(node)
            if key in self.hold or self._chain(node) is None:
                continue
            history, rate = self.history.get(key), self.known.get(key)
            if (history is None or rate is None or np.shape(rate) != np.shape(history)
                    or not np.all(np.isfinite(rate))):
                return None
        return span

    def _start(self, key, history):
        """Where the difference over ``self.over`` starts: back from ``history`` along the stored rate."""
        return history - (self.over - self.h) * self.known[key]

    def closing(self, first, second, rates, floor, at, shapes):
        """Take the feedback of the rates from how their probe and the consistency solve close on them.

        ``first`` and ``second`` are the first two changes of the rates in that iteration,
        which is the plain one up to there, ``rates`` what the second change led to, with
        the ``shapes`` of the quantities they are the rates of, and ``floor`` the size
        below which a rate counts as that size (``floors``). Where a quantity moves by c
        times its own rate of change, a backward difference over a step h has 1 - c / h for
        its weight: nothing at h = c, and little for a few times c, so that it stretches
        whatever the accepted point leaves open. The same c makes the changes of the probed
        rate turn about and shrink by c (3 h - c) / ((h - c) (2 h - c)) from one to the next,
        with h the probe step, which is solved for c here.

        Only the quantities whose rates turn about are gone by: a model can hold such a
        feedback next to one that steadies the difference, whose changes keep their
        direction and would hide it. Among them each counts by how far its rate moved, so
        that a rate that hardly moved, whose second change is as much what the tolerance
        of the look-ahead left as anything, says next to nothing. Changes too small to go
        by leave what was measured before. ``at`` is the time of the point, which the
        measurement is kept with.
        """
        if not self.nominal_dt:
            return
        scale = np.maximum(np.abs(rates), floor)
        counted = scale > 0.0
        scale = np.where(counted, scale, 1.0)
        before = np.where(counted, first / scale, 0.0)
        after = np.where(counted, second / scale, 0.0)
        if not len(before) or not float(np.max(np.abs(before))) > _MEASURABLE:
            return
        turned, moved = -after * before, before * before
        sizes = [int(np.prod(shape)) if shape else 1 for shape in shapes]
        if len(sizes) == len(before):
            # Every quantity is one number.
            about = turned > 0.0
            turned, moved = float(np.sum(turned[about])), float(np.sum(moved[about]))
        else:
            total_turned = total_moved = 0.0
            start = 0
            for size in sizes:
                stop = start + size
                part = float(np.sum(turned[start:stop]))
                if part > 0.0:
                    total_turned += part
                    total_moved += float(np.sum(moved[start:stop]))
                start = stop
            turned, moved = total_turned, total_moved
        ratio = turned / moved if moved > 0.0 else 0.0
        self.measured_at = at
        step = PROBE_FRACTION * self.nominal_dt
        self.feedback = 0.5 * step * (3.0 - math.sqrt(9.0 - 8.0 * ratio / (1.0 + ratio)))

    def due(self):
        """Whether the feedback of the rates has to be measured before a short step is taken.

        It is measured for free where a start or a switch changes the rates, and kept from
        then on. A run that comes to a step shorter than a probe step without one has it
        measured there, in a model whose equations read a rate over the step.
        """
        return FEEDBACK_TIMES is not None and self.stepped and self.feedback is None

    def floors(self, keys, shapes, sizes):
        """For each number of the rates ``keys``, the size below which it counts as that size.

        ``sizes`` gives the largest value of the quantity each rate is the rate of. A rate
        counts as at least the one that changes its quantity by ``_FLOOR`` of that in a
        step: what the tolerance of a look-ahead step leaves in a rate is far below it,
        whatever the units of the model.
        """
        orders = self._orders
        if orders is None or orders[0] != len(self.nodes):
            orders = self._orders = (len(self.nodes), {
                id(node): chain[1] for node in self.nodes for chain in (self._chain(node),) if chain is not None})
        orders = orders[1]
        parts = []
        for key, shape in zip(keys, shapes):
            count = int(np.prod(shape)) if shape else 1
            parts.append(np.full(count, _FLOOR * sizes.get(key, 0.0) / self.nominal_dt ** orders.get(key, 1)))
        return np.concatenate(parts or [np.zeros(0)])

    def sizes(self):
        """{derivative: the largest value of the quantity it is the rate of}, as the network holds them."""
        found = {}
        for node in self.nodes:
            chain = self._chain(node)
            if chain is not None:
                found[id(node)] = float(np.max(np.abs(_numeric(_current(chain[0]))), initial=0.0))
        return found

    def fed_back(self, dt):
        """Whether a step of ``dt`` is too short for backward differences of rates that feed back."""
        return FEEDBACK_TIMES is not None and self.feedback is not None and dt < FEEDBACK_TIMES * self.feedback

    def _values(self):
        return {id(node): _current(node.source) for node in self.nodes}

    def ordered(self, rates):
        """The keys of ``rates`` in the order their derivatives were made.

        The numbers of a solve must not depend on where its objects lie in memory,
        which the keys themselves follow.
        """
        serials = {id(node): node.serial for node in self.nodes}
        return sorted(rates, key=lambda key: serials.get(key, -1))

    def accept(self):
        """An accepted step: store operator values as rates and restart histories."""
        if not self.nodes:
            return
        if self.trial:
            rates = {id(node): node() for node in self.nodes}
            self.history = self._values()
            self.known = rates
            self.trial = False
            self.over = None
            self.hold = {key: steps - 1 for key, steps in self.hold.items() if steps > 1}
        else:
            self.history = self._values()

    def restart(self):
        """The current point replaces the accepted one (right limit of an event)."""
        if not self.nodes:
            return
        self.history = self._values()
        self.known = {}
        self.trial = False
        self.over = None
        self.hold = {}

    def invalidate(self):
        """The network was changed outside a solve: no stored rate or history applies."""
        self.history = {}
        self.known = {}
        self.trial = False
        self.over = None
        self.hold = {}

    # Probe ----------------------------------------------------------------
    def _chain(self, node):
        """(base quantity, order) for the rate of ``node`` at a probe origin."""
        order = 1
        source = node.source
        while True:
            if source is self.time or id(source) in self.direct:
                return None
            inner = _source_of(source)
            if inner is None:
                return source, order
            inner_source = inner.source
            if inner_source is self.time or id(inner_source) in self.direct:
                # The inner derivative is a declared rate: differentiate its values.
                return source, order
            order += 1
            source = inner_source

    def probe(self, solver, settings, state_settings):
        """Rates at the current point from uncommitted implicit probe steps."""
        from fullflow.Solvers.linearization.checkpoints import OperatingCheckpoint

        self.hold = {}
        chains = {}
        for node in self.nodes:
            chain = self._chain(node)
            if chain is not None:
                chains[id(node)] = chain
        if not chains:
            self.known = {}
            return
        if not self.nominal_dt or not math.isfinite(self.nominal_dt) or self.nominal_dt <= 0.0:
            raise DerivativeError("Initial rates need a positive nominal time step.")
        network = solver.network
        cache = solver._cache()
        t0 = float(network.time.value)
        made = []

        def checkpoint():
            # Probes on the compiled buffers leave the network alone and need none.
            if not made:
                made.append(OperatingCheckpoint(network, cache, capture_signature=False))
            return made[0]

        saved = (dict(self.history), dict(self.known), self.h, self.trial)
        known = {}

        def look():
            for order in sorted({order for _, order in chains.values()}):
                group = {key: base for key, (base, m) in chains.items() if m == order}
                known.update(self._probe_order(solver, settings, state_settings, group, order,
                                               t0, checkpoint, saved))

        def back():
            solver.step_solver.discard_trial()
            if made:
                made[0].restore()
            cache.clear_sequence_command_pending()
            self.history, self.known, self.h, self.trial = saved

        try:
            look()
        except Exception as error:
            back()
            known.clear()
            # A rate that is part of an integrated quantity appears in it all at once at the
            # first look ahead, which puts that quantity far from what was stored: the steps
            # are taken once more with their errors measured against what was stored alone.
            try:
                with solver.step_solver.held():
                    look()
            except Exception:
                back()
                raise DerivativeError(f"Rate probe failed at t={t0:.9g}: {error}") from error
        self.history, _, self.h, _ = saved
        self.trial = False
        self.known = known
        self.hold = {key: order - 1 for key, (_, order) in chains.items() if order > 1}


    def _probe_order(self, solver, settings, state_settings, group, order, t0, make_checkpoint, saved):
        """Order-``order`` rates of the bases in ``group`` from uncommitted steps.

        Samples at k*h for k = 0..max(2, order) are fitted by a polynomial. Each
        sample is a Richardson combination of 1..order backward Euler substeps,
        accurate to O(h**(order+1)). First-order rates use h = PROBE_FRACTION * dt;
        higher orders use h = dt, so solver noise amplified by h**-order is no
        larger than in the backward differences that follow.
        """
        cache = solver._cache()
        step_solver = solver.step_solver
        points = max(2, order)
        substeps = range(1, order + 1)
        combine = np.linalg.inv(np.array(
            [[n ** -j for j in range(order)] for n in substeps], dtype=float))[0]
        h0 = self.nominal_dt * (PROBE_FRACTION if order == 1 else 1.0)
        bases = {id(base): base for base in group.values()}
        samples = {key: [_numeric(_current(base))] for key, base in bases.items()}
        found = _buffer_samples(solver, bases, order, t0, h0, points, settings)
        if found is None:
            checkpoint = make_checkpoint()
        else:
            for sample in found:
                for key, value in zip(bases, sample):
                    samples[key].append(value)
        for k in range(1, points + 1 if found is None else 1):
            sample = {key: 0.0 for key in bases}
            for count, weight in zip(substeps, combine):
                sub = k * h0 / count
                for i in range(1, count + 1):
                    if i > 1:
                        cache.store_previous_values()
                    step_solver.run_once(
                        t_new=t0 + i * sub, dt=sub, least_squares_settings=settings,
                        state_settings=state_settings, commit=False, ahead=True,
                    )
                    step_solver.discard_trial()
                for key, base in bases.items():
                    sample[key] = sample[key] + weight * _numeric(_current(base))
                checkpoint.restore()
                cache.clear_sequence_command_pending()
                self.history, self.known, self.h, self.trial = (
                    dict(saved[0]), dict(saved[1]), saved[2], saved[3])
            for key in bases:
                samples[key].append(sample[key])
        offsets = np.arange(points + 1, dtype=float) * h0
        weights = np.linalg.inv(np.vander(offsets, increasing=True))[order] * math.factorial(order)
        rates = {}
        for key, base in group.items():
            values = samples[id(base)]
            rate = weights[0] * values[0]
            for weight, value in zip(weights[1:], values[1:]):
                rate = rate + weight * value
            rates[key] = rate
        return rates

def _buffer_samples(solver, bases, order, t0, h0, points, settings):
    """First-order probe samples taken on the compiled buffers, or None."""
    if order != 1:
        return None
    entry = solver._cache().__dict__.get("_plain_steps")
    lane = entry[1] if entry is not None else None
    if lane is None:
        return None
    return lane.probe_samples(list(bases.values()), t0, h0, points, settings.rtol)


class SuppliedRates:
    """Rates of changing quantities, given as values during linearization evaluations.

    While ``discover`` is set, a first read registers the derivative and returns
    its operating rate: the stored rate of an accepted transient step, else 0.
    Afterwards only registered derivatives may be read.
    """

    def __init__(self):
        self.nodes = []
        self.values = {}
        self.discover = True
        # Declared rates read in the current evaluation: id -> (rate State, value read).
        self.declared = {}

    def stale(self):
        """True when a declared rate was read before its owner updated it."""
        for rate, value in self.declared.values():
            current = _numeric(_current(rate))
            if not np.allclose(current, value, rtol=1e-13, atol=0.0):
                return True
        return False

    def read(self, node, context):
        key = id(node)
        value = self.values.get(key)
        if value is None:
            if not self.discover:
                raise DerivativeError(
                    "A rate was read only at a perturbed point, not at the operating point; "
                    "the equations change form there.")
            value = context.operating_rate(node)
            self.nodes.append(node)
            self.values[key] = value
        return value


@contextmanager
def linearizing(network, rates, moved=None, supplied=None):
    """Perturbation evaluations: declared rates by State id.

    Other rates are 0 for quantities that depend on no State in ``moved``. The
    rest come from ``supplied`` (a ``SuppliedRates``), or raise without it; with
    ``moved`` None no rate is taken to be 0.
    """
    context = context_for(network)
    if context is None:
        yield
        return
    saved = context.linear, context.moved, context.fixed, context.supplied
    context.linear, context.moved, context.fixed, context.supplied = rates, moved, {}, supplied
    try:
        yield
    finally:
        context.linear, context.moved, context.fixed, context.supplied = saved


@contextmanager
def listing(network):
    """While equations are only listed, a rate that is not known yet reads as zero.

    The equations of a group are worked out where they are listed, also where only their
    unknowns are asked for; nothing is noted of what is read there.
    """
    context = context_for(network)
    if context is None:
        yield
        return
    saved = context.allow_unknown, context.used_unknown
    context.allow_unknown = True
    try:
        yield
    finally:
        context.allow_unknown, context.used_unknown = saved


def prepare(network, cache, nominal_dt):
    """Begin a transient run; derivatives may also be created by its first evaluations."""
    context = context_for(network, create=True)
    if cache is not None:
        context.configure(cache)
    context.mode = "transient"
    context.nominal_dt = nominal_dt
    _active[0] = context
    context.solving = True
    context.history = {}
    context.known = {}
    context.trial = False
    context.over = None
    context.feedback = None
    context.measured_at = None
    context.stepped = False
    context.allow_unknown = True
    context.used_unknown = False
    return context


def finish(network):
    context = context_for(network)
    if context is not None:
        context.solving = False
        context.allow_unknown = False
        if _active[0] is context:
            # Looked at only while it solves: a network that is let go of is not held by it.
            _active[0] = None


def initialize(context, solver, settings, state_settings, resolve, always=False):
    """Probe rates at an initial or post-event point.

    When evaluations there read rates (or ``always``), ``resolve`` re-solves the
    point with the probe rates (ending with a history restart) and the probe is
    repeated until the rates are a fixed point.
    """
    if context is None:
        return
    context.allow_unknown = False
    if not context.nodes:
        return
    context.probe(solver, settings, state_settings)
    if not (always or context.used_unknown):
        return
    cache = solver._cache()
    keys = context.ordered(context.known)
    shapes = [np.shape(context.known[key]) for key in keys]

    def flatten(rates):
        return np.concatenate([np.ravel(np.asarray(rates[key], dtype=float)) for key in keys]
                              or [np.zeros(0)])

    def unflatten(vector):
        rates, start = {}, 0
        for key, shape in zip(keys, shapes):
            size = int(np.prod(shape)) if shape else 1
            part = vector[start:start + size]
            rates[key] = float(part[0]) if not shape else part.reshape(shape).copy()
            start += size
        return rates

    # Fixed point r = probe(resolve(r)) with Anderson mixing: the plain iteration
    # contracts only by about c / (c + h) when a governing equation weights a
    # rate by c against probe steps of size h.
    r = flatten(context.known)
    hold = dict(context.hold)
    image = r
    residuals, images = [], []
    previous_norm = math.inf
    for _ in range(_PROBE_ITERATIONS):
        context.known, context.hold = unflatten(r), dict(hold)
        point = cache.iteration_value_array()
        resolve()
        # The probe is deterministic: an unchanged point gives the last probe's rates.
        if np.array_equal(point, cache.iteration_value_array()):
            context.known, context.hold = unflatten(image), hold
            return
        context.probe(solver, settings, state_settings)
        hold = dict(context.hold)
        if context.ordered(context.known) != keys or any(
                np.shape(context.known[key]) != shape for key, shape in zip(keys, shapes)):
            # A branch read different derivatives at this point: restart the mixing.
            keys = context.ordered(context.known)
            shapes = [np.shape(context.known[key]) for key in keys]
            r = image = flatten(context.known)
            residuals, images = [], []
            previous_norm = math.inf
            continue
        g = image = flatten(context.known)
        if not np.all(np.isfinite(g)):
            raise DerivativeError("The initial-rate probe produced a non-finite derivative.")
        f = g - r
        scale = np.maximum(np.maximum(np.abs(g), np.abs(r)), 1.0)
        norm = float(np.max(np.abs(f) / scale, initial=0.0))
        if len(residuals) == 1:
            context.closing(residuals[0], f, g, context.floors(keys, shapes, context.sizes()),
                            float(context.time.value), shapes)
        if norm <= _RATE_TOLERANCE:
            return
        if norm <= _RATE_NOISE and norm > 0.5 * previous_norm:
            # Stalled at the probe's noise level: solve the point once more with the
            # probed rates so the accepted point and its rates agree.
            context.known, context.hold = unflatten(g), dict(hold)
            resolve()
            context.known, context.hold = unflatten(g), hold
            return
        previous_norm = norm
        residuals.append(f)
        images.append(g)
        if len(residuals) > 1:
            df = np.column_stack([residuals[j + 1] - residuals[j] for j in range(len(residuals) - 1)])
            dg = np.column_stack([images[j + 1] - images[j] for j in range(len(images) - 1)])
            gamma = np.linalg.lstsq(df, f, rcond=None)[0]
            r = g - dg @ gamma
            if not np.all(np.isfinite(r)):
                r = g
        else:
            r = g
        del residuals[:-_MIXING_DEPTH], images[:-_MIXING_DEPTH]
    raise DerivativeError("Rates did not converge between consistency and probe.")


def flat(rates, keys):
    """The rates ``keys`` in one array."""
    return np.concatenate([np.ravel(np.asarray(rates[key], dtype=float)) for key in keys] or [np.zeros(0)])


def unflat(vector, keys, shapes):
    """``flat`` taken apart again."""
    rates, start = {}, 0
    for key, shape in zip(keys, shapes):
        size = int(np.prod(shape)) if shape else 1
        part = vector[start:start + size]
        rates[key] = float(part[0]) if not shape else part.reshape(shape).copy()
        start += size
    return rates


def measure(context, solver, settings, state_settings, resolve):
    """Measure the feedback of the rates at the point the network holds; see ``RateContext.closing``.

    The rates are moved by a thousandth of their size, and the point is made consistent with
    them and probed again, twice: the two changes of the rates that follow are what the
    measurement goes by. The caller puts the network back.
    """
    keys = context.ordered(context.known)
    shapes = [np.shape(context.known[key]) for key in keys]
    floor = context.floors(keys, shapes, context.sizes())
    at = float(context.time.value)
    r = flat(context.known, keys)
    r = r + _BUMP * np.maximum(np.abs(r), floor)
    hold = dict(context.hold)
    changes = []
    for _ in range(2):
        context.known, context.hold = unflat(r, keys, shapes), dict(hold)
        resolve()
        context.probe(solver, settings, state_settings)
        if context.ordered(context.known) != keys or any(
                np.shape(context.known[key]) != shape for key, shape in zip(keys, shapes)):
            return
        g = flat(context.known, keys)
        changes.append(g - r)
        r = g
    context.closing(changes[0], changes[1], r, floor, at, shapes)


def steady(network):
    """Every derivative of ``network`` is 0 (time 1) until the next transient run."""
    context = context_for(network, create=True)
    context.mode = "steady"
    context.trial = False
    context.solving = True
    _active[0] = context
