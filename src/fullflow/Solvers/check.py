"""Study the equations only on request or after a solve has failed."""

from __future__ import annotations

from time import perf_counter
from types import SimpleNamespace
import warnings
from contextlib import contextmanager

import numpy as np
from scipy.linalg import qr, solve_triangular
from scipy.sparse import csc_matrix, csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.sparse.linalg import LinearOperator, onenormest, splu

from fullflow.Engine.program import trace_components
from fullflow.Engine.schedule import build_schedule
from fullflow.Engine.structure import _captured, _unknowns_written, color_columns
from fullflow.Engine.trace import instrumented

from . import rates
from .equations import balance_object_equations, component_dynamics
from .evaluation import DerivedStateEvaluator
from .transient.runtime import TransientRuntimeCache
from fullflow.Exceptions import SolverSetupError


# A failed solve studies its equations only where that takes no longer than this, and failed
# solves stop studying once their studies have taken STUDY_TOTAL seconds in a process.
STUDY_SECONDS = 5.0
STUDY_TOTAL = 10.0
_SPENT = [0.]
# Sizes of the moves, as fractions of the first, where a larger one is outside what the model takes.
SCALES = (1., 1e-2, 1e-4)
# What is left of a combination of equations, against the largest, that is taken as nothing.
_RANK = 1e-11
# What is left of it from rounding alone, against the size of the rows over that of their changes.
_ROUNDING = 10. * np.finfo(float).eps


def _resolved(largest, sizes):
    """What is left of a combination of rows, against the largest, that tells nothing.

    A row is rounded to a part of its own size, ``largest``. Its changes, divided by
    ``sizes``, cannot show less than that: a row of 1e6 moved by 0.1 keeps only ten digits.
    """
    return max(_RANK, _ROUNDING * float(np.max(largest / np.where(sizes > 0., sizes, 1.), initial=0.)))


def _name(state):
    labels = getattr(state, "_all_labels", ())
    for label in labels:
        if label.startswith("track:"):
            return label[6:]
    for label in labels:
        if not label.endswith(":variable"):
            return label
    return state._label


def _names(labels):
    return ", ".join(dict.fromkeys(labels))


@contextmanager
def _preserved(network):
    """Keep the operating point, including previously solved rates."""
    snapshot = network.snapshot()
    previous = rates._active[0]
    context = rates.context_for(network)
    if context is None:
        context = rates.RateContext(network)
    saved = vars(context).copy()
    context.nodes = list(context.nodes)
    context.bound = set(context.bound)
    context.solving = context.allow_unknown = True
    context.trial = False
    rates._active[0] = context
    try:
        yield
    finally:
        rates._active[0] = previous
        for node in context.nodes[len(saved["nodes"]):]:
            node.context = None
        vars(context).update(saved)
        snapshot.restore(network)


class _Long(Exception):
    """The study would take longer than a failed solve should wait for it."""


class _Equations:
    """Read the scalar rows in solve order. Keep each shared State only once."""

    def __init__(self, cache, dt=None):
        wide = getattr(cache, "wide", None)
        if wide is not None:
            names = ", ".join(_name(state) for state, _, _, size in wide if size is not None)
            raise SolverSetupError(f"{names} hold{'s' if ',' not in names else ''} an array; "
                                   "the check takes States that hold one number.")
        self.cache = cache
        self.dt = dt
        self.states = list({id(s): s for s in cache.iteration_variables}.values())
        self.names = [_name(state) for state in self.states]
        self.labels = []
        self.owners = []
        self.empty = []
        self.dynamic = []
        self.evaluate = DerivedStateEvaluator(lambda: cache)
        cache._engine_suspended = True

    def read(self, listing=False, seen=None):
        """The rows at the values the States hold.

        With ``seen``, tracing on, each owner of rows adds what it read under its id, and
        ``keys`` holds the owner of each row.
        """
        cache = self.cache
        timed = isinstance(cache, TransientRuntimeCache)
        self.evaluate.run(20, cache=cache, transient=timed)
        values = []
        rates_at_point = []
        keys = self.keys = []

        def owned(owner, function, *args):
            if seen is None:
                return function(*args)
            result, reads = _captured(function, *args)
            seen.setdefault(id(owner), set()).update(reads)
            return result

        def add(owner, variable, label, source, dynamic=False):
            start = len(values)
            cache._append_residuals(source, values.append)
            if seen is not None:
                keys.extend([id(owner)] * (len(values) - start))
            if listing:
                count = len(values) - start
                if not count:
                    self.empty.append((variable, label))
                for i in range(count):
                    self.labels.append(label if count == 1 else f"{label}[{i}]")
                    self.owners.append(variable)
                    self.dynamic.append(dynamic)

        def item_row(item):
            value = cache._derivative_value(item)
            if item.force_steady:
                return value, None
            # Before a run there is no step size. Keep storage and rate effects distinct.
            return float(item.state.value) - (self.dt or 0.) * value, value

        def component_rows(component):
            if not timed:
                for eq in component_dynamics(component):
                    add(component, eq.variable, f"{component.name}.dynamics[{eq.index}]", eq.derivative)
            for eq in cache._component_balance_equations(component):
                add(component, eq.variable, f"{component.name}.balance[{eq.index}]", eq.residual)

        def balance_rows(balance):
            for eq in balance_object_equations(balance):
                add(balance, eq.variable, f"{balance.name}.balance[{eq.index}]", eq.residual)

        if timed:
            for item in cache.transient_items:
                value, rate = owned(item.owner, item_row, item)
                if rate is not None:
                    rates_at_point.append(rate)
                add(item.owner, item.variable, item.derivative_label, value, not item.force_steady)
            components = cache.algebraic_residual_owners
        else:
            components = cache.active_component_list
        for component in components:
            owned(component, component_rows, component)
        for balance in cache.balance_list:
            owned(balance, balance_rows, balance)
        self.rates = np.array(rates_at_point)
        return np.asarray(values, dtype=float)

    def _pattern(self):
        """Which unknowns each row may read, from one traced read at the values held; None where not known."""
        cache = self.cache
        index = {id(state): j for j, state in enumerate(self.states)}
        try:
            components = tuple(call.__self__ for call in cache.evaluate_state_callables)
            held = cache.snapshot_iteration_variables()
            trace = trace_components(components, restore=lambda: cache.restore_iteration_variables(held),
                                     unknowns=self.states)
            cache.restore_iteration_variables(held)
            blocks, _ = build_schedule(components, trace.reads, trace.writes, set(index), trace.rate_reads)
            written = _unknowns_written(SimpleNamespace(trace=trace, blocks=blocks), index)
            seen = {}
            with instrumented():
                rows = self.read(seen=seen)
        except Exception:  # noqa: BLE001 - what cannot be traced is moved one unknown at a time
            return None
        if len(rows) != len(self.labels):
            return None
        pattern = np.zeros((len(rows), len(self.states)), dtype=bool)
        columns = {}
        for i, key in enumerate(self.keys):
            reached = columns.get(key)
            if reached is None:
                found = set()
                for state in seen.get(key, ()):
                    j = index.get(id(state))
                    if j is not None:
                        found.add(j)
                    else:
                        found |= written.get(id(state), frozenset())
                reached = columns[key] = np.fromiter(found, dtype=int, count=len(found))
            pattern[i, reached] = True
        return pattern

    def samples(self, x, budget=None):
        """Move one input at a time, including away from a zero slope or a product of zeros.

        Unknowns that reach no row in common, as a traced read at each centre shows, are moved
        together. A row reads the same unknowns as long as nothing it reads has moved, so each
        row moves with one of them at most, as it would with that one moved alone. A row that
        moves with none of them sends the study back to one unknown at a time.
        """
        point = self.cache.network.snapshot()
        try:
            return self._moves(x, budget, point, True)
        except _Unseen:
            return self._moves(x, budget, point, False)

    def _moves(self, x, budget, point, together):
        cache = self.cache
        timed = []
        lower = np.array([s.lower_bound for s in self.states])
        upper = np.array([s.upper_bound for s in self.states])
        size = np.minimum(np.maximum(1., np.abs(x)), upper - lower)
        count = len(self.labels)
        edges = np.zeros((count, len(x)), dtype=bool)
        rows_of_rates = np.flatnonzero(self.dynamic)
        found = _Samples()
        groups = [np.array([j]) for j in range(len(x))]
        reach = None

        def at(values, kept=True):
            point.restore(cache.network)
            try:
                for state, value in zip(self.states, values):
                    state.value = float(value)
                rows = self.read()
            except Exception:  # noqa: BLE001 - a trial point may be outside what a component takes
                return None
            if len(rows) != count or not np.all(np.isfinite(rows)):
                return None
            if not kept:
                return rows
            found.read.append(rows)
            if budget is not None and len(found.read) in (1, 3):
                # The first sample is slower than the others. The study takes four for each group.
                timed.append(perf_counter())
                if len(timed) == 2:
                    self.cost = (timed[1] - timed[0]) / 2 * (4 * len(groups) + 2)
                    if self.cost > budget:
                        raise _Long
            return rows

        def took(rows, going, key):
            """What a move of the unknowns ``going`` reached, each told apart by its rows."""
            if reach is None:
                owner = np.full(count, going[0])
            else:
                owner = np.full(count, -1)
                for j in going:
                    owner[reach[j]] = j
            for changed in (np.flatnonzero(rows != base),
                            rows_of_rates[np.flatnonzero(self.rates != base_rates)]
                            if self.dt is None and len(base_rates) else np.zeros(0, dtype=int)):
                who = owner[changed]
                if np.any(who < 0):
                    raise _Unseen
                edges[changed, who] = True
            moved[going] = True
            found.moves.extend(((*key[:1], j, *key[1:]), len(found.read) - 1, key[0], j) for j in going)

        def apart(trial, going, rows):
            """Move parts of ``going`` again, so that any two of them are moved apart once.

            Each row must then move as it did with all of them, where one unknown of the part
            reaches it, and not at all where none does. A read that the trace did not see, of one
            unknown in a row that another reaches, shows here.
            """
            rates = self.rates
            timed_rates = self.dt is None and len(base_rates)
            position = np.arange(len(going))
            for bit in range(int(len(going) - 1).bit_length()):
                part = going[(position >> bit) & 1 == 1]
                some = centre.copy()
                some[part] = trial[part]
                got = at(some, kept=False)
                if got is None:
                    raise _Unseen
                hit = np.zeros(count, dtype=bool)
                hit[np.concatenate([reach[j] for j in part])] = True
                if not np.array_equal(got, np.where(hit, rows, base)):
                    raise _Unseen
                if timed_rates and not np.array_equal(
                        self.rates, np.where(hit[rows_of_rates], rates, base_rates)):
                    raise _Unseen

        # A second centre also separates equations with the same slope at the first.
        shift = size * np.linspace(0.13, 0.31, len(x))
        moved = np.zeros(len(x), dtype=bool)
        for number, centre in enumerate((x, None)):
            # Where a component takes only a narrow range, such as a table, the moves are made smaller.
            for scale in SCALES:
                if centre is None:
                    trial = np.clip(x + np.where(x + scale * shift <= upper, scale, -scale) * shift, lower, upper)
                else:
                    trial = centre
                base = at(trial)
                if base is not None or centre is not None:
                    break
            if base is None:
                continue
            centre, base_rates = trial, self.rates
            found.bases[number] = len(found.read) - 1
            if together:
                # The network holds the centre, as it was read.
                pattern = self._pattern()
                if pattern is None:
                    raise _Unseen
                groups = color_columns(pattern)
                # The rows that each unknown reaches.
                columns, reached = np.nonzero(pattern.T)
                reach = found.patterns[number] = np.split(reached, np.searchsorted(columns, np.arange(1, len(x))))
            for group in groups:
                waiting = group
                unchecked = together and len(group) > 1
                for s, scale in enumerate(SCALES):
                    for f, fraction in enumerate((0.07, -0.11)):
                        step = np.clip(centre[waiting] + scale * fraction * size[waiting],
                                       lower[waiting], upper[waiting])
                        going = waiting[step != centre[waiting]]
                        if not len(going):
                            continue
                        trial = centre.copy()
                        trial[going] = step[step != centre[waiting]]
                        rows = at(trial)
                        if rows is not None:
                            took(rows, going, (number, s, f))
                            if unchecked and len(going) > 1:
                                apart(trial, going, rows)
                                unchecked = False
                        elif len(going) > 1:
                            # One of them is outside what the model takes: each by itself.
                            for j in going:
                                trial = centre.copy()
                                trial[j] = step[np.searchsorted(waiting, j)]
                                rows = at(trial)
                                if rows is not None:
                                    took(rows, np.array([j]), (number, s, f))
                    waiting = waiting[~moved[waiting]]
                    if not len(waiting):
                        break
        if not np.all(moved):
            self.untried = _names(self.names[j] for j in np.flatnonzero(~moved))
            return None
        return edges, found


class _Unseen(Exception):
    """A row moved with no unknown that the traced read shows it to read."""


class _Samples:
    """The rows read at each trial point, and what each move of one unknown would have given.

    ``moves`` holds, for each unknown moved, its place among the samples, the sample read,
    the centre and the unknown. Where ``patterns`` holds, for a centre, the rows that each
    unknown reaches, a sample moved several unknowns at once: the one moved holds the rows
    it reaches, and the rest are those of its centre.
    """

    def __init__(self):
        self.patterns = {}
        self.read = []
        self.bases = {}
        self.moves = []

    def __len__(self):
        return len(self.bases) + len(self.moves)

    def values(self, indices):
        """The rows ``indices`` of each sample, centres first and the moves one unknown at a time."""
        order = sorted([((number, -1), self.read[i], None, None) for number, i in self.bases.items()]
                       + [(key, self.read[i], number, j) for key, i, number, j in self.moves],
                       key=lambda entry: entry[0])
        values = np.empty((len(order), len(indices)))
        for k, (_, rows, number, j) in enumerate(order):
            values[k] = rows[indices]
            if number in self.patterns and j is not None:
                kept = np.ones(len(rows), dtype=bool)
                kept[self.patterns[number][j]] = False
                kept = kept[indices]
                values[k, kept] = self.read[self.bases[number]][indices][kept]
        return values

    def independent(self, indices):
        """Whether the samples show the rows ``indices`` to hold no relation, without factoring them all.

        ``_relations`` factors the changes of all samples from the first, each row divided by its
        largest. One move of each unknown is a square part B of them: where B is far from
        singular, no combination of the rows is constant, and the factors would show none.
        """
        if not self.bases or any(number not in self.patterns for number in self.bases):
            return False
        size = len(indices)
        first = min(self.bases)
        reference = self.read[self.bases[first]][indices]
        scale = np.zeros(size)
        largest = np.abs(reference)
        for rows in self.read:
            np.maximum(scale, np.abs(rows[indices] - reference), out=scale)
            np.maximum(largest, np.abs(rows[indices]), out=largest)
        if not np.all(scale > 0.):
            return False
        place = np.full(len(self.read[0]), -1)
        place[indices] = np.arange(size)
        centres = {number: (self.read[i][indices] - reference) / scale for number, i in self.bases.items()}
        # A move from another centre is that centre's change, the same in each such column, and its own.
        lengths = sum(change ** 2 for change in centres.values())
        best = {}
        for _, i, number, j in self.moves:
            reached = place[self.patterns[number][j]]
            reached = reached[reached >= 0]
            centre = centres[number]
            own = (self.read[i][indices[reached]] - reference[reached]) / scale[reached] - centre[reached]
            lengths = lengths + centre ** 2
            lengths[reached] += (centre[reached] + own) ** 2 - centre[reached] ** 2
            # The move of each unknown that changes its rows most: two of one are near to parallel.
            length = np.linalg.norm(own)
            if j not in best or length > best[j][0]:
                best[j] = (length, reached, own, number != first)
        entries, rows_of, columns_of, shifted = [], [], [], []
        for column, j in enumerate(sorted(best)):
            _, reached, own, other = best[j]
            kept = own != 0.
            entries.append(own[kept])
            rows_of.append(reached[kept])
            columns_of.append(np.full(np.count_nonzero(kept), column))
            shifted.append(other)
        if not entries:
            return False
        own = csr_matrix((np.concatenate(entries), (np.concatenate(rows_of), np.concatenate(columns_of))),
                         shape=(size, len(entries)))
        chosen = maximum_bipartite_matching(own, perm_type="column")
        if np.any(chosen < 0):
            return False
        # B = B0 + d s^T: the columns of B0 are what each move changed by itself, d the change of the
        # second centre, and s marks the columns of moves from there.
        marks = np.asarray(shifted, dtype=float)[chosen]
        d = centres[max(self.bases)] if len(self.bases) > 1 else np.zeros(size)
        try:
            lu = splu(csc_matrix(own[:, chosen]))
            z, zt = lu.solve(d), lu.solve(marks, trans="T")
            below, below_t = 1. + marks @ z, 1. + d @ zt
            if not (abs(below) > 1e-8 and abs(below_t) > 1e-8):
                return False

            def solve(v):
                x = lu.solve(v)
                return x - z * (marks @ x) / below

            def solve_t(v):
                x = lu.solve(v, trans="T")
                return x - zt * (d @ x) / below_t

            inverse = onenormest(LinearOperator((size, size), matvec=solve, rmatvec=solve_t,
                                                dtype=float)) / np.sqrt(size)
            # |B^-1| in two norms from a few steps of inverse iteration.
            v = np.linspace(1., 2., size)
            for _ in range(30):
                w = solve(solve_t(v / np.linalg.norm(v)))
                grown, v = np.sqrt(np.linalg.norm(w)), w
                if grown <= inverse * (1. + 1e-3):
                    break
                inverse = grown
        except (RuntimeError, ValueError):
            return False
        # The smallest singular value of all samples is at least that of B, 1 / |B^-1|. The
        # first factor is the longest row over all samples. A hundred times the margin for the estimates.
        return bool(np.isfinite(inverse)
                    and 1. / inverse > 100. * _resolved(largest, scale) * np.sqrt(lengths.max()))


def _shortages(edges, matched):
    """Find the equations competing for too few States, or the reverse, by alternating paths."""
    pending = set(np.flatnonzero(matched < 0))
    while pending:
        left = {pending.pop()}
        right = set()
        while True:
            neighbours = set(np.flatnonzero(edges[list(left)].any(axis=0))) - right
            if not neighbours:
                break
            right.update(neighbours)
            left.update(i for i, j in enumerate(matched) if j in neighbours)
            shared = {i for i in pending if edges[i, list(right)].any()}
            left.update(shared)
            pending.difference_update(shared)
        yield sorted(left), sorted(right)


def _parts(model, edges):
    names, labels = model.names, model.labels
    rows = maximum_bipartite_matching(csr_matrix(edges), perm_type="column")
    columns = np.full(len(names), -1, dtype=int)
    for i, j in enumerate(rows):
        if j >= 0:
            columns[j] = i
    for part, inputs in _shortages(edges, rows):
        equations = _names(labels[i] for i in part)
        if inputs:
            yield (f"{equations} have more equations than unknowns. They depend only on "
                   f"{_names(names[j] for j in inputs)}. Check for an extra condition.")
        else:
            owner = model.owners[part[0]]
            # A wholly unused unknown is named with its equation below.
            if any(owner is state and edges[:, j].any() for j, state in enumerate(model.states)):
                yield f"{_name(owner)} has no effect on {equations}. Check what the equation reads."
    for inputs, part in _shortages(edges.T, columns):
        states = _names(names[j] for j in inputs)
        if part:
            yield (f"There are fewer equations than unknowns for {states}. "
                   f"Only {_names(labels[i] for i in part)} respond. Add a condition or fix an input.")
        else:
            state = model.states[inputs[0]]
            assigned = _names(label for owner, label in zip(model.owners, labels) if owner is state)
            detail = f", including {assigned}" if assigned else ""
            yield (f"{states} has no effect on any equation{detail}. There are fewer equations than "
                   "unknowns here. Check the connection or choose another unknown.")


def _relations(model, edges, samples):
    """Look for combinations that give a constant across all the trial points."""
    indices = np.flatnonzero(edges.any(axis=1) & ~np.asarray(model.dynamic, dtype=bool))
    if len(indices) < 2 or samples.independent(indices):
        return
    values = samples.values(indices)
    change = values - values[0]
    sizes = np.max(np.abs(change), axis=0)
    _, r, order = qr(change / sizes, mode="economic", pivoting=True)
    floor = _resolved(np.max(np.abs(values), axis=0), sizes)
    rank = int(np.count_nonzero(np.abs(np.diag(r)) > floor * abs(r[0, 0])))
    if rank == len(order) or rank >= len(samples) - 1:
        return
    weights = solve_triangular(r[:rank, :rank], r[:rank, rank:])
    for column, dependent in enumerate(order[rank:]):
        used = np.flatnonzero(np.abs(weights[:, column]) > 1e-11)
        group = np.r_[order[used], dependent]
        terms = values[0, group] / sizes[group] * np.r_[weights[used, column], -1.]
        rows = indices[group]
        equations = _names(model.labels[i] for i in sorted(rows))
        inputs = _names(model.names[j] for j in np.flatnonzero(edges[rows].any(axis=0)))
        if abs(terms.sum()) > 1e-10 * max(1., np.abs(terms).sum()):
            which = "both" if len(rows) == 2 else "all"
            issue = f"cannot {which} hold. Check their targets"
        else:
            issue = "repeat the same condition. Remove the repeated condition"
        yield f"{equations} {issue}. They depend on {inputs}."


def _overwritten(model):
    """The unknowns that a component writes: a solve keeps its own value and drops what is written."""
    cache = model.cache
    index = {id(state): j for j, state in enumerate(model.states)}
    components = tuple(call.__self__ for call in cache.evaluate_state_callables)
    held = cache.snapshot_iteration_variables()
    try:
        trace = trace_components(components, restore=lambda: cache.restore_iteration_variables(held),
                                 unknowns=model.states)
    except Exception:  # noqa: BLE001 - what cannot be traced is left to the moves
        return
    finally:
        cache.restore_iteration_variables(held)
    for component in components:
        for state in trace.writes.get(id(component), ()):
            if id(state) in index:
                rows = _names(label for owner, label in zip(model.owners, model.labels) if owner is state)
                solves = f", which {rows} solve{'s' if ',' not in rows else ''} for" if rows else ""
                yield (f"{component.name} writes {_name(state)}{solves}. The solve keeps its own value and "
                       f"drops what {component.name} writes. Choose another unknown or leave the write out.")


def _issues(model, x, values, budget=None):
    for state, label in model.empty:
        yield f"{label} gives no equation for {_name(state)}. Supply the missing condition."
    if not np.all(np.isfinite(values)):
        for i in np.flatnonzero(~np.isfinite(values)):
            yield f"{model.labels[i]} gave {values[i]}. Check its inputs."
        return
    if not model.states or (not len(values) and model.empty):
        return
    yield from _overwritten(model)
    found = model.samples(x, budget)
    if found is None:
        yield f"Could not vary {model.untried}. Check the starting values and bounds."
        return
    edges, samples = found
    yield from _parts(model, edges)
    yield from _relations(model, edges, samples)


def check(network):
    """Print problems found near the starting values without changing the model."""
    try:
        with _preserved(network), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            cache = TransientRuntimeCache(network)
            cache.configure_sensor_balances(network.time.value, stop_on_missing=False)
            # Before a run there is no step: one of 1 s lets a component that reads its step answer as in a run.
            step = max((getattr(c, "_transient_dt", 0.) for c in network.component_list), default=0.)
            cache.set_transient_context(dt=step or 1.)
            model = _Equations(cache)
            values = model.read(listing=True)
            x = np.array([s._numeric_value for s in model.states])
            issues = list(_issues(model, x, values))
    except Exception as error:  # noqa: BLE001 - equations may raise user exceptions
        print(f"Could not check {network.name}. {error}")
        return
    print("\n".join(issues) if issues else f"{network.name} checked. Nothing wrong was found.")


def unfinished_start(states, labels, values):
    """Say which unknowns start at NaN or inf; None where every one starts at a number.

    ``values`` holds a number or an array for each of ``states``, or a number for each of ``labels``.
    """
    named = len(states) == len(values)
    found = []
    for i, value in enumerate(values):
        held = np.asarray(value, dtype=float).ravel()
        bad = held[~np.isfinite(held)]
        if len(bad):
            found.append(f"{_name(states[i]) if named else labels[i]} starts at {bad[0]:g}")
    if not found:
        return None
    return f"{_names(found[:5])}. Give {'it' if len(found) == 1 else 'each'} a number to start from."


def unfinished_rows(labels, values, when=" at the start"):
    """Say which rows give NaN or inf; None where every one gives a number."""
    bad = np.flatnonzero(~np.isfinite(values))
    if not len(bad) or len(labels) != len(values):
        return None
    found = _names(f"{labels[i]} gives {values[i]:g}" for i in bad[:5])
    return f"{found}{when}. Check {'its' if len(bad) == 1 else 'their'} inputs."


def _largest(labels, values):
    rows = sorted(zip(labels, values), key=lambda row: -abs(row[1]))
    largest = abs(rows[0][1]) if rows else 0.
    for label, value in rows[:5]:
        # Rounding beside a real error is left out.
        if value and abs(value) >= 1e-9 * largest:
            yield f"{label} is off by {value:.6g}."


def failure(cache, heading, *, point=(), residual=None, time=None, dt=None, references=()):
    """Explain the last attempt without replacing the original kind of error."""
    from .steady_state.runtime import RuntimeCache

    lines = [heading]
    network = cache.network
    try:
        with _preserved(network), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            if isinstance(cache, TransientRuntimeCache):
                if time is not None:
                    network.time.value = time
                fresh = TransientRuntimeCache(network, cache.ignore_balances, cache.force_steady,
                                              cache.force_steady_exceptions)
                fresh.set_transient_context(dt=dt or 0.)
            else:
                fresh = RuntimeCache(network, cache.ignore_balances)
            fresh.configure_sensor_balances(network.time.value, stop_on_missing=False)
            for state, value in point:
                state.value = float(value)
            model = _Equations(fresh, dt)
            values = model.read(listing=True)
            x = np.array([s._numeric_value for s in model.states])
            # A network is studied at its first failure. A sweep that builds its network again
            # pays for studies until they have taken STUDY_TOTAL seconds in all.
            studied = network.__dict__.get("_studied")
            skipped = None
            if studied is not None and studied[0] == network._version:
                issues = studied[1]
            elif _SPENT[0] >= STUDY_TOTAL:
                issues, skipped = [], f"failed solves have already taken {_SPENT[0]:.0f} s for that"
            else:
                began = perf_counter()
                try:
                    issues = list(_issues(model, x, values, STUDY_SECONDS))
                except _Long:
                    issues = []
                    skipped = f"with {len(model.states)} unknowns that takes about {model.cost:.0f} s"
                _SPENT[0] += perf_counter() - began
                network.__dict__["_studied"] = (network._version, issues)
            lines.extend(issues)
            if residual is not None:
                if dt is None:
                    values = residual
                else:
                    for i, reference in enumerate(references):
                        if model.dynamic[i] and reference is not None:
                            values[i] -= reference
                    count = len(fresh.transient_items)
                    algebraic = len(values) - count
                    if algebraic:
                        values[count:] = residual[-algebraic:]
                lines.extend(_largest(model.labels, values))
                for state, name, value in zip(model.states, model.names, x):
                    for side, limit in (("lower", state.lower_bound), ("upper", state.upper_bound)):
                        if np.isclose(value, limit, atol=1e-8, rtol=1e-8):
                            lines.append(f"{name} is at its {side} bound of {limit:g}. Check the target or bound.")
            if skipped:
                lines.append(f"The equations were not studied for unused unknowns or conditions that disagree: "
                             f"{skipped}. Call network.check() to study them.")
    except Exception as error:  # noqa: BLE001 - preserve the original failure
        lines.append(f"Could not check {network.name}. {error}")
    return "\n".join(lines)


def explain_failure(error):
    """Only inspect a rejected step when the run has exhausted its retries."""
    cause = error
    while cause is not None:
        attempt = getattr(cause, "_attempt", None)
        if attempt is not None:
            cache, details = attempt
            # The outer message says how far the retries went, and ends with the attempt's own.
            error.args = (failure(cache, str(error), **details),)
            if not getattr(error, "_model_raised", False):
                # What the model's own code raised stays: its traceback ends at the line to change.
                error.__cause__ = None
            return
        cause = cause.__cause__
