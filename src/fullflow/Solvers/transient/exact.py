"""The rates of change of quantities at the point where steps by stages start.

A step by stages takes the rate of a quantity that is not integrated as the slope of the
curve through the quantity at its stages, and the quantity where the step starts as given.
After a start, a switch or a sample, that quantity and its rate come from steps that
looked ahead, or from backward differences. Where a quantity reads a rate itself, they are
then not on the curve that the stages settle on, and no step is short enough to get there.

Here the rates at such a point are worked out from the model itself, in one solve: the
rate of a quantity is how fast it changes along the way the model goes from the point. The
integrated States move by their rates, the time by itself, and every rate by its own rate,
which is the second rate of its quantity. The model is evaluated at a few points along that
way, just after the point, and the rates are what the differences of the quantities give.
Where the rates feed back into each other, as where the speed of a cart follows from the
momentum of what moves on it and what moves on it follows the acceleration of the cart,
they are solved together.
"""

from __future__ import annotations

import math

import numpy as np

# How far along the way the last point is, against the time in which the model changes the fastest.
SHIFT = 1.0e-2
# The points along the way, as shares of that.
_POINTS = np.arange(5, dtype=float) / 4.0
# The rates are solved until they change by less than this share of their size, or until an
# iteration that leaves less than ``NOISE`` does not halve what the last one left: what
# rounding leaves in a second rate taken from five points is about that.
CLOSE = 1.0e-10
NOISE = 1.0e-5
# A rate counts as at least the one that moves its quantity by this share of its size in a step.
_FLOOR = 1.0e-4
_MOST = 30
_MIXING = 6
# The points are spaced again where the model turns faster in time than this many times how
# fast it turns with its unknowns, at most this many times.
_TURNS = 2.0
_SPACINGS = 3
# A curve is told from rounding against at least this share of the largest.
_AMONG = 1.0e-3


def _weights(points):
    """The weights that give the derivatives at the first of ``points``, from the first to the fourth."""
    vander = np.array([[point ** p / math.factorial(p) for p in range(len(points))] for point in points])
    inverse = np.linalg.inv(vander)
    return inverse[1], inverse[2], inverse[3], inverse[4]


def _fastest_in_time(series, weights, reach):
    """How fast the curves of ``series`` (one row for each point) turn; 0 where none can be told from rounding.

    For a curve that goes as ``exp(w t)`` or ``sin(w t)``, the third and the fourth
    derivatives together against the first and the second give ``w ** 4``, whatever the phase.
    """
    derivatives = [weight @ series for weight in weights]
    # What rounding leaves in a derivative from these points: the values are known to the last
    # digits, and each derivative divides them by the spacing once more. A value that is
    # nothing beside the others may be what is left of larger ones that cancel.
    size = np.max(np.abs(series), axis=0)
    size = np.maximum(size, _AMONG * float(np.max(size, initial=0.0)))
    first, second, third, fourth = (
        np.where(np.abs(d) > 1.0e3 * 2.220446049250313e-16 * size * float(np.sum(np.abs(w))), d, 0.0)
        for d, w in zip(derivatives, weights))
    low, high = first ** 2 + second ** 2, third ** 2 + fourth ** 2
    told = (low > 0.0) & (high > 0.0)
    if not np.any(told):
        return 0.0
    fastest = float(np.max((high[told] / low[told]) ** 0.25))
    return fastest if math.isfinite(fastest) else 0.0


class Exact:
    """The rates of one solve worked out where its steps by stages start; see the module."""

    def __init__(self):
        self.shape = None
        self.orders = None
        self.needed = None
        self.weights = None
        self.plain = False
        self.fastest = None
        self.turned = 0.0

    def _evaluate(self, route, x, time, rates):
        found = route.evaluate(x, time, rates)
        self.count += 1
        if found is None or found[2] is None:
            return None
        rows, stored, sources = np.array(found[0], dtype=float), found[1], np.array(found[2], dtype=float)
        if not math.isfinite(float(np.sum(rows)) + float(np.sum(sources))):
            return None
        return rows, stored, sources

    def _structure(self, route, x, time, rates):
        """The order to which the quantities are needed, and whether the rates feed back; None where this cannot be done.

        Each unknown and each rate is moved in turn to see what reads it. A rate needs the
        first rate of its quantity; a quantity that reads a rate needs that rate to the order
        it is needed itself, and so the next rate of the quantity of that rate; an integrated
        State is needed to one order more than its rate. Only first and second rates of
        quantities are worked out, and only where every unknown is an integrated State.
        """
        n, m = len(x), len(rates)
        if self.shape == (n, m):
            return self.orders
        self.shape, self.orders, self.plain, self.turned = (n, m), None, False, 0.0
        if not np.all(route.integrated()):
            return None
        base = self._evaluate(route, x, time, rates)
        if base is None or len(base[1]) != n:
            return None
        rows_x, sources_x = np.zeros((n, n), dtype=bool), np.zeros((m, n), dtype=bool)
        rows_r, sources_r = np.zeros((n, m), dtype=bool), np.zeros((m, m), dtype=bool)
        slopes = np.zeros((n, n))
        for j in range(n):
            moved = np.array(x, dtype=float)
            moved[j] += 1.0e-7 * max(abs(x[j]), 1.0)
            found = self._evaluate(route, moved, time, rates)
            if found is None:
                return None
            step = moved[j] - x[j]
            stored = (found[1] - base[1]) / step
            # The unknown is the integrated State itself.
            expected = np.zeros(n)
            expected[j] = 1.0
            if not np.allclose(stored, expected, rtol=1.0e-6, atol=1.0e-6):
                return None
            rows_x[:, j], sources_x[:, j] = found[0] != base[0], found[2] != base[2]
            slopes[:, j] = (found[0] - base[0]) / step
        # Every unknown is an integrated State, whose stored value is itself.
        self.plain = True
        for j in range(m):
            moved = np.array(rates, dtype=float)
            moved[j] += 1.0e-7 * max(abs(rates[j]), 1.0)
            found = self._evaluate(route, x, time, moved)
            if found is None:
                return None
            rows_r[:, j], sources_r[:, j] = found[0] != base[0], found[2] != base[2]
        if np.any(np.diag(sources_r)):
            # A quantity that reads its own rate.
            return None
        need_s, need_x, need_r = np.ones(m, dtype=int), np.zeros(n, dtype=int), np.zeros(m, dtype=int)
        while True:
            before = need_s.copy(), need_x.copy(), need_r.copy()
            for k in range(m):
                need_x[sources_x[k]] = np.maximum(need_x[sources_x[k]], need_s[k])
                need_r[sources_r[k]] = np.maximum(need_r[sources_r[k]], need_s[k])
            for i in range(n):
                if need_x[i] > 1:
                    need_x[rows_x[i]] = np.maximum(need_x[rows_x[i]], need_x[i] - 1)
                    need_r[rows_r[i]] = np.maximum(need_r[rows_r[i]], need_x[i] - 1)
            need_s = np.maximum(need_s, need_r + 1)
            if np.max(need_s, initial=0) > 2 or np.max(need_x, initial=0) > 2:
                return None
            if all(np.array_equal(a, b) for a, b in zip(before, (need_s, need_x, need_r))):
                break
        try:
            fastest = float(np.max(np.abs(np.linalg.eigvals(slopes)), initial=0.0))
        except np.linalg.LinAlgError:
            fastest = math.inf
        if not math.isfinite(fastest):
            return None
        self.fastest = fastest
        self.orders = (int(np.max(need_s, initial=1)), bool(np.any(rows_r) or np.any(sources_r)))
        # The second rates that a quantity reads, and the integrated States that have to follow
        # the curve of the way: the others are left at nothing.
        self.needed = np.concatenate([np.ones(m, dtype=bool), need_r > 0, need_x > 1])
        return self.orders

    def _turns(self, found, reach):
        """How fast the quantities and the rates of the integrated States turn along the way."""
        series = np.array([np.concatenate([value[0], value[2]]) for value in found])
        return _fastest_in_time(series, self.weights[1], reach)

    def holds(self, route, now):
        """Whether every unknown is an integrated State, whose stored value is itself, at the point the route holds."""
        self.count = 0
        route.ready(True)
        self._structure(route, np.array(route.unknowns(), dtype=float), now, np.array(route.rates(), dtype=float))
        return self.plain

    def nested(self, route, now):
        """Whether a quantity whose rate is read reads a rate itself, at the point the route holds; None where this cannot be done."""
        self.count = 0
        route.ready(True)
        orders = self._structure(route, np.array(route.unknowns(), dtype=float), now, np.array(route.rates(), dtype=float))
        return None if orders is None else orders[0] == 2

    def rates(self, route, now, span, slopes=None):
        """(rates, quantities) at the point the route holds, the rates worked out from the model; None where they cannot be.

        ``span`` is the time to measure over where the model changes at no rate of its own,
        ``slopes`` how the rows change with the unknowns where that was measured since.
        The route is left wherever the evaluations took it.
        """
        self.count = 0
        route.ready(True)
        x = np.array(route.unknowns(), dtype=float)
        rates = np.array(route.rates(), dtype=float)
        m, n = len(rates), len(x)
        orders = self._structure(route, x, now, rates)
        if orders is None or not m:
            return None
        order, loop = orders
        if slopes is not None and slopes.shape == (n, n):
            try:
                fastest = float(np.max(np.abs(np.linalg.eigvals(slopes)), initial=0.0))
            except np.linalg.LinAlgError:
                fastest = math.nan
            if math.isfinite(fastest):
                self.fastest = fastest
        # How fast the model turned in time where the rates were worked out before is kept.
        fastest = max(self.fastest, self.turned)
        for _ in range(_SPACINGS):
            found = self._solved(route, x, now, rates, span, fastest, order, loop)
            if found is None or found[2] <= _TURNS * fastest:
                break
            # The model turns faster in time than with its unknowns, as a part that follows
            # ``sin(200 t)`` does: the points are spaced again by how fast it turns.
            fastest = self.turned = found[2]
        return None if found is None else found[:2]

    def _solved(self, route, x, now, rates, span, fastest, order, loop):
        """(rates, quantities, how fast the model turns in time) with the points spaced by ``fastest``; None where they cannot be."""
        m, n = len(rates), len(x)
        reach = SHIFT / fastest if fastest > 0.0 else SHIFT * span
        points = reach * _POINTS
        if self.weights is None or self.weights[0] != reach:
            self.weights = (reach, _weights(points))
        first, second = self.weights[1][:2]
        # The unknowns of the solve: the rates, and where a quantity reads a rate, the second
        # rates that are read and the rates of the rates of the integrated States they need.
        u = rates if order == 1 else np.concatenate([rates, np.zeros(m), np.zeros(n)])
        needed = self.needed if order == 2 else np.ones(m, dtype=bool)
        residuals, images = [], []
        previous = math.inf
        for _ in range(_MOST if loop or order == 2 else 1):
            rates = u[:m]
            curve = np.zeros(n) if order == 1 else u[2 * m:]
            slopes = np.zeros(m) if order == 1 else u[m:2 * m]
            found = []
            for point in points:
                if point == 0.0:
                    value = self._evaluate(route, x, now, rates)
                    if value is not None:
                        moving = value[0]
                else:
                    value = self._evaluate(route, x + point * moving + 0.5 * point * point * curve,
                                           now + point, rates + point * slopes)
                if value is None:
                    return None
                found.append(value)
            quantities = np.array([value[2] for value in found])
            image = first @ quantities
            if order == 2:
                image = np.concatenate([image, second @ quantities, first @ np.array([value[0] for value in found])])
                image[~needed] = 0.0
            # Each rate is judged against its own size, against the one that moves its quantity
            # by ``_FLOOR`` of its size over the span, and against what its second rate gives
            # over the span; the second rates likewise.
            sizes = np.abs(found[0][2])
            scale = np.maximum(np.abs(image[:m]), np.abs(rates))
            if order == 2:
                bent = np.maximum(np.abs(image[m:2 * m]), np.abs(slopes))
                scale = np.maximum(scale, _FLOOR * bent * span)
                bent = np.maximum(bent, _FLOOR * np.maximum(scale, sizes / span) / span)
            scale = np.maximum(scale, _FLOOR * sizes / span)
            if order == 2:
                scale = np.concatenate([scale, bent])
            change = np.where(needed[:len(scale)], u[:len(scale)] - image[:len(scale)], 0.0)
            norm = float(np.max(np.abs(change) / np.maximum(scale, 1.0e-300), initial=0.0))
            if not math.isfinite(norm):
                return None
            if not (loop or order == 2):
                # Nothing that the rates read changes with them: what the differences give is the answer.
                return image[:m], found[0][2], self._turns(found, reach)
            if norm <= CLOSE or (norm <= NOISE and norm > 0.5 * previous):
                return rates, found[0][2], self._turns(found, reach)
            previous = norm
            f = image - u
            residuals.append(f)
            images.append(image)
            if len(residuals) > 1:
                df = np.column_stack([residuals[j + 1] - residuals[j] for j in range(len(residuals) - 1)])
                dg = np.column_stack([images[j + 1] - images[j] for j in range(len(images) - 1)])
                gamma = np.linalg.lstsq(df, f, rcond=None)[0]
                u = image - dg @ gamma
                if not np.all(np.isfinite(u)):
                    u = image
            else:
                u = image
            del residuals[:-_MIXING], images[:-_MIXING]
        return None
