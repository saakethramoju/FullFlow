"""The rates of change that are read, just after a sample of a controller, worked out from the model.

After a command changes, the rates of quantities that are not integrated are asked for again.
Steps that look ahead do that, or a solve with many evaluations; see ``rates`` and ``exact``.
Here it takes a few evaluations. From the point after the sample, made consistent, the model
goes one way:

* what an integrated State stores changes by its rate,
* the equations without a rate stay fulfilled,
* a rate that is read is that of its quantity.

These are as many equations as there are unknowns and rates, for how fast each unknown changes
and for the rates. The model is evaluated at the point and at two points just ahead of it on
that way, and the differences say how far each equation is off. A matrix, found by moving each
unknown and each rate once in a run, gives the change that closes them. It holds from sample to
sample as long as the model does not change much, and it only says where to look next: the
equations themselves say when the rates are right. So nothing is taken from the step before the
sample, which may have a kink in it, or end where a value jumps.

A quantity whose rate is read may read a rate itself, also through an unknown that is solved
for. Its rate then needs how fast the inner rate changes. To see whether that is so, the rates
are moved forward and back in turn on the way, and such a rate does not settle. Then how fast
the unknowns and the rates change on the way is worked out as well, from the same equations and
with the same matrix, and what is moved to and fro is the change of that. Where a rate depends
on this too, it is asked for as before.
"""

from __future__ import annotations

import numpy as np

# How far each unknown and each rate is moved against its size to find how the equations change.
SHIFT = 1.0e-7
# How far ahead the first of the points is, against the step, and against the time in which an unknown
# changes by its size: where the rates are worked out, and where how fast they change is too.
AHEAD = 2.0 ** -12, 2.0 ** -7
# Each time the way is changed the points move, so that the change also shows what the differences leave:
# nearer by ``_NEARER``, or farther by ``_FARTHER`` where rounding is what is left, and at most ``_FARTHEST``.
_NEARER, _FARTHER, _FARTHEST = 0.5, 4.0, 2.0 ** -5
# With more unknowns and rates than this, the matrix is not looked for.
LARGEST = 500
# How often the way is changed before the matrix is looked for again.
_ROUNDS = 6
# A rate that went to nothing is off by at most this share of what may be left of the one before.
_BEFORE = 1.0e-3
# The rates are right where the change that closes the equations is less than this share of them, or of
# what they change by in a step. The change is made, so that what is left is far less. In a run of a
# chosen accuracy it is this share of that, and at most ``_MOST``.
CLOSE = 1.0e-5
_SHARE, _MOST = 0.1, 1.0e-6
# Where how fast the rates change is worked out too, what the differences leave can be more than that in a run of a
# chosen accuracy. After ``_FEW`` rounds the rates are taken to ``_NEARLY`` times that, the accuracy of the run, and
# after the last to ``CLOSE``, as in any other run: asking for them as before leaves far more there, a thousandth of
# the rate and up to all of it.
_FEW, _NEARLY = 3, 10.0
# How far how fast a rate changes may still move, as a share of it, where the rate is held against that.
_SETTLED = 1.0e-2
# What rounding leaves of a quantity in its difference over the distance to the first point, and at most.
_ROUNDED = 2.0 * 2.220446049250313e-16
_ROUNDING = 16.0 * _ROUNDED
# A quantity that is the small difference of large ones is rounded by far more than its own size says. So the
# model is evaluated at ``_NEAR_POINTS`` points just after the point, ``_NEAR`` of the step apart, where little
# but rounding shows in the third differences, and each quantity counts as rounded to ``_ROUGHER`` times what
# they leave.
_NEAR, _NEAR_POINTS, _ROUGHER = _FARTHEST / 8.0, 5, 16.0
# A quantity is rounded to coarse steps where it moves by no more than this many of them between two points.
_COARSE = 2.0 ** 24
# How fast an unknown changes matters from the rate that moves it by this share of its size in a step.
_FLOOR = 1.0e-2
# How much further than a rate the way of an unknown may still change, where that leaves the rates alone.
_LOOSER = 30.0
# A move of the unknowns leaves the rates where it is at most this share of them, and shifts no rate by
# more than this part of what the rates may be off.
_STILL, _PART = SHIFT, 0.1
# The differences leave less than a tenth of this accuracy; for a finer one the rates are asked for as before.
FINEST = 1.0e-7
# Where nothing was found and steps ahead are far off, it looks this much less far: a table can have a corner
# just after the point, which some of the looks are past.
CLOSER = 0.125
# A sample that moves nothing keeps the rate that the step left where the model goes on within this share of the
# largest that the rate has been, at a look that is where the model goes within the second share; see ``stands``.
KEPT_WITHIN, LOOKED_WITHIN = 1.0e-2, 1.0e-1
# The parts of a vector are rounded with it: one that is off by this share of its largest part is found.
_OF_VECTOR = 1.0e-12
# After so many samples in a row where ``stands`` did not hold, it is asked again at every eighth only.
MISSES = 16


def _whole(sizes, wholes):
    """The largest of ``sizes`` in the vector of each."""
    if wholes is None:
        return sizes
    largest = np.zeros(len(sizes))
    np.maximum.at(largest, wholes, sizes)
    return largest[wholes]
# For how the rates feed back after a switch: a rate that moved by less than this share of its size says nothing,
# and the rates are moved by this share of their size to see how the quantities follow.
_GONE_BY, _MOVED = 1.0e-4, 1.0e-3


def closing(before, found, here, quantities, span, floor, feeds):
    """What ``RateContext.closing`` goes by, where the rates ``found`` after a switch were worked out from the model.

    Steps ahead of ``span`` that begin at the rates ``before`` the switch close on the rates of the point by and
    by, and how fast they do is how the feedback of the rates is measured. With the rates found, the model says
    it. ``feeds`` is how much each quantity moves with each rate where the point is made consistent, as it was
    last looked at (``Onward.feeds``). A switch may have changed that, so the rates are moved a little towards
    those before, and ``quantities(rates)``, what each rate is the rate of at the point made consistent with
    ``rates``, shows how the quantities follow now, from ``here`` at the rates found: ``feeds`` is changed as
    little as fits that. Steps ahead
    from rates that are off come back off by a matrix that follows from it, and with it the first two changes
    that such steps would have shown, and the rates that the second would have led to.

    None where the rates moved too little to go by, as there, or it cannot be found. ``floor`` is the size below
    which a rate counts as that size.
    """
    off = np.asarray(before, dtype=float) - found
    count = len(off)
    scale = np.maximum(np.abs(found), floor)
    scale = np.where(scale > 0.0, scale, 1.0)
    size = float(np.max(np.abs(off) / scale, initial=0.0))
    if feeds is None or np.shape(feeds) != (count, count) or not size > _GONE_BY:
        return None
    share = min(1.0, _MOVED / size)
    there = quantities(found + share * off)
    if there is None:
        return None
    # Broyden's change, with each rate counted against its size.
    weight = off / scale ** 2
    feeds = feeds + np.outer((there - here) / share - feeds @ off, weight) / float(off @ weight)
    whole = span * np.eye(count)
    try:
        turns = -feeds @ (3.0 * whole - feeds) @ np.linalg.inv((whole - feeds) @ (2.0 * whole - feeds))
    except np.linalg.LinAlgError:
        return None
    led = turns @ off
    first = turns @ led - led
    second = turns @ first
    shown = first, second, found + led + first + second
    return shown if all(np.all(np.isfinite(part)) for part in shown) else None


def stands(evaluate, last, prior, older, dt, older_dt, step, stepped, began, began_kind, began_dt, base_of, own,
           follows, scale, lower, upper, before, references, rough, settled, peak, wholes=None):
    """Whether a sample that moves nothing leaves the rates that the step left; ``straight_on`` in ``director.c``,
    which says why and how, is this on the library's buffers.

    ``evaluate(x, ahead, rates)`` gives the model as for ``Onward``, with what every integrated State stores and
    every quantity; it is asked ahead, and last at the point with the rates ``stepped`` that the step left.
    ``last``, ``prior`` and ``older`` are the unknowns at the ends of the last steps (``older`` None where the
    steps did not follow each other), ``dt`` and ``older_dt`` their lengths, and ``step`` the step of the run.
    ``began`` are the rates as the step began: those that a step of ``began_dt`` left (``began_kind`` 1), those
    worked out there (2), or unknown (0). ``own`` are the unknowns that are integrated States themselves, and
    ``follows`` says of each integrated State, which have the first rows, whether it follows from the unknowns.
    ``scale`` is what each row is measured against. ``before`` are the quantities and ``references`` what the
    integrated States stored before the commands changed, and ``rough`` what rounding leaves of each quantity
    whose rate is read, or None. ``settled`` where unknowns are solved for to make a point consistent, and
    ``peak`` the largest that each rate has been in the run. ``wholes`` says which rates are of one vector.

    True where the rates are kept, False where they are to be worked out, None where the point cannot be evaluated.
    """
    items = len(follows)
    between = 0.5 * (dt + began_dt) if began_kind == 1 else 0.5 * dt
    was = began if began_kind else stepped
    way = (last - prior) / dt
    if settled and older is not None and older_dt > 0.0:
        # An integrated State that is an unknown itself went as fast over the step as it goes at its end. The
        # other unknowns went as fast as in its middle, and are taken on from that as the step before says.
        share = dt / (dt + older_dt)
        there = way + share * (way - (prior - older) / older_dt)
        there[own] = way[own]
        way = there
    if not np.all(np.isfinite(way)):
        return False
    fast = float(np.max(np.abs(way) / np.maximum(np.abs(last), 1.0), initial=0.0))
    reach = AHEAD[1] * (1.0 / fast if fast * step > 1.0 else step)
    point = last + reach * way
    if np.any((point < lower) | (point > upper)):
        return False
    ahead = evaluate(point, reach, stepped + reach * ((stepped - was) / between))
    here = evaluate(last, 0.0, stepped)
    if here is None:
        return None
    if ahead is None:
        return False
    rows, stored, quantities = (np.asarray(part, dtype=float) for part in here)
    # Nothing that is worked out here moved with the commands: the operations said so, and the numbers do.
    if not np.array_equal(quantities, before) or not np.array_equal(stored[:items][follows], references[follows]):
        return False
    sources = quantities[base_of]
    goes = (np.asarray(ahead[2], dtype=float)[base_of] - sources) / reach
    rounded = np.maximum(_ROUNDING * np.abs(sources), _ROUGHER * rough if rough is not None else 0.0)
    allowed = (KEPT_WITHIN * np.maximum(peak, np.abs(goes)) + 2.0 * rounded / reach
               + _OF_VECTOR * _whole(peak, wholes))
    if not np.all(np.abs(goes - stepped) <= allowed):
        return False
    # An integrated State that follows from the unknowns goes on at its own rate, and the equations without a
    # rate still hold ahead: the look is where the model goes.
    kept = stored[:items][follows]
    goes = (np.asarray(ahead[1], dtype=float)[:items][follows] - kept) / reach
    rates = rows[:items][follows]
    allowed = (LOOKED_WITHIN * np.maximum(np.maximum(np.abs(goes), np.abs(rates)), 1.0e-4 * np.abs(kept) / step)
               + 32.0 * _ROUNDED * np.abs(kept) / reach)
    if not np.all(np.abs(goes - rates) <= allowed):
        return False
    # A way that moves an unknown by less than a ten-thousandth of its size in a step counts as that.
    fast = max(fast, 1.0e-4 / step)
    moved = np.abs(np.asarray(ahead[0], dtype=float)[items:] - rows[items:])
    return bool(np.all(moved <= LOOKED_WITHIN * reach * fast * np.abs(scale[items:])))


def closeness(accuracy):
    """How close the rates have to be in a run of this ``accuracy``; None where that is finer than the differences."""
    if accuracy is None:
        return CLOSE
    return min(_MOST, _SHARE * accuracy) if accuracy >= FINEST else None


def finest(accuracy):
    """The ``accuracy`` to ask for where a quantity moves with the rates found: steps ahead are far further off there
    than the differences, so these are taken in the finest runs too."""
    return accuracy if accuracy is None else max(accuracy, FINEST)


class Onward:
    """What is known of the equations of one run; see the module.

    ``evaluate(x, ahead, rates)`` gives the model at the unknowns ``x``, ``ahead`` seconds after the
    sample, with ``rates`` as those that are read: the rows (the rates of the integrated States, and
    the other equations), what the integrated States store, and the quantities whose rates are read.
    None where it cannot be evaluated.
    """

    def __init__(self):
        self.refused = {}       # for each set of controllers: how often in a row there was no answer, and samples since
        self.inverse = None
        self.settle = None      # how the unknowns follow from the rows that say where they are
        # After the last sample: how fast each unknown changed, and how fast that and the rates did, or None.
        self.way = self.bend = self.turn = None
        self.found = None       # when the last sample was after which the rates were kept
        self.at = self.since = 0.0  # when that was, and how long before the sample at hand
        self.own = None         # the integrated States that are an unknown themselves: (rows, unknowns)
        self.free = None        # the unknowns that read a rate, and so change with how fast that one changes
        self.seen = None        # how much each rate that is read changes with the way of each unknown
        self.leads = None       # how much the way of each unknown changes with how far each rate is off
        self.carries = None     # how much each rate changes with how far the rate of each quantity is off
        # How the unknowns and the rates change with how fast the rates change, how that changes with them
        # in turn, and both ways at once.
        self.reads = self.bends = self.both = None
        self.feeds = None       # how much each quantity moves with each rate, where the point is made consistent
        self.rough = None       # what rounding leaves of each quantity whose rate is read, where it was looked at
        self.noise = None       # how much the ways and the rates change with how far each second difference is off
        # How the unknowns that read a rate move with the rates, and what follows from that; how a move of
        # each unknown shifts the rates. The last two for each depth.
        self.moves = self.follow = self.shifts = None
        self.wholes = None      # for each rate, the first one of its vector; None where each stands alone
        self.allowed = None     # how far the rates that were found last may be off
        self.depth = 0          # 1 where how fast the rates change is worked out too

    def asked(self, due):
        """Whether to work the rates out after the sample at hand of the controllers ``due``.

        Where that failed time after time, it is tried again only now and then.
        """
        held = self.refused.setdefault(tuple(due), [0, 0])
        if held[0] > 1:
            held[1] += 1
            if held[1] < 2 ** min(held[0], 6):
                return False
        held[1] = 0
        return True

    def answered(self, due, found):
        held = self.refused[tuple(due)]
        held[0] = 0 if found else held[0] + 1

    def same(self, one, other):
        """Whether two answers for one sample are the same, but for what ``rates`` leaves."""
        return bool(np.all(np.abs(one - other) <= self.allowed))

    def rates(self, evaluate, x, rates, base_of, step, integrated, lower, upper, accuracy=None, at=0.0):
        """(the rates of the quantities ``base_of``, the unknowns with them), from the point ``x``; None where they are not found.

        ``rates`` are those the last step left, where the search begins, and ``step`` is the time step of the run,
        and ``at`` the time of the sample.
        Where the equations read a rate, the point moves with it. What the integrated States store stays.
        """
        size = len(x) + len(rates)
        close = closeness(accuracy)
        if close is None or size > LARGEST or not (np.all(np.isfinite(rates)) and np.all(np.isfinite(x))):
            return None
        given = evaluate, x, rates, base_of, step, integrated
        self.since = min(max(at - self.at, 0.0), step)
        fresh = self.inverse is None or len(self.inverse) != size
        while True:
            if fresh and not self._look(*given):
                self.inverse = None
                return None
            for depth in range(self.depth, 2):
                found = self._solved(*given, lower, upper, close, depth)
                if found is not None:
                    self.depth, self.at = depth, at
                    return found
            if fresh:
                return None
            fresh = True

    def _of_vectors(self, allowed, largest, sources, led, step):
        """``allowed`` for the parts of vectors: one that is next to nothing beside the others of its vector, as the
        roll of a vehicle that is the same on both sides, is found where it is off by the rounding of the whole
        vector, as far as that moves no unknown and no other rate by more than these may be off."""
        floor = np.maximum(allowed, _OF_VECTOR * _whole(largest, self.wholes)
                           + _ROUNDED * _whole(sources, self.wholes) / step)
        if not np.any(floor > allowed):
            return allowed
        with np.errstate(divide="ignore", invalid="ignore"):
            most = np.min(np.where(self.leads > 0.0, led[:, None] / self.leads, np.inf), axis=0, initial=np.inf)
            others = np.where(self.carries > 0.0, floor[:, None] / self.carries, np.inf)
        np.fill_diagonal(others, np.inf)
        return np.maximum(allowed, np.minimum(floor, np.minimum(most, np.min(others, axis=0, initial=np.inf))))

    def reached(self, t, x, step):
        """Where a backward Euler step from ``x`` about ends, where that was sampled at ``t``; else None."""
        if self.found != t or len(self.way) != len(x):
            return None
        return x + step * (self.way + step * self.bend)

    def leaves(self, moved, x, allowed=None):
        """Whether unknowns at ``x`` that ``moved`` by so little leave the rates, but for a part of what ``rates`` leaves."""
        allowed = self.allowed if allowed is None else allowed
        return bool(np.all(np.abs(moved) <= _STILL * np.maximum(np.abs(x), 1.0))
                    and np.all(np.abs(self.shifts[self.depth] @ moved) <= _PART * allowed))

    def _look(self, evaluate, x, rates, base_of, step, integrated):
        """Find how the equations change with the way of each unknown and with each rate."""
        n, m = len(x), len(rates)
        base = evaluate(x, 0.0, rates)
        if base is None or len(base[0]) != n:
            return False
        places, sources = _places(base, integrated), base[2][base_of]
        rough = self._rough(evaluate, x, rates, base_of, step, integrated, base)
        if rough is None:
            return False
        changes = np.zeros((n + m, n + m))
        reads, bends = np.zeros((n + m, m)), np.zeros((n + m, n + m))
        at = np.concatenate([x, rates])
        for j in range(n + m):
            moved = at.copy()
            moved[j] += SHIFT * max(abs(at[j]), 1.0)
            found = evaluate(moved[:n], 0.0, moved[n:])
            if found is None:
                return False
            by = moved[j] - at[j]
            if j < n:
                changes[:n, j] = (_places(found, integrated) - places) / by
                changes[n:, j] = -(found[2][base_of] - sources) / by
                bends[:n, j] = np.where(integrated, (np.asarray(found[0], dtype=float) - base[0]) / by, 0.0)
            else:
                changes[:n, j] = np.where(integrated, -(np.asarray(found[0], dtype=float) - base[0]) / by, 0.0)
                reads[:n, j - n] = -(_places(found, integrated) - places) / by
                reads[n:, j - n] = (found[2][base_of] - sources) / by
        changes[n:, n:] = np.eye(m)
        if not (np.all(np.isfinite(changes)) and np.all(np.isfinite(reads))):
            return False
        direct = reads[:n]
        try:
            inverse = np.linalg.inv(changes)
            self.settle = np.linalg.inv(changes[:n, :n])
            # A quantity moves with a rate where it reads it, and where an unknown that it reads does.
            self.feeds = reads[n:] - changes[n:, :n] @ (self.settle @ direct)
            reads, bends = inverse @ reads, inverse @ bends
            both = np.linalg.inv(np.eye(n + m) - reads @ bends[n:])
            # The unknowns that read a rate move with it, and with them how fast everything changes.
            self.moves = self.settle @ direct
            self.shifts, self.follow = [], []
            for through in (bends[:, :n], both @ bends[:, :n]):
                self.shifts.append(through[n:])
                through = through @ self.moves
                self.follow.append(through @ np.linalg.inv(np.eye(m) - through[n:]))
            second = np.abs(self.moves) @ _uneven(rates, sources, step)
        except np.linalg.LinAlgError:
            return False
        if not (np.all(np.isfinite(inverse)) and np.all(np.isfinite(both)) and np.all(np.isfinite(self.follow))):
            return False
        rows = np.flatnonzero(integrated)
        unit = [(row, np.flatnonzero(changes[row, :n])) for row in rows]
        unit = [(row, at[0]) for row, at in unit if len(at) == 1 and abs(changes[row, at[0]] - 1.0) < 1.0e-6]
        self.own = np.array([row for row, _ in unit], dtype=int), np.array([at for _, at in unit], dtype=int)
        self.free = second > 1.0e-9 * np.maximum(np.abs(x), 1.0) / step
        self.inverse, self.seen, self.leads = inverse, np.abs(changes[n:, :n]), np.abs(inverse[:n, n:])
        self.carries = np.abs(inverse[n:, n:])
        self.reads, self.bends, self.both = reads, bends, both
        self.noise = np.abs(both @ reads @ inverse[n:, n:])
        self.way, self.bend, self.turn = np.zeros(n), np.zeros(n), None
        self.rough = rough
        return True

    def _rough(self, evaluate, x, rates, base_of, step, integrated, base):
        """What rounding leaves of each quantity whose rate is read, from ``base``, the model at the point; None
        where it cannot be evaluated.

        The points lie as the looks of ``_solved`` do, along the rates of the integrated States, and reach about
        as far as its farthest: so near that a quantity which changes smoothly shows next to nothing in its third
        differences, and far enough apart that one carried on a large number shows how that is rounded.
        """
        sources = base[2][base_of]
        way = np.where(integrated, np.asarray(base[0], dtype=float), 0.0)
        if not np.all(np.isfinite(way)):
            return None
        fast = float(np.max(np.abs(way) / np.maximum(np.abs(x), 1.0), initial=0.0))
        reach = _NEAR * (min(step, 1.0 / fast) if fast > 0.0 else step)
        shown = _uneven(rates, sources, step)
        near = []
        # Not the point itself: a value may jump just after it.
        for k in range(1, _NEAR_POINTS + 1):
            found = evaluate(x + k * reach * way, k * reach, rates + k * reach * shown)
            if found is None:
                return None
            near.append(found[2][base_of])
        near = np.array(near, dtype=float)
        third = np.abs(near[3:] - 3.0 * near[2:-1] + 3.0 * near[1:-2] - near[:-3])
        rough = np.max(third, axis=0) / np.sqrt(20.0)
        if not np.all(np.isfinite(rough)):
            return None
        # A bend or a jump of the quantity between the points shows in the third differences too, and is no
        # rounding: a pressure whose valve opens a little further on was taken to be rounded to a thousandth,
        # and rates were held to be found that were 2e-3 off. What is carried on a large number moves in whole
        # steps of what that number is rounded to, and only by few of them: no more than half such a step
        # counts, and nothing where the quantity moves by steps as fine as its own size has.
        return np.minimum(rough, 0.5 * _steps(np.diff(near, axis=0)))

    def _solved(self, evaluate, x, rates, base_of, step, integrated, lower, upper, close, depth):
        n = len(x)
        x = x.copy()
        start = allowed = None
        way, r = self.way + self.since * self.bend, np.array(rates, dtype=float)
        # How fast the way and the rates change, where that is worked out too.
        bend, turn = self.bend.copy(), self.turn
        rows, unknowns = self.own
        largest = np.abs(r)
        first, second = _WEIGHTS[depth]
        ahead = AHEAD[depth]
        for number in range(_ROUNDS):
            if depth and number == _FEW:
                close = min(_NEARLY * close, CLOSE)
            elif depth and number == _ROUNDS - 1:
                close = CLOSE
            here = evaluate(x, 0.0, r)
            if here is None or len(here[0]) != n:
                return None
            goes = np.asarray(here[0], dtype=float)
            if start is None:
                # The point is consistent with the rates it was made with.
                start = _places(here, integrated)
            elif self.free.any():
                off = self.settle @ (start - _places(here, integrated))
                if not np.all(np.isfinite(off)):
                    return None
                if np.any(off) and not (number and self.leaves(off, x, allowed)):
                    x = np.clip(x + off, lower, upper)
                    here = evaluate(x, 0.0, r)
                    if here is None:
                        return None
                    goes = np.asarray(here[0], dtype=float)
            way[unknowns] = goes[rows]
            if not np.all(np.isfinite(way)):
                return None
            fast = float(np.max(np.abs(way) / np.maximum(np.abs(x), 1.0), initial=0.0))
            whole = min(step, 1.0 / fast) if fast > 0.0 else step
            reach = ahead * whole
            sign = 1.0 if number % 2 == 0 else -1.0
            shown = _uneven(r, here[2][base_of], step)
            if depth:
                if turn is None:
                    turn = shown
                shown = 0.1 * _uneven(turn, r, step)
            looks = [here]
            for by in reach * np.arange(1, len(first)):
                point = x + by * way + 0.5 * by * by * bend
                if np.any((point < lower) | (point > upper)):
                    return None
                moved = by * turn + 0.5 * by * by * sign * shown if depth else by * sign * shown
                found = evaluate(point, by, r + moved)
                if found is None:
                    return None
                looks.append(found)
            # From the point itself, so that rounding is of the changes.
            places = np.array([_places(found, integrated) for found in looks])
            sources = np.array([found[2] for found in looks], dtype=float)
            places, sources = places - places[0], (sources - sources[0])[:, base_of]
            sources_seen = sources[1:]
            by = self.inverse @ np.concatenate(
                [np.where(integrated, goes, 0.0) - first @ places / reach, first @ sources / reach - r])
            if depth:
                speeds = np.array([found[0] for found in looks], dtype=float) - goes
                bent = self.inverse @ np.concatenate(
                    [np.where(integrated, first @ speeds / reach, 0.0) - second @ places / reach ** 2,
                     second @ sources / reach ** 2 - turn])
                by = self.both @ (by + self.reads @ bent[n:])
                by += self.follow[1] @ by[n:]
                bent += self.bends @ by
                if not np.all(np.isfinite(bent)):
                    return None
                bend += bent[:n]
                turn = turn + bent[n:]
                steady = np.abs(bent[n:]) <= _SETTLED * np.maximum(np.abs(turn), np.abs(r) / step)
            else:
                by += self.follow[0] @ by[n:]
            if not np.all(np.isfinite(by)):
                return None
            if self.free.any():
                x = np.clip(x + self.moves @ by[n:], lower, upper)
            way += by[:n]
            r += by[n:]
            largest = np.maximum(largest, np.abs(r))
            size = np.maximum(np.abs(r), _BEFORE * largest)
            if depth:
                size = np.where(steady, np.maximum(size, np.abs(turn) * step), size)
            sources = np.abs(here[2][base_of])
            rounded = np.maximum(_ROUNDING * sources, _ROUGHER * self.rough)
            # What rounding leaves of a rate is not only that of its own quantity: the rounding of the other
            # quantities is in it too, through how the rates follow from them. A rate that is nothing but
            # that, as the roll of a vehicle that is the same on both sides, is found where rounding ends; one
            # that is small and stands alone is asked as closely as before.
            carried = self.carries @ rounded
            allowed = close * size + np.maximum(rounded, carried) / (_FARTHEST * whole)
            # An unknown may go as far in a step as its own size is rounded to.
            led = _ROUNDED * np.maximum(np.abs(x), 1.0) / step
            if depth:
                # Rounding of the second differences too, for a rate as far as that is nothing in a step.
                noise = self.noise @ (rounded / (AHEAD[1] * whole) ** 2)
                allowed += np.minimum(noise[n:], close * sources / step)
                led += noise[:n]
            if self.wholes is not None:
                allowed = self._of_vectors(allowed, largest, sources, led, step)
            off, scale = np.abs(by[:n]), np.maximum(np.abs(way), _FLOOR * np.abs(x) / step)
            off[self.free | (off <= close * scale + _ROUNDING * np.abs(x) / reach)] = 0.0
            # A quantity that is rounded by more than its size says gives its rate only to a look far enough for
            # it, or to the farthest one: nearer, its differences may be anything, the right rate among them. And
            # one that the last step moved shows nothing at all across looks that are too near.
            still = (rates != 0.0) & np.all(sources_seen == 0.0, axis=0)
            near = (not depth and ahead < _FARTHEST
                    and np.any(still | ((_ROUGHER * self.rough > _ROUNDING * sources)
                                        & ((_ROUNDED / _ROUNDING) * rounded / reach > close * size))))
            rounded = np.maximum(rounded, carried)
            if not near and np.all(np.abs(by[n:]) <= allowed) \
                    and np.all(off <= _LOOSER * close * scale + self.leads @ allowed + led) \
                    and np.all(self.seen @ off <= allowed):
                self.way, self.bend, self.turn = way, bend, turn
                self.allowed = allowed
                return r, x
            if depth:
                ahead = AHEAD[depth] * (_NEARER if number % 2 == 0 else 1.0)
            elif near or np.any((_ROUNDED / _ROUNDING) * rounded / reach > close * size):
                ahead = min(_FARTHER * ahead, _FARTHEST)
            else:
                ahead *= _NEARER
        return None


def _weights(count):
    """How the values at 0, 1, ... give the first and the second derivative at 0, through ``count`` points."""
    inverse = np.linalg.inv(np.vander(np.arange(count, dtype=float), increasing=True))
    return inverse[1], 2.0 * inverse[2]


_WEIGHTS = _weights(3), _weights(4)


def _steps(moves):
    """The step that each quantity is rounded to, where it moves in coarse ones; ``moves`` are its changes from
    point to point. The largest power of two that all of them are whole multiples of, or nothing where the
    largest of them is more than ``_COARSE`` such steps, as the changes of a number that is rounded to its
    own size are."""
    moves = np.abs(np.asarray(moves, dtype=float))
    mantissa, exponent = np.frexp(moves)
    whole = (mantissa * 2.0 ** 53).astype(np.int64)
    lowest = np.ldexp((whole & -whole).astype(float), exponent - 53)
    step = np.min(np.where(moves > 0.0, lowest, np.inf), axis=0)
    return np.where(np.isfinite(step) & (np.max(moves, axis=0) <= _COARSE * step), step, 0.0)


def _uneven(rates, quantities, step):
    """A second rate for each rate, no two alike: what a rate that is read would show, were it to matter."""
    share = 0.5 + 0.5 * np.modf(0.6180339887498949 * np.arange(1, len(rates) + 1))[0]
    return share * np.maximum(np.abs(rates), 1.0e-4 * np.abs(quantities) / step) / step


def _places(found, integrated):
    """The rows that say where the unknowns are: what the integrated States store, and the equations without a rate."""
    places = np.array(found[0], dtype=float)
    places[integrated] = found[1]
    return places
