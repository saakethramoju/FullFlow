"""Steps of a chosen accuracy taken by stages.

``Stages`` takes a step with the three stages of the Radau IIA method of order 5 (Hairer
and Wanner, *Solving Ordinary Differential Equations II*): the equations are met at three
times inside the step at once, and the last of them is the end of the step. For the same
error it needs far fewer evaluations of the model than backward Euler substeps whose
answers are combined. A route gives it the model at a point:

- ``unknowns()``: the unknowns at the accepted point the route holds;
- ``amounts()``: the values of the integrated States there;
- ``rated()``: how many rates of change the model reads of quantities that are not
  integrated; ``sources()`` and ``rates()``: those quantities and their rates at the point;
- ``evaluate(x, t, rates)``: (rows, stored, quantities) at the unknowns ``x`` and the time
  ``t`` with those ``rates`` given, where the row of an integrated State is its rate of
  change itself; None where the model cannot be evaluated;
- ``integrated()``: which rows are those of integrated States;
- ``bounds()``: the lowest and the highest value each unknown may take;
- ``worked(evaluations, matrices, iterations)``: what a step took, for the statistics.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.linalg.lapack import dgetrf, dgetrs, zgetrf, zgetrs

_ROOT = math.sqrt(6.0)
# The times of the stages within a step, and the inverse of the method's matrix.
TIMES = np.array([(4.0 - _ROOT) / 10.0, (4.0 + _ROOT) / 10.0, 1.0])
INVERSE = np.linalg.inv(np.array([
    [(88.0 - 7.0 * _ROOT) / 360.0, (296.0 - 169.0 * _ROOT) / 1800.0, (-2.0 + 3.0 * _ROOT) / 225.0],
    [(296.0 + 169.0 * _ROOT) / 1800.0, (88.0 + 7.0 * _ROOT) / 360.0, (-2.0 - 3.0 * _ROOT) / 225.0],
    [(16.0 - _ROOT) / 36.0, (16.0 + _ROOT) / 36.0, 1.0 / 9.0]]))
# ``SPLIT_BACK @ INVERSE @ SPLIT`` is one number, ``REAL``, beside a block of two that stands
# for the complex number ``PAIR``: the three stages are solved as one system of the size of
# the model and one complex system of that size, in place of one of three times the size.
SPLIT = np.array([
    [0.09443876248897524, -0.14125529502095421, 0.03002919410514742],
    [0.25021312296533332, 0.20412935229379994, -0.38294211275726192],
    [1.0, 1.0, 0.0]])
SPLIT_BACK = np.array([
    [4.17871859155190428, 0.32768282076106237, 0.52337644549944951],
    [-4.17871859155190428, -0.32768282076106237, 0.47662355450055044],
    [0.50287263494578682, -2.57192694985560522, 0.59603920482822492]])
REAL = 3.0 + 3.0 ** (2.0 / 3.0) - 3.0 ** (1.0 / 3.0)
PAIR = 3.0 + 0.5 * (3.0 ** (1.0 / 3.0) - 3.0 ** (2.0 / 3.0)) - 0.5j * (3.0 ** (5.0 / 6.0) + 3.0 ** (7.0 / 6.0))
# What the stages add up to in the estimate of a step's error, whose order is 3.
ESTIMATE = np.array([-13.0 - 7.0 * _ROOT, -13.0 + 7.0 * _ROOT, -1.0]) / 3.0
# The rates at the end of a step, from the stored changes of its stages.
END = INVERSE[2]
# Forward-difference step of the matrices, as a share of what an unknown is judged against.
_DIFFERENCE = 2.220446049250313e-16 ** (1.0 / 3.0)
# The largest model whose steps are taken by stages: its matrices are kept whole.
LARGEST = 200
# A move of the stages below this share of how close they have to be is not looked at further.
_NOTHING = 1.0e-3
# Newton iterations of one step at the most, and where each leaves less than ``_FAST`` of the last.
ITERATIONS = 6
_LONGEST = 12
_FAST = 0.3
# Newton that leaves more than this of the last move is not taken to close in.
_SLOW = 0.8
# A quantity whose rate is read is judged against the largest it has been, and not less than this.
_SMALL = 1.0e-3
_NONE = np.zeros(0)
# How far past a bound a move may have led, against the size of its unknown, and be rounding.
_ROUNDING = 1.0e-12
# The most unknowns of a model whose three stages are solved as one system.
_FEW = 8


def _factored(routine, matrix):
    """The factors of ``matrix``, or None where it is singular."""
    factors, pivots, failed = routine(matrix)
    if failed or not np.all(np.isfinite(factors)):
        return None
    return factors, pivots


def _solved(routine, factors, right):
    return routine(factors[0], factors[1], right)[0]


class Stages:
    """The matrices of a model and its last step, for the steps that follow.

    Where the model reads the rate of change of a quantity that is not integrated, the
    quantity at each stage joins the unknowns of the step, and its rate at a stage is the
    slope there of the curve through the three stages: the same slope the method gives the
    integrated States. The model is then evaluated with that rate given.
    """

    def __init__(self):
        self.mass = None        # d stored / d unknowns, a row of zeros where an equation integrates nothing
        self.slopes = None      # d rows / d unknowns
        self.rated = None       # d rows / d rates that the model reads, where it reads any
        self.follows = None     # the equations that follow rates and set none; see ``_matrices``
        self.real = self.pair = self.whole = None
        self.factored = None    # the step the two systems are factored for
        self.fresh = False      # whether the matrices were made where the step under way starts
        self.contraction = None     # how fast Newton closed in at the last step, with the matrices at hand
        self.opening = None     # how fast Newton went apart in the attempt that it did not solve
        self.arrived = None     # the time the last step taken ended at
        self.begun = None       # (time, values, rows, stored, evaluated, ..): the point the step under way starts from
        self.last = None        # (time, values, step, stages): the last step taken, to start the next from
        self.heights = None     # the largest size each quantity whose rate is read has had
        self._carried = (None, None)

    # ---- The matrices ---------------------------------------------------------------------
    def _matrices(self, route, values, time, rows, stored, sources, integrated, against, rates, size):
        """Make the matrices at ``values`` by differences; False where the model cannot be evaluated around it.

        Each unknown is moved by a share of what it is judged ``against``: one that stays
        small is not moved by many times its size.
        """
        total, count = len(values), len(values) - len(rates)
        x = values[:count]
        lower, upper = route.bounds()
        mass, slopes = np.zeros((total, total)), np.zeros((total, total))
        probe = np.array(x, dtype=float)
        given = rates if len(rates) else None
        for j in range(count):
            step = _DIFFERENCE * against[j]
            if x[j] + step > upper[j]:
                step = -step
            probe[j] = x[j] + step
            found = route.evaluate(probe, time, given)
            if found is None:
                # A point the model cannot be evaluated at, as past the end of a table: the other way.
                probe[j] = x[j] - step
                found = route.evaluate(probe, time, given) if probe[j] >= lower[j] else None
                if found is None:
                    return False
            step = probe[j] - x[j]
            slopes[:count, j] = (found[0] - rows[:count]) / step
            mass[integrated, j] = (found[1] - stored) / step
            if total > count:
                slopes[count:, j] = (found[2] - sources) / step
            probe[j] = x[j]
        rated = np.zeros((count, total - count))
        for j in range(total - count):
            # The size of a rate: its own, or that of its quantity over the step.
            step = _DIFFERENCE * max(abs(rates[j]), against[count + j] / size)
            moved = np.array(rates, dtype=float)
            moved[j] += step
            found = route.evaluate(x, time, moved)
            if found is None:
                moved[j] = rates[j] - step
                found = route.evaluate(x, time, moved)
                if found is None:
                    return False
            rated[:, j] = (found[0] - rows[:count]) / (moved[j] - rates[j])
            slopes[count + j, count + j] = -1.0
        if not (np.all(np.isfinite(mass)) and np.all(np.isfinite(slopes)) and np.all(np.isfinite(rated))):
            return False
        # An equation that is not integrated and reads only rates of quantities that the
        # integrated States give, as one that holds its unknown to such a rate: it follows
        # the rates, and sets none.
        through = rated @ slopes[count:, :count]
        free = ~integrated[:count]
        most = np.max(np.abs(through), axis=1, initial=0.0)
        own = np.any(np.abs(through[:, free]) > 1.0e-9 * most[:, None], axis=1)
        self.follows = free & np.any(rated != 0.0, axis=1) & ~own
        self.mass, self.slopes, self.rated, self.fresh = mass, slopes, rated, True
        self.real = self.pair = self.whole = self.factored = self.contraction = None
        return True

    def _factor(self, size, integrated):
        """Factor the two systems of a step of ``size``; False where one of them is singular."""
        slopes = self.slopes.copy()
        slopes[integrated] *= size
        mass = self.mass
        count = self.rated.shape[0]
        if self.rated.shape[1]:
            # A rate is the change of its quantity over the step: an equation that is not
            # integrated holds it against that.
            mass = mass.copy()
            block = -self.rated
            block[~integrated[:count]] /= size
            mass[:count, count:] = block
        self.real = self.pair = self.factored = self.whole = None
        real = _factored(dgetrf, REAL * mass - slopes)
        if real is None:
            return False
        total = len(slopes)
        if total <= _FEW:
            # A small model: the system of the three stages is inverted once, whole.
            try:
                whole = np.linalg.inv(np.kron(INVERSE, mass) - np.kron(np.eye(3), slopes))
            except np.linalg.LinAlgError:
                return False
            if not np.all(np.isfinite(whole)):
                return False
            self.real, self.whole, self.factored = real, whole, size
            return True
        pair = _factored(zgetrf, PAIR * mass - slopes)
        if pair is None:
            return False
        self.real, self.pair, self.factored = real, pair, size
        return True

    # ---- One step ---------------------------------------------------------------------------
    def _guess(self, values, now, size):
        """Where the stages start from: on the curve through the stages of the last step, carried on."""
        last = self.last
        if last is None or last[0] != now or last[1].shape != values.shape or not np.array_equal(last[1], values):
            return np.zeros((3, len(values)))
        ratio = size / last[2]
        if self._carried[0] != ratio:
            # The curve is through the start of the last step, where it is nothing, and its stages.
            weights = np.empty((3, 3))
            for i in range(3):
                at = 1.0 + TIMES[i] * ratio
                for k in range(3):
                    weight = at / TIMES[k]
                    for m in range(3):
                        if m != k:
                            weight *= (at - TIMES[m]) / (TIMES[k] - TIMES[m])
                    weights[i, k] = weight
            weights[:, 2] -= 1.0
            self._carried = (ratio, weights)
        guess = self._carried[1] @ last[3]
        return guess if np.all(np.isfinite(guess)) else np.zeros((3, len(values)))

    def attempt(self, route, now, size, against, accuracy, close, enough, fed=False):
        """One step of ``size`` from the accepted point the route holds, at the time ``now``.

        A change of each unknown is measured in ``accuracy`` of what the unknown is judged
        ``against``, and ``close`` is how far the stages may be from solved in that
        measure, ``enough`` how far where they come no closer. ``fed`` says that a rate feeds
        back into its own quantity; see the estimate below. Returns (unknowns at the end, stored values at the end, error in that
        measure, iterations, how fast they closed in, rates at the end, their quantities
        at the end), or None where Newton did not solve the stages. The route is left
        wherever the evaluations took it.
        """
        x = route.unknowns()
        count = len(x)
        extra = route.rated()
        total = count + extra
        integrated = np.zeros(total, dtype=bool)
        integrated[:count] = route.integrated()
        evaluations = matrices = 0
        route.ready(extra > 0)
        if extra:
            sources, rates = route.sources(), route.rates()
            if self.heights is None or len(self.heights) != extra:
                self.heights = np.abs(sources)
            height = np.maximum(self.heights, np.abs(sources))
            against = np.concatenate([against, np.maximum(height, _SMALL * np.maximum(height, 1.0))])
            values = np.concatenate([x, sources])
        else:
            rates, values = _NONE, np.array(x, dtype=float)
        begun = self.begun
        if begun is None or begun[0] != now or begun[1].shape != values.shape or not np.array_equal(begun[1], values):
            # Not the point that the last step left, as after a command that changed there.
            begun, self.fresh, self.arrived = None, False, None
        jumped = self.arrived != now
        if begun is None or (self.mass is None and not begun[4]):
            # The rates where the step starts; those the last step ended with do where no matrix is made.
            before = route.amounts()
            found = route.evaluate(x, now, rates if extra else None)
            evaluations += 1
            if found is None or not np.all(np.isfinite(found[0])):
                route.worked(evaluations, 0, 0)
                return None
            rows = np.zeros(total)
            rows[:count] = found[0]
            begun = self.begun = (now, values, rows, before, True, found[1], found[2])
        rows, before = begun[2], begun[3]
        if self.mass is None or self.mass.shape != (total, total):
            made = self._matrices(route, values, now, rows, begun[5], begun[6], integrated, against, rates, size)
            evaluations += total
            if not made:
                route.worked(evaluations, 0, 0)
                return None
            matrices += 1
        if (self.real is None or self.factored != size) and not self._factor(size, integrated):
            route.worked(evaluations, matrices, 0)
            return None
        lower, upper = route.bounds()
        stages = self._guess(values, now, size)
        if np.any(x + stages[:, :count] < lower) or np.any(x + stages[:, :count] > upper):
            # The curve of the last step leads past a bound: the stages start where the step does.
            stages = np.zeros((3, total))
        times = now + TIMES * size
        change = np.zeros((3, total))
        past = 0.0
        bounded = bool(np.isfinite(lower).any() or np.isfinite(upper).any())
        known = self.contraction
        self.opening = None
        norm_before = rate = move = move_before = None
        solved = False
        iterations = 0
        for iteration in range(_LONGEST):
            iterations = iteration + 1
            right = np.empty((3, total))
            slopes = (INVERSE @ stages[:, count:]) / size if extra else None
            for i in range(3):
                found = route.evaluate(x + stages[i, :count], times[i], slopes[i] if extra else None)
                evaluations += found is not None
                if found is None:
                    route.worked(evaluations, matrices, iterations)
                    return None
                right[i, :count] = found[0]
                if extra:
                    right[i, count:] = found[2] - values[count:] - stages[i, count:]
                change[i, integrated] = found[1] - before
            # What each stage's equations leave: the rates over the step against the stored change.
            right[:, integrated] *= size
            right -= INVERSE @ change
            if self.whole is not None:
                move = (self.whole @ right.ravel()).reshape(3, total)
            else:
                split = SPLIT_BACK @ right
                first = _solved(dgetrs, self.real, split[0])
                others = _solved(zgetrs, self.pair, split[1] + 1j * split[2])
                move = SPLIT @ np.array([first, others.real, others.imag])
            # An unknown is judged against the size it comes to in the step, as one that starts
            # from nothing is. A value that is not a number, in the rows or in what is stored,
            # shows here.
            reach = np.maximum(against, np.max(np.abs(values + stages + move), axis=0))
            # A move that leads an unknown past a bound ends at the bound. How far it was cut
            # counts against the step where it is more than what rounding leaves.
            if bounded:
                inside = np.clip(x + stages[:, :count] + move[:, :count], lower, upper) - x - stages[:, :count]
                past = float(np.max(np.abs(move[:, :count] - inside) / reach[:count]))
                move[:, :count] = inside
            norm = float(np.max(np.abs(move) / (accuracy * reach)))
            if not math.isfinite(norm) or not math.isfinite(past):
                break
            if norm == 0.0:
                solved = True
                break
            if norm_before is None:
                stages = stages + move
                # One iteration is enough only where the same matrices closed in fast at the
                # step before. A small move alone says nothing: matrices made across a jump
                # of a rate make every move small.
                if known is not None and known / (1.0 - known) * norm < close:
                    solved = True
                    break
                norm_before, move_before = norm, move
                continue
            rate = norm / norm_before
            if rate < 1.0 and (norm < _NOTHING * close or rate / (1.0 - rate) * norm < close):
                stages = stages + move
                solved = True
                break
            # From a start that no step left, Newton may go on for longer where it closes in
            # fast: a first move can be large there, as where a value jumps, and no shorter
            # step makes it smaller.
            most = _LONGEST if jumped and rate < _FAST else ITERATIONS
            # Whether it will not get there at this rate. The first two moves say little of
            # the rate where the stages start from nothing: an unknown that follows a rate
            # takes a second move as large as its first, and closes in after it.
            late = rate ** (most - iterations) / (1.0 - rate) * norm > close if rate < 1.0 else True
            if rate >= 1.0 or iterations > most or (late and (iterations > 2 or rate >= 0.5)):
                # Newton does not get as close as asked. Where it is within ``enough`` and
                # still closes in, or its moves go to and fro as what the evaluations of the
                # model leave does, the stages are as they can be. Moves that repeat are of
                # matrices that do not fit the model.
                repeats = float(np.max(np.abs(move - move_before) / (accuracy * reach))) < 0.5 * norm
                solved = norm < enough and norm_before < enough and (rate <= _SLOW or not repeats)
                if solved:
                    # They stay where the last move left them.
                    move = np.zeros_like(move)
                rate = None
                break
            stages = stages + move
            norm_before, move_before = norm, move
        route.worked(evaluations, matrices, iterations)
        if solved and past > _ROUNDING:
            # The stages rest on a bound, which their equations would have them pass.
            solved = False
        if not solved:
            self.opening = None if norm_before is None or not norm_before > 0.0 else norm / norm_before
            return None
        if rate is not None:
            self.contraction = min(max(rate, 1.0e-2), 0.5)
        # The stored values where the stages ended: the last evaluation was one move before them.
        change[:, integrated] += (move @ self.mass.T)[:, integrated]
        # The error of the step, from a second answer of lower order that the same stages give.
        right = np.zeros(total)
        right[integrated] = size * rows[integrated] + ESTIMATE @ change[:, integrated]
        lower_slopes = None
        if extra:
            # That answer has its own slopes for the quantities whose rates the model reads.
            # An equation that is not integrated and reads a rate says how far the start is
            # from the curve that the rates settle on. That counts where the equation sets
            # the rate of its own unknown, which then comes to that curve in its own time.
            # It does not where the equation only follows rates, whose unknown is as the
            # start was given; nor where a rate feeds back into its own quantity, where no
            # step is short enough to follow the way there. The first point of a run is off
            # the curve in both.
            lower_slopes = -(ESTIMATE @ stages[:, count:]) / size
            reads = self.rated @ (lower_slopes - rates)
            reads[integrated[:count]] *= size
            reads[~integrated[:count] if fed else self.follows] = 0.0
            right[:count] += reads
        apart = _solved(dgetrs, self.real, right)
        end = values + stages[2]
        scale = accuracy * np.maximum(against, np.abs(end))
        error = float(np.max(np.abs(apart[:count]) / scale[:count]))
        if not math.isfinite(error):
            error = math.inf
        self.taken = (size, stages, change)
        if extra:
            return (end[:count], before + change[2, integrated], error, iterations, rate,
                    (INVERSE[2] @ stages[:, count:]) / size, end[count:])
        return end, before + change[2, integrated], error, iterations, rate, None, None

    def accepted(self, route, end):
        """The step that ``attempt`` worked out was taken, and the route holds its end at the time ``end``.

        The next step starts on the curve through its stages, and from the rates they end with.
        """
        size, stages, change = self.taken
        x = np.array(route.unknowns(), dtype=float)
        count, total = len(x), stages.shape[1]
        integrated = np.zeros(total, dtype=bool)
        integrated[:count] = route.integrated()
        if total > count:
            sources = route.sources()
            self.heights = np.maximum(self.heights, np.abs(sources))
            values = np.concatenate([x, sources])
        else:
            values = x
        rows = np.zeros(total)
        rows[integrated] = (END @ change[:, integrated]) / size
        self.last = (end, values, size, stages)
        self.arrived = end
        self.begun = (end, values, rows, route.amounts(), False, None, None)
        self.fresh = False
