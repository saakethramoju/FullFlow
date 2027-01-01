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

from fullflow.Engine.scipy_parts import lapack, sparse, is_sparse
from fullflow.Engine.newton import NewtonFailure, sparse_lu

_ROOT = math.sqrt(6.0)
# The coefficients are written out: a library of linear algebra rounds them otherwise on each processor.
# The times of the stages within a step, and the inverse of the method's matrix.
TIMES = np.array([(4.0 - _ROOT) / 10.0, (4.0 + _ROOT) / 10.0, 1.0])
INVERSE = np.array([
    [2.0 + _ROOT / 2.0, (29.0 * _ROOT - 36.0) / 30.0, (6.0 - 4.0 * _ROOT) / 15.0],
    [(-29.0 * _ROOT - 36.0) / 30.0, 2.0 - _ROOT / 2.0, (6.0 + 4.0 * _ROOT) / 15.0],
    [(8.0 * _ROOT - 3.0) / 3.0, (-8.0 * _ROOT - 3.0) / 3.0, 5.0]])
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
REAL = 3.637834252744496
PAIR = 2.6810828736277523 - 3.050430199247411j
# What the stages add up to in the estimate of a step's error, whose order is 3.
ESTIMATE = np.array([-13.0 - 7.0 * _ROOT, -13.0 + 7.0 * _ROOT, -1.0]) / 3.0
# The rates at the end of a step, from the stored changes of its stages.
END = INVERSE[2]
# Extrapolate an algebraic unknown from the three stages back to the start.
_START = np.array([(2.0 + 3.0 * _ROOT) / 6.0, (2.0 - 3.0 * _ROOT) / 6.0, 1.0 / 3.0])
# The weights of the rates at the stages in the change over the step.
WEIGHTS = np.array([(16.0 - _ROOT) / 36.0, (16.0 + _ROOT) / 36.0, 1.0 / 9.0])
# The third derivative of the curve through the start and the stages, from the changes at the stages.
_THIRD = np.array([20.0 + 30.0 * _ROOT, 20.0 - 30.0 * _ROOT, 20.0])
_EPSILON = 2.220446049250313e-16
# How much the rates at the stages, taken from the changes there, make of a change in one of them.
_SPREAD = float(np.max(np.sum(np.abs(INVERSE), axis=1)))
# How far the slope of that curve is off at each stage, against the fourth derivative of the
# way times the cube of the step: the interpolation error of a cubic, differentiated at its points.
_NODES = np.concatenate([[0.0], TIMES])
_SLOPE_ERROR = np.array([np.prod([TIMES[i] - node for node in _NODES if node != TIMES[i]]) for i in range(3)]) / 24.0
# Forward-difference step of the matrices, as a share of what an unknown is judged against.
_DIFFERENCE = 6.055454452393343e-06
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
# ``PAIR`` as two real numbers: its complex system is solved as a real one of twice the size.
PAIR_REAL, PAIR_IMAG = PAIR.real, PAIR.imag


# The step program takes the same steps as this code, and gives the same numbers to the last
# bit; see ``stepping.staged``. A product of NumPy's adds in an order of its own, with fused
# multiplies and adds, so the products here are written out in the order that code follows.
def _three(weights, rows):
    """``weights @ rows`` for a matrix of three columns, each sum taken from the left."""
    return (weights[:, :1] * rows[0] + weights[:, 1:2] * rows[1]) + weights[:, 2:] * rows[2]


def _one(weights, rows):
    """``weights @ rows`` for three weights, the sum taken from the left."""
    return (weights[0] * rows[0] + weights[1] * rows[1]) + weights[2] * rows[2]


def _dot(matrix, vector):
    """``matrix @ vector``, each sum taken from the left: by columns where there are few, else ``cumsum``."""
    count = matrix.shape[1]
    if count > _COLUMNS:
        return np.cumsum(matrix * vector, axis=1)[:, -1]
    found = matrix[:, 0] * vector[0]
    for j in range(1, count):
        found = found + matrix[:, j] * vector[j]
    return found


def _by(changes, matrix):
    """``changes @ matrix.T``, each sum taken from the left."""
    if is_sparse(matrix):
        return (matrix @ changes.T).T
    count = matrix.shape[1]
    if count > _COLUMNS:
        return np.cumsum(changes[:, None, :] * matrix[None, :, :], axis=2)[:, :, -1]
    found = changes[:, :1] * matrix[:, 0]
    for j in range(1, count):
        found = found + changes[:, j:j + 1] * matrix[:, j]
    return found


# Sums of up to this many terms are taken a column at a time: ``cumsum`` pays only for more.
_COLUMNS = 4


def _factored(routine, matrix):
    """The factors of ``matrix``, or None where it is singular."""
    factors, pivots, failed = routine(matrix)
    if failed or not np.all(np.isfinite(factors)):
        return None
    return factors, pivots


def _solved(routine, factors, right):
    if hasattr(factors, "solve"):
        return factors.solve(right)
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
        self.worn = None        # ``mass`` of matrices that Newton needed long with: the next step makes its own
        self.slopes = None      # d rows / d unknowns
        self.rated = None       # d rows / d rates that the model reads, where it reads any
        self.sourced = None     # d quantities / d rates: a quantity whose rate is read that reads a rate itself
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
        self.carried = math.inf     # the error of the integrated unknowns alone in the last attempt
        self._carried = (None, None)
        self.seed = None        # A finite move of flat algebraic columns, kept across retries.
        self._matrix_evaluations = 0

    # ---- The matrices ---------------------------------------------------------------------
    def _matrices(self, route, values, time, rows, stored, sources, integrated, against, rates, size):
        """Make the matrices at ``values`` by differences; False where the model cannot be evaluated around it.

        Each unknown is moved by a share of what it is judged ``against``: one that stays
        small is not moved by many times its size.
        """
        total, count = len(values), len(values) - len(rates)
        self._matrix_evaluations = total
        if total > LARGEST and hasattr(route, "stage_colors") and not len(rates):
            return self._sparse_matrices(route, values, time, rows, stored, integrated, against)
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
        sourced = np.zeros((total - count, total - count))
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
            sourced[:, j] = (found[2] - sources) / (moved[j] - rates[j])
            slopes[count + j, count + j] = -1.0
        if not (np.all(np.isfinite(mass)) and np.all(np.isfinite(slopes)) and np.all(np.isfinite(rated))
                and np.all(np.isfinite(sourced))):
            return False
        # An equation that is not integrated and reads only rates of quantities that the
        # integrated States give, as one that holds its unknown to such a rate: it follows
        # the rates, and sets none.
        through = _by(rated, slopes[count:, :count].T) if total > count else np.zeros((count, count))
        free = ~integrated[:count]
        most = np.max(np.abs(through), axis=1, initial=0.0)
        own = np.any(np.abs(through[:, free]) > 1.0e-9 * most[:, None], axis=1)
        self.follows = free & np.any(rated != 0.0, axis=1) & ~own
        self.mass, self.slopes, self.rated, self.sourced, self.fresh = mass, slopes, rated, sourced, True
        self.real = self.pair = self.whole = self.factored = self.contraction = None
        self.worn = None
        return True

    def _sparse_matrices(self, route, values, time, rows, stored, integrated, against):
        """The two stage matrices by groups of structurally independent columns."""
        colored = route.stage_colors()
        if colored is None:
            return False
        n = len(values)
        self._matrix_evaluations = 0
        lower, upper = route.bounds()
        row_index, col_index, mass_values, slope_values = [], [], [], []
        full_stored = np.zeros(n)
        full_stored[integrated] = stored
        for group, (indices, columns, places) in zip(colored.colors, colored._entries):
            h = _DIFFERENCE * against[group]
            h = np.where(values[group] + h > upper[group], -h, h)
            probe = values.copy()
            probe[group] += h
            found = route.evaluate(probe, time)
            self._matrix_evaluations += 1
            if found is None:
                probe[group] = values[group] - h
                if np.any(probe[group] < lower[group]) or np.any(probe[group] > upper[group]):
                    return False
                found = route.evaluate(probe, time)
                self._matrix_evaluations += 1
                if found is None:
                    return False
            h = probe[group] - values[group]
            moved = np.zeros(n)
            moved[integrated] = found[1]
            with np.errstate(divide="ignore", invalid="ignore"):
                slopes = (found[0][indices] - rows[indices]) / h[places]
                mass = (moved[indices] - full_stored[indices]) / h[places]
            if not np.all(np.isfinite(slopes)) or not np.all(np.isfinite(mass)):
                return False
            row_index.extend(indices)
            col_index.extend(columns)
            mass_values.extend(mass)
            slope_values.extend(slopes)
        shape = (n, n)
        self.mass = sparse.csc_matrix((mass_values, (row_index, col_index)), shape=shape)
        self.slopes = sparse.csc_matrix((slope_values, (row_index, col_index)), shape=shape)
        self.mass.eliminate_zeros()
        self.slopes.eliminate_zeros()
        self.rated = np.zeros((n, 0))
        self.sourced = np.zeros((0, 0))
        self.follows = np.zeros(n, dtype=bool)
        self.fresh = True
        self.real = self.pair = self.whole = self.factored = self.contraction = None
        self.worn = None
        return True

    def _factor(self, size, integrated):
        """Factor the two systems of a step of ``size``; False where one of them is singular."""
        if is_sparse(self.slopes):
            slopes = self.slopes.multiply(np.where(integrated, size, 1.0)[:, None]).tocsc()
            self.real = self.pair = self.factored = self.whole = None
            try:
                self.real = sparse_lu(REAL * self.mass - slopes)
                self.pair = sparse_lu(PAIR * self.mass - slopes)
            except NewtonFailure:
                self.real = self.pair = None
                return False
            self.factored = size
            return True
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
            # A quantity that reads a rate holds it against that change too.
            mass[count:, count:] = -self.sourced / size
        self.real = self.pair = self.factored = self.whole = None
        real = _factored(lapack.dgetrf, REAL * mass - slopes)
        if real is None:
            return False
        total = len(slopes)
        if total <= _FEW:
            # A small model: the system of the three stages is solved as one.
            whole = _factored(lapack.dgetrf, np.kron(INVERSE, mass) - np.kron(np.eye(3), slopes))
            if whole is None:
                return False
            self.real, self.whole, self.factored = real, whole, size
            return True
        # The complex system, as a real one of twice its size: its real parts, then the others.
        near = PAIR_REAL * mass - slopes
        across = PAIR_IMAG * mass
        pair = _factored(lapack.dgetrf, np.block([[near, -across], [across, near]]))
        if pair is None:
            return False
        self.real, self.pair, self.factored = real, pair, size
        return True

    def wear(self):
        """Newton needed long with these matrices: the next step makes its own."""
        self.mass, self.worn = None, self.mass

    def again(self):
        """The step that was just solved is tried with another end: the matrices that solved it serve again."""
        if self.worn is not None:
            self.mass, self.worn = self.worn, None

    def turned(self):
        """A command changed where the last step ended: the rates that step ended with are not those there."""
        self.begun = None

    # ---- One step ---------------------------------------------------------------------------
    @staticmethod
    def _line(total, count, size, rates):
        """Stages where no curve leads on: the unknowns where the step starts, and the quantities
        whose rates are read on the line of those rates.

        From nothing, those quantities would have no slope at the stages, and the model would
        read rates of nothing at the first evaluations: where it depends on them as an engine on
        the acceleration of its vehicle, Newton's matrices made at the rates it does read lead
        it the wrong way.
        """
        stages = np.zeros((3, total))
        if total > count:
            stages[:, count:] = np.outer(TIMES, size * rates)
        return stages

    def _guess(self, values, now, size, count, rates):
        """Where the stages start from: on the curve through the stages of the last step, carried on."""
        last = self.last
        if last is None or last[0] != now or last[1].shape != values.shape or not np.array_equal(last[1], values):
            return self._line(len(values), count, size, rates)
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
        guess = _three(self._carried[1], last[3])
        return guess if np.all(np.isfinite(guess)) else self._line(len(values), count, size, rates)

    def goes_on(self, route, now):
        """Whether the route holds the point that the last step taken ended at, as that step left it."""
        begun = self.begun
        if begun is None or begun[0] != now or self.arrived != now:
            return False
        x = route.unknowns()
        values = np.concatenate([x, route.sources()]) if route.rated() else np.array(x, dtype=float)
        return begun[1].shape == values.shape and bool(np.array_equal(begun[1], values))

    def _flat(self, integrated):
        """Algebraic columns that hardly change any row and hold no stored quantity."""
        norms = np.max(np.abs(self.slopes), axis=0)
        return ((np.max(np.abs(self.mass), axis=0) == 0.0)
                & ~integrated & (norms < _DIFFERENCE * np.max(norms)))

    def can_seed(self, route, now):
        return (self.fresh and self.arrived != now and not route.rated()
                and self.seed is None and not is_sparse(self.mass)
                and np.any(self._flat(route.integrated())))

    def attempt(self, route, now, size, against, accuracy, close, enough, fed=False, seed=False):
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
            if self.seed is not None:
                self.mass = None
                self.seed = None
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
            seed = seed or self.seed is not None
            self.seed = None
            made = self._matrices(route, values, now, rows, begun[5], begun[6], integrated, against, rates, size)
            evaluations += self._matrix_evaluations
            if not made:
                route.worked(evaluations, 0, 0)
                return None
            matrices += 1
        guess = None
        if self.seed is not None and jumped:
            guess, flat = self.seed
        elif seed and not extra and jumped:
            # An algebraic unknown can start where its effect is of second or higher order.
            # A shorter step cannot mend that matrix. Try a finite move of such columns,
            # never of the quantities the model integrates.
            flat = self._flat(integrated)
            if np.any(flat):
                lower, upper = route.bounds()
                point = values.copy()
                shift = 2.0 * np.maximum(1.0, np.abs(values[flat]))
                point[flat] = np.clip(values[flat] + shift, lower[flat], upper[flat])
                fixed = flat & (point == values)
                point[fixed] = np.maximum(lower[fixed], values[fixed] - 2.0 * np.maximum(1.0, np.abs(values[fixed])))
                flat &= point != values
                found = route.evaluate(point, now, None) if np.any(flat) else None
                evaluations += int(np.any(flat))
                if found is not None:
                    made = self._matrices(route, point, now, found[0].copy(), found[1], found[2],
                                          integrated, against, rates, size)
                    evaluations += total
                    if made:
                        matrices += 1
                        guess = point - values
                        self.seed = (guess, flat)
            if guess is None:
                route.worked(evaluations, matrices, 0)
                return None
        if (self.real is None or self.factored != size) and not self._factor(size, integrated):
            route.worked(evaluations, matrices, 0)
            return None
        lower, upper = route.bounds()
        stages = self._guess(values, now, size, count, rates)
        if guess is not None:
            stages[:] = guess
        if np.any(x + stages[:, :count] < lower) or np.any(x + stages[:, :count] > upper):
            # The curve of the last step leads past a bound: the stages start where the step does.
            stages = self._line(total, count, size, rates)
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
            slopes = _three(INVERSE, stages[:, count:]) / size if extra else None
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
            right = right - _three(INVERSE, change)
            if self.whole is not None:
                move = _solved(lapack.dgetrs, self.whole, right.ravel()).reshape(3, total)
            else:
                split = _three(SPLIT_BACK, right)
                first = _solved(lapack.dgetrs, self.real, split[0])
                if is_sparse(self.mass):
                    # The complex system as it is: a real one of twice the size only fills in more.
                    others = self.pair.solve(split[1] + 1j * split[2])
                    others = np.concatenate([others.real, others.imag])
                else:
                    others = _solved(lapack.dgetrs, self.pair, np.concatenate([split[1], split[2]]))
                move = _three(SPLIT, (first, others[:total], others[total:]))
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
            if extra:
                # What rounding leaves in the rates that the stages give, and in what reads them,
                # is as close as Newton can come: a rate is a difference over the step.
                reach = np.maximum(reach, self._rounding(values + stages + move, size, integrated, count) / (accuracy * close))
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
        change[:, integrated] += _by(move, self.mass[integrated])
        # The error of the step, from a second answer of lower order that the same stages give.
        right = np.zeros(total)
        if guess is not None:
            # A singular algebraic guess is not a rate at the start of the solved curve.
            point = x.copy()
            point[flat] += (_START @ stages[:, :count])[flat]
            if np.any(point < lower) or np.any(point > upper):
                return None
            found = route.evaluate(point, now, None)
            route.counted(1)
            if found is None:
                return None
            rows = found[0]
        right[integrated] = size * rows[integrated] + _one(ESTIMATE, change[:, integrated])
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
            lower_slopes = -_one(ESTIMATE, stages[:, count:]) / size
            reads = _dot(self.rated, lower_slopes - rates)
            reads[integrated[:count]] *= size
            reads[~integrated[:count] if fed else self.follows] = 0.0
            right[:count] += reads
        apart = np.abs(_solved(lapack.dgetrs, self.real, right))
        if extra:
            apart = np.maximum(apart, self._slopes_off(stages[:, count:], size, now, integrated, count))
        end = values + stages[2]
        scale = accuracy * np.maximum(against, np.abs(end))
        if extra:
            # An error that rounding leaves in the rates of the stages is none of the step's.
            scale = np.maximum(scale, self._rounding(values + stages, size, integrated, count))
        error = float(np.max(apart[:count] / scale[:count]))
        # The same for what is integrated, which alone is carried on from the end of the step.
        carried = integrated[:count]
        self.carried = float(np.max(apart[:count][carried] / scale[:count][carried], initial=0.0))
        if not math.isfinite(error):
            error = math.inf
        self.taken = (size, stages, change)
        if extra:
            return (end[:count], before + change[2, integrated], error, iterations, rate,
                    _one(INVERSE[2], stages[:, count:]) / size, end[count:])
        return end, before + change[2, integrated], error, iterations, rate, None, None

    def _rounding(self, values, size, integrated, count):
        """How far rounding takes each unknown at the stages, through the rates of quantities that the model reads."""
        sizes = np.max(np.abs(values[:, count:]), axis=0)
        rates = _EPSILON * _SPREAD * sizes / size
        # A quantity that reads a rate is off by what that is off, and its own rate by that over the step.
        off = _dot(np.abs(self.sourced), rates)
        rates = rates + _SPREAD * off / size
        found = np.zeros(values.shape[1])
        found[count:] = _dot(np.abs(self.sourced), rates)
        reads = _dot(np.abs(self.rated), rates)
        found[:count] = np.where(integrated[:count], size * reads, 0.0)
        return found

    def _slopes_off(self, changes, size, now, integrated, count):
        """How far the unknowns at the end are off for the rates that the model reads; nothing where it cannot be told.

        The rate of a quantity at a stage is the slope of the curve through its stages, which
        is off by the fourth derivative of its way times the cube of the step. The order of
        the step falls by one for each rate of a rate that is read through it, and the
        estimate of order 3 does not see it: a part that follows ``sin(200 t)`` there is far
        outside the accuracy that the steps say they keep. The fourth derivative is taken
        from the third derivatives of this step and the last.
        """
        last = self.last
        nothing = np.zeros(len(integrated))
        if last is None or last[0] != now or last[3].shape != (3, len(integrated)) or self.arrived != now:
            return nothing
        third = _one(_THIRD, changes) / size ** 3
        before = _one(_THIRD, last[3][:, count:]) / last[2] ** 3
        fourth = (third - before) / (0.5 * (size + last[2]))
        off = np.outer(_SLOPE_ERROR, fourth) * size ** 3
        if self.sourced is not None and np.any(self.sourced):
            # A quantity that reads a rate is off by what that rate is off, and its slope by
            # that over the step.
            off = off + _three(INVERSE, _by(off, self.sourced)) / size
        rows = _by(off, self.rated)
        found = nothing.copy()
        found[:count] = np.where(integrated[:count], size * _one(WEIGHTS, rows), rows[2])
        return np.abs(_solved(lapack.dgetrs, self.real, found))

    def inside(self, share, count, integrated):
        """The point at ``share`` of the step that the last attempt solved, on the curve through its stages.

        (unknowns, stored values, the rates of the quantities whose rates are read, those
        quantities), as ``attempt`` gives them for the end of the step, where ``share`` is 1:
        the curve of each number goes through its start and its three stages. ``count`` is
        the number of unknowns and ``integrated`` says which of them are integrated States.
        """
        size, stages, change = self.taken
        _, values, _, before = self.begun[:4]
        weights, slopes = np.empty(3), np.empty(3)
        for k in range(3):
            # The curve that is 1 at stage ``k`` and 0 at the start and at the other stages, and its slope.
            others = [m for m in range(3) if m != k]
            scale = TIMES[k] * (TIMES[k] - TIMES[others[0]]) * (TIMES[k] - TIMES[others[1]])
            first, second = share - TIMES[others[0]], share - TIMES[others[1]]
            weights[k] = share * first * second / scale
            slopes[k] = (first * second + share * second + share * first) / scale
        stored = before + _one(weights, change[:, :count][:, integrated])
        if stages.shape[1] > count:
            return (values[:count] + _one(weights, stages[:, :count]), stored,
                    _one(slopes, stages[:, count:]) / size, values[count:] + _one(weights, stages[:, count:]))
        return values + _one(weights, stages), stored, None, None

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
        rows[integrated] = _one(END, change[:, integrated]) / size
        self.last = (end, values, size, stages)
        self.arrived = end
        self.seed = None
        self.begun = (end, values, rows, route.amounts(), False, None, None)
        self.fresh = False
