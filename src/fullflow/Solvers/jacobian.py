"""Verified finite-difference Jacobian coloring for generic nonlinear systems."""

from __future__ import annotations

import numpy as np

from fullflow.Engine.newton import DENSE_LIMIT
from fullflow.Engine.scipy_parts import differences


# A matrix is made from groups in place of the way it was made before where that takes at most
# one evaluation for this many.
SAVING = 8
# Rows of one matrix that may be asked what they are (``structure_holds``) before the groups are given up.
DOUBTED = 16
# How many times what a row was seen to end apart by, at one point, it may move by and still count as left alone.
NOISE = 100.0


def probe_count(unknowns):
    """How many mixed steps ``structure_holds`` takes: in one of them any two unknowns go opposite ways."""
    return max(2, (unknowns - 1).bit_length()) + 1


def _directions(unknowns, uneven=False):
    """The mixed steps of ``structure_holds``: +1 or -1 for each unknown, and any two differ in one of them.

    With ``uneven``, each unknown also goes a part of its step of its own, between a half
    and the whole. Two unknowns that a row reads the sum of then show as well: with even
    steps they cancel wherever they go opposite ways, and two whose numbers have no bit in
    common do so in every step but the last.
    """
    indices = np.arange(unknowns, dtype=np.intp)
    found = [np.where((indices >> probe) & 1, 1.0, -1.0) for probe in range(probe_count(unknowns) - 1)]
    random = np.random.default_rng(17)
    found.append(random.choice((-1.0, 1.0), unknowns))
    if uneven:
        part = random.uniform(0.5, 1.0, unknowns)
        found = [direction * part for direction in found]
    return found


def _inside(x, delta, lower, upper):
    """``delta`` with a step that would pass a bound taken the other way, or not at all where that passes one too."""
    if lower is None:
        return delta
    out = (x + delta < lower) | (x + delta > upper)
    delta = np.where(out, -delta, delta)
    delta[(x + delta < lower) | (x + delta > upper)] = 0.0
    return delta


def rounding(jac, x, f, noise=None):
    """What may be left in each row though nothing it reads has moved.

    A few of the last digits of the parts that it adds up, and ``NOISE`` times its
    ``noise``: how far the row ended from ``f`` when it was worked out at ``x`` again. A
    row that components settled by passes are part of ends elsewhere after other
    evaluations, by far less than the tolerance they are settled to. That is no entry.
    """
    parts = np.asarray(abs(jac) @ np.maximum(np.abs(x), 1.0), dtype=float).ravel()
    left = 16.0 * np.finfo(float).eps * np.maximum(parts, np.abs(f))
    return left if noise is None else left + NOISE * noise


def usual_step(x):
    """The step of each unknown along which a structure is checked: that of central differences."""
    return np.finfo(float).eps ** (1.0 / 3.0) * np.maximum(np.abs(x), 1.0)


def structure_holds(jac, x, f, evaluate, step, lower=None, upper=None, pattern=None, noise=None):
    """Whether ``jac`` gives what the rows do along mixed steps of all unknowns at once.

    Any two unknowns go opposite ways in one of the steps, so an entry that the
    structure leaves out shows. An unknown stays where a step would take it past a bound.
    Without ``pattern`` the rows are judged together, by their norm.

    With ``pattern``, the entries a row can have, each row is judged by itself, so that a
    row of small numbers counts beside one of large ones. A row with a kink at ``x``, as a
    flow that turns about, fails this though nothing is left out: such a row is asked what
    it is. It must stay as it is (``rounding``, with its ``noise``) while the unknowns outside
    its entries move: all of them along each of the mixed steps, so that two of them that the
    row reads the difference of show too, and those that are entries of another such row one
    by one. Its entries are then what differences of one unknown at a time give there too.
    """
    directions = _directions(len(x), uneven=pattern is not None)
    floor = 1e-13 * max(1.0, float(np.linalg.norm(f)))
    sizes = abs(jac) if pattern is not None else None
    doubted = set()
    for direction in directions:
        delta = step * direction
        if lower is not None:
            moved = x + delta
            delta[(moved < lower) | (moved > upper)] = 0.0
        actual = evaluate(x + delta) - f
        expected = jac @ delta
        if pattern is None:
            error = float(np.linalg.norm(actual - expected))
            reference = max(float(np.linalg.norm(actual)), float(np.linalg.norm(expected)))
            if not np.isfinite(error) or error > 1e-3 * reference + floor:
                return False
            continue
        # A thousandth of what the row changes by, and what rounding leaves of the parts it adds up.
        allowed = (1e-3 * np.maximum(np.abs(actual), np.abs(expected)) + 1e-9 * (sizes @ np.abs(delta))
                   + 1e-13 * np.maximum(np.abs(f), 1.0))
        doubted.update(np.flatnonzero(~(np.abs(actual - expected) <= allowed)).tolist())
        if len(doubted) > DOUBTED:
            return False
    if not doubted:
        return True
    rows = np.array(sorted(doubted), dtype=np.intp)
    held = pattern[rows].any(axis=0)
    left = rounding(jac, x, f, noise)

    def stay(delta, rows):
        change = np.asarray(evaluate(x + _inside(x, delta, lower, upper)), dtype=float)[rows] - f[rows]
        return bool(np.all(np.abs(change) <= left[rows]))

    for direction in directions:
        if not stay(np.where(held, 0.0, step * direction), rows):
            return False
    for column in np.flatnonzero(held):
        others = rows[~pattern[rows, column]]
        if len(others):
            delta = np.zeros(len(x))
            delta[column] = step[column]
            if not stay(delta, others):
                return False
    return True


class JacobianStructure:
    """Validated numerical sparsity learned from full finite differences.

    With ``exact``, an entry is left out only where it is zero, or where it is what a
    row that ends apart at one point leaves (``observe``): a matrix that ``dense_by_groups``
    makes then has the numbers of the dense one, to the last digit but for such a row.
    Without it, an entry far below the largest of its column is left out too, as for
    the matrices that ``build`` makes.
    """

    def __init__(self, exact=False):
        self.exact = exact
        self.groups = ()
        self.supports = ()
        self.shape = None
        self._sparsity = None
        self.dense_builds = 0
        self.colored_builds = 0
        self.rejections = 0

    def observe(self, jac, noise=None, step=None):
        """Learns the groups from a matrix of differences of one unknown at a time.

        ``noise`` is how far each row ended apart when it was worked out at one point again,
        and ``step`` the step of each unknown that the differences were taken with. What a
        row that does so leaves in a matrix comes out as an entry in every column: one that
        is no more than ``NOISE`` times that over its step is none.
        """
        rows, columns = jac.shape
        if self.exact:
            support = jac != 0
            if noise is not None and step is not None and np.any(noise):
                loud = np.flatnonzero(noise)
                support[loud] &= np.abs(jac[loud]) * step[None, :] > NOISE * noise[loud, None]
        else:
            magnitude = np.max(np.abs(jac), axis=0)
            support = np.abs(jac) > (np.maximum(magnitude, 1e-15) * 1e-9)[None, :]
        groups = []
        occupied = []
        # Columns can share a perturbation only when their residual supports
        # do not overlap.
        for column in sorted(range(columns), key=lambda j: -int(np.count_nonzero(support[:, j]))):
            col_support = support[:, column]
            for group, used in zip(groups, occupied):
                if not np.any(used & col_support):
                    group.append(column)
                    used |= col_support
                    break
            else:
                groups.append([column])
                occupied.append(col_support.copy())
        probes = max(2, (columns - 1).bit_length()) + 1
        if not np.any(support) or len(groups) * 2 + probes >= columns * 2:
            self.groups, self.supports = (), ()
        else:
            self.groups = tuple(np.asarray(group, dtype=np.intp) for group in groups)
            self.supports = tuple(np.flatnonzero(support[:, column]) for column in range(columns))
        self.shape = jac.shape
        self._sparsity = None

    def _probes(self, unknowns):
        return probe_count(unknowns)

    def _holds(self, jac, x, f, evaluate, step, lower=None, upper=None, pattern=None, noise=None):
        return structure_holds(jac, x, f, evaluate, step, lower, upper, pattern, noise)

    def dense_by_groups(self, evaluate, x, method, bounds=None, rel_step=None, f=None):
        """The matrix that differences of one unknown at a time give, from the groups; None where they are not known.

        The steps are those of SciPy's dense differences, kept within ``bounds`` as it keeps
        them, and so is the arithmetic: an entry is the same number as there wherever the
        learned structure holds. The matrix is checked as ``build`` checks its own, but for a
        row with a kink (``structure_holds``), and a check that fails discards the groups:
        the caller then takes the dense differences. ``f`` is the rows at ``x`` where they
        are known.
        """
        x = np.asarray(x, dtype=float)
        if not self.groups or self.shape is None or self.shape[1] != len(x):
            return None
        # Only for a large model, and where it saves most of the evaluations: a smaller matrix
        # is made as it always was. The general solver settles the components by passes, which
        # end a last digit elsewhere after other evaluations, so that its answers move by that.
        if len(x) <= DENSE_LIMIT:
            return None
        multiplier = 2 if method == "3-point" else 1
        if SAVING * (multiplier * len(self.groups) + self._probes(len(x)) + 2) > multiplier * len(x):
            return None
        f = np.atleast_1d(np.asarray(evaluate(x) if f is None else f, dtype=float))
        if self.shape[0] != len(f):
            return None
        if self._sparsity is None:
            pattern = np.zeros(self.shape, dtype=bool)
            group_of = np.zeros(len(x), dtype=np.intp)
            for number, group in enumerate(self.groups):
                group_of[group] = number
            for column, rows in enumerate(self.supports):
                pattern[rows, column] = True
            self._sparsity = (pattern, group_of)
        lower, upper = (np.full(len(x), -np.inf), np.full(len(x), np.inf)) if bounds is None else (
            np.broadcast_to(np.asarray(bound, dtype=float), x.shape) for bound in bounds)
        step = np.finfo(float).eps ** (1.0 / (3 if method == "3-point" else 2)) * np.maximum(np.abs(x), 1.0)
        pattern, group_of = self._sparsity
        if method == "3-point":
            # Within a step of a bound the differences are taken to one side, from three values
            # of a row: rounding then leaves something in every row. Such an unknown is moved
            # by itself, and all its rows are kept, as the dense matrix has them.
            alone = np.flatnonzero((x - lower < 2.0 * step) | (upper - x < 2.0 * step))
            if len(alone):
                if SAVING * (2 * (len(self.groups) + len(alone)) + self._probes(len(x)) + 2) > 2 * len(x):
                    return None
                pattern, group_of = pattern.copy(), group_of.copy()
                pattern[:, alone] = True
                group_of[alone] = len(self.groups) + np.arange(len(alone))

        apart = []

        def watched(point):
            # What each row changes by while unknowns that are no entries of it are moved.
            rows = np.asarray(evaluate(point), dtype=float)
            away = ~pattern[:, point != x].any(axis=1)
            apart.append((away, rows[away] - f[away]))
            return rows

        def made(rel_step):
            return differences.approx_derivative(
                watched, x, method=method, rel_step=rel_step, f0=f, bounds=(lower, upper),
                sparsity=(pattern, group_of)).toarray()

        jac = made(rel_step)
        # The check is of the structure: it is made with a matrix of steps of the usual size, also
        # where the matrix is asked for with steps so small that its entries are rough, and along
        # the steps of central differences, which what a row ends apart by is small against.
        usual = jac if rel_step is None else made(None)
        if not (np.all(np.isfinite(jac)) and np.all(np.isfinite(usual))):
            # A row that cannot be worked out at one of the points: the dense matrix says where.
            self.rejections += 1
            self.groups = ()
            return None
        # How far each row ends from where it was, at the same point, after these evaluations.
        noise = np.abs(np.asarray(evaluate(x), dtype=float) - f)
        left = rounding(usual, x, f, noise)
        # A row with no entry among the unknowns that were moved stays as it is: one that does
        # not has an entry that the structure does not know.
        if (not all(bool(np.all(np.abs(change) <= left[away])) for away, change in apart)
                or not self._holds(usual, x, f, evaluate, usual_step(x), lower, upper, pattern, noise)):
            self.rejections += 1
            self.groups = ()
            return None
        self.colored_builds += 1
        return jac

    def build(self, current_y, current_f, evaluate, eps, method):
        if not self.groups or self.shape != (len(current_f), len(current_y)):
            return None
        multiplier = 2 if method == "3-point" else 1
        if multiplier * len(self.groups) + self._probes(len(current_y)) >= multiplier * len(current_y):
            return None
        jac = np.zeros(self.shape)
        step = eps * np.maximum(np.abs(current_y), 1.0)
        for group in self.groups:
            positive = current_y.copy()
            positive[group] += step[group]
            plus = evaluate(positive)
            if method == "3-point":
                negative = current_y.copy()
                negative[group] -= step[group]
                difference = (plus - evaluate(negative)) * 0.5
            else:
                difference = plus - current_f
            for column in group:
                rows = self.supports[column]
                jac[rows, column] = difference[rows] / step[column]
        # Verify the learned structure with independent mixed perturbations.
        # A failed check discards coloring and requests a dense Jacobian.
        if not self._holds(jac, current_y, current_f, evaluate, step):
            self.rejections += 1
            self.groups = ()
            return None
        self.colored_builds += 1
        return jac
