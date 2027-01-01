"""Runs of plain transient steps as one compiled loop.

The compiler reads ``run``, ``attempt`` and ``settle`` once, into one program
for every model: what the loop knows of a model it reads from its ``plan``
when it runs, and the model's rows and step entries are called by name; see
``Engine.compiler.kernel``. The loop takes the same decisions as ``Lane``
and ``newton_solve``, step for step, and stops where those would hand a step
to the general solver.

The end of this file says what a plan holds for the code. The code is kept
with the package as it was read, so that no model waits for it to be read;
``Engine.compiler.kernel.write()`` writes it out again after a change here.
"""

from __future__ import annotations

import math


from fullflow.Engine.compiler import drivers

from .stages import _FAST, _FEW, ITERATIONS as _ITERATIONS, _LONGEST, _NOTHING, _ROUNDING, _SLOW
from .stages import _SLOPE_ERROR, _SPREAD, _THIRD, ESTIMATE, INVERSE, PAIR_IMAG, PAIR_REAL, REAL, SPLIT, SPLIT_BACK
from .stages import TIMES, WEIGHTS

# Why a run of compiled steps stopped.
FULL, STOPPED, ENTRY, NEWTON = 1, 2, 3, 4

# Line search step fractions of ``newton_solve``.
_ALPHAS = (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625)

# Positions in the ``model`` numbers: whether a matrix exists, its step, its age,
# the time its row scales were fitted at (NaN when they were not fitted this step).
HAS, DT, AGE, SCALE_TIME = 0, 1, 2, 3
# Positions in the ``counts`` numbers.
RESIDUALS, BUILDS = 0, 1
# Positions in the input ``flags`` numbers.
HAS_PRIOR, HAS_LAST, HAS_LAST_DT, HAS_LAST_TIME, CONTROLS, HAS_OLDER, RECOVERY, FULL_HISTORY = range(8)
# Positions in the ``trial`` numbers of one step attempt.
# ``T_OVER`` is the time the step's rates are measured over when that is not the step; else 0.
# ``T_FINE`` is not zero where the ``fine`` numbers say how far each unknown may still move.
# ``T_SHORTER`` is what the difference step of a matrix is shortened by; 0 for not at all.
(T_NEW, T_DT, T_RTOL, T_MODE, T_STATUS, T_CALLS, T_BUILDS, T_ITERATIONS, T_WHY, T_OVER, T_FIRST,
 T_FINE, T_SHORTER) = range(13)
# Where an attempt starts: the accepted point, a prediction from the last steps, or ``guess``.
FROM_POINT, FROM_PREDICTION, FROM_GUESS = 0.0, 1.0, 2.0
# As in ``Engine.newton``.
CLOSER = 0.01
# How an attempt or a consistency solve ended.
SOLVED, ENTRY_STOPPED, NEWTON_FAILED = 0.0, 1.0, 2.0
# Why Newton failed: no matrix could be made, a point needs Python, the step was not finite,
# the residual did not fall with a matrix made at the point, or the iterations ran out.
NO_MATRIX, NEEDS_PYTHON, BAD_STEP, NO_DESCENT, NOT_CONVERGED = 1.0, 2.0, 3.0, 4.0, 5.0
# Positions in the ``settle`` numbers of one consistency solve.
S_RTOL, S_STATUS, S_CALLS, S_BUILDS, S_ERROR, S_ITERATED, S_WHY = range(7)
# Forward-difference step of ``ColoredJacobian``.
_DIFFERENCE = 6.055454452393343e-06
# ``carried._STEP``: the change of an unknown that asks its equation, as a part of its size.
_ASK_STEP = 6.055454452393343e-06


# The largest number of unknowns the loop adds products of in the order NumPy adds them; see ``_sum``.
LARGEST = 248


class Plan:
    """What the compiled loop is told of a model: ``FIELDS`` names what the code reads of it."""

    _holds_no_states = True


def _resolution(a, b):
    return 64.0 * 2.220446049250313e-16 * max(1.0, abs(a), abs(b))


# The status of rows at a point that Python has to evaluate, as on a side of a test that is left
# to Python: ``emit.ERRORS["python"]``. Any other status but zero is an error Python would raise there.
_PYTHON = 8


def _asked_for_python():
    """Note that rows were asked for at a point that Python has to evaluate."""
    scalars = drivers.buffer("scalars")
    scalars[1] = 1.0


def _residual(plan, x, r):
    """Rows at ``x`` into ``r``; False when Python must evaluate the point."""
    point = drivers.buffer("x")
    for j in drivers.passes(plan.n):
        point[j] = x[j]
    status = drivers.call(plan.plain)
    out = drivers.buffer("out")
    for i in drivers.passes(plan.m):
        r[i] = out[i]
    if status == _PYTHON:
        _asked_for_python()
    return status == 0


def _matrix(plan, x, r, upper, shorter, jac, probe, r_probe, tally):
    """d rows / d x at ``x``, whose rows are ``r``, by differences of the rows.

    ``shorter`` is what the difference step is shortened by; see ``TransientStepSolve.shorter``.
    """
    if plan.color_count > 0:
        return _colored(plan, x, r, upper, shorter, jac, probe, r_probe, tally)
    n, m = plan.n, plan.m
    for j in drivers.passes(n):
        probe[j] = x[j]
    for j in drivers.passes(n):
        # The step of ``ColoredJacobian``, turned around at an upper bound.
        h = _DIFFERENCE * shorter * max(abs(x[j]), 1.0)
        if x[j] + h > upper[j]:
            h = -h
        probe[j] = x[j] + h
        h = probe[j] - x[j]
        fine = _residual(plan, probe, r_probe)
        tally[0] += 1.0
        if not fine:
            # A point the model cannot be evaluated at, as past the end of a table: the other way.
            probe[j] = x[j] - h
            h = probe[j] - x[j]
            if not _residual(plan, probe, r_probe):
                return False
            tally[0] += 1.0
        for i in drivers.passes(m):
            value = (r_probe[i] - r[i]) / h
            if not math.isfinite(value):
                return False
            jac[i, j] = value
        probe[j] = x[j]
    return True


def _colored(plan, x, r, upper, shorter, jac, probe, r_probe, tally):
    """``ColoredJacobian.build`` for ``_matrix``: one evaluation for each group of unknowns that share no row.

    Each entry is the one that a difference of its unknown alone gives, where the pattern holds
    every row that an unknown reaches.
    """
    n, m = plan.n, plan.m
    if not plan.blocks:
        for i in drivers.passes(m):
            for j in drivers.passes(n):
                jac[i, j] = 0.0
    for color in drivers.passes(plan.color_count):
        for j in drivers.passes(n):
            probe[j] = x[j]
        for index in drivers.span(plan.color_starts[color], plan.color_starts[color + 1]):
            j = plan.color_columns[index]
            h = _DIFFERENCE * shorter * max(abs(x[j]), 1.0)
            if x[j] + h > upper[j]:
                h = -h
            probe[j] = x[j] + h
        fine = _residual(plan, probe, r_probe)
        tally[0] += 1.0
        if not fine or not _finite(plan, r_probe):
            # A point the model cannot be evaluated at, as past the end of a table: the other way.
            for index in drivers.span(plan.color_starts[color], plan.color_starts[color + 1]):
                j = plan.color_columns[index]
                probe[j] = x[j] - (probe[j] - x[j])
            if not _residual(plan, probe, r_probe):
                return False
            tally[0] += 1.0
            if not _finite(plan, r_probe):
                return False
        for index in drivers.span(plan.color_starts[color], plan.color_starts[color + 1]):
            j = plan.color_columns[index]
            # The step as floating point represents it.
            h = probe[j] - x[j]
            if plan.blocks:
                for e in drivers.span(plan.column_starts[j], plan.column_starts[j + 1]):
                    i = plan.entry_rows[e]
                    jac[0, e] = (r_probe[i] - r[i]) / h
            else:
                for i in drivers.passes(m):
                    if plan.pattern[i, j] != 0.0:
                        jac[i, j] = (r_probe[i] - r[i]) / h
    return True


def _median(plan, values, valid):
    """``np.median`` of ``values[valid]``; 1.0 when none is valid."""
    m = plan.m
    chosen = drivers.zeros(m)
    count = 0
    for i in drivers.passes(m):
        if valid[i] != 0.0:
            # Insertion keeps ``chosen[:count]`` sorted.
            position = count
            while position > 0 and chosen[position - 1] > values[i]:
                chosen[position] = chosen[position - 1]
                position -= 1
            chosen[position] = values[i]
            count += 1
    if count == 0:
        return 1.0
    half = count // 2
    if count % 2 == 1:
        return chosen[half]
    return (chosen[half - 1] + chosen[half]) / 2.0


def _size(plan, index, x):
    """What the row of an integrated State that is an unknown itself is measured against at ``x``, where its rate
    counts as what moves it over the step."""
    now = x[plan.integrated_columns[index]]
    before = drivers.buffer("previous")[plan.integrated_previous[index]]
    return max(max(abs(now), abs(before)), max(abs(now - before), 1.0))


def _columns(plan, x, column):
    """What each unknown is measured against in the matrix: such a State as its row is, which says later at what
    size the row was when the matrix was made."""
    for j in drivers.passes(plan.n):
        column[j] = max(abs(x[j]), 1.0)
    for index in drivers.passes(plan.integrated_count):
        column[plan.integrated_columns[index]] = _size(plan, index, x)


def _level(plan, x, column, scaled, levelled):
    """The rows at ``x`` against the sizes that the matrix was made with. A State that grows fast changes the size
    of its own row, and Newton's steps would follow that size, and not the State."""
    for i in drivers.passes(plan.m):
        levelled[i] = scaled[i]
    for index in drivers.passes(plan.integrated_count):
        i = plan.integrated_rows[index]
        levelled[i] = scaled[i] * (_size(plan, index, x) / column[plan.integrated_columns[index]])


def _changed(plan, x, scaled, trial, trial_scaled, column, change):
    """What the rows did from ``x`` to ``trial``, against the sizes that the matrix was made with."""
    for i in drivers.passes(plan.m):
        change[i] = trial_scaled[i] - scaled[i]
    for index in drivers.passes(plan.integrated_count):
        i = plan.integrated_rows[index]
        made = column[plan.integrated_columns[index]]
        change[i] = trial_scaled[i] * (_size(plan, index, trial) / made) - scaled[i] * (_size(plan, index, x) / made)


def _build(plan, x, jac, mask, use_scale, matrix, lu, piv, column, row, raw):
    """``JacobianModel.from_jacobian`` in place; False when the matrix is not finite."""
    if plan.blocks:
        return _parts_build(plan, x, jac, mask, use_scale, matrix, lu, piv, column, row, raw)
    n, m = plan.n, plan.m
    _columns(plan, x, column)
    if not use_scale:
        sizes = drivers.zeros(m)
        valid = drivers.zeros(m)
        for i in drivers.passes(m):
            size = drivers.zero()
            for j in drivers.passes(n):
                entry = abs(jac[i, j] * column[j])
                # As np.max: a NaN entry gives a NaN size.
                if entry != entry or entry > size:
                    size = entry
            sizes[i] = size
            if mask[i] != 0.0 and math.isfinite(size) and size >= 1.0e-10:
                valid[i] = 1.0
        typical = _median(plan, sizes, valid)
        largest = min(1.0e12, max(1.0e-10, typical * 1000.0))
        for i in drivers.passes(m):
            row[i] = min(max(sizes[i], 1.0e-10), largest) if valid[i] != 0.0 else 1.0
    finite = True
    for i in drivers.passes(m):
        for j in drivers.passes(n):
            raw[i, j] = jac[i, j]
            value = jac[i, j] * column[j] / row[i]
            matrix[i, j] = value
            lu[j, i] = value
            if not math.isfinite(value):
                finite = False
    if not finite:
        return False
    drivers.lu_factor(lu, piv)
    return True


def _step(plan, x, lu, piv, column, scaled, dx):
    """``JacobianModel.step`` from ``x``: dx = -solve(scaled) * column scales."""
    rhs = drivers.zeros(plan.m)
    _level(plan, x, column, scaled, rhs)
    if plan.blocks:
        return _parts_step(plan, lu, piv, column, rhs, dx)
    drivers.lu_solve(lu, piv, rhs)
    finite = True
    for j in drivers.passes(plan.n):
        dx[j] = -rhs[j] * column[j]
        if not math.isfinite(dx[j]):
            finite = False
    return finite


def _eights(items, first, count):
    """The sum of ``count`` numbers from ``items[first]`` on, 8 to 128 of them, as NumPy adds such a run."""
    p0, p1, p2, p3 = items[first], items[first + 1], items[first + 2], items[first + 3]
    p4, p5, p6, p7 = items[first + 4], items[first + 5], items[first + 6], items[first + 7]
    whole = count - count % 8
    for block in drivers.span(1, whole // 8):
        at = first + 8 * block
        p0 = p0 + items[at]
        p1 = p1 + items[at + 1]
        p2 = p2 + items[at + 2]
        p3 = p3 + items[at + 3]
        p4 = p4 + items[at + 4]
        p5 = p5 + items[at + 5]
        p6 = p6 + items[at + 6]
        p7 = p7 + items[at + 7]
    total = ((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7))
    for index in drivers.span(first + whole, first + count):
        total = total + items[index]
    return total


def _sum(plan, items):
    """The sum of ``plan.n`` numbers, more than 64 and no more than ``LARGEST``, in the order NumPy adds them.

    NumPy adds a long run in halves, and each half of at most 128 in eight partial sums. A
    product of arrays in the Python solver is added so, and this code gives the same digits.
    """
    n = plan.n
    if n <= 128:
        return _eights(items, 0, n)
    half = n // 2
    half -= half % 8
    return _eights(items, 0, half) + _eights(items, half, n - half)


def _square(plan, s, products):
    """``np.dot(s, s)``."""
    n = plan.n
    if n <= 64:
        # Short vectors are added in their order.
        total = s[0] * s[0]
        for p in drivers.span(1, n):
            total = total + s[p] * s[p]
        return total
    for p in drivers.passes(n):
        products[p] = s[p] * s[p]
    return _sum(plan, products)


def _along(plan, matrix, row, s, products):
    """Row ``row`` of ``matrix @ s``."""
    n = plan.n
    if n <= 64:
        total = matrix[row, 0] * s[0]
        for p in drivers.span(1, n):
            total = total + matrix[row, p] * s[p]
        return total
    for p in drivers.passes(n):
        products[p] = matrix[row, p] * s[p]
    return _sum(plan, products)


# From this many unknowns the factors are changed with the matrix, which takes about n**2 operations, and not
# made anew, which takes n**3 / 3. A number below the diagonal above ``_GROWN`` says that the rows would have to
# be put in another order: then they are made anew.
_RANK_ONE, _GROWN = 24, 8.0


def _rank_one(plan, factors, pivots, left, right):
    """The factors of a matrix to which ``np.outer(left, right)`` was added, in place, as are both of these; False
    where the factors are to be made anew."""
    n = plan.n
    for i in drivers.passes(n):
        other = int(pivots[i])
        if other != i:
            kept = left[i]
            left[i] = left[other]
            left[other] = kept
    for i in drivers.passes(n):
        before = factors[i, i]
        mine, his = left[i], right[i]
        now = before + mine * his
        if before == 0.0 or not abs(now) * _GROWN > max(abs(before), abs(mine * his)):
            return False
        share = his / before
        factors[i, i] = now
        largest = drivers.zero()
        for k in drivers.span(i + 1, n):
            # Column i of the lower factor, and what is left to add below it.
            below = factors[i, k]
            changed = (below * before + left[k] * his) / now
            left[k] = (left[k] - mine * below) * (before / now)
            factors[i, k] = changed
            largest = max(largest, abs(changed))
        if not largest <= _GROWN:
            return False
        for j in drivers.span(i + 1, n):
            # Row i of the upper factor, and what is left to add to its right.
            beside = factors[j, i]
            factors[j, i] = beside + mine * right[j]
            right[j] = right[j] - share * beside
    return True


def _broyden(plan, dx, change, matrix, lu, piv, column):
    """``JacobianModel.broyden`` for a dense matrix; False leaves the model as it was."""
    if plan.blocks:
        return _parts_broyden(plan, dx, change, matrix, lu, piv, column)
    n = plan.n
    s = drivers.zeros(n)
    products = drivers.zeros(n)
    for j in drivers.passes(n):
        s[j] = dx[j] / column[j]
    ss = float(_square(plan, s, products))
    if not ss > 0.0:
        return False
    # matrix + np.outer(change - matrix @ s, s / ss), each number as NumPy works it out.
    product = drivers.zeros(n)
    for i in drivers.passes(n):
        product[i] = _along(plan, matrix, i, s, products)
    share = drivers.zeros(n)
    for j in drivers.passes(n):
        share[j] = s[j] / ss
    square = plan.tall
    updated = drivers.zeros((square, square))
    for i in drivers.passes(n):
        difference = change[i] - product[i]
        for j in drivers.passes(n):
            updated[i, j] = matrix[i, j] + difference * share[j]
    factors = drivers.zeros((square, square))
    pivots = drivers.zeros(n)
    finite = True
    for i in drivers.passes(n):
        pivots[i] = piv[i]
        product[i] = change[i] - product[i]
        for j in drivers.passes(n):
            factors[j, i] = lu[j, i]
            if not math.isfinite(updated[i, j]):
                finite = False
    if not finite:
        return False
    if n < _RANK_ONE or not _rank_one(plan, factors, pivots, product, share):
        for i in drivers.passes(n):
            for j in drivers.passes(n):
                factors[j, i] = updated[i, j]
        drivers.lu_factor(factors, pivots)
    for i in drivers.passes(n):
        for j in drivers.passes(n):
            if not math.isfinite(factors[j, i]):
                return False
        if factors[i, i] == 0.0:
            return False
    for i in drivers.passes(n):
        piv[i] = pivots[i]
        for j in drivers.passes(n):
            matrix[i, j] = updated[i, j]
            lu[j, i] = factors[j, i]
    return True


# ---- A matrix in blocks: see ``Engine.parts`` ---------------------------------------------
# ``matrix`` and ``raw`` then hold one number for each entry of the pattern, and ``lu`` the bands
# of the blocks, the entries left of the blocks, how many rank-one updates there are, and the
# updates, each as ``w``, ``s``, ``u`` and ``d`` of ``JacobianModel.broyden``.


def _parts_build(plan, x, jac, mask, use_scale, matrix, lu, piv, column, row, raw):
    """``_build`` for a matrix in blocks: the same scales and entries, then the blocks factored."""
    n, m = plan.n, plan.m
    _columns(plan, x, column)
    if not use_scale:
        sizes = drivers.zeros(m)
        valid = drivers.zeros(m)
        for e in drivers.passes(plan.entry_count):
            i = plan.entry_rows[e]
            entry = abs(jac[0, e] * column[plan.entry_columns[e]])
            if entry != entry or entry > sizes[i]:
                sizes[i] = entry
        for i in drivers.passes(m):
            size = sizes[i]
            if mask[i] != 0.0 and math.isfinite(size) and size >= 1.0e-10:
                valid[i] = 1.0
        typical = _median(plan, sizes, valid)
        largest = min(1.0e12, max(1.0e-10, typical * 1000.0))
        for i in drivers.passes(m):
            row[i] = min(max(sizes[i], 1.0e-10), largest) if valid[i] != 0.0 else 1.0
    finite = True
    for e in drivers.passes(plan.entry_count):
        raw[0, e] = jac[0, e]
        value = jac[0, e] * column[plan.entry_columns[e]] / row[plan.entry_rows[e]]
        matrix[0, e] = value
        if not math.isfinite(value):
            finite = False
    if not finite:
        return False
    _parts_factor(plan, matrix, lu, piv)
    return True


def _parts_factor(plan, matrix, lu, piv):
    """``Parts.factor``: each block as a band, factored with partial pivoting, and no updates."""
    for k in drivers.passes(plan.band):
        lu[0, k] = 0.0
    for e in drivers.passes(plan.entry_count):
        slot = plan.slots[e]
        if slot >= 0:
            lu[0, slot] = matrix[0, e]
    for q in drivers.passes(plan.off_count):
        lu[0, plan.band + q] = matrix[0, plan.off[q]]
    lu[0, plan.updates_at - 1] = 0.0
    for k in drivers.passes(plan.block_count):
        first = plan.block_starts[k]
        _band_factor(plan, lu, piv, plan.bases[k], first, plan.block_starts[k + 1] - first,
                     plan.block_lower[k], plan.block_upper[k])


def _band_factor(plan, lu, piv, base, first, size, kl, ku):
    """LAPACK's ``dgbtf2`` on the band at ``base``; each pivot, as a place in the block, into ``piv``."""
    height = 2 * kl + ku + 1
    top = kl + ku
    reach = 0
    for j in drivers.passes(size):
        below = min(kl, size - 1 - j)
        at = base + top + j * height
        best = abs(lu[0, at])
        chosen = 0
        for i in drivers.span(1, below + 1):
            value = abs(lu[0, at + i])
            if value > best:
                best = value
                chosen = i
        piv[first + j] = float(j + chosen)
        if lu[0, at + chosen] != 0.0:
            reach = max(reach, min(j + ku + chosen, size - 1))
            if chosen != 0:
                for c in drivers.span(j, reach + 1):
                    a = base + top + j - c + c * height
                    kept = lu[0, a]
                    lu[0, a] = lu[0, a + chosen]
                    lu[0, a + chosen] = kept
            pivot = lu[0, at]
            for i in drivers.span(1, below + 1):
                lu[0, at + i] = lu[0, at + i] / pivot
            for c in drivers.span(j + 1, reach + 1):
                u = lu[0, base + top + j - c + c * height]
                if u != 0.0:
                    for i in drivers.span(1, below + 1):
                        place = base + top + j + i - c + c * height
                        lu[0, place] = lu[0, place] - lu[0, at + i] * u


def _parts_solve(plan, lu, piv, rhs, solved):
    """The solution by unknowns, into ``solved``, of the matrix of ``lu`` for ``rhs`` by rows, its updates included."""
    n = plan.n
    y = drivers.zeros(n)
    for k in drivers.passes(plan.block_count):
        first = plan.block_starts[k]
        size = plan.block_starts[k + 1] - first
        for p in drivers.span(first, first + size):
            y[p] = rhs[plan.order_rows[p]]
        for q in drivers.span(plan.off_starts[k], plan.off_starts[k + 1]):
            e = plan.off[q]
            y[plan.row_places[e]] = y[plan.row_places[e]] - lu[0, plan.band + q] * y[plan.column_places[e]]
        base = plan.bases[k]
        kl = plan.block_lower[k]
        top = kl + plan.block_upper[k]
        height = top + kl + 1
        for j in drivers.passes(size):
            chosen = int(piv[first + j])
            if chosen != j:
                kept = y[first + j]
                y[first + j] = y[first + chosen]
                y[first + chosen] = kept
            for i in drivers.span(1, min(kl, size - 1 - j) + 1):
                y[first + j + i] = y[first + j + i] - lu[0, base + top + i + j * height] * y[first + j]
        for back in drivers.passes(size):
            j = size - 1 - back
            y[first + j] = y[first + j] / lu[0, base + top + j * height]
            for i in drivers.span(max(0, j - top), j):
                y[first + i] = y[first + i] - lu[0, base + top + i - j + j * height] * y[first + j]
    for p in drivers.passes(n):
        solved[plan.order_columns[p]] = y[p]
    # The rank-one updates since the blocks were factored, as ``JacobianModel._solve``.
    stride = 3 * n + 1
    for k in drivers.passes(int(lu[0, plan.updates_at - 1])):
        at = plan.updates_at + k * stride
        total = drivers.zero()
        for j in drivers.passes(n):
            total = total + lu[0, at + n + j] * solved[j]
        share = total / lu[0, at + 3 * n]
        for j in drivers.passes(n):
            solved[j] = solved[j] - lu[0, at + j] * share


def _parts_step(plan, lu, piv, column, scaled, dx):
    """``_step`` for a matrix in blocks."""
    solved = drivers.zeros(plan.n)
    _parts_solve(plan, lu, piv, scaled, solved)
    finite = True
    for j in drivers.passes(plan.n):
        dx[j] = -solved[j] * column[j]
        if not math.isfinite(dx[j]):
            finite = False
    return finite


def _parts_broyden(plan, dx, change, matrix, lu, piv, column):
    """``JacobianModel.broyden`` for a matrix that keeps its updates apart; False leaves the updates as they were."""
    n = plan.n
    count = int(lu[0, plan.updates_at - 1])
    stride = 3 * n + 1
    if count >= plan.updates_most:
        # As many updates as there is room for: ``_aged`` has the next step make a new matrix.
        return False
    at = plan.updates_at + count * stride
    s = drivers.zeros(n)
    ss = drivers.zero()
    for j in drivers.passes(n):
        s[j] = dx[j] / column[j]
        ss = ss + s[j] * s[j]
    if not ss > 0.0:
        return False
    product = drivers.zeros(n)
    for e in drivers.passes(plan.entry_count):
        i = plan.entry_rows[e]
        product[i] = product[i] + matrix[0, e] * s[plan.entry_columns[e]]
    for k in drivers.passes(count):
        before = plan.updates_at + k * stride
        total = drivers.zero()
        for j in drivers.passes(n):
            total = total + lu[0, before + n + j] * s[j]
        for i in drivers.passes(n):
            product[i] = product[i] + lu[0, before + 2 * n + i] * total
    u = drivers.zeros(n)
    for i in drivers.passes(n):
        u[i] = (change[i] - product[i]) / ss
        if not math.isfinite(u[i]):
            return False
    w = drivers.zeros(n)
    _parts_solve(plan, lu, piv, u, w)
    d = 1.0
    for j in drivers.passes(n):
        if not math.isfinite(w[j]):
            return False
        d = d + s[j] * w[j]
    if not (math.isfinite(d) and abs(d) > 1.0e-12):
        return False
    for j in drivers.passes(n):
        lu[0, at + j] = w[j]
        lu[0, at + n + j] = s[j]
        lu[0, at + 2 * n + j] = u[j]
    lu[0, at + 3 * n] = d
    lu[0, plan.updates_at - 1] = float(count + 1)
    return True


def _aged(plan, lu):
    """Whether a matrix in blocks has as many updates as there is room for: a new one is made at the next step."""
    found = False
    if plan.blocks:
        found = lu[0, plan.updates_at - 1] >= plan.updates_most
    return found


def _keep(plan, matrix, lu, raw, kept_matrix, kept_lu, kept_raw):
    """The matrices of a model into another's, to undo a step."""
    drivers.copy(kept_matrix, matrix, 0, plan.tall * plan.across)
    drivers.copy(kept_lu, lu, 0, plan.lu_tall * plan.lu_across)
    drivers.copy(kept_raw, raw, 0, plan.tall * plan.across)


def _controls_changed(plan, old, new):
    """``TransientStepSolve._controls_changed`` for controls of one layout."""
    for index in drivers.passes(plan.controls_count):
        a, b = old[index], new[index]
        if not math.isfinite(a) or not math.isfinite(b):
            return True
        if plan.sampled[index]:
            threshold = 0.25 * max(1.0, abs(a), abs(b))
        else:
            threshold = 0.25 * max(abs(a), abs(b), 1.0e-12)
        if abs(a - b) > threshold:
            return True
    return False


def _predict(plan, x0, old_time, dt, prior, last, old_dt, last_time, flags, controls, current,
             oldest, h2, lower, upper, guess):
    """``Lane._predict`` into ``guess``; False when the step starts from ``x0``."""
    n = plan.n
    if flags[HAS_PRIOR] == 0.0 or flags[HAS_LAST] == 0.0 or flags[HAS_LAST_DT] == 0.0 \
            or flags[HAS_LAST_TIME] == 0.0:
        return False
    if old_dt <= 0.0 or dt <= 0.0 or dt > 2.0 * old_dt:
        return False
    if abs(last_time - old_time) > 1e-12 * max(1.0, abs(old_time)):
        return False
    if flags[CONTROLS] != 1.0 or _controls_changed(plan, controls, current):
        return False
    same = True
    for j in drivers.passes(n):
        if last[j] != x0[j]:
            same = False
    if not same:
        return False
    ratio = dt / old_dt
    moved = False
    for j in drivers.passes(n):
        guess[j] = x0[j] + ratio * (x0[j] - prior[j])
        if not math.isfinite(guess[j]):
            return False
        if guess[j] != x0[j]:
            moved = True
    if not moved:
        return False
    for j in drivers.passes(n):
        change = abs(guess[j] - x0[j]) / max(max(abs(x0[j]), abs(prior[j])), 1.0)
        if change > 2.0:
            return False
        if guess[j] < lower[j] or guess[j] > upper[j]:
            return False
    if flags[HAS_OLDER] == 0.0:
        return True
    h1 = old_dt
    if not (h1 > 0.0 and h2 > 0.0):
        return True
    quadratic = drivers.zeros(n)
    for j in drivers.passes(n):
        d1 = (x0[j] - prior[j]) / h1
        d0 = (prior[j] - oldest[j]) / h2
        quadratic[j] = x0[j] + dt * d1 + dt * (dt + h1) * (d1 - d0) / (h1 + h2)
        if not math.isfinite(quadratic[j]):
            return True
    for j in drivers.passes(n):
        change = abs(quadratic[j] - x0[j]) / max(abs(x0[j]), 1.0)
        if change > 2.0 or quadratic[j] < lower[j] or quadratic[j] > upper[j]:
            return True
    for j in drivers.passes(n):
        guess[j] = quadratic[j]
    return True


def _next_step(plan, lu, piv, column, scaled, x, lower, upper, fine, dx, trial):
    """Where the next Newton step leads, and how many times what ``fine`` allows it moves an unknown."""
    if not _step(plan, x, lu, piv, column, scaled, dx):
        return 0.0
    moved = drivers.zero()
    for j in drivers.passes(plan.n):
        trial[j] = min(max(x[j] + dx[j], lower[j]), upper[j])
        moved = max(moved, abs(trial[j] - x[j]) / fine[j])
    return moved


def _scaled_norm(plan, r, row, scaled):
    norm = drivers.zero()
    for i in drivers.passes(plan.m):
        scaled[i] = r[i] / row[i]
        norm = max(norm, abs(scaled[i]))
    return norm


def _finite(plan, r):
    for i in drivers.passes(plan.m):
        if not math.isfinite(r[i]):
            return False
    return True


def run(plan, work):
    """Plain steps from ``work.t`` until one would leave the plain path or the table is full."""
    n, m = plan.n, plan.m
    tall, across, lu_tall, lu_across = plan.tall, plan.across, plan.lu_tall, plan.lu_across
    values = drivers.buffer("values")
    previous = drivers.buffer("previous")
    second = drivers.buffer("second")
    keep_values = drivers.buffer("keep_values")
    keep_previous = drivers.buffer("keep_previous")
    keep_second = drivers.buffer("keep_second")
    scalars = drivers.buffer("scalars")

    inputs = drivers.numbers(work, "inputs")
    t = inputs[0]
    t_final = inputs[1]
    nominal = inputs[2]
    rtol = inputs[3]
    old_dt = inputs[4]
    last_time = inputs[5]
    h2 = inputs[6]
    shortest = inputs[7]
    flags = drivers.zeros(8)
    given = drivers.numbers(work, "flags")
    for index in drivers.passes(8):
        flags[index] = given[index]
    recovery = float(flags[RECOVERY])
    stops = drivers.numbers(work, "stops")
    starts = drivers.numbers(work, "starts")
    lower = drivers.numbers(work, "lower")
    upper = drivers.numbers(work, "upper")
    mask = drivers.numbers(work, "mask")

    model = drivers.zeros(4)
    matrix = drivers.zeros((tall, across))
    lu = drivers.zeros((lu_tall, lu_across))
    piv = drivers.zeros(n)
    column = drivers.zeros(n)
    row = drivers.zeros(m)
    raw = drivers.zeros((tall, across))
    given_model = drivers.numbers(work, "model")
    drivers.copy(model, given_model, 0, 4)
    given_matrix = drivers.numbers(work, "matrix")
    given_lu = drivers.numbers(work, "lu")
    given_raw = drivers.numbers(work, "raw")
    drivers.copy(matrix, given_matrix, 0, tall * across)
    drivers.copy(lu, given_lu, 0, lu_tall * lu_across)
    drivers.copy(raw, given_raw, 0, tall * across)
    given_piv = drivers.numbers(work, "piv")
    given_column = drivers.numbers(work, "column")
    given_row = drivers.numbers(work, "row")
    drivers.copy(piv, given_piv, 0, n)
    drivers.copy(column, given_column, 0, n)
    drivers.copy(row, given_row, 0, m)

    prior = drivers.zeros(n)
    last = drivers.zeros(n)
    oldest = drivers.zeros(n)
    given_prior = drivers.numbers(work, "prior")
    given_last = drivers.numbers(work, "last")
    given_oldest = drivers.numbers(work, "oldest")
    drivers.copy(prior, given_prior, 0, n)
    drivers.copy(last, given_last, 0, n)
    drivers.copy(oldest, given_oldest, 0, n)
    controls_count = plan.controls_count
    controls = drivers.zeros(plan.controls_size)
    current = drivers.zeros(plan.controls_size)
    given_controls = drivers.numbers(work, "controls")
    drivers.copy(controls, given_controls, 0, controls_count)

    # Kept to undo a failed step.
    saved_model = drivers.zeros(4)
    saved_matrix = drivers.zeros((tall, across))
    saved_lu = drivers.zeros((lu_tall, lu_across))
    saved_piv = drivers.zeros(n)
    saved_column = drivers.zeros(n)
    saved_row = drivers.zeros(m)
    saved_raw = drivers.zeros((tall, across))

    counts = drivers.zeros(2)
    # Steps are written straight to the caller's table, which can be large.
    table = drivers.numbers(work, "table")
    last_start = drivers.zeros(n)
    last_x = drivers.zeros(n)
    last_row = drivers.zeros(m)
    x0 = drivers.zeros(n)
    start_point = drivers.zeros(n)
    guess = drivers.zeros(n)
    x = drivers.zeros(n)
    r = drivers.zeros(m)
    scaled = drivers.zeros(m)
    dx = drivers.zeros(n)
    trial = drivers.zeros(n)
    r_trial = drivers.zeros(m)
    trial_scaled = drivers.zeros(m)
    change = drivers.zeros(m)
    jac = drivers.zeros((tall, across))
    # Evaluations a matrix made from differences took.
    extra = drivers.zeros(1)

    count = 0
    reason = FULL
    for slot in drivers.passes(plan.capacity):
        # The step the general loop would take, if it is plain.
        now = t
        target = min(now + nominal, t_final)
        tolerance = 1.0e-12 * max(1.0, abs(now), abs(target))
        blocked = False
        for index in drivers.passes(plan.stop_count):
            point = stops[index]
            if point > now + tolerance and point <= target + tolerance:
                blocked = True
        dt_step = target - now
        t_new = min(now + dt_step, t_final)
        tolerance = 1.0e-12 * max(1.0, abs(now), abs(t_final))
        # The step that ends the run, or would leave less than the shortest step of it, is not plain.
        if t_final - t_new <= max(tolerance, shortest) or t_new >= t_final:
            blocked = True
        dt = t_new - now
        for index in drivers.passes(plan.start_count):
            begin = starts[index]
            if begin > now + _resolution(begin, now) and abs(begin - t_new) <= _resolution(begin, t_new):
                blocked = True
        if blocked:
            reason = STOPPED
            break

        for span in drivers.passes(plan.values_count):
            drivers.copy(keep_values, values, plan.values_starts[span], plan.values_stops[span])
        for span in drivers.passes(plan.previous_count):
            drivers.copy(keep_previous, previous, plan.previous_starts[span], plan.previous_stops[span])
        for span in drivers.passes(plan.second_count):
            drivers.copy(keep_second, second, plan.second_starts[span], plan.second_stops[span])
        drivers.copy(saved_model, model, 0, 4)
        drivers.copy(saved_piv, piv, 0, n)
        drivers.copy(saved_column, column, 0, n)
        drivers.copy(saved_row, row, 0, m)
        # The matrices are kept only once the step is about to change them.
        kept = False
        saved_counts = (counts[RESIDUALS], counts[BUILDS])

        scalars[0] = dt
        if plan.h >= 0:
            values[plan.h] = dt
        failed = False
        calls = 0
        builds = 0
        iterations = 0
        if plan.has_predict:
            # Asked at the time the step starts from: a Sequence may read the time among its inputs.
            values[plan.now] = now
            values[plan.dt] = dt_step
            if drivers.call(plan.predict) != 0:
                failed = True
        values[plan.clock] = t_new
        if not failed and drivers.call(plan.commands) != 0:
            failed = True
        if failed:
            reason = ENTRY
        else:
            for j in drivers.passes(n):
                x0[j] = values[plan.unknowns[j]]
            for index in drivers.passes(controls_count):
                current[index] = values[plan.control_offsets[index]]
            predicted = _predict(plan, x0, now, dt, prior, last, old_dt, last_time, flags, controls,
                                 current, oldest, h2, lower, upper, guess)
            for j in drivers.passes(n):
                start_point[j] = guess[j] if predicted else x0[j]
                x[j] = start_point[j]

            # ---- newton_solve, with the model rules of Lane._steps ----
            converged = False
            failed = not _residual(plan, x, r)
            calls += 1
            counts[RESIDUALS] += 1
            if not failed and not _finite(plan, r):
                failed = True
            here = False
            if not failed:
                if model[HAS] != 0.0:
                    if not abs(dt - model[DT]) <= 0.3 * model[DT]:
                        failed = True
                else:
                    if not _matrix(plan, x, r, upper, 1.0, jac, trial, r_trial, extra):
                        failed = True
                    else:
                        counts[BUILDS] += 1
                        if not kept:
                            _keep(plan, matrix, lu, raw, saved_matrix, saved_lu, saved_raw)
                            kept = True
                        if not _build(plan, x, jac, mask, False, matrix, lu, piv, column, row, raw):
                            failed = True
                        model[HAS] = 1.0
                        model[DT] = dt
                        model[AGE] = 0.0
                        model[SCALE_TIME] = t_new
                        here = True
                        builds += 1
            norm = 0.0
            if not failed:
                norm = _scaled_norm(plan, r, row, scaled)
                if norm <= rtol:
                    converged = True
                    if here:
                        failed = not _residual(plan, x, r)
                        calls += 1
                        counts[RESIDUALS] += 1
            threshold = 3.0 + plan.rebuild_cost
            if not failed and not converged:
                for iteration in drivers.span(1, plan.max_iterations + 1):
                    iterations = iteration
                    rebuild = False
                    if not _step(plan, x, lu, piv, column, scaled, dx):
                        if here:
                            failed = True
                            break
                        rebuild = True
                    moved = False
                    trial_norm = drivers.zero()
                    if not rebuild:
                        alpha = 2.0
                        for _ in drivers.passes(len(_ALPHAS)):
                            alpha = 0.5 * alpha
                            for j in drivers.passes(n):
                                trial[j] = min(max(x[j] + alpha * dx[j], lower[j]), upper[j])
                            ok = _residual(plan, trial, r_trial)
                            calls += 1
                            counts[RESIDUALS] += 1
                            if not ok:
                                failed = True
                                break
                            if _finite(plan, r_trial):
                                trial_norm = _scaled_norm(plan, r_trial, row, trial_scaled)
                                if trial_norm <= rtol:
                                    converged = True
                                    break
                                if trial_norm < norm:
                                    moved = True
                                    break
                            if not here:
                                break
                        if failed:
                            break
                        if converged:
                            for j in drivers.passes(n):
                                x[j] = trial[j]
                            for i in drivers.passes(m):
                                r[i] = r_trial[i]
                            break
                        if not moved:
                            if here:
                                failed = True
                                break
                            rebuild = True
                    if not rebuild:
                        contraction = trial_norm / norm if norm > 0.0 else 0.0
                        for j in drivers.passes(n):
                            dx[j] = trial[j] - x[j]
                        _changed(plan, x, scaled, trial, trial_scaled, column, change)
                        if not kept:
                            _keep(plan, matrix, lu, raw, saved_matrix, saved_lu, saved_raw)
                            kept = True
                        if _broyden(plan, dx, change, matrix, lu, piv, column):
                            model[AGE] += 1.0
                        elif _aged(plan, lu):
                            model[HAS] = 0.0
                        for j in drivers.passes(n):
                            x[j] = trial[j]
                        for i in drivers.passes(m):
                            r[i] = r_trial[i]
                            scaled[i] = trial_scaled[i]
                        norm = trial_norm
                        here = False
                        if contraction > 0.0:
                            if contraction < 1.0:
                                needed = math.log(rtol / norm) / math.log(contraction)
                            else:
                                needed = math.inf
                        else:
                            needed = 0.0
                        if needed > threshold or needed > plan.max_iterations - iteration:
                            rebuild = True
                    if rebuild:
                        # A fresh matrix at the current iterate.
                        if not _matrix(plan, x, r, upper, 1.0, jac, trial, r_trial, extra):
                            failed = True
                            break
                        counts[BUILDS] += 1
                        use_scale = model[HAS] != 0.0 and model[SCALE_TIME] == t_new
                        if not kept:
                            _keep(plan, matrix, lu, raw, saved_matrix, saved_lu, saved_raw)
                            kept = True
                        if not _build(plan, x, jac, mask, use_scale, matrix, lu, piv, column, row, raw):
                            failed = True
                            break
                        model[HAS] = 1.0
                        model[DT] = dt
                        model[AGE] = 0.0
                        model[SCALE_TIME] = t_new
                        here = True
                        builds += 1
                        norm = _scaled_norm(plan, r, row, scaled)
                if not converged:
                    failed = True
            if failed:
                reason = NEWTON
            elif drivers.call(plan.accept) != 0:
                failed = True
                reason = ENTRY
            elif flags[FULL_HISTORY] != 0.0 and plan.has_derive and drivers.call(plan.derive) != 0:
                failed = True
                reason = ENTRY
        if failed:
            for span in drivers.passes(plan.values_count):
                drivers.copy(values, keep_values, plan.values_starts[span], plan.values_stops[span])
            for span in drivers.passes(plan.previous_count):
                drivers.copy(previous, keep_previous, plan.previous_starts[span], plan.previous_stops[span])
            for span in drivers.passes(plan.second_count):
                drivers.copy(second, keep_second, plan.second_starts[span], plan.second_stops[span])
            drivers.copy(model, saved_model, 0, 4)
            drivers.copy(piv, saved_piv, 0, n)
            drivers.copy(column, saved_column, 0, n)
            drivers.copy(row, saved_row, 0, m)
            if kept:
                _keep(plan, saved_matrix, saved_lu, saved_raw, matrix, lu, raw)
            counts[RESIDUALS] = saved_counts[0]
            counts[BUILDS] = saved_counts[1]
            break

        # The accepted step.
        calls += extra[0]
        counts[RESIDUALS] += extra[0]
        extra[0] = 0.0
        table[count, 0] = t_new
        table[count, 1] = dt
        table[count, 2] = calls
        table[count, 3] = builds
        table[count, 4] = iterations
        for i in drivers.passes(m):
            table[count, 5 + i] = r[i]
        for i in drivers.passes(m):
            table[count, 5 + m + i] = row[i]
        for index in drivers.passes(plan.record_count):
            table[count, 5 + 2 * m + index] = values[plan.records[index]]
        if flags[FULL_HISTORY] != 0.0:
            # Everything compiled code stores, for a full history of the step.
            for span in drivers.passes(plan.values_count):
                base = plan.values_columns[span] - plan.values_starts[span]
                for index in drivers.span(plan.values_starts[span], plan.values_stops[span]):
                    table[count, base + index] = values[index]
            for span in drivers.passes(plan.previous_count):
                base = plan.previous_columns[span] - plan.previous_starts[span]
                for index in drivers.span(plan.previous_starts[span], plan.previous_stops[span]):
                    table[count, base + index] = previous[index]
            for span in drivers.passes(plan.second_count):
                base = plan.second_columns[span] - plan.second_starts[span]
                for index in drivers.span(plan.second_starts[span], plan.second_stops[span]):
                    table[count, base + index] = second[index]
            for j in drivers.passes(n):
                table[count, plan.points_column + j] = start_point[j]
                table[count, plan.points_column + n + j] = x[j]
        for j in drivers.passes(n):
            last_start[j] = start_point[j]
            last_x[j] = x[j]
        for i in drivers.passes(m):
            last_row[i] = row[i]
        consistent = bool(flags[HAS_PRIOR] != 0.0 and flags[HAS_LAST] != 0.0 and flags[HAS_LAST_DT] != 0.0)
        if consistent:
            for j in drivers.passes(n):
                if last[j] != x0[j]:
                    consistent = False
        if consistent:
            for j in drivers.passes(n):
                oldest[j] = prior[j]
            h2 = old_dt
            flags[HAS_OLDER] = 1.0
        else:
            flags[HAS_OLDER] = 0.0
        for j in drivers.passes(n):
            prior[j] = x0[j]
            last[j] = values[plan.unknowns[j]]
        flags[HAS_PRIOR] = 1.0
        flags[HAS_LAST] = 1.0
        flags[HAS_LAST_DT] = 1.0
        flags[HAS_LAST_TIME] = 1.0
        last_time = t_new
        old_dt = dt
        # Controls as the accepted step leaves them, after held commands are committed.
        for index in drivers.passes(controls_count):
            current[index] = values[plan.control_offsets[index]]
        if flags[CONTROLS] == 2.0 or (flags[CONTROLS] == 1.0 and _controls_changed(plan, controls, current)):
            recovery = 16.0
        elif recovery > 0.0:
            recovery -= 1.0
        for index in drivers.passes(controls_count):
            controls[index] = current[index]
        flags[CONTROLS] = 1.0
        t = t_new
        count += 1

    # Results go back where the inputs came from, so the next call goes on from here.
    inputs[0] = t
    inputs[4] = old_dt
    inputs[5] = last_time
    inputs[6] = h2
    flags[RECOVERY] = recovery
    for index in drivers.passes(7):
        given[index] = flags[index]
    drivers.copy(given_model, model, 0, 4)
    drivers.copy(given_matrix, matrix, 0, tall * across)
    drivers.copy(given_lu, lu, 0, lu_tall * lu_across)
    drivers.copy(given_raw, raw, 0, tall * across)
    drivers.copy(given_piv, piv, 0, n)
    drivers.copy(given_column, column, 0, n)
    drivers.copy(given_prior, prior, 0, n)
    drivers.copy(given_last, last, 0, n)
    drivers.copy(given_oldest, oldest, 0, n)
    drivers.copy(given_row, row, 0, m)
    drivers.copy(given_controls, controls, 0, controls_count)
    out = drivers.numbers(work, "outputs")
    out[0] = count
    out[1] = reason
    out[2] = counts[RESIDUALS]
    out[3] = counts[BUILDS]
    start_out = drivers.numbers(work, "start")
    x_out = drivers.numbers(work, "x")
    for j in drivers.passes(n):
        start_out[j] = last_start[j]
        x_out[j] = last_x[j]


# ---- Single attempts and consistency solves ---------------------------------------------
# What ``run_once(commit=False)`` and ``ConsistencySolver`` do, each as one compiled call,
# for the steps that locate a switch, probe rates or follow a command change.

def _held(p, x, r, base):
    """Consistency rows with the solved unknowns at ``x``; False when Python must evaluate the point."""
    point = drivers.buffer("x")
    for j in drivers.passes(p.full):
        point[j] = base[j]
    for k in drivers.passes(p.n):
        point[p.columns[k]] = x[k]
    status = drivers.call(p.plain)
    out = drivers.buffer("held_out")
    for i in drivers.passes(p.m):
        r[i] = out[i]
    # An unknown that keeps its value in this solve: its row says so; see ``carried``. The
    # values lie behind the unknowns in ``base``, NaN for an unknown that moves.
    for q in drivers.passes(p.pair_count):
        value = base[p.full + q]
        if math.isfinite(value):
            r[p.pair_rows[q]] = (x[p.pair_columns[q]] - value) / max(abs(value), 1.0)
    if status == _PYTHON:
        _asked_for_python()
    return status == 0


def _rows(p, x, r, base):
    if p.held:
        return _held(p, x, r, base)
    return _residual(p, x, r)


def _difference(p, x, r0, lower, upper, base, jac, trial, r_trial):
    """``ColoredJacobian.build``: forward differences, one evaluation for each color."""
    n, m = p.n, p.m
    for i in drivers.passes(m):
        for j in drivers.passes(n):
            jac[i, j] = 0.0
    for color in drivers.passes(p.color_count):
        for j in drivers.passes(n):
            trial[j] = x[j]
        for index in drivers.span(p.color_starts[color], p.color_starts[color + 1]):
            j = p.color_columns[index]
            h = _DIFFERENCE * max(abs(x[j]), 1.0)
            if x[j] + h > upper[j]:
                h = -h
            trial[j] = x[j] + h
        if not _rows(p, trial, r_trial, base) or not _finite(p, r_trial):
            # A point the model cannot be evaluated at, as past the end of a table: the other way.
            for index in drivers.span(p.color_starts[color], p.color_starts[color + 1]):
                j = p.color_columns[index]
                trial[j] = x[j] - (trial[j] - x[j])
            if not _rows(p, trial, r_trial, base):
                return False
            if not _finite(p, r_trial):
                return False
        for index in drivers.span(p.color_starts[color], p.color_starts[color + 1]):
            j = p.color_columns[index]
            # The step as floating point represents it.
            h = trial[j] - x[j]
            for i in drivers.passes(m):
                if p.pattern[i, j] != 0.0:
                    jac[i, j] = (r_trial[i] - r0[i]) / h
    # The rows of unknowns that keep their values, whatever the pattern holds for them.
    for q in drivers.passes(p.pair_count):
        value = base[p.full + q]
        if math.isfinite(value):
            i = p.pair_rows[q]
            for j in drivers.passes(n):
                jac[i, j] = 0.0
            jac[i, p.pair_columns[q]] = 1.0 / max(abs(value), 1.0)
    return True


def _rescale(p, x, previous, dt, t_new, mask, model, matrix, lu, piv, column, row, raw, jac):
    """``TransientStepSolve._engine_rescaled``: the stored Jacobian moved to the step size ``dt``."""
    # Only the terms of integrated States are moved. Where the equations hold the step size
    # elsewhere too, in a rate taken over the step or read by a component, the matrix is made anew.
    if not model[DT] > 0.0 or not dt > 0.0 or p.holds_step:
        return False
    change = 1.0 / dt - 1.0 / model[DT]
    if p.blocks:
        for e in drivers.passes(p.entry_count):
            jac[0, e] = raw[0, e]
    else:
        for i in drivers.passes(p.m):
            for j in drivers.passes(p.n):
                jac[i, j] = raw[i, j]
    for index in drivers.passes(p.integrated_count):
        j = p.integrated_columns[index]
        # The row was made against another size: as it would be against that of now.
        scale = _size(p, index, x)
        row_of = p.integrated_rows[index]
        if p.blocks:
            for e in drivers.passes(p.entry_count):
                if p.entry_rows[e] == row_of:
                    jac[0, e] = jac[0, e] * (column[j] / scale)
            jac[0, p.integrated_entries[index]] += change / scale
        else:
            for k in drivers.passes(p.n):
                jac[row_of, k] = jac[row_of, k] * (column[j] / scale)
            jac[row_of, j] += change / scale
    use_scale = model[SCALE_TIME] == t_new
    if not _build(p, x, jac, mask, use_scale, matrix, lu, piv, column, row, raw):
        return False
    model[DT] = dt
    model[AGE] = 0.0
    model[SCALE_TIME] = t_new
    return True


def _model(p, x, r, dt, t_new, force, shorter, lower, upper, mask, previous, base, model, matrix, lu, piv,
           column, row, raw, jac, trial, r_trial, tally, built):
    """The iteration matrix for ``x``, as ``_engine_model`` chooses it; False when none can be made.

    ``built[0]`` says whether it was built at ``x``.
    """
    built[0] = 0.0
    if p.held:
        if not force and model[HAS] != 0.0:
            # The matrix of an earlier solve under the same commands.
            return True
        # Row scales are fitted once so the merit function stays fixed.
        if not _difference(p, x, r, lower, upper, base, jac, trial, r_trial):
            return False
        tally[0] += p.color_count
        if not _build(p, x, jac, mask, model[HAS] != 0.0, matrix, lu, piv, column, row, raw):
            return False
        model[HAS] = 1.0
        tally[1] += 1.0
        built[0] = 1.0
        return True
    # A matrix in blocks with as many updates as there is room for is made anew.
    if not force and model[HAS] != 0.0 and not _aged(p, lu):
        if abs(dt - model[DT]) <= 0.3 * model[DT]:
            return True
        if p.integrated_count >= 0 and _rescale(p, x, previous, dt, t_new, mask, model, matrix, lu, piv,
                                                 column, row, raw, jac):
            return True
    if not _matrix(p, x, r, upper, shorter, jac, trial, r_trial, tally):
        return False
    tally[1] += 1.0
    use_scale = model[HAS] != 0.0 and model[SCALE_TIME] == t_new
    if not _build(p, x, jac, mask, use_scale, matrix, lu, piv, column, row, raw):
        return False
    model[HAS] = 1.0
    model[DT] = dt
    model[AGE] = 0.0
    model[SCALE_TIME] = t_new
    built[0] = 1.0
    return True


def _nearer(p, x, trial, lu, piv, column, trial_scaled, dx, ahead, alpha):
    """Whether the matrix of ``x`` puts the solution nearer to ``trial``, a part ``alpha`` of the step on, than to ``x``."""
    if not _step(p, trial, lu, piv, column, trial_scaled, ahead):
        return False
    left = drivers.zero()
    whole = drivers.zero()
    for j in drivers.passes(p.n):
        size = max(abs(x[j]), 1.0)
        left = max(left, abs(ahead[j]) / size)
        whole = max(whole, abs(dx[j]) / size)
    return left <= (1.0 - 0.25 * alpha) * whole


def _solve(p, x, r, dt, t_new, rtol, first, check, fine, shorter, lower, upper, mask, previous, base, model,
           matrix, lu, piv, column, row, raw, tally, bold):
    """``newton_solve`` from ``x``, whose rows are ``r``; True with the solution and its rows in place.

    ``first`` is what the starting point has to pass to be taken as it is. Where ``check``
    is not zero, ``fine`` says how far each unknown may still move, and Newton goes on from
    where the tolerance was met as ``newton_solve`` does with its ``fine``. ``shorter`` is
    what the difference step of a matrix is shortened by.

    ``tally`` gains the evaluations and matrices used and holds the iterations taken, why
    the solve failed, and whether it began with a matrix that was made elsewhere. ``bold`` is
    that of ``newton_solve``.
    """
    n, m = p.n, p.m
    scaled = drivers.zeros(m)
    dx = drivers.zeros(n)
    trial = drivers.zeros(n)
    r_trial = drivers.zeros(m)
    trial_scaled = drivers.zeros(m)
    change = drivers.zeros(m)
    jac = drivers.zeros((p.tall, p.across))
    probe = drivers.zeros(n)
    r_probe = drivers.zeros(m)
    built = drivers.zeros(1)
    converged = False
    asked = drivers.buffer("scalars")
    asked[1] = 0.0
    failed = not _model(p, x, r, dt, t_new, bool(bold != 0.0), shorter, lower, upper, mask, previous, base, model, matrix,
                        lu, piv, column, row, raw, jac, probe, r_probe, tally, built)
    here = bool(built[0] != 0.0)
    tally[4] = 0.0
    if not failed and not here:
        tally[4] = 1.0
    norm = 0.0
    iterations = 0
    last = 0.0
    why = NO_MATRIX if failed else 0.0
    if not failed:
        norm = _scaled_norm(p, r, row, scaled)
        if norm <= first:
            converged = True
            if here:
                failed = not _rows(p, x, r, base)
                tally[0] += 1.0
                if failed:
                    why = NEEDS_PYTHON
    threshold = 3.0 + p.rebuild_cost
    if not failed and not converged:
        for iteration in drivers.span(1, p.max_iterations + 1):
            iterations = iteration
            rebuild = False
            if not _step(p, x, lu, piv, column, scaled, dx):
                if here:
                    failed = True
                    why = BAD_STEP
                    break
                rebuild = True
            moved = False
            trial_norm = drivers.zero()
            if not rebuild:
                alpha = 2.0
                for _ in drivers.passes(len(_ALPHAS)):
                    alpha = 0.5 * alpha
                    for j in drivers.passes(n):
                        trial[j] = min(max(x[j] + alpha * dx[j], lower[j]), upper[j])
                    # A point the code cannot evaluate is one Python would reject: try a shorter step.
                    ok = _rows(p, trial, r_trial, base)
                    tally[0] += 1.0
                    if ok and _finite(p, r_trial):
                        trial_norm = _scaled_norm(p, r_trial, row, trial_scaled)
                        if trial_norm <= rtol:
                            converged = True
                            break
                        if bold == 0.0 and trial_norm < norm:
                            moved = True
                            break
                        if bold != 0.0 and _nearer(p, x, trial, lu, piv, column, trial_scaled, dx, change, alpha):
                            moved = True
                            break
                    if not here:
                        break
                if converged:
                    if check != 0.0 and not p.held:
                        # What the rows did over this step, for the matrix, should Newton go on.
                        last = 1.0
                        for j in drivers.passes(n):
                            dx[j] = trial[j] - x[j]
                        _changed(p, x, scaled, trial, trial_scaled, column, change)
                    for j in drivers.passes(n):
                        x[j] = trial[j]
                    for i in drivers.passes(m):
                        r[i] = r_trial[i]
                    break
                if not moved:
                    if here:
                        failed = True
                        why = NO_DESCENT
                        break
                    rebuild = True
            if not rebuild:
                contraction = trial_norm / norm if norm > 0.0 else 0.0
                for j in drivers.passes(n):
                    dx[j] = trial[j] - x[j]
                _changed(p, x, scaled, trial, trial_scaled, column, change)
                if not p.held and bold == 0.0 and _broyden(p, dx, change, matrix, lu, piv, column):
                    model[AGE] += 1.0
                for j in drivers.passes(n):
                    x[j] = trial[j]
                for i in drivers.passes(m):
                    r[i] = r_trial[i]
                    scaled[i] = trial_scaled[i]
                norm = trial_norm
                here = False
                if contraction > 0.0:
                    if contraction < 1.0:
                        needed = math.log(rtol / norm) / math.log(contraction)
                    else:
                        needed = math.inf
                else:
                    needed = 0.0
                if needed > threshold or needed > p.max_iterations - iteration or bold != 0.0:
                    rebuild = True
            if rebuild:
                # A fresh matrix at the current iterate.
                if not _model(p, x, r, dt, t_new, True, shorter, lower, upper, mask, previous, base, model,
                              matrix, lu, piv, column, row, raw, jac, probe, r_probe, tally, built):
                    failed = True
                    why = NO_MATRIX
                    break
                here = True
                norm = _scaled_norm(p, r, row, scaled)
        if not converged:
            if not failed:
                why = NOT_CONVERGED
            failed = True
    if not failed and check != 0.0:
        # On from where the tolerance was met, while the next step moves an unknown by more
        # than it may and by less than the step before, as ``newton_solve`` does.
        move = drivers.zeros(n)
        kept_x = drivers.zeros(n)
        kept_r = drivers.zeros(m)
        norm = _scaled_norm(p, r, row, scaled)
        trial_norm = drivers.zero()
        pending = last
        before = -1.0
        further = 0.0
        back = False
        for turn in drivers.passes(2 * p.max_iterations + 2):
            size = _next_step(p, lu, piv, column, scaled, x, lower, upper, fine, move, trial)
            if pending != 0.0 and (size > 1.0 or before >= 0.0):
                # What the rows did over the last step goes into the matrix before the next one
                # is looked at: of the step that led to the tolerance once another is needed,
                # of a step taken here at once.
                pending = 0.0
                if not p.held and _broyden(p, dx, change, matrix, lu, piv, column):
                    model[AGE] += 1.0
                    continue
            if before >= 0.0 and not size < before:
                # The step after the one taken last is no smaller: that one is taken back.
                for j in drivers.passes(n):
                    x[j] = kept_x[j]
                for i in drivers.passes(m):
                    r[i] = kept_r[i]
                back = True
                break
            if not size > 1.0 or further >= p.max_iterations:
                break
            good = _rows(p, trial, r_trial, base)
            tally[0] += 1.0
            if good and not _finite(p, r_trial):
                good = False
            if good:
                trial_norm = _scaled_norm(p, r_trial, row, trial_scaled)
                if not trial_norm <= max(norm, rtol):
                    good = False
            if not good:
                back = True
                break
            further += 1.0
            _changed(p, x, scaled, trial, trial_scaled, column, change)
            for j in drivers.passes(n):
                kept_x[j] = x[j]
                dx[j] = trial[j] - x[j]
                x[j] = trial[j]
            for i in drivers.passes(m):
                kept_r[i] = r[i]
                r[i] = r_trial[i]
                scaled[i] = trial_scaled[i]
            norm = trial_norm
            before = size
            pending = 1.0
        if back:
            # The buffers end at the answer.
            failed = not _rows(p, x, r, base)
            tally[0] += 1.0
            if failed:
                why = NEEDS_PYTHON
    if failed and asked[1] != 0.0:
        # A point on the way needed Python. Inside the iteration it counted as one where the rows
        # did not fall; a solve that fails after it is Python's to take, not one that cannot be solved.
        why = NEEDS_PYTHON
    tally[2] = iterations
    tally[3] = why
    return not failed


def attempt(plan, work):
    """One uncommitted step from the accepted point to ``trial[T_NEW]``, as ``run_once(commit=False)``.

    The buffers are left at the solved point, or where the solve stopped; the
    caller keeps the accepted point and puts it back.
    """
    n, m = plan.n, plan.m
    tall, across, lu_tall, lu_across = plan.tall, plan.across, plan.lu_tall, plan.lu_across
    values = drivers.buffer("values")
    previous = drivers.buffer("previous")
    scalars = drivers.buffer("scalars")
    numbers = drivers.numbers(work, "trial")
    t_new = numbers[T_NEW]
    dt = numbers[T_DT]
    rtol = numbers[T_RTOL]
    mode = numbers[T_MODE]
    over = numbers[T_OVER]
    # What the starting point has to pass to be taken as it is: the tolerance, or less; see
    # ``Switching._first``.
    first = numbers[T_FIRST]
    if not first > 0.0:
        first = rtol
    check = numbers[T_FINE]
    fine = drivers.numbers(work, "fine")
    shorter = numbers[T_SHORTER]
    if not shorter > 0.0:
        shorter = 1.0
    inputs = drivers.numbers(work, "inputs")
    now = inputs[0]
    old_dt = inputs[4]
    last_time = inputs[5]
    h2 = inputs[6]
    flags = drivers.numbers(work, "flags")
    lower = drivers.numbers(work, "lower")
    upper = drivers.numbers(work, "upper")
    mask = drivers.numbers(work, "mask")
    prior = drivers.numbers(work, "prior")
    last = drivers.numbers(work, "last")
    oldest = drivers.numbers(work, "oldest")
    given = drivers.numbers(work, "guess")
    given_controls = drivers.numbers(work, "controls")

    model = drivers.zeros(4)
    matrix = drivers.zeros((tall, across))
    lu = drivers.zeros((lu_tall, lu_across))
    piv = drivers.zeros(n)
    column = drivers.zeros(n)
    row = drivers.zeros(m)
    raw = drivers.zeros((tall, across))
    given_model = drivers.numbers(work, "model")
    given_matrix = drivers.numbers(work, "matrix")
    given_lu = drivers.numbers(work, "lu")
    given_raw = drivers.numbers(work, "raw")
    given_piv = drivers.numbers(work, "piv")
    given_column = drivers.numbers(work, "column")
    given_row = drivers.numbers(work, "row")
    drivers.copy(model, given_model, 0, 4)
    drivers.copy(piv, given_piv, 0, n)
    drivers.copy(column, given_column, 0, n)
    drivers.copy(matrix, given_matrix, 0, tall * across)
    drivers.copy(lu, given_lu, 0, lu_tall * lu_across)
    drivers.copy(row, given_row, 0, m)
    drivers.copy(raw, given_raw, 0, tall * across)

    controls_count = plan.controls_count
    controls = drivers.zeros(plan.controls_size)
    current = drivers.zeros(plan.controls_size)
    drivers.copy(controls, given_controls, 0, controls_count)
    x0 = drivers.zeros(n)
    guess = drivers.zeros(n)
    x = drivers.zeros(n)
    r = drivers.zeros(m)
    base = drivers.zeros(1)
    tally = drivers.zeros(5)

    values[plan.clock] = t_new
    scalars[0] = dt
    if plan.h >= 0:
        values[plan.h] = dt
        if over > 0.0:
            values[plan.h] = over
    status = SOLVED
    if drivers.call(plan.commands) != 0:
        status = ENTRY_STOPPED
    else:
        for j in drivers.passes(n):
            x0[j] = values[plan.unknowns[j]]
            x[j] = x0[j]
        if mode == FROM_GUESS:
            for j in drivers.passes(n):
                x[j] = given[j]
        elif mode == FROM_PREDICTION:
            for index in drivers.passes(controls_count):
                current[index] = values[plan.control_offsets[index]]
            if _predict(plan, x0, now, dt, prior, last, old_dt, last_time, flags, controls, current,
                        oldest, h2, lower, upper, guess):
                for j in drivers.passes(n):
                    x[j] = guess[j]
        start = drivers.numbers(work, "start")
        for j in drivers.passes(n):
            start[j] = x[j]
        solved = _residual(plan, x, r)
        tally[0] += 1.0
        if not solved:
            tally[3] = NEEDS_PYTHON
        elif not _finite(plan, r):
            solved = False
            tally[3] = BAD_STEP
        if solved:
            taken = drivers.zero()
            bold = drivers.zeros(1)
            for _ in drivers.passes(3):
                # See ``newton.CLOSER``.
                closer = shorter * CLOSER if bold[0] != 0.0 else shorter
                solved = _solve(plan.single, x, r, dt, t_new, rtol, first, check, fine, closer, lower, upper, mask,
                                previous, base, model, matrix, lu, piv, column, row, raw, tally, bold[0])
                tally[2] += taken
                if solved or bold[0] != 0.0 or tally[3] == NEEDS_PYTHON or (tally[4] == 0.0 and mode != FROM_POINT):
                    break
                # The matrix this solve began with was made elsewhere and led it away from the
                # solution: it begins again at its start with a matrix made there, as
                # ``_engine_run_once`` does. Where that does not do either, from the point itself, each step
                # has a matrix of its own and is judged by where that puts the solution.
                if tally[4] == 0.0:
                    bold[0] = 1.0
                taken = tally[2]
                for j in drivers.passes(n):
                    x[j] = start[j]
                solved = _residual(plan, x, r)
                tally[0] += 1.0
                if not solved or not _finite(plan, r):
                    solved = False
                    break
                model[HAS] = 0.0
        if not solved:
            status = NEWTON_FAILED

    numbers[T_STATUS] = status
    numbers[T_CALLS] = tally[0]
    numbers[T_BUILDS] = tally[1]
    numbers[T_ITERATIONS] = tally[2]
    numbers[T_WHY] = tally[3]
    x_out = drivers.numbers(work, "x")
    residual = drivers.numbers(work, "residual")
    for j in drivers.passes(n):
        x_out[j] = x[j]
    for i in drivers.passes(m):
        residual[i] = r[i]
    drivers.copy(given_model, model, 0, 4)
    drivers.copy(given_piv, piv, 0, n)
    drivers.copy(given_column, column, 0, n)
    drivers.copy(given_matrix, matrix, 0, tall * across)
    drivers.copy(given_lu, lu, 0, lu_tall * lu_across)
    drivers.copy(given_row, row, 0, m)
    drivers.copy(given_raw, raw, 0, tall * across)


def settle(plan, work):
    """Newton on the consistency rows at the buffers' time, as ``ConsistencySolver._buffer_solve``.

    ``base`` holds every unknown, integrated States at the values they keep;
    the others are solved in place. The buffers end at the solved point.
    """
    _settle_at(plan.settle, drivers.numbers(work, "settle"), drivers.numbers(work, "base"), drivers.numbers(work, "settle_lower"),
               drivers.numbers(work, "settle_upper"), drivers.numbers(work, "settle_mask"),
               drivers.numbers(work, "settle_row"), drivers.numbers(work, "settle_residual"),
               drivers.numbers(work, "settle_model"), drivers.numbers(work, "settle_matrix"),
               drivers.numbers(work, "settle_lu"), drivers.numbers(work, "settle_piv"),
               drivers.numbers(work, "settle_column"), drivers.numbers(work, "settle_scale"),
               drivers.numbers(work, "settle_raw"))


def _settle_at(p, numbers, base, lower, upper, mask, scales, residual, model, matrix, lu, piv, column, row, raw):
    """``settle`` for the plan ``p`` of consistency solves, which the steps by stages call too.

    The arrays are those of the work of the same names. The matrices are kept between
    solves: the caller clears ``model`` when they belong to other commands.
    """
    n, m = p.n, p.m
    rtol = numbers[S_RTOL]
    previous = drivers.zeros(1)
    x = drivers.zeros(n)
    r = drivers.zeros(m)
    tally = drivers.zeros(5)
    for k in drivers.passes(n):
        x[k] = base[p.columns[k]]
    if model[HAS] == 0.0:
        for i in drivers.passes(m):
            row[i] = 1.0
    status = SOLVED
    iterated = 0.0
    worst = drivers.zero()
    solved = _held(p, x, r, base)
    tally[0] += 1.0
    if solved and not _finite(p, r):
        solved = False
    if solved:
        for i in drivers.passes(m):
            worst = max(worst, abs(r[i]))
        if worst > rtol:
            iterated = 1.0
            # No number of ``fine`` is read: a consistency solve ends where the tolerance is met.
            solved = _solve(p, x, r, 0.0, 0.0, rtol, rtol, 0.0, lower, 1.0, lower, upper, mask, previous, base,
                            model, matrix, lu, piv, column, row, raw, tally, drivers.zero())
            if solved:
                # Leave the buffers at the solution, not at the last trial point.
                solved = _held(p, x, r, base)
                tally[0] += 1.0
                worst = drivers.zero()
                for i in drivers.passes(m):
                    worst = max(worst, abs(r[i] / row[i]))
    if not solved:
        status = NEWTON_FAILED
    for k in drivers.passes(n):
        base[p.columns[k]] = x[k]
    for i in drivers.passes(m):
        residual[i] = r[i]
        scales[i] = row[i]
    numbers[S_STATUS] = status
    numbers[S_CALLS] = tally[0]
    numbers[S_BUILDS] = tally[1]
    numbers[S_ERROR] = worst
    numbers[S_ITERATED] = iterated
    numbers[S_WHY] = tally[3]


# ---- Steps of a chosen accuracy, by stages ------------------------------------------------
# What ``accurate.Control._staged`` and ``stages.Stages.attempt`` do between two results, as one
# compiled call, for a model that has no events, samples or Sensors: from one result to the next,
# as ``Switching.step`` takes them, until a step would leave that path. The numbers are those of
# the Python code to the last bit: every sum is taken in the order that code writes it out.
#
# The stages hold ``total`` numbers: the ``n`` unknowns, then the ``extra`` quantities whose
# rates the model reads, as ``Stages`` holds them.

# Positions in the ``stage`` numbers: what the steps by stages carry from one step to the next
# (NaN where Python has None), what they are given, and what they took.
(G_MASS, G_FACTORED, G_FRESH, G_CONTRACTION, G_OPENING, G_ARRIVED, G_BEGUN, G_EVALUATED, G_LAST,
 G_LAST_SIZE, G_STRIDE, G_BEFORE_ERROR, G_BEFORE_SIZE, G_LID0, G_LID1, G_LID2, G_ACCURACY, G_LEAST,
 G_TAKEN, G_ATTEMPTS, G_EVALUATIONS, G_MATRICES, G_SETTLES, G_SOLVES, G_WORST, G_ERROR, G_KEPT,
 G_SETTLE_BACKED, G_KEPT_BEFORE, G_STAGE_BACKED, G_READS, G_PLAIN, G_UNFINISHED, G_NESTED,
 G_HEIGHTS) = range(35)
# Switches that compiled code locates: where the last one it found was, the trial steps of the
# searches, the switches inside the step the general loop was to take, the shortest step
# ``limit_timestep`` takes, the rows of the table of switches, whether the code locates switches
# (1 only to find where, 2 to take them too), and whether the guards were kept at no time before.
(G_FOUND, G_PROBES, G_EVENTS_IN, G_FLOOR, G_SWITCHES, G_SEARCH, G_NO_HISTORY) = range(35, 42)
# Where Python worked out the rates itself, after a switch or a sample (``Control.given``).
G_GIVEN = 42
# Where switches are taken beside a consistency solve that solves unknowns: how many sets of commands the
# table of its matrices holds, whether it was kept where the result began, and how many it held then.
(G_MODES, G_TABLE_BACKED, G_MODES_BEFORE) = range(43, 46)
# Whether the matrices of the consistency solve were forgotten, as where a full history ends a run.
G_FORGOT = 46
# Which unknowns keep their values in a consistency solve, asked of the rates (``Switching._asked``): the
# look-ahead span of the probe, and what ``carried.kept_values`` remembers between solves.
(G_ASK_SPAN, G_TOGETHER, G_SKIPPED) = range(47, 50)
# Whether the matrices are those of ``Stages.worn``.
G_WORN = 50
G_COUNT = 51
# Why a run of steps by stages stopped, beside ``FULL``, ``STOPPED`` and ``ENTRY``: Python looks at
# the steps, or a full history keeps the result a switch was taken in as the end of a run.
STAGES = 5
SWITCHED = 6
# A row of the table of switches: the time, the Sequence, its command before and after, where it
# last switched and was probed at before, and the pass of the commands at that time.
SWITCH_ROW = 7

# The constants of ``stages``, as single numbers.
_T0, _T1, _T2 = (float(value) for value in TIMES)
(_V00, _V01, _V02), (_V10, _V11, _V12), (_V20, _V21, _V22) = ([float(value) for value in row] for row in INVERSE)
(_P00, _P01, _P02), (_P10, _P11, _P12), (_P20, _P21, _P22) = ([float(value) for value in row] for row in SPLIT)
(_B00, _B01, _B02), (_B10, _B11, _B12), (_B20, _B21, _B22) = ([float(value) for value in row] for row in SPLIT_BACK)
_E0, _E1, _E2 = (float(value) for value in ESTIMATE)
_W0, _W1, _W2 = (float(value) for value in WEIGHTS)
_H0, _H1, _H2 = (float(value) for value in _THIRD)
_L0, _L1, _L2 = (float(value) for value in _SLOPE_ERROR)
_REAL, _NEAR, _ACROSS = float(REAL), float(PAIR_REAL), float(PAIR_IMAG)
_WIDE = float(_SPREAD)
_FEW_STAGES = _FEW


def _larger(a, b):
    """``np.maximum``: ``a`` where it is not below ``b`` or not a number."""
    return a if a >= b or a != a else b


def _clipped(value, lower, upper):
    """``np.clip``, which keeps a NaN and takes a bound where the value only equals it."""
    if value != value:
        return value
    low = value if value > lower else lower
    return low if low < upper else upper


def _stage_point(plan, x, time, rates, rows, stored, sources):
    """``Switching.evaluate``: 0; 1 where the model cannot be evaluated there; 2 where Python must.

    Where the model reads rates, it reads ``rates``, and ``sources`` are the quantities they are the rates of.
    """
    values = drivers.buffer("values")
    for q in drivers.passes(plan.extra):
        values[plan.rate_slots[q]] = rates[q]
    values[plan.clock] = time
    if plan.has_commands:
        if drivers.call(plan.commands) != 0:
            return 2
    point = drivers.buffer("x")
    for j in drivers.passes(plan.n):
        point[j] = x[j]
    status = drivers.call(plan.plain)
    if status == _PYTHON:
        return 2
    if status != 0:
        return 1
    out = drivers.buffer("out")
    for i in drivers.passes(plan.n):
        rows[i] = out[i]
    if plan.extra > 0:
        if drivers.call(plan.restart) != 0:
            return 2
        for q in drivers.passes(plan.extra):
            sources[q] = values[plan.source_slots[q]]
    for q in drivers.passes(plan.stored_count):
        stored[q] = values[plan.stored_slots[q]]
    return 0


def _stage_matrices(plan, values, time, rows, stored, sources, rates, against, lower, upper, size, integrated,
                    mass, slopes, rated, sourced, follows):
    """``Stages._matrices``: 0; 1 where the model cannot be evaluated around ``values``; 2 for Python."""
    n = plan.n
    e = plan.extra
    total = plan.total
    k = plan.stored_count
    probe = drivers.zeros(n)
    found = drivers.zeros(n)
    found_stored = drivers.zeros(plan.stored_count)
    found_sources = drivers.zeros(plan.extra_width)
    moved = drivers.zeros(plan.extra_width)
    for j in drivers.passes(n):
        probe[j] = values[j]
    for i in drivers.passes(total):
        for j in drivers.passes(total):
            mass[i, j] = 0.0
            slopes[i, j] = 0.0
    for j in drivers.passes(n):
        step = _DIFFERENCE * against[j]
        if values[j] + step > upper[j]:
            step = -step
        probe[j] = values[j] + step
        status = _stage_point(plan, probe, time, rates, found, found_stored, found_sources)
        if status == 2:
            return 2
        if status == 1:
            # A point the model cannot be evaluated at, as past the end of a table: the other way.
            probe[j] = values[j] - step
            if not probe[j] >= lower[j]:
                return 1
            status = _stage_point(plan, probe, time, rates, found, found_stored, found_sources)
            if status != 0:
                return status
        step = probe[j] - values[j]
        for i in drivers.passes(n):
            slopes[i, j] = (found[i] - rows[i]) / step
        for q in drivers.passes(k):
            mass[plan.stage_rows[q], j] = (found_stored[q] - stored[q]) / step
        for q in drivers.passes(e):
            slopes[n + q, j] = (found_sources[q] - sources[q]) / step
        probe[j] = values[j]
    for p in drivers.passes(e):
        # The size of a rate: its own, or that of its quantity over the step.
        step = _DIFFERENCE * max(abs(rates[p]), against[n + p] / size)
        for q in drivers.passes(e):
            moved[q] = rates[q]
        moved[p] += step
        status = _stage_point(plan, probe, time, moved, found, found_stored, found_sources)
        if status == 2:
            return 2
        if status == 1:
            moved[p] = rates[p] - step
            status = _stage_point(plan, probe, time, moved, found, found_stored, found_sources)
            if status != 0:
                return status
        apart = moved[p] - rates[p]
        for i in drivers.passes(n):
            rated[i, p] = (found[i] - rows[i]) / apart
        for q in drivers.passes(e):
            sourced[q, p] = (found_sources[q] - sources[q]) / apart
        slopes[n + p, n + p] = -1.0
    for i in drivers.passes(total):
        for j in drivers.passes(total):
            if not math.isfinite(mass[i, j]) or not math.isfinite(slopes[i, j]):
                return 1
    for i in drivers.passes(n):
        for p in drivers.passes(e):
            if not math.isfinite(rated[i, p]):
                return 1
    for q in drivers.passes(e):
        for p in drivers.passes(e):
            if not math.isfinite(sourced[q, p]):
                return 1
    # An equation that is not integrated and reads only rates of quantities that the integrated
    # States give follows the rates, and sets none; see ``Stages._matrices``.
    through = drivers.zeros(n)
    for i in drivers.passes(n):
        largest = drivers.zero()
        for j in drivers.passes(n):
            value = drivers.zero()
            if e > 0:
                value = rated[i, 0] * slopes[n, j]
                for p in drivers.span(1, e):
                    value = value + rated[i, p] * slopes[n + p, j]
            through[j] = value
            largest = _larger(largest, abs(value))
        own = False
        reads = False
        for j in drivers.passes(n):
            if integrated[j] == 0.0 and abs(through[j]) > 1.0e-9 * largest:
                own = True
        for p in drivers.passes(e):
            if rated[i, p] != 0.0:
                reads = True
        follows[i] = 1.0 if integrated[i] == 0.0 and reads and not own else 0.0
    return 0


def _stage_mass(plan, mass, rated, sourced, integrated, size, i, j):
    """The mass matrix of a step of ``size``: a rate is the change of its quantity over the step."""
    n = plan.n
    if j < n:
        return mass[i, j]
    if i < n:
        block = -rated[i, j - n]
        return block / size if integrated[i] == 0.0 else block
    return -sourced[i - n, j - n] / size


def _stage_factor(plan, size, mass, slopes, rated, sourced, real, real_piv, big, big_piv, integrated):
    """``Stages._factor``: the two systems of a step of ``size``; False where one of them is singular."""
    total = plan.total
    for i in drivers.passes(total):
        for j in drivers.passes(total):
            scaled = slopes[i, j] * size if integrated[i] != 0.0 else slopes[i, j]
            real[j, i] = _REAL * _stage_mass(plan, mass, rated, sourced, integrated, size, i, j) - scaled
    if drivers.lu_factor(real, real_piv) != 0:
        return False
    for i in drivers.passes(total):
        for j in drivers.passes(total):
            if not math.isfinite(real[i, j]):
                return False
    if total <= _FEW_STAGES:
        # The three stages as one system: ``kron(INVERSE, mass) - kron(eye(3), slopes)``.
        for i in drivers.passes(total):
            for j in drivers.passes(total):
                scaled = slopes[i, j] * size if integrated[i] != 0.0 else slopes[i, j]
                on = 1.0 * scaled
                off = 0.0 * scaled
                m = _stage_mass(plan, mass, rated, sourced, integrated, size, i, j)
                big[j, i] = _V00 * m - on
                big[total + j, i] = _V01 * m - off
                big[2 * total + j, i] = _V02 * m - off
                big[j, total + i] = _V10 * m - off
                big[total + j, total + i] = _V11 * m - on
                big[2 * total + j, total + i] = _V12 * m - off
                big[j, 2 * total + i] = _V20 * m - off
                big[total + j, 2 * total + i] = _V21 * m - off
                big[2 * total + j, 2 * total + i] = _V22 * m - on
    else:
        # The complex system as a real one of twice the size: its real parts, then the others.
        for i in drivers.passes(total):
            for j in drivers.passes(total):
                scaled = slopes[i, j] * size if integrated[i] != 0.0 else slopes[i, j]
                m = _stage_mass(plan, mass, rated, sourced, integrated, size, i, j)
                near = _NEAR * m - scaled
                across = _ACROSS * m
                big[j, i] = near
                big[total + j, i] = -across
                big[j, total + i] = across
                big[total + j, total + i] = near
    if drivers.lu_factor(big, big_piv) != 0:
        return False
    for i in drivers.passes(plan.big):
        for j in drivers.passes(plan.big):
            if not math.isfinite(big[i, j]):
                return False
    return True


def _stage_move(plan, right, move, real, real_piv, big, big_piv, blocks):
    """The move of Newton on the stages from what their equations leave, ``right``."""
    total = plan.total
    if plan.stage_blocks:
        first = drivers.zeros(plan.total)
        near = drivers.zeros(plan.total)
        across = drivers.zeros(plan.total)
        for i in drivers.passes(total):
            r0, r1, r2 = right[0, i], right[1, i], right[2, i]
            first[i] = (_B00 * r0 + _B01 * r1) + _B02 * r2
            near[i] = (_B10 * r0 + _B11 * r1) + _B12 * r2
            across[i] = (_B20 * r0 + _B21 * r1) + _B22 * r2
        _stage_blocks_solve(plan, blocks, real_piv, first, first, False)
        _stage_blocks_solve(plan, blocks, big_piv, near, across, True)
        for i in drivers.passes(total):
            f, re, im = first[i], near[i], across[i]
            move[0, i] = (_P00 * f + _P01 * re) + _P02 * im
            move[1, i] = (_P10 * f + _P11 * re) + _P12 * im
            move[2, i] = (_P20 * f + _P21 * re) + _P22 * im
        return
    rhs = drivers.zeros(plan.big)
    if total <= _FEW_STAGES:
        for a in drivers.passes(3):
            for i in drivers.passes(total):
                rhs[a * total + i] = right[a, i]
        drivers.lu_solve(big, big_piv, rhs)
        for a in drivers.passes(3):
            for i in drivers.passes(total):
                move[a, i] = rhs[a * total + i]
        return
    first = drivers.zeros(plan.total)
    for i in drivers.passes(total):
        r0, r1, r2 = right[0, i], right[1, i], right[2, i]
        first[i] = (_B00 * r0 + _B01 * r1) + _B02 * r2
        rhs[i] = (_B10 * r0 + _B11 * r1) + _B12 * r2
        rhs[total + i] = (_B20 * r0 + _B21 * r1) + _B22 * r2
    drivers.lu_solve(real, real_piv, first)
    drivers.lu_solve(big, big_piv, rhs)
    for i in drivers.passes(total):
        f, re, im = first[i], rhs[i], rhs[total + i]
        move[0, i] = (_P00 * f + _P01 * re) + _P02 * im
        move[1, i] = (_P10 * f + _P11 * re) + _P12 * im
        move[2, i] = (_P20 * f + _P21 * re) + _P22 * im


# Rows of ``s_blocks`` where the stages are held in blocks, as the plain step loop holds its matrix
# (``plan.stage_blocks``): the entries of the pattern of the mass matrix and of the slopes, then the
# bands and the entries left of them of the real system, then the real and the imaginary parts of
# those of the pair. Their pivots are in ``s_real_piv`` and ``s_big_piv``.
B_MASS, B_SLOPES, B_REAL, B_PAIR, B_PAIR_IM = range(5)


def _stage_entries(plan, values, time, rows, stored, against, lower, upper, blocks, follows, made):
    """``Stages._matrices`` for stages held in blocks: the entries of the pattern into ``blocks``.

    0, 1 or 2 as ``_stage_matrices``, and ``made[0]`` evaluations. Above ``LARGEST`` unknowns the
    columns are moved by groups, as ``Stages._sparse_matrices`` moves them. Below, one at a time, as
    ``Stages._matrices``: a slope that the pattern has no room for leaves the step to Python.
    """
    n = plan.n
    k = plan.stored_count
    probe = drivers.zeros(plan.n)
    steps = drivers.zeros(plan.n)
    found = drivers.zeros(plan.n)
    marks = drivers.zeros(plan.n)
    held = drivers.zeros(plan.n)
    rates = drivers.zeros(plan.extra_width)
    found_stored = drivers.zeros(plan.stored_count)
    found_sources = drivers.zeros(plan.extra_width)
    for q in drivers.passes(k):
        # Where the stored amount of each integrated row is, one past it; 0 for none.
        held[plan.stage_rows[q]] = float(q + 1)
    for j in drivers.passes(n):
        probe[j] = values[j]
        follows[j] = 0.0
    made[0] = 0.0
    if plan.stage_colored:
        for c in drivers.passes(plan.color_count):
            begin = plan.color_starts[c]
            stop = plan.color_starts[c + 1]
            for p in drivers.span(begin, stop):
                j = plan.color_columns[p]
                step = _DIFFERENCE * against[j]
                if values[j] + step > upper[j]:
                    step = -step
                steps[j] = step
                probe[j] = values[j] + step
            status = _stage_point(plan, probe, time, rates, found, found_stored, found_sources)
            made[0] += 1.0
            if status == 2:
                return 2
            if status == 1:
                for p in drivers.span(begin, stop):
                    j = plan.color_columns[p]
                    probe[j] = values[j] - steps[j]
                    if probe[j] < lower[j] or probe[j] > upper[j]:
                        return 1
                status = _stage_point(plan, probe, time, rates, found, found_stored, found_sources)
                made[0] += 1.0
                if status != 0:
                    return status
            for p in drivers.span(begin, stop):
                j = plan.color_columns[p]
                step = probe[j] - values[j]
                for e in drivers.span(plan.column_starts[j], plan.column_starts[j + 1]):
                    i = plan.entry_rows[e]
                    slope = (found[i] - rows[i]) / step
                    mass = 0.0
                    q = int(held[i])
                    if q > 0:
                        mass = (found_stored[q - 1] - stored[q - 1]) / step
                    if not math.isfinite(slope) or not math.isfinite(mass):
                        return 1
                    blocks[B_SLOPES, e] = slope
                    blocks[B_MASS, e] = mass
                probe[j] = values[j]
        return 0
    for j in drivers.passes(n):
        step = _DIFFERENCE * against[j]
        if values[j] + step > upper[j]:
            step = -step
        probe[j] = values[j] + step
        status = _stage_point(plan, probe, time, rates, found, found_stored, found_sources)
        if status == 2:
            return 2
        if status == 1:
            # A point the model cannot be evaluated at, as past the end of a table: the other way.
            probe[j] = values[j] - step
            if not probe[j] >= lower[j]:
                return 1
            status = _stage_point(plan, probe, time, rates, found, found_stored, found_sources)
            if status != 0:
                return status
        step = probe[j] - values[j]
        mark = float(j + 1)
        for e in drivers.span(plan.column_starts[j], plan.column_starts[j + 1]):
            i = plan.entry_rows[e]
            marks[i] = mark
            slope = (found[i] - rows[i]) / step
            mass = 0.0
            q = int(held[i])
            if q > 0:
                mass = (found_stored[q - 1] - stored[q - 1]) / step
            if not math.isfinite(slope) or not math.isfinite(mass):
                return 1
            blocks[B_SLOPES, e] = slope
            blocks[B_MASS, e] = mass
        for i in drivers.passes(n):
            if marks[i] != mark:
                q = int(held[i])
                if found[i] != rows[i]:
                    return 2
                if q > 0:
                    if found_stored[q - 1] != stored[q - 1]:
                        return 2
        probe[j] = values[j]
    made[0] = float(n)
    return 0


def _stage_entry(plan, blocks, size, integrated, e, row):
    """Entry ``e`` of the real system, of the real part of the pair, or of its imaginary part, as ``row`` is 0, 1 or 2."""
    m = blocks[B_MASS, e]
    if row == 2:
        return _ACROSS * m
    slope = blocks[B_SLOPES, e]
    scaled = slope * size if integrated[plan.entry_rows[e]] != 0.0 else slope
    if row == 0:
        return _REAL * m - scaled
    return _NEAR * m - scaled


def _stage_blocks_factor(plan, size, blocks, real_piv, pair_piv, integrated):
    """``_stage_factor`` for stages held in blocks: each block a band, as ``_parts_factor`` holds it."""
    held = plan.band + plan.off_count
    for p in drivers.passes(held):
        blocks[B_REAL, p] = 0.0
        blocks[B_PAIR, p] = 0.0
        blocks[B_PAIR_IM, p] = 0.0
    for e in drivers.passes(plan.entry_count):
        slot = plan.slots[e]
        if slot >= 0:
            blocks[B_REAL, slot] = _stage_entry(plan, blocks, size, integrated, e, 0)
            blocks[B_PAIR, slot] = _stage_entry(plan, blocks, size, integrated, e, 1)
            blocks[B_PAIR_IM, slot] = _stage_entry(plan, blocks, size, integrated, e, 2)
    for q in drivers.passes(plan.off_count):
        e = plan.off[q]
        blocks[B_REAL, plan.band + q] = _stage_entry(plan, blocks, size, integrated, e, 0)
        blocks[B_PAIR, plan.band + q] = _stage_entry(plan, blocks, size, integrated, e, 1)
        blocks[B_PAIR_IM, plan.band + q] = _stage_entry(plan, blocks, size, integrated, e, 2)
    for k in drivers.passes(plan.block_count):
        first = plan.block_starts[k]
        count = plan.block_starts[k + 1] - first
        if not _stage_band(plan, blocks, real_piv, plan.bases[k], first, count, plan.block_lower[k],
                           plan.block_upper[k], False):
            return False
        if not _stage_band(plan, blocks, pair_piv, plan.bases[k], first, count, plan.block_lower[k],
                           plan.block_upper[k], True):
            return False
    for p in drivers.passes(held):
        if not math.isfinite(blocks[B_REAL, p]) or not math.isfinite(blocks[B_PAIR, p]) \
                or not math.isfinite(blocks[B_PAIR_IM, p]):
            return False
    return True


def _stage_band(plan, blocks, piv, base, first, size, kl, ku, pair):
    """``_band_factor`` on a band of the real system, or of the pair where ``pair``; False where it is singular.

    A pivot of the pair is chosen by the sum of the sizes of its two parts, as LAPACK's ``zgbtf2`` chooses it.
    """
    height = 2 * kl + ku + 1
    top = kl + ku
    reach = 0
    for j in drivers.passes(size):
        below = min(kl, size - 1 - j)
        at = base + top + j * height
        best = abs(blocks[B_REAL, at])
        if pair:
            best = abs(blocks[B_PAIR, at]) + abs(blocks[B_PAIR_IM, at])
        chosen = 0
        for i in drivers.span(1, below + 1):
            value = abs(blocks[B_REAL, at + i])
            if pair:
                value = abs(blocks[B_PAIR, at + i]) + abs(blocks[B_PAIR_IM, at + i])
            if value > best:
                best = value
                chosen = i
        piv[first + j] = float(j + chosen)
        if not best > 0.0:
            return False
        reach = max(reach, min(j + ku + chosen, size - 1))
        if pair:
            if chosen != 0:
                for c in drivers.span(j, reach + 1):
                    a = base + top + j - c + c * height
                    kept = blocks[B_PAIR, a]
                    blocks[B_PAIR, a] = blocks[B_PAIR, a + chosen]
                    blocks[B_PAIR, a + chosen] = kept
                    kept = blocks[B_PAIR_IM, a]
                    blocks[B_PAIR_IM, a] = blocks[B_PAIR_IM, a + chosen]
                    blocks[B_PAIR_IM, a + chosen] = kept
            pr = blocks[B_PAIR, at]
            pi = blocks[B_PAIR_IM, at]
            square = pr * pr + pi * pi
            for i in drivers.span(1, below + 1):
                ar = blocks[B_PAIR, at + i]
                ai = blocks[B_PAIR_IM, at + i]
                blocks[B_PAIR, at + i] = (ar * pr + ai * pi) / square
                blocks[B_PAIR_IM, at + i] = (ai * pr - ar * pi) / square
            for c in drivers.span(j + 1, reach + 1):
                u_at = base + top + j - c + c * height
                ur = blocks[B_PAIR, u_at]
                ui = blocks[B_PAIR_IM, u_at]
                if ur != 0.0 or ui != 0.0:
                    for i in drivers.span(1, below + 1):
                        place = u_at + i
                        lr = blocks[B_PAIR, at + i]
                        li = blocks[B_PAIR_IM, at + i]
                        blocks[B_PAIR, place] = blocks[B_PAIR, place] - (lr * ur - li * ui)
                        blocks[B_PAIR_IM, place] = blocks[B_PAIR_IM, place] - (lr * ui + li * ur)
        else:
            if chosen != 0:
                for c in drivers.span(j, reach + 1):
                    a = base + top + j - c + c * height
                    kept = blocks[B_REAL, a]
                    blocks[B_REAL, a] = blocks[B_REAL, a + chosen]
                    blocks[B_REAL, a + chosen] = kept
            pivot = blocks[B_REAL, at]
            for i in drivers.span(1, below + 1):
                blocks[B_REAL, at + i] = blocks[B_REAL, at + i] / pivot
            for c in drivers.span(j + 1, reach + 1):
                u_at = base + top + j - c + c * height
                u = blocks[B_REAL, u_at]
                if u != 0.0:
                    for i in drivers.span(1, below + 1):
                        place = u_at + i
                        blocks[B_REAL, place] = blocks[B_REAL, place] - blocks[B_REAL, at + i] * u
    return True


def _stage_blocks_solve(plan, blocks, piv, real, imag, pair):
    """The solution of the real system, or of the pair where ``pair``, for ``real`` (and ``imag``) by rows, in place by unknowns."""
    n = plan.n
    yr = drivers.zeros(plan.n)
    yi = drivers.zeros(plan.n)
    for k in drivers.passes(plan.block_count):
        first = plan.block_starts[k]
        size = plan.block_starts[k + 1] - first
        for p in drivers.span(first, first + size):
            yr[p] = real[plan.order_rows[p]]
            if pair:
                yi[p] = imag[plan.order_rows[p]]
        for q in drivers.span(plan.off_starts[k], plan.off_starts[k + 1]):
            e = plan.off[q]
            r = plan.row_places[e]
            c = plan.column_places[e]
            if pair:
                lr = blocks[B_PAIR, plan.band + q]
                li = blocks[B_PAIR_IM, plan.band + q]
                yr[r] = yr[r] - (lr * yr[c] - li * yi[c])
                yi[r] = yi[r] - (lr * yi[c] + li * yr[c])
            else:
                yr[r] = yr[r] - blocks[B_REAL, plan.band + q] * yr[c]
        base = plan.bases[k]
        kl = plan.block_lower[k]
        top = kl + plan.block_upper[k]
        height = top + kl + 1
        for j in drivers.passes(size):
            chosen = int(piv[first + j])
            if chosen != j:
                kept = yr[first + j]
                yr[first + j] = yr[first + chosen]
                yr[first + chosen] = kept
                kept = yi[first + j]
                yi[first + j] = yi[first + chosen]
                yi[first + chosen] = kept
            for i in drivers.span(1, min(kl, size - 1 - j) + 1):
                at = base + top + i + j * height
                if pair:
                    lr = blocks[B_PAIR, at]
                    li = blocks[B_PAIR_IM, at]
                    xr = yr[first + j]
                    xi = yi[first + j]
                    yr[first + j + i] = yr[first + j + i] - (lr * xr - li * xi)
                    yi[first + j + i] = yi[first + j + i] - (lr * xi + li * xr)
                else:
                    yr[first + j + i] = yr[first + j + i] - blocks[B_REAL, at] * yr[first + j]
        for back in drivers.passes(size):
            j = size - 1 - back
            at = base + top + j * height
            if pair:
                pr = blocks[B_PAIR, at]
                pi = blocks[B_PAIR_IM, at]
                square = pr * pr + pi * pi
                xr = yr[first + j]
                xi = yi[first + j]
                yr[first + j] = (xr * pr + xi * pi) / square
                yi[first + j] = (xi * pr - xr * pi) / square
                xr = yr[first + j]
                xi = yi[first + j]
                for i in drivers.span(max(0, j - top), j):
                    ur = blocks[B_PAIR, base + top + i - j + j * height]
                    ui = blocks[B_PAIR_IM, base + top + i - j + j * height]
                    yr[first + i] = yr[first + i] - (ur * xr - ui * xi)
                    yi[first + i] = yi[first + i] - (ur * xi + ui * xr)
            else:
                yr[first + j] = yr[first + j] / blocks[B_REAL, at]
                for i in drivers.span(max(0, j - top), j):
                    yr[first + i] = yr[first + i] - blocks[B_REAL, base + top + i - j + j * height] * yr[first + j]
    for p in drivers.passes(n):
        real[plan.order_columns[p]] = yr[p]
        if pair:
            imag[plan.order_columns[p]] = yi[p]


def _stage_solve(plan, real, real_piv, blocks, vector):
    """``vector`` solved in place with the real system of the stages."""
    if plan.stage_blocks:
        _stage_blocks_solve(plan, blocks, real_piv, vector, vector, False)
    else:
        drivers.lu_solve(real, real_piv, vector)


def _stage_line(plan, size, rates, stages):
    """``Stages._line``: the unknowns where the step starts, the quantities whose rates are read on the line of those rates."""
    for a in drivers.passes(3):
        for j in drivers.passes(plan.n):
            stages[a, j] = 0.0
    along = drivers.zeros(3)
    along[0] = _T0
    along[1] = _T1
    along[2] = _T2
    for a in drivers.passes(3):
        for q in drivers.passes(plan.extra):
            stages[a, plan.n + q] = along[a] * (size * rates[q])


def _stage_guess(plan, values, now, size, g, last_values, last_stages, stages, rates):
    """``Stages._guess``: where the stages start from, on the curve through the stages of the last step."""
    total = plan.total
    _stage_line(plan, size, rates, stages)
    if not g[G_LAST] == now:
        return
    for j in drivers.passes(total):
        if last_values[j] != values[j]:
            return
    times = drivers.zeros(3)
    times[0] = _T0
    times[1] = _T1
    times[2] = _T2
    ratio = size / g[G_LAST_SIZE]
    weights = drivers.zeros((3, 3))
    for i in drivers.passes(3):
        at = 1.0 + times[i] * ratio
        for k in drivers.passes(3):
            weight = at / times[k]
            for m in drivers.passes(3):
                if m != k:
                    weight = weight * ((at - times[m]) / (times[k] - times[m]))
            weights[i, k] = weight
    for i in drivers.passes(3):
        weights[i, 2] = weights[i, 2] - 1.0
    finite = True
    for a in drivers.passes(3):
        for j in drivers.passes(total):
            value = (weights[a, 0] * last_stages[0, j] + weights[a, 1] * last_stages[1, j]) \
                + weights[a, 2] * last_stages[2, j]
            stages[a, j] = value
            if not math.isfinite(value):
                finite = False
    if not finite:
        _stage_line(plan, size, rates, stages)


def _stage_rounding(plan, points, size, integrated, rated, sourced, found):
    """``Stages._rounding`` at the three ``points`` of the stages, into ``found``."""
    n = plan.n
    e = plan.extra
    rates = drivers.zeros(plan.extra_width)
    off = drivers.zeros(plan.extra_width)
    for p in drivers.passes(e):
        largest = drivers.zero()
        for a in drivers.passes(3):
            largest = _larger(largest, abs(points[a, n + p]))
        rates[p] = 2.220446049250313e-16 * _WIDE * largest / size
    # A quantity that reads a rate is off by what that is off, and its own rate by that over the step.
    for q in drivers.passes(e):
        total = abs(sourced[q, 0]) * rates[0]
        for p in drivers.span(1, e):
            total = total + abs(sourced[q, p]) * rates[p]
        off[q] = total
    for q in drivers.passes(e):
        rates[q] = rates[q] + _WIDE * off[q] / size
    for q in drivers.passes(e):
        total = abs(sourced[q, 0]) * rates[0]
        for p in drivers.span(1, e):
            total = total + abs(sourced[q, p]) * rates[p]
        found[n + q] = total
    for i in drivers.passes(n):
        total = abs(rated[i, 0]) * rates[0]
        for p in drivers.span(1, e):
            total = total + abs(rated[i, p]) * rates[p]
        found[i] = size * total if integrated[i] != 0.0 else 0.0


def _stage_slopes_off(plan, stages, size, now, g, integrated, last_stages, rated, sourced, real, real_piv, found):
    """``Stages._slopes_off`` into ``found``: nothing where it cannot be told."""
    n = plan.n
    e = plan.extra
    total = plan.total
    for j in drivers.passes(total):
        found[j] = 0.0
    if not g[G_LAST] == now or not g[G_ARRIVED] == now:
        return
    fourth = drivers.zeros(plan.extra_width)
    cube = size ** 3
    before = g[G_LAST_SIZE] ** 3
    for p in drivers.passes(e):
        third = ((_H0 * stages[0, n + p] + _H1 * stages[1, n + p]) + _H2 * stages[2, n + p]) / cube
        last = ((_H0 * last_stages[0, n + p] + _H1 * last_stages[1, n + p]) + _H2 * last_stages[2, n + p]) / before
        fourth[p] = (third - last) / (0.5 * (size + g[G_LAST_SIZE]))
    off = drivers.zeros((3, plan.extra_width))
    for p in drivers.passes(e):
        off[0, p] = _L0 * fourth[p] * cube
        off[1, p] = _L1 * fourth[p] * cube
        off[2, p] = _L2 * fourth[p] * cube
    some = False
    for q in drivers.passes(e):
        for p in drivers.passes(e):
            if sourced[q, p] != 0.0:
                some = True
    if some:
        # A quantity that reads a rate is off by what that rate is off, and its slope by that over the step.
        through = drivers.zeros((3, plan.extra_width))
        for a in drivers.passes(3):
            for q in drivers.passes(e):
                value = off[a, 0] * sourced[q, 0]
                for p in drivers.span(1, e):
                    value = value + off[a, p] * sourced[q, p]
                through[a, q] = value
        for q in drivers.passes(e):
            t0, t1, t2 = through[0, q], through[1, q], through[2, q]
            off[0, q] = off[0, q] + ((_V00 * t0 + _V01 * t1) + _V02 * t2) / size
            off[1, q] = off[1, q] + ((_V10 * t0 + _V11 * t1) + _V12 * t2) / size
            off[2, q] = off[2, q] + ((_V20 * t0 + _V21 * t1) + _V22 * t2) / size
    for i in drivers.passes(n):
        r0 = off[0, 0] * rated[i, 0]
        r1 = off[1, 0] * rated[i, 0]
        r2 = off[2, 0] * rated[i, 0]
        for p in drivers.span(1, e):
            r0 = r0 + off[0, p] * rated[i, p]
            r1 = r1 + off[1, p] * rated[i, p]
            r2 = r2 + off[2, p] * rated[i, p]
        found[i] = size * ((_W0 * r0 + _W1 * r1) + _W2 * r2) if integrated[i] != 0.0 else r2
    drivers.lu_solve(real, real_piv, found)
    for j in drivers.passes(total):
        found[j] = abs(found[j])


def _stage_attempt(plan, now, size, against, accuracy, close, enough, fed, g, lower, upper, bounded, integrated,
                   mass, slopes, rated, sourced, follows, real, real_piv, big, big_piv, blocks, begun_values,
                   begun_rows, begun_amounts, begun_stored, begun_sources, last_values, last_stages, taken, end,
                   stored_end, rates_end, found, counts):
    """``Stages.attempt`` from the point the buffers hold: 0 solved, 1 not, 2 for Python.

    ``against`` holds what each of the ``total`` numbers is judged against. Solved leaves the
    numbers at the end in ``end``, the stored values there in ``stored_end``, the rates there in
    ``rates_end``, and (error, iterations, rate or NaN) in ``found``; ``taken`` holds the stages
    and their changes, for what follows. ``counts`` adds up (evaluations, matrices, iterations).
    """
    n = plan.n
    e = plan.extra
    total = plan.total
    k = plan.stored_count
    values = drivers.buffer("values")
    scalars = drivers.buffer("scalars")
    point = drivers.zeros(plan.total)
    rates = drivers.zeros(plan.extra_width)
    for j in drivers.passes(n):
        point[j] = values[plan.unknowns[j]]
    for q in drivers.passes(e):
        point[n + q] = values[plan.source_slots[q]]
        rates[q] = values[plan.rate_slots[q]]
    evaluations = 0.0
    matrices = 0.0
    status = 0
    # ``route.ready``: the rows of integrated States are their rates, and rates are read as given.
    scalars[0] = -1.0
    for index in drivers.passes(plan.mode_count):
        values[plan.modes[index]] = 1.0 if e > 0 else 0.0
    same = bool(g[G_BEGUN] == now)
    if same:
        for j in drivers.passes(total):
            if begun_values[j] != point[j]:
                same = False
    if not same:
        # Not the point that the last step left, as after a command that changed there.
        g[G_BEGUN] = math.nan
        g[G_FRESH] = 0.0
        g[G_ARRIVED] = math.nan
    jumped = not g[G_ARRIVED] == now
    if not same or (g[G_MASS] == 0.0 and g[G_EVALUATED] == 0.0):
        # The rates where the step starts; those the last step ended with do where no matrix is made.
        rows = drivers.zeros(plan.total)
        amounts = drivers.zeros(plan.stored_count)
        stored = drivers.zeros(plan.stored_count)
        sources = drivers.zeros(plan.extra_width)
        for q in drivers.passes(k):
            amounts[q] = values[plan.stored_slots[q]]
        status = _stage_point(plan, point, now, rates, rows, stored, sources)
        evaluations += 1.0
        if status == 2:
            return 2
        finite = status == 0
        if finite:
            for i in drivers.passes(n):
                if not math.isfinite(rows[i]):
                    finite = False
        if not finite:
            counts[0] += evaluations
            return 1
        g[G_BEGUN] = now
        g[G_EVALUATED] = 1.0
        for j in drivers.passes(total):
            begun_values[j] = point[j]
            begun_rows[j] = rows[j] if j < n else 0.0
        for q in drivers.passes(k):
            begun_amounts[q] = amounts[q]
            begun_stored[q] = stored[q]
        for q in drivers.passes(e):
            begun_sources[q] = sources[q]
    if g[G_MASS] == 0.0:
        g[G_WORN] = 0.0
        if plan.stage_blocks:
            made = drivers.zeros(2)
            status = _stage_entries(plan, point, now, begun_rows, begun_stored, against, lower, upper, blocks,
                                    follows, made)
            evaluations += made[0]
        else:
            status = _stage_matrices(plan, point, now, begun_rows, begun_stored, begun_sources, rates, against,
                                     lower, upper, size, integrated, mass, slopes, rated, sourced, follows)
            evaluations += total
        if status == 2:
            return 2
        if status != 0:
            counts[0] += evaluations
            return 1
        matrices += 1.0
        g[G_MASS] = 1.0
        g[G_FRESH] = 1.0
        g[G_FACTORED] = math.nan
        g[G_CONTRACTION] = math.nan
    if not g[G_FACTORED] == size:
        g[G_FACTORED] = math.nan
        if plan.stage_blocks:
            factored = _stage_blocks_factor(plan, size, blocks, real_piv, big_piv, integrated)
        else:
            factored = _stage_factor(plan, size, mass, slopes, rated, sourced, real, real_piv, big, big_piv,
                                     integrated)
        if not factored:
            counts[0] += evaluations
            counts[1] += matrices
            return 1
        g[G_FACTORED] = size
    stages = drivers.zeros((3, plan.total))
    _stage_guess(plan, point, now, size, g, last_values, last_stages, stages, rates)
    outside = False
    for a in drivers.passes(3):
        for j in drivers.passes(n):
            if point[j] + stages[a, j] < lower[j] or point[j] + stages[a, j] > upper[j]:
                outside = True
    if outside:
        # The curve of the last step leads past a bound: the stages start where the step does.
        _stage_line(plan, size, rates, stages)
    times = drivers.zeros(3)
    times[0] = now + _T0 * size
    times[1] = now + _T1 * size
    times[2] = now + _T2 * size
    change = drivers.zeros((3, plan.total))
    right = drivers.zeros((3, plan.total))
    move = drivers.zeros((3, plan.total))
    before_move = drivers.zeros((3, plan.total))
    points = drivers.zeros((3, plan.total))
    rounding = drivers.zeros(plan.total)
    here = drivers.zeros(plan.total)
    slope = drivers.zeros(plan.extra_width)
    rows_found = drivers.zeros(plan.total)
    stored_found = drivers.zeros(plan.stored_count)
    sources_found = drivers.zeros(plan.extra_width)
    reach = drivers.zeros(plan.total)
    past = 0.0
    known = g[G_CONTRACTION]
    g[G_OPENING] = math.nan
    norm_before = math.nan
    norm = math.nan
    rate = math.nan
    solved = False
    iterations = 0
    for iteration in drivers.passes(_LONGEST):
        iterations = iteration + 1
        for a in drivers.passes(3):
            for q in drivers.passes(e):
                s0, s1, s2 = stages[0, n + q], stages[1, n + q], stages[2, n + q]
                if a == 0:
                    slope[q] = ((_V00 * s0 + _V01 * s1) + _V02 * s2) / size
                elif a == 1:
                    slope[q] = ((_V10 * s0 + _V11 * s1) + _V12 * s2) / size
                else:
                    slope[q] = ((_V20 * s0 + _V21 * s1) + _V22 * s2) / size
            for j in drivers.passes(n):
                here[j] = point[j] + stages[a, j]
            status = _stage_point(plan, here, times[a], slope, rows_found, stored_found, sources_found)
            if status == 2:
                return 2
            if status != 0:
                counts[0] += evaluations
                counts[1] += matrices
                counts[2] += iterations
                return 1
            evaluations += 1.0
            for i in drivers.passes(n):
                right[a, i] = rows_found[i]
            for q in drivers.passes(e):
                right[a, n + q] = (sources_found[q] - point[n + q]) - stages[a, n + q]
            for q in drivers.passes(k):
                change[a, plan.stage_rows[q]] = stored_found[q] - begun_amounts[q]
        # What each stage's equations leave: the rates over the step against the stored change.
        for a in drivers.passes(3):
            for i in drivers.passes(total):
                if integrated[i] != 0.0:
                    right[a, i] = right[a, i] * size
        for i in drivers.passes(total):
            c0, c1, c2 = change[0, i], change[1, i], change[2, i]
            right[0, i] = right[0, i] - ((_V00 * c0 + _V01 * c1) + _V02 * c2)
            right[1, i] = right[1, i] - ((_V10 * c0 + _V11 * c1) + _V12 * c2)
            right[2, i] = right[2, i] - ((_V20 * c0 + _V21 * c1) + _V22 * c2)
        _stage_move(plan, right, move, real, real_piv, big, big_piv, blocks)
        for j in drivers.passes(total):
            largest = drivers.zero()
            for a in drivers.passes(3):
                largest = _larger(largest, abs((point[j] + stages[a, j]) + move[a, j]))
            reach[j] = _larger(against[j], largest)
        if bounded:
            past = drivers.zero()
            for a in drivers.passes(3):
                for j in drivers.passes(n):
                    inside = (_clipped((point[j] + stages[a, j]) + move[a, j], lower[j], upper[j]) - point[j]) \
                        - stages[a, j]
                    past = _larger(past, abs(move[a, j] - inside) / reach[j])
                    move[a, j] = inside
        if e > 0:
            # What rounding leaves in the rates that the stages give is as close as Newton can come.
            for a in drivers.passes(3):
                for j in drivers.passes(total):
                    points[a, j] = (point[j] + stages[a, j]) + move[a, j]
            _stage_rounding(plan, points, size, integrated, rated, sourced, rounding)
            for j in drivers.passes(total):
                reach[j] = _larger(reach[j], rounding[j] / (accuracy * close))
        norm = drivers.zero()
        for a in drivers.passes(3):
            for j in drivers.passes(total):
                norm = _larger(norm, abs(move[a, j]) / (accuracy * reach[j]))
        if not math.isfinite(norm) or not math.isfinite(past):
            break
        if norm == 0.0:
            solved = True
            break
        if norm_before != norm_before:
            for a in drivers.passes(3):
                for j in drivers.passes(total):
                    stages[a, j] = stages[a, j] + move[a, j]
            # One iteration is enough only where the same matrices closed in fast at the step before.
            if known == known and known / (1.0 - known) * norm < close:
                solved = True
                break
            norm_before = norm
            for a in drivers.passes(3):
                for j in drivers.passes(total):
                    before_move[a, j] = move[a, j]
            continue
        rate = norm / norm_before
        if rate < 1.0 and (norm < _NOTHING * close or rate / (1.0 - rate) * norm < close):
            for a in drivers.passes(3):
                for j in drivers.passes(total):
                    stages[a, j] = stages[a, j] + move[a, j]
            solved = True
            break
        most = _LONGEST if jumped and rate < _FAST else _ITERATIONS
        late = True
        if rate < 1.0:
            late = rate ** (most - iterations) / (1.0 - rate) * norm > close
        if rate >= 1.0 or iterations > most or (late and (iterations > 2 or rate >= 0.5)):
            # Newton does not get as close as asked; see ``Stages.attempt``.
            repeats = drivers.zero()
            for a in drivers.passes(3):
                for j in drivers.passes(total):
                    repeats = _larger(repeats, abs(move[a, j] - before_move[a, j]) / (accuracy * reach[j]))
            solved = norm < enough and norm_before < enough and (rate <= _SLOW or not repeats < 0.5 * norm)
            if solved:
                for a in drivers.passes(3):
                    for j in drivers.passes(total):
                        move[a, j] = 0.0
            rate = math.nan
            break
        for a in drivers.passes(3):
            for j in drivers.passes(total):
                stages[a, j] = stages[a, j] + move[a, j]
                before_move[a, j] = move[a, j]
        norm_before = norm
    counts[0] += evaluations
    counts[1] += matrices
    counts[2] += iterations
    if solved and past > _ROUNDING:
        # The stages rest on a bound, which their equations would have them pass.
        solved = False
    if not solved:
        if norm_before == norm_before and norm_before > 0.0:
            g[G_OPENING] = norm / norm_before
        return 1
    if rate == rate:
        g[G_CONTRACTION] = min(max(rate, 1.0e-2), 0.5)
    # The stored values where the stages ended: the last evaluation was one move before them.
    if plan.stage_blocks:
        # The same sums, over the entries of each row in the order of their columns.
        sums = drivers.zeros((3, plan.total))
        for entry in drivers.passes(plan.entry_count):
            i = plan.entry_rows[entry]
            j = plan.entry_columns[entry]
            m = blocks[B_MASS, entry]
            for a in drivers.passes(3):
                sums[a, i] = sums[a, i] + move[a, j] * m
        for a in drivers.passes(3):
            for q in drivers.passes(k):
                i = plan.stage_rows[q]
                change[a, i] = change[a, i] + sums[a, i]
    else:
        for a in drivers.passes(3):
            for q in drivers.passes(k):
                i = plan.stage_rows[q]
                sum_ = move[a, 0] * mass[i, 0]
                for j in drivers.span(1, total):
                    sum_ = sum_ + move[a, j] * mass[i, j]
                change[a, i] = change[a, i] + sum_
    # The error of the step, from a second answer of lower order that the same stages give.
    estimate = drivers.zeros(plan.total)
    for q in drivers.passes(k):
        i = plan.stage_rows[q]
        estimate[i] = size * begun_rows[i] + ((_E0 * change[0, i] + _E1 * change[1, i]) + _E2 * change[2, i])
    if e > 0:
        # That answer has its own slopes for the quantities whose rates the model reads; see ``Stages.attempt``.
        for q in drivers.passes(e):
            lower_slope = -((_E0 * stages[0, n + q] + _E1 * stages[1, n + q]) + _E2 * stages[2, n + q]) / size
            slope[q] = lower_slope - rates[q]
        for i in drivers.passes(n):
            reads = rated[i, 0] * slope[0]
            for p in drivers.span(1, e):
                reads = reads + rated[i, p] * slope[p]
            if integrated[i] != 0.0:
                reads = reads * size
            if (fed and integrated[i] == 0.0) or (not fed and follows[i] != 0.0):
                reads = 0.0
            estimate[i] = estimate[i] + reads
    _stage_solve(plan, real, real_piv, blocks, estimate)
    for j in drivers.passes(total):
        estimate[j] = abs(estimate[j])
    if e > 0:
        _stage_slopes_off(plan, stages, size, now, g, integrated, last_stages, rated, sourced, real, real_piv,
                          rounding)
        for j in drivers.passes(total):
            estimate[j] = _larger(estimate[j], rounding[j])
        for a in drivers.passes(3):
            for j in drivers.passes(total):
                points[a, j] = point[j] + stages[a, j]
        _stage_rounding(plan, points, size, integrated, rated, sourced, rounding)
    error = drivers.zero()
    for j in drivers.passes(total):
        end[j] = point[j] + stages[2, j]
    for j in drivers.passes(n):
        scale = accuracy * _larger(against[j], abs(end[j]))
        if e > 0:
            scale = _larger(scale, rounding[j])
        error = _larger(error, estimate[j] / scale)
    if not math.isfinite(error):
        error = math.inf
    for q in drivers.passes(k):
        stored_end[q] = begun_amounts[q] + change[2, plan.stage_rows[q]]
    for q in drivers.passes(e):
        rates_end[q] = ((_V20 * stages[0, n + q] + _V21 * stages[1, n + q]) + _V22 * stages[2, n + q]) / size
    for a in drivers.passes(3):
        for j in drivers.passes(total):
            taken[a, j] = stages[a, j]
            taken[3 + a, j] = change[a, j]
    found[0] = error
    found[1] = iterations
    found[2] = rate
    return 0


def _stage_keep(plan, flat, mass, slopes, rated, sourced, follows, real, real_piv, big, big_piv, blocks, back):
    """The matrices of the steps by stages into ``flat``, or back from it where ``back``."""
    total = plan.total
    at = 0
    if plan.stage_blocks:
        for r in drivers.passes(5):
            for p in drivers.passes(plan.stage_wide):
                if back:
                    blocks[r, p] = flat[at]
                else:
                    flat[at] = blocks[r, p]
                at += 1
        for j in drivers.passes(total):
            if back:
                real_piv[j] = flat[at]
                big_piv[j] = flat[at + 1]
                follows[j] = flat[at + 2]
            else:
                flat[at] = real_piv[j]
                flat[at + 1] = big_piv[j]
                flat[at + 2] = follows[j]
            at += 3
        return
    for i in drivers.passes(total):
        for j in drivers.passes(total):
            if back:
                mass[i, j] = flat[at]
                slopes[i, j] = flat[at + 1]
                real[i, j] = flat[at + 2]
            else:
                flat[at] = mass[i, j]
                flat[at + 1] = slopes[i, j]
                flat[at + 2] = real[i, j]
            at += 3
        if back:
            real_piv[i] = flat[at]
        else:
            flat[at] = real_piv[i]
        at += 1
    for i in drivers.passes(plan.big):
        for j in drivers.passes(plan.big):
            if back:
                big[i, j] = flat[at]
            else:
                flat[at] = big[i, j]
            at += 1
        if back:
            big_piv[i] = flat[at]
        else:
            flat[at] = big_piv[i]
        at += 1
    for i in drivers.passes(plan.n):
        for p in drivers.passes(plan.extra):
            if back:
                rated[i, p] = flat[at]
            else:
                flat[at] = rated[i, p]
            at += 1
        if back:
            follows[i] = flat[at]
        else:
            flat[at] = follows[i]
        at += 1
    for q in drivers.passes(plan.extra):
        for p in drivers.passes(plan.extra):
            if back:
                sourced[q, p] = flat[at]
            else:
                flat[at] = sourced[q, p]
            at += 1


def _stage_mark(plan, keep_values, keep_previous, keep_second, marks):
    """``Switching.mark`` for what the steps by stages change: the buffers code stores to, and what Python sets."""
    values = drivers.buffer("values")
    previous = drivers.buffer("previous")
    second = drivers.buffer("second")
    for span in drivers.passes(plan.values_count):
        for index in drivers.span(plan.values_starts[span], plan.values_stops[span]):
            keep_values[index] = values[index]
    for span in drivers.passes(plan.previous_count):
        for index in drivers.span(plan.previous_starts[span], plan.previous_stops[span]):
            keep_previous[index] = previous[index]
    for span in drivers.passes(plan.second_count):
        for index in drivers.span(plan.second_starts[span], plan.second_stops[span]):
            keep_second[index] = second[index]
    at = 0
    marks[at] = values[plan.clock]
    at += 1
    for index in drivers.passes(plan.mode_count):
        marks[at] = values[plan.modes[index]]
        at += 1
    for index in drivers.passes(plan.reference_count):
        if plan.references_slot >= 0:
            marks[at] = values[plan.references_slot + index]
        at += 1
    for q in drivers.passes(plan.extra):
        marks[at] = values[plan.rate_slots[q]]
        marks[at + 1] = values[plan.source_slots[q]]
        at += 2
    for index in drivers.passes(plan.restart_count):
        marks[at] = previous[plan.restart_into[index]]
        at += 1
    for index in drivers.passes(plan.second_slot_count):
        marks[at] = second[plan.second_slots[index]]
        at += 1


def _stage_back(plan, keep_values, keep_previous, keep_second, marks, only):
    """``Switching.back`` for what ``_stage_mark`` kept; ``only`` the values, as ``Switching.place`` puts them."""
    values = drivers.buffer("values")
    previous = drivers.buffer("previous")
    second = drivers.buffer("second")
    for span in drivers.passes(plan.values_count):
        for index in drivers.span(plan.values_starts[span], plan.values_stops[span]):
            values[index] = keep_values[index]
    at = 0
    values[plan.clock] = marks[at]
    at += 1
    for index in drivers.passes(plan.mode_count):
        values[plan.modes[index]] = marks[at]
        at += 1
    for index in drivers.passes(plan.reference_count):
        if plan.references_slot >= 0:
            values[plan.references_slot + index] = marks[at]
        at += 1
    for q in drivers.passes(plan.extra):
        values[plan.rate_slots[q]] = marks[at]
        values[plan.source_slots[q]] = marks[at + 1]
        at += 2
    if only:
        return
    for span in drivers.passes(plan.previous_count):
        for index in drivers.span(plan.previous_starts[span], plan.previous_stops[span]):
            previous[index] = keep_previous[index]
    for span in drivers.passes(plan.second_count):
        for index in drivers.span(plan.second_starts[span], plan.second_stops[span]):
            second[index] = keep_second[index]
    for index in drivers.passes(plan.restart_count):
        previous[plan.restart_into[index]] = marks[at]
        at += 1
    for index in drivers.passes(plan.second_slot_count):
        second[plan.second_slots[index]] = marks[at]
        at += 1


def _settle_keep(p, flat, model, matrix, lu, piv, column, scale, raw, back):
    """The matrices of a consistency solve into ``flat``, or back from it where ``back``."""
    at = 0
    for index in drivers.passes(4):
        if back:
            model[index] = flat[at]
        else:
            flat[at] = model[index]
        at += 1
    for i in drivers.passes(p.n):
        for j in drivers.passes(p.n):
            if back:
                matrix[i, j] = flat[at]
                lu[i, j] = flat[at + 1]
                raw[i, j] = flat[at + 2]
            else:
                flat[at] = matrix[i, j]
                flat[at + 1] = lu[i, j]
                flat[at + 2] = raw[i, j]
            at += 3
        if back:
            piv[i] = flat[at]
            column[i] = flat[at + 1]
            scale[i] = flat[at + 2]
        else:
            flat[at] = piv[i]
            flat[at + 1] = column[i]
            flat[at + 2] = scale[i]
        at += 3


def _settle_mode(plan, g, modes):
    """The row of ``modes`` that holds the matrix of the commands in force, -1 where none does."""
    values = drivers.buffer("values")
    found = drivers.zeros(1)
    found[0] = -1.0
    for held_row in drivers.passes(int(g[G_MODES])):
        same = True
        if found[0] >= 0.0:
            same = False
        for i in drivers.passes(plan.event_count):
            if modes[held_row * plan.mode_width + i] != values[plan.command_slots[plan.command_starts[i]]]:
                same = False
        for q in drivers.passes(plan.sample_count):
            # ``Switching._mode`` holds the command of each sampled controller too.
            held_value = values[plan.sample_held[2 * q]]
            kept_value = modes[held_row * plan.mode_width + plan.event_count + q]
            if not (held_value == kept_value or (held_value != held_value and kept_value != kept_value)):
                same = False
        if same:
            found[0] = 1.0 * held_row
    return found[0]


def _ask_rows(plan, p, unknowns, x, rows):
    """``Switching._asked``'s ``evaluate``: the consistency rows with the solved unknowns at ``x``; 0, 1 where the
    model cannot be evaluated there, 2 for Python."""
    point = drivers.buffer("x")
    for j in drivers.passes(plan.n):
        point[j] = unknowns[j]
    for c in drivers.passes(p.n):
        point[p.columns[c]] = x[c]
    status = drivers.call(p.plain)
    if status == _PYTHON:
        return 2
    if status != 0:
        return 1
    out = drivers.buffer("held_out")
    for i in drivers.passes(plan.consistency_rows):
        rows[i] = out[i]
    return 0


def _ask_bases(plan, found):
    """``Switching._asked``'s ``bases``: the quantities whose rates are read, at the last evaluation; 2 for Python."""
    values = drivers.buffer("values")
    if plan.has_probe:
        if drivers.call(plan.probe) != 0:
            return 2
    for b in drivers.passes(plan.ask_width):
        found[b] = values[plan.ask_bases[b]]
    return 0


def _ask_shift(plan, known, changes, span, how):
    """``Switching._asked``'s ``shift``: the rates put back (0), each moved a little (1), or moved by what a
    look-ahead step makes of ``changes`` (2)."""
    values = drivers.buffer("values")
    for r in drivers.passes(plan.ask_count):
        if how == 0:
            values[plan.ask_rates[r]] = known[r]
        elif how == 1:
            values[plan.ask_rates[r]] = known[r] + 1.0e-3 * (abs(known[r]) + 1.0)
        else:
            values[plan.ask_rates[r]] = known[r] + changes[plan.ask_base_of[r]] / span


def _ask_apart(count, factors):
    """``carried.apart``: ``count`` numbers between 1/2 and 1 that follow no rule."""
    seed = 1
    for q in drivers.passes(count):
        seed = 48271 * seed % 2147483647
        factors[q] = 0.5 + 0.5 * (float(seed) / 2147483647.0)


def _stage_asked(plan, p, g, upper, ask_values, ask_previous, ask_second, ask_marks):
    """``Switching._asked`` and ``carried.kept_values``: 0 where no unknown of an equation of its own keeps its
    value in this consistency solve, else 2 for Python, which then takes the result.

    The point is left as it was found, as ``_asked`` leaves it. ``upper`` holds the bounds of the unknowns
    that the solve finds.
    """
    values = drivers.buffer("values")
    n = plan.n
    span = g[G_ASK_SPAN]
    if not span != 0.0:
        return 0
    unknowns = drivers.zeros(n)
    for j in drivers.passes(n):
        unknowns[j] = values[plan.unknowns[j]]
    # Arrays as long as the unknowns: those that the solve finds and those with an equation of their own are some of them.
    x = drivers.zeros(n)
    for c in drivers.passes(p.n):
        x[c] = unknowns[p.columns[c]]
    known = drivers.zeros(plan.ask_count)
    for r in drivers.passes(plan.ask_count):
        known[r] = values[plan.ask_rates[r]]
    rows = drivers.zeros(plan.consistency_rows)
    moved = drivers.zeros(plan.consistency_rows)
    direct = drivers.zeros(plan.consistency_rows)
    through = drivers.zeros(plan.consistency_rows)
    start = drivers.zeros(plan.ask_width)
    found = drivers.zeros(plan.ask_width)
    changes = drivers.zeros(plan.ask_width)
    trial = drivers.zeros(n)
    reading = drivers.zeros(n)
    steps = drivers.zeros(n)
    _stage_mark(plan, ask_values, ask_previous, ask_second, ask_marks)
    result = 0
    status = _ask_rows(plan, p, unknowns, x, rows)
    g[G_SETTLES] += 1.0
    finite = status == 0
    if status == 2:
        result = 2
    if finite:
        for i in drivers.passes(plan.consistency_rows):
            if not math.isfinite(rows[i]):
                finite = False
    if finite:
        # ``carried.kept_values``.
        if _ask_bases(plan, start) != 0:
            result = 2
        count = 0
        if result == 0:
            _ask_shift(plan, known, changes, span, 1)
            status = _ask_rows(plan, p, unknowns, x, moved)
            g[G_SETTLES] += 1.0
            _ask_shift(plan, known, changes, span, 0)
            if status == 2:
                result = 2
            spread = status == 0
            if spread:
                for i in drivers.passes(plan.consistency_rows):
                    if not math.isfinite(moved[i]):
                        spread = False
            for q in drivers.passes(p.pair_count):
                reading[q] = 0.0
                if not spread or moved[p.pair_rows[q]] != rows[p.pair_rows[q]]:
                    reading[q] = 1.0
                    count += 1
        if result == 0 and count > 0:
            for q in drivers.passes(p.pair_count):
                if reading[q] != 0.0:
                    column = p.pair_columns[q]
                    step = _ASK_STEP * max(abs(x[column]), 1.0)
                    steps[q] = -step if x[column] + step > upper[column] else step
            asked = True
            if count > 1 and g[G_TOGETHER] != 0.0:
                # All of them at once: where no quantity whose rate is read changes, none reaches an equation through a rate.
                # Each moves by a part of its step of its own, so that no two moves cancel in a quantity (``carried.apart``).
                factors = drivers.zeros(n)
                _ask_apart(p.pair_count, factors)
                for c in drivers.passes(p.n):
                    trial[c] = x[c]
                for q in drivers.passes(p.pair_count):
                    if reading[q] != 0.0:
                        column = p.pair_columns[q]
                        trial[column] = trial[column] + steps[q] * factors[q]
                status = _ask_rows(plan, p, unknowns, trial, direct)
                g[G_SETTLES] += 1.0
                held = False
                if status == 2:
                    result = 2
                elif status == 0:
                    if _ask_bases(plan, found) != 0:
                        result = 2
                    else:
                        held = True
                        for b in drivers.passes(plan.ask_width):
                            if found[b] != start[b]:
                                held = False
                g[G_TOGETHER] = 1.0 if held else 0.0
                if held:
                    asked = False
            elif count > 1:
                # Every eighth time it is asked all the same.
                g[G_SKIPPED] += 1.0
                if g[G_SKIPPED] >= 8.0:
                    g[G_SKIPPED] = 0.0
                    g[G_TOGETHER] = 1.0
            for q in drivers.passes(p.pair_count if result == 0 and asked else 0):
                if reading[q] != 0.0 and result == 0:
                    row = p.pair_rows[q]
                    column = p.pair_columns[q]
                    for c in drivers.passes(p.n):
                        trial[c] = x[c]
                    trial[column] = x[column] + steps[q]
                    status = _ask_rows(plan, p, unknowns, trial, direct)
                    g[G_SETTLES] += 1.0
                    if status == 2:
                        result = 2
                    elif status == 0 and math.isfinite(direct[row]):
                        if _ask_bases(plan, found) != 0:
                            result = 2
                        else:
                            any_change = False
                            for b in drivers.passes(plan.ask_width):
                                changes[b] = found[b] - start[b]
                                if changes[b] != 0.0:
                                    any_change = True
                            if any_change:
                                _ask_shift(plan, known, changes, span, 2)
                                status = _ask_rows(plan, p, unknowns, x, through)
                                g[G_SETTLES] += 1.0
                                _ask_shift(plan, known, changes, span, 0)
                                if status == 2:
                                    result = 2
                                elif status == 0 and math.isfinite(through[row]):
                                    if abs(through[row] - rows[row]) > abs(direct[row] - rows[row]):
                                        # This unknown keeps its value: Python's consistency solve takes it.
                                        result = 2
    _stage_back(plan, ask_values, ask_previous, ask_second, ask_marks, False)
    return result


def _stage_settle(plan, p, end, rtol, g, numbers, base, s_lower, s_upper, s_mask, s_row, s_residual,
                  model, matrix, lu, piv, column, scale, raw, kept, kept_before, modes, modes_back,
                  ask_values, ask_previous, ask_second, ask_marks):
    """``Switching._settle`` at the end of a step by stages: 0 where it holds, 1 where not, 2 for Python."""
    values = drivers.buffer("values")
    previous = drivers.buffer("previous")
    scalars = drivers.buffer("scalars")
    count = plan.reference_count
    references = drivers.zeros(plan.reference_count)
    for index in drivers.passes(count):
        slot = plan.reference_slots[index]
        references[index] = values[slot] if slot >= 0 else 0.0
        if slot >= 0 and not math.isfinite(references[index]):
            return 1
    # ``_context(0.0, True)``.
    scalars[0] = 0.0
    for index in drivers.passes(plan.mode_count):
        values[plan.modes[index]] = 1.0
    values[plan.clock] = end
    if plan.references_slot >= 0:
        for index in drivers.passes(count):
            slot = plan.reference_slots[index]
            values[plan.references_slot + index] = references[index] if slot >= 0 else math.nan
    if plan.has_commands:
        if drivers.call(plan.commands) != 0:
            return 2
    worst = drivers.zero()
    error = drivers.zero()
    if not plan.has_settle:
        # No unknown to solve: the components are evaluated at the point, and the rows checked.
        point = drivers.buffer("x")
        for j in drivers.passes(plan.n):
            point[j] = values[plan.unknowns[j]]
        status = drivers.call(plan.plain)
        g[G_SETTLES] += 1.0
        if status == _PYTHON:
            return 2
        if status != 0:
            return 1
        out = drivers.buffer("held_out")
        for i in drivers.passes(plan.consistency_rows):
            error = _larger(error, abs(out[i]))
        worst = error
        if not math.isfinite(error) or error > rtol:
            return 1
    else:
        if plan.ask_count > 0 and p.pair_count > 0:
            # ``Switching._asked``: where an unknown would keep its value, Python takes the result.
            asked = _stage_asked(plan, p, g, s_upper, ask_values, ask_previous, ask_second, ask_marks)
            if asked != 0:
                return 2
        for j in drivers.passes(plan.n):
            base[j] = values[plan.unknowns[j]]
        for q in drivers.passes(p.pair_count):
            base[plan.n + q] = math.nan
        for index in drivers.passes(7):
            numbers[index] = 0.0
        numbers[S_RTOL] = rtol
        # The matrix of the last consistency solve that iterated starts this one; where switches are taken
        # here, the last one under the commands in force (``Switching._settle_rows``, ``mode_models``).
        # The row of the table, held as a number as the table's are.
        at_row = drivers.zeros(1)
        at_row[0] = -1.0
        if plan.settle_modes > 0:
            at_row[0] = _settle_mode(plan, g, modes)
        row = int(at_row[0])
        if plan.settle_modes > 0:
            if at_row[0] >= 0.0:
                for index in drivers.passes(plan.settle_flat):
                    kept[index] = modes[row * plan.mode_width + plan.event_count + plan.sample_count + index]
                _settle_keep(p, kept, model, matrix, lu, piv, column, scale, raw, True)
            else:
                for index in drivers.passes(4):
                    model[index] = 0.0
        elif g[G_KEPT] != 0.0:
            _settle_keep(p, kept, model, matrix, lu, piv, column, scale, raw, True)
        else:
            for index in drivers.passes(4):
                model[index] = 0.0
        _settle_at(p, numbers, base, s_lower, s_upper, s_mask, s_row, s_residual, model, matrix, lu, piv, column,
                   scale, raw)
        g[G_SETTLES] += numbers[S_CALLS]
        if numbers[S_STATUS] == SOLVED and numbers[S_ITERATED] != 0.0 and plan.settle_modes > 0:
            if at_row[0] < 0.0:
                if g[G_MODES] >= plan.settle_modes:
                    # More sets of commands than the code holds: Python takes the result.
                    return 2
            if g[G_TABLE_BACKED] == 0.0:
                # What the table held before this result, to put back where it leaves this path.
                drivers.copy(modes_back, modes, 0, plan.settle_modes * plan.mode_width)
                g[G_MODES_BEFORE] = g[G_MODES]
                g[G_TABLE_BACKED] = 1.0
            if at_row[0] < 0.0:
                at_row[0] = g[G_MODES]
                g[G_MODES] += 1.0
            row = int(at_row[0])
            if at_row[0] == g[G_MODES] - 1.0 and row >= 0:
                for i in drivers.passes(plan.event_count):
                    modes[row * plan.mode_width + i] = values[plan.command_slots[plan.command_starts[i]]]
                for q in drivers.passes(plan.sample_count):
                    modes[row * plan.mode_width + plan.event_count + q] = values[plan.sample_held[2 * q]]
            _settle_keep(p, kept, model, matrix, lu, piv, column, scale, raw, False)
            for index in drivers.passes(plan.settle_flat):
                modes[row * plan.mode_width + plan.event_count + plan.sample_count + index] = kept[index]
        elif numbers[S_STATUS] == SOLVED and numbers[S_ITERATED] != 0.0:
            if g[G_SETTLE_BACKED] == 0.0:
                # What was kept before this step, to put back where it leaves this path.
                drivers.copy(kept_before, kept, 0, plan.settle_flat)
                g[G_KEPT_BEFORE] = g[G_KEPT]
                g[G_SETTLE_BACKED] = 1.0
            _settle_keep(p, kept, model, matrix, lu, piv, column, scale, raw, False)
            g[G_KEPT] = 2.0
        error = numbers[S_ERROR]
        if numbers[S_STATUS] != SOLVED or not math.isfinite(error) or error > rtol:
            return 1
        for i in drivers.passes(p.m):
            worst = _larger(worst, abs(s_residual[i]))
    for index in drivers.passes(count):
        slot = plan.reference_slots[index]
        if slot < 0:
            continue
        value = values[slot]
        fixed = False
        for item in drivers.passes(plan.fixed_count):
            if plan.fixed[item] == index:
                fixed = True
        reference = references[index]
        tolerance = 0.0 if fixed else rtol * max(abs(reference), 1.0)
        if not math.isfinite(value) or abs(value - reference) > tolerance:
            return 1
    g[G_WORST] = worst
    g[G_ERROR] = error
    g[G_SOLVES] += 1.0
    # The right limit replaces the accepted point; it is not another step.
    if plan.has_formula:
        if drivers.call(plan.formula) != 0:
            return 2
    for index in drivers.passes(plan.restart_count):
        previous[plan.restart_into[index]] = values[plan.restart_from[index]]
    if plan.extra > 0:
        if drivers.call(plan.restart) != 0:
            return 2
    return 0




def _stage_hold(plan, g, held, peaks, heights, begun_values, begun_rows, begun_amounts, begun_stored, begun_sources,
                last_values, last_stages, back):
    """What the steps by stages carry, into ``held`` where a result begins, or back from it where ``back``."""
    n = plan.n
    k = plan.stored_count
    e = plan.extra
    total = plan.total
    at = 0
    for index in drivers.passes(G_COUNT):
        if back:
            g[index] = held[at]
        else:
            held[at] = g[index]
        at += 1
    for j in drivers.passes(total):
        if back:
            begun_values[j] = held[at]
            begun_rows[j] = held[at + 1]
            last_values[j] = held[at + 2]
            last_stages[0, j] = held[at + 3]
            last_stages[1, j] = held[at + 4]
            last_stages[2, j] = held[at + 5]
        else:
            held[at] = begun_values[j]
            held[at + 1] = begun_rows[j]
            held[at + 2] = last_values[j]
            held[at + 3] = last_stages[0, j]
            held[at + 4] = last_stages[1, j]
            held[at + 5] = last_stages[2, j]
        at += 6
    for j in drivers.passes(n):
        if back:
            peaks[j] = held[at]
        else:
            held[at] = peaks[j]
        at += 1
    for q in drivers.passes(k):
        if back:
            begun_amounts[q] = held[at]
            begun_stored[q] = held[at + 1]
        else:
            held[at] = begun_amounts[q]
            held[at + 1] = begun_stored[q]
        at += 2
    for q in drivers.passes(e):
        if back:
            begun_sources[q] = held[at]
            heights[q] = held[at + 1]
        else:
            held[at] = begun_sources[q]
            held[at + 1] = heights[q]
        at += 2


# ---- Switches located in compiled code; see ``Switching._event_step`` -----------------------
def _event_guards(plan, guards):
    """``Switching._guards``: the guard inputs of each event Sequence at the buffers' point, into ``guards``; 1 where they cannot be had."""
    values = drivers.buffer("values")
    if drivers.call(plan.inputs) != 0:
        return 1
    for q in drivers.passes(plan.guard_width):
        guards[q] = values[plan.guard_inputs[q]]
    return 0


def _event_asking(plan, guards, requested):
    """How many event Sequences ask for another command with ``guards``, at the times already given them; -1 for Python.

    The command each one asks for is put in ``requested``, NaN where it asks for none.
    """
    values = drivers.buffer("values")
    for q in drivers.passes(plan.guard_width):
        values[plan.ask_inputs[q]] = guards[q]
    if drivers.call(plan.asks) != 0:
        return -1
    asking = 0
    for i in drivers.passes(plan.event_count):
        requested[i] = math.nan
        if values[plan.ask_changes[i]] != 0.0:
            requested[i] = values[plan.ask_requests[i]]
            asking += 1
    return asking


def _event_requests(plan, time, guards, limits, requested):
    """``SequenceSwitches._requests_from``: ``_event_asking`` at ``time``.

    A Sequence that switched within the clock's resolution of ``time`` is asked at the later
    of ``time`` and the time it was probed at; ``limits`` holds both for each.
    """
    values = drivers.buffer("values")
    for i in drivers.passes(plan.event_count):
        values[plan.ask_times[i]] = time
        if limits[2 * i] == limits[2 * i] and abs(time - limits[2 * i]) <= _resolution(time, limits[2 * i]):
            values[plan.ask_times[i]] = max(time, limits[2 * i + 1])
    return _event_asking(plan, guards, requested)


def _event_bend(plan, low_guards, high_guards, third_guards, low, high, third, bends):
    """``SwitchSearch._bend``, into ``bends``: zeros for a Sequence whose guards are not all numbers."""
    f = (third - low) / (high - low)
    for i in drivers.passes(plan.event_count):
        whole = True
        for q in drivers.span(plan.event_starts[i], plan.event_starts[i + 1]):
            line = low_guards[q] + f * (high_guards[q] - low_guards[q])
            bends[q] = (third_guards[q] - line) / (f * (1.0 - f))
            if not math.isfinite(bends[q]):
                whole = False
        if not whole:
            for q in drivers.span(plan.event_starts[i], plan.event_starts[i + 1]):
                bends[q] = 0.0


def _event_instant(plan, low_guards, high_guards, bends, low, high, use, least):
    """``SequenceSwitches._predict_time`` on the code of the Sequences that ``use`` names; NaN for Python.

    The instant is no nearer to an end than the part ``least`` of the way.
    """
    values = drivers.buffer("values")
    used_any = 0.0
    for i in drivers.passes(plan.event_count):
        values[plan.instant_uses[i]] = use[i]
        for q in drivers.span(plan.event_starts[i], plan.event_starts[i + 1]):
            if not math.isfinite(low_guards[q]) or not math.isfinite(high_guards[q]):
                values[plan.instant_uses[i]] = 0.0
        if values[plan.instant_uses[i]] != 0.0:
            for q in drivers.span(plan.event_starts[i], plan.event_starts[i + 1]):
                values[plan.instant_lows[q]] = low_guards[q]
                values[plan.instant_highs[q]] = high_guards[q]
                values[plan.instant_bends[q]] = bends[q]
            used_any = 1.0
    fraction = 0.5
    if used_any != 0.0:
        values[plan.instant_low_time] = low
        values[plan.instant_high_time] = high
        if drivers.call(plan.instant) != 0:
            return math.nan
        fraction = values[plan.instant_fraction]
        if not fraction <= 1.0:
            fraction = 0.5
    return low + min(1.0 - least, max(least, fraction)) * (high - low)


def _event_limit(plan, now, dt, floor, shortest, guards, ends, use, requested):
    """``SequenceSwitches.limit_timestep``: ``dt``, or less where the guards foresee a switch inside it; NaN for Python.

    The guards kept before, and their time, are those the memory holds.
    """
    values = drivers.buffer("values")
    before = values[plan.guard_time]
    elapsed = now - before
    if elapsed <= _resolution(now, before):
        return dt
    for q in drivers.passes(plan.guard_width):
        ends[q] = guards[q] + (guards[q] - values[plan.guard_slots[q]]) * dt / elapsed
    for i in drivers.passes(plan.event_count):
        use[i] = 1.0
        for q in drivers.span(plan.event_starts[i], plan.event_starts[i + 1]):
            if not math.isfinite(guards[q]) or not math.isfinite(ends[q]):
                use[i] = 0.0
        values[plan.ask_times[i]] = now
    if _event_asking(plan, guards, requested) < 0:
        return math.nan
    for i in drivers.passes(plan.event_count):
        if requested[i] == requested[i]:
            # It asks for another command already: no switch is foreseen of it.
            use[i] = 0.0
        values[plan.ask_times[i]] = now + dt
    for i in drivers.passes(plan.event_count):
        if use[i] == 0.0:
            # Asked with what it has, where its ends are not numbers.
            for q in drivers.span(plan.event_starts[i], plan.event_starts[i + 1]):
                ends[q] = guards[q]
    if _event_asking(plan, ends, requested) < 0:
        return math.nan
    foreseen = 0.0
    for i in drivers.passes(plan.event_count):
        if requested[i] != requested[i]:
            use[i] = 0.0
        if use[i] != 0.0:
            foreseen = 1.0
    if foreseen == 0.0:
        return dt
    instant = _event_instant(plan, guards, ends, drivers.zeros(plan.guard_width), now, now + dt, use, 0.01)
    if instant != instant:
        return math.nan
    least = max(floor, shortest, _resolution(now, now + dt))
    limited = max(least, 1.25 * (instant - now))
    return limited if dt - limited >= shortest else dt


def _event_probe(plan, probe_time, guards, limits, requested, kept_values, kept_previous, kept_second, kept_marks):
    """``Switching._boundary``: 1 where a command changes at frozen States at ``probe_time``, 0 where none does, 2 for Python.

    Where none does, the buffers are put back as ``kept_marks`` holds them.
    """
    values = drivers.buffer("values")
    scalars = drivers.buffer("scalars")
    _stage_back(plan, kept_values, kept_previous, kept_second, kept_marks, False)
    scalars[0] = 0.0
    for index in drivers.passes(plan.mode_count):
        values[plan.modes[index]] = 1.0
    values[plan.clock] = probe_time
    if plan.has_commands:
        if drivers.call(plan.commands) != 0:
            return 2
    point = drivers.buffer("x")
    for j in drivers.passes(plan.n):
        point[j] = values[plan.unknowns[j]]
    if drivers.call(plan.plain) != 0:
        return 2
    if _event_guards(plan, guards) != 0:
        return 2
    asking = _event_requests(plan, probe_time, guards, limits, requested)
    if asking < 0:
        return 2
    if asking > 0:
        return 1
    _stage_back(plan, kept_values, kept_previous, kept_second, kept_marks, False)
    return 0


def _event_take(plan, p, time, rtol, g, requested, guards, limits, table_of, settle_numbers, settle_base,
                settle_lower, settle_upper, settle_mask, settle_row, settle_residual, settle_model, settle_matrix,
                settle_lu, settle_piv, settle_column, settle_scale, settle_raw, settle_kept, settle_back, settle_modes, settle_modes_back, ask_values, ask_previous, ask_second, ask_marks):
    """``Switching.step`` where a switch was located at ``time``: 0, else 1 for Python.

    The commands that ``requested`` holds are committed and the point is made consistent there,
    and the Sequences are asked again, until none asks for another command. Each switch is a row
    of ``table_of``; ``guards`` are left as they are at the end.
    """
    values = drivers.buffer("values")
    status = 0
    going = 1.0
    asking = 0
    # ``Stages.turned``
    g[G_BEGUN] = math.nan
    for rounds in drivers.passes(33):
        if going != 0.0:
            if rounds == 32:
                # More than 32 command changes at one instant: Python says so.
                status = 1
                going = 0.0
        if going != 0.0:
            # ``_commit_switches``, in the order of the Sequences.
            for i in drivers.passes(plan.event_count):
                if requested[i] == requested[i] and going != 0.0:
                    row = int(g[G_SWITCHES])
                    if row >= plan.switch_room:
                        status = 1
                        going = 0.0
                    else:
                        at = SWITCH_ROW * row
                        table_of[at] = time
                        table_of[at + 1] = i
                        table_of[at + 2] = values[plan.command_slots[plan.command_starts[i]]]
                        table_of[at + 3] = requested[i]
                        table_of[at + 4] = limits[2 * i]
                        table_of[at + 5] = limits[2 * i + 1]
                        table_of[at + 6] = rounds
                        for c in drivers.span(plan.command_starts[i], plan.command_starts[i + 1]):
                            values[plan.command_slots[c]] = requested[i]
                        g[G_SWITCHES] += 1.0
        if going != 0.0:
            if plan.has_commands:
                if drivers.call(plan.commands) != 0:
                    status = 1
                    going = 0.0
        if going != 0.0:
            if _stage_settle(plan, p, time, rtol, g, settle_numbers, settle_base, settle_lower, settle_upper,
                             settle_mask, settle_row, settle_residual, settle_model, settle_matrix, settle_lu,
                             settle_piv, settle_column, settle_scale, settle_raw, settle_kept, settle_back, settle_modes, settle_modes_back, ask_values, ask_previous, ask_second, ask_marks) != 0:
                status = 1
                going = 0.0
        if going != 0.0 and plan.has_sensing:
            # ``Switching.step`` looks at the Sensors after each consistency solve.
            if drivers.call(plan.sensing) != 0:
                status = 1
                going = 0.0
        if going != 0.0:
            # ``_record_switches``: each one switched at this instant, and was probed at it.
            for i in drivers.passes(plan.event_count):
                if requested[i] == requested[i]:
                    limits[2 * i] = time
                    limits[2 * i + 1] = time
            asking = -1
            if _event_guards(plan, guards) == 0:
                asking = _event_requests(plan, time, guards, limits, requested)
            if asking < 0:
                status = 1
                going = 0.0
            elif asking == 0:
                going = 0.0
    return status


def _event_untake(plan, g, rows, limits, table_of):
    """The commands and the switch times of the Sequences put back as they were before the switches of
    the table from row ``rows`` on."""
    values = drivers.buffer("values")
    last = int(g[G_SWITCHES])
    first = int(rows)
    for back in drivers.passes(last - first):
        at = SWITCH_ROW * (last - 1 - back)
        i = int(table_of[at + 1])
        for c in drivers.span(plan.command_starts[i], plan.command_starts[i + 1]):
            values[plan.command_slots[c]] = table_of[at + 2]
        limits[2 * i] = table_of[at + 4]
        limits[2 * i + 1] = table_of[at + 5]


def _stage_lagged(plan, now, lower, upper, peaks, point, start, rates, first, rows, stored, sources, counts):
    """``Switching.lagged``: 1 where the equations change with the step before, 0 where not, 2 for Python.

    The buffers are left as the evaluations leave them.
    """
    n = plan.n
    e = plan.extra
    values = drivers.buffer("values")
    previous = drivers.buffer("previous")
    scalars = drivers.buffer("scalars")
    for j in drivers.passes(n):
        start[j] = values[plan.unknowns[j]]
    for q in drivers.passes(e):
        rates[q] = values[plan.rate_slots[q]]
    # ``ready``: a step size below zero asks the rows for the rates themselves.
    scalars[0] = -1.0
    for index in drivers.passes(plan.mode_count):
        values[plan.modes[index]] = 1.0 if e > 0 else 0.0
    moves = drivers.zeros(3)
    moves[0] = 1.0e-4
    moves[1] = 1.0e-6
    moves[2] = 1.0e-8
    apart = drivers.zero()
    one = drivers.zero()
    other = drivers.zero()
    status = 0
    # The model cannot be evaluated beside the point: nothing says that it does not lag.
    lagging = 1
    going = 1.0
    for which in drivers.passes(3):
        if going != 0.0:
            for j in drivers.passes(n):
                point[j] = _larger(peaks[j], abs(start[j]))
                point[j] = _clipped(start[j] + moves[which] * _larger(point[j], 1.0e-3 * _larger(point[j], 1.0)),
                                    lower[j], upper[j])
            status = _stage_point(plan, point, now, rates, first, stored, sources)
            if status == 2:
                lagging = 2
                going = 0.0
            elif status == 0:
                for index in drivers.passes(plan.restart_count):
                    previous[plan.restart_into[index]] = values[plan.restart_from[index]]
                status = _stage_point(plan, point, now, rates, rows, stored, sources)
                if status == 2:
                    lagging = 2
                    going = 0.0
                elif status == 0:
                    counts[0] += 2.0
                    for i in drivers.passes(n):
                        apart = _larger(apart, abs(first[i] - rows[i]))
                        one = _larger(one, abs(first[i]))
                        other = _larger(other, abs(rows[i]))
                    lagging = 1 if apart > 1.0e-9 * (one + other) else 0
                    going = 0.0
    return lagging


def _stage_run(plan, begin, t_new, dt, rtol, run, g, against, share, close, enough, fed, lower, upper, bounded, integrated,
               mass, slopes, rated, sourced, follows, real, real_piv, big, big_piv, blocks,
               begun_values, begun_rows, begun_amounts, begun_stored, begun_sources, last_values, last_stages,
               taken, end, stored_end, rates_end, found, counts, peaks, heights, stage_back, marks,
               settle_plan, settle_numbers, settle_base, settle_lower, settle_upper, settle_mask, settle_row,
               settle_residual, settle_model, settle_matrix, settle_lu, settle_piv, settle_column, settle_scale,
               settle_raw, settle_kept, settle_back, settle_modes, settle_modes_back, ask_values, ask_previous, ask_second, ask_marks):
    """``Control._staged``: the steps by stages of one result, from ``begin`` towards ``t_new``; the time they got to.

    ``dt`` is the step the result was to be, where no stride is known yet. ``run`` is given back: the stride
    the steps end with, 1 where Python takes the result, and the attempts and steps taken. A trial that is
    put back with ``_stage_back`` leaves the buffers as they were.
    """
    n = plan.n
    k = plan.stored_count
    e = plan.extra
    total = plan.total
    values = drivers.buffer("values")
    second = drivers.buffer("second")
    keep_values = drivers.buffer("keep_values")
    keep_previous = drivers.buffer("keep_previous")
    keep_second = drivers.buffer("keep_second")
    least = g[G_LEAST]
    plain = g[G_PLAIN] != 0.0
    now = begin
    attempts = 0.0
    steps = 0.0
    smallest = max(1.0e-12 * max(abs(now), abs(t_new), 1.0e-300), 0.0 if plain else _REAL * least)
    stride = g[G_STRIDE] if g[G_STRIDE] == g[G_STRIDE] else dt
    failures = 0
    done = 0
    stalls = 0
    refused_error = math.nan
    refused_size = math.nan
    python = False
    status = 0
    if plain and g[G_NESTED] != 0.0 and not g[G_GIVEN] == now:
        # Where the steps do not go on from the last one, Python works out the rates there
        # if a quantity whose rate is read reads a rate itself, or where it is not known whether one does.
        goes_on = bool(g[G_BEGUN] == now and g[G_ARRIVED] == now)
        for j in drivers.passes(n):
            if begun_values[j] != values[plan.unknowns[j]]:
                goes_on = False
        for q in drivers.passes(e):
            if begun_values[n + q] != values[plan.source_slots[q]]:
                goes_on = False
        if not goes_on:
            python = True
    if not python and g[G_READS] != 0.0 and not g[G_ARRIVED] == now:
        # A component reads the last accepted step: where no step by stages led to, whether its
        # equations change with it is looked at again. Where they do, substeps take the result.
        lag_point = drivers.zeros(plan.n)
        lag_start = drivers.zeros(plan.n)
        lag_first = drivers.zeros(plan.n)
        lag_rows = drivers.zeros(plan.n)
        lag_rates = drivers.zeros(plan.extra_width)
        lag_stored = drivers.zeros(plan.stored_count)
        lag_sources = drivers.zeros(plan.extra_width)
        _stage_mark(plan, keep_values, keep_previous, keep_second, marks)
        lag = _stage_lagged(plan, now, lower, upper, peaks, lag_point, lag_start, lag_rates, lag_first, lag_rows,
                            lag_stored, lag_sources, counts)
        _stage_back(plan, keep_values, keep_previous, keep_second, marks, False)
        if lag != 0:
            python = True
    while now < t_new and not python:
        left = t_new - now
        if left < smallest:
            break
        if done >= 5000 or (stalls > 32 and 4 * stalls > done):
            break
        if g[G_LID0] == g[G_LID0] and g[G_LID1] > 0.0:
            stride = min(stride, 0.7 * g[G_LID0])
        whole = stride >= left * (1.0 - 1.0e-9)
        size = left if whole else (0.5 * left if stride > 0.5 * left else stride)
        if size < smallest or failures > 6:
            break
        _stage_mark(plan, keep_values, keep_previous, keep_second, marks)
        for j in drivers.passes(n):
            here = _larger(peaks[j], abs(values[plan.unknowns[j]]))
            against[j] = _larger(here, 1.0e-3 * _larger(here, 1.0))
        if e > 0 and g[G_HEIGHTS] == 0.0:
            for q in drivers.passes(e):
                heights[q] = abs(values[plan.source_slots[q]])
            g[G_HEIGHTS] = 1.0
        for q in drivers.passes(e):
            height = _larger(heights[q], abs(values[plan.source_slots[q]]))
            against[n + q] = _larger(height, 1.0e-3 * _larger(height, 1.0))
        anew = g[G_MASS] == 0.0
        if g[G_STAGE_BACKED] == 0.0 and (anew or not g[G_FACTORED] == size):
            # The matrices may change: what they were where the result began is kept.
            _stage_keep(plan, stage_back, mass, slopes, rated, sourced, follows, real, real_piv, big, big_piv, blocks,
                        False)
            g[G_STAGE_BACKED] = 1.0
        status = _stage_attempt(plan, now, size, against, share, close, enough, fed, g, lower, upper, bounded,
                                integrated, mass, slopes, rated, sourced, follows, real, real_piv, big, big_piv,
                                blocks,
                                begun_values, begun_rows, begun_amounts, begun_stored, begun_sources,
                                last_values, last_stages, taken, end, stored_end, rates_end, found, counts)
        if status == 2:
            python = True
            break
        attempts += 1.0
        error = found[0] if status == 0 else math.inf
        if plain and refused_size == refused_size and size <= 0.25 * refused_size and (
                status == 1 or (not error <= 1.0 and error >= 0.5 * refused_error)):
            # The start is off the curve that the rates settle on: Python works them out there.
            python = True
            break
        if status == 1:
            _stage_back(plan, keep_values, keep_previous, keep_second, marks, False)
            if anew and g[G_FRESH] == 0.0:
                # No matrices could be made here, or the model could not be evaluated.
                failures += 1
                stride = 0.25 * size
            elif g[G_FRESH] != 0.0:
                # Newton fails with matrices made here: the step is too long for it.
                opening = g[G_OPENING]
                shorter = 0.25 if opening != opening or not opening > 0.0 else math.sqrt(0.1 / opening)
                stride = size * min(max(shorter, 0.1), 0.5)
                stalls += 1
                again = g[G_LID0] == g[G_LID0] and g[G_LID1] <= 0.0 and size >= 0.7 * g[G_LID0]
                wait = min(2.0 * g[G_LID2], 512.0) if again else 8.0
                g[G_LID0] = size
                g[G_LID1] = wait
                g[G_LID2] = wait
            else:
                g[G_MASS] = 0.0
                g[G_WORN] = 0.0
            continue
        iterations = found[1]
        rate = found[2]
        safety = 0.9 * (2 * _ITERATIONS + 1) / (2 * _ITERATIONS + iterations)
        factor = error ** -0.25 if error > 0.0 else math.inf
        if g[G_BEFORE_SIZE] == g[G_BEFORE_SIZE] and error > 0.0:
            factor = factor * min(1.0, size / g[G_BEFORE_SIZE] * (g[G_BEFORE_ERROR] / error) ** 0.25)
        ending = t_new if whole else now + size
        arrived = error <= 1.0
        if arrived:
            # ``Switching.arrive``: the point the step started from, with the unknowns, stored
            # values and rates it ended at, made consistent.
            _stage_back(plan, keep_values, keep_previous, keep_second, marks, True)
            for j in drivers.passes(n):
                values[plan.unknowns[j]] = end[j]
            for q in drivers.passes(k):
                values[plan.stored_slots[q]] = stored_end[q]
            for q in drivers.passes(e):
                values[plan.rate_slots[q]] = rates_end[q]
                values[plan.source_slots[q]] = end[n + q]
            status = _stage_settle(plan, settle_plan, ending, rtol, g, settle_numbers, settle_base,
                                   settle_lower, settle_upper, settle_mask, settle_row, settle_residual,
                                   settle_model, settle_matrix, settle_lu, settle_piv, settle_column,
                                   settle_scale, settle_raw, settle_kept, settle_back, settle_modes, settle_modes_back, ask_values, ask_previous, ask_second, ask_marks)
            if status == 2:
                python = True
                break
            arrived = status == 0
            if arrived:
                for index in drivers.passes(plan.second_slot_count):
                    second[plan.second_slots[index]] = math.nan
        if not arrived:
            _stage_back(plan, keep_values, keep_previous, keep_second, marks, False)
            if not error <= 1.0 and (refused_size != refused_size or size <= 0.25 * refused_size):
                refused_error = error
                refused_size = size
            elif error <= 1.0:
                refused_error = math.nan
                refused_size = math.nan
            if error <= 1.0:
                failures += 1
            stride = size * (max(0.2, safety * factor) if error > 1.0 else 0.5)
            continue
        # ``Stages.accepted``: the next step starts on the curve through these stages.
        for j in drivers.passes(total):
            begun_rows[j] = 0.0
        for q in drivers.passes(k):
            i = plan.stage_rows[q]
            begun_rows[i] = ((_V20 * taken[3, i] + _V21 * taken[4, i]) + _V22 * taken[5, i]) / size
        for j in drivers.passes(n):
            reached = values[plan.unknowns[j]]
            begun_values[j] = reached
            last_values[j] = reached
        for q in drivers.passes(e):
            reached = values[plan.source_slots[q]]
            heights[q] = _larger(heights[q], abs(reached))
            begun_values[n + q] = reached
            last_values[n + q] = reached
        for a in drivers.passes(3):
            for j in drivers.passes(total):
                last_stages[a, j] = taken[a, j]
        for q in drivers.passes(k):
            begun_amounts[q] = values[plan.stored_slots[q]]
        g[G_LAST] = ending
        g[G_LAST_SIZE] = size
        g[G_ARRIVED] = ending
        g[G_BEGUN] = ending
        g[G_EVALUATED] = 0.0
        g[G_FRESH] = 0.0
        refused_error = math.nan
        refused_size = math.nan
        if rate == rate and rate > 1.0e-3 and 24.0 * (iterations - 2.0) > total:
            # ``Stages.wear``: Newton needed long with these matrices.
            g[G_MASS] = 0.0
            g[G_WORN] = 1.0
        g[G_BEFORE_ERROR] = max(error, 1.0e-10)
        g[G_BEFORE_SIZE] = size
        for j in drivers.passes(n):
            peaks[j] = _larger(peaks[j], abs(values[plan.unknowns[j]]))
        steps += 1.0
        done += 1
        if g[G_LID0] == g[G_LID0]:
            g[G_LID1] = g[G_LID1] - 1.0
            if g[G_LID1] < -1.0:
                # Larger steps were solved since: the size is forgotten.
                g[G_LID0] = math.nan
                g[G_LID1] = math.nan
                g[G_LID2] = math.nan
        now = ending
        failures = 0
        factor = min(10.0, max(0.2, safety * factor))
        grown = size if factor < 1.2 and g[G_MASS] != 0.0 else size * factor
        stride = max(grown, stride) if whole else grown
    run[0] = stride
    run[1] = 1.0 if python else 0.0
    run[2] = attempts
    run[3] = steps
    return now

def _samples_between(dt, period):
    """``Sequence._samples_between``."""
    least = max(1, int(dt / period + 1e-9))
    for more in drivers.passes(9 * least + 1):
        steps = (least + more) * period / dt
        if steps > 0.5 and abs(steps - int(steps + 0.5)) <= 1e-9 * steps:
            return 1.0 * (least + more)
    return 1.0 * least


def staged(plan, work):
    """Steps by stages from ``inputs[0]``, a result at a time, as ``Switching.step`` takes them; see above.

    It stops before a result that a step would leave this path for, and puts that one back as
    it was: Python takes it.
    """
    n = plan.n
    m = plan.m
    k = plan.stored_count
    e = plan.extra
    total = plan.total
    values = drivers.buffer("values")
    previous = drivers.buffer("previous")
    second = drivers.buffer("second")
    keep_values = drivers.buffer("keep_values")
    keep_previous = drivers.buffer("keep_previous")
    keep_second = drivers.buffer("keep_second")
    inputs = drivers.numbers(work, "inputs")
    t = inputs[0]
    t_final = inputs[1]
    nominal = inputs[2]
    rtol = inputs[3]
    shortest = inputs[7]
    flags = drivers.numbers(work, "flags")
    stops = drivers.numbers(work, "s_stops")
    starts = drivers.numbers(work, "starts")
    lower = drivers.numbers(work, "lower")
    upper = drivers.numbers(work, "upper")
    prior = drivers.numbers(work, "prior")
    last = drivers.numbers(work, "last")
    controls = drivers.numbers(work, "controls")
    residual = drivers.numbers(work, "residual")
    scales = drivers.numbers(work, "row")
    start_point = drivers.numbers(work, "start")
    end_point = drivers.numbers(work, "x")
    table = drivers.numbers(work, "table")
    g = drivers.numbers(work, "stage")
    mass = drivers.numbers(work, "s_mass")
    slopes = drivers.numbers(work, "s_slopes")
    rated = drivers.numbers(work, "s_rated")
    sourced = drivers.numbers(work, "s_sourced")
    follows = drivers.numbers(work, "s_follows")
    heights = drivers.numbers(work, "s_heights")
    real = drivers.numbers(work, "s_real")
    real_piv = drivers.numbers(work, "s_real_piv")
    big = drivers.numbers(work, "s_big")
    big_piv = drivers.numbers(work, "s_big_piv")
    blocks = drivers.numbers(work, "s_blocks")
    begun_values = drivers.numbers(work, "s_begun_values")
    begun_rows = drivers.numbers(work, "s_begun_rows")
    begun_amounts = drivers.numbers(work, "s_begun_amounts")
    begun_stored = drivers.numbers(work, "s_begun_stored")
    begun_sources = drivers.numbers(work, "s_begun_sources")
    last_values = drivers.numbers(work, "s_last_values")
    last_stages = drivers.numbers(work, "s_last_stages")
    peaks = drivers.numbers(work, "s_peaks")
    stage_back = drivers.numbers(work, "s_back")
    held_values = drivers.numbers(work, "s_values")
    held_previous = drivers.numbers(work, "s_previous")
    held_second = drivers.numbers(work, "s_second")
    settle_plan = plan.settle
    settle_numbers = drivers.numbers(work, "settle")
    settle_base = drivers.numbers(work, "base")
    settle_lower = drivers.numbers(work, "settle_lower")
    settle_upper = drivers.numbers(work, "settle_upper")
    settle_mask = drivers.numbers(work, "settle_mask")
    settle_row = drivers.numbers(work, "settle_row")
    settle_residual = drivers.numbers(work, "settle_residual")
    settle_model = drivers.numbers(work, "settle_model")
    settle_matrix = drivers.numbers(work, "settle_matrix")
    settle_lu = drivers.numbers(work, "settle_lu")
    settle_piv = drivers.numbers(work, "settle_piv")
    settle_column = drivers.numbers(work, "settle_column")
    settle_scale = drivers.numbers(work, "settle_scale")
    settle_raw = drivers.numbers(work, "settle_raw")
    settle_kept = drivers.numbers(work, "settle_keep")
    settle_back = drivers.numbers(work, "settle_back")
    settle_modes = drivers.numbers(work, "s_modes")
    settle_modes_back = drivers.numbers(work, "s_modes_back")
    ask_values = drivers.numbers(work, "s_ask_values")
    ask_previous = drivers.numbers(work, "s_ask_previous")
    ask_second = drivers.numbers(work, "s_ask_second")
    ask_marks = drivers.numbers(work, "s_ask_marks")

    accuracy = g[G_ACCURACY]
    least = g[G_LEAST]
    plain = g[G_PLAIN] != 0.0
    fed = least > 0.0
    # ``Control._staged``: the error of one step is held to a share of the accuracy, and the
    # stages are solved more closely than that.
    share = 0.25 * accuracy
    close = max(10.0 * 2.220446049250313e-16 / share, min(0.03, math.sqrt(share)))
    enough = 0.03
    integrated = drivers.zeros(plan.total)
    for q in drivers.passes(k):
        integrated[plan.stage_rows[q]] = 1.0
    bounded = False
    for j in drivers.passes(n):
        if math.isfinite(lower[j]) or math.isfinite(upper[j]):
            bounded = True

    held = drivers.zeros(plan.stage_size)
    marks = drivers.zeros(plan.mark_count)
    interval_marks = drivers.zeros(plan.mark_count)
    x0 = drivers.zeros(n)
    diagnostic_end = drivers.zeros(n)
    against = drivers.zeros(plan.total)
    end = drivers.zeros(plan.total)
    stored_end = drivers.zeros(plan.stored_count)
    rates_end = drivers.zeros(plan.extra_width)
    found = drivers.zeros(3)
    taken = drivers.zeros((6, plan.total))
    counts = drivers.zeros(3)
    run = drivers.zeros(4)
    spent = drivers.zeros(3)
    # Located switches: the guards at the two ends of a result and of the stretch a switch is
    # looked for in, those of a trial, and what each Sequence asks for.
    start_guards = drivers.zeros(plan.guard_width)
    end_guards = drivers.zeros(plan.guard_width)
    probe_guards = drivers.zeros(plan.guard_width)
    low_guards = drivers.zeros(plan.guard_width)
    high_guards = drivers.zeros(plan.guard_width)
    third_guards = drivers.zeros(plan.guard_width)
    bends = drivers.zeros(plan.guard_width)
    use = drivers.zeros(plan.event_count)
    every = drivers.zeros(plan.event_count)
    requested = drivers.zeros(plan.event_count)
    for i in drivers.passes(plan.event_count):
        every[i] = 1.0
    limits = drivers.numbers(work, "s_limits")
    high_values = drivers.numbers(work, "s_high_values")
    high_previous = drivers.numbers(work, "s_high_previous")
    high_second = drivers.numbers(work, "s_high_second")
    high_marks = drivers.zeros(plan.mark_count)
    table_of = drivers.numbers(work, "s_switches")
    accepted_controls = drivers.zeros(plan.controls_size)
    # The low and high ends of the stretch a switch is looked for in, a trial's end, where it got to,
    # and the steps of the trial that ends at the high end.
    seek = drivers.zeros(8)
    # ``Control.learned``: what each trial of a search for a switch begins with, and in the seventh place
    # the end of the shortest trial so far.
    learned = drivers.zeros(7)
    learned_peaks = drivers.zeros(n)
    # The sizes of the way to the point that showed the switch, which is kept.
    high_peaks = drivers.zeros(n)
    found_at = drivers.zero()
    asking = 0
    samples = drivers.numbers(work, "s_samples")
    due_flags = drivers.zeros(plan.sample_count)
    held_before = drivers.zeros((plan.sample_count, 2))
    before_controls = drivers.zeros(plan.controls_size)
    # Of each result: whether a sample moved the controls, then the index and command of each sampled
    # controller after it, and what each of them remembers, for a full history (``Switching._stage_moved``).
    moved_of = drivers.numbers(work, "s_moved")
    moved_flag = drivers.zeros(1)
    moved_at = 0

    count = 0
    reason = FULL
    origin = drivers.zero()
    due = drivers.zero()
    unfinished = drivers.zero()
    after = drivers.zero()
    before = drivers.zero()
    held_slot = 0
    memory = 0
    size = 0
    for slot in drivers.passes(plan.capacity):
        # The step the general loop would take, as ``Switching.step`` finds it: one that a
        # breakpoint is inside of ends there, and one that a sample is inside of ends at the sample.
        now = t
        blocked = False
        # Where a switch was found inside a step, the steps after it end where that step was to end.
        unfinished = g[G_UNFINISHED]
        if unfinished == unfinished and now >= unfinished - 1.0e-12 * max(1.0, abs(now)):
            g[G_UNFINISHED] = math.nan
        if g[G_UNFINISHED] != g[G_UNFINISHED]:
            g[G_EVENTS_IN] = 0.0
        step_final = t_final
        if g[G_UNFINISHED] == g[G_UNFINISHED]:
            step_final = min(t_final, g[G_UNFINISHED])
        for q in drivers.passes(plan.sample_count):
            origin = samples[3 * q]
            if origin == origin:
                due = origin + samples[3 * q + 2] * samples[3 * q + 1]
                if due > now:
                    step_final = min(step_final, due)
                else:
                    # A sample that is due where the result begins is Python's.
                    blocked = True
        target = min(now + nominal, step_final)
        tolerance = 1.0e-12 * max(1.0, abs(now), abs(target))
        if step_final - target > tolerance and step_final - target <= shortest:
            target = step_final
        ahead = False
        for index in drivers.passes(plan.stage_stops):
            point = stops[index]
            if point > now + tolerance and not ahead:
                ahead = True
                if point <= target + tolerance:
                    target = min(point, step_final)
        if not ahead and math.isfinite(stops[plan.stage_stops - 1]):
            # The breakpoints that Python gave are behind: it gives the next ones.
            blocked = True
        dt_step = target - now
        t_new = min(now + dt_step, t_final)
        tolerance = 1.0e-12 * max(1.0, abs(now), abs(t_final))
        if t_final - t_new <= max(tolerance, shortest) or t_new >= t_final:
            blocked = True
        dt = t_new - now
        for index in drivers.passes(plan.start_count):
            begin = starts[index]
            if begin > now + _resolution(begin, now) and abs(begin - t_new) <= _resolution(begin, t_new):
                blocked = True
        if blocked:
            reason = STOPPED
            break

        # Where the result begins, to put back where a step leaves this path.
        _stage_mark(plan, held_values, held_previous, held_second, interval_marks)
        g[G_STAGE_BACKED] = 0.0
        g[G_SETTLE_BACKED] = 0.0
        g[G_TABLE_BACKED] = 0.0
        _stage_hold(plan, g, held, peaks, heights, begun_values, begun_rows, begun_amounts, begun_stored,
                    begun_sources, last_values, last_stages, False)
        for j in drivers.passes(n):
            x0[j] = values[plan.unknowns[j]]
        counts[0] = 0.0
        counts[1] = 0.0
        counts[2] = 0.0
        attempts = 0.0
        steps = 0.0
        foreseen = False
        searching = plan.has_search and g[G_SEARCH] != 0.0
        located = False
        # The guards where the result begins are those of an accepted point: a derivative among them
        # is the rate the last result stored, until the steps of this one begin.
        for index in drivers.passes(plan.mode_count):
            values[plan.modes[index]] = 1.0
        if searching:
            # ``Switching.step``: ``limit_timestep`` shortens the result where the guards foresee a
            # switch inside it. Where the guards were kept at no time before, they only are now.
            if _event_guards(plan, start_guards) != 0:
                foreseen = True
            else:
                limited = dt_step
                if g[G_NO_HISTORY] == 0.0:
                    limited = _event_limit(plan, now, dt_step, g[G_FLOOR], shortest, start_guards, end_guards, use,
                                           requested)
                g[G_NO_HISTORY] = 0.0
                if limited != limited:
                    foreseen = True
                elif limited < dt_step:
                    g[G_UNFINISHED] = now + dt_step
                    t_new = min(now + limited, t_final)
                    if t_final - t_new <= tolerance:
                        t_new = t_final
                    dt = t_new - now
                    for index in drivers.passes(plan.start_count):
                        begin = starts[index]
                        if begin > now + _resolution(begin, now) and abs(begin - t_new) <= _resolution(begin, t_new):
                            foreseen = True
            if not foreseen:
                # ``_event_step``: a switch that is due where the result begins is Python's.
                if _event_requests(plan, now, start_guards, limits, requested) != 0:
                    foreseen = True
        elif plan.has_predict and g[G_NO_HISTORY] != 0.0:
            # ``limit_timestep`` where no guards were kept before: it only keeps them, and foresees nothing.
            if not plan.has_search or _event_guards(plan, start_guards) != 0:
                foreseen = True
            else:
                values[plan.guard_time] = now
                for q in drivers.passes(plan.guard_width):
                    values[plan.guard_slots[q]] = start_guards[q]
                g[G_NO_HISTORY] = 0.0
        elif plan.has_predict:
            # ``SequenceSwitches.limit_timestep``: where the guards foresee a switch inside the
            # result, Python shortens it. The memory it keeps is put back with the result.
            values[plan.now] = now
            values[plan.dt] = dt_step
            if drivers.call(plan.predict) != 0:
                foreseen = True
        for index in drivers.passes(plan.mode_count):
            values[plan.modes[index]] = interval_marks[1 + index]

        # ---- Control._staged ----
        stride = math.nan
        python = False
        if not foreseen:
            now = _stage_run(plan, now, t_new, dt, rtol, run, g, against, share, close, enough, fed, lower, upper,
                             bounded, integrated, mass, slopes, rated, sourced, follows, real, real_piv, big, big_piv,
                             blocks, begun_values, begun_rows, begun_amounts, begun_stored, begun_sources,
                             last_values, last_stages, taken, end, stored_end, rates_end, found, counts, peaks,
                             heights, stage_back, marks, settle_plan, settle_numbers, settle_base, settle_lower,
                             settle_upper, settle_mask, settle_row, settle_residual, settle_model, settle_matrix,
                             settle_lu, settle_piv, settle_column, settle_scale, settle_raw, settle_kept,
                             settle_back, settle_modes, settle_modes_back, ask_values, ask_previous, ask_second, ask_marks)
            stride = run[0]
            python = run[1] != 0.0
            attempts = run[2]
            steps = run[3]
        spent[0] = counts[0]
        spent[1] = counts[1]
        spent[2] = counts[2]
        aimed = t_new
        if searching and not python and not foreseen and now >= t_new:
            # ``_event_step``: where the guards ask for a switch at the end, the instant it comes at is
            # looked for between the two ends, each trial a result from where this one began.
            asking = -1
            if _event_guards(plan, end_guards) == 0:
                asking = _event_requests(plan, t_new, end_guards, limits, requested)
            if asking < 0:
                python = True
            elif asking > 0:
                g[G_STRIDE] = stride
                # ``Control.learned``
                learned[0] = g[G_STRIDE]
                learned[1] = g[G_BEFORE_ERROR]
                learned[2] = g[G_BEFORE_SIZE]
                learned[3] = g[G_LID0]
                learned[4] = g[G_LID1]
                learned[5] = g[G_LID2]
                learned[6] = math.inf
                for j in drivers.passes(n):
                    # The sizes where the result began, as ``_stage_hold`` kept them.
                    learned_peaks[j] = held[G_COUNT + 6 * total + j]
                    high_peaks[j] = peaks[j]
                seek[0] = t
                seek[1] = t_new
                for q in drivers.passes(plan.guard_width):
                    low_guards[q] = start_guards[q]
                    high_guards[q] = end_guards[q]
                    bends[q] = 0.0
                # ``SwitchSearch.put``: where the instant was last put.
                seek[6] = math.nan
                seek[7] = 0.0
                # The point that showed the switch is kept: a step of a chosen accuracy is not taken
                # the same way twice.
                _stage_mark(plan, high_values, high_previous, high_second, high_marks)
                seek[4] = steps
                span_new = t_new - t
                closest = max(1.0e-10, abs(span_new) * 1.0e-6)
                clock_resolution = _resolution(t, t_new)
                # The right limit is probed first, at the States the result began with.
                probed = min(t_new, t + clock_resolution)
                if probed > t:
                    if _event_probe(plan, probed, probe_guards, limits, requested, held_values, held_previous,
                                    held_second, interval_marks) != 0:
                        python = True
                else:
                    _stage_back(plan, held_values, held_previous, held_second, interval_marks, False)
                for iteration in drivers.passes(40 if not python else 0):
                    if (seek[1] - seek[0] <= closest or t_new - seek[0] <= shortest or seek[1] - t <= shortest
                            or t_new - t < 2.0 * shortest):
                        break
                    seek[2] = 0.5 * (seek[0] + seek[1])
                    if iteration < 8 and seek[7] == 0.0:
                        if iteration > 0:
                            _event_bend(plan, low_guards, high_guards, third_guards, seek[0], seek[1], seek[5], bends)
                        put = _event_instant(plan, low_guards, high_guards, bends, seek[0], seek[1], every, 0.0)
                        if put != put:
                            python = True
                            break
                        if seek[1] - put <= 0.1 * closest and abs(put - seek[6]) <= closest:
                            # ``SwitchSearch.checked``
                            seek[2] = seek[1] - 0.5 * closest
                            seek[7] = 1.0
                        else:
                            seek[2] = put + 0.02 * closest
                            if seek[2] >= seek[1]:
                                seek[2] = put - 0.02 * closest
                            if not (seek[0] < seek[2] and seek[2] < seek[1]):
                                seek[2] = 0.5 * (seek[0] + seek[1])
                        seek[6] = put
                    seek[2] = min(max(seek[2], t + shortest), t_new - shortest)
                    if not (seek[0] < seek[2] and seek[2] < seek[1]):
                        break
                    g[G_PROBES] += 1.0
                    if g[G_WORN] != 0.0:
                        # ``Stages.again``
                        g[G_MASS] = 1.0
                        g[G_WORN] = 0.0
                    _stage_back(plan, held_values, held_previous, held_second, interval_marks, False)
                    # ``Control.set_state``
                    g[G_STRIDE] = learned[0]
                    g[G_BEFORE_ERROR] = learned[1]
                    g[G_BEFORE_SIZE] = learned[2]
                    g[G_LID0] = learned[3]
                    g[G_LID1] = learned[4]
                    g[G_LID2] = learned[5]
                    for j in drivers.passes(n):
                        peaks[j] = learned_peaks[j]
                    counts[0] = 0.0
                    counts[1] = 0.0
                    counts[2] = 0.0
                    seek[3] = _stage_run(plan, t, seek[2], seek[2] - t, rtol, run, g, against, share, close,
                                         enough, fed, lower, upper, bounded, integrated, mass, slopes, rated, sourced,
                                         follows, real, real_piv, big, big_piv, blocks, begun_values, begun_rows,
                                         begun_amounts, begun_stored, begun_sources, last_values, last_stages, taken,
                                         end, stored_end, rates_end, found, counts, peaks, heights, stage_back, marks,
                                         settle_plan, settle_numbers, settle_base, settle_lower, settle_upper,
                                         settle_mask, settle_row, settle_residual, settle_model, settle_matrix,
                                         settle_lu, settle_piv, settle_column, settle_scale, settle_raw, settle_kept,
                                         settle_back, settle_modes, settle_modes_back, ask_values, ask_previous, ask_second, ask_marks)
                    spent[0] += counts[0]
                    spent[1] += counts[1]
                    spent[2] += counts[2]
                    attempts += run[2]
                    if run[1] != 0.0 or seek[3] < seek[2]:
                        python = True
                        break
                    stride = run[0]
                    g[G_STRIDE] = stride
                    if seek[2] < learned[6]:
                        learned[0] = g[G_STRIDE]
                        learned[1] = g[G_BEFORE_ERROR]
                        learned[2] = g[G_BEFORE_SIZE]
                        learned[3] = g[G_LID0]
                        learned[4] = g[G_LID1]
                        learned[5] = g[G_LID2]
                        learned[6] = seek[2]
                    asking = -1
                    if _event_guards(plan, probe_guards) == 0:
                        asking = _event_requests(plan, seek[2], probe_guards, limits, requested)
                    if asking < 0:
                        python = True
                        break
                    if asking > 0:
                        seek[5] = seek[1]
                        seek[1] = seek[2]
                        for q in drivers.passes(plan.guard_width):
                            third_guards[q] = high_guards[q]
                            high_guards[q] = probe_guards[q]
                        _stage_mark(plan, high_values, high_previous, high_second, high_marks)
                        seek[4] = run[3]
                        for j in drivers.passes(n):
                            high_peaks[j] = peaks[j]
                    else:
                        seek[5] = seek[0]
                        seek[0] = seek[2]
                        for q in drivers.passes(plan.guard_width):
                            third_guards[q] = low_guards[q]
                            low_guards[q] = probe_guards[q]
                if not python and seek[1] - t <= clock_resolution:
                    if _event_probe(plan, seek[1], probe_guards, limits, requested, held_values, held_previous,
                                    held_second, interval_marks) != 0:
                        python = True
                if not python:
                    _stage_back(plan, high_values, high_previous, high_second, high_marks, False)
                    for j in drivers.passes(n):
                        peaks[j] = high_peaks[j]
                    asking = -1
                    if _event_guards(plan, probe_guards) == 0:
                        asking = _event_requests(plan, seek[1], probe_guards, limits, requested)
                    if asking <= 0:
                        # Python could not reproduce the switch either.
                        python = True
                if not python:
                    located = True
                    found_at = seek[1]
                    steps = seek[4]
                    t_new = seek[1]
                    dt = seek[1] - t
                    if g[G_SEARCH] < 2.0:
                        # Python takes the result; ``G_FOUND`` says where the code found the switch.
                        python = True
        sampled = False
        held_written = False
        moved_flag[0] = 0.0
        failed = python or foreseen or now < t_new
        if not failed:
            for j in drivers.passes(n):
                diagnostic_end[j] = values[plan.unknowns[j]]
            g[G_STRIDE] = stride
            # ---- Switching.step, once the result is reached ----
            if searching:
                failed = drivers.call(plan.kept) != 0
            else:
                failed = drivers.call(plan.outputs) != 0
            # ``Switching._accept``: the controls as the accepted step leaves them, before a switch.
            for index in drivers.passes(plan.controls_count):
                accepted_controls[index] = values[plan.control_offsets[index]]
            if not failed:
                for index in drivers.passes(plan.mode_count):
                    values[plan.modes[index]] = 1.0
                if plan.has_sensing:
                    # ``Switching._sensors``: a condition that is crossed is Python's, with the result.
                    failed = drivers.call(plan.sensing) != 0
            if not failed:
                for q in drivers.passes(plan.sample_count):
                    due_flags[q] = 0.0
                    origin = samples[3 * q]
                    if origin == origin:
                        due = origin + samples[3 * q + 2] * samples[3 * q + 1]
                        if abs(t_new - due) <= 1.0e-12 * max(1.0, abs(due), abs(t_new)):
                            due_flags[q] = 1.0
                            sampled = True
            if not failed and sampled and not plan.sample_laws:
                # Python works out what a sample changes, here the rates again: it takes this result.
                failed = True
            if not failed and sampled:
                # ``Switching.step`` where controllers are due: each law is given the time of its
                # sample (``accept`` holds them here), the commands follow, and the point is made
                # consistent again where a command changed.
                for index in drivers.passes(plan.controls_count):
                    before_controls[index] = values[plan.control_offsets[index]]
                for q in drivers.passes(plan.sample_count):
                    values[plan.sample_times[q]] = samples[3 * q] + samples[3 * q + 2] * samples[3 * q + 1]
                failed = drivers.call(plan.accept) != 0
                if not failed:
                    held_written = True
                    for q in drivers.passes(plan.sample_count):
                        for side in drivers.passes(2):
                            held_slot = plan.sample_held[2 * q + side]
                            if held_slot >= 0:
                                held_before[q, side] = values[held_slot]
                                if due_flags[q] != 0.0:
                                    values[held_slot] = values[plan.sample_commands[q]]
                        if due_flags[q] != 0.0:
                            # What the law remembered goes behind what it gave to remember; see ``Code._sample_law``.
                            memory = plan.sample_memories[2 * q]
                            size = plan.sample_memories[2 * q + 1]
                            for j in drivers.passes(size):
                                values[memory + 2 * size + j] = values[memory + j]
                                values[memory + j] = values[memory + size + j]
                    failed = drivers.call(plan.commands) != 0
                if not failed:
                    moved = False
                    for index in drivers.passes(plan.controls_count):
                        before = before_controls[index]
                        after = values[plan.control_offsets[index]]
                        # ``np.allclose``, with NaN equal to NaN.
                        if not (before == after or (before != before and after != after)
                                or abs(before - after) <= 1.0e-12 + 1.0e-12 * abs(after)):
                            moved = True
                    if moved and plan.sample_rates:
                        # The rates after the sample, worked out from the model; Python takes the result where that fails.
                        values[plan.clock] = t_new
                        failed = drivers.call(plan.onward) != 0
                    if moved and not failed:
                        moved_flag[0] = 1.0
                        # ``Stages.turned``
                        g[G_BEGUN] = math.nan
                        status = _stage_settle(plan, settle_plan, t_new, rtol, g, settle_numbers, settle_base,
                                               settle_lower, settle_upper, settle_mask, settle_row, settle_residual,
                                               settle_model, settle_matrix, settle_lu, settle_piv, settle_column,
                                               settle_scale, settle_raw, settle_kept, settle_back, settle_modes, settle_modes_back, ask_values, ask_previous, ask_second, ask_marks)
                        failed = status != 0
                        if not failed and plan.has_sensing:
                            failed = drivers.call(plan.sensing) != 0
            if not failed and sampled and (searching or plan.has_predict):
                if located or not searching:
                    # A sample at the instant of a switch, or one beside switches that only Python looks
                    # for: Python takes the result.
                    failed = located or moved_flag[0] != 0.0
                elif moved_flag[0] != 0.0:
                    # ``Switching.step``: where a sample moved the controls, the Sequences are asked again,
                    # and a switch they ask for there is Python's. The move counts as a switch inside the step.
                    if _event_guards(plan, probe_guards) != 0:
                        failed = True
                    elif _event_requests(plan, t_new, probe_guards, limits, requested) != 0:
                        failed = True
                    else:
                        g[G_EVENTS_IN] += 1.0
                        if g[G_EVENTS_IN] > 32.0:
                            failed = True
            if not failed and located:
                failed = _event_take(plan, settle_plan, seek[1], rtol, g, requested, probe_guards, limits, table_of,
                                     settle_numbers, settle_base, settle_lower, settle_upper, settle_mask, settle_row,
                                     settle_residual, settle_model, settle_matrix, settle_lu, settle_piv, settle_column,
                                     settle_scale, settle_raw, settle_kept, settle_back, settle_modes, settle_modes_back, ask_values, ask_previous, ask_second, ask_marks) != 0
                if not failed:
                    g[G_EVENTS_IN] += 1.0
                    if g[G_EVENTS_IN] > 32.0:
                        # More than 32 switches inside one step: Python says so.
                        failed = True
                    elif seek[1] < aimed - tolerance and g[G_UNFINISHED] != g[G_UNFINISHED]:
                        g[G_UNFINISHED] = aimed
            if not failed:
                failed = drivers.call(plan.record) != 0
            if not failed and flags[FULL_HISTORY] != 0.0 and plan.has_derive:
                failed = drivers.call(plan.derive) != 0
            if failed:
                reason = ENTRY
        elif foreseen:
            reason = ENTRY
        else:
            reason = STAGES
        if failed:
            # Python takes this result, from where it began.
            _event_untake(plan, g, held[G_SWITCHES], limits, table_of)
            _stage_back(plan, held_values, held_previous, held_second, interval_marks, False)
            if g[G_STAGE_BACKED] != 0.0:
                _stage_keep(plan, stage_back, mass, slopes, rated, sourced, follows, real, real_piv, big, big_piv, blocks,
                            True)
            if g[G_SETTLE_BACKED] != 0.0:
                drivers.copy(settle_kept, settle_back, 0, plan.settle_flat)
            if g[G_TABLE_BACKED] != 0.0:
                drivers.copy(settle_modes, settle_modes_back, 0, plan.settle_modes * plan.mode_width)
                g[G_MODES] = g[G_MODES_BEFORE]
            _stage_hold(plan, g, held, peaks, heights, begun_values, begun_rows, begun_amounts, begun_stored,
                        begun_sources, last_values, last_stages, True)
            if located:
                g[G_FOUND] = found_at
            if held_written:
                for q in drivers.passes(plan.sample_count):
                    for side in drivers.passes(2):
                        held_slot = plan.sample_held[2 * q + side]
                        if held_slot >= 0:
                            values[held_slot] = held_before[q, side]
                    if due_flags[q] != 0.0:
                        memory = plan.sample_memories[2 * q]
                        size = plan.sample_memories[2 * q + 1]
                        for j in drivers.passes(size):
                            values[memory + j] = values[memory + 2 * size + j]
            break
        for q in drivers.passes(plan.sample_count):
            if sampled and due_flags[q] != 0.0:
                # As ``Sequence._index_after``: one that is switched off is asked about once in each ``dt``.
                due_flags[q] = 1.0
                if plan.sample_active[q] >= 0 and values[plan.sample_active[q]] == 0.0:
                    due_flags[q] = _samples_between(nominal, samples[3 * q + 1])
                samples[3 * q + 2] = (int(samples[3 * q + 2] / due_flags[q]) + 1.0) * due_flags[q]
        if plan.sample_rates and moved_flag[0] != 0.0:
            # The steps go on with the rates of this one, as ``Switching.step`` does.
            g[G_GIVEN] = t_new
        unfinished = g[G_UNFINISHED]
        if (not located and moved_flag[0] == 0.0 and unfinished == unfinished
                and t_new >= unfinished - 1.0e-12 * max(1.0, abs(t), abs(t_final))):
            g[G_UNFINISHED] = math.nan
            g[G_EVENTS_IN] = 0.0
        if located or (searching and moved_flag[0] != 0.0):
            # ``reset_prediction``, also where a sample moved the controls: the next result looks ahead
            # from the guards it begins with, as the steps by stages begin; the general loop of a full
            # history only keeps them.
            values[plan.guard_time] = t_new - 1.0
            for q in drivers.passes(plan.guard_width):
                values[plan.guard_slots[q]] = probe_guards[q]
            # After a sample, as Python's next step does, the guards are only kept.
            g[G_NO_HISTORY] = 1.0 if flags[FULL_HISTORY] != 0.0 or not located else 0.0
        elif searching:
            # ``limit_timestep`` keeps the guards where the result began, for the next one.
            values[plan.guard_time] = t
            for q in drivers.passes(plan.guard_width):
                values[plan.guard_slots[q]] = start_guards[q]
        if flags[FULL_HISTORY] != 0.0 and (located or moved_flag[0] != 0.0):
            # Python's full history ends its run here, and the next run keeps no matrix of a consistency
            # solve from before (``Switching.begin``).
            g[G_MODES] = 0.0
            g[G_KEPT] = 0.0
            g[G_FORGOT] = 1.0
            if g[G_UNFINISHED] != g[G_UNFINISHED]:
                g[G_EVENTS_IN] = 0.0
        # ``Switching._accept``: the consistency solve forgot the steps before, as Python's does.
        for j in drivers.passes(n):
            prior[j] = x0[j]
            last[j] = values[plan.unknowns[j]]
            start_point[j] = x0[j]
            end_point[j] = diagnostic_end[j]
        # Where a switch was taken, its consistency solve forgot the step, after it was accepted.
        kept_step = 0.0 if located else 1.0
        flags[HAS_PRIOR] = kept_step
        flags[HAS_LAST] = kept_step
        flags[HAS_LAST_DT] = kept_step
        flags[HAS_LAST_TIME] = kept_step
        flags[CONTROLS] = kept_step
        flags[HAS_OLDER] = 0.0
        flags[RECOVERY] = 0.0
        inputs[0] = t_new
        inputs[4] = dt
        inputs[5] = t_new
        for index in drivers.passes(plan.controls_count):
            controls[index] = accepted_controls[index] if located else values[plan.control_offsets[index]]
        g[G_ATTEMPTS] += attempts
        g[G_EVALUATIONS] += spent[0]
        g[G_MATRICES] += spent[1]
        g[G_TAKEN] += steps
        # The row of the result, as ``Switching.step`` writes it.
        table[count, 0] = t_new
        table[count, 1] = dt
        table[count, 2] = counts[0]
        table[count, 3] = counts[1]
        table[count, 4] = counts[2]
        for i in drivers.passes(m):
            table[count, 5 + i] = residual[i]
        for i in drivers.passes(m):
            table[count, 5 + m + i] = scales[i]
        for index in drivers.passes(plan.record_count):
            table[count, 5 + 2 * m + index] = values[plan.records[index]]
        if flags[FULL_HISTORY] != 0.0:
            for span in drivers.passes(plan.values_count):
                base = plan.values_columns[span] - plan.values_starts[span]
                for index in drivers.span(plan.values_starts[span], plan.values_stops[span]):
                    table[count, base + index] = values[index]
            for span in drivers.passes(plan.previous_count):
                base = plan.previous_columns[span] - plan.previous_starts[span]
                for index in drivers.span(plan.previous_starts[span], plan.previous_stops[span]):
                    table[count, base + index] = previous[index]
            for span in drivers.passes(plan.second_count):
                base = plan.second_columns[span] - plan.second_starts[span]
                for index in drivers.span(plan.second_starts[span], plan.second_stops[span]):
                    table[count, base + index] = second[index]
            for j in drivers.passes(n):
                table[count, plan.points_column + j] = start_point[j]
                table[count, plan.points_column + n + j] = end_point[j]
        moved_at = count * (1 + 2 * plan.sample_count + plan.memory_count)
        moved_of[moved_at] = moved_flag[0]
        for q in drivers.passes(plan.sample_count):
            moved_of[moved_at + 1 + 2 * q] = samples[3 * q + 2]
            held_slot = plan.sample_held[2 * q]
            moved_of[moved_at + 2 + 2 * q] = values[held_slot] if held_slot >= 0 else math.nan
        moved_at += 1 + 2 * plan.sample_count
        for q in drivers.passes(plan.sample_count):
            memory = plan.sample_memories[2 * q]
            for j in drivers.passes(plan.sample_memories[2 * q + 1]):
                moved_of[moved_at] = values[memory + j]
                moved_at += 1
        for index in drivers.passes(plan.mode_count):
            values[plan.modes[index]] = 0.0
        t = t_new
        count += 1
        if (flags[FULL_HISTORY] != 0.0 and plan.has_settle and (located or moved_flag[0] != 0.0)
                and g[G_UNFINISHED] == g[G_UNFINISHED]):
            # Python's full history ends its run here, and its general solver takes the rest of the step
            # the switch was found in, with consistency solves of its own.
            reason = SWITCHED
            break

    out = drivers.numbers(work, "outputs")
    out[0] = count
    out[1] = reason


# ---- What the code is told of a model ---------------------------------------------------
# The compiled functions of this file, in one program for every model.
ENTRIES = ("run", "attempt", "settle", "staged")

# What the code reads of a plan, each in a cell of the plan's own: a whole number ("i"), yes
# or no ("b"), a number ("f"), or where a table of whole numbers starts ("t"; "tn" for one of
# rows that are ``n`` long). A plan that has no use for a name leaves it out.
FIELDS = (
    ("n", "i"), ("m", "i"), ("full", "i"), ("clock", "i"), ("h", "i"), ("now", "i"), ("dt", "i"),
    ("capacity", "i"), ("width", "i"), ("stop_count", "i"), ("start_count", "i"),
    ("max_iterations", "i"), ("rebuild_cost", "f"), ("record_count", "i"), ("points_column", "i"),
    ("controls_count", "i"), ("controls_size", "i"), ("integrated_count", "i"),
    ("values_count", "i"), ("previous_count", "i"), ("second_count", "i"),
    ("color_count", "i"), ("pair_count", "i"),
    ("has_predict", "b"), ("has_derive", "b"), ("holds_step", "b"), ("held", "b"),
    ("unknowns", "t"), ("control_offsets", "t"), ("sampled", "t"), ("records", "t"),
    ("values_starts", "t"), ("values_stops", "t"), ("values_columns", "t"),
    ("previous_starts", "t"), ("previous_stops", "t"), ("previous_columns", "t"),
    ("second_starts", "t"), ("second_stops", "t"), ("second_columns", "t"),
    ("integrated_rows", "t"), ("integrated_columns", "t"), ("integrated_previous", "t"),
    ("columns", "t"), ("color_starts", "t"), ("color_columns", "t"),
    ("pair_rows", "t"), ("pair_columns", "t"), ("pattern", "tn"),
    # Steps by stages; see ``staged``.
    ("big", "i"), ("stored_count", "i"), ("reference_count", "i"), ("references_slot", "i"),
    ("fixed_count", "i"), ("restart_count", "i"), ("second_slot_count", "i"), ("mode_count", "i"),
    ("consistency_rows", "i"), ("stage_size", "i"), ("mark_count", "i"), ("settle_flat", "i"),
    ("total", "i"), ("extra", "i"), ("extra_width", "i"), ("stage_stops", "i"),
    ("has_commands", "b"), ("has_formula", "b"), ("has_settle", "b"), ("has_sensing", "b"),
    ("settle_modes", "i"), ("mode_width", "i"),
    ("stored_slots", "t"), ("stage_rows", "t"), ("reference_slots", "t"), ("fixed", "t"),
    ("restart_into", "t"), ("restart_from", "t"), ("second_slots", "t"), ("modes", "t"),
    ("rate_slots", "t"), ("source_slots", "t"),
    # Which unknowns keep their values in a consistency solve; see ``_stage_asked``.
    ("ask_count", "i"), ("ask_width", "i"), ("has_probe", "b"), ("ask_rates", "t"), ("ask_bases", "t"),
    ("ask_base_of", "t"),
    ("sample_count", "i"), ("sample_laws", "b"), ("sample_times", "t"), ("sample_commands", "t"), ("sample_held", "t"),
    ("sample_memories", "t"), ("sample_active", "t"), ("memory_count", "i"), ("sample_rates", "b"),
    # Switches located in compiled code: the event Sequences, the numbers of their guards, where
    # each one's guards begin among those, and where the memory of the steps holds what they use.
    ("has_search", "b"), ("event_count", "i"), ("guard_width", "i"), ("guard_time", "i"),
    ("instant_low_time", "i"), ("instant_high_time", "i"), ("instant_fraction", "i"),
    ("event_starts", "t"), ("guard_inputs", "t"), ("ask_inputs", "t"), ("guard_slots", "t"), ("instant_lows", "t"),
    ("instant_highs", "t"), ("instant_bends", "t"), ("ask_times", "t"), ("ask_changes", "t"), ("ask_requests", "t"), ("instant_uses", "t"),
    ("command_starts", "t"), ("command_slots", "t"), ("switch_room", "i"),
    # Stages held in blocks, and their columns moved by groups; ``stage_wide`` is the length of the rows of ``s_blocks``.
    ("stage_blocks", "b"), ("stage_colored", "b"), ("stage_wide", "i"),
    # A matrix in blocks; ``tall`` and ``across`` are the shape of ``matrix`` and ``raw``, and
    # ``lu_tall`` and ``lu_across`` that of ``lu``: those of a dense matrix, or one row.
    ("blocks", "b"), ("tall", "i"), ("across", "i"), ("lu_tall", "i"), ("lu_across", "i"),
    ("entry_count", "i"), ("block_count", "i"), ("band", "i"), ("off_count", "i"), ("updates_at", "i"),
    ("updates_most", "i"),
    ("entry_rows", "t"), ("entry_columns", "t"), ("column_starts", "t"), ("slots", "t"), ("off", "t"),
    ("off_starts", "t"), ("order_rows", "t"), ("order_columns", "t"), ("row_places", "t"),
    ("column_places", "t"), ("block_starts", "t"), ("block_lower", "t"), ("block_upper", "t"),
    ("bases", "t"), ("integrated_entries", "t"),
)
# The plans a plan holds: for single steps, and for consistency solves.
RECORDS = ("single", "settle")
# The functions of a model that the code calls, by these names.
CALLS = ("plain", "commands", "accept", "predict", "derive", "outputs", "record", "formula", "restart",
         "inputs", "asks", "instant", "kept", "sensing", "probe", "onward")
# The arrays the code shares with Python, each with the field that is the length of its rows
# where it has rows and columns.
WORK = (
    ("inputs", None), ("flags", None), ("stops", None), ("starts", None), ("lower", None), ("upper", None),
    ("mask", None), ("model", None), ("matrix", "across"), ("lu", "lu_across"), ("raw", "across"), ("piv", None),
    ("column", None), ("row", None), ("prior", None), ("last", None), ("oldest", None), ("controls", None),
    ("outputs", None), ("start", None), ("x", None), ("table", "width"), ("trial", None), ("guess", None),
    ("residual", None), ("fine", None),
    ("settle", None), ("base", None), ("settle_lower", None), ("settle_upper", None), ("settle_mask", None),
    ("settle_row", None), ("settle_residual", None), ("settle_model", None), ("settle_matrix", "settle.across"),
    ("settle_lu", "settle.lu_across"), ("settle_piv", None), ("settle_column", None), ("settle_scale", None),
    ("settle_raw", "settle.across"),
    ("stage", None), ("s_stops", None), ("s_mass", "total"), ("s_slopes", "total"), ("s_real", "total"),
    ("s_real_piv", None), ("s_big", "big"), ("s_big_piv", None), ("s_rated", "extra_width"),
    ("s_sourced", "extra_width"), ("s_follows", None), ("s_heights", None), ("s_begun_values", None),
    ("s_begun_rows", None), ("s_begun_amounts", None), ("s_begun_stored", None), ("s_begun_sources", None),
    ("s_last_values", None), ("s_last_stages", "total"), ("s_peaks", None), ("s_back", None),
    ("s_values", None), ("s_previous", None), ("s_second", None), ("settle_keep", None), ("settle_back", None),
    ("s_samples", None), ("s_blocks", "stage_wide"),
    ("s_limits", None), ("s_high_values", None), ("s_high_previous", None), ("s_high_second", None),
    ("s_switches", None), ("s_moved", None), ("s_modes", None), ("s_modes_back", None),
    ("s_ask_values", None), ("s_ask_previous", None), ("s_ask_second", None), ("s_ask_marks", None),
)
# Written once and called. The others are short, and are written where they are used.
APART = (_residual, _colored, _matrix, _median, _build, _step, _eights, _sum, _square, _along, _broyden, _parts_build, _parts_factor, _band_factor, _parts_solve, _parts_step, _parts_broyden, _aged, _keep, _controls_changed,
         _predict, _next_step, _scaled_norm, _finite, _held, _rows, _difference, _rescale, _model, _solve,
         _settle_at, _stage_point, _stage_matrices, _stage_factor, _stage_move, _stage_entries,
         _stage_entry, _stage_blocks_factor, _stage_band, _stage_blocks_solve, _stage_solve, _stage_line, _stage_guess, _stage_attempt,
         _stage_keep, _settle_keep, _settle_mode, _stage_mark, _stage_back, _ask_rows, _ask_bases, _ask_shift,
         _stage_asked, _stage_settle, _stage_hold, _stage_rounding,
         _stage_slopes_off, _stage_run,
         _event_guards, _event_asking, _event_requests, _event_instant, _event_limit, _event_probe, _stage_lagged,
         _event_take, _event_untake)
