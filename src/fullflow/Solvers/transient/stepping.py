"""Runs of plain transient steps as one compiled loop.

The compiler reads ``run``, ``attempt`` and ``settle`` once, into one program
for every model: what the loop knows of a model it reads from its ``plan``
when it runs, and the model's rows and step entries are called by name; see
``Engine.compiler.kernel``. The loop takes the same decisions as ``Lane``
and ``newton_solve``, step for step, and stops where those would hand a step
to the general solver.

The end of this file says what a plan holds for the code. The code is kept
with the package as it was read, so that no model waits for it to be read;
``tests/test_kernel.py`` says how to write it out again after a change here.
"""

from __future__ import annotations

import math


from fullflow.Engine.compiler import drivers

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
# How an attempt or a consistency solve ended.
SOLVED, ENTRY_STOPPED, NEWTON_FAILED = 0.0, 1.0, 2.0
# Why Newton failed: no matrix could be made, a point needs Python, the step was not finite,
# the residual did not fall with a matrix made at the point, or the iterations ran out.
NO_MATRIX, NEEDS_PYTHON, BAD_STEP, NO_DESCENT, NOT_CONVERGED = 1.0, 2.0, 3.0, 4.0, 5.0
# Positions in the ``settle`` numbers of one consistency solve.
S_RTOL, S_STATUS, S_CALLS, S_BUILDS, S_ERROR, S_ITERATED, S_WHY = range(7)
# Forward-difference step of ``ColoredJacobian``.
_DIFFERENCE = 2.220446049250313e-16 ** (1.0 / 3.0)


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


def _build(plan, x, jac, mask, use_scale, matrix, lu, piv, column, row, raw):
    """``JacobianModel.from_jacobian`` in place; False when the matrix is not finite."""
    n, m = plan.n, plan.m
    for j in drivers.passes(n):
        column[j] = max(abs(x[j]), 1.0)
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


def _step(plan, lu, piv, column, scaled, dx):
    """``JacobianModel.step``: dx = -solve(scaled) * column scales."""
    rhs = drivers.zeros(plan.n)
    for i in drivers.passes(plan.n):
        rhs[i] = scaled[i]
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


def _broyden(plan, dx, change, matrix, lu, piv, column):
    """``JacobianModel.broyden`` for a dense matrix; False leaves the model as it was."""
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
    updated = drivers.zeros((n, n))
    for i in drivers.passes(n):
        difference = change[i] - product[i]
        for j in drivers.passes(n):
            updated[i, j] = matrix[i, j] + difference * share[j]
    factors = drivers.zeros((n, n))
    for i in drivers.passes(n):
        for j in drivers.passes(n):
            if not math.isfinite(updated[i, j]):
                return False
            factors[j, i] = updated[i, j]
    pivots = drivers.zeros(n)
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
    if not _step(plan, lu, piv, column, scaled, dx):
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
    matrix = drivers.zeros((n, n))
    lu = drivers.zeros((n, n))
    piv = drivers.zeros(n)
    column = drivers.zeros(n)
    row = drivers.zeros(m)
    raw = drivers.zeros((m, n))
    given_model = drivers.numbers(work, "model")
    drivers.copy(model, given_model, 0, 4)
    given_matrix = drivers.numbers(work, "matrix")
    given_lu = drivers.numbers(work, "lu")
    given_raw = drivers.numbers(work, "raw")
    drivers.copy(matrix, given_matrix, 0, n * n)
    drivers.copy(lu, given_lu, 0, n * n)
    drivers.copy(raw, given_raw, 0, m * n)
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
    saved_matrix = drivers.zeros((n, n))
    saved_lu = drivers.zeros((n, n))
    saved_piv = drivers.zeros(n)
    saved_column = drivers.zeros(n)
    saved_row = drivers.zeros(m)
    saved_raw = drivers.zeros((m, n))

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
    jac = drivers.zeros((m, n))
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
        drivers.copy(saved_matrix, matrix, 0, n * n)
        drivers.copy(saved_lu, lu, 0, n * n)
        drivers.copy(saved_row, row, 0, m)
        drivers.copy(saved_raw, raw, 0, m * n)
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
                    if not _step(plan, lu, piv, column, scaled, dx):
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
                        for i in drivers.passes(m):
                            change[i] = trial_scaled[i] - scaled[i]
                        if _broyden(plan, dx, change, matrix, lu, piv, column):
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
                        if needed > threshold or needed > plan.max_iterations - iteration:
                            rebuild = True
                    if rebuild:
                        # A fresh matrix at the current iterate.
                        if not _matrix(plan, x, r, upper, 1.0, jac, trial, r_trial, extra):
                            failed = True
                            break
                        counts[BUILDS] += 1
                        use_scale = model[HAS] != 0.0 and model[SCALE_TIME] == t_new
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
            drivers.copy(matrix, saved_matrix, 0, n * n)
            drivers.copy(lu, saved_lu, 0, n * n)
            drivers.copy(row, saved_row, 0, m)
            drivers.copy(raw, saved_raw, 0, m * n)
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
    drivers.copy(given_matrix, matrix, 0, n * n)
    drivers.copy(given_lu, lu, 0, n * n)
    drivers.copy(given_raw, raw, 0, m * n)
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
    for i in drivers.passes(p.m):
        for j in drivers.passes(p.n):
            jac[i, j] = raw[i, j]
    for index in drivers.passes(p.integrated_count):
        j = p.integrated_columns[index]
        scale = max(abs(x[j]), abs(previous[p.integrated_previous[index]]), 1.0)
        jac[p.integrated_rows[index], j] += change / scale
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
    if not force and model[HAS] != 0.0:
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


def _solve(p, x, r, dt, t_new, rtol, first, check, fine, shorter, lower, upper, mask, previous, base, model,
           matrix, lu, piv, column, row, raw, tally):
    """``newton_solve`` from ``x``, whose rows are ``r``; True with the solution and its rows in place.

    ``first`` is what the starting point has to pass to be taken as it is. Where ``check``
    is not zero, ``fine`` says how far each unknown may still move, and Newton goes on from
    where the tolerance was met as ``newton_solve`` does with its ``fine``. ``shorter`` is
    what the difference step of a matrix is shortened by.

    ``tally`` gains the evaluations and matrices used and holds the iterations taken, why
    the solve failed, and whether it began with a matrix that was made elsewhere.
    """
    n, m = p.n, p.m
    scaled = drivers.zeros(m)
    dx = drivers.zeros(n)
    trial = drivers.zeros(n)
    r_trial = drivers.zeros(m)
    trial_scaled = drivers.zeros(m)
    change = drivers.zeros(m)
    jac = drivers.zeros((m, n))
    probe = drivers.zeros(n)
    r_probe = drivers.zeros(m)
    built = drivers.zeros(1)
    converged = False
    asked = drivers.buffer("scalars")
    asked[1] = 0.0
    failed = not _model(p, x, r, dt, t_new, False, shorter, lower, upper, mask, previous, base, model, matrix,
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
            if not _step(p, lu, piv, column, scaled, dx):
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
                        if trial_norm < norm:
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
                        for i in drivers.passes(m):
                            change[i] = trial_scaled[i] - scaled[i]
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
                for i in drivers.passes(m):
                    change[i] = trial_scaled[i] - scaled[i]
                if not p.held and _broyden(p, dx, change, matrix, lu, piv, column):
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
                if needed > threshold or needed > p.max_iterations - iteration:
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
            for j in drivers.passes(n):
                kept_x[j] = x[j]
                dx[j] = trial[j] - x[j]
                x[j] = trial[j]
            for i in drivers.passes(m):
                kept_r[i] = r[i]
                change[i] = trial_scaled[i] - scaled[i]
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
    matrix = drivers.zeros((n, n))
    lu = drivers.zeros((n, n))
    piv = drivers.zeros(n)
    column = drivers.zeros(n)
    row = drivers.zeros(m)
    raw = drivers.zeros((m, n))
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
    drivers.copy(matrix, given_matrix, 0, n * n)
    drivers.copy(lu, given_lu, 0, n * n)
    drivers.copy(row, given_row, 0, m)
    drivers.copy(raw, given_raw, 0, m * n)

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
            for again in drivers.passes(2):
                solved = _solve(plan.single, x, r, dt, t_new, rtol, first, check, fine, shorter, lower, upper, mask,
                                previous, base, model, matrix, lu, piv, column, row, raw, tally)
                tally[2] += taken
                if solved or again == 1 or tally[4] == 0.0 or tally[3] == NEEDS_PYTHON:
                    break
                # The matrix this solve began with was made elsewhere and led it away from the
                # solution: it begins again at its start with a matrix made there, as
                # ``_engine_run_once`` does.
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
    drivers.copy(given_matrix, matrix, 0, n * n)
    drivers.copy(given_lu, lu, 0, n * n)
    drivers.copy(given_row, row, 0, m)
    drivers.copy(given_raw, raw, 0, m * n)


def settle(plan, work):
    """Newton on the consistency rows at the buffers' time, as ``ConsistencySolver._buffer_solve``.

    ``base`` holds every unknown, integrated States at the values they keep;
    the others are solved in place. The buffers end at the solved point.
    """
    p = plan.settle
    n, m = p.n, p.m
    numbers = drivers.numbers(work, "settle")
    rtol = numbers[S_RTOL]
    base = drivers.numbers(work, "base")
    lower = drivers.numbers(work, "settle_lower")
    upper = drivers.numbers(work, "settle_upper")
    mask = drivers.numbers(work, "settle_mask")
    scales = drivers.numbers(work, "settle_row")
    residual = drivers.numbers(work, "settle_residual")
    previous = drivers.zeros(1)
    # Kept between solves: the caller clears ``model`` when the matrix belongs to other commands.
    model = drivers.numbers(work, "settle_model")
    matrix = drivers.numbers(work, "settle_matrix")
    lu = drivers.numbers(work, "settle_lu")
    piv = drivers.numbers(work, "settle_piv")
    column = drivers.numbers(work, "settle_column")
    row = drivers.numbers(work, "settle_scale")
    raw = drivers.numbers(work, "settle_raw")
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
                            model, matrix, lu, piv, column, row, raw, tally)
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


# ---- What the code is told of a model ---------------------------------------------------
# The compiled functions of this file, in one program for every model.
ENTRIES = ("run", "attempt", "settle")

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
)
# The plans a plan holds: for single steps, and for consistency solves.
RECORDS = ("single", "settle")
# The functions of a model that the code calls, by these names.
CALLS = ("plain", "commands", "accept", "predict", "derive")
# The arrays the code shares with Python, each with the field that is the length of its rows
# where it has rows and columns.
WORK = (
    ("inputs", None), ("flags", None), ("stops", None), ("starts", None), ("lower", None), ("upper", None),
    ("mask", None), ("model", None), ("matrix", "n"), ("lu", "n"), ("raw", "n"), ("piv", None),
    ("column", None), ("row", None), ("prior", None), ("last", None), ("oldest", None), ("controls", None),
    ("outputs", None), ("start", None), ("x", None), ("table", "width"), ("trial", None), ("guess", None),
    ("residual", None), ("fine", None),
    ("settle", None), ("base", None), ("settle_lower", None), ("settle_upper", None), ("settle_mask", None),
    ("settle_row", None), ("settle_residual", None), ("settle_model", None), ("settle_matrix", "settle.n"),
    ("settle_lu", "settle.n"), ("settle_piv", None), ("settle_column", None), ("settle_scale", None),
    ("settle_raw", "settle.n"),
)
# Written once and called. The others are short, and are written where they are used.
APART = (_residual, _matrix, _median, _build, _step, _eights, _sum, _square, _along, _broyden, _controls_changed,
         _predict, _next_step, _scaled_norm, _finite, _held, _rows, _difference, _rescale, _model, _solve)
