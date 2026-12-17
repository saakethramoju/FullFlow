"""Runs of plain transient steps as one compiled loop.

The compiler reads ``run`` once per network and compiles it with the
residual, its derivatives and the step entries. The loop takes the same
decisions as ``Lane`` and ``newton_solve``, step for step, and stops where
those would hand a step to the general solver.
"""

from __future__ import annotations

import math

import numpy as np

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


class Plan:
    """What the compiled loop knows when it is built."""

    _holds_no_states = True


def _resolution(a, b):
    return 64.0 * 2.220446049250313e-16 * max(1.0, abs(a), abs(b))


def _residual(plan, x, r):
    """Rows at ``x`` into ``r``; False when Python must evaluate the point."""
    point = drivers.buffer("x", plan.n)
    for j in drivers.passes(plan.n):
        point[j] = x[j]
    status = drivers.call(plan.plain)
    out = drivers.buffer("out", plan.m)
    for i in drivers.passes(plan.m):
        r[i] = out[i]
    return status == 0


def _jacobian(plan, x, jac):
    """d rows / d x at ``x`` into ``jac``; False when Python must evaluate it."""
    n, m, k = plan.n, plan.m, plan.lanes
    point = drivers.buffer("x", n)
    for j in drivers.passes(n):
        point[j] = x[j]
    seeds = drivers.buffer("x_t", n * k)
    tangents = drivers.buffer("values_t", plan.values_size * k)
    out = drivers.buffer("out_t", m * k)
    for chunk in drivers.passes(plan.chunk_count):
        start = chunk * k
        stop = min(start + k, n)
        for j in drivers.passes(n * k):
            seeds[j] = 0.0
        for j in drivers.span(start, stop):
            seeds[j * k + (j - start)] = 1.0
        for span in drivers.passes(plan.tangent_count):
            for j in drivers.span(plan.tangent_starts[span] * k, plan.tangent_stops[span] * k):
                tangents[j] = 0.0
        if drivers.call(plan.derivative) != 0:
            return False
        for i in drivers.passes(m):
            for c in drivers.passes(stop - start):
                jac[i, start + c] = out[i * k + c]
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
            size = 0.0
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


def _broyden(plan, dx, change, matrix, lu, piv, column):
    """``JacobianModel.broyden`` for a dense matrix; False leaves the model as it was."""
    n = plan.n
    s = drivers.zeros(n)
    for j in drivers.passes(n):
        s[j] = dx[j] / column[j]
    ss = float(np.dot(s, s))
    if not ss > 0.0:
        return False
    product = matrix @ s
    updated = matrix + np.outer(change - product, s / ss)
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
    for index in range(len(plan.sampled)):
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


def _scaled_norm(plan, r, row, scaled):
    norm = 0.0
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
    values = drivers.buffer("values", plan.values_size)
    previous = drivers.buffer("previous", plan.previous_size)
    second = drivers.buffer("second", plan.second_size)
    keep_values = drivers.buffer("keep_values", plan.values_size)
    keep_previous = drivers.buffer("keep_previous", plan.previous_size)
    keep_second = drivers.buffer("keep_second", plan.second_size)
    scalars = drivers.buffer("scalars", 1)

    inputs = drivers.numbers(work, "inputs")
    t = inputs[0]
    t_final = inputs[1]
    nominal = inputs[2]
    rtol = inputs[3]
    old_dt = inputs[4]
    last_time = inputs[5]
    h2 = inputs[6]
    flags = drivers.zeros(8)
    given = drivers.numbers(work, "flags")
    for index in drivers.passes(8):
        flags[index] = given[index]
    recovery = flags[RECOVERY]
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
    for index in drivers.passes(4):
        model[index] = given_model[index]
    given_matrix = drivers.numbers(work, "matrix")
    given_lu = drivers.numbers(work, "lu")
    given_raw = drivers.numbers(work, "raw")
    for i in drivers.passes(n):
        for j in drivers.passes(n):
            matrix[i, j] = given_matrix[i, j]
            lu[i, j] = given_lu[i, j]
    for i in drivers.passes(m):
        for j in drivers.passes(n):
            raw[i, j] = given_raw[i, j]
    given_piv = drivers.numbers(work, "piv")
    given_column = drivers.numbers(work, "column")
    given_row = drivers.numbers(work, "row")
    for j in drivers.passes(n):
        piv[j] = given_piv[j]
        column[j] = given_column[j]
    for i in drivers.passes(m):
        row[i] = given_row[i]

    prior = drivers.zeros(n)
    last = drivers.zeros(n)
    oldest = drivers.zeros(n)
    given_prior = drivers.numbers(work, "prior")
    given_last = drivers.numbers(work, "last")
    given_oldest = drivers.numbers(work, "oldest")
    for j in drivers.passes(n):
        prior[j] = given_prior[j]
        last[j] = given_last[j]
        oldest[j] = given_oldest[j]
    controls_count = len(plan.sampled)
    controls = drivers.zeros(max(controls_count, 1))
    current = drivers.zeros(max(controls_count, 1))
    given_controls = drivers.numbers(work, "controls")
    for index in drivers.passes(controls_count):
        controls[index] = given_controls[index]

    # Kept to undo a failed step.
    saved_model = drivers.zeros(4)
    saved_matrix = drivers.zeros((n, n))
    saved_lu = drivers.zeros((n, n))
    saved_piv = drivers.zeros(n)
    saved_column = drivers.zeros(n)
    saved_row = drivers.zeros(m)
    saved_raw = drivers.zeros((m, n))

    counts = drivers.zeros(2)
    table = drivers.zeros((plan.capacity, plan.columns))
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
        if t_final - t_new <= tolerance or t_new >= t_final:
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
            for index in drivers.span(plan.values_starts[span], plan.values_stops[span]):
                keep_values[index] = values[index]
        for span in drivers.passes(plan.previous_count):
            for index in drivers.span(plan.previous_starts[span], plan.previous_stops[span]):
                keep_previous[index] = previous[index]
        for span in drivers.passes(plan.second_count):
            for index in drivers.span(plan.second_starts[span], plan.second_stops[span]):
                keep_second[index] = second[index]
        for index in drivers.passes(4):
            saved_model[index] = model[index]
        for i in drivers.passes(n):
            saved_piv[i] = piv[i]
            saved_column[i] = column[i]
            for j in drivers.passes(n):
                saved_matrix[i, j] = matrix[i, j]
                saved_lu[i, j] = lu[i, j]
        for i in drivers.passes(m):
            saved_row[i] = row[i]
            for j in drivers.passes(n):
                saved_raw[i, j] = raw[i, j]
        saved_counts = (counts[RESIDUALS], counts[BUILDS])

        values[plan.clock] = t_new
        scalars[0] = dt
        if plan.h >= 0:
            values[plan.h] = dt
        failed = False
        calls = 0
        builds = 0
        iterations = 0
        if plan.has_predict:
            values[plan.now] = now
            values[plan.dt] = dt_step
            if drivers.call(plan.predict) != 0:
                failed = True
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
                    if not _jacobian(plan, x, jac):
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
                    trial_norm = 0.0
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
                        if not _jacobian(plan, x, jac):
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
                for index in drivers.span(plan.values_starts[span], plan.values_stops[span]):
                    values[index] = keep_values[index]
            for span in drivers.passes(plan.previous_count):
                for index in drivers.span(plan.previous_starts[span], plan.previous_stops[span]):
                    previous[index] = keep_previous[index]
            for span in drivers.passes(plan.second_count):
                for index in drivers.span(plan.second_starts[span], plan.second_stops[span]):
                    second[index] = keep_second[index]
            for index in drivers.passes(4):
                model[index] = saved_model[index]
            for i in drivers.passes(n):
                piv[i] = saved_piv[i]
                column[i] = saved_column[i]
                for j in drivers.passes(n):
                    matrix[i, j] = saved_matrix[i, j]
                    lu[i, j] = saved_lu[i, j]
            for i in drivers.passes(m):
                row[i] = saved_row[i]
                for j in drivers.passes(n):
                    raw[i, j] = saved_raw[i, j]
            counts[RESIDUALS] = saved_counts[0]
            counts[BUILDS] = saved_counts[1]
            break

        # The accepted step.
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
        consistent = flags[HAS_PRIOR] != 0.0 and flags[HAS_LAST] != 0.0 and flags[HAS_LAST_DT] != 0.0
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
    for index in drivers.passes(4):
        given_model[index] = model[index]
    for i in drivers.passes(n):
        for j in drivers.passes(n):
            given_matrix[i, j] = matrix[i, j]
            given_lu[i, j] = lu[i, j]
    for i in drivers.passes(m):
        for j in drivers.passes(n):
            given_raw[i, j] = raw[i, j]
    for j in drivers.passes(n):
        given_piv[j] = piv[j]
        given_column[j] = column[j]
        given_prior[j] = prior[j]
        given_last[j] = last[j]
        given_oldest[j] = oldest[j]
    for i in drivers.passes(m):
        given_row[i] = row[i]
    for index in drivers.passes(controls_count):
        given_controls[index] = controls[index]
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
    table_out = drivers.numbers(work, "table")
    for i in drivers.passes(plan.capacity):
        for j in drivers.passes(plan.columns):
            table_out[i, j] = table[i, j]
