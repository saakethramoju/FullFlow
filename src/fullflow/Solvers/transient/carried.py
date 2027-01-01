"""Unknowns that keep their value where a network is made consistent at one instant.

A consistency solve finds the unknowns at a fixed time with the rates held, after a switch
or at a start. That suits an equation that only reads a rate. It does not suit an equation
that is the rate equation of its own unknown, such as the inertia of the liquid in a line,
``Balance(variable=q, function=head - R * q - L * q.derivative)``: there the unknown is a
quantity with a history. It keeps its value through the switch and its rate changes.
Solved with the rate held, it would jump to where the old rate puts it.

Which of the two an equation is, is asked of the equation at the point: its unknown keeps
its value where a small change of it moves the equation more through the rates, as a
look-ahead step takes them, than directly. Its row then says "the value it had", and the
look-ahead steps that follow give its rate. An equation that a rate only feeds back into
weakly stays as it was.
"""

from __future__ import annotations

import numpy as np

# The change of an unknown that asks its equation, as a part of the unknown's size.
_STEP = 6.055454452393343e-06
# The change of every rate that shows which equations read a rate, as a part of the rate's size.
BUMP = 1.0e-3
# ``apart``'s factors, as many as were asked for so far.
_APART = ()


def apart(count):
    """How far each of ``count`` or more unknowns moves, as a part of its own step, where they are moved together.

    Numbers between 1/2 and 1 that follow no rule (the generator of Park and Miller). Moves in a simple ratio
    cancel in a quantity where the unknowns stand in the inverse ratio: equal moves in the difference of two
    flows of one size, or 1 and 1/sqrt(2) where one flow is sqrt(2) times the other.
    """
    global _APART
    if len(_APART) < count:
        made, seed = [], 1
        while len(made) < max(count, 2 * len(_APART), 16):
            seed = 48271 * seed % 2147483647
            made.append(0.5 + 0.5 * (seed / 2147483647.0))
        _APART = tuple(made)
    return _APART


def pairs(cache, variables, indices):
    """(row, column) of each balance equation whose own unknown is one of ``variables``.

    Rows count as ``collect_consistency_residuals`` gives them, columns as ``variables``
    does. An unknown that two equations name has no equation of its own.
    """
    from fullflow.Solvers.equations import balance_object_equations
    from fullflow.Solvers.rates import listing
    from fullflow.System.StateArray import StateArray

    column = {id(state): j for j, state in enumerate(variables)}
    found, first = [], {}
    row = len(indices)

    def add(variable):
        nonlocal row
        key = id(variable)
        if key in column:
            if key in first:
                found[first[key]] = None
            else:
                first[key] = len(found)
                found.append((row, column[key]))
        row += 1

    with listing(cache.network):
        for owner in cache.algebraic_residual_owners:
            for equation in cache._component_balance_equations(owner):
                add(equation.variable)
        for balance in cache.balance_residual_owners:
            if isinstance(balance.variable, StateArray):
                for equation in balance_object_equations(balance):
                    add(equation.variable)
            else:
                add(balance.variable)
    return tuple(pair for pair in found if pair is not None), row


def kept_values(found, x, rows, evaluate, bases, shift, upper, memory=None, held=None):
    """For each pair of ``found`` the value its unknown keeps at ``x``, NaN where it moves.

    ``rows`` are the equations at ``x``. ``evaluate(x)`` gives them at another point, or with
    other rates; ``bases()`` gives the quantities whose rates are read, as the last evaluation
    left them, in one array; ``shift(changes)`` adds to every rate what a look-ahead step
    makes of these changes of the quantities, ``shift(True)`` moves every rate a little, and
    ``shift(None)`` puts the rates back. The point is left for the caller to put back.
    ``memory``, a dictionary the caller keeps, saves evaluations and changes no answer.
    ``held``, the values kept at this instant before, at other rates: each keeps its value
    where its equation still reads a rate.
    """
    kept = np.full(len(found), np.nan)
    if not len(found):
        return kept
    start = bases()
    shift(True)
    try:
        moved = evaluate(x)
    finally:
        shift(None)
    if moved is None or not np.all(np.isfinite(moved)):
        # The rates moved too far for the equations: every pair is asked itself.
        reading = list(range(len(found)))
    else:
        reading = [q for q, (row, _) in enumerate(found) if moved[row] != rows[row]]
    if held is not None:
        # An equation that reads no rate here is met by no rate: its unknown moves.
        for q in reading:
            kept[q] = held[q]
        return kept
    if not reading:
        return kept
    steps = {}
    for q in reading:
        column = found[q][1]
        step = _STEP * max(abs(x[column]), 1.0)
        steps[q] = -step if x[column] + step > upper[column] else step
    if len(reading) > 1 and (memory is None or memory.get("together", True)):
        # All of them at once: where no quantity whose rate is read changes, none of these
        # unknowns reaches an equation through a rate. Asked only where it was so last time.
        trial = x.copy()
        factors = apart(len(found))
        for q in reading:
            trial[found[q][1]] += steps[q] * factors[q]
        held = evaluate(trial) is not None and not np.any(bases() != start)
        if memory is not None:
            memory["together"] = held
        if held:
            return kept
    elif memory is not None and len(reading) > 1:
        # Every eighth time it is asked all the same.
        memory["skipped"] = memory.get("skipped", 0) + 1
        if memory["skipped"] >= 8:
            memory["skipped"], memory["together"] = 0, True
    for q in reading:
        row, column = found[q]
        trial = x.copy()
        trial[column] += steps[q]
        direct = evaluate(trial)
        if direct is None or not np.isfinite(direct[row]):
            continue
        changes = bases() - start
        if not np.any(changes != 0.0):
            continue
        shift(changes)
        try:
            through = evaluate(x)
        finally:
            shift(None)
        if through is None or not np.isfinite(through[row]):
            continue
        if abs(through[row] - rows[row]) > abs(direct[row] - rows[row]):
            kept[q] = x[column]
    return kept


def keep(rows, x, found, kept):
    """``rows`` with the row of each kept unknown saying that it has the value it keeps."""
    for (row, column), value in zip(found, kept):
        if value == value:
            rows[row] = (x[column] - value) / max(abs(value), 1.0)
    return rows


def keep_matrix(matrix, found, kept):
    """The derivatives of ``keep``'s rows, in a matrix of the rows' derivatives."""
    for (row, column), value in zip(found, kept):
        if value == value:
            matrix[row, :] = 0.0
            matrix[row, column] = 1.0 / max(abs(value), 1.0)
    return matrix
