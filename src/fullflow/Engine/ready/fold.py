"""The same operation on many numbers, done by one operation of the list.

Arithmetic with arrays of vectors, such as a cross product at each of 200 places,
is written out number by number: x, y and z of the first place, then of the
second. The operations repeat after every few with their places evenly further.
Done for all x first, then all y, then all z, they are a few loops, and the
evaluator has a few operations to find its way through in place of hundreds.

Operations change their order only where no number tells: each number is given
and read in the order it was before. The numbers are the same to the last bit.
"""

from __future__ import annotations

import numpy as np

from . import ops

# What can be done many times by one operation: none of these can fail, so that no order of errors changes.
_KINDS = np.zeros(len(ops.NAMES) + 1, dtype=bool)
_KINDS[[getattr(ops, name) for name in (
    "MOV", "ADD", "SUB", "MUL", "NDIV", "NEG", "ABS", "LT", "LE", "GT", "GE", "EQ", "NE", "NOT",
    "NPOW", "ATAN2", "HYPOT", "NMAX2", "NMIN2", "PICK")]] = True
# And what can be done so where the order stays what it is: these read tables, which are not looked at here.
_IN_ORDER = np.zeros(len(ops.NAMES) + 1, dtype=bool)
_IN_ORDER[ops.INTERP] = True
_READS = np.array(ops.READS)
# After how many operations a stretch may repeat, and how often it has to.
_LONGEST, _LEAST = 32, 4
_MIX = np.array([1_000_003, 998_244_353, 754_974_721, 469_762_049, 167_772_161], dtype=np.int64)
# A list or a stretch of fewer operations is left as it is.
_SHORT = 12


def folded(rows):
    """``rows`` with stretches that repeat done by ``MANY`` and ``EVERY``; the same array where there are none."""
    if len(rows) < _SHORT:
        return rows
    kinds = rows[:, 0]
    count = len(rows)
    many = kinds == ops.MANY
    # The operation after a MANY belongs to it, and only a few numbers at a time are taken apart.
    second = np.zeros(count, dtype=bool)
    second[1:] = many[:-1]
    fits = _KINDS[kinds] | _IN_ORDER[kinds]
    few = np.nonzero(many)[0]
    fits[few] = _KINDS[kinds[few + 1]] & (rows[few, 1] <= _LONGEST)
    fits[few + 1] = fits[few]
    targets = _targets(rows)
    # Stretches of operations that fit, with no jump into the middle of one.
    edges = np.zeros(count + 1, dtype=bool)
    edges[0] = edges[count] = True
    edges[1:count] = fits[1:] != fits[:-1]
    edges[targets] = True
    ends = np.nonzero(edges)[0]
    parts, moved, done = [], [], 0
    for start, stop in zip(ends[:-1].tolist(), ends[1:].tolist()):
        if stop - start < _SHORT or not fits[start]:
            continue
        found = _stretch(rows[start:stop], second[start:stop])
        if found is not None:
            parts += [rows[done:start], found]
            moved.append((start, stop, len(found)))
            done = stop
    if not parts:
        return rows
    parts.append(rows[done:])
    # Where each operation lies now, for the jumps.
    place = np.arange(count + 1)
    for start, stop, length in moved:
        place[start + 1:stop] = -1
        place[stop:] -= stop - start - length
    result = np.concatenate(parts)
    for column, chosen in ((1, kinds == ops.JMP), (2, (kinds == ops.JZ) | (kinds == ops.JNZ) | (kinds == ops.SAME))):
        index = np.nonzero(chosen)[0]
        if len(index):
            result[place[index], column] = place[index + 1 + rows[index, column]] - place[index + 1]
    return np.ascontiguousarray(result, dtype=np.int32)


def _targets(rows):
    """Where the jumps of ``rows`` lead."""
    kinds = rows[:, 0]
    always, tested = np.nonzero(kinds == ops.JMP)[0], np.nonzero((kinds == ops.JZ) | (kinds == ops.JNZ) | (kinds == ops.SAME))[0]
    return np.concatenate((always + 1 + rows[always, 1], tested + 1 + rows[tested, 2]))


def _stretch(rows, second):
    """``rows``, which run one after another, with what repeats folded; None where nothing does."""
    firsts = np.nonzero(~second)[0]
    many = rows[firsts, 0] == ops.MANY
    times = np.where(many, rows[firsts, 1], 1)
    # One row for each number, and which operation of ``rows`` it is of.
    owner = np.repeat(np.arange(len(firsts)), times)
    if len(owner) < _SHORT:
        return None
    index = np.arange(len(owner)) - np.repeat(np.cumsum(times) - times, times)
    single = rows[firsts + many][owner].astype(np.int64)
    apart = np.where(many[:, None], rows[firsts, 2:5], 0)[owner]
    single[:, 1:4] += apart * index[:, None]
    # What the operations cost to find: one of MANY is two rows.
    cost = (1 + many) / times
    cost = np.concatenate(([0.0], np.cumsum(cost[owner])))
    whole = np.zeros(len(owner) + 1, dtype=bool)
    whole[np.cumsum(times) - times] = whole[-1] = True

    # One number for each operation: what is even in all its places is even in this. ``_even`` looks at the places.
    mixed = (single * _MIX).sum(axis=1)
    found = []                      # (what it saves, where it begins, after how many it repeats, how often)
    for period in range(1, min(_LONGEST, len(owner) // _LEAST) + 1):
        step = mixed[period:] - mixed[:-period]
        even = step[period:] == step[:-period]
        # Runs of ``even``: so many operations and two periods more repeat evenly.
        if not even.any():
            continue
        change = np.flatnonzero(np.diff(np.concatenate(([0], even.view(np.int8), [0]))))
        for begin, end in change.reshape(-1, 2).tolist():
            often = (end - begin) // period + 2
            if often >= _LEAST:
                saves = cost[begin + often * period] - cost[begin] - 2 * period
                if saves > 0.4 * (cost[begin + often * period] - cost[begin]):
                    found.append((saves, begin, period, often))
    if not found:
        return None
    # The most is taken first, and of what overlaps it nothing.
    found.sort(key=lambda each: (-each[0], each[2], each[1]))
    taken, used = [], np.zeros(len(owner), dtype=bool)
    for _, begin, period, often in found:
        end = begin + period * often
        # Whole operations of ``rows`` only: a MANY of which a part is left stays as it is.
        if used[begin:end].any() or not whole[begin] or not whole[end]:
            continue
        block = single[begin:end]
        if not _even(block, period):
            continue
        if period == 1 and not many[owner[begin]] or _may_turn(block, period, often):
            used[begin:end] = True
            taken.append((begin, end, period, often))
    if not taken:
        return None
    taken.sort()
    parts, done = [], 0
    bounds = np.append(firsts, len(rows))
    for begin, end, period, often in taken:
        first, last = owner[begin], owner[end - 1] + 1
        parts.append(rows[done:bounds[first]])
        made = np.zeros((2 * period, 5), dtype=np.int64)
        # ``derive`` works through what was written out one by one, and leaves what MANY did to differences.
        apart = many[owner[begin:end]].reshape(often, period).any(axis=0)
        made[::2, 0] = np.where(apart, ops.MANY, ops.EVERY)
        made[::2, 1] = often
        made[::2, 2:5] = single[begin + period:begin + 2 * period, 1:4] - single[begin:begin + period, 1:4]
        made[1::2] = single[begin:begin + period]
        parts.append(made.astype(np.int32))
        done = bounds[last]
    parts.append(rows[done:])
    return np.concatenate(parts)


def _even(block, period):
    """Whether the operations of ``block`` repeat after ``period``, with their places as much further each time."""
    step = block[period:] - block[:-period]
    # What is no place, such as the number of a table, is the same for all that one operation does.
    fixed = np.concatenate((np.ones((period, 1), dtype=bool), ~_READS[block[:period, 0]]), axis=1)
    fixed[:, 1] = False
    return not step[:period][fixed].any() and bool((step[period:] == step[:-period]).all())


def _may_turn(block, period, often):
    """Whether the operations of ``block`` may be done column by column, not row by row, with the same numbers."""
    if _IN_ORDER[block[:period, 0]].any():
        return False
    reads = _READS[block[:, 0]]
    before = np.arange(len(block))
    after = (before % period) * often + before // period
    places, old, new, gives = [block[:, 1]], [before], [after], [np.ones(len(block), dtype=bool)]
    for column in range(4):
        chosen = np.nonzero(reads[:, column])[0]
        places.append(block[chosen, column + 1])
        old.append(before[chosen])
        new.append(after[chosen])
        gives.append(np.zeros(len(chosen), dtype=bool))
    places, old, new, gives = map(np.concatenate, (places, old, new, gives))
    given = np.zeros(int(places.max()) + 1, dtype=bool)
    given[places[gives]] = True
    chosen = given[places]
    places, old, new = places[chosen], old[chosen], new[chosen]
    order = np.lexsort((old, places))
    places, new = places[order], new[order]
    # Whoever gives or reads a number that is given here does so in the order it did.
    return not ((places[1:] == places[:-1]) & (new[1:] < new[:-1])).any()
