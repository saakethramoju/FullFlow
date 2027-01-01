"""Loops whose passes work out the same numbers again: only the first pass does so.

A loop in a component, such as a search for the root of an equation, often has
``gamma + 1.0`` or a power of a number inside that no pass changes. The loop is
written out twice: its first pass with everything, and those after it without
the operations that would give what the first gave. What the first pass does,
and with which error it may stop, stays what it was.
"""

from __future__ import annotations

import numpy as np

from . import ops
from .same import _List, _OTHERS

# Longer loops are left as they are, and those that have fewer operations to leave out.
_LONGEST, _LEAST = 400, 3
_DEAR = (ops.POW, ops.MATH, ops.NPOW, ops.NMATH)


def shortened(rows, table, inputs, step):
    """``rows`` with the loops that have numbers no pass changes written out twice.

    Gives the list, where each operation lies in it now, and where each of these loops begins and ends.
    """
    listed = _List(rows, table, inputs, step)
    found = []
    # Each loop is where one jump goes back; one with several, or with another inside it, is left.
    for index in np.nonzero(listed.leading <= listed.jumping)[0].tolist():
        head, back = int(listed.leading[index]), int(listed.jumping[index])
        if back - head > _LONGEST:
            continue
        jumping, leading = listed.within(head, back + 1)
        low, high = np.searchsorted(listed.arriving, (head + 1, back + 1))
        entering = high - low != ((leading > head) & (leading <= back)).sum()
        if (leading <= jumping).sum() != 1 or (leading < head).any() or entering \
                or _OTHERS[rows[head:back + 1, 0]].any():
            continue
        left = _unchanging(listed, head, back)
        if len(left) >= _LEAST or any(rows[each, 0] in _DEAR for each in left):
            found.append((head, back, left))
    if not found:
        return rows, np.arange(len(rows) + 1), []
    found.sort()
    count = len(rows)
    kinds = rows[:, 0]
    # Every operation of the new list, by the old one that it is, and for each loop where its second writing lies.
    order, second, joins, where = [], {}, {}, np.zeros(count + 1, dtype=np.int64)
    done = at = 0
    for head, back, left in found:
        order += range(done, back + 1)
        where[done:back + 1] = np.arange(at, at + back + 1 - done)
        at += back + 1 - done
        joins[back] = at                # a jump over the second writing, for the way out at the end of the first
        order.append(-1)
        at += 1
        places = {}
        for each in range(head, back + 1):
            places[each] = at
            if each not in left:
                order.append(each)
                at += 1
        second[back] = (head, places, at)
        done = back + 1
    order += range(done, count)
    where[done:] = np.arange(at, at + count + 1 - done)
    result = np.zeros((len(order), 5), dtype=rows.dtype)
    order = np.array(order)
    result[order >= 0] = rows[order[order >= 0]]

    def lead(place, target):
        result[place, 1 if result[place, 0] == ops.JMP else 2] = target - place - 1

    for index in range(len(listed.jumping)):
        source, target = int(listed.jumping[index]), int(listed.leading[index])
        lead(int(where[source]), int(where[target]))
    for back, (head, places, end) in second.items():
        result[joins[back]] = (ops.JMP, end - joins[back] - 1, 0, 0, 0)
        # From the first pass into the second, and from there back to its own start.
        lead(int(where[back]), places[head])
        for source, place in places.items():
            target = listed.jumps.get(source)
            if target is not None:
                lead(place, places[target] if head <= target <= back else int(where[target]))
    return result, where, [(int(where[head]), end) for head, _, end in second.values()]


def _unchanging(listed, head, back):
    """The operations of a loop that every pass runs, and that give in each what they gave in the first."""
    rows = listed.rows
    given, reads, gives = {}, {}, {}
    for index in range(head, back + 1):
        reads[index], before, gives[index] = listed.reads_and_gives(index)
        for place in gives[index]:
            given[place] = given.get(place, 0) + 1
    left, settled = set(), set()
    over = head                         # up to where a jump may have led past the operations
    for index in range(head, back):
        target = listed.jumps.get(index)
        if index >= over and target is None and rows[index, 0] != ops.FAIL and not listed.many[index] \
                and rows[index, 0] not in (ops.MANY, ops.EVERY) and len(gives[index]) \
                and all(given[place] == 1 for place in gives[index]) \
                and all(place not in given or place in settled for place in reads[index]):
            left.add(index)
            settled.update(gives[index])
        if target is not None and target <= back:
            over = max(over, target)
    return left
