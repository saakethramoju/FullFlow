"""Which numbers each number that a list of operations gives follows from.

Components can form a loop while the values they work out do not: one output
of a component goes to another, whose result comes back to a different
output. Following the operations of each shows which of the model's numbers
each of the numbers it gives follows from, through arithmetic, branches and
loops. ``compiler.dependence`` finds the same for code that is made for a model.
"""

from __future__ import annotations

from . import ops

_NONE = frozenset()
# Operations that give nothing to the values, or whose number is no number of the model.
_FRESH = (ops.TAKE, ops.PAST, ops.OLDER, ops.SCALAR, ops.WORK_GET)
_ELSEWHERE = (ops.GIVE, ops.HELD, ops.ROW, ops.KEEP, ops.SHIFT, ops.WORK_PUT)


class Opaque(Exception):
    """The operations do something that is not followed here."""


def _ways(rows):
    """For each operation the ones that can come after it; the last number stands for the end."""
    count = len(rows)
    stops = {index for index in range(count) if rows[index][0] == ops.FAIL}
    ways = []
    for index, (kind, a, c, _, _) in enumerate(rows):
        if kind in (ops.HALT, ops.FAIL):
            after = [count] if kind == ops.HALT else []
        elif kind == ops.JMP:
            after = [index + 1 + a]
        elif kind in (ops.JZ, ops.JNZ):
            after = [index + 1, index + 1 + c]
        else:
            after = [index + 1]
        if any(not 0 <= other <= count for other in after):
            raise Opaque("a jump out of the operations")
        # A way that only ends the evaluation with an error decides nothing about the others.
        ways.append(sorted({other for other in after if other not in stops}))
    return ways


def touched(rows, index, table):
    """(the places that an operation on several numbers gives, those it reads, whether one follows one); else None.

    ``rows`` are tuples, and ``table(number)`` gives where a table begins that
    lies among the values, or a negative number, and its length and its width.
    """
    kind, a, c, d, e = rows[index]
    if index and rows[index - 1][0] == ops.MANY:
        _, count, *apart = rows[index - 1]
        gives = [a + step * apart[0] for step in range(count)] if ops.GIVES[kind] else []
        reads = [[place + step * more for column, (place, more) in enumerate(zip((a, c, d), apart))
                  if ops.READS[kind][column]] for step in range(count)]
        return gives, reads, True
    if kind == ops.MANY:
        return [], [], True
    if kind in (ops.SUM, ops.RUN):
        return [a], [[c + step * e for step in range(d)]], False
    if kind == ops.SOLVE:
        return [a + step for step in range(e)], [list(range(c, c + e * e)) + list(range(d, d + e))], False
    if kind == ops.PUT:
        places = [a + step for step in range(e)]
        return places, [places + [c, d]], False
    if kind not in ops.TABLED_NUMBERS:
        return None
    reads = [] if kind == ops.LOAD else [c]
    for column in ops.TABLED_NUMBERS[kind]:
        start, length, width = table((a, c, d, e)[column])
        if start >= 0:
            reads += range(start, start + length * width)
    count = e if kind == ops.LOAD else table(d)[2] if kind == ops.FETCH else 1
    return [a + step for step in range(count)], [reads], False


def _decided_by(ways):
    """For each operation the jumps that decide whether it runs."""
    count = len(ways)
    everything = (1 << (count + 1)) - 1
    after = [everything] * count + [1 << count]
    changed = True
    while changed:
        changed = False
        for index in range(count - 1, -1, -1):
            common = everything if ways[index] else 0
            for other in ways[index]:
                common &= after[other]
            common |= 1 << index
            if common != after[index]:
                after[index] = common
                changed = True
    decided = [set() for _ in range(count)]
    for index in range(count):
        if len(ways[index]) < 2:
            continue
        surely = after[index] & ~(1 << index)
        for other in ways[index]:
            reached = after[other] & ~surely & ~(1 << count)
            while reached:
                low = reached & -reached
                decided[low.bit_length() - 1].add(index)
                reached ^= low
    return decided


def follows(rows, is_slot, outside, inputs=None, table=None):
    """{place of a number of the model that ``rows`` give: the places of the numbers of the model it follows from}.

    A number of the model that is read before the operations give it one stands
    for itself. ``is_slot(place)`` says whether a place holds a number of the
    model, and ``outside(number)`` gives (the places a function that runs in
    Python reads, the places of what it gives). ``inputs`` has how many inputs
    the Map of each table of several has, and ``table`` is as ``touched`` takes it.
    """
    inputs = inputs or {}
    rows = [tuple(int(value) for value in row) for row in rows]
    count = len(rows)
    table = table or (lambda number: (-1, 1, 1))
    several = [touched(rows, index, table) for index in range(count)]
    ways = _ways(rows)
    decided = _decided_by(ways)
    before = [[] for _ in range(count + 1)]
    for index, after in enumerate(ways):
        for other in after:
            before[other].append(index)
    left = [None] * count               # what each place follows from once each operation has run
    tested = [_NONE] * count            # what the number that a jump tests follows from
    control = [_NONE] * count           # what the jumps that decide whether an operation runs follow from

    def read(state, place):
        found = state.get(place)
        if found is None:
            return frozenset((place,)) if is_slot(place) else _NONE
        return found

    def arriving(index):
        found = [left[other] for other in before[index] if left[other] is not None]
        if index == 0:
            found.insert(0, {})
        if not found:
            return None
        state = found[0]
        for other in found[1:]:
            if other is state:
                continue
            state = {place: read(state, place) | read(other, place) for place in set(state) | set(other)}
        return state

    for _ in range(200):
        changed = False
        for index in range(count):
            state = arriving(index)
            if state is None:
                continue
            taint = _NONE
            for jump in decided[index]:
                taint = taint | tested[jump] | control[jump]
            if taint != control[index]:
                control[index] = taint
                changed = True
            if rows[index][0] in (ops.JZ, ops.JNZ):
                found = read(state, rows[index][1])
                if found != tested[index]:
                    tested[index] = found
                    changed = True
            after = _after(rows[index], state, taint, read, outside, inputs, several[index])
            if after != left[index]:
                left[index] = after
                changed = True
        if not changed:
            break
    else:
        raise Opaque("what the numbers follow from did not settle")
    given = {}
    for index in range(count):
        state = arriving(index)
        if state is None:
            continue
        after = _after(rows[index], state, control[index], read, outside, inputs, several[index])
        if after is not state:
            for place in _puts(rows[index], outside) if several[index] is None else several[index][0]:
                if is_slot(place):
                    given[place] = given.get(place, _NONE) | after[place]
    return {place: set(found) for place, found in given.items()}


def _puts(row, outside):
    """The places that ``row`` gives a number to."""
    kind, a, _, d, _ = row
    if kind == ops.MOVE:
        return [a + index for index in range(d)]
    if kind == ops.CELL:
        return [a, a + 1]
    if kind == ops.OUTSIDE:
        return list(outside(a)[1])
    if kind in _FRESH or ops.GIVES[kind]:
        return [a]
    return []


def _after(row, state, control, read, outside, inputs, several=None):
    """What each place follows from once ``row`` has run on ``state``."""
    kind, a, c, d, e = row
    if several is not None:
        gives, reads, each = several
        if not gives:
            return state
        state = dict(state)
        for index, places in enumerate(reads):
            found = control
            for place in places:
                found = found | read(state, place)
            for place in gives[index:index + 1] if each else gives:
                state[place] = found
        return state
    if kind in (ops.JMP, ops.JZ, ops.JNZ, ops.HALT, ops.FAIL) or kind in _ELSEWHERE:
        return state
    if kind in (ops.CALL, ops.PYSTEP):
        raise Opaque("operations that call others")
    if kind in _FRESH:
        found = _NONE
    elif kind == ops.MOVE:
        state = dict(state)
        moved = [read(state, c + index) | control for index in range(d)]
        for index, found in enumerate(moved):
            state[a + index] = found
        return state
    elif kind == ops.CELL:
        found = read(state, c)
    elif kind == ops.LERP:
        found = read(state, c) | read(state, c + 1)
    elif kind in (ops.LERPN, ops.SMOOTH):
        if d not in inputs:
            raise Opaque("a Map that is not known here")
        found = _NONE
        for place in range(c, c + 2 * inputs[d]):
            found = found | read(state, place)
    elif kind == ops.RATE:
        found = read(state, c) | read(state, d) | read(state, d + 1) | read(state, d + 2)
    elif kind == ops.OUTSIDE:
        found = _NONE
        for place in outside(a)[0]:
            found = found | read(state, place)
    elif ops.GIVES[kind]:
        found = _NONE
        for column, place in enumerate((a, c, d, e)):
            if ops.READS[kind][column]:
                found = found | read(state, place)
    else:
        raise Opaque(ops.NAMES[kind])
    state = dict(state)
    for place in _puts(row, outside):
        state[place] = found | control
    return state
