"""Components, and loops inside them, that are left out where the numbers they read are what they were.

From one evaluation to the next much of a model does not move: what the time
alone decides within a step, all but a few components in a column of the matrix,
a part that is shut or empty. A block of operations keeps the numbers it read last
and those it gave for them. Where it is to run on the same numbers again, to
the last bit, what it gave is put back and its operations are left out.

What a block does must follow from the numbers it is known to read, and nothing
else may come of it than the numbers it is known to give: ``_reads_and_gives``
says both for each operation, and a block with any other operation is left alone.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import Counter

import numpy as np

from . import depends, ops

# Operations that do more than give numbers for numbers, or that read what may change by itself.
_OTHERS = np.zeros(len(ops.NAMES) + 1, dtype=bool)
_OTHERS[[getattr(ops, name) for name in (
    "HALT", "TAKE", "GIVE", "ROW", "SHIFT", "KEEP", "OLDER", "SCALAR", "HELD", "CALL", "STEP_SIZE", "RATE_ROW",
    "PYSTEP", "ROW_HELD", "GIVE_HELD", "RATE_OF", "WORK_GET", "WORK_PUT", "OUTSIDE", "SAME", "KEPT")] + [ops.EACH]] = True
_JUMPS = np.zeros(len(ops.NAMES) + 1, dtype=bool)
_JUMPS[[ops.JMP, ops.JZ, ops.JNZ]] = True
_SEVERAL = np.zeros(len(ops.NAMES) + 1, dtype=bool)
_SEVERAL[[ops.MANY, ops.EVERY, ops.SUM, ops.RUN, ops.SOLVE, ops.PUT, ops.MOVE, ops.CELL, ops.LERP, ops.LERPN, ops.SMOOTH,
          ops.RATE, ops.PAST, *ops.TABLED_NUMBERS]] = True
_READS, _GIVES = np.array(ops.READS), np.array(ops.GIVES)
# A block of fewer operations costs less than looking at its numbers.
_LEAST = 16


class Block:
    """Where a block begins and ends in a list, and the places it reads and gives."""

    __slots__ = ("start", "stop", "reads", "before", "gives")

    def __init__(self, start, stop, reads, before, gives):
        self.start, self.stop = start, stop
        self.reads = np.array(sorted(reads), dtype=np.int64)            # among the values
        self.before = np.array(sorted(before), dtype=np.int64)          # among those of the step before
        self.gives = np.array(sorted(gives), dtype=np.int64)


class _List:
    """A list of operations, with what each of them reads and gives."""

    def __init__(self, rows, table, inputs, step):
        self.rows = rows
        self.table = table          # as ``depends.touched`` takes it
        self.inputs = inputs        # the number of the table of a Map of several inputs -> how many it has
        self.step = step            # where the time lies that a rate is taken over, or None
        kinds = rows[:, 0]
        jumps = np.nonzero(_JUMPS[kinds])[0]
        ahead = np.where(kinds[jumps] == ops.JMP, rows[jumps, 1], rows[jumps, 2])
        self.jumps = dict(zip(jumps.tolist(), (jumps + 1 + ahead).tolist()))
        self.jumping, self.leading = jumps, jumps + 1 + ahead
        self.arriving = np.sort(self.leading)
        self.many = np.zeros(len(rows), dtype=bool)
        self.many[1:] = (kinds[:-1] == ops.MANY) | (kinds[:-1] == ops.EVERY)

    def within(self, start, stop):
        """The jumps from ``start`` to ``stop``: (where each is, where it leads)."""
        low, high = np.searchsorted(self.jumping, (start, stop))
        return self.jumping[low:high], self.leading[low:high]

    def closed(self, start, stop):
        """Whether ``start:stop`` is entered at its start alone, and left at its end alone."""
        _, leading = self.within(start, stop)
        if len(leading) and (leading.min() < start or leading.max() > stop):
            return False
        # Every jump into the middle has to be one of those.
        low, high = np.searchsorted(self.arriving, (start + 1, stop))
        return bool(high - low == ((leading > start) & (leading < stop)).sum())

    def around(self, start, stop, first, last):
        """The least stretch around ``start:stop`` that is closed, within the closed ``first:last``; None for that one."""
        jumping, leading = self.within(first, last)
        while True:
            inside = (jumping >= start) & (jumping < stop)
            into = ~inside & (leading > start) & (leading < stop)
            low = min([start, *leading[inside].tolist(), *jumping[into].tolist()])
            high = max([stop, *leading[inside].tolist(), *(jumping[into] + 1).tolist()])
            if (low, high) == (first, last):
                return None
            if (low, high) == (start, stop):
                return start, stop
            start, stop = low, high

    def pattern(self, start, stop, scratch, twice):
        """(what the blocks of ``start:stop`` follow from, but for which places its numbers have, and those places)."""
        rows = self.rows[start:stop].copy()
        kinds = rows[:, 0]
        several = _SEVERAL[kinds] | self.many[start:stop]
        flags = _READS[kinds]
        flags[:, 0] |= _GIVES[kinds] | (kinds == ops.JZ) | (kinds == ops.JNZ)
        flags[several] = False
        listed = rows[:, 1:][flags].tolist()
        rows[:, 1:][flags] = 0
        rows[several, 1:3] = rows[several, 4:] = 0
        more = []
        for index in np.nonzero(several)[0].tolist():
            reads, before, gives = self.reads_and_gives(start + index)
            if kinds[index] not in (ops.LERPN, ops.SMOOTH):
                rows[index, 3] = 0
            more.append((len(reads), tuple(before), len(gives)))
            listed += reads
            listed += gives
        order = {}
        numbered = tuple([order.setdefault(place, len(order)) for place in listed])
        places = list(order)
        return (rows.tobytes(), numbered, tuple(more), bytes(map(scratch, places)),
                tuple((low - start, high - start) for low, high in twice)), places

    def reads_and_gives(self, index):
        """(the places among the values that an operation reads, those of the step before, those it gives)."""
        kind, a, c, d, e = self.rows[index].tolist()
        if kind == ops.MANY or kind == ops.EVERY or _JUMPS[kind] or kind == ops.FAIL:
            return ([a] if kind in (ops.JZ, ops.JNZ) else []), [], []
        if self.many[index]:
            _, count, x, y, z = self.rows[index - 1].tolist()
            if kind == ops.PAST:
                return [], [c + step * y for step in range(count)], [a + step * x for step in range(count)]
            reads = []
            for column, (place, more) in enumerate(((a, x), (c, y), (d, z))):
                if ops.READS[kind][column]:
                    reads += range(place, place + count * more, more) if more else [place]
            return reads, [], list(range(a, a + count * x, x)) if x else [a]
        if kind == ops.PAST:
            return [], [c], [a]
        if kind == ops.MOVE:
            return range(c, c + d), [], range(a, a + d)
        if kind == ops.CELL:
            return [c], [], [a, a + 1]
        if kind == ops.LERP:
            return [c, c + 1], [], [a]
        if kind in (ops.LERPN, ops.SMOOTH):
            return range(c, c + 2 * self.inputs[d]), [], [a]
        if kind == ops.RATE:
            return [c, d, d + 1, d + 2, self.step], [], [a]
        several = depends.touched([(kind, a, c, d, e)], 0, self.table)
        if several is not None:
            gives, reads, _ = several
            return [place for places in reads for place in places], [], gives
        flags = ops.READS[kind]
        return [place for place, read in zip((a, c, d, e), flags) if read], [], [a] if ops.GIVES[kind] else []

    def block(self, start, stop, kept):
        """The ``Block`` of ``start:stop``; ``kept(places)`` are those that something after it may read."""
        rows = self.rows[start:stop]
        kinds = rows[:, 0]
        if _OTHERS[kinds].any() or self.step is None and (kinds == ops.RATE).any():
            return None
        for kind in (ops.LERPN, ops.SMOOTH):
            if any(int(number) not in self.inputs for number in rows[kinds == kind, 3]):
                return None
        if not _JUMPS[kinds].any() and not (kinds == ops.FAIL).any():
            reads, before, gives = self._straight(start, stop)
            return Block(start, stop, reads, before, kept(gives))
        return self._branched(start, stop, kept)

    def _straight(self, start, stop):
        """What operations without a jump read before they give it, and what they give."""
        places, order = [], []          # each reading as twice its operation, each giving as one more
        rows, kinds = self.rows[start:stop], self.rows[start:stop, 0]
        single = ~_SEVERAL[kinds] & ~self.many[start:stop]
        for column in range(4):
            chosen = np.nonzero(single & _READS[kinds, column])[0]
            places.append(rows[chosen, column + 1])
            order.append(2 * chosen)
        chosen = np.nonzero(single & _GIVES[kinds])[0]
        places.append(rows[chosen, 1])
        order.append(2 * chosen + 1)
        before = set()
        for index in np.nonzero(~single)[0].tolist():
            reads, past, gives = self.reads_and_gives(start + index)
            before.update(past)
            for found, when in ((reads, 2 * index), (gives, 2 * index + 1)):
                if len(found):
                    places.append(np.fromiter(found, dtype=np.int64))
                    order.append(np.full(len(found), when))
        places, order = np.concatenate(places).astype(np.int64), np.concatenate(order)
        first = np.lexsort((order, places))
        places, order = places[first], order[first]
        begins = np.ones(len(places), dtype=bool)
        begins[1:] = places[1:] != places[:-1]
        reads = places[begins & (order % 2 == 0)].tolist()
        return reads, before, np.unique(places[order % 2 == 1]).tolist()

    def _branched(self, start, stop, kept):
        """The same of operations with jumps: a place that only some ways give is also one that is read."""
        bits, known = {}, []

        def mask(places):
            found = 0
            for place in places:
                bit = bits.get(place)
                if bit is None:
                    bit = bits[place] = len(known)
                    known.append(place)
                found |= 1 << bit
            return found

        def places(found):
            return [known[bit] for bit in range(len(known)) if found >> bit & 1]

        arriving = {start: 0}           # what every way so far has given when it comes to an operation
        reads = gives = 0
        before = set()
        for index in range(start, stop):
            given = arriving.pop(index, None)
            if given is None:
                continue                # no way leads here
            read, past, puts = self.reads_and_gives(index)
            before.update(past)
            reads |= mask(read) & ~given
            put = mask(puts)
            gives |= put
            given |= put
            kind = int(self.rows[index, 0])
            follow = [] if kind in (ops.JMP, ops.FAIL) else [index + 1]
            target = self.jumps.get(index)
            if target is not None:
                follow.append(target)
            for other in follow:
                # A way back into a loop has given all that was given where the loop began.
                if other > index:
                    arriving[other] = arriving[other] & given if other in arriving else given
        always = arriving.get(stop, 0)
        out = kept(places(gives))
        return Block(start, stop, set(places(reads)) | set(places(mask(out) & ~always)), before, out)


def blocks(rows, ranges, table, inputs, step, scratch, twice=()):
    """The blocks of ``rows`` that are worth a look: components, and the loops inside them.

    ``ranges`` has where each component begins and ends, and ``scratch(place)`` says
    whether a place is one that components work in, which nothing reads after them.
    ``twice`` are the loops that ``passes.py`` wrote out twice, with both writings.
    """
    found, alike = [], {}
    whole = _List(rows, table, inputs, step)
    twice = sorted(twice)
    for start, stop in ranges:
        if stop - start < _LEAST or not whole.closed(start, stop):
            continue
        low, high = bisect_left(twice, (start, start)), bisect_left(twice, (stop, stop))
        # A loop over several components can use a temporary of the first pass
        # in later passes. A component memo puts back only the outputs, so it
        # must not skip part of such a loop.
        if (low and twice[low - 1][1] > start) or (high and twice[high - 1][1] > stop):
            continue
        inside = twice[low:high]
        pattern, places = whole.pattern(start, stop, scratch, inside)
        if pattern not in alike:
            number = {place: index for index, place in enumerate(places)}
            alike[pattern] = [(block.start - start, block.stop - start, [number[place] for place in block.reads.tolist()],
                               block.before, [number[place] for place in block.gives.tolist()])
                              for block in _within(whole, start, stop, scratch, inside)]
        # Components of one class differ in the places of their numbers alone.
        found += [Block(start + low, start + high, [places[index] for index in reads], before,
                        [places[index] for index in gives]) for low, high, reads, before, gives in alike[pattern]]
    return found


def _within(whole, start, stop, scratch, twice):
    """The blocks of one component."""
    found = []
    block = whole.block(start, stop, lambda places: [place for place in places if not scratch(place)])
    if block is not None and stop - start > len(block.reads) + len(block.before) + len(block.gives):
        found.append(block)
    loops = set()
    for back, head in zip(*(places.tolist() for places in whole.within(start, stop))):
        if head > back:
            continue
        written = bisect_right(twice, (head, stop)) - 1
        if written >= 0 and back < twice[written][1]:
            head, back = twice[written][0], twice[written][1] - 1
        around = whole.around(head, back + 1, start, stop)
        if around is not None:
            loops.add(around)
    if not loops:
        return found
    # How many operations of the component read each place.
    listed = [set(whole.reads_and_gives(index)[0]) for index in range(start, stop)]
    readers = Counter(place for places in listed for place in places)
    # Of loops inside each other the outer ones.
    done = start
    for low, high in sorted(loops, key=lambda each: (each[0], -each[1])):
        if low < done:
            continue
        inside = Counter(place for places in listed[low - start:high - start] for place in places)
        block = whole.block(low, high, lambda places: [place for place in places
                                                       if readers[place] > inside[place] or not scratch(place)])
        if block is not None:
            found.append(block)
            done = high
    return found


def guarded(rows, found):
    """``rows`` with ``SAME`` before each block of ``found`` and ``KEPT`` after it, each with the number of the block."""
    if not found:
        return rows
    order = sorted(range(len(found)), key=lambda number: (found[number].start, -found[number].stop))
    begin, end = {}, {}
    for number in order:
        begin.setdefault(found[number].start, []).append(number)
        end.setdefault(found[number].stop, []).insert(0, number)
    marks = sorted(set(begin) | set(end))
    parts, done, count = [], 0, 0
    same, kept, place = {}, {}, np.zeros(len(rows) + 1, dtype=np.int64)
    for mark in marks:
        parts.append(rows[done:mark])
        place[done:mark] = np.arange(count, count + mark - done)
        count += mark - done
        done = mark
        extra = []
        for number in end.get(mark, ()):
            kept[number] = count
            extra.append((ops.KEPT, number, 0, 0, 0))
            count += 1
        for number in begin.get(mark, ()):
            same[number] = count
            extra.append((ops.SAME, number, 0, 0, 0))
            count += 1
        parts.append(np.array(extra, dtype=rows.dtype).reshape(-1, 5))
    parts.append(rows[done:])
    place[done:] = np.arange(count, count + len(rows) + 1 - done)
    result = np.concatenate(parts)
    for number, at in same.items():
        # Past its own KEPT.
        result[at, 2] = kept[number] - at
    kinds = rows[:, 0]
    for index in np.nonzero(_JUMPS[kinds])[0].tolist():
        column = 1 if kinds[index] == ops.JMP else 2
        target = index + 1 + int(rows[index, column])
        to = None
        for number in end.get(target, ()):
            if found[number].start <= index < found[number].stop:
                to = kept[number]
                break
        if to is None:
            for number in begin.get(target, ()):
                if not found[number].start <= index < found[number].stop:
                    to = same[number]
                    break
        if to is None:
            to = int(place[target])
        result[place[index], column] = to - int(place[index]) - 1
    return result
