"""What the commands of sampled controllers lead to, as the operations of a model follow from each other.

A sample changes a command. What is worked out at that instant may then move, and with it the rates that are
read: the point is made consistent again, and the rates are worked out from the model; see
``Solvers.transient.onward``. A command that only changes how fast something speeds up, as one to a servo
does, moves neither, and the steps go straight on. Which of the two it is is found here, once for a run and
without an evaluation, from the operations alone: whichever way they take, what a command leads to is what is
worked out from it, and what runs only where a number that follows from it says so.

Several commands are followed at once: what follows from command ``k`` carries bit ``k``.
"""

from __future__ import annotations

from . import depends, ops

Opaque = depends.Opaque
# What says how the operations after it are taken, and gives no number itself.
_MARKS = (ops.MANY, ops.EVERY, ops.SAME, ops.KEPT)
# What is felt in this derivative or a later one is not told apart: no rate that is read jumps with it, nor
# that of a quantity which reads a rate itself. To follow a command further costs far more, since by then it
# has reached most of a model.
LATE = 3


def _joined(into, more):
    """Add the bits of ``more`` to ``into``; whether that changed it."""
    changed = False
    for place, bits in more.items():
        before = into.get(place, 0)
        if before | bits != before:
            into[place] = before | bits
            changed = True
    return changed


class Follower:
    """Follows numbers through the operations of the programs of ``code``."""

    def __init__(self, code):
        self.code = code
        self.records = {}
        self.lists = {}

    def _rows(self, number):
        """The operations of a program, with what those on several numbers give and read; see ``depends.touched``."""
        found = self.lists.get(number)
        if found is None:
            rows = self.code._programs[number].tolist()
            several = {}
            for index in range(len(rows)):
                pair = [tuple(row) for row in rows[max(index - 1, 0):index + 1]]
                one_by_one = pair[0][0] == ops.EVERY and len(pair) == 2
                if one_by_one:
                    pair[0] = (ops.MANY,) + pair[0][1:]
                if pair[-1][0] in _MARKS:
                    continue
                part = depends.touched(pair, len(pair) - 1, self.code._spans.__getitem__)
                if part is not None:
                    several[index] = part[:2] + (part[2] and not one_by_one,)
            # Where jumps arrive: only there is anything to bring together.
            arrive = {len(rows)}
            for index, (kind, a, c, _, _) in enumerate(rows):
                if kind == ops.JMP:
                    arrive.add(index + 1 + a)
                elif kind in (ops.JZ, ops.JNZ):
                    arrive.add(index + 1 + c)
            found = self.lists[number] = (rows, several, arrive)
        return found

    def _outside(self, number):
        record = self.records.get(number)
        if record is None:
            self.records.update((found.number, found) for found in self.code._lookups.values())
            record = self.records[number]
        return record.places, record.out

    def _reads(self, row):
        """The places whose numbers decide what ``row`` gives."""
        kind, a, c, d, e = row
        if kind in depends._FRESH:
            return ()
        if kind == ops.MOVE:
            return range(c, c + d)
        if kind == ops.LERP:
            return c, c + 1
        if kind in (ops.LERPN, ops.SMOOTH):
            inputs = self.code._inputs_of.get(d)
            if inputs is None:
                raise Opaque("a Map that is not known here")
            return range(c, c + 2 * inputs)
        if kind == ops.RATE:
            # The rate that the last step left: at the instant of a sample it is what is read.
            return (d,)
        if kind == ops.OUTSIDE:
            return self._outside(a)[0]
        return tuple(place for column, place in enumerate((a, c, d, e)) if ops.READS[kind][column])

    def run(self, number, touched, rows_seen):
        """{place: bits} of what follows from ``touched`` once program ``number`` has run.

        ``rows_seen`` gets, for each row that the program gives, the bits of what its integrated State follows
        from, and of what its rate or its equation does.
        """
        rows, several, arrive = self._rows(number)
        if not touched:
            # Nothing follows from nothing.
            return {}
        arriving, back = {}, {}
        for _ in range(100):
            settled = self._pass(rows, several, arrive, touched, arriving, back, rows_seen)
            if settled is not None:
                return settled
        raise Opaque("what the numbers follow from did not settle")

    def _pass(self, rows, several, arrive, touched, arriving, back, rows_seen):
        """One way through ``rows``; None where a loop brought something new to its start."""
        count = len(rows)
        state = dict(touched)
        ahead = {}                  # what comes with the jumps to each operation further on
        until = []                  # [up to where, bits]: what runs there is decided by a number that follows from these
        again = False

        def jump(index, target):
            nonlocal again
            if target > index:
                if target in ahead:
                    _joined(ahead[target], state)
                else:
                    ahead[target] = dict(state)
            elif _joined(arriving.setdefault(target, {}), state):
                again = True

        def put(gives, bits):
            if bits:
                for place in gives:
                    state[place] = bits
            else:
                for place in gives:
                    state.pop(place, None)

        for index, row in enumerate(rows):
            if index in arrive:
                for more in (ahead.get(index), arriving.get(index)):
                    if more is not None:
                        if state is None:
                            state = dict(more)
                        else:
                            _joined(state, more)
            if not state and not until and not back:
                # Nothing that follows from a command is at hand here: no operation makes one of nothing.
                continue
            if state is None:
                state = {}
            kind, a, c, d, e = row
            decided = back.get(index, 0)
            if until:
                until = [part for part in until if index < part[0]]
                for _, bits in until:
                    decided |= bits
            if kind == ops.HALT:
                jump(index, count)
                state = None
            elif kind == ops.FAIL:
                state = None
            elif kind == ops.JMP:
                target = index + 1 + a
                if decided and target > index:
                    until.append((target, decided))
                jump(index, target)
                state = None
            elif kind in (ops.JZ, ops.JNZ):
                target = index + 1 + c
                bits = decided | state.get(a, 0)
                if bits:
                    if target > index:
                        until.append((target, bits))
                    else:
                        # How often the loop runs is decided by it.
                        for inside in range(target, index + 1):
                            if back.get(inside, 0) | bits != back.get(inside, 0):
                                back[inside] = back.get(inside, 0) | bits
                                again = True
                jump(index, target)
            elif kind == ops.PYSTEP:
                raise Opaque("a component that runs in Python")
            elif kind == ops.CALL:
                if decided:
                    raise Opaque("a list of operations that runs only at times")
                state = self.run(a, state, rows_seen)
            elif kind == ops.GIVE:
                self._saw(rows_seen, a, 0, decided | state.get(c, 0))
            elif kind == ops.ROW:
                self._saw(rows_seen, a, decided | state.get(c, 0), decided | state.get(e, 0))
            elif kind in _MARKS or kind in depends._ELSEWHERE or kind == ops.TAKE:
                # An unknown that goes another way was put among the places from the start.
                continue
            elif index in several:
                gives, reads, each = several[index]
                found = []
                for places in reads:
                    bits = decided
                    for place in places:
                        bits |= state.get(place, 0)
                    found.append(bits)
                if not each:
                    bits = 0
                    for part in found:
                        bits |= part
                    found = [bits] * len(gives)
                for place, bits in zip(gives, found):
                    put((place,), bits)
            elif kind == ops.MOVE:
                for step in range(d):
                    put((a + step,), decided | state.get(c + step, 0))
            elif kind in (ops.CELL, ops.OUTSIDE) or kind in depends._FRESH or ops.GIVES[kind]:
                bits = decided
                for place in self._reads(row):
                    bits |= state.get(place, 0)
                put(depends._puts(row, self._outside), bits)
            else:
                raise Opaque(ops.NAMES[kind])
        end = dict(ahead.get(count, {}))
        if state is not None:
            _joined(end, state)
        return None if again else end

    @staticmethod
    def _saw(rows_seen, row, stored, rate):
        before = rows_seen.get(row, (0, 0))
        rows_seen[row] = (before[0] | stored, before[1] | rate)


def felt(code, programs, commands, unknowns, own, integrated, quantities):
    """For each of ``commands``, in which derivative a new number at its places is first felt by what the model
    works out at that instant, or by a quantity whose rate is read: 0 where at once.

    ``programs`` run one after another: the commands, the rows, and what works out the quantities. Each of
    ``commands`` is the places where one command is held. ``unknowns`` has the place of each unknown, ``own`` the
    unknown of each row whose integrated State is an unknown itself, and the first ``integrated`` rows are those
    of integrated States. ``quantities`` are the places of the quantities whose rates are read.

    A command jumps. An integrated State whose rate follows from it does not: how fast it goes jumps, and what
    follows from that State feels the jump one derivative later. So the command is followed from State to State,
    and it is counted in which derivative the first thing feels it that is not such a State: a quantity whose
    rate is read, an equation without a rate, or an integrated State that follows from the unknowns. A rate
    that is read is one derivative ahead of its quantity, and that of a quantity which reads a rate itself is
    two: the rates stay where what is felt first is still a derivative further on than that, which the one who
    asks knows. 0 too where the operations do not say; ``LATE`` where nothing ever feels it.
    """
    count = len(commands)
    found = [0] * count
    follower = Follower(code)
    quantities = set(quantities)
    try:
        jumps = [{} for _ in commands]
        live = (1 << count) - 1
        for level in range(LATE):
            seen, touched = {}, {}
            for k, held in enumerate(commands):
                if live >> k & 1:
                    places = list(held) + [unknowns[unknown] for unknown, first in jumps[k].items() if first <= level]
                    for place in places:
                        touched[place] = touched.get(place, 0) | 1 << k
            touched = _closed(follower, programs, touched, seen)
            now = later = new = 0
            for quantity in quantities:
                now |= touched.get(quantity, 0)
            for row, (stored, rate) in seen.items():
                unknown = own.get(row)
                if unknown is None:
                    # An equation, or a State that follows from the unknowns: these have to make up for it.
                    if row < integrated:
                        now |= stored
                        later |= rate
                    else:
                        now |= stored | rate
                    continue
                for k in range(count):
                    first = jumps[k].get(unknown, LATE + 1)
                    if stored >> k & 1 and first > level:
                        # The State itself is given a number that follows from the command.
                        now |= 1 << k
                    if rate >> k & 1 and first > level + 1:
                        jumps[k][unknown] = level + 1
                        new |= 1 << k
            for k in range(count):
                bit = 1 << k
                if live & bit and (now | later | ~new) & bit:
                    found[k] = level if now & bit else level + 1 if later & bit else LATE
                    live &= ~bit
            if not live:
                return found
    except (Opaque, KeyError, IndexError):
        return [0] * count
    return [LATE if live >> k & 1 else found[k] for k in range(count)]


def _closed(follower, programs, touched, seen):
    """All that follows from ``touched`` where the programs run again and again."""
    for _ in range(20):
        before = dict(touched)
        for number in programs:
            touched = follower.run(number, touched, seen)
        if not _joined(touched, before) and touched == before:
            return touched
    raise Opaque("what the numbers follow from did not settle")
