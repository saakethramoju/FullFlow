"""The matrix of a step in parts: small dense blocks inside a sparse whole.

Which unknown reaches which row is known before a step is taken. Each row is
paired with an unknown of its own, and the rows that reach each other through
those pairs form a block. The blocks are put in the order in which they can be
solved: a block reads only unknowns of blocks before it. Inside a block the
rows and unknowns are numbered so that their entries lie close to the
diagonal, and the block is held as a band. A model whose unknowns hardly
share a row then costs each step about as much as its rows do, whatever its
size.

``Parts.of`` works this out from the pattern, in plain Python, once for a
model. ``factor`` and ``solve`` are what the step loop does with it, in
``Solvers/transient/stepping.py``, and give its numbers.
"""

from __future__ import annotations

import numpy as np


class Parts:
    """Where each entry of a matrix of ``pattern`` lies when it is held in blocks.

    Entries are numbered by column, and by row in each column. ``order_rows[p]`` and
    ``order_columns[p]`` are the row and the unknown at place ``p``; block ``k`` holds the
    places ``block_starts[k]`` to ``block_starts[k + 1]``, with ``lower[k]`` and ``upper[k]``
    entries below and above its diagonal at most. Its band begins at ``bases[k]`` in the
    factors, ``2 * lower + upper + 1`` numbers for each of its unknowns, by columns, as LAPACK
    holds a band. ``slots[e]`` is where entry ``e`` goes in the band, or -1 for an entry that
    lies left of its block: those are ``off[off_starts[k]:off_starts[k + 1]]`` for block ``k``.
    """

    # Rank-one updates of a matrix before it is made anew, as in ``Engine.newton``.
    UPDATES = 50

    @classmethod
    def of(cls, pattern):
        """The parts of a square ``pattern``, or None when no row can be paired with an unknown of its own."""
        pattern = np.asarray(pattern, dtype=bool)
        n = pattern.shape[0]
        if n == 0 or pattern.shape != (n, n):
            return None
        columns = [np.flatnonzero(pattern[:, j]) for j in range(n)]
        rows = [np.flatnonzero(pattern[i]) for i in range(n)]
        paired = _pairs(rows, n)
        if paired is None:
            return None
        found = cls()
        found.n = n
        found.entry_columns = np.concatenate([np.full(len(c), j, dtype=np.int64) for j, c in enumerate(columns)])
        found.entry_rows = np.concatenate([c.astype(np.int64) for c in columns])
        found.column_starts = np.concatenate(([0], np.cumsum([len(c) for c in columns]))).astype(np.int64)
        found.count = len(found.entry_rows)
        # Row i reaches row k when it reads the unknown that row k is paired with.
        unknown_row = np.empty(n, dtype=np.int64)
        unknown_row[paired] = np.arange(n)
        reaches = [[int(unknown_row[j]) for j in rows[i] if unknown_row[j] != i] for i in range(n)]
        order_rows, starts, lower, upper = [], [0], [], []
        for block in _blocks(reaches, n):
            block = _banded(block, reaches)
            place = {row: index for index, row in enumerate(block)}
            below = above = 0
            for row in block:
                for other in reaches[row]:
                    if other in place:
                        below = max(below, place[row] - place[other])
                        above = max(above, place[other] - place[row])
            order_rows.extend(block)
            starts.append(len(order_rows))
            lower.append(below)
            upper.append(above)
        found.order_rows = np.array(order_rows, dtype=np.int64)
        found.order_columns = paired[found.order_rows]
        found.block_starts = np.array(starts, dtype=np.int64)
        found.block_count = len(starts) - 1
        found.lower = np.array(lower, dtype=np.int64)
        found.upper = np.array(upper, dtype=np.int64)
        sizes = np.diff(found.block_starts)
        heights = 2 * found.lower + found.upper + 1
        found.bases = np.concatenate(([0], np.cumsum(heights * sizes))).astype(np.int64)
        found.band = int(found.bases[-1])
        row_place = np.empty(n, dtype=np.int64)
        row_place[found.order_rows] = np.arange(n)
        column_place = np.empty(n, dtype=np.int64)
        column_place[found.order_columns] = np.arange(n)
        block_of = np.repeat(np.arange(found.block_count), sizes)
        found.row_places = row_place[found.entry_rows]
        found.column_places = column_place[found.entry_columns]
        slots = np.full(found.count, -1, dtype=np.int64)
        off = [[] for _ in range(found.block_count)]
        for e in range(found.count):
            a, c = int(found.row_places[e]), int(found.column_places[e])
            k = int(block_of[a])
            if block_of[c] == k:
                first = int(found.block_starts[k])
                i, j = a - first, c - first
                top = int(found.lower[k] + found.upper[k])
                slots[e] = found.bases[k] + top + i - j + j * int(heights[k])
            else:
                # Pairs and blocks in order: a row reads no unknown of a later block.
                assert block_of[c] < k
                off[k].append(e)
        found.slots = slots
        found.off = np.array([e for entries in off for e in entries], dtype=np.int64)
        found.off_starts = np.concatenate(([0], np.cumsum([len(entries) for entries in off]))).astype(np.int64)
        return found

    # Below this many unknowns a dense matrix is solved as fast, and in the same way as Python solves it.
    SMALLEST = 16

    def worth(self):
        """Whether the blocks hold far fewer numbers than a dense matrix: more than one block, or a narrow band."""
        if self.n < self.SMALLEST:
            return False
        return self.block_count > 1 or 2 * (self.lower[0] + self.upper[0] + 1) <= self.n

    # ---- What the step loop does, for tests --------------------------------------------------
    def factor(self, entries):
        """(factors, pivots) of the matrix whose entries are ``entries``; LAPACK's ``dgbtf2`` on each block."""
        factors = np.zeros(self.band)
        pivots = np.zeros(self.n)
        for e in range(self.count):
            if self.slots[e] >= 0:
                factors[self.slots[e]] = entries[e]
        for k in range(self.block_count):
            _band_factor(factors, pivots, int(self.bases[k]), int(self.block_starts[k]),
                         int(self.block_starts[k + 1] - self.block_starts[k]), int(self.lower[k]), int(self.upper[k]))
        return factors, pivots

    def solve(self, entries, factors, pivots, rhs):
        """The solution of the matrix whose entries are ``entries`` for ``rhs``, by unknowns."""
        y = np.zeros(self.n)
        for k in range(self.block_count):
            first, last = int(self.block_starts[k]), int(self.block_starts[k + 1])
            for p in range(first, last):
                y[p] = rhs[self.order_rows[p]]
            for q in range(int(self.off_starts[k]), int(self.off_starts[k + 1])):
                e = self.off[q]
                y[self.row_places[e]] -= entries[e] * y[self.column_places[e]]
            _band_solve(factors, pivots, y, int(self.bases[k]), first, last - first, int(self.lower[k]),
                        int(self.upper[k]))
        x = np.zeros(self.n)
        x[self.order_columns] = y
        return x


def _pairs(rows, n):
    """The unknown each row is paired with, every one with an entry of the row; None if there is no such pairing."""
    paired = np.full(n, -1, dtype=np.int64)
    owner = np.full(n, -1, dtype=np.int64)
    for i in range(n):
        if len(rows[i]) and i in set(rows[i].tolist()) and owner[i] < 0:
            paired[i], owner[i] = i, i
    for i in range(n):
        if paired[i] >= 0:
            continue
        # A path that alternates between rows and unknowns, from row i to an unknown nobody has.
        seen = set()
        stack = [(i, iter(rows[i].tolist()))]
        trail = []
        done = False
        while stack and not done:
            row, ways = stack[-1]
            for j in ways:
                if j in seen:
                    continue
                seen.add(j)
                if owner[j] < 0:
                    trail.append((row, j))
                    done = True
                    break
                trail.append((row, j))
                stack.append((int(owner[j]), iter(rows[int(owner[j])].tolist())))
                break
            else:
                stack.pop()
                if trail:
                    trail.pop()
        if not done:
            return None
        for row, j in trail:
            paired[row], owner[j] = j, row
    return paired


def _blocks(reaches, n):
    """The rows that reach each other, each set after every set that it reaches (Tarjan's)."""
    index = [-1] * n
    low = [0] * n
    on = [False] * n
    stack, found, counter = [], [], 0
    for root in range(n):
        if index[root] >= 0:
            continue
        work = [(root, 0)]
        while work:
            row, position = work.pop()
            if position == 0:
                index[row] = low[row] = counter
                counter += 1
                stack.append(row)
                on[row] = True
            ahead = reaches[row]
            for step in range(position, len(ahead)):
                other = ahead[step]
                if index[other] < 0:
                    work.append((row, step + 1))
                    work.append((other, 0))
                    break
                if on[other]:
                    low[row] = min(low[row], index[other])
            else:
                if low[row] == index[row]:
                    block = []
                    while True:
                        other = stack.pop()
                        on[other] = False
                        block.append(other)
                        if other == row:
                            break
                    found.append(sorted(block))
                if work:
                    parent = work[-1][0]
                    low[parent] = min(low[parent], low[row])
                continue
    return found


def _banded(block, reaches):
    """The rows of ``block`` in the order of Cuthill and McKee, reversed: their entries close to the diagonal."""
    if len(block) <= 2:
        return block
    members = set(block)
    near = {row: set() for row in block}
    for row in block:
        for other in reaches[row]:
            if other in members:
                near[row].add(other)
                near[other].add(row)
    ordered, placed = [], set()
    for start in sorted(block, key=lambda row: (len(near[row]), row)):
        if start in placed:
            continue
        placed.add(start)
        queue = [start]
        head = 0
        while head < len(queue):
            row = queue[head]
            head += 1
            for other in sorted(near[row] - placed, key=lambda other: (len(near[other]), other)):
                placed.add(other)
                queue.append(other)
        ordered.extend(queue)
    ordered.reverse()
    return ordered


def _band_factor(ab, pivots, base, first, size, kl, ku):
    """``dgbtf2`` on the band at ``base``: partial pivoting, the pivots into ``pivots[first:]`` as places in the block."""
    height = 2 * kl + ku + 1
    top = kl + ku
    reach = 0
    for j in range(size):
        below = min(kl, size - 1 - j)
        best, chosen = abs(ab[base + top + j * height]), 0
        for i in range(1, below + 1):
            value = abs(ab[base + top + i + j * height])
            if value > best:
                best, chosen = value, i
        pivots[first + j] = j + chosen
        if ab[base + top + chosen + j * height] == 0.0:
            continue
        reach = max(reach, min(j + ku + chosen, size - 1))
        if chosen:
            for c in range(j, reach + 1):
                a = base + top + j - c + c * height
                b = a + chosen
                ab[a], ab[b] = ab[b], ab[a]
        pivot = ab[base + top + j * height]
        for i in range(1, below + 1):
            ab[base + top + i + j * height] /= pivot
        for c in range(j + 1, reach + 1):
            u = ab[base + top + j - c + c * height]
            if u != 0.0:
                for i in range(1, below + 1):
                    ab[base + top + j + i - c + c * height] -= ab[base + top + i + j * height] * u


def _band_solve(ab, pivots, y, base, first, size, kl, ku):
    """``dgbtrs`` on ``y[first:first + size]`` with factors from ``_band_factor``."""
    height = 2 * kl + ku + 1
    top = kl + ku
    for j in range(size):
        chosen = int(pivots[first + j])
        if chosen != j:
            y[first + j], y[first + chosen] = y[first + chosen], y[first + j]
        for i in range(1, min(kl, size - 1 - j) + 1):
            y[first + j + i] -= ab[base + top + i + j * height] * y[first + j]
    for j in range(size - 1, -1, -1):
        y[first + j] /= ab[base + top + j * height]
        for i in range(max(0, j - top), j):
            y[first + i] -= ab[base + top + i - j + j * height] * y[first + j]
