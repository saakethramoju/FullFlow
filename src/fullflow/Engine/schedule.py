"""Evaluation order from traced component dependencies.

Components form a directed graph: an edge W -> R exists when R reads a State
that W writes. Strongly connected components (Tarjan) that contain a cycle are
evaluated as local fixed-point blocks; everything else runs once, in a
topological order that prefers registration order among ready nodes.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field


@dataclass
class Block:
    """One schedule entry: a single component, or a cyclic group iterated to a fixed point."""

    components: tuple
    cyclic: bool
    writes: tuple = field(default=())


def strongly_connected(count: int, successors: list[set[int]]) -> list[list[int]]:
    """Iterative Tarjan SCC over nodes 0..count-1."""
    index = [-1] * count
    low = [0] * count
    on_stack = [False] * count
    stack: list[int] = []
    result: list[list[int]] = []
    counter = 0
    for root in range(count):
        if index[root] != -1:
            continue
        work = [(root, iter(sorted(successors[root])))]
        index[root] = low[root] = counter
        counter += 1
        stack.append(root)
        on_stack[root] = True
        while work:
            node, children = work[-1]
            advanced = False
            for child in children:
                if index[child] == -1:
                    index[child] = low[child] = counter
                    counter += 1
                    stack.append(child)
                    on_stack[child] = True
                    work.append((child, iter(sorted(successors[child]))))
                    advanced = True
                    break
                if on_stack[child]:
                    low[node] = min(low[node], index[child])
            if advanced:
                continue
            work.pop()
            if work:
                parent = work[-1][0]
                low[parent] = min(low[parent], low[node])
            if low[node] == index[node]:
                group = []
                while True:
                    member = stack.pop()
                    on_stack[member] = False
                    group.append(member)
                    if member == node:
                        break
                result.append(sorted(group))
    return result


def build_schedule(components, reads: dict[int, set], writes: dict[int, set], unknown_ids: set[int],
                   rate_reads: dict[int, set] | None = None):
    """Return (blocks, edges) for ``components`` in registration order.

    A component whose `.derivative` reads, through a declared rate, a State it
    writes later in the same call depends on itself and iterates to a fixed point.
    """
    count = len(components)
    writers: dict[int, list[int]] = {}
    for position, component in enumerate(components):
        for state in writes.get(id(component), ()):
            if id(state) not in unknown_ids:
                writers.setdefault(id(state), []).append(position)

    # With several writers, a reader sees the last writer registered before it
    # (or the last writer overall when none precedes it), as in a settled
    # registration-order pass; later writers run after the reader.
    successors: list[set[int]] = [set() for _ in range(count)]
    for position, component in enumerate(components):
        for state in reads.get(id(component), ()):
            positions = writers.get(id(state), ())
            if not positions:
                continue
            if len(positions) == 1:
                if positions[0] != position:
                    successors[positions[0]].add(position)
                continue
            before = [w for w in positions if w < position]
            after = [w for w in positions if w > position]
            source = before[-1] if before else positions[-1]
            if source != position:
                successors[source].add(position)
            if before and after:
                successors[position].add(after[0])
    for position, component in enumerate(components):
        own = writes.get(id(component), ())
        if rate_reads and any(state in own and id(state) not in unknown_ids
                              for state in rate_reads.get(id(component), ())):
            successors[position].add(position)
    for positions in writers.values():
        for first, second in zip(positions, positions[1:]):
            if first != second:
                successors[first].add(second)

    groups = strongly_connected(count, successors)
    group_of = [0] * count
    for number, group in enumerate(groups):
        for member in group:
            group_of[member] = number

    group_successors = [set() for _ in groups]
    indegree = [0] * len(groups)
    for node in range(count):
        for child in successors[node]:
            a, b = group_of[node], group_of[child]
            if a != b and b not in group_successors[a]:
                group_successors[a].add(b)
                indegree[b] += 1

    ready = [(groups[g][0], g) for g in range(len(groups)) if indegree[g] == 0]
    heapq.heapify(ready)
    blocks = []
    while ready:
        _, g = heapq.heappop(ready)
        members = groups[g]
        cyclic = len(members) > 1 or members[0] in successors[members[0]]
        written = []
        if cyclic:
            seen = set()
            for member in members:
                for state in writes.get(id(components[member]), ()):
                    if id(state) not in seen and id(state) not in unknown_ids:
                        seen.add(id(state))
                        written.append(state)
        blocks.append(Block(tuple(components[m] for m in members), cyclic, tuple(written)))
        for child in group_successors[g]:
            indegree[child] -= 1
            if indegree[child] == 0:
                heapq.heappush(ready, (groups[child][0], child))
    if len(blocks) != len(groups):
        raise RuntimeError("Component schedule is incomplete.")
    return blocks, successors


def one_pass_schedule(members):
    """Calls, by member position, after which every stored slot holds its settled value.

    ``members`` gives each member's {stored key: keys it depends on}. A call
    settles each slot whose inputs from the group have settled. Returns None
    when some value depends on itself.
    """
    writer = {}
    for index, stores in enumerate(members):
        for key in stores:
            if key in writer:
                return None
            writer[key] = index
    needs = [{key: set(depends) & writer.keys() for key, depends in stores.items()} for stores in members]
    for stores in needs:
        for key, depends in stores.items():
            if key in depends:
                return None
    settled, schedule = set(), []
    while len(settled) < len(writer):
        best = None
        for index, stores in enumerate(needs):
            ready = {key for key, depends in stores.items() if key not in settled and depends <= settled}
            if not ready:
                continue
            complete = all(key in settled or key in ready for key in stores)
            score = (complete, len(ready))
            if best is None or score > best[0]:
                best = (score, index, ready)
            if complete:
                break
        if best is None:
            return None
        _, index, ready = best
        schedule.append(index)
        settled |= ready
    return tuple(schedule)
