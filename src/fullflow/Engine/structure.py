"""Exact structural sparsity of residual rows with respect to the unknowns."""

from __future__ import annotations

import numpy as np

from fullflow.System.State import is_state_like, resolve_numeric
from fullflow.System.StateArray import StateArray
from fullflow.Solvers.equations import _balance_entries, balance_object_equations

from .trace import instrumented, read_set


def _residual_reader(source):
    def read():
        value = source
        if callable(value) and not is_state_like(value):
            value = value()
        if value is None:
            return
        if isinstance(value, (list, tuple)):
            for item in value:
                if callable(item) and not is_state_like(item):
                    item = item()
                resolve_numeric(item)
            return
        resolve_numeric(value)
    return read


def _captured(function, *args):
    """Return ``(result, reads)``; tracing must be active."""
    box = []
    reads = read_set(lambda: box.append(function(*args)))
    return box[0], reads


def _row_reads(cache):
    """Read sets per residual row, in residual order.

    Components may compute rates or balance residuals while their ``dynamics``
    or ``balances`` property is evaluated; those reads apply to every row the
    property returns.
    """
    rows = []
    owner = None
    derivatives = None
    shared = set()
    for item in cache.transient_items:
        if item.owner is not owner:
            owner = item.owner
            derivatives, shared = _captured(cache._component_transient_derivatives, owner)
        derivative = derivatives[item.derivative_index]
        reads = set(shared) | read_set(_residual_reader(derivative))
        if not item.force_steady:
            reads |= read_set(lambda state=item.state: state.value)
        rows.append(reads)
    for component in cache.algebraic_residual_owners:
        equations, shared = _captured(
            lambda c=component: list(cache._component_balance_equations(c, _balance_entries)))
        for _, residual in equations:
            reads = set(shared) | read_set(_residual_reader(residual))
            count = len(residual) if isinstance(residual, (list, tuple)) else 1
            rows.extend(set(reads) for _ in range(count))
    for balance in cache.balance_residual_owners:
        if isinstance(balance.variable, StateArray):
            equations, shared = _captured(lambda b=balance: list(balance_object_equations(b)))
            for equation in equations:
                rows.append(set(shared) | read_set(_residual_reader(equation.residual)))
        else:
            rows.append(set(read_set(_residual_reader(balance._residual))))
    return rows


def _steady_row_reads(cache):
    """Read sets per steady residual row, in ``collect_residuals`` order."""
    from fullflow.Solvers.equations import _dynamic_entries

    rows = []
    append_residuals = cache._append_residuals

    def add(source, shared):
        values = []
        reads = read_set(lambda: append_residuals(source, values.append))
        rows.extend(set(shared) | reads for _ in values)

    for component in cache.active_component_list:
        entries, shared = _captured(lambda c=component: list(_dynamic_entries(c)))
        for entry in entries:
            add(entry[-1], shared)
        equations, shared = _captured(
            lambda c=component: list(cache._component_balance_equations(c, _balance_entries)))
        for _, residual in equations:
            add(residual, shared)
    for balance in cache.balance_list:
        if isinstance(balance.variable, StateArray):
            equations, shared = _captured(lambda b=balance: list(balance_object_equations(b)))
            for equation in equations:
                add(equation.residual, shared)
        else:
            add(balance._residual, ())
    return rows


def jacobian_structure(cache, program, row_count: int):
    """Boolean pattern (rows x unknowns) from traced component and row dependencies."""
    unknowns = program.unknowns
    index = {id(state): i for i, state in enumerate(unknowns)}
    # Which unknowns each State that the components write follows from: the same for every
    # pattern of one schedule, whose trace does not change. The rows are traced each time.
    kept = program.__dict__.get("_unknowns_written")
    if kept is not None and kept[0] is program.trace:
        state_deps = kept[1]
    else:
        state_deps = _unknowns_written(program, index)
        program._unknowns_written = (program.trace, state_deps)

    def deps_of(states):
        result = set()
        for state in states:
            key = id(state)
            position = index.get(key)
            if position is not None:
                result.add(position)
            else:
                inner = state_deps.get(key)
                if inner:
                    result |= inner
        return result

    with instrumented():
        row_reads = _row_reads(cache) if hasattr(cache, "transient_items") else _steady_row_reads(cache)
    if len(row_reads) != row_count:
        return None
    pattern = np.zeros((row_count, len(unknowns)), dtype=bool)
    for row, states in enumerate(row_reads):
        for column in deps_of(states):
            pattern[row, column] = True
    return pattern


def _unknowns_written(program, index):
    """id(State) -> the positions of the unknowns that a State that components write follows from."""
    reads, writes, held = program.trace.reads, program.trace.writes, program.trace.held
    state_deps: dict[int, frozenset] = {}

    def deps_of(states):
        result = set()
        for state in states:
            key = id(state)
            position = index.get(key)
            if position is not None:
                result.add(position)
            else:
                inner = state_deps.get(key)
                if inner:
                    result |= inner
        return result

    for block in program.blocks:
        members = block.components
        combined = set()
        # A cyclic block needs its own outputs folded in until the set stops growing.
        for _ in range(len(members) + 1):
            before = len(combined)
            for component in members:
                combined |= deps_of(reads.get(id(component), ()))
            frozen = frozenset(combined)
            for component in members:
                # A row may read what a component holds and writes into, as it reads an output.
                for state in (*writes.get(id(component), ()), *held.get(id(component), ())):
                    if id(state) not in index:
                        state_deps[id(state)] = frozen | state_deps.get(id(state), frozenset())
            if len(combined) == before:
                break

    return state_deps


def color_columns(pattern: np.ndarray) -> list[np.ndarray]:
    """Greedy largest-first coloring of structurally orthogonal columns."""
    n = pattern.shape[1]
    if n == 0:
        return []
    columns = [np.flatnonzero(pattern[:, j]) for j in range(n)]
    order = sorted(range(n), key=lambda j: -len(columns[j]))
    colors: list[list[int]] = []
    used: list[np.ndarray] = []
    for j in order:
        rows = columns[j]
        for c, mask in enumerate(used):
            if not mask[rows].any():
                colors[c].append(j)
                mask[rows] = True
                break
        else:
            mask = np.zeros(pattern.shape[0], dtype=bool)
            mask[rows] = True
            used.append(mask)
            colors.append([j])
    return [np.array(sorted(group), dtype=int) for group in colors]
