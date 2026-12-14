"""Compiled single-pass residual programs.

A program fixes the unknown layout and the component schedule of one network
structure. Its residual assigns the unknowns, runs each component once in
dependency order (cyclic groups iterate to a fixed point with the same pass
limit and tolerance as component settling), and assembles residual rows in
the order integration rows, component balances, user Balances.
"""

from __future__ import annotations

import math

import numpy as np

from fullflow.Exceptions import FullFlowConfigurationError, UnassignedStateError
from fullflow.System.State import State, resolve_numeric
from fullflow.System.StateArray import StateArray
from fullflow.Solvers.equations import _balance_entries, _is_unassigned_state_error
from fullflow.Solvers.state_copy import array_state_change

from .schedule import build_schedule
from .trace import Attribute, Trace, component_frames, instrumented, traced_call


class StructureChanged(Exception):
    """Raised when equation structure no longer matches the compiled program."""


def _settle_value(state):
    try:
        value = state._value if (type(state) is State and state._expr is None) else state.value
    except Exception:
        return None
    if isinstance(value, np.ndarray):
        return value.copy()
    return value


def _change(previous, current) -> float:
    if current is None:
        return 0.0
    if isinstance(current, np.ndarray):
        return array_state_change(previous, current)
    try:
        current = float(current)
    except (TypeError, ValueError):
        return 0.0 if previous is current or previous == current else math.inf
    if previous is None:
        return abs(current)
    try:
        change = abs(current - float(previous)) / max(abs(current), 1.0)
    except (TypeError, ValueError):
        return math.inf
    # NaN outputs never count as changing, as in component settling.
    return 0.0 if change != change else change


def _with_restore(call, restore):
    def evaluate():
        try:
            call()
        finally:
            restore()
    return evaluate


def declared_writes(component) -> set:
    """Outputs a component may leave unwritten in a traced call (Lookup result caching)."""
    from fullflow.System.Components.Lookup import Lookup

    if isinstance(component, Lookup):
        states = set(component._output_states.values())
        output = component.__dict__.get("output")
        if isinstance(output, State):
            states.add(output)
        return states
    return set()


class CyclicBlock:
    """Components with mutual dependencies, iterated to a fixed point."""

    def __init__(self, components, writes, unknowns, max_passes, tolerance, restorers=None):
        restorers = restorers or {}
        self.calls = tuple(
            _with_restore(component.evaluate_states, restorers[id(component)])
            if id(component) in restorers else component.evaluate_states
            for component in components
        )
        self.names = tuple(component.name for component in components)
        self.writes = writes
        self.unknowns = unknowns
        self.max_passes = max_passes
        self.tolerance = tolerance

    def __call__(self):
        old = [_settle_value(state) for state in self.writes]
        change = math.inf
        for _ in range(self.max_passes):
            for call in self.calls:
                call()
            new = [_settle_value(state) for state in self.writes]
            change = max((_change(a, b) for a, b in zip(old, new)), default=0.0)
            if change < self.tolerance:
                return
            old = new
        raise FullFlowConfigurationError(
            f"Transient derived states did not settle after {self.max_passes} passes "
            f"(change={change:.3e}, tolerance={self.tolerance:.3e}) in cyclic components: "
            + ", ".join(self.names)
        )


def _writes_unknowns(writes, unknown_ids) -> bool:
    for state in writes:
        kind = type(state)
        if kind is Attribute:
            continue
        if kind is not State or id(state) in unknown_ids:
            return True
    return False


def trace_components(components, passes: int = 2, restore=None, unknowns=None) -> Trace:
    """Trace reads and writes of each component over ``passes`` registration-order passes.

    ``restore`` resets the unknowns after a component; with ``unknowns`` given,
    only after components whose traced writes may reach them.
    """
    unknown_ids = None if unknowns is None else {id(state) for state in unknowns}
    trace = Trace()
    for component in components:
        declared = declared_writes(component)
        if declared:
            trace.writes.setdefault(id(component), set()).update(declared)
    with instrumented(), component_frames(trace, components):
        for _ in range(passes):
            for component in components:
                failed = True
                try:
                    traced_call(trace, id(component), component.evaluate_states)
                    failed = False
                except Exception as error:
                    if not _is_unassigned_state_error(error):
                        raise
                finally:
                    if restore is not None and (
                            failed or unknown_ids is None
                            or _writes_unknowns(trace.writes.get(id(component), ()), unknown_ids)):
                        restore()
    return trace


class EvaluationProgram:
    """Generated single pass over a fixed component schedule."""

    def __init__(self, components, unknowns, *, max_passes=5, tolerance=1e-10, restore=None, prior=None):
        self.components = tuple(components)
        self.unknowns = tuple(unknowns)
        self.max_passes = max_passes
        self.tolerance = tolerance
        self.restore = restore
        unknown_ids = {id(state) for state in self.unknowns}
        self.trace = trace_components(self.components, restore=restore, unknowns=self.unknowns)
        if prior is not None:
            self.trace.merge(prior)
        self.blocks, self.successors = build_schedule(
            self.components, self.trace.reads, self.trace.writes, unknown_ids,
            self.trace.rate_reads)
        self.unknown_writers = frozenset(
            id(component) for component in self.components
            if any(id(state) in unknown_ids for state in self.trace.writes.get(id(component), ()))
        )
        self.cyclic_count = sum(1 for block in self.blocks if block.cyclic)
        seen = set()
        written = []
        for component in self.components:
            for state in self.trace.writes.get(id(component), ()):
                if (type(state) is not Attribute and id(state) not in unknown_ids
                        and id(state) not in seen):
                    seen.add(id(state))
                    written.append(state)
        self.written = tuple(written)
        self.native = None
        self.native_blocks = ()
        self.native_breaks = {}
        self.derived_breaks = {}
        self._block_native = {}
        # Evaluations so far; native parts are built once, at an accepted point after enough of them.
        self.evaluations = [0]
        self.generation = 0
        self.native_tried = False
        self._build()
        from . import native
        if native._FORCE:
            self.native_tried = True
            self._build_native()

    def _native_runs(self):
        """Maximal runs of consecutive acyclic schedule blocks eligible for native evaluation."""
        runs, current = [], []
        for number, block in enumerate(self.blocks):
            component = block.components[0]
            if block.cyclic or id(component) in self.unknown_writers:
                if current:
                    runs.append(current)
                current = []
                continue
            current.append((number, component))
        if current:
            runs.append(current)
        return runs

    def _build_native_blocks(self, xs):
        from . import native_blocks

        runs = self._native_runs()
        number_of = {id(component): number for run in runs for number, component in run}
        blocks, breaks = native_blocks.build_blocks([[component for _, component in run] for run in runs])
        self.native_breaks = {reason: [getattr(c, "name", type(c).__name__) for c in components]
                              for reason, components in breaks.items()}
        kept = []
        for block in blocks:
            if native_blocks.worthwhile(block):
                kept.append(block)
            else:
                names = [getattr(c, "name", type(c).__name__) for c in block.components]
                self.native_breaks.setdefault("native call slower than Python", []).extend(names)
        self.native_blocks = tuple(kept)
        self._block_native = {}
        for j, block in enumerate(kept):
            for component in block.components:
                self._block_native[number_of[id(component)]] = j

    def _build_native(self):
        from . import native

        if not native.available():
            return
        xs = self.current()
        try:
            self.evaluate(xs)
            self._build_native_blocks(xs)
        finally:
            self.evaluate(xs)
            if self.restore is not None:
                self.restore()
        if self.native_blocks:
            self._build()
        try:
            roots = native.discover_roots(self, xs)
            kernel = native.DerivedKernel(roots) if roots else None
        finally:
            self.evaluate(xs)
            if self.restore is not None:
                self.restore()
        reads = getattr(self, "_native_root_reads", {})
        served = sum(reads.get(id(root), 0) for root in kernel.roots) if kernel is not None else 0
        if (kernel is None or not kernel.roots or kernel.disabled is not None
                or served < native._PASS_MIN_READS):
            if kernel is not None and kernel.disabled is None:
                kernel.disable("served reads too cheap")
            self.derived_breaks = dict(kernel.breaks) if kernel is not None else {}
            return
        self.native = kernel
        self._build()

    def activate_native(self, restore) -> bool:
        """Build native parts at the current point; ``restore`` resets the unknowns.

        The network is left holding a Python evaluation of the current point.
        True when any native part was kept; callers then drop functions taken
        from earlier generations of the program.
        """
        if self.native_tried:
            return False
        self.native_tried = True
        saved = self.restore
        self.restore = restore
        try:
            self._build_native()
        finally:
            self.restore = saved
        if not (self.native_blocks or self.native is not None):
            return False
        self.generation += 1
        for name in ("rows_kernel", "fused_residual"):
            self.__dict__.pop(name, None)
        self.evaluate_python(self.current())
        return True

    def _build(self):
        namespace = {"_State": State, "_evaluations": self.evaluations}
        self._namespace = namespace
        self._xs_box = namespace["_xs_box"] = [None]
        fast = set()
        assign = []
        for index, state in enumerate(self.unknowns):
            name = f"u{index}"
            namespace[name] = state
            if (type(state) is State and state._expr is None and state._array_shape is None
                    and state._lower_bound == -math.inf and state._upper_bound == math.inf
                    and not state._keep_feasible):
                fast.add(index)
                assign.append(f"    {name}._value = xs[{index}]")
            else:
                assign.append(f"    {name}.value = xs[{index}]")
        self._assign = assign
        calls = []
        kernel = getattr(self, "native", None)
        if kernel is not None:
            namespace["_nk"] = kernel
            for k, group in enumerate(kernel.groups):
                namespace[f"_ng{k}"] = group
        native_calls = []
        for j, native_block in enumerate(self.native_blocks):
            namespace[f"_nb{j}"] = native_block
            lines = [f"    _nb{j}()"]
            native_block.dirty_groups = ()
            if kernel is not None:
                written = {id(state) for component in native_block.components
                           for state in self.trace.writes.get(id(component), ())}
                native_block.dirty_groups = tuple(group for group in kernel.groups if written & group.leaf_ids)
            native_calls.append(lines)
        self._native_calls = native_calls
        for number, block in enumerate(self.blocks):
            if block.cyclic:
                name = f"b{number}"
                restorers = {}
                for component in block.components:
                    if id(component) in self.unknown_writers:
                        restorers[id(component)] = self._restorer()
                states = tuple(state for state in block.writes if type(state) is not Attribute)
                namespace[name] = CyclicBlock(block.components, states, self.unknowns,
                                              self.max_passes, self.tolerance, restorers)
                owners = ()
            else:
                component = block.components[0]
                name = f"c{number}"
                namespace[name] = component.evaluate_states
                owners = (component,)
            lines = [f"    {name}()"]
            if any(id(owner) in self.unknown_writers for owner in owners):
                # Components never change the current unknowns of a residual evaluation.
                lines.extend(assign)
            if kernel is not None:
                written = {id(state) for component in block.components
                           for state in self.trace.writes.get(id(component), ())}
                for k, group in enumerate(kernel.groups):
                    if written & group.leaf_ids:
                        lines.append(f"    _ng{k}.dirty = True")
            calls.append(lines)
        self._calls = calls
        source = self._source("evaluate", range(len(self.blocks)))
        if self.native_blocks or kernel is not None:
            source += "\n" + self._source("evaluate_python", range(len(self.blocks)), python=True)
        reads = ["def current():", "    return ["]
        for index, state in enumerate(self.unknowns):
            reads.append(f"        u{index}._value," if index in fast else f"        u{index}.value,")
        reads.append("    ]")
        self.source = source + "\n" + "\n".join(reads)
        exec(compile(self.source, "<fullflow-evaluation>", "exec"), namespace)
        self.evaluate = namespace["evaluate"]
        self.evaluate_python = namespace.get("evaluate_python", self.evaluate)
        self.current = namespace["current"]

    def _block_lines(self, blocks, python=False):
        emitted = set()
        lines = []
        for number in blocks:
            j = None if python else self._block_native.get(number)
            if j is None:
                lines.extend(self._calls[number])
            elif j not in emitted:
                # A native block runs whole wherever any of its components is needed.
                emitted.add(j)
                lines.extend(self._native_calls[j])
        return lines

    def _source(self, name, blocks, assigned=None, python=False) -> str:
        lines = [f"def {name}(xs):", "    _evaluations[0] += 1"]
        if assigned is None or self.unknown_writers:
            lines.extend(self._assign)
        else:
            lines.extend(self._assign[index] for index in sorted(assigned))
        if self.unknown_writers:
            lines.append("    _xs_box[0] = xs")
        if python or getattr(self, "native", None) is None:
            lines.extend(self._block_lines(blocks, python))
            lines.append("    return None")
            return "\n".join(lines)
        lines.append("    _nk.begin()")
        lines.append("    try:")
        for line in self._block_lines(blocks):
            lines.append("    " + line)
        lines.append("        pass")
        lines.append("    finally:")
        lines.append("        _nk.end()")
        lines.append("    return None")
        return "\n".join(lines)

    def affected_blocks(self, columns) -> set:
        """Blocks whose results depend on the unknowns at positions ``columns``."""
        maps = self.__dict__.get("_dependency_maps")
        if maps is None:
            position = {id(component): index for index, component in enumerate(self.components)}
            block_of = {}
            for number, block in enumerate(self.blocks):
                for component in block.components:
                    block_of[position[id(component)]] = number
            unknown_position = {id(state): j for j, state in enumerate(self.unknowns)}
            readers = [set() for _ in self.unknowns]
            for index, component in enumerate(self.components):
                for state in self.trace.reads.get(id(component), ()):
                    j = unknown_position.get(id(state))
                    if j is not None:
                        readers[j].add(index)
            maps = self._dependency_maps = (block_of, readers)
        block_of, readers = maps
        work = set()
        for j in columns:
            work |= readers[j]
        seen = set(work)
        work = list(work)
        while work:
            node = work.pop()
            for child in self.successors[node]:
                if child not in seen:
                    seen.add(child)
                    work.append(child)
        return {block_of[node] for node in seen}

    def probe_functions(self, groups) -> list:
        """Evaluations for forward-difference probes of column ``groups`` taken in order.

        Probe ``k`` assigns the unknowns of groups ``k`` and ``k - 1`` and
        reruns only the blocks they affect, so every other block keeps its
        result at the base point. The first probe is a full evaluation, since
        the network need not hold the base point when probing starts.
        """
        affected = [self.affected_blocks(group) for group in groups]
        functions = []
        for k in range(len(groups)):
            if k == 0:
                functions.append(self.evaluate)
                continue
            blocks = sorted(affected[k] | affected[k - 1])
            name = f"probe{k}"
            source = self._source(name, blocks, set(groups[k]) | set(groups[k - 1]))
            exec(compile(source, "<fullflow-probe>", "exec"), self._namespace)
            functions.append(self._namespace[name])
        return functions

    def _restorer(self):
        unknowns = self.unknowns
        box = self._xs_box

        def restore():
            for state, value in zip(unknowns, box[0]):
                state.value = value
        return restore

    def verify(self) -> bool:
        """Re-run the schedule at the current point; False if any written State changes.

        With native blocks the second pass runs in Python, and every block whose native
        outputs at the inputs of that pass differ from the Python outputs is disabled
        (NativeMismatch)."""
        before = [_settle_value(state) for state in self.written]
        if self.native_blocks:
            self.evaluate_python(self.current())
            failed = [block for block in self.native_blocks if block.mismatch()]
            if failed:
                from .native import NativeMismatch

                for block in failed:
                    block.disable("native outputs differ from the Python path")
                names = ", ".join(getattr(c, "name", type(c).__name__) for b in failed for c in b.components)
                raise NativeMismatch(names)
        else:
            self.run_current()
        after = [_settle_value(state) for state in self.written]
        return all(_change(a, b) < self.tolerance for a, b in zip(before, after))

    @property
    def native_statistics(self) -> dict:
        blocks = self.native_blocks
        native = sum(len(block.native_components) for block in blocks)
        return {
            "native_blocks": len(blocks),
            "native_segments": sum(len(block.segments) for block in blocks),
            "native_components": native,
            "opaque_components": len(self.components) - native,
            "native_block_instructions": sum(block.instructions for block in blocks),
            "native_block_misses": sum(block.misses for block in blocks),
            "native_segments_in_python": {", ".join(getattr(c, "name", "") for c in segment.components):
                                          segment.disabled for block in blocks for segment in block.python_segments},
            "graph_breaks": dict(self.native_breaks),
        }

    def run_current(self) -> None:
        """Evaluate at the unknown values currently held by the States."""
        self.evaluate(self.current())


class TransientProgram:
    """Single-pass transient residual for one ``TransientRuntimeCache`` structure."""

    def __init__(self, cache, *, max_passes=5, tolerance=1e-10):
        self.cache = cache
        self.version = cache.version
        self.unknowns = tuple(cache.iteration_variables)
        snapshot = cache.snapshot_iteration_variables()
        self.program = EvaluationProgram(
            cache.component_list, self.unknowns, max_passes=max_passes, tolerance=tolerance,
            restore=lambda: cache.restore_iteration_variables(snapshot),
        )
        self.evaluate = self.program.evaluate
        self.items = tuple(cache.transient_items)
        self._dynamic_layout()
        self.dt = None
        self.time = None
        self.previous = None

    def _dynamic_layout(self):
        """Group integration items by owner; owners with grouped entries use the generic path."""
        cache = self.cache
        position = {id(state): index for index, state in enumerate(self.unknowns)}
        owners = []
        current = None
        for item in self.items:
            if item.owner is not current:
                current = item.owner
                owners.append([current, []])
            owners[-1][1].append(item)
        layout = []
        for owner, items in owners:
            variables = cache._transient_variable_lists[id(owner)]
            states = cache._transient_state_lists[id(owner)]
            raw = owner.dynamics
            simple = (isinstance(raw, (list, tuple)) and len(raw) == len(variables) == len(items)
                      and all(isinstance(entry, tuple) and len(entry) in (2, 3)
                              and entry[0] is variables[i] and not isinstance(entry[0], StateArray)
                              and (len(entry) == 3 or states[i] is variables[i])
                              for i, entry in enumerate(raw)))
            entries = []
            for item in items:
                direct = position.get(id(item.state)) if item.state is item.variable else None
                entries.append((item, direct))
            layout.append((owner, tuple(variables), simple, tuple(entries)))
        self.layout = tuple(layout)

    def set_context(self, time_value: float, dt: float) -> None:
        """Fix time, step size and commands for subsequent residual calls of one trial step."""
        cache = self.cache
        cache.network.time.value = time_value
        cache.set_transient_context(dt=dt)
        cache.apply_sequence_commands(time_value)
        self.time = float(time_value)
        self.dt = float(dt)
        self.previous = tuple(
            None if item.force_steady else float(item.state.previous) for item in self.items
        )

    def residual(self, x) -> np.ndarray:
        xs = x.tolist() if isinstance(x, np.ndarray) else [float(v) for v in x]
        self.evaluate(xs)
        return self.rows(xs)

    def rows(self, xs) -> np.ndarray:
        out = []
        append = out.append
        dt = self.dt
        previous = self.previous
        k = 0
        cache = self.cache
        for owner, variables, simple, entries in self.layout:
            if simple:
                raw = owner.dynamics
                if (not isinstance(raw, (list, tuple)) or len(raw) != len(variables)):
                    raise StructureChanged(owner.name)
                derivatives = []
                for entry, variable in zip(raw, variables):
                    if type(entry) is not tuple or entry[0] is not variable:
                        raise StructureChanged(owner.name)
                    derivatives.append(entry[-1])
            else:
                derivatives = cache._component_transient_derivatives(owner)
            for item, direct in entries:
                derivative = derivatives[item.derivative_index]
                if type(derivative) is not float:
                    derivative = resolve_numeric(derivative)
                if item.force_steady:
                    append(derivative)
                    k += 1
                    continue
                state = xs[direct] if direct is not None else float(item.state.value)
                prior = previous[k]
                flux = dt * derivative
                scale = max(abs(state), abs(prior), abs(flux), 1.0)
                append(((state - prior - flux) / scale) / dt)
                k += 1
        cache._collect_algebraic_residuals(append)
        return np.asarray(out, dtype=float)
