"""Fused native transient residual.

When every component of an evaluation runs in native segments and the rows are
native, the current variants compose into one CasADi function of the unknowns,
the step size and the remaining inputs (history, parameters, attributes). Those
remaining inputs are gathered once per trial context, so a residual call costs
one native evaluation. The States are not written by a fused call; the caller
records the point and ``materialize`` performs the full evaluation there before
anything reads the States. Accepted points check that the gathered inputs still
hold and that the fused rows match the Python rows.
"""

from __future__ import annotations

import math

import numpy as np

from fullflow.System.State import State

from . import native as nv
from .native_blocks import Variant, _Stale, _agree, _VERIFY_TOLERANCE

_REBUILD_LIMIT = 4
_REBUILD_WINDOW = 200


class _Unfusable(Exception):
    pass


def _key(kind, owner, name):
    if kind == "attribute":
        return ("attribute", id(owner), name)
    if kind in ("state", "array") and name == "_value":
        return id(owner)
    return None


def _write_key(entry):
    kind, owner, name = entry
    return ("attribute", id(owner), name) if kind == "attribute" else id(owner)


def _plain_unknown(state) -> bool:
    return (type(state) is State and state._expr is None and state._array_shape is None
            and state._lower_bound == -math.inf and state._upper_bound == math.inf
            and not state._keep_feasible)


class _Fused:
    def __init__(self, program, variants, rows_variant):
        ca = nv._ca
        unknown_index = {id(state): k for k, state in enumerate(program.unknowns)}
        x = ca.SX.sym("x", len(program.unknowns))
        dt = ca.SX.sym("dt")
        written = set()
        for variant in variants:
            written.update(_write_key(entry) for entry, _, _, _ in variant.layout)
            written.update(_write_key(entry) for entry, _ in variant.constants)
        fixed = [item for variant in variants for item, _ in variant.fixed] + list(rows_variant.leaves.fixed)
        for state, slot, _ in fixed:
            if slot == "_value" and id(state) in written:
                raise _Unfusable("a fixed input is written")
        params, entries = [], []
        environment = {}

        def inputs(leaf_entries):
            out = []
            for kind, owner, name, symbols, shape in leaf_entries:
                if kind == "rate":
                    raise _Unfusable("reads a derivative")
                key = _key(kind, owner, name)
                if key is not None and key in environment:
                    values = environment[key]
                    if len(values) != len(symbols):
                        raise _Unfusable("a value changes size")
                    out.extend(values)
                elif key is not None and type(key) is int and key in unknown_index:
                    if len(symbols) != 1 or not _plain_unknown(owner):
                        raise _Unfusable("an unknown with bounds or shape")
                    out.append(x[unknown_index[key]])
                elif key is not None and key in written:
                    raise _Unfusable("reads a value written later in the evaluation")
                else:
                    fresh = [ca.SX.sym(f"p{len(params) + j}") for j in range(len(symbols))]
                    params.extend(fresh)
                    entries.append((kind, owner, name, fresh, shape))
                    out.extend(fresh)
            return out

        guard = ca.SX(1.0)
        for variant in variants:
            args = inputs(variant.entries)
            y = variant.function(ca.vertcat(*args)) if args else variant.function(ca.SX(0, 1))
            guard = ca.logic_and(guard, y[variant.guard])
            for entry, offset, size, _ in variant.layout:
                environment[_write_key(entry)] = [y[offset + j] for j in range(size)]
        args = inputs(rows_variant.leaves.entries)
        y = rows_variant.function(ca.vertcat(*args, dt))
        guard = ca.logic_and(guard, y[rows_variant.count])
        rows = y[:rows_variant.count]
        p = ca.vertcat(*params) if params else ca.SX(0, 1)
        self.function = ca.Function("fused", [x, p, dt], [ca.vertcat(rows, guard)])
        self.instructions = int(self.function.n_instructions())
        self.count = rows_variant.count
        self.x = np.zeros(len(program.unknowns))
        self.p = np.zeros(len(params))
        self.dt = np.zeros(1)
        self.output = np.zeros(self.count + 1)
        self.buffer, self.evaluate = self.function.buffer()
        self.buffer.set_arg(0, memoryview(self.x))
        self.buffer.set_arg(1, memoryview(self.p))
        self.buffer.set_arg(2, memoryview(self.dt))
        self.buffer.set_res(0, memoryview(self.output))
        leaves = type("Leaves", (), {})()
        leaves.fixed = fixed
        leaves.entries = entries
        self.gather = Variant._gather(leaves)

    def rows(self, x):
        self.x[:] = x
        self.evaluate()
        if self.output[-1] != 1.0:
            return None
        return self.output[:-1].copy()


class NativeResidual:
    """Fused residual for one compiled evaluation and its native rows."""

    def __init__(self, program):
        self.program = program
        self.fused = None
        self.signature = None
        self.context = None
        self.disabled = None
        self.builds = []
        self.count = 0
        self.calls = 0
        self.used = False

    def _current(self):
        program = self.program
        if program.unknown_writers or any(block.cyclic for block in program.blocks):
            return None
        rows = program.__dict__.get("rows_kernel")
        if not rows or rows.disabled is not None or not rows.variants:
            return None
        variants = []
        for block in program.native_blocks:
            for segment in block.segments:
                if segment.disabled is not None or not segment.variants:
                    return None
                variants.append(segment.variants[0])
        if sum(len(block.components) for block in program.native_blocks) != len(program.components):
            return None
        return variants, rows.variants[0]

    def prepare(self, context) -> None:
        """Arm the fused function at the current (fully evaluated) point for ``context``."""
        self.context = None
        if self.disabled is not None:
            return
        self.count += 1
        current = self._current()
        if current is None:
            return
        variants, rows_variant = current
        signature = tuple(map(id, variants)) + (id(rows_variant),)
        if signature != self.signature:
            self.builds = [count for count in self.builds if self.count - count < _REBUILD_WINDOW]
            if len(self.builds) >= _REBUILD_LIMIT:
                self.disabled = "variants change too often"
                return
            self.builds.append(self.count)
            self.signature = signature
            try:
                self.fused = _Fused(self.program, variants, rows_variant)
            except _Unfusable as error:
                self.fused = None
                self.disabled = str(error)
                return
        fused = self.fused
        try:
            fused.p[:] = fused.gather()
        except (_Stale, TypeError, ValueError, KeyError, AttributeError):
            return
        fused.dt[0] = context[-1]
        self.context = context

    def __call__(self, x, context):
        """Rows at ``x``, or None when the fused function is not armed or its guards fail."""
        if self.context is None or context != self.context:
            return None
        rows = self.fused.rows(x)
        if rows is None:
            self.context = None
            return None
        self.calls += 1
        self.used = True
        return rows

    def check(self, python_rows):
        """At a materialized accepted point: inputs unchanged and rows equal to Python's."""
        if not self.used or self.fused is None:
            return None
        self.used = False
        fused = self.fused
        try:
            fresh = np.array(fused.gather(), dtype=float).reshape(fused.p.shape)
        except (_Stale, TypeError, ValueError, KeyError, AttributeError):
            fresh = None
        if fresh is None or not np.array_equal(fresh, fused.p, equal_nan=True):
            self.disabled = "inputs other than the unknowns changed within a step"
            self.context = None
            return self.disabled
        native = fused.rows(self.program.current())
        if native is None:
            return None
        python = python_rows(float(fused.dt[0]))
        if python.shape != native.shape or not _agree(native, python, _VERIFY_TOLERANCE):
            self.disabled = "fused rows differ from the Python rows"
            self.context = None
            return self.disabled
        return None

    @property
    def instructions(self) -> int:
        return 0 if self.fused is None else self.fused.instructions

    def __deepcopy__(self, memo):
        return None

    def __reduce__(self):
        return (nv._none, ())
