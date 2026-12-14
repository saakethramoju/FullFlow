"""Native assembly of transient residual rows.

The rows formed by ``collect_residuals`` after an evaluation are traced into a
CasADi function of the State values, State history and component attributes
they read, plus the step size. A call returns None whenever a guard or fixed
input no longer holds, and the caller forms the rows in Python; a new variant
is traced at that point unless the rows change form too often. Accepted points
compare native rows with the Python rows.
"""

from __future__ import annotations

import numpy as np

from . import native as nv
from .native_blocks import (
    Variant, _Leaves, _Stale, _agree, _PERTURBATION, _PERTURBED_TOLERANCE, _RETRACE_LIMIT,
    _RETRACE_WINDOW, _TRACE_BUDGET, _VARIANT_LIMIT, _VERIFY_TOLERANCE, _ROUNDING,
)


class _RowsVariant:
    def __init__(self, leaves, rows, guards, dt_symbol):
        ca = nv._ca
        sx = []
        for item in rows:
            if type(item) is nv.Tracer:
                sx.append(item.s)
            else:
                sx.append(ca.SX(float(item)))
        guard = ca.SX(1.0)
        for op, expr, result in guards:
            guard = ca.logic_and(guard, nv._guard_condition(op, expr, result))
        symbols = [symbol for entry in leaves.entries for symbol in entry[3]] + [dt_symbol]
        self.function = ca.Function("rows", [ca.vertcat(*symbols)], [ca.vertcat(*sx, guard)])
        self.instructions = int(self.function.n_instructions())
        self.count = len(sx)
        self.input = np.zeros(len(symbols))
        self.output = np.zeros(len(sx) + 1)
        self.buffer, self.evaluate = self.function.buffer()
        self.buffer.set_arg(0, memoryview(self.input))
        self.buffer.set_res(0, memoryview(self.output))
        self.gather = Variant._gather(leaves)
        self.leaves = leaves

    def rows(self, dt):
        try:
            self.input[:-1] = self.gather()
        except (_Stale, TypeError, ValueError, KeyError, AttributeError):
            return None
        self.input[-1] = dt
        self.evaluate()
        if self.output[-1] != 1.0:
            return None
        return self.output[:-1].copy()


def trace_rows(cache, dt):
    """Rows variant at the current point; GraphBreak if the rows have no native form."""
    if not nv._load():
        raise nv.GraphBreak("casadi could not be imported")
    with nv.suspended():
        return _trace_rows(cache, dt)


def _trace_rows(cache, dt):
    ca = nv._ca
    reference = np.asarray(cache.collect_residuals(dt), dtype=float)
    leaves = _Leaves()
    writes = nv.Writes(leaves.attribute, leaves.state)
    members = nv._whole_array_members(())
    dt_symbol = ca.SX.sym("dt")
    nv.Tracer.budget[0] = _TRACE_BUDGET * 4
    with nv.tracing(leaves.state, members, writes):
        try:
            rows = cache.collect_residuals(nv.Tracer(float(dt), dt_symbol))
        except nv.GraphBreak:
            raise
        except Exception as error:
            raise nv.GraphBreak(f"{type(error).__name__} while forming rows")
        guards = list(nv.Tracer.guards)
    if writes.entries:
        raise nv.GraphBreak("assigns while forming rows")
    rows = list(np.ravel(np.asarray(rows, dtype=object)))
    concrete = np.array([item.v if type(item) is nv.Tracer else float(item) for item in rows])
    if concrete.shape != reference.shape or not np.allclose(
            concrete, reference, rtol=_ROUNDING, atol=_ROUNDING, equal_nan=True):
        raise nv.GraphBreak("traced rows differ from the Python rows")
    variant = _RowsVariant(leaves, rows, guards, dt_symbol)
    _perturbation_check(cache, variant, dt)
    return variant


def _perturbation_check(cache, variant, dt):
    leaves = variant.leaves
    base = variant.gather()
    if not base:
        return
    rng = np.random.default_rng(len(base))
    signs = rng.choice((-1.0, 1.0), size=len(base))
    k = 0
    for kind, _, _, symbols, _ in leaves.entries:
        if kind.startswith("path"):
            signs[k:k + len(symbols)] = 0.0
        k += len(symbols)
    saved = [(kind, owner, name, owner.__dict__[name] if kind == "attribute" else getattr(owner, name))
             for kind, owner, name, _, _ in leaves.entries if not kind.startswith("path")]

    def assign(values):
        k = 0
        for kind, owner, name, symbols, shape in leaves.entries:
            if kind == "attribute":
                owner.__dict__[name] = float(values[k])
            elif kind == "array":
                setattr(owner, name, np.array(values[k:k + len(symbols)], dtype=float).reshape(shape))
            elif kind == "state":
                setattr(owner, name, float(values[k]))
            k += len(symbols)

    try:
        scale = _PERTURBATION
        for _ in range(3):
            assign([x + s * scale * (abs(x) + 1e-3) for x, s in zip(base, signs)])
            native = variant.rows(dt)
            if native is None:
                scale *= 0.1
                continue
            try:
                python = np.asarray(cache.collect_residuals(dt), dtype=float)
            except Exception:
                return
            if python.shape != native.shape or not _agree(native, python, _PERTURBED_TOLERANCE):
                raise nv.GraphBreak("a value escaped the rows trace")
            return
    finally:
        for kind, owner, name, value in saved:
            if kind == "attribute":
                owner.__dict__[name] = value
            else:
                setattr(owner, name, value)


class NativeRows:
    """Native rows for one compiled evaluation, with Python fallback."""

    def __init__(self, cache):
        self.cache = cache
        self.variants = []
        self.disabled = None
        self.count = 0
        self.retraces = []
        self.misses = 0
        self.last_dt = None

    def __call__(self, dt):
        """Rows at the current State values, or None to form them in Python."""
        if self.disabled is not None:
            return None
        self.count += 1
        self.last_dt = dt
        variants = self.variants
        for k, variant in enumerate(variants):
            rows = variant.rows(dt)
            if rows is not None:
                if k:
                    variants.insert(0, variants.pop(k))
                return rows
        self.misses += 1
        self.retraces = [count for count in self.retraces if self.count - count < _RETRACE_WINDOW]
        if len(self.retraces) >= _RETRACE_LIMIT:
            self.disabled = "rows change form too often"
            return None
        try:
            variant = trace_rows(self.cache, dt)
        except nv.GraphBreak as error:
            self.disabled = f"rows have no native form: {error}"
            return None
        variants.insert(0, variant)
        del variants[_VARIANT_LIMIT:]
        self.retraces.append(self.count)
        return variant.rows(dt)

    def mismatch(self, python_rows=None) -> bool:
        """Compare native and Python rows at the current point; disable on disagreement."""
        if self.disabled is not None or self.last_dt is None:
            return False
        for variant in self.variants:
            native = variant.rows(self.last_dt)
            if native is None:
                continue
            if python_rows is None:
                python = np.asarray(self.cache.collect_residuals(self.last_dt), dtype=float)
            else:
                python = python_rows(self.last_dt)
            if python.shape != native.shape or not _agree(native, python, _VERIFY_TOLERANCE):
                self.disabled = "native rows differ from the Python rows"
                return True
            return False
        return False

    @property
    def instructions(self) -> int:
        return sum(variant.instructions for variant in self.variants)

    def __deepcopy__(self, memo):
        return None

    def __reduce__(self):
        return (nv._none, ())
