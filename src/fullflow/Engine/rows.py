"""Residual rows grouped by the object that produces them.

Segments follow the order of ``collect_residuals``: integration rows per
owning component, component balances, then user Balances. Recomputing a
subset of segments gives the same values as a full collection for those rows.
"""

from __future__ import annotations

import numpy as np

from fullflow.System.StateArray import StateArray
from fullflow.Solvers.equations import _balance_entries, balance_object_equations


class SegmentCountChanged(Exception):
    """A segment produced a different number of rows than when it was laid out."""


class RowSegments:
    def __init__(self, cache, row_count: int, dt: float):
        self.cache = cache
        segments = []
        owner = None
        for item in cache.transient_items:
            if item.owner is not owner:
                owner = item.owner
                segments.append(("dynamic", owner, []))
            segments[-1][2].append(item)
        segments.extend(("component", component, None) for component in cache.algebraic_residual_owners)
        segments.extend(("balance", balance, None) for balance in cache.balance_residual_owners)
        self.segments = segments
        sizes = [len(self._compute(segment, dt)) for segment in segments]
        if sum(sizes) != row_count:
            raise SegmentCountChanged("residual layout does not match the row count")
        self.starts = np.concatenate(([0], np.cumsum(sizes)[:-1])).astype(int) if sizes else np.zeros(0, int)
        self.sizes = sizes
        self.segment_of = np.repeat(np.arange(len(sizes)), sizes)

    def _compute(self, segment, dt: float) -> list:
        kind, owner, items = segment
        cache = self.cache
        values = []
        append = values.append
        if kind == "dynamic":
            derivatives = cache._component_transient_derivatives(owner)
            for item in items:
                derivative = cache._derivative_value(item, derivatives)
                if item.force_steady:
                    append(derivative)
                    continue
                state = float(item.state.value)
                previous = float(item.state.previous)
                flux = dt * derivative
                size = max(abs(previous), abs(flux), 1.0)
                along = state if previous + flux >= 0.0 else -state
                scale = max(min(along, 2.0 * size), size)
                append(((state - previous - flux) / scale) / dt)
        elif kind == "component":
            for _, residual in cache._component_balance_equations(owner, _balance_entries):
                cache._append_residuals(residual, append)
        elif isinstance(owner.variable, StateArray):
            for equation in balance_object_equations(owner):
                cache._append_residuals(equation.residual, append)
        else:
            cache._append_residuals(owner._residual, append)
        return values

    def segments_for(self, rows) -> np.ndarray:
        return np.unique(self.segment_of[rows])

    def refresh(self, base: np.ndarray, segments, dt: float) -> np.ndarray:
        """``base`` with the rows of ``segments`` recomputed at the current point."""
        out = np.array(base, dtype=float)
        for number in segments:
            values = self._compute(self.segments[number], dt)
            if len(values) != self.sizes[number]:
                raise SegmentCountChanged(str(self.segments[number][1]))
            start = self.starts[number]
            out[start:start + len(values)] = values
        return out
