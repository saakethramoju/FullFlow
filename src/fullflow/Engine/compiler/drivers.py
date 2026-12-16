"""Python that the compiler reads to make whole programs.

These functions are never called directly. They state, in ordinary Python,
what one compiled call does, using the same methods the Python solver uses.
"""

from __future__ import annotations


def assign(unknowns, values):
    for state, value in zip(unknowns, values):
        state.value = value


def run_schedule(steps, unknowns, values):
    """One pass over the component schedule, as ``EvaluationProgram.evaluate``."""
    for call, reassign in steps:
        call()
        if reassign:
            assign(unknowns, values)


def transient_residual(cache, steps, unknowns, values, dt, out):
    """Residual rows of one implicit step at the unknowns ``values``."""
    assign(unknowns, values)
    run_schedule(steps, unknowns, values)
    rows = cache.collect_residuals(dt)
    out[...] = rows
