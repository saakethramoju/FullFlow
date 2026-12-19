"""Compare compiled residuals and Jacobians with the Python evaluation at solver points."""

import numpy as np

import fullflow.Engine.newton as engine_newton
import fullflow.Solvers.transient.lane as lane
from fullflow import Transient
from fullflow.Engine.runtime import evaluation_program
from fullflow.Engine.compiler.program import compiled_transient


def compare(network, dt, t_final, points=3):
    """(largest residual difference, largest Jacobian difference, Python steps) over the first solves.

    Differences are relative to each row's size. The Jacobian is compared with
    differences of the Python residual.
    """
    found = {"residual": 0.0, "jacobian": 0.0, "python": None, "checks": 0}
    original = engine_newton.newton_solve

    def newton_solve(fun, start, **options):
        model_getter = options["model_getter"]
        solver = model_getter.__closure__ and _owner(model_getter)
        if solver is not None and found["checks"] < points:
            found["checks"] += 1
            cache = solver._active_cache
            settings = solver._active_state_settings
            program = evaluation_program(cache, settings.max_passes, settings.tolerance)
            python = solver.residual(np.array(start))
            compiled = compiled_transient(cache, program)
            assert compiled is not None, cache._compiled_reason
            found["python"] = dict(compiled.python_steps)
            found["orders"] = dict(compiled._orders)
            assert compiled.load(solver._active_dt)
            rows = compiled.residual(np.array(start))
            scale = np.maximum(np.abs(python), 1.0)
            found["residual"] = max(found["residual"], float(np.max(np.abs(rows - python) / scale)))
            jacobian = compiled.jacobian(np.array(start))[1]
            base = solver.residual(np.array(start))
            forward, backward = [], []
            for j in range(len(start)):
                h = 1e-7 * max(1.0, abs(start[j]))
                up, down = np.array(start), np.array(start)
                up[j] += h
                down[j] -= h
                forward.append((solver.residual(up) - base) / h)
                backward.append((base - solver.residual(down)) / h)
            forward, backward = np.column_stack(forward), np.column_stack(backward)
            central = 0.5 * (forward + backward)
            # At a kink (abs, max, a switch) the exact derivative is one of the one-sided slopes.
            error = np.minimum(np.abs(jacobian - central),
                               np.minimum(np.abs(jacobian - forward), np.abs(jacobian - backward)))
            size = np.maximum(np.abs(central).max(axis=1, keepdims=True), 1e-12)
            found["jacobian"] = max(found["jacobian"], float(np.max(error / size)))
            solver.residual(np.array(start))
            compiled.load(solver._active_dt)
        return original(fun, start, **options)

    engine_newton.newton_solve = newton_solve
    # The general loop takes the steps, so that each of its Newton solves can be looked at.
    enabled, lane.ENABLED = lane.ENABLED, False
    try:
        Transient(network).solve(dt=dt, t_final=t_final)
    finally:
        engine_newton.newton_solve = original
        lane.ENABLED = enabled
    assert found["checks"], "no Newton solve ran"
    return found


def _owner(model_getter):
    for cell in model_getter.__closure__:
        value = cell.cell_contents
        if hasattr(value, "_engine_model"):
            return value
    return None
