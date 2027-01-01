"""Compute local continuous-time state-space linearizations."""

from __future__ import annotations

from collections.abc import Sequence
from bisect import bisect_left
from dataclasses import dataclass

import numpy as np

from fullflow.Engine.scipy_parts import lu_factor, lu_solve

from fullflow.System.State import State, is_assignable_state_like, is_state_like

from .analysis import LinearModel
from .operating_point import OperatingPointError, OperatingPointEvaluator, _number


class LinearizationError(OperatingPointError):
    """A consistent local linearization could not be calculated."""


@dataclass(frozen=True)
class LinearizationResult(LinearModel):
    A: np.ndarray
    B: np.ndarray
    C: np.ndarray
    D: np.ndarray
    x0: np.ndarray
    xdot0: np.ndarray
    u0: np.ndarray
    y0: np.ndarray
    states: tuple[str, ...]
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    time: float
    network_name: str
    solver_type: str
    diagnostics: dict

    @property
    def jacobian(self):
        """Return the instantaneous input-output Jacobian."""
        return self.D

    def save(self, filename):
        """Save this linearization result to HDF5."""
        from .results import save_linearization
        return save_linearization(self, filename)

    def print(self, *, console=None):
        """Print this linearization result."""
        from .diagnostics import print_linearization
        print_linearization(self, console=console)


def _step(value, state):
    """Choose a finite-difference step for a value."""
    step = 1e-5 * abs(value)
    if step <= 1e-24:
        # A value too small for a step of its own size, as an equilibrium a solve finds at
        # 1e-25 in place of 0, is stepped as 0 is.
        step = 1e-8
    if isinstance(getattr(state, "value", None), bool):
        raise LinearizationError("Boolean States cannot be continuous linearization variables.")
    lower = float(getattr(state, "lower_bound", -np.inf))
    upper = float(getattr(state, "upper_bound", np.inf))
    if np.isfinite(lower):
        step = min(step, 0.49 * (value - lower))
    if np.isfinite(upper):
        step = min(step, 0.49 * (upper - value))
    if step <= max(1e-12 * abs(value), 1e-24):
        raise LinearizationError(f"Cannot perturb {getattr(state, '_label', state)} within its bounds.")
    return step


def _column(evaluate, value, state, step=None):
    """Evaluate one finite-difference derivative column."""
    step = _step(value, state) if step is None else step
    last_error = None
    for _ in range(5):
        try:
            plus = evaluate(value + step)
            minus = evaluate(value - step)
            derivative = (plus - minus) / (2 * step)
            half_plus = evaluate(value + 0.5 * step)
            half_minus = evaluate(value - 0.5 * step)
            refined = (half_plus - half_minus) / step
            error = np.abs(derivative - refined)
            scale = np.maximum(np.maximum(np.abs(derivative), np.abs(refined)), 1e-8)
            if np.any(error > 1e-6 + 5e-3 * scale):
                raise LinearizationError("Finite-difference derivatives are not consistent at this operating point.")
            return refined
        except Exception as error:
            last_error = error
            step *= 0.5
    raise LinearizationError(f"Perturbation failed for {getattr(state, '_label', state)}: {last_error}") from last_error


def _solve(matrix, right):
    """Solve a linear sensitivity system with validation."""
    if matrix.shape[0] == 0:
        return np.zeros((0, right.shape[1])), 1.0
    row = np.maximum(np.max(np.abs(matrix), axis=1), 1e-30)
    scaled = matrix / row[:, None]
    col = np.maximum(np.max(np.abs(scaled), axis=0), 1e-30)
    scaled /= col[None, :]
    condition = np.linalg.cond(scaled)
    if not np.isfinite(scaled).all() or not np.isfinite(condition) or condition > 1e12:
        raise LinearizationError("The state transformation or algebraic balances are singular.")
    # LAPACK by itself: ``scipy.linalg`` takes longer to load than a small linearization takes.
    # The condition number was checked above, so no pivot of the factors is near zero.
    try:
        factors, singular = lu_factor(scaled)
        if singular:
            raise ValueError("a pivot of the factors is zero")
        return lu_solve(factors, right / row[:, None]) / col[:, None], float(condition)
    except ValueError as error:
        raise LinearizationError(f"Sensitivity system could not be solved: {error}") from error


def _balance_tolerance(solver):
    """Use the tolerance under which the operating point was accepted."""
    tolerance = getattr(solver, "_linearization_tolerance", None)
    if tolerance is not None:
        return max(1e-6, float(tolerance))
    diagnostics = getattr(solver, "_last_solve_diagnostics", None)
    settings = getattr(diagnostics, "settings", None)
    return max(1e-6, float(getattr(settings, "rtol", 1e-6)))


def _display_label(value):
    """Return a readable label for a state-like value."""
    return str(value).replace(":", ".", 1)


def _input_name(state):
    """A name of a State given as an input of a linearization, for a message."""
    names = [name for name in getattr(state, "_all_labels", ()) if "_attribute_cache" not in name]
    return names[0] if names else "a State with no name in this network"


def linearize(
    solver, inputs: Sequence | None = None, outputs: Sequence | None = None,
    filename=None, *, times=None, verbose=False,
):
    """Linearize the last accepted operating point in physical state coordinates."""
    if times is not None:
        if not hasattr(solver, "step_solver"):
            raise LinearizationError("times is only supported by Transient.linearize().")
        return _linearize_many(solver, inputs, outputs, filename, times, verbose)
    if getattr(solver, "_linearization_issue", None) and hasattr(solver, "step_solver"):
        raise LinearizationError(solver._linearization_issue)
    if getattr(solver, "_linearization_source", None) is None:
        # Before the model is evaluated to find its equations: a solver that never solved, or whose
        # network was restored, would otherwise evaluate it, and may not be able to there.
        raise LinearizationError("A successful solve is required before linearization.")
    wide = getattr(solver._cache(), "wide", None) if hasattr(solver, "step_solver") else None
    if wide is not None:
        names = ", ".join(item.label for item in solver._cache().transient_items if item.size is not None)
        raise LinearizationError(f"linearize() takes States that hold one number, and {names} holds an array. "
                                 "Use a StateArray to linearize.")
    try:
        point = OperatingPointEvaluator(solver)
    except OperatingPointError as error:
        raise LinearizationError(str(error)) from error
    if point.transient and any(getattr(item, "force_steady", False) for item in getattr(point.cache, "transient_items", ())):
        raise LinearizationError("Linearization of force-steady transient states is not supported.")
    inputs = () if inputs is None else tuple(inputs)
    outputs = () if outputs is None else tuple(outputs)
    if len({id(v) for v in inputs}) != len(inputs):
        raise LinearizationError("Inputs must be unique States.")
    if any(not is_assignable_state_like(v) for v in inputs):
        raise LinearizationError("Inputs must be independent, writable States.")
    if any(not is_state_like(v) and not callable(v) for v in outputs):
        raise LinearizationError("Outputs must be States or callables.")

    protected = {id(v) for v in point.variables + point.states}
    available = {id(v) for v in point.variables + point.states}
    available.update(id(v) for v in getattr(point.cache, "state_refs", ()))
    available.update(id(v) for v in getattr(point.cache, "all_state_refs", ()))
    available.update(
        id(tracked["value"])
        for tracked in solver.network.tracked_state_list
        if is_assignable_state_like(tracked.get("value"))
    )
    for number, state in enumerate(inputs):
        if id(state) in protected:
            raise LinearizationError(
                f"Input {number} ({_input_name(state)}) is a State that the model solves for or integrates, "
                "so it cannot be an input. Give a State that the model only reads, such as a pressure or an "
                "area that you set.")
        if id(state) not in available:
            raise LinearizationError(
                f"Input {number} ({_input_name(state)}) is not a State that this network reads by itself. If it "
                "is read only inside an expression, as in `area * 2`, track it before solving, "
                "`network.track(\"area\", area)`, and solve again. A State that no component of this "
                "network reads cannot be an input.")

    def label(state):
        """Return a unique label for a selected variable."""
        if callable(state) and not is_state_like(state):
            return getattr(state, "__name__", "output")

        lookup = getattr(state, "lookup", None)
        attribute = getattr(state, "name", None)
        if lookup is not None and attribute:
            return f"{lookup.name}.{attribute}"

        for dynamic_state, dynamic_label in zip(point.states, point.state_labels):
            if dynamic_state is state:
                return _display_label(dynamic_label)

        names = list(getattr(state, "_all_labels", ()))
        names.extend(point.cache.find_variable_labels(state))
        names = [
            name for name in names
            if "_attribute_cache" not in name and ".kwargs." not in name
        ]
        if names:
            names.sort(key=lambda name: ("[" in name, len(name)))
            return _display_label(names[0])
        return _display_label(getattr(state, "_label", state))

    w0 = point.w0
    u0 = np.asarray([_number(item) for item in inputs])
    n, m, r = len(point.states), len(inputs), len(outputs)
    k = len(point.balances)
    count = n + n + k + r

    from fullflow.Solvers.rates import SuppliedRates

    rates = SuppliedRates()

    def sample(w=w0, u=u0):
        """Evaluate the local equations at trial variables and inputs."""
        overrides = {state: float(value) for state, value in zip(inputs, u)}
        x, f, g, y, q = point.evaluate_raw(w, overrides, outputs, rates=rates)
        return np.concatenate((x, f, g, y))

    def check_rows(derivatives_w, w, base):
        """Verify the point with the relative criterion that accepted the solve."""
        if _row_error(derivatives_w, w, base, 2 * n, 2 * n + k) > _balance_tolerance(solver):
            raise LinearizationError("The operating point does not satisfy its algebraic balances.")
        if not point.transient and _row_error(derivatives_w, w, base, n, 2 * n) > _balance_tolerance(solver):
            raise LinearizationError("The steady-state dynamic derivatives are not zero. Solve again before linearizing.")

    try:
        base = sample()
        rates.discover = False
        if not np.allclose(base[:n], point.x0, rtol=1e-8, atol=1e-9):
            raise LinearizationError("Physical states do not match the solved operating point.")
        if rates.nodes:
            return _finish(
                solver, point, inputs, outputs, label, filename, verbose,
                _linearize_rates(point, rates, inputs, outputs, w0, u0, (n, k, r), label, check_rows),
            )
        evaluator = _on_the_evaluator(solver, point, inputs, outputs, base, sample)
        exact = None
        if evaluator is not None:
            # What a step of differences would refuse is refused here too.
            for value, state in zip(tuple(w0) + tuple(u0), tuple(point.variables) + inputs):
                _step(value, state)
            sample, derive = evaluator
            try:
                exact = derive()
            except Exception:
                exact = None
        if exact is not None:
            derivatives_w, derivatives_u = exact
            check_rows(derivatives_w, w0, base)
        else:
            derivatives_w = np.empty((count, len(w0)))
            for i, variable in enumerate(point.variables):
                derivatives_w[:, i] = _column(
                    lambda value, i=i: sample(np.array([value if j == i else w for j, w in enumerate(w0)])),
                    w0[i], variable,
                )
            check_rows(derivatives_w, w0, base)

            derivatives_u = np.empty((count, m))
            for i, state in enumerate(inputs):
                derivatives_u[:, i] = _column(
                    lambda value, i=i: sample(u=np.array([value if j == i else u for j, u in enumerate(u0)])),
                    u0[i], state,
                )

        Xw, Fw = derivatives_w[:n], derivatives_w[n:2 * n]
        Gw, Yw = derivatives_w[2 * n:2 * n + k], derivatives_w[2 * n + k:]
        Xu, Fu = derivatives_u[:n], derivatives_u[n:2 * n]
        Gu, Yu = derivatives_u[2 * n:2 * n + k], derivatives_u[2 * n + k:]

        system = np.vstack((Xw, Gw))
        if system.shape[0] != system.shape[1]:
            raise LinearizationError("The physical states and algebraic balances do not form a square system.")

        dx = np.vstack((np.eye(n), np.zeros((k, n))))
        du = -np.vstack((Xu, Gu))
        transform, condition = _solve(system, np.hstack((dx, du)))
        wx, wu = transform[:, :n], transform[:, n:]
        return _finish(solver, point, inputs, outputs, label, filename, verbose, {
            "A": Fw @ wx,
            "B": Fu + Fw @ wu,
            "C": Yw @ wx,
            "D": Yu + Yw @ wu,
            "x0": base[:n].copy(),
            "xdot0": base[n:2 * n].copy(),
            "u0": u0.copy(),
            "y0": base[2 * n + k:].copy(),
            "diagnostics": {
                "max_abs_balance_residual": float(np.max(np.abs(base[2 * n:2 * n + k]), initial=0.0)),
                "max_abs_steady_derivative": float(np.max(np.abs(base[n:2 * n]), initial=0.0)) if not point.transient else 0.0,
                "sensitivity_condition_number": condition,
            },
        })
    except LinearizationError:
        raise
    except OperatingPointError as error:
        raise LinearizationError(str(error)) from error
    except Exception as error:
        raise LinearizationError(f"Linearization failed: {error}") from error
    finally:
        point.snapshot.restore()


def _on_the_evaluator(solver, point, inputs, outputs, base, sample):
    """(``sample``, ``exact``) on the operations that the last steady solve ran, or None where they cannot stand for it.

    Each evaluation there gives the numbers Python gives, so the differences are
    the same. A point that the operations leave to Python is evaluated in Python.
    ``exact()`` gives the derivatives of every row by the variables and by the
    inputs, carried through the operations, or None where an operation on the way
    has no derivative that is known there, as code that runs in Python.
    """
    from fullflow.Engine.steady import rows_for

    if point.transient or point.mode_signature:
        return None
    if any(type(item) is not State for item in inputs + outputs):
        return None
    rows = rows_for(solver.network)
    code = rows.compiled
    if code is None or not getattr(code, "ready", False) or not code.steady or code.cache is not point.cache:
        return None
    if code._loops:
        # Components that read each other settle to the tolerance of the solve there, and of the point here.
        return None
    layout = code.layout
    unknowns = {id(state): index for index, state in enumerate(code.unknowns)}
    if len(unknowns) != len(point.variables) or any(id(v) not in unknowns for v in point.variables):
        return None
    # Where each variable of the point lies among the unknowns of the code.
    order = np.array([unknowns[id(v)] for v in point.variables], dtype=np.int64)
    position = {id(v): i for i, v in enumerate(point.variables)}
    # The integrated States are the unknowns themselves: their rows follow without an evaluation.
    if any(eq.variable is not eq.state for eq in point.dynamic):
        return None
    states = np.array([position[id(eq.state)] for eq in point.dynamic], dtype=np.int64)
    # The rows of the code are the rates and other equations of each component in its turn.
    keys = {(id(eq.owner), id(eq.variable)): i for i, eq in enumerate(point.dynamic)}
    keys.update(((id(eq.owner), id(eq.variable)), len(point.dynamic) + i) for i, eq in enumerate(point.balances))
    from fullflow.Solvers.equations import _dynamic_entries

    found = []
    for component in point.components:
        found.extend(keys.get((id(component), id(entry[0]))) for entry in _dynamic_entries(component))
        found.extend(keys.get((id(component), id(eq.variable))) for eq in point._component_balances(component))
    found.extend(keys.get((id(balance), id(balance.variable))) for balance in point.cache.balance_list)
    if len(found) != code.rows or None in found or sorted(found) != list(range(code.rows)):
        return None
    equations = np.empty(code.rows, dtype=np.int64)
    equations[np.array(found, dtype=np.int64)] = np.arange(code.rows)

    def place(state):
        slot = layout.find(state, "_value")
        return None if slot is None or slot.buffer != "values" or slot.kind != "f" or slot.shape else slot.offset

    given = [place(state) for state in inputs]
    taken = [place(state) for state in outputs]
    if None in given or None in taken or any(layout.find(state, "_value") in layout.written for state in inputs):
        return None
    given, taken = np.array(given, dtype=np.int64), np.array(taken, dtype=np.int64)
    rows.to_python()
    rows.touched()
    if not code.load(0.0):
        return None
    values, work = code.buffers["values"], code.buffers["work"]
    start = values[given].copy()
    # Python evaluates each point from the operating point: what a component keeps from one
    # evaluation to the next starts from there too.
    kept = values.copy(), work.copy()
    x = np.empty(len(order))

    def evaluated(w=point.w0, u=start):
        values[:], work[:] = kept
        x[order] = w
        values[given] = u
        found = code.residual(x)
        if found is None:
            # Left to Python, as at a point where a component stops: the network is read again after it.
            rows.touched()
            result = sample(w, u)
            code.load(0.0)
            return result
        return np.concatenate((w[states], found[equations], values[taken]))

    variables, lanes = len(order), len(order) + len(given)

    def exact():
        values[:], work[:] = kept
        x[order] = point.w0
        values[given] = start
        changes = np.zeros((len(values), lanes))
        changes[given, variables + np.arange(len(given))] = 1.0
        unknowns = np.zeros((len(code.buffers["x"]), lanes))
        unknowns[order, np.arange(variables)] = 1.0
        found = code.derivatives(x, changes, unknowns)
        if found is None:
            return None
        rows_at, rows_change = found
        if not np.array_equal(np.concatenate((point.w0[states], rows_at[equations], values[taken])), base):
            return None
        held = np.zeros((len(states), lanes))
        held[np.arange(len(states)), states] = 1.0
        derivatives = np.concatenate((held, rows_change[equations], changes[taken]))
        if not np.all(np.isfinite(derivatives)):
            return None
        return derivatives[:, :variables], derivatives[:, variables:]

    try:
        if not np.array_equal(evaluated(), base):
            return None
    except Exception:
        return None
    return evaluated, exact


def _row_error(derivatives_w, w0, base, first, last):
    """Largest residual in rows ``first:last`` relative to its sensitivity scale."""
    rows = derivatives_w[first:last]
    if not len(rows):
        return 0.0
    sizes = np.max(
        np.abs(rows) * np.maximum(np.abs(w0), 1.0)[None, :],
        axis=1, initial=0.0,
    )
    scales = np.ones(len(rows))
    valid = np.isfinite(sizes) & (sizes >= 1e-10)
    scales[valid] = np.clip(sizes[valid], 1e-10, 1e12)
    return float(np.max(np.abs(base[first:last]) / scales, initial=0.0))


def _finish(solver, point, inputs, outputs, label, filename, verbose, parts):
    """Build, save and print a linearization result."""
    states = tuple(_display_label(name) for name in point.state_labels)
    result = LinearizationResult(
        A=parts["A"], B=parts["B"], C=parts["C"], D=parts["D"],
        x0=parts["x0"], xdot0=parts["xdot0"], u0=parts["u0"], y0=parts["y0"],
        states=states + tuple(parts.get("extra_states", ())),
        inputs=tuple(label(state) for state in inputs),
        outputs=tuple(label(state) for state in outputs),
        time=point.time,
        network_name=solver.network.name,
        solver_type="transient" if point.transient else "steady_state",
        diagnostics=parts["diagnostics"],
    )
    if filename is not None:
        if not str(filename).strip():
            raise LinearizationError("filename must not be empty.")
        result.save(filename)
    if verbose:
        from .diagnostics import print_linearization
        print_linearization(result, console=getattr(solver, "console", None))
    return result


def _rate_label(node, label):
    """Readable name of the quantity whose rate ``node`` gives."""
    from fullflow.Solvers.rates import _source_of

    source = node.source
    inner = _source_of(source)
    if inner is not None:
        return _rate_label(inner, label) + ".derivative"
    return label(source)


def _linearize_rates(point, rates, inputs, outputs, w0, u0, sizes, label, check_rows):
    """Linearize with the rates of the quantities in ``rates`` as unknowns."""
    from .rate_reads import RateLinearization, RateProblem

    n, k, ny = sizes
    shapes = [np.shape(rates.values[id(node)]) for node in rates.nodes]
    names = []
    for node, shape in zip(rates.nodes, shapes):
        name = _rate_label(node, label)
        names.extend([name] if not shape else [f"{name}[{i}]" for i in range(int(np.prod(shape)))])
    r0 = np.concatenate([np.ravel(np.asarray(rates.values[id(node)], dtype=float)) for node in rates.nodes])

    def assign(r):
        start = 0
        for node, shape in zip(rates.nodes, shapes):
            size = int(np.prod(shape)) if shape else 1
            part = np.asarray(r[start:start + size], dtype=float)
            rates.values[id(node)] = float(part[0]) if not shape else part.reshape(shape).copy()
            start += size

    def evaluate(w, u, r, t):
        assign(r)
        overrides = {state: float(value) for state, value in zip(inputs, u)}
        x, f, g, y, q = point.evaluate_raw(w, overrides, outputs, rates=rates,
                                           time=t if point.transient else None)
        if len(q) != len(r0):
            raise LinearizationError("The quantities whose rates are read changed shape during a perturbation.")
        return np.concatenate((x, f, g, y, q))

    problem = RateProblem(evaluate, (n, k, ny, len(r0)), point.variables, inputs, point.time, point.transient)
    problem.input_labels = tuple(label(state) for state in inputs)
    model = RateLinearization(problem, w0, u0, r0, names, lambda J, w, base: check_rows(J, w, base))
    parts = model.run()
    parts["u0"] = np.asarray(u0, dtype=float).copy()
    parts["diagnostics"] = {
        "max_abs_balance_residual": float(np.max(np.abs(model.base[problem.G]), initial=0.0)),
        "max_abs_steady_derivative": float(np.max(np.abs(model.base[problem.F]), initial=0.0)) if not point.transient else 0.0,
        "sensitivity_condition_number": parts.pop("condition"),
        "rate_condition_number": parts.pop("rate_condition"),
    }
    return parts


def _solved_on(solver, time_value):
    """A solver that has gone on from the restored operating point to ``time_value``, as the run did."""
    run = type(solver)(solver.network)
    run.console = solver.console
    try:
        run.solve(
            dt=time_value - float(solver.network.time.value), t_final=time_value, history="tracked",
            ignore_balances=solver._ignore_balances, adaptive=solver._run_metadata.get("adaptive"),
        )
    except Exception as error:
        raise LinearizationError(f"The run could not be solved again up to t={time_value:g}: {error}") from error
    if run._linearization_issue:
        raise LinearizationError(f"Cannot linearize a switching event at t={time_value:g}: {run._linearization_issue}")
    return run


def _linearize_many(solver, inputs, outputs, filename, times, verbose=False):
    """Linearize several saved transient operating points."""
    from .results import save_linearizations

    current = solver._linearization_source
    if current is None:
        raise LinearizationError("A successful transient solve is required.")
    try:
        current.validate()
    except ValueError as error:
        raise LinearizationError(str(error)) from error

    requested = tuple(float(t) for t in times)
    if not requested or len(set(requested)) != len(requested) or not np.isfinite(requested).all():
        raise LinearizationError("times must contain distinct, finite operating-point times.")

    accepted = sorted(solver.history.records.operating_points)
    if not accepted:
        raise LinearizationError("No accepted operating-point checkpoints are available.")
    checkpoints = {}
    for time_value in requested:
        position = bisect_left(accepted, time_value)
        closest = min(accepted[max(0, position - 1):position + 1], key=lambda t: abs(t - time_value))
        position = bisect_left(accepted, closest)
        distances = [accepted[i + 1] - accepted[i] for i in (position - 1, position) if 0 <= i < len(accepted) - 1]
        tolerance = min([1e-9 * max(1.0, abs(time_value))] + [0.25 * distance for distance in distances])
        between = abs(closest - time_value) > tolerance
        if between:
            if not accepted[0] < time_value < accepted[-1]:
                kept = (f"The run was kept from t={accepted[0]:.12g} to t={accepted[-1]:.12g}." if len(accepted) > 1
                        else f'Only t={accepted[0]:.12g} was kept. Solve with history="full" for earlier times.')
                raise LinearizationError(f"There is no operating point at t={time_value:g}. {kept}")
            closest = accepted[bisect_left(accepted, time_value) - 1]
        checkpoint, issue = solver.history.records.operating_points[closest]
        if issue and not between:
            raise LinearizationError(f"Cannot linearize a switching event at t={time_value:g}: {issue}")
        checkpoints[time_value] = checkpoint, between

    results = {}
    try:
        for time_value, (checkpoint, between) in checkpoints.items():
            checkpoint.restore()
            solver._linearization_source = checkpoint
            solver._linearization_issue = None
            results[time_value] = linearize(
                _solved_on(solver, time_value) if between else solver,
                inputs=inputs,
                outputs=outputs,
                verbose=verbose,
            )
        if filename is not None:
            save_linearizations(results, filename, solver.network.name)
        return results
    finally:
        current.restore()
        solver._linearization_source = current
        solver._linearization_issue = solver.history.records.operating_points.get(current.time, (None, None))[1]
