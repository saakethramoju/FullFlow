"""Fixed-time consistency equations for transient operating points."""

from __future__ import annotations

import math
import time

import numpy as np

from fullflow.Engine.runtime import checked_this_solve, engine_enabled, resume, suspend
from fullflow.Engine.scipy_parts import is_sparse, optimize
from fullflow.Exceptions import FullFlowError, SensorDataStop, TransientStepError
from fullflow.Solvers.equation_scaling import EquationScaling
from fullflow.Solvers.jacobian import JacobianStructure
from fullflow.Solvers.nonlinear import NumericalJacobian, least_squares_has_callback, residual_converged
from . import carried


# The most unknowns whose step ``_set_by_rows`` splits.
_LARGEST_SPLIT = 400


def _set_by_rows(move, matrix):
    """``move`` without its part along which the rows do not change, or None where it has none.

    Where the rows at an instant do not set a combination of the unknowns, as where only the
    rates of quantities whose values are held set it, their matrix is singular but for rounding.
    A least-squares step then goes along that combination as far as its region of trust lets
    it, and stops at one of many answers. The unknowns keep their values along it.
    """
    if len(getattr(matrix, "shape", ())) != 2 or matrix.shape[1] > _LARGEST_SPLIT:
        # The split costs the cube of the unknowns: a large model keeps the step as it is.
        return None
    if is_sparse(matrix):
        matrix = matrix.toarray()
    if not isinstance(matrix, np.ndarray) or not matrix.size or not np.all(np.isfinite(matrix)):
        return None
    # The columns as least squares scales them, so that a size of an unknown does not count.
    sizes = np.linalg.norm(matrix, axis=0)
    sizes[sizes == 0.0] = 1.0
    try:
        _, values, directions = np.linalg.svd(matrix / sizes)
    except np.linalg.LinAlgError:
        return None
    # The rank to working precision.
    rank = int(np.sum(values > np.finfo(float).eps * max(matrix.shape) * values[0])) if values[0] > 0.0 else 0
    free = directions[rank:]
    if not len(free):
        return None
    scaled = move * sizes
    return (scaled - free.T @ (free @ scaled)) / sizes


class _Formulas:
    """Values of formula States that compiled code keeps in slots."""


class ConsistencySolver:
    def __init__(self, solver):
        self.solver = solver
        self.reconciliation_residual_calls = 0
        self.reconciliation_scipy_solves = 0
        self.reconciliation_reported_jacobian_builds = 0
        self.reconciliation_scale_jacobian_builds = 0
        self.reconciliation_seconds = 0.0
        self.colored_builds = 0
        self.colored_rejections = 0
        self.progress = None
        self.max_residual = 0.0
        self.max_scaled_residual = 0.0
        self.engine_solves = 0
        self._held_point = None
        self.compiled_rows = 0
        self._formula_values = None
        # The balance equations with an unknown of their own at the last solve, and for each the
        # value that unknown keeps there (NaN where it moves); see ``carried``.
        self._found = ()
        self._kept = np.zeros(0)
        self._entry = None
        self._asking = {}
        self._valid = None
        # What was kept before a later solve of the instant let some of it go, and whether the
        # solves that follow keep what was kept without asking; see ``Transient._initialize_rates``.
        self.let_go = None
        self.firm = False

    @staticmethod
    def references(cache):
        return tuple(None if item.force_steady else float(item.state.value) if item.size is None
                     else np.array(item.state.value, dtype=float) for item in cache.transient_items)

    def solve(self, cache, t, settings, state_settings, references, again=False):
        """Make the network consistent at ``t``; ``again`` when this instant was solved just before.

        A solve of an instant asks which unknowns keep their values there; the solves that
        follow at the same instant, with other rates, keep the same ones where their equations
        still read a rate.
        """
        started = time.perf_counter()
        try:
            try:
                self._solve_at_time(cache, t, settings, state_settings, references, again)
            except TransientStepError:
                entry = self._entry
                if entry is None:
                    raise
                # The equations cannot be met with those unknowns kept where they were: they
                # move, as every unknown did before.
                resume(cache)
                for state, value in entry:
                    state.value = value
                self._kept = np.full(len(self._found), np.nan)
                self._solve_at_time(cache, t, settings, state_settings, references, True)
        finally:
            resume(cache)
            self.reconciliation_seconds += time.perf_counter() - started

    def _keeps(self):
        return bool(len(self._kept)) and bool(np.any(self._kept == self._kept))

    def _keep_matrix(self, matrix):
        """The derivatives of the rows that say an unknown keeps its value."""
        if not self._keeps():
            return matrix
        if is_sparse(matrix):
            matrix = matrix.tolil()
            return carried.keep_matrix(matrix, self._found, self._kept).tocsc()
        return carried.keep_matrix(matrix, self._found, self._kept)

    def _engine_solve(self, cache, residual, current, remaining, mask, indices, variables,
                      settings, state_settings, references):
        """Newton on the consistency rows with colored Jacobians; None leaves the solve to SciPy.

        A failed solve is retraced at the points it reached and retried when the
        schedule missed a dependency; a converged point must pass ``verify_evaluation``.
        """
        from fullflow.Engine.newton import JacobianModel, NewtonFailure, newton_solve
        from fullflow.Engine.runtime import (
            ScheduleChanged, evaluation_program, retrace, verify_evaluation,
        )

        n, m = len(current), len(remaining)
        lower = np.asarray([float(s.lower_bound) for s in variables])
        upper = np.asarray([float(s.upper_bound) for s in variables])
        attempts = 3
        for attempt in range(attempts):
            points = []
            held = None

            real = [True]

            def traced(values):
                result = None if held is None else held(values)
                if result is None:
                    result = residual(values)
                    # Rows that stand in for a point the network cannot be evaluated at are not its rows.
                    last = self._valid[0] if self._valid is not None else values
                    real[0] = last is not None and np.array_equal(last, values)
                    full = cache.iteration_value_array()
                else:
                    real[0] = True
                    self.reconciliation_residual_calls += 1
                    full = self._held_point
                if len(points) < 2:
                    points.append(full)
                else:
                    points[1] = full
                return result

            try:
                program = evaluation_program(cache, state_settings.max_passes, state_settings.tolerance)
                held = self._compiled_rows(cache, program, references, indices, variables, current,
                                           residual(current) if attempt else remaining)
                colored = self._colored(cache, program, indices, variables, n, m)
                last = [None]

                def rows(values):
                    found = traced(values)
                    return found if real[0] else None

                def model_getter(x, r, force):
                    matrix = self._keep_matrix(colored.build(rows, x, r, lower, upper))
                    # Row scales are fitted once so the merit function stays fixed.
                    row_scale = None if last[0] is None else last[0].row_scale
                    model = JacobianModel.from_jacobian(matrix, x, mask, 0.0, None, row_scale)
                    last[0] = model
                    return model, True

                start = traced(current) if attempt else remaining
                x, r, _, _ = newton_solve(
                    traced, current, model_getter=model_getter, rtol=settings.rtol,
                    lower=lower, upper=upper, r_start=start, max_iterations=20,
                    rebuild_cost=len(colored.colors),
                )
                # The accepted point is evaluated in Python, which sets every State.
                held = None
                r = traced(x)
                verify_evaluation(cache)
            except ScheduleChanged:
                continue
            except NewtonFailure:
                if attempt + 1 < attempts and retrace(cache, points):
                    continue
                return None
            except (FullFlowError, ValueError, FloatingPointError, OverflowError,
                    np.linalg.LinAlgError):
                return None
            break
        else:
            return None
        self.engine_solves += 1
        return x, r, EquationScaling(np.ones(m, dtype=bool), last[0].row_scale)

    def _colored(self, cache, program, indices, variables, n, m):
        """The colored Jacobian of the consistency rows, kept while the layout holds."""
        from fullflow.Engine.newton import ColoredJacobian
        from fullflow.Engine.structure import jacobian_structure

        # Kept with the network's runtime data, so later solves reuse it.
        key = (cache.version, program, tuple(id(s) for s in variables), tuple(indices), m)
        saved = cache.__dict__.get("_consistency_colored")
        if (saved is None or saved[0] != key) and cache.wide is not None:
            saved = cache._consistency_colored = (key, ColoredJacobian(None, n, m))
        if saved is None or saved[0] != key:
            item_count = len(cache.transient_items)
            full_rows = item_count + m - len(indices)
            snapshot = cache.snapshot_mutable_states()
            try:
                pattern = jacobian_structure(cache, program, full_rows)
            finally:
                cache.restore_mutable_states(snapshot)
            if pattern is not None:
                position = {id(state): j for j, state in enumerate(cache.iteration_variables)}
                rows = list(indices) + list(range(item_count, full_rows))
                columns = [position[id(state)] for state in variables]
                pattern = pattern[np.ix_(rows, columns)]
            saved = cache._consistency_colored = (key, ColoredJacobian(pattern, n, m))
        return saved[1]

    def _buffer_solve(self, cache, t, settings, state_settings, references, fixed_values,
                      variables, indices, mask, rows):
        """The whole solve in the compiled buffers, or None; the States hold the result.

        Used once the compiled rows have matched Python's. Like a plain step, the
        point is then confirmed by the compiled code's assumptions, not by a
        Python evaluation. None leaves the States for the Python solve to set.
        """
        from fullflow.Engine import runtime
        from fullflow.Engine.newton import JacobianModel, NewtonFailure, newton_solve

        if (not variables or not runtime.compiling()
                or cache.__dict__.get("_engine_suspended")):
            return None
        entry = cache.__dict__.get("_compiled_transient")
        compiled = entry[1] if entry is not None else None
        if (compiled is None or not compiled.consistency_compared
                or compiled.consistency_rows != rows or compiled.consistency_indices != tuple(indices)
                or entry[0] is not runtime.evaluation_program(
                    cache, state_settings.max_passes, state_settings.tolerance)):
            return None
        place = {id(state): j for j, state in enumerate(compiled.unknowns)}
        if any(id(state) not in place for state in variables):
            return None
        for state, value in fixed_values:
            state.value = value
        cache.apply_sequence_commands(t)
        compiled.consistency_inputs.references[:] = [
            np.nan if value is None else value for value in references]
        formulas = self._formula_entry(cache, compiled)
        # Every assumption is checked once per solve, as for a step.
        if not compiled.load(0.0, every=not checked_this_solve(cache, compiled)):
            return None
        cache._checked_compiled = compiled
        base = np.asarray([float(state.value) for state in compiled.unknowns])
        columns = np.asarray([place[id(state)] for state in variables], dtype=int)

        def held(values):
            x = base.copy()
            x[columns] = values
            found = compiled.held_residual(x)
            if found is None:
                raise NewtonFailure("a point needs Python")
            carried.keep(found, values, self._found, self._kept)
            self.reconciliation_residual_calls += 1
            if self.progress is not None:
                self.progress(self.reconciliation_residual_calls, t, found)
            return found

        current = base[columns]
        try:
            remaining = held(current)
            if not np.all(np.isfinite(remaining)):
                return None
            scales = EquationScaling(mask)
            if np.max(np.abs(remaining), initial=0.0) > settings.rtol:
                program = entry[0]
                colored = self._colored(cache, program, indices, variables, len(current), rows)
                lower = np.asarray([float(s.lower_bound) for s in variables])
                upper = np.asarray([float(s.upper_bound) for s in variables])
                last = [None]

                def model_getter(x, r, force):
                    matrix = self._keep_matrix(colored.build(held, x, r, lower, upper))
                    row_scale = None if last[0] is None else last[0].row_scale
                    model = JacobianModel.from_jacobian(matrix, x, mask, 0.0, None, row_scale)
                    last[0] = model
                    return model, True

                current, _, _, _ = newton_solve(
                    held, current, model_getter=model_getter, rtol=settings.rtol,
                    lower=lower, upper=upper, r_start=remaining, max_iterations=20,
                    rebuild_cost=len(colored.colors),
                )
                # Leave the buffers at the solution, not the last trial point.
                remaining = held(current)
                scales = EquationScaling(np.ones(rows, dtype=bool), last[0].row_scale)
        except (NewtonFailure, FullFlowError, ValueError, FloatingPointError, OverflowError,
                np.linalg.LinAlgError):
            return None
        if not compiled.store():
            return None
        cache._schedule_proven = True
        runtime.verify_evaluation(cache)
        self._formula_values = self._formulas_now(cache, compiled)
        self.engine_solves += 1
        self.compiled_rows += 1
        return current, remaining, scales

    def _formula_entry(self, cache, compiled):
        """An entry giving the formula States with a history from the buffers, or None.

        Made once for the program, at the first solve that needs it; it can add
        slots to the buffers.
        """
        refs = cache._history_state_refs
        key = tuple(map(id, refs))
        saved = compiled.formula_entry
        if saved is not None and saved[0] == key:
            return saved[1]
        from fullflow.Engine.compiler import drivers
        from fullflow.Engine.compiler.layout import CompileFailure
        from fullflow.Solvers.state_copy import output_owners
        from fullflow.System.State import State

        states, kinds = [], []
        for state in cache._history_state_refs:
            if type(state) is not State or state._expr is None or id(state) in output_owners(cache):
                continue
            try:
                value = state.value
            except Exception:
                continue
            kind = type(value)
            if kind is float or kind is np.float64 or (
                    kind is np.ndarray and value.dtype == np.float64 and value.size):
                states.append(state)
                kinds.append((kind, np.shape(value)))
        found = None
        if states:
            holder = _Formulas()
            for index, state in enumerate(states):
                value = state.value
                setattr(holder, f"value_{index}",
                        value.copy() if type(value) is np.ndarray else float(value))
            try:
                entry = compiled.entry(drivers.record_values, [holder, states])
            except CompileFailure:
                entry = None
            if entry is not None:
                slots = [compiled.layout.find(holder, f"value_{index}") for index in range(len(states))]
                found = (entry, states, slots, kinds, compiled.entry_contexts[-1])
        compiled.formula_entry = (key, found)
        return found

    def _formulas_now(self, cache, compiled):
        """{id(state): value} for the formula States with a history, from the buffers."""
        saved = compiled.formula_entry
        found = saved[1] if saved is not None else None
        if found is None:
            return None
        entry, states, slots, kinds, context = found
        every = cache.__dict__.get("_entries_checked") is not compiled
        if not context.guards_hold(every) or not compiled.call_entry(entry):
            return None
        values = compiled.buffers["values"]
        found = {}
        for state, slot, (kind, shape) in zip(states, slots, kinds):
            if slot.size != max(1, int(np.prod(shape))):
                return None
            if kind is np.ndarray:
                found[id(state)] = values[slot.offset:slot.offset + slot.size].reshape(shape).copy()
            else:
                found[id(state)] = kind(values[slot.offset])
        return found

    def _compiled_rows(self, cache, program, references, indices, variables, current, remaining):
        """Consistency rows from the compiled code, or None when Python evaluates them.

        The States must hold the point ``current``, just evaluated in Python
        with the result ``remaining``; the compiled rows must agree there.
        """
        from fullflow.Engine import runtime

        if not runtime.compiling() or cache.__dict__.get("_engine_suspended"):
            return None
        from fullflow.Engine.compiler import jit

        if not jit.available():
            return None
        # Only code the steps have built: before the first step some inputs have no value yet.
        entry = cache.__dict__.get("_compiled_transient")
        compiled = entry[1] if entry is not None and entry[0] is program else None
        if (compiled is None or compiled.consistency_rows != len(remaining)
                or compiled.consistency_indices != tuple(indices)):
            return None
        compiled.consistency_inputs.references[:] = [
            np.nan if value is None else value for value in references]
        checked = checked_this_solve(cache, compiled)
        if not compiled.load(0.0, every=not checked):
            return None
        place = {id(state): j for j, state in enumerate(compiled.unknowns)}
        if any(id(state) not in place for state in variables):
            return None
        base = np.asarray([float(state.value) for state in compiled.unknowns])
        columns = np.asarray([place[id(state)] for state in variables], dtype=int)

        def held(values):
            x = base.copy()
            x[columns] = values
            rows = compiled.held_residual(x)
            if rows is not None:
                self._held_point = x
                carried.keep(rows, values, self._found, self._kept)
            return rows

        rows = held(current)
        if rows is None:
            return None
        scale = max(1.0, float(np.max(np.abs(remaining), initial=0.0)))
        if not np.max(np.abs(rows - remaining), initial=0.0) <= 1e-10 * scale:
            return None
        # The steps never run these rows: they are compared with Python once.
        compiled.consistency_compared = True
        self.compiled_rows += 1
        return held

    def _asked(self, found, variables, residual, valid, held=None):
        """For each equation of ``found`` the value its unknown keeps at the point the network holds.

        NaN where the unknown moves; see ``carried``, which also says what ``held`` is. The
        network is left at the point.
        """
        kept = np.full(len(found), np.nan)
        if not len(found):
            return kept
        from fullflow.Solvers import rates

        context = rates.context_for(self.solver.network)
        if context is None or not context.nominal_dt or not (context.nodes or rates._nodes):
            return kept
        current = np.asarray([float(state.value) for state in variables])
        # The equations bind the derivatives they read.
        rows = residual(current)
        chains = [(id(node), chain[0], chain[1]) for node in context.nodes
                  for chain in (context._chain(node),) if chain is not None]
        if not chains or not np.all(np.isfinite(rows)):
            return kept
        saved = context.known
        # The look-ahead steps of ``RateContext._probe_order``.
        spans = [(context.nominal_dt * (rates.PROBE_FRACTION if order == 1 else 1.0)) ** order
                 for _, _, order in chains]

        def evaluate(x):
            found_rows = residual(x)
            # A point the network cannot be evaluated at gives rows that say nothing.
            return found_rows if valid[0] is not None and np.array_equal(valid[0], x) else None

        def bases():
            return np.concatenate([np.ravel(np.asarray(rates._numeric(rates._current(base)), dtype=float))
                                   for _, base, _ in chains])

        def shift(changes):
            if changes is None:
                context.known = saved
                return
            known = dict(saved)
            place = 0
            for index, (key, base, _) in enumerate(chains):
                rate = saved.get(key)
                if rate is None:
                    rate = rates._zero_like(rates._current(base))
                size = int(np.size(rate))
                if changes is True:
                    known[key] = rate + carried.BUMP * (np.abs(rate) + 1.0)
                elif np.ndim(rate):
                    known[key] = rate + changes[place:place + size].reshape(np.shape(rate)) / spans[index]
                else:
                    known[key] = rate + float(changes[place]) / spans[index]
                place += size
            context.known = known

        upper = np.asarray([float(state.upper_bound) for state in variables])
        try:
            kept = carried.kept_values(found, current, rows, evaluate, bases, shift, upper, self._asking, held)
        except SensorDataStop:
            raise
        except Exception:
            kept = np.full(len(found), np.nan)
        finally:
            context.known = saved
        residual(current)
        return kept

    def _solve_at_time(self, cache, t, settings, state_settings, references, again=False):
        """Resolve a mode change while preserving integrated quantities."""
        if not cache.is_current():
            raise TransientStepError('Consistency solve changed the network equation structure.')
        if any(value is not None and not np.all(np.isfinite(value)) for value in references):
            raise TransientStepError("Integrated reference values must be finite.")
        fixed = {id(item.variable): references[i] for i, item in enumerate(cache.transient_items)
                 if not item.force_steady and item.variable is item.state}
        # Integrated states are held at their accepted values while algebraic
        # unknowns adjust to the new command at the same physical time.
        fixed_values = tuple((state, fixed[id(state)]) for state in cache.iteration_variables if id(state) in fixed)
        variables = tuple(state for state in cache.iteration_variables if id(state) not in fixed)
        indices = tuple(i for i, item in enumerate(cache.transient_items)
                        if id(item.variable) not in fixed or item.force_steady)
        labels = cache.collect_residual_labels()
        if cache.wide is not None:
            # A State that holds an array is held whole: none of its rows is chosen here.
            starts = np.cumsum([0] + [1 if item.size is None else item.size for item in cache.transient_items])
            labels = [labels[starts[i]] for i in indices] + labels[cache.transient_rows:]
        else:
            labels = [labels[i] for i in indices] + labels[len(cache.transient_items):]
        mask = np.asarray([cache.transient_items[i].force_steady for i in indices]
                          + [True] * (len(labels) - len(indices)), dtype=bool)
        cache.set_transient_context(dt=0.0)

        valid = [None, None]

        def residual(values):
            self.reconciliation_residual_calls += 1
            for state, value in fixed_values:
                state.value = value
            for state, value in zip(variables, values):
                state.value = float(value)
            cache.apply_sequence_commands(t)
            try:
                self.solver.evaluator.run(
                    max_passes=state_settings.max_passes,
                    tolerance=state_settings.tolerance, cache=cache,
                )
                r = cache.collect_consistency_residuals(references, indices)
            except SensorDataStop:
                raise
            except Exception:
                # A trial point the network cannot be evaluated at, as in a step: rows that
                # send the solver back toward the last point it could evaluate.
                from fullflow.Solvers.transient.operations import invalid_trial_residual

                penalty = invalid_trial_residual(values, valid[0], valid[1])
                if penalty is None or len(penalty) != len(labels):
                    raise
                return penalty
            if not cache.is_current() or len(r) != len(labels):
                changed = "changed" if not cache.is_current() else "do not give the rows that were counted"
                problem = TransientStepError(f"The equations at time {t:.9g} {changed}.")
                problem._attempt = (cache, dict(time=t, dt=0.))
                raise problem
            valid[0], valid[1] = np.array(values, dtype=float), np.array(r, dtype=float)
            if self.progress is not None:
                self.progress(self.reconciliation_residual_calls, t, r)
            return r

        # Unknowns that keep their values here, and the rows that say so; see ``carried``.
        found, count = carried.pairs(cache, variables, indices) if variables else ((), 0)
        if count != len(labels):
            found = ()
        if again and found == self._found and len(self._kept) == len(found):
            kept = self._kept
            if self._keeps() and not self.firm:
                kept = self._asked(found, variables, residual, valid, kept)
                if np.any((self._kept == self._kept) & (kept != kept)):
                    self.let_go = self._kept
        else:
            kept = self._asked(found, variables, residual, valid)
        self._found, self._kept, self._entry = found, kept, None
        self._valid = valid
        if self._keeps():
            self._entry = tuple((state, float(state.value)) for state in variables)
            plain = residual

            def residual(values):
                return carried.keep(plain(values), values, found, kept)

        solved = None
        if engine_enabled():
            solved = self._buffer_solve(cache, t, settings, state_settings, references, fixed_values,
                                        variables, indices, mask, len(labels))
        if solved is not None:
            current, remaining, scales = solved
            solved = True
        else:
            current = np.asarray([float(s.value) for s in variables])
            remaining = residual(current)
            if not np.all(np.isfinite(remaining)):
                from fullflow.Solvers.check import unfinished_rows

                rows = unfinished_rows(labels, remaining, "")
                raise TransientStepError(
                    f'Nonfinite consistency residual during consistency solve t={t:.9g}.'
                    + ("" if rows is None else f" {rows}"))
            scales = EquationScaling(mask)
        if (solved is None and variables and engine_enabled()
                and np.max(np.abs(remaining), initial=0.0) > settings.rtol):
            solved = self._engine_solve(cache, residual, current, remaining, mask,
                                        indices, variables, settings, state_settings, references)
            if solved is None:
                suspend(cache)
                remaining = residual(current)
            else:
                current, remaining, scales = solved
        if (variables and solved is None
                and np.max(np.abs(remaining), initial=0.0) > settings.rtol):
            lower = np.asarray([float(s.lower_bound) for s in variables])
            upper = np.asarray([float(s.upper_bound) for s in variables])
            self.reconciliation_scale_jacobian_builds += 1
            # Learned sparsity is reusable only for the same equation layout.
            key = (cache.version, tuple(id(state) for state in variables),
                   tuple(labels), settings.jacobian_method, tuple(np.flatnonzero(kept == kept)))
            saved = self.solver._consistency_structure
            if saved is None or saved[0] != key:
                saved = self.solver._consistency_structure = (key, JacobianStructure())
            structure = saved[1]
            unbounded = not np.any(np.isfinite(lower) | np.isfinite(upper))
            first_jac = None
            scale = np.maximum(np.abs(current), 1.0)
            if unbounded and structure.groups:
                eps = np.finfo(float).eps ** (1.0 / (3 if settings.jacobian_method == '3-point' else 2))
                before = structure.rejections
                try:
                    matrix = structure.build(
                        np.zeros_like(current), remaining,
                        lambda correction: residual(current + scale * correction),
                        eps, settings.jacobian_method,
                    )
                except (FullFlowError, ValueError, FloatingPointError, OverflowError):
                    structure.groups = ()
                    structure.rejections += 1
                    matrix = None
                    remaining = residual(current)
                self.colored_rejections += structure.rejections - before
                if matrix is not None and np.all(np.isfinite(matrix)):
                    scales.fit(matrix)
                    # The colored matrix uses correction coordinates; convert to
                    # derivatives with respect to the physical unknowns.
                    first_jac = matrix / scale[None, :]
                    self.colored_builds += 1
            if first_jac is None:
                first_jac = scales.initialize(
                    residual, current, settings.jacobian_method,
                    bounds=(lower, upper) if settings.solver_method != 'lm' else None,
                )
                if unbounded and first_jac.size and np.all(np.isfinite(first_jac)):
                    structure.observe(first_jac * scale[None, :])
            remaining = residual(current)
            for _ in range(3):
                if np.max(np.abs(scales.residual(remaining)), initial=0.0) <= settings.rtol:
                    break
                scale = np.maximum(np.abs(current), 1.0)
                bounds = {} if settings.solver_method == 'lm' else {
                    'bounds': ((lower-current)/scale, (upper-current)/scale),
                }
                def scaled_residual(correction):
                    return scales.residual(residual(current + scale * correction))

                initial = (first_jac * scale[None, :] / scales.scales[:, None]
                           if first_jac is not None and np.all(np.isfinite(first_jac)) else None)
                jacobian = NumericalJacobian(
                    scaled_residual, settings.jacobian_method, bounds.get('bounds'),
                    structure=structure, x0=np.zeros_like(current), first=initial,
                )

                def accepted_iteration(intermediate_result):
                    if residual_converged(intermediate_result.fun, settings.rtol):
                        raise StopIteration

                options = {}
                if least_squares_has_callback() and settings.solver_method != 'lm':
                    options['callback'] = accepted_iteration
                self.reconciliation_scipy_solves += 1
                before_builds = structure.colored_builds
                before_rejections = structure.rejections
                sol = optimize.least_squares(
                    scaled_residual, np.zeros_like(current),
                    jac=jacobian,
                    method=settings.solver_method, **bounds, **options,
                    x_scale='jac', ftol=1e-12, xtol=1e-12, gtol=1e-12, max_nfev=100,
                )
                self.colored_builds += structure.colored_builds - before_builds
                self.colored_rejections += structure.rejections - before_rejections
                first_jac = None
                self.reconciliation_reported_jacobian_builds += int(sol.njev or 0)
                move = sol.x
                set_only = _set_by_rows(sol.x, sol.jac)
                if (set_only is not None and np.all(current + scale*set_only >= lower)
                        and np.all(current + scale*set_only <= upper)):
                    there = scaled_residual(set_only)
                    if np.max(np.abs(there), initial=0.0) <= max(np.max(np.abs(sol.fun), initial=0.0), settings.rtol):
                        move = set_only
                current = current + scale*move
                remaining = residual(current)
        error = np.max(np.abs(scales.residual(remaining)), initial=0.0)
        if not np.isfinite(error) or error > settings.rtol:
            problem = TransientStepError(f"The conditions at time {t:.9g} could not be met.")
            problem._attempt = (cache, dict(
                point=list(zip(variables, current)), residual=remaining, time=t, dt=0.,
                references=references,
            ))
            raise problem
        for item, reference in zip(cache.transient_items, references):
            if reference is None:
                continue
            if item.size is not None:
                value = np.asarray(item.state.value, dtype=float)
                tolerance = 0.0 if id(item.variable) in fixed else settings.rtol * np.maximum(np.abs(reference), 1.0)
                if not np.all(np.isfinite(value)) or np.any(np.abs(value - reference) > tolerance):
                    raise TransientStepError(f'Consistency solve did not preserve {item.state_label}.')
                continue
            value = float(item.state.value)
            tolerance = 0.0 if id(item.variable) in fixed else settings.rtol * max(abs(reference), 1.0)
            if not math.isfinite(value) or abs(value-reference) > tolerance:
                raise TransientStepError(f'Consistency solve did not preserve {item.state_label}.')
        self.max_residual = float(np.max(np.abs(remaining), initial=0.0))
        self.max_scaled_residual = float(error)
        # The right limit replaces the accepted point; it is not another step.
        formulas, self._formula_values = self._formula_values, None
        cache.replace_previous_values(formulas)
        for component in cache.component_list:
            for entry in getattr(component, '_command_entries', ()):
                entry.commit()
        self.solver.step_solver.discard_trial()
        self.solver.step_solver.invalidate_equation_scales()

