"""Fixed-time consistency equations for transient operating points."""

from __future__ import annotations

import math
import time

import numpy as np
from scipy.optimize import least_squares

from fullflow.Exceptions import FullFlowError, TransientStepError
from fullflow.Solvers.equation_scaling import EquationScaling
from fullflow.Solvers.jacobian import JacobianStructure
from fullflow.Solvers.nonlinear import HAS_LEAST_SQUARES_CALLBACK, NumericalJacobian, residual_converged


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

    @staticmethod
    def references(cache):
        return tuple(None if item.force_steady else float(item.state.value)
                     for item in cache.transient_items)

    def solve(self, cache, t, settings, state_settings, references):
        started = time.perf_counter()
        try:
            self._solve_at_time(cache, t, settings, state_settings, references)
        finally:
            self.reconciliation_seconds += time.perf_counter() - started

    def _solve_at_time(self, cache, t, settings, state_settings, references):
        """Resolve a mode change while preserving integrated quantities."""
        if not cache.is_current():
            raise TransientStepError('Consistency solve changed the network equation structure.')
        if any(value is not None and not np.isfinite(value) for value in references):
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
        labels = [labels[i] for i in indices] + labels[len(cache.transient_items):]
        mask = np.asarray([cache.transient_items[i].force_steady for i in indices]
                          + [True] * (len(labels) - len(indices)), dtype=bool)
        cache.set_transient_context(dt=0.0)

        def residual(values):
            self.reconciliation_residual_calls += 1
            for state, value in fixed_values:
                state.value = value
            for state, value in zip(variables, values):
                state.value = float(value)
            cache.apply_sequence_commands(t)
            self.solver.evaluator.run(
                max_passes=state_settings.max_passes,
                tolerance=state_settings.tolerance, cache=cache,
            )
            r = cache.collect_consistency_residuals(references, indices)
            if not cache.is_current() or len(r) != len(labels):
                raise TransientStepError('Consistency solve changed the equation structure.')
            if self.progress is not None:
                self.progress(self.reconciliation_residual_calls, t, r)
            return r

        current = np.asarray([float(s.value) for s in variables])
        remaining = residual(current)
        if not np.all(np.isfinite(remaining)):
            raise TransientStepError(f'Nonfinite consistency residual during consistency solve t={t:.9g}.')
        scales = EquationScaling(mask)
        if variables and np.max(np.abs(remaining), initial=0.0) > settings.rtol:
            lower = np.asarray([float(s.lower_bound) for s in variables])
            upper = np.asarray([float(s.upper_bound) for s in variables])
            self.reconciliation_scale_jacobian_builds += 1
            # Learned sparsity is reusable only for the same equation layout.
            key = (cache.version, tuple(id(state) for state in variables),
                   tuple(labels), settings.jacobian_method)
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
                if HAS_LEAST_SQUARES_CALLBACK and settings.solver_method != 'lm':
                    options['callback'] = accepted_iteration
                self.reconciliation_scipy_solves += 1
                before_builds = structure.colored_builds
                before_rejections = structure.rejections
                sol = least_squares(
                    scaled_residual, np.zeros_like(current),
                    jac=jacobian,
                    method=settings.solver_method, **bounds, **options,
                    x_scale='jac', ftol=1e-12, xtol=1e-12, gtol=1e-12, max_nfev=100,
                )
                self.colored_builds += structure.colored_builds - before_builds
                self.colored_rejections += structure.rejections - before_rejections
                first_jac = None
                self.reconciliation_reported_jacobian_builds += int(sol.njev or 0)
                current = current + scale*sol.x
                remaining = residual(current)
        error = np.max(np.abs(scales.residual(remaining)), initial=0.0)
        if not np.isfinite(error) or error > settings.rtol:
            detail = ', '.join(f'{name}={value:.4g}' for name, value in
                               sorted(zip(labels, remaining), key=lambda p: -abs(p[1]))[:5])
            raise TransientStepError(
                f'Consistency equations did not converge at t={t:.9g}: '
                f'max residual={error:.3e}; {detail}'
            )
        for item, reference in zip(cache.transient_items, references):
            if reference is None:
                continue
            value = float(item.state.value)
            tolerance = 0.0 if id(item.variable) in fixed else settings.rtol * max(abs(reference), 1.0)
            if not math.isfinite(value) or abs(value-reference) > tolerance:
                raise TransientStepError(f'Consistency solve did not preserve {item.state_label}.')
        self.max_residual = float(np.max(np.abs(remaining), initial=0.0))
        self.max_scaled_residual = float(error)
        # The right limit replaces the accepted point; it is not another step.
        cache.replace_previous_values()
        for component in cache.component_list:
            for entry in getattr(component, '_command_entries', ()):
                entry.commit()
        self.solver.step_solver.discard_trial()
        self.solver.step_solver.invalidate_equation_scales()

