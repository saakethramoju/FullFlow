"""Engine selection and per-cache program management."""

from __future__ import annotations


import numpy as np

from fullflow.Solvers.equations import _is_unassigned_state_error


# Compiled single-pass evaluation with Newton on the compiled residual. When
# False, every solve uses the general solver with component settling (the
# fallback path), which tests use as a reference.
COMPILED = True


def engine_enabled() -> bool:
    return COMPILED


def evaluation_program(cache, max_passes: int, tolerance: float):
    """Return the compiled evaluation for the cache's current structure."""
    from .program import EvaluationProgram

    callables = cache.evaluate_state_callables
    unknowns = cache.iteration_variables
    key = (cache.version, tuple(map(id, callables)), tuple(map(id, unknowns)), max_passes, tolerance)
    entry = cache.__dict__.get("_engine_evaluation")
    if entry is not None and entry[0] == key:
        return entry[1]
    components = tuple(call.__self__ for call in callables)
    snapshot = cache.snapshot_iteration_variables()
    program = EvaluationProgram(
        components, unknowns, max_passes=max_passes, tolerance=tolerance,
        restore=lambda: cache.restore_iteration_variables(snapshot),
    )
    cache.restore_iteration_variables(snapshot)
    cache._engine_evaluation = (key, program)
    return program


def suspend(cache) -> None:
    """Evaluate with component settling until ``resume``; used by general-solver fallbacks."""
    settle_states(cache)
    disarm_native_residual(cache)
    cache._engine_suspended = True


def resume(cache) -> None:
    cache.__dict__.pop("_engine_suspended", None)


def run_evaluation(cache, max_passes: int, tolerance: float) -> bool:
    """Single-pass evaluation; False when the caller must run component settling instead."""
    if cache.__dict__.get("_engine_suspended"):
        return False
    try:
        program = evaluation_program(cache, max_passes, tolerance)
        program.run_current()
    except Exception as error:
        if _is_unassigned_state_error(error):
            cache.__dict__.pop("_engine_evaluation", None)
            return False
        raise
    return True


def transient_rows(cache, dt):
    """Transient residual rows at the current State values, native when available."""
    entry = cache.__dict__.get("_engine_evaluation")
    if entry is not None and engine_enabled() and not cache.__dict__.get("_engine_suspended"):
        program = entry[1]
        kernel = program.__dict__.get("rows_kernel", False)
        if kernel is False:
            kernel = None
            from . import native
            if native.available() and program.native_blocks:
                from .native_rows import NativeRows
                kernel = NativeRows(cache)
            program.rows_kernel = kernel
        if kernel is not None:
            rows = kernel(dt)
            if rows is not None:
                return rows
    return cache.collect_residuals(dt)


def native_residual(cache, x, context):
    """Fused native rows at ``x`` for the armed trial ``context``, or None."""
    entry = cache.__dict__.get("_engine_evaluation")
    if entry is None or cache.__dict__.get("_engine_suspended"):
        return None
    fused = entry[1].__dict__.get("fused_residual")
    if not fused:
        return None
    return fused(x, context)


def native_armed(cache, context) -> bool:
    entry = cache.__dict__.get("_engine_evaluation")
    fused = None if entry is None else entry[1].__dict__.get("fused_residual")
    return bool(fused) and fused.context is not None and fused.context == context \
        and not cache.__dict__.get("_engine_suspended")


def disarm_native_residual(cache) -> None:
    """States are being changed outside a full residual: rearm only after the next one."""
    entry = cache.__dict__.get("_engine_evaluation")
    fused = None if entry is None else entry[1].__dict__.get("fused_residual")
    if fused:
        fused.context = None


def arm_native_residual(cache, context) -> None:
    """After a full evaluation and rows at the current point, arm the fused residual."""
    entry = cache.__dict__.get("_engine_evaluation")
    if entry is None or cache.__dict__.get("_engine_suspended") or not engine_enabled():
        return
    program = entry[1]
    fused = program.__dict__.get("fused_residual", False)
    if fused is False:
        fused = None
        if program.__dict__.get("rows_kernel"):
            from .native_fused import NativeResidual
            fused = NativeResidual(program)
        program.fused_residual = fused
    if fused:
        fused.prepare(context)


def has_native(program) -> bool:
    return bool(program.native_blocks or program.native is not None or program.__dict__.get("rows_kernel"))


def compare_native(cache, program, x, context, rows) -> None:
    """Disable native parts that disagree with a Python evaluation (and its ``rows``) at ``x``.

    Accepted points alone cannot expose an input that happens to hold the traced
    value there but not at the trial points between them.
    """
    from .native import NativeMismatch
    from .native_blocks import _agree, _VERIFY_TOLERANCE

    for block in program.native_blocks:
        block.mismatch()
    rows_kernel = program.__dict__.get("rows_kernel")
    if rows_kernel:
        rows_kernel.mismatch(lambda dt: rows)
    fused = program.__dict__.get("fused_residual")
    if fused and fused.context is not None and fused.context == context:
        native = fused.fused.rows(x)
        if native is not None and (native.shape != rows.shape or not _agree(native, rows, _VERIFY_TOLERANCE)):
            fused.disabled = "fused rows differ from the Python rows at a probe point"
            fused.context = None
    if program.native is not None:
        try:
            program.native.verify()
        except NativeMismatch:
            pass


def defer_states(cache, materialize, x) -> None:
    """A fused residual at ``x`` left the States at the armed point."""
    cache._native_pending = (materialize, x)


def drop_deferred(cache) -> None:
    """The States are being set explicitly; a deferred point no longer applies."""
    cache.__dict__.pop("_native_pending", None)
    disarm_native_residual(cache)


def settle_states(cache) -> None:
    """Evaluate at the point of the last fused residual before the States are read."""
    pending = cache.__dict__.pop("_native_pending", None)
    if pending is None:
        return
    entry = cache.__dict__.get("_engine_evaluation")
    fused = None if entry is None else entry[1].__dict__.get("fused_residual")
    if fused:
        fused.context = None
    try:
        pending[0](pending[1])
    except Exception:
        if fused:
            fused.disabled = "the evaluation at a fused trial point failed"
        raise


class ScheduleChanged(Exception):
    """The traced schedule missed a dependency at an accepted point; the program was rebuilt."""


def _read_all_states(cache) -> None:
    """Read every State once, as the general evaluator's change collection does.

    Lazily computed user properties behind state-like outputs are thereby
    evaluated at accepted points, exactly as with the general evaluator.
    """
    collect = getattr(cache, "_collect_state_values_compact", None)
    if collect is None:
        collect = cache.collect_state_values_compact
    collect()


def _activate_native(cache, program) -> None:
    """Build native parts once the program has run often enough to repay tracing."""
    from . import native

    if (program.native_tried or program.evaluations[0] < native.activation_point(len(program.components))
            or not native.available()):
        return
    snapshot = cache.snapshot_iteration_variables()
    try:
        program.activate_native(lambda: cache.restore_iteration_variables(snapshot))
    finally:
        cache.restore_iteration_variables(snapshot)


def verify_evaluation(cache) -> None:
    """Confirm a settled single pass at an accepted point; rebuild and raise otherwise."""
    from .program import EvaluationProgram

    settle_states(cache)

    if not engine_enabled() or cache.__dict__.get("_engine_suspended"):
        return
    entry = cache.__dict__.get("_engine_evaluation")
    if entry is None:
        return
    key, program = entry
    if key[0] != cache.version or key[2] != tuple(map(id, cache.iteration_variables)):
        return
    from .native import NativeMismatch

    try:
        settled = program.verify()
    except NativeMismatch as error:
        raise ScheduleChanged(f"native evaluation disabled: {error}") from error
    if settled:
        computed = {}

        def python_rows(dt):
            if dt not in computed:
                computed[dt] = np.asarray(cache.collect_residuals(dt), dtype=float)
            return computed[dt]

        rows_kernel = program.__dict__.get("rows_kernel")
        if rows_kernel and rows_kernel.mismatch(python_rows):
            raise ScheduleChanged("native rows disabled: they differ from the Python rows")
        fused = program.__dict__.get("fused_residual")
        if fused:
            reason = fused.check(python_rows)
            if reason is not None:
                raise ScheduleChanged(f"native residual disabled: {reason}")
        _read_all_states(cache)
        if program.native is not None:
            try:
                program.native.verify()
            except NativeMismatch as error:
                raise ScheduleChanged(f"native evaluation disabled: {error}") from error
        _activate_native(cache, program)
        return
    snapshot = cache.snapshot_iteration_variables()
    rebuilt = EvaluationProgram(
        program.components, program.unknowns, max_passes=program.max_passes,
        tolerance=program.tolerance, restore=program.restore, prior=program.trace,
    )
    cache.restore_iteration_variables(snapshot)
    cache._engine_evaluation = (key, rebuilt)
    cache.__dict__.pop("_engine_structure", None)
    raise ScheduleChanged("component dependencies changed; schedule rebuilt")


def retrace(cache, points) -> bool:
    """Trace again at the given unknown vectors; rebuild if any dependency was missing."""
    from .program import EvaluationProgram, trace_components

    entry = cache.__dict__.get("_engine_evaluation")
    if entry is None:
        return False
    key, program = entry
    merged = type(program.trace)()
    merged.merge(program.trace)
    for x in points:
        try:
            cache.assign_iteration_values(x)
            merged.merge(trace_components(program.components, restore=program.restore,
                                            unknowns=program.unknowns))
        except Exception:
            continue
    grew = any(
        len(merged.reads.get(id(c), ())) != len(program.trace.reads.get(id(c), ()))
        or len(merged.writes.get(id(c), ())) != len(program.trace.writes.get(id(c), ()))
        for c in program.components
    )
    if not grew:
        return False
    rebuilt = EvaluationProgram(
        program.components, program.unknowns, max_passes=program.max_passes,
        tolerance=program.tolerance, restore=program.restore, prior=merged,
    )
    cache._engine_evaluation = (key, rebuilt)
    return True


def restore_states(cache, snapshot) -> None:
    """Restore a mutable-state snapshot and drop Lookup input keys it may contradict.

    A snapshot restores Lookup outputs but not the input key a Lookup compares
    against, so a later call with the same inputs would return the restored
    (older) output. Memoized results stay valid; only the last-key shortcut is
    dropped.
    """
    from fullflow.System.Components.Lookup import Lookup

    drop_deferred(cache)
    cache.restore_mutable_states(snapshot)
    for component in cache.component_list:
        if isinstance(component, Lookup):
            object.__setattr__(component, "_last_input_key", None)
