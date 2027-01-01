"""Engine selection and per-cache program management."""

from __future__ import annotations

import gc
import sys
import threading
import time
from contextlib import contextmanager

from fullflow.Solvers import clock as _clock
from fullflow.Solvers.equations import _is_unassigned_state_error

from . import interrupts


# Scheduled single-pass evaluation with Newton on its residual. When False,
# every solve uses the general solver with component settling (the fallback
# path), which tests use as a reference.
SCHEDULED = True


def engine_enabled() -> bool:
    return SCHEDULED


# Residuals and Jacobians as machine code where llvmlite is installed. When
# False, the scheduled evaluation runs in Python.
COMPILED = True

# Evaluations in Python that are timed for each cache; the shortest one counts.
_TIMED = 8

def numpy_raises() -> bool:
    """Whether NumPy is told to raise an error, or to call a function, where a number cannot be given.

    ``np.seterr(invalid="raise")`` makes the root of a negative number an error in
    Python. Compiled code gives NaN there and goes on, so nothing is compiled while
    that is set, and code made before is left unused.
    """
    import numpy as np

    state = np.geterr()
    return any(state.get(kind) in ("raise", "call") for kind in ("divide", "over", "under", "invalid"))


# Set in a thread while a solve that was asked for with ``compile=False`` runs there.
_in_python = threading.local()


def compiling() -> bool:
    """Whether models are evaluated on compiled code now."""
    return SCHEDULED and COMPILED and not getattr(_in_python, "held", False) and not numpy_raises()


def held_in_python() -> bool:
    """Whether the solve that runs in this thread was asked for with ``compile=False``."""
    return getattr(_in_python, "held", False)


@contextmanager
def in_python(held=True):
    """Every evaluation in Python while it lasts, in this thread, where ``held`` is True."""
    before = getattr(_in_python, "held", False)
    _in_python.held = before or held
    try:
        yield
    finally:
        _in_python.held = before


# Why a model stays in Python while NumPy is told to raise.
_NUMPY_RAISES = ("NumPy is told to raise an error where a number cannot be given (np.seterr), "
                 "which compiled code does not do")


def compiled_program(cache, max_passes: int, tolerance: float, dt: float):
    """The compiled residual of the scheduled evaluation, loaded with the network's
    current values, or None when Python runs it."""
    compiled = _compiled_program(cache, max_passes, tolerance, dt)
    _share_fixed_arrays(cache, compiled)
    return compiled


def _share_fixed_arrays(cache, compiled):
    """Share the arrays of fixed States while every component runs compiled.

    Compiled code never changes an array the model holds, so these arrays keep
    their contents until the solve ends. Python code may change them, so any
    Python step, or a component with its own solver hooks, turns sharing off.
    """
    from . import shared_arrays

    if compiled is None or compiled.outside:
        if shared_arrays._active["owner"] is not None:
            stop_sharing(cache)
        return
    if solver_hooks(cache):
        return
    if shared_arrays._active["owner"] is compiled:
        shared_arrays.start(compiled, ())
        return
    shared_arrays.start(compiled, compiled.unchanging(cache.all_state_refs))


def python_notes(cache) -> list:
    """(what, why) for everything the last solve evaluated in Python; empty when all of it ran compiled.

    These are the lines of the solver statistics that name the code the compiler
    could not take, so that a model's author can see what limits its speed.
    """
    notes = []
    if not (SCHEDULED and COMPILED) or held_in_python():
        return notes
    if numpy_raises():
        return [("The whole model", _NUMPY_RAISES)]
    if not ready_at_hand():
        return [("The whole model", _NO_LIBRARY)]
    entry = cache.__dict__.get("_compiled_transient")
    compiled = entry[1] if entry is not None else None
    if compiled is None:
        reason = cache.__dict__.get("_compiled_reason")
        if not reason and _asked(cache):
            # Left in an earlier solve, and not asked again in this one.
            reason = cache.__dict__.get("_ready_reason")
        if reason:
            notes.append(("The whole model", str(reason)))
        return notes
    seen = set()
    for record in compiled.outside:
        component, calls = record.component, record.calls
        why = getattr(record, "why", None)
        if why is not None:
            # A component that the evaluator cannot read, or its equations, which run in Python by themselves.
            notes.append((component.name, f"{record.what} in Python ({why}); "
                                          f"called {calls} time{'s' if calls != 1 else ''}"))
            continue
        if id(component) in seen:
            continue
        seen.add(id(component))
        calls = sum(other.calls for other in compiled.outside if other.component is component)
        reason = compiled.layout.outside_reasons.get(id(component), "its function could not be read")
        notes.append((component.name, f"its function runs in Python ({reason}); "
                                      f"called {calls} time{'s' if calls != 1 else ''}"))
    found = cache.__dict__.get("_plain_steps")
    lane = found[1] if found is not None and found[0] is compiled else None
    if lane is None:
        if cache.__dict__.get("_plain_steps_reason"):
            notes.append(("The step loop", str(cache._plain_steps_reason)))
    else:
        special = lane.special
        if special is None and lane.special_reason and (lane.sequences or lane.sampled or lane.events or lane.sensors):
            # Only a Sequence or a Sensor makes such a step.
            notes.append(("Steps with a switch or a command", f"taken by the general solver: {lane.special_reason}"))
        for reason, count in (special.leaves.items() if special is not None else ()):
            notes.append((f"{count} step{'s' if count != 1 else ''}", f"taken by the general solver: {reason}"))
    return notes


_HOOKS = ("set_transient_context", "_apply_due_commands", "_commit_commands", "_clear_command_pending")


def solver_hooks(cache) -> bool:
    """True when a component has code of its own for the solver to call between steps.

    A Sequence's own code is the solver's. A class made from Sequence that replaces one of
    these, or an object that was given one of its own, counts like any other component.
    """
    from fullflow.System.Component import Component
    from fullflow.System.Components.Sequence import Sequence

    hooks = cache.__dict__.get("_solver_hooks")
    if hooks is None or hooks[0] != cache.version:
        found = False
        for component in cache.component_list:
            kind = type(component)
            base = Sequence if isinstance(component, Sequence) else Component
            own = getattr(component, "__dict__", {})
            if any(name in own or getattr(kind, name, None) is not getattr(base, name, None) for name in _HOOKS):
                found = True
                break
        hooks = cache._solver_hooks = (cache.version, found)
    return hooks[1]


def stop_sharing(cache):
    """Stop sharing fixed arrays. States whose arrays changed are not read as fixed again."""
    from . import shared_arrays

    changed = shared_arrays.finish()
    if changed and cache is not None:
        cache.__dict__.setdefault("_varying_states", set()).update(id(state) for state in changed)


# Objects left by a build beyond which the collector looks through everything once.
_LARGE_BUILD = 100_000


# The builds under way in this process, of any thread, and whether the collector was switched
# on when the first of them began: it is switched on again where the last of them ends.
_builds = set()
_collector = [None]
_builds_lock = threading.Lock()


def _build_begins(build) -> None:
    with _builds_lock:
        if _collector[0] is None:
            _collector[0] = gc.isenabled()
        gc.disable()
        _builds.add(build)


def _build_ends(build) -> bool:
    """Whether ``build`` was the last one under way, and the collector is on again."""
    with _builds_lock:
        _builds.discard(build)
        if not _builds and _collector[0] is not None:
            # Under the lock: a build that begins now sees the collector as it is left.
            was, _collector[0] = _collector[0], None
            if was:
                gc.enable()
                return True
    return False


def forked() -> None:
    """In a child that was forked while another thread made code: no build is under way there."""
    global _builds_lock
    _builds_lock = threading.Lock()
    was = _collector[0]
    _builds.clear()
    _collector[0] = None
    if was:
        gc.enable()
    interrupts.forked()


@contextmanager
def building():
    """Hold the garbage collector while code is made.

    Making code builds hundreds of thousands of small objects that all stay
    alive until it is done; looking through them again and again for garbage
    took about a fifth of the time.
    """
    # What a solve waits for goes ahead of the builds made on a thread of their own, from the
    # first of it to the last: none of their pieces is begun meanwhile, so that such a build
    # is waited for once at most, for the piece of work it is at.
    jit = sys.modules.get("fullflow.Engine.compiler.jit")
    front = jit.in_front() if jit is not None else None
    build, scope = object(), object()
    entered = last = False
    arrived = ()
    try:
        # Ctrl-C, and every other signal that Python handles, is held back from here until
        # everything is put back as it was, and given then: what a handler raises between two
        # lines of what follows, or of what the ``finally`` does, would leave the collector off
        # for good, or the thread of builds waiting for ever.
        interrupts.hold_all(scope)
        _build_begins(build)
        if front is not None:
            front.__enter__()
            entered = True
        yield
    finally:
        try:
            if entered:
                front.__exit__(None, None, None)
        finally:
            try:
                last = _build_ends(build)
            finally:
                arrived = interrupts.release_all(scope)
        for number in arrived:
            # Its handler runs here, where it can raise.
            interrupts.again(number)
        if last:
            # Those objects are garbage now. After a large build everything is looked through
            # here, once, so that what stays is settled among the long-lived objects and is not
            # looked through again in the middle of a later solve. After a small one the
            # collector is left to itself: it frees them at the next object that is made, and
            # counts that among its own collections. A collection of the youngest objects asked
            # for here would be counted as none of its own, and in a study that makes a model
            # for every sample the older objects, the models it has dropped, would never be freed.
            if gc.get_count()[0] > _LARGE_BUILD:
                gc.collect()


def forget_sources() -> None:
    """Let go of the source files that were parsed to make code; called when a solve ends."""
    # Nothing was parsed where no code was read.
    sources = sys.modules.get("fullflow.Engine.sources")
    if sources is not None:
        sources.forget_sources()


@_clock.timed(_clock.MAKING)
def built_program(cache, max_passes: int, tolerance: float):
    """The evaluator's code for the scheduled evaluation, where it takes the model; no values are read."""
    if not compiling() or cache.__dict__.get("_engine_suspended"):
        return None
    if getattr(cache, "wide", None) is not None:
        # The code holds one number for each unknown.
        cache.__dict__.pop("_compiled_transient", None)
        cache._compiled_reason = cache._ready_reason = ARRAY_STATE
        return None
    if getattr(cache, "force_steady", None) is not None:
        # A quasi-steady sweep is a row of steady solves, each with its own solver and
        # tolerances: compiling it for one pass would cost more than the pass.
        return None
    compiled = _ready_program(cache, max_passes, tolerance)
    if compiled is None:
        cache._compiled_reason = cache.__dict__.get("_ready_reason") or _NO_LIBRARY
    return compiled


_ready_library = None


def ready_at_hand() -> bool:
    """Whether the evaluator that comes with the package is there: code for a model then needs no waiting."""
    global _ready_library
    if _ready_library is None:
        from .ready import library

        _ready_library = library
    return _ready_library.engine() is not None


def _ready_program(cache, max_passes: int, tolerance: float):
    """The code of the evaluator that comes with the package, where it takes this model; see ``Engine.ready``.

    It is there at once, so it is asked first, and no time is weighed against it.
    """
    if not ready_at_hand():
        cache._ready_reason = _NO_LIBRARY
        return None
    version = getattr(cache, "version", None)
    entry = cache.__dict__.get("_compiled_transient")
    refused = cache.__dict__.get("_ready_refused")
    if refused is not None and refused[0] == version:
        # Left before as it is now. Every step of a model that Python takes asks here: the answer
        # is given before anything is worked out, where the evaluation is the one that was left,
        # or where it was left often enough.
        held = cache.__dict__.get("_engine_evaluation")
        if refused[2] >= _ASKED or (held is not None and id(held[1]) == refused[1]):
            return None
    program = evaluation_program(cache, max_passes, tolerance)
    if entry is not None and entry[0] is program:
        return entry[1]
    if refused is not None and refused[0] == version and refused[1] == id(program):
        return None
    asked, compiled = program, None
    with building():
        from .ready.code import Missed, code_for

        # From here on no State shares what it holds with the script, as when Python solves it.
        _own_copies(cache)
        for _ in range(4):
            try:
                compiled = code_for(cache, program)
                break
            except Missed as missed:
                # The components are put in order with what the code shows.
                cache._ready_reason = str(missed)
                program = _ordered_with(program, missed.trace)
    if compiled is None:
        cache._ready_refused = (version, id(asked), _asked(cache) + 1)
        return None
    if program is not asked:
        cache.__dict__.pop("_ready_reason", None)
        held = cache.__dict__.get("_engine_evaluation")
        if held is not None:
            cache._engine_evaluation = (held[0], program)
        cache.__dict__.pop("_engine_structure", None)
    cache._compiled_transient = (program, compiled)
    cache.__dict__.pop("_compiled_reason", None)
    return compiled


# Orders of a model's components that the evaluator is asked for before it is asked no more:
# a model whose components Python puts in a new order at every step is asked for at every step.
_ASKED = 8


def _asked(cache) -> int:
    """How often the evaluator left this model as it is now."""
    refused = cache.__dict__.get("_ready_refused")
    return refused[2] if refused is not None and refused[0] == getattr(cache, "version", None) else 0


def leave_ready(cache, reason) -> None:
    """Leave this model to Python, for ``reason``: the evaluator takes a model whole or not at all."""
    cache._ready_refused = (getattr(cache, "version", None), id(evaluation_program_of(cache)), _asked(cache) + 1)
    cache._ready_reason = reason
    cache.__dict__.pop("_compiled_transient", None)
    cache.__dict__.pop("_plain_steps", None)
    cache.__dict__.pop("_lanes", None)
    cache.__dict__.pop("_checked_compiled", None)
    cache.__dict__.pop("_entries_checked", None)


def evaluation_program_of(cache):
    """The scheduled evaluation the cache holds now, or None."""
    entry = cache.__dict__.get("_engine_evaluation")
    return entry[1] if entry is not None else None


def _own_copies(cache) -> None:
    """Give every State its own copy of the list, the dictionary or the object it was given.

    The solver does so when it works in Python: it keeps what the States hold
    before it looks for the shape of its Jacobian and puts copies back afterwards.
    From then on a State no longer shares an object with the script that made it,
    or with another State. A network whose first solve runs on compiled code gets
    the same copies here, once, so that it behaves the same.
    """
    if cache.__dict__.get("_owns_copies") or not hasattr(cache, "snapshot_mutable_states"):
        return
    cache._owns_copies = True
    try:
        cache.restore_mutable_states(cache.snapshot_mutable_states())
    except Exception:
        # Left as it is: the solver finds out what cannot be copied when it needs to.
        pass


def _declared(program):
    """The inputs each Sequence reads and the States its commands write, where the trace of ``program`` lacks any; else None.

    One evaluation in Python shows a Sequence reading its inputs only where
    its function ran then, and writing the target of a command only where the
    command was at work. The code reads and writes them at every evaluation.
    With them in the order from the start, the model is read once: found in
    the code, they had it ordered again and read a second time.
    """
    from fullflow.System.Components.Sequence import Sequence
    from fullflow.System.State import State
    from fullflow.System.StateArray import StateArray

    from .trace import Trace

    declared = None
    for component in program.components:
        if not isinstance(component, Sequence):
            continue
        reads = {state for item in getattr(component, "_input_list", ())
                 for state in (item._flat_members if type(item) is StateArray else (item,)) if type(state) is State}
        writes = {entry.target for entry in getattr(component, "_command_entries", ()) if type(entry.target) is State}
        reads -= program.trace.reads.get(id(component), set())
        writes -= program.trace.writes.get(id(component), set())
        if reads or writes:
            if declared is None:
                declared = Trace()
            if reads:
                declared.reads[id(component)] = reads
            if writes:
                declared.writes[id(component)] = writes
    return declared


ARRAY_STATE = ("an integrated State holds an array, and compiled code holds one number for each unknown: "
               "a StateArray is compiled")
_NO_LIBRARY = "the library of the evaluator is not built for this system"
_OTHER_ROWS = "its code gave other numbers than Python at the first step it was used for"


def refuse(cache, compiled) -> None:
    """Give up code whose rows are not the rows Python gives: Python solves this network from here on."""
    leave_ready(cache, _OTHER_ROWS)


def _compiled_program(cache, max_passes: int, tolerance: float, dt: float):
    compiled = built_program(cache, max_passes, tolerance)
    if compiled is None:
        return None
    # The evaluator reads every number as it runs. Where the model is no longer the one
    # its operations were written for, they are written again, which takes no waiting.
    if not compiled.load(dt, every=True):
        cache.__dict__.pop("_compiled_transient", None)
        compiled = built_program(cache, max_passes, tolerance)
        if compiled is None or not compiled.load(dt):
            return None
    cache._checked_compiled = compiled
    cache.__dict__.pop("_asked_again", None)
    return compiled


def forget_compiled(cache, compiled):
    """Drop compiled code whose assumptions no longer hold: its operations are written again, which takes no waiting."""
    for name in ("_compiled_transient", "_compiled_reason", "_plain_steps", "_plain_steps_reason",
                 "_lanes", "_checked_compiled", "_entries_checked", "_early_steps"):
        cache.__dict__.pop(name, None)
    return True


def checked_this_solve(cache, compiled) -> bool:
    """Whether the residual's assumptions were all checked since this solve started.

    Never so where a component has code of its own that the solver calls between steps:
    that code can change anything the model holds, so every step looks again.
    """
    return cache.__dict__.get("_checked_compiled") is compiled and not solver_hooks(cache)


def entries_checked(cache, compiled) -> bool:
    """Whether every assumption of ``compiled``'s step entries was checked since this solve started.

    ``_checked_compiled`` says so of the residual alone. An entry that is used before
    the entries were checked together checks its own assumptions in full.
    """
    return cache.__dict__.get("_entries_checked") is compiled


def _ordered_with(program, missed):
    """``program`` with its components in the order that also follows ``missed``, with nothing evaluated."""
    from .program import EvaluationProgram
    from .trace import Trace

    merged = Trace()
    merged.merge(program.trace)
    merged.merge(missed)
    declared = _declared(program)
    if declared is not None:
        merged.merge(declared)
    return EvaluationProgram(program.components, program.unknowns, max_passes=program.max_passes,
                             tolerance=program.tolerance, restore=program.restore, trace=merged)


def laws_ran(cache, sequences):
    """The laws of the sampled ``sequences`` ran in Python: one of them may have changed what the code reads.

    Where one can, the code is asked in full whether it still fits, and what
    each law can change is looked at again; see ``Engine.laws``. A law that
    only works out its command leaves the code as it was checked.
    """
    held = cache.__dict__
    entry = held.get("_compiled_transient")
    compiled = entry[1] if entry is not None else None
    if compiled is None:
        return
    from . import laws

    for sequence in sequences:
        if laws.changes(sequence._read(sequence.function), compiled.reads) is not None:
            held.pop("_checked_compiled", None)
            held.pop("_entries_checked", None)
            held["_laws_looked"] = held.get("_laws_looked", 0) + 1
            return


def check_compiled_again(cache):
    """Check every assumption of the compiled code at its next use, as model code may have run."""
    cache.__dict__.pop("_checked_compiled", None)
    cache.__dict__.pop("_entries_checked", None)
    cache.__dict__.pop("_unfit_entries", None)
    cache.__dict__.pop("_unfit_solve", None)
    cache.__dict__.pop("_asked_again", None)
    entry = cache.__dict__.get("_compiled_transient")
    if entry is not None and entry[1] is not None:
        entry[1].forget_outside()


def evaluation_program(cache, max_passes: int, tolerance: float):
    """Return the scheduled evaluation for the cache's current structure."""
    from .program import EvaluationProgram

    callables = cache.evaluate_state_callables
    unknowns = cache.iteration_variables
    key = (cache.version, tuple(map(id, callables)), tuple(map(id, unknowns)), max_passes, tolerance)
    entry = cache.__dict__.get("_engine_evaluation")
    if entry is not None and entry[0] == key:
        return entry[1]
    # A schedule asked for with other settings, as ``linearize`` asks, does not take the place of
    # the one a solve uses: each is kept, with the code that was made from it.
    others = cache.__dict__.setdefault("_engine_others", {})
    if entry is not None and entry[0][0] == cache.version:
        others[entry[0]] = (entry, cache.__dict__.get("_compiled_transient"))
    found = others.pop(key, None)
    for old in [other for other in others if other[0] != cache.version]:
        del others[old]
    while len(others) > 3:
        del others[next(iter(others))]
    if found is not None:
        cache._engine_evaluation, compiled = found
        if compiled is not None and compiled[0] is found[0][1]:
            cache._compiled_transient = compiled
        else:
            cache.__dict__.pop("_compiled_transient", None)
        cache.__dict__.pop("_engine_structure", None)
        return found[0][1]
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
    cache._engine_suspended = True


def resume(cache) -> None:
    cache.__dict__.pop("_engine_suspended", None)


def run_evaluation(cache, max_passes: int, tolerance: float) -> bool:
    """Single-pass evaluation; False when the caller must run component settling instead."""
    if cache.__dict__.get("_engine_suspended"):
        return False
    try:
        program = evaluation_program(cache, max_passes, tolerance)
        timed = cache.__dict__.get("_evaluation_seconds")
        if timed is None or timed[0] < _TIMED:
            # How long the first evaluations take in Python says how long a solve would.
            began = time.perf_counter()
            program.run_current()
            seconds = time.perf_counter() - began
            cache._evaluation_seconds = (1, seconds) if timed is None else (timed[0] + 1, min(timed[1], seconds))
        else:
            program.run_current()
    except Exception as error:
        if _is_unassigned_state_error(error):
            cache.__dict__.pop("_engine_evaluation", None)
            return False
        raise
    return True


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


def verify_evaluation(cache, read=True) -> None:
    """Confirm a settled single pass at an accepted point; rebuild and raise otherwise.

    ``read`` False leaves derived States unread, for a point that may be discarded.
    """
    from .program import EvaluationProgram

    if not engine_enabled() or cache.__dict__.get("_engine_suspended"):
        return
    if cache.__dict__.pop("_schedule_proven", False):
        if read:
            _read_all_states(cache)
        return
    entry = cache.__dict__.get("_engine_evaluation")
    if entry is None:
        return
    key, program = entry
    if key[0] != cache.version or key[2] != tuple(map(id, cache.iteration_variables)):
        return
    if program.verify():
        if read:
            _read_all_states(cache)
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
    """Restore a mutable-state snapshot; a Lookup whose result is put back compares its inputs again."""
    cache.restore_mutable_states(snapshot)
