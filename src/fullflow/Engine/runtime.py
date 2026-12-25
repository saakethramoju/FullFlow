"""Engine selection and per-cache program management."""

from __future__ import annotations

import gc
import sys
import threading
import time
import types
from contextlib import contextmanager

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


def compiling() -> bool:
    """Whether models are evaluated on compiled code now."""
    return SCHEDULED and COMPILED and not numpy_raises()


# Why a model stays in Python while NumPy is told to raise.
_NUMPY_RAISES = ("NumPy is told to raise an error where a number cannot be given (np.seterr), "
                 "which compiled code does not do")


# Code for a transient network is made once that is expected to pay; see ``worth.Worth``.
# When True it is made at the first solve of every network, however short.
EAGER = False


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

    if compiled is None or compiled.python_steps or compiled.load_steps or compiled.outside:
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
    from .compiler import jit

    notes = []
    if not (SCHEDULED and COMPILED):
        return notes
    if numpy_raises():
        return [("The whole model", _NUMPY_RAISES)]
    if not jit.available():
        return [("The whole model", "llvmlite is not installed, so nothing is compiled")]
    entry = cache.__dict__.get("_compiled_transient")
    compiled = entry[1] if entry is not None else None
    if compiled is None:
        reason = cache.__dict__.get("_compiled_reason")
        if reason:
            notes.append(("The whole model", str(reason)))
        return notes
    for index, reason in compiled.python_steps.items():
        names = ", ".join(component.name for component in compiled._step_components(index))
        notes.append((names or f"step {index}", str(reason)))
    seen = set()
    for record in compiled.outside:
        component = record.component
        if id(component) in seen:
            continue
        seen.add(id(component))
        calls = sum(other.calls for other in compiled.outside if other.component is component)
        reason = compiled.layout.outside_reasons.get(id(component), "its function could not be read")
        notes.append((component.name, f"its function runs in Python ({reason}); "
                                      f"called {calls} time{'s' if calls != 1 else ''}"))
    found = cache.__dict__.get("_plain_steps")
    lane = found[1] if found is not None and found[0] is compiled else None
    if lane is not None and compiled.unwatched is not None:
        # The step loop was made and then found that it cannot give a component in Python what it reads.
        lane = None
    if lane is None:
        if compiled.python_steps or compiled.load_steps:
            notes.append(("The step loop", str(compiled.python_in_loop() or cache.__dict__.get("_plain_steps_reason")
                                               or "a component above runs in Python")))
        elif not compiled.schedule_holds:
            notes.append(("The step loop", "the components cannot be put in one fixed order"))
        elif cache.__dict__.get("_plain_steps_reason"):
            notes.append(("The step loop", str(cache._plain_steps_reason)))
    else:
        special = lane.special
        if special is None and lane.special_reason and (lane.sequences or lane.sampled or lane.events or lane.sensors):
            # Only a Sequence or a Sensor makes such a step.
            notes.append(("Steps with a switch or a command", f"taken by the general solver: {lane.special_reason}"))
        for reason, count in (special.leaves.items() if special is not None else ()):
            notes.append((f"{count} step{'s' if count != 1 else ''}", f"taken by the general solver: {reason}"))
    return notes


_HOOKS = ("set_transient_context", "apply_commands", "commit_commands", "clear_command_pending")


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
    # Nothing was parsed where the compiler was never loaded.
    reader = sys.modules.get("fullflow.Engine.compiler.reader")
    if reader is not None:
        reader.forget_sources()


def built_program(cache, max_passes: int, tolerance: float):
    """The compiled residual of the scheduled evaluation, made when it can be; no values are read."""
    if not compiling() or cache.__dict__.get("_engine_suspended"):
        return None
    if getattr(cache, "force_steady", None) is not None:
        # A quasi-steady sweep is a row of steady solves, each with its own solver and
        # tolerances: compiling it for one pass would cost more than the pass.
        return None
    if not EAGER and cache.__dict__.get("_compiled_transient") is None and hasattr(cache, "transient_items"):
        # Python takes a transient network's steps until making code for them is expected to pay.
        from .worth import worth_of

        if not worth_of(cache.network).open:
            return None
    from .compiler import jit

    if not jit.available():
        return None
    program = evaluation_program(cache, max_passes, tolerance)
    entry = cache.__dict__.get("_compiled_transient")
    if entry is not None and entry[0] is program:
        # Made before, or found before that it cannot be made.
        return entry[1]
    if "_shared_loop" in cache.__dict__ and cache._shared_loop == getattr(cache, "version", None):
        cache._compiled_reason = _SHARED_LOOP
        return None
    if "_refused" in cache.__dict__ and cache._refused == getattr(cache, "version", None):
        cache._compiled_reason = _OTHER_ROWS
        return None
    if entry is not None and entry[1] is not None:
        # The components were put in another order since this code was made, as Python does when
        # an accepted point shows that one of them reads what a later one gives. A model that
        # shows it again and again reads something Python cannot follow, and every new order would
        # get new code: after a few, Python goes on alone.
        orders = cache.__dict__.get("_orders_compiled", (None, 0))
        count = orders[1] + 1 if orders[0] == getattr(cache, "version", None) else 1
        cache._orders_compiled = (getattr(cache, "version", None), count)
        if count > _ORDERS:
            cache._compiled_transient = (program, None)
            cache._compiled_reason = _NO_ORDER
            return None
        # What the code at hand took as fixed and now finds changed may be what the point showed:
        # the new code reads it as it runs.
        try:
            read_what_changed(cache, entry[1])
        except Exception:
            pass
    elif cache.__dict__.get("_compiled_reason") == _NO_ORDER and cache.__dict__.get(
            "_orders_compiled", (None, 0)) == (getattr(cache, "version", None), _ORDERS + 1):
        cache._compiled_transient = (program, None)
        return None
    _own_copies(cache)
    with building():
        # What an earlier run saw a study change is read as the code runs from the start.
        _kept_reads(cache)
        # What an earlier run of this model found its trace to miss puts the components
        # in their order before the code is read, so that it is read once.
        hint = _kept_order(cache, program)
        for known in ((hint, None) if hint is not None else (None,)):
            start = program if known is None else _reschedule(cache, program, known)
            compiled, missed = _compiled_in_order(cache, start)
            if compiled is not None and (known is None or compiled.schedule_holds or compiled.schedule_watched):
                if missed is not None:
                    if known is not None:
                        missed.merge(known)
                    _keep_order(cache, program, missed)
                return compiled
            if known is not None:
                # The note no longer fits the model: build as if there were none.
                _keep_order(cache, program, None)
                entry = cache.__dict__.get("_engine_evaluation")
                if entry is not None:
                    cache._engine_evaluation = (entry[0], program)
                cache.__dict__.pop("_engine_structure", None)
                cache.__dict__.pop("_compiled_transient", None)
    return None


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


def _compiled_in_order(cache, program):
    """(the compiled program or None, what its trace was found to miss on the way or None)."""
    from .compiler.program import ScheduleMissed, compiled_transient
    from .trace import Trace

    found = None
    # What a Sequence reads and writes by what it is, where one evaluation did not show it.
    declared = _declared(program)
    if declared is not None:
        # Ordered from what is known, with nothing evaluated: an evaluation more would move on
        # what a Sequence holds from one evaluation to the next, before the first step.
        merged = Trace()
        merged.merge(program.trace)
        merged.merge(declared)
        from .program import EvaluationProgram

        rebuilt = EvaluationProgram(program.components, program.unknowns, max_passes=program.max_passes,
                                    tolerance=program.tolerance, restore=program.restore, trace=merged)
        if _in_loops(rebuilt) <= _in_loops(program):
            # Not where it would put components into a loop that the code may not have: the
            # order then stays as it was, and the code shows what it needs.
            found = Trace()
            found.merge(declared)
            entry = cache.__dict__.get("_engine_evaluation")
            if entry is not None and entry[1] is program:
                cache._engine_evaluation = (entry[0], rebuilt)
            cache.__dict__.pop("_engine_structure", None)
            program = rebuilt
    for attempt in range(4):
        try:
            return compiled_transient(cache, program, reorder=attempt < 3), found
        except ScheduleMissed as missed:
            # The compiled code reads or writes what the trace missed: order the components again.
            rebuilt = _reschedule(cache, program, missed.trace)
            unshared = getattr(missed.trace, "unshared", None)
            shared = unshared is not None and (unshared.reads != missed.trace.reads
                                               or unshared.writes != missed.trace.writes)
            if shared and _in_loops(rebuilt) > _in_loops(_reschedule(cache, program, unshared)):
                # Components that leave numbers for each other on an object they share, in a
                # loop. Python does not see the loop and takes such a model its own way, one
                # evaluation after the other: no code gives what that gives.
                entry = cache.__dict__.get("_engine_evaluation")
                if entry is not None:
                    cache._engine_evaluation = (entry[0], program)
                cache.__dict__.pop("_engine_structure", None)
                cache._compiled_transient = (program, None)
                cache._compiled_reason = _SHARED_LOOP
                # Python orders such a model anew at every step: the answer stays what it is.
                cache._shared_loop = getattr(cache, "version", None)
                return None, found
            if found is None:
                found = Trace()
            found.merge(missed.trace)
            # ``rebuilt`` is no longer the cache's program after the second ordering: it is put back.
            entry = cache.__dict__.get("_engine_evaluation")
            if entry is not None:
                cache._engine_evaluation = (entry[0], rebuilt)
            cache.__dict__.pop("_engine_structure", None)
            program = rebuilt
    return None, found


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

    from .trace import Trace

    declared = None
    for component in program.components:
        if not isinstance(component, Sequence):
            continue
        reads = {item for item in getattr(component, "_input_list", ()) if type(item) is State}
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


_SHARED_LOOP = "components depend on each other in a loop through numbers they leave on an object they share"
_OTHER_ROWS = "its code gave other numbers than Python at the first step it was used for"


def refuse(cache, compiled) -> None:
    """Give up code whose rows are not the rows Python gives: Python solves this network from here on.

    Where the code came from what an earlier run kept, that is removed, and
    the model is read once: what was kept may be of a model that differed in
    something no assumption tells. Code that was read from the model itself
    is given up for good, and what was kept of it is removed as well, so
    that no later run starts from it.
    """
    for name in _KIT + ("_checked_compiled", "_entries_checked", "_set_aside", "_unfit_entries", "_unfit_solve"):
        cache.__dict__.pop(name, None)
    taken = False
    try:
        from .compiler import image

        taken = image.dropped(compiled)
    except Exception:  # noqa: BLE001 - what cannot be removed is refused again at the next run
        taken = False
    if taken and not cache.__dict__.get("_read_anew"):
        # The next code of this network is read, not taken; see ``image.rows_key``.
        cache._read_anew = True
        return
    cache._refused = getattr(cache, "version", None)
    cache._compiled_reason = _OTHER_ROWS
# New orders of a model's components that get new code before Python goes on alone.
_ORDERS = 6
_NO_ORDER = "the order of its components changes from step to step: one of them reads what Python cannot follow"


def _in_loops(program) -> int:
    """How many components ``program`` settles in passes because they depend on each other."""
    return sum(len(block.components) for block in program.blocks if block.cyclic)


def _other_states(cache):
    """The States of the network of ``cache`` in the order it found them: of a transient or of a steady solve."""
    states = getattr(cache, "all_state_refs", None)
    return cache.state_refs if states is None else states


def _order_key(cache):
    """A name for the order of this model's components: the same at every run of its script.

    A steady and a transient solve of one network order its components separately.
    """
    import hashlib
    import os

    main = getattr(sys.modules.get("__main__"), "__file__", None)
    kinds = [(type(component).__module__ + "." + type(component).__qualname__, str(getattr(component, "name", "")))
             for component in cache.component_list]
    unknowns = [str(getattr(state, "label", "")) for state in cache.iteration_variables]
    text = repr((os.path.abspath(main) if main else "", str(getattr(cache.network, "name", "")), kinds, unknowns,
                 len(getattr(cache, "transient_items", ())), hasattr(cache, "transient_items")))
    return hashlib.sha256(text.encode()).hexdigest() + "-order"


def _keep_order(cache, program, missed) -> None:
    """Keep, for the next run of this model, the reads and writes its trace missed; None forgets them.

    Components are named by their place among the program's components, and a
    State by its place among the network's States, so the note fits the same
    model in another process.
    """
    from .compiler import cache as kept
    from .trace import Attribute

    if missed is None:
        kept.keep_note(_order_key(cache), {})
        return
    places = {id(component): index for index, component in enumerate(program.components)}
    states = {id(state): ["x", index] for index, state in enumerate(cache.iteration_variables)}
    for index, state in enumerate(_other_states(cache)):
        states.setdefault(id(state), ["s", index])
    record = {}
    for name in ("reads", "writes"):
        rows = {}
        for owner, items in getattr(missed, name).items():
            if owner not in places:
                continue
            row = []
            for item in items:
                if isinstance(item, Attribute):
                    holder = item._owner()
                    if id(holder) in places:
                        row.append(["a", places[id(holder)], item.name])
                elif id(item) in states:
                    row.append(states[id(item)])
            if row:
                rows[str(places[owner])] = sorted(row, key=repr)
        record[name] = rows
    kept.keep_note(_order_key(cache), record)


def _kept_order(cache, program):
    """What ``_keep_order`` kept for this model in an earlier run, as a trace; None when there is nothing."""
    from .compiler import cache as kept
    from .trace import Trace, _attribute

    record = kept.note(_order_key(cache))
    if not record:
        return None
    components = program.components
    unknowns, others = cache.iteration_variables, _other_states(cache)
    found = Trace()
    try:
        for name in ("reads", "writes"):
            target = getattr(found, name)
            for place, row in record.get(name, {}).items():
                component = components[int(place)]
                items = target.setdefault(id(component), set())
                for item in row:
                    if item[0] == "a":
                        attribute = _attribute(components[item[1]], item[2])
                        if attribute is not None:
                            items.add(attribute)
                    else:
                        items.add((unknowns if item[0] == "x" else others)[item[1]])
    except Exception:
        # Whatever the file holds that is not such a note: there is no note.
        return None
    return found if found.reads or found.writes else None


def _reads_key(cache):
    """A name for what a study changes in this model: the same at every run of its script."""
    return _order_key(cache)[:-len("-order")] + "-reads"


def _keep_reads(cache) -> None:
    """Keep, for the next run of this model, which plain attributes of its components were seen to change.

    A component is named by its place in the network. What other objects hold is
    left out, and found again by the run that changes it.
    """
    from .compiler import cache as kept

    places = {id(component): index for index, component in enumerate(cache.component_list)}
    rows = {(places[key[0]], key[1]) for key in cache.__dict__.get("_varying_attributes", ()) if key[0] in places}
    if not rows:
        return
    known = kept.note(_reads_key(cache)) or {}
    try:
        rows.update([(int(place), str(name)) for place, name in known.get("reads", ())])
    except Exception:
        # Whatever the file holds that is not such a note: what this run found is kept alone.
        pass
    kept.keep_note(_reads_key(cache), {"reads": [list(row) for row in sorted(rows)]})


def _kept_reads(cache) -> None:
    """Mark what ``_keep_reads`` kept in an earlier run, where this model still has it.

    A mark only says how an attribute is read. Reading as the code runs what never
    changes gives the same numbers, so a note that is out of date does no harm.
    """
    from .compiler import cache as kept
    from .compiler.context import _READ_NUMBERS, _shallow, item_kinds, lies_ready

    record = kept.note(_reads_key(cache))
    if not record:
        return
    components = cache.component_list
    marks = {}
    try:
        for place, name in record.get("reads", ()):
            component = components[int(place)]
            value = getattr(component, "__dict__", {}).get(str(name))
            if type(value) in _READ_NUMBERS or lies_ready(value) or item_kinds(value, lists=_shallow) is not None:
                marks[(id(component), str(name))] = component
    except Exception:
        # Whatever the file holds that is not such a note: there is no note.
        return
    if marks:
        cache.__dict__.setdefault("_varying_attributes", {}).update(marks)


def _compiled_program(cache, max_passes: int, tolerance: float, dt: float):
    entry = cache.__dict__.get("_compiled_transient")
    if entry is not None and entry[1] is not None:
        if entry[1].missed is not None:
            # A component that runs in Python went beyond its trace while compiled code took
            # the steps: the components are put in order with what it showed, and code is made for that.
            missed_in_python(cache, entry[1])
    compiled = built_program(cache, max_passes, tolerance)
    if compiled is None:
        return None
    program = compiled.program
    if cache.__dict__.get("_unfit_solve") is compiled:
        # Found out of date in this solve, and not to be made again: Python goes on.
        return None
    # Every assumption is checked once per solve; between steps, only those the solver can change.
    checked = checked_this_solve(cache, compiled)
    if compiled.load(dt, every=not checked):
        cache._checked_compiled = compiled
        cache.__dict__.pop("_asked_again", None)
        return compiled
    if not compiled.stale and cache.__dict__.get("_asked_again") is not compiled:
        # The model's own code may put back what the code was made for, as it does after a
        # restore: Python evaluates this point, and the code is asked again at the next.
        cache._asked_again = compiled
        return None
    cache.__dict__.pop("_asked_again", None)
    kit = _kit(cache)
    # Code made before for the values the model has now takes the place of new code.
    found = fitting_again(cache, program)
    if found is not None:
        compiled.fits_again = not compiled.stale
        set_aside(cache, kit)
        if found.load(dt):
            cache._checked_compiled = found
            return found
        compiled = found
    # A value the code was compiled for has changed. What changes is read as the code
    # runs from now on; changes of another kind compile again a few times at most.
    if not read_what_changed(cache, compiled):
        rebuilds = cache.__dict__.get("_compiled_rebuilds", 0)
        if rebuilds >= 4:
            # Not looked at again at every evaluation of this solve.
            cache._unfit_solve = compiled
            return None
        cache._compiled_rebuilds = rebuilds + 1
    if found is None:
        set_aside(cache, kit)
    cache.__dict__.pop("_compiled_transient", None)
    from .compiler.program import compiled_transient

    with building():
        compiled = compiled_transient(cache, program)
    if compiled is None or not compiled.load(dt):
        return None
    cache._checked_compiled = compiled
    return compiled


# A value that code cannot read as it runs gets new code at this many solves in a row; from the
# next on, what reads it runs in Python.
_IN_A_ROW = 7
# Two solves count as following each other when at most this many full checks lie between
# them: ``initialize`` and ``solve`` each make one.
_APART = 2


class Changes:
    """What a network's solves found that compiled code must not take as fixed.

    Code takes a name, a list or an object as fixed and is made again when it has
    another value at the start of a solve. A study that gives one of them another
    value at one solve after another would have code made at each: after
    ``_IN_A_ROW`` such solves in a row the value is ``unreadable``, and the
    components that read it run in Python while the others stay compiled. A State
    that got another name or object while the model was solved is unreadable at once.
    """

    # Network snapshots need not look inside.
    _holds_no_states = True

    def __init__(self):
        self.checks = 0         # full checks of the code so far: one where each solve starts
        self.seen = {}          # key of an assumption -> (solves in a row at which it failed, the check of the last)
        self.unreadable = {}    # key -> (why what reads it runs in Python, the object that holds it)

    def __reduce__(self):
        # The keys name this network's own objects: a copy of the network starts without them.
        return Changes, ()

    def failed(self, key, guard) -> None:
        """The assumption ``guard`` did not hold at the start of a solve, or between two of its steps."""
        if _program_text(guard):
            # A function or a class written again, as in a notebook: new code each time.
            return
        row, last = self.seen.get(key, (0, None, None))[:2]
        row = row + 1 if last is not None and self.checks - last <= _APART else 1
        # The object is kept with the count, so that no other object can come to stand under its key.
        self.seen[key] = (row, self.checks, guard.owner)
        if row > _IN_A_ROW:
            self.unreadable.setdefault(key, (_why(guard), guard.owner))


def changes_of(cache) -> Changes:
    """The ``Changes`` of the network that ``cache`` serves, made when first asked for."""
    changes = cache.__dict__.get("_changes")
    if changes is None:
        changes = cache._changes = Changes()
    return changes


def _program_text(guard) -> bool:
    """Whether ``guard`` assumed a function, a method or a class that a module or a class holds."""
    from .compiler.context import _Namespace

    if isinstance(guard.owner, types.FunctionType):
        # The code of a function. The default values of its arguments are values like others: a
        # study that gives them other numbers at solve after solve is counted.
        return guard.name not in ("__defaults__", "__kwdefaults__")
    if not isinstance(guard.owner, (_Namespace, types.ModuleType, type)):
        return False
    return isinstance(guard.value, (types.FunctionType, types.MethodType, type, staticmethod,
                                    classmethod, property))


def _why(guard) -> str:
    """Why code no longer takes as fixed what ``guard`` assumed, for the solver's notes."""
    from fullflow.System.State import State
    from .compiler.context import _Namespace

    owner = guard.owner
    if isinstance(owner, State):
        what = "a State whose value is not a number"
    elif isinstance(owner, _Namespace):
        what = f"{guard.name}, which a module holds"
    else:
        # What a tuple's items are and whether an object holds a name itself are asked of a stand-in.
        inner = getattr(owner, "owner", None)
        name = getattr(owner, "name", None) if inner is not None else guard.name
        what = f"{name} of a {type(owner if inner is None else inner).__name__}"
    return f"it reads {what} that got another value at the start of one solve after another"


def read_what_changed(cache, compiled):
    """Deal with what ``compiled`` took as fixed and found changed, so that new code fits longer.

    A State with a number, and a number or a table of floats that a component holds as a
    plain attribute, are read by the next code as it runs. Anything else, such as a
    name or a list, is taken as fixed again and counted by the network's ``Changes``.
    True when something that changed was found. False when nothing was: the code is
    then made again a few times at most.
    """
    states = compiled.changed_states()
    if states:
        cache.__dict__.setdefault("_varying_states", set()).update(states)
    attributes = compiled.changed_attributes()
    if attributes:
        cache.__dict__.setdefault("_varying_attributes", {}).update(attributes)
        # A later run of the script starts with these read as its code runs.
        _keep_reads(cache)
    others = compiled.changed_otherwise(attributes)
    if others:
        changes = changes_of(cache)
        for key, guard in others.items():
            changes.failed(key, guard)
    # Code made for a name or a list fits again when a study gives the model that name once more.
    compiled.fits_again = bool(others) and not compiled.stale
    return bool(states or attributes or others or compiled.stale)


# What a cache holds for one compiled program: the code, and the step loops made on it.
_KIT = ("_compiled_transient", "_compiled_reason", "_plain_steps", "_plain_steps_reason", "_lanes", "_early_steps")
# Programs kept aside for a network, beside the one in use.
_ASIDE = 6


def _kit(cache):
    """What ``cache`` holds for its compiled program, to set aside or to put back."""
    return {name: cache.__dict__[name] for name in _KIT if name in cache.__dict__}


def set_aside(cache, kit) -> None:
    """Keep the code of ``kit`` for a later solve that it fits again.

    A study may switch a name or another value that code takes as fixed back and
    forth between a few choices. Each choice gets its code once: the code that no
    longer fits is kept here, and found by ``fitting_again`` when its choice comes back.
    """
    entry = kit.get("_compiled_transient")
    if entry is None or entry[1] is None or not entry[1].__dict__.get("fits_again"):
        return
    aside = cache.__dict__.setdefault("_set_aside", [])
    # Code made from another schedule fits nothing any more.
    aside[:] = [other for other in aside if other["_compiled_transient"][0] is entry[0]
                and other["_compiled_transient"][1] is not entry[1]]
    aside.append(kit)
    del aside[:-_ASIDE]


def fitting_again(cache, program):
    """Put code back that was set aside and fits the model as it is now; the code, or None.

    Every assumption of the code and of its step loops is checked here, and once
    more by whatever uses the code first in this solve.
    """
    aside = cache.__dict__.get("_set_aside")
    if not aside:
        return None
    for kit in reversed(aside):
        kept, compiled = kit["_compiled_transient"]
        if kept is not program or compiled.stale:
            continue
        try:
            fits = compiled.assumptions_hold(True)
        except Exception:
            fits = False
        if not fits:
            continue
        aside.remove(kit)
        for name in _KIT + ("_checked_compiled", "_entries_checked"):
            cache.__dict__.pop(name, None)
        cache.__dict__.update(kit)
        return compiled
    return None


def forget_compiled(cache, compiled):
    """Drop compiled code whose assumptions no longer hold; False when it is kept instead.

    What changed is read by the next code as it runs, where code can read it so.
    Other changes make new code a few times at most, after which Python evaluates.
    """
    kit = _kit(cache)
    # Code made before for the values the model has now takes the place of new code.
    if fitting_again(cache, compiled.program) is not None:
        compiled.fits_again = not compiled.stale
        set_aside(cache, kit)
        return True
    if not read_what_changed(cache, compiled):
        rebuilds = cache.__dict__.get("_compiled_rebuilds", 0)
        if rebuilds >= 4:
            return False
        cache._compiled_rebuilds = rebuilds + 1
    for name in ("_compiled_transient", "_compiled_reason", "_plain_steps", "_plain_steps_reason",
                 "_lanes", "_checked_compiled", "_entries_checked", "_early_steps"):
        cache.__dict__.pop(name, None)
    set_aside(cache, kit)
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


def _reschedule(cache, program, missed):
    """A program whose schedule also follows the reads and writes in ``missed``."""
    from .program import EvaluationProgram
    from .trace import Trace

    merged = Trace()
    merged.merge(program.trace)
    merged.merge(missed)
    snapshot = cache.snapshot_iteration_variables()
    rebuilt = EvaluationProgram(
        program.components, program.unknowns, max_passes=program.max_passes,
        tolerance=program.tolerance, restore=program.restore, prior=merged,
    )
    cache.restore_iteration_variables(snapshot)
    entry = cache.__dict__.get("_engine_evaluation")
    if entry is not None and entry[1] is program:
        cache._engine_evaluation = (entry[0], rebuilt)
    cache.__dict__.pop("_engine_structure", None)
    return rebuilt


def missed_in_python(cache, compiled) -> None:
    """Put the components in order again with what a component that runs in Python was seen to read or write.

    While compiled code took the steps, the component went beyond what its trace
    had shown. Python took the step from there; the next code is made for the new order.
    """
    from .trace import Trace

    found, compiled.missed = compiled.missed, None
    entry = cache.__dict__.get("_engine_evaluation")
    if found is None or entry is None or entry[1] is not compiled.program:
        return
    index, reads, writes = found
    missed = Trace()
    for component in compiled._step_components(index):
        missed.reads[id(component)] = set(reads)
        missed.writes[id(component)] = set(writes)
    _reschedule(cache, compiled.program, missed)


def check_compiled_again(cache):
    """Check every assumption of the compiled code at its next use, as model code may have run."""
    cache.__dict__.pop("_checked_compiled", None)
    cache.__dict__.pop("_entries_checked", None)
    cache.__dict__.pop("_unfit_entries", None)
    cache.__dict__.pop("_unfit_solve", None)
    cache.__dict__.pop("_asked_again", None)
    changes = cache.__dict__.get("_changes")
    if changes is not None:
        changes.checks += 1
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
    """Restore a mutable-state snapshot and drop Lookup input keys it may contradict.

    A snapshot restores Lookup outputs but not the input key a Lookup compares
    against, so a later call with the same inputs would return the restored
    (older) output. Memoized results stay valid; only the last-key shortcut is
    dropped.
    """
    from fullflow.System.Components.Lookup import Lookup

    cache.restore_mutable_states(snapshot)
    for component in cache.component_list:
        if isinstance(component, Lookup):
            object.__setattr__(component, "_last_input_key", None)
