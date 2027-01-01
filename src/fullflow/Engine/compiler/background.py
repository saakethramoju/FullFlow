"""Thorough builds made on a thread of their own, while the first builds run.

A thorough build is from a tenth of a second to a second of LLVM's work, which
needs nothing of Python. Made on another thread it holds up no solve, and the code
is kept in the folder of kept code as any thorough build is, so that every later
run starts on it. Where several processes solve the same model, as the workers of
a study do, one of them makes the code and the others take it from the folder.

The thread lives only while there is something to build, and makes a build a
piece of LLVM's work at a time. Before the process forks and when Python exits,
it stops after the piece it is at, and ends, so that neither happens in the middle
of LLVM's work. After a fork another thread goes on with the build where the
first one stopped.
"""

from __future__ import annotations

import atexit
import os
import sys
import threading
import time
import weakref
from contextlib import contextmanager

from fullflow.Engine import interrupts

from . import cache, jit

_waiting = threading.Condition()
_jobs = []          # the builds asked for and not yet made, oldest first
_let_go = []        # code that is no longer used, for the thread to clear away
_thread = None
_busy = False       # whether the thread is at work
_halted = False     # the thread is to end after the piece it is at: a fork is about to happen
_stopped = False    # Python exits: nothing more is built
_ended = False      # what is done where Python exits has been done
_arrived = []       # the signals that arrived while a fork waited for the thread, to be sent again after it
# Seconds between two looks into the folder for code that another process is making,
_LOOK = 0.2
# and the longest Python waits, when it exits, for a build that an earlier process left.
_PATIENCE = 60.0
# How many builds wait at most whose model is gone: those of a model or two; see ``_Job.wanted``.
_LEFT_BEHIND = 16
# How long Python waits at its end for a thread that is not let to its work, in seconds.
_NO_TURN = 2.0
# Whether the thread is in the middle of a piece of LLVM's work, and how many pieces it has done.
_at_work = [False, 0]


class _Job:
    """The thorough build of one piece of code, for every compiled function that asked for it."""

    __slots__ = ("askers", "name", "text", "names", "speed", "library", "pieces", "claimed", "waits", "left")

    def __init__(self, function):
        library = function.library
        # A function is not kept alive by its build: a model that is gone needs none.
        self.askers = [weakref.ref(function)]
        self.name = library.name
        self.text = library.text
        self.names = function.names()
        self.speed = getattr(function, "speed", 2)
        self.library = None
        self.pieces = None
        self.claimed = False
        # Whether another process was found to be making the same code at the last look.
        self.waits = False
        # What the note says of a process that ended before with this build begun and not made; see ``_at_exit``.
        self.left = None

    def there(self) -> list:
        """The functions that asked and are still there."""
        return [function for function in (asker() for asker in self.askers) if function is not None]

    def wanted(self) -> bool:
        """Whether the build is still to be made.

        Not where everyone who asked has a thorough build from elsewhere. Where
        the models that asked are gone, the build is made all the same, for the
        next model of the same make and the next run of the script, which take it
        from where it is kept: a study that makes its model anew for each sample
        would otherwise never come to its faster code. Only a few such builds
        wait at a time (``_few``).
        """
        there = self.there()
        if there:
            return any(not function.library.thorough for function in there)
        if self.pieces is not None:
            # Begun: what is left of it is less than what went into it.
            return True
        return not (cache.has(self.name) or self.name in jit._recent)


def _few() -> None:
    """Take out the oldest builds that nobody waits for, beyond a few; called with ``_waiting`` held.

    Those that were not begun go first. What a begun one holds of LLVM's is left
    for the thread to clear away.
    """
    behind = [job for job in _jobs if not job.there()]
    extra = len(behind) - _LEFT_BEHIND
    if extra <= 0:
        return
    for job in sorted(behind, key=lambda job: job.pieces is not None)[:extra]:
        _jobs.remove(job)
        if job.claimed:
            job.claimed = False
            cache.release(job.name)
        if job.pieces is not None:
            _let_go.extend((job.pieces, job.library))
        job.library = job.pieces = None


@contextmanager
def _taken():
    """``with _waiting`` on the thread of a script, with Ctrl-C held back for it.

    Raised between the line that takes the lock and the lines that give it
    back, Ctrl-C would leave it taken for good: no build would be made in the
    rest of the process, and its end would wait for the thread.
    """
    scope = object()
    try:
        interrupts.hold(scope)
        with _waiting:
            yield
    finally:
        interrupts.release(scope)


def tidy() -> None:
    """Let go of builds that only models that are gone asked for, beyond a few."""
    with _taken():
        if _jobs:
            _few()


def ask(function) -> bool:
    """Have the thorough build of ``function``'s first build made. False when no thread can make it.

    The build is found with ``taken`` when it is made.
    """
    with _taken():
        if _stopped:
            return False
        function.ready = None
        name = function.library.name
        job = next((other for other in _jobs if other.name == name), None)
        if job is not None:
            # The same code as a build that waits or is under way: that build is for this one too.
            job.askers.append(weakref.ref(function))
        else:
            job = _Job(function)
            _jobs.append(job)
        _few()
        if not _start():
            if job in _jobs and len(job.askers) == 1:
                _jobs.remove(job)
            return False
    return True


def _start() -> bool:
    """See that a thread is at work; called with ``_waiting`` held."""
    global _thread
    if _thread is not None and _thread.is_alive():
        return True
    try:
        _thread = threading.Thread(target=_work, name="fullflow thorough builds", daemon=True)
        _thread.start()
    except RuntimeError:
        _thread = None
        return False
    return True


def taken(function):
    """The thorough build asked for ``function``: a Library once it is made, False where it failed, else None.

    It stays with the function until it is in the place of the first build: an
    interrupt between the two leaves it to be taken again.
    """
    return function.ready


def let_go(libraries) -> None:
    """Clear away code that is no longer used, where that holds up no solve.

    LLVM lets one thread in at a time. While the thread is making a build, it
    is the one that clears the code away, between two pieces of its work.
    """
    with _taken():
        if _busy and _thread is not None and _thread.is_alive():
            _let_go.extend(libraries)


def wait(seconds=60.0) -> bool:
    """Wait until every build asked for is made; False when ``seconds`` passed first."""
    until = time.monotonic() + seconds
    while True:
        # In short stretches: Ctrl-C is held back for each, and raised between two of them.
        with _taken():
            if not (_jobs or _busy):
                return True
            left = until - time.monotonic()
            if left <= 0.0 or _stopped or _thread is None or not _thread.is_alive():
                return False
            _waiting.wait(min(left, 0.05))


def _work():
    global _busy, _thread
    while True:
        with _waiting:
            unused, _let_go[:] = _let_go[:], []
            _busy = False
            _waiting.notify_all()
            job = None
            _few()
            if _jobs and not (_halted or _stopped):
                # A build that waits for no other process goes first, and among those one whose
                # model is there goes before one whose model is gone.
                free = [other for other in _jobs if not other.waits] or _jobs
                job = next((other for other in free if other.there()), free[0])
                _busy = True
            elif _thread is threading.current_thread():
                # Nothing to do, or nothing may be done now: the thread ends, and another is started
                # when needed. A build it was in the middle of waits in the queue as it is.
                _thread = None
        # Let go of here, on the thread that has LLVM to itself between two pieces.
        del unused
        if job is None:
            return
        made = None
        try:
            if not job.wanted():
                # Its models are gone, or have their thorough builds from elsewhere.
                _finish(job, None)
                continue
            if job.pieces is None:
                if not cache.has(job.name):
                    job.claimed = cache.claim(job.name)
                    if not job.claimed:
                        # Another process is making it: the builds behind this one go first, and
                        # when all wait for another process, the folder is looked into again shortly.
                        job.waits = True
                        with _waiting:
                            if job in _jobs:
                                _jobs.remove(job)
                                _jobs.append(job)
                            if all(other.waits for other in _jobs) and not (_halted or _stopped):
                                _waiting.wait(_LOOK)
                        continue
                job.waits = False
                # Loaded where the folder has it by now, built and saved where it has not.
                job.library, job.pieces = _pieces(job, job.names)
            # A build that a solve waits for goes first.
            if not jit.let_pass(_ends):
                continue
            _at_work[0] = True
            try:
                next(job.pieces)
            except StopIteration:
                made = job.library
            else:
                if job.claimed:
                    cache.renew(job.name)
            finally:
                _at_work[0] = False
                _at_work[1] += 1
        except Exception:
            # Whoever asked makes the build itself, and meets what stopped this one.
            made = False
        if made is not None:
            _finish(job, made)


def _ends() -> bool:
    return _halted or _stopped


def _finish(job, made) -> None:
    """Take ``job`` from the queue, and give whoever asked what was made."""
    if job.claimed:
        cache.release(job.name)
        job.claimed = False
    others = []
    with _waiting:
        if job in _jobs:
            _jobs.remove(job)
        if made is not None:
            waiting = [function for function in job.there() if not function.library.thorough]
            if made is False:
                for function in waiting:
                    function.ready = False
            elif waiting:
                # Loaded code is pointed at what its one user reads and calls. The same program
                # serves many: the step loop is one text for every model, and each model's loop
                # calls that model's rows. Everyone else who asked gets code of its own.
                waiting[0].ready = made
                others = waiting[1:]
    for function in others:
        function.ready = _another(job, function)
    if made:
        # No process ends in the middle of this build any more; see ``_at_exit``.
        cache.forget_note(_left(job))
    job.library = job.pieces = None


def _pieces(job, names):
    """The Library of ``job`` and the pieces of making it; a build of another speed says so."""
    if job.speed == 2:
        return jit.Library.in_pieces(job.text, names)
    return jit.Library.in_pieces(job.text, names, job.speed)


def _another(job, function):
    """The code of ``job`` once more, for ``function`` alone: loaded from what the build left, without building."""
    try:
        library, pieces = _pieces(job, function.names())
        for _ in pieces:
            pass
        return library
    except Exception:
        return False


def _end(stop) -> None:
    """Let the thread finish the piece of work it is at, and end.

    A fork or an exit in the middle of LLVM's work would leave what LLVM held
    locked for ever, so the wait is not cut short: the signals that Python
    handles are held back for it, and those that arrived are noted in
    ``_arrived``, to be sent again when their handlers can raise.
    """
    global _halted, _stopped
    with _waiting:
        _halted = True
        _stopped = _stopped or stop
        thread = _thread
        _waiting.notify_all()
    if thread is None or thread is threading.current_thread():
        return
    scope = object()
    try:
        interrupts.hold_all(scope)
        # However long the piece takes: a process that ends while LLVM is at work in it crashes.
        while thread.is_alive():
            try:
                thread.join(0.25)
            except BaseException:  # noqa: BLE001 - what another thread raised in this one: the wait goes on
                pass
    finally:
        _arrived.extend(interrupts.release_all(scope))
    _gone(thread)


def _gone(thread) -> None:
    """Wait the moment the system takes to clear away a thread that has ended.

    Python counts the system's threads when a process forks, and warns of a fork
    with more than one.
    """
    place = f"/proc/self/task/{thread.native_id}"
    for _ in range(200):
        if not os.path.exists(place):
            break
        time.sleep(0.0005)


def _at_exit():
    global _ended
    if _ended:
        # Asked by Python and by multiprocessing both, as in a worker that ends as Python ends.
        return
    _ended = True
    with _waiting:
        begun = [job for job in _jobs if job.pieces is not None and job.wanted()]
    for job in begun:
        if job.left is None:
            job.left = cache.note(_left(job)) or {}
    again = [job for job in begun if job.left.get("left") and not job.left.get("long")]
    # Not where the script ends with an error or was stopped: whoever stopped it is not kept waiting.
    stopped = interrupts.stopped or sys.exc_info()[0] is not None \
        or getattr(sys, "last_exc", None) is not None or getattr(sys, "last_type", None) is not None
    too_long = False
    if again and not _stopped and not stopped:
        # These were begun and not made by a process that ended before this one, as by each
        # sample of a study that starts a process for a sample. Left again, they would never be
        # made: this once, Python waits for them, and every later process starts on them.
        began = time.monotonic()
        turn, pieces = began, _at_work[1]
        scope = object()
        try:
            # A signal ends the wait at once. Those that Python handles are held back so that
            # none is raised in the middle of what follows, which lets the thread finish the
            # piece of LLVM's work it is at.
            interrupts.hold_all(scope)
            with _waiting:
                while any(job in _jobs for job in again) and _thread is not None and _thread.is_alive() \
                        and not interrupts.arrived:
                    now = time.monotonic()
                    if now - began >= _PATIENCE:
                        too_long = True
                        break
                    if _at_work[0] or _at_work[1] != pieces:
                        turn, pieces = now, _at_work[1]
                    elif now - turn >= _NO_TURN:
                        # The thread gets no turn: solves on other threads go ahead of it.
                        break
                    _waiting.wait(0.05)
        finally:
            found = interrupts.release_all(scope)
            # Ctrl-C has done what it was pressed for: the wait is over. Whatever else arrived
            # is given again below, to the handler it was meant for.
            _arrived.extend(number for number in found if number != interrupts.SIGINT)
    _end(True)
    # What was claimed and is not made is for another process to make.
    for job in list(_jobs):
        if job.pieces is not None and isinstance(job.left, dict) and not job.left.get("long"):
            # Left once, the next process finishes it. Not made in all the time Python waits
            # for it, it is too long a build for the end of a process, and none waits for it again.
            cache.keep_note(_left(job), {"left": True, "long": too_long and job in again})
        if job.claimed:
            job.claimed = False
            cache.release(job.name)
    arrived, _arrived[:] = _arrived[:], []
    for number in arrived:
        interrupts.again(number)


def _left(job) -> str:
    """The name of the note that says a process ended with the build of ``job`` begun."""
    return f"{job.name[:40]}-left"


def _before_fork():
    # A child made in the middle of LLVM's work would wait for ever for what LLVM held.
    if not _stopped:
        _end(False)
    _for_workers()


class _Worker:
    """Stands for this module among what multiprocessing does in a worker as it starts."""


_worker = None
_asked = None       # the process that asked multiprocessing to end its builds with it


def _for_workers() -> None:
    """Have a worker of multiprocessing end its builds as any process does.

    Such a worker does not always end as Python ends: one that is forked leaves
    without the handlers of ``atexit``, or with none of those its parent had. It
    always runs what multiprocessing itself was asked to run at a worker's end.
    """
    global _worker
    util = sys.modules.get("multiprocessing.util")
    if util is None:
        return
    try:
        if _worker is None:
            _worker = _Worker()
            # A worker forgets as it starts what it was to run at its end; this is run right after.
            util.register_after_fork(_worker, _in_worker)
        process = sys.modules.get("multiprocessing.process")
        if process is not None and process.parent_process() is not None:
            _in_worker(_worker)
    except Exception:  # noqa: BLE001 - the worker then ends as it did, without the wait
        pass


def _in_worker(_) -> None:
    global _asked
    if _asked == os.getpid():
        return
    try:
        sys.modules["multiprocessing.util"].Finalize(None, _at_exit, exitpriority=0)
        _asked = os.getpid()
    except Exception:  # noqa: BLE001
        pass


def _after_fork():
    global _halted
    with _waiting:
        _halted = False
        if _jobs and not _stopped:
            _start()
    arrived, _arrived[:] = _arrived[:], []
    for number in arrived:
        # A signal that arrived while the fork waited for the thread. Python only prints what a
        # step of a fork raises, so it is sent again a moment after the fork is over: its handler
        # then runs once, where it can raise, also while the script waits for its child.
        try:
            later = threading.Timer(0.01, interrupts.again, [number])
            later.daemon = True
            later.start()
        except RuntimeError:
            interrupts.again(number)


def _in_child():
    """A forked child has no thread of builds: it asks again for what it needs."""
    global _waiting, _thread, _busy, _halted, _ended
    _waiting = threading.Condition()
    _thread = None
    _busy = _halted = _ended = False
    del _arrived[:]
    # The builds, and the claims on them, are the parent's.
    del _jobs[:]
    del _let_go[:]
    cache._mine.clear()
    jit._sessions, jit._back_until = set(), 0.0
    _at_work[0] = False
    # A build that another thread of the parent was in the middle of: its thread is not here.
    runtime = sys.modules.get("fullflow.Engine.runtime")
    if runtime is not None:
        runtime.forked()
    else:
        interrupts.forked()


atexit.register(_at_exit)
_for_workers()
if hasattr(os, "register_at_fork"):
    os.register_at_fork(before=_before_fork, after_in_parent=_after_fork, after_in_child=_in_child)
