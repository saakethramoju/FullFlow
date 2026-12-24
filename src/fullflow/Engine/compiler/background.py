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
import threading
import time
import weakref

from . import cache, jit

_waiting = threading.Condition()
_jobs = []          # the builds asked for and not yet made, oldest first
_let_go = []        # code that is no longer used, for the thread to clear away
_thread = None
_busy = False       # whether the thread is at work
_halted = False     # the thread is to end after the piece it is at: a fork is about to happen
_stopped = False    # Python exits: nothing more is built
_interrupted = None     # what stopped the wait for the thread before a fork, to go on its way after it
# Seconds between two looks into the folder for code that another process is making,
_LOOK = 0.2
# and the longest Python waits, when it exits or forks, for LLVM to finish the piece it is at.
_PATIENCE = 60.0
# How many builds wait at most whose model is gone; see ``_Job.wanted``.
_LEFT_BEHIND = 4


class _Job:
    """The thorough build one compiled function asked for."""

    __slots__ = ("asker", "name", "text", "names", "library", "pieces", "claimed", "waits")

    def __init__(self, function):
        library = function.library
        # The function is not kept alive by its build: a model that is gone needs none.
        self.asker = weakref.ref(function)
        self.name = library.name
        self.text = library.text
        self.names = function.names()
        self.library = None
        self.pieces = None
        self.claimed = False
        # Whether another process was found to be making the same code at the last look.
        self.waits = False

    def wanted(self) -> bool:
        """Whether the build is still to be made.

        Not where whoever asked has its thorough build from elsewhere. Where the
        model that asked is gone, the build is made all the same, for the next
        model of the same make and the next run of the script, which take it
        from where it is kept: a study that makes its model anew for each sample
        would otherwise never come to its faster code. It is made once, and only
        a few such builds wait at a time.
        """
        function = self.asker()
        if function is not None:
            return not function.library.thorough
        if self.pieces is not None:
            # Begun: what is left of it is less than what went into it.
            return True
        if cache.has(self.name) or self.name in jit._recent:
            return False
        jobs = list(_jobs)
        behind = [job for job in jobs if job.asker() is None and job.pieces is None]
        if self in behind and behind.index(self) >= _LEFT_BEHIND:
            return False
        return not any(job is not self and job.name == self.name for job in jobs)


def ask(function) -> bool:
    """Have the thorough build of ``function``'s first build made. False when no thread can make it.

    The build is found with ``taken`` when it is made.
    """
    with _waiting:
        if _stopped:
            return False
        function.ready = None
        _jobs.append(_Job(function))
        if not _start():
            _jobs.pop()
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
    with _waiting:
        if _busy and _thread is not None and _thread.is_alive():
            _let_go.extend(libraries)


def wait(seconds=60.0) -> bool:
    """Wait until every build asked for is made; False when ``seconds`` passed first."""
    until = time.monotonic() + seconds
    with _waiting:
        while _jobs or _busy:
            left = until - time.monotonic()
            if left <= 0.0 or _stopped or _thread is None or not _thread.is_alive():
                break
            _waiting.wait(min(left, 0.05))
        return not (_jobs or _busy)


def _work():
    global _busy, _thread
    while True:
        with _waiting:
            unused, _let_go[:] = _let_go[:], []
            _busy = False
            _waiting.notify_all()
            job = None
            if _jobs and not (_halted or _stopped):
                # A model that is there goes before one that is gone.
                job = next((other for other in _jobs if other.asker() is not None), _jobs[0])
                _busy = True
            elif _thread is threading.current_thread():
                # Nothing to do, or nothing may be done now: the thread ends, and another is started
                # when needed. A build it was in the middle of waits in the queue as it is.
                _thread = None
        # Let go of here, on the thread that has LLVM to itself between two pieces.
        del unused
        if job is None:
            return
        if not job.wanted():
            # Its model is gone, or has its thorough build from elsewhere.
            _finish(job, None)
            continue
        made = None
        try:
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
                job.library, job.pieces = jit.Library.in_pieces(job.text, job.names)
            # A build that a solve waits for goes first.
            if not jit.let_pass(_ends):
                continue
            try:
                next(job.pieces)
            except StopIteration:
                made = job.library
            else:
                if job.claimed:
                    cache.renew(job.name)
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
    with _waiting:
        if job in _jobs:
            _jobs.remove(job)
        function = job.asker()
        if function is not None and made is not None and not function.library.thorough:
            function.ready = made
    job.library = job.pieces = None


def _end(stop) -> None:
    """Let the thread finish the piece of work it is at, and end."""
    global _halted, _stopped, _interrupted
    with _waiting:
        _halted = True
        _stopped = _stopped or stop
        thread = _thread
        _waiting.notify_all()
    if thread is None or thread is threading.current_thread():
        return
    until = time.monotonic() + _PATIENCE
    while thread.is_alive():
        left = until - time.monotonic()
        if left <= 0.0:
            break
        try:
            thread.join(min(left, 0.25))
        except BaseException as error:  # noqa: BLE001
            # Ctrl-C, or what a signal raises: the wait goes on, since a fork or an exit in the
            # middle of LLVM's work would leave what LLVM held locked for ever. It goes on its way after.
            _interrupted = error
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
    global _interrupted
    _end(True)
    # What was claimed and is not made is for another process to make.
    for job in list(_jobs):
        if job.claimed:
            job.claimed = False
            cache.release(job.name)
    error, _interrupted = _interrupted, None
    if error is not None:
        raise error


def _before_fork():
    # A child made in the middle of LLVM's work would wait for ever for what LLVM held.
    if not _stopped:
        _end(False)


def _after_fork():
    global _halted, _interrupted
    with _waiting:
        _halted = False
        if _jobs and not _stopped:
            _start()
    error, _interrupted = _interrupted, None
    if error is not None:
        # Ctrl-C, or what a signal raised, arrived while the fork waited for the thread. Python
        # only prints what a step of a fork raises, so it is given to the thread that forked a
        # moment after the fork is over.
        try:
            later = threading.Timer(0.01, _give, [threading.get_ident(), error])
            later.daemon = True
            later.start()
        except RuntimeError:
            raise error from None


def _give(thread, error) -> None:
    """Raise ``error`` in the thread with the number ``thread``, as what interrupted it would have."""
    if isinstance(error, KeyboardInterrupt) and thread == threading.main_thread().ident:
        import _thread as threads

        threads.interrupt_main()
        return
    import ctypes

    kind = type(error)

    def as_it_was(self, *arguments):
        self.args = error.args
        self.__dict__.update(getattr(error, "__dict__", {}))

    try:
        # Python raises a kind of error in another thread, not an error: one of the same
        # kind, by the same name, that takes what the first one held.
        again = type(kind.__name__, (kind,), {"__init__": as_it_was, "__module__": kind.__module__,
                                              "__qualname__": kind.__qualname__})
        again()
    except Exception:
        again = kind
    ctypes.pythonapi.PyThreadState_SetAsyncExc(ctypes.c_ulong(thread), ctypes.py_object(again))


def _in_child():
    """A forked child has no thread of builds: it asks again for what it needs."""
    global _waiting, _thread, _busy, _halted, _interrupted
    _waiting = threading.Condition()
    _thread = None
    _busy = _halted = False
    _interrupted = None
    # The builds, and the claims on them, are the parent's.
    del _jobs[:]
    del _let_go[:]
    cache._mine.clear()
    jit._sessions, jit._back_until = 0, 0.0


atexit.register(_at_exit)
if hasattr(os, "register_at_fork"):
    os.register_at_fork(before=_before_fork, after_in_parent=_after_fork, after_in_child=_in_child)
