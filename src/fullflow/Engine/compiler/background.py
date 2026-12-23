"""Thorough builds made on a thread of their own, while the first builds run.

A thorough build is from a tenth of a second to a second of LLVM's work, which
needs nothing of Python. Made on another thread it holds up no solve, and the code
is kept in the folder of kept code as any thorough build is, so that every later
run starts on it. Where several processes solve the same model, as the workers of
a study do, one of them makes the code and the others take it from the folder.

The thread lives only while there is something to build. Before the process forks
and when Python exits, it gives up the build it is in as soon as LLVM returns from
the piece of work it is at, and ends, so that neither happens in the middle of
LLVM's work.
"""

from __future__ import annotations

import atexit
import os
import threading
import time

from . import cache, jit

_waiting = threading.Condition()
_texts = []         # (name of the thorough code, its text) still to build, oldest first
_asked = set()      # names asked for and not yet taken
_made = {}          # name -> the Library, or False where the build failed
_thread = None
_busy = False       # whether the thread is at work on a text
_halted = False     # the thread is to end after the build it is in: a fork is about to happen
_stopped = False    # Python exits: nothing more is built
# Seconds between two looks into the folder for code that another process is making,
_LOOK = 0.2
# and the longest Python waits, when it exits or forks, for LLVM to finish the build it is in.
_PATIENCE = 60.0


def ask(library) -> bool:
    """Have the thorough build of the first build ``library`` made. False when no thread can make it."""
    name = library.name
    with _waiting:
        if _stopped:
            return False
        if name in _asked:
            return True
        _asked.add(name)
        _texts.append((name, library.text))
        if not _start():
            _asked.discard(name)
            _texts.pop()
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


def taken(library):
    """The thorough build asked for ``library``: a Library once it is made, False where it failed, else None."""
    if not _made:
        return None
    name = library.name
    with _waiting:
        made = _made.pop(name, None)
        if made is not None:
            _asked.discard(name)
    return made


def wait(seconds=60.0) -> bool:
    """Wait until every build asked for is made; False when ``seconds`` passed first."""
    until = time.monotonic() + seconds
    with _waiting:
        while _texts or _busy:
            left = until - time.monotonic()
            if left <= 0.0 or _stopped or _thread is None or not _thread.is_alive():
                break
            _waiting.wait(min(left, 0.05))
        return not (_texts or _busy)


def _work():
    global _busy, _thread
    jit.stand_behind()
    while True:
        with _waiting:
            _busy = False
            _waiting.notify_all()
            if not _texts or _halted or _stopped:
                # Nothing to do, or nothing may be done now: the thread ends, and another is started when needed.
                if _thread is threading.current_thread():
                    _thread = None
                return
            name, text = _texts.pop(0)
            _busy = True
        claimed, made = False, False
        try:
            if not cache.has(name):
                claimed = cache.claim(name)
                if not claimed:
                    # Another process is making it: look again shortly, behind the others that wait.
                    time.sleep(_LOOK)
                    with _waiting:
                        _texts.append((name, text))
                    continue
            # Loaded where the folder has it by now, built and saved where it has not.
            made = jit.Library(text)
        except jit.Abandoned:
            # The process forks or exits: the build is begun again when there is a thread again.
            with _waiting:
                _texts.insert(0, (name, text))
            continue
        except Exception:
            # Whoever asked makes the build itself, and meets what stopped this one.
            made = False
        finally:
            if claimed:
                cache.release(name)
        with _waiting:
            _made[name] = made


def _end(stop) -> None:
    """Let the thread finish the build it is in, and end."""
    global _halted, _stopped
    with _waiting:
        _halted = True
        _stopped = _stopped or stop
        thread = _thread
        _waiting.notify_all()
    if thread is not None and thread is not threading.current_thread():
        # It gives up the build it is in as soon as LLVM returns from the piece of work it is at.
        jit.abandon = True
        thread.join(_PATIENCE)
        jit.abandon = False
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


def _before_fork():
    # A child made in the middle of LLVM's work would wait for ever for what LLVM held.
    if not _stopped:
        _end(False)


def _after_fork():
    global _halted
    with _waiting:
        _halted = False
        if _texts and not _stopped:
            _start()


def _in_child():
    """A forked child has no thread of builds: it asks again for what it needs."""
    global _waiting, _thread, _busy, _halted
    _waiting = threading.Condition()
    _thread = None
    _busy = _halted = False
    _texts.clear()
    _asked.clear()
    jit.abandon = False
    jit._front = threading.RLock()


atexit.register(_end, True)
if hasattr(os, "register_at_fork"):
    os.register_at_fork(before=_before_fork, after_in_parent=_after_fork, after_in_child=_in_child)
