"""Ctrl-C held back for a short while, and given when that is over.

Python raises Ctrl-C at the next instruction it runs. Where that is the first
line of a call that compiled code makes back into Python, or a line of the
function that frees something a library made, nothing can catch it: Python
prints it and goes on. While compiled code that calls back runs, and while code
is made or thrown away, the interrupt is noted instead, and handed to the
handler that was in place as soon as that is over.
"""

from __future__ import annotations

import signal
import threading

try:
    # The functions themselves: the ones of ``signal`` turn every number into a name first.
    import _signal as _low
except ImportError:
    _low = signal

# Whether a signal arrived that is held back and not yet given: looked at where every moment counts.
arrived = False
# Whether the last solve of this process was ended by Ctrl-C or by a request to end the process.
stopped = False


_SIGINT = int(signal.SIGINT)
SIGINT = _SIGINT


class _Held:
    """Stands in for the handler of Ctrl-C, for the scope that put it there."""

    __slots__ = ("old", "scope", "signal")

    def __init__(self, old, scope) -> None:
        self.old = old
        self.scope = scope
        self.signal = None

    def __call__(self, signum, frame) -> None:
        global arrived
        self.signal = (signum, frame)
        arrived = True


def hold(scope) -> None:
    """Hold Ctrl-C back for ``scope`` until ``release(scope)``, in the main thread only.

    Call it inside the ``try`` whose ``finally`` calls ``release``. What is held
    is told from the handler that is in place, so nothing is left behind wherever
    an error cuts this short. A hold inside another one leaves the outer one be.
    """
    if threading.current_thread() is not threading.main_thread():
        return
    try:
        old = _low.getsignal(_SIGINT)
        if callable(old) and type(old) is not _Held:
            _low.signal(_SIGINT, _Held(old, scope))
    except (ValueError, OSError):
        pass


def held(scope) -> bool:
    """Whether Ctrl-C arrived while ``scope``, or a scope around it, holds it back."""
    try:
        handler = _low.getsignal(_SIGINT)
    except (ValueError, OSError):
        return False
    return type(handler) is _Held and handler.signal is not None


def release(scope) -> None:
    """Put the handler back that ``hold(scope)`` replaced, and give it what arrived meanwhile."""
    if threading.current_thread() is not threading.main_thread():
        return
    global arrived
    try:
        handler = _low.getsignal(_SIGINT)
    except (ValueError, OSError):
        return
    if type(handler) is not _Held or handler.scope is not scope:
        return
    _low.signal(_SIGINT, handler.old)
    if handler.signal is not None:
        signum, frame = handler.signal
        handler.signal = None
        arrived = False
        handler.old(signum, frame)


def _numbers():
    """The numbers of the signals of this system, found once."""
    global _all
    if _all is None:
        _all = tuple(sorted(int(number) for number in signal.valid_signals()))
    return _all


_all = None


def hold_all(scope) -> None:
    """Hold back every signal that Python handles until ``release_all(scope)``, in the main thread only.

    For a stretch that must not be cut short, as the wait for LLVM before a
    fork or the lines that switch the collector off and on around a build:
    what a handler raises there has nowhere to go, or leaves something half
    done.
    """
    if threading.current_thread() is not threading.main_thread():
        return
    for number in _numbers():
        try:
            old = _low.getsignal(number)
            if callable(old) and type(old) is not _Held:
                _low.signal(number, _Held(old, scope))
        except (ValueError, OSError, RuntimeError):
            continue


def release_all(scope) -> list:
    """Put back the handlers that ``hold_all(scope)`` replaced; the signals that arrived meanwhile.

    They are for whoever held them to send again (``again``), at a point where
    their handlers can raise.
    """
    global arrived
    found = []
    if threading.current_thread() is not threading.main_thread():
        return found
    for number in _numbers():
        try:
            handler = _low.getsignal(number)
            if type(handler) is _Held and handler.scope is scope:
                _low.signal(number, handler.old)
                if handler.signal is not None:
                    found.append(number)
        except (ValueError, OSError, RuntimeError):
            continue
    if found:
        # They are no longer held: whoever held them sends them again.
        arrived = False
    return found


def forked() -> None:
    """In a child that was forked while another thread held signals back: nothing holds them there.

    The thread that held them is not in the child, and would never give them back.
    """
    global arrived
    for number in _numbers():
        try:
            handler = _low.getsignal(number)
            if type(handler) is _Held:
                _low.signal(number, handler.old)
        except (ValueError, OSError, RuntimeError):
            continue
    arrived = False


def later(numbers) -> None:
    """Send the main thread each signal of ``numbers`` once more, a moment from now.

    For what arrived while something was freed where Python only prints what is raised,
    as in ``__del__``: its handler then runs where it can raise.
    """
    for number in numbers:
        try:
            timer = threading.Timer(0.01, again, [number])
            timer.daemon = True
            timer.start()
        except RuntimeError:
            again(number)


def again(number) -> None:
    """Send the main thread the signal ``number`` once more, so that its handler runs where it can raise."""
    try:
        signal.pthread_kill(threading.main_thread().ident, number)
    except (AttributeError, ValueError, OSError):
        try:
            signal.raise_signal(number)
        except (ValueError, OSError):
            pass
