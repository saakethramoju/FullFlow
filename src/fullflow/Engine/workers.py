"""Call a function at many points, here or in several processes at once, with the same results."""

from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from functools import partial
import multiprocessing
import pickle
import sys
from types import CodeType, FunctionType, MethodType, ModuleType

import numpy as np

from fullflow.Exceptions import FullFlowError
from fullflow.Solvers.state_copy import NetworkStateSnapshot, field_names
from fullflow.System.Network import Network
from fullflow.System.State import State

_VALUES = frozenset((float, int, bool, str))
# How closely two processes, or a study and its file, have to agree at the point where they are compared.
_AGREE = 1e-6
# A difference that is smaller than this is rounding, whatever the value.
_NOTHING = 1e-12


class WorkerError(FullFlowError, RuntimeError):
    """Processes that work on a study could not start, or do not give the numbers of this one."""


def names_read(code: CodeType) -> set[str]:
    """The names that ``code`` and the functions written inside it look up."""
    names = set(code.co_names)
    for constant in code.co_consts:
        if isinstance(constant, CodeType):
            names |= names_read(constant)
    return names


def _reached(*roots) -> tuple[list[Network], list[State]]:
    """The Networks and States that some functions can reach: by name, in a closure, or through what those hold.

    They come in the same order in every process that runs the same script.
    """
    networks, states, seen = [], [], set()

    def visit(item, depth):
        if id(item) in seen or isinstance(item, (type, ModuleType)) or type(item) in _VALUES:
            return
        seen.add(id(item))
        if isinstance(item, Network):
            networks.append(item)
        elif isinstance(item, State):
            states.append(item)
            visit(item._expr, depth)
        elif isinstance(item, partial):
            visit(item.func, depth)
            visit((item.args, item.keywords), depth)
        elif isinstance(item, MethodType):
            visit(item.__func__, depth)
            visit(item.__self__, depth)
        elif isinstance(item, FunctionType):
            for cell in item.__closure__ or ():
                try:
                    visit(cell.cell_contents, depth)
                except ValueError:      # not filled yet
                    pass
            if (item.__module__ or "").partition(".")[0] in _LIBRARIES:
                return
            for name in sorted(names_read(item.__code__)):
                if name in item.__globals__:
                    visit(item.__globals__[name], depth)
        elif isinstance(item, dict):
            visit(tuple(item.values()), depth)
        elif isinstance(item, (list, tuple, set)):
            if len(item) < 10_000:
                for part in item:
                    visit(part, depth)
        elif isinstance(getattr(item, "network", None), Network):
            visit(item.network, depth)
        elif depth:
            for name in field_names(item):
                visit(getattr(item, name, None), depth - 1)

    for root in roots:
        visit(root, 2)
    return networks, states


def networks_of(function) -> list[Network]:
    """The Networks that ``function`` can reach."""
    return _reached(function)[0]


_LIBRARIES = frozenset(sys.stdlib_module_names) - {"__main__"} | {"numpy", "scipy", "h5py", "fullflow"}


class Start:
    """What the States that a function works with hold, to begin a solve from it again, also in another process.

    They are the States of its Networks, and those that only the function or an expression reads.
    """

    def __init__(self, function):
        self.networks = networks_of(function)
        states = [state for network in self.networks
                  for state in NetworkStateSnapshot.capture(network, model_only=True).states]
        known = {id(state) for state in states}
        loose = _reached(function, *(state._expr for state in states))[1]
        states += [state for state in loose if id(state) not in known]
        self.states = [state for state in states if state._expr is None and type(state._value) in _VALUES]

    def read(self):
        return [state._value for state in self.states]

    def put(self, values):
        if len(values) != len(self.states):
            raise WorkerError("A worker did not build the same Network as this process: it has other States.")
        for state, value in zip(self.states, values):
            if state._value != value:
                state.value = value


def call_all(function, points, start, begin, stop):
    """Yield ``(result, error)`` of ``function(**point)`` for each point in turn; one of the two is None.

    Where the function solves a Network, the first point begins from ``begin`` and each
    of the others from the last one that worked. An error that ``stop`` is true for is the last.
    """
    if begin is not None:
        start.put(begin)
    for point in points:
        try:
            result = function(**point)
        except Exception as error:
            yield None, error
            if stop(error):
                return
            if begin is not None:
                start.put(begin)
        else:
            if begin is not None:
                begin = start.read()
            yield result, None


# What a worker process keeps from one job to the next: the function it was compared for, and its Networks.
_ready = {}


def agree(mine, theirs):
    """Whether two runs at the same point gave the same numbers, but for the last digits."""
    if not isinstance(mine, dict) or not isinstance(theirs, dict):
        return True
    if not set(theirs) <= set(mine):
        return False
    for name in theirs:
        try:
            a, b = np.asarray(mine[name], dtype=float), np.asarray(theirs[name], dtype=float)
        except (TypeError, ValueError):
            if not np.array_equal(mine[name], theirs[name]):
                return False
            continue
        if a.shape != b.shape:
            return False
        size = np.abs(b[np.isfinite(b)]).max(initial=0.0)
        if not np.allclose(a, b, rtol=0.0, atol=max(_AGREE * size, _NOTHING), equal_nan=True):
            return False
    return True


def _job(function, points, begin, stop, check):
    """``call_all`` in a worker, which is compared with the process that asked at its first job."""
    if not _ready:
        start = Start(function)
        point, before, expected = check
        (result, error), = call_all(function, [point], start, before, stop)
        if error is not None or not agree(result, expected):
            what = f"{type(error).__name__}: {error}" if error is not None else f"{result} and not {expected}"
            raise WorkerError(
                f"A worker does not give the numbers of this process: at {point} it gives {what}. A worker runs "
                'the script again without what is under `if __name__ == "__main__":`, so whatever the function '
                "uses has to be set above that line or inside the function."
            )
        _ready["start"] = start
    found = call_all(function, points, _ready["start"], begin, stop)
    return [(result, error if error is None or _travels(error) else RuntimeError(f"{type(error).__name__}: {error}"))
            for result, error in found]


def _travels(error):
    """Whether ``error`` can be sent to another process."""
    try:
        pickle.loads(pickle.dumps(error))
        return True
    except Exception:
        return False


def refuse_in_a_worker(workers):
    """Stop where a worker that runs the script again comes to the line that started it."""
    if workers > 1 and getattr(multiprocessing.current_process(), "_inheriting", False):
        raise WorkerError(_GUARD)


_GUARD = ('Several workers run the script again to get at its functions. Put the line that starts them, and whatever '
          'should run only once, under `if __name__ == "__main__":`.')


def run_jobs(function, jobs, workers, stop):
    """Give each ``(key, points, begin, check)`` of ``jobs`` to a worker and yield ``(key, results)`` as they come.

    ``jobs`` may work out each job when it is asked for. ``check`` is a point, what the
    States held before it, and what this process found there.
    """
    try:
        pickle.dumps(function)
    except Exception as error:
        raise WorkerError(
            "With more than one worker the function has to be one that is written at the top of a file, "
            f"and not a lambda or a function inside another: {error}"
        ) from error
    # A new process, and no copy of this one: a copy can wait for ever inside SciPy.
    pool = ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"))
    jobs, running, more = iter(jobs), {}, True
    try:
        while more or running:
            while more and len(running) < 2 * workers:
                job = next(jobs, None)
                more = job is not None
                if more:
                    key, points, begin, check = job
                    running[pool.submit(_job, function, points, begin, stop, check)] = key
            done, _ = wait(running, return_when=FIRST_COMPLETED) if running else ((), ())
            for future in done:
                yield running.pop(future), future.result()
    except BrokenProcessPool as error:
        raise WorkerError(f"A worker stopped before it was done. {_GUARD}") from error
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
