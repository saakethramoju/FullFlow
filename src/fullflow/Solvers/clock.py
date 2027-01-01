"""Where the time of a solve went, measured only where ``statistics=True`` asks for it.

The places that are timed call ``enter`` and ``leave`` of the clock that runs, if
one does: what runs at that place, less what runs inside it at another timed
place, is the time of its own. What runs at no timed place is the solver's own.
Without a clock, each place costs one look at ``ACTIVE``.
"""

from __future__ import annotations

import functools
import math
import re
import time

ACTIVE: "Clock | None" = None

COMPILED = ("compiled",)
SAVING = ("saving",)
SOLVER = ("solver",)
MAKING = ("making",)
PRINTING = ("printing",)

_now = now = time.perf_counter
_PACKAGES: dict = {}


def package(thing) -> tuple:
    """The key of the package that ``thing``, a function or a class, comes from."""
    module = getattr(thing, "__module__", None) or getattr(type(thing), "__module__", None) or "builtins"
    top = module.split(".", 1)[0]
    found = _PACKAGES.get(top)
    if found is None:
        found = _PACKAGES[top] = ("package", top)
    return found


class Clock:
    """Own time and entries of each part of one solve."""

    def __init__(self):
        self.own: dict = {}        # key -> seconds of its own
        self.calls: dict = {}      # key -> times it was entered
        self.names: dict = {}      # key -> what it stands for: a component, or the Lookups that called a package
        self.why: dict = {}        # key -> why it ran in Python
        self.lookups: dict = {}    # id of a Lookup -> its keys
        # What was entered and is not left yet: its key, when, and the time of what ran inside it.
        self.keys: list = []
        self.starts: list = []
        self.inner: list = [0.0]   # one more: what ran at the top, outside every part
        self.began = _now()
        self.total = None
        self.previous = None

    def enter(self, key) -> None:
        self.keys.append(key)
        self.inner.append(0.0)
        self.starts.append(_now())

    def leave(self) -> None:
        spent = _now() - self.starts.pop()
        key = self.keys.pop()
        inner = self.inner
        own = self.own
        own[key] = own.get(key, 0.0) + spent - inner.pop()
        calls = self.calls
        calls[key] = calls.get(key, 0) + 1
        inner[-1] += spent

    def add(self, key, seconds, calls=1) -> None:
        """Count ``seconds`` that were timed at the place itself as ``key``'s own, entered ``calls`` times."""
        own = self.own
        own[key] = own.get(key, 0.0) + seconds
        self.calls[key] = self.calls.get(key, 0) + calls
        self.inner[-1] += seconds

    def lookup(self, lookup) -> tuple:
        """(the key of ``lookup``'s own time, the key of its package's), named here the first time."""
        found = self.lookups.get(id(lookup))
        if found is None:
            found = self.lookups[id(lookup)] = (("lookup", id(lookup)), package(lookup.callable))
            self.name(found[0], lookup)
            self.name(found[1], lookup.name)
        return found

    def name(self, key, what) -> None:
        """Say what ``key`` stands for: a component, or a Lookup that called a package."""
        if key[0] == "package":
            self.names.setdefault(key, set()).add(what)
        elif key not in self.names:
            self.names[key] = what

    def stop(self) -> None:
        """End the measurement: what was entered and not left is left now."""
        global ACTIVE
        if self.total is not None:
            return
        while self.keys:
            self.leave()
        self.total = _now() - self.began
        self.own[SOLVER] = self.total - sum(self.own.values())
        if ACTIVE is self:
            ACTIVE = self.previous
            _programs(ACTIVE)

    def rows(self) -> list:
        """(what, seconds, calls, why) of each part, the largest first."""
        rows = []
        for key, seconds in self.own.items():
            kind = key[0]
            if kind == "package":
                lookups = self.names.get(key, ())
                source = "functions of the script" if key[1] == "__main__" else key[1]
                what = f"{source}, from {len(lookups)} Lookup{'s' if len(lookups) != 1 else ''}"
                calls = self.calls.get(key, 0)
            elif kind in ("component", "lookup"):
                what = getattr(self.names.get(key), "name", None) or str(self.names.get(key))
                calls = self.calls.get(key, 0)
            elif kind == "step":
                what, calls = key[1], self.calls.get(key, 0)
            else:
                what = {"compiled": "Compiled code", "saving": "Saving", "solver": "The solver",
                        "making": "Making and checking compiled code", "printing": "Printing"}[kind]
                calls = None
            rows.append((what, max(seconds, 0.0), calls, self.why.get(key, "")))
        rows.sort(key=lambda row: -row[1])
        return rows


def timed(key):
    """A method that is timed as ``key`` where a clock runs."""
    def wrap(function):
        @functools.wraps(function)
        def timed_function(*args, **kwargs):
            clock = ACTIVE
            if clock is None:
                return function(*args, **kwargs)
            clock.enter(key)
            try:
                return function(*args, **kwargs)
            finally:
                clock.leave()
        return timed_function
    return wrap


_CALLED = re.compile(r"; called \d+ times?$")
_RUNS = re.compile(r"^its function runs in Python \((.*)\)$")


def _plainer(reason: str) -> str:
    """A note of ``runtime.python_notes`` without what the table says in its own columns."""
    reason = _CALLED.sub("", reason)
    found = _RUNS.match(reason)
    return found.group(1) if found else reason
SHOWN = 12          # parts shown at most, the largest; the others together in one line
SMALL = 0.01        # and those under this share of the solve


def table(clock: Clock, notes) -> list:
    """(what, seconds or None, share or None, calls, why) of each line of the table "Where the Time Went".

    ``notes`` are the (what, why) of what ran in Python: each goes beside the part of that name,
    or on a line of its own where no time was measured for it.
    """
    why = {what: _plainer(reason) for what, reason in notes}
    total = clock.total or 0.0
    lines, rest, used = [], [], set()
    for what, seconds, calls, reason in clock.rows():
        share = seconds / total if total > 0.0 else 0.0
        reason = reason or why.get(what, "")
        if reason:
            used.add(what)
        if what != "The solver" and (len(lines) >= SHOWN or share < SMALL):
            rest.append((seconds, calls))
            continue
        lines.append((what, seconds, share, calls, reason))
    if rest:
        seconds = sum(item[0] for item in rest)
        calls = sum(item[1] or 0 for item in rest)
        largest = max(item[0] for item in rest) / total if total > 0.0 else 0.0
        size = "under 1% each" if largest < SMALL else f"each {math.ceil(100.0 * largest):.0f}% or less"
        lines.append((f"{len(rest)} more, {size}", seconds, seconds / total if total > 0.0 else 0.0,
                      calls or None, ""))
    for what, reason in why.items():
        if what not in used:
            lines.append((what, None, None, None, reason))
    lines.append(("The solve", total, 1.0, None, ""))
    return lines


def timed_call(clock: Clock, evaluate):
    """``evaluate``, the method of a component, as a function that times it as that component's own."""
    owner = getattr(evaluate, "__self__", None)
    from fullflow.System.Components.Lookup import Lookup

    if owner is None or isinstance(owner, Lookup):
        # A Lookup times itself.
        return evaluate
    key = ("component", id(owner))
    clock.name(key, owner)
    enter, leave = clock.enter, clock.leave

    def timed_evaluate():
        enter(key)
        try:
            return evaluate()
        finally:
            leave()
    return timed_evaluate


def run_component(clock: Clock, evaluate) -> None:
    """Call ``evaluate``, the method of a component, timed as that component's own."""
    owner = getattr(evaluate, "__self__", None)
    if owner is None:
        return evaluate()
    from fullflow.System.Components.Lookup import Lookup

    if isinstance(owner, Lookup):
        # It times itself.
        return evaluate()
    key = ("component", id(owner))
    clock.name(key, owner)
    clock.enter(key)
    try:
        return evaluate()
    finally:
        clock.leave()


def failed(clock, printer) -> None:
    """A solve timed by ``clock`` failed: its table is kept and printed, as for one that ends."""
    if clock is None or clock.total is not None:
        return
    clock.stop()
    printer.times = clock
    try:
        printer.print_python_notes()
    except Exception:
        # The error of the solve is the one to raise.
        pass


def start() -> Clock:
    """A clock for the solve that begins now; the one that ran before goes on once it stops."""
    global ACTIVE
    clock = Clock()
    clock.previous = ACTIVE
    ACTIVE = clock
    _programs(clock)
    return clock


def _programs(clock) -> None:
    from fullflow.Engine import program

    program.timing(clock)
