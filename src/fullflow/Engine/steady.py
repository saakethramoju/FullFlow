"""Rows of a steady solve: evaluated in Python until compiled code pays for itself."""

from __future__ import annotations

import time

import numpy as np

# A build is expected to take this long, and this much longer for each State and
# attribute a component reads or writes; measured over the steady examples.
_BUILD_SECONDS = 0.03
_BUILD_SECONDS_AN_ITEM = 0.0005
# Solves with compiled rows are timed against solves in Python over this many solves,
_TRIAL = 2
# and the code is kept when its solves take less than this share of the time Python's take.
_FASTER = 0.97
# Compiled code made for values that keep changing between solves is made again this often.
_REBUILDS = 4
# Rows from compiled code and from Python at the point a solve ended may differ by this much
# of the size of the terms a row is made of. Rounding is many times less, also where numbers
# are kept as 32-bit floats; rows of another model are more.
_AGREE = 1e-6
# The size of each row's terms is asked of Python at this many solves on new code: by how far
# its rows change when every unknown is moved by this part of its own size.
_SIZED = 3
_MOVED = 1e-3


def _structure(cache, max_passes, tolerance):
    """What the rows of ``cache`` are made of: the code made for one structure fits no other."""
    return (
        tuple(call.__self__ for call in cache.evaluate_state_callables),
        tuple(cache.iteration_variables),
        tuple(cache.active_component_list),
        tuple(cache.balance_list),
        frozenset(cache._active_sensor_balance_owner_ids),
        frozenset(cache._direct_sensor_balance_owner_ids),
        max_passes,
        tolerance,
    )


def _same_structure(a, b) -> bool:
    if a is None or b is None or len(a) != len(b):
        return False
    for left, right in zip(a, b):
        if type(left) is tuple:
            if type(right) is not tuple or len(left) != len(right) \
                    or any(x is not y for x, y in zip(left, right)):
                return False
        elif left != right:
            return False
    return True


def _rate(solves):
    """Seconds for each evaluation of the rows over ``solves``, a list of (seconds, evaluations)."""
    calls = sum(count for _, count in solves)
    return sum(seconds for seconds, _ in solves) / calls if calls else None


def rows_for(network):
    """The ``SteadyRows`` of ``network``, made when first asked for."""
    rows = network.__dict__.get("_steady_rows")
    if rows is None:
        rows = network._steady_rows = SteadyRows()
    return rows


class SteadyRows:
    """How the rows of one steady network are evaluated, kept from one solve to the next.

    Compiled code gives the numbers Python gives, and making it takes longer than
    a short solve. A network's first solve is therefore always evaluated in Python,
    and so are the next ones until Python has spent as long on its rows as a build
    is expected to take. The code is made at the start of the solve after that.
    Solves with it are then timed against the solves in Python, and it is kept
    when they are the faster ones.
    """

    # Network snapshots need not look inside.
    _holds_no_states = True

    def __init__(self):
        self.compiled = None        # the compiled rows, once made
        self.cache = None           # the last cache of the network, whose findings the next one takes over
        self.asked = 0              # caches made of the network so far,
        self.missed = 0             # and how many in a row could not take over what the one before had found
        self.program = None         # the schedule they were made from
        self.schedule = None        # the schedule the last solve ended with
        self.structure = None       # what the network was made of at its last solve
        self.choice = None          # True: compiled rows are kept; False: Python stays; None: not known yet
        self.reason = None          # why Python stays
        self.python_seconds = 0.0   # time Python has spent on rows of this structure
        self.python_solves = []     # (seconds, evaluations) of the last solves in Python
        self.compiled_solves = []   # the same for the first solves with compiled rows
        self.due = False            # the code is made at this solve's first evaluation
        self.build_seconds = 0.0
        self.rebuilds = 0
        self.varying = set()        # ids of States whose values changed after code was made for them
        self.varying_attributes = {}    # the same for plain attributes: (id(owner), name) -> owner
        self.changes = None         # what the solves found that code must not take as fixed; see ``runtime.Changes``
        self.sizes = None           # how large the terms of each row are, as Python showed; see ``same``
        self.sized = 0              # solves at which that was asked for the code at hand
        self._sized_code = None     # the code they were asked for
        self.aside = []             # code given up for a value it took as fixed, kept for when that value returns
        self.loaded = False         # the buffers hold the network's values
        self.checked = False        # every assumption was checked in this solve
        self.ahead = False          # the buffers hold values the network does not
        self.solves = 0
        self.began = None           # when this solve started
        self.calls = 0              # evaluations of the rows in this solve
        self.used = False           # compiled rows were evaluated in this solve
        self.mixed = False          # this solve changed its way of evaluating part of the way through

    def __reduce__(self):
        # A copy of a network starts without code: the code holds this network's own objects.
        return SteadyRows, ()

    # ---- Between solves --------------------------------------------------------------
    def serve(self, cache, max_passes, tolerance):
        """Start a solve on a new cache of the network; the kept schedule goes with it."""
        self.loaded = self.checked = self.ahead = False
        self.began = time.perf_counter()
        self.calls = 0
        self.mixed = self.used = False
        structure = _structure(cache, max_passes, tolerance)
        if self.structure is not None and not _same_structure(self.structure, structure):
            # Another network than was solved before: what was learned about that one is dropped.
            self.forget()
        self.structure = structure
        if self.changes is not None:
            self.changes.checks += 1
        program = self.program if self.compiled is not None else self.schedule
        if program is None:
            return
        # The order the components were put in is kept from solve to solve, as a transient
        # run keeps it from step to step; an accepted point still has to confirm it.
        key = (cache.version, tuple(map(id, cache.evaluate_state_callables)),
               tuple(map(id, cache.iteration_variables)), max_passes, tolerance)
        cache._engine_evaluation = (key, program)
        if self.compiled is not None:
            self._read_as_it_runs(cache)
            if self.compiled.quick:
                self.compiled.starts(builds=False)
        elif self.choice is None and self.python_seconds >= self.expected(program):
            self.due = True

    def forget(self):
        """Drop the code and what was learned about it."""
        self.compiled = self.program = self.structure = self.schedule = None
        self.choice = self.reason = None
        self.python_seconds = self.build_seconds = 0.0
        self.python_solves = []
        self.compiled_solves = []
        self.rebuilds = 0
        self.due = False
        self.loaded = self.checked = self.ahead = False
        self.varying = set()
        self.varying_attributes = {}
        self.changes = None
        self.aside = []

    def finished(self, cache):
        """A solve ended: keep its schedule and its time, and choose once both ways were timed."""
        from . import runtime

        self.solves += 1
        entry = cache.__dict__.get("_engine_evaluation")
        self.schedule = entry[1] if entry is not None else None
        self.due = False
        if self.began is not None and self.calls and not self.mixed:
            record = (time.perf_counter() - self.began, self.calls)
            if not self.used:
                self.python_solves = (self.python_solves + [record])[-3:]
            elif self.choice is None:
                self.compiled_solves.append(record)
                if len(self.compiled_solves) >= _TRIAL:
                    self._choose()
        self.began = None
        runtime.forget_sources()
        compiled = self.compiled
        if compiled is not None and compiled.quick:
            # No compiled code is running here, so this is where it can be replaced.
            compiled.ran(ending=True)

    # ---- Python's share --------------------------------------------------------------
    def python(self, seconds):
        """Python evaluated the rows once, in ``seconds``."""
        self.calls += 1
        if self.compiled is None:
            self.python_seconds += seconds
        # Python changed what the buffers were loaded from, and ran the model's own code, which
        # may have changed what a component holds: every assumption is checked at the next load.
        self.loaded = False
        self.checked = False

    def touched(self):
        """Python evaluated or changed the network: the buffers no longer hold its values.

        The model's own code may have run, so every assumption is checked at the next load.
        """
        self.loaded = False
        self.checked = False

    def to_python(self):
        """Give the network the values compiled code left, before Python reads or evaluates it."""
        if self.ahead:
            self.ahead = False
            self.loaded = False
            if not self.compiled.store():
                # A value the code holds as fixed changed while it ran: the next load makes new code.
                self.varying |= self.compiled.changed_states()
                self.checked = False

    # ---- Compiled rows ---------------------------------------------------------------
    def expected(self, program):
        """Seconds a build for ``program`` is expected to take."""
        trace = program.trace
        items = sum(map(len, trace.reads.values())) + sum(map(len, trace.writes.values()))
        return _BUILD_SECONDS + _BUILD_SECONDS_AN_ITEM * items

    def rows(self, cache, x, max_passes, tolerance):
        """The rows at ``x`` from compiled code, or None when Python evaluates this point."""
        from . import runtime

        if self.choice is False or not runtime.compiling():
            return None
        if self.compiled is None and not self.due:
            return None
        entry = cache.__dict__.get("_engine_evaluation")
        program = entry[1] if entry is not None else None
        if program is None:
            return None
        if cache.__dict__.get("_engine_suspended"):
            # The solver that takes over from Newton evaluates with component settling. Code
            # whose components are in an order that holds at every point ends at the same values.
            if self.compiled is None or program is not self.program or not self.compiled.schedule_holds:
                return None
        if self.compiled is not None and program is not self.program:
            # The components were put in another order since the code was made.
            self._drop("its components were put in a new order each time code was made for it")
            return None
        if self.compiled is None:
            if not self.calls:
                # Python evaluates this solve's first point. The code is then made from what the
                # model's own code gives its States, not from what a restore left in them.
                return None
            self.due = False
            # The solve that makes the code also runs it for the first time: it is timed for neither way.
            self.mixed = True
            if self._build(cache, max_passes, tolerance) is None:
                return None
        if not self.loaded and not self._load(cache, max_passes, tolerance):
            return None
        compiled = self.compiled
        rows = compiled.residual(x)
        self.ahead = True
        if rows is None:
            # A point the code cannot evaluate, such as one where a component stops with an error.
            return None
        if (compiled.python_steps or compiled.load_steps) and compiled.changed_while_running():
            # A component that runs in Python gave a State another value than the code took as
            # fixed: these rows are not the model's. Python evaluates the point, and new code is made.
            self.ahead = False
            self.loaded = self.checked = False
            self.mixed = True
            return None
        self.calls += 1
        self.used = True
        return rows

    def _read_as_it_runs(self, cache):
        """Tell a cache what earlier solves saw change; a steady solve may start with a new cache."""
        from . import runtime

        if self.varying:
            cache.__dict__.setdefault("_varying_states", set()).update(self.varying)
        if self.varying_attributes:
            cache.__dict__.setdefault("_varying_attributes", {}).update(self.varying_attributes)
        if self.changes is None:
            self.changes = runtime.Changes()
        cache._changes = self.changes

    def _build(self, cache, max_passes, tolerance):
        from . import runtime
        from .compiler import jit

        if not jit.available():
            self.choice = False
            self.reason = "llvmlite is not installed, so nothing is compiled"
            return None
        began = time.perf_counter()
        self._read_as_it_runs(cache)
        compiled = runtime.built_program(cache, max_passes, tolerance)
        self.build_seconds += time.perf_counter() - began
        if compiled is None:
            self.choice = False
            self.reason = cache.__dict__.get("_compiled_reason") or "it could not be compiled"
            return None
        self.compiled = compiled
        self.program = cache._engine_evaluation[1]
        self.compiled_solves = []
        self.loaded = self.checked = False
        return compiled

    def _load(self, cache, max_passes, tolerance):
        """Read the network's values into the buffers; False when Python evaluates instead."""
        from . import runtime
        from .compiler.program import compiled_transient

        compiled = self.compiled
        if compiled.cache is not cache:
            compiled.serve(cache, self.program)
        if compiled.load(0.0, every=not self.checked):
            self.loaded = self.checked = True
            return True
        if not self.calls and not compiled.stale:
            # The model's own code may put back what the code was made for, as it does after a
            # restore: Python evaluates this solve's first point, and the code is asked again.
            return False
        self.mixed = True
        # Code made before for the values the model has now takes the place of new code.
        if self._fitting_again(cache, compiled):
            return True
        # A value the code was made for has changed. What changes is read by the next code
        # as it runs; changes of another kind make new code a few times at most.
        if runtime.read_what_changed(cache, compiled):
            self.varying.update(cache.__dict__.get("_varying_states", ()))
            self.varying_attributes.update(cache.__dict__.get("_varying_attributes", ()))
        else:
            self.rebuilds += 1
            if self.rebuilds > _REBUILDS:
                self._stay("the model changed between solves each time code was made for it")
                return False
        if compiled.fits_again:
            self.aside.append(compiled)
            del self.aside[:-runtime._ASIDE]
        cache.__dict__.pop("_compiled_transient", None)
        began = time.perf_counter()
        with runtime.building():
            compiled = compiled_transient(cache, self.program)
        self.build_seconds += time.perf_counter() - began
        if compiled is None or not compiled.load(0.0):
            self._stay(cache.__dict__.get("_compiled_reason") or "its values changed while they were read")
            return False
        self.compiled = compiled
        self.loaded = self.checked = True
        return True

    def _fitting_again(self, cache, given_up):
        """Use code that was set aside and fits the model as it is now; see ``runtime.set_aside``.

        ``given_up`` is the code that no longer fits. It is set aside in its turn.
        """
        from . import runtime

        found = None
        for other in reversed(self.aside):
            if other.program is not self.program or other.stale:
                continue
            other.serve(cache, self.program)
            if other.load(0.0):
                found = other
                break
        self.aside = [other for other in self.aside
                      if other is not found and other is not given_up and other.program is self.program]
        if found is None:
            return False
        if not given_up.stale:
            self.aside.append(given_up)
            del self.aside[:-runtime._ASIDE]
        self.compiled = found
        self.loaded = self.checked = True
        return True

    def _drop(self, reason):
        """Let go of code that no longer fits; after a few times Python stays, for ``reason``."""
        self.to_python()
        self.compiled = self.program = None
        self.loaded = self.checked = False
        self.mixed = True
        self.rebuilds += 1
        if self.rebuilds > _REBUILDS:
            self.choice = False
            self.reason = reason
        elif self.choice is not False:
            # Made again at the next solve.
            self.choice = None
            self.compiled_solves = []

    def _stay(self, reason):
        """Python evaluates this network from now on, for ``reason``."""
        self.to_python()
        self.compiled = self.program = None
        self.loaded = self.checked = False
        self.mixed = True
        self.choice = False
        self.reason = reason

    @staticmethod
    def agree(compiled, python) -> bool:
        """Whether scaled rows from compiled code are the rows Python gives at the same point.

        They differ where numbers are rounded another way, by far less than ``_AGREE``.
        """
        compiled, python = np.asarray(compiled, dtype=float), np.asarray(python, dtype=float)
        if compiled.shape != python.shape:
            return False
        return bool(np.max(np.abs(compiled - python), initial=0.0) <= _AGREE)

    def moved(self, x, lower, upper):
        """A point near ``x`` at which Python is asked how large the terms of its rows are; None once it is known.

        Every unknown is moved by about ``_MOVED`` of its size, each by another amount, so
        that the terms of a row do not cancel in what the move does to it.
        """
        if self._sized_code is not self.compiled:
            self._sized_code, self.sizes, self.sized = self.compiled, None, 0
        if self.sized >= _SIZED:
            return None
        x = np.asarray(x, dtype=float)
        step = _MOVED * np.maximum(np.abs(x), 1.0) * (0.5 + (0.6180339887498949 * np.arange(1, len(x) + 1)) % 1.0)
        there = x + step
        over = there > upper
        there[over] = x[over] - step[over]
        if np.any(there < lower):
            return None
        return there

    def same(self, found, rows, there=None, scaled=None):
        """Whether the rows compiled code gave where a solve ended are the rows Python gives there.

        ``found`` are the compiled rows and ``rows`` Python's. They differ by how numbers
        are rounded, which is little against the terms a row is made of and can be much
        against the row itself, which is near zero at a solution. How large the terms
        are is asked of Python alone, never of the code that is being checked: ``there``
        holds the rows of both at the point ``moved`` gave, where they are compared too.
        The sizes found at the first solves are kept for the later ones. While none are
        known, ``scaled`` rows of both are compared as the solver scaled them.
        """
        found, rows = np.asarray(found, dtype=float), np.asarray(rows, dtype=float)
        if found.shape != rows.shape:
            return False
        if self._sized_code is not self.compiled:
            self._sized_code, self.sizes, self.sized = self.compiled, None, 0
        if there is not None:
            code, python = (np.asarray(part, dtype=float) for part in there)
            if code.shape == rows.shape == python.shape and np.all(np.isfinite(python)) and np.all(np.isfinite(rows)):
                size = np.abs(python - rows) / _MOVED + np.maximum(np.abs(python), np.abs(rows))
                self.sizes = size if self.sizes is None or self.sizes.shape != size.shape else np.maximum(self.sizes, size)
                self.sized += 1
                if not np.all(np.abs(code - python) <= _AGREE * np.maximum(self.sizes, np.finfo(float).tiny)):
                    return False
        if self.sizes is None or self.sizes.shape != rows.shape:
            return scaled is None or self.agree(*scaled)
        size = np.maximum(np.maximum(self.sizes, np.abs(rows)), np.finfo(float).tiny)
        return bool(np.all(np.abs(found - rows) <= _AGREE * size))

    def refused(self):
        """The rows a solve with compiled code ended on are not the rows Python gives there."""
        self._stay("a solve ended on compiled rows that were not the rows Python gives at that point")
        self.used = False

    def _choose(self):
        """Keep the compiled rows when solves with them take less time than solves in Python."""
        python, compiled = _rate(self.python_solves), _rate(self.compiled_solves)
        if python is None or compiled is None or compiled < _FASTER * python:
            self.choice = True
            return
        self._stay(f"with compiled rows a solve takes {1e6 * compiled:.0f} us for each evaluation, "
                   f"against {1e6 * python:.0f} us in Python")

    def proven(self) -> bool:
        """True when the code in use shows that the components' order holds at every point."""
        return self.compiled is not None and self.choice is not False and bool(self.compiled.schedule_holds)

    def notes(self) -> list:
        """(what, why) lines for the solver summary about what Python evaluated instead of compiled code.

        Empty while the solves are too short for a build to pay: nothing was tried then.
        """
        from . import runtime

        if not (runtime.SCHEDULED and runtime.COMPILED):
            return []
        if runtime.numpy_raises():
            return [("The whole model", runtime._NUMPY_RAISES)]
        if self.choice is False:
            return [("The whole model", str(self.reason))]
        compiled = self.compiled
        if compiled is None:
            return []
        notes = []
        for index, reason in compiled.python_steps.items():
            names = ", ".join(component.name for component in compiled._step_components(index))
            notes.append((names or f"step {index}", str(reason)))
        seen = set()
        for record in compiled.outside:
            component = record.component
            if id(component) in seen:
                continue
            seen.add(id(component))
            reason = compiled.layout.outside_reasons.get(id(component), "its function could not be read")
            notes.append((component.name, f"its function runs in Python ({reason})"))
        return notes
