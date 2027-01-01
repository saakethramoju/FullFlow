"""Rows of a steady solve: evaluated in Python until the evaluator's operations pay for themselves."""

from __future__ import annotations

import time

import numpy as np

# Python evaluates the rows until it has spent as long as the evaluator takes to write its
# operations: its library and its Python are loaded once in a process, each class is read
# once, and the components are given their places.
# Measured on the steady examples and chains of cells.
_READY_FIRST = 0.003
_READY_SECONDS = 0.001
_READY_SECONDS_A_CLASS = 0.002
_READY_SECONDS_A_COMPONENT = 0.00004
# Operations written for values that keep changing between solves are written again this often.
_REBUILDS = 4
# Operations given up for a value they took as fixed are kept for when that value returns, this many.
_ASIDE = 6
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
        self.due = False            # the code is made at this solve's first evaluation
        self.rebuilds = 0
        self.varying = set()        # ids of States whose values changed after code was made for them
        self.varying_attributes = {}    # the same for plain attributes: (id(owner), name) -> owner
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
        self.left = False           # the evaluator that comes with the package left this structure
        self.colored = None         # the ColoredJacobian of the last solve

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
        elif self.choice is None and self.python_seconds >= self.expected_ready(program) and self._ready():
            self.due = True

    def forget(self):
        """Drop the code and what was learned about it."""
        self.compiled = self.program = self.structure = self.schedule = None
        self.choice = self.reason = None
        self.python_seconds = 0.0
        self.rebuilds = 0
        self.due = False
        self.loaded = self.checked = self.ahead = False
        self.varying = set()
        self.varying_attributes = {}
        self.aside = []
        self.left = False
        self.colored = None

    def colored_for(self, pattern, unknowns, rows):
        """The colored Jacobian of the last solve, where it was made for the same ``pattern``.

        The pattern is traced at every solve, since rows may read other States at another
        point; its colors are worked out again only where it changed.
        """
        kept = self.colored
        if kept is None or pattern is None or kept.pattern.shape != (rows, unknowns) \
                or not np.array_equal(kept.pattern, pattern):
            return None
        return kept

    def finished(self, cache):
        """A solve ended: keep its schedule."""
        from . import runtime

        self.solves += 1
        entry = cache.__dict__.get("_engine_evaluation")
        self.schedule = entry[1] if entry is not None else None
        self.due = False
        self.began = None
        runtime.forget_sources()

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
                # A value the code holds as fixed changed while it ran: the next load writes new operations.
                self.checked = False

    # ---- Compiled rows ---------------------------------------------------------------
    def rows(self, cache, x, max_passes, tolerance):
        """The rows at ``x`` from compiled code, or None when Python evaluates this point."""
        from . import runtime

        if self.choice is False or not runtime.compiling():
            return None
        entry = cache.__dict__.get("_engine_evaluation")
        program = entry[1] if entry is not None else None
        if self.compiled is None and not self.due:
            # The library is loaded only once it may be used.
            if program is None or self.choice is not None \
                    or self.python_seconds < self.expected_ready(program) or not self._ready():
                return None
            # Python has spent as long on this network as the evaluator takes to write its operations.
            self.due = True
        if program is None:
            return None
        if cache.__dict__.get("_engine_suspended"):
            # The solver that takes over from Newton evaluates with component settling. Code
            # whose components are in an order that holds at every point ends at the same values.
            if self.compiled is None or program is not self.program:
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
        # What the evaluation starts from, for Python to start from where it stops.
        kept = compiled.buffers["values"].copy(), compiled.buffers["work"].copy()
        rows = compiled.residual(x)
        self.ahead = True
        if rows is None:
            # A point the code cannot evaluate, such as one where a component stops with an error,
            # or a loop of components that does not settle. Python evaluates it from the same values.
            compiled.buffers["values"][:], compiled.buffers["work"][:] = kept
            return None
        self.calls += 1
        self.used = True
        return rows

    def _read_as_it_runs(self, cache):
        """Tell a cache what earlier solves saw change; a steady solve may start with a new cache."""
        if self.varying:
            cache.__dict__.setdefault("_varying_states", set()).update(self.varying)
        if self.varying_attributes:
            cache.__dict__.setdefault("_varying_attributes", {}).update(self.varying_attributes)

    def expected_ready(self, program):
        """Seconds the evaluator that comes with the package is expected to take to write ``program``.

        Each class is read once, and each component is then given its places.
        """
        from . import runtime

        components = program.components
        classes = len({type(component) for component in components})
        first = 0.0 if runtime._ready_library is not None else _READY_FIRST
        return first + _READY_SECONDS + _READY_SECONDS_A_CLASS * classes + _READY_SECONDS_A_COMPONENT * len(components)

    def _ready(self):
        """Whether the evaluator that comes with the package may take this network: nothing is waited for."""
        from . import runtime

        return self.reason is None and not self.left and runtime.ready_at_hand()

    def _build(self, cache, max_passes, tolerance):
        from . import runtime

        self._read_as_it_runs(cache)
        compiled = runtime._ready_program(cache, max_passes, tolerance)
        if compiled is None:
            # Python evaluates this structure's rows.
            self.left = True
            self.choice = False
            self.reason = cache.__dict__.get("_ready_reason") or "the evaluator does not take it"
            return None
        return self._made(cache, compiled)

    def _made(self, cache, compiled):
        """Take ``compiled`` for the rows from now on."""
        self.compiled = compiled
        self.program = cache._engine_evaluation[1]
        self.loaded = self.checked = False
        # There at once, and no slower than Python at any size: nothing to weigh.
        self.choice = True
        return compiled

    def _load(self, cache, max_passes, tolerance):
        """Read the network's values into the buffers; False when Python evaluates instead."""
        from . import runtime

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
        # Operations written before for the values the model has now take the place of new ones.
        if self._fitting_again(cache, compiled):
            return True
        # A value the operations were written for has changed: they are written again a few times at most.
        self.rebuilds += 1
        if self.rebuilds > _REBUILDS:
            self._stay("the model changed between solves each time code was made for it")
            return False
        self.aside.append(compiled)
        del self.aside[:-_ASIDE]
        cache.__dict__.pop("_compiled_transient", None)
        # The evaluator writes its operations again, for the model as it is now.
        compiled = runtime._ready_program(cache, max_passes, tolerance)
        if compiled is None or not compiled.load(0.0):
            self._stay(cache.__dict__.get("_compiled_reason") or "its values changed while they were read")
            return False
        self.compiled = compiled
        self.program = compiled.program
        self.loaded = self.checked = True
        return True

    def _fitting_again(self, cache, given_up):
        """Use operations that were set aside and fit the model as it is now.

        ``given_up`` is the code that no longer fits. It is set aside in its turn.
        """
        found = None
        for other in reversed(self.aside):
            if other.program is not self.program:
                continue
            # The evaluator's operations fit again where all that decided them is what it was.
            other.stale = False
            other.serve(cache, self.program)
            if other.load(0.0):
                found = other
                break
        self.aside = [other for other in self.aside
                      if other is not found and other is not given_up and other.program is self.program]
        if found is None:
            return False
        self.aside.append(given_up)
        del self.aside[:-_ASIDE]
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

    def proven(self) -> bool:
        """True when the code in use shows that the components' order holds at every point."""
        return self.compiled is not None and self.choice is not False

    def notes(self) -> list:
        """(what, why) lines for the solver summary about what Python evaluated instead of compiled code.

        Empty while the solves are too short for a build to pay: nothing was tried then.
        """
        from . import runtime

        if not (runtime.SCHEDULED and runtime.COMPILED) or runtime.held_in_python():
            return []
        if runtime.numpy_raises():
            return [("The whole model", runtime._NUMPY_RAISES)]
        if self.choice is False:
            return [("The whole model", str(self.reason))]
        compiled = self.compiled
        if compiled is None:
            return []
        notes = []
        seen = set()
        for record in compiled.outside:
            component = record.component
            why = getattr(record, "why", None)
            if why is not None:
                notes.append((component.name, f"{record.what} in Python ({why})"))
                continue
            if id(component) in seen:
                continue
            seen.add(id(component))
            reason = compiled.layout.outside_reasons.get(id(component), "its function could not be read")
            notes.append((component.name, f"its function runs in Python ({reason})"))
        return notes
