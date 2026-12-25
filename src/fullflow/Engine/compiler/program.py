"""Compiled residuals and exact Jacobians for a scheduled network."""

from __future__ import annotations

import array
import collections
import ctypes
import itertools
import math
import operator
import os
import sys
import time
import types
from contextlib import contextmanager

import numpy as np

from fullflow.Engine import interrupts
from fullflow.Engine import trace as tracing
from fullflow.Solvers.linearization import checkpoints
from fullflow.System.Component import Component
from fullflow.System.State import State

from . import background, cache, image, jit
from .context import (_MISSING, Context, ItemKinds, Layout, NumberKind, Own, TableShape, _Namespace, check,
                      number_kind, put, value_kind)
from .emit import DP, I32, I64, Array, Emitter, Scalar, Unsupported, scrap
from .library import Library
from .reader import Reader, _regions, describe
from . import dependence, drivers, kernel, outside

# Directions differentiated together in one call.
LANES = 8
# Relative step of a difference of the rows, as ``ColoredJacobian`` takes it.
_DIFFERENCE = 2.220446049250313e-16 ** (1.0 / 3.0)

_STEP_TYPE = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_int64, ctypes.c_void_p)

# Values of a State that are one number.
_NUMBERS = (float, np.float64)
# A first build is replaced by its thorough build, which is made on a thread of its own
# while the solves go on. It is asked for once the first build has lost this share of the
# time the thorough build takes: in the middle of a solve,
_WITHIN = 0.5
# and where a solve starts, since code that is run again is likely to be run many times.
_SOON = 0.1
# In the middle of a first solve the build must also be expected to take no more than this
# share of the time the solve still has to go.
_OUTLASTS = 0.5
# Where no thread can make it, it is made between two calls of the code once the first
# build has lost all of that time: it is then likely to run as long again, and the build
# pays for itself. This is the share of the time it runs that a thorough build would save,
# for a quick build and for a tidy one,
_LOST = 0.67
_LOST_TIDY = 0.2
# and this is how many times as long as its first build the thorough build takes, for the
# rows of a model, whose first build is tidy, for a step loop and for another entry,
_THOROUGH = {"rows": 2.5, "loop": 20.0, "entry": 5.0}
# for rows whose first build was a quick one,
_THOROUGH_QUICK_ROWS = 8.0
# or how many seconds it takes for each character of the program, where the first build
# was loaded and not timed.
_SECONDS_A_CHARACTER = {"rows": 0.45e-6, "loop": 1.3e-6, "entry": 0.35e-6}
# Where in the ``scalars`` buffer the rows count their evaluations, and the rows with derivatives theirs.
_EVALUATIONS = (2, 3)
# How much of what the steps in Python hold is compared after every call of one: so many
# numbers, names and items of lists, dictionaries and arrays. The rest is compared where a
# stretch of steps ends.
_SMALL = 256
# How many items a list or a dictionary may hold that the code took as fixed, to be looked
# at after every call of a step in Python.
_SMALL_GUARD = 32
# What a model is made of, as opposed to what it works with: functions, modules, code.
_PROGRAM = (types.FunctionType, types.BuiltinFunctionType, types.MethodType, types.ModuleType, types.CodeType)

_BUFFERS = ("values", "values_t", "previous", "second", "x", "x_t", "out", "out_t", "scalars",
            "held_out", "keep_values", "keep_previous", "keep_second", "work", kernel.PLAN, kernel.SCRATCH)
# The last two are read by the step loop alone, which is one program for every model; see ``kernel``.
_OWN_BUFFERS = len(_BUFFERS) - 2


# Why a Lookup runs in Python as a step of its own, where the code would call its function only when it reads the result.
_READ_BY_PYTHON = "its function runs in Python, and a component that runs in Python reads what it returns"
# Why a step runs in Python that reads a State which got another name or object while the model was solved.
_CHANGED = "it reads a State whose value is not a number and changes while the model is solved"
# Why a step that reads what a step in Python gives a State runs in Python too.
_GIVEN = "it reads a State whose value is not a number and is set by a component that runs in Python"


class CompileFailure(Exception):
    """The network cannot be compiled; the reason names the place."""


class _Missed(Exception):
    """A step in Python did not keep to what its trace showed, while the buffers were ahead of the network."""


class ScheduleMissed(Exception):
    """The compiled steps read or write what the schedule did not follow; ``trace`` holds it."""

    def __init__(self, trace):
        super().__init__("the schedule missed a read or a write")
        self.trace = trace


def _driver(component):
    """(function, arguments) that compiled code runs for a Lookup, Map or Sequence, else None.

    Lookup and Map keep caches of their last result, and Sequence keeps its
    command history; the compiled versions recompute and leave the history to Python.
    """
    from fullflow.System.Components.Lookup import Lookup
    from fullflow.System.Components.Maps import Map
    from fullflow.System.Components.Sequence import Sequence

    kind = type(component)
    if isinstance(component, Lookup) and kind.evaluate_states is Lookup.evaluate_states:
        return drivers.lookup_step, (component,)
    if isinstance(component, Map) and kind.evaluate_states is Map.evaluate_states:
        corners = tuple(itertools.product((0, 1), repeat=len(component.input_names)))
        return drivers.map_outputs, (component, corners)
    if isinstance(component, Sequence) and all(
            getattr(kind, name) is getattr(Sequence, name)
            for name in ("evaluate_states", "apply_commands", "_apply_command")):
        return drivers.sequence, (component,)
    return None


def _steps(program):
    """(Python call, compiled call, arguments) for each block of an ``EvaluationProgram``."""
    if program.unknown_writers:
        raise CompileFailure("a component writes a solver unknown")
    steps = []
    for number, block in enumerate(program.blocks):
        if block.cyclic:
            call = program._namespace[f"b{number}"]
            steps.append((call, drivers.cyclic, (call,)))
            continue
        component = block.components[0]
        python = component.evaluate_states
        driver = _driver(component)
        steps.append((python, python, ()) if driver is None else (python,) + driver)
    return tuple(steps)


def _changed_by_events(owner, name):
    """Attributes the solver changes at Sensor and Sequence events."""
    from fullflow.System.Components.Sensor import SensorCondition
    from fullflow.System.Components.Sequence import Sequence

    if isinstance(owner, SensorCondition):
        return True
    return isinstance(owner, Sequence) and name in ("_event_command", "_step_held")


class ConsistencyInputs:
    """Values a consistency solve holds integrated States at."""

    _holds_no_states = True

    def __init__(self, count):
        self.references = np.zeros(count)


def _weight(value, depth=0):
    """About how many numbers, names and items ``value`` holds: what comparing it costs."""
    kind = type(value)
    if kind in (float, int, bool, type(None)):
        return 1
    if kind is np.ndarray:
        return 1 + value.size
    if isinstance(value, (str, bytes, bytearray)):
        return 1 + len(value) // 8
    if depth > 6:
        return 1
    try:
        if isinstance(value, dict):
            return 1 + len(value) + sum(_weight(item, depth + 1) for item in tuple(value.values()))
        if isinstance(value, (list, tuple, set, frozenset, collections.deque)):
            return 1 + sum(_weight(item, depth + 1) for item in tuple(value))
        if isinstance(value, array.array):
            return 1 + len(value)
    except Exception:
        pass
    return 1


def _scrap(module):
    """Take the objects of a program's text apart once the text is written; see ``scrap``."""
    for function in module.functions:
        for block in function.blocks:
            scrap(block.instructions)
            block.instructions = []
            block.terminator = None
        function.blocks = []
    module.globals.clear()


class Function:
    """One compiled function of the shared buffers."""

    _holds_no_states = True

    def __init__(self, library, name, keep, links=None, python=False, tables=(), kind="entry"):
        self.library = library
        self.name = name
        # "rows", "loop" or "entry": what a thorough build of it takes.
        self.kind = kind
        # While some code is a first build: the seconds inside calls of this function from
        # Python since they were last counted, how many calls those were, the shortest call
        # so far, and what its first build has lost to a thorough one.
        self.seconds = 0.0
        self.calls = 0
        self.shortest = math.inf
        self.lost = 0.0
        # The process that asked for its thorough build to be made on a thread of its own;
        # False where that cannot be done. ``ready`` is that build once it is made.
        self.asked = None
        self.ready = None
        self.call = library.function(name, ctypes.c_int32, ctypes.c_void_p)
        self.keep = keep
        # For a function of the step loop: the buffers it reads what it is told of the model from.
        self.given = None
        # What the code calls by name and where each is, and whether it calls back into Python:
        # what a thorough build of quick code is linked with.
        self.links = dict(links or {})
        self.python = python
        # Arrays the code reads where they lie: [owner, name, index, the array it points at now],
        # and where the numbers of each lay when the code was pointed at it.
        self.tables = [list(found) for found in tables]
        self.addresses = [found[3].ctypes.data for found in self.tables]

    def cost(self):
        """Seconds the thorough build of this first build is expected to take."""
        library = self.library
        if library.seconds is None:
            return _SECONDS_A_CHARACTER[self.kind] * library.size
        if self.kind == "rows" and not library.tidy:
            return _THOROUGH_QUICK_ROWS * library.seconds
        return _THOROUGH[self.kind] * library.seconds

    def names(self):
        """What the code is asked for by name: the function, and the pointers it is linked through."""
        names = ["()" + self.name]
        names.extend(f"constant_{index}" for index in range(len(self.keep)))
        names.extend(f"table_{index}" for index in range(len(self.tables)))
        names.extend(self.links)
        if self.python:
            names.append("python_step")
        return names

    def point(self, place, array):
        """Read table ``place`` from ``array`` from now on."""
        address = array.ctypes.data
        self.tables[place][3] = array
        self.addresses[place] = address
        self.library.set_pointer(f"table_{place}", address)


# What stands for the step loop's two buffers in a program that does not use the loop.
_NO_PLAN = np.zeros(1, dtype=np.int64)
_NO_SCRATCH = np.zeros(1)


class CompiledTransient:
    """Residual rows of an implicit step, or of a steady solve, and their derivatives, as machine code."""

    # Network snapshots need not look inside.
    _holds_no_states = True
    # The buffers of the step loop as the user of the loop that ran last made them: name -> array.
    _loop_buffers = None

    def __init__(self, cache, program, reorder=False, fold_numbers=False, kept=True):
        """``reorder`` stops with ``ScheduleMissed`` as soon as the steps show a better order.

        ``fold_numbers`` makes the numbers of input States part of the code, for a
        model that cannot be compiled with them read as it runs. With ``kept``,
        what an earlier run kept of reading this model is taken in place of reading
        it, where it fits; see ``image``.
        """
        self.fold_numbers = fold_numbers
        self.cache = cache
        self.program = program
        self.unknowns = tuple(program.unknowns)
        self.rows = None
        self.steps = _steps(program)
        self.component_drivers = {}
        for block in program.blocks:
            for component in block.components:
                driver = _driver(component)
                if driver is not None:
                    self.component_drivers[id(component)] = driver
        self.layout = Layout()
        self.layout.live_buffers = lambda: self.__dict__.get("buffers")
        self.table_readers = {}     # (id(owner), name, index) of a table read in place -> [(function, its number for it)]
        self.python_steps = {}      # step index -> reason it runs in Python
        # What this code must not take as fixed, as ``Context.unreadable`` has it: what the
        # network's solves found so far, and what the steps that run in Python give to States.
        changes = cache.__dict__.get("_changes")
        self.unreadable = dict(changes.unreadable) if changes is not None else {}
        self.stale = False          # found out of date while it ran: not loaded again
        self.fits_again = False     # given up for a value it took as fixed, and good again when that value returns
        self.python_branches = []   # why branches that return to Python when taken could not compile
        self.entry_contexts = []    # assumptions of extra entries, checked by their users
        self.python_io = {}         # step index -> (read slot keys, written slots)
        self.python_writes = {}     # step index -> keys of all it writes, numbers or not
        self.step_writes = {}       # step index -> slot keys it writes
        self.step_io = {}           # step index -> (keys read before written, keys written)
        self.step_sure = {}         # step index -> the keys it writes on every way through it
        # Python steps whose inputs stay fixed while Newton iterates: run once per load.
        self.load_steps = ()
        self._tangent_mode = False
        self._local = {}
        self._orders = {}
        self._callback = _STEP_TYPE(self._run_python_step)
        self.functions = []         # every compiled function made here
        self.quick = False          # whether any of them is a first build
        self._in_python = 0         # Python steps that compiled code is waiting for
        self._python_seconds = 0.0  # time in those steps since first builds were last timed
        self._timed = False         # whether a call was timed since then
        # While steps are taken on the buffers, the network's own objects stay as they were:
        # the buffers are ahead. A step in Python is then given what it reads from the buffers
        # and watched, to see that it reads and writes what its trace showed; see ``_watched_step``.
        self._watched = False       # whether the compiled code that runs now is ahead of the network
        self._stopped = None        # a KeyboardInterrupt or the like that a step in Python met inside the code
        self._moving = None         # thorough builds on their way into the place of first builds; see ``_settle``
        self._replaced = []         # the first builds they replace, kept until every caller is pointed at the new
        self._held = None           # copies of what the steps in Python hold and can reach; see ``_capture``
        self.missed = None          # (step, what it read, what it wrote) beyond its trace, for a new order
        self.unwatched = None       # why the step loop cannot take this code after all
        self._watch = {}            # step index -> (what it may read, what it may write, the slots it is given)
        self._has_run = False       # whether the code ran,
        self._again = False         # and whether a solve started after that: the code is run again
        # A steady solve has no steps in time: its cache keeps no storage equations.
        self.steady = not hasattr(cache, "transient_items")
        # Consistency rows: integrated States held at references, as ConsistencySolver solves them.
        items = () if self.steady else cache.transient_items
        fixed = {id(item.variable) for item in items if not item.force_steady and item.variable is item.state}
        self.consistency_indices = tuple(i for i, item in enumerate(items)
                                         if id(item.variable) not in fixed or item.force_steady)
        self.consistency_inputs = ConsistencyInputs(len(items))
        self.consistency_rows = None
        self.consistency_reason = None
        self.consistency_compared = False
        # (history States, entry) giving formula values after a consistency solve.
        self.formula_entry = None
        self.lanes = max(1, min(LANES, len(self.unknowns)))
        # A Jacobian costs about one evaluation per chunk of directions, each a few times a plain one.
        self.jacobian_cost = 2 * -(-len(self.unknowns) // self.lanes)
        started = time.perf_counter()
        self.fixed = self._fixed_states()
        # What became of what an earlier run kept: ("taken", name), ("kept", name) or ("read", why).
        self.image = None
        # The same for each entry that was asked for: (the function, "taken", "kept" or "read", why).
        self.entry_images = []
        # What the entries are kept under and taken by, while everything before them was; see ``image``.
        self._kept = None
        self._text = None
        pinned = image.pinned_now() if kept else None
        plain_context = image.take_rows(self) if kept else None
        if plain_context is None and self.image is not None and self.image[0] == "failed":
            # What was kept went wrong half way into its place: begun again, and read.
            failed = self.image
            self.__init__(cache, program, reorder, fold_numbers, kept=False)
            self.image = failed
            return
        if plain_context is not None:
            if reorder:
                self._reorder()
        else:
            read = self._read(0)
            while self._read_by_python():
                self._discard(read)
                read = self._read(0)
            written = {key[0] for key in self.layout.written if key[1] == "_value"}
            rebuild = bool(read[2].known_reads & self.layout.written) or bool(self.fixed & written)
            self.fixed -= written
            self.load_steps = self._fixed_python_steps()
            if rebuild or self.load_steps:
                # An attribute was read as fixed before the code was seen to change it,
                # or Python steps move out of the iteration.
                self._discard(read)
                read = self._read(0)
            # A step read before a later one turned out to run in Python may have taken as fixed a
            # name or an object which that one gives a State: it is read again, and runs in Python too.
            while not self.unreadable.keys().isdisjoint(read[2].guards):
                self._discard(read)
                read = self._read(0)
            if reorder:
                try:
                    self._reorder()
                except ScheduleMissed:
                    self._discard(read)
                    raise
            plain_context = read[2]
            self.plain = self._finish(*read, kind="rows")
            if kept:
                image.keep_rows(self, plain_context, self._text, pinned)
            self._text = None
        self._local.clear()
        self._derivative = None
        self.tangent_ranges = ()
        self.compile_seconds = time.perf_counter() - started
        self.contexts = (plain_context,)
        self.schedule_holds = self._schedule_holds()
        # The same with the steps in Python taken by what their traces showed; see ``python_in_loop``.
        self.schedule_watched = self._schedule_holds(watched=True)
        self.differences = self._objects_passed()
        self.compiled_sequence_steps = tuple(
            index for index in range(len(self.steps))
            if index not in self.python_steps and index not in self.load_steps
            and any(self.component_drivers.get(id(component), (None,))[0] is drivers.sequence
                    for component in self._step_components(index)))
        self._allocate()

    def serve(self, cache, program):
        """Evaluate for ``cache``, another view of the network this code was made for.

        ``program`` is the schedule the code was made from. What the code assumed
        about the cache it was read with is checked on this one from now on.
        """
        old = self.cache
        for context in self.contexts + tuple(self.entry_contexts):
            for guard in context.guards.values():
                if guard.owner is old:
                    guard.owner = cache
            context._every = context._changing = None
        for name in ("_assumptions", "_value_guards"):
            self.__dict__.pop(name, None)
        self.cache = cache
        self.program = program
        cache._compiled_transient = (program, self)

    @property
    def derivative(self):
        """The rows with their derivatives along ``lanes`` directions, compiled when first used."""
        if self._derivative is None:
            tangent_slots = set(self.layout.written)
            tangent_slots.update((id(state), "_value") for state in self.unknowns)
            self._derivative, context = self._build(self.lanes, tangent_slots)
            self.tangent_ranges = self._tangent_ranges(tangent_slots)
            self.contexts = self.contexts + (context,)
            self._allocate()
        return self._derivative

    def _reorder(self):
        """Stop with ``ScheduleMissed`` when the steps just read show a better order.

        Ordering the components again changes every later build, so this runs
        before any machine code is made.
        """
        if self._schedule_holds(watched=True):
            return
        missed = self.schedule_trace()
        if missed is not None:
            raise ScheduleMissed(missed)

    def _one_pass_order(self, reader, block):
        """Member calls of a cyclic block that leave every value settled, or None.

        Components can form a loop while the values they compute do not. Each
        member is read once to find which reads each of its stores depends on;
        when no value depends on itself, calling members in the order found
        (some more than once) gives the settled values without passes.
        """
        key = id(block)
        if key in self._orders:
            return self._orders[key]
        code, context, layout = reader.code, reader.context, self.layout
        mark, context_mark = code.mark(), context.mark()
        saved = layout.step_log, context.read_log
        members = []
        try:
            for call in block.calls:
                layout.step_log, context.read_log = set(), set()
                context.forget_values()
                member_mark = code.mark()
                reader.call(call, [])
                reads, stores = frozenset(context.read_log), set(layout.step_log)
                try:
                    found = dependence.stored_dependencies(code, member_mark, reads, self._pointers,
                                                           self._slot_finder())
                except dependence.Opaque:
                    found = {}
                members.append({store: (found[store] if store in found else reads) for store in stores})
        except Unsupported:
            members = None
        finally:
            layout.step_log, context.read_log = saved
            code.reset(mark)
            context.reset(context_mark)
        order = None
        if members is not None:
            order = dependence.one_pass_schedule(members)
            if order is not None:
                # Members that store nothing still run once, on the settled values.
                order += tuple(index for index in range(len(members)) if index not in order)
        self._orders[key] = order
        return order

    def _slot_finder(self):
        """offset -> key of the values slot holding it."""
        import bisect

        spans = sorted((slot.offset, slot.offset + slot.size, key) for key, slot in self.layout.slots.items()
                       if slot.buffer == "values")
        starts = [span[0] for span in spans]

        def find(offset):
            index = bisect.bisect_right(starts, offset) - 1
            if index < 0 or offset >= spans[index][1]:
                raise dependence.Opaque("an address outside every slot")
            return spans[index][2]
        return find

    def stored_ranges(self, buffer):
        """(start, stop) runs of ``buffer`` that compiled code stores to."""
        return self._tangent_ranges(self.layout.written, buffer)

    def _tangent_ranges(self, keys, buffer="values"):
        """(start, stop) runs of ``buffer`` holding the slots ``keys``."""
        spans = sorted((slot.offset, slot.offset + slot.size) for slot in
                       (self.layout.slots.get(key) for key in keys)
                       if slot is not None and slot.buffer == buffer)
        ranges = []
        for start, stop in spans:
            if ranges and start <= ranges[-1][1]:
                ranges[-1][1] = max(ranges[-1][1], stop)
            else:
                ranges.append([start, stop])
        return tuple((start, stop) for start, stop in ranges)

    # ---- Building ------------------------------------------------------------------
    def _start(self, width, tangent_slots=None):
        """A new module with one function of the buffers, and what reads code into it."""
        from llvmlite import ir

        module = jit.new_module("fullflow")
        function = ir.Function(module, ir.FunctionType(I32, [DP.as_pointer()]), "run")
        code = Emitter(function, width)
        b = code.builder
        pointers = {}
        for index, name in enumerate(_BUFFERS[:_OWN_BUFFERS]):
            with b.goto_block(code.entry):
                pointers[name] = b.load(b.gep(function.args[0], [I64(index)]))
        tangents = width > 0
        context = Context(self.layout, {
            "values": (pointers["values"], pointers["values_t"] if tangents else None),
            "previous": (pointers["previous"], None),
            "second": (pointers["second"], None),
            "work": (pointers["work"], None),
        })
        context.tangent_slots = tangent_slots
        context.fixed = self.fixed
        context.unreadable = self.unreadable
        context.marks = self.cache.__dict__.get("_varying_attributes") or {}
        context.widened = self.cache.__dict__.get("_widened") or {}
        context.varying = context.marks or None
        # Code of a component's own that runs between steps can give a table other numbers at any
        # step: tables are then read where they lie, which costs nothing to check.
        from fullflow.Engine.runtime import solver_hooks

        context.in_place = solver_hooks(self.cache)
        library = Library(context)
        library.component_drivers = self.component_drivers
        library.pointers = pointers
        library.work_index = _BUFFERS.index("work")
        reader = Reader(code, context, library)
        reader.python_branches = self.python_branches
        code.reader = reader
        code.context_hooks = (context.mark, context.reset)
        return module, function, code, context, library, reader, pointers

    def _finish(self, module, code, context, kept=None, kind="entry"):
        code.finish()
        text = str(module)
        # For whoever keeps what this read left behind; see ``image``.
        self._text = text
        python = "python_step" in module.globals
        _scrap(module)
        code.release()
        library_code = jit.Library(text, quick=True, tidy=kind == "rows")
        self._link(library_code, context.constants, context.links, python, context.tables)
        # Code is kept under its name when it depends on nothing but what the name was made from
        # and on what modules and classes hold, which is program text like the code that was read.
        if kept is not None and "python_step" not in module.globals and not context.tables \
                and not context.varying_reads \
                and all(name in kept[1] or name.startswith("lapack_") for name in context.links) \
                and all(isinstance(guard.owner, _Namespace) or getattr(type(guard.owner), "_named_whole", False)
                        or key in context.source_reads for key, guard in context.guards.items()):
            cache.save(kept[0], cache.pack(text, context.constants, context.links))
        # The text's objects are many and refer to each other: nothing may hold on to them.
        context.release()
        self._pointers = None
        function = self._made(Function(library_code, "run", context.constants, context.links, python,
                                       context.tables, kind))
        # Whatever checks the shape of a table points every function of this program that reads it.
        for place, (owner, name, index, _) in enumerate(context.tables):
            key = (id(owner), name, index)
            readers = self.table_readers.setdefault(key, [])
            readers.append((function, place))
            context.guards[key + ("table",)].owner.readers = readers
        return function

    @staticmethod
    def _discard(read):
        """Let go of a program that was read and is not made into code."""
        module, code, context = read
        _scrap(module)
        code.release()
        context.release()

    def _made(self, function):
        self.functions.append(function)
        self.quick = self.quick or not function.library.thorough
        return function

    def starts(self, builds=True):
        """A solve on this code starts: no compiled code is running, and code that is run again is likely to run many times.

        ``builds`` says that the solve may still make code of its own before it runs.
        What is to be asked for is then asked for at the first ``ran``, so that the
        solve's own builds wait for no other.
        """
        self._again = self._has_run
        self._look(None if builds or not self._again else _SOON)

    def ran(self, ending=False, left=None):
        """Compiled code ran and none is running now; ``ending`` where the solve ends, and the process may be about to.

        ``left`` is how many seconds the solve is expected to go on for, where
        that is known. In the middle of a first solve a build is asked for only
        if the solve is likely to outlast it: a script that solves once is not
        to wait, when it ends, for a build it has no more use for.
        """
        self._look(None if ending else _SOON if self._again else _WITHIN, None if self._again else left)
        if ending:
            # Builds that only models that are gone still wait for are let go of, beyond a few.
            background.tidy()

    def _look(self, share, left=None):
        """Count what the first builds lost since the last call, and take up their thorough builds.

        The thorough build of a function is asked for once the function has lost
        ``share`` of the time that build takes; None asks for nothing. Each function
        is counted for itself: the rows of a large model are where its time goes,
        and the step loop is where the time of a small one goes. With ``left``,
        the seconds the solve still has to go, none is asked for that would take
        more than ``_OUTLASTS`` of them.
        """
        if self._moving or self._replaced:
            self._settle()
        if self._timed:
            self._count()
        process = os.getpid()
        made = {}
        for function in self.functions:
            library = function.library
            if library.thorough:
                continue
            if function.asked == process:
                built = background.taken(function)
                if built is None:
                    continue
                if built is not False:
                    made[function] = built
                    continue
                function.asked, function.ready = False, None
            if function.asked is not False and share is not None and function.lost >= share * function.cost() \
                    and (left is None or function.cost() <= _OUTLASTS * left):
                if background.ask(function):
                    function.asked = process
                    continue
                function.asked = False
            if function.asked is False and function.lost >= function.cost():
                made[function] = None
        if made:
            self.build_thoroughly(made)

    def _count(self):
        """Add to each first build what it lost in the calls since the last count."""
        self._timed = False
        self._has_run = True
        timed = [function for function in self.functions if function.calls]
        total = sum(function.seconds for function in timed)
        python, self._python_seconds = self._python_seconds, 0.0
        if total <= 0.0:
            return
        # The rows also run inside the step loops, which call them: as often as they counted
        # beyond the calls from Python, each as long as their shortest call from Python.
        counts = self.buffers["scalars"]
        inside = {}
        for function, place in zip((self.plain, self._derivative), _EVALUATIONS):
            if function is None:
                continue
            more = counts[place] - function.calls
            counts[place] = 0.0
            if more > 0.0 and function.shortest < math.inf:
                inside[id(function)] = more * function.shortest
        callers = sum(function.seconds for function in timed if function.kind != "rows")
        within = sum(inside.values())
        if within > callers:
            inside = {key: seconds * callers / within for key, seconds in inside.items()}
            within = callers
        # Time in steps that run in Python is no code's loss.
        share = max(total - python, 0.0) / total
        for function in self.functions:
            if function.kind == "rows":
                seconds = function.seconds + inside.get(id(function), 0.0)
            else:
                seconds = function.seconds * (1.0 - within / callers) if callers > 0.0 else 0.0
            function.seconds, function.calls = 0.0, 0
            library = function.library
            if not library.thorough:
                function.lost += (_LOST_TIDY if library.tidy else _LOST) * share * seconds

    def build_thoroughly(self, functions=None):
        """Replace first builds by their thorough builds. The numbers they give stay the same.

        ``functions`` are the ones to replace, all without it; given as a dictionary,
        each comes with its thorough build where that is made already.
        """
        if self._in_python:
            # Compiled code is waiting for a Python step to return; it is replaced at a later call.
            return
        self._settle()
        made = functions if isinstance(functions, dict) else {}
        # Everything that takes time or can fail is done with nothing changed yet: the new code
        # is made and pointed at what the code in use is pointed at.
        ready = []
        for function in self.functions if functions is None else functions:
            if function.library.thorough:
                continue
            # One made on the thread stays with its function until it is in place.
            library_code = made.get(function) or function.ready or jit.Library(function.library.text)
            self._link(library_code, function.keep, function.links, function.python, function.tables)
            call = library_code.function(function.name, ctypes.c_int32, ctypes.c_void_p)
            ready.append((function, library_code, call, ctypes.cast(function.call, ctypes.c_void_p).value))
        self._moving = ready
        self._settle()

    def _settle(self):
        """Put the new code of ``build_thoroughly`` in the place of the old, all of it or none.

        Ctrl-C can arrive between any two lines. The code that is replaced is
        kept until every function is called at its new address and every function
        that calls one of them is pointed there, and what an interrupt left undone
        is done before the interrupt goes on its way.
        """
        if not self._moving and not self._replaced:
            return
        # Ctrl-C waits until the old code is thrown away: an interrupt cannot leave the function
        # in which llvmlite frees it, and would be lost there.
        scope = object()
        try:
            interrupts.hold(scope)
            try:
                self._move()
            except BaseException:
                self._move()
                raise
        finally:
            interrupts.release(scope)

    def _move(self):
        moving = self._moving
        if moving:
            moved = {before: ctypes.cast(call, ctypes.c_void_p).value for _, _, call, before in moving}
            for function, library_code, call, _ in moving:
                if function.library is not library_code:
                    self._replaced.append(function.library)
                    function.library = library_code
                function.call = call
                function.ready = None
                # The new code is timed anew.
                function.shortest, function.lost, function.asked = math.inf, 0.0, None
            # Code that calls a replaced function does so by its address. The code is pointed there
            # before that is written down: what an interrupt leaves between the two is done again.
            for function in self.functions:
                for name, address in function.links.items():
                    if address in moved:
                        function.library.set_pointer(name, moved[address])
                        function.links[name] = moved[address]
            self.quick = not all(function.library.thorough for function in self.functions)
            self._moving = None
        # The old code is let go of where that holds up no solve.
        replaced, self._replaced = self._replaced, []
        background.let_go(replaced)

    def _link(self, library_code, constants, links, python, tables=()):
        """Point loaded code at the arrays it reads and the routines it calls."""
        for index, data in enumerate(constants):
            library_code.set_pointer(f"constant_{index}", data.ctypes.data)
        for index, found in enumerate(tables):
            library_code.set_pointer(f"table_{index}", found[3].ctypes.data)
        for name, address in links.items():
            library_code.set_pointer(name, address)
        if python:
            library_code.set_pointer("python_step", ctypes.cast(self._callback, ctypes.c_void_p).value)

    def _kept_entry(self, kept):
        """The code saved under ``kept``, loaded without reading anything; None when there is none."""
        from .library import _lapack

        key, callees = kept
        data = cache.load(key)
        found = cache.unpack(data) if data is not None else None
        if found is None:
            return None
        text, constants, links = found
        addresses = {}
        for name in links:
            if name.startswith("lapack_"):
                addresses[name] = _lapack(name[len("lapack_"):])
            elif name in callees:
                addresses[name] = ctypes.cast(callees[name].call, ctypes.c_void_p).value
            else:
                return None
        try:
            library_code = jit.Library(text, quick=True)
            self._link(library_code, constants, addresses, False)
            return self._made(Function(library_code, "run", constants, addresses, kind="loop"))
        except (RuntimeError, KeyError, ValueError, LookupError):
            return None

    def entry(self, function, arguments, kept=None):
        """``function(*arguments)`` compiled over the same buffers, run by ``call_entry``.

        The code may add slots; the buffers grow to hold them.

        ``kept`` is (a name, the compiled functions the code calls by name) for
        code made from nothing but what the name was made from. Such code is
        saved under the name and loaded the next time, without being read.
        """
        if kept is not None:
            compiled = self._kept_entry(kept)
            if compiled is not None:
                return compiled
        # What an earlier run kept of reading this entry into this program, where it fits.
        name = image.entry_key(self, function, arguments) if kept is None else None
        came = None
        if name is not None:
            compiled = image.take_entry(self, name, function, arguments)
            if compiled is not None:
                return compiled
            came = image.Before(self)
        # What events change is read when the code runs, so the code still fits after
        # an event, and so is what was seen to change between solves; code that needs
        # them fixed reads them fixed.
        runtime_numbers = _changed_by_events
        attempt = 0
        while attempt < 2:
            module, llvm_function, code, context, library, reader, pointers = self._start(0)
            context.runtime_numbers = runtime_numbers
            if kept is not None:
                context.entry_names = {ctypes.cast(callee.call, ctypes.c_void_p).value: name
                                       for name, callee in kept[1].items()}
            before = set(self.layout.slots)
            dt = code.load(Array("f", (1,), pointers["scalars"]), 0)
            dt.numpy = False
            if runtime_numbers is None:
                context.varying, context.in_place = None, False
            try:
                reader.call(function, list(arguments))
                # Code that made slots of its own depends on more than its name says.
                compiled = self._finish(module, code, context,
                                        kept if set(self.layout.slots) == before else None,
                                        "loop" if kept is not None else "entry")
            except Unsupported as error:
                if runtime_numbers is not None:
                    runtime_numbers = None
                    continue
                raise CompileFailure(describe(error)) from None
            finally:
                # Slots made on the way stay in the layout, also when compiling stopped.
                self.layout.soft |= set(self.layout.slots) - before
                self._allocate()
            # An attribute read as fixed before the code was seen to change it: read it again.
            if not context.known_reads & self.layout.written:
                break
            attempt += 1
        self.entry_contexts.append(context)
        text, self._text = self._text, None
        if came is not None and self._kept is not None:
            image.keep_entry(self, name, function, arguments, context, compiled, text, came)
        return compiled

    def call_entry(self, entry):
        """Run a compiled entry; False when it stopped with a status."""
        return self._call(entry) == 0

    def _call(self, function):
        """The status ``function`` stops with."""
        if not (self.python_steps or self.layout.outside_list):
            return self._timed_call(function)
        # Code that calls back into Python. Ctrl-C that arrives while it runs would be raised at
        # the first line of the call back, where nothing can catch it and the code that called
        # takes no error: it is held back, the next call back stops the code, and the handler
        # is given the interrupt when the code has returned.
        try:
            interrupts.hold(self)
            if self.python_steps and (function.kind == "loop" or (function.kind == "rows" and self._adrift())):
                # A step loop takes its steps on the buffers, and rows asked for at another time
                # than the network's are part of such steps: the buffers are ahead of the network,
                # and a component that runs in Python is watched; see ``_watched_step``.
                status = self._watched_call(function)
            else:
                status = self._timed_call(function)
        finally:
            interrupts.release(self)
        if self._stopped is not None:
            self._go_on()
        return status

    def _watched_call(self, function):
        """``_call`` while the buffers are ahead of the network."""
        trace = tracing
        on = 0
        try:
            if self._held is None:
                self._held = self._capture()
            if not self._near_holds(False):
                # Changed by something else than a step in Python since it was last looked at:
                # the code is out of date, and Python finds what changed.
                self.python_error = _Missed("what the code took as fixed has another value")
                return 1
            self._watched = True
            trace.watch_on()
            on = 1
            trace.follow_components()
            on = 2
            return self._timed_call(function)
        finally:
            if on > 1:
                trace.unfollow_components()
            if on:
                trace.watch_off()
            self._watched = False

    def _go_on(self):
        """Let an interrupt that a component in Python met go on its way, now that the code has returned."""
        error, self._stopped = self._stopped, None
        raise error

    def _timed_call(self, function):
        if function.given is not None and function.given is not self._loop_buffers:
            self._give(function.given)
        if self.quick:
            # Timed, to know when a thorough build would pay; see ``ran``.
            began = time.perf_counter()
            status = function.call(self.address)
            seconds = time.perf_counter() - began
            function.seconds += seconds
            function.calls += 1
            if seconds < function.shortest:
                function.shortest = seconds
            self._timed = True
            return status
        return function.call(self.address)

    def _build(self, width, tangent_slots=None):
        module, code, context = self._read(width, tangent_slots)
        function = self._finish(module, code, context, kind="rows")
        self._text = None
        return function, context

    def _read(self, width, tangent_slots=None):
        """Read every step into a new module; (module, code, context), not yet machine code."""
        module, function, code, context, library, reader, pointers = self._start(width, tangent_slots)
        self._pointers = pointers
        tangents = width > 0
        n = len(self.unknowns)
        x = Array("f", (n,), pointers["x"], pointers["x_t"] if tangents else None)
        scalars = Array("f", (4,), pointers["scalars"])
        dt = code.load(scalars, 0)
        dt.numpy = False
        # The rows count their evaluations, for ``ran`` to know their share of a step loop's time.
        place = _EVALUATIONS[1 if tangents else 0]
        code.store(scalars, place, code.add(code.load(scalars, place), code.constant(1.0)))
        try:
            reader.call(drivers.assign, [self.unknowns, x])
            for index, (_, call, arguments) in enumerate(self.steps):
                if index in self.load_steps:
                    continue
                before = set(self.layout.written)
                if not width:
                    self.layout.step_log, context.read_log = set(), set()
                    self.layout.sure_log, self.layout.sure_region = set(), _regions[-1]
                if index in self.python_steps:
                    self._emit_python_step(code, function, context, index)
                else:
                    mark = code.mark()
                    context_mark = context.mark()
                    error = self._read_step(reader, context, call, arguments, width)
                    if error is not None:
                        code.reset(mark)
                        context.reset(context_mark)
                        self.python_steps[index] = describe(error)
                        self._python_slots(index)
                        self._given_in_python(index)
                        self._emit_python_step(code, function, context, index)
                if index in self.python_steps:
                    self.step_writes[index] = set(self.python_writes[index])
                else:
                    self.step_writes.setdefault(index, set()).update(self.layout.written - before)
                if not width:
                    self.step_io[index] = (context.read_log, self.layout.step_log)
                    # A step that runs in Python says nothing of the ways through it.
                    self.step_sure[index] = frozenset(() if index in self.python_steps else self.layout.sure_log)
                    self.layout.step_log, context.read_log = None, None
                    self.layout.sure_log = None
            if self.steady:
                rows = self._read_fixed_if_needed(code, context, lambda: library.operand(
                    reader, reader.call(drivers.steady_rows, [self.cache])))
            else:
                rows = self._read_fixed_if_needed(code, context, lambda: library.operand(
                    reader, reader.call(drivers.rows, [self.cache, dt])))
            if not isinstance(rows, Array) or len(rows.shape) != 1:
                raise Unsupported("residual rows are not one array")
            if self.rows is None:
                self.rows = rows.shape[0]
            elif rows.shape[0] != self.rows:
                raise Unsupported("the number of residual rows changed")
            out = Array("f", (self.rows,), pointers["out"], pointers["out_t"] if tangents else None)
            library.setitem(reader, out, Ellipsis, rows)
            if not width and not self.steady:
                self._consistency(code, context, library, reader, pointers)
        except Unsupported as error:
            raise CompileFailure(describe(error)) from None
        return module, code, context

    def _read_step(self, reader, context, call, arguments, width):
        """Read one step into the code; the ``Unsupported`` that stopped it, or None.

        A step that cannot read as it runs what was seen to change between solves is
        read again with those numbers and tables as part of the code, as they were
        before they were seen to change.
        """
        def read():
            order = self._one_pass_order(reader, arguments[0]) if call is drivers.cyclic else None
            if order is None:
                reader.call(call, list(arguments))
            else:
                for member in order:
                    reader.call(arguments[0].calls[member], [])

        def again():
            if not width:
                # What the discarded reading read and stored is not what the step does.
                self.layout.step_log.clear()
                context.read_log.clear()
                if self.layout.sure_log is not None:
                    self.layout.sure_log.clear()

        try:
            self._read_fixed_if_needed(reader.code, context, read, again)
        except Unsupported as error:
            if width and isinstance(error, outside.NoDerivatives):
                raise CompileFailure(str(error)) from None
            return error
        except (CompileFailure, ScheduleMissed):
            raise
        except Exception as error:
            # Whatever else went wrong while this component was read: it runs in Python, which
            # stops with the same error if the fault is the model's. The others stay compiled.
            failed = Unsupported(f"{type(error).__name__}: {error}")
            where = getattr(error, "where", None)
            if where is not None:
                failed.where = where
            return failed
        return None

    @staticmethod
    def _read_fixed_if_needed(code, context, read, again=None):
        """What ``read()`` gives. Where it cannot read as the code runs what was seen to change
        between solves, it is run once more with those numbers and tables as part of the code."""
        mark, context_mark = code.mark(), context.mark()
        varying, in_place, reads = context.varying, context.in_place, context.varying_reads
        before = len(context.varying_keys)

        def once_more(fixed):
            code.reset(mark)
            context.reset(context_mark)
            if again is not None:
                again()
            context.fixed_marks = fixed
            return read()

        try:
            try:
                return read()
            except Unsupported as error:
                if context.varying_reads == reads or isinstance(error, outside.NoDerivatives):
                    raise
            # One of the values read as the code runs may be all that stood in the way: with
            # that one fixed, the others are still read as the code runs.
            keys = list(dict.fromkeys(context.varying_keys[before:]))
            if 1 < len(keys) <= 8:
                for key in keys:
                    try:
                        return once_more(frozenset((key,)))
                    except Unsupported:
                        continue
            context.varying, context.in_place = None, False
            return once_more(())
        finally:
            context.varying, context.in_place = varying, in_place
            context.fixed_marks = ()

    def _consistency(self, code, context, library, reader, pointers):
        """Also write the consistency rows; without them consistency solves evaluate in Python."""
        mark, context_mark = code.mark(), context.mark()
        items = self.cache.transient_items
        references = any(not items[i].force_steady for i in self.consistency_indices)
        try:
            rows = self._read_fixed_if_needed(code, context, lambda: library.operand(
                reader, reader.call(drivers.consistency_rows, [
                    self.cache, self.consistency_inputs, self.consistency_indices, references])))
            if not isinstance(rows, Array) or len(rows.shape) != 1:
                raise Unsupported("consistency rows are not one array")
            if self.consistency_rows not in (None, rows.shape[0]):
                raise Unsupported("the number of consistency rows changed")
            library.setitem(reader, Array("f", rows.shape, pointers["held_out"]), Ellipsis, rows)
            self.consistency_rows = rows.shape[0]
            self.consistency_reason = None
            self.consistency_compared = False
        except Unsupported as error:
            code.reset(mark)
            context.reset(context_mark)
            self.consistency_rows = None
            self.consistency_reason = describe(error)

    def _changing(self):
        """Ids of States a component, the solver or the clock may change while solving."""
        trace = self.program.trace
        written = {id(item) for items in trace.writes.values() for item in items}
        changing = written | {id(state) for state in self.unknowns}
        changing |= self.cache.__dict__.get("_varying_states", set())
        network = getattr(self.cache, "network", None)
        clock = getattr(network, "time", None)
        if clock is not None:
            changing.add(id(clock))
        return changing

    def _fixed_states(self):
        """Ids of the States whose values are part of the code: nothing changes them while solving.

        A State that holds one number is left out unless ``fold_numbers`` is set.
        Its number is read when the code runs, so a model whose inputs get other
        numbers is still the same code.
        """
        from fullflow.System.State import State

        changing = self._changing()
        return {id(item) for items in self.program.trace.reads.values() for item in items
                if type(item) is State and item._expr is None and id(item) not in changing
                and (self.fold_numbers or type(item._value) not in _NUMBERS)}

    def unchanging(self, states):
        """The States of ``states`` that nothing changes while solving, read or not."""
        from fullflow.System.State import State

        changing = self._changing()
        changing.update(key[0] for key in self.layout.written if key[1] == "_value")
        return [state for state in states
                if type(state) is State and state._expr is None and id(state) not in changing]

    def _schedule_holds(self, watched=False):
        """True when no step reads what a later step writes, as compiled.

        The compiled code includes every branch, so this holds at every point,
        unlike a trace of the branches one evaluation took. ``watched`` takes a
        step that runs in Python by what its trace showed it to read and write,
        which holds for as long as the step is watched to keep to it.
        """
        if self.python_steps and not watched:
            return False
        if self.load_steps and not watched:
            return False
        given = self._given_before()
        later = set()
        for index in reversed(range(len(self.steps))):
            if index in self.python_steps:
                reads, writes = set(self.python_io[index][0]), self.python_writes[index]
            else:
                reads, writes = self.step_io[index]
            # What an earlier step gives on every way through it is what this one reads: a
            # later step that writes it too writes after it, in Python as here.
            if (reads & later) - given[index]:
                return False
            if not self.program.blocks[index].cyclic and reads & writes:
                return False
            later |= writes
        return True

    def _given_before(self):
        """For each step, the keys that the steps before it write on every way through them."""
        found = self.__dict__.get("_given")
        if found is None or len(found) != len(self.steps):
            found, so_far = [], set()
            for index in range(len(self.steps)):
                found.append(frozenset(so_far))
                so_far |= self.step_sure.get(index, ())
            self._given = found
        return found

    def schedule_trace(self):
        """The reads and writes the compiled steps showed that the trace missed, or None.

        A trace sees only the branches one evaluation took; the compiled code
        holds them all, so its reads and writes order the components for every point.
        """
        from fullflow.Engine.trace import Trace, _attribute
        from fullflow.System.Component import Component
        from fullflow.System.State import State

        found = Trace()
        # The same without what lies on objects the components share; see ``runtime._compiled_in_order``.
        found.unshared = Trace()
        traced = self.program.trace
        given = self._given_before()
        for index, (reads, writes) in self.step_io.items():
            if index in self.python_steps:
                # What a step in Python reads and writes is what the trace has of it.
                continue
            components = self.program.blocks[index].components
            # What a step before this one gives on every way through it, this one writes over in
            # the order Python keeps the two in: what reads it between the two reads the first
            # one's value there as here, and is not to be moved behind this one for it.
            writes = writes - given[index]
            for keys, target, own, known in ((reads, found.reads, found.unshared.reads, traced.reads),
                                              (writes, found.writes, found.unshared.writes, traced.writes)):
                items, shared = set(), set()
                for owner_id, name in keys:
                    owner = self.layout.owners.get(owner_id)
                    if isinstance(owner, State):
                        if name == "_value":
                            items.add(owner)
                    elif isinstance(owner, Component):
                        attribute = _attribute(owner, name)
                        if attribute is not None:
                            items.add(attribute)
                    elif not type(owner).__module__.startswith("fullflow."):
                        # A number on an object of the model's own, which one component leaves
                        # there for another, orders the two as a State between them does.
                        attribute = _attribute(owner, name)
                        if attribute is not None:
                            shared.add(attribute)
                for component in components:
                    before = known.get(id(component), set())
                    if items - before:
                        own.setdefault(id(component), set()).update(items - before)
                    if (items | shared) - before:
                        target.setdefault(id(component), set()).update((items | shared) - before)
        return found if (found.reads or found.writes) else None

    def _fixed_python_steps(self):
        """Python steps that read nothing Newton changes, in schedule order.

        Only a steady solve has them. The steps of a transient solve can be taken
        by compiled code with no Python in between, and what is fixed while Newton
        iterates, the time or a command, changes from one of those steps to the next.
        """
        if not self.steady:
            return ()
        varying_inputs = {(id(state), "_value") for state in self.unknowns}
        fixed = set(self.python_steps)
        while True:
            varying = set(varying_inputs)
            for index, keys in self.step_writes.items():
                if index not in fixed:
                    varying |= keys
            moved = {index for index in fixed
                     if set(self.python_io[index][0]) & (varying | self.step_writes.get(index, set()))}
            if not moved:
                return tuple(sorted(fixed))
            fixed -= moved

    def _emit_python_step(self, code, function, context, index):
        """Call back into Python for a step the compiler cannot read."""
        from llvmlite import ir

        b = code.builder
        kind = ir.FunctionType(I32, [I64, DP.as_pointer()])
        try:
            variable = code.module.get_global("python_step")
        except KeyError:
            variable = ir.GlobalVariable(code.module, kind.as_pointer(), "python_step")
            variable.initializer = ir.Constant(kind.as_pointer(), None)
        status = b.call(b.load(variable), [I64(index), function.args[0]])
        # 1 says that the step ran: anything else, also what an error that Python could not pass on leaves, stops the code.
        code.fail(b.icmp_signed("!=", status, I32(1)), "python")
        # Values computed before the call from what it writes must be read again.
        for slot in self.python_io[index][1]:
            self.layout.write(slot)

    def _python_slots(self, index):
        """Slots for what a Python step writes, so compiled code reads them after it."""
        from fullflow.Engine.trace import Attribute
        from fullflow.System.State import State
        from .context import value_kind

        reads, writes = set(), set()
        for component in self._step_components(index):
            reads |= self.program.trace.reads.get(id(component), set())
            writes |= self.program.trace.writes.get(id(component), set())
        # An attribute a component both reads and writes is its own persistent data, not an
        # input: also where one evaluation showed the read and another the write.
        reads = {item for item in reads if not (type(item) is Attribute and item in writes)}
        # Slots are given out in the order they are asked for, and a set of States comes in
        # another order at every run of a script: the code would differ from run to run.
        reads, writes = self._in_network_order(reads), self._in_network_order(writes)
        read_keys, write_slots = [], []
        widened = self.cache.__dict__.get("_widened") or ()
        # What was seen to get what is no number, or an array of another shape: no place in the buffers holds that.
        unheld = self.cache.__dict__.get("_no_slot") or ()
        for item in reads:
            if type(item) is Attribute:
                owner = item._owner()
                if owner is not None:
                    read_keys.append((id(owner), item.name))
            elif isinstance(item, State):
                read_keys.append((id(item), "_value"))
        for item in writes:
            if type(item) is Attribute:
                owner, name = item._owner(), item.name
            elif isinstance(item, State) and item._expr is None:
                owner, name = item, "_value"
            else:
                continue
            if owner is None or (id(owner), name) in unheld:
                continue
            found = value_kind(getattr(owner, name, None))
            if found is None:
                continue
            if found[0] != "f" and (id(owner), name) in widened:
                # Seen to get a fraction where it held a whole number or a truth value: a float from here on.
                found = ("f", found[1])
            slot = self.layout.slot(owner, name, *found)
            if slot.kind == "f":
                self.layout.any_number.add((id(owner), name))
            self.layout.write(slot)
            write_slots.append(slot)
        self.python_io[index] = (tuple(read_keys), tuple(write_slots))
        # Everything the step gives, also what is not a number and so has no slot.
        given = {(id(slot.owner), slot.name) for slot in write_slots}
        for item in writes:
            if type(item) is Attribute:
                owner = item._owner()
                if owner is not None:
                    given.add((id(owner), item.name))
            elif isinstance(item, State):
                given.add((id(item), "_value"))
        self.python_writes[index] = given

    def _given_in_python(self, index):
        """Keep compiled steps from taking as fixed what step ``index``, which runs in Python, gives a State.

        A number it gives is read from the buffers after it ran. A name, a list or
        another object is not a number the buffers can hold, and the step gives
        another one whenever it likes: a step that reads such a State runs in Python too.
        """
        from fullflow.System.State import State
        from .context import value_kind

        for component in self._step_components(index):
            for item in self.program.trace.writes.get(id(component), ()):
                if isinstance(item, State) and item._expr is None and value_kind(item._value) is None:
                    self.unreadable.setdefault((id(item), "_value"), (_GIVEN, item))

    def _read_by_python(self):
        """Give to Python the Lookups whose result a step in Python reads; True when there was one.

        The code calls a function that runs in Python where compiled code reads its
        result, and keeps what it returned in a memo. A step in Python reads the Lookup
        itself, which holds what its function last returned in Python, for whatever
        inputs that was. Such a Lookup runs in Python at its own place, as a step, and
        everything reads what it gives there.
        """
        outputs = self.layout.outside_outputs
        if not outputs or not self.python_steps:
            return False
        reads = self.program.trace.reads
        read = {id(item) for index in self.python_steps for component in self._step_components(index)
                for item in reads.get(id(component), ())}
        found = False
        for index in range(len(self.steps)):
            if index in self.python_steps:
                continue
            for component in self._step_components(index):
                state = getattr(component, "output", None)
                if state is None or outputs.get(id(state)) is not component:
                    continue
                if id(state) in read or any(id(named) in read for named in component._output_states.values()):
                    del outputs[id(state)]
                    self.python_steps[index] = _READ_BY_PYTHON
                    self._python_slots(index)
                    self._given_in_python(index)
                    found = True
                    break
        return found

    def _objects_passed(self):
        """Whether a step in Python reads a name or an object that another step in Python gives.

        The derivatives the code works out follow numbers from step to step. What
        goes from one step to another as an object they do not follow, so a
        Jacobian is then made from differences of the rows, which do.
        """
        given = set()
        for index in self.python_steps:
            slots = {(id(slot.owner), slot.name) for slot in self.python_io[index][1]}
            given |= self.python_writes.get(index, set()) - slots
        return bool(given) and any(given.intersection(self.python_io[index][0]) for index in self.python_steps)

    def _in_network_order(self, items):
        """States and attributes of a trace in the order the network holds them, the same at every run."""
        from fullflow.Engine.trace import Attribute

        found = self.__dict__.get("_network_order")
        if found is None:
            cache = self.cache
            states = {}
            for state in tuple(self.unknowns) + tuple(getattr(cache, "all_state_refs", None)
                                                      or getattr(cache, "state_refs", ())):
                states.setdefault(id(state), len(states))
            owners = {id(owner): index for index, owner in
                      enumerate(tuple(cache.component_list) + tuple(getattr(cache, "balance_list", ())))}
            found = self._network_order = (states, owners)
        states, owners = found

        def place(item):
            if type(item) is Attribute:
                return (1, owners.get(id(item._owner()), len(owners)), item.name)
            return (0, states.get(id(item), len(states)), "")

        return sorted(items, key=place)

    def _step_components(self, index):
        call = self.steps[index][0]
        owner = getattr(call, "__self__", None)
        if owner is not None:
            return (owner,)
        return tuple(block_call.__self__ for block_call in getattr(call, "calls", ())
                     if hasattr(block_call, "__self__"))

    def _allocate(self):
        sizes = self.layout.sizes
        n, m, k = len(self.unknowns), self.rows, self.lanes
        old = getattr(self, "buffers", None)
        self.buffers = {
            "values": np.zeros(max(sizes["values"], 1)),
            "values_t": np.zeros(max(sizes["values"], 1) * k),
            "previous": np.zeros(max(sizes["previous"], 1)),
            "second": np.zeros(max(sizes["second"], 1)),
            "x": np.zeros(max(n, 1)),
            "x_t": np.zeros(max(n, 1) * k),
            "out": np.zeros(max(m, 1)),
            "out_t": np.zeros(max(m, 1) * k),
            "scalars": np.zeros(4),
            "held_out": np.zeros(max(self.consistency_rows or 0, 1)),
            # What a compiled step loop restores when a step fails.
            "keep_values": np.zeros(max(sizes["values"], 1)),
            "keep_previous": np.zeros(max(sizes["previous"], 1)),
            "keep_second": np.zeros(max(sizes["second"], 1)),
            # Arrays a compiled step loop fills and reads, never copied from Python objects.
            "work": np.zeros(max(sizes["work"], 1)),
        }
        if old is not None:
            # Slots added later go at the end; what the buffers held stays in place.
            for name, data in old.items():
                if name in self.buffers:
                    self.buffers[name][:len(data)] = data
        # What the step loop is told of this model, and the room for its own arrays: made by
        # whoever uses the loop, and none of the layout's.
        given = self._loop_buffers or {}
        self.buffers[kernel.PLAN] = given.get(kernel.PLAN, _NO_PLAN)
        self.buffers[kernel.SCRATCH] = given.get(kernel.SCRATCH, _NO_SCRATCH)
        self.pointers = (ctypes.c_void_p * len(_BUFFERS))(
            *(self.buffers[name].ctypes.data for name in _BUFFERS))
        self.address = ctypes.addressof(self.pointers)

    def _give(self, given):
        """Point the step loop's buffers at ``given``, which one user of the loop made for itself."""
        self._loop_buffers = given
        for name, array in given.items():
            self.buffers[name] = array
            self.pointers[_BUFFERS.index(name)] = array.ctypes.data

    def step_code(self, name, callees, given):
        """The step loop's function ``name`` for this program's buffers; see ``kernel``.

        ``callees`` are the compiled functions of this program that the loop calls,
        by the names it has for them; None for one this model has no use for.
        ``given`` holds the loop's two buffers as its user filled them: a program
        can have several users, each with a plan of its own.
        """
        from .library import _lapack

        for again in (True, False):
            text, links, _ = kernel.program()
            try:
                library_code = jit.Library(text, quick=True)
                break
            except RuntimeError:
                # LLVM as it is here does not take the text that comes with the package: it is
                # read here, which gives the text this LLVM writes.
                if not again:
                    raise
                kernel.refuse()
        addresses = {}
        for link in links:
            if link.startswith("lapack_"):
                addresses[link] = _lapack(link[len("lapack_"):])
            else:
                callee = callees.get(link)
                addresses[link] = 0 if callee is None else ctypes.cast(callee.call, ctypes.c_void_p).value
        self._link(library_code, (), addresses, False)
        function = self._made(Function(library_code, name, (), addresses, kind="loop"))
        function.given = given
        return function

    # ---- Python steps ---------------------------------------------------------------------
    def _run_python_step(self, index, address):
        """Run step ``index`` in Python for the compiled code that called; 1 where it ran, 0 where it did not.

        The code that called takes no error. Ctrl-C is held back while it runs
        (``_call``): once one has arrived, no further step is run, so that the
        code stops and the interrupt is given.
        """
        entered = False
        began = time.perf_counter()
        try:
            self._in_python += 1
            entered = True
            if interrupts.arrived and interrupts.held(self):
                self.python_error = KeyboardInterrupt()
                return 0
            if index >= outside.FIRST:
                number, row = divmod(index - outside.FIRST, outside.ROWS)
                self.layout.outside_list[number].fill(self.layout, self.buffers, row)
                return 1
            if self._tangent_mode:
                self._python_step_tangents(index)
            else:
                self._python_step_values(index)
            return 1
        except Exception as error:  # noqa: BLE001 - reported by evaluating in Python
            self.python_error = error
            return 0
        except BaseException as error:  # noqa: BLE001
            # Ctrl-C, or an exit: it cannot pass through the code that called, which stops with a
            # status, and goes on its way when that has returned (``_go_on``).
            self.python_error = self._stopped = error
            return 0
        finally:
            if entered:
                self._in_python -= 1
            self._python_seconds += time.perf_counter() - began

    def _python_inputs(self, index):
        slots = self.layout.slots
        if self.layout.network_readers:
            # A function that reads States on its own may read any of them.
            return [key for key in self.layout.written if key in slots]
        reads, _ = self.python_io[index]
        return [key for key in reads if key in slots and key in self.layout.written]

    def _python_step_values(self, index):
        if self._watched:
            self._watched_step(index)
            return
        loose = self._watching(index)[4]
        self.layout.scatter(self.buffers, self._python_inputs(index))
        if loose:
            # What compiled steps left on objects of the model's own: nothing shows whether this step reads it.
            self.layout.scatter(self.buffers, [(id(slot.owner), slot.name) for slot in loose])
        self.steps[index][0]()
        _, writes = self.python_io[index]
        self._same_kinds(index, writes)
        self.layout.gather_slots(self.buffers, writes)
        # A step in Python can also give another value to what the code reads as it runs.
        self.layout.gather_slots(self.buffers, self._read_as_it_runs())
        self.layout.gather_slots(self.buffers, loose)

    def _same_kinds(self, index, slots, given=True):
        """Stop with ``_Missed`` where step ``index`` left a number of another kind than its slot holds.

        The code was made for a float, a whole number, a truth value or an array of
        one shape. A float slot takes a whole number or a truth value as the float
        it equals. A component that gives a fraction where it gave a whole number
        or a truth value when the code was made needs new code, which holds a
        float there from then on: this code is out of date, and Python takes the point.
        What is no number at all, or an array of another shape, gets no place in
        the next code. ``given`` False is for what the step did not give by its
        trace: the numbers that code reads as it runs from objects of the model's own.
        """
        other = None
        for slot in slots:
            value = getattr(slot.owner, slot.name, None)
            if slot.shape:
                found = value_kind(value)
                if found is not None and found[1] == slot.shape and (slot.kind == "f" or found[0] == slot.kind):
                    continue
            else:
                found = number_kind(value)
                if found is not None and not found[1] and (slot.kind == "f" or found[0] == slot.kind):
                    continue
            key = (id(slot.owner), slot.name)
            if found is not None and found[1] == slot.shape:
                self.cache.__dict__.setdefault("_widened", {})[key] = slot.owner
            elif given:
                self.cache.__dict__.setdefault("_no_slot", {})[key] = slot.owner
            other = other or slot
        if other is not None:
            self.stale = True
            name = ", ".join(component.name for component in self._step_components(index))
            raise _Missed(f"{name} gave {other.name.lstrip('_')} a value of another kind than before")

    # ---- Steps in Python while the buffers are ahead ------------------------------------------
    def _adrift(self):
        """Whether the buffers are at another time than the network: steps were taken on them alone."""
        found = self.__dict__.get("_clock")
        if found is None or found[0] != len(self.layout.slots):
            clock = getattr(getattr(self.cache, "network", None), "time", None)
            slot = self.layout.find(clock, "_value") if clock is not None else None
            found = self._clock = (len(self.layout.slots), clock, slot)
        _, clock, slot = found
        return slot is not None and self.buffers[slot.buffer][slot.offset] != clock._value

    def python_in_loop(self):
        """Why the step loop cannot take this code with its steps in Python, or None when it can.

        The loop takes its steps on the buffers. A component that runs in Python
        must then get everything it reads from the buffers, or read what stays as
        it is for the whole run, and the order of the components must hold with
        what its trace showed it to read and write.
        """
        if not (self.python_steps or self.load_steps):
            return None
        if self.unwatched is not None:
            return self.unwatched
        if self.missed is not None:
            return "a component that runs in Python read or wrote what its trace had not shown"
        if self.load_steps:
            return "a component that runs in Python is evaluated once for all the iterations of a solve"
        from fullflow.Engine.trace import Attribute
        from fullflow.System.Components.Lookup import Lookup
        from fullflow.System.Components.Maps import Map
        from fullflow.System.Components.Sensor import Sensor, SensorCondition
        from fullflow.System.Components.Sequence import Sequence

        trace = self.program.trace
        slots = self.layout.slots
        made = False
        in_python = {id(component) for index in self.python_steps for component in self._step_components(index)}
        for index in self.python_steps:
            if self.program.blocks[index].cyclic:
                return "components that run in Python need more than one pass"
            components = self._step_components(index)
            if len(components) != 1:
                return "components that run in Python need more than one pass"
            component = components[0]
            if trace.rate_reads.get(id(component)):
                return f"{component.name} runs in Python and reads a rate of change"
            if self._holds_condition(component, SensorCondition):
                # Read from the object itself, past everything that is followed.
                return f"{component.name} runs in Python and holds what a Sensor keeps between steps"
            numbers = {(id(slot.owner), slot.name) for slot in self.python_io[index][1]}
            if any(key not in numbers for key in self.python_writes[index]):
                # The loop keeps numbers: what every State held at the step before, what a full
                # history holds of every step, and what is put back when a step is not kept.
                return f"{component.name} runs in Python and gives a State or itself what is not a number"
            for item in trace.reads.get(id(component), ()):
                if type(item) is not Attribute:
                    continue
                owner = item._owner()
                if owner is None or (id(owner), item.name) in slots:
                    continue
                if item.name == "_transient_dt":
                    # The step size, which the loop gives to the buffers at every step.
                    self.layout.slot(owner, "_transient_dt", "f", ())
                    made = True
                elif id(owner) not in in_python and isinstance(owner, (Lookup, Map, Sensor, SensorCondition, Sequence)):
                    # What compiled code does for such a component it does in the buffers alone.
                    return f"{component.name} runs in Python and reads what {owner.name} keeps between steps"
        if made:
            self._allocate()
        if not self._schedule_holds(watched=True):
            return "the components cannot be put in one fixed order"
        return None

    def _holds_condition(self, component, kind) -> bool:
        """Whether ``component`` holds an object of ``kind``; asked at every step, and looked up once for each make of it."""
        known = self.__dict__.setdefault("_condition_holders", {})
        found = known.get(id(component))
        count = len(vars(component))
        if found is None or found[0] != count:
            found = known[id(component)] = (count, any(isinstance(held, kind) for held in self._holds(component)))
        return found[1]

    @staticmethod
    def _holds(component):
        """What ``component`` holds in its attributes, and in the lists, tuples and dictionaries among them."""
        found = []
        for value in list(vars(component).values()):
            if isinstance(value, dict):
                found.extend(value.values())
            elif isinstance(value, (list, tuple, set, frozenset, collections.deque)):
                found.extend(value)
            else:
                found.append(value)
        return found

    def kept_fixed(self):
        """Whether a stretch of steps on the buffers can be kept, as far as the steps in Python go.

        A component that runs in Python can change anything it can reach, and
        only some of it is looked at after each of its calls (``_watched_step``).
        Where a stretch of steps ends, everything the code took as fixed is
        checked, and everything such a component holds that is too large to
        compare at every call. A stretch that fails is not kept: Python takes it,
        and finds what changed.
        """
        if not self.python_steps:
            return True
        held = self._held
        return self.assumptions_hold(True) and (held is None or (self._as_held(held[1]) and self._as_held(held[3])))

    def synced(self):
        """The buffers were given what the network holds, or the network what they hold.

        Python may have run the model's own code since the copies of what the
        steps in Python hold were taken: they are taken anew when next they count.
        """
        self._held = None

    def _capture(self):
        """Copies of what the steps in Python hold and can reach: ([(object, {name: copy})] of what is small, of what is large, ...).

        A list a component appends to, an array it writes into, an object of its
        own that it changes: what it remembers from one call to the next, if it
        does change them. The solver's own steps put such things back when a
        step is not kept. A step loop keeps its numbers in the buffers, where
        Python's memory is not, so a component that changes such a thing cannot
        be in the loop, and what it changed before that was seen is put back.
        Looked at are what the component holds itself, what another component
        holds that it holds, and what a State holds that it reads and that is
        not a number. What is small is compared after every call of the
        component, the rest where a stretch of steps ends (``kept_fixed``), and
        with it, as the last of the four, everything else that the solver's own
        steps put back: what the other components hold and what any State holds
        that is not a number. A component reaches those through a module, a
        function or an object that is not followed.
        The numbers a component gives itself are not among what changes: the
        buffers hold them, and each call leaves the component as it found it.
        """
        from fullflow.Solvers.linearization.checkpoints import _copy, captured
        from fullflow.Solvers.state_copy import _SCALAR_TYPES, copy_state_value

        def kept(value):
            """A copy of what a State holds: an object of the model's own as the solver's own steps copy it."""
            copied = _copy(value)
            if copied is value:
                # What cannot change is kept as it is; an object of the model's own is copied.
                if isinstance(getattr(value, "__dict__", None), dict) \
                        and not isinstance(value, (type, types.ModuleType, types.FunctionType)):
                    return copy_state_value(value)
                return value
            if type(value) is np.ndarray and not value.dtype.hasobject:
                return copied
            # A list or a dictionary, with copies of the objects in it.
            return copy_state_value(value)
        from fullflow.System.Component import Component
        from fullflow.System.State import State
        from .context import RUNTIME_ATTRIBUTES

        steps = [component for index in sorted(self.python_steps) for component in self._step_components(index)]
        roots, seen = [], set()
        for component in steps:
            if id(component) not in seen:
                seen.add(id(component))
                roots.append(component)
        for component in steps:
            # Another component that it holds is reached through it. A Sequence, a Sensor, a
            # Lookup or a Map keeps what the solver itself changes as it goes.
            for value in tuple(getattr(component, "__dict__", {}).values()):
                inside = value.values() if isinstance(value, dict) else value if isinstance(value, (list, tuple)) else (value,)
                for item in inside:
                    if isinstance(item, Component) and id(item) not in seen \
                            and not type(item).__module__.startswith("fullflow."):
                        seen.add(id(item))
                        roots.append(item)
        try:
            slots = self.layout.slots
            # What the buffers hold, and what the solver gives every component, is not what a component keeps.
            entries = [(holder, {name: value for name, value in attributes.items()
                                 if (id(holder), name) not in slots and name not in RUNTIME_ATTRIBUTES})
                       for holder, attributes in captured(getattr(self.cache, "network", None), None, roots=roots)]
            # What a State holds that has no place in the buffers: what is not a number, and a number
            # that no code reads and no step gives by the State's ``value``.
            trace = self.program.trace
            states = {}
            for component in steps:
                found = list(trace.reads.get(id(component), ())) + list(trace.writes.get(id(component), ()))
                for value in list(getattr(component, "__dict__", {}).values()) \
                        + list(getattr(component, "_output_states", {}).values()):
                    found.extend((value,) if isinstance(value, State) else getattr(value, "_flat_members", ()))
                for item in found:
                    if isinstance(item, State):
                        states[id(item)] = item
            for state in states.values():
                if (id(state), "_value") not in slots:
                    value = state._value
                    entries.append((state, {"_value": value if type(value) in _SCALAR_TYPES else kept(value)}))
            reached = {id(holder) for holder, _ in entries}
            # Large arrays that are as they were at the last copy are not copied again.
            arrays = (self.__dict__.get("_beyond_arrays") or {}, {})
            network = getattr(self.cache, "network", None)
            # The model's own components: a Sequence, a Sensor, a Lookup or a Map keeps what the
            # solver itself changes as it goes.
            others = [component for component in getattr(network, "component_list", ())
                      if id(component) not in seen and not type(component).__module__.startswith("fullflow.")]
            beyond = [(holder, {name: value for name, value in attributes.items()
                                if (id(holder), name) not in slots and name not in RUNTIME_ATTRIBUTES})
                      for holder, attributes in captured(network, arrays, roots=others)
                      if id(holder) not in reached]
            self._beyond_arrays = arrays[1]
            for state in getattr(self.cache, "all_state_refs", None) or ():
                if id(state) not in reached and (id(state), "_value") not in slots and state._expr is None:
                    value = state._value
                    if type(value) not in _SCALAR_TYPES and type(value) is not np.ndarray:
                        beyond.append((state, {"_value": kept(value)}))
            beyond = [(holder, attributes) for holder, attributes in beyond if attributes]
        except Exception:
            entries, beyond = [], []
            if self.unwatched is None:
                self.unwatched = "a component that runs in Python holds what cannot be copied"
        small, large, room = [], [], _SMALL
        for holder, attributes in entries:
            near, far = {}, {}
            for name, value in attributes.items():
                weight = _weight(value)
                if weight <= room:
                    room -= weight
                    near[name] = value
                else:
                    far[name] = value
            if near:
                small.append((holder, near))
            if far:
                large.append((holder, far))
        # The small ones once more in a row, as they are gone through after every call.
        return (small, large, [(holder, name, value) for holder, attributes in small for name, value in attributes.items()],
                beyond, [(component, frozenset(vars(component))) for component in roots[:len(set(map(id, steps)))]])

    def _as_held(self, entries) -> bool:
        """Whether the steps in Python hold what ``entries`` has of them; what they do not is put back.

        The step loop then does without this model: Python's own steps keep such a memory right.
        """
        absent, unchanged = checkpoints._ABSENT, checkpoints._unchanged
        fine = True
        for holder, attributes in entries:
            for name, value in attributes.items():
                try:
                    now = getattr(holder, name, absent)
                except Exception:
                    now = absent
                if now is not value and not unchanged(now, value):
                    fine = False
                    break
            if not fine:
                break
        if fine:
            return True
        held = self._held
        try:
            checkpoints.put_back(entries if held is None else held[0] + held[1] + held[3])
        except Exception:
            pass
        if self.unwatched is None:
            self.unwatched = ("a component that runs in Python changes, from one call to the next, "
                              "a list, an array or another object that it holds or reaches")
        return False

    def _near(self):
        """What the code took as fixed that a step in Python may change with nothing to show it.

        ([(how its values are got, where from, the values, the guards)], [guards looked at one by one]).
        A State and a plain attribute of a component are followed as the step
        writes them. An object of the model's own, wherever it is kept, a module
        and a class of the model's, what a function keeps of the names around
        it, and the network itself are not: the numbers, the names and the
        objects of the model's own that the code took of them are looked at
        after every call of a step in Python (``_watched_step``), together with
        the lists and dictionaries among them that are small. Everything else
        the code took as fixed, which is how the model is made and what it is
        made of, is checked where a stretch of steps ends (``kept_fixed``).
        """
        import operator
        import types

        from fullflow.System.Component import Component
        from fullflow.System.Network import Network
        from fullflow.System.State import State, is_state_like
        from .context import ItemKinds, NumberKind, Own, TableShape, _Namespace, _installed_namespace

        if self.__dict__.get("_assumptions") is None:
            self.assumptions_hold(True)
        mark = self._assumptions[0]
        found = self.__dict__.get("_near_guards")
        if found is not None and found[0] == mark:
            return found[1], found[2]
        own = {}

        def of_the_model(name):
            """Whether the module ``name`` is the model's own, not an installed package's."""
            known = own.get(name)
            if known is None:
                space = getattr(sys.modules.get(name), "__dict__", None)
                known = own[name] = type(space) is dict and not _installed_namespace(space)
            return known

        def near(owner):
            if type(owner) is _Namespace:
                return not _installed_namespace(owner.namespace)
            if isinstance(owner, (State, Component)) or is_state_like(owner):
                return False
            if isinstance(owner, Network) or isinstance(owner, types.CellType):
                return True
            if isinstance(owner, types.ModuleType):
                return of_the_model(owner.__name__)
            if isinstance(owner, (type, types.FunctionType)):
                return of_the_model(getattr(owner, "__module__", None) or "")
            if isinstance(owner, _PROGRAM):
                return False
            return of_the_model(type(owner).__module__ or "")

        def chosen(owner, guard):
            """Whether a function, a class or a State is kept under this name as a choice.

            A module and a class hold what they are made of under its own name.
            Under another name, and on any other object, it is what the model
            is to use, which a step in Python may change.
            """
            if isinstance(guard.value, types.ModuleType):
                return False
            if type(owner) is _Namespace or isinstance(owner, (types.ModuleType, type)):
                return getattr(guard.value, "__name__", None) != guard.name
            return True

        def data(value):
            """Whether ``value`` is something a model works with, not what it is made of."""
            if isinstance(value, _PROGRAM) or isinstance(value, (State, Component, Network)) or is_state_like(value):
                return False
            return not isinstance(value, (type, property, staticmethod, classmethod))

        groups, slow, seen = {}, [], set()
        for context in self.contexts + tuple(self.entry_contexts):
            for guard in context.guards.values():
                owner = guard.owner
                wrapped = isinstance(owner, (Own, TableShape, ItemKinds, NumberKind))
                inner = owner.owner if wrapped else owner
                source = inner.namespace if type(inner) is _Namespace else inner
                # The same value under the same name, taken by several pieces of code, is looked at once.
                key = (id(source), type(owner), guard.name, id(guard.value), guard.digest is None)
                if key in seen:
                    continue
                seen.add(key)
                if not near(inner):
                    continue
                if isinstance(inner, types.FunctionType):
                    # What a function keeps for the arguments it is not given.
                    if guard.name in ("__defaults__", "__kwdefaults__") and guard.value is not None and not wrapped:
                        groups.setdefault(id(source), (source, False, []))[2].append(guard)
                    continue
                if guard.digest is not None:
                    # A list or a dictionary counts by what it holds: looked at here while it is small.
                    if type(guard.value) is not np.ndarray and _weight(guard.value) <= _SMALL_GUARD:
                        slow.append(guard)
                elif wrapped:
                    slow.append(guard)
                elif not data(guard.value) and not chosen(inner, guard):
                    continue
                elif type(guard.value) is float and guard.value != guard.value:
                    slow.append(guard)
                else:
                    groups.setdefault(id(source), (source, type(owner) is _Namespace, []))[2].append(guard)
        fast = []
        for source, named, guards in groups.values():
            names = [guard.name for guard in guards]
            getter = operator.itemgetter(*names) if named else operator.attrgetter(*names)
            # One name gives the value itself, several give them in a row.
            values = guards[0].value if len(guards) == 1 else tuple(guard.value for guard in guards)
            fast.append((getter, source, values, guards))
        self._near_guards = (mark, fast, slow)
        return fast, slow

    def _near_holds(self, back=True) -> bool:
        """Whether the last step in Python left alone what ``_near`` looks at.

        With ``back``, what it did not leave alone is put back, and the step loop
        does without this model from here on.
        """
        fast, slow = self._near()
        failed = []
        for getter, source, values, guards in fast:
            try:
                now = getter(source)
            except Exception:
                now = _MISSING
            if now is values or (len(guards) > 1 and now is not _MISSING and all(map(operator.is_, now, values))):
                continue
            # Another object under a name: it may be an equal number.
            failed.extend(guard for guard in guards if not self._checked(guard))
        failed.extend(guard for guard in slow if not self._checked(guard))
        if not failed:
            return True
        if not back:
            return False
        for guard in failed:
            owner = guard.owner
            if guard.digest is None and guard.value is not _MISSING and not isinstance(
                    owner, (Own, TableShape, ItemKinds, NumberKind)):
                # The number, the name or the object that was there before the call.
                try:
                    put(owner, guard.name, guard.value)
                except Exception:
                    pass
        if self.unwatched is None:
            self.unwatched = ("a component that runs in Python changes what the other components read from an "
                              "object, a module or a class")
        return False

    @staticmethod
    def _checked(guard) -> bool:
        try:
            return bool(check(guard))
        except Exception:
            return False

    def remembered(self):
        """Keys of the numbers the steps in Python give: what they may keep from one call to the next.

        The States and the plain attributes they give, and the numbers on objects
        of the model's own that they are handed.
        """
        found = set()
        for index in self.python_steps:
            # A State too: one that a component gives at some of its calls only keeps what it was
            # last given, and one that it gives at every call is given again where it counts.
            found.update((id(slot.owner), slot.name) for slot in self.python_io[index][1])
            found.update((id(slot.owner), slot.name) for slot in self._watching(index)[4])
        return found

    def _carried(self):
        """Keys of the numbers on objects of the model's own that the code reads as it runs.

        They were seen to change, and a step in Python may be what changes them.
        While the buffers are ahead of the network they are carried in the
        buffers like what compiled steps leave on such objects: given to each
        step in Python, read back after it, and given to the network with the
        steps that are kept (``refresh_caches``).
        """
        from fullflow.System.Component import Component
        from fullflow.System.State import State

        slots = self.layout.slots
        marks = self.cache.__dict__.get("_varying_attributes") or {}
        found = self.__dict__.get("_carried_keys")
        if found is None or found[0] != (len(slots), len(marks)):
            written = self.layout.written
            # A global is named by its module's dictionary; its slot is on the ``_Namespace`` that reads it.
            keys = [(id(owner), key[1]) if type(owner) is _Namespace else key for key, owner in marks.items()]
            keys = [key for key in keys if key in slots and key not in written
                    and slots[key].buffer != "work" and slots[key].name == key[1]
                    and not isinstance(slots[key].owner, (State, Component))
                    and (type(slots[key].owner) is _Namespace
                         or not type(slots[key].owner).__module__.startswith("fullflow."))]
            found = self._carried_keys = ((len(slots), len(marks)), keys)
        return found[1]

    def _watching(self, index):
        """(what step ``index`` may read, what it may write, the slots it is given, ...) while it is watched.

        The last two are the number of slots this was worked out for, and the slots
        of the numbers that the model keeps on objects of its own that are neither
        States nor components. Nothing shows whether a step in Python reads or
        writes those, so it is given them all and all are read back after it.
        """
        from fullflow.System.Component import Component
        from fullflow.System.State import State

        slots = self.layout.slots
        found = self._watch.get(index)
        if found is None or found[3] != len(slots):
            component = self._step_components(index)[0]
            trace = self.program.trace
            written = self.layout.written
            if self.layout.network_readers:
                # A function that reads States on its own may read any of them.
                given = [key for key in written if key in slots]
            else:
                given = [key for key in self.python_io[index][0] if key in slots]
            loose = [key for key in written if key in slots and slots[key].buffer != "work"
                     and not isinstance(slots[key].owner, (State, Component))
                     and not type(slots[key].owner).__module__.startswith("fullflow.")]
            # The same for the numbers on such objects that the code reads as it runs: a step in
            # Python may be what gives them.
            loose += self._carried()
            # What the step gives, it is given first: a State it gives on some of its ways only
            # keeps what it was last given, and a number it keeps in a plain attribute and gives
            # anew at each call, as a peak or a count, is its memory. The buffers hold both
            # between the calls. The time is given whether the trace saw it read or not.
            own = [(id(slot.owner), slot.name) for slot in self.python_io[index][1]]
            clock = getattr(getattr(self.cache, "network", None), "time", None)
            if clock is not None and (id(clock), "_value") in slots:
                own.append((id(clock), "_value"))
            # A State the component holds may be read past its ``value``, as its text is.
            for part in self._step_components(index):
                for value in list(vars(part).values()) + list(getattr(part, "_output_states", {}).values()):
                    members = (value,) if isinstance(value, State) else getattr(value, "_flat_members", ())
                    own.extend((id(member), "_value") for member in members
                               if isinstance(member, State) and member._expr is None
                               and (id(member), "_value") in slots)
            # The plain numbers of a component it holds may be read past what is followed, as
            # through the dictionary of its attributes.
            others = {id(value) for part in self._step_components(index) for value in self._holds(part)
                      if isinstance(value, Component)}
            if others:
                own.extend(key for key, slot in slots.items() if key[0] in others and slot.buffer != "work"
                           and slot.owner is not None and id(slot.owner) == key[0] and slot.name == key[1])
            taken = set(given)
            for key in loose + own:
                if key not in taken:
                    taken.add(key)
                    given.append(key)
            loose = tuple(slots[key] for key in loose)
            # What it is given and neither gives by its trace nor has read back after it: a value
            # given to one of these past what is followed shows as another object afterwards.
            taken = {id(slot) for slot in self.python_io[index][1]} | {id(slot) for slot in loose}
            handed = tuple((slot, slot.owner, slot.name) for slot in map(slots.get, given) if id(slot) not in taken)
            found = self._watch[index] = (frozenset(trace.reads.get(id(component), ())),
                                          frozenset(trace.writes.get(id(component), ())), given, len(slots),
                                          loose, handed)
        return found

    def _watched_step(self, index):
        """Run a step in Python on what the buffers hold, and see that it kept to its trace.

        The network's own objects are given the values the step reads, and get
        back what they held when the step has run, with everything else the step
        changed: the buffers are ahead of the network, which stays as it was until
        the steps taken on them are kept.
        """
        trace = tracing
        reads, writes, given, _, loose, looked = self._watching(index)
        slots = self.layout.slots
        written = self.layout.written
        gives = self.python_io[index][1]
        held = [(slot, getattr(slot.owner, slot.name, None)) for slot in map(slots.get, given)]
        frame = None
        as_it_was = True
        try:
            self.layout.scatter(self.buffers, given)
            # What each was handed, to see afterwards what was given another value past what is followed.
            handed = [getattr(owner, name, None) for _, owner, name in looked]
            try:
                frame = trace.watched_call(self.steps[index][0])
            except BaseException as error:
                frame = getattr(error, "watched", None)
                raise
            if frame.unkept is not None:
                name = ", ".join(component.name for component in self._step_components(index))
                self.unwatched = (f"{name} runs in Python and gives itself a function, a State or a component "
                                  f"({frame.unkept.lstrip('_')})")
                raise _Missed(self.unwatched)
            self._unfollowed(frame, looked, handed)
            self._kept_to(index, frame, reads, writes)
            self._same_kinds(index, gives)
            # The numbers that the other components read from objects of the model's own are theirs
            # to give. A step in Python that gives one of them keeps something there that the
            # steps taken on the buffers do not put back where they are not kept.
            others = self._read_as_it_runs() + loose
            if others:
                self._same_kinds(index, others, False)
                self._left_alone(index, others)
            self.layout.gather_slots(self.buffers, gives)
        finally:
            for owner, name, value in (list(frame.before.values()) if frame is not None and frame.before else ()):
                # What it wrote, also beyond its trace and on its way to an error.
                try:
                    if value is trace._ABSENT:
                        object.__delattr__(owner, name)
                    else:
                        object.__setattr__(owner, name, value)
                except (AttributeError, TypeError):
                    pass
            for slot, value in held:
                try:
                    put(slot.owner, slot.name, value, (id(slot.owner), slot.name) in written)
                except (AttributeError, TypeError):
                    pass
            # Looked at whatever way the call ended: also on its way to an error, or to a step
            # that Python takes, the network gets back what the call changed.
            as_it_was = self._as_it_was()
        if not as_it_was:
            raise _Missed(self.unwatched)

    def _as_it_was(self) -> bool:
        """Whether the last step in Python changed nothing that is not followed; what it changed is put back.

        That is what it holds or reaches, and what the other components read from
        the objects, the modules and the classes of the model.
        """
        held = self._held
        kept = True
        if held is not None:
            absent = checkpoints._ABSENT
            for holder, name, value in held[2]:
                now = getattr(holder, name, absent)
                if now is not value and not (type(value) is np.ndarray and type(now) is np.ndarray
                                             and now.shape == value.shape and now.dtype == value.dtype
                                             and np.array_equal(now, value, equal_nan=value.dtype.kind == "f")):
                    # Another object under the name: it may hold the same.
                    kept = self._as_held(held[0])
                    break
            for component, names in held[4]:
                attributes = vars(component)
                if len(attributes) != len(names) or attributes.keys() != names:
                    # A name it added past what is followed, as through the dictionary of its
                    # attributes: nothing would carry it, and it is taken away again.
                    for name in [name for name in attributes if name not in names]:
                        attributes.pop(name, None)
                    kept = self._as_held(held[0] + held[1]) and False
                    if self.unwatched is None:
                        self.unwatched = ("a component that runs in Python gives itself another attribute "
                                          "from one call to the next")
        return self._near_holds() and kept

    def _left_alone(self, index, slots):
        """Stop with ``_Missed`` where step ``index`` gave a number that the other components read from an object."""
        buffers = self.buffers
        for slot in slots:
            value = getattr(slot.owner, slot.name, None)
            try:
                if slot.shape:
                    source = buffers[slot.buffer][slot.offset:slot.offset + slot.size]
                    same = np.array_equal(np.asarray(value, dtype=float).ravel(), source, equal_nan=True)
                else:
                    held = float(buffers[slot.buffer][slot.offset])
                    now = float(value)
                    same = now == held or (now != now and held != held)
            except (TypeError, ValueError):
                same = False
            if not same:
                name = ", ".join(component.name for component in self._step_components(index))
                self.unwatched = (f"{name} runs in Python and changes a number ({slot.name.lstrip('_')}) that other "
                                  "components read from an object, a module or a class")
                raise _Missed(self.unwatched)

    def _unfollowed(self, frame, looked, handed):
        """Add to ``frame`` what the call gave a value past what is followed.

        A State is followed through its ``value`` and a component through its
        attributes. A value given to where the State keeps it, or put into the
        array a State was handed, shows as another object, or as other numbers,
        than the step was handed.
        """
        for (slot, owner, name), before in zip(looked, handed):
            now = getattr(owner, name, None)
            if now is before:
                if not slot.shape:
                    continue
                # The same array: what it holds may have been written into.
                source = self.buffers[slot.buffer][slot.offset:slot.offset + slot.size]
                if type(now) is np.ndarray and now.size == slot.size and np.array_equal(now.ravel(), source, equal_nan=True):
                    continue
            if isinstance(owner, State):
                frame.writes.add(owner)
            elif isinstance(owner, Component):
                key = tracing._attribute(owner, name)
                if key is not None:
                    frame.writes.add(key)

    def _kept_to(self, index, frame, reads, writes):
        """Stop with ``_Missed`` where the call that ``frame`` followed went beyond the trace of step ``index``."""
        if frame.history or frame.rate_reads:
            # What a State held at the step before is in the buffers, where Python does not look.
            name = ", ".join(component.name for component in self._step_components(index))
            self.unwatched = f"{name} runs in Python and reads what a State held before the step, or a rate of change"
            raise _Missed(self.unwatched)
        if not (frame.reads <= reads and frame.writes <= writes):
            # It may have read what the buffers hold and it was not given, and what it wrote
            # beyond its trace no code reads: Python takes the step, and the components are
            # put in order again with what it showed.
            self.missed = (index, frame.reads - reads, frame.writes - writes)
            raise _Missed("a component that runs in Python read or wrote what its trace had not shown")

    def _read_as_it_runs(self):
        """The slots of the numbers that the code reads as it runs from the model's own objects.

        They are the numbers of a component, a class, a module or another object that
        were seen to change, and that the code does not store itself. They are read
        when a solve starts and, as a step in Python may change them too, after each
        such step.
        """
        slots = self.layout.slots
        found = self.__dict__.get("_marked_slots")
        if found is None or found[0] != len(slots):
            marks = self.cache.__dict__.get("_varying_attributes") or {}
            written = self.layout.written
            # A global is named by its module's dictionary; its slot is on the ``_Namespace`` that reads it.
            marks = {(id(owner), key[1]) if type(owner) is _Namespace else key for key, owner in marks.items()}
            chosen = [slots[key] for key in marks if key in slots and key not in written
                      and slots[key].buffer != "work"]
            for key, view in self.layout.views.items():
                if key[:2] in marks and (id(view), "value") in slots:
                    chosen.append(slots[(id(view), "value")])
            found = self._marked_slots = (len(slots), tuple(chosen))
        return found[1]

    def _python_step_tangents(self, index):
        """Values as above; tangents by small differences of this step in Python.

        Only inputs that carry derivatives are moved: one at a time when there are
        few (the local Jacobian is kept for the same point), else along each
        direction being differentiated.
        """
        layout, buffers, k = self.layout, self.buffers, self.lanes
        _, writes = self.python_io[index]
        values, tangents = buffers["values"], buffers["values_t"].reshape(-1, k)
        positions = []
        for key in self._python_inputs(index):
            slot = layout.slots[key]
            if slot.kind == "f":
                positions.extend(range(slot.offset, slot.offset + slot.size))
        positions = np.asarray(positions, dtype=np.int64)
        outputs = np.asarray([p for slot in writes if slot.kind == "f"
                              for p in range(slot.offset, slot.offset + slot.size)], dtype=np.int64)
        incoming = tangents[positions] if len(positions) else np.zeros((0, k))
        moving = np.flatnonzero(np.any(incoming != 0.0, axis=1))
        positions, incoming = positions[moving], incoming[moving]
        point = values[positions].copy()
        if len(positions) <= k:
            cached = self._local.get(index)
            if cached is not None and np.array_equal(cached[0], positions) \
                    and np.array_equal(cached[1], point):
                local = cached[2]
            else:
                self._python_step_values(index)
                base = values[outputs].copy()
                local = np.zeros((len(outputs), len(positions)))
                for column, position in enumerate(positions):
                    original = values[position]
                    step = 1.4901161193847656e-08 * max(abs(original), 1.0)
                    values[position] = original + step
                    self._python_step_values(index)
                    local[:, column] = (values[outputs] - base) / step
                    values[position] = original
                self._local[index] = (positions.copy(), point, local)
            result = local @ incoming
        else:
            self._python_step_values(index)
            base = values[outputs].copy()
            result = np.zeros((len(outputs), k))
            scale = max(float(np.max(np.abs(point))), 1.0)
            for lane in range(k):
                direction = incoming[:, lane]
                size = float(np.max(np.abs(direction)))
                if size == 0.0:
                    continue
                step = 1.4901161193847656e-08 * scale / size
                values[positions] = point + step * direction
                self._python_step_values(index)
                result[:, lane] = (values[outputs] - base) / step
                values[positions] = point
        # Leave the States and buffers at the unperturbed point.
        self._python_step_values(index)
        if len(outputs):
            tangents[outputs] = result

    # ---- Running -----------------------------------------------------------------------
    def guards_hold(self, every=True):
        return not self.stale and all(context.guards_hold(every) for context in self.contexts)

    def assumptions_hold(self, every=True):
        """``guards_hold`` for the program and every entry made from it, each assumption checked once.

        The entries read the same objects, so most of their assumptions are shared.
        """
        from .context import _changes_between_steps, _same, guards_hold, split_guards

        if self.stale:
            return False
        contexts = self.contexts + tuple(self.entry_contexts)
        mark = (len(contexts), sum(len(context.guards) for context in contexts))
        saved = self.__dict__.get("_assumptions")
        if saved is None or saved[0] != mark:
            unique = {}
            for context in contexts:
                for key, guard in context.guards.items():
                    kept = unique.setdefault(key, [])
                    if not any(other.digest == guard.digest and _same(other.value, guard.value) for other in kept):
                        kept.append(guard)
            guards = [guard for kept in unique.values() for guard in kept]
            saved = self._assumptions = (
                mark, split_guards(guards),
                split_guards(guard for guard in guards if _changes_between_steps(guard)))
        return guards_hold(saved[1] if every else saved[2])

    def load(self, dt, every=True):
        """Read the network's current values; False if the code no longer fits them.

        ``every`` False checks only what can change between the steps of one solve.
        """
        if not self.guards_hold(every):
            return False
        self.buffers["scalars"][0] = dt
        self.synced()
        if not self.layout.gather(self.buffers):
            return False
        try:
            for index in self.load_steps:
                self.steps[index][0]()
                self.layout.gather_slots(self.buffers, self.python_io[index][1])
        except Exception:
            # Python reports the error when it evaluates this point.
            return False
        return True

    def residual(self, x):
        """Rows at ``x``, or None when Python must evaluate this point."""
        self.buffers["x"][:len(x)] = x
        if self._call(self.plain):
            return None
        return self.buffers["out"][:self.rows].copy()

    def held_residual(self, x):
        """Consistency rows at ``x``, or None when Python must evaluate this point.

        ``load`` must have read the point with dt = 0, and ``consistency_inputs``
        must hold the references.
        """
        self.buffers["x"][:len(x)] = x
        if self.consistency_rows is None or self._call(self.plain):
            return None
        return self.buffers["held_out"][:self.consistency_rows].copy()

    def difference_jacobian(self, x, rows, upper, shorter=1.0):
        """d rows / d x at ``x`` from differences of the compiled rows, or None.

        ``rows`` are the rows at ``x``. Each unknown takes the step of the
        compiled step loop, shortened by ``shorter`` as there, so both make the
        same matrix.
        """
        x = np.asarray(x, dtype=float)
        jacobian = np.empty((len(rows), len(x)))
        probe = x.copy()
        for j in range(len(x)):
            h = _DIFFERENCE * shorter * max(abs(x[j]), 1.0)
            if x[j] + h > upper[j]:
                h = -h
            probe[j] = x[j] + h
            h = probe[j] - x[j]
            moved = self.residual(probe)
            if moved is None:
                # A point the model cannot be evaluated at, as past the end of a table: the other way.
                probe[j] = x[j] - h
                h = probe[j] - x[j]
                moved = self.residual(probe)
                if moved is None:
                    return None
            column = (moved - rows) / h
            if not np.all(np.isfinite(column)):
                return None
            jacobian[:, j] = column
            probe[j] = x[j]
        return jacobian

    def jacobian(self, x):
        """(rows, d rows / d x) at ``x``, or None."""
        n, m, k = len(self.unknowns), self.rows, self.lanes
        # Compiling the derivatives can move the buffers: do it before taking them.
        try:
            derivative = self.derivative
        except CompileFailure:
            return None
        buffers = self.buffers
        buffers["x"][:n] = x
        seeds = buffers["x_t"]
        jacobian = np.empty((m, n))
        rows = None
        for start in range(0, n, k):
            stop = min(start + k, n)
            seeds[:] = 0.0
            for j in range(start, stop):
                seeds[j * k + (j - start)] = 1.0
            tangents = buffers["values_t"]
            if self.python_steps:
                tangents[:] = 0.0
            else:
                for first, last in self.tangent_ranges:
                    tangents[first * k:last * k] = 0.0
            self._tangent_mode = True
            try:
                status = self._call(derivative)
            finally:
                self._tangent_mode = False
            if status:
                return None
            tangents = buffers["out_t"][:m * k].reshape(m, k)
            jacobian[:, start:stop] = tangents[:, :stop - start]
            if rows is None:
                rows = buffers["out"][:m].copy()
        return rows, jacobian

    @property
    def outside(self):
        """The Lookups whose function runs in Python, called from the compiled code."""
        called = self.layout.outside_outputs
        return [record for record in self.layout.outside_list if id(record.component.output) in called]

    def forget_outside(self):
        """Empty the memos of functions that run in Python: a new solve may find them changed."""
        self.layout.forget_outside()

    def refresh_caches(self, stepped=False):
        """Evaluate each compiled Lookup and Map in Python at the values the network holds now.

        Compiled code follows the values without the caches these components
        keep, and without the objects that functions run in Python return.
        Both are brought up to date here; the values stay the compiled ones.

        ``stepped`` says that the network was just given what steps on the buffers
        ended at. A component that runs in Python is then evaluated once more too:
        what it gives that is not a number, a name or an object, the network holds
        from its last call, which may have been a try beyond the point that was kept.
        """
        if (self.python_steps or self.load_steps) and not stepped:
            # Python has evaluated every component at the last point already.
            return
        if stepped and self.python_steps:
            # The numbers a step in Python left on objects of the model's own; see ``_carried``.
            carried = self._carried()
            if carried:
                self.layout.scatter(self.buffers, carried)
        try:
            self._refresh_lookups()
        finally:
            if stepped:
                for index in sorted(self.python_steps):
                    self.steps[index][0]()
                self.synced()

    def _refresh_lookups(self):
        found = self.__dict__.get("_cached")
        if found is None:
            components = [component for index in range(len(self.steps))
                          for component in self._step_components(index)
                          if self.component_drivers.get(id(component), (drivers.sequence,))[0]
                          is not drivers.sequence]
            found = self._cached = (tuple(components), len(self.layout.written), None)
        components, written, keys = found
        if not components:
            return
        if keys is None or written != len(self.layout.written):
            # The values Python may write while evaluating them.
            from fullflow.System.State import State

            owned = set()
            for component in components:
                for value in list(vars(component).values()) + list(getattr(component, "_output_states", {}).values()):
                    if isinstance(value, State):
                        owned.add(id(value))
            keys = tuple(key for key in self.layout.written if key[0] in owned and key[1] == "_value")
            self._cached = (components, len(self.layout.written), keys)
        for component in components:
            try:
                component.evaluate_states()
            except Exception:
                # Reading the component reports the error.
                pass
        if keys:
            self.layout.scatter(self.buffers, keys)

    def changed_states(self):
        """Ids of States compiled as known values that no longer have those values."""
        from fullflow.System.State import State
        from .context import check, guards_hold, split_guards

        # The step entries read States too.
        contexts = self.contexts + tuple(self.entry_contexts)
        count = sum(len(context.guards) for context in contexts)
        saved = self.__dict__.get("_value_guards")
        if saved is None or saved[0] != count:
            guards = [guard for context in contexts for guard in context.guards.values()
                      if isinstance(guard.owner, State) and guard.name == "_value"]
            saved = self._value_guards = (count, guards, split_guards(guards))
        if guards_hold(saved[2]):
            return set()
        return {id(guard.owner) for guard in saved[1] if not check(guard)}

    def changed_attributes(self):
        """Plain attributes and globals read as fixed that have other numbers now, as {(id(owner), name): owner}.

        A global is named by its module's dictionary and held by the ``_Namespace`` that reads it.

        Only what code can read as it runs counts: a float, a bool, a contiguous
        array of floats, or a tuple of these. Attributes that were found before are
        left out: where the code still reads one of those as fixed, it cannot read
        it any other way.
        """
        from fullflow.System.State import State
        from .context import (_OWN_NAMES, _READ_NUMBERS, _Namespace, _fields, check, fixed_items, item_kinds,
                              lies_ready, read_number)

        known = self.cache.__dict__.get("_varying_attributes") or ()
        found = {}
        for context in self.contexts + tuple(self.entry_contexts):
            reads = context.known_reads
            for key, guard in context.guards.items():
                if key in known or key in found:
                    continue
                held = type(guard.owner) is State and guard.name == "_value" and guard.value is not None \
                    and type(guard.value) is not str
                if key not in reads and not held \
                        and not (type(guard.owner) is _Namespace and guard.name not in _OWN_NAMES):
                    # Neither a plain attribute of an object, nor a global, nor a list that a State holds.
                    continue
                before = guard.value
                try:
                    now = getattr(guard.owner, guard.name)
                    if check(guard):
                        # Still as it was: nothing to look into. An array or a list that is the object
                        # it was may hold other numbers now.
                        continue
                except Exception:
                    # Gone, or worked out by code of the model's own that failed.
                    continue
                if type(before) in _READ_NUMBERS:
                    if not read_number(now):
                        continue
                elif type(before) is np.ndarray:
                    if not lies_ready(now):
                        continue
                elif type(before) is tuple:
                    if item_kinds(now) is None:
                        continue
                elif type(now) is not type(before) or not (type(before) in (list, dict) or _fields(before)) \
                        or item_kinds(now, lists=fixed_items(guard.owner)) is None:
                    # Not a list, a dictionary or an object with numbers that code can read as it runs.
                    continue
                found[key] = guard.owner
        return found

    def changed_otherwise(self, attributes=()):
        """The assumptions that no longer hold and that code cannot stop making, as {key: guard}.

        Left out are those ``read_what_changed`` deals with: a State that holds a
        number now, which the next code reads as it runs, and ``attributes``.
        """
        from fullflow.System.State import State
        from .context import check, value_kind

        found = {}
        for context in self.contexts + tuple(self.entry_contexts):
            for key, guard in context.guards.items():
                if key in found or key in attributes:
                    continue
                try:
                    if check(guard):
                        continue
                except Exception:
                    pass
                owner = guard.owner
                if type(owner) is State and guard.name == "_value" and value_kind(owner._value) is not None:
                    continue
                found[key] = guard
        return found

    def changed_while_running(self):
        """Whether a State that the code took as fixed got another value while the code ran.

        A step that runs in Python can do that. The code is then out of date however the
        State stands at the next step: it is not loaded again, and the code made in its
        place reads the State as it runs, or leaves what reads it to Python where the
        State holds a name or an object.
        """
        from fullflow.System.State import State
        from .context import value_kind

        changed = self.changed_states()
        if not changed:
            return False
        cache = self.cache
        cache.__dict__.setdefault("_varying_states", set()).update(changed)
        changes = cache.__dict__.get("_changes")
        for context in self.contexts + tuple(self.entry_contexts):
            for key, guard in context.guards.items():
                state = guard.owner
                if (key[0] in changed and type(state) is State and guard.name == "_value"
                        and value_kind(state._value) is None):
                    if changes is None:
                        from fullflow.Engine.runtime import changes_of

                        changes = changes_of(cache)
                    changes.unreadable.setdefault(key, (_CHANGED, state))
        self.stale = True
        return True

    def store(self):
        """Write the values of the last evaluation back into the States.

        False when a value compiled as fixed changed during the step; the
        step must then be solved again in Python.
        """
        if self.changed_while_running():
            return False
        self.layout.scatter(self.buffers)
        self.refresh_caches()
        # Compiled Sequences leave their bookkeeping to one Python evaluation here.
        for index in self.compiled_sequence_steps:
            for component in self._step_components(index):
                driver = self.component_drivers.get(id(component))
                if driver is not None and driver[0] is drivers.sequence:
                    component.evaluate_states()
        return True


def _compiled(cache, program, reorder, fold_numbers):
    """(compiled program or None, why not); ``ScheduleMissed`` leaves here."""
    try:
        return CompiledTransient(cache, program, reorder, fold_numbers), None
    except ScheduleMissed:
        raise
    except CompileFailure as failure:
        return None, str(failure)
    except Exception as error:
        # Compiling must never stop a solve: Python evaluates instead.
        return None, f"{type(error).__name__}: {error}"


def compiled_transient(cache, program, reorder=False):
    """The compiled residual for ``program``, or None; failures are remembered.

    With ``reorder``, ``ScheduleMissed`` leaves here when the compiled steps
    show an order the schedule did not follow; nothing is remembered then.
    """
    entry = cache.__dict__.get("_compiled_transient")
    if entry is not None and entry[0] is program:
        return entry[1]
    # Long chains of derived States are read by nested calls.
    limit = sys.getrecursionlimit()
    sys.setrecursionlimit(max(limit, 30000))
    try:
        compiled, reason = _compiled(cache, program, reorder, False)
        if compiled is None or compiled.python_steps:
            # Some code needs an input's number while it is read, as the size of an array does:
            # with the numbers as part of the code, more of the model may compile.
            folded, why = _compiled(cache, program, reorder, True)
            if folded is not None and (compiled is None or len(folded.python_steps) < len(compiled.python_steps)):
                compiled, reason = folded, why
            elif compiled is None:
                reason = why
    finally:
        sys.setrecursionlimit(limit)
    if compiled is not None and compiled.steps and len(compiled.python_steps) == len(compiled.steps):
        # Code that calls back into Python for every component gives nothing: Python solves by itself.
        reasons = list(dict.fromkeys(compiled.python_steps.values()))
        reason = "every component runs in Python: " + "; ".join(reasons[:3]) + ("; ..." if len(reasons) > 3 else "")
        compiled = None
    cache._compiled_transient = (program, compiled)
    cache._compiled_reason = reason
    return compiled

