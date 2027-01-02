"""The steps that are no plain ones, taken by the library where it can take them.

``Steps`` is ``Switching`` with its common step inside the library
(``director.c``): one that ends where a controller samples or a table has a
corner. A step the library does not take, as one in which a switch is found,
is taken by ``Switching.step`` as before. The matrices that ``Switching`` keeps
for each set of commands are kept by the library for both, so that either
finds what the other left.
"""

from __future__ import annotations

import ctypes
import math
import time

import numpy as np

from fullflow.Engine import interrupts
from fullflow.Engine.compiler.layout import CompileFailure
from fullflow.Solvers.transient import onward, stepping
from fullflow.Solvers.transient.switching import Leave, Switching

from . import leads, library, memories

# The places of ``D`` and ``F`` in ``director.c``, by the same names.
_D = ("N", "M", "CLOCK", "H", "FULL", "EVENTS", "SAMPLED", "MODES", "CHAINS", "BASES", "PROBE", "COMMIT", "RECORD",
      "COMMANDS", "INPUTS", "SAMPLING", "RESTART", "FORMULA", "DERIVE", "ASKS", "RESTARTS", "SECONDS", "FIXED",
      "CONTROLS", "HOLDS_STEP", "RECORDS", "HISTORIES", "PLAIN", "ROW_WIDTH", "STORED_VALUES", "STORED_PREVIOUS",
      "STORED_SECOND", "W_INPUTS", "W_FLAGS", "W_PRIOR", "W_LAST", "W_OLDEST", "W_CONTROLS", "W_START", "W_X",
      "W_TRIAL", "W_GUESS", "W_FINE", "W_RESIDUAL", "W_ROW", "W_MODEL", "W_MODEL_STOP", "VALUES", "PREVIOUS",
      "SECOND", "T_UNKNOWNS", "T_CONTROLS", "T_CONTROL_SAMPLED", "T_MODES", "T_CHAIN_KNOWN", "T_CHAIN_BASE",
      "T_PROBE_SLOTS", "T_RESTART_INTO", "T_RESTART_FROM", "T_SECOND", "T_FIXED", "T_EVENT_COMMANDS",
      "T_EVENT_INPUTS", "T_EVENT_SIZES", "T_EVENT_GUARDS", "T_ASK_TIMES", "T_ASK_INPUTS", "T_ASK_CHANGES",
      "T_SAMPLE_HELD", "T_RECORDS", "T_STORED_VALUES", "T_STORED_PREVIOUS", "T_STORED_SECOND", "MEMORY_TIME",
      "CONTROLS_SIZE", "STEPS", "T_STEPS", "SENSING", "T_LAWS", "T_LAW_PLACES",
      "LOOKS", "W_LOWER", "W_UPPER", "MEMORIES", "T_LAW_MEMORY", "SETTLER", "REFERENCES", "PAIRS", "W_BASE",
      "W_SETTLE", "W_SETTLE_RESIDUAL", "SETTLE_M", "W_SETTLE_KEPT", "W_SETTLE_KEPT_STOP", "T_SET", "LAST_SETTLE",
      "HELD_ROWS", "T_PAIR_ROWS", "T_PAIR_COLUMNS", "T_FELT", "MATRIX_COST", "T_CHAIN_WHOLE", "T_LAW_ACTIVE")
D = {name: place for place, name in enumerate(_D)}
(F_T, F_T_FINAL, F_NOMINAL, F_RTOL, F_RETRY_FLOOR, F_SHORTEST, F_UNFINISHED, F_EVENTS_IN_INTERVAL, F_HAS_GUARDS,
 F_STEP_NOMINAL, F_RATES_ON, F_RATE_NOMINAL, F_PROBE_FRACTION, F_W0, F_W1, F_W2, F_BREAKPOINTS,
 F_STARTS) = range(18)
F_SAMPLES, F_RIGHT_LIMITS, F_COMMANDS_BEFORE, F_SIZE = 32, 128, 192, 224
# The sampled controllers and the event Sequences that the library has room for.
CONTROLLERS, EVENTS = 32, 16
(F_TIME, F_DT, F_CALLS, F_BUILDS, F_ITERATIONS, F_LOCALIZED, F_SETTLED, F_RESET, F_UNFINISHED_OUT, F_EVENTS_OUT,
 F_ATTEMPTS, F_RESIDUAL_CALLS, F_BUILDS_TOTAL, F_SOLVED, F_SETTLES, F_WHY, F_GUARDS_KEPT, F_SAMPLE_TAKEN, F_SETTLE_CALLS,
 F_SETTLE_ERROR, F_SETTLE_WORST) = range(160, 181)
_KINDS = {"step": 0.0, 1: 1.0, 2: 2.0}
# Whether a matrix that leaves its steps more iterations than its best ones is made anew; see ``worn`` in ``director.c``.
WORN = True
# What ``ready_go`` is told and leaves, and why it gave back, as ``director.c`` has them.
(GT_ROWS, GT_RESIDUALS, GT_BUILDS, GT_TAKEN, GT_ATTEMPTS, GT_RESIDUAL_CALLS, GT_BUILDS_TOTAL, GT_SOLVED, GT_SETTLES,
 GT_LAST_TAKEN, GT_STEP, GT_PLAIN, GT_SAMPLES, GT_SETTLE_CALLS, GT_SIZE) = range(15)
GO_END, GO_ROOM, GO_FAILED, GO_STEP = range(4)
# The rows that one call of ``ready_go`` takes at most.
ROOM = 1024


class Gone:
    """What one call of ``Steps.go`` did: its rows, and where it stopped."""

    def __init__(self, status, rows, settled, plain, last_taken, residuals, builds, looped):
        self.status, self.rows, self.settled, self.plain = status, rows, settled, plain
        self.last_taken, self.residuals, self.builds, self.looped = last_taken, residuals, builds, looped
        # The row of the step that was Python's to finish, or None where it was handed on.
        self.row = None
        # (row, what was held outside the buffers before it) of each row in which controllers
        # sampled and the commands did not change, for a full history.
        self.samples = []


def event_asks(sequences, memory):
    """What each event Sequence asks for with the inputs and at the time that ``memory`` holds for it.

    Read by ``Code.entry`` only: ``memory.change_i`` is left 1.0 where Sequence ``i`` asks for another
    command than the one it holds, and ``memory.asked_i`` is the command it asks for. It is
    ``SequenceSwitches._requests_from`` on the buffers.
    """
    raise NotImplementedError("read by the evaluator only")


def watched_record(record, states, jumpers=()):
    """``record``, and a stop where one of ``states`` is 1, as an abort waits for, or where values of
    ``jumpers`` jump. Read by ``Code.entry`` only."""
    raise NotImplementedError("read by the evaluator only")


def holds_then(events, then):
    """Stop where an event Sequence asks for another command at this point, else call ``then``.

    Read by ``Code.entry`` only: the steps by stages look at each result they reach, as
    ``Switching._event_step`` does, and leave one where a switch is to be found to Python."""
    raise NotImplementedError("read by the evaluator only")


def staged_laws(sequences, memory, sampling):
    """What each sampled Sequence measures, and the command its law gives for it at the time of its sample.

    Read by ``Code.entry`` only: the steps by stages call it where a sample is due, and hold the
    commands of those that are due themselves; see ``stepping.staged``."""
    raise NotImplementedError("read by the evaluator only")


def sample_law(sequence, memory, index):
    """The command that the law of a sampled Sequence gives for what it measured, at the time of the sample.

    Read by ``Code.entry`` only; see ``Code._sample_law``. The library runs it where it can, and Python
    calls the law where the library does not.
    """
    raise NotImplementedError("read by the evaluator only")


class Steps(Switching):
    """``Switching`` on the evaluator's code, with the step that comes most often taken inside the library."""

    def __init__(self, lane):
        super().__init__(lane)
        self._told = None           # what the library is told of this model, or False where it takes no step of it
        self._engine = library.engine()
        self._handle = None
        self._asks = None
        self.taken = 0              # steps the library took
        self.handed = {}            # why it handed a step to Python: reason number -> how often
        self._laws = {}             # what the laws gave in a step that the library handed to Python
        self._out = None            # the rows of ``go``, and the width they were made for
        self._told_go = np.zeros(9, dtype=np.int64)
        self._totals = np.zeros(GT_SIZE)
        self.going = True           # whether ``go`` may take steps of this run
        self._felt = None           # in which derivative the command of each sampled controller is first felt
        self._few = 1               # after how many steps ``go`` gives back while ``native`` has to know how it goes on
        if lane.events:
            memory = lane.memory
            for index, sequence in enumerate(lane.events):
                setattr(memory, f"ask_time_{index}", 0.0)
                setattr(memory, f"asks_{index}", np.zeros(sequence._input_count()))
                setattr(memory, f"change_{index}", 0.0)
                setattr(memory, f"asked_{index}", 0.0)
            self._asks = lane.compiled.entry(event_asks, [lane.events, memory])
        # The laws of sampled controllers that the library runs itself: None for one Python calls.
        self._law_code = []
        for index, sequence in enumerate(lane.sampled):
            try:
                self._law_code.append(lane.compiled.entry(sample_law, [sequence, lane.memory, index]))
            except CompileFailure:
                self._law_code.append(None)

    def __del__(self):
        handle, self._handle = self.__dict__.get("_handle"), None
        if handle is not None:
            # A Ctrl-C raised here would only be printed, and the solve would go on.
            scope = object()
            interrupts.hold_all(scope)
            try:
                self._engine.director_free(handle)
            finally:
                interrupts.later(interrupts.release_all(scope))

    def felt(self):
        """``leads.felt`` for the commands of the sampled controllers: found once, from the operations.

        A command that is felt late enough moves nothing that is worked out where it is sampled, nor a rate that
        is read, and such a sample goes straight on; see ``straight_on`` in ``director.c``.
        """
        if self._felt is None:
            lane = self.lane
            compiled, sampled = lane.compiled, lane.sampled
            self._felt = [0] * len(sampled)
            if sampled and self.chains and len(self.held_slots) == len(sampled):
                programs = [entry.number for entry in (lane.commands, compiled.plain, self.probe_entry)
                            if entry is not None]
                self._felt = leads.felt(
                    compiled, programs, [[int(place) for place in held] for held in self.held_slots],
                    [int(place) for place in lane.unknown_slots],
                    {int(item): int(unknown) for item, unknown in self.fixed}, len(lane.cache.transient_items),
                    [int(place) for place in self.ask_places()[1]])
        return self._felt

    # ---- What the library is told ------------------------------------------------------------
    def _tell(self):
        """Fill ``D`` for the library, or find that it takes no step of this model."""
        lane = self.lane
        compiled, layout, plan = lane.compiled, lane.compiled.layout, lane.plan
        buffers = compiled.buffers
        span = self._span(self._MODEL)
        slots = lane.work_slots
        n, m = len(compiled.unknowns), compiled.rows
        items = lane.cache.transient_items
        settle = lane.plan.settle if lane.settler is not None else None
        kept = self._span(self._SETTLE) if settle is not None else None
        if (span is None or (settle is not None and kept is None)
                or (settle is None and len(self.fixed) != len(items)) or len(items) > n or any(slot is None for slot in self.reference_slots)
                or len(lane.events) > EVENTS
                or len(lane.sampled) > CONTROLLERS or (lane.events and lane.inputs is None)
                or (lane.events and layout.find(lane.memory, "time") is None)):
            self._told = False
            return
        tables = []
        head = [0] * len(_D)

        def table(name, values):
            head[D[name]] = len(_D) + sum(len(part) for part in tables)
            tables.append([int(value) for value in values])

        def number(entry):
            return -1 if entry is None else int(entry.number)

        events, sampled = lane.events, lane.sampled
        # Each number of a quantity that is an array is one.
        known, quantities, base_of = self.ask_places() if self.chains else ((), (), ())
        head[D["N"]], head[D["M"]] = n, m
        head[D["CLOCK"]] = lane.clock_slot.offset
        head[D["H"]] = lane.h_slot.offset if lane.h_slot is not None else -1
        head[D["EVENTS"]], head[D["SAMPLED"]] = len(events), len(sampled)
        head[D["MODES"]], head[D["CHAINS"]], head[D["BASES"]] = len(self.modes), len(known), len(quantities)
        head[D["PROBE"]] = number(self.probe_entry)
        head[D["COMMIT"]], head[D["RECORD"]] = number(self.commit), number(self.record)
        head[D["COMMANDS"]], head[D["INPUTS"]] = number(lane.commands), number(lane.inputs)
        head[D["SENSING"]] = number(self.sensing)
        head[D["SAMPLING"]], head[D["RESTART"]] = number(self.sampling), number(self.restart)
        head[D["FORMULA"]], head[D["DERIVE"]] = number(self.formula_entry), number(lane.derive)
        head[D["ASKS"]] = number(self._asks)
        head[D["RESTARTS"]], head[D["FIXED"]] = len(self.restart_into), len(items)
        head[D["CONTROLS"]] = len(plan.control_offsets)
        head[D["HOLDS_STEP"]] = int(bool(plan.holds_step))
        # What a new matrix costs, for the steps that make one once an old one has cost as much; see ``worn``.
        head[D["MATRIX_COST"]] = min(int(plan.n), max(8, int(compiled.jacobian_cost))) if WORN else 0
        head[D["RECORDS"]] = len(plan.records)
        head[D["HISTORIES"]] = int(bool(self.histories) and lane.rates is not None)
        head[D["PLAIN"]] = int(compiled.plain.number)
        head[D["LOOKS"]] = int(self.looks_on())
        references = self.references_slot
        head[D["REFERENCES"]] = references.offset if settle is not None and references is not None else -1
        if settle is not None:
            head[D["SETTLER"]], head[D["PAIRS"]], head[D["SETTLE_M"]] = 1, settle.pair_count, settle.m
            head[D["W_BASE"]], head[D["W_SETTLE"]] = slots["base"].offset, slots["settle"].offset
            head[D["W_SETTLE_RESIDUAL"]] = slots["settle_residual"].offset
            head[D["W_SETTLE_KEPT"]], head[D["W_SETTLE_KEPT_STOP"]] = kept
            head[D["LAST_SETTLE"]] = self.uses_last_settle
            head[D["HELD_ROWS"]] = compiled.consistency_rows
            table("T_PAIR_ROWS", settle.pair_rows)
            table("T_PAIR_COLUMNS", np.asarray(settle.columns, dtype=np.int64)[settle.pair_columns])
        for name in ("inputs", "flags", "prior", "last", "oldest", "controls", "start", "x", "trial", "guess", "fine",
                     "residual", "row", "lower", "upper"):
            head[D["W_" + name.upper()]] = slots[name].offset
        head[D["W_MODEL"]], head[D["W_MODEL_STOP"]] = span
        head[D["VALUES"]], head[D["PREVIOUS"]], head[D["SECOND"]] = (
            len(buffers["values"]), len(buffers["previous"]), len(buffers["second"]))
        head[D["MEMORY_TIME"]] = layout.find(lane.memory, "time").offset if events else -1
        head[D["CONTROLS_SIZE"]] = slots["controls"].size
        table("T_UNKNOWNS", lane.unknown_slots)
        table("T_CONTROLS", plan.control_offsets)
        table("T_CONTROL_SAMPLED", plan.sampled)
        table("T_MODES", self.modes)
        head[D["STEPS"]] = len(self.dt_slots)
        table("T_STEPS", self.dt_slots)
        table("T_CHAIN_KNOWN", known)
        table("T_CHAIN_BASE", base_of)
        table("T_CHAIN_WHOLE", self.wholes if self.chains else ())
        table("T_PROBE_SLOTS", quantities)
        table("T_RESTART_INTO", self.restart_into)
        table("T_RESTART_FROM", self.restart_from)
        table("T_SECOND", self.second_slots)
        table("T_FIXED", [slot.offset for slot in self.reference_slots])
        # Which of these are unknowns themselves: the others follow from what is solved for.
        table("T_SET", [any(index == item for item, _ in self.fixed) for index in range(len(items))])
        commands = []
        for offsets in self.command_slots:
            commands.extend((list(offsets) + [-1])[:2])
        table("T_EVENT_COMMANDS", commands)
        table("T_EVENT_INPUTS", [slot.offset for slot in self.input_slots])
        table("T_EVENT_SIZES", [slot.size for slot in self.input_slots])
        memory = lane.memory
        table("T_EVENT_GUARDS", [layout.find(memory, f"guards_{index}").offset for index in range(len(events))])
        table("T_ASK_TIMES", [layout.find(memory, f"ask_time_{index}").offset for index in range(len(events))])
        table("T_ASK_INPUTS", [layout.find(memory, f"asks_{index}").offset for index in range(len(events))])
        table("T_ASK_CHANGES", [layout.find(memory, f"change_{index}").offset for index in range(len(events))])
        held = []
        for offsets in self.held_slots:
            held.extend((list(offsets) + [-1])[:2])
        table("T_SAMPLE_HELD", held)
        table("T_RECORDS", plan.records)
        table("T_LAWS", [-1 if code is None else int(code.number) for code in self._law_code])
        places = compiled.law_places
        table("T_LAW_PLACES", [place for index in range(len(sampled)) for place in places.get(index, (-1, -1))])
        table("T_FELT", self.felt() if head[D["LOOKS"]] else [0] * len(sampled))
        kept = [compiled.law_memories.get(index, (-1, 0, None))[:2] for index in range(len(sampled))]
        head[D["MEMORIES"]] = int(any(count for _, count in kept))
        table("T_LAW_MEMORY", [place for pair in kept for place in pair])
        table("T_LAW_ACTIVE", [compiled.law_active.get(index, -1) for index in range(len(sampled))])
        self._tables = (head, tables)
        self._buffer_sizes = (len(buffers["values"]), len(buffers["previous"]), len(buffers["second"]))
        self._io = np.zeros(F_SIZE)
        self._row = None
        self._breakpoints = (None, np.zeros(1), None, 0)
        engine = self._engine
        if self._handle is not None:
            engine.director_free(self._handle)
        self._handle = engine.director(self._buffer_sizes[0], self._buffer_sizes[1], self._buffer_sizes[2], span[1] - span[0], n,
                                       slots["controls"].size, len(events) + len(sampled), max(len(quantities), 1),
                                       self._most_kept(8 * (span[1] - span[0])))
        self._told = True
        self._full = None

    def _plan_for(self, full):
        """``D`` for a run that keeps a full history, or not: the row of a step holds more in the first."""
        if self._full is not full or self._row is None or len(self._row) != max(getattr(self.lane, "row_width", 0), 1):
            head, tables = self._tables
            stored = [list(part) for part in self.lane.stored_index] if full else [[], [], []]
            head = list(head)
            head[D["FULL"]] = int(bool(full))
            head[D["ROW_WIDTH"]] = getattr(self.lane, "row_width", 0)
            extra = []
            at = len(_D) + sum(len(part) for part in tables)
            for name, part in zip(("VALUES", "PREVIOUS", "SECOND"), stored):
                head[D["STORED_" + name]] = len(part)
                head[D["T_STORED_" + name]] = at
                extra.append([int(value) for value in part])
                at += len(part)
            self._D = np.array(head + [value for part in tables + extra for value in part], dtype=np.int64)
            self._row = np.zeros(max(getattr(self.lane, "row_width", 0), 1))
            self._full = full

    def _ready(self):
        """Whether the library takes steps of this model now; what it is told is made, or made again."""
        buffers = self.lane.compiled.buffers
        if self._told is None or (self._told and self._buffer_sizes != (
                len(buffers["values"]), len(buffers["previous"]), len(buffers["second"]))):
            self._tell()
        return bool(self._told)

    # ---- The kept matrices, which the library keeps for both -------------------------------------
    def begin(self, full=False):
        super().begin(full)
        self._few = 1
        if self._ready():
            self._engine.director_begin(self._handle)
            self._plan_for(full)

    def works_out_rates(self):
        """``Switching.works_out_rates``: where the library does it in the steps by stages."""
        return self._plain_states() and 0 < len(self.chains) <= 64 and all(slot.size == 1 for slot in self.probe_slots or ())

    def _plain_states(self):
        """Whether every unknown is an integrated State itself, and nothing is solved to make a point consistent."""
        lane = self.lane
        return (lane.settler is None and len(lane.compiled.unknowns) == lane.compiled.rows == len(self.fixed)
                and all(row == unknown for row, unknown in self.fixed) and not lane.step._reads_step_size(lane.cache))

    def _looks(self):
        """Whether the library works out the rates after a sample beside unknowns that are solved for."""
        lane = self.lane
        rates, unknowns = len(self.ask_places()[0]) if self.chains else 0, len(lane.unknown_slots)
        return (rates <= 64 and rates + unknowns <= onward.LARGEST and lane.compiled.rows == unknowns
                and not lane.step._reads_step_size(lane.cache))

    def looks_on(self):
        """``Switching.looks_on``: as the library is told it."""
        return bool(self._plain_states() or self.lane.settler is not None and self._looks())

    def _stage_onward(self, back=False):
        """Tell the library what it works the rates out with after a sample, or ``back``: count what it evaluated."""
        model = self.lane.compiled._model
        if back:
            self.lane.step.work_statistics["residual_calls"] += model.looked
            return
        model.looked = 0
        model.director = None
        close = onward.closeness(self.accuracy)
        if self.lane.plan.sample_rates and close is not None and self._ready():
            self._plan_for(self.full)
            model.director, model.told = self._handle, self._D.ctypes.data
            model.nominal, model.close = float(self.lane.rates.nominal_dt or 0.0), close

    def _keep_model(self, kind):
        if not self._told:
            return super()._keep_model(kind)
        self._engine.keep_model(self._handle, self.lane.compiled.address, self._D.ctypes.data, _KINDS[kind])

    def _recall_model(self, kind):
        if not self._told:
            return super()._recall_model(kind)
        return bool(self._engine.recall_model(self._handle, self.lane.compiled.address, self._D.ctypes.data,
                                              _KINDS[kind]))

    def _probe(self, t0, rtol):
        """``Switching._probe``, with the matrices of its two steps read from and kept in the library."""
        if not self._told:
            return super()._probe(t0, rtol)
        lane = self.lane
        switches, context = lane.switches, lane.rates
        if not self.chains:
            return {}
        nominal = context.nominal_dt
        if not nominal or not math.isfinite(nominal) or nominal <= 0.0:
            raise Leave("rates need a positive nominal step")
        h0 = nominal * self.probe_fraction
        end = t0 + 2 * h0
        if any(t0 + switches._time_resolution(start, t0) < start <= end + switches._time_resolution(start, end)
               for _, start in switches._starts):
            raise Leave("a command starts inside a rate probe")
        weights = self._weights(h0)
        engine, told = self._engine, self._D.ctypes.data
        saved = self._save()
        samples = [self._bases()]
        for k in (1, 2):
            dt = k * h0
            # The table at ``address`` is another one once a solve has taken up machine code.
            engine.probe_recall(self._handle, lane.compiled.address, told, k, t0, h0)
            if not self._attempt(t0 + dt, dt, rtol, plain=True, ahead=True):
                raise Leave("a rate probe did not converge: " + self.why)
            engine.probe_keep(self._handle, lane.compiled.address, told, k, t0, h0)
            samples.append(self._bases())
            self._restore(saved)
            self._forget()
        rates = {}
        for key, base, _ in self.chains:
            rate = weights[0] * samples[0][base]
            for weight, sample in zip(weights[1:], samples[1:]):
                rate = rate + weight * sample[base]
            rates[key] = rate
        self.probed = samples[0]
        return rates

    def _weights(self, h0):
        if self.probe_weights is None or self.probe_weights[0] != h0:
            offsets = np.arange(3, dtype=float) * h0
            self.probe_weights = (h0, np.linalg.inv(np.vander(offsets, increasing=True))[1])
        return self.probe_weights[1]

    def _keep_settle(self, mode):
        # Steps by stages take the matrices from Python's store and give them back there.
        if not self._told or mode[2] or self.accuracy is not None:
            return super()._keep_settle(mode)
        self._engine.keep_settle(self._handle, self.lane.compiled.address, self._D.ctypes.data)

    def _recall_settle(self, mode):
        # Steps by stages take the matrices from Python's store and give them back there.
        if not self._told or mode[2] or self.accuracy is not None:
            return super()._recall_settle(mode)
        return bool(self._engine.recall_settle(self._handle, self.lane.compiled.address, self._D.ctypes.data))

    # ---- The laws of sampled controllers, which Python runs ---------------------------------------
    def _sampled(self):
        """``Switching._samples`` once the library has read what each controller measures; 1 when it is done.

        What each law gave is kept until the step is over. Where the library
        hands the step to Python after all, Python takes it from the start, and
        finds there what the law gave: a law is called once for one sample. 0
        where a law raised an error, which is kept the same way.
        """
        lane = self.lane
        values = lane.compiled.buffers["values"]
        t = float(self._io[F_TIME])
        prepared = []
        for index, sequence in enumerate(lane.sampled):
            if not sequence._sample_due(t):
                continue
            slot = self.sample_slots[index]
            measured = values[slot.offset:slot.offset + slot.size].tolist()
            try:
                found = sequence._sample_from_inputs(t, measured)
            except Exception as error:
                self._laws[(index, t)] = (measured, None, error)
                return 0
            self._laws[(index, t)] = (measured, found, None)
            prepared.append((index, sequence, sequence._index_after(measured), found))
        for index, sequence, taken, (command, memory) in prepared:
            sequence._sample_command = command
            sequence._sample_memory = memory
            sequence._sample_index = taken
            values[self.held_slots[index]] = command
        return 1

    def _samples(self, t, due):
        """``Switching._samples``, with what a law gave the library for the same sample used again."""
        if not self._laws:
            return super()._samples(t, due)
        lane = self.lane
        values = lane.compiled.buffers["values"]
        if not lane.compiled.call_entry(self.sampling):
            raise Leave("sampled inputs need Python")
        prepared = []
        for sequence in due:
            index = lane.sampled.index(sequence)
            slot = self.sample_slots[index]
            measured = values[slot.offset:slot.offset + slot.size].tolist()
            kept = self._laws.get((index, t))
            try:
                if kept is not None and kept[0] == measured:
                    if kept[2] is not None:
                        raise kept[2]
                    found = kept[1]
                else:
                    found = sequence._sample_from_inputs(t, measured)
            except Exception as error:
                raise Leave(f"a sampled function raised {type(error).__name__}") from None
            prepared.append((sequence, sequence._index_after(measured), found))
        for sequence, taken, (command, memory) in prepared:
            sequence._sample_command = command
            sequence._sample_memory = memory
            sequence._sample_index = taken
            values[self.held_slots[lane.sampled.index(sequence)]] = command

    # ---- The step ----------------------------------------------------------------------------------
    def _prepare(self, t, t_final, nominal, rtol, breakpoints, settings):
        """Tell the library the step from ``t``: what each controller held before it, or None where Python takes it."""
        lane = self.lane
        switches, network, cache, compiled = lane.switches, lane.network, lane.cache, lane.compiled
        if (not self._told or self.accuracy is not None or self._full is None
                or network._next_sequence_abort_time(t) is not None or self.laws_now):
            return None
        if switches._command_version != cache.version:
            switches._refresh_commands(cache)
        context = lane.rates
        history = switches._guard_history
        if history is not None and any(sequence not in history[1] for sequence in lane.events):
            return None
        io = self._io
        io[F_T], io[F_T_FINAL], io[F_NOMINAL], io[F_RTOL] = t, t_final, nominal, rtol
        io[F_RETRY_FLOOR], io[F_SHORTEST] = settings.retry_floor, switches.shortest
        io[F_UNFINISHED] = math.nan if self.unfinished is None else self.unfinished
        io[F_EVENTS_IN_INTERVAL] = self.events_in_interval
        io[F_STEP_NOMINAL] = lane.step.nominal_dt or 0.0
        rated = context is not None and bool(context.nodes) and context.solving and not context.allow_unknown
        io[F_RATES_ON] = float(rated)
        rate_nominal = context.nominal_dt if context is not None and context.nominal_dt else 0.0
        io[F_RATE_NOMINAL], io[F_PROBE_FRACTION] = rate_nominal, self.probe_fraction
        if rated and self.chains:
            if not rate_nominal > 0.0 or not math.isfinite(rate_nominal):
                return None
            io[F_W0:F_W2 + 1] = self._weights(rate_nominal * self.probe_fraction)
        values = compiled.buffers["values"]
        if lane.events:
            io[F_HAS_GUARDS] = float(history is not None)
            if history is not None:
                layout, memory = compiled.layout, lane.memory
                values[layout.find(memory, "time").offset] = history[0]
                for index, sequence in enumerate(lane.events):
                    slot = layout.find(memory, f"guards_{index}")
                    values[slot.offset:slot.offset + slot.size] = history[1][sequence]
            limits = switches._right_limits
            for index, sequence in enumerate(lane.events):
                io[F_RIGHT_LIMITS + 2 * index:F_RIGHT_LIMITS + 2 * index + 2] = limits.get(sequence, (math.nan, math.nan))
        before_samples = [(sequence, sequence._sample_command, sequence._sample_memory, sequence._sample_index)
                          for sequence in lane.sampled]
        for index, sequence in enumerate(lane.sampled):
            origin = sequence._sample_origin
            io[F_SAMPLES + 3 * index:F_SAMPLES + 3 * index + 3] = (
                math.nan if origin is None else origin, sequence._sample_period or 0.0, sequence._sample_index)
        codes = self._D[D["T_LAWS"]]
        for index, code in enumerate(self._law_code):
            # A law whose memory is not what it was read for is Python's to call.
            self._D[codes + index] = -1 if code is None or not self._give_memory(index) else int(code.number)
        kept = self._breakpoints
        if kept[0] is not breakpoints or kept[2] is not switches._starts:
            # The breakpoints, then the times at which commands start.
            starts = sorted({float(start) for _, start in switches._starts})
            kept = self._breakpoints = (breakpoints, np.array([*breakpoints, math.inf, *starts, math.inf], dtype=float),
                                        switches._starts, len(starts))
        io[F_BREAKPOINTS], io[F_STARTS] = len(kept[1]) - 2 - kept[3], kept[3]
        self.lower, self.upper = lane.get("lower"), lane.get("upper")
        self.control_offsets = np.asarray(lane.plan.control_offsets, dtype=np.intp)
        if lane.settler is not None:
            self._settle_bounds()
        self.settled = False
        self.synced = None
        self.sensor_events = False
        return before_samples

    def step(self, t, t_final, nominal, rtol, breakpoints, settings):
        before_samples = self._prepare(t, t_final, nominal, rtol, breakpoints, settings)
        if before_samples is None:
            return super().step(t, t_final, nominal, rtol, breakpoints, settings)
        compiled = self.lane.compiled
        engine, row = self._engine, self._row.ctypes.data
        given = (self._handle, compiled.address, self._D.ctypes.data, self._io.ctypes.data)
        # Where the library calls the functions of Lookups in Python, Ctrl-C is held back until
        # the step is over; see ``Code._call``.
        calls_back = bool(compiled._lookups)
        # The time of the step counts towards making machine code from the lists; see ``native``.
        native = compiled._native
        timed = False
        if native.open:
            native.calls += 1
            if native.asked is not None:
                native.look()
            else:
                timed = native.calls <= native.FIRST or not native.calls & native.EVERY
        started = time.perf_counter() if timed else 0.0
        try:
            if calls_back:
                interrupts.hold(compiled)
            taken = engine.step(*given, self._breakpoints[1].ctypes.data, row)
            if taken == 2:
                taken = self._laws_due(before_samples)
        finally:
            if calls_back:
                interrupts.release(compiled)
            if timed:
                native.spent(native.weight() * (time.perf_counter() - started))
        if calls_back:
            compiled.go_on()
        return self._end(taken, before_samples, t, t_final, nominal, rtol, breakpoints, settings)

    # ---- Runs of steps with no Python between them ----------------------------------------------
    def go(self, t, t_final, nominal, rtol, breakpoints, settings, plain, left):
        """``Lane._compiled_steps`` from ``t`` inside the library: runs of plain steps, and the steps between them.

        ``plain`` says whether the next step is tried as a plain one, and ``left`` how many rows may
        be taken before the run is handed over. None where the library cannot go on from here.
        Else a ``Gone``: the rows, and why the library gave back.
        """
        lane = self.lane
        # Where the library takes no step of this run, it is not asked again until the next.
        self.going = bool(self._told) and self._full is not None and not self.laws_now
        if not self.going:
            return None
        before_samples = self._prepare(t, t_final, nominal, rtol, breakpoints, settings)
        if before_samples is None:
            return None
        compiled, io = lane.compiled, self._io
        if self._out is None or self._out[1] != lane.row_width:
            # The rows, whether each settled last, and a note for each in which controllers sampled.
            self._out = (np.zeros(ROOM * (lane.row_width + 2 + 3 * len(lane.sampled))), lane.row_width)
        out = self._out[0]
        slots = lane.work_slots
        told = self._told_go
        told[:] = (slots["stops"].offset, slots["table"].offset, slots["outputs"].offset, slots["starts"].offset,
                   slots["table"].shape[1], slots["table"].shape[0], ROOM, int(bool(plain)), min(left, 1 << 62))
        totals = self._totals
        stepper = lane.stepper
        if stepper.called is not compiled._called or stepper.given is not compiled._loop_buffers:
            compiled.give(stepper)
        calls_back = bool(compiled._lookups)
        native = compiled._native
        timed = native.open
        if native.undecided:
            # The library gives back after a few steps, which say how long the others take.
            told[-1] = min(told[-1], self._few)
            self._few *= 2
        if timed:
            native.calls += 1
            if native.asked is not None:
                native.look()
                timed = False
        started = time.perf_counter() if timed else 0.0
        try:
            if calls_back:
                interrupts.hold(compiled)
            status = self._engine.go(self._handle, compiled.address, self._D.ctypes.data, self._io.ctypes.data,
                                     self._breakpoints[1].ctypes.data, self._row.ctypes.data, told.ctypes.data,
                                     out.ctypes.data, totals.ctypes.data)
            # What the controllers held before each sample that moved nothing, read before a law
            # that Python runs at the step at hand changes a memory.
            notes = int(totals[GT_SAMPLES])
            samples = self._sample_notes(out[ROOM * (lane.row_width + 1):], notes) if notes else []
            # The controllers as the step at hand began: on from the samples the library took before it.
            self._synced_samples()
            before_samples = self._before_step(status == GO_STEP and int(totals[GT_STEP]) == 1, before_samples)
            if status == GO_STEP and int(totals[GT_STEP]) == 2:
                taken = self._laws_due(before_samples)
            else:
                taken = int(totals[GT_STEP])
        finally:
            if calls_back:
                interrupts.release(compiled)
            if timed:
                native.spent(time.perf_counter() - started)
        if calls_back:
            compiled.go_on()
        count = int(totals[GT_ROWS])
        width = lane.row_width
        gone = Gone(status, out[:count * width].reshape(count, width).copy(), out[ROOM * width:ROOM * width + count] != 0.0,
                    bool(totals[GT_PLAIN]), bool(totals[GT_LAST_TAKEN]), int(totals[GT_RESIDUALS]),
                    int(totals[GT_BUILDS]), count - int(totals[GT_TAKEN]))
        gone.samples = samples
        taken_here = int(totals[GT_TAKEN])
        if taken_here:
            self.taken += taken_here
            work, engine = lane.step.work_statistics, lane.step.engine_statistics
            work["implicit_step_calls"] += int(totals[GT_ATTEMPTS])
            work["residual_calls"] += int(totals[GT_RESIDUAL_CALLS])
            work["newton_jacobian_builds"] += int(totals[GT_BUILDS_TOTAL])
            engine["compiled_jacobians"] += int(totals[GT_BUILDS_TOTAL])
            work["newton_attempts"] += int(totals[GT_SOLVED])
            settles = int(totals[GT_SETTLES])
            if settles:
                consistency = lane.switches.consistency
                consistency.reconciliation_residual_calls += int(totals[GT_SETTLE_CALLS])
                consistency.max_residual, consistency.max_scaled_residual = float(io[F_SETTLE_WORST]), float(io[F_SETTLE_ERROR])
                consistency.engine_solves += settles
                consistency.compiled_rows += settles
            self.why = None
            self.counts = (int(io[F_CALLS]), int(io[F_BUILDS]), int(io[F_ITERATIONS]))
            self.unfinished = None if math.isnan(io[F_UNFINISHED]) else float(io[F_UNFINISHED])
            self.events_in_interval = int(io[F_EVENTS_IN_INTERVAL])
            self.changed, self.before = False, []
        if count:
            self.settled = bool(gone.settled[-1])
            if lane.events:
                lane.switches._guard_history = lane._guard_memory() if io[F_HAS_GUARDS] else None
        if gone.samples and gone.samples[-1][0] == count - 1:
            # The run may end with that row: what was held before it, as ``_end`` keeps it.
            self.before = gone.samples[-1][1]
        if status == GO_STEP:
            gone.row = self._end(taken, before_samples, float(io[F_T]), t_final, nominal, rtol, breakpoints, settings)
        return gone


    def _sample_notes(self, notes, count):
        """``Gone.samples`` from the ``count`` notes that ``ready_go`` left in ``notes``.

        Each is the row of a step in which controllers sampled without changing the commands, and
        for each controller the command it held before, its index before and after. The library runs
        no such step of a law that keeps a memory, so a controller whose law ran there held none
        before it; the others hold the memory they hold now: no law that Python runs was due before
        the step at hand, whose law has not run yet.

        """
        lane = self.lane
        sampled = [(sequence, sequence._sample_memory, 1 + 3 * index) for index, sequence in enumerate(lane.sampled)]
        wide = 1 + 3 * len(sampled)
        events = [(sequence, {"_event_command": sequence._event_command}) for sequence in lane.events]
        return [(int(note[0]), events + [(sequence, {"_sample_command": note[at],
                                                     "_sample_memory": memory if note[at + 2] == note[at + 1] else None,
                                                     "_sample_index": int(note[at + 1])})
                                         for sequence, memory, at in sampled])
                for note in notes[:count * wide].reshape(count, wide).tolist()]


    def _synced_samples(self):

        """What each controller whose law the library ran holds now: its next sample, and its command."""
        lane = self.lane
        values, io = lane.compiled.buffers["values"], self._io
        # Those that sampled are found first: the numbers of one command share their clock.
        moved = [(index, sequence, taken) for index, sequence in enumerate(lane.sampled)
                 if (taken := int(io[F_SAMPLES + 3 * index + 2])) > sequence._sample_index]
        for index, sequence, taken in moved:
            sequence._sample_index = taken
            sequence._sample_command = float(values[self.held_slots[index][0]])
            sequence._sample_memory = self._taken_memory(index)

    def _before_step(self, taken, begun):
        """What each controller held as the step the library gave back began. Where the library ``taken``
        the step and ran the laws that were due in it, each of them is one sample back. ``begun`` is what
        they held as the library was called."""
        lane, io = self.lane, self._io
        before = []
        for index, sequence in enumerate(lane.sampled):
            held = (sequence, sequence._sample_command, sequence._sample_memory, sequence._sample_index)
            if taken and self._law_code[index] is not None and sequence._sample_origin is not None:
                time_value = float(io[F_TIME])
                back = round((time_value - sequence._sample_origin) / sequence._sample_period)
                due = sequence._sample_origin + back * sequence._sample_period
                if back < sequence._sample_index \
                        and abs(time_value - due) <= 1e-12 * max(1.0, abs(due), abs(time_value)):
                    memory = begun[index][2] if begun[index][3] == back else self._taken_memory(index, before=True)
                    held = (sequence, float(io[F_COMMANDS_BEFORE + index]), memory, back)
            before.append(held)
        return before

    def _laws_due(self, before_samples):
        """Controllers are due. Their laws run here and not in a call from the library, so that what
        stops one of them goes the way it goes in Python."""
        compiled = self.lane.compiled

        def go_on(ran):
            return self._engine.step_on(self._handle, compiled.address, self._D.ctypes.data, self._io.ctypes.data,
                                        self._row.ctypes.data, ran)

        try:
            ran = self._sampled()
        except BaseException:
            go_on(0)
            for sequence, command, memory, index in before_samples:
                sequence._sample_command, sequence._sample_memory, sequence._sample_index = (
                    command, memory, index)
            self._laws.clear()
            raise
        return go_on(ran)

    def _end(self, taken, before_samples, t, t_final, nominal, rtol, breakpoints, settings):
        """What follows a step the library took (1), or put back for Python to take (0)."""
        lane = self.lane
        io, switches = self._io, lane.switches
        if taken != 1:
            # Put back as it was: Python takes the step, and says why where it cannot either.
            for sequence, command, memory, index in before_samples:
                sequence._sample_command, sequence._sample_memory, sequence._sample_index = command, memory, index
            why = int(io[F_WHY])
            self.handed[why] = self.handed.get(why, 0) + 1
            try:
                return super().step(t, t_final, nominal, rtol, breakpoints, settings)
            finally:
                self._laws.clear()
        self._laws.clear()
        self._synced_samples()
        self.taken += 1
        work, engine = lane.step.work_statistics, lane.step.engine_statistics
        work["implicit_step_calls"] += int(io[F_ATTEMPTS])
        work["residual_calls"] += int(io[F_RESIDUAL_CALLS])
        work["newton_jacobian_builds"] += int(io[F_BUILDS_TOTAL])
        engine["compiled_jacobians"] += int(io[F_BUILDS_TOTAL])
        work["newton_attempts"] += int(io[F_SOLVED])
        settles = int(io[F_SETTLES])
        if settles:
            consistency = switches.consistency
            consistency.reconciliation_residual_calls += int(io[F_SETTLE_CALLS])
            consistency.max_residual, consistency.max_scaled_residual = float(io[F_SETTLE_WORST]), float(io[F_SETTLE_ERROR])
            consistency.engine_solves += settles
            consistency.compiled_rows += settles
        self.why = None
        self.counts = (int(io[F_CALLS]), int(io[F_BUILDS]), int(io[F_ITERATIONS]))
        self.settled = bool(io[F_SETTLED])
        self.unfinished = None if math.isnan(io[F_UNFINISHED_OUT]) else float(io[F_UNFINISHED_OUT])
        self.events_in_interval = int(io[F_EVENTS_OUT])
        if io[F_RESET]:
            switches.reset_prediction()
        elif io[F_GUARDS_KEPT]:
            switches._guard_history = lane._guard_memory()
        self.changed = bool(io[F_LOCALIZED])
        sampled = self.full and any(sequence._sample_index != index for sequence, _, _, index in before_samples)
        if self.changed or sampled:
            self.before = [(sequence, {"_event_command": sequence._event_command}) for sequence in lane.events]
            self.before += [(sequence, {"_sample_command": command, "_sample_memory": memory, "_sample_index": index})
                            for sequence, command, memory, index in before_samples]
        else:
            self.before = []
        return self._row.copy()
