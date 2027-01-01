"""Steps between runs of plain steps, solved on the compiled buffers.

``Lane`` takes runs of plain steps as one compiled loop. The steps it leaves
are taken here one at a time, with every solve one compiled call: a step that
ends where an event Sequence switches, the consistency solve after the switch
and the probe steps that give the rates there, as ``SequenceSwitches.run_step``
does them. The network keeps its values until the run ends. A step that needs
anything else is put back and left to the general solver.
"""

from __future__ import annotations

import bisect
import copy
import math
import operator

import numpy as np

from .events import SwitchSearch, readings_moved
from .stages import _FEW

from fullflow.Engine.commands import each_number
from fullflow.Engine.ready import memories
from fullflow.Solvers import rates as rate_module
from fullflow.Solvers.transient import operations as _operations
from fullflow.Solvers.transient.operations import ORDINARY as _ORDINARY, sets_the_size
from fullflow.Solvers.state_copy import field_names
from fullflow.System.State import State

from . import onward, stepping


# How often a point is made consistent with the rates that were worked out for it after a sample.
_AGAIN = 4


class Leave(Exception):
    """This step needs the general solver; the reason is for the statistics."""


# Whether compiled code takes the steps by stages that it can; see ``stepping.staged``.
# Whether the steps by stages take a switch whose consistency solve solves unknowns. Off: in a model of eight
# such Sequences one value of an integrated State came out one bit off Python's.
SETTLE_SWITCHES = False
STAGED = True
# Whether the steps by stages locate the switches of event Sequences themselves: 0 not, 1 only
# to find the instant, which Python then finds again, 2 to take the switches too.
SEARCH = 2

_WHY = {stepping.NO_MATRIX: "no iteration matrix", stepping.NEEDS_PYTHON: "a point needs Python",
        stepping.BAD_STEP: "a step that is not finite", stepping.NO_DESCENT: "the residual did not fall",
        stepping.NOT_CONVERGED: "too many iterations"}


class Switching:
    """Takes one step of the general loop on the buffers of a ``Lane``."""

    # Whether the steps by stages locate switches themselves, and where they last found one that Python takes.
    search = False
    stage_found = None
    # (result, the commands before) of each result in which the last steps by stages took a switch.
    switched = ()

    # Network snapshots need not look inside.
    _holds_no_states = True

    def __init__(self, lane):
        from fullflow.Engine.compiler import drivers
        from fullflow.Solvers.transient.lane import rate_module_view

        self.lane = lane
        compiled, cache, network = lane.compiled, lane.cache, lane.network
        layout = compiled.layout
        context = lane.rates
        clock = network.time
        self.reason = None
        self.contexts = []

        def entry(function, arguments):
            made = compiled.entry(function, arguments)
            self.contexts.append(compiled.entry_contexts[-1])
            return made

        # ``accept_step`` in three calls, so a Sensor event can be handled between them:
        # histories and commands, Sensor conditions, then the tracked values. They are the
        # functions the compiled loop calls in a row.
        self.commit, self.sensing, self.record = lane.commit, lane.sensing, lane.record
        self.contexts.extend(lane.part_contexts)
        self.restart = entry(drivers.restart_rates, [context, lane.nodes]) if lane.nodes else None
        self.sampling = entry(drivers.sample_inputs, [lane.sampled, lane.memory]) if lane.sampled else None

        # Rates: which derivatives a probe gives, and where compiled code reads them.
        self.chains = []
        self.chain_nodes = []
        self.wholes = None
        self.bases = []
        self.rate_places = None
        self.asking = {}
        # Whether the last consistency solve that Python made kept the value of an unknown: compiled code,
        # which leaves such a solve to Python, is not asked to take the results meanwhile.
        self.keeps = False
        # (history, stored rate) of each derivative that compiled code takes as a difference.
        self.histories = []
        if context is not None:
            view = rate_module_view(context)
            seen = {}
            for node in lane.nodes:
                chain = context._chain(node)
                if chain is None:
                    continue
                base, order = chain
                if order != 1:
                    raise Leave("a derivative of a derivative")
                if id(base) not in seen:
                    seen[id(base)] = len(self.bases)
                    self.bases.append(base)
                known = layout.find(view, f"known_{id(node)}")
                if known is None or known.buffer != "values":
                    raise Leave("a rate the code does not hold")
                self.chains.append((id(node), seen[id(base)], known))
                self.chain_nodes.append(node)
                history = layout.find(view, f"history_{id(node)}")
                if history is not None and history.buffer == "values" and history.size == known.size:
                    self.histories.append((history, known))
            self.modes = np.array([slot.offset for key, slot in layout.slots.items()
                                   if key[0] == id(view) and key[1].startswith("mode_")], dtype=np.intp)
        else:
            self.modes = np.zeros(0, dtype=np.intp)
        self.probe_entry, self.probe_slots = (lane._probe_reader(self.bases) if self.bases else (None, []))
        if self.bases and self.probe_slots is None:
            raise Leave("probe quantities the code cannot give")
        if self.probe_entry is not None:
            self.contexts.append(lane._probe_entries[tuple(map(id, self.bases))][2])

        # Consistency solves: integrated States keep the values they had at the accepted point.
        items = cache.transient_items
        self.reference_slots = []
        for item in items:
            slot = None if item.force_steady else layout.find(item.state, "_value")
            if not item.force_steady and (slot is None or slot.buffer != "values" or slot.size != 1):
                raise Leave("an integrated State the code does not hold")
            self.reference_slots.append(slot)
        # The row of each integrated State, where the State is and where its stored value is,
        # for ``_far``.
        self.stored = []
        for row, (item, slot) in enumerate(zip(items, self.reference_slots)):
            before = None if slot is None else layout.find(item.state, "_previous")
            if before is not None and before.buffer == "previous" and before.size == 1:
                self.stored.append((row, slot.offset, before.offset))
        self.references_slot = layout.find(compiled.consistency_inputs, "references")
        position = {id(state): j for j, state in enumerate(compiled.unknowns)}
        self.fixed = [(i, position[id(item.state)]) for i, item in enumerate(items)
                      if not item.force_steady and item.variable is item.state and id(item.state) in position]
        # The right limit replaces the accepted point: each history is the value there.
        formula = lane.switches.consistency._formula_entry(cache, compiled)
        self.formula_entry = formula[0] if formula is not None else None
        if formula is not None:
            self.contexts.append(formula[4])
        formulas = {id(state): slot for state, slot in zip(formula[1], formula[2])} if formula is not None else {}
        into, source = [], []
        for state in cache._history_state_refs:
            target = layout.find(state, "_previous")
            if target is None:
                continue
            if type(state) is State and state._expr is None:
                value = layout.find(state, "_value")
            else:
                value = formulas.get(id(state))
            if (value is None or value.buffer != "values" or target.buffer != "previous"
                    or value.size != target.size):
                raise Leave("a history the code cannot restart")
            into.extend(range(target.offset, target.offset + target.size))
            source.extend(range(value.offset, value.offset + value.size))
        self.restart_into = np.array(into, dtype=np.intp)
        self.restart_from = np.array(source, dtype=np.intp)
        self.second_slots = np.array([offset for key, slot in layout.slots.items()
                                      if key[1] == "_second_previous" and slot.buffer == "second"
                                      for offset in range(slot.offset, slot.offset + slot.size)], dtype=np.intp)
        # Histories the code does not hold are kept by Python.
        self.loose = [state for state in cache._history_state_refs if layout.find(state, "_previous") is None]

        # What components read as the step size, and the command each event Sequence holds.
        self.dt_slots = np.array([slot.offset for key, slot in layout.slots.items()
                                  if key[1] == "_transient_dt" and slot.buffer == "values"], dtype=np.intp)
        # The values of States, which a kept point may take from the last substep.
        self.value_slots = np.array([offset for key, slot in layout.slots.items()
                                     if key[1] == "_value" and slot.buffer == "values"
                                     for offset in range(slot.offset, slot.offset + slot.size)], dtype=np.intp)
        # Code reads a command as the Sequence's attribute, or through a view where it may be None.
        self.command_slots = []
        for sequence in lane.events:
            view = layout.views.get((id(sequence), "_event_command"))
            slots = [slot for slot in (layout.find(sequence, "_event_command"),
                                       layout.find(view, "value") if view is not None else None)
                     if slot is not None]
            if not slots or any(slot.buffer != "values" or slot.size != 1 for slot in slots):
                raise Leave("an event command the code does not hold")
            self.command_slots.append(np.array([slot.offset for slot in slots], dtype=np.intp))
        self.input_slots = [layout.find(lane.memory, f"inputs_{index}") for index in range(len(lane.events))]
        # Sampled Sequences: what each measures, and the command it holds between samples.
        self.sample_slots = [layout.find(lane.memory, f"samples_{index}") for index in range(len(lane.sampled))]
        self.held_slots = []
        for sequence in lane.sampled:
            view = layout.views.get((id(sequence), "_sample_command"))
            slots = [slot for slot in (layout.find(sequence, "_sample_command"),
                                       layout.find(view, "value") if view is not None else None)
                     if slot is not None]
            if not slots or any(slot.buffer != "values" or slot.size != 1 for slot in slots):
                raise Leave("a sampled command the code does not hold")
            self.held_slots.append(np.array([slot.offset for slot in slots], dtype=np.intp))
        # What a Sensor event changes in Python and compiled code reads: conditions and command entries.
        from fullflow.Engine.compiler.layout import OptionalNumber
        from fullflow.System.Components.Sensor import SensorCondition
        from fullflow.System.Components.Sequence import SequenceCommand

        self.event_slots = []
        self.event_places = None
        self.boundary_slots = {}
        for key, slot in layout.slots.items():
            owner = layout.owners.get(key[0])
            if isinstance(owner, OptionalNumber):
                if owner.name == "_command_left_boundary":
                    self.boundary_slots[id(owner.owner)] = slot
                owner = owner.owner
            if isinstance(owner, (SensorCondition, SequenceCommand)) and slot.buffer == "values":
                self.event_slots.append(slot)
        self.conditions = [condition for sensor in lane.sensors for condition in sensor.conditions]
        self.probe_fraction = rate_module.PROBE_FRACTION
        self.probe_weights = None
        self.probe_models = {}
        self.unfinished = None
        self.events_in_interval = 0
        # How often each reason sent a step to the general solver.
        self.leaves = {}
        self.fresh = False     # the assumptions were checked by the call just before
        self.begun = False     # ``begin`` started a run or a start on these buffers
        self.spans = {}
        self.unfit = False     # the last start found the code made for other values
        self.why = None
        self.counts = (0, 0, 0)
        self._python_laws = None
        self.nested = False
        self.laws_now = self.python_laws() if lane.sampled else {}

    def begin(self, full=False):
        """Start a run: nothing is carried over from the last one. ``full`` keeps a full history."""
        self.full = full
        self.begun = True
        if self.lane.sampled:
            self.laws_now = self.python_laws()
        self.unfinished = None
        self.events_in_interval = 0
        self.probe_models = {}
        self.onward = onward.Onward()
        # Iteration matrices kept for each set of commands, to be used again when it returns.
        self.mode_models = {}
        self.settle_ready = False
        # The value each unknown with an equation of its own keeps in the consistency solves of
        # the instant at hand, NaN where it moves; see ``carried``.
        self.kept = np.zeros(0)
        # As ``ConsistencySolver.let_go`` and ``firm``.
        self.let_go = None
        self.firm = False
        self.settled = self.changed = self.sensor_events = False
        # The step size components read at the point the last step left, where a consistency
        # solve came last; and what the last substep to the time results are kept at left, as
        # ``AccurateSteps.ending``.
        self.shown = 0.0
        self.ending = self.until = None
        self.before = []
        # For a sample that moves nothing, see ``_stands``: (when, 1 where a step left them and 2 where they were
        # worked out there, the length of that step, the rates) that the last step left; and how often in a row
        # the rates were not kept, and samples since.
        self.left = None
        self.missed = [0, 0]
        self.peak = None        # the largest that each rate has been at the end of a step taken here
        # Why the last solve did not converge, and what it took: calls, matrices, iterations.
        self.why = None
        self.counts = (0, 0, 0)
        # ``accurate.Control`` of a run that takes steps of a chosen accuracy, and that accuracy.
        # None takes plain backward Euler steps.
        self.control = None
        self.accuracy = None

    # ---- Reading and writing the buffers ---------------------------------------------
    def _save(self):
        buffers = self.lane.compiled.buffers
        return buffers["values"].copy(), buffers["previous"].copy(), buffers["second"].copy()

    def _restore(self, saved):
        buffers = self.lane.compiled.buffers
        buffers["values"][:] = saved[0]
        buffers["previous"][:] = saved[1]
        buffers["second"][:] = saved[2]

    _MODEL = ("model", "matrix", "lu", "piv", "column", "row", "raw")
    _HISTORY = ("inputs", "flags", "prior", "last", "oldest", "controls", "start", "x")
    _SETTLE = ("settle_model", "settle_matrix", "settle_lu", "settle_piv", "settle_column",
               "settle_scale", "settle_raw")

    def _span(self, names):
        """(start, stop) in the work buffer when the arrays ``names`` lie side by side, else None."""
        found = self.spans.get(names)
        if found is None:
            slots = sorted((self.lane.work_slots[name] for name in names), key=lambda slot: slot.offset)
            together = all(a.offset + a.size == b.offset for a, b in zip(slots, slots[1:]))
            found = self.spans[names] = (slots[0].offset, slots[-1].offset + slots[-1].size) if together else False
        return found or None

    def _save_arrays(self, names):
        span = self._span(names)
        if span is not None:
            # One copy for arrays that lie side by side.
            return span, self.lane.compiled.buffers["work"][span[0]:span[1]].copy()
        return {name: self.lane.get(name) for name in names}

    def _restore_arrays(self, saved):
        if type(saved) is tuple:
            (start, stop), values = saved
            self.lane.compiled.buffers["work"][start:stop] = values
            return
        for name, value in saved.items():
            self.lane.put(name, value)

    def _mode(self):
        """The commands in force: steps taken under the same ones have nearly the same matrix."""
        lane = self.lane
        return (tuple(sequence._event_command for sequence in lane.events),
                tuple(sequence._sample_command for sequence in lane.sampled))

    # The most matrices that are kept for sets of commands, and the most memory they take together.
    _KEPT_MODELS = 256
    _KEPT_BYTES = 64 * 2**20

    def _most_kept(self, size):
        """How many matrices of ``size`` bytes each are kept for sets of commands.

        A sampled controller whose command is any number, as a PID's is, never has the same
        commands twice: without a limit a run keeps matrices for every one of its samples.
        """
        return max(16, min(self._KEPT_MODELS, self._KEPT_BYTES // max(size, 1)))

    def _keep_matrix(self, key, saved):
        """Keep ``saved`` as the matrix of ``key``, and forget the ones that were kept or used longest ago."""
        models = self.mode_models
        models.pop(key, None)
        models[key] = saved
        if len(models) > 16:
            arrays = (saved[1],) if type(saved) is tuple else saved.values()
            most = self._most_kept(sum(np.asarray(array).nbytes for array in arrays))
            while len(models) > most:
                del models[next(iter(models))]

    def _kept_matrix(self, key):
        """The matrix kept for ``key``, which counts as used now, or None."""
        models = self.mode_models
        saved = models.pop(key, None)
        if saved is not None:
            models[key] = saved
        return saved

    def _keep_model(self, kind):
        """Keep the iteration matrix in use for the commands in force."""
        self._keep_matrix((self._mode(), kind), self._save_arrays(self._MODEL))

    def _recall_model(self, kind):
        """Use the matrix kept for the commands in force, when there is one."""
        kept = self._kept_matrix((self._mode(), kind))
        if kept is None:
            return False
        self._restore_arrays(kept)
        return True

    def _guards(self, accepted=False):
        """Guard inputs of each event Sequence at the buffers' point.

        ``accepted`` says that the point is one a step was accepted at, and that no step from it has
        begun: a derivative among the inputs is then the rate that step stored. A difference over
        the step would read the history that was moved to this point, and give zero.
        """
        lane = self.lane
        values = lane.compiled.buffers["values"]
        modes = values[self.modes]
        if accepted:
            values[self.modes] = 1.0
        found = lane.compiled.call_entry(lane.inputs)
        values[self.modes] = modes
        if not found:
            raise Leave("guard inputs need Python")
        return {sequence: tuple(values[slot.offset:slot.offset + slot.size].tolist())
                for sequence, slot in zip(lane.events, self.input_slots)}

    def _context(self, dt, stored):
        """``set_transient_context``: the step size, and whether derivatives read their stored rates."""
        lane = self.lane
        buffers = lane.compiled.buffers
        values = buffers["values"]
        buffers["scalars"][0] = dt
        values[self.dt_slots] = dt
        values[self.modes] = 1.0 if stored else 0.0
        if lane.h_slot is not None and dt > 0.0:
            values[lane.h_slot.offset] = dt

    def _forget(self):
        """``discard_trial``: the next attempt starts from its own point; the matrix stays."""
        flags = self.lane.get("flags")
        flags[:7] = 0.0
        self.lane.put("flags", flags)

    # ---- One attempt -----------------------------------------------------------------
    def _attempt(self, t_new, dt, rtol, guess=None, plain=False, ahead=False, long=False, fine=None):
        """Solve an uncommitted step from the accepted point; False when it did not converge.

        With an accuracy to keep, the step is taken as that needs, unless ``plain`` asks
        for the one backward Euler step itself. A step shorter than a probe step may be
        solved with its rates measured over a probe step, as ``TransientStepSolve.run_once``
        does: once Newton cannot solve it with backward differences, or before them where
        the step is too short for rates that feed back. ``ahead`` and ``fine`` are those of
        ``TransientStepSolve.run_once``.
        """
        if self.accuracy is not None and not plain:
            return self._accurate_attempt(t_new, dt, rtol)
        if fine is None:
            fine = self._fine(dt, rtol, ahead)
        span = self._long_step(dt) if self.accuracy is None or long else None
        if span is None:
            return self._solve(t_new, dt, rtol, guess, fine=fine)
        lane = self.lane
        values = lane.compiled.buffers["values"]
        if lane.rates.due():
            self._measure(float(lane.get("inputs")[0]), rtol)
        begun = self._save(), self._save_arrays(self._MODEL + self._HISTORY)
        why, counts = None, (0, 0, 0)
        for over in ((span, 0.0) if lane.rates.fed_back(dt) else (0.0, span)):
            if why is not None:
                self._restore(begun[0])
                self._restore_arrays(begun[1])
            if over:
                # ``RateContext._start``: each difference starts back along the stored rate.
                for history, known in self.histories:
                    values[history.offset:history.offset + history.size] -= (
                        (over - dt) * values[known.offset:known.offset + known.size])
            solved = self._solve(t_new, dt, rtol, guess, over, fine)
            self.counts = counts = tuple(a + b for a, b in zip(counts, self.counts))
            if solved:
                if over:
                    lane.step.engine_statistics["long_rates"] += 1
                return True
            if why is None or not over:
                # What backward differences failed on is what the step reports.
                why = self.why
            if self.why == _WHY[stepping.NEEDS_PYTHON]:
                break
        self.why = why
        self._restore(begun[0])
        self._restore_arrays(begun[1])
        return False

    def _long_step(self, dt):
        """``RateContext.long_step`` on the buffers: the time to measure rates over, or None."""
        context = self.lane.rates
        if context is None or not self.histories:
            return None
        nominal = context.nominal_dt
        if not nominal or not math.isfinite(nominal) or nominal <= 0.0:
            return None
        span = self.probe_fraction * nominal
        if not 0.0 < dt < span:
            return None
        values = self.lane.compiled.buffers["values"]
        if not all(np.all(np.isfinite(values[known.offset:known.offset + known.size]))
                   for _, known in self.histories):
            return None
        return span

    def _solve(self, t_new, dt, rtol, guess=None, over=0.0, fine=None):
        """One compiled attempt; ``over`` is the time its rates are measured over when not ``dt``.

        ``fine``, when given, is how far each unknown may still move where Newton stops.
        """
        lane = self.lane
        compiled, step = lane.compiled, lane.step
        self._context(dt, False)
        self.why = None
        numbers = np.zeros(13)
        numbers[stepping.T_NEW], numbers[stepping.T_DT], numbers[stepping.T_RTOL] = t_new, dt, rtol
        numbers[stepping.T_SHORTER] = self._shorter(dt)
        numbers[stepping.T_OVER] = over
        numbers[stepping.T_FIRST] = self._first(dt, rtol)
        if fine is not None:
            numbers[stepping.T_FINE] = 1.0
            lane.put("fine", fine)
        numbers[stepping.T_MODE] = stepping.FROM_PREDICTION
        if guess is not None and guess.shape == self.lower.shape and np.all(np.isfinite(guess)) \
                and np.all(guess >= self.lower) and np.all(guess <= self.upper):
            numbers[stepping.T_MODE] = stepping.FROM_GUESS
            lane.put("guess", guess)
        lane.put("trial", numbers)
        if not compiled.call_entry(lane.attempt):
            raise Leave("an attempt stopped with an error")
        numbers = lane.get("trial")
        work, engine = step.work_statistics, step.engine_statistics
        work["implicit_step_calls"] += 1
        work["residual_calls"] += int(numbers[stepping.T_CALLS])
        work["newton_jacobian_builds"] += int(numbers[stepping.T_BUILDS])
        engine["compiled_jacobians"] += int(numbers[stepping.T_BUILDS])
        self.counts = (int(numbers[stepping.T_CALLS]), int(numbers[stepping.T_BUILDS]),
                       int(numbers[stepping.T_ITERATIONS]))
        if numbers[stepping.T_STATUS] == stepping.ENTRY_STOPPED:
            raise Leave("commands need Python")
        if numbers[stepping.T_STATUS] != stepping.SOLVED:
            self.why = _WHY.get(float(numbers[stepping.T_WHY]), "")
            return False
        work["newton_attempts"] += 1
        return True

    def _accept(self, t_start, t_new, dt, x0):
        """Commit the solved attempt, as ``accept_trial`` and ``_record_accepted_step``."""
        lane = self.lane
        compiled = lane.compiled
        values = compiled.buffers["values"]
        # A step of a chosen accuracy has shifted its histories itself; only held commands are left.
        if not compiled.call_entry(self.commit if self.accuracy is None else self.outputs):
            raise Leave("accepting the step needs Python")
        inputs, flags = lane.get("inputs"), lane.get("flags")
        prior, last = lane.get("prior"), lane.get("last")
        consistent = bool(flags[stepping.HAS_PRIOR] and flags[stepping.HAS_LAST] and flags[stepping.HAS_LAST_DT]
                          and np.array_equal(last, x0))
        if consistent:
            lane.put("oldest", prior)
            inputs[6] = inputs[4]
        flags[stepping.HAS_OLDER] = float(consistent)
        lane.put("prior", x0)
        lane.put("last", values[lane.unknown_slots])
        flags[stepping.HAS_PRIOR] = flags[stepping.HAS_LAST] = 1.0
        flags[stepping.HAS_LAST_DT] = flags[stepping.HAS_LAST_TIME] = 1.0
        inputs[0], inputs[4], inputs[5] = t_new, dt, t_new
        # Controls as the accepted step leaves them, after held commands are committed.
        current = values[self.control_offsets] if len(self.control_offsets) else np.zeros(0)
        controls = lane.get("controls")[:len(current)]
        moved = flags[stepping.CONTROLS] == 2.0 or (
            flags[stepping.CONTROLS] == 1.0 and self._controls_changed(controls, current))
        if moved:
            flags[stepping.RECOVERY] = 16.0
        elif flags[stepping.RECOVERY] > 0.0:
            flags[stepping.RECOVERY] -= 1.0
        if len(current):
            lane.put("controls", current)
        flags[stepping.CONTROLS] = 1.0
        lane.put("inputs", inputs)
        lane.put("flags", flags)

    def _fine(self, dt, rtol, ahead=False):
        """``TransientStepSolve.fine`` for the compiled attempt, from the accepted point in the buffers."""
        lane = self.lane
        nominal = lane.step.nominal_dt
        if not _operations.FINE or not nominal or not dt < _ORDINARY * nominal:
            return None
        if not ahead and not lane.plan.holds_step:
            return None
        x = lane.compiled.buffers["values"][lane.unknown_slots]
        return (rtol * dt / nominal) * np.maximum(np.abs(x), 1.0)

    def _shorter(self, dt):
        """``TransientStepSolve.shorter`` for the compiled attempt."""
        lane = self.lane
        nominal = lane.step.nominal_dt
        if not _operations.FINE or not nominal or not dt < _ORDINARY * nominal or not lane.plan.holds_step:
            return 1.0
        return max(dt / nominal, _operations.SHORTEST_DIFFERENCE)

    def _first(self, dt, rtol):
        """``TransientStepSolve.start_rtol`` for the compiled attempt; 0.0 is the tolerance itself."""
        lane = self.lane
        nominal = lane.step.nominal_dt
        if not lane.plan.holds_step or not nominal or not dt < _ORDINARY * nominal:
            return 0.0
        return rtol * dt / nominal

    def _controls_changed(self, old, new):
        for index, sampled in enumerate(self.lane.plan.sampled):
            a, b = float(old[index]), float(new[index])
            if not math.isfinite(a) or not math.isfinite(b):
                return True
            threshold = 0.25 * (max(1.0, abs(a), abs(b)) if sampled else max(abs(a), abs(b), 1.0e-12))
            if abs(a - b) > threshold:
                return True
        return False

    # ---- Consistency and rates -------------------------------------------------------
    def _references(self):
        """``ConsistencySolver.references`` from the buffers."""
        values = self.lane.compiled.buffers["values"]
        return [None if slot is None else float(values[slot.offset]) for slot in self.reference_slots]

    def ask_places(self):
        """Where the stored rates lie, where the quantities they are the rates of lie, and which number of the
        quantities each number of the rates belongs to; for ``_asked``, and for compiled code that asks as it does."""
        if self.rate_places is None:
            from fullflow.Solvers.rates import wholes

            self.wholes = wholes(self.chain_nodes, [slot.size for _, _, slot in self.chains])
            starts = np.concatenate(([0], np.cumsum([slot.size for slot in self.probe_slots]))).astype(np.intp)
            self.rate_places = (
                np.concatenate([np.arange(slot.offset, slot.offset + slot.size) for _, _, slot in self.chains]
                               ).astype(np.intp),
                np.concatenate([np.arange(slot.offset, slot.offset + slot.size) for slot in self.probe_slots]
                               ).astype(np.intp),
                np.concatenate([np.arange(starts[index], starts[index] + slot.size)
                                for _, index, slot in self.chains]).astype(np.intp))
        return self.rate_places

    def _asked(self, found, held=None):
        """``ConsistencySolver._asked`` on the buffers: the value each unknown of ``found`` keeps here."""
        from . import carried

        lane = self.lane
        context = lane.rates
        kept = np.full(len(found), np.nan)
        if not len(found) or not self.chains or context is None or not context.nominal_dt:
            return kept
        compiled, consistency = lane.compiled, lane.switches.consistency
        values = compiled.buffers["values"]
        columns = lane.plan.settle.columns
        base = values[lane.unknown_slots].copy()
        saved = self._save()

        def evaluate(x):
            point = base.copy()
            point[columns] = x
            consistency.reconciliation_residual_calls += 1
            return compiled.held_residual(point)

        x = base[columns]
        rates_at, bases_at, base_of = self.ask_places()
        known = values[rates_at]
        # The look-ahead step of ``_probe``.
        span = context.nominal_dt * self.probe_fraction

        def bases():
            if self.probe_entry is not None and not compiled.call_entry(self.probe_entry):
                raise Leave("probe quantities need Python")
            return values[bases_at]

        def shift(changes):
            if changes is None:
                values[rates_at] = known
            elif changes is True:
                values[rates_at] = known + carried.BUMP * (np.abs(known) + 1.0)
            else:
                values[rates_at] = known + changes[base_of] / span

        try:
            rows = evaluate(x)
            if rows is not None and np.all(np.isfinite(rows)):
                upper = np.asarray([float(state.upper_bound) for state in lane.settle_variables])
                kept = carried.kept_values(found, x, rows, evaluate, bases, shift, upper, self.asking, held)
        finally:
            self._restore(saved)
        self.keeps = bool(np.any(np.isfinite(kept)))
        return kept

    def _onward(self, t, rtol, due, references, settle=None, nested=False):
        """Work out the rates that are read after the sample or switch at ``t`` from the model; see ``onward``.

        The point was made consistent under the new commands. False where the rates have to be asked for.
        ``settle`` makes the start of a run consistent, where ``references`` depend on the rates. ``nested``
        where a quantity moves with the rates.
        """
        lane = self.lane
        context = lane.rates
        accuracy = onward.FINEST if settle is not None else onward.finest(self.accuracy) if nested else self.accuracy
        if (onward.closeness(accuracy) is None or self.rates_free() or not self.chains or not context.nominal_dt
                or lane.step._reads_step_size(lane.cache)
                or lane.compiled.rows != len(lane.unknown_slots) or not self.onward.asked(map(id, due))):
            return False
        values = lane.compiled.buffers["values"]
        known = self.ask_places()[0]
        saved = self._save()
        rates = None
        for _ in range(_AGAIN):
            found = self._rates_onward(t, accuracy)
            if found is None and (nested or settle is not None):
                found = self._rates_onward(t, accuracy, onward.CLOSER)
            if found is None:
                break
            # Once the point no longer moves the rates, they are those of the point.
            done = rates is not None and self.onward.same(found[0], rates)
            if not done:
                rates, point = found
                values[known] = rates
                if lane.settler is not None and not np.any(np.isfinite(self.kept)):
                    values[lane.unknown_slots] = point
                if settle is None:
                    self._settle(t, rtol, references, again=True)
                else:
                    settle()
                values[known] = rates
                done = self.onward.leaves(values[lane.unknown_slots] - point, point)
            if done:
                self.onward.answered(map(id, due), True)
                self.onward.found = t
                if self.accuracy is not None and self.control is not None:
                    self.control.stages.turned()
                    self.control.given = t
                return True
        self._restore(saved)
        self.onward.answered(map(id, due), False)
        return False

    def _rates_onward(self, t, accuracy, share=1.0, finder=None):
        """``Onward.rates`` (of ``finder``) on the buffers, which end as they were; None where it does not find them."""
        lane = self.lane
        compiled = lane.compiled
        values = compiled.buffers["values"]
        stored = np.array([slot.offset for slot in self.reference_slots if slot is not None], dtype=np.intp)
        integrated = np.array([slot is not None for slot in self.reference_slots]
                              + [False] * (len(lane.unknown_slots) - len(self.reference_slots)), dtype=bool)
        known, quantities, base_of = self.ask_places()
        saved = self._save()

        def evaluate(x, ahead, rates):
            values[lane.clock_slot.offset] = t + ahead
            values[known] = rates
            if not compiled.call_entry(lane.commands):
                raise Leave("commands need Python")
            lane.step.work_statistics["residual_calls"] += 1
            rows = compiled.residual(x)
            if rows is None:
                return None
            rows = np.array(rows, dtype=float)
            if self.probe_entry is not None and not compiled.call_entry(self.probe_entry):
                return None
            return rows, values[stored].copy(), values[quantities].copy()

        # A step size below zero asks the rows for the rates themselves.
        self._context(-1.0, True)
        (finder or self.onward).wholes = self.wholes
        try:
            return (finder or self.onward).rates(
                evaluate, values[lane.unknown_slots].copy(), values[known].copy(), base_of,
                share * lane.rates.nominal_dt, integrated, self.lower, self.upper, accuracy, t)
        finally:
            self._restore(saved)

    def _settle(self, t, rtol, references, again=False):
        """``ConsistencySolver.solve`` at the buffers' point; the right limit replaces the accepted point.

        ``again`` when this instant was solved just before: the same unknowns keep their values, as
        ``ConsistencySolver.solve`` says.
        """
        lane = self.lane
        compiled, consistency = lane.compiled, lane.switches.consistency
        buffers = compiled.buffers
        values = buffers["values"]
        if any(value is not None and not math.isfinite(value) for value in references):
            raise Leave("an integrated reference is not finite")
        self._context(0.0, True)
        values[lane.clock_slot.offset] = t
        slot = self.references_slot
        if slot is not None:
            values[slot.offset:slot.offset + slot.size] = [math.nan if value is None else value
                                                           for value in references]
        for index, _ in self.fixed:
            values[self.reference_slots[index].offset] = references[index]
        if not compiled.call_entry(lane.commands):
            raise Leave("commands need Python")
        if lane.settler is None:
            # No unknown to solve: the components are evaluated at the point, and the rows checked.
            rows = compiled.held_residual(values[lane.unknown_slots])
            if rows is None:
                raise Leave("a consistency evaluation needs Python")
            consistency.reconciliation_residual_calls += 1
            error = float(np.max(np.abs(rows), initial=0.0))
            worst = error
            if not math.isfinite(error) or error > rtol:
                raise Leave("consistency equations did not converge")
        else:
            found = lane.settle_pairs
            if not again or len(self.kept) != len(found):
                self.kept = self._asked(found)
            elif np.any(np.isfinite(self.kept)) and not self.firm:
                before = self.kept
                self.kept = self._asked(found, before)
                if np.any(np.isfinite(before) & ~np.isfinite(self.kept)):
                    self.let_go = before
            entry = self._save() if np.any(np.isfinite(self.kept)) else None
            try:
                error, worst = self._settle_rows(rtol)
            except Leave:
                if entry is None:
                    raise
                # The equations cannot be met with those unknowns kept where they were: they
                # move, as every unknown did before.
                self._restore(entry)
                self.kept = np.full(len(found), np.nan)
                error, worst = self._settle_rows(rtol)
        fixed = {index for index, _ in self.fixed}
        for index, reference in enumerate(references):
            if reference is None:
                continue
            value = float(values[self.reference_slots[index].offset])
            tolerance = 0.0 if index in fixed else rtol * max(abs(reference), 1.0)
            if not math.isfinite(value) or abs(value - reference) > tolerance:
                raise Leave("a consistency solve did not preserve an integrated State")
        consistency.max_residual = worst
        consistency.max_scaled_residual = error
        consistency.engine_solves += 1
        consistency.compiled_rows += 1
        # The right limit replaces the accepted point; it is not another step.
        if self.formula_entry is not None and not compiled.call_entry(self.formula_entry):
            raise Leave("formula values need Python")
        buffers["previous"][self.restart_into] = values[self.restart_from]
        if self.restart is not None and not compiled.call_entry(self.restart):
            raise Leave("derivative histories need Python")
        self._forget()
        self.settled = True
        self.shown = 0.0

    def _settle_rows(self, rtol):
        """The compiled consistency solve from the buffers' point: (largest scaled row, largest row)."""
        lane = self.lane
        compiled, consistency = lane.compiled, lane.switches.consistency
        values = compiled.buffers["values"]
        lane.put("base", np.concatenate((values[lane.unknown_slots], self.kept)))
        self._settle_bounds()
        numbers = np.zeros(7)
        numbers[stepping.S_RTOL] = rtol
        lane.put("settle", numbers)
        # The matrix of the last consistency solve under the same commands, with the same
        # unknowns kept, starts this one.
        mode = (self._mode(), "settle", tuple(np.flatnonzero(np.isfinite(self.kept))))
        if not self._recall_settle(mode):
            lane.put("settle_model", np.zeros(4))
        if not compiled.call_entry(lane.settler):
            raise Leave("a consistency solve stopped with an error")
        numbers = lane.get("settle")
        if numbers[stepping.S_STATUS] == stepping.SOLVED and numbers[stepping.S_ITERATED]:
            self._keep_settle(mode)
        consistency.reconciliation_residual_calls += int(numbers[stepping.S_CALLS])
        error = float(numbers[stepping.S_ERROR])
        if numbers[stepping.S_STATUS] != stepping.SOLVED or not math.isfinite(error) or error > rtol:
            raise Leave("consistency equations did not converge")
        return error, float(np.max(np.abs(lane.get("settle_residual")), initial=0.0))

    def _settle_bounds(self):
        """The bounds and the mask of the consistency solve, which stay as they are for the whole run."""
        if self.settle_ready:
            return
        lane = self.lane
        lane.put("settle_lower", [float(state.lower_bound) for state in lane.settle_variables])
        lane.put("settle_upper", [float(state.upper_bound) for state in lane.settle_variables])
        lane.put("settle_mask", lane.settle_mask)
        self.settle_ready = True

    @property
    def uses_last_settle(self):
        """Whether a consistency solve under commands that are new starts from the matrix of the last one.

        A controller gives a command that was not given before at nearly every sample, and the matrix is near.
        One that takes few evaluations is made again: it saves more than it costs.
        """
        return bool(self.lane.sampled) and self.lane.plan.settle.color_count > 3

    def _keep_settle(self, mode):
        kept = self._save_arrays(self._SETTLE)
        self._keep_matrix(mode, kept)
        if self.uses_last_settle:
            self._keep_matrix((mode[0][0], "last settle", mode[2]), kept)

    def _recall_settle(self, mode):
        kept = self._kept_matrix(mode)
        if kept is None and self.uses_last_settle:
            kept = self._kept_matrix((mode[0][0], "last settle", mode[2]))
        if kept is not None:
            self._restore_arrays(kept)
        return kept is not None

    def _bases(self):
        lane = self.lane
        if self.probe_entry is not None and not lane.compiled.call_entry(self.probe_entry):
            raise Leave("probe quantities need Python")
        values = lane.compiled.buffers["values"]
        return [values[slot.offset:slot.offset + slot.size].reshape(slot.shape).copy() if slot.shape
                else float(values[slot.offset]) for slot in self.probe_slots]

    def _probe(self, t0, rtol):
        """``RateContext.probe`` for first derivatives: {node id: rate} from two uncommitted steps."""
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
        if self.probe_weights is None or self.probe_weights[0] != h0:
            offsets = np.arange(3, dtype=float) * h0
            self.probe_weights = (h0, np.linalg.inv(np.vander(offsets, increasing=True))[1])
        weights = self.probe_weights[1]
        saved = self._save()
        samples = [self._bases()]
        # The probes of one instant start from nearly the same point, so each probe step keeps
        # its iteration matrix until the time moves on. The last one stays for the steps that
        # follow, as after the general solver's probe: it was made at this point.
        for k in (1, 2):
            dt = k * h0
            kept = self.probe_models.get(k)
            if kept is not None and kept[0] == (t0, h0):
                self._restore_arrays(kept[1])
            elif not self._recall_model(k) and kept is not None and kept[0][1] == h0 and lane.sampled \
                    and kept[2] == self._mode()[0]:
                # Not the matrix of the last probe of this size under the same commands, which a
                # sampled command that never returns to an old value has not: the last there was.
                self._restore_arrays(kept[1])
            # A probe is a difference over backward Euler steps, whatever the accuracy of the run.
            if not self._attempt(t0 + dt, dt, rtol, plain=True, ahead=True):
                raise Leave("a rate probe did not converge: " + self.why)
            self.probe_models[k] = ((t0, h0), self._save_arrays(self._MODEL), self._mode()[0])
            self._keep_matrix((self._mode(), k), self.probe_models[k][1])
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

    def _reads_new_rates(self):
        """Whether a quantity that was probed reads one of the rates found since, enough to change its own rate.

        The step ahead takes the rate that a quantity reads as a difference, and its start takes the stored
        one: the rate of a quantity that reads a rate is right once the rate that it reads is.
        """
        if not self.chains:
            return False
        now, weight = self._bases(), self.probe_weights[1][0]
        for key, index, slot in self.chains:
            shift = np.abs(weight * (now[index] - self.probed[index]))
            rate = np.abs(self.lane.compiled.buffers["values"][slot.offset:slot.offset + slot.size])
            if not np.all(np.ravel(shift) <= rate_module._RATE_TOLERANCE * np.maximum(rate, 1.0)):
                return True
        return False

    def _measure(self, t, rtol):
        """``Transient._measure_feedback`` on the buffers, which end as they were.

        Two plain rounds of consistency and probe from rates moved a little; see
        ``rates.measure``.
        """
        from fullflow.Solvers import rates as module

        lane = self.lane
        context = lane.rates
        values = lane.compiled.buffers["values"]
        if lane.settler is None:
            # No unknown is solved where the network is made consistent: no rate can feed
            # back into what it is the rate of there.
            context.feedback = 0.0
            return
        saved = self._save(), self._save_arrays(self._MODEL + self._HISTORY + self._SETTLE)
        attributes = (self.kept, self.settled, self.shown, dict(self.mode_models), dict(self.probe_models),
                      self.why, self.counts)
        try:
            known = {key: (values[slot.offset:slot.offset + slot.size].reshape(slot.shape).copy()
                           if slot.shape else float(values[slot.offset])) for key, _, slot in self.chains}
            keys = context.ordered(known)
            shapes = [np.shape(known[key]) for key in keys]
            floor = context.floors(keys, shapes, self._sizes())
            r = module.flat(known, keys)
            r = r + module._BUMP * np.maximum(np.abs(r), floor)
            references = self._references()
            changes = []
            for _ in range(2):
                self._set_known(module.unflat(r, keys, shapes))
                self._settle(t, rtol, references)
                g = module.flat(self._probe(t, rtol), keys)
                changes.append(g - r)
                r = g
            context.closing(changes[0], changes[1], r, floor, t, shapes)
        except Leave:
            pass
        finally:
            self._restore(saved[0])
            self._restore_arrays(saved[1])
            (self.kept, self.settled, self.shown, self.mode_models, self.probe_models,
             self.why, self.counts) = attributes
        if context.feedback is None:
            # Nothing to go by: the rates do not feed back here.
            context.feedback = 0.0

    def _sizes(self):
        """``RateContext.sizes`` from the buffers."""
        bases = self._bases()
        return {key: float(np.max(np.abs(bases[index]), initial=0.0)) for key, index, _ in self.chains}

    def _set_known(self, rates):
        values = self.lane.compiled.buffers["values"]
        for key, _, slot in self.chains:
            values[slot.offset:slot.offset + slot.size] = np.ravel(rates[key])

    def _rates(self, t, rtol, references, acted=(), tried=False):
        """The rates after the commands of the Sequences ``acted`` changed, from steps ahead.

        The rate of a quantity that moves with a rate is not right from those: it is worked out from the
        model, unless ``_onward`` was ``tried``.
        """
        if self.accuracy is not None and self.control is not None:
            self.control.stages.turned()
        lane = self.lane
        context = lane.rates
        if context is None or not context.nodes or not context.solving or context.allow_unknown:
            return
        if self._worked_out(t):
            return
        # In the finest runs it was not tried yet.
        tried = tried and onward.closeness(self.accuracy) is not None
        # Where a quantity moved with the rates in this run before, steps ahead would only be where the search
        # begins: it begins at the rates of the last step, and the steps are taken where it finds nothing. Not
        # with an accuracy: a flight ended the search 6e-4 off there, where the steps ahead lead it right.
        first = context.deep and not tried and self.accuracy is None
        before = lane.compiled.buffers["values"][self.ask_places()[0]] if first else None
        if first and self._onward(t, rtol, acted, references, nested=True):
            self.nested = True
            self._closing(t, rtol, references, before)
            return
        self.nested = False
        self._rates_ahead(t, rtol, references, not tried and not first)
        context.deep = context.deep or self.nested
        if self.nested and not tried and not first and not self._onward(t, rtol, acted, references, nested=True):
            self._rates_ahead(t, rtol, references, False)

    def felt(self):
        """In which derivative the command of each sampled controller is first felt; see ``Engine.ready.leads``.
        Found where the evaluator's operations are at hand: here none is felt late enough to be told."""
        return [0] * len(self.lane.sampled)

    def looks_on(self):
        """Whether the rates after a sample are worked out on the buffers; see ``Steps._looks``."""
        return False

    def plain_left(self, t, dt):
        """The step loop took plain steps to ``t``, the last of length ``dt``: they left the rates that are stored."""
        if self.chains:
            self.left = (t, 1, dt, self.lane.compiled.buffers["values"][self.ask_places()[0]].copy())

    def _stands(self, t, due, dt, stepped, began, before, references, moved):
        """Whether the sample at ``t`` of the controllers ``due`` moves nothing, and the rates ``stepped`` that the
        step of ``dt`` left are those that the model goes on with; ``straight_on`` in ``director.c`` and
        ``onward.stands`` say why and how. ``began`` is what ``left`` held as the step began, or None, ``before``
        the quantities whose rates are read as they were before the commands changed, ``references`` what the
        integrated States stored, and ``moved`` says which commands changed. The buffers end at the point, with
        the new commands. Leaves where the point cannot be evaluated."""
        lane = self.lane
        context, compiled, found = lane.rates, lane.compiled, self.onward
        known, quantities, base_of = self.ask_places()
        if (self.accuracy is not None or not self.looks_on() or len(known) > 64 or not dt > 0.0
                or context is None or not context.nodes or not context.solving or context.allow_unknown
                or not context.nominal_dt or not math.isfinite(context.nominal_dt)
                or np.any(moved & ~np.asarray(lane.plan.sampled, dtype=bool)[:len(moved)])
                or any(slot is None for slot in self.reference_slots)):
            return False
        # Whether a quantity whose rate is read reads a rate itself is known once rates were worked out in this run.
        if found.inverse is None:
            return False
        felt = self.felt()
        if any(felt[lane.sampled.index(sequence)] < (3 if found.depth else 2) for sequence in due):
            return False
        # Where the rates were not kept time after time, it is tried again only now and then.
        if self.missed[0] > onward.MISSES:
            self.missed[1] += 1
            if self.missed[1] < 8:
                return False
        self.missed[1] = 0
        values = compiled.buffers["values"]
        stored = np.array([slot.offset for slot in self.reference_slots], dtype=np.intp)
        own = np.array([unknown for _, unknown in self.fixed], dtype=np.intp)
        follows = np.ones(len(stored), dtype=bool)
        follows[[item for item, _ in self.fixed]] = False
        flags, inputs = lane.get("flags"), lane.get("inputs")
        older = lane.get("oldest") if flags[stepping.HAS_OLDER] != 0.0 else None

        def evaluate(x, ahead, rates):
            values[lane.clock_slot.offset] = t + ahead
            values[known] = rates
            if not compiled.call_entry(lane.commands):
                raise Leave("commands need Python")
            lane.step.work_statistics["residual_calls"] += 1
            rows = compiled.residual(x)
            if rows is None:
                return None
            rows = np.array(rows, dtype=float)
            if self.probe_entry is not None and not compiled.call_entry(self.probe_entry):
                return None
            return rows, values[stored].copy(), values[quantities].copy()

        # The rows give the rates themselves.
        self._context(-1.0, True)
        try:
            kept = onward.stands(
                evaluate, lane.get("last"), lane.get("prior"), older, dt, float(inputs[6]), context.nominal_dt,
                stepped, began[3] if began is not None else stepped, began[1] if began is not None else 0,
                began[2] if began is not None else 0.0, base_of, own, follows, lane.get("row"), self.lower,
                self.upper, before, np.array(references, dtype=float), found.rough, lane.settler is not None,
                self.peak, self.wholes)
        finally:
            self._context(dt, True)
        if kept is None:
            raise Leave("the point of a sample needs Python")
        self.missed[0] = 0 if kept else self.missed[0] + 1
        return kept

    def _closing(self, t, rtol, references, before):
        """``RateContext.closing`` after a switch whose rates were worked out from the model: how they feed back
        is taken from the model too, as steps ahead from the rates ``before`` it would have shown it; see
        ``onward.closing``. The buffers end as they were."""
        lane = self.lane
        context = lane.rates
        if lane.settler is None:
            # No unknown is solved where the network is made consistent: no quantity moves with a rate there.
            return
        values = lane.compiled.buffers["values"]
        known, _, base_of = self.ask_places()
        keys = [key for key, _, _ in self.chains]
        shapes = [slot.shape for _, _, slot in self.chains]
        saved = self._save(), self._save_arrays(self._MODEL + self._HISTORY + self._SETTLE)
        names = ("kept", "let_go", "firm", "keeps", "settled", "shown", "why", "counts")
        attributes = [getattr(self, name) for name in names], dict(self.asking)

        def quantities(rates):
            values[known] = rates
            self._settle(t, rtol, references, again=True)
            return np.concatenate([np.ravel(base) for base in self._bases()])[base_of]

        try:
            here = np.concatenate([np.ravel(base) for base in self._bases()])[base_of]
            shown = onward.closing(before, values[known].copy(), here, quantities,
                                   context.nominal_dt * self.probe_fraction,
                                   context.floors(keys, shapes, self._sizes()), self.onward.feeds)
        except Leave:
            shown = None
        finally:
            self._restore(saved[0])
            self._restore_arrays(saved[1])
            for name, value in zip(names, attributes[0]):
                setattr(self, name, value)
            self.asking.clear()
            self.asking.update(attributes[1])
        if shown is not None:
            context.closing(*shown, context.floors(keys, shapes, self._sizes()), t, shapes)

    def _rates_ahead(self, t, rtol, references, begun):
        """``rates.initialize(always=True)``: probe and consistency solve until the rates are a fixed point.

        ``nested`` is set where a quantity moves with the rates. With ``begun`` that is not gone on with
        there, once it is measured how the rates feed back; see ``closing``.
        """
        from fullflow.Solvers import rates as module

        lane = self.lane
        context = lane.rates
        values = lane.compiled.buffers["values"]
        known = self._probe(t, rtol)
        keys = context.ordered(known)
        shapes = [np.shape(known[key]) for key in keys]

        def flatten(rates):
            return np.concatenate([np.ravel(np.asarray(rates[key], dtype=float)) for key in keys]
                                  or [np.zeros(0)])

        def unflatten(vector):
            rates, start = {}, 0
            for key, shape in zip(keys, shapes):
                size = int(np.prod(shape)) if shape else 1
                part = vector[start:start + size]
                rates[key] = float(part[0]) if not shape else part.reshape(shape).copy()
                start += size
            return rates

        r = flatten(known)
        image = r
        residuals, images = [], []
        previous_norm = math.inf
        for _ in range(module._PROBE_ITERATIONS):
            self._set_known(unflatten(r))
            point = values[lane.unknown_slots].copy()
            self._settle(t, rtol, references, again=True)
            moved = self._reads_new_rates()
            self.nested = self.nested or moved
            # The probe is deterministic: an unchanged point gives the last probe's rates.
            if np.array_equal(point, values[lane.unknown_slots]):
                self._set_known(unflatten(image))
                if not moved or begun:
                    return
            known = self._probe(t, rtol)
            g = image = flatten(known)
            if not np.all(np.isfinite(g)):
                raise Leave("a rate probe gave a derivative that is not finite")
            f = g - r
            scale = np.maximum(np.maximum(np.abs(g), np.abs(r)), 1.0)
            norm = float(np.max(np.abs(f) / scale, initial=0.0))
            if len(residuals) == 1:
                context.closing(residuals[0], f, g, context.floors(keys, shapes, self._sizes()), t, shapes)
            if norm <= module._RATE_TOLERANCE or begun and self.nested and residuals:
                self._set_known(known)
                return
            if norm <= module._RATE_NOISE and norm > 0.5 * previous_norm:
                # Stalled at the probe's noise level: solve the point once more with the probed rates.
                self._set_known(unflatten(g))
                self._settle(t, rtol, references, again=True)
                self._set_known(unflatten(g))
                return
            previous_norm = norm
            residuals.append(f)
            images.append(g)
            if len(residuals) > 1:
                df = np.column_stack([residuals[j + 1] - residuals[j] for j in range(len(residuals) - 1)])
                dg = np.column_stack([images[j + 1] - images[j] for j in range(len(images) - 1)])
                gamma = np.linalg.lstsq(df, f, rcond=None)[0]
                r = g - dg @ gamma
                if not np.all(np.isfinite(r)):
                    r = g
            else:
                r = g
            del residuals[:-module._MIXING_DEPTH], images[:-module._MIXING_DEPTH]
        raise Leave("rates did not converge between consistency and probe")

    def _worked_out(self, t):
        """In steps by stages, the rates after a switch or a sample worked out from the model in one solve; False where they cannot be.

        That is where every unknown is an integrated State and nothing is solved to make the
        point consistent. The probe and its consistency solves are then not needed.
        """
        lane, control = self.lane, self.control
        if (self.accuracy is None or control is None or self.no_stages is not None or lane.settler is not None
                or not len(self.rate_slots) or not np.all(self.integrated_rows)):
            return False
        # A command can turn a dependency on or off without changing the number of rates.
        control.exact.shape = None
        control.plain = None
        start = self.mark()
        holds = control.exact.holds(self, t)
        lane.step.work_statistics["residual_calls"] += control.exact.count
        found = control.exact.rates(self, t, lane.rates.nominal_dt or 1.0) if holds else None
        self.back(start)
        lane.step.work_statistics["residual_calls"] += control.exact.count if holds else 0
        if found is None:
            return False
        self.give_rates(t, *found)
        control.given = t
        return True

    # ---- The start of a solve ------------------------------------------------------------
    def _load(self, every):
        """Read the network into the buffers; rates that are not known yet read as zero."""
        from fullflow.Solvers.rates import _current, _zero_like

        lane = self.lane
        compiled, cache, context = lane.compiled, lane.cache, lane.rates
        unknown = None
        if context is not None and not context.trial:
            unknown = context.known
            context.known = dict(unknown)
            for key, base, _ in self.chains:
                if key not in context.known:
                    context.known[key] = _zero_like(_current(self.bases[base]))
        try:
            # Every assumption is checked once per solve; later only what the solver can change.
            first = (cache.__dict__.get("_checked_compiled") is not compiled
                     or cache.__dict__.get("_entries_checked") is not compiled)
            # Nothing but the solver has run since ``initialize`` checked them.
            fresh, self.fresh = self.fresh and not every and not first, False
            if first:
                # Shared first: what is found unchanged below then stays so until the solve ends.
                from fullflow.Engine.runtime import _share_fixed_arrays

                _share_fixed_arrays(cache, compiled)
            if not fresh and not compiled.assumptions_hold(every or first):
                self.unfit = True
                return False
            compiled.buffers["scalars"][0] = 0.0
            if not compiled.layout.gather(compiled.buffers) or compiled.layout.soft_failed:
                return False
        finally:
            if unknown is not None:
                context.known = unknown
        cache._checked_compiled = cache._entries_checked = compiled
        self.lower, self.upper = cache.lower_bound_array(), cache.upper_bound_array()
        lane.put("lower", self.lower)
        lane.put("upper", self.upper)
        if context is not None and lane.h_slot is not None:
            # The compiled equations read a rate taken over the step.
            context.stepped = True
        # Which rows are scaled by their entries of the matrix: all but those of integrated States.
        rows = len(lane.get("mask"))
        lane.put("mask", [bool(item.force_steady) for item in cache.transient_items][:rows]
                 + [True] * max(0, rows - len(cache.transient_items)))
        self.control_offsets = np.asarray(lane.plan.control_offsets, dtype=np.intp)
        return True

    def _first_history(self):
        """``clear_previous_values`` and ``store_previous_values``: one accepted point, nothing before it."""
        lane = self.lane
        buffers = lane.compiled.buffers
        buffers["previous"][self.restart_into] = buffers["values"][self.restart_from]
        buffers["second"][self.second_slots] = math.nan
        if self.restart is not None and not lane.compiled.call_entry(self.restart):
            raise Leave("derivative histories need Python")

    def _to_python(self, t):
        """Give the network the buffers' point, with the bookkeeping a consistency solve leaves."""
        lane = self.lane
        cache = lane.cache
        lane.compiled.layout.scatter(lane.compiled.buffers)
        for state in self.loose:
            state._clear_previous()
            state._store_previous()
        cache.set_transient_context(dt=0.0)
        readers = lane.switches._readers
        held = [float(sequence.target.value) for sequence, _ in readers]
        cache.apply_sequence_commands(t)
        if any(float(sequence.target.value) != value for (sequence, _), value in zip(readers, held)):
            # A Sequence that acts on a rate has another command now that the rate is known:
            # the point was made with the one before, and is found again with this one.
            lane.switches.made_with = held
        for component in cache.component_list:
            for entry in getattr(component, "_command_entries", ()):
                entry.commit()
        lane.step.discard_trial()
        lane.step.invalidate_equation_scales()

    def initialize(self, t, rtol, pinned):
        """``Transient._initialize_consistent`` from the evaluation on: True when the network holds the result.

        ``pinned`` gives the integrated States that keep the values they had before
        the evaluation, by position. False leaves the network as it was.
        """
        lane = self.lane
        compiled, switches, context = lane.compiled, lane.switches, lane.rates
        values = compiled.buffers["values"]
        self.begin()
        kept = None
        self.unfit = False
        try:
            if not self._load(True):
                return False
            # A solve starts without the matrix the last one ended with, as the first solve did.
            lane.put("model", np.zeros(4))
            kept = self._keep()
            self.synced = None
            # The components at the starting unknowns, with the commands of this time.
            self._context(0.0, True)
            values[lane.clock_slot.offset] = t
            if not compiled.call_entry(lane.commands):
                raise Leave("commands need Python")
            if compiled.residual(values[lane.unknown_slots]) is None:
                raise Leave("the first evaluation needs Python")
            references = self._references()
            for index, value in pinned.items():
                references[index] = value
            self._settle(t, rtol, references)
            for _ in range(32):
                pending = switches._requests_from(t, self._guards()) if lane.events else ()
                if not pending:
                    break
                self._switch(pending, t, t, rtol, references)
            else:
                raise Leave("initial commands did not settle")
            self._first_history()
        except Leave as reason:
            self.reason = str(reason)
            self.leaves[self.reason] = self.leaves.get(self.reason, 0) + 1
            if kept is not None:
                self._put_back(kept)
            return False
        self._to_python(t)
        self.fresh = True
        return True

    def rates_onward_here(self, t, finder, accuracy, share):
        """``SequenceSwitches._rates_onward`` by ``finder`` at the point that the network holds, on the buffers."""
        lane = self.lane
        if not self.chains or lane.compiled.rows != len(lane.unknown_slots) or not self._load(False):
            raise Leave("the point needs Python")
        found = self._rates_onward(t, accuracy, share, finder)
        if found is None:
            return None
        known, start = dict(lane.rates.known), 0
        for key, _, slot in self.chains:
            part = found[0][start:start + slot.size]
            known[key] = part.reshape(np.shape(known[key])).copy() if np.shape(known[key]) else float(part[0])
            start += slot.size
        return known, *found

    def initialize_rates(self, t, rtol):
        """``Transient._initialize_rates``: the rates at the start, a fixed point of probe and consistency, or
        worked out from the model where a quantity moves with them.

        True when the network and its derivatives hold the result.
        """
        from fullflow.Solvers import rates as module

        lane = self.lane
        compiled, context = lane.compiled, lane.rates
        values = compiled.buffers["values"]
        if context is None or not context.nodes:
            return True
        if not self.begun:
            # The code was made again since the start was made consistent: its steps begin here.
            self.begin()
        kept = None
        self.let_go = None
        try:
            if not self._load(False):
                return False
            kept = self._keep()
            self.synced = None
            context.allow_unknown = self.nested = False
            known = self._probe(t, rtol)
            keys = context.ordered(known)
            shapes = [np.shape(known[key]) for key in keys]

            def flatten(rates):
                return np.concatenate([np.ravel(np.asarray(rates[key], dtype=float)) for key in keys]
                                      or [np.zeros(0)])

            def unflatten(vector):
                rates, start = {}, 0
                for key, shape in zip(keys, shapes):
                    size = int(np.prod(shape)) if shape else 1
                    part = vector[start:start + size]
                    rates[key] = float(part[0]) if not shape else part.reshape(shape).copy()
                    start += size
                return rates

            # The unknowns as the start was given, before it was made consistent.
            given = getattr(lane.solver, "_given_start", {})
            start = np.array([given.get(id(state), value) for state, value
                              in zip(compiled.unknowns, values[lane.unknown_slots])], dtype=float)

            def resolve():
                # The same point with these rates: its history starts again there. What the
                # integrated States keep is what they are at the given start with these rates.
                found = values[lane.unknown_slots].copy()
                self._context(0.0, True)
                values[lane.clock_slot.offset] = t
                if not compiled.call_entry(lane.commands):
                    raise Leave("commands need Python")
                if compiled.residual(start) is None:
                    raise Leave("an evaluation of the start needs Python")
                references = self._references()
                values[lane.unknown_slots] = found
                self._settle(t, rtol, references, again=True)
                self._first_history()

            # As ``rates.initialize``: an equation that reads no rate leaves the point where it is,
            # but what is worked out from a rate there may still change, and the probe starts from it.
            r = flatten(known)
            image = r
            residuals, images = [], []
            previous_norm = math.inf
            final = None
            for _ in range(module._PROBE_ITERATIONS if keys else 0):
                self._set_known(unflatten(r))
                point = values.copy()
                resolve()
                moved = self._reads_new_rates()
                self.nested = self.nested or moved
                if np.array_equal(point, values) and not moved:
                    final = unflatten(image)
                    break
                known = self._probe(t, rtol)
                g = image = flatten(known)
                if not np.all(np.isfinite(g)):
                    raise Leave("a rate probe gave a derivative that is not finite")
                f = g - r
                scale = np.maximum(np.maximum(np.abs(g), np.abs(r)), 1.0)
                norm = float(np.max(np.abs(f) / scale, initial=0.0))
                if len(residuals) == 1:
                    context.closing(residuals[0], f, g, context.floors(keys, shapes, self._sizes()), t, shapes)
                if norm <= module._RATE_TOLERANCE:
                    final = known
                    break
                if norm <= module._RATE_NOISE and norm > 0.5 * previous_norm:
                    self._set_known(unflatten(g))
                    resolve()
                    final = unflatten(g)
                    break
                previous_norm = norm
                residuals.append(f)
                images.append(g)
                if len(residuals) > 1:
                    df = np.column_stack([residuals[j + 1] - residuals[j] for j in range(len(residuals) - 1)])
                    dg = np.column_stack([images[j + 1] - images[j] for j in range(len(images) - 1)])
                    gamma = np.linalg.lstsq(df, f, rcond=None)[0]
                    r = g - dg @ gamma
                    if not np.all(np.isfinite(r)):
                        r = g
                else:
                    r = g
                del residuals[:-module._MIXING_DEPTH], images[:-module._MIXING_DEPTH]
            else:
                if keys:
                    raise Leave("rates did not converge between consistency and probe")
                final = {}
            self._set_known(final)
            context.deep = self.nested
            if self.nested:
                self.onward, self.accuracy = onward.Onward(), None
                if self._onward(t, rtol, (), None, resolve):
                    final = {key: float(values[slot.offset]) if not np.shape(final[key]) else
                             values[slot.offset:slot.offset + slot.size].reshape(np.shape(final[key])).copy()
                             for key, _, slot in self.chains}
        except Leave as reason:
            if kept is not None:
                self._put_back(kept)
            if kept is not None and self.let_go is not None and not self.firm:
                # As ``Transient._initialize_rates``: no step leaves the start with those unknowns let go.
                self.kept, self.keeps, self.firm = self.let_go, True, True
                try:
                    return self.initialize_rates(t, rtol)
                finally:
                    self.firm = False
            self.reason = str(reason)
            self.leaves[self.reason] = self.leaves.get(self.reason, 0) + 1
            context.allow_unknown = True
            return False
        self._to_python(t)
        context.known = dict(final)
        context.hold = {}
        context.trial = False
        return True

    # ---- Sensor conditions -------------------------------------------------------------
    def _sensors(self, t):
        """``_check_sensor_conditions`` at the buffers' point; the events, usually none."""
        lane = self.lane
        compiled, network = lane.compiled, lane.network
        if self.sensing is None:
            return []
        saved = self._save()
        if compiled.call_entry(self.sensing):
            return []
        # A condition was crossed: Python makes the event, from the values of this point.
        self._restore(saved)
        if not self.synced:
            self.synced = (float(network.time.value), lane.rates.trial if lane.rates is not None else None,
                           len(network.sensor_event_list),
                           [(item, {name: getattr(item, name) for name in field_names(item)})
                            for item in self.conditions + self._entries()])
        compiled.layout.scatter(compiled.buffers)
        network.time.value = t
        if lane.rates is not None:
            lane.rates.trial = False
        events = network._check_sensor_conditions(t)
        compiled.layout.gather_slots(compiled.buffers, self.event_slots)
        return events

    def _event_places(self):
        """Where the buffers hold what a Sensor event changes; see ``event_slots``."""
        if self.event_places is None:
            from fullflow.System.Components.Sensor import SensorCondition

            self.event_places = np.array([place for slot in self.event_slots
                                          for place in range(slot.offset, slot.offset + slot.size)], dtype=np.intp)
            # Which of them are the readings that the Sensors last looked at.
            at, readings = 0, []
            for slot in self.event_slots:
                if slot.name == "previous_reading" and isinstance(slot.owner, SensorCondition):
                    readings.extend(range(at, at + slot.size))
                at += slot.size
            self.reading_places = np.array(readings, dtype=np.intp)
        return self.event_places

    def _look(self, t, rtol, unlooked, left):
        """``SequenceSwitches._look`` on the buffers, after a Sensor was crossed at the end of a step:
        (the events, whether they are of another point than the step left).

        ``unlooked`` is what the Sensors remembered before they looked, and ``left`` the events of
        that look. The buffers end as the step left them, but for what the Sensors remember now,
        and so does everything that the solves of a point leave behind.
        """
        lane = self.lane
        compiled, network, context, consistency = lane.compiled, lane.network, lane.rates, lane.switches.consistency
        buffers = compiled.buffers
        values = buffers["values"]
        places = self._event_places()
        as_left = values[places].copy()
        after = [(item, {name: getattr(item, name) for name in kept}) for item, kept in self.synced[3]]
        # As if they had not looked yet: what the event changed in Python, and what the buffers hold of it.
        del network.sensor_event_list[self.synced[2]:]
        for item, fields in self.synced[3]:
            for name, value in fields.items():
                setattr(item, name, value)
        values[places] = unlooked
        saved = {name: array.copy() for name, array in buffers.items() if name != "plan"}
        names = ("kept", "keeps", "settled", "shown", "why", "counts", "let_go", "firm", "nested", "probed",
                 "probe_weights", "left", "peak")
        held = {name: getattr(self, name, None) for name in names}
        models = dict(self.mode_models), dict(self.probe_models)
        asking, missed = dict(self.asking), list(self.missed)
        learned = copy.deepcopy(self.onward.__dict__)
        measured = context.deep, context.feedback, consistency.max_residual, consistency.max_scaled_residual
        references = self._references()
        self._settle(t, rtol, references)
        self._rates(t, rtol, references)
        events = self._sensors(t)
        remembered = values[places].copy()
        for name, array in saved.items():
            buffers[name][:] = array
        looked = readings_moved(zip(as_left[self.reading_places], remembered[self.reading_places]))
        if not looked:
            # The rates of the model leave what the Sensors read as the step left it: that is what
            # they looked at, to the last digit.
            events, remembered = left, as_left
            del network.sensor_event_list[self.synced[2]:]
            network.sensor_event_list.extend(left)
            for item, kept in after:
                for name, value in kept.items():
                    setattr(item, name, value)
        values[places] = remembered
        for name, value in held.items():
            setattr(self, name, value)
        self.mode_models, self.probe_models = models
        self.asking.clear()
        self.asking.update(asking)
        self.missed[:] = missed
        self.onward.__dict__.clear()
        self.onward.__dict__.update(learned)
        context.deep, context.feedback, consistency.max_residual, consistency.max_scaled_residual = measured
        return events, looked

    def _entries(self):
        return [entry for component in self.lane.cache.component_list
                for name in ("_command_entries", "_abort_entries") for entry in getattr(component, name, ())]

    def _unsync(self):
        """Python as it was before a Sensor event of a step that is put back."""
        lane = self.lane
        time_value, trial, count, items = self.synced
        lane.network.time.value = time_value
        if lane.rates is not None:
            lane.rates.trial = trial
        del lane.network.sensor_event_list[count:]
        for item, fields in items:
            for name, value in fields.items():
                setattr(item, name, value)
        lane.compiled.layout.scatter(lane.compiled.buffers)
        lane.switches._refresh_commands(lane.cache)
        self.synced = None

    # ---- Samples -----------------------------------------------------------------------
    def python_laws(self):
        """{sampled Sequence: why its samples need Python}; empty where every law leaves the model alone.

        A law may give an attribute of a component, a State or a name of a module
        another value. The code would go on with what was there before, so Python
        takes the step of each such sample, and the code is asked afterwards
        whether it still fits. Each law is read once for each solve, and again
        after Python called one; see ``Engine.laws``. ``laws_now`` holds what this
        gave when the run of steps began: nothing between two of its steps can
        change it.
        """
        lane = self.lane
        compiled = lane.compiled
        looked = lane.cache.__dict__.get("_laws_looked", 0)
        found = self._python_laws
        if found is not None and found[0] == looked and found[1] is compiled:
            for sequence, law in found[2]:
                # A law that is an object is another object after a step that was not kept.
                if sequence._read(sequence.function) is not law:
                    break
            else:
                return found[3]
        from fullflow.Engine import laws

        held = [(sequence, sequence._read(sequence.function)) for sequence in lane.sampled]
        reasons = {}
        for sequence, law in held:
            why = laws.changes(law, compiled.reads)
            if why is not None:
                reasons[sequence] = f"the law of {sequence.name} runs in Python: {why}"
        self._python_laws = (looked, compiled, held, reasons)
        return reasons

    def _samples(self, t, due):
        """``_prepare_sample`` and ``_accept_sample`` for the Sequences due at the buffers' point."""
        lane = self.lane
        compiled = lane.compiled
        values = compiled.buffers["values"]
        if self.laws_now:
            for sequence in due:
                if sequence in self.laws_now:
                    raise Leave(self.laws_now[sequence])
        if not compiled.call_entry(self.sampling):
            raise Leave("sampled inputs need Python")
        prepared = []
        for sequence in due:
            slot = self.sample_slots[lane.sampled.index(sequence)]
            measured = values[slot.offset:slot.offset + slot.size].tolist()
            try:
                prepared.append((sequence, sequence._index_after(measured), sequence._sample_from_inputs(t, measured)))
            except Exception as error:
                raise Leave(f"a sampled function raised {type(error).__name__}") from None
        for sequence, index, (command, memory) in prepared:
            sequence._sample_command = command
            sequence._sample_memory = memory
            sequence._sample_index = index
            values[self.held_slots[lane.sampled.index(sequence)]] = command

    # ---- Switches ----------------------------------------------------------------------
    def _commit_switches(self, requested):
        """``_accept_event`` for each requested command; (sequence, old command, new command) of each."""
        lane = self.lane
        values = lane.compiled.buffers["values"]
        previous = []
        # The matrix in use belongs to the commands that end here.
        self._keep_model("step")
        for sequence, value in requested:
            previous.append((sequence, float(sequence._event_command), value))
            sequence._event_command = float(value)
            values[self.command_slots[lane.events.index(sequence)]] = float(value)
        return previous

    def _switch(self, requested, event_time, evaluation_time, rtol, references):
        """``_accept_switches``: commit the commands and reconcile at one instant."""
        previous = self._commit_switches(requested)
        self._settle(event_time, rtol, references)
        self._rates(event_time, rtol, references, [sequence for sequence, _ in requested])
        # The steps that follow start with the matrix of the last step under these commands.
        self._recall_model("step")
        self.lane.switches._record_switches(previous, event_time, evaluation_time)

    def _boundary(self, saved, t_start, probe_time, rtol):
        """``_apply_boundary_switches``: a command change at frozen plant States; whether there was one."""
        lane = self.lane
        compiled, switches = lane.compiled, lane.switches
        values = compiled.buffers["values"]
        self._restore(saved)
        self._forget()
        references = self._references()
        self._context(0.0, True)
        values[lane.clock_slot.offset] = probe_time
        if not compiled.call_entry(lane.commands):
            raise Leave("commands need Python")
        # The components at the accepted unknowns and the probe time.
        if compiled.residual(values[lane.unknown_slots]) is None:
            raise Leave("a boundary check needs Python")
        requested = switches._requests_from(probe_time, self._guards())
        if not requested:
            self._restore(saved)
            return False
        self._switch(requested, t_start, probe_time, rtol, references)
        values[lane.clock_slot.offset] = t_start
        return True

    def _at_start(self, t_start, x0, report):
        """``_after_start_switch``: the step begins at a switch, and takes no time.

        The point after the switch is kept at the same time as the one before it, as the
        general solver keeps it, and the step is taken from there next.
        """
        if self.control is not None:
            # A trial step that is put back leaves the run nothing to say about its accuracy.
            self.control.set_report(report)
        pending = self.lane.switches._requests_from(t_start, self._guards())
        return t_start, 0.0, x0, True, pending

    def _ordinary_attempt(self, saved, t_start, t_new, dt, rtol, x0):
        """``_attempt`` from ``saved``, which starts where the point goes from a sample at ``t_start``."""
        guess = self.onward.reached(t_start, x0, dt) if self.accuracy is None else None
        if self._attempt(t_new, dt, rtol, guess):
            return
        if guess is not None:
            self._restore(saved)
            if self._attempt(t_new, dt, rtol):
                return
        if self.accuracy is None:
            # The last steps may point past where the model turns: from the point itself.
            self._restore(saved)
            if self._attempt(t_new, dt, rtol, x0):
                return
        raise Leave("the step did not converge: " + self.why)

    def _event_step(self, t_start, t_new, dt, rtol):
        """``_run_event_step``: (step time, step size, x0, whether a switch was located, pending switches)."""
        lane = self.lane
        compiled, switches = lane.compiled, lane.switches
        values = compiled.buffers["values"]
        saved = self._save()
        start_report = self.control.report() if self.control is not None else None
        start_peaks = self.control.peaks if self.control is not None else None
        x0 = values[lane.unknown_slots].copy()
        if not lane.events:
            self._ordinary_attempt(saved, t_start, t_new, dt, rtol, x0)
            return t_new, dt, x0, False, ()
        start_guards = self._guards(True)
        # An already-due switch is a zero-time mode change, not a transient step.
        if switches._requests_from(t_start, start_guards):
            if not self._boundary(saved, t_start, t_start, rtol):
                raise Leave("a command changed during the boundary check")
            return self._at_start(t_start, x0, start_report)
        self._ordinary_attempt(saved, t_start, t_new, dt, rtol, x0)
        end_guards = self._guards()
        if not switches._requests_from(t_new, end_guards):
            return t_new, dt, x0, False, ()
        end_x = values[lane.unknown_slots].copy()
        # The point that showed the switch is kept, so that the step to it is not solved again.
        # Steps of a chosen accuracy are not even taken the same way twice: solving to it again
        # may stop just short of it.
        high_point = self._save()
        # A trial step that is put back leaves the run nothing to say about its accuracy. What each trial
        # begins with, and the end of the shortest one so far; see ``Control.learned``.
        control = self.control
        learned = control.learned(start_report, start_peaks) if control is not None else None
        shortest_trial = math.inf
        high_report = control.report() if control is not None else None
        # The sizes of the way to the point that is kept, and of no trial that went further.
        high_peaks = control.peaks if control is not None else None
        self._restore(saved)
        self._forget()
        low_x, high_x = x0, end_x
        tolerance = max(1e-10, abs(dt) * 1e-6)
        resolution = switches._time_resolution(t_start, t_new)
        # Probe the right limit at the frozen accepted plant state first.
        boundary_time = min(t_new, t_start + resolution)
        if boundary_time > t_start and self._boundary(saved, t_start, boundary_time, rtol):
            if control is not None:
                control.peaks = start_peaks
            return self._at_start(t_start, x0, start_report)
        # ``_run_event_step``: no step shorter than ``least`` is taken to a switch or left after one.
        least = switches.shortest
        search = SwitchSearch(switches, t_start, t_new, start_guards, end_guards, tolerance, least, least,
                              control is not None)
        while (candidate := search.next()) is not None:
            low, high = search.low, search.high
            switches.probes += 1
            if control is not None:
                control.stages.again()
            fraction = (candidate - low) / (high - low)
            guess = low_x + fraction * (high_x - low_x)
            self._restore(saved)
            if control is not None:
                control.set_state(learned)
            if not self._attempt(candidate, candidate - t_start, rtol, guess):
                raise Leave("a trial step did not converge: " + self.why)
            if control is not None and candidate < shortest_trial:
                shortest_trial, learned = candidate, control.learned(start_report, start_peaks)
            guards = self._guards()
            candidate_x = values[lane.unknown_slots].copy()
            asks = bool(switches._requests_from(candidate, guards))
            search.found(candidate, guards, asks)
            if asks:
                high_x = candidate_x
                high_point = self._save()
                high_report = control.report() if control is not None else None
                high_peaks = control.peaks if control is not None else None
            else:
                low_x = candidate_x
            self._forget()
        high = search.high
        if control is not None:
            control.peaks = start_peaks
        if high - t_start <= resolution and self._boundary(saved, t_start, high, rtol):
            return self._at_start(t_start, x0, start_report)
        self._forget()
        self._restore(high_point)
        if control is not None:
            control.set_report(high_report)
            control.peaks = high_peaks
        requested = switches._requests_from(high, self._guards())
        if not requested:
            raise Leave("could not reproduce a switch")
        return high, high - t_start, x0, True, requested

    # ---- Steps of a chosen accuracy ------------------------------------------------------
    # ``accurate.Control`` chooses the steps and combines their rows. What follows is its
    # route on the compiled buffers: substeps are single attempts that are accepted there.
    def prepare_accuracy(self):
        """Compile what only steps of a chosen accuracy use; the reason when the network cannot take them.

        The buffers may move: call before loading.
        """
        from fullflow.Engine.compiler import drivers

        if self.__dict__.get("substep") is not None:
            return None
        lane = self.lane
        compiled = lane.compiled
        layout = compiled.layout
        clock, context = lane.network.time, lane.rates
        # A Sequence function that acts on the last accepted values of its inputs is a controller
        # that acts once for each step. Here it acts once for each time results are kept at, and
        # its command is held in between, as a Sequence that holds its command through a step does.
        acting = [sequence for sequence in each_number(lane.sequences)
                  if getattr(sequence, "_function_sequence", False) and sequence._has_primary_sequence
                  and not (sequence._event_enabled or sequence._continuous_feedback
                           or sequence._sample_enabled or sequence._step_held)
                  and any(type(item) is State or getattr(item, "_fullflow_state_array", False)
                          for item in sequence._input_list)]
        slots = [layout.find(sequence, "_step_held") for sequence in acting]
        if any(slot is None or slot.buffer != "values" for slot in slots):
            return "a Sequence acts on accepted values in a way the compiled code does not hold"
        self.acting = np.array([slot.offset for slot in slots], dtype=np.intp)
        # A substep shifts histories and rates, as an accepted step does, and nothing else.
        self.substep = compiled.entry(drivers.accept_step, [
            clock, (), lane.shifted, context, lane.nodes, (), (), (), lane.recorder])
        self.contexts.append(compiled.entry_contexts[-1])
        # The time results are kept at: commands held through a step take their new values.
        self.outputs = compiled.entry(drivers.accept_step, [
            clock, (), (), context, (), lane.sequences, (), (), lane.recorder])
        self.contexts.append(compiled.entry_contexts[-1])
        # The start of a run: the acting Sequences give their first command.
        self.first_commands = compiled.entry(drivers.accept_step, [
            clock, (), (), context, (), tuple(acting), (), (), lane.recorder]) if acting else None
        if acting:
            self.contexts.append(compiled.entry_contexts[-1])
        smooth = np.zeros(layout.sizes["values"], dtype=bool)
        for key in layout.written:
            slot = layout.slots.get(key)
            if slot is not None and slot.buffer == "values" and slot.kind == "f":
                smooth[slot.offset:slot.offset + slot.size] = True
        # What is integrated is the answer of a step, whichever code gives it: the combined
        # answer is made consistent with it.
        for slot in self.reference_slots:
            if slot is not None and slot.kind == "f":
                smooth[slot.offset:slot.offset + slot.size] = True
        # Whole numbers, flags and what is remembered are not combined: they keep the finest answer.
        self.smooth_slots = smooth
        # The error is judged on the unknowns. Rates that derivatives report jump where a
        # quantity has a kink, and no step is small enough for a jump.
        self.judged = np.asarray(lane.unknown_slots, dtype=np.intp)
        # Steps by stages: where the integrated States are, and which rows are theirs.
        self.stored_slots = np.array([slot.offset for slot in self.reference_slots if slot is not None], dtype=np.intp)
        self.integrated_rows = np.zeros(compiled.rows, dtype=bool)
        self.integrated_rows[[row for row, slot in enumerate(self.reference_slots) if slot is not None]] = True
        self.no_stages = self._no_stages()
        # Steps by stages in compiled code, between two results; see ``stepping.staged``.
        self.stager = None
        self.stager_reason = self._stager_reason()
        outputs = self.outputs
        if self.stager_reason is None and lane.events and not getattr(compiled, "ready", False):
            self.stager_reason = "made code does not look for switches in steps by stages"
        if self.stager_reason is None and lane.events:
            # Each result is looked at for a switch, as ``_event_step`` does, before it is kept.
            from fullflow.Engine.compiler.layout import CompileFailure
            from fullflow.Engine.ready.lane import holds_then

            try:
                outputs = compiled.entry(holds_then, [lane.events, self.outputs])
            except (CompileFailure, NotImplementedError):
                self.stager_reason = "compiled code cannot look for switches in steps by stages"
        if self.stager_reason is None:
            # ``accept`` is not called by the steps by stages: there it holds the laws of the sampled controllers.
            callees = dict(lane.step_callees, outputs=outputs, record=self.record, formula=self.formula_entry,
                           restart=self.restart, accept=self.stage_laws() if lane.sampled else None,
                           sensing=self.sensing, probe=self.probe_entry)
            if self._search_ready():
                # Where they locate switches themselves: the guard inputs, what the Sequences ask for, where
                # between two points a switch comes, and the result kept without a look for a switch.
                callees.update(inputs=lane.inputs, asks=self.__dict__.get("_asks"), instant=lane.instant,
                               kept=self.outputs)
            self.stager = compiled.step_code("staged", callees, lane.step_given)
        return None

    def _takes_switches(self):
        """Whether the steps by stages take the switches they locate: where no rates are worked out again after
        them (``_rates``), and what is solved to make the point consistent starts from the matrix of the commands
        in force, as in ``_settle_rows``."""
        lane = self.lane
        return (lane.settler is None or (SETTLE_SWITCHES and lane.plan.settle_modes > 0)) and self.rates_free()

    def _settle_entries(self):
        """The matrices of the consistency solve that ``mode_models`` keeps, by the commands they were made under;
        None where compiled code cannot hold them all."""
        lane = self.lane
        found = [(key[0], kept) for key, kept in self.mode_models.items()
                 if len(key) == 3 and key[1] == "settle" and key[2] == ()]
        if len(found) > lane.plan.settle_modes or any(
                any(value is not None and not isinstance(value, (int, float)) for value in key[0] + key[1])
                for key, _ in found):
            return None
        return found

    def _forget_settles(self):
        """The matrices of the consistency solve that ``mode_models`` keeps, forgotten as a new run forgets them."""
        for key in [key for key in self.mode_models if len(key) == 3 and key[1] in ("settle", "last settle")]:
            del self.mode_models[key]

    def works_out_rates(self):
        """Whether compiled steps by stages can work out the rates after a sample; see ``onward``."""
        return False

    def _stage_onward(self, back=False):
        """What compiled steps by stages need for that, before they run, and ``back`` after."""

    def reads_rates(self):
        """Whether the model reads rates, which may be worked out again after a switch; known before a run begins."""
        context = self.lane.rates
        return context is not None and bool(context.nodes)

    def rates_free(self):
        """Whether no rates are worked out again after a switch; see ``_rates``."""
        context = self.lane.rates
        return context is None or not context.nodes or not context.solving or context.allow_unknown

    def _settle_modes(self, back=False):
        """Tell compiled code the matrices of the consistency solve that ``mode_models`` keeps for each set of
        commands, or ``back``: take those it holds. False where they are more than it holds."""
        from . import stepping as s

        lane = self.lane
        plan = lane.plan
        width, events, sampled = plan.mode_width, len(lane.events), len(lane.sampled)
        both = events + sampled
        table = lane.get("s_modes")
        g = lane.get("stage")
        if back:
            if g[s.G_FORGOT]:
                self._forget_settles()
            for row in range(int(g[s.G_MODES])):
                part = table[row * width:(row + 1) * width]
                key = ((tuple(float(value) for value in part[:events]),
                        tuple(None if value != value else float(value) for value in part[events:both])), "settle", ())
                self._keep_matrix(key, self._settle_unflat(part[both:]))
            return True
        found = self._settle_entries()
        if found is None:
            return False
        for row, ((commands, held), kept) in enumerate(found):
            self._restore_arrays(kept)
            table[row * width:row * width + events] = commands
            table[row * width + events:row * width + both] = [math.nan if value is None else value for value in held]
            table[row * width + both:(row + 1) * width] = self._settle_flat()
        lane.put("s_modes", table)
        g[s.G_MODES] = len(found)
        lane.put("stage", g)
        return True

    def _stage_switches(self, rows):
        """What compiled code did at the switches it took in the results ``rows``, as ``step`` does it."""
        from . import stepping as s

        lane = self.lane
        g = lane.get("stage")
        count = int(g[s.G_SWITCHES])
        if not count:
            return
        switches = lane.switches
        table = lane.get("s_switches")[:count * s.SWITCH_ROW].reshape(count, s.SWITCH_ROW)
        times = rows[:, 0]
        last = float(times[-1])
        before = None
        start = 0
        while start < count:
            # One pass of commands at one instant: those committed together.
            stop = start + 1
            while stop < count and table[stop, 0] == table[start, 0] and table[stop, 6] == table[start, 6]:
                stop += 1
            time = float(table[start, 0])
            if not table[start, 6]:
                # The first at this instant: the result it was taken in, and the commands before it.
                held = [(sequence, {"_event_command": sequence._event_command}) for sequence in lane.events]
                self.switch_at.append((int(np.searchsorted(times, time)), held))
                if time == last:
                    before = held
            # ``_commit_switches``: the matrix in use belongs to the commands that end here.
            self._keep_model("step")
            previous = []
            for row in table[start:stop]:
                sequence = lane.events[int(row[1])]
                previous.append((sequence, float(sequence._event_command), float(row[3])))
                sequence._event_command = float(row[3])
            switches._record_switches(previous, time, time)
            start = stop
        # A switch in the last result: the run ends there where a full history keeps its point.
        self.changed = before is not None
        self.before = before or []
        if self.changed:
            # ``reset_prediction``: the next step looks ahead from where it begins.
            switches.reset_prediction()

    def _search_ready(self):
        """Whether the steps by stages can locate the switches of this network themselves; see ``stepping.staged``."""
        lane = self.lane
        self.search = False
        if not lane.events or not getattr(lane.plan, "has_search", False) or self.__dict__.get("_asks") is None:
            return False
        if lane.instant is None:
            from fullflow.Engine.compiler import drivers
            from fullflow.Engine.compiler.layout import CompileFailure
            from fullflow.Engine.runtime import building

            lane.instant_tried = True
            try:
                # Ctrl-C is held back until the end of the build: what it makes is kept before that.
                with building():
                    instant = lane.compiled.entry(drivers.predict_instant, [lane.events, lane.memory])
                    lane.instant_context = lane.compiled.entry_contexts[-1]
                    lane.instant = instant
            except CompileFailure:
                lane.instant = None
                return False
        self.search = True
        return True

    def _stager_reason(self):
        """Why compiled code takes no steps by stages of this network, or None where it does."""
        lane = self.lane
        if not STAGED:
            return "compiled steps by stages are turned off"
        plan = lane.__dict__.get("plan")
        if self._stage_colors is not None and (plan is None or not plan.stage_colored):
            return "its stage matrices are sparse"
        if plan is None or len(self.rate_slots) != plan.extra or not np.array_equal(self.rate_slots, plan.rate_slots):
            return "the rates it reads are not where the code reads them"
        if self.restart is not None and not plan.extra:
            return "rates are worked out that no step by stages reads"
        if lane.sensors and self.sensing is None:
            return "it has Sensors"
        if lane.events and (lane.predict is None or lane.inputs is None
                            or lane.compiled.layout.find(lane.memory, "time") is None):
            return "its switches are not foreseen in compiled code"
        if self.record is None or "step_given" not in lane.__dict__:
            return "no compiled step loop"
        if self.references_slot is not None and plan.references_slot < 0:
            return "the references are not where the code reads them"
        if lane.settler is None and not lane.settle_trivial:
            return "no compiled consistency solve"
        if self.chains and lane.settler is not None and len(lane.settle_pairs) and (
                plan.ask_count != len(self.ask_places()[0]) or not np.array_equal(plan.ask_rates, self.rate_places[0])):
            # ``_asked`` finds which unknowns keep their values in a consistency solve, from the rates; compiled
            # code asks the same and leaves the result to Python where one does.
            return "a consistency solve keeps values that rates say"
        return None

    # ---- Steps by stages in compiled code ----------------------------------------------
    def _stage_ready(self, t):
        """Whether compiled code can take the next results of this run by stages, from ``t``."""
        control, lane = self.control, self.lane
        if self.stager is None or control is None or control.rest:
            return False
        if self.by_stages() is not None or self.keeps:
            return False
        if self.laws_now or lane.network._next_sequence_abort_time(t) is not None:
            return False
        if lane.switches._pending_sensor_commands and self.sensing is None:
            # Commands that wait for a Sensor: compiled code looks at its conditions, and leaves a crossing to Python.
            return False
        if lane.events and not self._stage_guards(t):
            return False
        # Where a component reads the last accepted step, its equations must be known not to
        # change with it: ``Control._staged`` looks at that, and compiled code goes on from there.
        self.stage_reads = self.reads_last()
        if self.stage_reads and control.lagged is not False:
            return False
        # Whether the rates where steps start can be worked out from the model: ``Control._staged``
        # finds out once, and compiled code goes on from there.
        return control.plain is not None and control.plain[0] == (id(self), len(self.rate_slots))

    def stage_laws(self):
        """The entry that runs the laws of every sampled controller, for the steps by stages; None where they cannot."""
        if "_stage_laws" in self.__dict__:
            return self._stage_laws
        self._stage_laws, self._stage_laws_reason = None, None
        lane = self.lane
        if not getattr(lane.compiled, "ready", False):
            self._stage_laws_reason = "made code does not run sampled laws in steps by stages"
        elif self.reads_rates() and not self.works_out_rates():
            # ``_onward`` after a command changes: worked out again in Python.
            self._stage_laws_reason = "rates are worked out again after a sample"
        elif self.sampling is None or len(self.held_slots) != len(lane.sampled):
            self._stage_laws_reason = "a sampled controller that compiled code does not hold"
        else:
            from fullflow.Engine.compiler.layout import CompileFailure
            from fullflow.Engine.ready.lane import staged_laws

            try:
                self._stage_laws = lane.compiled.entry(staged_laws, [lane.sampled, lane.memory, self.sampling])
            except (CompileFailure, NotImplementedError) as reason:
                self._stage_laws_reason = f"a sampled law that compiled code does not run: {reason}"
        return self._stage_laws

    def _give_memory(self, index):
        """Put what sampled controller ``index`` remembers where its law reads it; False where the law cannot."""
        compiled = self.lane.compiled
        if compiled.law_keepers.get(index, index) != index:
            # It was put there with the first number of the command.
            return True
        start, count, shape = compiled.law_memories.get(index, (-1, 0, None))
        sequence = self.lane.sampled[index]
        if shape is None:
            return not sequence._sample_pass_memory
        found = memories.numbers(sequence._sample_memory, shape)
        if found is None:
            return False
        if count:
            self.lane.compiled.buffers["values"][start:start + count] = found
        return True

    def _taken_memory(self, index, before=False):
        """What the last sample of controller ``index`` left it to remember, or what it remembered ``before``."""
        compiled = self.lane.compiled
        start, count, shape = compiled.law_memories.get(compiled.law_keepers.get(index, index), (-1, 0, None))
        if shape is None:
            return None
        start += 2 * count if before else 0
        return memories.rebuilt(shape, self.lane.compiled.buffers["values"][start:start + count])

    def _stage_samples(self, back=False):
        """Tell compiled code where each sampled controller is, or ``back``: take what it did from there."""
        lane = self.lane
        samples = lane.get("s_samples")
        if not back:
            for index, sequence in enumerate(lane.sampled):
                origin = sequence._sample_origin
                samples[3 * index:3 * index + 3] = (math.nan if origin is None else origin,
                                                    sequence._sample_period or 0.0, sequence._sample_index)
            lane.put("s_samples", samples)
            return
        values = lane.compiled.buffers["values"]
        # Those that sampled are found first: the numbers of one command share their clock.
        moved = [(index, sequence, taken) for index, sequence in enumerate(lane.sampled)
                 if (taken := int(samples[3 * index + 2])) != sequence._sample_index]
        for index, sequence, taken in moved:
            # ``Switching._samples``: what the last sample gave is held.
            sequence._sample_command = float(values[self.held_slots[index][0]])
            sequence._sample_memory = self._taken_memory(index)
            sequence._sample_index = taken

    def _stage_guards(self, t):
        """Tell compiled code the guard inputs that ``limit_timestep`` foresees switches from; False where it cannot."""
        lane, switches = self.lane, self.lane.switches
        history = switches._guard_history
        if history is None:
            # Nothing to foresee from, as after a switch: as ``limit_timestep`` then does, the first
            # step is not shortened, and the guards where it begins are kept for the next one.
            try:
                history = (t, self._guards(True))
            except Leave:
                return False
        if any(sequence not in history[1] for sequence in lane.events):
            return False
        layout, values = lane.compiled.layout, lane.compiled.buffers["values"]
        values[layout.find(lane.memory, "time").offset] = history[0]
        for index, sequence in enumerate(lane.events):
            slot = layout.find(lane.memory, f"guards_{index}")
            if slot.size != len(history[1][sequence]):
                return False
            values[slot.offset:slot.offset + slot.size] = history[1][sequence]
        return True

    def _stage_give(self, rtol):
        """Tell compiled code what the steps by stages carry: the state of ``control`` and its stages."""
        from . import stepping as s

        lane, control = self.lane, self.control
        stages = control.stages
        n, e = len(lane.unknown_slots), len(self.rate_slots)
        total = n + e
        x = self.unknowns()
        # As ``Control.advance`` begins.
        if control.peaks is None or np.shape(control.peaks) != np.shape(x):
            control.peaks = np.abs(x)
        if control.tight is None:
            control.tight = max(min(rtol, 1.0e-3 * control.accuracy), 1.0e-13)
        g = np.zeros(s.G_COUNT)
        nan = math.nan
        g[s.G_PLAIN] = float(bool(control.plain[1]))
        # ``Control.advance``: where Python worked the rates out here, the steps begin with them.
        g[s.G_GIVEN] = math.nan if control.given is None else control.given
        # ``Control._staged`` where the steps do not go on from the last one: ``Exact.nested``, known once.
        exact = control.exact
        g[s.G_NESTED] = float(exact.shape != (n, e) or (exact.orders is not None and exact.orders[0] == 2))
        # ``_asked``: the look-ahead step of ``_probe``, and what ``carried.kept_values`` remembers.
        context = lane.rates
        g[s.G_ASK_SPAN] = (context.nominal_dt * self.probe_fraction
                           if context is not None and context.nominal_dt else 0.0)
        g[s.G_TOGETHER] = float(bool(self.asking.get("together", True)))
        g[s.G_SKIPPED] = float(self.asking.get("skipped", 0))
        # The worn matrices go along: a trial that looks for a switch may use them again.
        mass = stages.worn if stages.mass is None else stages.mass
        has_mass = (mass is not None and mass.shape == (total, total) and stages.rated is not None
                    and stages.rated.shape == (n, e) and stages.follows is not None)
        blocks = getattr(lane.plan, "stage_blocks", False)
        if blocks:
            # The entries of the pattern; a matrix with others is made again by compiled code.
            entries = self._stage_entries(mass, stages.slopes) if has_mass else None
            has_mass = entries is not None
            if has_mass:
                lane.put("s_blocks", entries)
                lane.put("s_follows", np.zeros(n))
        g[s.G_MASS if stages.worn is None else s.G_WORN] = float(has_mass)
        if has_mass and not blocks:
            lane.put("s_mass", mass)
            lane.put("s_slopes", stages.slopes)
            lane.put("s_follows", stages.follows.astype(float))
            if e:
                lane.put("s_rated", stages.rated)
                lane.put("s_sourced", stages.sourced)
        if e and stages.heights is not None and len(stages.heights) == e:
            g[s.G_HEIGHTS] = 1.0
            lane.put("s_heights", stages.heights)
        other = stages.whole if total <= _FEW else stages.pair
        if blocks:
            # Factored again in compiled code, in its blocks.
            g[s.G_FACTORED] = nan
        elif stages.real is not None and stages.factored is not None and other is not None:
            g[s.G_FACTORED] = stages.factored
            lane.put("s_real", np.asarray(stages.real[0]).T)
            lane.put("s_real_piv", stages.real[1])
            lane.put("s_big", np.asarray(other[0]).T)
            lane.put("s_big_piv", other[1])
        else:
            g[s.G_FACTORED] = nan
        g[s.G_FRESH] = float(bool(stages.fresh))
        g[s.G_CONTRACTION] = nan if stages.contraction is None else stages.contraction
        g[s.G_OPENING] = nan if stages.opening is None else stages.opening
        g[s.G_ARRIVED] = nan if stages.arrived is None else stages.arrived
        begun = stages.begun
        if begun is not None and np.shape(begun[1]) == (total,):
            g[s.G_BEGUN], g[s.G_EVALUATED] = begun[0], float(bool(begun[4]))
            lane.put("s_begun_values", begun[1])
            lane.put("s_begun_rows", begun[2])
            if len(begun[3]):
                lane.put("s_begun_amounts", begun[3])
            if begun[5] is not None and len(begun[5]):
                lane.put("s_begun_stored", begun[5])
            if begun[6] is not None and len(begun[6]):
                lane.put("s_begun_sources", begun[6])
        else:
            g[s.G_BEGUN] = nan
        last = stages.last
        if last is not None and np.shape(last[1]) == (total,) and np.shape(last[3]) == (3, total):
            g[s.G_LAST], g[s.G_LAST_SIZE] = last[0], last[2]
            lane.put("s_last_values", last[1])
            lane.put("s_last_stages", last[3])
        else:
            g[s.G_LAST] = nan
        g[s.G_STRIDE] = nan if control.stride is None else control.stride
        g[s.G_BEFORE_ERROR], g[s.G_BEFORE_SIZE] = (nan, nan) if control.before is None else control.before
        g[s.G_LID0], g[s.G_LID1], g[s.G_LID2] = (nan, nan, nan) if control.lid is None else control.lid
        g[s.G_ACCURACY] = control.accuracy
        g[s.G_LEAST] = self.least()
        g[s.G_READS] = float(self.stage_reads)
        if self.search:
            switches = lane.switches
            g[s.G_SEARCH] = float(SEARCH if SEARCH < 2 or self._takes_switches() else 1)
            # ``limit_timestep`` foresees nothing where no guards were kept before (``reset_prediction``):
            # the first result only keeps them, as Python's step does.
            g[s.G_NO_HISTORY] = float(switches._guard_history is None)
            g[s.G_FLOOR] = float(lane.settings.retry_floor)
            g[s.G_FOUND] = nan
            g[s.G_EVENTS_IN] = float(self.events_in_interval)
            limits = np.full(2 * len(lane.events), nan)
            for index, sequence in enumerate(lane.events):
                limit = switches._right_limits.get(sequence)
                if limit is not None:
                    limits[2 * index:2 * index + 2] = limit
            lane.put("s_limits", limits)
        lane.put("s_peaks", control.peaks)
        if lane.settler is not None:
            if not self.settle_ready:
                lane.put("settle_lower", [float(state.lower_bound) for state in lane.settle_variables])
                lane.put("settle_upper", [float(state.upper_bound) for state in lane.settle_variables])
                lane.put("settle_mask", lane.settle_mask)
                self.settle_ready = True
            if not lane.plan.settle_modes and self._recall_settle((self._mode(), "settle", ())):
                lane.put("settle_keep", self._settle_flat())
                g[s.G_KEPT] = 1.0
        lane.put("stage", g)
        if lane.settler is not None and lane.plan.settle_modes:
            return self._settle_modes()
        return True

    def _stage_entries(self, mass, slopes):
        """The rows of ``s_blocks`` of the two matrices of ``Stages``, in the pattern, or None.

        None where a matrix has an entry outside the pattern, which the blocks have no room for.
        """
        from fullflow.Engine.scipy_parts import is_sparse
        from . import stepping as s

        plan = self.lane.plan
        rows, columns = plan.entry_rows, plan.entry_columns
        found = np.zeros((5, plan.stage_wide))
        for place, matrix in ((s.B_MASS, mass), (s.B_SLOPES, slopes)):
            if is_sparse(matrix):
                matrix = matrix.tocoo()
                # Entries are numbered by column, and by row in each column.
                keys = np.asarray(columns, dtype=np.int64) * plan.n + np.asarray(rows, dtype=np.int64)
                given = matrix.col.astype(np.int64) * plan.n + matrix.row.astype(np.int64)
                at = np.searchsorted(keys, given)
                inside = (at < len(keys)) & (keys[np.minimum(at, len(keys) - 1)] == given)
                if np.any(matrix.data[~inside] != 0.0):
                    return None
                np.add.at(found[place], at[inside], matrix.data[inside])
            else:
                matrix = np.asarray(matrix)
                taken = matrix[rows, columns]
                if np.count_nonzero(matrix) != np.count_nonzero(taken):
                    return None
                found[place, :len(taken)] = taken
        return found

    def _stage_matrices(self, entries, total):
        """``_stage_entries`` read back: dense matrices, or sparse ones above ``LARGEST`` unknowns as ``Stages`` makes them."""
        from fullflow.Engine.scipy_parts import sparse
        from . import stepping as s
        from .stages import LARGEST

        plan = self.lane.plan
        rows, columns = plan.entry_rows, plan.entry_columns
        count = len(rows)
        if total > LARGEST:
            found = []
            for place in (s.B_MASS, s.B_SLOPES):
                matrix = sparse.csc_matrix((entries[place, :count], (rows, columns)), shape=(total, total))
                matrix.eliminate_zeros()
                found.append(matrix)
            return tuple(found)
        mass, slopes = np.zeros((total, total)), np.zeros((total, total))
        mass[rows, columns] = entries[s.B_MASS, :count]
        slopes[rows, columns] = entries[s.B_SLOPES, :count]
        return mass, slopes

    def _settle_flat(self):
        """The matrices of the consistency solve as ``stepping._settle_keep`` lays them out."""
        lane = self.lane
        matrix, lu, raw = lane.get("settle_matrix"), lane.get("settle_lu"), lane.get("settle_raw")
        size = len(matrix)
        rows = np.concatenate([np.stack([matrix, lu, raw], axis=2).reshape(size, 3 * size),
                               np.stack([lane.get("settle_piv"), lane.get("settle_column"),
                                         lane.get("settle_scale")], axis=1)], axis=1)
        return np.concatenate([lane.get("settle_model"), rows.ravel()])

    def _settle_unflat(self, flat):
        """``_settle_flat`` read back, as ``_save_arrays`` keeps the arrays."""
        size = int(round((-3 + math.sqrt(9 + 12 * (len(flat) - 4))) / 6))
        rows = flat[4:].reshape(size, 3 * size + 3)
        both = rows[:, :3 * size].reshape(size, size, 3)
        return {"settle_model": flat[:4].copy(), "settle_matrix": both[:, :, 0].copy(), "settle_lu": both[:, :, 1].copy(),
                "settle_raw": both[:, :, 2].copy(), "settle_piv": rows[:, 3 * size].copy(),
                "settle_column": rows[:, 3 * size + 1].copy(), "settle_scale": rows[:, 3 * size + 2].copy()}

    def _stage_take(self):
        """What compiled code left of the state of ``control`` and its stages, after results it took."""
        from . import stepping as s

        lane, control = self.lane, self.control
        stages = control.stages
        n, e = len(lane.unknown_slots), len(self.rate_slots)
        total = n + e
        g = lane.get("stage")

        def number(place):
            value = float(g[place])
            return None if math.isnan(value) else value

        blocks = getattr(lane.plan, "stage_blocks", False)
        held = g[s.G_MASS] or g[s.G_WORN]
        stages.worn = None
        if held and blocks:
            stages.mass, stages.slopes = self._stage_matrices(lane.get("s_blocks"), total)
            stages.rated = np.zeros((n, 0))
            stages.sourced = np.zeros((0, 0))
            stages.follows = np.zeros(n, dtype=bool)
        elif held:
            stages.mass, stages.slopes = lane.get("s_mass"), lane.get("s_slopes")
            stages.rated = lane.get("s_rated")[:, :e].copy()
            stages.sourced = lane.get("s_sourced")[:e, :e].copy()
            stages.follows = lane.get("s_follows") != 0.0
        else:
            stages.mass = None
        if g[s.G_WORN]:
            stages.wear()
        if e and g[s.G_HEIGHTS]:
            stages.heights = lane.get("s_heights")[:e]
        factored = None if blocks else number(s.G_FACTORED)
        stages.real = stages.pair = stages.whole = None
        stages.factored = factored
        if factored is not None:
            stages.real = (np.asfortranarray(lane.get("s_real").T), lane.get("s_real_piv").astype(np.int32))
            other = (np.asfortranarray(lane.get("s_big").T), lane.get("s_big_piv").astype(np.int32))
            if total <= _FEW:
                stages.whole = other
            else:
                stages.pair = other
        stages.fresh = bool(g[s.G_FRESH])
        stages.contraction = number(s.G_CONTRACTION)
        stages.opening = number(s.G_OPENING)
        stages.arrived = number(s.G_ARRIVED)
        k = lane.plan.stored_count
        begun = number(s.G_BEGUN)
        evaluated = bool(g[s.G_EVALUATED])
        stages.begun = None if begun is None else (
            begun, lane.get("s_begun_values"), lane.get("s_begun_rows"), lane.get("s_begun_amounts")[:k], evaluated,
            lane.get("s_begun_stored")[:k] if evaluated else None,
            lane.get("s_begun_sources")[:e] if evaluated and e else None)
        last = number(s.G_LAST)
        stages.last = None if last is None else (last, lane.get("s_last_values"), float(g[s.G_LAST_SIZE]),
                                                 lane.get("s_last_stages"))
        control.stride = number(s.G_STRIDE)
        control.given = number(s.G_GIVEN)
        before = number(s.G_BEFORE_SIZE)
        control.before = None if before is None else (float(g[s.G_BEFORE_ERROR]), before)
        lid = number(s.G_LID0)
        control.lid = None if lid is None else [lid, int(g[s.G_LID1]), int(g[s.G_LID2])]
        control.peaks = lane.get("s_peaks")
        control.taken[0] += int(g[s.G_TAKEN])
        control.stuck = 0
        control.why = None
        control.brief = False
        work = lane.step.work_statistics
        work["implicit_step_calls"] += int(g[s.G_ATTEMPTS])
        work["residual_calls"] += int(g[s.G_EVALUATIONS])
        work["newton_jacobian_builds"] += int(g[s.G_MATRICES])
        if lane.plan.ask_count:
            self.asking["together"] = bool(g[s.G_TOGETHER])
            self.asking["skipped"] = int(g[s.G_SKIPPED])
        consistency = lane.switches.consistency
        consistency.reconciliation_residual_calls += int(g[s.G_SETTLES])
        solves = int(g[s.G_SOLVES])
        if solves:
            consistency.max_residual, consistency.max_scaled_residual = float(g[s.G_WORST]), float(g[s.G_ERROR])
            consistency.engine_solves += solves
            consistency.compiled_rows += solves
        if lane.settler is not None and lane.plan.settle_modes:
            self._settle_modes(back=True)
        else:
            if g[s.G_FORGOT]:
                self._forget_settles()
            if g[s.G_KEPT] == 2.0:
                self._restore_arrays(self._settle_unflat(lane.get("settle_keep")))
                self._keep_settle((self._mode(), "settle", ()))
        self.settled = True
        self.changed = False
        self.before = []
        self.why = None

    def staged_rows(self, t, t_final, nominal, rtol, breakpoints):
        """The results compiled code takes by stages from ``t``: their rows, None where it takes none.

        It stops before a result that it cannot take; ``self.stage_stop`` says why.
        """
        from . import stepping as s

        lane = self.lane
        compiled, switches, cache = lane.compiled, lane.switches, lane.cache
        if not self._stage_ready(t):
            return None
        if switches._command_version != cache.version:
            switches._refresh_commands(cache)
        self.lower, self.upper = lane.get("lower"), lane.get("upper")
        self.rtol = rtol
        inputs = lane.get("inputs")
        inputs[0], inputs[1], inputs[2], inputs[3], inputs[7] = t, t_final, nominal, rtol, switches.shortest
        lane.put("inputs", inputs)
        lane.put("s_stops", lane._stops(t, breakpoints, count=lane.plan.stage_stops, samples=False))
        tolerance = 1.0e-12 * max(1.0, abs(t))
        begins = sorted(float(begin) for _, begin in switches._starts if begin > t - tolerance)[:8]
        lane.put("starts", begins + [np.inf] * (8 - len(begins)))
        if lane.settler is not None and lane.plan.settle_modes and self._settle_entries() is None:
            # More sets of commands than compiled code holds the consistency matrices of: Python takes the steps.
            self.stage_stop = s.ENTRY
            return None
        if not self._stage_give(rtol):
            # More sets of commands than compiled code holds the consistency matrices of: Python takes the steps.
            self.stage_stop = s.ENTRY
            return None
        unfinished = self.unfinished
        if unfinished is not None and t >= unfinished - 1e-12 * max(1.0, abs(t)):
            unfinished = None
        g = lane.get("stage")
        g[s.G_UNFINISHED] = math.nan if unfinished is None else unfinished
        lane.put("stage", g)
        if lane.plan.sample_laws and not all([self._give_memory(index) for index in range(len(lane.sampled))]):
            # A law remembers something else than it was read for: Python calls it, and takes the steps.
            self.stage_stop = s.ENTRY
            return None
        if lane.sampled:
            begun = [(sequence._sample_command, sequence._sample_memory, sequence._sample_index)
                     for sequence in lane.sampled]
            self._stage_samples()
        names = self._MODEL + self._HISTORY + (self._SETTLE if lane.settler is not None else ())
        keep = self._save(), self._save_arrays(names)
        self._stage_onward()
        if not compiled.call_entry(self.stager):
            # The code stopped with an error: these results are as if they had not been tried, and Python takes them.
            self._restore(keep[0])
            self._restore_arrays(keep[1])
            self.stage_stop = s.ENTRY
            return None
        self._stage_onward(back=True)
        outputs = lane.get("outputs")
        count, self.stage_stop = int(outputs[0]), int(outputs[1])
        if self.search:
            # Where the code found a switch that Python then takes.
            found = float(lane.get("stage")[s.G_FOUND])
            self.stage_found = None if math.isnan(found) else found
            lane.switches.probes += int(lane.get("stage")[s.G_PROBES])
        if lane.events:
            # Where the next step begins, ``limit_timestep`` looks back at the start of the last result,
            # or only keeps the guards it begins with (``reset_prediction``).
            lane.switches._guard_history = (None if self.search and lane.get("stage")[s.G_NO_HISTORY]
                                            else lane._guard_memory())
        if lane.sampled:
            self._stage_samples(back=True)
        if not count:
            return None
        # As ``step`` leaves it: once the step a switch was found in is over, switches are counted anew.
        left = lane.get("stage")[s.G_UNFINISHED]
        self.unfinished = None if math.isnan(left) else float(left)
        if self.search:
            self.events_in_interval = int(lane.get("stage")[s.G_EVENTS_IN])
        if self.unfinished is None:
            self.events_in_interval = 0
        self._stage_take()
        slot = lane.work_slots["table"]
        width = slot.shape[1]
        arrays = compiled.buffers["work"]
        rows = arrays[slot.offset:slot.offset + count * width].reshape(count, width)[:, :lane.row_width].copy()
        self.switched, self.switch_at = [], []
        if self.search:
            self._stage_switches(rows)
        self._stage_segments(rows, begun if lane.sampled else ())
        return rows

    def _stage_segments(self, rows, begun):
        """What each step of ``rows`` was taken with outside the buffers, and the note of each, for a full history.

        A result in which a switch was taken or a sample moved the controls keeps its note.
        Every sample advances its clock, whether or not the controls move: points before it
        keep the earlier index, and its own point the new index. ``begun`` is (command,
        memory, index) of each sampled controller where the results began.
        """
        lane = self.lane
        last = len(rows) - 1
        switch_at = self.switch_at
        width = 1 + 2 * len(lane.sampled) + lane.plan.memory_count
        if not self.full:
            # Only whether the last result switched: what was held before is kept by a full history alone.
            if any(at == last for at, _ in switch_at) or (lane.sampled and lane.get("s_moved")[last * width]):
                self.changed, self.before = True, []
                if lane.events:
                    lane.switches.reset_prediction()
            return
        final = [(sequence, {"_event_command": sequence._event_command}) for sequence in lane.events]

        def commands(index, after):
            # The commands in force where result ``index`` begins, or where it ends: those before the next switch.
            for at, held in switch_at:
                if at > index or (at == index and not after):
                    return held
            return final

        moved = lane.get("s_moved")[:len(rows) * width].reshape(len(rows), width) if lane.sampled else None

        def remembered(index, place):
            # The memories of the controllers follow each other behind their commands.
            sizes = lane.plan.sample_memories[1::2]
            place = lane.compiled.law_keepers[place]
            start = 1 + 2 * len(lane.sampled) + int(sum(sizes[:place]))
            shape = lane.compiled.law_memories[place][2]
            return None if shape is None else memories.rebuilt(shape, moved[index, start:start + int(sizes[place])])

        samples = [list(begun)]
        for index in range(len(rows) if lane.sampled else 0):
            held = list(samples[-1])
            for place in range(len(lane.sampled)):
                taken = int(moved[index, 1 + 2 * place])
                if taken != held[place][2]:
                    # ``_stage_samples``: what the sample gave is held.
                    held[place] = (float(moved[index, 2 + 2 * place]), remembered(index, place), taken)
            samples.append(held)

        def state(index, after):
            found = list(commands(index, after))
            if lane.sampled:
                found += [(sequence, {"_sample_command": command, "_sample_memory": memory, "_sample_index": taken})
                          for sequence, (command, memory, taken) in zip(lane.sampled, samples[index + after])]
            return found

        noted = {at for at, _ in switch_at} | {index for index in range(len(rows))
                                               if moved is not None and moved[index, 0]}
        sampled = {index for index in range(len(samples) - 1)
                   if any(before[2] != after[2] for before, after in zip(samples[index], samples[index + 1]))}
        for index in sorted(noted | sampled):
            before = state(index, False)
            if index == last:
                self.before = before
                if index in noted:
                    # The last result: the run ends with it.
                    self.changed = True
                    if lane.events:
                        lane.switches.reset_prediction()
                else:
                    # The run can continue: keep the boundary for any later results.
                    self.switched.append((index, before, False))
            else:
                self.switched.append((index, before, index in noted))
                self.switched.append((index + 1, state(index, True), False))
    def _no_stages(self):
        """Why the steps of this network are not taken by stages, or None where they can be."""
        from .stages import LARGEST

        lane = self.lane
        # The rates that the model reads of quantities that are not integrated: a step by
        # stages gives them, and takes the quantities back.
        self.rate_slots = np.zeros(0, dtype=np.intp)
        self.source_slots = np.zeros(0, dtype=np.intp)
        self._stage_colors = None
        if any(key[1] == "_transient_dt" for key in lane.compiled.layout.slots):
            return "a component reads the step size"
        if self.chains:
            if len(self.histories) != len(self.chains) or self.restart is None:
                return "a rate that the code does not read as a change over the step"
            self.rate_slots = np.concatenate([
                np.arange(known.offset, known.offset + known.size) for _, known in self.histories]).astype(np.intp)
            self.source_slots = np.concatenate([
                np.arange(history.offset, history.offset + history.size) for history, _ in self.histories]).astype(np.intp)
        if lane.compiled.rows != len(lane.unknown_slots) or not len(lane.unknown_slots):
            return "it has other equations than unknowns"
        if len(lane.unknown_slots) + len(self.rate_slots) > LARGEST:
            colored = lane.step_colors
            if len(self.rate_slots) or colored is None or not colored.sparse or len(colored.colors) >= len(lane.unknown_slots):
                return f"it has more than {LARGEST} unknowns"
            self._stage_colors = colored
        if any(lane.cache._is_sensor_anchor_owner(component) for component in lane.cache.component_list):
            return "a Sensor holds a value to its data"
        return None

    def stage_colors(self):
        return self._stage_colors

    def start_accuracy(self, control):
        """Begin steps of a chosen accuracy on the loaded buffers; False when Python is needed."""
        lane = self.lane
        self.control = control
        self.accuracy = control.accuracy
        values = lane.compiled.buffers["values"]
        values[self.acting] = 1.0
        return self.first_commands is None or lane.compiled.call_entry(self.first_commands)

    def end_accuracy(self):
        """The network gets its Sequences back as they are: only the run held their commands."""
        if self.accuracy is not None and len(self.acting):
            self.lane.compiled.buffers["values"][self.acting] = 0.0

    def smooth(self):
        """Which numbers of the buffer are combined; the buffer may have grown since this was made."""
        size = len(self.lane.compiled.buffers["values"])
        if len(self.smooth_slots) != size:
            self.smooth_slots = np.pad(self.smooth_slots, (0, size - len(self.smooth_slots)))
        return self.smooth_slots

    def mark(self):
        return self._save(), self._save_arrays(self._MODEL)

    def again(self, start):
        self._restore(start[0])

    def back(self, start):
        self._restore(start[0])
        self._restore_arrays(start[1])
        self._forget()

    def unknowns(self):
        return self.lane.compiled.buffers["values"][self.judged]

    def numbers(self):
        return self.lane.compiled.buffers["values"].copy()

    # What ``stages.Stages`` asks of a route, on the buffers.
    def by_stages(self):
        return self.no_stages

    def integrated(self):
        return self.integrated_rows

    def amounts(self):
        return self.lane.compiled.buffers["values"][self.stored_slots]

    def bounds(self):
        return self.lower, self.upper

    def rated(self):
        return len(self.rate_slots)

    def reads_last(self):
        return self.lane.step._reads_last(self.lane.cache)

    def lagged(self, now, against):
        """``AccurateSteps.lagged``, on the buffers."""
        from .accurate import _MOVED, _differ

        buffers = self.lane.compiled.buffers
        values = buffers["values"]
        start = values[self.judged].copy()
        rates = self.rates() if len(self.rate_slots) else None
        self.ready(rates is not None)
        for moved in _MOVED:
            point = np.clip(start + moved * against, self.lower, self.upper)
            try:
                first = self.evaluate(point, now, rates)
                if first is None:
                    continue
                rows = first[0].copy()
                buffers["previous"][self.restart_into] = values[self.restart_from]
                second = self.evaluate(point, now, rates)
            except Leave:
                continue
            if second is not None:
                self.lane.step.work_statistics["residual_calls"] += 2
                self.total[0] += 2
                return _differ(rows, second[0])
        # The model cannot be evaluated beside the point: nothing says that it does not lag.
        return True

    def ready(self, given):
        """A step by stages begins: its evaluations read rates that are ``given``, or none."""
        # A step size below zero asks the rows for the rates themselves.
        self._context(-1.0, given)

    def sources(self):
        return self.lane.compiled.buffers["values"][self.source_slots]

    def rates(self):
        return self.lane.compiled.buffers["values"][self.rate_slots]

    def evaluate(self, x, time, rates=None):
        """The rates of the integrated States and the other rows at ``x`` and ``time``, and the stored values there.

        With ``rates``, the model reads them as the rates of its quantities, and those quantities come third.
        """
        lane = self.lane
        compiled = lane.compiled
        values = compiled.buffers["values"]
        if rates is not None:
            values[self.rate_slots] = rates
        values[lane.clock_slot.offset] = time
        # Commands change with the time only where there are Sequences.
        if lane.sequences and not compiled.call_entry(lane.commands):
            raise Leave("commands need Python")
        rows = compiled.residual(x)
        if rows is None:
            if compiled.stopped == stepping._PYTHON:
                raise Leave("a stage needs Python")
            # An error that Python would raise at this point: the model cannot be evaluated there.
            return None
        if rates is None:
            return rows, values[self.stored_slots], None
        if not compiled.call_entry(self.restart):
            raise Leave("derivative histories need Python")
        return rows, values[self.stored_slots], values[self.source_slots]

    def worked(self, evaluations, matrices, iterations):
        work = self.lane.step.work_statistics
        work["implicit_step_calls"] += 1
        work["residual_calls"] += evaluations
        work["newton_jacobian_builds"] += matrices
        self.total = [a + b for a, b in zip(self.total, (evaluations, matrices, iterations))]

    def counted(self, evaluations):
        """Evaluations made outside a step."""
        self.lane.step.work_statistics["residual_calls"] += evaluations
        self.total[0] += evaluations

    def give_rates(self, now, rates, sources):
        """The accepted point with these rates: the quantities they are the rates of are worked out again, as their histories."""
        self.ready(True)
        self.evaluate(self.unknowns(), now, rates)

    def arrive(self, start, unknowns, stored, end, rates=None, sources=None):
        # From the point the step started at, as the network is put back to it: what a
        # component in Python keeps from call to call is then of one evaluation at the end,
        # and not of every stage.
        self.ending = None
        numbers = start[0][0].copy()
        numbers[self.judged] = unknowns
        numbers[self.stored_slots] = stored
        if rates is not None:
            # The rates the stages end with are those of the point; its quantities are taken there again.
            numbers[self.rate_slots] = rates
            numbers[self.source_slots] = sources
        return self.place(numbers, end)

    def _counted(self, solved):
        self.total = [a + b for a, b in zip(self.total, self.counts)]
        return solved

    def _far(self, before, t_new, dt):
        """Whether the new value of an integrated State may set the size of its equation where a step to ``t_new`` starts.

        ``before`` is that start. A substep that cannot be solved from such a start is one
        for the general solver, which measures the equation against the stored value alone
        there; see ``TransientStepSolve.far``. The change over the step is worked back from
        the row here, which gives it only where it does not set the size itself: where it
        does, the answer may be yes for a step that is not, and the general solver has the
        last word.
        """
        lane = self.lane
        compiled = lane.compiled
        buffers = compiled.buffers
        values, previous = buffers["values"], buffers["previous"]
        self._restore(before)
        self._context(dt, False)
        values[lane.clock_slot.offset] = t_new
        if not compiled.call_entry(lane.commands):
            return False
        rows = compiled.residual(values[lane.unknown_slots])
        if rows is None:
            return False
        for row, value, stored in self.stored:
            new, old = float(values[value]), float(previous[stored])
            size = max(abs(new), abs(old), 1.0)
            flux = new - old - float(rows[row]) * dt * size
            if abs(flux) <= size and sets_the_size(new, old, flux):
                return True
        return False

    def substeps(self, start, now, h, end, count):
        compiled = self.lane.compiled
        control, rtol = self.control, self.rtol
        for index in range(count):
            self._forget()
            t_sub = end if index == count - 1 else now + (index + 1) * h
            before = self._save()
            if index == count - 1:
                self.ending = (h, before[1], None)
            solved = self._counted(self._attempt(t_sub, h, control.tight, plain=True, fine=control.fine()))
            if not solved and self.why != _WHY[stepping.NEEDS_PYTHON] and self._far(before, t_sub, h):
                raise Leave("a substep starts with an integrated State far from what it had stored")
            closely = control.tight
            while not solved and control.tight < rtol \
                    and self.why in (_WHY[stepping.NO_DESCENT], _WHY[stepping.NOT_CONVERGED]):
                # Newton stops where rounding stops it. Where a looser tolerance solves the
                # substep, substeps are solved that closely for the rest of the run.
                control.tight = min(rtol, 10.0 * control.tight)
                self._restore(before)
                self._restore_arrays(start[1])
                self._forget()
                solved = self._counted(self._attempt(t_sub, h, control.tight, plain=True, fine=control.fine()))
            if not solved:
                # No tolerance solves it: the substep is too long, and the ones after it are
                # held as closely as before.
                control.tight = closely
                if self.why == _WHY[stepping.NEEDS_PYTHON]:
                    # Not a substep that cannot be solved: one that Python solves.
                    raise Leave("a substep needs Python")
                return False
            if not compiled.call_entry(self.substep):
                raise Leave("accepting a substep needs Python")
        return True

    def place(self, numbers, end):
        buffers = self.lane.compiled.buffers
        if self.ending is not None and end == self.until:
            # What the last substep left, before the combined answer takes its place.
            self.ending = self.ending[:2] + (buffers["values"].copy(),)
        buffers["values"][:] = numbers
        try:
            # The combined answer meets the algebraic equations only to its own accuracy.
            self._settle(end, self.rtol, self._references())
        except Leave:
            return False
        buffers["second"][self.second_slots] = math.nan
        return True

    def work_out(self, now):
        """``AccurateSteps.work_out``."""
        context = self.lane.rates
        if context is None or not context.deep:
            return
        kept, references = self._save(), self._references()
        self.kept = np.zeros(0)
        try:
            found = self._onward(now, self.rtol, (), references, nested=True)
        except Leave:
            self._restore(kept)
            found = False
        if found:
            self.ending = None

    def least(self):
        """``AccurateSteps.least``."""
        from .accurate import least_substep

        return least_substep(self.lane.rates) if self.lane.plan.holds_step else 0.0

    def single(self, t_new, left):
        self._forget()
        self.ending = None
        before = self._save()
        # The one step left to take where nothing closer can be: with its rates over a probe
        # step where it is too short for backward differences.
        if not self._counted(self._attempt(t_new, left, self.rtol, plain=True, long=True)):
            if self.why == _WHY[stepping.NEEDS_PYTHON]:
                raise Leave("a step needs Python")
            if self._far(before, t_new, left):
                raise Leave("a step starts with an integrated State far from what it had stored")
            return False
        return self.lane.compiled.call_entry(self.substep)

    def _accurate_attempt(self, t_new, dt, rtol):
        """``_attempt`` with the error of every step held below the accuracy of the run.

        The way from the accepted point to ``t_new`` is taken in as many steps
        as the accuracy needs. True leaves the buffers at ``t_new``, consistent,
        with that point as their history. ``self.counts`` adds up what the attempts took.
        """
        self.rtol = rtol
        self.total = [0, 0, 0]
        self.ending, self.until = None, t_new
        begun = self._save()
        solved = self.control.advance(self, t_new - dt, t_new, dt, rtol)
        self.counts = tuple(self.total)
        if not solved:
            self._restore(begun)
            self._forget()
        else:
            if self.control.rough:
                self.work_out(t_new)
            self._show()
        return solved

    def _show(self):
        """``AccurateSteps._show`` on the buffers."""
        ending, self.ending = self.ending, None
        if ending is None or ending[2] is None:
            return
        size, started, reached = ending
        lane = self.lane
        compiled = lane.compiled
        buffers = compiled.buffers
        values = buffers["values"]
        consistent = self._save()
        buffers["previous"][:] = started
        values[self.dt_slots] = size
        rows = compiled.held_residual(values[lane.unknown_slots])
        found = values[self.value_slots]
        self._restore(consistent)
        if rows is None:
            return
        before = consistent[0][self.value_slots]
        moved = self.value_slots[(found != before) & ~(np.isnan(found) & np.isnan(before))]
        if not len(moved):
            return
        values[moved] = reached[moved]
        values[self.dt_slots] = size
        self.shown = size

    # ---- One step of the general loop --------------------------------------------------
    def _keep(self):
        """Everything a step may change, to put back when it needs the general solver."""
        lane = self.lane
        switches, step = lane.switches, lane.step
        return (self._save(), self._save_arrays(self._MODEL + self._HISTORY), self.unfinished,
                self.events_in_interval, switches._guard_history, dict(switches._right_limits),
                len(switches.records), switches.probes,
                [(sequence, sequence._event_command) for sequence in lane.events],
                [(sequence, sequence._sample_command, sequence._sample_memory, sequence._sample_index)
                 for sequence in lane.sampled],
                dict(step.work_statistics), dict(step.engine_statistics),
                {name: getattr(switches.consistency, name) for name in (
                    "reconciliation_residual_calls", "engine_solves", "compiled_rows",
                    "max_residual", "max_scaled_residual")},
                self.control.state() if self.control is not None else None)

    def _before(self, kept):
        """What a step changed outside the buffers, as it was before: (object, {name: what it held}).

        The commands in force, the memory of sampled Sequences, and what a Sensor
        event changed. A full history keeps them with the steps before this one,
        which were taken with them.
        """
        found = [(sequence, {"_event_command": command}) for sequence, command in kept[8]]
        found += [(sequence, {"_sample_command": command, "_sample_memory": memory, "_sample_index": index})
                  for sequence, command, memory, index in kept[9]]
        if self.synced:
            found += [(item, dict(fields)) for item, fields in self.synced[3]]
        return found

    def _put_back(self, kept):
        lane = self.lane
        switches, step = lane.switches, lane.step
        self._restore(kept[0])
        self._restore_arrays(kept[1])
        self.unfinished, self.events_in_interval = kept[2], kept[3]
        switches._guard_history, switches._right_limits = kept[4], kept[5]
        del switches.records[kept[6]:]
        switches.probes = kept[7]
        for sequence, command in kept[8]:
            sequence._event_command = command
        for sequence, command, memory, index in kept[9]:
            sequence._sample_command, sequence._sample_memory, sequence._sample_index = command, memory, index
        step.work_statistics.clear()
        step.work_statistics.update(kept[10])
        step.engine_statistics.clear()
        step.engine_statistics.update(kept[11])
        for name, value in kept[12].items():
            setattr(switches.consistency, name, value)
        if kept[13] is not None:
            self.control.set_state(kept[13])
        if self.synced:
            self._unsync()

    def step(self, t, t_final, nominal, rtol, breakpoints, settings):
        """Take the next step as ``Transient._advance`` and ``run_step`` would.

        Returns the table row of the accepted step, or None when the step was put
        back for the general solver; ``self.reason`` then says why.
        """
        lane = self.lane
        compiled, switches, network, cache = lane.compiled, lane.switches, lane.network, lane.cache
        values = compiled.buffers["values"]
        if switches._command_version != cache.version:
            switches._refresh_commands(cache)
        self.lower, self.upper = lane.get("lower"), lane.get("upper")
        self.control_offsets = np.asarray(lane.plan.control_offsets, dtype=np.intp)
        kept = self._keep()
        self.settled = False
        self.shown = 0.0
        self.synced = None
        self.sensor_events = False
        try:
            if self.unfinished is None or t >= self.unfinished - 1e-12 * max(1.0, abs(t)):
                self.unfinished = None
                self.events_in_interval = 0
            if network._next_sequence_abort_time(t) is not None:
                raise Leave("an abort is pending")
            step_final = t_final if self.unfinished is None else min(t_final, self.unfinished)
            # A sampled controller adds only known time boundaries, never a root search.
            for sequence in lane.sampled:
                due = sequence._next_sample_time()
                if due is not None and due > t:
                    step_final = min(step_final, due)
            # ``_pick_timestep``
            target = min(t + nominal, step_final)
            tolerance = 1.0e-12 * max(1.0, abs(t), abs(target))
            if tolerance < step_final - target <= switches.shortest:
                target = step_final
            ahead = bisect.bisect_right(breakpoints, t + tolerance)
            if ahead < len(breakpoints) and breakpoints[ahead] <= target + tolerance:
                target = min(breakpoints[ahead], step_final)
            dt_step = target - t
            if dt_step <= 0.0:
                raise Leave("the step size is too small")
            guards = self._guards(True) if lane.events else {}
            trial_dt = switches.limit_timestep(t, dt_step, settings.retry_floor, inputs=guards)
            if trial_dt < dt_step:
                self.unfinished = t + dt_step
            t_new = min(t + trial_dt, t_final)
            tolerance = 1.0e-12 * max(1.0, abs(t), abs(t_final))
            if t_final - t_new <= tolerance:
                t_new = t_final
            dt = t_new - t
            if self.laws_now:
                # A law that may change the model is called by Python, which then takes the whole step.
                for sequence, reason in self.laws_now.items():
                    if sequence._sample_due(t_new):
                        raise Leave(reason)
            # ``run_step``: commands that start at this boundary act after the step, not in it.
            resolution = switches._time_resolution
            boundary = tuple(dict.fromkeys(
                component for component, start in switches._starts
                if start > t + resolution(start, t) and abs(start - t_new) <= resolution(start, t_new)))
            held = []
            for component in boundary:
                slot = self.boundary_slots.get(id(component))
                if slot is None:
                    raise Leave("a command boundary the code does not hold")
                held.append(slot.offset)
            values[held] = t_new
            # What the last step left, should this one begin at a switch and take no time.
            last_start, last_x = lane.get("start"), lane.get("x")
            held_moved = False
            if self.control is not None:
                # ``_run_event_step``: the commands in force hold until the step that was planned ends.
                self.control.holds = t + dt_step
            try:
                time_value, step_dt, x0, localized, pending = self._event_step(t, t_new, dt, rtol)
            finally:
                if self.control is not None:
                    self.control.holds = None
            counts = self.counts
            residual, scales = lane.get("residual"), lane.get("row")
            if step_dt == 0.0:
                # The step began at a switch, and none was taken: the point after the switch is
                # kept at the time of the one before it, as the general solver keeps it. No
                # equation of a step was solved: its residual is none, as Python says.
                start, x = last_start, last_x
                residual = np.zeros_like(residual)
            else:
                # The accuracy route can take all its steps by stages, without a Newton
                # attempt writing the diagnostic buffers.
                if self.accuracy is None:
                    start, x = lane.get("start"), lane.get("x")
                else:
                    start, x = x0, values[lane.unknown_slots].copy()
                held_before = values[self.control_offsets].tobytes()
                self._accept(t, time_value, step_dt, x0)
                # A command that is held from step to step has its new value from here on.
                held_moved = held_before != values[self.control_offsets].tobytes()
            values[held] = math.nan
            # At an accepted point derivatives read the rates the step stored.
            values[self.modes] = 1.0
            # For a sample that moves nothing: the rates that this step left, and those it began with.
            stepped = values[self.ask_places()[0]].copy() if self.chains and step_dt > 0.0 else None
            if stepped is not None:
                self.peak = np.maximum(self.peak, np.abs(stepped)) if self.peak is not None else np.abs(stepped)
            began = self.left if self.left is not None and self.left[0] == t else None
            worked = False
            at_boundary = bool(boundary and abs(time_value - t_new) <= resolution(time_value, t_new))
            due = tuple(sequence for sequence in lane.sampled if sequence._sample_due(time_value))
            # ``SequenceSwitches._look``: where a command may change, and rates move with each other, a Sensor
            # that is crossed looks at the point with the rates it was reached with.
            looked = False
            unlooked = (values[self._event_places()].copy()
                        if self.sensing is not None and step_dt > 0.0 and (pending or due or at_boundary)
                        and self.accuracy is None and switches._moving_rates() is not None else None)
            events = self._sensors(time_value)
            if events and unlooked is not None:
                if at_boundary:
                    raise Leave("a Sensor is crossed where a command begins and rates read rates")
                events, looked = self._look(time_value, rtol, unlooked, events)
            targets = self.control_offsets
            for _ in range(32):
                activate = bool(events and switches._pending_sensor_commands)
                if events:
                    if lane.verbose:
                        raise Leave("Sensor events are printed by the general solver")
                    network._activate_sequence_conditions(events)
                    switches._refresh_commands(cache)
                    compiled.layout.gather_slots(compiled.buffers, self.event_slots)
                    # ``invalidate_equation_scales``
                    flags = lane.get("flags")
                    flags[stepping.HAS_PRIOR] = flags[stepping.HAS_OLDER] = 0.0
                    lane.put("flags", flags)
                    self.sensor_events = True
                if not (at_boundary or activate or due or pending):
                    break
                references = self._references()
                before = values[targets].copy()
                alone = bool(due) and not (at_boundary or activate or pending or localized)
                previous = self._commit_switches(pending)
                shown = None
                if due:
                    if alone and stepped is not None:
                        # The quantities whose rates are read, before the commands change.
                        shown = np.concatenate([np.ravel(base) for base in self._bases()])
                    self._samples(time_value, due)
                if not compiled.call_entry(lane.commands):
                    raise Leave("commands need Python")
                if not previous and np.allclose(before, values[targets], rtol=1e-12, atol=1e-12, equal_nan=True):
                    if looked:
                        raise Leave("a Sensor is crossed where a sample changes no command and rates read rates")
                    break
                # The Sensors look next at the point as it is kept: solved again, or as the step left it.
                looked = False
                if shown is not None and not held_moved and self._stands(
                        time_value, due, step_dt, stepped, began, shown, references,
                        (before != values[targets]) & ~((before != before) & (values[targets] != values[targets]))):
                    # A sample that moves nothing goes straight on, with the rates that the step left.
                    pass
                else:
                    worked = True
                    self._settle(time_value, rtol, references)
                    if not (alone and self._onward(time_value, rtol, due, references)):
                        self._rates(time_value, rtol, references, [*due, *(sequence for sequence, _ in pending)], alone)
                switches._record_switches(previous, time_value, time_value)
                localized = True
                at_boundary = False
                due = ()
                events = self._sensors(time_value)
                pending = switches._requests_from(time_value, self._guards()) if lane.events else ()
            else:
                raise Leave("more than 32 command changes at one step boundary")
            if step_dt == 0.0:
                # A step that begins at a switch takes no time: the next one is planned again from
                # here, under the new commands.
                self.unfinished = kept[2]
            if localized:
                self.events_in_interval += 1
                if self.events_in_interval > 32:
                    raise Leave("more than 32 switches inside one step")
                if step_dt > 0.0 and time_value < t_new - tolerance and self.unfinished is None:
                    self.unfinished = t_new
            elif self.unfinished is not None and time_value >= self.unfinished - tolerance:
                self.unfinished = None
                self.events_in_interval = 0
            if localized or self.sensor_events:
                switches.reset_prediction()
            if self.chains:
                # The rates that the next step begins with: those that this one left, or those worked out after it.
                self.left = (time_value, 2 if worked or step_dt == 0.0 else 1, step_dt,
                             values[self.ask_places()[0]].copy())
            # Tracked values are read once everything at this time has settled.
            if not compiled.call_entry(self.record):
                raise Leave("tracked values need Python")
            if self.full and lane.derive is not None and not compiled.call_entry(lane.derive):
                raise Leave("recorded formulas need Python")
        except Leave as reason:
            self.reason = str(reason)
            self.leaves[self.reason] = self.leaves.get(self.reason, 0) + 1
            self._put_back(kept)
            return None
        # The table row of this step, as the compiled loop writes it.
        plan = lane.plan
        m = plan.m
        row = np.zeros(lane.row_width)
        row[0], row[1] = time_value, step_dt
        row[2], row[3], row[4] = counts
        row[5:5 + m] = residual
        row[5 + m:5 + 2 * m] = scales
        place = 5 + 2 * m
        row[place:place + plan.record_count] = values[plan.records]
        if len(row) > place + plan.record_count:
            # A full history: what the code stores, and the start and end of the solve.
            buffers = compiled.buffers
            stored = np.concatenate([values[lane.stored_index[0]], buffers["previous"][lane.stored_index[1]],
                                     buffers["second"][lane.stored_index[2]], start, x])
            row[place + plan.record_count:] = stored
        lane.put("start", start)
        lane.put("x", x)
        # Components read the last step size; after a consistency solve that is zero.
        self.changed = localized or self.sensor_events
        sampled = self.full and any(sequence._sample_index != index for sequence, _, _, index in kept[9])
        self.before = self._before(kept) if self.changed or sampled else []
        values[self.modes] = 0.0
        return row
