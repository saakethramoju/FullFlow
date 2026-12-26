"""Steps between runs of plain steps, solved on the compiled buffers.

``Lane`` takes runs of plain steps as one compiled loop. The steps it leaves
are taken here one at a time, with every solve one compiled call: a step that
ends where an event Sequence switches, the consistency solve after the switch
and the probe steps that give the rates there, as ``SequenceSwitches.run_step``
does them. The network keeps its values until the run ends. A step that needs
anything else is put back and left to the general solver.
"""

from __future__ import annotations

import math

import numpy as np

from fullflow.Solvers import rates as rate_module
from fullflow.Solvers.transient import operations as _operations
from fullflow.Solvers.transient.operations import ORDINARY as _ORDINARY, sets_the_size
from fullflow.Solvers.state_copy import field_names
from fullflow.System.State import State

from . import stepping
from .accurate import REMEMBERS, remembers


class Leave(Exception):
    """This step needs the general solver; the reason is for the statistics."""


_WHY = {stepping.NO_MATRIX: "no iteration matrix", stepping.NEEDS_PYTHON: "a point needs Python",
        stepping.BAD_STEP: "a step that is not finite", stepping.NO_DESCENT: "the residual did not fall",
        stepping.NOT_CONVERGED: "too many iterations"}


class Switching:
    """Takes one step of the general loop on the buffers of a ``Lane``."""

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
        self.bases = []
        self.rate_places = None
        self.asking = {}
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
        from fullflow.Engine.compiler.context import OptionalNumber
        from fullflow.System.Components.Sensor import SensorCondition
        from fullflow.System.Components.Sequence import SequenceCommand

        self.event_slots = []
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
        self.spans = {}
        self.unfit = False     # the last start found the code made for other values
        self.why = None
        self.counts = (0, 0, 0)

    def begin(self, full=False):
        """Start a run: nothing is carried over from the last one. ``full`` keeps a full history."""
        self.full = full
        self.unfinished = None
        self.events_in_interval = 0
        self.probe_models = {}
        # Iteration matrices kept for each set of commands, to be used again when it returns.
        self.mode_models = {}
        self.settle_ready = False
        # The value each unknown with an equation of its own keeps in the consistency solves of
        # the instant at hand, NaN where it moves; see ``carried``.
        self.kept = np.zeros(0)
        self.settled = self.changed = self.sensor_events = False
        self.before = []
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

    def _keep_model(self, kind):
        """Keep the iteration matrix in use for the commands in force."""
        self.mode_models[(self._mode(), kind)] = self._save_arrays(self._MODEL)

    def _recall_model(self, kind):
        """Use the matrix kept for the commands in force, when there is one."""
        kept = self.mode_models.get((self._mode(), kind))
        if kept is None:
            return False
        self._restore_arrays(kept)
        return True

    def _guards(self):
        """Guard inputs of each event Sequence at the buffers' point."""
        lane = self.lane
        if not lane.compiled.call_entry(lane.inputs):
            raise Leave("guard inputs need Python")
        values = lane.compiled.buffers["values"]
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

    def _asked(self, found):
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
        if self.rate_places is None:
            # Where the stored rates lie, where the quantities they are the rates of lie, and
            # which number of the quantities each number of the rates belongs to.
            starts = np.concatenate(([0], np.cumsum([slot.size for slot in self.probe_slots]))).astype(np.intp)
            self.rate_places = (
                np.concatenate([np.arange(slot.offset, slot.offset + slot.size) for _, _, slot in self.chains]
                               ).astype(np.intp),
                np.concatenate([np.arange(slot.offset, slot.offset + slot.size) for slot in self.probe_slots]
                               ).astype(np.intp),
                np.concatenate([np.arange(starts[index], starts[index] + slot.size)
                                for _, index, slot in self.chains]).astype(np.intp))
        rates_at, bases_at, base_of = self.rate_places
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
                kept = carried.kept_values(found, x, rows, evaluate, bases, shift, upper, self.asking)
        finally:
            self._restore(saved)
        return kept

    def _settle(self, t, rtol, references, again=False):
        """``ConsistencySolver.solve`` at the buffers' point; the right limit replaces the accepted point.

        ``again`` when this instant was solved just before: the same unknowns keep their values.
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

    def _settle_rows(self, rtol):
        """The compiled consistency solve from the buffers' point: (largest scaled row, largest row)."""
        lane = self.lane
        compiled, consistency = lane.compiled, lane.switches.consistency
        values = compiled.buffers["values"]
        lane.put("base", np.concatenate((values[lane.unknown_slots], self.kept)))
        if not self.settle_ready:
            # Bounds and mask stay as they are for the whole run.
            lane.put("settle_lower", [float(state.lower_bound) for state in lane.settle_variables])
            lane.put("settle_upper", [float(state.upper_bound) for state in lane.settle_variables])
            lane.put("settle_mask", lane.settle_mask)
            self.settle_ready = True
        numbers = np.zeros(7)
        numbers[stepping.S_RTOL] = rtol
        lane.put("settle", numbers)
        # The matrix of the last consistency solve under the same commands, with the same
        # unknowns kept, starts this one.
        mode = (self._mode(), "settle", tuple(np.flatnonzero(np.isfinite(self.kept))))
        kept = self.mode_models.get(mode)
        if kept is not None:
            self._restore_arrays(kept)
        else:
            lane.put("settle_model", np.zeros(4))
        if not compiled.call_entry(lane.settler):
            raise Leave("a consistency solve stopped with an error")
        numbers = lane.get("settle")
        if numbers[stepping.S_STATUS] == stepping.SOLVED and numbers[stepping.S_ITERATED]:
            self.mode_models[mode] = self._save_arrays(self._SETTLE)
        consistency.reconciliation_residual_calls += int(numbers[stepping.S_CALLS])
        error = float(numbers[stepping.S_ERROR])
        if numbers[stepping.S_STATUS] != stepping.SOLVED or not math.isfinite(error) or error > rtol:
            raise Leave("consistency equations did not converge")
        return error, float(np.max(np.abs(lane.get("settle_residual")), initial=0.0))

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
            else:
                # The matrix of the last probe of this size under the same commands.
                self._recall_model(k)
            # A probe is a difference over backward Euler steps, whatever the accuracy of the run.
            if not self._attempt(t0 + dt, dt, rtol, plain=True, ahead=True):
                raise Leave("a rate probe did not converge: " + self.why)
            self.probe_models[k] = ((t0, h0), self._save_arrays(self._MODEL))
            self.mode_models[(self._mode(), k)] = self.probe_models[k][1]
            samples.append(self._bases())
            self._restore(saved)
            self._forget()
        rates = {}
        for key, base, _ in self.chains:
            rate = weights[0] * samples[0][base]
            for weight, sample in zip(weights[1:], samples[1:]):
                rate = rate + weight * sample[base]
            rates[key] = rate
        return rates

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
            context.feedback, context.measured_at = 0.0, t
            return
        saved = self._save(), self._save_arrays(self._MODEL + self._HISTORY + self._SETTLE)
        attributes = (self.kept, self.settled, dict(self.mode_models), dict(self.probe_models),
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
            (self.kept, self.settled, self.mode_models, self.probe_models,
             self.why, self.counts) = attributes
        if context.feedback is None:
            # Nothing to go by: the rates do not feed back here.
            context.feedback = 0.0
        context.measured_at = t

    def _sizes(self):
        """``RateContext.sizes`` from the buffers."""
        bases = self._bases()
        return {key: float(np.max(np.abs(bases[index]), initial=0.0)) for key, index, _ in self.chains}

    def _set_known(self, rates):
        values = self.lane.compiled.buffers["values"]
        for key, _, slot in self.chains:
            values[slot.offset:slot.offset + slot.size] = np.ravel(rates[key])

    def _rates(self, t, rtol, references):
        """``rates.initialize(always=True)``: probe and consistency solve until the rates are a fixed point."""
        from fullflow.Solvers import rates as module

        lane = self.lane
        context = lane.rates
        if context is None or not context.nodes or not context.solving or context.allow_unknown:
            return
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
            # The probe is deterministic: an unchanged point gives the last probe's rates.
            if np.array_equal(point, values[lane.unknown_slots]):
                self._set_known(unflatten(image))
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
            if norm <= module._RATE_TOLERANCE:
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
            compiled.synced()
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
        if lane.compiled.python_steps:
            # Evaluated once more in Python, with no step size, as a consistency solve leaves it.
            lane._step_size(0.0)
            lane.compiled.refresh_caches(stepped=True)
        for state in self.loose:
            state.clear_previous()
            state.store_previous()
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
            if not compiled.kept_fixed():
                raise Leave("a component in Python changed what the code took as fixed")
        except Leave as reason:
            self.reason = str(reason)
            self.leaves[self.reason] = self.leaves.get(self.reason, 0) + 1
            if kept is not None:
                self._put_back(kept)
            return False
        self._to_python(t)
        self.fresh = True
        return True

    def initialize_rates(self, t, rtol):
        """``Transient._initialize_rates``: the rates at the start, a fixed point of probe and consistency.

        True when the network and its derivatives hold the result.
        """
        from fullflow.Solvers import rates as module

        lane = self.lane
        compiled, context = lane.compiled, lane.rates
        values = compiled.buffers["values"]
        if context is None or not context.nodes:
            return True
        kept = None
        try:
            if not self._load(False):
                return False
            kept = self._keep()
            self.synced = None
            context.allow_unknown = False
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

            # As ``rates.initialize``; an equation that reads no rate leaves the point where it is.
            r = flatten(known)
            image = r
            residuals, images = [], []
            previous_norm = math.inf
            final = None
            for _ in range(module._PROBE_ITERATIONS if keys else 0):
                self._set_known(unflatten(r))
                point = values[lane.unknown_slots].copy()
                resolve()
                if np.array_equal(point, values[lane.unknown_slots]):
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
            if not compiled.kept_fixed():
                raise Leave("a component in Python changed what the code took as fixed")
        except Leave as reason:
            self.reason = str(reason)
            self.leaves[self.reason] = self.leaves.get(self.reason, 0) + 1
            if kept is not None:
                self._put_back(kept)
            context.allow_unknown = True
            return False
        self._to_python(t)
        context.known = dict(final)
        context.hold = {}
        context.trial = False
        return True

    # ---- Sensor conditions -------------------------------------------------------------
    def _sensors(self, t):
        """``check_sensor_conditions`` at the buffers' point; the events, usually none."""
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
        compiled.synced()
        network.time.value = t
        if lane.rates is not None:
            lane.rates.trial = False
        events = network.check_sensor_conditions(t)
        compiled.layout.gather_slots(compiled.buffers, self.event_slots)
        return events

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
        lane.compiled.synced()
        lane.switches._refresh_commands(lane.cache)
        self.synced = None

    # ---- Samples -----------------------------------------------------------------------
    def _samples(self, t, due):
        """``prepare_sample`` and ``accept_sample`` for the Sequences due at the buffers' point."""
        lane = self.lane
        values = lane.compiled.buffers["values"]
        if not lane.compiled.call_entry(self.sampling):
            raise Leave("sampled inputs need Python")
        prepared = []
        for sequence in due:
            slot = self.sample_slots[lane.sampled.index(sequence)]
            measured = values[slot.offset:slot.offset + slot.size].tolist()
            try:
                prepared.append((sequence, sequence._sample_from_inputs(t, measured)))
            except Exception as error:
                raise Leave(f"a sampled function raised {type(error).__name__}") from None
        for sequence, (command, memory) in prepared:
            sequence._sample_command = command
            sequence._sample_memory = memory
            sequence._sample_index += 1
            values[self.held_slots[lane.sampled.index(sequence)]] = command

    # ---- Switches ----------------------------------------------------------------------
    def _commit_switches(self, requested):
        """``accept_event`` for each requested command; (sequence, old command, new command) of each."""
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
        self._rates(event_time, rtol, references)
        # The steps that follow start with the matrix of the last step under these commands.
        self._recall_model("step")
        self.lane.switches._record_switches(previous, event_time, evaluation_time)

    def _boundary(self, saved, t_start, probe_time, rtol):
        """``_apply_boundary_switches``: a command change at frozen plant States."""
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

    def _event_step(self, t_start, t_new, dt, rtol, passes=0):
        """``_run_event_step``: (step time, step size, x0, whether a switch was located, pending switches)."""
        lane = self.lane
        compiled, switches = lane.compiled, lane.switches
        values = compiled.buffers["values"]
        if passes >= 32:
            raise Leave("more than 32 switches at one step boundary")
        saved = self._save()
        start_report = self.control.report() if self.control is not None else None
        x0 = values[lane.unknown_slots].copy()
        if not lane.events:
            if not self._attempt(t_new, dt, rtol):
                raise Leave("the step did not converge: " + self.why)
            return t_new, dt, x0, False, ()
        start_guards = self._guards()
        # An already-due switch is a zero-time mode change, not a transient step.
        if switches._requests_from(t_start, start_guards):
            if not self._boundary(saved, t_start, t_start, rtol):
                raise Leave("a command changed during the boundary check")
            found = self._event_step(t_start, t_new, dt, rtol, passes + 1)
            return found[0], found[1], found[2], True, found[4]
        if not self._attempt(t_new, dt, rtol):
            raise Leave("the step did not converge: " + self.why)
        end_guards = self._guards()
        if not switches._requests_from(t_new, end_guards):
            return t_new, dt, x0, False, ()
        end_x = values[lane.unknown_slots].copy()
        # The point that showed the switch is kept, so that the step to it is not solved again.
        # Steps of a chosen accuracy are not even taken the same way twice: solving to it again
        # may stop just short of it.
        high_point = self._save()
        # A trial step that is put back leaves the run nothing to say about its accuracy.
        control = self.control
        high_report = control.report() if control is not None else None
        self._restore(saved)
        self._forget()
        low, high = t_start, t_new
        low_x, high_x = x0, end_x
        low_guards, high_guards = start_guards, end_guards
        tolerance = max(1e-10, abs(dt) * 1e-6)
        resolution = switches._time_resolution(t_start, t_new)
        # Probe the right limit at the frozen accepted plant state first.
        boundary_time = min(t_new, t_start + resolution)
        if boundary_time > t_start and self._boundary(saved, t_start, boundary_time, rtol):
            found = self._event_step(t_start, t_new, dt, rtol, passes + 1)
            return found[0], found[1], found[2], True, found[4]
        # ``_run_event_step``: no step shorter than ``least`` is taken to a switch or left after one.
        least = switches.shortest
        for iteration in range(40):
            if (high - low <= tolerance or t_new - low <= least or high - t_start <= least
                    or t_new - t_start < 2.0 * least):
                break
            candidate = (switches._predict_time(low_guards, high_guards, low, high)
                         if iteration < 8 else 0.5 * (low + high))
            candidate = min(max(candidate, t_start + least), t_new - least)
            if not low < candidate < high:
                break
            switches.probes += 1
            fraction = (candidate - low) / (high - low)
            guess = low_x + fraction * (high_x - low_x)
            self._restore(saved)
            if control is not None:
                control.set_report(start_report)
            if not self._attempt(candidate, candidate - t_start, rtol, guess):
                raise Leave("a trial step did not converge: " + self.why)
            guards = self._guards()
            candidate_x = values[lane.unknown_slots].copy()
            if switches._requests_from(candidate, guards):
                high, high_guards, high_x = candidate, guards, candidate_x
                high_point = self._save()
                high_report = control.report() if control is not None else None
            else:
                low, low_guards, low_x = candidate, guards, candidate_x
            self._forget()
        if high - t_start <= resolution and self._boundary(saved, t_start, high, rtol):
            found = self._event_step(t_start, t_new, dt, rtol, passes + 1)
            return found[0], found[1], found[2], True, found[4]
        self._forget()
        self._restore(high_point)
        if control is not None:
            control.set_report(high_report)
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
        acting = [sequence for sequence in lane.sequences
                  if getattr(sequence, "_function_sequence", False) and sequence._has_primary_sequence
                  and not (sequence._event_enabled or sequence._continuous_feedback
                           or sequence._sample_enabled or sequence._step_held)
                  and any(type(item) is State for item in sequence._input_list)]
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
        # What a step in Python keeps for itself from call to call, as a sum or the level of a
        # filter, is no answer of the step: it goes with the calls that were made.
        kept = compiled.remembered()
        for key in layout.written:
            slot = layout.slots.get(key)
            if slot is not None and slot.buffer == "values" and slot.kind == "f" and key not in kept:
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
        return None

    def _no_stages(self):
        """Why the steps of this network are not taken by stages, or None where they can be."""
        from .stages import LARGEST

        lane = self.lane
        # The rates that the model reads of quantities that are not integrated: a step by
        # stages gives them, and takes the quantities back.
        self.rate_slots = np.zeros(0, dtype=np.intp)
        self.source_slots = np.zeros(0, dtype=np.intp)
        if any(key[1] == "_transient_dt" for key in lane.compiled.layout.slots):
            return "a component reads the step size"
        if remembers(lane.compiled):
            return REMEMBERS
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
            return f"it has more than {LARGEST} unknowns"
        if any(lane.cache._is_sensor_anchor_owner(component) for component in lane.cache.component_list):
            return "a Sensor holds a value to its data"
        return None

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

    def arrive(self, start, unknowns, stored, end, rates=None, sources=None):
        # From the point the step started at, as the network is put back to it: what a
        # component in Python keeps from call to call is then of one evaluation at the end,
        # and not of every stage.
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
        buffers["values"][:] = numbers
        try:
            # The combined answer meets the algebraic equations only to its own accuracy.
            self._settle(end, self.rtol, self._references())
        except Leave:
            return False
        buffers["second"][self.second_slots] = math.nan
        return True

    def least(self):
        """``AccurateSteps.least``."""
        from .accurate import least_substep

        return least_substep(self.lane.rates) if self.lane.plan.holds_step else 0.0

    def single(self, t_new, left):
        self._forget()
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
        begun = self._save()
        solved = self.control.advance(self, t_new - dt, t_new, dt, rtol)
        self.counts = tuple(self.total)
        if not solved:
            self._restore(begun)
            self._forget()
        return solved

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
        self.synced = None
        self.sensor_events = False
        try:
            if self.unfinished is None or t >= self.unfinished - 1e-12 * max(1.0, abs(t)):
                self.unfinished = None
                self.events_in_interval = 0
            if network.next_sequence_abort_time(t) is not None:
                raise Leave("an abort is pending")
            step_final = t_final if self.unfinished is None else min(t_final, self.unfinished)
            # A sampled controller adds only known time boundaries, never a root search.
            for sequence in lane.sampled:
                due = sequence.next_sample_time()
                if due is not None and due > t:
                    step_final = min(step_final, due)
            # ``_pick_timestep``
            target = min(t + nominal, step_final)
            tolerance = 1.0e-12 * max(1.0, abs(t), abs(target))
            if tolerance < step_final - target <= switches.shortest:
                target = step_final
            for point in breakpoints:
                if point <= t + tolerance:
                    continue
                if point > target + tolerance:
                    break
                target = min(point, step_final)
                break
            dt_step = target - t
            if dt_step <= 0.0:
                raise Leave("the step size is too small")
            guards = self._guards() if lane.events else {}
            trial_dt = switches.limit_timestep(t, dt_step, settings.retry_floor, inputs=guards)
            if trial_dt < dt_step:
                self.unfinished = t + dt_step
            t_new = min(t + trial_dt, t_final)
            tolerance = 1.0e-12 * max(1.0, abs(t), abs(t_final))
            if t_final - t_new <= tolerance:
                t_new = t_final
            dt = t_new - t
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
            time_value, step_dt, x0, localized, pending = self._event_step(t, t_new, dt, rtol)
            counts = self.counts
            residual, scales = lane.get("residual"), lane.get("row")
            start, x = lane.get("start"), lane.get("x")
            self._accept(t, time_value, step_dt, x0)
            values[held] = math.nan
            # At an accepted point derivatives read the rates the step stored.
            values[self.modes] = 1.0
            events = self._sensors(time_value)
            at_boundary = bool(boundary and abs(time_value - t_new) <= resolution(time_value, t_new))
            targets = self.control_offsets
            due = tuple(sequence for sequence in lane.sampled if sequence.sample_due(time_value))
            for _ in range(32):
                activate = bool(events and switches._pending_sensor_commands)
                if events:
                    if lane.verbose:
                        raise Leave("Sensor events are printed by the general solver")
                    network.activate_sequence_conditions(events)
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
                previous = self._commit_switches(pending)
                if due:
                    self._samples(time_value, due)
                if not compiled.call_entry(lane.commands):
                    raise Leave("commands need Python")
                if not previous and np.allclose(before, values[targets], rtol=1e-12, atol=1e-12, equal_nan=True):
                    break
                self._settle(time_value, rtol, references)
                self._rates(time_value, rtol, references)
                switches._record_switches(previous, time_value, time_value)
                localized = True
                at_boundary = False
                due = ()
                events = self._sensors(time_value)
                pending = switches._requests_from(time_value, self._guards()) if lane.events else ()
            else:
                raise Leave("more than 32 command changes at one step boundary")
            if localized:
                self.events_in_interval += 1
                if self.events_in_interval > 32:
                    raise Leave("more than 32 switches inside one step")
                if time_value < t_new - tolerance and self.unfinished is None:
                    self.unfinished = t_new
            elif self.unfinished is not None and time_value >= self.unfinished - tolerance:
                self.unfinished = None
                self.events_in_interval = 0
            if localized or self.sensor_events:
                switches.reset_prediction()
            # Tracked values are read once everything at this time has settled.
            if not compiled.call_entry(self.record):
                raise Leave("tracked values need Python")
            if self.full and lane.derive is not None and not compiled.call_entry(lane.derive):
                raise Leave("recorded formulas need Python")
            if not compiled.kept_fixed():
                raise Leave("a component in Python changed what the code took as fixed")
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
        self.before = self._before(kept) if self.changed else []
        values[self.modes] = 0.0
        return row
