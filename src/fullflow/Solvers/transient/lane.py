"""Plain transient steps solved on the compiled buffers.

A plain step has no event, Sequence breakpoint, retry or Python fallback.
Runs of such steps keep every value in the compiled program's buffers and
bring the Python objects up to date once, when the run ends. Anything else
ends the run before that step, and the general step solves it.
"""

from __future__ import annotations

import copy
import hashlib
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import OptimizeResult

from fullflow.Engine.compiler.context import RUNTIME_ATTRIBUTES
from fullflow.Solvers.linearization.checkpoints import _copy
from fullflow.Solvers.state_copy import copy_state_value, field_names
from fullflow.Engine import shared_arrays
from fullflow.Engine.newton import DENSE_LIMIT, SINGLE_ITERATIONS
from fullflow.System.State import State, is_state_like

from .blocks import StepBlock, TrackedBlock, derived_states, record_sources, slot_value
from .operations import rest_after


# Runs of plain steps use the compiled buffers; False solves every step in the general way.
ENABLED = True
# The step loop of those runs is compiled too; False keeps it in Python.
STEPPER = True
# Step matrices from compiled derivatives; False takes differences of the compiled rows.
EXACT = False
# Steps that switch, probe rates or change size are taken on the buffers too.
SWITCHING = True
# Record every step of a full history the slow way, as a check.
REPLAY = False
# The steps one run of compiled steps holds before it hands them to the history. A run ends
# there and the next one begins where it ended, so that what a long solve holds in memory
# while it runs does not grow with its length. A full history keeps every step in any case.
HELD_STEPS = 32768


def matrix_cost(compiled):
    """Evaluations a new step matrix costs: one for each unknown by differences."""
    return compiled.jacobian_cost if EXACT else len(compiled.unknowns)


def _sets_value(sequence, entry, time_value):
    """True when ``Sequence._apply_command`` at ``time_value`` would set a command value; changes nothing."""
    if sequence._command_left_boundary is not None:
        return False
    if entry.condition_terms:
        active = bool(entry.is_active and entry.activation_time is not None)
    else:
        start = 0.0 if entry.activation_time is None else float(entry.activation_time)
        active = bool(entry.is_active) or time_value >= start or sequence._same_command_time(time_value, start)
    if not active:
        return False
    local_time = time_value - float(entry.activation_time or 0.0)
    raw_value = sequence._sample_command_trace(entry.trace, local_time)
    if sequence._is_missing(raw_value):
        return False
    return not sequence._is_missing(sequence._converted_command_value(entry, raw_value))


def _ever_active(sequence, entry, time_value):
    """True when a command is active at ``time_value`` or was before it; a command stays active."""
    if entry.condition_terms:
        return bool(entry.is_active and entry.activation_time is not None)
    start = 0.0 if entry.activation_time is None else float(entry.activation_time)
    return bool(entry.is_active) or time_value >= start or sequence._same_command_time(time_value, start)


class _Holder:
    """Plain attributes that compiled code keeps in slots."""


# The most unknowns the compiled step loop takes: its matrices are dense.
STEPPER_LIMIT = DENSE_LIMIT


class _NoLane(Exception):
    pass


class Lane:
    """Solves runs of plain steps of one compiled program."""

    # Network snapshots need not look inside.
    _holds_no_states = True

    def __init__(self, solver, cache, compiled, switches, recorded=None):
        """``recorded`` names the values to hold at every step: the network's tracked ones when None."""
        from fullflow.Engine.compiler import drivers
        from fullflow.Engine.compiler.program import CompileFailure
        from fullflow.Solvers import rates as rate_module

        self.solver = solver
        self._checked_entries = None
        self._probe_entries = {}
        self.probe_reason = None
        # Tries in a row that took no step, whether this call tried, and the steps Python then
        # takes untried; see ``operations.TRIES``.
        self.failed, self.tried, self.rest = 0, False, 0
        self.cache = cache
        self.compiled = compiled
        self.network = solver.network
        network = self.network
        step = solver.step_solver
        layout = compiled.layout
        components = tuple(cache.component_list)
        self.sequences = tuple(c for c in components if id(c) in compiled.component_drivers
                               and compiled.component_drivers[id(c)][0] is drivers.sequence)
        # An abort waits for a Sensor event or a set time; both end a run of plain steps.
        # A sample ends one too, and is taken by a single step.
        self.sampled = tuple(c for c in components if getattr(c, "_sample_enabled", False))
        if any(type(c).__name__ == "Sequence" and id(c) not in compiled.component_drivers for c in components):
            raise _NoLane("a Sequence runs in Python")
        from fullflow.Engine.runtime import solver_hooks

        if solver_hooks(cache):
            # The general loop calls such code after each step; a run of compiled steps cannot.
            raise _NoLane("a component has its own code for the solver to call between steps")
        if getattr(cache, "_active_sensor_balance_owner_ids", ()) or getattr(cache, "_direct_sensor_balance_owner_ids", ()):
            raise _NoLane("Sensor balances")
        self.events = tuple(switches.sequences)
        self.sensors = tuple(network.sensor_components())
        history = tuple(cache._history_state_refs)
        if any(type(state) is not State for state in history):
            raise _NoLane("history of a State-like value")
        self.history_states = history
        context = network.__dict__.get("_rate_context")
        self.rates = context
        self.nodes = tuple(context.nodes) if context is not None else ()
        if any(node.context is not context for node in self.nodes):
            raise _NoLane("a derivative of another network")
        self.recorded = recorded
        if recorded is None:
            tracked = []
            for entry in network.tracked_state_list:
                if entry["attributes"] is not None or entry["items"] is not None:
                    raise _NoLane("tracked attributes or items")
                tracked.append(entry["value"])
            self.tracked = tuple(tracked)
            self.tracked_names = tuple(entry["name"] for entry in network.tracked_state_list)
        else:
            # A history that keeps a few named values: only they are held.
            self.tracked = tuple(recorded)
            self.tracked_names = tuple(f"stored {index}" for index in range(len(recorded)))
        self.recorder = _Holder()
        self.memory = _Holder()
        self.memory.time = 0.0
        self.memory.now = 0.0
        self.memory.dt = 0.0
        self.memory.low_time = 0.0
        self.memory.high_time = 0.0
        self.memory.fraction = 0.0
        for index, sequence in enumerate(self.events):
            size = len(tuple(sequence._event_probe_inputs()))
            setattr(self.memory, f"guards_{index}", np.zeros(size))
            setattr(self.memory, f"inputs_{index}", np.zeros(size))
            # The guard inputs at the two ends of a stretch in which a switch is looked for.
            setattr(self.memory, f"low_{index}", np.zeros(size))
            setattr(self.memory, f"high_{index}", np.zeros(size))
            setattr(self.memory, f"use_{index}", 0.0)
        for index, sequence in enumerate(self.sampled):
            setattr(self.memory, f"samples_{index}", np.zeros(len(sequence._input_list)))
        for index, source in enumerate(self.tracked):
            value = network._safe_value(source) if recorded is None or is_state_like(source) else None
            if not isinstance(value, np.ndarray) and type(value) not in (float, int, bool, np.float64):
                raise _NoLane("a tracked value that is not a number or an array" if recorded is None
                              else "a stored value that is not a number or an array")
            setattr(self.recorder, f"value_{index}",
                    np.array(value, dtype=float) if isinstance(value, np.ndarray) else float(value))
        clock = network.time
        # Derivatives are compiled as they are read inside a step.
        saved = (context.trial, context.h) if context is not None else None
        if context is not None:
            context.trial = True
            if context.h is None:
                # Before the first step there is no step size yet; the code reads it when it runs.
                context.h = 1.0
        # A State nothing changes during the run, whose history the code never reads, is
        # shifted in Python after the run: copying a large table every step changes nothing.
        layout = compiled.layout
        still = {id(state) for state in compiled.unchanging(history)}
        shifted = tuple(state for state in history
                        if id(state) not in still or layout.find(state, "_previous") is not None
                        or layout.find(state, "_second_previous") is not None)
        self.shifted = shifted
        try:
            self.commands = compiled.entry(_apply_commands, [self.sequences])
            # The assumptions of the entries a rate probe runs.
            self.probe_contexts = [compiled.entry_contexts[-1]]
            # What accepting a step does, in three functions, so that a step Python directs can
            # handle a Sensor event between them: histories and commands, Sensor conditions,
            # then the tracked values. The compiled loop calls the three in a row.
            self.part_contexts = []
            self.commit = self._part(drivers.accept_step, [
                clock, (), shifted, context, self.nodes, self.sequences, (), (), self.recorder])
            self.sensing = self._part(drivers.accept_step, [
                clock, (), (), context, (), (), self.sensors, (), self.recorder]) if self.sensors else None
            self.record = self._part(drivers.record_all, [context, self.recorder, self.tracked])
            self.accept = compiled.entry(drivers.accept_in_parts, [
                clock, self.events, self.commit, self.sensing, self.record])
            self.predict = (compiled.entry(drivers.predict_events, [self.events, self.memory])
                            if self.events else None)
            # Locating an event reads the guard inputs after each trial step.
            self.inputs = None
            self.instant = None
            self.instant_tried = False
            self.first_history = solver.history
            if self.events:
                self.inputs = compiled.entry(drivers.event_inputs, [self.events, self.memory])
                self.trial_contexts = self.probe_contexts + [compiled.entry_contexts[-1]]
        except CompileFailure as failure:
            raise _NoLane(str(failure)) from None
        finally:
            if context is not None:
                context.trial, context.h = saved
        # Records that are formulas of other States, kept by compiled code for a full history.
        self.derived = derived_states(network)
        self.deriver = _Holder()
        self.derive = None
        try:
            for index, source in enumerate(self.derived):
                value = network._safe_value(source)
                setattr(self.deriver, f"value_{index}",
                        np.array(value, dtype=float) if isinstance(value, np.ndarray) else value)
            if self.derived:
                self.derive = compiled.entry(drivers.record_all, [context, self.deriver, self.derived])
        except (CompileFailure, TypeError, ValueError):
            self.derive = None
        self.derived_slots = ({id(state): layout.find(self.deriver, f"value_{index}")
                               for index, state in enumerate(self.derived)} if self.derive is not None else {})
        self.compiled_history = {id(state) for state in history
                                 if layout.find(state, "_previous") is not None}
        self.clock_slot = layout.find(clock, "_value")
        if self.clock_slot is None:
            raise _NoLane("the code does not read the time")
        self.now_slot = self.dt_slot = None
        if self.predict is not None:
            self.now_slot = layout.find(self.memory, "now").offset
            self.dt_slot = layout.find(self.memory, "dt").offset
        self.h_slot = layout.find(rate_module_view(context), "h") if context is not None else None
        # What components read as the step size.
        self.dt_slots = np.array([slot.offset for key, slot in layout.slots.items()
                                  if key[1] == "_transient_dt" and slot.buffer == "values"], dtype=np.intp)
        self.unknown_slots = np.array([layout.find(state, "_value").offset for state in compiled.unknowns])
        self.record_slots = [layout.find(self.recorder, f"value_{index}") for index in range(len(self.tracked))]
        self.types = []
        for slot, source in zip(self.record_slots, self.tracked):
            value = network._safe_value(source)
            kind = np.ndarray if isinstance(value, np.ndarray) else type(value)
            if kind in (bool, int) and slot is not None and slot.kind == "f":
                # A whole number or a truth value now, and a fraction at other steps, which a
                # component in Python gives it: the float it is at every step.
                kind = float
            self.types.append(kind)
        self.step = step
        self.controls = self._control_layout()
        self.switches = switches
        # Above the size of a dense matrix: the unknowns that share no row, for the matrix of a step.
        self.step_colors = None
        if len(compiled.unknowns) > DENSE_LIMIT:
            self.step_colors = step._compiled_colored(cache, compiled, compiled.rows)
        self.stepper = None
        self.stepper_reason = None
        self.attempt = self.settler = None
        self.attempt_reason = None
        self.settle_trivial = False
        self.special = None
        self.special_reason = None
        self.unfinished = None
        self.events_in_interval = 0
        self.last_issue = None
        if STEPPER:
            from .switching import Leave, Switching

            try:
                # Its entries add slots and stores, so they are made before the step loop is laid out.
                self.special = Switching(self) if SWITCHING else None
            except (Leave, _NoLane, CompileFailure) as failure:
                self.special_reason = str(failure)
        # Where a step's stored values sit, for a full history.
        stored = []
        for buffer in ("values", "previous", "second"):
            ranges = compiled.stored_ranges(buffer)
            stored.append(np.array([i for start, stop in ranges for i in range(start, stop)], dtype=np.int64))
        self.stored_index = tuple(stored)
        self.stored_width = sum(len(index) for index in stored)
        if STEPPER:
            try:
                self._build_stepper()
            except (_NoLane, CompileFailure) as failure:
                self.stepper_reason = str(failure)
            if self.special is not None and (self.attempt is None
                                             or (self.settler is None and not self.settle_trivial)):
                self.special, self.special_reason = None, (
                    self.attempt_reason or self.stepper_reason or "no compiled consistency solve")

    def get(self, name):
        """A copy of the step loop's array ``name``."""
        slot = self.work_slots[name]
        return self.compiled.buffers["work"][slot.offset:slot.offset + slot.size].reshape(slot.shape).copy()

    def put(self, name, value):
        slot = self.work_slots[name]
        if type(value) is np.ndarray and value.ndim == 1:
            self.compiled.buffers["work"][slot.offset:slot.offset + slot.size] = value
        else:
            self.compiled.buffers["work"][slot.offset:slot.offset + slot.size] = np.ravel(np.asarray(value, dtype=float))

    def _build_stepper(self):
        """The whole step loop as compiled code, for square systems with dense matrices."""
        from fullflow.Engine.compiler.context import value_kind
        from fullflow.Engine.compiler.program import CompileFailure
        from fullflow.Engine.newton import DENSE_LIMIT
        from . import stepping

        compiled, layout = self.compiled, self.compiled.layout
        n, m = len(compiled.unknowns), compiled.rows
        if n > STEPPER_LIMIT:
            # Its matrices are dense. A larger system has its steps taken on the compiled rows
            # with matrices that keep only the entries a row can have.
            raise _NoLane(f"more than {STEPPER_LIMIT} unknowns")
        if n != m or n == 0:
            raise _NoLane("the step matrix is not square")
        reason = compiled.python_in_loop()
        if reason is not None:
            raise _NoLane(reason)
        records = [offset for slot in self.record_slots for offset in range(slot.offset, slot.offset + slot.size)]
        capacity = 64
        columns = 5 + 2 * m + len(records)
        stored_column = columns
        columns += self.stored_width + 2 * n
        controls = max(len(self.controls), 1)
        work = _Holder()
        arrays = {
            "inputs": np.zeros(8), "flags": np.zeros(8), "stops": np.full(4, np.inf),
            "starts": np.full(8, np.inf), "lower": np.zeros(n), "upper": np.zeros(n), "mask": np.zeros(m),
            "model": np.zeros(4), "matrix": np.zeros((n, n)), "lu": np.zeros((n, n)), "raw": np.zeros((m, n)),
            "piv": np.zeros(n), "column": np.zeros(n), "row": np.zeros(m), "prior": np.zeros(n),
            "last": np.zeros(n), "oldest": np.zeros(n), "controls": np.zeros(controls),
            "outputs": np.zeros(4), "start": np.zeros(n), "x": np.zeros(n),
            "table": np.zeros((capacity, columns)),
            # One step attempt: what it is given and what it found.
            "trial": np.zeros(13), "guess": np.zeros(n), "residual": np.zeros(m), "fine": np.ones(n),
        }
        settle = self._settle_plan(stepping)
        if settle is not None:
            arrays.update({
                # ``base``: every unknown, then the value each unknown with an equation of its own keeps.
                "settle": np.zeros(7), "base": np.zeros(n + settle.pair_count),
                "settle_lower": np.zeros(settle.n),
                "settle_upper": np.zeros(settle.n), "settle_mask": np.zeros(settle.m),
                "settle_row": np.zeros(settle.m), "settle_residual": np.zeros(settle.m),
                # The matrix of the last consistency solve, used again while it still works.
                "settle_model": np.zeros(4), "settle_matrix": np.zeros((settle.n, settle.n)),
                "settle_lu": np.zeros((settle.n, settle.n)), "settle_piv": np.zeros(settle.n),
                "settle_column": np.zeros(settle.n), "settle_scale": np.zeros(settle.m),
                "settle_raw": np.zeros((settle.m, settle.n)),
            })
        for name, value in arrays.items():
            setattr(work, name, value)
            layout.slot(work, name, *value_kind(value), buffer="work")
        compiled._allocate()
        plan = stepping.Plan()
        plan.n, plan.m, plan.lanes = n, m, compiled.lanes
        plan.chunk_count = -(-n // compiled.lanes)
        plan.values_size = layout.sizes["values"]
        derivative = compiled.derivative if EXACT else None
        plan.tangent_starts = np.array([start for start, _ in compiled.tangent_ranges], dtype=np.int64)
        plan.tangent_stops = np.array([stop for _, stop in compiled.tangent_ranges], dtype=np.int64)
        plan.tangent_count = len(compiled.tangent_ranges)
        plan.previous_size = layout.sizes["previous"]
        plan.second_size = layout.sizes["second"]
        plan.exact = EXACT
        plan.plain, plan.derivative = compiled.plain, derivative
        plan.commands, plan.accept, plan.predict = self.commands, self.accept, self.predict
        plan.derive, plan.has_derive = self.derive, self.derive is not None
        plan.has_predict = self.predict is not None
        plan.clock = self.clock_slot.offset
        plan.h = self.h_slot.offset if self.h_slot is not None else -1
        # Whether the equations hold the step size other than as the time States are integrated
        # over: in a rate taken over the step, or read by a component.
        plan.holds_step = self.h_slot is not None or any(
            key[1] == "_transient_dt" for key in layout.slots)
        plan.now = self.now_slot if self.now_slot is not None else 0
        plan.dt = self.dt_slot if self.dt_slot is not None else 0
        plan.unknowns = np.array(self.unknown_slots, dtype=np.int64)
        plan.control_offsets = np.array([offset for _, _, offset in self.controls], dtype=np.int64)
        plan.sampled = tuple(flag == "sampled" for _, flag, _ in self.controls)
        plan.records = np.array(records, dtype=np.int64)
        plan.record_count = len(records)
        plan.capacity, plan.columns = capacity, columns
        plan.stop_count, plan.start_count = 4, 8
        plan.max_iterations = 12
        plan.rebuild_cost = float(compiled.jacobian_cost)
        # Only what compiled code stores to is kept to undo a failed step.
        for buffer in ("values", "previous", "second"):
            ranges = compiled.stored_ranges(buffer)
            setattr(plan, f"{buffer}_starts", np.array([start for start, _ in ranges], dtype=np.int64))
            setattr(plan, f"{buffer}_stops", np.array([stop for _, stop in ranges], dtype=np.int64))
            setattr(plan, f"{buffer}_count", len(ranges))
            widths = np.array([stop - start for start, stop in ranges], dtype=np.int64)
            setattr(plan, f"{buffer}_columns", stored_column + np.concatenate(([0], np.cumsum(widths)[:-1])).astype(np.int64))
            stored_column += int(widths.sum())
        plan.points_column = stored_column
        # Single attempts and consistency solves: the same matrices, at any step size.
        plan.held = False
        integrated = self._integrated_rows()
        plan.integrated_count = len(integrated[0]) if integrated is not None else -1
        if integrated is not None:
            plan.integrated_rows, plan.integrated_columns, plan.integrated_previous = integrated
        plan.settle = settle
        # The same plan for single steps, which weigh a new matrix at what it costs.
        plan.single = copy.copy(plan)
        plan.single.max_iterations = SINGLE_ITERATIONS
        plan.single.rebuild_cost = float(matrix_cost(compiled))
        sizes = dict(layout.sizes)
        kept = _plan_name(plan, [(name, layout.find(work, name)) for name in arrays])
        stepper = compiled.entry(stepping.run, [plan, work], kept("run"))
        attempt = settler = None
        try:
            attempt = compiled.entry(stepping.attempt, [plan, work], kept("attempt"))
            if settle is not None:
                settler = compiled.entry(stepping.settle, [plan, work], kept("settle"))
        except CompileFailure as failure:
            self.attempt_reason = str(failure)
        if dict(layout.sizes) != sizes:
            raise _NoLane("the step loop added slots after the buffers were sized")
        self.plan, self.work, self.stepper = plan, work, stepper
        self.attempt, self.settler = attempt, settler
        self.work_slots = {name: layout.find(work, name) for name in arrays}

    def _integrated_rows(self):
        """(rows, unknowns, previous slots) of integrated States that are their own unknowns, or None.

        A step of another size changes only these entries of the Jacobian.
        """
        compiled, cache, layout = self.compiled, self.cache, self.compiled.layout
        position = {id(state): j for j, state in enumerate(compiled.unknowns)}
        rows, columns, slots = [], [], []
        for i, item in enumerate(cache.transient_items):
            if item.force_steady or item.variable is not item.state:
                continue
            j = position.get(id(item.state))
            if j is None:
                continue
            slot = layout.find(item.state, "_previous")
            if slot is None or slot.buffer != "previous" or slot.size != 1:
                return None
            rows.append(i)
            columns.append(j)
            slots.append(slot.offset)
        return (np.array(rows, dtype=np.int64), np.array(columns, dtype=np.int64),
                np.array(slots, dtype=np.int64))

    def _settle_plan(self, stepping):
        """What a compiled consistency solve knows, or None when Python solves them."""
        compiled, cache, solver = self.compiled, self.cache, self.solver
        entry = cache.__dict__.get("_compiled_transient")
        if entry is None or compiled.consistency_rows is None:
            return None
        items = cache.transient_items
        fixed = {id(item.variable) for item in items if not item.force_steady and item.variable is item.state}
        variables = tuple(state for state in cache.iteration_variables if id(state) not in fixed)
        indices = tuple(i for i, item in enumerate(items) if id(item.variable) not in fixed or item.force_steady)
        rows = compiled.consistency_rows
        place = {id(state): j for j, state in enumerate(compiled.unknowns)}
        if compiled.consistency_indices != indices or any(id(state) not in place for state in variables):
            return None
        self.settle_variables = variables
        # Without an unknown to solve, a consistency solve only evaluates the point.
        self.settle_trivial = not variables
        if not variables or len(variables) != rows:
            return None
        try:
            colored = self.switches.consistency._colored(cache, entry[0], indices, variables, len(variables), rows)
        except Exception:
            return None
        if colored.sparse:
            return None
        settle = stepping.Plan()
        settle.held = True
        settle.n, settle.m, settle.full = len(variables), rows, len(compiled.unknowns)
        settle.columns = np.array([place[id(state)] for state in variables], dtype=np.int64)
        settle.plain = compiled.plain
        settle.color_count = len(colored.colors)
        settle.color_starts = np.concatenate(([0], np.cumsum([len(group) for group in colored.colors]))).astype(np.int64)
        settle.color_columns = np.concatenate([np.asarray(group, dtype=np.int64) for group in colored.colors]
                                              or [np.zeros(0, dtype=np.int64)])
        settle.pattern = np.asarray(colored.pattern, dtype=float)
        settle.rebuild_cost = float(len(colored.colors))
        settle.max_iterations = 20
        settle.integrated_count = -1
        # Balance equations with an unknown of their own, which may keep its value in a solve; see ``carried``.
        from . import carried

        found, count = carried.pairs(cache, variables, indices)
        self.settle_pairs = found if count == rows else ()
        settle.pair_count = len(self.settle_pairs)
        settle.pair_rows = np.array([row for row, _ in self.settle_pairs], dtype=np.int64)
        settle.pair_columns = np.array([column for _, column in self.settle_pairs], dtype=np.int64)
        self.settle_fixed = tuple(item.state for item in items
                                  if not item.force_steady and item.variable is item.state)
        self.settle_mask = np.array([items[i].force_steady for i in indices] + [True] * (rows - len(indices)),
                                    dtype=float)
        return settle

    # ---- Running ------------------------------------------------------------------
    def run(self, t_final, nominal_dt, rtol, breakpoints, summary, history, settings=None,
            state_settings=None, plain=True, statistics=False, accuracy=None):
        """Solve steps from the network's time on the buffers; returns how many were accepted.

        ``plain`` False starts with a single step instead of a run of plain ones.
        ``statistics`` prints the progress line of each accepted step when the run ends.
        ``accuracy`` is the ``accurate.Control`` of a run that takes every step with its error
        held below a fraction of each value.
        ``unfinished``, ``events_in_interval``, ``last_issue`` and ``sensor_events``
        then hold what the general loop carries from one step to the next.
        """
        self.settings = settings
        self.unfinished, self.events_in_interval, self.last_issue = None, 0, None
        self.statistics = statistics
        self.sensor_events = False
        if not ENABLED:
            return 0
        if self.rest:
            # The code took none of the last steps it was tried on; see ``operations.TRIES``.
            self.rest -= 1
            return 0
        if self.step._rest:
            # Its rows handed their points to Python at the last steps: Python takes this one.
            return 0
        self.tried = False
        context = self.rates
        saved = (context.trial, context.h) if context is not None else None
        if saved is not None and not saved[0] and saved[1] is not None:
            # Inside a step, derivatives are differences over the step.
            context.trial = True
        taken = 0
        try:
            special = (self.special is not None and self.stepper is not None
                       and settings is not None and state_settings is not None)
            if self.sampled and not special:
                return 0
            if accuracy is not None:
                if saved is not None:
                    context.trial = saved[0]
                if special:
                    self.accuracy_reason = self.special.prepare_accuracy()
                    if self.accuracy_reason is None and self._ready_special(nominal_dt, state_settings):
                        taken = self._compiled_steps(t_final, nominal_dt, rtol, breakpoints, summary, history,
                                                     plain=False, accuracy=accuracy)
            elif plain and self._ready(nominal_dt):
                steps = self._compiled_steps if self.stepper is not None else self._steps
                taken = steps(t_final, nominal_dt, rtol, breakpoints, summary, history)
            elif special:
                if saved is not None:
                    context.trial = saved[0]
                if self._ready_special(nominal_dt, state_settings):
                    taken = self._compiled_steps(t_final, nominal_dt, rtol, breakpoints, summary, history,
                                                 plain=False)
        finally:
            if not taken and saved is not None:
                context.trial, context.h = saved
        if taken:
            # The code took steps: what it handed to Python before them was not in a row with what follows.
            self.failed = 0
            self.step._handed = 0
        elif self.tried:
            self.failed += 1
            self.rest = rest_after(self.failed)
        return taken

    def _ready_special(self, nominal_dt, state_settings):
        """Whether single steps can be taken on the buffers from here."""
        from fullflow.Engine.runtime import compiled_program, entries_checked, forget_compiled

        cache, compiled, context = self.cache, self.compiled, self.rates
        if self.solver._cache() is not cache:
            return False
        if context is not None and (context.hold or context.linear is not None):
            return False
        if cache.__dict__.get("_unfit_entries") is compiled:
            # Found out of date earlier in this solve and kept all the same: Python takes the steps.
            return False
        if cache.__dict__.get("_checked_compiled") is not compiled or not entries_checked(cache, compiled):
            # Every assumption is checked once per solve, as the first general step does.
            if compiled_program(cache, state_settings.max_passes, state_settings.tolerance,
                                nominal_dt) is not compiled:
                return False
            if not compiled.assumptions_hold(True):
                # The residual fits the model and an entry does not. The code is given up, to be
                # made again with what changed read as it runs; where it is kept, its entries
                # stay unused until the next solve looks again.
                if not forget_compiled(cache, compiled):
                    cache._unfit_entries = compiled
                return False
            cache._entries_checked = compiled
            self._checked_entries = shared_arrays.sharing(compiled)
            return True
        return compiled.assumptions_hold(False)

    def _ready(self, nominal_dt):
        step, cache, compiled, switches = self.step, self.cache, self.compiled, self.switches
        if cache.__dict__.get("_checked_compiled") is not compiled:
            return False
        if self.solver._cache() is not cache:
            return False
        # Commands waiting for a Sensor event need nothing here: an event ends the run.
        # A right-hand limit only changes requests at its own event time.
        now = float(self.network.time.value)
        if any(event_time >= now - switches._time_resolution(now, event_time)
               for event_time, _ in switches._right_limits.values()):
            return False
        if self.events:
            history = switches._guard_history
            if history is None or any(sequence not in history[1] for sequence in self.events):
                return False
        context = self.rates
        if context is not None and (context.hold or context.linear is not None or not context.trial
                                    or context.h is None):
            return False
        if step._accepted_step_x is None or step._accepted_residual_count is None:
            return False
        model = step._engine_jacobian
        if model is not None and not abs(nominal_dt - model.dt) <= 0.3 * model.dt:
            return False
        # While nothing but compiled code changes the model, the assumptions that
        # only the model's own code could break need checking once per solve.
        sharing = shared_arrays.sharing(compiled)
        every = sharing is None or self._checked_entries != sharing
        if not all(c.guards_hold(every) for c in compiled.entry_contexts):
            return False
        self._checked_entries = sharing
        if every:
            cache._entries_checked = compiled
        return True

    def _steps(self, t_final, nominal_dt, rtol, breakpoints, summary, history):
        switches = self.switches
        from fullflow.Engine.newton import JacobianModel, NewtonFailure, newton_solve

        solver, step, cache, compiled, network = self.solver, self.step, self.cache, self.compiled, self.network
        buffers = compiled.buffers
        values = buffers["values"]
        t = float(network.time.value)
        if not compiled.load(nominal_dt, every=False) or compiled.layout.soft_failed:
            return 0
        self.tried = True
        context = self.rates
        if context is not None and self.h_slot is not None:
            values[self.h_slot.offset] = context.h
        if self.events:
            memory = self.memory
            last_time, guards = switches._guard_history
            memory.time = last_time
            values[compiled.layout.find(memory, "time").offset] = last_time
            for index, sequence in enumerate(self.events):
                slot = compiled.layout.find(memory, f"guards_{index}")
                values[slot.offset:slot.offset + slot.size] = guards[sequence]
        key = (id(cache), getattr(cache, "version", None),
               tuple(id(state) for state in cache.iteration_variables), compiled.rows)
        mask = np.ones(compiled.rows, dtype=bool)
        for i, item in enumerate(cache.transient_items):
            mask[i] = bool(item.force_steady)
        lower, upper = cache.lower_bound_array(), cache.upper_bound_array()
        controls = self.controls
        previous_x = step._previous_step_x
        accepted_x = step._accepted_step_x
        accepted_dt = step._accepted_step_dt
        accepted_time = step._accepted_step_time
        accepted_controls = step._accepted_control_values
        older = step._older_step
        model = step._engine_jacobian
        scale_step = getattr(step, "_engine_scale_step", None)
        work = step.work_statistics
        engine = step.engine_statistics
        steps = []
        saved = None
        stop_tolerance = None
        while True:
            # The step the general loop would take, if it is plain.
            current = t
            target = min(current + nominal_dt, t_final)
            tolerance = 1.0e-12 * max(1.0, abs(current), abs(target))
            for point in breakpoints:
                if point <= current + tolerance:
                    continue
                if point <= target + tolerance:
                    target = None
                break
            if target is None:
                break
            dt_step = target - current
            t_new = min(current + dt_step, t_final)
            tolerance = 1.0e-12 * max(1.0, abs(current), abs(t_final))
            # The step that ends the run, or would leave less than the shortest step of it, is not plain.
            if t_final - t_new <= max(tolerance, switches.shortest) or t_new >= t_final:
                break
            dt = t_new - current
            if any(start > current + switches._time_resolution(start, current)
                   and abs(start - t_new) <= switches._time_resolution(start, t_new)
                   for _, start in switches._starts):
                break
            saved = (values.copy(), buffers["previous"].copy(), buffers["second"].copy())
            buffers["scalars"][0] = dt
            if self.h_slot is not None:
                values[self.h_slot.offset] = dt
            if self.predict is not None:
                # Asked at the time the step starts from: a Sequence may read the time among its inputs.
                values[self.now_slot] = current
                values[self.dt_slot] = dt_step
                if not compiled.call_entry(self.predict):
                    self._restore(saved)
                    break
            values[self.clock_slot.offset] = t_new
            if not compiled.call_entry(self.commands):
                self._restore(saved)
                break
            x0 = values[self.unknown_slots]
            current_controls = self._control_values(controls, values)
            guess = self._predict(x0, current, dt, previous_x, accepted_x, accepted_dt, accepted_time,
                                  accepted_controls, current_controls, older, lower, upper)
            start = x0 if guess is None else guess
            calls = [0]
            builds_here = [0]
            model_before = _copy_model(model)
            scale_before = scale_step

            def fun(x):
                calls[0] += 1
                residual = compiled.residual(x)
                if residual is None:
                    raise NewtonFailure("a point needs Python")
                work["residual_calls"] += 1
                return residual

            def model_getter(x, r, force):
                nonlocal model, scale_step
                if not force and model is not None and model.key == key:
                    if abs(dt - model.dt) <= 0.3 * model.dt:
                        return model, False
                    raise NewtonFailure("the step size moved")
                if self.step_colors is not None:
                    # A large system: one evaluation for each group of unknowns that share no row.
                    try:
                        found = self.step_colors.build(compiled.residual, x, r, lower, upper)
                    except NewtonFailure:
                        found = None
                    if found is not None and compiled.residual(x) is None:
                        found = None
                    result = None if found is None else (r, found)
                    calls[0] += len(self.step_colors.colors)
                    work["residual_calls"] += len(self.step_colors.colors)
                elif EXACT:
                    result = compiled.jacobian(x)
                else:
                    # The differences the compiled loop takes; their evaluations count as the step's.
                    found = compiled.difference_jacobian(x, r, upper)
                    result = None if found is None else (r, found)
                    calls[0] += len(x)
                    work["residual_calls"] += len(x)
                if result is None:
                    raise NewtonFailure("a point needs Python")
                engine["compiled_jacobians"] += 1
                work["newton_jacobian_builds"] += 1
                row_scale = model.row_scale if model is not None and scale_step == (t_new, key) else None
                import warnings
                with np.errstate(all="ignore"), warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    built = JacobianModel.from_jacobian(result[1], x, mask, dt, key, row_scale)
                built.raw = result[1]
                built.mask = mask
                model = built
                scale_step = (t_new, key)
                builds_here[0] += 1
                return model, True

            began = time.perf_counter()
            counts = (work["residual_calls"], work["newton_jacobian_builds"], engine["compiled_jacobians"])
            try:
                x, r, iterations, builds = newton_solve(
                    fun, start, rtol=rtol, lower=lower, upper=upper, model_getter=model_getter,
                    rebuild_cost=compiled.jacobian_cost if self.step_colors is None else len(self.step_colors.colors))
            except NewtonFailure:
                work["residual_calls"], work["newton_jacobian_builds"], engine["compiled_jacobians"] = counts
                model, scale_step = model_before, scale_before
                self._restore(saved)
                break
            if not compiled.call_entry(self.accept) or (
                    history.mode == "full" and self.derive is not None and not compiled.call_entry(self.derive)
            ) or not compiled.kept_fixed():
                work["residual_calls"], work["newton_jacobian_builds"], engine["compiled_jacobians"] = counts
                model, scale_step = model_before, scale_before
                self._restore(saved)
                break
            elapsed = time.perf_counter() - began
            work["implicit_step_calls"] += 1
            work["newton_attempts"] += 1
            row = np.concatenate([values[slot.offset:slot.offset + slot.size] for slot in self.record_slots]
                                 or [np.zeros(0)])
            stored = (np.concatenate([values[self.stored_index[0]], buffers["previous"][self.stored_index[1]],
                                      buffers["second"][self.stored_index[2]]])
                      if history.mode == "full" else None)
            scales = model.row_scale if model.row_scale is not None else np.full(len(r), np.nan)
            steps.append((t_new, dt, calls[0], builds, iterations, r, scales, elapsed, row, stored,
                          np.array(start, dtype=float), x.copy()))
            consistent = (previous_x is not None and accepted_x is not None and accepted_dt is not None
                          and accepted_x.shape == x0.shape and np.array_equal(accepted_x, x0))
            older = (previous_x, accepted_dt) if consistent else None
            previous_x = x0.copy()
            accepted_x = values[self.unknown_slots].copy()
            accepted_time = t_new
            accepted_dt = dt
            # Controls as the accepted step leaves them, after held commands are committed.
            committed = self._control_values(controls, values)
            if accepted_controls is not None and step._controls_changed(accepted_controls, committed):
                step._one_sided_recovery_steps = 16
            elif step._one_sided_recovery_steps:
                step._one_sided_recovery_steps -= 1
            accepted_controls = committed
            t = t_new
            if len(steps) >= HELD_STEPS and history.mode != "full":
                # Enough steps to hand over; the next run begins here.
                break
        if not steps:
            return 0
        full = history.mode == "full"
        column = lambda index, kind=float: np.array([line[index] for line in steps], dtype=kind)
        steps = Steps(column(0), column(1), column(2, np.int64), column(3, np.int64), column(4, np.int64),
                      np.array([line[5] for line in steps]).reshape(len(steps), -1),
                      np.array([line[6] for line in steps]).reshape(len(steps), -1), column(7),
                      np.array([line[8] for line in steps]).reshape(len(steps), -1),
                      np.array([line[9] for line in steps]) if full else None,
                      np.array([line[10] for line in steps]) if full else None,
                      np.array([line[11] for line in steps]) if full else None,
                      steps[-1][10], steps[-1][11])
        self._finish(steps, model, scale_step, previous_x, accepted_x, accepted_dt, accepted_time,
                     accepted_controls, older, summary, history)
        return len(steps)

    def _compiled_steps(self, t_final, nominal_dt, rtol, breakpoints, summary, history, plain=True,
                        accuracy=None):
        """``_steps`` with the step loop in compiled code, and the steps between its runs taken singly."""
        from fullflow.Engine.newton import JacobianModel
        from . import stepping

        switches, step, cache, compiled = self.switches, self.step, self.cache, self.compiled
        layout, buffers = compiled.layout, compiled.buffers
        values = buffers["values"]
        n, m = len(compiled.unknowns), compiled.rows
        t = float(self.network.time.value)
        if not compiled.load(nominal_dt, every=False) or layout.soft_failed:
            return 0
        self.tried = True
        # Components read the step size the loop takes, whatever the step before it was.
        values[self.dt_slots] = nominal_dt
        context = self.rates
        if context is not None and self.h_slot is not None and context.h is not None:
            values[self.h_slot.offset] = context.h
        if self.events and plain:
            memory = self.memory
            last_time, guards = switches._guard_history
            memory.time = last_time
            values[layout.find(memory, "time").offset] = last_time
            for index, sequence in enumerate(self.events):
                slot = layout.find(memory, f"guards_{index}")
                values[slot.offset:slot.offset + slot.size] = guards[sequence]
        key = (id(cache), getattr(cache, "version", None),
               tuple(id(state) for state in cache.iteration_variables), compiled.rows)
        slots = self.work_slots

        arrays = buffers["work"]

        def put(name, value):
            slot = slots[name]
            arrays[slot.offset:slot.offset + slot.size] = np.ravel(np.asarray(value, dtype=float))

        def get(name):
            slot = slots[name]
            return arrays[slot.offset:slot.offset + slot.size].reshape(slot.shape).copy()

        prior, last = step._previous_step_x, step._accepted_step_x
        old_dt, last_time = step._accepted_step_dt, step._accepted_step_time
        older = step._older_step
        controls = step._accepted_control_values
        layout_keys = tuple((key_, flag) for key_, flag, _ in self.controls)
        if controls is None:
            control_state, control_values = 0.0, np.zeros(max(len(self.controls), 1))
        elif tuple(item[:2] for item in controls) == layout_keys:
            control_state = 1.0
            control_values = np.array([item[2] for item in controls] or [0.0], dtype=float)
        else:
            control_state, control_values = 2.0, np.zeros(max(len(self.controls), 1))
        fits = lambda array: array is not None and np.shape(array) == (n,)
        has_older = older is not None and fits(older[0]) and older[1] is not None
        flags = np.zeros(8)
        flags[stepping.FULL_HISTORY] = history.mode == "full"
        flags[stepping.HAS_PRIOR] = fits(prior)
        flags[stepping.HAS_LAST] = fits(last)
        flags[stepping.HAS_LAST_DT] = old_dt is not None
        flags[stepping.HAS_LAST_TIME] = last_time is not None
        flags[stepping.CONTROLS] = control_state
        flags[stepping.HAS_OLDER] = has_older
        flags[stepping.RECOVERY] = step._one_sided_recovery_steps
        put("inputs", [t, t_final, nominal_dt, rtol, old_dt if old_dt is not None else 0.0,
                       last_time if last_time is not None else 0.0, older[1] if has_older else 0.0,
                       switches.shortest])
        put("flags", flags)
        put("stops", self._stops(t, breakpoints))
        tolerance = 1.0e-12 * max(1.0, abs(t))
        begins = sorted(float(begin) for _, begin in switches._starts if begin > t - tolerance)[:8]
        put("starts", begins + [np.inf] * (8 - len(begins)))
        put("lower", cache.lower_bound_array())
        put("upper", cache.upper_bound_array())
        put("mask", [bool(item.force_steady) for item in cache.transient_items][:m]
            + [True] * max(0, m - len(cache.transient_items)))
        model = step._engine_jacobian
        scale_step = getattr(step, "_engine_scale_step", None)
        usable = (model is not None and model.key == key and model.updates is None
                  and np.shape(model.matrix) == (n, n))
        state = np.zeros(4)
        state[stepping.SCALE_TIME] = (scale_step[0] if scale_step is not None and scale_step[1] == key
                                      else np.nan)
        if usable:
            state[stepping.HAS], state[stepping.DT], state[stepping.AGE] = 1.0, model.dt, model.age
            put("matrix", model.matrix)
            put("lu", np.asarray(model.lu[0]).T)
            put("piv", model.lu[1])
            put("column", model.column_scale)
            put("row", model.row_scale)
            put("raw", model.raw if model.raw is not None else np.zeros((m, n)))
        put("model", state)
        put("prior", prior if fits(prior) else np.zeros(n))
        put("last", last if fits(last) else np.zeros(n))
        put("oldest", older[0] if has_older else np.zeros(n))
        put("controls", control_values)

        rows = []
        # For each row, whether a consistency solve was the last evaluation of its step: components
        # then read no step size, as after such a solve in Python.
        settled = []
        residuals = builds = looped = 0
        full = history.mode == "full"
        place = 5 + 2 * m
        records = place + sum(slot.size for slot in self.record_slots)
        points = records + self.stored_width
        # Without a full history a step's stored values are not kept: the rows end at the tracked ones.
        self.row_width = points + 2 * n if full else records
        began = time.perf_counter()
        # Steps the loop does not take are taken on the buffers one at a time.
        special = self.special if self.settings is not None else None
        if special is not None:
            special.begin(full)
            if accuracy is not None and not special.start_accuracy(accuracy):
                special.reason = "the first commands need Python"
                return 0
        by_special = False
        held = 0
        # The steps begin here, for how long they still take; see ``Transient.left``.
        self.solver.began(t)
        while True:
            if compiled.quick:
                # No compiled code is running here, so this is where it can be replaced.
                compiled.ran(left=self.solver.left(float(values[self.clock_slot.offset]), t_final))
            if held >= HELD_STEPS and not full and (special is None or special.unfinished is None):
                # Enough steps to hand over; the next run begins here.
                break
            if plain:
                keep = (values.copy(), buffers["previous"].copy(), buffers["second"].copy(),
                        self._loop_memory() if compiled.python_steps else None)
                if not compiled.call_entry(self.stepper) or not compiled.kept_fixed():
                    # The loop itself stopped with an error, or a component in Python changed what the
                    # code took as fixed: these steps are as if they had not been tried, and Python
                    # solves them.
                    self._restore(keep)
                    break
                outputs = get("outputs")
                count, reason = int(outputs[0]), int(outputs[1])
                residuals += int(outputs[2])
                builds += int(outputs[3])
                if count:
                    # Only the rows this call filled: the table is large.
                    slot = slots["table"]
                    width = slot.shape[1]
                    rows.append(arrays[slot.offset:slot.offset + count * width].reshape(count, width)[
                        :, :self.row_width].copy())
                    settled.extend([False] * count)
                    looped += count
                    held += count
                    by_special = False
                    if special is not None and self.events:
                        switches._guard_history = self._guard_memory()
                if reason == stepping.FULL:
                    continue
                if special is None:
                    break
            now = float(get("inputs")[0])
            if not now < t_final:
                break
            row = special.step(now, t_final, nominal_dt, rtol, breakpoints, self.settings)
            if row is None:
                break
            rows.append(row[None, :])
            settled.append(bool(special.settled))
            held += 1
            by_special = True
            if special.sensor_events:
                # Commands a Sensor event started change the times steps must end at.
                self.sensor_events = True
                breakpoints = self.solver._collect_sequence_breakpoints()
                if self.network.next_sequence_abort_time(float(row[0])) is not None:
                    break
            if full and special.changed:
                # A full history keeps this point with its note, as the last of the run.
                break
            plain = accuracy is None and self._plain_next(float(row[0]), nominal_dt, breakpoints)
        if compiled.quick:
            # The run may be the last of the process: its time is counted, and no build is asked for.
            compiled.ran(ending=True)
        if not rows:
            return 0
        elapsed = (time.perf_counter() - began) / sum(len(part) for part in rows)
        table = np.concatenate(rows)
        work, engine = step.work_statistics, step.engine_statistics
        work["residual_calls"] += residuals
        work["newton_jacobian_builds"] += builds
        engine["compiled_jacobians"] += builds
        # Single steps counted their own attempts.
        work["implicit_step_calls"] += looped
        work["newton_attempts"] += looped
        steps = Steps(
            table[:, 0], table[:, 1], table[:, 2].astype(np.int64), table[:, 3].astype(np.int64),
            table[:, 4].astype(np.int64), table[:, 5:5 + m], table[:, 5 + m:5 + 2 * m],
            np.full(len(table), elapsed), table[:, place:records],
            table[:, records:points] if full else None,
            table[:, points:points + n] if full else None, table[:, points + n:points + 2 * n] if full else None,
            get("start"), get("x"), np.array(settled, dtype=bool))
        state = get("model")
        if state[stepping.HAS]:
            model = object.__new__(JacobianModel)
            model.lu = (np.asfortranarray(get("lu").T), get("piv").astype(np.int32))
            model.matrix = get("matrix")
            model.column_scale = get("column")
            model.row_scale = get("row")
            model.dt = float(state[stepping.DT])
            model.key = key
            model.age = int(state[stepping.AGE])
            model.updates = None
            model.raw = get("raw")
            model.mask = get("mask").astype(bool)
            if math.isfinite(state[stepping.SCALE_TIME]):
                scale_step = (float(state[stepping.SCALE_TIME]), key)
        flags = get("flags")
        inputs = get("inputs")
        step._one_sided_recovery_steps = int(flags[stepping.RECOVERY])
        accepted_controls = tuple((key_, flag, float(value)) for (key_, flag, _), value
                                  in zip(self.controls, get("controls")))
        older = (get("oldest"), float(inputs[6])) if flags[stepping.HAS_OLDER] else None
        adjust = (lambda: self._after_special(flags, by_special)) if special is not None else None
        if special is not None:
            special.end_accuracy()
        # What the last step changed outside the buffers, where a full history ends its run at it.
        self._held_before = special.before if special is not None and by_special and full else []
        return self._finish(steps, model, scale_step, get("prior"), get("last"), float(inputs[4]),
                            float(inputs[5]), accepted_controls, older, summary, history,
                            guards=not by_special, adjust=adjust)

    def _stops(self, now, breakpoints):
        """The next times a plain step must not cross: Sequence breakpoints and samples."""
        tolerance = 1.0e-12 * max(1.0, abs(now))
        ahead = [float(p) for p in breakpoints if p > now - tolerance][:4]
        for sequence in self.sampled:
            due = sequence.next_sample_time()
            if due is not None:
                ahead.append(float(due))
        ahead = sorted(ahead)[:4]
        return ahead + [np.inf] * (4 - len(ahead))

    def _guard_memory(self):
        """(time, guard inputs of each event Sequence) the compiled loop last kept."""
        layout, values = self.compiled.layout, self.compiled.buffers["values"]
        guards = {}
        for index, sequence in enumerate(self.events):
            slot = layout.find(self.memory, f"guards_{index}")
            guards[sequence] = tuple(float(v) for v in values[slot.offset:slot.offset + slot.size])
        return float(values[layout.find(self.memory, "time").offset]), guards

    def _plain_next(self, now, nominal_dt, breakpoints):
        """Make the compiled loop ready for the step from ``now``; False when it cannot take it."""
        special, switches = self.special, self.switches
        layout, values = self.compiled.layout, self.compiled.buffers["values"]
        if special.unfinished is not None:
            return False
        if any(event_time >= now - switches._time_resolution(now, event_time)
               for event_time, _ in switches._right_limits.values()):
            return False
        if self.events:
            history = switches._guard_history
            if history is None or any(sequence not in history[1] for sequence in self.events):
                return False
            values[layout.find(self.memory, "time").offset] = history[0]
            for index, sequence in enumerate(self.events):
                slot = layout.find(self.memory, f"guards_{index}")
                values[slot.offset:slot.offset + slot.size] = history[1][sequence]
        tolerance = 1.0e-12 * max(1.0, abs(now))
        self.put("stops", self._stops(now, breakpoints))
        begins = sorted(float(begin) for _, begin in switches._starts if begin > now - tolerance)[:8]
        self.put("starts", begins + [np.inf] * (8 - len(begins)))
        # Components read the step size the loop takes.
        values[special.dt_slots] = nominal_dt
        return True

    def _after_special(self, flags, by_special):
        """What the general loop and the step solver hold after steps taken by ``special``."""
        from . import stepping

        special, step = self.special, self.step
        if not flags[stepping.HAS_PRIOR]:
            step._previous_step_x = None
        if not flags[stepping.HAS_LAST]:
            step._accepted_step_x = None
            step._accepted_step_ids = None
            step._accepted_step_version = None
            step._accepted_residual_count = None
            step._accepted_equation_scales = None
        if not flags[stepping.HAS_LAST_DT]:
            step._accepted_step_dt = None
        if not flags[stepping.HAS_LAST_TIME]:
            step._accepted_step_time = None
        if flags[stepping.CONTROLS] != 1.0:
            step._accepted_control_values = None
        self.unfinished, self.events_in_interval = special.unfinished, special.events_in_interval
        if by_special:
            if special.settled:
                # A consistency solve was the last evaluation.
                self.cache.set_transient_context(dt=0.0)
            if special.changed:
                self.last_issue = "An event or operating mode changed at this timestep."
            if self.rates is not None:
                self.rates.trial = False
                self.rates.hold = {}

    # ---- Rate probes ---------------------------------------------------------------------
    def probe_samples(self, bases, t0, h0, points, rtol):
        """Values of ``bases`` after one uncommitted step of k * h0 from ``t0``, for k = 1..points.

        The steps run in the buffers from the network's current values and leave
        the network as it was. None when a step needs Python; nothing has changed then.
        """
        compiled, cache, step, switches, context = self.compiled, self.cache, self.step, self.switches, self.rates
        if not ENABLED or context is None or self.solver._cache() is not cache:
            self.probe_reason = "engine off"
            return None
        if getattr(step, "_active_compiled", None) is not None:
            self.probe_reason = "not ready"
            return None
        # Every assumption is checked once per solve, as for a step.
        every = cache.__dict__.get("_checked_compiled") is not compiled
        # Making the reader can grow the buffers: take them after it.
        entry, slots = self._probe_reader(bases)
        layout, buffers = compiled.layout, compiled.buffers
        if slots is None:
            self.probe_reason = "bases"
            return None
        end = t0 + points * h0
        if any(t0 + switches._time_resolution(start, t0) < start
               <= end + switches._time_resolution(start, end) for _, start in switches._starts):
            self.probe_reason = "command start"
            return None
        values = buffers["values"]
        saved = (context.trial, context.h)
        # As each step sets it: derivatives are differences over the step.
        context.trial, context.h = True, h0
        try:
            contexts = self.probe_contexts + ([self._probe_entries[tuple(map(id, bases))][2]]
                                              if entry is not None else [])
            if not all(c.guards_hold(every or not self._entries_checked()) for c in contexts):
                self.probe_reason = "guards"
                return None
            if not compiled.load(h0, every=every) or layout.soft_failed:
                self.probe_reason = "load"
                return None
            cache._checked_compiled = compiled
            keep = (values.copy(), buffers["previous"].copy(), buffers["second"].copy())
            lower, upper = cache.lower_bound_array(), cache.upper_bound_array()
            samples = []
            for k in range(1, points + 1):
                dt = k * h0
                t_new = t0 + dt
                values[self.clock_slot.offset] = t_new
                buffers["scalars"][0] = dt
                if self.h_slot is not None:
                    values[self.h_slot.offset] = dt
                # Like run_once, a probe step does not look for events.
                if not compiled.call_entry(self.commands):
                    self.probe_reason = "commands"
                    return None
                x0 = values[self.unknown_slots]
                guess = None
                if step._accepted_residual_count is not None and not all(
                        item.force_steady for item in cache.transient_items):
                    guess = self._predict(x0, t0, dt, step._previous_step_x, step._accepted_step_x,
                                          step._accepted_step_dt, step._accepted_step_time,
                                          step._accepted_control_values,
                                          self._control_values(self.controls, values),
                                          step._older_step, lower, upper)
                if not self._newton(x0 if guess is None else guess, t_new, dt, rtol, lower, upper, x0, True):
                    self.probe_reason = "newton"
                    return None
                if entry is not None and not compiled.call_entry(entry):
                    self.probe_reason = "reader"
                    return None
                samples.append([values[slot.offset:slot.offset + slot.size].reshape(slot.shape).copy()
                                if slot.shape else float(values[slot.offset]) for slot in slots])
                self._restore(keep)
            if not compiled.kept_fixed():
                # A component in Python changed what the code took as fixed while the steps were taken.
                self.probe_reason = "guards"
                return None
            return samples
        finally:
            context.trial, context.h = saved

    def _probe_reader(self, bases):
        """(entry or None, slots) that give the values of ``bases`` in the buffers.

        Bases the code does not hold as values are computed by an entry made
        once for them. Slots are None when neither works.
        """
        compiled, layout = self.compiled, self.compiled.layout
        slots = [layout.find(base, "_value") if type(base) is State else None for base in bases]
        if all(slot is not None and slot.buffer == "values" and slot.kind == "f" for slot in slots):
            return None, slots
        key = tuple(id(base) for base in bases)
        found = self._probe_entries.get(key)
        if found is None:
            from fullflow.Engine.compiler import drivers
            from fullflow.Engine.compiler.program import CompileFailure

            holder = _Holder()
            context = self.rates
            saved = (context.trial, context.h)
            context.trial = True
            try:
                for index, base in enumerate(bases):
                    value = self.network._safe_value(base)
                    if not isinstance(value, (float, np.ndarray)):
                        raise TypeError("a value that is not a number")
                    setattr(holder, f"value_{index}",
                            np.array(value, dtype=float) if isinstance(value, np.ndarray) else value)
                entry = compiled.entry(drivers.record_all, [context, holder, list(bases)])
                found = (entry, [layout.find(holder, f"value_{index}") for index in range(len(bases))],
                         compiled.entry_contexts[-1])
            except (CompileFailure, TypeError, ValueError):
                found = (None, None, None)
            finally:
                context.trial, context.h = saved
            # Holds the bases alive, so their ids name them.
            self._probe_entries[key] = found + (tuple(bases),)
        return found[0], found[1]

    def _newton(self, start, t_new, dt, rtol, lower, upper, accepted, ahead=False):
        """Solve the step in the buffers from ``start``, as run_once does; False when it needs Python.

        ``accepted`` are the unknowns of the point the step leaves, and ``ahead`` says that
        it is a look-ahead step; see ``TransientStepSolve.fine``.
        """
        from fullflow.Engine.newton import NewtonFailure, newton_solve

        compiled, cache, step = self.compiled, self.cache, self.step
        work = step.work_statistics
        if self.rates is not None and self.h_slot is not None:
            # The compiled equations read a rate taken over the step.
            self.rates.stepped = True

        def fun(x):
            residual = compiled.residual(x)
            if residual is None:
                raise NewtonFailure("a point needs Python")
            work["residual_calls"] += 1
            return residual

        def model_getter(x, r, force):
            found = step._engine_model(cache, x, r, force, dt)
            if step._compiled_stale:
                raise NewtonFailure("a matrix needs Python")
            return found

        step._active_compiled, step._compiled_stale = compiled, False
        step._active_time, step._active_dt = t_new, dt
        # The network keeps its values: nothing here may evaluate it in Python.
        step._on_buffers = True
        try:
            newton_solve(fun, start, rtol=rtol, lower=lower, upper=upper,
                         model_getter=model_getter, rebuild_cost=compiled.jacobian_cost,
                         start_rtol=step.start_rtol(cache, dt, rtol),
                         fine=step.fine(cache, dt, rtol, accepted, ahead))
        except NewtonFailure:
            return False
        finally:
            step._on_buffers = False
            step._active_compiled = None
            step._compiled_stale = False
        work["implicit_step_calls"] += 1
        work["newton_attempts"] += 1
        return True

    # ---- Locating an event ---------------------------------------------------------------
    def solved_again(self, history):
        """Called before the steps of a solve: make what only pays when a network is solved again.

        The search for the instant of a switch runs on compiled code from the
        second solve on. A script that solves once would spend more on making
        that code than the search takes.
        """
        self.failed = self.rest = 0
        if not self.events or self.instant is not None or self.instant_tried or history is self.first_history:
            return
        self.instant_tried = True
        from fullflow.Engine.compiler import drivers
        from fullflow.Engine.compiler.program import CompileFailure
        from fullflow.Engine.runtime import building

        try:
            with building():
                self.instant = self.compiled.entry(drivers.predict_instant, [self.events, self.memory])
            self.instant_context = self.compiled.entry_contexts[-1]
        except CompileFailure:
            self.instant = None

    def switch_fraction(self, left, right, t_left, t_right):
        """``SequenceSwitches._predict_time``'s search on compiled code: the fraction of the way from
        ``t_left`` to ``t_right`` at which the first Sequence asks for its switch, 0.5 when none
        does, or None when Python has to look."""
        compiled, cache = self.compiled, self.cache
        if not ENABLED or self.solver._cache() is not cache or cache.__dict__.get("_checked_compiled") is not compiled:
            return None
        if self.instant is None or not self.instant_context.guards_hold(not self._entries_checked()):
            return None
        slots = self.__dict__.get("_instant_slots")
        if slots is None:
            find = compiled.layout.find
            slots = self._instant_slots = (
                find(self.memory, "low_time").offset, find(self.memory, "high_time").offset,
                find(self.memory, "fraction").offset,
                [(find(self.memory, f"low_{index}"), find(self.memory, f"high_{index}"),
                  find(self.memory, f"use_{index}").offset) for index in range(len(self.events))])
        values = compiled.buffers["values"]
        low_time, high_time, fraction, places = slots
        any_used = False
        for sequence, (low, high, use) in zip(self.events, places):
            a, b = left.get(sequence), right.get(sequence)
            used = a is not None and b is not None and len(a) == len(b) == low.size
            if used:
                for value in (*a, *b):
                    if type(value) is not float or not math.isfinite(value):
                        # Python takes inputs that are not plain numbers as they are.
                        if type(value) is not float:
                            return None
                        used = False
                        break
            if used:
                values[low.offset:low.offset + low.size] = a
                values[high.offset:high.offset + high.size] = b
                any_used = True
            values[use] = 1.0 if used else 0.0
        if not any_used:
            return 0.5
        values[low_time] = t_left
        values[high_time] = t_right
        if not compiled.call_entry(self.instant):
            return None
        found = float(values[fraction])
        return found if found <= 1.0 else 0.5

    def event_trials(self, t0, end, rtol):
        """A function that solves a step from ``t0`` in the buffers, or None.

        ``trial(t_new, guess)`` gives the guard inputs of each event Sequence and the
        unknowns at the solved point, or None when the step needs Python. The
        network keeps its values at ``t0``.
        """
        from fullflow.Solvers import rates as rate_module

        compiled, cache, step, switches, context = self.compiled, self.cache, self.step, self.switches, self.rates
        if (not ENABLED or self.inputs is None or self.solver._cache() is not cache
                or getattr(step, "_active_compiled", None) is not None):
            return None
        if any(t0 + switches._time_resolution(start, t0) < start
               <= end + switches._time_resolution(start, end) for _, start in switches._starts):
            return None
        # The compiled guards read numbers; Python passes the inputs as they are.
        if not all(type(value) is float for sequence in self.events
                   for value in sequence._event_probe_inputs()):
            return None
        buffers, layout = compiled.buffers, compiled.layout
        values = buffers["values"]
        inputs = [layout.find(self.memory, f"inputs_{index}") for index in range(len(self.events))]
        lower, upper = cache.lower_bound_array(), cache.upper_bound_array()
        state = {"keep": None}

        def trial(t_new, guess):
            dt = t_new - t0
            if not (dt > 0.0 and guess.shape == lower.shape and np.all(np.isfinite(guess))
                    and np.all(guess >= lower) and np.all(guess <= upper)):
                return None
            if context is not None and context.long_step(dt) is not None:
                # A step this short may need its rates measured over a probe step, which the
                # general step looks after.
                return None
            saved = (context.trial, context.h) if context is not None else None
            if context is not None:
                context.trial, context.h = True, dt
            try:
                if state["keep"] is None:
                    # Where Python has run the model's code since the last look, everything is looked at.
                    every = cache.__dict__.get("_checked_compiled") is not compiled
                    if (not all(c.guards_hold(every or not self._entries_checked()) for c in self.trial_contexts)
                            or not compiled.load(dt, every=every) or layout.soft_failed):
                        return None
                    cache._checked_compiled = compiled
                    state["keep"] = (values.copy(), buffers["previous"].copy(), buffers["second"].copy())
                else:
                    if context is not None and not all(c.guards_hold(False) for c in self.trial_contexts):
                        return None
                    self._restore(state["keep"])
                values[self.clock_slot.offset] = t_new
                buffers["scalars"][0] = dt
                if self.h_slot is not None:
                    values[self.h_slot.offset] = dt
                if not compiled.call_entry(self.commands):
                    return None
                if not self._newton(np.array(guess, dtype=float), t_new, dt, rtol, lower, upper,
                                    values[self.unknown_slots]):
                    return None
                if not compiled.call_entry(self.inputs) or not compiled.kept_fixed():
                    return None
                guards = {sequence: tuple(float(x) for x in values[slot.offset:slot.offset + slot.size])
                          for sequence, slot in zip(self.events, inputs)}
                return guards, values[self.unknown_slots].copy()
            finally:
                if context is not None:
                    context.trial, context.h = saved
        return trial

    def _restore(self, saved):
        buffers = self.compiled.buffers
        buffers["values"][:] = saved[0]
        buffers["previous"][:] = saved[1]
        buffers["second"][:] = saved[2]
        if len(saved) > 3 and saved[3] is not None:
            work = buffers["work"]
            for start, held in saved[3]:
                work[start:start + len(held)] = held

    def _loop_memory(self):
        """What the step loop holds beside the values, but for the table of its rows: [(where, a copy)].

        Its matrix, the last steps it predicts from and the like. A model with a
        component in Python may find, where a stretch of steps ends, that the
        stretch cannot be kept: the loop is then put back as it began the stretch.
        """
        work = self.compiled.buffers["work"]
        table = self.work_slots["table"]
        first = min(slot.offset for slot in self.work_slots.values())
        last = max(slot.offset + slot.size for slot in self.work_slots.values())
        return [(start, work[start:end].copy())
                for start, end in ((first, table.offset), (table.offset + table.size, last)) if end > start]

    # ---- Prediction, as the general step makes it --------------------------------------
    def _predict(self, x0, old_time, dt, prior, last, old_dt, last_time, accepted_controls,
                 current_controls, older, lower, upper):
        step = self.step
        if prior is None or last is None or old_dt is None or last_time is None:
            return None
        if old_dt <= 0.0 or dt <= 0.0 or dt > 2.0 * old_dt:
            return None
        if abs(last_time - old_time) > 1e-12 * max(1.0, abs(old_time)):
            return None
        if accepted_controls is None or step._controls_changed(accepted_controls, current_controls):
            return None
        if prior.shape != x0.shape or last.shape != x0.shape or not np.array_equal(last, x0):
            return None
        guess = x0 + (dt / old_dt) * (x0 - prior)
        if not np.all(np.isfinite(guess)) or np.array_equal(guess, x0):
            return None
        change = np.abs(guess - x0) / np.maximum(np.maximum(np.abs(x0), np.abs(prior)), 1.0)
        if float(np.max(change)) > 2.0:
            return None
        if np.any(guess < lower) or np.any(guess > upper):
            return None
        linear = guess
        if older is None or older[0] is None or older[0].shape != x0.shape:
            return linear
        oldest, h2 = older
        h1 = old_dt
        if not (h1 > 0.0 and h2 > 0.0):
            return linear
        d1 = (x0 - prior) / h1
        d0 = (prior - oldest) / h2
        guess = x0 + dt * d1 + dt * (dt + h1) * (d1 - d0) / (h1 + h2)
        if not np.all(np.isfinite(guess)):
            return linear
        change = np.abs(guess - x0) / np.maximum(np.abs(x0), 1.0)
        if float(np.max(change)) > 2.0 or np.any(guess < lower) or np.any(guess > upper):
            return linear
        return guess

    def _control_layout(self):
        """(id, flag, slot offset) for each control value the general step compares."""
        step, cache, layout = self.step, self.cache, self.compiled.layout
        step._control_values(cache)
        found = []
        for component, primary in step._control_sources:
            if primary:
                if not getattr(component, "_has_primary_sequence", False):
                    continue
                target = getattr(component, "target", None)
                if target is None:
                    continue
                flag = 'sampled' if getattr(component, '_sample_enabled', False) else True
            else:
                for entry in component.command_entries:
                    slot = layout.find(entry.target, "_value")
                    if slot is None:
                        raise _NoLane("a command target the code does not hold")
                    found.append((id(entry.target), bool(entry.is_active), slot.offset))
                continue
            slot = layout.find(target, "_value")
            if slot is None:
                raise _NoLane("a Sequence target the code does not hold")
            found.append((id(target), flag, slot.offset))
        return found

    @staticmethod
    def _control_values(layout, values):
        return tuple((key, flag, float(values[offset])) for key, flag, offset in layout)

    # ---- Bringing Python up to date ----------------------------------------------------
    def _step_size(self, dt):
        """Give the components the step size ``dt`` where one of them runs in Python: its next evaluation reads it."""
        if self.compiled.python_steps:
            for set_context in self.cache._transient_context_hooks:
                set_context(dt=dt)

    def _finish(self, steps, model, scale_step, previous_x, accepted_x, accepted_dt, accepted_time,
                accepted_controls, older, summary, history, guards=True, adjust=None):
        solver, step, cache, compiled, network = self.solver, self.step, self.cache, self.compiled, self.network
        compiled.layout.scatter(compiled.buffers)
        network.time.value = float(steps.times[-1])
        # A component in Python is evaluated once more at the last point, with the step size of
        # the last evaluation there: none where a consistency solve came last.
        self._step_size(float(steps.shown[-1]))
        compiled.refresh_caches(stepped=True)
        count = len(steps)
        full = history.mode == "full"
        # History of States the code does not hold: each step shifted it.
        loose = [state for state in self.history_states if id(state) not in self.compiled_history]
        before = {id(state): copy_state_value(state._previous) for state in loose} if full else None
        for state in loose:
            for _ in range(min(count, 2)):
                state.store_previous()
        if full and count > 1:
            written = compiled.layout.written
            for state in loose:
                slot = compiled.layout.find(state, "_value")
                if slot is not None and (id(state), "_value") in written:
                    state._second_previous = slot_value(slot, steps.stored[-2], self._stored_column(slot))
        # Components and rates hold the last step size, as after a general step.
        cache.set_transient_context(dt=float(steps.dts[-1]))
        if self.rates is not None:
            self.rates.trial = False
        # Commands: the Python bookkeeping of each accepted step.
        entries = [] if full else None
        commands = [entry for sequence in self.sequences for entry in sequence._command_entries]
        times = steps.times.tolist() if commands else ()
        replay = [(sequence, entry) for sequence in self.sequences for entry in sequence._command_entries]
        if times and not full:
            # A command ends as the last step that gave it a value leaves it. One that was never
            # active keeps what it has; one whose last step gave no value is replayed up to it.
            last = times[-1]
            lagging = []
            for sequence, entry in replay:
                if _sets_value(sequence, entry, last):
                    continue
                if _ever_active(sequence, entry, last):
                    lagging.append((sequence, entry))
                else:
                    entry.clear_pending()
            for time_value in (times[:-1] if lagging else ()):
                for sequence, entry in lagging:
                    sequence._apply_command(entry, time_value)
                    entry.commit()
            # The last step in registration order, so shared targets end as the general solver leaves them.
            dormant = {id(entry) for sequence, entry in replay
                       if not _ever_active(sequence, entry, last)}
            for sequence, entry in replay:
                if id(entry) not in dormant:
                    sequence._apply_command(entry, last)
                    entry.commit()
            replay = []
        for time_value in (times if replay else ()):
            for sequence, entry in replay:
                sequence._apply_command(entry, time_value)
                entry.commit()
            if full and commands:
                entries.append({id(entry): {name: _copy(getattr(entry, name)) for name in field_names(entry)}
                                for entry in commands})
        if self.events and guards:
            memory = self.memory
            layout = compiled.layout
            values = compiled.buffers["values"]
            guards = {}
            for index, sequence in enumerate(self.events):
                slot = layout.find(memory, f"guards_{index}")
                guards[sequence] = tuple(float(v) for v in values[slot.offset:slot.offset + slot.size])
            self.switches._guard_history = (memory.time, guards)
        step._previous_step_x = previous_x
        step._accepted_step_x = accepted_x
        step._accepted_step_time = accepted_time
        step._accepted_step_dt = accepted_dt
        step._accepted_step_ids = tuple(id(state) for state in cache.iteration_variables)
        step._accepted_step_version = getattr(cache, "version", None)
        step._accepted_residual_count = compiled.rows
        step._accepted_control_values = accepted_controls
        step._older_step = older
        step._accepted_equation_scales = np.array(steps.scales[-1], dtype=float, copy=True)
        step._clear_newton_jacobian()
        step._engine_jacobian = model
        step._engine_scale_step = scale_step
        cache._checked_compiled = compiled
        if adjust is not None:
            # What single steps leave, before the last point is recorded.
            adjust()
        from fullflow.Engine.runtime import _read_all_states
        _read_all_states(cache)
        names = self.tracked_names
        owner = network.name
        types = self.types
        scaled = steps.scaled()
        # Half the sum of squares of each step's scaled rows, for all steps at once.
        costs = (0.5 * np.einsum("ij,ij->i", scaled, scaled)).tolist()
        worst = (np.max(np.abs(steps.residuals), axis=1) if steps.residuals.shape[1]
                 else np.zeros(count)).tolist()
        last_step = steps.diagnostics(count - 1, costs[-1], scaled[-1])
        summary.extend(steps.dts.tolist(), worst, steps.nfev.tolist(), steps.builds.tolist(), costs, last_step)
        if self.statistics:
            errors = (np.max(np.abs(scaled), axis=1) if scaled.shape[1] else np.zeros(count)).tolist()
            solver.printer.print_steps(steps.times.tolist(), steps.dts.tolist(), errors, steps.elapsed.tolist(),
                                       steps.nfev.tolist(), steps.builds.tolist())
        if full:
            if count > 1:
                solver.step_diagnostics.defer(_DiagnosticPart(steps, costs, scaled))
            solver.step_diagnostics.append(last_step)
        else:
            solver.step_diagnostics[:] = [last_step]
        if history.mode == "minimal":
            # Only the values the solve was asked to keep are read from the steps.
            history.kept.add_steps(self, steps)
            return count
        tracked = [self._tracked_column(steps, index, stacked=not full) for index in range(len(self.tracked))]
        if full:
            self._full_history(steps, history, loose, before, entries, tracked, self.last_issue, adjust)
        else:
            columns = [np.array(column, dtype=float) if kind is float else column
                       for column, kind in zip(tracked, types)]
            history.add_tracked(TrackedBlock(owner, names, columns, steps.times.copy()))
        return count

    def _entries_checked(self):
        """Whether the entries' assumptions were all checked since this solve started."""
        return self.cache.__dict__.get("_entries_checked") is self.compiled

    def _part(self, function, arguments):
        """A compiled entry that is one part of accepting a step; its assumptions are kept apart."""
        made = self.compiled.entry(function, arguments)
        self.part_contexts.append(self.compiled.entry_contexts[-1])
        return made

    def recorded_values(self, steps, index):
        """(recorded value ``index`` at each step as the steps hold it, the type Python holds it as)."""
        starts = self.__dict__.get("_record_starts")
        if starts is None:
            starts = self._record_starts = [0]
            for slot in self.record_slots:
                starts.append(starts[-1] + slot.size)
        slot = self.record_slots[index]
        start = starts[index]
        if slot.size == 1 and self.types[index] is not np.ndarray:
            return steps.tracked[:, start], self.types[index]
        return steps.tracked[:, start:start + slot.size], self.types[index]

    def _tracked_column(self, steps, index, stacked=False):
        """Tracked value ``index`` at each step, as Python holds it.

        ``stacked`` keeps the arrays of an array value as the rows of one array.
        """
        start = sum(slot.size for slot in self.record_slots[:index])
        slot, kind = self.record_slots[index], self.types[index]
        part = steps.tracked[:, start:start + slot.size]
        if kind is np.ndarray:
            if stacked:
                return np.array(part, dtype=float).reshape((len(part),) + slot.shape)
            return [np.array(row.reshape(slot.shape), dtype=float) for row in part]
        if kind is float:
            return part[:, 0].tolist()
        return [kind(value) for value in part[:, 0].tolist()]

    # ---- Full history ---------------------------------------------------------------
    def _stored_column(self, slot):
        """Column of ``slot`` in a step's stored values."""
        index = self.stored_index
        place = {"values": 0, "previous": 1, "second": 2}[slot.buffer]
        base = sum(len(part) for part in index[:place])
        return base + int(np.searchsorted(index[place], slot.offset))

    def _full_history(self, steps, history, loose, before, entries, tracked, issue=None, adjust=None):
        """Records and operating points of every step, as the general solver keeps them.

        ``issue`` is the note of the last step, when an event or a mode change ended the run.
        """
        network, cache, compiled = self.network, self.cache, self.compiled
        layout = compiled.layout
        last_time = float(steps.times[-1])
        if len(steps) > 1:
            sources = record_sources(network, layout, network.time, len(self.tracked), self.derived_slots)
            if sources is None or REPLAY:
                self._replay(steps, history, loose, before, entries)
                if adjust is not None:
                    # The replay ends with the last step's size; single steps may leave another.
                    adjust()
            else:
                history.add_block(self._block(steps, sources, loose, before, entries, tracked))
        history.append(network, last_time, cache, issue)
        records = history.records
        for position, block in records.blocks:
            if block.rows is None:
                rows = list.__getitem__(records, slice(list.__len__(records) - len(block.sources), None))
                block.finish(rows, records.operating_points[last_time][0], layout, RUNTIME_ATTRIBUTES)

    def _block(self, steps, sources, loose, before, entries, tracked):
        layout = self.compiled.layout
        columns = {}
        makers = {}
        names = ("_value", "_previous", "_second_previous")
        for key in layout.written:
            slot = layout.slots[key]
            columns[(slot.buffer, slot.offset)] = column = self._stored_column(slot)
            if type(slot.owner) is State and slot.name in names:
                makers.setdefault(slot.owner, [None, None, None])[names.index(slot.name)] = _maker(slot, column)
        clock = self.network.time
        made = makers.setdefault(clock, [None, None, None])
        if made[0] is None:
            made[0] = _clock
        for state in loose:
            made = makers.setdefault(state, [None, None, None])
            made[1] = made[0]
            made[2] = _shifted(state, made[0], before[id(state)])
        k = len(steps) - 1
        return StepBlock(
            steps.times[:k], steps.shown[:k], steps.stored[:k], [column[:k] for column in tracked], columns, sources,
            {state: tuple(made) for state, made in makers.items()}, entries[:k] if entries else None,
            self.__dict__.get("_held_before") or ())

    def _replay(self, steps, history, loose, before, entries):
        """Put each earlier step back into the Python objects and record it."""
        compiled, cache, network = self.compiled, self.cache, self.network
        layout, buffers = compiled.layout, compiled.buffers
        final = {name: buffers[name].copy() for name in ("values", "previous", "second")}
        final_loose = {id(state): (state._value, state._previous, state._second_previous) for state in loose}
        commands = [entry for sequence in self.sequences for entry in sequence._command_entries]
        widths = [len(part) for part in self.stored_index]
        # The steps before the last were taken with what the last one changed outside the buffers.
        held_before = self.__dict__.get("_held_before") or ()
        held_last = [(item, {name: getattr(item, name) for name in fields}) for item, fields in held_before]
        for item, fields in held_before:
            for name, value in fields.items():
                setattr(item, name, _copy(value))
        try:
            for index in range(len(steps) - 1):
                stored = steps.stored[index]
                time_value, dt = float(steps.times[index]), float(steps.shown[index])
                start = 0
                for name, where, width in zip(("values", "previous", "second"), self.stored_index, widths):
                    buffers[name][where] = stored[start:start + width]
                    start += width
                layout.scatter(buffers)
                network.time.value = time_value
                self._step_size(dt)
                compiled.refresh_caches(stepped=True)
                cache.set_transient_context(dt=dt)
                if self.rates is not None:
                    self.rates.trial = False
                for state in loose:
                    value = state._value
                    state._previous = copy_state_value(value)
                    if index == 0:
                        state._second_previous = copy_state_value(before[id(state)])
                    else:
                        slot = layout.find(state, "_value")
                        state._second_previous = (
                            slot_value(slot, steps.stored[index - 1], self._stored_column(slot))
                            if slot is not None and (id(state), "_value") in layout.written
                            else copy_state_value(value))
                for entry in commands:
                    for name, value in entries[index][id(entry)].items():
                        setattr(entry, name, _copy(value))
                history.append(network, time_value, cache)
        finally:
            for item, fields in held_last:
                for name, value in fields.items():
                    setattr(item, name, value)
            for name, values in final.items():
                buffers[name][:] = values
            layout.scatter(buffers)
            network.time.value = float(steps.times[-1])
            self._step_size(float(steps.shown[-1]))
            compiled.refresh_caches(stepped=True)
            cache.set_transient_context(dt=float(steps.dts[-1]))
            if self.rates is not None:
                self.rates.trial = False
            for state in loose:
                state._value, state._previous, state._second_previous = final_loose[id(state)]
            if entries:
                for entry in commands:
                    for name, value in entries[-1][id(entry)].items():
                        setattr(entry, name, _copy(value))


def _maker(slot, column):
    return lambda block, i: slot_value(slot, block.stored[i], column)


def _clock(block, i):
    return float(block.times[i])


def _shifted(state, value, before):
    """The second previous value of a State the general solver shifts each step."""
    def make(block, i):
        if i == 0:
            return copy_state_value(before)
        if value is None:
            return copy_state_value(block.point.states.values[state][0])
        return value(block, i - 1)
    return make


class Steps:
    """Accepted steps of one run, a column per quantity."""

    def __init__(self, times, dts, nfev, builds, iterations, residuals, scales, elapsed, tracked, stored,
                 starts, xs, last_start, last_x, settled=None):
        self.times, self.dts = times, dts
        # The step size the components read at each kept point: none where a consistency solve came last.
        self.shown = dts if settled is None or not settled.any() else np.where(settled, 0.0, dts)
        self.nfev, self.builds, self.iterations = nfev, builds, iterations
        self.residuals, self.scales = residuals, scales
        self.elapsed = elapsed
        self.tracked = tracked          # values of the tracked slots
        self.stored = stored            # what compiled code stores, for a full history
        self.starts, self.xs = starts, xs
        self.last_start, self.last_x = last_start, last_x

    def __len__(self):
        return len(self.times)

    def scaled(self):
        """``EquationScaling(mask, row_scale).residual(r)`` of each step."""
        scales = self.scales
        good = np.all(np.isfinite(scales) & (scales > 0.0), axis=1)
        return np.where(good[:, None], self.residuals / np.where(good[:, None], scales, 1.0), self.residuals)

    def diagnostics(self, i, cost, scaled):
        """``StepDiagnostics`` of step ``i``, as the general solver makes them."""
        from fullflow.Solvers.transient.operations import StepDiagnostics

        last = i == len(self.times) - 1
        x = self.last_x if last or self.xs is None else self.xs[i].copy()
        start = self.last_start if last or self.starts is None else self.starts[i].copy()
        scaled = np.array(scaled, dtype=float)
        sol = OptimizeResult(
            x=x, fun=scaled, success=True, status=1, message="Newton converged.",
            nfev=int(self.nfev[i]), njev=int(self.builds[i]), nit=int(self.iterations[i]), cost=cost,
            optimality=0.0, active_mask=np.zeros(len(x), dtype=int))
        diagnostics = StepDiagnostics(time=float(self.times[i]), dt=float(self.dts[i]), x0=start, sol=sol,
                                      residual=self.residuals[i].copy(), elapsed_time=float(self.elapsed[i]))
        diagnostics.scaled_residual = scaled.copy()
        return diagnostics


class _DiagnosticPart:
    """Diagnostics of accepted compiled steps but the last, made when first read."""

    def __init__(self, steps, costs, scaled):
        self.steps, self.costs, self.scaled = steps, costs, scaled

    def items(self):
        return [self.steps.diagnostics(i, self.costs[i], self.scaled[i]) for i in range(len(self.steps) - 1)]


_sources = None


def _plan_name(plan, slots):
    """Names for the step loop's programs, made from all they are made from.

    The loop reads only the plan, where its arrays sit, and this package's own
    code. Two networks that agree in those get the same programs, so a program
    is kept under that name and loaded the next time instead of being read.
    Gives a function from an entry's name to what ``CompiledTransient.entry``
    takes, or to None when the plan holds something a name cannot cover.
    """
    global _sources
    from fullflow.Engine.compiler import cache, jit
    from fullflow.Engine.compiler.program import _BUFFERS, Function
    from . import stepping

    if _sources is None:
        import fullflow

        root = Path(fullflow.__file__).parent
        _sources = cache.sources(list((root / "Engine").rglob("*.py"))
                                 + list((root / "Solvers" / "transient").glob("*.py")))
    digest = hashlib.sha256()
    callees = {}
    seen = set()

    def add(value, path):
        if isinstance(value, Function):
            # Called by name: which function it is does not change the code.
            address = id(value)
            if address not in seen:
                seen.add(address)
                callees[f"entry_{path}"] = value
            digest.update(b"<code>")
        elif isinstance(value, stepping.Plan):
            for name in sorted(vars(value)):
                digest.update(f"{name}=".encode())
                add(getattr(value, name), f"{path}_{name}" if path else name)
            digest.update(b";")
        elif isinstance(value, np.ndarray):
            if value.dtype.hasobject:
                raise TypeError(path)
            digest.update(f"{value.dtype.str}{value.shape}".encode())
            digest.update(np.ascontiguousarray(value).tobytes())
        elif isinstance(value, (tuple, list)):
            digest.update(f"[{len(value)}".encode())
            for index, item in enumerate(value):
                add(item, f"{path}_{index}")
        elif value is None or isinstance(value, (bool, int, float, str, np.number, np.bool_)):
            digest.update(f"{type(value).__name__}:{value!r},".encode())
        else:
            raise TypeError(path)

    try:
        add(plan, "")
    except TypeError:
        return lambda name: None
    for name, slot in slots:
        digest.update(f"{name}@{slot.buffer}:{slot.offset}{slot.shape}".encode())
    digest.update(repr(_BUFFERS).encode())
    digest.update(_sources.encode())
    digest.update(f"{jit.identity()}|{sys.version_info[:2]}|{np.__version__}".encode())
    whole = digest.hexdigest()
    return lambda name: (hashlib.sha256(f"step loop 1 {name} {whole}".encode()).hexdigest(), callees)


def _apply_commands(sequences):
    """``RuntimeCache.apply_sequence_commands`` for compiled Sequences."""
    from fullflow.Engine.compiler import drivers

    for sequence in sequences:
        drivers.sequence(sequence)


def _copy_model(model):
    if model is None:
        return None
    copied = copy.copy(model)
    if model.updates is None:
        copied.matrix = model.matrix.copy()
        copied.lu = (model.lu[0].copy(), model.lu[1].copy())
    else:
        copied.updates = list(model.updates)
    return copied


def rate_module_view(context):
    from fullflow.Engine.compiler.rates import rate_view

    return rate_view(context)
