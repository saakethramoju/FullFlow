"""Plain transient steps solved on the compiled buffers.

A plain step has no event, Sequence breakpoint, retry or Python fallback.
Runs of such steps keep every value in the compiled program's buffers and
bring the Python objects up to date once, when the run ends. Anything else
ends the run before that step, and the general step solves it.
"""

from __future__ import annotations

import copy
import math
import time

import numpy as np
from scipy.optimize import OptimizeResult

from fullflow.System.State import State, is_state_like


# Runs of plain steps use the compiled buffers; False solves every step in the general way.
ENABLED = True
# The step loop of those runs is compiled too; False keeps it in Python.
STEPPER = True


class _Holder:
    """Plain attributes that compiled code keeps in slots."""


class _NoLane(Exception):
    pass


class Lane:
    """Solves runs of plain steps of one compiled program."""

    # Network snapshots need not look inside.
    _holds_no_states = True

    def __init__(self, solver, cache, compiled, switches):
        from fullflow.Engine.compiler import drivers
        from fullflow.Engine.compiler.program import CompileFailure
        from fullflow.Solvers import rates as rate_module

        self.solver = solver
        self.cache = cache
        self.compiled = compiled
        self.network = solver.network
        network = self.network
        step = solver.step_solver
        layout = compiled.layout
        components = tuple(cache.component_list)
        self.sequences = tuple(c for c in components if id(c) in compiled.component_drivers
                               and compiled.component_drivers[id(c)][0] is drivers.sequence)
        if any(getattr(c, "_sample_enabled", False) or getattr(c, "_abort_entries", ()) for c in components):
            raise _NoLane("a sampled or aborting Sequence")
        if any(type(c).__name__ == "Sequence" and id(c) not in compiled.component_drivers for c in components):
            raise _NoLane("a Sequence runs in Python")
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
        tracked = []
        for entry in network.tracked_state_list:
            if entry["attributes"] is not None or entry["items"] is not None:
                raise _NoLane("tracked attributes or items")
            tracked.append(entry["value"])
        self.tracked = tuple(tracked)
        self.tracked_names = tuple(entry["name"] for entry in network.tracked_state_list)
        self.recorder = _Holder()
        self.memory = _Holder()
        self.memory.time = 0.0
        self.memory.now = 0.0
        self.memory.dt = 0.0
        for index, sequence in enumerate(self.events):
            setattr(self.memory, f"guards_{index}",
                    np.zeros(len(tuple(sequence._event_probe_inputs()))))
        for index, source in enumerate(self.tracked):
            value = network._safe_value(source)
            setattr(self.recorder, f"value_{index}",
                    np.array(value, dtype=float) if isinstance(value, np.ndarray) else float(value))
        clock = network.time
        # Derivatives are compiled as they are read inside a step.
        saved = (context.trial, context.h) if context is not None else None
        if context is not None:
            context.trial = True
        try:
            self.commands = compiled.entry(_apply_commands, [self.sequences])
            self.accept = compiled.entry(drivers.accept_step, [
                clock, self.events, history, context, self.nodes, self.sequences,
                self.sensors, self.tracked, self.recorder])
            self.predict = (compiled.entry(drivers.predict_events, [self.events, self.memory])
                            if self.events else None)
        except CompileFailure as failure:
            raise _NoLane(str(failure)) from None
        finally:
            if context is not None:
                context.trial, context.h = saved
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
        self.unknown_slots = np.array([layout.find(state, "_value").offset for state in compiled.unknowns])
        self.record_slots = [layout.find(self.recorder, f"value_{index}") for index in range(len(self.tracked))]
        self.types = []
        for source in self.tracked:
            value = network._safe_value(source)
            self.types.append(np.ndarray if isinstance(value, np.ndarray) else type(value))
        self.step = step
        self.controls = self._control_layout()
        self.switches = switches
        self.stepper = None
        self.stepper_reason = None
        if STEPPER:
            try:
                self._build_stepper()
            except (_NoLane, CompileFailure) as failure:
                self.stepper_reason = str(failure)

    def _build_stepper(self):
        """The whole step loop as compiled code, for square systems with dense matrices."""
        from fullflow.Engine.compiler.context import value_kind
        from fullflow.Engine.newton import DENSE_LIMIT
        from . import stepping

        compiled, layout = self.compiled, self.compiled.layout
        n, m = len(compiled.unknowns), compiled.rows
        if n != m or n == 0 or n > DENSE_LIMIT:
            raise _NoLane("the step matrix is not square and dense")
        if compiled.python_steps or compiled.load_steps:
            raise _NoLane("components that run in Python")
        records = [offset for slot in self.record_slots for offset in range(slot.offset, slot.offset + slot.size)]
        capacity = 64
        columns = 5 + 2 * m + len(records)
        controls = max(len(self.controls), 1)
        work = _Holder()
        arrays = {
            "inputs": np.zeros(7), "flags": np.zeros(7), "stops": np.full(4, np.inf),
            "starts": np.full(8, np.inf), "lower": np.zeros(n), "upper": np.zeros(n), "mask": np.zeros(m),
            "model": np.zeros(4), "matrix": np.zeros((n, n)), "lu": np.zeros((n, n)), "raw": np.zeros((m, n)),
            "piv": np.zeros(n), "column": np.zeros(n), "row": np.zeros(m), "prior": np.zeros(n),
            "last": np.zeros(n), "oldest": np.zeros(n), "controls": np.zeros(controls),
            "outputs": np.zeros(4), "start": np.zeros(n), "x": np.zeros(n),
            "table": np.zeros((capacity, columns)),
        }
        for name, value in arrays.items():
            setattr(work, name, value)
            layout.slot(work, name, *value_kind(value))
        compiled._allocate()
        plan = stepping.Plan()
        plan.n, plan.m, plan.lanes = n, m, compiled.lanes
        plan.chunks = tuple(range(0, n, compiled.lanes))
        plan.values_size = layout.sizes["values"]
        plan.tangent_starts = np.array([start for start, _ in compiled.tangent_ranges], dtype=np.int64)
        plan.tangent_stops = np.array([stop for _, stop in compiled.tangent_ranges], dtype=np.int64)
        plan.tangent_count = len(compiled.tangent_ranges)
        plan.previous_size = layout.sizes["previous"]
        plan.second_size = layout.sizes["second"]
        plan.plain, plan.derivative = compiled.plain, compiled.derivative
        plan.commands, plan.accept, plan.predict = self.commands, self.accept, self.predict
        plan.has_predict = self.predict is not None
        plan.clock = self.clock_slot.offset
        plan.h = self.h_slot.offset if self.h_slot is not None else -1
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
        sizes = dict(layout.sizes)
        stepper = compiled.entry(stepping.run, [plan, work])
        if dict(layout.sizes) != sizes:
            raise _NoLane("the step loop added slots after the buffers were sized")
        self.plan, self.work, self.stepper = plan, work, stepper
        self.work_slots = {name: layout.find(work, name) for name in arrays}

    # ---- Running ------------------------------------------------------------------
    def run(self, t_final, nominal_dt, rtol, breakpoints, summary, history):
        """Solve plain steps from the network's time; returns how many were accepted."""
        if not ENABLED or history.mode == "full":
            return 0
        context = self.rates
        saved = (context.trial, context.h) if context is not None else None
        if saved is not None and not saved[0] and saved[1] is not None:
            # Inside a step, derivatives are differences over the step.
            context.trial = True
        taken = 0
        try:
            if self._ready(nominal_dt):
                steps = self._compiled_steps if self.stepper is not None else self._steps
                taken = steps(t_final, nominal_dt, rtol, breakpoints, summary, history)
        finally:
            if not taken and saved is not None:
                context.trial, context.h = saved
        return taken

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
        return all(c.guards_hold(True) for c in compiled.entry_contexts)

    def _steps(self, t_final, nominal_dt, rtol, breakpoints, summary, history):
        switches = self.switches
        from fullflow.Engine.newton import JacobianModel, NewtonFailure, newton_solve

        solver, step, cache, compiled, network = self.solver, self.step, self.cache, self.compiled, self.network
        buffers = compiled.buffers
        values = buffers["values"]
        t = float(network.time.value)
        if not compiled.load(nominal_dt, every=False) or compiled.layout.soft_failed:
            return 0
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
            if t_final - t_new <= tolerance or t_new >= t_final:
                break
            dt = t_new - current
            if any(start > current + switches._time_resolution(start, current)
                   and abs(start - t_new) <= switches._time_resolution(start, t_new)
                   for _, start in switches._starts):
                break
            saved = (values.copy(), buffers["previous"].copy(), buffers["second"].copy())
            values[self.clock_slot.offset] = t_new
            buffers["scalars"][0] = dt
            if self.h_slot is not None:
                values[self.h_slot.offset] = dt
            if self.predict is not None:
                values[self.now_slot] = current
                values[self.dt_slot] = dt_step
                if not compiled.call_entry(self.predict):
                    self._restore(saved)
                    break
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
                result = compiled.jacobian(x)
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
                    rebuild_cost=compiled.jacobian_cost)
            except NewtonFailure:
                work["residual_calls"], work["newton_jacobian_builds"], engine["compiled_jacobians"] = counts
                model, scale_step = model_before, scale_before
                self._restore(saved)
                break
            if not compiled.call_entry(self.accept):
                work["residual_calls"], work["newton_jacobian_builds"], engine["compiled_jacobians"] = counts
                model, scale_step = model_before, scale_before
                self._restore(saved)
                break
            elapsed = time.perf_counter() - began
            work["implicit_step_calls"] += 1
            work["newton_attempts"] += 1
            row = [values[slot.offset:slot.offset + slot.size].reshape(slot.shape).copy() if slot.shape
                   else float(values[slot.offset]) for slot in self.record_slots]
            steps.append((t_new, dt, start, x.copy(), r, calls[0], builds, iterations, model.row_scale, elapsed, row))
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
        if not steps:
            return 0
        self._finish(steps, model, scale_step, previous_x, accepted_x, accepted_dt, accepted_time,
                     accepted_controls, older, summary, history)
        return len(steps)

    def _compiled_steps(self, t_final, nominal_dt, rtol, breakpoints, summary, history):
        """``_steps`` with the step loop in compiled code."""
        from fullflow.Engine.newton import JacobianModel
        from . import stepping

        switches, step, cache, compiled = self.switches, self.step, self.cache, self.compiled
        layout, buffers = compiled.layout, compiled.buffers
        values = buffers["values"]
        n, m = len(compiled.unknowns), compiled.rows
        t = float(self.network.time.value)
        if not compiled.load(nominal_dt, every=False) or layout.soft_failed:
            return 0
        context = self.rates
        if context is not None and self.h_slot is not None:
            values[self.h_slot.offset] = context.h
        if self.events:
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

        def put(name, value):
            slot = slots[name]
            values[slot.offset:slot.offset + slot.size] = np.ravel(np.asarray(value, dtype=float))

        def get(name):
            slot = slots[name]
            return values[slot.offset:slot.offset + slot.size].reshape(slot.shape).copy()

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
        flags = np.zeros(7)
        flags[stepping.HAS_PRIOR] = fits(prior)
        flags[stepping.HAS_LAST] = fits(last)
        flags[stepping.HAS_LAST_DT] = old_dt is not None
        flags[stepping.HAS_LAST_TIME] = last_time is not None
        flags[stepping.CONTROLS] = control_state
        flags[stepping.HAS_OLDER] = has_older
        flags[stepping.RECOVERY] = step._one_sided_recovery_steps
        put("inputs", [t, t_final, nominal_dt, rtol, old_dt if old_dt is not None else 0.0,
                       last_time if last_time is not None else 0.0, older[1] if has_older else 0.0])
        put("flags", flags)
        tolerance = 1.0e-12 * max(1.0, abs(t))
        ahead = [float(p) for p in breakpoints if p > t - tolerance][:4]
        put("stops", ahead + [np.inf] * (4 - len(ahead)))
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

        keep = (values.copy(), buffers["previous"].copy(), buffers["second"].copy())
        rows = []
        residuals = builds = 0
        began = time.perf_counter()
        while True:
            if not compiled.call_entry(self.stepper):
                # The loop itself stopped with an error: Python solves these steps.
                self._restore(keep)
                return 0
            outputs = get("outputs")
            count, reason = int(outputs[0]), int(outputs[1])
            residuals += int(outputs[2])
            builds += int(outputs[3])
            if count:
                rows.append(get("table")[:count])
            if reason != stepping.FULL:
                break
        if not rows:
            return 0
        elapsed = (time.perf_counter() - began) / sum(len(part) for part in rows)
        table = np.concatenate(rows)
        work, engine = step.work_statistics, step.engine_statistics
        work["residual_calls"] += residuals
        work["newton_jacobian_builds"] += builds
        engine["compiled_jacobians"] += builds
        work["implicit_step_calls"] += len(table)
        work["newton_attempts"] += len(table)
        steps = []
        for index, line in enumerate(table):
            record, place = [], 5 + 2 * m
            for slot in self.record_slots:
                part = line[place:place + slot.size]
                record.append(part.reshape(slot.shape).copy() if slot.shape else float(part[0]))
                place += slot.size
            final = index == len(table) - 1
            steps.append((float(line[0]), float(line[1]), get("start") if final else None,
                          get("x") if final else None, line[5:5 + m].copy(), int(line[2]), int(line[3]),
                          int(line[4]), line[5 + m:5 + 2 * m].copy(), elapsed, record))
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
        return self._finish(steps, model, scale_step, get("prior"), get("last"), float(inputs[4]),
                            float(inputs[5]), accepted_controls, older, summary, history)

    def _restore(self, saved):
        buffers = self.compiled.buffers
        buffers["values"][:] = saved[0]
        buffers["previous"][:] = saved[1]
        buffers["second"][:] = saved[2]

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
    def _finish(self, steps, model, scale_step, previous_x, accepted_x, accepted_dt, accepted_time,
                accepted_controls, older, summary, history):
        from fullflow.Engine.newton import JacobianModel  # noqa: F401
        from fullflow.Solvers.transient.operations import StepDiagnostics
        from fullflow.Solvers.equation_scaling import EquationScaling

        solver, step, cache, compiled, network = self.solver, self.step, self.cache, self.compiled, self.network
        compiled.layout.scatter(compiled.buffers)
        network.time.value = steps[-1][0]
        count = len(steps)
        # History of States the code does not hold: their values did not change.
        for state in self.history_states:
            if id(state) not in self.compiled_history:
                for _ in range(min(count, 2)):
                    state.store_previous()
        # Components and rates hold the last step size, as after a general step.
        cache.set_transient_context(dt=steps[-1][1])
        if self.rates is not None:
            self.rates.trial = False
        # Commands: the Python bookkeeping of the last accepted point.
        last_time = steps[-1][0]
        for sequence in self.sequences:
            for entry in sequence._command_entries:
                sequence._apply_command(entry, last_time)
                entry.commit()
        if self.events:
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
        step._accepted_equation_scales = np.array(steps[-1][8], dtype=float, copy=True)
        step._clear_newton_jacobian()
        step._engine_jacobian = model
        step._engine_scale_step = scale_step
        cache._checked_compiled = compiled
        from fullflow.Engine.runtime import _read_all_states
        _read_all_states(cache)
        names = self.tracked_names
        owner = network.name
        types = self.types
        full = history.mode == "full"
        for index, (t_new, dt, start, x, r, nfev, builds, iterations, row_scale, elapsed, row) in enumerate(steps):
            scaling = EquationScaling(np.ones(len(r), dtype=bool), row_scale)
            scaled = scaling.residual(r)
            last = index == count - 1
            if full or last:
                sol = OptimizeResult(
                    x=x, fun=scaled, success=True, status=1, message="Newton converged.",
                    nfev=nfev, njev=builds, nit=iterations, cost=0.5 * float(np.dot(scaled, scaled)),
                    optimality=0.0, active_mask=np.zeros(len(x), dtype=int))
                diagnostics = StepDiagnostics(time=t_new, dt=dt, x0=start, sol=sol, residual=r,
                                              elapsed_time=elapsed)
                diagnostics.scaled_residual = scaled.copy()
            else:
                diagnostics = _Light(t_new, dt, r, nfev, builds, 0.5 * float(np.dot(scaled, scaled)))
            summary.append(diagnostics)
            if full:
                solver.step_diagnostics.append(diagnostics)
            elif last:
                solver.step_diagnostics[:] = [diagnostics]
            records = []
            for name, kind, value in zip(names, types, row):
                if kind is np.ndarray:
                    value = np.array(value, dtype=float)
                elif kind is not float:
                    value = kind(value)
                records.append({"component_name": owner, "component_type": "TrackedState",
                                "attribute": name, "value": value})
            history.append_records(records, t_new)
        return count


class _Light:
    """What the step summary reads from one accepted step."""

    __slots__ = ("time", "dt", "residual", "retries", "sol")

    def __init__(self, time_value, dt, residual, nfev, njev, cost):
        self.time = time_value
        self.dt = dt
        self.residual = residual
        self.retries = 0
        self.sol = _LightSolution(nfev, njev, cost)

    @property
    def max_residual(self):
        return float(np.max(np.abs(self.residual))) if len(self.residual) else 0.0


class _LightSolution:
    __slots__ = ("nfev", "njev", "cost")

    def __init__(self, nfev, njev, cost):
        self.nfev, self.njev, self.cost = nfev, njev, cost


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
