"""Full and lightweight transient result collection."""

from __future__ import annotations

import functools
import operator

import numpy as np

from fullflow.Solvers import clock as _clock
from fullflow.Exports.HDF5 import _write_transient, left_out, write_minimal_solution
from fullflow.Exports.run_memory import remembered
from fullflow.Solvers.results import SolutionRecords, organized_records
from fullflow.Solvers.stored import MODES


class TransientHistory:
    """Collect accepted operating points, tracked histories, or only the values ``store`` names."""

    def __init__(self, mode: str = "full", kept=None) -> None:
        if mode not in MODES:
            raise ValueError("history must be 'full', 'tracked', or 'minimal'.")
        self.mode = mode
        self.records = SolutionRecords()
        # What a minimal history keeps; None for the others.
        self.kept = kept
        self.track_records: list[dict[str, Any]] = []
        self.output_times: list[float] = []
        # The ids of the integrated States, which a file keeps at every output time.
        self.integrated = frozenset()

    @_clock.timed(_clock.SAVING)
    def append(self, network, time_value: float, cache, issue=None) -> None:
        time_value = float(time_value)
        if self.mode == "minimal":
            self.kept.add(time_value)
            return
        self.output_times.append(time_value)
        if self.mode == "tracked":
            self.records.add_records(network._tracked_records(), time_value)
        else:
            self.records.capture(network, cache, issue)
            self.records.add_records(network._save_records(kept=self.records.kept), time_value)

    @_clock.timed(_clock.SAVING)
    def take(self, network, time_value: float, cache, issue=None):
        """What ``append`` would keep of the point the network is at now, to be kept later by ``put``."""
        from fullflow.Solvers.linearization.checkpoints import OperatingCheckpoint, _copy

        if self.mode == "minimal":
            return float(time_value), self.kept.taken(), None, issue
        if self.mode == "tracked":
            records = network._tracked_records()
            point = None
        else:
            point = OperatingCheckpoint(network, cache, kept=self.records._kept_points)
            records = network._save_records(kept=self.records.kept)
        own = self.records.kept.own if self.mode == "full" else None
        records = [dict(record, value=record["value"] if own and id(record["value"]) in own else _copy(record["value"]))
                   for record in records]
        return float(time_value), records, point, issue

    @_clock.timed(_clock.SAVING)
    def put(self, taken) -> None:
        """Keep a point that ``take`` took."""
        time_value, records, point, issue = taken
        if self.mode == "minimal":
            self.kept.add(time_value, records)
            return
        self.output_times.append(time_value)
        self.records.add_records(records, time_value)
        if point is not None:
            self.records.operating_points[point.time] = (point, issue)

    @_clock.timed(_clock.SAVING)
    def add_block(self, block) -> None:
        """Accepted compiled steps, before the step the next ``append`` records."""
        self.output_times.extend(block.times.tolist())
        self.records.add_block(block)

    @_clock.timed(_clock.SAVING)
    def add_tracked(self, block) -> None:
        """Tracked values of compiled steps, made into rows when read."""
        self.output_times.extend(block.times.tolist())
        self.records.defer(block)

    @_clock.timed(_clock.SAVING)
    def amend(self, network, cache, issue=None):
        """Record again the point a run stops at: what stopped it there belongs to that point."""
        if self.mode == "full":
            self.records.capture(network, cache, issue)

    @_clock.timed(_clock.SAVING)
    def capture_final(self, network, cache, issue=None):
        """Retain one final checkpoint for lightweight history modes."""
        self.integrated = frozenset(map(id, getattr(cache, "transient_states", ())))
        if self.mode != "full":
            return self.records.capture(network, cache, issue, alone=True)
        return self.records.operating_points[float(network.time.value)][0]

    @_clock.timed(_clock.SAVING)
    def result(self, network, *, metadata, solver, events):
        if self.mode == "full":
            data = organized_records(self.records, full=True)
            data["time"] = np.asarray(self.output_times, dtype=float)
        elif self.mode == "tracked":
            data = organized_records(network._save_records(), steady=True)
            data["tracked"] = organized_records(self.records, full=True)["tracked"]
            data["time"] = np.asarray(self.output_times, dtype=float)
        else:
            data = self.kept.result()

        data.update(
            history=self.mode,
            solver=solver,
            events=events,
        )
        return data

    @_clock.timed(_clock.SAVING)
    def save(
        self,
        filename: str | None,
        network,
        step_rows: list[dict[str, Any]],
        *,
        group_path: str = "transient",
        metadata: dict[str, Any] | None = None,
        result: dict[str, Any] | None = None,
    ) -> None:
        if filename is None:
            return

        if self.mode == "minimal":
            if result is None:
                raise ValueError("A minimal history is saved from the result of its solve.")
            write_minimal_solution(
                filename,
                network_name=network.name,
                entries=self.kept.entries(),
                times=self.kept.times() if self.kept.traced else None,
                solver=result.get("solver", {}),
                group_path=group_path,
                metadata=metadata,
                run_memory=remembered(network),
            )
            return

        _write_transient(
            filename,
            network.name,
            self.records if self.mode == "full" else [],
            self.records if self.mode == "tracked" else None,
            step_rows,
            network._save_records(),
            self.output_times,
            network._sensor_event_records(),
            network._sensor_condition_trace_records(),
            network._sequence_command_trace_records(),
            group_path,
            metadata,
            left_out(network, self.integrated) if self.mode == "full" else frozenset(),
            run_memory=remembered(network),
        )


class DiagnosticSummary:
    """Constant-size counters for accepted timesteps."""

    def __init__(self):
        self.steps = 0
        self.retries = 0
        self.min_dt = None
        self.max_dt = None
        self.function_evaluations = 0
        self.jacobian_evaluations = 0
        self.cost = 0.0
        self.worst_residual = 0.0
        self.last = None

    def append(self, row):
        self.steps += 1
        self.retries += int(row.retries)
        self.min_dt = row.dt if self.min_dt is None else min(self.min_dt, row.dt)
        self.max_dt = row.dt if self.max_dt is None else max(self.max_dt, row.dt)
        self.worst_residual = max(self.worst_residual, row.max_residual)
        sol = row.sol
        if sol is not None:
            self.function_evaluations += int(getattr(sol, "nfev", 0) or 0)
            self.jacobian_evaluations += int(getattr(sol, "njev", 0) or 0)
            self.cost += float(getattr(sol, "cost", 0.0) or 0.0)
        self.last = row

    def extend(self, dts, worst, nfev, njev, costs, last):
        """``append`` for accepted steps given as lists, without retries."""
        self.steps += len(dts)
        low, high = min(dts), max(dts)
        self.min_dt = low if self.min_dt is None else min(self.min_dt, low)
        self.max_dt = high if self.max_dt is None else max(self.max_dt, high)
        self.worst_residual = max(self.worst_residual, max(worst))
        # Counts are whole numbers, and the costs are added in step order as ``append`` would.
        self.function_evaluations += int(sum(nfev))
        self.jacobian_evaluations += int(sum(njev))
        self.cost = functools.reduce(operator.add, costs, self.cost)
        self.last = last

    def result(self, *, final_time, elapsed, start_time, work, stop_reason):
        return {
            "success": stop_reason is None,
            "start_time": start_time,
            "final_time": final_time,
            "elapsed_s": elapsed,
            "accepted_steps": self.steps,
            "retries": self.retries,
            "minimum_dt": self.min_dt,
            "maximum_dt": self.max_dt,
            "function_evaluations": self.function_evaluations,
            "jacobian_evaluations": self.jacobian_evaluations,
            "max_residual": self.worst_residual,
            "final_residual": None if self.last is None else self.last.max_residual,
            "stop_reason": stop_reason,
            "work": dict(work),
        }
