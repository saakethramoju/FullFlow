"""Rich terminal diagnostics for transient runs."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from rich import box
from rich.console import Console
from rich.segment import Segment, Segments
from rich.table import Table
from rich.text import Text

from fullflow.Solvers import clock as _clock
from fullflow.Solvers.steady_state.diagnostics import SteadyStatePrinter


def _plain(value: Any, style: str | None = None) -> Text:
    """Return literal Rich text so user labels are never parsed as markup."""
    return Text(str(value), style=style)


SENSOR_ROLE_STYLES = {
    "greenline": "#2ECC71",
    "blueline": "#4EA1FF",
    "yellowline": "#FFD43B",
    "redline": "#FF4D6D",
}

SENSOR_ROLE_BOLD_STYLES = {
    "greenline": "bold #2ECC71",
    "blueline": "bold #4EA1FF",
    "yellowline": "bold #FFD43B",
    "redline": "bold #FF4D6D",
}


def _sensor_role(value: Any) -> str:
    """Return the normalized role for a sensor event."""
    return str(value or "event").lower()


def _sensor_action_text(value: Any, role: str | None = None) -> Text:
    """Return display text for a sensor action."""
    action = str(value or "")
    style = SENSOR_ROLE_BOLD_STYLES.get(_sensor_role(role)) if role else None
    return _plain(action, style)


def _sensor_crossing_text(value: Any, role: str | None = None) -> Text:
    """Return display text for a threshold crossing."""
    crossing = str(value or "")
    style = SENSOR_ROLE_STYLES.get(_sensor_role(role)) if role else None
    return _plain(crossing, style)


def _sensor_value_text(value: Any, role: str, fmt: str = ".6g") -> Text:
    """Format a sensor value for diagnostics."""
    try:
        text = format(float(value), fmt)
    except Exception:
        text = str(value)
    return _plain(text, SENSOR_ROLE_STYLES.get(_sensor_role(role)))


def _count(n: int, one: str, many: str) -> str:
    return f"{n} {one if n == 1 else many}"


def _shown(value):
    """A number as the summary prints it; an array of numbers by its size and its largest one."""
    if np.ndim(value):
        values = np.asarray(value, dtype=float)
        return f"{values.size} numbers, largest {np.max(np.abs(values)):.6e}" if values.size else "no numbers"
    return f"{float(value):.6e}"

class TransientPrinter:
    """Build and print transient solver diagnostics."""

    def __init__(self, network, cache_getter: Callable[[], Any], console: Console | None = None) -> None:
        self.network = network
        self._cache_getter = cache_getter
        self.console = console or Console()
        self._steady_printer = SteadyStatePrinter(network, cache_getter, self.console)

    def print_initialization_progress(self, calls, time_value, residual) -> None:
        self.console.print(
            f"Initialization call {calls:4d} | "
            f"t={time_value:.9g} | "
            f"max|residual|={np.max(np.abs(residual), initial=0.0):.3e}"
        )

    def print_initialization_summary(self, consistency, settings, elapsed, reused) -> None:
        table = Table(
            title="Transient Initialization Summary",
            box=box.SIMPLE_HEAVY,
            show_header=True,
            header_style="bold",
        )
        table.add_column("Quantity", style="bold")
        table.add_column("Value", justify="right")
        for label, value in (
            ("Success", True),
            ("Time", f"{float(self.network.time.value):.9g} s"),
            ("Compute time", f"{elapsed:.3f} s"),
            ("Reused model setup", reused),
            ("Model evaluations", consistency.reconciliation_residual_calls),
            ("Nonlinear solves", consistency.reconciliation_scipy_solves),
            ("Scaling Jacobian builds", consistency.reconciliation_scale_jacobian_builds),
            ("Solver Jacobian builds", consistency.reconciliation_reported_jacobian_builds),
            ("Final largest equation error", f"{consistency.max_residual:.3e}"),
            ("Final largest scaled equation error", f"{consistency.max_scaled_residual:.3e}"),
            ("Scaled error tolerance (rtol)", f"{settings.rtol:.3e}"),
        ):
            table.add_row(_plain(label), _plain(value))
        self.console.print()
        self.console.print(table)
        self.console.print()

    @_clock.timed(_clock.PRINTING)
    def print_step(self, diagnostics) -> None:
        """Print one compact accepted-step progress line."""
        parts = [
            f"t={diagnostics.time:.9g}",
            f"dt={diagnostics.dt:.9g}",
            f"error={diagnostics.max_scaled_residual:.1e}",
        ]
        if diagnostics.retries:
            parts.append(_count(diagnostics.retries, "retry", "retries"))
        work = diagnostics.work or {}
        if work:
            parts += [
                f"{work['wall_seconds']:.3f} s",
                _count(work["residual_calls"], "eval", "evals"),
                _count(work["newton_jacobian_builds"], "Jacobian", "Jacobians"),
            ]
            if work["scipy_solves"]:
                parts.append(_count(work["scipy_solves"], "fallback solve", "fallback solves"))
        console = self.console
        # Highlighting only adds styles, which a console without colors never writes.
        plain = console.color_system is None and not console.record and not console.is_jupyter
        console.print("  ".join(parts), highlight=False if plain else None)

    def print_python_notes(self) -> None:
        """Name what the solve ran in Python instead of in compiled code, and why.

        With ``statistics=True`` this is the table of where the time of the solve went.
        """
        from fullflow.Engine.runtime import python_notes

        clock, self.times = getattr(self, "times", None), None
        if clock is not None:
            # For a look afterwards: ``Transient.printer.last_times``.
            self.last_times = clock
        try:
            notes = python_notes(self._cache_getter())
        except Exception:
            if clock is None:
                return
            notes = []
        if clock is not None:
            from fullflow.Engine.runtime import held_in_python

            if not notes and held_in_python():
                notes = [("The whole model", "compile=False runs every evaluation in Python")]
            self.console.print(times_table(clock, notes))
            return
        if not notes:
            return
        table = Table(title="Evaluated in Python", box=box.SIMPLE, show_header=True, header_style="bold")
        table.add_column("What", style="bold")
        table.add_column("Why")
        for what, why in notes:
            table.add_row(_plain(what), _plain(why))
        self.console.print(table)

    @_clock.timed(_clock.PRINTING)
    def print_steps(self, times, dts, errors, seconds, evaluations, builds) -> None:
        """Print the progress lines of a run of accepted steps, as ``print_step`` prints each."""
        if not len(times):
            return
        console = self.console
        plain = console.color_system is None and not console.record and not console.is_jupyter

        def lines(name=str, number=str):
            return ["  ".join((
                f"{name('t')}={number(f'{t:.9g}')}", f"{name('dt')}={number(f'{dt:.9g}')}",
                f"{name('error')}={number(f'{error:.1e}')}", f"{number(f'{wall:.3f}')} s",
                f"{number(calls)} eval{'' if calls == 1 else 's'}", f"{number(built)} Jacobian{'' if built == 1 else 's'}"))
                for t, dt, error, wall, calls, built in zip(times, dts, errors, seconds, evaluations, builds)]

        text = lines()
        if (plain or console.record or console.is_jupyter or console.legacy_windows
                or max(map(len, text)) > console.width or not np.isfinite(errors).all()):
            console.print("\n".join(text), highlight=False if plain else None)
            return
        # Rich finds what to color in each line, which takes longer than the steps do: its colors are written here.
        name, number = self._colored("repr.attrib_name"), self._colored("repr.number")
        console.print(Segments([Segment("\n".join(lines(name, number)) + "\n")]), crop=False)

    def _colored(self, style: str) -> Callable[[Any], str]:
        """What puts a text in a color of the console's theme."""
        with self.console.capture() as shown:
            self.console.print(Text("#", style=style), end="")
        before, after = shown.get().split("#")
        return lambda text: f"{before}{text}{after}"

    def print_summary(
        self,
        *,
        diagnostics_list: list[Any],
        summary_statistics=None,
        start_time: float,
        final_time: float,
        requested_dt: Any,
        method: str,
        jac: str,
        ftol: float,
        xtol: float,
        gtol: float | None,
        rtol: float,
        solve_time: float,
        success: bool = True,
        stop_reason: str | None = None,
        work_statistics: dict[str, int | float] | None = None,
    ) -> None:
        """Print a final transient summary similar to steady-state verbose."""
        final = diagnostics_list[-1] if diagnostics_list else None
        final_residual = final.residual if final is not None else np.array([], dtype=float)
        max_residual = np.max(np.abs(final_residual)) if len(final_residual) else 0.0
        scaled_max = final.max_scaled_residual if final is not None else 0.0
        rms_residual = np.sqrt(np.mean(final_residual**2)) if len(final_residual) else 0.0
        total_nfev = 0
        total_njev = 0
        total_cost = 0.0
        total_retries = sum(int(getattr(row, "retries", 0) or 0) for row in diagnostics_list)
        min_dt = min((float(getattr(row, "dt", 0.0) or 0.0) for row in diagnostics_list), default=0.0)
        max_dt = max((float(getattr(row, "dt", 0.0) or 0.0) for row in diagnostics_list), default=0.0)
        last_status = None
        last_message = "No nonlinear timestep solve was required."
        last_optimality = None

        for row in diagnostics_list:
            sol = row.sol
            if sol is None:
                continue
            total_nfev += int(getattr(sol, "nfev", 0) or 0)
            total_njev += int(getattr(sol, "njev", 0) or 0)
            total_cost += float(getattr(sol, "cost", 0.0) or 0.0)
            last_status = getattr(sol, "status", None)
            last_message = str(getattr(sol, "message", ""))
            last_optimality = getattr(sol, "optimality", None)

        if summary_statistics is not None:
            total_retries = summary_statistics.retries
            min_dt = summary_statistics.min_dt or 0.0
            max_dt = summary_statistics.max_dt or 0.0
            total_nfev = summary_statistics.function_evaluations
            total_njev = summary_statistics.jacobian_evaluations
            total_cost = summary_statistics.cost

        table = Table(
            title="Transient Solver Summary",
            box=box.SIMPLE_HEAVY,
            show_header=True,
            header_style="bold",
        )
        table.add_column("Quantity", style="bold")
        table.add_column("Value", justify="right")
        table.add_row(_plain("Success"), _plain(success))
        if stop_reason:
            table.add_row(_plain("Stop reason"), _plain(stop_reason))
        if last_status is not None:
            table.add_row(_plain("Last nonlinear status"), _plain(last_status))
            table.add_row(_plain("Last nonlinear message"), _plain(last_message))
        requested_dt_text = f"{float(requested_dt):.9g}"

        by_stages = work_statistics.get("adaptive_stage_steps") if work_statistics else None
        if by_stages is None:
            table.add_row(_plain("Time stepping"), _plain("Backward Euler, fixed nominal step"))
        else:
            by_substeps = work_statistics.get("adaptive_substep_steps", 0)
            ways = []
            if by_stages:
                ways.append(f"{by_stages} by three stages of order 5")
            if by_substeps or not by_stages:
                ways.append(f"{by_substeps} by backward Euler substeps whose answers are combined")
            table.add_row(_plain("Time stepping"), _plain("Steps of a chosen accuracy: " + ", ".join(ways)))
            reason = work_statistics.get("adaptive_substeps_reason")
            if reason:
                table.add_row(_plain("Substeps because"), _plain(reason))
        table.add_row(
            _plain("Nonlinear solver"),
            _plain("Newton with Broyden updates"),
        )
        if work_statistics and work_statistics.get("one_sided_jacobian_steps", 0):
            table.add_row(_plain("One-sided Jacobians"), _plain("near command changes"))
        table.add_row(_plain("Start time"), _plain(f"{start_time:.9g}"))
        table.add_row(_plain("Final time"), _plain(f"{final_time:.9g}"))
        table.add_row(_plain("Requested dt"), _plain(requested_dt_text))
        table.add_row(_plain("Accepted steps"), _plain(summary_statistics.steps if summary_statistics is not None else len(diagnostics_list)))
        table.add_row(_plain("Automatic retries"), _plain(total_retries))
        if diagnostics_list:
            table.add_row(_plain("Minimum dt used"), _plain(f"{min_dt:.9g}"))
            table.add_row(_plain("Maximum dt used"), _plain(f"{max_dt:.9g}"))
        table.add_row(_plain("Compute time"), _plain(f"{solve_time:.3f} s"))
        table.add_row(_plain("Model evaluations in accepted steps"), _plain(total_nfev))
        table.add_row(_plain("Jacobian builds in accepted steps"), _plain(total_njev))
        if work_statistics:
            for label, key in (
                ("Model evaluations, all", "residual_calls"),
                ("Step solves, all", "implicit_step_calls"),
                ("Jacobian builds, all", "newton_jacobian_builds"),
                ("Jacobians reused during event searches", "event_jacobian_seed_uses"),
                ("Sparse Jacobian builds", "colored_jacobian_builds"),
                ("Full Jacobian builds", "dense_jacobian_builds"),
                ("Sparse Jacobians rejected", "colored_jacobian_rejections"),
                ("Newton solves handed to the fallback", "newton_rejections"),
                ("Fallback solves", "scipy_solves"),
                ("Fallback refinement solves", "scipy_refinement_solves"),
                ("Event search solves", "event_probes"),
                ("Post-event model evaluations", "reconciliation_residual_calls"),
                ("Steps with one-sided Jacobians", "one_sided_jacobian_steps"),
                ("Jacobians kept between steps", "fast_path_jacobian_retentions"),
                ("Reused model setup", "runtime_cache_reused"),
                ("Initialization model evaluations", "initial_consistency_residual_calls"),
                ("Initialization sparse Jacobians", "consistency_colored_jacobian_builds"),
                ("Initialization sparse Jacobians rejected", "consistency_colored_jacobian_rejections"),
            ):
                table.add_row(_plain(label), _plain(work_statistics.get(key, 0)))
            for label, key in (
                ("Initialization time", "initialization_seconds"),
                ("Stepping time", "step_seconds"),
                ("Consistency time", "initial_consistency_seconds"),
                ("Post-event time", "reconciliation_seconds"),
                ("Saving history", "history_seconds"),
            ):
                if key in work_statistics:
                    table.add_row(_plain(label), _plain(f"{work_statistics[key]:.3f} s"))
        table.add_row(_plain("Fallback least-squares cost"), _plain(f"{total_cost:.6e}"))
        if last_optimality is not None:
            table.add_row(_plain("Fallback optimality"), _plain(f"{float(last_optimality):.3e}"))
        table.add_row(_plain("Final largest equation error"), _plain(f"{max_residual:.3e}"))
        table.add_row(_plain("Final largest scaled equation error"), _plain(f"{scaled_max:.3e}"))
        table.add_row(_plain("Final RMS equation error"), _plain(f"{rms_residual:.3e}"))
        table.add_row(_plain("Scaled error tolerance (rtol)"), _plain(f"{rtol:.3e}"))

        self.console.print()
        self.console.print(table)
        self.print_python_notes()

        variables = Table(
            title="Final Transient Variables",
            box=box.SIMPLE,
            show_header=True,
            header_style="bold",
        )
        variables.add_column("Index", justify="right", style="dim")
        variables.add_column("Solver Variable", style="#fdf0d5")
        variables.add_column("Integrated State", style="#fdf0d5")
        variables.add_column("Variable Value", justify="right", style="#D84135")
        variables.add_column("State Value", justify="right", style="#D84135")
        variables.add_column("State Previous", justify="right", style="#3B629E")

        cache = self._cache_getter()
        for i, item in enumerate(cache.transient_items):
            try:
                previous = item.state.previous
            except Exception:
                previous = "<unavailable>"
            variables.add_row(
                _plain(f"x[{i}]"),
                _plain(item.variable_label),
                _plain(item.state_label),
                _plain(_shown(item.variable.value)),
                _plain(_shown(item.state.value)),
                _plain(previous if isinstance(previous, str) else _shown(previous)),
            )

        if len(cache.transient_items):
            self.console.print(variables)

        residuals = Table(
            title="Final Residuals",
            box=box.SIMPLE,
            show_header=True,
            header_style="bold",
        )
        residuals.add_column("Index", justify="right", style="dim")
        residuals.add_column("Residual", style="#fdf0d5")
        residuals.add_column("Value", justify="right", style="#3B629E")

        labels = cache.collect_residual_labels()
        for i, value in enumerate(final_residual):
            label = labels[i] if i < len(labels) else f"residual[{i}]"
            residuals.add_row(_plain(f"r[{i}]"), _plain(label), _plain(f"{value:.6e}"))

        self.console.print(residuals)
        self.console.print()


    def _print_sensor_event_banner(self, event: Any, *, abort: bool = False, filename: str | None = None) -> None:
        """Print one high-visibility Sensor event message in its role color."""
        role = _sensor_role(getattr(event, "role", "event"))
        style = SENSOR_ROLE_BOLD_STYLES.get(role, "bold")
        line = "=" * 72
        role_label = role.upper()
        title = f"{role_label} ABORT" if abort else f"{role_label} EVENT"

        self.console.print()
        self.console.print(_plain(line, style))
        self.console.print(_plain(title, style))
        self.console.print(_plain(line, style))
        self.console.print(_plain(f"Time:     {float(getattr(event, 'time', 0.0)):.9g} s", style))
        self.console.print(_plain(f"Sensor:   {getattr(event, 'sensor', '')}", style))
        self.console.print(_plain(f"Line:     {getattr(event, 'trace', '')}", style))
        self.console.print(_plain(f"Value:    {float(getattr(event, 'reading', float('nan'))):.9g}", style))
        self.console.print(_plain(f"Limit:    {float(getattr(event, 'line_value', float('nan'))):.9g}", style))
        self.console.print(_plain(f"Crossing: {getattr(event, 'crossing_direction', '')}", style))
        self.console.print(_plain(f"Action:   {getattr(event, 'action', '')}", style))
        if abort:
            exported = "No HDF5 filename was provided."
            if filename:
                exported = f"Partial results will be exported to {filename}."
            self.console.print(_plain("Transient stopped because a redline was crossed.", style))
            self.console.print(_plain(exported, style))
        self.console.print(_plain(line, style))
        self.console.print()

    def print_sensor_events(self, events: list[Any]) -> None:
        """Print sensor condition events that occurred during a timestep."""
        if not events:
            return

        for event in events:
            self._print_sensor_event_banner(event)

    def print_sequence_abort(self, record: dict[str, Any]) -> None:
        """Print a clean Sequence abort banner."""
        style = "bold red"
        line = "=" * 72
        self.console.print()
        self.console.print(_plain(line, style))
        self.console.print(_plain("SEQUENCE ABORT", style))
        self.console.print(_plain(line, style))
        self.console.print(_plain(f"Time:      {float(record.get('time', 0.0)):.9g} s", style))
        self.console.print(_plain(f"Sequence:  {record.get('sequence', '')}", style))
        self.console.print(_plain(f"Condition: {record.get('condition', '')}", style))
        self.console.print(_plain(f"Delay:     {float(record.get('delay', 0.0)):.9g} s", style))
        message = str(record.get("message", "Sequence abort requested."))
        self.console.print(_plain(message, style))
        self.console.print(_plain("Transient stopped cleanly. HDF5 export will still be written if filename was provided.", style))
        self.console.print(_plain(line, style))
        self.console.print()

    def print_sensor_event_summary(self, events: list[Any]) -> None:
        """Print final sensor condition event details with simple per-row colors."""
        if not events:
            return

        details = Table(
            title="Sensor Event Details",
            box=box.SIMPLE,
            show_header=True,
            header_style="bold",
        )
        details.add_column("Role", style="bold")
        details.add_column("Time", justify="right")
        details.add_column("Sensor")
        details.add_column("Condition")
        details.add_column("Reading", justify="right")
        details.add_column("Line", justify="right")
        details.add_column("Crossing")
        details.add_column("Action")

        for event in events:
            role = _sensor_role(getattr(event, "role", "event"))
            row_style = SENSOR_ROLE_STYLES.get(role)
            details.add_row(
                _plain(role.upper(), row_style),
                _plain(f"{float(getattr(event, 'time', 0.0)):.9g}", row_style),
                _plain(getattr(event, "sensor", ""), row_style),
                _plain(getattr(event, "trace", ""), row_style),
                _sensor_value_text(getattr(event, "reading", float("nan")), role),
                _sensor_value_text(getattr(event, "line_value", float("nan")), role),
                _sensor_crossing_text(getattr(event, "crossing_direction", ""), role),
                _sensor_action_text(getattr(event, "action", ""), role),
            )

        self.console.print()
        self.console.print(details)
        self.console.print()


    def print_network_solution(self) -> None:
        """Print the final network state using the steady-state table format."""
        self._steady_printer.print_network_solution()


def times_table(clock, notes):
    """The table "Where the Time Went" of a solve that ``clock`` timed."""
    from fullflow.Solvers.clock import table as lines

    table = Table(title="Where the Time Went", box=box.SIMPLE, show_header=True, header_style="bold")
    table.add_column("Part", style="bold")
    table.add_column("Time", justify="right")
    table.add_column("Share", justify="right")
    table.add_column("Calls", justify="right")
    table.add_column("Why it ran in Python")
    for what, seconds, share, calls, why in lines(clock, notes):
        table.add_row(
            _plain(what),
            _plain("–" if seconds is None else _seconds(seconds)),
            _plain("" if share is None else f"{100.0 * share:.0f}%"),
            _plain("" if calls is None else f"{calls:,}"),
            _plain(why),
        )
    return table


def _seconds(seconds):
    return f"{seconds:.3f} s" if seconds >= 1.0 else f"{1000.0 * seconds:.1f} ms"

