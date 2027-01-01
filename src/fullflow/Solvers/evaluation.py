"""Derived-state evaluation for network solvers."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any
from contextlib import nullcontext

from fullflow.Solvers import clock as _clock
from fullflow.Solvers.iteration_restore import IterationRestorer
from fullflow.Engine.runtime import engine_enabled, run_evaluation
from fullflow.Engine.shared_arrays import forget_verified

from fullflow.Exceptions import FullFlowConfigurationError
from .equations import _is_unassigned_state_error, _callable_name


class DerivedStateEvaluator:
    """Evaluate derived states while preserving solver-controlled variables."""

    def __init__(self, cache_getter: Callable[[], Any]) -> None:
        self._cache_getter = cache_getter

    def run(
        self,
        max_passes: int,
        tolerance: float = 1e-10,
        cache=None,
        *,
        transient: bool,
    ) -> None:
        """Evaluate components until non-unknown states settle."""
        cache = cache or self._cache_getter()
        # The model's own code runs here, and a branch only Python takes may change what a component
        # holds: compiled code looks at every assumption again before its next use. Running the
        # schedule again at an accepted point is not such a place; compiled code was at that point.
        held = cache.__dict__
        held.pop("_checked_compiled", None)
        held.pop("_entries_checked", None)
        forget_verified()
        if engine_enabled() and run_evaluation(cache, max_passes, tolerance):
            return
        # Components can write derived outputs, but the current nonlinear unknowns
        # must remain fixed throughout each residual evaluation.
        iteration_snapshot = cache.snapshot_iteration_variables()
        callables = cache.evaluate_state_callables
        all_callables = callables
        last_deferred_errors: dict[Callable[[], None], BaseException] = {}
        max_change = float("inf")

        if transient:
            old_values = cache._collect_state_values_compact() if max_passes > 0 else []
            collect_change = cache._collect_state_values_compact_change
        else:
            old_values = cache.collect_state_values_compact()

            def collect_change(old, new):
                cache.collect_state_values_compact(new)
                return cache.max_state_change_compact(old, new)
        new_values: list[float | None] = [None] * len(old_values)

        journal = IterationRestorer(iteration_snapshot) if len(iteration_snapshot) >= 12 and callables else nullcontext()
        with journal as restorer:
            for _ in range(max_passes):
                pending: list[Callable[[], None]] = []
                evaluated_count = 0

                clock = _clock.ACTIVE
                for evaluate_states in all_callables:
                    try:
                        if restorer is not None:
                            restorer.active = True
                        if clock is None:
                            evaluate_states()
                        else:
                            _clock.run_component(clock, evaluate_states)
                    except Exception as error:
                        if _is_unassigned_state_error(error):
                            pending.append(evaluate_states)
                            last_deferred_errors[evaluate_states] = error
                            continue
                        raise
                    finally:
                        if restorer is None:
                            cache.restore_iteration_variables(iteration_snapshot)
                        else:
                            restorer.restore()

                    evaluated_count += 1
                    last_deferred_errors.pop(evaluate_states, None)

                max_change = collect_change(old_values, new_values)
                if not pending and max_change < tolerance:
                    return

                old_values, new_values = new_values, old_values

                if pending:
                    if evaluated_count == 0:
                        break
                    # Retry deferred components first after other outputs become available.
                    pending_set = set(pending)
                    all_callables = tuple(pending) + tuple(c for c in callables if c not in pending_set)
                else:
                    all_callables = callables

        if last_deferred_errors and not transient:
            lines = ["Component evaluation could not resolve unassigned States:"]
            for evaluate_states, error in last_deferred_errors.items():
                lines.append(f"  - {_callable_name(evaluate_states)}: {str(error).splitlines()[0]}")
            raise FullFlowConfigurationError("\n".join(lines))

        if last_deferred_errors:
            lines = [
                "Transient component evaluation did not settle because one or more components still referenced unassigned States.",
                "",
                "Deferred components:",
            ]
            for evaluate_states, error in last_deferred_errors.items():
                lines.append(f"  - {_callable_name(evaluate_states)}: {str(error).splitlines()[0]}")
            raise FullFlowConfigurationError("\n".join(lines)) from None

        if not transient:
            raise FullFlowConfigurationError(
                f"Steady-state derived states did not settle after {max_passes} passes "
                f"(change={max_change:.3e}, tolerance={tolerance:.3e})."
            )

        if max_change >= tolerance:
            raise FullFlowConfigurationError(
                f"Transient derived states did not settle after {max_passes} passes "
                f"(change={max_change:.3e}, tolerance={tolerance:.3e})."
            )
