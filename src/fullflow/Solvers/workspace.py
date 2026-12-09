"""Prepared reads of live state values for convergence checks."""

from typing import Any

import numpy as np

from fullflow.System.State import State
from fullflow.System.StateArray import StateArray


class CompactStatePlan:
    """Index unique state references and read whole-array sources once per group."""

    def __init__(self, state_refs, owners):
        indexes = {id(state): index for index, state in enumerate(state_refs)}
        groups = []
        covered = set()
        visited = set()

        def visit(value):
            if not isinstance(value, (StateArray, dict, list, tuple, set, frozenset)):
                return
            if id(value) in visited:
                return
            visited.add(id(value))
            if isinstance(value, StateArray):
                source = getattr(value, "_whole_array_source", None)
                expressions = getattr(value, "_whole_array_expressions", ())
                members = tuple(value._members.flat)
                if source is not None and len(members) == len(expressions) and all(
                    member._expr is expression for member, expression in zip(members, expressions)
                ):
                    positions = tuple(
                        (offset, indexes[id(member)])
                        for offset, member in enumerate(members)
                        if id(member) in indexes and indexes[id(member)] not in covered
                    )
                    if len(positions) > 1:
                        groups.append((value, positions))
                        covered.update(index for _, index in positions)
            elif isinstance(value, dict):
                for key, item in value.items():
                    visit(key)
                    visit(item)
            else:
                for item in value:
                    visit(item)

        for owner in owners:
            for value in owner.__dict__.values():
                visit(value)

        self.groups = tuple(groups)
        self.individual = tuple(
            (index, state) for index, state in enumerate(state_refs) if index not in covered
        )
        self.state_refs = state_refs

    @staticmethod
    def _settling_value(state: Any) -> float | None:
        """Return a comparable value for derived-state settling."""
        try:
            if type(state) is State and state._expr is None:
                value = state._value
            else:
                value = state.value if state.is_assigned else None
            if type(value) is float:
                return value
            if isinstance(value, np.ndarray):
                return value.copy()
            return float(value) if value is not None else None
        except Exception:
            return None

    def fill(self, output: list) -> None:
        read_value = self._settling_value
        for array, positions in self.groups:
            try:
                values = array.value.flat
                for offset, index in positions:
                    output[index] = float(values[offset])
            except Exception:
                for _, index in positions:
                    output[index] = read_value(self.state_refs[index])
        for index, state in self.individual:
            output[index] = read_value(state)

