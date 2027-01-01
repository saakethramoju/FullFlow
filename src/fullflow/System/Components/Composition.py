"""Conservation of transported species and other stream-carried quantities."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from fullflow.System import Component, State
from fullflow.System.State import is_state_like

if TYPE_CHECKING:
    from fullflow.System import Network


class Composition(Component):
    """Conserve stream-carried scalar quantities in steady and transient networks.

    Use it to track mixture fractions, species, or tracers carried by mass flows
    through a junction or a well-mixed volume (pass ``mass`` for storage). The
    quantities are passive: they do not change the flow or the fluid properties unless
    your own components read them back.

    With a ``mass``, a stream that leaves the volume carries the volume's composition,
    also an inlet whose flow goes back. Without one, a stream's composition is as given
    whichever way it flows, so give the composition of what comes in."""

    def __init__(
        self,
        name: str,
        network: Network,
        inlets: list[tuple[State | float, dict[str, State | float] | None]],
        outlets: list[tuple[State | float, dict[str, State | float] | None]],
        solve: dict[str, State | float] | None = None,
        names: tuple[str, ...] | list[str] | str | None = None,
        mass: State | float | None = None,
    ):
        # A mass that is given may be one that another component works out later.
        self.stores = mass is not None
        self.setup()
        self.inlets.value = list(self.inlets.value)
        self.outlets.value = list(self.outlets.value)
        if self.solve.is_assigned:
            self.solve.value = {str(label): value for label, value in self.solve.value.items()}
        else:
            self.solve.value = {}
        if self.names.is_assigned:
            given = self.names.value
            self.names.value = (given,) if isinstance(given, str) else tuple(str(label) for label in given)
        else:
            self.names.value = tuple(self.solve.value)
        if not self.names.value:
            raise ValueError(
                f"{self.name}: no composition labels were provided. "
                "Pass names=(...) or solve={...}."
            )
        for streams in (self.inlets.value, self.outlets.value):
            for _, composition in streams:
                missing = [label for label in self.names.value if composition is None and label not in self.solve.value]
                if missing:
                    raise ValueError(
                        f"{self.name}: a stream uses None for {missing[0]!r}, "
                        f"but solve does not contain {missing[0]!r}."
                    )
        if self.stores:
            missing = [label for label in self.names.value if label not in self.solve.value]
            if missing:
                raise ValueError(
                    f"{self.name}: transient composition requires solve states for "
                    f"every transient label. Missing: {missing}."
                )
            non_states = [label for label in self.names.value if not is_state_like(self.solve.value[label])]
            if non_states:
                raise ValueError(
                    f"{self.name}: transient composition requires solve values to be States. "
                    f"These labels are not States: {non_states}."
                )
        # What the volume holds of each quantity, where it has a mass.
        self.amounts = {label: State(0.0) for label in self.names.value}

    @staticmethod
    def plain(value: State | float) -> Any:
        """The number of a State, or the number itself."""
        return value.value if is_state_like(value) else value

    def fraction(self, composition: dict[str, State | float] | None, name: str) -> float:
        """What a stream carries of ``name``: the solved value where its composition is None."""
        if composition is None:
            return float(self.plain(self.solve.value[name]))
        if name not in composition:
            return 0.0
        return float(self.plain(composition[name]))

    def flow_rates(self, names) -> dict[str, float]:
        """What comes in less what goes out, of each of ``names``."""
        rates = {name: 0.0 for name in names}
        for streams, sign in ((self.inlets.value, 1.0), (self.outlets.value, -1.0)):
            for mass_flow, composition in streams:
                flow = sign * float(self.plain(mass_flow))
                # What leaves a volume has the composition of the volume, also through an inlet.
                carried = None if self.stores and flow < 0.0 else composition
                for name in names:
                    rates[name] += flow * self.fraction(carried, name)
        return rates

    def evaluate_states(self) -> None:
        if not self.stores:
            return
        mass = float(self.mass.value)
        for name in self.names.value:
            self.amounts[name].value = mass * self.fraction(None, name)

    @property
    def balances(self):
        if self.stores:
            return []
        entries = [(name, value) for name, value in self.solve.value.items() if is_state_like(value)]
        rates = self.flow_rates([name for name, _ in entries])
        return [(value, rates[name]) for name, value in entries]

    @property
    def dynamics(self):
        if not self.stores:
            return []
        names = self.names.value
        rates = self.flow_rates(names)
        return [(self.solve.value[name], self.amounts[name], rates[name]) for name in names]

    @property
    def ignored_export_attributes(self):
        return super().ignored_export_attributes | {"amounts", "stores"}
