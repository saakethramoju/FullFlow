"""Performance diagnostics derived from thrust, flow, and gas properties."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from fullflow.System import Component, State

if TYPE_CHECKING:
    from fullflow.System import Network


class SpecificImpulse(Component):
    """Specific impulse from thrust and propellant mass flow.

    Use it as an output for engine and thruster models. It only reports a figure of
    merit and adds no physics to the network."""

    def __init__(
        self,
        name: str,
        network: Network,
        thrust: State,
        mass_flow: State,
        gravitational_acceleration: float = 9.80665,
        specific_impulse: State | None = None
        ):
        self.setup()

    def evaluate_states(self):
        weight_flow = self.mass_flow.value * self.gravitational_acceleration.value
        self.specific_impulse.value = self.thrust.value / weight_flow if weight_flow != 0.0 else 0.0


class IdealCharacteristicVelocity(Component):
    """Ideal-gas characteristic velocity diagnostic.

    Use it to report the ideal characteristic velocity of a chamber from its gas
    properties. It assumes a calorically perfect gas and adds no physics to the
    network."""

    def __init__(
        self,
        name: str,
        network: Network,
        total_temperature: State,
        gas_constant: float,
        specific_heat_ratio: float,
        characteristic_velocity: State | None = None
        ):
        self.setup()

    def evaluate_states(self):
        g = self.specific_heat_ratio.value
        speed_squared = g * self.gas_constant.value* self.total_temperature.value
        numerator = math.sqrt(speed_squared) if speed_squared > 0.0 else 0.0
        denominator = g * (2.0 / (g + 1.0)) ** ((g + 1.0) / (2.0 * (g - 1.0)))
        self.characteristic_velocity.value = numerator / denominator
