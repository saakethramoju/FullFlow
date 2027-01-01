"""Lumped fluid and solid storage nodes with mass and energy balances."""

from __future__ import annotations

from numbers import Real
from typing import TYPE_CHECKING

from fullflow.System import Component

if TYPE_CHECKING:
    from fullflow.System import Network, State


class Solid(Component):
    """Lumped thermal-capacitance solid node.

    Use it for a part whose temperature is nearly uniform, such as a thin wall or a
    small block: give ``mass`` and ``specific_heat`` to let it store heat in transient
    runs. When the Biot number is large the part has strong internal gradients; split
    it into several nodes. ``heat_rate`` is the heat that goes into the solid."""

    def __init__(
        self,
        name: str,
        network: Network,
        temperature: State,
        mass: State | float | None = None,
        specific_heat: State | float | None = None,
        characteristic_length: State | float | None = None,
        thermal_conductivity: State | float | None = None,
        convection_coefficient: State | float | None = None,
        biot_number: State | None = None,
        heat_rate: State | float = 0.0,
    ):
        if (mass is None) != (specific_heat is None):
            raise ValueError(
                f"{name}: mass and specific_heat must be provided together. "
                "Provide both for thermal storage, or omit both for an algebraic thermal node."
            )

        # Inputs that are given may be States that other components work out later.
        self.stores_heat = mass is not None
        self.has_biot_inputs = (
            characteristic_length is not None
            and thermal_conductivity is not None
            and convection_coefficient is not None
        )

        self.temperature_dot = 0.0

        self.setup()

    def evaluate_states(self):
        if self.stores_heat:
            self.temperature_dot = self.heat_rate.value / (self.mass.value * self.specific_heat.value)
        else:
            self.temperature_dot = 0.0

        if not self.has_biot_inputs:
            return

        Lc = self.characteristic_length.value
        k = self.thermal_conductivity.value
        h = self.convection_coefficient.value

        self.biot_number.value = h * Lc / k

    @property
    def balances(self) -> list[tuple[State, float]]:
        """Return algebraic equations contributed by this component."""
        if self.stores_heat:
            return []

        return [(self.temperature, self.heat_rate.value)]

    @property
    def dynamics(self) -> list[tuple[State, float]]:
        """Return dynamic equations contributed by this component."""
        if not self.stores_heat:
            return []

        return [(self.temperature, self.temperature_dot)]

    @property
    def ignored_export_attributes(self):
        return super().ignored_export_attributes | {"stores_heat", "has_biot_inputs"}


class Volume(Component):
    """Lumped fluid control volume with mass and energy conservation.

    Use it for tanks, manifolds, and chambers where the fluid is well mixed and has a
    single pressure and temperature. In transient runs it stores mass and energy; in
    steady solves it balances them. It does not model stratification, sloshing, or
    wave travel; use several volumes for long lines. ``heat_rate`` and ``work_rate`` are
    what goes into the fluid."""

    ENERGY_VARIABLES = {
        "h": "enthalpy",
        "enthalpy": "enthalpy",
        "t": "temperature",
        "temp": "temperature",
        "temperature": "temperature",
    }

    def __init__(
        self,
        name: str,
        network: Network,
        pressure: State,
        volume: State | float | None = None,
        enthalpy: State | float | None = None,
        total_enthalpy_in: State | float | None = None,
        total_enthalpy_out: State | float | None = None,
        heat_rate: State | float | None = None,
        work_rate: State | float | None = None,
        work_pressure: State | float | None = None,
        temperature: State | None = None,
        density: State | None = None,
        internal_energy: State | None = None,
        mass_flow_in: State | float | None = None,
        mass_flow_out: State | float | None = None,
        energy_variable: str = "enthalpy",
        mass: State | None = None,
        total_internal_energy: State | None = None,
        boundary_work_rate: State | None = None,
    ):
        chosen = str(energy_variable).strip().lower()
        if chosen not in self.ENERGY_VARIABLES:
            raise ValueError(
                f"{name}: energy_variable must be one of {tuple(sorted(self.ENERGY_VARIABLES))}."
            )
        energy_variable = self.ENERGY_VARIABLES[chosen]

        # Inputs that are given may be States that other components work out later.
        self.stores_mass = volume is not None and density is not None
        # A volume given as a number is fixed and does no boundary work.
        self.fixed_volume = isinstance(volume, Real)

        if energy_variable == "temperature":
            has_energy_variable = temperature is not None
        else:
            has_energy_variable = enthalpy is not None

        self.stores_energy = (
            self.stores_mass
            and internal_energy is not None
            and has_energy_variable
        )

        # Downstream components may also assign outlet enthalpy after setup.
        self.balances_energy = self.stores_energy or (
            not self.stores_mass
            and has_energy_variable
        )

        if self.balances_energy and energy_variable == "temperature" and temperature is None:
            raise ValueError(
                f"{name}: temperature must be provided when energy_variable='temperature'."
            )

        if self.stores_mass and has_energy_variable and internal_energy is None:
            raise ValueError(
                f"{name}: transient energy storage requires internal_energy. "
                "For a steady-only algebraic node, omit volume or density."
            )

        # A flow that is given as zero carries nothing, and needs no enthalpy.
        flows_in = mass_flow_in is not None and not (isinstance(mass_flow_in, Real) and mass_flow_in == 0.0)
        flows_out = mass_flow_out is not None and not (isinstance(mass_flow_out, Real) and mass_flow_out == 0.0)
        if self.balances_energy and flows_in and total_enthalpy_in is None:
            raise ValueError(f"{name}: an energy balance with mass_flow_in requires total_enthalpy_in, "
                             "or mass_flow_in=0.0 where nothing flows in.")

        if self.balances_energy and flows_out and total_enthalpy_out is None and enthalpy is None:
            raise ValueError(
                f"{name}: an energy balance with mass_flow_out requires total_enthalpy_out or enthalpy, "
                "or mass_flow_out=0.0 where nothing flows out."
            )

        self.mass_dot = 0.0
        self.total_internal_energy_dot = 0.0

        self.setup()

        self.energy_variable.value = energy_variable

    @staticmethod
    def given(state) -> float:
        """The value of an input that may be left out, which is then zero."""
        if state is None or not state.is_assigned:
            return 0.0

        return state.value

    def evaluate_states(self):
        if self.stores_mass:
            self.mass.value = self.density.value * self.volume.value

            if self.stores_energy:
                self.total_internal_energy.value = self.mass.value * self.internal_energy.value

            # Expansion does work on the surroundings and reduces stored energy.
            if self.fixed_volume:
                self.boundary_work_rate.value = 0.0
            else:
                work_pressure = self.work_pressure.value if self.work_pressure.is_assigned else self.pressure.value
                self.boundary_work_rate.value = -work_pressure * self.volume.derivative.value

        mass_flow_in = self.given(self.mass_flow_in)
        mass_flow_out = self.given(self.mass_flow_out)
        self.mass_dot = mass_flow_in - mass_flow_out

        if self.balances_energy:
            energy = self.given(self.heat_rate) + self.given(self.work_rate) + self.given(self.boundary_work_rate)

            if mass_flow_in != 0.0:
                energy += mass_flow_in * self.total_enthalpy_in.value

            if mass_flow_out != 0.0:
                if self.total_enthalpy_out.is_assigned:
                    energy -= mass_flow_out * self.total_enthalpy_out.value
                else:
                    energy -= mass_flow_out * self.enthalpy.value

            self.total_internal_energy_dot = energy

    @property
    def balances(self) -> list[tuple[State, float]]:
        # Algebraic nodes expose conservation balances directly.
        """Return algebraic equations contributed by this component."""
        if self.stores_mass:
            return []

        if not self.balances_energy:
            return [(self.pressure, self.mass_dot)]

        energy = self.temperature if self.energy_variable.value == "temperature" else self.enthalpy
        return [(self.pressure, self.mass_dot), (energy, self.total_internal_energy_dot)]

    @property
    def dynamics(self) -> list[tuple[State, State, float]]:
        # Storage nodes expose (solve variable, stored quantity, derivative).
        """Return dynamic equations contributed by this component."""
        if not self.stores_mass:
            return []

        equations = [
            (self.pressure, self.mass, self.mass_dot),
        ]

        if self.stores_energy:
            equations.append(
                (
                    self.temperature if self.energy_variable.value == "temperature" else self.enthalpy,
                    self.total_internal_energy,
                    self.total_internal_energy_dot,
                )
            )

        return equations

    @property
    def ignored_export_attributes(self):
        return super().ignored_export_attributes | {"stores_mass", "fixed_volume", "stores_energy", "balances_energy"}
