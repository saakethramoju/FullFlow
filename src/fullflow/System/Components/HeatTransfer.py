"""Lumped heat exchange and compressible boundary-layer temperature relations."""

from __future__ import annotations

from typing import TYPE_CHECKING

from fullflow.System import Component

if TYPE_CHECKING:
    from fullflow.System import Network, State


class Conduction(Component):
    """One-dimensional conduction heat transfer between two temperature nodes.

    Use it for steady heat flow through a wall, bolt, or insulation layer between two
    lumped temperatures. It stores no heat; pair it with ``Solid`` nodes when the
    material's heat capacity matters. ``heat_rate`` is ``k A / L * (temperature2 -
    temperature1)``: the heat that goes into the node of ``temperature1``, positive
    where ``temperature2`` is the higher."""

    def __init__(
        self,
        name: str,
        network: Network,
        temperature1: State,
        temperature2: State,
        thermal_conductivity: State,
        length: float,
        conductive_area: float,
        heat_rate: State | None = None,
    ):
        self.setup()

    def evaluate_states(self):
        k = self.thermal_conductivity.value
        A = self.conductive_area.value
        L = self.length.value
        T1 = self.temperature1.value
        T2 = self.temperature2.value
        self.heat_rate.value = k * A / L * (T2 - T1)


class Radiation(Component):
    """Diffuse-gray radiation exchange between two surfaces.

    Use it for radiation between two surfaces with known areas, emissivities, and view
    factor. It assumes gray, diffuse surfaces and a non-participating medium between
    them. ``heat_rate`` is the heat that goes into surface 1, positive where surface 2
    is the hotter. A surface that emits nothing, or has no area or view of the other,
    exchanges nothing, but for a black surface 2, whose area does not count.
    ``stefan_boltzmann_constant`` is in W/m^2-K^4 unless you give it
    in the units of your model."""

    SIGMA = 5.670374419e-8  # W/m^2-K^4

    def __init__(
        self,
        name: str,
        network: Network,
        temperature1: State,
        temperature2: State,
        emissivity1: float,
        emissivity2: float,
        radiative_area1: float,
        radiative_area2: float | None = None,
        view_factor12: float = 1.0,
        heat_rate: State | None = None,
        stefan_boltzmann_constant: State | float = SIGMA,
    ):
        self.setup()

        if radiative_area2 is None:
            self.radiative_area2.value = self.radiative_area1.value

    def evaluate_states(self):
        T1 = self.temperature1.value
        T2 = self.temperature2.value

        eps1 = self.emissivity1.value
        eps2 = self.emissivity2.value

        A1 = self.radiative_area1.value
        A2 = self.radiative_area2.value

        F12 = self.view_factor12.value

        # A surface that emits nothing, or that has no area or view of the other, exchanges nothing.
        # A black surface 2 adds no resistance, whatever its area.
        if eps1 <= 0.0 or eps2 <= 0.0 or A1 <= 0.0 or F12 <= 0.0 or (A2 <= 0.0 and eps2 != 1.0):
            self.heat_rate.value = 0.0
        else:
            surface2 = 0.0 if eps2 == 1.0 else (1.0 - eps2) / (eps2 * A2)
            denominator = (1.0 - eps1) / (eps1 * A1) + 1.0 / (A1 * F12) + surface2
            self.heat_rate.value = self.stefan_boltzmann_constant.value * (T2**4 - T1**4) / denominator


class AmbientRadiation(Component):
    """Radiation exchange between a surface and a large ambient enclosure.

    Use it when a surface radiates to surroundings much larger than itself, such as
    space or a test cell. For exchange between two finite surfaces use ``Radiation``.

    The emissivity of a large enclosure does not matter, so leave ``ambient_emissivity``
    at 1 for one. With a value below 1 the formula is that of two equal surfaces that
    face each other closely, such as two large parallel plates. ``heat_rate`` is the
    heat that goes into the surface, positive where the surroundings are the hotter.
    ``stefan_boltzmann_constant`` is in W/m^2-K^4 unless you give it in the units of
    your model."""

    SIGMA = 5.670374419e-8  # W/m^2-K^4

    def __init__(
        self,
        name: str,
        network: Network,
        solid_temperature: State,
        ambient_temperature: State | float,
        emissivity: State | float,
        radiative_area: State | float,
        ambient_emissivity: State | float = 1.0,
        heat_rate: State | None = None,
        stefan_boltzmann_constant: State | float = SIGMA,
    ):
        self.setup()

    def evaluate_states(self):
        Ts = self.solid_temperature.value
        Tamb = self.ambient_temperature.value

        eps_s = self.emissivity.value
        eps_amb = self.ambient_emissivity.value

        A = self.radiative_area.value

        # A surface that emits nothing, at a trial point, exchanges nothing.
        if eps_s > 0.0 and eps_amb > 0.0:
            denominator = 1.0 / eps_s + 1.0 / eps_amb - 1.0
            self.heat_rate.value = self.stefan_boltzmann_constant.value * A * (Tamb**4 - Ts**4) / denominator
        else:
            self.heat_rate.value = 0.0


class Convection(Component):
    """Convective heat transfer between a wall/surface state and a fluid state.

    Use it with a heat-transfer coefficient, constant or from a correlation component,
    to move heat between a surface and a fluid. It does not compute the coefficient
    itself."""

    def __init__(
        self,
        name: str,
        network: Network,
        surface_temperature: State,
        fluid_temperature: State | float,
        convective_area: State | float,
        convection_coefficient: State | float,
        heat_rate: State | None = None,
    ):
        self.setup()

    def evaluate_states(self):
        Ts = self.surface_temperature.value
        Tf = self.fluid_temperature.value
        h = self.convection_coefficient.value
        A = self.convective_area.value

        self.heat_rate.value = h * A * (Tf - Ts)


class TemperatureRecoveryFactor(Component):
    """Boundary-layer recovery factor from Prandtl number.

    Use it for high-speed gas flow where friction heating raises the wall temperature
    toward stagnation. It uses the standard fits: ``Pr**(1/3)`` for a turbulent boundary
    layer and ``Pr**(1/2)`` for a laminar one, and 1 without a Prandtl number."""

    def __init__(
        self,
        name: str,
        network: Network,
        prandtl_number: State | None = None,
        recovery_factor: State | None = None,
        turbulent: bool = True,
    ):
        self.setup()

    def evaluate_states(self):
        if self.prandtl_number is None or not self.prandtl_number.is_assigned:
            self.recovery_factor.value = 1.0
            return

        # A Prandtl number below zero, at a trial point, recovers nothing, as one of zero does.
        Pr = max(self.prandtl_number.value, 0.0)

        if self.turbulent.value:
            self.recovery_factor.value = Pr ** (1.0 / 3.0)
        else:
            self.recovery_factor.value = Pr ** 0.5


class AdiabaticWallTemperature(Component):
    """Adiabatic wall temperature for compressible boundary-layer heat transfer.

    Use it as the driving gas temperature for wall heat transfer in high-speed flow,
    such as nozzles and chambers. At low Mach number it reduces to the static
    temperature, and ``Convection`` with the fluid temperature is enough."""

    def __init__(
        self,
        name: str,
        network: Network,
        total_temperature: State,
        static_temperature: State,
        recovery_factor: State,
        adiabatic_wall_temperature: State | None = None,
    ):
        self.setup()

    def evaluate_states(self):
        T0 = self.total_temperature.value
        T = self.static_temperature.value
        r = self.recovery_factor.value

        self.adiabatic_wall_temperature.value = T + r * (T0 - T)


class EckertReferenceTemperature(Component):
    """Eckert reference temperature used for evaluating gas-side transport properties.

    Use it to pick the temperature at which gas viscosity and conductivity are taken
    when the wall and the gas differ strongly in temperature. It is an empirical
    film-temperature estimate."""

    def __init__(
        self,
        name: str,
        network: Network,
        wall_temperature: State,
        static_temperature: State,
        adiabatic_wall_temperature: State,
        reference_temperature: State | None = None,
    ):
        self.setup()

    def evaluate_states(self):
        Tw = self.wall_temperature.value
        T = self.static_temperature.value
        Taw = self.adiabatic_wall_temperature.value

        self.reference_temperature.value = 0.5 * Tw + 0.28 * T + 0.22 * Taw
