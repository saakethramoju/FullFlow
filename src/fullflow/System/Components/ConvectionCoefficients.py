"""Empirical heat-transfer correlations for internal and external flow."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from fullflow.System import Component

if TYPE_CHECKING:
    from fullflow.System import Network, State

# A pipe correlation for turbulent flow is used alone from the second Reynolds number on. Up
# to the first the flow is laminar, with a Nusselt number that does not change with the flow,
# and between the two the Nusselt number goes from one to the other in a straight line.
LAMINAR_END = 2300.0
TURBULENT_START = 4000.0


class Gnielinski(Component):
    """Internal-flow correlation for developed single-phase pipe flow, with a Darcy friction factor.

    Use it when a Darcy friction factor is available, especially from the transition
    to high turbulence. Below a Reynolds number of 2,300 the flow is laminar and the
    Nusselt number is ``laminar_nusselt_number``: 3.66 is for a round pipe with a wall at
    one temperature, 4.36 for an even heat flux, and other shapes have their own. Above
    4,000 it is the correlation, and in between a straight line from one to the other.
    The correlation holds for Prandtl numbers from 0.5 to 2,000."""

    def __init__(
        self,
        name: str,
        network: Network,
        mass_flow: State,
        hydraulic_diameter: State | float,
        friction_factor: State | float,
        fluid_conductivity: State,
        fluid_specific_heat: State,
        fluid_dynamic_viscosity: State,
        cross_sectional_area: State | float,
        reynolds_number: State | float | None = None,
        prandtl_number: State | float | None = None,
        nusselt_number: State | float | None = None,
        stanton_number: State | float | None = None,
        convection_coefficient: State | None = None,
        laminar_nusselt_number: State | float = 3.66,
    ):
        self.setup()

        self.Re_given = reynolds_number is not None
        self.Pr_given = prandtl_number is not None

    def evaluate_states(self):
        Dh = self.hydraulic_diameter.value
        f = self.friction_factor.value
        k = self.fluid_conductivity.value
        Cp = self.fluid_specific_heat.value
        mu = self.fluid_dynamic_viscosity.value
        A = self.cross_sectional_area.value
        mdot = abs(self.mass_flow.value)

        if self.Re_given:
            Re = self.reynolds_number.value
        else:
            # A passage that a trial point closes passes nothing, nor does a fluid there without viscosity.
            Re = mdot * Dh / (mu * A) if Dh > 0.0 and mu > 0.0 and mu * A > 0.0 else 0.0
            self.reynolds_number.value = Re

        if self.Pr_given:
            Pr = self.prandtl_number.value
        else:
            Pr = mu * Cp / k if k > 0.0 else 0.0
            self.prandtl_number.value = Pr

        turbulent = min(max((Re - LAMINAR_END) / (TURBULENT_START - LAMINAR_END), 0.0), 1.0)
        Nu = self.laminar_nusselt_number.value
        if turbulent > 0.0:
            correlation = 0.0
            # Below no friction or no Prandtl number, at a trial point, turbulence carries no heat, as at zero.
            if f > 0.0 and Pr > 0.0:
                correlation = (f / 8.0) * (Re - 1000.0) * Pr / (1.0 + 12.7 * (f / 8.0) ** 0.5 * (Pr ** (2.0 / 3.0) - 1.0))
            Nu = (1.0 - turbulent) * Nu + turbulent * correlation

        # Where there is no passage, or no fluid that conducts, no heat goes.
        self.convection_coefficient.value = Nu * k / Dh if Dh > 0.0 and k > 0.0 else 0.0

        self.nusselt_number.value = Nu
        self.stanton_number.value = Nu / (Re * Pr) if Re * Pr != 0.0 else 0.0


class Miropolskii(Component):
    """Forced-convection correlation for two-phase film-boiling flow.

    Use it when a vapor film controls heat transfer and vapor quality plus liquid
    and vapor properties are available; it is not a single-phase correlation. A
    quality below 0 or above 1 counts as 0 or 1 in the correlation. Far below the
    critical point its correction factor would fall below zero: it is 0 there, and
    the component says so when a solve ends there."""

    def __init__(
        self,
        name: str,
        network: Network,
        mass_flow: State,
        hydraulic_diameter: State | float,
        cross_sectional_area: State | float,
        quality: State | float,
        vapor_density: State,
        vapor_specific_heat: State,
        vapor_dynamic_viscosity: State,
        vapor_conductivity: State,
        liquid_density: State,
        reynolds_number: State | float | None = None,
        prandtl_number: State | float | None = None,
        correction_factor: State | float | None = None,
        nusselt_number: State | float | None = None,
        stanton_number: State | float | None = None,
        convection_coefficient: State | None = None,
    ):
        self.setup()

        self.Re_given = reynolds_number is not None
        self.Pr_given = prandtl_number is not None

    def evaluate_states(self):
        mdot = abs(self.mass_flow.value)
        Dh = self.hydraulic_diameter.value
        A = self.cross_sectional_area.value
        x = min(max(self.quality.value, 0.0), 1.0)
        rho_v = self.vapor_density.value
        Cp_v = self.vapor_specific_heat.value
        mu_v = self.vapor_dynamic_viscosity.value
        k_v = self.vapor_conductivity.value
        rho_l = self.liquid_density.value

        # A passage that a trial point closes passes nothing.
        G = mdot / A if A > 0.0 else 0.0

        if self.Re_given:
            Re = self.reynolds_number.value
        else:
            # A liquid is never lighter than its vapor: the nearest is where the two densities meet.
            density_ratio = min(rho_v / rho_l, 1.0) if rho_l > 0.0 else 1.0
            Re = (G * Dh / mu_v) * (x + density_ratio * (1.0 - x)) if Dh > 0.0 and mu_v > 0.0 else 0.0
            self.reynolds_number.value = Re

        if self.Pr_given:
            Pr = self.prandtl_number.value
        else:
            Pr = Cp_v * mu_v / k_v if k_v > 0.0 else 0.0
            self.prandtl_number.value = Pr

        # It is 1 where the two densities meet, at the critical point. Far below it, where the
        # liquid is more than about 300 times as dense, the factor would fall below zero: no heat goes.
        # With no vapor density, the liquid is endlessly denser: no heat goes, but where all is vapor.
        if rho_v > 0.0:
            Y = 1.0 - 0.1 * max(rho_l / rho_v - 1.0, 0.0)**0.4 * (1.0 - x)**0.4
        else:
            Y = 1.0 if x == 1.0 else 0.0
        if Y < 0.0:
            self.warning = "The liquid is so much denser than the vapor that the correction factor is 0."
            Y = 0.0

        # Below no flow or no Prandtl number, at a trial point, no heat goes, as at zero.
        Nu = 0.023 * Re**0.8 * Pr**0.4 * Y if Re > 0.0 and Pr > 0.0 else 0.0

        self.correction_factor.value = Y
        self.nusselt_number.value = Nu
        self.stanton_number.value = Nu / (Re * Pr) if Re * Pr != 0.0 else 0.0
        self.convection_coefficient.value = Nu * k_v / Dh if Dh > 0.0 and k_v > 0.0 else 0.0


class Petukhov(Component):
    """Internal-flow correlation for developed single-phase flow, with a Darcy friction factor.

    Use it for strongly turbulent tube flow with a known Darcy friction factor;
    Gnielinski is generally preferable closer to the transition regime. Below a
    Reynolds number of 2,300 the Nusselt number is ``laminar_nusselt_number``, above
    4,000 it is the correlation, and in between a straight line from one to the other;
    see ``Gnielinski``. The correlation holds for Prandtl numbers from 0.5 to 2,000."""

    def __init__(
        self,
        name: str,
        network: Network,
        mass_flow: State,
        hydraulic_diameter: State | float,
        friction_factor: State | float,
        fluid_conductivity: State,
        fluid_specific_heat: State,
        fluid_dynamic_viscosity: State,
        cross_sectional_area: State | float,
        reynolds_number: State | float | None = None,
        prandtl_number: State | float | None = None,
        nusselt_number: State | float | None = None,
        stanton_number: State | float | None = None,
        convection_coefficient: State | None = None,
        laminar_nusselt_number: State | float = 3.66,
    ):
        self.setup()

        self.Re_given = reynolds_number is not None
        self.Pr_given = prandtl_number is not None

    def evaluate_states(self):
        Dh = self.hydraulic_diameter.value
        f = self.friction_factor.value
        k = self.fluid_conductivity.value
        Cp = self.fluid_specific_heat.value
        mu = self.fluid_dynamic_viscosity.value
        A = self.cross_sectional_area.value
        mdot = abs(self.mass_flow.value)

        if self.Re_given:
            Re = self.reynolds_number.value
        else:
            # A passage that a trial point closes passes nothing, nor does a fluid there without viscosity.
            Re = mdot * Dh / (mu * A) if Dh > 0.0 and mu > 0.0 and mu * A > 0.0 else 0.0
            self.reynolds_number.value = Re

        if self.Pr_given:
            Pr = self.prandtl_number.value
        else:
            Pr = mu * Cp / k if k > 0.0 else 0.0
            self.prandtl_number.value = Pr

        turbulent = min(max((Re - LAMINAR_END) / (TURBULENT_START - LAMINAR_END), 0.0), 1.0)
        Nu = self.laminar_nusselt_number.value
        if turbulent > 0.0:
            correlation = 0.0
            # Below no friction or no Prandtl number, at a trial point, turbulence carries no heat, as at zero.
            if f > 0.0 and Pr > 0.0:
                correlation = ((f / 8.0) * Re * Pr) / (
                    1.07
                    + 12.7 * (f / 8.0) ** 0.5 * (Pr ** (2.0 / 3.0) - 1.0)
                )
            Nu = (1.0 - turbulent) * Nu + turbulent * correlation

        # Where there is no passage, or no fluid that conducts, no heat goes.
        self.convection_coefficient.value = Nu * k / Dh if Dh > 0.0 and k > 0.0 else 0.0
        self.nusselt_number.value = Nu
        self.stanton_number.value = Nu / (Re * Pr) if Re * Pr != 0.0 else 0.0


class SiederTate(Component):
    """Internal-flow correlation with a wall-viscosity correction.

    Use it when the wall and bulk temperatures differ enough that viscosity changes
    materially across the thermal boundary layer. Below a Reynolds number of 2,300 the
    Nusselt number is ``laminar_nusselt_number``, above 4,000 it is the correlation, and
    in between a straight line from one to the other; see ``Gnielinski``."""

    def __init__(
        self,
        name: str,
        network: Network,
        mass_flow: State,
        hydraulic_diameter: State | float,
        fluid_conductivity: State,
        fluid_specific_heat: State,
        bulk_fluid_dynamic_viscosity: State,
        wall_fluid_dynamic_viscosity: State,
        cross_sectional_area: State | float,
        reynolds_number: State | float | None = None,
        prandtl_number: State | float | None = None,
        nusselt_number: State | float | None = None,
        stanton_number: State | float | None = None,
        convection_coefficient: State | None = None,
        laminar_nusselt_number: State | float = 3.66,
    ):
        self.setup()

        self.Re_given = reynolds_number is not None
        self.Pr_given = prandtl_number is not None

    def evaluate_states(self):
        Dh = self.hydraulic_diameter.value
        k = self.fluid_conductivity.value
        Cp = self.fluid_specific_heat.value
        mu = self.bulk_fluid_dynamic_viscosity.value
        mu_w = self.wall_fluid_dynamic_viscosity.value
        A = self.cross_sectional_area.value
        mdot = abs(self.mass_flow.value)

        if self.Re_given:
            Re = self.reynolds_number.value
        else:
            # A passage that a trial point closes passes nothing, nor does a fluid there without viscosity.
            Re = mdot * Dh / (mu * A) if Dh > 0.0 and mu > 0.0 and mu * A > 0.0 else 0.0
            self.reynolds_number.value = Re

        if self.Pr_given:
            Pr = self.prandtl_number.value
        else:
            Pr = mu * Cp / k if k > 0.0 else 0.0
            self.prandtl_number.value = Pr

        turbulent = min(max((Re - LAMINAR_END) / (TURBULENT_START - LAMINAR_END), 0.0), 1.0)
        Nu = self.laminar_nusselt_number.value
        if turbulent > 0.0:
            correlation = 0.0
            # A trial point with no Prandtl number, or no viscosity at the wall, carries no heat by turbulence.
            if Pr > 0.0 and mu > 0.0 and mu_w > 0.0:
                correlation = 0.027 * Re**0.8 * Pr**(1.0 / 3.0) * (mu / mu_w)**0.14
            Nu = (1.0 - turbulent) * Nu + turbulent * correlation

        # Where there is no passage, or no fluid that conducts, no heat goes.
        self.convection_coefficient.value = Nu * k / Dh if Dh > 0.0 and k > 0.0 else 0.0

        self.nusselt_number.value = Nu
        self.stanton_number.value = Nu / (Re * Pr) if Re * Pr != 0.0 else 0.0


class DittusBoelter(Component):
    """Simple internal-flow correlation for smooth tubes.

    Use it for fully developed single-phase flow with modest property variation;
    prefer Sieder-Tate for large wall/bulk differences. The Prandtl number has the
    exponent 0.4 for a fluid that is heated and 0.3 for one that is cooled, which
    ``fluid_is_heated`` chooses. Below a Reynolds number of 2,300 the Nusselt number is
    ``laminar_nusselt_number``, above 4,000 it is the correlation, and in between a
    straight line from one to the other; see ``Gnielinski``."""

    def __init__(
        self,
        name: str,
        network: Network,
        mass_flow: State,
        hydraulic_diameter: State | float,
        fluid_conductivity: State,
        fluid_specific_heat: State,
        fluid_dynamic_viscosity: State,
        cross_sectional_area: State | float,
        reynolds_number: State | float | None = None,
        prandtl_number: State | float | None = None,
        nusselt_number: State | float | None = None,
        stanton_number: State | float | None = None,
        convection_coefficient: State | None = None,
        laminar_nusselt_number: State | float = 3.66,
        fluid_is_heated: State | bool = True,
    ):
        self.setup()

        self.Re_given = reynolds_number is not None
        self.Pr_given = prandtl_number is not None

    def evaluate_states(self):
        Dh = self.hydraulic_diameter.value
        k = self.fluid_conductivity.value
        Cp = self.fluid_specific_heat.value
        mu = self.fluid_dynamic_viscosity.value
        A = self.cross_sectional_area.value
        mdot = abs(self.mass_flow.value)

        if self.Re_given:
            Re = self.reynolds_number.value
        else:
            # A passage that a trial point closes passes nothing, nor does a fluid there without viscosity.
            Re = mdot * Dh / (mu * A) if Dh > 0.0 and mu > 0.0 and mu * A > 0.0 else 0.0
            self.reynolds_number.value = Re

        if self.Pr_given:
            Pr = self.prandtl_number.value
        else:
            Pr = mu * Cp / k if k > 0.0 else 0.0
            self.prandtl_number.value = Pr

        turbulent = min(max((Re - LAMINAR_END) / (TURBULENT_START - LAMINAR_END), 0.0), 1.0)
        Nu = self.laminar_nusselt_number.value
        if turbulent > 0.0:
            correlation = 0.0
            # Below no Prandtl number, at a trial point, turbulence carries no heat, as at zero.
            if Pr > 0.0:
                exponent = 0.4 if self.fluid_is_heated.value else 0.3
                correlation = 0.023 * Re**0.8 * Pr**exponent
            Nu = (1.0 - turbulent) * Nu + turbulent * correlation

        # Where there is no passage, or no fluid that conducts, no heat goes.
        self.convection_coefficient.value = Nu * k / Dh if Dh > 0.0 and k > 0.0 else 0.0

        self.nusselt_number.value = Nu
        self.stanton_number.value = Nu / (Re * Pr) if Re * Pr != 0.0 else 0.0


class Bartz(Component):
    """Gas-side convection correlation for rocket chambers and nozzles.

    Use it for high-speed reacting-gas heat transfer near chamber, throat, and nozzle
    walls; it is not intended for ordinary incompressible pipe convection.
    ``hydraulic_diameter`` is the local diameter, at the station the coefficient is
    for. ``throat_converging_radius`` is the radius of curvature of the throat; with it
    the coefficient has the factor ``(throat_diameter / throat_converging_radius)**0.1``,
    which needs ``throat_diameter``, the diameter of the throat itself."""

    def __init__(self,
                 name: str,
                 network: Network,
                 mass_flow: State,
                 hydraulic_diameter: State | float,
                 chamber_specific_heat: State,
                 chamber_prandtl_number: State,
                 chamber_dynamic_viscosity: State,
                 local_freestream_density: State,
                 mean_temperature_density: State,
                 mean_temperature_dynamic_viscosity: State,
                 throat_converging_radius: float | None = None,
                 convection_coefficient: State | None = None,
                 throat_diameter: State | float | None = None):
        self.setup()
        if self.throat_converging_radius.is_assigned and not self.throat_diameter.is_assigned:
            raise ValueError(
                f"{self.name}: throat_converging_radius needs throat_diameter as well. The factor of the "
                "curvature is (throat_diameter / throat_converging_radius)**0.1, with the diameter of the "
                "throat and not the local one. Give throat_diameter, or leave the radius out.")

    def evaluate_states(self):
        mdot = abs(self.mass_flow.value)
        D = self.hydraulic_diameter.value
        Cp0 = self.chamber_specific_heat.value
        Pr0 = self.chamber_prandtl_number.value
        mu0 = self.chamber_dynamic_viscosity.value
        rho = self.local_freestream_density.value
        rho_am = self.mean_temperature_density.value
        mu_am = self.mean_temperature_dynamic_viscosity.value
        A = (math.pi/4) * D**2

        if self.throat_converging_radius.is_assigned:
            rc = self.throat_converging_radius.value

            geometric_correction = (self.throat_diameter.value / rc) ** 0.1
        else:
            geometric_correction = 1

        # A solver may try a point with no density or viscosity, where the correlation has no meaning.
        if D > 0.0 and A > 0.0 and Pr0 > 0.0 and mu0 > 0.0 and rho > 0.0 and rho_am > 0.0 and mu_am > 0.0:
            X = (0.026/(D**0.2)) * (mu0**0.2 * Cp0 / Pr0**0.6) * (mdot/A)**0.8
            sigma = (rho_am/rho)**0.8 * (mu_am/mu0)**0.2
            hg = X * sigma * geometric_correction
        else:
            hg = 0.0

        self.convection_coefficient.value = hg


class VerticalPlateConvection(Component):
    """Natural convection at a vertical plate, by the correlation of Churchill and Chu.

    Use it for buoyancy-driven flow along a vertical surface at one temperature, at
    any Rayleigh number. ``characteristic_length`` is the height of the plate. For a
    plate that lies flat use ``HorizontalPlateConvection``."""

    def __init__(
        self,
        name: str,
        network: Network,
        wall_temperature: State,
        fluid_temperature: State,
        characteristic_length: State | float,
        fluid_density: State,
        fluid_specific_heat: State,
        fluid_dynamic_viscosity: State,
        fluid_conductivity: State,
        thermal_expansion_coefficient: State,
        gravitational_acceleration: State | float = 9.80665,
        grashof_number: State | float | None = None,
        prandtl_number: State | float | None = None,
        rayleigh_number: State | float | None = None,
        nusselt_number: State | float | None = None,
        convection_coefficient: State | None = None,
    ):
        self.setup()

    def evaluate_states(self):
        Tw = self.wall_temperature.value
        Tf = self.fluid_temperature.value
        L = self.characteristic_length.value
        rho = self.fluid_density.value
        Cp = self.fluid_specific_heat.value
        mu = self.fluid_dynamic_viscosity.value
        k = self.fluid_conductivity.value
        beta = self.thermal_expansion_coefficient.value
        g = self.gravitational_acceleration.value

        # A trial point with no plate, no gravitational_acceleration, or a fluid without viscosity, conductivity or heat
        # capacity carries no heat. The square of a viscosity may also be too small for a number.
        if not (L > 0.0 and g >= 0.0 and mu > 0.0 and mu**2 > 0.0 and k > 0.0 and Cp > 0.0):
            Gr = Pr = Ra = Nu = h = 0.0
        else:
            # A fluid that shrinks as it warms, as cold water does, is driven as hard the other way.
            Gr = g * abs(beta) * abs(Tw - Tf) * L**3 * rho**2 / mu**2
            Pr = Cp * mu / k
            Ra = Gr * Pr

            Nu = (0.825 + 0.387 * Ra**(1.0 / 6.0) / (1.0 + (0.492 / Pr)**(9.0 / 16.0))**(8.0 / 27.0))**2
            h = Nu * k / L

        self.grashof_number.value = Gr
        self.prandtl_number.value = Pr
        self.rayleigh_number.value = Ra
        self.nusselt_number.value = Nu
        self.convection_coefficient.value = h


class HorizontalPlateConvection(Component):
    """Natural convection at a horizontal plate, for the side that is exposed.

    Use it for buoyancy-driven flow above or below a flat surface at one temperature.
    ``characteristic_length`` is the area of the plate divided by its perimeter.
    ``faces_up`` says which side is exposed. A hot plate that faces up and a cold one
    that faces down stir the fluid, and carry more heat than the other two do: their
    Nusselt number is ``0.54 Ra**(1/4)`` up to a Rayleigh number of 1e7 and ``0.15
    Ra**(1/3)`` above, so it jumps by 6 % there. The other two have ``0.27 Ra**(1/4)``.
    For a plate that stands upright use ``VerticalPlateConvection``."""

    def __init__(
        self,
        name: str,
        network: Network,
        wall_temperature: State,
        fluid_temperature: State,
        characteristic_length: State | float,
        fluid_density: State,
        fluid_specific_heat: State,
        fluid_dynamic_viscosity: State,
        fluid_conductivity: State,
        thermal_expansion_coefficient: State,
        gravitational_acceleration: State | float = 9.80665,
        faces_up: State | bool = True,
        grashof_number: State | float | None = None,
        prandtl_number: State | float | None = None,
        rayleigh_number: State | float | None = None,
        nusselt_number: State | float | None = None,
        convection_coefficient: State | None = None,
    ):
        self.setup()

    def evaluate_states(self):
        Tw = self.wall_temperature.value
        Tf = self.fluid_temperature.value
        L = self.characteristic_length.value
        rho = self.fluid_density.value
        Cp = self.fluid_specific_heat.value
        mu = self.fluid_dynamic_viscosity.value
        k = self.fluid_conductivity.value
        beta = self.thermal_expansion_coefficient.value
        g = self.gravitational_acceleration.value

        # A trial point with no plate, no gravitational_acceleration, or a fluid without viscosity, conductivity or heat
        # capacity carries no heat. The square of a viscosity may also be too small for a number.
        carries = L > 0.0 and g >= 0.0 and mu > 0.0 and mu**2 > 0.0 and k > 0.0 and Cp > 0.0
        Gr = g * abs(beta) * abs(Tw - Tf) * L**3 * rho**2 / mu**2 if carries else 0.0
        Pr = Cp * mu / k if carries else 0.0
        Ra = Gr * Pr

        # The fluid at the plate rises where the plate is hot, or falls where it is cold. A
        # fluid that shrinks as it warms does the opposite.
        rises = (Tw > Tf) == (beta >= 0.0)
        if not carries:
            Nu = 0.0
        elif rises == bool(self.faces_up.value):
            # It leaves the plate, and other fluid takes its place.
            if Ra <= 1.0e7:
                Nu = 0.54 * Ra**0.25
            else:
                Nu = 0.15 * Ra**(1.0 / 3.0)
        else:
            # It is held against the plate.
            Nu = 0.27 * Ra**0.25

        self.grashof_number.value = Gr
        self.prandtl_number.value = Pr
        self.rayleigh_number.value = Ra
        self.nusselt_number.value = Nu
        self.convection_coefficient.value = Nu * k / L if carries else 0.0
