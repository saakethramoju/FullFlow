"""Darcy friction-factor correlations for internal flow."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from fullflow.System import Component

if TYPE_CHECKING:
    from fullflow.System import Network, State


class Colebrook(Component):
    """Darcy friction factor for developed flow in rough internal passages.

    Use Colebrook in turbulent flow when relative roughness matters. Below the
    configured transition Reynolds number, the component uses a laminar relation, and
    the friction factor jumps there: at 2,300 in a smooth round pipe from 0.028 to 0.047.

    ``poiseuille_number`` is the laminar ``f Re`` in Fanning's form, 16 for a round pipe,
    as ``RectanglePoiseuille`` and the others give it: the laminar Darcy factor is
    ``4 * poiseuille_number / Re``. In turbulent flow the Colebrook equation takes the
    laminar-equivalent diameter ``16 * hydraulic_diameter / poiseuille_number``, for the
    roughness too, and ``reynolds_number`` is then that of this diameter."""

    def __init__(
        self,
        name: str,
        network: Network,
        mass_flow: State,
        friction_factor: State,
        hydraulic_diameter: State | float,
        dynamic_viscosity: State,
        cross_sectional_area: State | float,
        poiseuille_number: float = 16,
        roughness: State | float = 0.0,
        reynolds_number: State | float | None = None,
        reynolds_number_threshold: State | float = 2300.0,
    ):
        self.setup()

    def evaluate_states(self):
        mdot = abs(self.mass_flow.value)
        mu = self.dynamic_viscosity.value
        A = self.cross_sectional_area.value
        Dh = self.hydraulic_diameter.value
        Po = self.poiseuille_number.value
        # A wall that a trial point makes smoother than smooth is smooth.
        e = max(self.roughness.value, 0.0)

        # A passage that a trial point closes passes nothing, nor does a fluid there without viscosity.
        passes = Dh > 0.0 and mu > 0.0 and mu * A > 0.0
        Re_Dh = mdot * Dh / (mu * A) if passes else 0.0
        Deff = 16.0 * Dh / Po
        Re_eff = mdot * Deff / (mu * A) if passes else 0.0

        Re_Dh = max(Re_Dh, 1e-12)
        Re_eff = max(Re_eff, 1e-12)

        self.Deff = Deff

        is_turbulent = Re_Dh > self.reynolds_number_threshold.value

        if not is_turbulent:
            self.reynolds_number.value = Re_Dh
            f = 4*Po/Re_Dh
        else:
            self.reynolds_number.value = Re_eff
            f = self.colebrook_explicit(Re_eff, e, Deff)

        self.friction_factor.value = f

    def colebrook_explicit(self, Re, roughness, hydraulic_diameter):
        """The Colebrook equation, solved exactly with the Wright omega function."""
        a = 2.51 / Re
        b = roughness / (3.7 * hydraulic_diameter)
        c = 0.5 * math.log(10.0)

        y = math.log(c / a) + c * b / a
        from scipy.special import wrightomega

        x = wrightomega(y) / c - b / a

        return 1.0 / x**2


class Churchill(Component):
    """Continuous Darcy friction factor from laminar through turbulent flow.

    Use it when a simulation crosses the transition regime and a smooth correlation
    is more useful numerically than switching abruptly between separate formulas.
    ``poiseuille_number`` is the laminar ``f Re`` in Fanning's form, 16 for a round pipe:
    the Reynolds number and the roughness are those of the laminar-equivalent diameter
    ``16 * hydraulic_diameter / poiseuille_number``, with which the laminar Darcy factor
    is ``4 * poiseuille_number / Re`` of the hydraulic diameter."""

    def __init__(
        self,
        name: str,
        network: Network,
        mass_flow: State,
        friction_factor: State,
        hydraulic_diameter: State | float,
        dynamic_viscosity: State,
        cross_sectional_area: State | float,
        roughness: State | float = 0.0,
        poiseuille_number: float = 16,
        reynolds_number: State | float | None = None,
    ):
        self.setup()
        self.Deff = 16*self.hydraulic_diameter.value / self.poiseuille_number.value

    def evaluate_states(self):
        self.Deff = 16 * self.hydraulic_diameter.value / self.poiseuille_number.value
        mu = self.dynamic_viscosity.value
        # A passage that a trial point closes passes nothing, nor does a fluid there without viscosity.
        passes = self.Deff > 0.0 and mu > 0.0 and mu * self.cross_sectional_area.value > 0.0
        self.reynolds_number.value = (
            abs(self.mass_flow.value)
            * self.Deff
            / (mu * self.cross_sectional_area.value)
        ) if passes else 0.0

        self.reynolds_number.value = max(self.reynolds_number.value, 1e-12)
        Re = self.reynolds_number.value
        # A wall that a trial point makes smoother than smooth is smooth.
        relative_roughness = max(self.roughness.value, 0.0) / self.Deff if passes else 0.0

        A = (2.457 * math.log(1.0 / ((7.0 / Re) ** 0.9 + 0.27 * relative_roughness))) ** 16
        B = (37530.0 / Re) ** 16
        f = 8.0 * ((8.0 / Re) ** 12 + (A + B) ** (-1.5)) ** (1.0 / 12.0)

        self.friction_factor.value = f


    @property
    def ignored_export_attributes(self) -> set[str]:
        return super().ignored_export_attributes | {
            "Deff",
        }


class PetukhovFriction(Component):
    """Darcy friction factor for smooth, developed internal flow.

    Use it for turbulent smooth-wall tubes, particularly alongside the Petukhov or
    Gnielinski heat-transfer correlations; use Colebrook when roughness matters. It is
    ``(0.790 ln(Re) - 1.64)**-2`` above ``reynolds_number_threshold``, and below it the
    laminar ``4 * poiseuille_number / Re``, where ``poiseuille_number`` is the laminar
    ``f Re`` in Fanning's form, 16 for a round pipe. The factor jumps at the threshold:
    at 2,300 from 0.028 to 0.050."""

    def __init__(
        self,
        name: str,
        network: Network,
        mass_flow: State,
        friction_factor: State,
        hydraulic_diameter: State | float,
        dynamic_viscosity: State,
        cross_sectional_area: State | float,
        poiseuille_number: float = 16,
        reynolds_number: State | float | None = None,
        reynolds_number_threshold: State | float = 2300.0,
    ):
        self.setup()

    def evaluate_states(self):
        mdot = abs(self.mass_flow.value)
        mu = self.dynamic_viscosity.value
        A = self.cross_sectional_area.value
        Dh = self.hydraulic_diameter.value
        Po = self.poiseuille_number.value

        # A passage that a trial point closes passes nothing, nor does a fluid there without viscosity.
        Re = mdot * Dh / (mu * A) if Dh > 0.0 and mu > 0.0 and mu * A > 0.0 else 0.0
        Re = max(Re, 1e-12)

        self.reynolds_number.value = Re

        is_turbulent = Re > self.reynolds_number_threshold.value

        if not is_turbulent:
            f = 4.0 * Po / Re
        else:
            f = (0.79 * math.log(Re) - 1.64) ** -2

        self.friction_factor.value = f
