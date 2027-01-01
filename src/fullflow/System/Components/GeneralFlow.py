"""Lumped flow branches, restrictions, and hydraulic geometry."""

from __future__ import annotations

import math
import numpy as np
from typing import TYPE_CHECKING

from fullflow.System import Component, State

if TYPE_CHECKING:
    from fullflow.System import Network


class FlowTube(Component):

    """Finite-length flow branch with friction, gravity, and fluid inertia.

    Use it when transient flow acceleration or distributed pipe effects matter more
    than a simple quasi-steady restriction model. Friction is worked out with the
    density on the side the flow comes from: ``downstream_density`` where the flow
    goes back and that density is given. ``downstream_static_enthalpy`` is for a tube
    in which the flow can go back: ``total_enthalpy`` is then that of the downstream
    side while it does. Without it, the stream has the upstream enthalpy either way.

    Friction and gravity need ``upstream_density``: without it the tube has only its
    pressures and the inertia of what flows, whatever ``friction_factor`` and
    ``height_change`` say. Gravity takes the upstream density either way."""

    def __init__(
        self,
        name: str,
        network: Network,
        mass_flow: State,
        upstream_static_pressure: State,
        downstream_static_pressure: State,
        length: float,
        hydraulic_diameter: float,
        cross_sectional_area: float | None = None,
        upstream_density: State | None = None,
        downstream_density: State | None = None,
        friction_factor: float | None = None,
        upstream_speed_of_sound: float | None = None,
        downstream_speed_of_sound: float | None = None,
        gravitational_acceleration: float = 9.80665,
        height_change: float | None = None,
        upstream_static_enthalpy: State | None = None,
        total_enthalpy: State | None = None,
        normal_shock: State | bool | None = False,
        shock_mach_number: State | None = 0.0,
        downstream_static_enthalpy: State | None = None,
    ):
        self.setup()

    def evaluate_states(self):
        mdot = self.mass_flow.value

        p1 = self.upstream_static_pressure.value
        p2 = self.downstream_static_pressure.value
        g = self.gravitational_acceleration.value

        L = self.length.value
        D = self.hydraulic_diameter.value

        if not self.cross_sectional_area.is_assigned:
            self.cross_sectional_area.derive_from((math.pi / 4.0) * self.hydraulic_diameter**2)
        A = self.cross_sectional_area.value

        pressure = (p1 - p2) * A
        friction = 0.0
        inertia = 0.0
        gravity = 0.0

        self.normal_shock.value = False
        self.shock_mach_number.value = 0.0

        if self.upstream_density.is_assigned:
            rho1 = self.upstream_density.value
            u1 = mdot / (rho1 * A)

            if self.height_change.is_assigned:
                dh = self.height_change.value
                gravity = rho1 * g * dh * A

            # The side the flow comes from, which is the downstream one where it goes back.
            rho_from = rho1
            if mdot < 0.0 and self.downstream_density.is_assigned:
                rho_from = self.downstream_density.value

            if self.friction_factor.is_assigned:
                f = self.friction_factor.value
                Kf = f * L / (2.0 * rho_from * D * A**2)
                friction = Kf * mdot * abs(mdot) * A

            if mdot < 0.0 and self.downstream_static_enthalpy.is_assigned:
                h2 = self.downstream_static_enthalpy.value
                self.total_enthalpy.value = h2 + 0.5 * (mdot / (rho_from * A))**2
            elif self.upstream_static_enthalpy.is_assigned:
                h1 = self.upstream_static_enthalpy.value
                self.total_enthalpy.value = h1 + 0.5 * u1**2

            if self.downstream_density.is_assigned:
                rho2 = self.downstream_density.value
                u2 = mdot / (rho2 * A)
                inertia = mdot * (u2 - u1)

                if (
                    friction == 0.0
                    and gravity == 0.0
                    and self.upstream_speed_of_sound.is_assigned
                    and self.downstream_speed_of_sound.is_assigned
                ):
                    a1 = self.upstream_speed_of_sound.value
                    a2 = self.downstream_speed_of_sound.value

                    if mdot > 0.0:
                        p_pre = p1
                        rho_pre = rho1
                        u_pre = abs(u1)
                        a_pre = a1

                        p_post = p2
                        rho_post = rho2
                        u_post = abs(u2)
                        a_post = a2

                    elif mdot < 0.0:
                        p_pre = p2
                        rho_pre = rho2
                        u_pre = abs(u2)
                        a_pre = a2

                        p_post = p1
                        rho_post = rho1
                        u_post = abs(u1)
                        a_post = a1

                    else:
                        p_pre = p1
                        rho_pre = rho1
                        u_pre = 0.0
                        a_pre = a1

                        p_post = p2
                        rho_post = rho2
                        u_post = 0.0
                        a_post = a2

                    if a_pre > 0.0 and a_post > 0.0:
                        M_pre = u_pre / a_pre
                        M_post = u_post / a_post

                        if (
                            p_post > p_pre
                            and rho_post > rho_pre
                            and M_pre > 1.0
                            and M_post < 1.0
                        ):
                            self.normal_shock.value = True
                            self.shock_mach_number.value = M_pre

        self.momentum_error = pressure - friction - inertia - gravity
        self.mass_flow_dot = self.momentum_error / L

    @property
    def dynamics(self):
        # Flow inertia is a real dynamic equation.  SteadyState drives
        # mass_flow_dot to zero; Transient integrates mass_flow.
        """Return dynamic equations contributed by this component."""
        return [(self.mass_flow, self.mass_flow_dot)]


class AdiabaticFlow(Component):
    """Adiabatic connection that conserves total enthalpy between flow stations.

    Use it to connect states across a no-heat-transfer passage when detailed wall
    friction or geometric pressure-loss modeling is handled elsewhere. The flow goes
    from upstream to downstream only: where the enthalpies would drive it back, it is 0."""

    def __init__(
        self,
        name: str,
        network: Network,
        upstream_static_enthalpy: State,
        downstream_static_enthalpy: State,
        downstream_density: State,
        downstream_cross_sectional_area: State | float,
        upstream_density: State | None = None,
        upstream_cross_sectional_area: State | float | None = None,
        mass_flow: State | None = 0.0,
        total_enthalpy: State | None = 0.0,
    ):
        self.setup()

    def evaluate_states(self):
        h1 = self.upstream_static_enthalpy.value
        h2 = self.downstream_static_enthalpy.value
        rho2 = self.downstream_density.value
        A2 = self.downstream_cross_sectional_area.value

        self.mass_flow.value = 0.0
        self.total_enthalpy.value = h1

        if rho2 <= 0.0 or A2 <= 0.0:
            return

        upstream_finite_area = (
            self.upstream_density.is_assigned
            and self.upstream_cross_sectional_area.is_assigned
        )

        if upstream_finite_area:
            rho1 = self.upstream_density.value
            A1 = self.upstream_cross_sectional_area.value

            if rho1 <= 0.0 or A1 <= 0.0:
                return

            denominator = 1.0/(rho2*A2)**2 - 1.0/(rho1*A1)**2

            if denominator == 0.0:
                return

            mass_flow_squared = 2.0*(h1 - h2)/denominator

            if mass_flow_squared <= 0.0:
                return

            self.mass_flow.value = mass_flow_squared**0.5

            upstream_velocity = self.mass_flow.value/(rho1*A1)
            self.total_enthalpy.value = h1 + 0.5*upstream_velocity**2

        else:
            velocity_squared = 2.0*(h1 - h2)

            if velocity_squared <= 0.0:
                return

            downstream_velocity = velocity_squared**0.5

            self.mass_flow.value = rho2*A2*downstream_velocity
            self.total_enthalpy.value = h1


class DarcyWeisbach(Component):
    """Incompressible pipe branch using Darcy-Weisbach pressure loss.

    Use it for liquid or low-Mach internal flow when length, diameter, friction factor,
    and elevation describe the dominant pressure losses."""

    def __init__(
        self,
        name: str,
        network: Network,
        mass_flow: State,
        upstream_pressure: State,
        downstream_pressure: State,
        length: float,
        hydraulic_diameter: float,
        density: State,
        cross_sectional_area: State | float | None = None,
        friction_factor: State | float | None = None,
        gravitational_acceleration: State | float = 9.80665,
        height_change: State | float | None = None,
        effective_area: float | None = None,
    ):
        self.setup()

    def evaluate_states(self):
        mdot = self.mass_flow.value

        p1 = self.upstream_pressure.value
        p2 = self.downstream_pressure.value
        g = self.gravitational_acceleration.value

        L = self.length.value
        D = self.hydraulic_diameter.value
        rho = self.density.value

        if not self.cross_sectional_area.is_assigned:
            self.cross_sectional_area.derive_from((math.pi / 4.0) * self.hydraulic_diameter**2)
        A = self.cross_sectional_area.value

        if self.friction_factor.is_assigned:
            f = self.friction_factor.value
        else:
            f = 0.0

        if self.height_change.is_assigned:
            dh = self.height_change.value
        else:
            dh = 0.0

        # A solver may try a point with no density: no friction is counted there.
        friction_scale = 2.0 * rho * D * A**2
        Kf = f * L / friction_scale if friction_scale != 0.0 else 0.0

        pressure_drop = p1 - p2

        effective_area_value = 2.0 * rho * abs(pressure_drop)

        if effective_area_value > 0.0:
            self.effective_area.value = abs(mdot) / math.sqrt(effective_area_value)
        else:
            self.effective_area.value = 0.0

        pressure = (p1 - p2) * A
        friction = Kf * mdot * abs(mdot) * A
        gravity = rho * g * dh * A

        self.momentum_error = pressure - friction - gravity
        self.mass_flow_dot = self.momentum_error / L

    @property
    def dynamics(self):
        # Pipe inertia is represented by mass_flow_dot.  In steady state this
        # derivative is driven to zero, which recovers the usual pressure-loss
        # equation.
        """Return dynamic equations contributed by this component."""
        return [(self.mass_flow, self.mass_flow_dot)]


class DischargeCoefficient(Component):
    """Quasi-steady incompressible restriction represented by effective area CdA.

    Use it for short valves, fittings, and calibrated orifices where detailed pipe
    length and wall-friction effects are unnecessary.

    With a ``length``, the liquid has to speed up and slow down too, so the flow
    follows the pressure drop with a delay. The liquid that does so is in the line,
    whose area is ``line_area``; left out, it is the area of the opening. The valve
    may close during a run, by its coefficient or by its area, and then has no flow::

        DischargeCoefficient("Valve", network, upstream_pressure=p1, downstream_pressure=p2,
                             density=rho, discharge_coefficient=cd, cross_sectional_area=1e-4,
                             length=2.0, line_area=5e-4, mass_flow=flow)
    """

    def __init__(
        self,
        name: str,
        network: Network,
        upstream_pressure: State,
        downstream_pressure: State,
        density: State,
        discharge_coefficient: float,
        cross_sectional_area: float,
        length: float | None = None,
        mass_flow: State | None = None,
        line_area: float | None = None,
    ):
        self.setup()

        if self.length.is_assigned:
            for size in (self.length, self.line_area):
                if size.is_assigned and not size.value > 0.0:
                    raise ValueError(f"{self.name}: length and line_area must be positive.")

            # The solve finds this beside the flow: the flow over the effective area and the
            # square root of the inertance. It stays finite while the valve closes, where the
            # flow goes to zero. It starts where the flow is steady.
            self.scaled_flow = State(1.0)
            given = (self.upstream_pressure, self.downstream_pressure, self.density,
                     self.cross_sectional_area, self.line_area)
            if all(state.is_assigned for state in given[:4]):
                area = self.line_area.value if self.line_area.is_assigned else self.cross_sectional_area.value
                push = (self.upstream_pressure.value - self.downstream_pressure.value) * area / self.length.value
                if push != 0.0:
                    self.scaled_flow.value = math.copysign(math.sqrt(2.0 * abs(self.density.value * push)), push)

    def evaluate_states(self) -> None:

        P1 = self.upstream_pressure.value
        P2 = self.downstream_pressure.value
        rho = self.density.value
        Cd = self.discharge_coefficient.value
        A = self.cross_sectional_area.value

        dP = P1 - P2

        if self.length.is_assigned:
            L = self.length.value

            # The flow obeys (L / A_line) * dmdot/dt = dP - mdot|mdot| / (2 rho (Cd A)^2). With
            # mdot = Cd A sqrt(L / A_line) * v, nothing is divided by the opening.
            if self.line_area.is_assigned:
                A_line = self.line_area.value
                scale = Cd * A * math.sqrt(L / A_line)
            else:
                A_line = A
                scale = Cd * math.sqrt(max(A, 0.0) * L)

            v = self.scaled_flow.value
            self.mass_flow_dot = dP * A_line / L - v * abs(v) / (2.0 * rho)
            self.flow_error = scale * v - self.mass_flow.value

        else:
            sign = np.sign(dP)
            value = max(0.0, 2.0 * rho * abs(dP))

            self.mass_flow.value = sign * Cd * A * math.sqrt(value)

    @property
    def dynamics(self):
        # Without length this is a direct algebraic calculator: mass_flow is
        # written explicitly from pressure drop, so no solver equation is added.
        # With length, the branch has flow inertia and mass_flow_dot is a real
        # dynamic equation.
        """Return dynamic equations contributed by this component."""
        if self.length.is_assigned:
            return [(self.mass_flow, self.mass_flow_dot)]
        return []

    @property
    def balances(self):
        """Return algebraic equations contributed by this component."""
        if self.length.is_assigned:
            return [(self.scaled_flow, self.flow_error)]
        return []

    @property
    def ignored_export_attributes(self):
        # Left out, line_area is not saved either: a file is as it was before there was one.
        hidden = {"scaled_flow", "flow_error"} | (set() if self.line_area.is_assigned else {"line_area"})
        return super().ignored_export_attributes | hidden


class CavitatingVenturi(Component):
    """Liquid restriction that limits flow when throat pressure reaches vapor pressure.

    Use it for cavitating venturis and liquid flow-control devices designed to become
    insensitive to downstream pressure after cavitation begins.

    ``cavitating_discharge_coefficient`` is for the pressure drop from upstream to the
    throat, and ``noncavitating_discharge_coefficient`` is for the whole pressure drop,
    from upstream to downstream. Left out, the second is
    ``cavitating_discharge_coefficient / sqrt(1 - pressure_recovery_factor)``, with
    which the flow is the same on both sides of the pressure where cavitation starts.
    With a coefficient of your own that does not fit the other so, the flow jumps there.
    Flow that goes back does not cavitate, and has the noncavitating coefficient over
    the whole pressure drop."""

    def __init__(
        self,
        name: str,
        network: Network,
        upstream_pressure: State,
        downstream_pressure: State,
        density: State,
        throat_area: float,
        vapor_pressure: State,
        pressure_recovery_factor: float = 0.85,
        cavitating_discharge_coefficient: float = 0.94,
        noncavitating_discharge_coefficient: float | None = None,
        mass_flow: State | None = None,
        cavitating: bool = False,
    ):
        self.setup()

    def evaluate_states(self):
        P1 = self.upstream_pressure.value
        P2 = self.downstream_pressure.value
        rho = self.density.value
        A = self.throat_area.value
        Pvap = self.vapor_pressure.value
        R = self.pressure_recovery_factor.value
        Cd_cav = self.cavitating_discharge_coefficient.value
        if self.noncavitating_discharge_coefficient.is_assigned:
            Cd_noncav = self.noncavitating_discharge_coefficient.value
        elif R < 1.0:
            # The pressure drop to the throat is (P1 - P2) / (1 - R) until it cavitates.
            Cd_noncav = Cd_cav / math.sqrt(1.0 - R)
        else:
            Cd_noncav = Cd_cav

        dP = P1 - P2
        sign = np.sign(dP)

        P2_critical = Pvap + R * (P1 - Pvap)
        self.critical_downstream_pressure = P2_critical

        cavitating = dP > 0.0 and P2 <= P2_critical
        self.cavitating.value = cavitating

        if cavitating:
            self.throat_pressure = Pvap

            dP_cav = P1 - Pvap
            value = max(0.0, 2.0 * rho * dP_cav)

            self.mass_flow.value = Cd_cav * A * math.sqrt(value)

        else:
            if dP > 0.0 and R < 1.0:
                self.throat_pressure = P1 - dP / (1.0 - R)
            else:
                self.throat_pressure = P1

            value = max(0.0, 2.0 * rho * abs(dP))

            self.mass_flow.value = sign * Cd_noncav * A * math.sqrt(value)

    @property
    def ignored_export_attributes(self):
        return super().ignored_export_attributes | {"critical_downstream_pressure"}


class FlashingOrifice(Component):
    """Orifice or injector for a liquid that can boil on its way through, such as liquid
    oxygen or nitrous oxide near their vapor pressure.

    The flow is the model of Dyer, Doran, Dunn et al. (AIAA 2007-5702): a mean of the flow
    of a liquid that has no time to boil and that of a mixture in equilibrium, weighed by
    ``kappa = sqrt((p1 - p2) / (p_vapor - p2))``, the time that bubbles take to grow over
    the time that the liquid takes to pass::

        mdot = Cd A (kappa / (1 + kappa) sqrt(2 rho (p1 - p2)) + 1 / (1 + kappa) G_mixture)

    ``G_mixture`` is the homogeneous equilibrium flow in the omega form of Leung (AIChE
    Journal 32, 1986, and the omega method of 1995), from the liquid and its vapor at the
    upstream temperature. It is choked below the pressure at which it is largest, which
    ``critical_pressure`` gives; the liquid's part goes on growing as the downstream
    pressure falls. For oxygen and water at their boiling points, and nitrous oxide at
    250 K, the choked ``G_mixture`` of a saturated liquid is within 1 % of homogeneous
    equilibrium worked out with full property tables. It is less close toward the critical
    point: 5 % lower for nitrous oxide at 280 K.

    In published tests with carbon dioxide and nitrous oxide through a hole of 1.5 mm that is
    12 times as long as wide (Waxman et al., NASA), it gives 1 to 15 % more than was measured,
    where a ``DischargeCoefficient`` gives up to 36 % more. The liquid has to arrive as a
    liquid: with vapor in it already, the flow is smaller.

    Where the downstream pressure is at or above the vapor pressure the liquid stays liquid,
    and the flow is that of a ``DischargeCoefficient``. Flow that goes back is taken as
    liquid of the same density. Dyer's weighting holds for short orifices, as in injectors;
    in a long passage the liquid has time to boil, and the flow is nearer ``G_mixture``.
    The properties come from outside, as States: ``density``, ``specific_heat`` and
    ``temperature`` of the liquid upstream, and ``vapor_pressure``, ``vapor_density`` and
    ``latent_heat`` at that temperature."""

    def __init__(
        self,
        name: str,
        network: Network,
        upstream_pressure: State,
        downstream_pressure: State,
        density: State,
        specific_heat: State,
        temperature: State,
        vapor_pressure: State,
        vapor_density: State,
        latent_heat: State,
        discharge_coefficient: float,
        cross_sectional_area: float,
        mass_flow: State | None = None,
        critical_pressure: State | None = None,
    ):
        self.setup()

    @staticmethod
    def mixture_volume(p, saturation, omega):
        """Volume of the mixture over that of the liquid, at pressure ``p``."""
        return 1.0 if p >= saturation else omega * (saturation / p - 1.0) + 1.0

    @staticmethod
    def mixture_work(p, p1, saturation, omega):
        """The integral of the volume over the pressure from ``p`` to ``p1``, over that of the liquid."""
        if p >= saturation:
            return p1 - p
        return p1 - saturation + omega * saturation * math.log(saturation / p) + (1.0 - omega) * (saturation - p)

    def evaluate_states(self):
        P1 = self.upstream_pressure.value
        P2 = self.downstream_pressure.value
        rho = self.density.value
        Cd = self.discharge_coefficient.value
        A = self.cross_sectional_area.value
        Pv = self.vapor_pressure.value

        dP = P1 - P2

        if P2 >= Pv or dP <= 0.0 or not (rho > 0.0 and Pv > 0.0):
            # The liquid stays liquid, as in a DischargeCoefficient, also where it flows back.
            sign = np.sign(dP)
            value = max(0.0, 2.0 * rho * abs(dP))
            self.mass_flow.value = sign * Cd * A * math.sqrt(value)
            self.critical_pressure.value = min(Pv, P1)
            return

        # A liquid above its vapor pressure upstream is saturated there.
        saturation = min(Pv, P1)
        rho_v = self.vapor_density.value
        h_lg = self.latent_heat.value
        omega = 0.0
        if rho_v > 0.0 and h_lg != 0.0:
            omega = (rho * self.specific_heat.value * self.temperature.value * saturation
                     * ((1.0 / rho_v - 1.0 / rho) / h_lg) ** 2)

        # The mixture's flow is largest where the volume squared is twice the work times omega
        # saturation / p^2; below that pressure it is choked.
        critical = saturation
        if (self.mixture_volume(saturation, saturation, omega) ** 2
                > 2.0 * self.mixture_work(saturation, P1, saturation, omega) * omega / saturation):
            low, high = 1.0e-9 * saturation, saturation
            for _ in range(60):
                middle = 0.5 * (low + high)
                if (self.mixture_volume(middle, saturation, omega) ** 2
                        > 2.0 * self.mixture_work(middle, P1, saturation, omega) * omega * saturation / middle**2):
                    high = middle
                else:
                    low = middle
            critical = 0.5 * (low + high)
        throat = max(P2, critical)
        mixture = (math.sqrt(max(2.0 * rho * self.mixture_work(throat, P1, saturation, omega), 0.0))
                   / self.mixture_volume(throat, saturation, omega))

        # 1 / (1 + kappa), without dividing by p_vapor - p2.
        slow = math.sqrt(Pv - P2) / (math.sqrt(Pv - P2) + math.sqrt(dP))
        liquid = math.sqrt(2.0 * rho * dP)
        self.mass_flow.value = Cd * A * ((1.0 - slow) * liquid + slow * mixture)
        self.critical_pressure.value = critical


class SeriesCdA(Component):
    """Equivalent CdA for quasi-steady incompressible restrictions in series.

    Use it to collapse several lumped restrictions carrying the same flow into one
    effective restriction."""

    def __init__(
        self,
        name: str,
        network: Network,
        effective_areas: list[State | float],
        effective_area: State | None = None,
    ):
        self.setup()

    def evaluate_states(self):
        inverse_area_squared_sum = 0.0

        for effective_area in self.effective_areas.value:
            if hasattr(effective_area, "value"):
                CdA = effective_area.value
            else:
                CdA = effective_area

            if abs(CdA) < 1e-12:
                self.effective_area.value = 0.0
                return

            inverse_area_squared_sum += 1.0 / CdA**2

        self.effective_area.value = 1.0 / inverse_area_squared_sum**0.5


class ParallelCdA(Component):
    """Equivalent CdA for quasi-steady incompressible restrictions in parallel.

    Use it to collapse branches sharing the same pressure drop into one effective
    restriction."""

    def __init__(
        self,
        name: str,
        network: Network,
        effective_areas: list[State | float],
        effective_area: State | None = None,
    ):
        self.setup()

    def evaluate_states(self):
        self.effective_area.value = sum(
            effective_area.value if hasattr(effective_area, "value") else effective_area
            for effective_area in self.effective_areas.value
        )


class RectanglePoiseuille(Component):
    """Poiseuille-number helper for laminar rectangular ducts.

    Use it to supply the laminar friction constant of a rectangular channel to a
    friction or flow model. It applies to fully developed laminar flow only. The number
    is ``f Re`` in Fanning's form, 24 between two plates and 14.2 in a square duct, 16 in
    a round pipe: the laminar Darcy factor is ``4 * poiseuille_number / Re``. It is a fit,
    within 0.7 % of the exact laminar solution."""

    def __init__(
        self,
        name: str,
        network: Network,
        height: float,
        width: float,
        poiseuille_number: float | None = None,
    ):
        if height <= 0.0:
            raise ValueError(f"Rectangle height must be positive. Got length={height}.")

        if width <= 0.0:
            raise ValueError(f"Rectangle width must be positive. Got length={width}.")

        self.setup()
        a = max(height/2, width/2)
        b = min(height/2, width/2)
        x = b/a
        A0 = 23.9201
        A1 = -29.436
        A2 = 30.3872
        A3 = -10.7128
        A4 = 0.0
        self.poiseuille_number.value = A0 + A1*x + A2*x**2 + A3*x**3 + A4*x**4


class EllipsePoiseuille(Component):
    """Poiseuille-number helper for laminar elliptical ducts.

    Use it to supply the laminar friction constant of an elliptical channel to a
    friction or flow model. It applies to fully developed laminar flow only. The number
    is ``f Re`` in Fanning's form, 16 for a circle: the laminar Darcy factor is
    ``4 * poiseuille_number / Re``. It is a fit, within 0.5 % of the exact laminar
    solution."""

    def __init__(
        self,
        name: str,
        network: Network,
        semi_major_axis: float,
        semi_minor_axis: float,
        poiseuille_number: float | None = None,
    ):
        if semi_major_axis <= 0.0:
            raise ValueError(f"Ellipse semi-major axis must be positive. Got length={semi_major_axis}.")

        if semi_minor_axis <= 0.0:
            raise ValueError(f"Ellipse semi-minor axis must be positive. Got length={semi_minor_axis}.")

        self.setup()
        a = max(semi_major_axis, semi_minor_axis)
        b = min(semi_minor_axis, semi_major_axis)
        x = b/a
        A0 = 19.7669
        A1 = -4.53458
        A2 = -11.5239
        A3 = 22.3709
        A4 = -10.0874
        self.poiseuille_number.value = A0 + A1*x + A2*x**2 + A3*x**3 + A4*x**4


class CircularAnnulusPoiseuille(Component):
    """Poiseuille-number helper for laminar circular annuli.

    Use it to supply the laminar friction constant of a concentric annular gap to a
    friction or flow model. It applies to fully developed laminar flow only. The number
    is ``f Re`` in Fanning's form, 24 for a narrow gap, with the hydraulic diameter
    ``outer_diameter - inner_diameter``: the laminar Darcy factor is
    ``4 * poiseuille_number / Re``. It is a fit, within 0.7 % of the exact laminar solution
    where the core is at least a hundredth of the outer diameter. It is lower for a thinner
    core: 5 % at a thousandth and 11 % at a ten-thousandth."""

    def __init__(
        self,
        name: str,
        network: Network,
        inner_diameter: float,
        outer_diameter: float,
        poiseuille_number: float | None = None,
    ):
        if inner_diameter <= 0.0:
            raise ValueError(f"Annulus inner diameter must be positive. Got length={inner_diameter}.")

        if outer_diameter <= 0.0:
            raise ValueError(f"Annulus outer_diameter must be positive. Got length={outer_diameter}.")

        if inner_diameter >= outer_diameter:
            raise ValueError(
                f"Annulus inner_diameter must be less than outer_diameter. Got {inner_diameter} and {outer_diameter}.")

        self.setup()
        a = outer_diameter
        b = inner_diameter
        x = b/a

        if x < 0.2508:
            A0 = 24.8272
            A1 = 0.0479888
            self.poiseuille_number.value = A0 * x**A1
        else:
            A0 = 22.0513
            A1 = 6.44473
            A2 = -7.35451
            A3 = 2.78999
            A4 = 0
            self.poiseuille_number.value = A0 + A1*x + A2*x**2 + A3*x**3 + A4*x**4


class HydraulicDiameter(Component):
    """Hydraulic diameter computed from area and wetted perimeter.

    Use it to feed non-circular passages into friction and heat-transfer correlations
    written for round pipes. It is a geometric estimate and is less accurate for very
    flat or sharp-cornered passages."""

    def __init__(
        self,
        name: str,
        network: Network,
        cross_sectional_area: State | float,
        wetted_perimeter: State | float,
        hydraulic_diameter: State | None = None,
    ):
        self.setup()
        for size, label in ((self.cross_sectional_area, "cross_sectional_area"), (self.wetted_perimeter, "wetted_perimeter")):
            if size.is_assigned and not size.value > 0.0:
                raise ValueError(f"{self.name}: {label} must be greater than zero. Got {size.value}.")

    def evaluate_states(self):
        A = self.cross_sectional_area.value
        P = self.wetted_perimeter.value

        # A passage that a trial point closes has no diameter.
        self.hydraulic_diameter.value = 4.0 * A / P if A > 0.0 and P > 0.0 else 0.0
