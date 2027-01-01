"""Ideal-gas flow through restrictions, diffusers, and nozzles."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from fullflow.System import Component

if TYPE_CHECKING:
    from fullflow.System import Network, State


class CompressibleOrifice(Component):
    """Ideal-gas restriction that supports both subcritical and choked flow.

    Use it for short gas valves, injectors, and orifices where storage, wall friction,
    and detailed nozzle geometry are secondary to the effective flow area.

    The three ``downstream_...`` inputs are for an orifice through which gas can flow
    back. While it does, the flow is worked out with ``downstream_total_temperature``,
    and ``total_enthalpy`` is that of the downstream side, from
    ``downstream_static_enthalpy`` and ``downstream_static_temperature``. Without
    them, flow that goes back is treated as gas of the upstream side."""

    def __init__(
        self,
        name: str,
        network: Network,
        upstream_total_pressure: State,
        upstream_total_temperature: State,
        downstream_pressure: State,
        discharge_coefficient: float,
        cross_sectional_area: float,
        gas_constant: float,
        specific_heat_ratio: State,
        upstream_static_enthalpy: State | None = None,
        upstream_static_temperature: State | None = None,
        total_enthalpy: State | None = None,
        mass_flow: State | None = None,
        choked: State | None = None,
        downstream_total_temperature: State | None = None,
        downstream_static_enthalpy: State | None = None,
        downstream_static_temperature: State | None = None,
    ):
        self.setup()

    def evaluate_states(self):
        P1 = self.upstream_total_pressure.value
        T0 = self.upstream_total_temperature.value
        P2 = self.downstream_pressure.value

        Cd = self.discharge_coefficient.value
        A = self.cross_sectional_area.value
        R = self.gas_constant.value
        g = self.specific_heat_ratio.value

        CdA = Cd * A
        # A ratio of specific heats of one or less, at a trial point, is no gas: nothing flows, and the
        # total enthalpy is the static one.
        gas = g > 1.0
        cp = g * R / (g - 1.0) if gas else 0.0

        # Gas that flows back comes from the downstream side, with the temperature it has there.
        back = P2 > P1
        if back and self.downstream_total_temperature.is_assigned:
            T0 = self.downstream_total_temperature.value

        if back and self.downstream_static_enthalpy.is_assigned and self.downstream_static_temperature.is_assigned:
            h_static = self.downstream_static_enthalpy.value
            T_static = self.downstream_static_temperature.value
            self.total_enthalpy.value = h_static + cp * (T0 - T_static)
        elif self.upstream_static_enthalpy.is_assigned and self.upstream_static_temperature.is_assigned:
            h_static = self.upstream_static_enthalpy.value
            T_static = self.upstream_static_temperature.value
            self.total_enthalpy.value = h_static + cp * (self.upstream_total_temperature.value - T_static)

        flow_sign = 1.0 if P1 > P2 else -1.0
        Po = max(P1, P2)
        Pb = min(P1, P2)
        pressure_ratio = Pb / Po if Po > 0.0 else 1.0
        critical_pressure_ratio = (2.0 / (g + 1.0)) ** (g / (g - 1.0)) if gas else 1.0

        # Below the critical ratio, downstream pressure no longer sets mass flux.
        is_choked = pressure_ratio <= critical_pressure_ratio

        if not (T0 > 0.0 and gas):
            # A trial point with no temperature, or no gas: nothing flows.
            flow_function = 0.0
            self.choked.value = False
        elif is_choked:
            flow_function = math.sqrt((g / (R * T0)) * (2.0 / (g + 1.0)) ** ((g + 1.0) / (g - 1.0)))
            self.choked.value = True
        else:
            flow_argument = pressure_ratio ** (2.0 / g) - pressure_ratio ** ((g + 1.0) / g)
            flow_function = math.sqrt((2.0 * g / (R * T0 * (g - 1.0))) * max(flow_argument, 0.0))
            self.choked.value = False

        self.mass_flow.value = flow_sign * CdA * Po * flow_function


class IsentropicDiffuser(Component):
    """Ideal-gas area change for an adiabatic, reversible subsonic passage.

    Use it for ideal diffusers or contractions when pressure loss and shocks are
    negligible; use a loss component when viscous pressure recovery matters.

    The flow stays subsonic. Where the pressures ask for more than the passage can
    pass, it is choked at its smaller end, with a Mach number of 1 there, and says so
    when a solve ends there. Where they
    would drive the gas backward, as a pressure that falls where the passage widens,
    nothing flows. Gas does not flow from the downstream side to the upstream one.

    Give two areas that differ: equal ones cannot change the pressure, so nothing flows
    through them where the pressures are within 1e-5 of each other, nor where the
    downstream pressure is higher; where it is lower than that, the passage is choked."""

    def __init__(
        self,
        name: str,
        network: Network,
        upstream_static_pressure: State,
        upstream_static_temperature: State,
        downstream_static_pressure: State,
        inlet_cross_sectional_area: float,
        outlet_cross_sectional_area: float,
        specific_heat_ratio: float,
        gas_constant: float,
        upstream_static_enthalpy: State | None = None,
        mass_flow: State | None = None,

        total_enthalpy: State | None = None,
        downstream_static_temperature: State | None = None,
        upstream_mach_number: State | None = None,
        downstream_mach_number: State | None = None,
    ):
        self.setup()

    def evaluate_states(self):
        P1 = self.upstream_static_pressure.value
        T1 = self.upstream_static_temperature.value
        P2 = self.downstream_static_pressure.value
        A1 = self.inlet_cross_sectional_area.value
        A2 = self.outlet_cross_sectional_area.value
        g = self.specific_heat_ratio.value
        R = self.gas_constant.value

        # Where the pressure rises the passage has to widen, and where it falls it has to narrow.
        backward = (P2 < P1 and A2 > A1) or (P2 > P1 and A2 <= A1)
        # Equal areas cannot change the pressure, so near equal pressures nothing flows through them.
        near = A1 == A2 and abs(P1 - P2) <= (1e-8 + 1e-5 * abs(P2))
        if P1 == P2 or near or backward or not (P1 > 0.0 and T1 > 0.0):
            self.downstream_static_temperature.value = T1
            self.upstream_mach_number.value = 0.0
            self.downstream_mach_number.value = 0.0
            self.mass_flow.value = 0.0
            if self.upstream_static_enthalpy.is_assigned:
                self.total_enthalpy.value = self.upstream_static_enthalpy.value
            return

        M1 = M2 = math.inf
        T2 = T1
        # Into what is all but a vacuum it chokes, and the ratios of its ends are too large for a number.
        if P2 > 1.0e-100 * P1:
            T2 = T1 * (P2 / P1) ** ((g - 1.0) / g)
            C = (A1 * P1 * math.sqrt(T2)) / (A2 * P2 * math.sqrt(T1))
            # The rise of the temperature, worked out without taking one temperature from the other,
            # which loses its digits near equal pressures or a ratio of specific heats near 1.
            change = (P2 - P1) / P1
            rise = T1 * math.expm1((g - 1.0) / g * (math.log1p(change) if abs(change) <= 0.5 else math.log(P2 / P1)))
            room = 0.5 * (g - 1.0) * (T1 - T2 * C**2)
            if room != 0.0 and rise / room >= 0.0:
                M1 = math.sqrt(rise / room)
                M2 = C * M1
        if M1 > 1.0 or M2 > 1.0:
            # More than the passage can pass: it is choked at its smaller end.
            self.warning = "The pressures ask for more flow than the passage can pass."
            choked = IsentropicNozzle.flow_parameter_from_mach(1.0, g) * min(A1, A2) / max(A1, A2)
            larger = IsentropicNozzle.mach_from_flow_parameter(choked, g, 1.0e-12, 1.0 - 1.0e-12) if A1 != A2 else 1.0
            M1, M2 = (larger, 1.0) if A2 < A1 else (1.0, larger)
            T2 = T1 * (1.0 + 0.5 * (g - 1.0) * M1**2) / (1.0 + 0.5 * (g - 1.0) * M2**2)
        a1 = math.sqrt(g * R * T1)
        u1 = M1 * a1

        self.downstream_static_temperature.value = T2
        self.upstream_mach_number.value = M1
        self.downstream_mach_number.value = M2
        self.mass_flow.value = A1 * P1 * M1 * math.sqrt(g / (R * T1))

        if self.upstream_static_enthalpy.is_assigned:
            self.total_enthalpy.value = self.upstream_static_enthalpy.value + 0.5 * u1**2


class IsentropicNozzle(Component):

    """Ideal-gas converging-diverging nozzle with choking and shock diagnostics.

    Use it for rocket or gas-system nozzles where quasi-one-dimensional isentropic
    expansion is suitable outside any modeled normal shock. Gas does not flow back: with
    an ambient pressure at or above the upstream total pressure, nothing flows."""

    def __init__(
        self,
        name: str,
        network: Network,
        upstream_total_pressure: State,
        upstream_total_temperature: State,
        ambient_pressure: State,
        specific_heat_ratio: float,
        gas_constant: float,
        throat_area: float,
        expansion_ratio: float,
        upstream_total_enthalpy: State | None = None,
        upstream_static_enthalpy: State | None = None,
        upstream_static_temperature: State | None = None,
        total_enthalpy: State | None = None,
        mass_flow: State | None = None,
        exit_mach_number: State | None = None,
        exit_static_pressure: State | None = None,
        exit_static_temperature: State | None = None,
        exit_velocity: State | None = None,
        normal_shock: State | bool | None = False,
        shock_mach_number: State | None = 0.0,
    ):
        self.setup()

    def evaluate_states(self):
        Po = self.upstream_total_pressure.value
        To = self.upstream_total_temperature.value
        Pamb = self.ambient_pressure.value
        g = self.specific_heat_ratio.value
        R = self.gas_constant.value
        At = self.throat_area.value
        eps = self.expansion_ratio.value

        cp = g * R / (g - 1.0)

        if self.upstream_total_enthalpy.is_assigned:
            self.total_enthalpy.value = self.upstream_total_enthalpy.value

        elif self.upstream_static_enthalpy.is_assigned and self.upstream_static_temperature.is_assigned:
            h_static = self.upstream_static_enthalpy.value
            T_static = self.upstream_static_temperature.value
            self.total_enthalpy.value = h_static + cp * (To - T_static)

        PR = Po / Pamb if Pamb > 0.0 else math.inf
        PR_choked = ((g + 1.0) / 2.0) ** (g / (g - 1.0))
        choked_check1 = PR > PR_choked

        FP_choked = self.flow_parameter_from_mach(1.0, g)
        # Past the critical ratio it is choked, and far past it the ratio is too large to raise to a power.
        FP_exit = self.flow_parameter_from_pressure_ratio(PR, g) if not choked_check1 else 0.0
        FP_throat = FP_exit * eps
        choked_check2 = FP_throat > FP_choked

        choked = choked_check1 or choked_check2
        normal_shock = False

        if not To > 0.0:
            # A trial point with no temperature: nothing flows.
            self.mass_flow.value = 0.0
            self.exit_mach_number.value = 0.0
            self.exit_static_pressure.value = Pamb
            self.exit_static_temperature.value = To
            self.exit_velocity.value = 0.0
            self.normal_shock.value = False
            self.shock_mach_number.value = 0.0
            return

        if not choked:
            mdot = FP_throat * Po * At / (R * To) ** 0.5
            Me = self.mach_from_pressure_ratio(PR, g)
            Pe = Pamb
            Ms = 0.0

        else:
            # A nozzle that only converges is choked at its exit.
            choked_area = At if eps >= 1.0 else eps * At
            mdot = FP_choked * Po * choked_area / (R * To) ** 0.5

            if eps <= 1.0:
                Me = 1.0
                Pe = Po / self.pressure_ratio_from_mach(Me, g)
                Ms = 0.0

            else:
                Me_test = self.mach_from_flow_parameter(
                    FP_choked / eps,
                    g,
                    1.0 + 1.0e-12,
                    50.0,
                )

                Po_over_Ps_exit = self.pressure_ratio_from_mach(Me_test, g)
                Pe_test = Po / Po_over_Ps_exit
                RPR = PR / Po_over_Ps_exit

                if RPR >= 1.0:
                    Me = Me_test
                    Pe = Pe_test
                    Ms = 0.0

                else:
                    Ps2_Ps1 = self.normal_shock_static_pressure_ratio(Me_test, g)
                    RPRS = Ps2_Ps1 * RPR

                    normal_shock = RPRS < 1.0

                    if not normal_shock:
                        Me = Me_test
                        Pe = Pe_test
                        Ms = 0.0

                    else:
                        Ms = self.shock_mach_from_internal_shock_condition(
                            FP_choked,
                            PR,
                            eps,
                            g,
                            1.0 + 1.0e-12,
                            Me_test - 1.0e-12,
                        )

                        Pt2_Pt1 = self.normal_shock_total_pressure_ratio(Ms, g)
                        FP_exit = FP_choked / (Pt2_Pt1 * eps)

                        Me = self.mach_from_flow_parameter(
                            FP_exit,
                            g,
                            1.0e-12,
                            1.0 - 1.0e-12,
                        )

                        Pe = Po * Pt2_Pt1 / self.pressure_ratio_from_mach(Me, g)


        Te = To / (1.0 + 0.5 * (g - 1.0) * Me**2)
        ae = (g * R * Te) ** 0.5
        Ve = Me * ae

        self.mass_flow.value = mdot
        self.exit_mach_number.value = Me
        self.exit_static_pressure.value = Pe
        self.exit_static_temperature.value = Te
        self.exit_velocity.value = Ve
        self.normal_shock.value = normal_shock
        self.shock_mach_number.value = Ms

    @staticmethod
    def normal_shock_static_pressure_ratio(M1: float, g: float) -> float:
        return 2.0 * g * M1**2 / (g + 1.0) - (g - 1.0) / (g + 1.0)

    @staticmethod
    def normal_shock_total_pressure_ratio(M1: float, g: float) -> float:
        term1 = (((g + 1.0) / 2.0 * M1**2) / (1.0 + 0.5 * (g - 1.0) * M1**2)) ** (g / (g - 1.0))
        term2 = ((2.0 * g / (g + 1.0)) * M1**2 - (g - 1.0) / (g + 1.0)) ** (1.0 / (1.0 - g))
        return term1 * term2

    @staticmethod
    def shock_mach_from_internal_shock_condition(FP_throat: float, PR: float, eps: float, g: float, low: float, high: float) -> float:
        low_error = IsentropicNozzle.internal_shock_pressure_error(low, FP_throat, PR, eps, g)
        high_error = IsentropicNozzle.internal_shock_pressure_error(high, FP_throat, PR, eps, g)

        if low_error == 0.0:
            return low

        if high_error == 0.0:
            return high

        if low_error * high_error > 0.0:
            # Rounding at the ends of the range: the end nearer to a shock that fits.
            return low if abs(low_error) <= abs(high_error) else high

        # The secant of the two ends (false position), in place of the middle; an end that is
        # kept twice counts half of its error (Illinois), and a secant point that is not between
        # the ends takes the middle.
        kept = 0
        for _ in range(80):
            mid = (low * high_error - high * low_error) / (high_error - low_error)
            if not low < mid < high:
                mid = 0.5 * (low + high)
            mid_error = IsentropicNozzle.internal_shock_pressure_error(mid, FP_throat, PR, eps, g)

            if abs(mid_error) <= 1.0e-12 * max(1.0, PR):
                return mid

            if low_error * mid_error <= 0.0:
                high = mid
                high_error = mid_error
                low_error = 0.5 * low_error if kept == -1 else low_error
                kept = -1
            else:
                low = mid
                low_error = mid_error
                high_error = 0.5 * high_error if kept == 1 else high_error
                kept = 1

        return 0.5 * (low + high)

    @staticmethod
    def internal_shock_pressure_error(Ms: float, FP_throat: float, PR: float, eps: float, g: float) -> float:
        Pt2_Pt1 = IsentropicNozzle.normal_shock_total_pressure_ratio(Ms, g)
        FP_exit = FP_throat / (Pt2_Pt1 * eps)

        Me = IsentropicNozzle.mach_from_flow_parameter(
            FP_exit,
            g,
            1.0e-12,
            1.0 - 1.0e-12,
        )

        Po_over_Ps_exit = IsentropicNozzle.pressure_ratio_from_mach(Me, g)
        return Po_over_Ps_exit - PR * Pt2_Pt1

    @staticmethod
    def mach_from_pressure_ratio(PR: float, g: float) -> float:
        if PR <= 1.0:
            return 0.0

        return math.sqrt(2.0 / (g - 1.0) * (PR ** ((g - 1.0) / g) - 1.0))

    @staticmethod
    def flow_parameter_from_pressure_ratio(PR: float, g: float) -> float:
        if PR <= 1.0:
            return 0.0

        return ((2.0 * g / (g - 1.0) * (PR ** ((g - 1.0) / g) - 1.0)) / (PR ** ((g + 1.0) / g))) ** 0.5

    @staticmethod
    def mach_from_flow_parameter(FP: float, g: float, low: float, high: float) -> float:
        """The Mach number between ``low`` and ``high`` whose flow parameter is ``FP``: subsonic
        where ``high`` is at most 1, supersonic otherwise. Newton's steps, kept inside a range
        that halves where a step would leave it, as far as the last digit."""
        M = 0.5 * (low + high)
        for _ in range(80):
            value = IsentropicNozzle.flow_parameter_from_mach(M, g)
            # The flow parameter rises with the Mach number below 1 and falls above it.
            if (value < FP) == (high <= 1.0):
                low = M
            else:
                high = M
            slope = IsentropicNozzle.flow_parameter_slope(M, g)
            following = M + (FP - value) / slope if slope != 0.0 else low
            if not low < following < high:
                following = 0.5 * (low + high)
            if abs(following - M) <= 4.0e-16 * M:
                return following
            M = following
        return M

    @staticmethod
    def flow_parameter_from_mach(M: float, g: float) -> float:
        return g**0.5 * M / (1.0 + 0.5 * (g - 1.0) * M**2) ** ((g + 1.0) / (2.0 * (g - 1.0)))

    @staticmethod
    def flow_parameter_slope(M: float, g: float) -> float:
        """d flow_parameter_from_mach / dM, which is 0 at the throat."""
        return g**0.5 * (1.0 - M**2) / (1.0 + 0.5 * (g - 1.0) * M**2) ** ((g + 1.0) / (2.0 * (g - 1.0)) + 1.0)

    @staticmethod
    def pressure_ratio_from_mach(M: float, g: float) -> float:
        return (1.0 + 0.5 * (g - 1.0) * M**2) ** (g / (g - 1.0))
