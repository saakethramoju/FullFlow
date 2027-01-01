"""Shaft dynamics and lumped pump, compressor, and turbine models."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from fullflow.System import Component, State

if TYPE_CHECKING:
    from fullflow.System import Network


class Rotor(Component):
    """Single-shaft rotational inertia for transient turbomachinery models.

    Use it to couple pump and turbine torques when shaft speed must accelerate or
    decelerate rather than remain prescribed."""

    def __init__(
        self,
        name: str,
        network: Network,
        rotor_speed: State, # rpm
        polar_moment_of_inertia: float | None = None,
        net_torque: State | None = None,
    ):
        self.setup()

    def evaluate_states(self):
        self.rotor_speed_dot = self.net_torque.value / self.polar_moment_of_inertia.value * 30.0 / math.pi

    @property
    def dynamics(self):
        # Rotor speed is a real dynamic state.  SteadyState drives the torque
        # balance to zero through rotor_speed_dot; Transient integrates speed.
        """Return dynamic equations contributed by this component."""
        return [(self.rotor_speed, self.rotor_speed_dot)]


class GasTurbine(Component):
    """Quasi-steady gas turbine that converts pressure drop and torque into power.

    Use it with supplied map-derived flow parameter and torque values; it does not
    independently predict turbine geometry or off-design performance.

    ``flow_parameter`` is ``mass_flow * sqrt(gas_constant * upstream_total_temperature) /
    upstream_total_pressure``, an area. ``torque`` is what the gas gives the shaft, and the
    efficiency compares its work with an isentropic expansion from the upstream total
    state to ``discharge_pressure``."""

    def __init__(self,
                 name: str,
                 network: Network,
                 rotor_speed: State,
                 torque: State,
                 flow_parameter: State,
                 upstream_total_pressure: State,
                 upstream_total_temperature: State,
                 discharge_pressure: State,
                 gas_constant: float,
                 specific_heat_ratio: float,
                 upstream_total_enthalpy: State | None = None,
                 ideal_total_enthalpy_change: float | None = None,

                 efficiency: State | None = None,
                 discharge_total_enthalpy: State | None = None,
                 shaft_power: State | None = None,
                 mass_flow: State | None = None):
        self.setup()


    def evaluate_states(self):
        N = self.rotor_speed.value
        T = self.torque.value
        FP = self.flow_parameter.value
        Po = self.upstream_total_pressure.value
        To = self.upstream_total_temperature.value
        Pout = self.discharge_pressure.value
        R = self.gas_constant.value
        g = self.specific_heat_ratio.value

        omega = (math.pi / 30.0) * N

        # A trial point with no temperature upstream: nothing flows, as through a nozzle there.
        mdot = FP * Po / math.sqrt(R * To) if R * To > 0.0 else 0.0
        shaft_power = T * omega

        self.mass_flow.value = mdot
        self.shaft_power.value = shaft_power

        # With no flow the gas that is there keeps its enthalpy.
        actual_total_enthalpy_change = shaft_power / mdot if mdot != 0.0 else 0.0

        if self.upstream_total_enthalpy.is_assigned:
            ho_in = self.upstream_total_enthalpy.value
            self.discharge_total_enthalpy.value = ho_in - actual_total_enthalpy_change


        if self.ideal_total_enthalpy_change.is_assigned:
            ideal_total_enthalpy_change = self.ideal_total_enthalpy_change.value
        else:
            cp = g * R / (g - 1.0)
            # A trial point below no pressure expands as far as into a vacuum; with none upstream, nothing expands.
            ratio = max(Pout, 0.0) / Po if Po > 0.0 else 1.0
            ideal_total_enthalpy_change = cp * To * (1.0 - ratio ** ((g - 1.0) / g))
        # With no flow, or no pressure to expand from, there is nothing to compare the work with.
        if mdot != 0.0 and ideal_total_enthalpy_change != 0.0:
            self.efficiency.value = actual_total_enthalpy_change / ideal_total_enthalpy_change
        else:
            self.efficiency.value = 0.0


class ConstantDensityPump(Component):
    """Pump model for liquids whose density change is negligible.

    Use it for incompressible centrifugal or positive-displacement pump calculations
    when a head-rise curve or map supplies the operating head."""

    def __init__(self,
                 name: str,
                 network: Network,
                 mass_flow: State,
                 rotor_speed: State,
                 head_rise: State,
                 density: State,
                 upstream_pressure: State,
                 discharge_pressure: State,
                 torque: State | None = None,
                 upstream_total_enthalpy: State | None = None,
                 discharge_total_enthalpy: State | None = None,
                 gravitational_acceleration: float = 9.80665,
                 efficiency: State | None = None,
                 shaft_power: State | None = None,
                 volumetric_flow: State | None = None,):
        self.setup()

    def evaluate_states(self):
        mdot = self.mass_flow.value
        H = self.head_rise.value
        g = self.gravitational_acceleration.value
        rho = self.density.value
        po_in = self.upstream_pressure.value

        # A trial point with no density moves no volume.
        Q = mdot / rho if rho > 0.0 else 0.0

        self.po_out = po_in + rho * g * H
        self.discharge_pressure_error = self.po_out - self.discharge_pressure.value

        self.volumetric_flow.value = Q

        if self.torque.is_assigned:
            T = self.torque.value
            N = self.rotor_speed.value

            omega = (math.pi / 30.0) * N

            shaft_power = T * omega
            hydraulic_power = rho * g * H * Q

            if abs(shaft_power) > 1e-12:
                eta = hydraulic_power / shaft_power
            else:
                eta = 0.0

            self.efficiency.value = eta
            self.shaft_power.value = shaft_power

            if self.upstream_total_enthalpy.is_assigned:
                ho_in = self.upstream_total_enthalpy.value
                # At rest the fluid leaves as it came in.
                dho = shaft_power / mdot if abs(mdot) > 1e-12 else 0.0
                ho_out = ho_in + dho
                self.discharge_total_enthalpy.value = ho_out

    @property
    def balances(self):
        # This pump has no storage of its own. The solver varies mass_flow until
        # the pump curve predicts the connected discharge pressure.
        """Return algebraic equations contributed by this component."""
        return [(self.mass_flow, self.discharge_pressure_error)]


class PolytropicPump(Component):

    """Pump or compressor model that accounts for density change through the machine.

    Use it for cryogenic liquids, dense fluids, or compression ratios where the
    constant-density head relation is inadequate. Where the discharge pressure or
    density is a millionth of the upstream one or less, the head follows a straight
    line, and the component says so when a solve ends there."""

    def __init__(self,
                 name: str,
                 network: Network,
                 mass_flow: State,
                 rotor_speed: State,
                 head_rise: State,
                 upstream_pressure: State,
                 discharge_pressure: State,
                 upstream_density: State,
                 discharge_density: State,
                 torque: State | None = None,
                 upstream_total_enthalpy: State | None = None,
                 gravitational_acceleration: float = 9.80665,
                 discharge_total_enthalpy: State | None = None,
                 efficiency: State | None = None,
                 shaft_power: State | None = None):
        self.setup()

    @staticmethod
    def log_ratio(top, bottom):
        """log(top / bottom), which goes on in a straight line below a millionth, where a solver may try a point."""
        change = (top - bottom) / bottom if bottom > 0.0 else 0.0
        if change > -0.999999:
            return math.log1p(change)
        return math.log(1.0e-6) + (change + 0.999999) / 1.0e-6

    def evaluate_states(self):
        H = self.head_rise.value
        mdot = self.mass_flow.value
        g = self.gravitational_acceleration.value
        rho1 = self.upstream_density.value
        rho2 = self.discharge_density.value
        p_in = self.upstream_pressure.value
        p_out = self.discharge_pressure.value

        # Pump maps usually report head in distance units.
        # ROCETS polytropic headrise uses specific work units.
        H_specific = g * H

        log_pressure_ratio = self.log_ratio(p_out, p_in)
        log_density_ratio = self.log_ratio(rho2, rho1)
        if not (p_out > 1.0e-6 * p_in and rho2 > 1.0e-6 * rho1) or not (p_in > 0.0 and rho1 > 0.0):
            self.warning = "A pressure or density ratio across the pump is a millionth or less: the head follows a straight line there."

        # Far past a millionth, where the straight lines run on, the exponent is held so that it stays a number.
        exponent = min(log_pressure_ratio - log_density_ratio, 100.0)
        density_factor = math.expm1(exponent) / exponent if exponent != 0.0 else 1.0
        if rho1 > 0.0:
            required_work = p_in / rho1 * log_pressure_ratio * density_factor
            self.discharge_pressure_error = rho1 * (H_specific - required_work)
        else:
            # The same, multiplied out, as no density upstream allows.
            self.discharge_pressure_error = rho1 * H_specific - p_in * log_pressure_ratio * density_factor
        self.predicted_discharge_pressure = p_out + self.discharge_pressure_error

        if self.torque.is_assigned:
            N = self.rotor_speed.value
            T = self.torque.value

            omega = (math.pi / 30.0) * N
            shaft_power = T * omega

            hydraulic_power = mdot * H_specific

            if abs(shaft_power) > 1e-12:
                eta = hydraulic_power / shaft_power
            else:
                eta = 0.0

            self.efficiency.value = eta
            self.shaft_power.value = shaft_power

            if self.upstream_total_enthalpy.is_assigned:
                ho_in = self.upstream_total_enthalpy.value
                # The power of the shaft goes into the fluid, with or without head. At rest
                # the fluid leaves as it came in.
                dho = shaft_power / mdot if abs(mdot) > 1e-12 else 0.0
                ho_out = ho_in + dho
                self.discharge_total_enthalpy.value = ho_out

    @property
    def balances(self):
        # Algebraic pump equation: vary mass_flow until predicted discharge
        # pressure equals the connected discharge pressure.
        """Return algebraic equations contributed by this component."""
        return [(self.mass_flow, self.discharge_pressure_error)]
