"""
Carbon dioxide fire extinguisher: a liquid that boils in the tank and in the valve.

Physical layout
---------------

         valve and horn
        +======>  liquid that boils on its way out
        |
     +--|--+
     |  |  |   vapor, at the pressure where the liquid boils
     |~~|~~|
     |  |  |   liquid, 2 kg in all
     |  |  |
     +-----+


Model notes
-----------

The tank holds liquid and vapor side by side, so its pressure is the vapor
pressure at its temperature. Liquid leaves through a tube from the bottom. More
of it boils to fill the space, and that takes heat, so the tank gets cold and
its pressure falls:

    d(mass)/dt            = -flow
    d(internal energy)/dt = -flow * enthalpy of the liquid

At each instant the temperature is the one at which that mass and that energy
fill the tank. It is found with an entry in `balances`.

The liquid that reaches the valve is just about to boil, so it boils on its way
through. `FlashingOrifice` gives the smaller flow that results. An orifice that
knows nothing of boiling stands beside it to show the difference.

The properties come from ThermoProp. Calling it at every evaluation would be
slow, so `Map.from_function` makes a table of them once. With
`interpolation="smooth"` the curve through the table has no corners.
"""

import numpy as np

import fullflow.plotting as fplt

from fullflow import *
from thermoprop import *


# -----------------------------------------------------------------------------
# Run options
# -----------------------------------------------------------------------------

dt = 0.05
t_final = 30.0            # s, longer than the tank lasts
filename = "41fire_extinguisher"


# -----------------------------------------------------------------------------
# Constants
# -----------------------------------------------------------------------------

tank_volume = 3.0e-3              # m^3
filling = 2.0                     # kg
first_temperature = 288.15        # K
atmosphere = 101325.0             # Pa
valve_area = 5.5e-6               # m^2
discharge_coefficient = 0.7


# -----------------------------------------------------------------------------
# Properties of carbon dioxide where it boils
# -----------------------------------------------------------------------------

def boiling(temperature):
    """Liquid and vapor of carbon dioxide at a temperature."""
    liquid = Fluid("CarbonDioxide", temperature=temperature, quality=0.0)
    vapor = Fluid("CarbonDioxide", temperature=temperature, quality=1.0)
    return {
        "pressure": liquid.pressure,
        "liquid_density": liquid.density,
        "vapor_density": vapor.density,
        "liquid_energy": liquid.internal_energy,
        "vapor_energy": vapor.internal_energy,
        "liquid_enthalpy": liquid.enthalpy,
        "latent_heat": vapor.enthalpy - liquid.enthalpy,
        "specific_heat": liquid.specific_heat_cp,
    }


def first_filling(temperature):
    """Internal energy of the full tank."""
    at = boiling(temperature)
    vapor_mass = (tank_volume - filling / at["liquid_density"]) / (1.0 / at["vapor_density"] - 1.0 / at["liquid_density"])
    liquid_mass = filling - vapor_mass
    return liquid_mass * at["liquid_energy"] + vapor_mass * at["vapor_energy"]


# -----------------------------------------------------------------------------
# Network
# -----------------------------------------------------------------------------

Extinguisher = Network("Fire Extinguisher")

temperature = State(first_temperature, bounds=(217.0, 300.0))
mass = State(filling)
internal_energy = State(first_filling(first_temperature))
flow = State(0.0)
empty = State(0.0)

Carbon_Dioxide = Map.from_function(
    "Carbon Dioxide",
    Extinguisher,
    boiling,
    inputs={"temperature": temperature},
    axes={"temperature": np.linspace(217.0, 300.0, 84)},
    interpolation="smooth",
)


class BoilingTank(Component):
    """A closed tank of liquid and vapor that are both about to boil."""

    def __init__(
        self,
        name,
        network,
        temperature,
        mass,
        internal_energy,
        flow,
        liquid_density,
        vapor_density,
        liquid_energy,
        vapor_energy,
        liquid_enthalpy,
        liquid_mass=None,
    ):
        self.setup()

    def evaluate_states(self):
        liquid_volume = 1.0 / self.liquid_density.value
        vapor_volume = 1.0 / self.vapor_density.value
        vapor_mass = (tank_volume - self.mass.value * liquid_volume) / (vapor_volume - liquid_volume)
        self.liquid_mass.value = self.mass.value - vapor_mass
        self.energy_held = (
            self.liquid_mass.value * self.liquid_energy.value
            + vapor_mass * self.vapor_energy.value
        )

    @property
    def dynamics(self):
        return [
            (self.mass, -self.flow.value),
            (self.internal_energy, -self.flow.value * self.liquid_enthalpy.value),
        ]

    @property
    def balances(self):
        return [(self.temperature, self.internal_energy.value - self.energy_held)]


Tank = BoilingTank(
    "Tank",
    Extinguisher,
    temperature=temperature,
    mass=mass,
    internal_energy=internal_energy,
    flow=flow,
    liquid_density=Carbon_Dioxide.liquid_density,
    vapor_density=Carbon_Dioxide.vapor_density,
    liquid_energy=Carbon_Dioxide.liquid_energy,
    vapor_energy=Carbon_Dioxide.vapor_energy,
    liquid_enthalpy=Carbon_Dioxide.liquid_enthalpy,
)

Valve = FlashingOrifice(
    "Valve",
    Extinguisher,
    upstream_pressure=Carbon_Dioxide.pressure,
    downstream_pressure=atmosphere,
    density=Carbon_Dioxide.liquid_density,
    specific_heat=Carbon_Dioxide.specific_heat,
    temperature=temperature,
    vapor_pressure=Carbon_Dioxide.pressure,
    vapor_density=Carbon_Dioxide.vapor_density,
    latent_heat=Carbon_Dioxide.latent_heat,
    discharge_coefficient=discharge_coefficient,
    cross_sectional_area=valve_area,
    mass_flow=flow,
)

Without_Boiling = DischargeCoefficient(
    "Without Boiling",
    Extinguisher,
    upstream_pressure=Carbon_Dioxide.pressure,
    downstream_pressure=atmosphere,
    density=Carbon_Dioxide.liquid_density,
    discharge_coefficient=discharge_coefficient,
    cross_sectional_area=valve_area,
)

Liquid_Gone = Sequence(
    "Liquid Gone",
    Extinguisher,
    target=empty,
    function=lambda t, liquid_mass, empty: 1.0 if liquid_mass <= 0.0 else empty,
    inputs=[Tank.liquid_mass, empty],
    event=True,
)
Liquid_Gone.abort(empty, message="Only vapor is left.")


# -----------------------------------------------------------------------------
# Outputs
# -----------------------------------------------------------------------------

Extinguisher.track("Tank Pressure [bar]", Carbon_Dioxide.pressure / 1.0e5)
Extinguisher.track("Tank Temperature [C]", temperature - 273.15)
Extinguisher.track("Liquid [kg]", Tank.liquid_mass)
Extinguisher.track("Flow [kg/s]", flow)
Extinguisher.track("Flow without Boiling [kg/s]", Without_Boiling.mass_flow)


# -----------------------------------------------------------------------------
# Transient solve
# -----------------------------------------------------------------------------

solver = Transient(Extinguisher)
solver.initialize()

result = solver.solve(
    dt=dt,
    t_final=t_final,
    adaptive=True,
    filename=filename,
)


def values(name):
    return np.array(result["tracked"][name]["values"])


print(f"Liquid lasts:         {result['time'][-1]:.1f} s")
print(f"Flow at the start:    {values('Flow [kg/s]')[0]:.3f} kg/s, {values('Flow without Boiling [kg/s]')[0]:.3f} without boiling")
print(f"Tank pressure:        {values('Tank Pressure [bar]')[0]:.0f} bar, then {values('Tank Pressure [bar]')[-1]:.0f} bar")
print(f"Tank temperature:     {values('Tank Temperature [C]')[0]:.0f} C, then {values('Tank Temperature [C]')[-1]:.0f} C")
print(f"Left in the tank:     {mass.value:.2f} kg of vapor")


# -----------------------------------------------------------------------------
# Plot
# -----------------------------------------------------------------------------

results = fplt.open(filename + ".h5").at("Fire_Extinguisher/transient/tracks")

results.plot(
    y=[
        results.trace(y="Tank Pressure [bar]", x="time"),
        results.trace(y="Tank Temperature [C]", x="time"),
    ],
    y2=[
        results.trace(y="Flow [kg/s]", x="time"),
        results.trace(y="Flow without Boiling [kg/s]", x="time"),
    ],
    xlabel="Time [s]",
    title="Carbon Dioxide Fire Extinguisher",
)
fplt.show()
