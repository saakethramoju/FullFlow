"""
Pressure-fed rocket Monte Carlo.

Physical layout
---------------

    Helium Bottle --- pressurant flow ---> Propellant Tank
         ^                                    |       ^
         |                                    |       |
         |                              fuel flow    |
         |                                    v       |
         |                               Engine      |
         |                                    |       |
         |                                  thrust    |
         |                                    v       |
         +------------------------------- Vehicle ---+
                                           acceleration

The bottle and tank exchange gas, the tank feeds the engine, and the vehicle
acceleration changes tank outlet head. This is a lumped, vertical-flight model
with ideal gases, a simplified injector/nozzle, and no ground-contact or
attitude dynamics.

MonteCarlo draws the uncertain inputs, flies each case in one of several
processes, and keeps the few results that the study looks at in one HDF5 file.
The first flight has nothing changed. Run the script again and only the first
flight is flown, to see that the file is of this model. Ask for more samples,
and it goes on where it stopped.
"""

import math

import fullflow.plotting as fplt
from fullflow import *


# -----------------------------------------------------------------------------
# Run options
# -----------------------------------------------------------------------------

samples = 100
workers = 4
seed = 42
dt = 0.15
t_final = 55.0
filename = "30monte_carlo"
min_apogee = 4500.0
max_dynamic_pressure = 25000.0


# -----------------------------------------------------------------------------
# Model parameters
# -----------------------------------------------------------------------------

gravity = 9.80665
sea_level_pressure = 101325.0
sea_level_density = 1.225
scale_height = 8500.0
helium_R = 2077.0
helium_temperature = 300.0
propellant_density = 950.0
tank_volume = 0.020
tank_area = 0.030
bottle_volume = 0.008
chamber_temperature = 2400.0
chamber_R = 350.0
chamber_volume = 0.015
thrust_coefficient = 1.45


# -----------------------------------------------------------------------------
# Custom components
# -----------------------------------------------------------------------------

class PressurantBottle(Component):
    def __init__(
        self,
        name,
        network,
        gas_mass,
        bottle_volume,
        regulator_pressure,
        regulator_coefficient,
    ):
        self.pressure = State(0.0)
        self.mass_flow = State(0.0)
        self.mass_dot = 0.0
        self.setup()

    def evaluate_states(self):
        self.pressure.value = (
            self.gas_mass.value * helium_R * helium_temperature / self.bottle_volume.value
        )
        pressure_drop = max(self.pressure.value - self.tank.pressure.value, 0.0)
        error = max(self.regulator_pressure.value - self.tank.pressure.value, 0.0)
        opening = min(error / 200000.0, 1.0)
        flow = self.regulator_coefficient.value * opening * math.sqrt(pressure_drop)
        self.mass_flow.value = min(flow, max(self.gas_mass.value, 0.0) * 10.0)
        self.mass_dot = -self.mass_flow.value

    @property
    def dynamics(self):
        return [(self.gas_mass, self.mass_dot)]


class PropellantTank(Component):
    def __init__(
        self,
        name,
        network,
        propellant_mass,
        ullage_mass,
        tank_volume,
        tank_area,
    ):
        self.pressure = State(0.0)
        self.outlet_pressure = State(0.0)
        self.mass_dot = 0.0
        self.ullage_dot = 0.0
        self.setup()

    def evaluate_states(self):
        ullage_volume = (
            self.tank_volume.value
            - max(self.propellant_mass.value, 0.0) / propellant_density
        )
        self.pressure.value = (
            self.ullage_mass.value * helium_R * helium_temperature
            / max(ullage_volume, 1e-4)
        )
        effective_g = max(gravity + self.vehicle.acceleration.value, 0.0)
        self.outlet_pressure.value = (
            self.pressure.value
            + self.propellant_mass.value * effective_g / self.tank_area.value
        )
        self.mass_dot = -self.engine.inlet_flow.value
        self.ullage_dot = self.bottle.mass_flow.value

    @property
    def dynamics(self):
        return [
            (self.propellant_mass, self.mass_dot),
            (self.ullage_mass, self.ullage_dot),
        ]


class RocketEngine(Component):
    def __init__(
        self,
        name,
        network,
        tank,
        chamber_pressure,
        injector_cda,
        throat_area,
        cstar,
    ):
        self.inlet_flow = State(0.0)
        self.nozzle_flow = State(0.0)
        self.thrust = State(0.0)
        self.pressure_dot = 0.0
        self.setup()

    def evaluate_states(self):
        ambient = self.vehicle.ambient_pressure.value
        pressure_drop = max(self.tank.outlet_pressure.value - self.chamber_pressure.value, 0.0)
        flow = self.injector_cda.value * math.sqrt(2.0 * propellant_density * pressure_drop)
        self.inlet_flow.value = min(flow, max(self.tank.propellant_mass.value, 0.0) * 8.0)
        self.nozzle_flow.value = (
            max(self.chamber_pressure.value - ambient, 0.0)
            * self.throat_area.value / self.cstar.value
        )
        self.pressure_dot = (
            self.inlet_flow.value - self.nozzle_flow.value
        ) * chamber_R * chamber_temperature / chamber_volume
        self.thrust.value = thrust_coefficient * self.nozzle_flow.value * self.cstar.value

    @property
    def dynamics(self):
        return [(self.chamber_pressure, self.pressure_dot)]


class Vehicle(Component):
    def __init__(
        self,
        name,
        network,
        tank,
        bottle,
        engine,
        altitude,
        velocity,
        dry_mass,
        drag_cda,
        wind,
    ):
        self.ambient_pressure = State(sea_level_pressure)
        self.dynamic_pressure = State(0.0)
        self.acceleration = State(0.0)
        self.altitude_dot = 0.0
        self.velocity_dot = 0.0
        self.setup()

    def evaluate_states(self):
        density = sea_level_density * math.exp(-max(self.altitude.value, 0.0) / scale_height)
        self.ambient_pressure.value = sea_level_pressure * math.exp(
            -max(self.altitude.value, 0.0) / scale_height
        )
        relative_velocity = self.velocity.value - self.wind.value
        self.dynamic_pressure.value = 0.5 * density * relative_velocity ** 2
        drag = 0.5 * density * self.drag_cda.value * relative_velocity * abs(relative_velocity)
        total_mass = (
            self.dry_mass.value
            + max(self.tank.propellant_mass.value, 0.0)
            + max(self.bottle.gas_mass.value, 0.0)
        )
        self.acceleration.value = (self.engine.thrust.value - drag) / total_mass - gravity
        self.altitude_dot = self.velocity.value
        self.velocity_dot = self.acceleration.value

    @property
    def dynamics(self):
        return [
            (self.altitude, self.altitude_dot),
            (self.velocity, self.velocity_dot),
        ]


# -----------------------------------------------------------------------------
# Network
# -----------------------------------------------------------------------------

Flight = Network("Pressure-Fed Rocket")

Bottle = PressurantBottle(
    "Helium Bottle",
    Flight,
    gas_mass=State(0.14),
    bottle_volume=bottle_volume,
    regulator_pressure=3.0e6,
    regulator_coefficient=1.0e-5,
)

Tank = PropellantTank(
    "Propellant Tank",
    Flight,
    propellant_mass=State(12.0),
    ullage_mass=State(0.039),
    tank_volume=tank_volume,
    tank_area=tank_area,
)

Engine = RocketEngine(
    "Engine",
    Flight,
    tank=Tank,
    chamber_pressure=State(sea_level_pressure),
    injector_cda=1.0e-5,
    throat_area=4.5e-4,
    cstar=1600.0,
)

Rocket = Vehicle(
    "Vehicle",
    Flight,
    tank=Tank,
    bottle=Bottle,
    engine=Engine,
    altitude=State(0.0),
    velocity=State(0.0),
    dry_mass=32.0,
    drag_cda=0.035,
    wind=0.0,
)

Bottle.tank = Tank
Tank.bottle = Bottle
Tank.engine = Engine
Tank.vehicle = Rocket
Engine.vehicle = Rocket


# -----------------------------------------------------------------------------
# One flight
# -----------------------------------------------------------------------------

# Pressures that the vehicle is filled to. fly() works out the gas that this takes.
tank_pressure = State(3.0e6)
bottle_pressure = State(11.0e6)

solver = Transient(Flight)

store = {
    "Apogee [m]": (Rocket.altitude, "max"),
    "Time to Apogee [s]": (Rocket.altitude, "time_max"),
    "Maximum Dynamic Pressure [Pa]": (Rocket.dynamic_pressure, "max"),
    "Peak Chamber Pressure [Pa]": (Engine.chamber_pressure, "max"),
    "Remaining Propellant [kg]": Tank.propellant_mass,
    "Altitude [m]": (Rocket.altitude, "trace"),
}


def fly():
    ullage_volume = tank_volume - Tank.propellant_mass.value / propellant_density
    Tank.ullage_mass.value = tank_pressure.value * ullage_volume / (helium_R * helium_temperature)
    Bottle.gas_mass.value = bottle_pressure.value * bottle_volume / (helium_R * helium_temperature)
    Bottle.regulator_pressure.value = tank_pressure.value
    return solver.solve(dt=dt, t_final=t_final, history="minimal", store=store)


# -----------------------------------------------------------------------------
# Study
# -----------------------------------------------------------------------------

# Each line is a State, how the draw is used, and what it is drawn from.
inputs = {
    "Tank Pressure [Pa]": (tank_pressure, "factor", "lognormal", 0.0, 0.08),
    "Bottle Pressure [Pa]": (bottle_pressure, "factor", "lognormal", 0.0, 0.08),
    "Propellant Mass [kg]": (Tank.propellant_mass, "absolute", "normal", 12.0, 0.4),
    "Injector CdA [m2]": (Engine.injector_cda, "factor", "lognormal", 0.0, 0.07),
    "Throat Area [m2]": (Engine.throat_area, "factor", "lognormal", 0.0, 0.025),
    "Characteristic Velocity [m/s]": (Engine.cstar, "factor", "lognormal", 0.0, 0.04),
    "Dry Mass [kg]": (Rocket.dry_mass, "offset", "normal", 0.0, 0.8),
    "Drag CdA [m2]": (Rocket.drag_cda, "factor", "lognormal", 0.0, 0.16),
    "Wind [m/s]": (Rocket.wind, "absolute", "normal", 0.0, 3.0),
}

# Each worker runs this file again, so what should happen once goes under this line.
if __name__ == "__main__":
    study = MonteCarlo(Flight, inputs, run=fly, samples=samples, seed=seed, workers=workers, filename=filename)
    print(study)

    # The first flight has nothing changed, so it is not one of the sample. A flight that failed is not a number.
    apogee = study.outputs["Apogee [m]"][1:]
    max_q = study.outputs["Maximum Dynamic Pressure [Pa]"][1:]
    passed = (apogee >= min_apogee) & (max_q <= max_dynamic_pressure)
    print(f"\nMeets both limits: {100 * passed.mean():.1f} % of the flights")

    study.histogram("Apogee [m]")
    study.influence("Apogee [m]")
    study.bands("Altitude [m]")
    fig, ax = study.scatter("Apogee [m]", "Maximum Dynamic Pressure [Pa]")
    ax.axvline(min_apogee, linestyle="--")
    ax.axhline(max_dynamic_pressure, linestyle="--")
    fplt.show()
