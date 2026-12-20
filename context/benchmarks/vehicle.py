"""
Benchmark: a liquid-propelled vehicle with made-up data.

It is not a physical design. It puts the patterns that slow large models into
one file, so a speed change can be judged on something bigger than the examples:

- a rotation matrix defined with ``<<=`` and read in many places
- one component that computes both velocity and momentum rates, which looks
  like a loop between components although no output depends on itself
- ``Volume`` nodes whose mass is read by a component that also drives their flow
- a load at each of 200 stations, with constant tables stored as States
- a rate of a calculated quantity (``velocity.derivative``) fed back into the flow
- a nozzle that finds its exit Mach number by bisection
- on/off pressure control with accepted-step feedback, and one located switch

Run ``python vehicle.py`` for the solve time and final values. Three more ways
to run it put other patterns of large models on the same vehicle:

- ``python vehicle.py located``: the pressure control finds the instant of each
  switch (``event=True``), so there are many located switches instead of one
- ``python vehicle.py sampled``: the pressure control acts ten times a second
  (``sample_rate=10``)
- ``python vehicle.py study``: a study of 20 samples, each of which restores the
  network as it was built, changes the wind, and calls ``initialize()`` and
  ``solve()``
"""

import math
import sys
import time

import numpy as np

from fullflow import *


dt = 0.1
t_final = 20.0
MODE = sys.argv[1] if __name__ == "__main__" and len(sys.argv) > 1 else "flight"

STATIONS = 200
LENGTH = 6.0
AREA = 0.05
AXIS = np.array([1.0, 0.0, 0.0])
GRAVITY = np.array([0.0, 0.0, -9.80665])
DRY_MASS = 200.0
TANK_VOLUME = 0.12
GAS_CONSTANT = 296.8
GAMMA = 1.4
CV = GAS_CONSTANT / (GAMMA - 1.0)
SETPOINT = 3.0e6

Craft = Network("Benchmark Vehicle")

position = StateArray([State(v) for v in (0.0, 0.0, 0.0)])
quaternion = StateArray([State(v) for v in (math.cos(math.pi / 4), 0.0, -math.sin(math.pi / 4) + 1e-3, 0.0)])
momentum = StateArray([State(v) for v in (50.0, 0.0, 0.0)])
angular_momentum = StateArray([State(0.0) for _ in range(3)])
velocity_body = StateArray([State() for _ in range(3)])
angular_velocity = StateArray([State() for _ in range(3)])
velocity = StateArray([State() for _ in range(3)])
acceleration = StateArray([State() for _ in range(3)])
wind = StateArray([State(v) for v in (4.0, 0.0, 0.0)])
rotation = State()


def rotation_matrix():
    q0, q1, q2, q3 = quaternion.value / np.linalg.norm(quaternion.value)
    return np.array([
        [1 - 2*(q2*q2 + q3*q3), 2*(q1*q2 - q0*q3), 2*(q1*q3 + q0*q2)],
        [2*(q1*q2 + q0*q3), 1 - 2*(q1*q1 + q3*q3), 2*(q2*q3 - q0*q1)],
        [2*(q1*q3 - q0*q2), 2*(q2*q3 + q0*q1), 1 - 2*(q1*q1 + q2*q2)],
    ])


rotation <<= rotation_matrix


# ---- Pressurant bottle and propellant tank ---- #
bottle_pressure = State(2.5e7)
bottle_temperature = State(295.0)
tank_pressure = State(SETPOINT)
tank_temperature = State(295.0)
liquid_pressure = State(SETPOINT)
liquid_volume = State(0.10)
valve = State(0.0)
high_flow = State(0.0)
engine_flow = State()
head = State(0.0)
liquid_mass = State()
chamber_pressure = State(1.5e6)

liquid_density = 1000.0 * (1.0 + (liquid_pressure - 1.0e5) / 2.0e9)
ullage_volume = TANK_VOLUME - liquid_volume

Bottle = Volume(
    "Bottle", Craft,
    pressure=bottle_pressure, temperature=bottle_temperature, volume=0.03,
    density=bottle_pressure / (GAS_CONSTANT * bottle_temperature),
    internal_energy=CV * bottle_temperature,
    enthalpy=(CV + GAS_CONSTANT) * bottle_temperature,
    energy_variable="temperature",
)

Regulator = CompressibleOrifice(
    "Regulator", Craft,
    upstream_total_pressure=bottle_pressure, upstream_total_temperature=bottle_temperature,
    downstream_pressure=tank_pressure, discharge_coefficient=valve * (1.0 + high_flow),
    cross_sectional_area=1.2e-5, gas_constant=GAS_CONSTANT, specific_heat_ratio=GAMMA,
    upstream_static_enthalpy=Bottle.enthalpy, upstream_static_temperature=bottle_temperature,
)
Bottle.mass_flow_out = Regulator.mass_flow

Ullage = Volume(
    "Ullage", Craft,
    pressure=tank_pressure, temperature=tank_temperature, volume=ullage_volume,
    density=tank_pressure / (GAS_CONSTANT * tank_temperature),
    internal_energy=CV * tank_temperature,
    enthalpy=(CV + GAS_CONSTANT) * tank_temperature,
    energy_variable="temperature",
    mass_flow_in=Regulator.mass_flow, total_enthalpy_in=Regulator.total_enthalpy,
)

Liquid = Volume(
    "Liquid", Craft,
    pressure=liquid_pressure, volume=liquid_volume, mass=liquid_mass,
    density=liquid_density, mass_flow_out=engine_flow,
)

Balance("Liquid Surface", Craft, variable=liquid_volume, function=liquid_pressure - tank_pressure)

Injector = DischargeCoefficient(
    "Injector", Craft,
    upstream_pressure=liquid_pressure + head, downstream_pressure=chamber_pressure,
    density=liquid_density, discharge_coefficient=1.0, cross_sectional_area=8.0e-5,
    mass_flow=engine_flow,
)

Nozzle = IsentropicNozzle(
    "Nozzle", Craft,
    upstream_total_pressure=chamber_pressure, upstream_total_temperature=2800.0,
    ambient_pressure=5.0e4, specific_heat_ratio=1.2 + 1.0e-9 * chamber_pressure,
    gas_constant=350.0, throat_area=4.0e-3, expansion_ratio=6.0,
)

Balance("Chamber", Craft, variable=chamber_pressure, function=engine_flow - Nozzle.mass_flow)

thrust = Nozzle.mass_flow * Nozzle.exit_velocity + (Nozzle.exit_static_pressure - 5.0e4) * 6.0 * 4.0e-3


class Head(Component):
    """Pressure at the tank outlet from the liquid above it."""

    def __init__(self, name, network, density, volume, acceleration, pressure):
        self.setup()

    def evaluate_states(self):
        load = np.linalg.norm(self.acceleration.value - GRAVITY)
        self.pressure.value = self.density.value * load * self.volume.value / 0.05


acceleration <<= velocity.derivative

Head("Head", Craft, density=liquid_density, volume=liquid_volume, acceleration=acceleration, pressure=head)


class Inertia(Component):
    """Mass, first moment and inertia of the structure and the liquid."""

    def __init__(self, name, network, liquid_mass, mass=None, first_moment=None, inertia=None):
        self.setup()

    def evaluate_states(self):
        liquid = self.liquid_mass.value
        self.mass.value = DRY_MASS + liquid
        self.first_moment.value = np.array([-0.4 * liquid, 0.0, 0.0])
        self.inertia.value = np.diag([4.0 + 0.01 * liquid, 600.0 + 0.5 * liquid, 600.0 + 0.5 * liquid])


Mass = Inertia("Inertia", Craft, liquid_mass=liquid_mass)


# ---- Loads along the body ---- #
mach_axis = np.linspace(0.0, 8.0, 60)
stations = LENGTH * (0.5 - np.linspace(0.0, 1.0, STATIONS))
slope_table = (2.0 + np.cos(mach_axis)[:, None]) * np.exp(-((stations - 1.0) ** 2))[None, :] / STATIONS
drag_table = (0.3 + 0.2 * np.exp(-(mach_axis - 1.0) ** 2))[:, None] * np.ones(STATIONS)[None, :] / STATIONS

air_velocity = rotation.T @ (velocity - wind)
density = 1.2 * (-position[2] / 8500.0).exp()


class StationLoads(Component):
    """Force at each station from its own airflow."""

    def __init__(self, name, network, air_velocity, angular_velocity, density, station_position,
                 mach_axis, slope, drag, load=None):
        self.setup()

    def evaluate_states(self):
        flow = self.air_velocity.value + np.cross(self.angular_velocity.value, self.station_position.value)
        along = flow @ AXIS
        across = flow - np.outer(along, AXIS)
        side = np.linalg.norm(across, axis=1)
        angle = np.arctan2(side, along)
        speed = np.linalg.norm(self.air_velocity.value)
        mach = speed / 340.0

        axis = self.mach_axis.value
        if not axis[0] <= mach <= axis[-1]:
            raise ValueError(f"{self.name}: Mach {mach:.3f} is outside the table")
        i = min(np.searchsorted(axis, mach, side="right"), len(axis) - 1)
        f = (mach - axis[i - 1]) / (axis[i] - axis[i - 1])
        slope = self.slope.value[i - 1] + f * (self.slope.value[i] - self.slope.value[i - 1])
        drag = self.drag.value[i - 1] + f * (self.drag.value[i] - self.drag.value[i - 1])

        pressure = 0.5 * self.density.value * speed**2 * AREA
        normal = pressure * (slope * np.sin(angle) + 0.02 * np.interp(mach * np.sin(angle), [0.0, 1.0, 3.0], [1.2, 1.8, 1.3]) * np.sin(angle)**2)
        direction = across / np.where(side > 0.0, side, 1.0)[:, None]
        self.load.value = -normal[:, None] * direction - np.outer(pressure * drag, AXIS)


Loads = StationLoads(
    "Station Loads", Craft,
    air_velocity=air_velocity, angular_velocity=angular_velocity, density=density,
    station_position=np.outer(stations, AXIS), mach_axis=mach_axis, slope=slope_table, drag=drag_table,
)

weight = Mass.mass * (rotation.T @ State(GRAVITY))
force = thrust * State(AXIS) + weight + Loads.load.sum(axis=0)
moment = Loads.station_position.cross(Loads.load).sum(axis=0) + (Mass.first_moment / Mass.mass).cross(weight)


class Motion(Component):
    """Velocity from momentum, then momentum rates from the loads, in one component."""

    def __init__(self, name, network, mass, first_moment, inertia, momentum, angular_momentum,
                 force, moment, flow, velocity, angular_velocity, rate=None, angular_rate=None):
        self.setup()

    def evaluate_states(self):
        m, h, inertia = self.mass.value, self.first_moment.value, self.inertia.value
        p, l = self.momentum.value, self.angular_momentum.value
        hx = np.array([[0.0, -h[2], h[1]], [h[2], 0.0, -h[0]], [-h[1], h[0], 0.0]])
        matrix = np.block([[m * np.eye(3), -hx], [hx, inertia]])
        v, w = np.split(np.linalg.solve(matrix, np.r_[p, l]), 2)
        self.velocity.value = v
        self.angular_velocity.value = w

        outlet = np.array([-0.5 * LENGTH, 0.0, 0.0])
        carried = self.flow.value * (v + np.cross(w, outlet))
        self.rate.value = self.force.value - np.cross(w, p) - carried
        self.angular_rate.value = self.moment.value - np.cross(w, l) - np.cross(v, p) - np.cross(outlet, carried)

    @property
    def dynamics(self):
        return [(self.momentum, self.rate), (self.angular_momentum, self.angular_rate)]


Motion(
    "Motion", Craft,
    mass=Mass.mass, first_moment=Mass.first_moment, inertia=Mass.inertia,
    momentum=momentum, angular_momentum=angular_momentum, force=force, moment=moment,
    flow=Nozzle.mass_flow, velocity=velocity_body, angular_velocity=angular_velocity,
    rate=State(np.zeros(3)), angular_rate=State(np.zeros(3)),
)

velocity <<= rotation @ velocity_body


class Kinematics(Component):

    def __init__(self, name, network, position, quaternion, velocity, angular_velocity, rate=None):
        self.setup()

    def evaluate_states(self):
        q0, q1, q2, q3 = self.quaternion.value
        x, y, z = self.angular_velocity.value
        self.rate.value = 0.5 * np.array([
            -q1*x - q2*y - q3*z, q0*x + q2*z - q3*y, q0*y + q3*x - q1*z, q0*z + q1*y - q2*x,
        ])

    @property
    def dynamics(self):
        return [(self.position[i], self.velocity[i]) for i in range(3)] + [(self.quaternion, self.rate)]


Kinematics(
    "Kinematics", Craft,
    position=position, quaternion=quaternion, velocity=velocity, angular_velocity=angular_velocity,
    rate=State(np.zeros(4)),
)


# ---- Control ---- #
def on_off(t, pressure, command):
    if pressure > SETPOINT + 2.0e4:
        return 0.0
    if pressure < SETPOINT - 2.0e4:
        return 1.0
    return command


Sequence("Tank Pressure Control", Craft, target=valve, function=on_off, inputs=[tank_pressure, valve],
         **{"located": {"event": True}, "sampled": {"sample_rate": 10.0}}.get(MODE, {}))
Sequence("High Flow", Craft, target=high_flow, event=True,
         function=lambda t, pressure: 1.0 if pressure < 1.2e7 else 0.0, inputs=[bottle_pressure])


Craft.track("Position [m]", position)
Craft.track("Velocity [m/s]", velocity)
Craft.track("Quaternion", quaternion)
Craft.track("Angular Velocity [rad/s]", angular_velocity)
Craft.track("Acceleration [m/s2]", acceleration)
Craft.track("Tank Pressure [Pa]", tank_pressure)
Craft.track("Bottle Pressure [Pa]", bottle_pressure)
Craft.track("Liquid Volume [m3]", liquid_volume)
Craft.track("Chamber Pressure [Pa]", chamber_pressure)
Craft.track("Thrust [N]", thrust)
Craft.track("Station Loads [N]", Loads.load)


def study(samples=20):
    """Restore, change an input, ``initialize()`` and ``solve()``, as a Monte Carlo study does."""
    solver = Transient(Craft)
    built = Craft.snapshot()
    draws = np.random.default_rng(1).uniform(-1.0, 1.0, samples)
    for sample, draw in enumerate(draws):
        began = time.perf_counter()
        Craft.restore(built)
        wind[0].value = 4.0 + draw
        solver.initialize()
        ready = time.perf_counter()
        result = solver.solve(dt=dt, t_final=t_final, history="minimal", store={"Position [m]": "final"})
        done = time.perf_counter()
        height = result["Position [m]"][2]
        print(f"sample {sample:2d}: initialize {ready - began:.4f} s, solve {done - ready:.4f} s, "
              f"final height {height:.6f} m")


if __name__ == "__main__" and MODE == "study":
    study()
elif __name__ == "__main__":
    Solver = Transient(Craft)
    Solver.initialize()
    start = time.perf_counter()
    Solver.solve(dt=dt, t_final=t_final, history="tracked")
    elapsed = time.perf_counter() - start
    work = Solver.work_statistics
    print(f"{elapsed:.3f} s, {work['implicit_step_calls']} step solves, {work['residual_calls']} evaluations, "
          f"{work['newton_jacobian_builds']} Jacobians, {work['scipy_solves']} fallback solves")
    for name, value in (("position", position), ("velocity", velocity), ("tank pressure", tank_pressure),
                        ("bottle pressure", bottle_pressure), ("liquid volume", liquid_volume)):
        print(f"{name}: {value.value}")
