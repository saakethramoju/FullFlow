"""
Roller coaster: a car that is held to its track by a rigid constraint.

Physical layout
---------------

     _
    / \\  lift hill
       \\             __
        \\          /    \\         _
         \\        /      \\      /   \\
          \\_____/          \\__/      \\____

    The chain lets go just past the top of the lift hill. From there the car
    has only gravity, the track and a little drag.


Model notes
-----------

The track is a curve, height = track(distance). The car may slide along it, and
can neither sink into it nor leave it:

    height - track(distance) = 0

`constraints` takes that equation together with the unknown that makes it hold,
here the force of the track for each kilogram of car. It pushes square to the
track, along the direction (-slope, 1):

    distance acceleration = -track_force * slope - drag
    height acceleration   =  track_force - gravity - drag

The force can be negative, where the car would fly off the top of a hill and
wheels under the rail hold it down. Riders call that airtime. What they feel is

    felt g = track_force * sqrt(1 + slope^2) / gravity

Without drag the speed depends only on how far the car has come down,

    speed^2 = start speed^2 + 2 * gravity * (start height - height),

and the second run is checked against that.
"""

import math

import numpy as np

import fullflow.plotting as fplt

from fullflow import *


# -----------------------------------------------------------------------------
# Run options
# -----------------------------------------------------------------------------

dt = 0.02
t_final = 20.0
filename = "35roller_coaster"


# -----------------------------------------------------------------------------
# Constants
# -----------------------------------------------------------------------------

gravity = 9.80665         # m/s^2
start_distance = 2.0      # m past the top of the lift hill
start_speed = 2.0         # m/s along the ground
drag = 0.0008             # 1/m, drag for each kilogram over speed squared

lift_hill = 40.0          # m, height of each hill
second_hill = 24.0        # m
third_hill = 15.0         # m
last_hill = 8.0           # m


# -----------------------------------------------------------------------------
# Track
# -----------------------------------------------------------------------------

def track(x):
    """Height of the track: four smooth hills, each with its place and its width."""
    return (
        lift_hill * math.exp(-((x / 30.0) ** 2))
        + second_hill * math.exp(-(((x - 95.0) / 29.0) ** 2))
        + third_hill * math.exp(-(((x - 185.0) / 28.0) ** 2))
        + last_hill * math.exp(-(((x - 260.0) / 22.0) ** 2))
    )


def track_slope(x):
    """How much the track rises for each meter along the ground."""
    return -2.0 * (
        lift_hill * x / 30.0**2 * math.exp(-((x / 30.0) ** 2))
        + second_hill * (x - 95.0) / 29.0**2 * math.exp(-(((x - 95.0) / 29.0) ** 2))
        + third_hill * (x - 185.0) / 28.0**2 * math.exp(-(((x - 185.0) / 28.0) ** 2))
        + last_hill * (x - 260.0) / 22.0**2 * math.exp(-(((x - 260.0) / 22.0) ** 2))
    )


# -----------------------------------------------------------------------------
# Network
# -----------------------------------------------------------------------------

Park = Network("Roller Coaster")

distance = State(start_distance)
height = State(track(start_distance))
distance_rate = State(start_speed)
height_rate = State(start_speed * track_slope(start_distance))
track_force = State(gravity)
drag_coefficient = State(drag)


class Car(Component):
    """A car that slides along the track and cannot leave it."""

    def __init__(
        self,
        name,
        network,
        distance,
        height,
        distance_rate,
        height_rate,
        track_force,
        drag_coefficient,
    ):
        self.setup()

    @property
    def dynamics(self):
        u, v = self.distance_rate.value, self.height_rate.value
        push = self.track_force.value
        slope = track_slope(self.distance.value)
        slowing = self.drag_coefficient.value * math.hypot(u, v)
        return [
            (self.distance, u),
            (self.height, v),
            (self.distance_rate, -push * slope - slowing * u),
            (self.height_rate, push - gravity - slowing * v),
        ]

    @property
    def constraints(self):
        return [(self.track_force, self.height.value - track(self.distance.value))]


Car(
    "Car",
    Park,
    distance=distance,
    height=height,
    distance_rate=distance_rate,
    height_rate=height_rate,
    track_force=track_force,
    drag_coefficient=drag_coefficient,
)

# On the track, the slope is the height rate over the distance rate.
speed = (distance_rate**2 + height_rate**2).sqrt()
felt_g = track_force * speed / distance_rate / gravity


# -----------------------------------------------------------------------------
# Outputs
# -----------------------------------------------------------------------------

Park.track("Distance [m]", distance)
Park.track("Height [m]", height)
Park.track("Speed [m/s]", speed)
Park.track("Felt g", felt_g)


# -----------------------------------------------------------------------------
# Transient solves: the real ride, then one without drag to check
# -----------------------------------------------------------------------------

start = Park.snapshot()
solver = Transient(Park)

ride = solver.solve(dt=dt, t_final=t_final, adaptive=True, filename=filename, group="ride")

Park.restore(start)
drag_coefficient.value = 0.0
check = solver.solve(dt=dt, t_final=t_final, adaptive=1.0e-4, filename=filename, group="no_drag")


def values(result, name):
    return np.array(result["tracked"][name]["values"])


off_track = max(
    abs(h - track(x)) for x, h in zip(values(ride, "Distance [m]"), values(ride, "Height [m]"))
)
start_height = track(start_distance)
start_total = 0.5 * values(check, "Speed [m/s]")[0] ** 2 + gravity * start_height
exact_speed = np.sqrt(2.0 * (start_total - gravity * values(check, "Height [m]")))

time = np.array(ride["time"])
felt = values(ride, "Felt g")
airtime = float(np.sum(np.diff(time) * (felt[1:] < 0.0)))

print(f"Top speed:            {values(ride, 'Speed [m/s]').max() * 3.6:.0f} km/h")
print(f"Riders feel:          {felt.min():.2f} g to {felt.max():.2f} g")
print(f"Airtime:              {airtime:.1f} s")
print(f"Farthest off track:   {off_track:.1e} m")
print(f"Speed without drag:   within {np.abs(values(check, 'Speed [m/s]') - exact_speed).max():.1e} m/s of the exact one")


# -----------------------------------------------------------------------------
# Plot
# -----------------------------------------------------------------------------

results = fplt.open(filename + ".h5").at("Roller_Coaster/ride/transient/tracks")

results.plot(
    y=results.trace(y="Height [m]", x="Distance [m]"),
    y2=results.trace(y="Felt g", x="Distance [m]"),
    xlabel="Distance along the ground [m]",
    title="Roller Coaster",
)
fplt.show()
