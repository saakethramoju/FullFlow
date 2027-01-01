"""
Adaptive cruise control that reads the closing speed from the gap.

Physical layout
---------------

      follower car                              lead car
     +----------+          gap (radar)         +----------+
     |  ACC  -> | <--------------------------> |          | --> lead speed
     +----------+                              +----------+      from a
      speed v                                                    drive schedule

    The lead car cruises, brakes hard, holds a lower speed, then speeds up.


Model notes
-----------

A radar measures only the distance to the car ahead. The controller gets the
closing speed by differentiating that distance with `gap.derivative`, and
uses it in a constant-time-gap control law:

    desired gap  = standstill_gap + time_gap * v
    acceleration = k_gap * (gap - desired gap) + k_speed * gap.derivative

The acceleration is limited to what a driver finds comfortable.

Both cars are integrated with backward Euler, so `gap.derivative` equals the
two cars' speed difference at every step. When the lead car holds a steady
speed V, the follower settles at speed V with gap standstill_gap + time_gap*V.
"""

import fullflow.plotting as fplt

from fullflow import *


# -----------------------------------------------------------------------------
# Run options
# -----------------------------------------------------------------------------

dt = 0.05
t_final = 80.0
filename = "31cruise_control"


# -----------------------------------------------------------------------------
# Constants
# -----------------------------------------------------------------------------

standstill_gap = 5.0       # m
time_gap = 1.8             # s
k_gap = 0.2                # 1/s^2
k_speed = 0.8              # 1/s
comfort_limit = 3.0        # m/s^2

lead_schedule_times = [0.0, 15.0, 19.0, 40.0, 48.0, t_final]
lead_schedule_speeds = [25.0, 25.0, 15.0, 15.0, 28.0, 28.0]


# -----------------------------------------------------------------------------
# Network
# -----------------------------------------------------------------------------

Road = Network("Adaptive Cruise Control")

lead_position = State(60.0)
lead_speed = State(25.0)
follower_position = State(0.0)
follower_speed = State(25.0)
follower_acceleration = State(0.0)


class Car(Component):
    """Point-mass car whose position follows its speed."""

    def __init__(
        self,
        name,
        network,
        position,
        speed,
        acceleration=None,
        position_rate=None,
        speed_rate=None,
    ):
        self.setup()

    def evaluate_states(self):
        self.position_rate.value = self.speed.value
        if self.acceleration.is_assigned:
            self.speed_rate.value = self.acceleration.value

    @property
    def dynamics(self):
        equations = [(self.position, self.position_rate)]
        if self.acceleration.is_assigned:
            equations.append((self.speed, self.speed_rate))
        return equations


Sequence(
    "Lead Car Drive Schedule",
    Road,
    target=lead_speed,
    times=lead_schedule_times,
    values=lead_schedule_speeds,
)

Car("Lead Car", Road, position=lead_position, speed=lead_speed)
Car(
    "Follower Car",
    Road,
    position=follower_position,
    speed=follower_speed,
    acceleration=follower_acceleration,
)

gap = lead_position - follower_position
closing_speed = gap.derivative


def cruise_control(t, gap, closing_speed, speed):
    desired_gap = standstill_gap + time_gap * speed
    command = k_gap * (gap - desired_gap) + k_speed * closing_speed
    return max(-comfort_limit, min(comfort_limit, command))


Sequence(
    "Adaptive Cruise Controller",
    Road,
    target=follower_acceleration,
    function=cruise_control,
    inputs=[gap, closing_speed, follower_speed],
    continuous=True,
)


# -----------------------------------------------------------------------------
# Outputs
# -----------------------------------------------------------------------------

Road.track("Lead Speed [m/s]", lead_speed)
Road.track("Follower Speed [m/s]", follower_speed)
Road.track("Gap [m]", gap)
Road.track("Desired Gap [m]", standstill_gap + time_gap * follower_speed)
Road.track("Closing Speed [m/s]", closing_speed)
Road.track("Follower Acceleration [m/s^2]", follower_acceleration)


# -----------------------------------------------------------------------------
# Transient solve
# -----------------------------------------------------------------------------

Transient(Road).solve(
    dt=dt,
    t_final=t_final,
    statistics=True,
    filename=filename,
)


# -----------------------------------------------------------------------------
# Plot
# -----------------------------------------------------------------------------

results = fplt.open(filename + ".h5").at("Adaptive_Cruise_Control/transient/tracks")

results.plot(
    y=[
        results.trace(y="Lead Speed [m/s]", x="time"),
        results.trace(y="Follower Speed [m/s]", x="time"),
        results.trace(y="Closing Speed [m/s]", x="time"),
    ],
    y2=[
        results.trace(y="Gap [m]", x="time"),
        results.trace(y="Desired Gap [m]", x="time"),
    ],
    xlabel="Time [s]",
    title="Adaptive Cruise Control",
)
fplt.show()
