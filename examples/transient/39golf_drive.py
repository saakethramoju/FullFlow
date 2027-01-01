"""
Golf drive: which input matters most to where the ball comes down.

Physical layout
---------------

                      . - ~ - .
                 . ~     ^       ~ .
              . ~   lift |            ~ .
           . ~     drag <-o-> speed       ~ .
        . ~               | weight            ~ .
      o __________________v_____________________ x
     tee                                       carry


Model notes
-----------

Drag slows the ball. Its backspin throws the air downward and lifts it:

    drag = drag_coefficient * 0.5 * density * area * speed^2
    lift = lift_coefficient * 0.5 * density * area * speed^2

The lift coefficient grows with the spin ratio, the speed of the surface of the
ball over its speed through the air:

    lift_coefficient = 0.54 * (radius * spin / speed)^0.4

`Sensitivity` changes each input and shows how each result answers, in percent
for each percent. Two kinds of result are of interest here: numbers that the run
ends with, such as the carry, and the instant at which the ball lands, which the
Sequence "Landing" locates. A number for one pair, such as meters of carry for
each degree of launch angle, is read from the study by name.

A study of small changes says little about large ones. The last lines double the
spin, which holds the ball up longer but also makes the flight steeper, so it
carries only a little farther.
"""

import math

import fullflow.plotting as fplt

from fullflow import *


# -----------------------------------------------------------------------------
# Run options
# -----------------------------------------------------------------------------

dt = 0.05
t_final = 15.0
filename = "39golf_drive"


# -----------------------------------------------------------------------------
# Constants
# -----------------------------------------------------------------------------

gravity = 9.80665         # m/s^2
ball_mass = 0.0459        # kg
ball_radius = 0.02135     # m
ball_area = math.pi * ball_radius**2


# -----------------------------------------------------------------------------
# Network
# -----------------------------------------------------------------------------

Course = Network("Golf Drive")

ball_speed = State(70.0)            # m/s off the club
launch_angle = State(12.0)          # degrees
spin = State(2700.0)                # rpm
drag_coefficient = State(0.25)
air_density = State(1.20)           # kg/m^3

x = State(0.0)
y = State(0.0)
v_x = State(0.0)
v_y = State(0.0)
landed = State(0.0)


class Ball(Component):
    """A spinning ball with drag and lift."""

    def __init__(self, name, network, x, y, v_x, v_y, spin, drag_coefficient, air_density):
        self.setup()

    @property
    def dynamics(self):
        u, v = self.v_x.value, self.v_y.value
        speed = math.hypot(u, v)
        surface_speed = ball_radius * self.spin.value * 2.0 * math.pi / 60.0
        lift_coefficient = 0.54 * (surface_speed / speed) ** 0.4
        push = 0.5 * self.air_density.value * ball_area * speed / ball_mass
        drag = push * self.drag_coefficient.value
        lift = push * lift_coefficient
        return [
            (self.x, u),
            (self.y, v),
            (self.v_x, -drag * u - lift * v),
            (self.v_y, -drag * v + lift * u - gravity),
        ]


Ball(
    "Ball",
    Course,
    x=x,
    y=y,
    v_x=v_x,
    v_y=v_y,
    spin=spin,
    drag_coefficient=drag_coefficient,
    air_density=air_density,
)

Landing = Sequence(
    "Landing",
    Course,
    target=landed,
    function=lambda t, y, v_y, landed: 1.0 if y <= 0.0 and v_y < 0.0 else landed,
    inputs=[y, v_y, landed],
    event=True,
)
Landing.abort(landed, message="The ball has landed.")


# -----------------------------------------------------------------------------
# One drive
# -----------------------------------------------------------------------------

Course.track("Distance [m]", x)
Course.track("Height [m]", y)

solver = Transient(Course)

store = {
    "Carry [m]": (x, "final"),
    "Highest Point [m]": (y, "max"),
    "Speed at Landing [m/s]": ((v_x**2 + v_y**2).sqrt(), "final"),
}


def hit():
    """Set the ball off as the club sends it."""
    angle = math.radians(launch_angle.value)
    v_x.value = ball_speed.value * math.cos(angle)
    v_y.value = ball_speed.value * math.sin(angle)


def drive():
    hit()
    return solver.solve(dt=dt, t_final=t_final, adaptive=1.0e-6, history="minimal", store=store)


# -----------------------------------------------------------------------------
# Study
# -----------------------------------------------------------------------------

effects = Sensitivity(
    Course,
    inputs={
        "Ball Speed": ball_speed,
        "Launch Angle": launch_angle,
        "Spin": spin,
        "Drag Coefficient": drag_coefficient,
        "Air Density": air_density,
    },
    run=drive,
)
print(effects)

per_degree = float(effects["Carry [m]", "Launch Angle"])
per_speed = float(effects["Carry [m]", "Ball Speed"])
print(f"One degree more launch angle:   {per_degree:+.1f} m of carry")
print(f"One m/s more ball speed:        {per_speed:+.1f} m of carry")


# -----------------------------------------------------------------------------
# The drive itself, and one with twice the spin
# -----------------------------------------------------------------------------

start = Course.snapshot()

for group, turns in (("drive", 2700.0), ("twice_the_spin", 5400.0)):
    Course.restore(start)
    spin.value = turns
    hit()
    solver.solve(dt=dt, t_final=t_final, adaptive=1.0e-6, filename=filename, group=group)
    print(f"{turns:.0f} rpm: carry {x.value:.0f} m")


# -----------------------------------------------------------------------------
# Plot
# -----------------------------------------------------------------------------

file = fplt.open(filename + ".h5")
normal = file.at("Golf_Drive/drive/transient/tracks")
spinning = file.at("Golf_Drive/twice_the_spin/transient/tracks")

normal.plot(
    y=[
        normal.trace(y="Height [m]", x="Distance [m]", name="2700 rpm"),
        spinning.trace(y="Height [m]", x="Distance [m]", name="5400 rpm"),
    ],
    xlabel="Distance [m]",
    ylabel="Height [m]",
    title="Golf Drive",
)
fplt.show()
