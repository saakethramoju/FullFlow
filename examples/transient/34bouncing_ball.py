"""
Bouncing ball: a speed that turns around in an instant, and a run that ends itself.

Physical layout
---------------

      o   dropped from rest
      |
      |          o
      |        /   \\        o
      |       /     \\     /   \\     o
      v      /       \\   /     \\  /  \\
    =========================================  floor


Model notes
-----------

Between two bounces the ball only falls:

    height rate = speed
    speed rate  = -gravity

A bounce takes no time. At the instant the ball touches the floor its speed
turns around, and a share of it is lost:

    speed after = -restitution * speed before

The Sequence "Floor" finds that instant, and `jump` gives the speed its new
value there. The results keep two points at each bounce, the one before it and
the one after.

Each bounce is shorter than the last, so the ball would bounce ever faster
without end. The Sequence "At Rest" watches for a touch that is too slow to
matter, and `abort` stops the run there.

With no air, the height of every bounce is known exactly:

    height of bounce n = drop height * restitution^(2 n)
"""

import numpy as np

import fullflow.plotting as fplt

from fullflow import *


# -----------------------------------------------------------------------------
# Run options
# -----------------------------------------------------------------------------

dt = 0.005
t_final = 30.0            # s, longer than the ball needs
filename = "34bouncing_ball"


# -----------------------------------------------------------------------------
# Constants
# -----------------------------------------------------------------------------

gravity = 9.80665         # m/s^2
drop_height = 2.0         # m
restitution = 0.85        # speed after a bounce over the speed before it
slowest_bounce = 1.0      # m/s, a slower touch ends the run


# -----------------------------------------------------------------------------
# Network
# -----------------------------------------------------------------------------

Court = Network("Bouncing Ball")

height = State(drop_height)
speed = State(0.0)
touching = State(0.0)
at_rest = State(0.0)


class Ball(Component):
    """A ball that falls freely."""

    def __init__(self, name, network, height, speed):
        self.setup()

    @property
    def dynamics(self):
        return [(self.height, self.speed.value), (self.speed, -gravity)]


Ball("Ball", Court, height=height, speed=speed)


def touches_floor(t, height, speed):
    return 1.0 if height <= 0.0 and speed < 0.0 else 0.0


def touches_slowly(t, height, speed, at_rest):
    return 1.0 if height <= 0.0 and -slowest_bounce < speed < 0.0 else at_rest


Floor = Sequence(
    "Floor",
    Court,
    target=touching,
    function=touches_floor,
    inputs=[height, speed],
    event=True,
)
Floor.jump(speed, -restitution * speed)

Stop = Sequence(
    "At Rest",
    Court,
    target=at_rest,
    function=touches_slowly,
    inputs=[height, speed, at_rest],
    event=True,
)
Stop.abort(at_rest, message="The ball has come to rest.")


# -----------------------------------------------------------------------------
# Outputs
# -----------------------------------------------------------------------------

Court.track("Height [m]", height)
Court.track("Speed [m/s]", speed)


# -----------------------------------------------------------------------------
# Transient solve
# -----------------------------------------------------------------------------

result = Transient(Court).solve(
    dt=dt,
    t_final=t_final,
    adaptive=True,
    filename=filename,
)


# -----------------------------------------------------------------------------
# Compare the bounces with the exact heights
# -----------------------------------------------------------------------------

time = np.array(result["time"])
heights = np.array(result["tracked"]["Height [m]"]["values"])
speeds = np.array(result["tracked"]["Speed [m/s]"]["values"])

# A bounce is where the speed goes from down to up between two points.
bounces = np.flatnonzero((speeds[:-1] < 0.0) & (speeds[1:] > 0.0)) + 1

print("Bounce   Time [s]   Height [m]   Exact [m]")
for number, (start, end) in enumerate(zip(bounces, bounces[1:]), start=1):
    exact = drop_height * restitution ** (2 * number)
    print(f"{number:6d} {time[start]:10.3f} {heights[start:end].max():12.4f} {exact:11.4f}")
print(f"\nThe run ended at {time[-1]:.3f} s: {result['solver']['stop_reason']}")


# -----------------------------------------------------------------------------
# Plot
# -----------------------------------------------------------------------------

results = fplt.open(filename + ".h5").at("Bouncing_Ball/transient/tracks")

results.plot(
    y=results.trace(y="Height [m]", x="time"),
    y2=results.trace(y="Speed [m/s]", x="time"),
    xlabel="Time [s]",
    title="Bouncing Ball",
)
fplt.show()
