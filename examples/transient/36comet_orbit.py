"""
Comet orbit: steps that follow the model, long far from the Sun and short close to it.

Physical layout
---------------

                          . - ~ ~ ~ - .
                   . ~                     ~ .
      start     .                              .
        o      (                            Sun *  ) closest
                .                              .
                   . ~                     ~ .
                          . - ~ ~ ~ - .

    The comet drifts for decades far out, then swings around the Sun in months.


Model notes
-----------

Lengths are in astronomical units and times in years, so the pull of the Sun is

    acceleration = -4 pi^2 * position / distance^3

The orbit has the size and shape of Halley's: 17.8 units across on average and
75 years long. It starts at the far end, where it creeps at 0.9 km/s. At the
near end it does 55 km/s. No single step suits both: one that is short enough
for the near end wastes thousands of steps on the far one.

With `adaptive=True`, FullFlow chooses its own steps and keeps the error of each
below a tenth of a percent. `dt` then sets only how often results are kept. A
number, such as `adaptive=1e-6`, asks for a closer answer.

After one period the comet must be back where it started, so how far it is from
there is the error of the run. Two more things must never change:

    energy           = speed^2 / 2 - 4 pi^2 / distance
    angular momentum = x * v_y - y * v_x
"""

import math

import fullflow.plotting as fplt

from fullflow import *


# -----------------------------------------------------------------------------
# Run options
# -----------------------------------------------------------------------------

dt = 0.1                  # years, how often results are kept
filename = "36comet_orbit"


# -----------------------------------------------------------------------------
# Constants
# -----------------------------------------------------------------------------

sun = 4.0 * math.pi**2    # AU^3/year^2, gravitational parameter of the Sun
size = 17.83              # AU, half of the long axis
eccentricity = 0.967

period = size**1.5        # years
farthest = size * (1.0 + eccentricity)
slowest = math.sqrt(sun * (1.0 - eccentricity) / farthest)
km_per_s = 4.74047        # km/s for each AU/year


# -----------------------------------------------------------------------------
# Network
# -----------------------------------------------------------------------------

Sky = Network("Comet Orbit")

x = State(-farthest)
y = State(0.0)
v_x = State(0.0)
v_y = State(-slowest)


class Comet(Component):
    """A point that the Sun pulls."""

    def __init__(self, name, network, x, y, v_x, v_y):
        self.setup()

    @property
    def dynamics(self):
        x, y = self.x.value, self.y.value
        pull = sun / math.hypot(x, y) ** 3
        return [
            (self.x, self.v_x.value),
            (self.y, self.v_y.value),
            (self.v_x, -pull * x),
            (self.v_y, -pull * y),
        ]


Comet("Comet", Sky, x=x, y=y, v_x=v_x, v_y=v_y)

distance = (x**2 + y**2).sqrt()
speed = (v_x**2 + v_y**2).sqrt()


# -----------------------------------------------------------------------------
# Outputs
# -----------------------------------------------------------------------------

Sky.track("x [AU]", x)
Sky.track("y [AU]", y)
Sky.track("Distance [AU]", distance)
Sky.track("Speed [km/s]", speed * km_per_s)


# -----------------------------------------------------------------------------
# Transient solves: one orbit with fixed steps, and with steps that FullFlow chooses
# -----------------------------------------------------------------------------

start = Sky.snapshot()
solver = Transient(Sky)


def energy():
    return 0.5 * speed.value**2 - sun / distance.value


def orbit(group, **options):
    """Fly one period, and say how far from its start the comet ends."""
    Sky.restore(start)
    before = energy()
    result = solver.solve(t_final=period, filename=filename, group=group, **options)
    steps = solver.work_statistics.get("adaptive_stage_steps", result["solver"]["accepted_steps"])
    missed = math.hypot(x.value + farthest, y.value)
    drift = abs(energy() / before - 1.0)
    print(f"{group:<16}{steps:>8}{missed:>18.2e}{drift:>18.1e}")


print(f"{'Run':<16}{'Steps':>8}{'Off start [AU]':>18}{'Energy change':>18}")
orbit("fixed", dt=0.01)
orbit("adaptive", dt=dt, adaptive=True)
orbit("adaptive_close", dt=dt, adaptive=1.0e-6)

# The same orbit again with results kept more often, so that the plot shows the near end.
orbit("for_the_plot", dt=0.01, adaptive=1.0e-6)


# -----------------------------------------------------------------------------
# Plot
# -----------------------------------------------------------------------------

file = fplt.open(filename + ".h5")
tracks = file.at("Comet_Orbit/for_the_plot/transient/tracks")

tracks.plot(
    y=tracks.trace(y="y [AU]", x="x [AU]"),
    xlabel="x [AU]",
    ylabel="y [AU]",
    title="One Orbit of the Comet",
)
tracks.plot(
    y=tracks.trace(y="Distance [AU]", x="time"),
    y2=tracks.trace(y="Speed [km/s]", x="time"),
    xlabel="Time [years]",
    title="Comet: Distance and Speed",
)
fplt.show()
