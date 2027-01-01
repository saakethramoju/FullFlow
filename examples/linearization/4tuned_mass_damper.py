"""
A skyscraper in the wind, with and without a tuned mass damper.

Physical layout
---------------

          ____________
         |    |  |    |     damper: a heavy ball that hangs near the top,
         |    (__)    |     on a spring and a damper of its own
         |____________|
         |            |
  wind   |            |
  ---->  |  building  |  <-> sways about once every 7 s
         |            |
     ____|____________|____

Model notes
-----------

The building sways as one mass on a spring. The damper is a second mass on top,
tuned to swing at nearly the same frequency. When the building sways, the damper
swings against it and takes up its energy:

    building: M x'' = wind - K x - C x' + k (y - x) + c (y' - x')
    damper:   m y'' = -k (y - x) - c (y' - x')

With a mass ratio r = m / M, Den Hartog's rule gives the tuning that keeps the
largest sway smallest:

    damper frequency = building frequency / (1 + r)
    damping ratio    = sqrt(3 r / (8 (1 + r)^3))

`linearize()` answers the questions that matter here without a run in time:

    modes()      how often each motion swings, and how fast it dies out
    response()   how far the building sways for each newton, at any frequency
    to_scipy()   the same model for the tools of SciPy, here the sway after a gust
"""

import math

import numpy as np
from scipy import signal

import fullflow.plotting as fplt

from fullflow import *


# -----------------------------------------------------------------------------
# Constants
# -----------------------------------------------------------------------------

filename = "4tuned_mass_damper"

building_mass = 3.0e7         # kg, the share of the building that sways
building_frequency = 0.145    # Hz
building_damping = 0.01       # damping ratio
mass_ratio = 0.02             # damper over building

building_stiffness = building_mass * (2.0 * math.pi * building_frequency) ** 2
building_loss = 2.0 * building_damping * math.sqrt(building_mass * building_stiffness)

damper_mass = mass_ratio * building_mass
damper_frequency = building_frequency / (1.0 + mass_ratio)
damper_damping = math.sqrt(3.0 * mass_ratio / (8.0 * (1.0 + mass_ratio) ** 3))
damper_stiffness = damper_mass * (2.0 * math.pi * damper_frequency) ** 2
damper_loss = 2.0 * damper_damping * math.sqrt(damper_mass * damper_stiffness)


# -----------------------------------------------------------------------------
# Components
# -----------------------------------------------------------------------------

class SwayingMass(Component):
    """A mass that moves along one line, pushed by the wind and held by its links."""

    def __init__(self, name, network, position, speed, mass, pull, push=0.0):
        self.setup()

    @property
    def dynamics(self):
        return [(self.position, self.speed), (self.speed, (self.push - self.pull) / self.mass)]


class Link(Component):
    """A spring and a damper between two masses, or between a mass and the ground."""

    def __init__(
        self,
        name,
        network,
        position,
        speed,
        stiffness,
        loss,
        ground_position=0.0,
        ground_speed=0.0,
        pull=None,
    ):
        self.setup()

    def evaluate_states(self):
        stretch = self.position.value - self.ground_position.value
        stretch_rate = self.speed.value - self.ground_speed.value
        self.pull.value = self.stiffness.value * stretch + self.loss.value * stretch_rate


# -----------------------------------------------------------------------------
# The building, with or without its damper
# -----------------------------------------------------------------------------

def linear_model(with_damper):
    """Linear model from the force of the wind to the sway of the building."""
    network = Network("With Damper" if with_damper else "Without Damper")
    wind = State(1.0e6)                     # N, a steady wind
    sway, sway_speed = State(0.1), State(0.0)

    frame = Link(
        "Frame", network,
        position=sway, speed=sway_speed,
        stiffness=building_stiffness, loss=building_loss,
    )
    pull = frame.pull

    if with_damper:
        swing, swing_speed = State(0.1), State(0.0)
        cables = Link(
            "Cables", network,
            position=swing, speed=swing_speed,
            ground_position=sway, ground_speed=sway_speed,
            stiffness=damper_stiffness, loss=damper_loss,
        )
        pull = pull - cables.pull
        SwayingMass(
            "Damper", network,
            position=swing, speed=swing_speed, mass=damper_mass, pull=cables.pull,
        )

    SwayingMass(
        "Building", network,
        position=sway, speed=sway_speed, mass=building_mass, pull=pull, push=wind,
    )

    steady = SteadyState(network)
    steady.solve()
    return steady.linearize(inputs=[wind], outputs=[sway], filename=filename)


plain = linear_model(with_damper=False)
damped = linear_model(with_damper=True)


# -----------------------------------------------------------------------------
# What the two models say
# -----------------------------------------------------------------------------

print("Without the damper")
print(plain.modes())
print("\nWith the damper")
print(damped.modes())

frequencies = np.linspace(0.08, 0.22, 1401)     # Hz
plain_sway = np.abs(plain.response(frequencies)[:, 0, 0])
damped_sway = np.abs(damped.response(frequencies)[:, 0, 0])

push = 1.0e5                                    # N, a wind that comes and goes
print(f"\nLargest sway for {push / 1000:.0f} kN at the worst frequency:")
print(f"    without the damper  {100 * push * plain_sway.max():5.1f} cm at {frequencies[plain_sway.argmax()]:.3f} Hz")
print(f"    with the damper     {100 * push * damped_sway.max():5.1f} cm at {frequencies[damped_sway.argmax()]:.3f} Hz")


# -----------------------------------------------------------------------------
# Plot: the frequency response, and the sway after a gust
# -----------------------------------------------------------------------------

fplt.bode(plain, frequencies, title="Building without a Damper")
fplt.bode(damped, frequencies, title="Building with a Tuned Mass Damper")

seconds = np.linspace(0.0, 180.0, 1801)
gust = 5.0e6                                    # N s, a short push
traces = []
for name, model in (("Without damper", plain), ("With damper", damped)):
    _, sway = signal.impulse(model.to_scipy(), T=seconds)
    traces.append(fplt.Trace.from_arrays(name, seconds, 100.0 * gust * np.ravel(sway)))

fplt.plot(
    traces,
    xlabel="Time after the gust [s]",
    ylabel="Sway [cm]",
    title="A Skyscraper after a Gust",
)
fplt.show()
