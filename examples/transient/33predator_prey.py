"""
Hares and lynx: a predator-prey cycle, and predators that read the prey trend.

Population layout
-----------------

        births a*H                          deaths c*L
           |                                    ^
           v                                    |
    +-------------+   eaten b*H*L        +-------------+
    |    Hares H  | -------------------> |    Lynx L   |
    | (thousands) |   feeds d*H per lynx | (thousands) |
    +-------------+                      +-------------+
           |                                    ^
           +---- hare trend, H.derivative ------+
                 (second run only)


Model notes
-----------

Time is in years. The classic Lotka-Volterra model is

    hare rate = H * (a - b*L)
    lynx rate = L * (-c + d*H)

Its populations cycle forever around H* = c/d, L* = a/b, and the quantity

    V = d*H - c*ln(H) + b*L - a*ln(L)

stays constant along every cycle.

In the second run the lynx also breed ahead of a hare boom: their birth rate
reads the hare trend through `hares.derivative`,

    lynx rate = L * (-c + d*H + anticipation * hares.derivative / H)

This leaves the balance point unchanged but damps the cycle. For small swings
the populations follow a damped oscillator,

    s^2 + anticipation*a*s + a*c = 0,

so they decay at the rate anticipation*a/2 with angular frequency
sqrt(a*c - (anticipation*a/2)^2).

Backward Euler slowly drains V in the classic run; halving dt roughly halves
that drift.
"""

import fullflow.plotting as fplt

from fullflow import *


# -----------------------------------------------------------------------------
# Run options
# -----------------------------------------------------------------------------

dt = 0.01                 # years
t_final = 60.0            # years
filename = "33predator_prey"


# -----------------------------------------------------------------------------
# Constants
# -----------------------------------------------------------------------------

a = 1.0                   # 1/year, hare birth rate
b = 0.5                   # 1/(year * thousand lynx), hares eaten
c = 0.8                   # 1/year, lynx death rate
d = 0.01                  # 1/(year * thousand hares), lynx births from food
anticipation_strength = 0.3   # years

initial_hares = 40.0      # thousands
initial_lynx = 1.0        # thousands


# -----------------------------------------------------------------------------
# Network
# -----------------------------------------------------------------------------

Wild = Network("Predator Prey")

hares = State(initial_hares)
lynx = State(initial_lynx)
anticipation = State(0.0)


class Populations(Component):
    """Lotka-Volterra hares and lynx; lynx births may read the hare trend."""

    def __init__(
        self,
        name,
        network,
        prey,
        predators,
        prey_trend,
        anticipation,
        prey_rate=None,
        predator_rate=None,
    ):
        self.setup()

    def evaluate_states(self):
        prey = self.prey.value
        predators = self.predators.value
        self.prey_rate.value = prey * (a - b * predators)
        self.predator_rate.value = predators * (
            -c + d * prey + self.anticipation.value * self.prey_trend.value / prey
        )

    @property
    def dynamics(self):
        return [(self.prey, self.prey_rate), (self.predators, self.predator_rate)]


Populations(
    "Hares and Lynx",
    Wild,
    prey=hares,
    predators=lynx,
    prey_trend=hares.derivative,
    anticipation=anticipation,
)


# -----------------------------------------------------------------------------
# Outputs
# -----------------------------------------------------------------------------

Wild.track("Hares [thousands]", hares)
Wild.track("Lynx [thousands]", lynx)
Wild.track("Hare Trend [thousands/year]", hares.derivative)


# -----------------------------------------------------------------------------
# Transient solves: classic cycle, then lynx that read the hare trend
# -----------------------------------------------------------------------------

start = Wild.snapshot()
transient = Transient(Wild)

transient.solve(dt=dt, t_final=t_final, filename=filename, group="classic")

Wild.restore(start)
anticipation.value = anticipation_strength
transient.solve(dt=dt, t_final=t_final, filename=filename, group="anticipating")


# -----------------------------------------------------------------------------
# Plot
# -----------------------------------------------------------------------------

file = fplt.open(filename + ".h5")
classic = file.at("Predator_Prey/classic/transient/tracks")
anticipating = file.at("Predator_Prey/anticipating/transient/tracks")

anticipating.plot(
    y=[
        classic.trace(y="Hares [thousands]", x="time"),
        anticipating.trace(y="Hares [thousands]", x="time"),
    ],
    y2=[
        classic.trace(y="Lynx [thousands]", x="time"),
        anticipating.trace(y="Lynx [thousands]", x="time"),
    ],
    xlabel="Time [years]",
    title="Hares and Lynx: Classic Cycle and Trend-Reading Lynx",
)
fplt.show()
