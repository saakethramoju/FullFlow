"""
Transient Derivatives: Predator-Prey Population Dynamics
=======================================================

The Lotka-Volterra model describes interacting prey and predator populations:

    dPrey/dt = growth * Prey - predation * Prey * Predator
    dPredator/dt = conversion * Prey * Predator - mortality * Predator

Population rates are governed by these equations. Their higher derivatives
show how the rates themselves change as the ecosystem evolves. A StateArray
collects the populations, while an array-valued State expression scales them
relative to their initial populations.

Time is measured in days and populations are continuous model quantities.
"""

import numpy as np
from fullflow import *


# -----------------------------------------------------------------------------
# Run options
# -----------------------------------------------------------------------------

dt = 0.1
t_final = 30.0
filename = '12predator_prey'


# -----------------------------------------------------------------------------
# Custom component
# -----------------------------------------------------------------------------

class PredatorPrey(Component):
    def __init__(self, name, network, prey, predator, growth, predation, conversion, mortality):
        self.setup()

    @property
    def dynamics(self):
        encounters = self.prey * self.predator
        return [
            (self.prey, self.growth * self.prey - self.predation * encounters),
            (self.predator, self.conversion * encounters - self.mortality * self.predator),
        ]


# -----------------------------------------------------------------------------
# Network and initial conditions
# -----------------------------------------------------------------------------

Ecosystem = Network("Predator Prey")

prey = State(40.0)
predator = State(9.0)

PredatorPrey(
    "Populations",
    Ecosystem,
    prey=prey,
    predator=predator,
    growth=0.4,
    predation=0.04,
    conversion=0.01,
    mortality=0.2,
)


# -----------------------------------------------------------------------------
# Outputs
# -----------------------------------------------------------------------------

population = StateArray([prey, predator])
population_rate = population.derivative
population_acceleration = population_rate.derivative
population_jerk = population_acceleration.derivative

normalization = State(np.diag([1.0 / prey.value, 1.0 / predator.value]))
relative_population = normalization @ population

Ecosystem.track("Prey Population", prey)
Ecosystem.track("Predator Population", predator)
Ecosystem.track("Population Rate [1/day]", population_rate)
Ecosystem.track("Population Second Derivative [1/day2]", population_acceleration)
Ecosystem.track("Population Third Derivative [1/day3]", population_jerk)
Ecosystem.track("Relative Population [-]", relative_population)
Ecosystem.track("Relative Population Rate [1/day]", relative_population.derivative)


# -----------------------------------------------------------------------------
# Transient solve
# -----------------------------------------------------------------------------

Transient(Ecosystem).solve(
    dt=dt,
    t_final=t_final,
    filename=filename,
    verbose=True,
    statistics=True
)
