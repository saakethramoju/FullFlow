"""
Higher-Order Derivatives: Damped Vibration
=========================================

A freely vibrating musical instrument is represented by a single damped mode:

    x(t) = amplitude * exp(-decay * t) * cos(angular_frequency * t)

The amplitude envelope and oscillation phase are integrated, and the
resulting displacement is differentiated through sixth order.
"""

import numpy as np
from fullflow import *


# -----------------------------------------------------------------------------
# Run options
# -----------------------------------------------------------------------------

dt = 0.02
t_final = 1.0
filename = '11damped_vibration'


# -----------------------------------------------------------------------------
# Custom component
# -----------------------------------------------------------------------------

class VibratingMode(Component):
    def __init__(self, name, network, envelope, phase, decay, angular_frequency):
        self.setup()

    @property
    def dynamics(self):
        return [
            (self.envelope, -self.decay * self.envelope),
            (self.phase, self.angular_frequency),
        ]


# -----------------------------------------------------------------------------
# Network and initial conditions
# -----------------------------------------------------------------------------

Instrument = Network("Damped Vibration")

envelope = State(0.001)
phase = State(0.0)

VibratingMode(
    "Vibrating Mode",
    Instrument,
    envelope=envelope,
    phase=phase,
    decay=0.5,
    angular_frequency=2.0 * np.pi * 2.0,
)

displacement = envelope * phase.cos()


# -----------------------------------------------------------------------------
# Outputs
# -----------------------------------------------------------------------------

displacement_rate = displacement.derivative
acceleration = displacement_rate.derivative
jerk = acceleration.derivative
snap = jerk.derivative
crackle = snap.derivative
pop = crackle.derivative

Instrument.track("Displacement [m]", displacement)
Instrument.track("Velocity [m/s]", displacement_rate)
Instrument.track("Acceleration [m/s2]", acceleration)
Instrument.track("Jerk [m/s3]", jerk)
Instrument.track("Snap [m/s4]", snap)
Instrument.track("Crackle [m/s5]", crackle)
Instrument.track("Pop [m/s6]", pop)


# -----------------------------------------------------------------------------
# Transient solve
# -----------------------------------------------------------------------------

Transient(Instrument).solve(
    dt=dt,
    t_final=t_final,
    filename=filename,
    verbose=True,
    statistics=True
)
