"""
State derivative example.

``State.derivative`` is the live rate of change of a State with respect to time.
It works on integrated States, solved States, expressions, and other derivatives.

A tank drains through an outlet whose flow the network solves:

    d(volume)/dt = -flow
    flow = coefficient * sqrt(height)

The rates are compared with the exact solution, for which the height rate changes
linearly and the second derivative is constant.
"""

from fullflow import *


class Tank(Component):
    def __init__(self, name, network, volume, flow):
        self.setup()

    @property
    def dynamics(self):
        return [(self.volume, -self.flow)]


DrainNetwork = Network("State Derivative Example")

area = 0.5                              # m2
coefficient = 0.02                      # m2.5/s

volume = State(1.0, bounds=(0.0, None))  # m3
flow = State(0.02)                      # m3/s
height = volume / area

Tank("Tank", DrainNetwork, volume=volume, flow=flow)
Balance("Outlet", DrainNetwork, variable=flow, function=flow - coefficient * height.sqrt())

velocity = height.derivative
acceleration = velocity.derivative

DrainNetwork.track("Height [m]", height)
DrainNetwork.track("Height Rate [m/s]", velocity)
DrainNetwork.track("Height Acceleration [m/s2]", acceleration)
DrainNetwork.track("Flow Rate of Change [m3/s2]", flow.derivative)

Transient(DrainNetwork).solve(dt=0.5, t_final=10.0, verbose=True)

print(f"Height rate:         {velocity.value:.8f} m/s")
print(f"Expected:            {-coefficient * height.value ** 0.5 / area:.8f} m/s")
print(f"Height acceleration: {acceleration.value:.8f} m/s2")
print(f"Expected:            {coefficient ** 2 / (2 * area ** 2):.8f} m/s2")
