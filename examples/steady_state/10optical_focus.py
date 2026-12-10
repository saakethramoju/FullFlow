"""
Steady-State Derivatives: Camera Focus
=====================================

A camera focuses on an object moving toward its lens at a constant speed.
The thin-lens equation determines the required image distance:

    1 / focal_length = 1 / object_distance + 1 / image_distance

The steady-state solver finds the focus position at the current instant.
Derivatives of that algebraic solution give the required lens-relative image
plane velocity and acceleration without marching the solution in time.
"""

from fullflow import *


# -----------------------------------------------------------------------------
# Run options
# -----------------------------------------------------------------------------

filename = '10optical_focus'


# -----------------------------------------------------------------------------
# Network and optical geometry
# -----------------------------------------------------------------------------

Camera = Network("Camera Focus")

focal_length = State(0.050)             # m
initial_object_distance = State(0.50)   # m
approach_speed = State(0.10)             # m/s

object_distance = initial_object_distance - approach_speed * Camera.time
image_distance = State(0.060, bounds=(0.050, None))

Balance(
    "Thin Lens",
    Camera,
    variable=image_distance,
    function=1.0 / focal_length - 1.0 / object_distance - 1.0 / image_distance,
)


# -----------------------------------------------------------------------------
# Outputs
# -----------------------------------------------------------------------------

focus_velocity = image_distance.derivative
focus_acceleration = focus_velocity.derivative

Camera.track("Object Distance [m]", object_distance)
Camera.track("Image Distance [m]", image_distance)
Camera.track("Focus Velocity [m/s]", focus_velocity)
Camera.track("Focus Acceleration [m/s2]", focus_acceleration)


# -----------------------------------------------------------------------------
# Steady-state solve
# -----------------------------------------------------------------------------

SteadyState(Camera).solve(
    verbose=True,
    filename=filename,
    statistics=True
)