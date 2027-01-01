"""
Pottery kiln: a digital controller that is switched off when its work is done.

Physical layout
---------------

        +=============================+
        |  brick                      |
        |   ~~~~~~~~~~~~~~~~~~~~~~~   |  <- heating wires, 0 to 9 kW
        |   .  air and wires     .    |
        |   .     +-------+      .    |        room, 20 C
        |   .     | pots  |      .    |  ---> heat lost through the brick
        |   .     +-------+      .    |
        +=============================+


Model notes
-----------

Three things store heat: the chamber (wires, air and the face of the brick),
the pots, and the brick behind it. Radiation carries the heat from the chamber
to the pots, so they lag behind more when it is cool.

A digital controller reads the chamber every 5 s and sets the power:

    error = schedule - chamber temperature
    power = gain * error + integral of the error, between 0 and 1

The schedule climbs slowly, so that damp clay does not crack, then faster, and
then holds the top temperature. When the pots themselves have been hot enough
for long enough, the firing is over and the kiln cools by itself overnight.

While it cools the controller has nothing to do. `active` switches it off: the
solver then no longer stops every 5 s, and the night takes one step a minute.
The function is still called about once a step, so it gives no power there.
"""

import numpy as np

import fullflow.plotting as fplt

from fullflow import *


# -----------------------------------------------------------------------------
# Run options
# -----------------------------------------------------------------------------

dt = 60.0                 # s
t_final = 30.0 * 3600.0   # s
sample_rate = 0.2         # 1/s, one reading every 5 s
filename = "37pottery_kiln"


# -----------------------------------------------------------------------------
# Constants
# -----------------------------------------------------------------------------

room = 293.15                     # K
stefan_boltzmann = 5.670374e-8    # W/m^2-K^4

largest_power = 9000.0            # W
chamber_capacity = 1.2e4          # J/K, wires, air and the face of the brick
pots_capacity = 1.6e4             # J/K, 16 kg of clay
brick_capacity = 6.0e4            # J/K
pots_radiation = 0.25             # m^2, area times emissivity between chamber and pots
chamber_to_brick = 9.0            # W/K
brick_to_room = 5.0               # W/K

top_temperature = 1220.0 + 273.15     # K
ripe_temperature = 1210.0 + 273.15    # K, what the pots have to reach
ripe_time = 20.0 * 60.0               # s, and for how long

# The firing schedule: hours, and the temperature in C.
schedule_hours = np.array([0.0, 2.0, 7.0, 9.0, 30.0])
schedule_celsius = np.array([20.0, 150.0, 1100.0, 1220.0, 1220.0])

gain = 0.02                       # 1/K
integral_gain = 2.0e-5            # 1/K-s


# -----------------------------------------------------------------------------
# Network
# -----------------------------------------------------------------------------

Studio = Network("Pottery Kiln")

chamber = State(room)
pots = State(room)
brick = State(room)
power = State(0.0)
time_ripe = State(0.0)
firing = State(1.0)


class Kiln(Component):
    """Chamber, pots and brick, and how long the pots have been hot enough."""

    def __init__(self, name, network, chamber, pots, brick, power, time_ripe):
        self.setup()

    @property
    def dynamics(self):
        chamber, pots, brick = self.chamber.value, self.pots.value, self.brick.value
        to_pots = pots_radiation * stefan_boltzmann * (chamber**4 - pots**4)
        to_brick = chamber_to_brick * (chamber - brick)
        to_room = brick_to_room * (brick - room)
        return [
            (self.chamber, (self.power.value * largest_power - to_pots - to_brick) / chamber_capacity),
            (self.pots, to_pots / pots_capacity),
            (self.brick, (to_brick - to_room) / brick_capacity),
            (self.time_ripe, 1.0 if pots >= ripe_temperature else 0.0),
        ]


Kiln("Kiln", Studio, chamber=chamber, pots=pots, brick=brick, power=power, time_ripe=time_ripe)


# -----------------------------------------------------------------------------
# Controller
# -----------------------------------------------------------------------------

def scheduled(t):
    """Temperature the chamber should have."""
    return float(np.interp(t / 3600.0, schedule_hours, schedule_celsius)) + 273.15


def controller(t, chamber, firing, *, dt, memory):
    """Power between 0 and 1. The memory is the integral of the error."""
    if firing == 0.0:
        return 0.0, 0.0
    error = scheduled(t) - chamber
    integral = memory + integral_gain * error * dt
    command = gain * error + integral
    if command > 1.0 or command < 0.0:
        integral = memory         # the power is at its limit: do not wind up
    return min(1.0, max(0.0, command)), integral


Sequence(
    "Kiln Controller",
    Studio,
    target=power,
    function=controller,
    inputs=[chamber, firing],
    sample_rate=sample_rate,
    memory=0.0,
    active=firing,
)

Sequence(
    "Pots Are Ripe",
    Studio,
    target=firing,
    function=lambda t, time_ripe, firing: 0.0 if time_ripe >= ripe_time else firing,
    inputs=[time_ripe, firing],
    event=True,
)


# -----------------------------------------------------------------------------
# Outputs
# -----------------------------------------------------------------------------

Studio.track("Chamber [C]", chamber - 273.15)
Studio.track("Pots [C]", pots - 273.15)
Studio.track("Brick [C]", brick - 273.15)
Studio.track("Power [kW]", power * largest_power / 1000.0)
Studio.track("Firing", firing)


# -----------------------------------------------------------------------------
# Transient solve
# -----------------------------------------------------------------------------

result = Transient(Studio).solve(
    dt=dt,
    t_final=t_final,
    history="tracked",
    filename=filename,
)


# -----------------------------------------------------------------------------
# Results
# -----------------------------------------------------------------------------

time = np.array(result["time"])
hours = time / 3600.0
on = np.array(result["tracked"]["Firing"]["values"]) > 0.5
kilowatts = np.array(result["tracked"]["Power [kW]"]["values"])
pots_celsius = np.array(result["tracked"]["Pots [C]"]["values"])

energy = float(np.sum(0.5 * (kilowatts[1:] + kilowatts[:-1]) * np.diff(hours)))
switched_off = hours[on][-1]
cool = hours[(~on) & (pots_celsius < 100.0)]

print(f"Firing:        {switched_off:.1f} h, {np.count_nonzero(on)} steps")
print(f"Cooling:       {hours[-1] - switched_off:.1f} h, {np.count_nonzero(~on)} steps")
print(f"Hottest pots:  {pots_celsius.max():.0f} C")
print(f"Energy used:   {energy:.0f} kWh")
print(f"Safe to open:  {cool[0]:.1f} h after the start" if cool.size else "Still too hot to open")


# -----------------------------------------------------------------------------
# Plot
# -----------------------------------------------------------------------------

results = fplt.open(filename + ".h5").at("Pottery_Kiln/transient/tracks")

results.plot(
    y=[
        results.trace(y="Chamber [C]", x="time"),
        results.trace(y="Pots [C]", x="time"),
        results.trace(y="Brick [C]", x="time"),
    ],
    y2=results.trace(y="Power [kW]", x="time"),
    xlabel="Time [s]",
    ylabel="Temperature [C]",
    title="Firing a Pottery Kiln",
)
fplt.show()
