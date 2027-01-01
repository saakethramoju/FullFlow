"""
Cooling coffee: fitting a model to thermometer readings, then asking it something new.

Physical layout
---------------

          steam
        ~  ~  ~  ~
       |          |
       |  coffee  | -->  heat through the cup, and from the surface to the air
       |__________|


Model notes
-----------

An open cup loses heat in two ways:

    conduction and air:  loss_coefficient * (T - room)
    evaporation:         steam_coefficient * (p_sat(T) - humidity * p_sat(room))

The vapor pressure p_sat grows steeply with temperature, so evaporation matters
most while the coffee is hot. That is what lets one cooling curve tell the two
apart: a single coefficient cannot bend the curve in the same way.

`Calibration` chooses both coefficients so that the model agrees with the
readings of a thermometer, and says how well each is known.

The readings below were made with this model, with a loss coefficient of
0.35 W/K and a steam coefficient of 6.5e-4 W/Pa, and then given errors of about
0.3 C. So the fit can be checked against the right answer.

A lid stops the evaporation. Once the model is fitted, it can say how much
longer the coffee stays hot with one.
"""

import math

import numpy as np

import fullflow.plotting as fplt

from fullflow import *


# -----------------------------------------------------------------------------
# Run options
# -----------------------------------------------------------------------------

dt = 10.0                 # s
t_final = 3600.0          # s
filename = "38coffee_cooling"


# -----------------------------------------------------------------------------
# Constants
# -----------------------------------------------------------------------------

room = 21.0               # C
humidity = 0.45
first_temperature = 88.0  # C
too_cold = 55.0           # C
heat_capacity = 1250.0    # J/K, 250 g of coffee and the cup


# -----------------------------------------------------------------------------
# Thermometer readings
# -----------------------------------------------------------------------------

minutes = np.arange(0.0, 61.0, 4.0)
readings = np.array([     # C
    87.9, 77.5, 69.4, 63.1, 57.8, 53.8, 50.5, 47.2,
    44.6, 41.9, 39.8, 37.9, 35.6, 34.8, 33.3, 32.1,
])


# -----------------------------------------------------------------------------
# Network
# -----------------------------------------------------------------------------

Kitchen = Network("Cooling Coffee")

temperature = State(first_temperature)
loss_coefficient = State(0.6)       # W/K, a first guess
steam_coefficient = State(3.0e-4)   # W/Pa, a first guess


def vapor_pressure(celsius):
    """Vapor pressure of water in Pa, by the Magnus formula."""
    return 610.94 * math.exp(17.625 * celsius / (celsius + 243.04))


class Cup(Component):
    """An open cup that loses heat to the room and by evaporation."""

    def __init__(
        self,
        name,
        network,
        temperature,
        loss_coefficient,
        steam_coefficient,
        air_loss=None,
        steam_loss=None,
    ):
        self.setup()

    def evaluate_states(self):
        T = self.temperature.value
        self.air_loss.value = self.loss_coefficient.value * (T - room)
        self.steam_loss.value = self.steam_coefficient.value * (
            vapor_pressure(T) - humidity * vapor_pressure(room)
        )

    @property
    def dynamics(self):
        return [(self.temperature, -(self.air_loss + self.steam_loss) / heat_capacity)]


Coffee = Cup(
    "Cup",
    Kitchen,
    temperature=temperature,
    loss_coefficient=loss_coefficient,
    steam_coefficient=steam_coefficient,
)

Thermometer = Sensor(
    "Thermometer",
    Kitchen,
    reading=temperature,
    data=fplt.Trace.from_arrays("Readings", 60.0 * minutes, readings, uncertainty=0.3),
)


# -----------------------------------------------------------------------------
# Outputs
# -----------------------------------------------------------------------------

Kitchen.track("Coffee [C]", temperature)
Kitchen.track("Lost to the Air [W]", Coffee.air_loss)
Kitchen.track("Lost as Steam [W]", Coffee.steam_loss)


# -----------------------------------------------------------------------------
# Calibration
# -----------------------------------------------------------------------------

start = Kitchen.snapshot()
solver = Transient(Kitchen)


def cool(**options):
    return solver.solve(dt=dt, t_final=t_final, **options)


fit = Calibration(
    Kitchen,
    adjust={
        "Loss Coefficient [W/K]": (loss_coefficient, 0.05, 2.0),
        "Steam Coefficient [W/Pa]": (steam_coefficient, 0.0, 5.0e-3),
    },
    match=[Thermometer],
    run=cool,
)
print(fit)


# -----------------------------------------------------------------------------
# The fitted cup, then the same cup with a lid
# -----------------------------------------------------------------------------

fitted = loss_coefficient.value, steam_coefficient.value


def minutes_hot(result):
    """How long the coffee stays above the temperature where it is too cold."""
    celsius = np.array(result["tracked"]["Coffee [C]"]["values"])
    return float(np.interp(-too_cold, -celsius, result["time"])) / 60.0


Kitchen.restore(start)
loss_coefficient.value, steam_coefficient.value = fitted
open_cup = cool(filename=filename, group="open_cup")

Kitchen.restore(start)
loss_coefficient.value, steam_coefficient.value = fitted[0], 0.0
with_lid = cool(filename=filename, group="with_lid")

print(f"\nAbove {too_cold:.0f} C for {minutes_hot(open_cup):.0f} min open, and {minutes_hot(with_lid):.0f} min with a lid")


# -----------------------------------------------------------------------------
# Plot
# -----------------------------------------------------------------------------

file = fplt.open(filename + ".h5")
opened = file.at("Cooling_Coffee/open_cup/transient/tracks")
lid = file.at("Cooling_Coffee/with_lid/transient/tracks")

opened.plot(
    y=[
        opened.trace(y="Coffee [C]", x="time", name="Fitted model"),
        lid.trace(y="Coffee [C]", x="time", name="With a lid"),
        fplt.Trace.from_arrays("Thermometer", 60.0 * minutes, readings),
    ],
    xlabel="Time [s]",
    ylabel="Temperature [C]",
    title="Cooling Coffee",
)
fplt.show()
