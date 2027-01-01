"""
Wind turbine and battery: a machine that is known only by the table of its maker.

Physical layout
---------------

       \\ | /
      -- o --  turbine ---> power ---+----> farm house
       / | \\                         |
         |                           +<---> battery, 20 kWh
         |                           |
      wind, air density              +<---- grid, when the battery is empty


Model notes
-----------

The maker of a turbine gives its power as a table over the wind speed and the
air density. `Map.from_csv` reads such a table from a file that any spreadsheet
can write, `maps/42wind_turbine.csv`. It has a column for each input and each
output, and their names in the first line:

    wind_speed, air_density, power
    3, 1.10, 50
    4, 1.10, 190
    ...

Between its points the Map draws straight lines. The turbine in this table
starts at a wind of 3 m/s, gives 5 kW from 10 m/s on, and stops above 25 m/s to
protect itself.

The battery takes what the house does not use, and gives what is missing:

    d(stored energy)/dt = turbine power - demand

A full battery takes no more and the rest is wasted. An empty one gives no more
and the grid helps out. Both set in little by little over the last 1 % of the
battery, as a charger does it. A limit that is either on or off would switch to
and fro at every step there. Energy in must equal energy out, which the last
line checks.
"""

from pathlib import Path

import fullflow.plotting as fplt

from fullflow import *


# -----------------------------------------------------------------------------
# Run options
# -----------------------------------------------------------------------------

dt = 60.0                 # s
t_final = 72.0 * 3600.0   # s, three days
map_filename = "maps/42wind_turbine.csv"
filename = "42wind_turbine"

map_filename = str(Path(__file__).resolve().parents[1] / map_filename)


# -----------------------------------------------------------------------------
# Constants
# -----------------------------------------------------------------------------

hour = 3600.0                     # s
kWh = 3.6e6                       # J
battery_size = 20.0 * kWh
first_charge = 8.0 * kWh
margin = 0.01                     # the battery stops little by little over its last 1 %
winter_air = 1.28                 # kg/m^3

# The weather: a breeze, a calm day, then a storm that is too strong for the turbine.
wind_hours = [0.0, 6.0, 14.0, 20.0, 30.0, 42.0, 48.0, 54.0, 57.0, 60.0, 66.0, 72.0]
wind_speeds = [5.0, 7.5, 9.0, 4.0, 2.5, 3.0, 8.0, 18.0, 29.0, 27.0, 12.0, 6.0]   # m/s

# What the house uses, which is the same each day.
demand_hours = [0.0, 6.0, 7.5, 9.0, 17.0, 19.0, 22.0, 24.0]
demand_watts = [400.0, 400.0, 2500.0, 700.0, 800.0, 3500.0, 1500.0, 400.0]


# -----------------------------------------------------------------------------
# Network
# -----------------------------------------------------------------------------

Farm = Network("Wind Turbine")

wind = State(wind_speeds[0])
demand = State(demand_watts[0])

Sequence(
    "Weather",
    Farm,
    target=wind,
    times=[hour * t for t in wind_hours],
    values=wind_speeds,
)

Sequence(
    "House",
    Farm,
    target=demand,
    times=[hour * (24.0 * day + t) for day in range(3) for t in demand_hours[:-1]] + [t_final],
    values=demand_watts[:-1] * 3 + [demand_watts[-1]],
)

Turbine = Map.from_csv(
    "Turbine",
    Farm,
    map_filename,
    inputs={"wind_speed": wind, "air_density": State(winter_air)},
)


class Battery(Component):
    """A battery between a source and a demand, with the grid behind it."""

    def __init__(
        self,
        name,
        network,
        stored,
        source,
        demand,
        made,
        used,
        from_grid,
        wasted,
        grid_power=None,
        wasted_power=None,
    ):
        self.setup()

    def evaluate_states(self):
        surplus = self.source.value - self.demand.value
        charge = self.stored.value / battery_size
        nearly_full = min(1.0, max(0.0, (charge - 1.0 + margin) / margin))
        nearly_flat = min(1.0, max(0.0, (margin - charge) / margin))
        self.wasted_power.value = nearly_full * max(0.0, surplus)
        self.grid_power.value = nearly_flat * max(0.0, -surplus)

    @property
    def dynamics(self):
        source, demand = self.source.value, self.demand.value
        grid, wasted = self.grid_power.value, self.wasted_power.value
        return [
            (self.stored, source + grid - demand - wasted),
            (self.made, source),
            (self.used, demand),
            (self.from_grid, grid),
            (self.wasted, wasted),
        ]


Storage = Battery(
    "Battery",
    Farm,
    stored=State(first_charge),
    source=Turbine.power,
    demand=demand,
    made=State(0.0),
    used=State(0.0),
    from_grid=State(0.0),
    wasted=State(0.0),
)


# -----------------------------------------------------------------------------
# Outputs
# -----------------------------------------------------------------------------

Farm.track("Wind [m/s]", wind)
Farm.track("Turbine [kW]", Turbine.power / 1000.0)
Farm.track("House [kW]", demand / 1000.0)
Farm.track("Grid [kW]", Storage.grid_power / 1000.0)
Farm.track("Battery [kWh]", Storage.stored / kWh)


# -----------------------------------------------------------------------------
# Transient solve
# -----------------------------------------------------------------------------

Transient(Farm).solve(
    dt=dt,
    t_final=t_final,
    filename=filename,
)

made, used = Storage.made.value, Storage.used.value
from_grid, wasted = Storage.from_grid.value, Storage.wasted.value
change = Storage.stored.value - first_charge

print(f"Turbine made:    {made / kWh:6.1f} kWh")
print(f"House used:      {used / kWh:6.1f} kWh")
print(f"Grid gave:       {from_grid / kWh:6.1f} kWh")
print(f"Wasted:          {wasted / kWh:6.1f} kWh")
print(f"Out of balance:  {abs(made + from_grid - used - wasted - change) / kWh:.1e} kWh")


# -----------------------------------------------------------------------------
# Plot
# -----------------------------------------------------------------------------

results = fplt.open(filename + ".h5").at("Wind_Turbine/transient/tracks")

results.plot(
    y=[
        results.trace(y="Turbine [kW]", x="time"),
        results.trace(y="House [kW]", x="time"),
        results.trace(y="Grid [kW]", x="time"),
    ],
    y2=[
        results.trace(y="Battery [kWh]", x="time"),
        results.trace(y="Wind [m/s]", x="time"),
    ],
    xlabel="Time [s]",
    title="Three Days of a Farm with a Wind Turbine",
)
fplt.show()
