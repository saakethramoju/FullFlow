# Map

A `Map` gives values from a table, such as a pump curve, a discharge coefficient
against valve opening, or the properties of combustion products. It
interpolates between the points of the table at the values of its input States,
which is much faster than the calculation that made the table.

## A Table in Memory

```python
import numpy as np
from fullflow import *
from thermoprop import Fluid

network = Network("Pump")
speed = State(0.75)

pump = Map("Pump Map", network,
           inputs={"speed": speed},
           axes={"speed": [0.0, 0.5, 1.0]},
           outputs={"pressure_rise": [0.0, 2.0e5, 8.0e5]})

SteadyState(network).static_evaluate()
print(pump.pressure_rise.value)   # 500000.0
```

- Each input has an axis of the same name: at least two values, all different.
  They may come in any order, and the outputs are sorted with them.
- Each output becomes a State of the Map, here `pump.pressure_rise`. It gets its
  value when the network is evaluated, as above, or solved. It has a
  `.derivative` like any State.
- With more inputs, an output is an array of shape `(n1, n2, ...)`, in the order
  of `inputs`.

## How It Interpolates

Between two points $x_0$ and $x_1$ of an axis, the value is

```math
y(x)=(1-w)\,y_0+w\,y_1,\qquad w=\frac{x-x_0}{x_1-x_0}.
```

With two inputs this is done along each axis in turn, and so on for more. An axis
given as `{"values": [...], "spacing": "log"}` is interpolated on the logarithm of
its values, which suits a pressure that spans decades. The input stays in its own
units.

An input outside its axis stops the solve with a `MapRangeError`:

```python
speed.value = 1.5
try:
    SteadyState(network).static_evaluate()
except MapRangeError as error:
    print(error)
```

```text
Pump Map: input 'speed'=1.5 is outside the map range [0.0, 1.0]. Set extrapolate=True to allow extrapolation.
```

`extrapolate=True` goes on past the ends along the line of the last two points.
Use it only where you know that the line still holds.

## A Smooth Curve Between the Points

Straight lines leave a corner at every point of the table. A solve with
`adaptive` takes short steps at each corner that it passes. With
`interpolation="smooth"`, the Map draws a curve through the points whose slope
does not jump, and the solve can take longer steps:

```python
line = Network("Pump Line")
flow = State(0.3)
points = np.linspace(0.0, 1.0, 8)

curve = Map("Pump Curve", line,
            inputs={"flow": flow},
            axes={"flow": points},
            outputs={"head": 1.0 - 0.3 * points - 0.7 * points**2},
            interpolation="smooth")

SteadyState(line).static_evaluate()
print(curve.head.value)   # 0.847, as 1 - 0.3 * 0.3 - 0.7 * 0.3**2
```

`Map.from_hdf5`, `Map.from_csv` and `Map.from_function` take
`interpolation="smooth"` too. Without it, a Map draws
straight lines, as before.

- **It never goes past the points on either side.** A table of densities or
  flows that are all above zero stays above zero between its points, and a part
  of the table that is flat stays flat.
- **That has a price where the table turns.** The curve turns at the point of
  the table, and does not rise above it. Elsewhere it is usually much closer to
  the real curve than straight lines, and a parabola that only rises or only
  falls, such as the pump curve above, comes out exactly.
- **With several inputs** it is done along each axis in turn, from the last input
  to the first, and a value stays between the values at the corners of its cell.
  Unlike straight lines, the result can depend on that order. Log spacing
  works as before.
- **Past the ends**, with `extrapolate=True`, it goes on in a straight line with
  the slope it has at the end.

**Do not use it for a table with real corners**, such as a valve that opens at a
set pressure, a flow that chokes, or a value that reaches a limit and stays
there. The curve rounds such a corner off over the cells on either side of it.
Use straight lines there, with a point at the corner.

The curve is Steffen's (Astronomy and Astrophysics 239, 1990, page 443): a cubic
between each two points, with the slope at each point taken from the parabola
through it and the points on either side, and made smaller where it would take
the curve past a point.

## A Table of a Slow Function

A property package that is called at every evaluation often takes most of the
time of a solve. `Map.from_function` makes a table of it in one call. The table
is much faster, and a little less accurate:

```python
def nitrogen(pressure, temperature):
    fluid = Fluid("nitrogen", pressure=pressure, temperature=temperature)
    return {"density": fluid.density, "enthalpy": fluid.enthalpy}


network = Network("Nitrogen Tank")
pressure = State(5.0e6)
temperature = State(250.0)

gas = Map.from_function("Nitrogen", network, nitrogen,
                        inputs={"pressure": pressure, "temperature": temperature},
                        axes={"pressure": np.geomspace(1e5, 2e7, 30), "temperature": np.linspace(200.0, 400.0, 30)},
                        log="pressure")

SteadyState(network).static_evaluate()
print(round(gas.density.value, 2), round(nitrogen(5.0e6, 250.0)["density"], 2))   # 69.86 69.54
```

The first run makes the table, and prints how far it is off between its points:

```text
Nitrogen: made a table of 30 x 30 points. Largest differences found between its points:
    density: 0.59% at pressure=7.322e+06, temperature=203.45
    enthalpy: 0.09% at pressure=7.322e+06, temperature=203.45
```

**Look at these numbers.** If they are too large, use more points or a smaller
range, and stay away from where a liquid boils: a table cannot follow a jump. They
come from up to 100 points between those of the table, so they are a good sign
and not a limit. `gas.differences` has them as fractions of the value. Close to
zero, they are fractions of a thousandth of the largest value in the table.

Later runs do not call the function. The table is kept in `fullflow_cache/maps`,
and is made again as soon as something that decides its numbers changes: the
function, what it uses, its constants, the axes, or the version of a package.
Where FullFlow is a clone or an editable install, any change to its own files
counts as a new version. Several scripts, or the workers of a study, that make
one table at the same time each make it in a file of their own, and one is kept. If
FullFlow cannot see whether something changed, such as an object of a compiled
package that is made outside of the function, it says so and makes the table at
every run. It cannot know of a **file** that the function reads: after a change
to one, delete `fullflow_cache/maps`.

`Map.from_function` takes `constants`, `outputs` and `workers`, as
`generate_map` below does.

## From a CSV File

`Map.from_csv` reads a file with a column for each input and each output, and the
names in its first line:

```python
with open("Pump.csv", "w") as file:
    file.write("speed, flow, head\n"
               "1000, 0.1, 12\n"
               "1000, 0.2, 10\n"
               "2000, 0.1, 48\n"
               "2000, 0.2, 40\n")

network = Network("Pump Curve")
pump = Map.from_csv("Pump", network, "Pump.csv", inputs={"speed": State(1500.0), "flow": State(0.15)})

SteadyState(network).static_evaluate()
print(pump.head.value)   # 27.5
```

The points have to fill a grid, in any order. If one is missing, the message
names it. `outputs` chooses columns, or renames them, as in `from_hdf5`.

## A Map File

`generate_map` calls a function at every point of a grid and writes the table to
an HDF5 file, which a Map reads with `Map.from_hdf5`. This file holds the
atmosphere of two days, each in a group of its own:

```python
import numpy as np
from fullflow import *
from fullflow.plotting import generate_map


def atmosphere(altitude, sea_level_temperature):
    temperature = sea_level_temperature - 0.0065 * altitude
    return {"temperature": temperature, "pressure": 101325.0 * (temperature / sea_level_temperature) ** 5.256}


if __name__ == "__main__":
    for name, sea_level_temperature in [("standard", 288.15), ("hot", 308.15)]:
        generate_map("Atmosphere.h5", group=name, axes={"altitude": np.linspace(0.0, 11000.0, 12)},
                     evaluate=atmosphere, constants={"sea_level_temperature": sea_level_temperature},
                     workers=2)               # two processes; worth it for a slow function

    network = Network("Climb")
    altitude = State(3000.0)
    day = State("standard")
    air = Map.from_hdf5("Air", network, filename="Atmosphere.h5", group=day, inputs={"altitude": altitude})

    SteadyState(network).static_evaluate()
    print(round(air.temperature.value, 2))   # 268.65
    day.value = "hot"                          # the next solve reads this group
    SteadyState(network).static_evaluate()
    print(round(air.temperature.value, 2))   # 288.65
```

| Argument | Meaning |
| --- | --- |
| `axes` | The values of each input. The names are those of the function |
| `evaluate` | The function. It returns a dictionary of outputs |
| `group` | The group of the file that the table goes to |
| `log` | Axes to interpolate on their logarithm |
| `workers` | How many points are worked out at the same time, each in a process of its own |
| `constants` | A dictionary of more arguments that are the same at every point |
| `outputs` | Names to keep, if the function returns more than you need |
| `overwrite` | Make the map again. Without it, a map that is in the file already is finished, not made again |
| `raise_errors` | Stop at the first point that fails. Without it, the point is written down and left empty |
| `compression` | How the file is packed: `"gzip"` unless you say otherwise, or `None` for none |

- **Several workers.** Each one runs your script again to get at the function. So
  put the call, and whatever should run only once, under
  `if __name__ == "__main__":`, and set what the function uses above that line.
  FullFlow compares each worker with your own process first, and stops if it
  gives other numbers. Each worker imports what your script imports before it
  can begin, which can take seconds, so use them where the map takes much longer
  than that.
- **The table does not depend on the number of workers.** If the function solves
  a Network, each point begins from the solution of the point beside it, and
  tables agree within the tolerance of the solve.
- **Stopped halfway.** Run it again: it goes on with the points that are missing.
  When you change the function itself, use `overwrite=True`, since the file
  cannot tell.

`Map.from_hdf5` reads a group of the file. Here `group` is a State that holds
the name, so the Map reads the group that the State names whenever a solve
starts.

- With a plain name, `group="standard"`, the Map reads its group once.
- With a State, the file is read again only when the name has changed since the
  last solve. Only the group in use is held in memory, and reading it takes about
  as long as making the Map did. A group written with `compression=None` is read
  several times faster than one packed with `gzip`.
- Every group must have the Map's inputs and outputs. When the axes have the same
  number of points, nothing is compiled again.
- The State is like any other: `network.restore(...)` puts back the name it had
  at the snapshot, a [study](../../Studies/MONTE_CARLO.md) can draw it, and
  `store` can keep it with each run.
- A name the file does not have, or a group with other inputs or outputs, stops
  the solve with a `MapLoadError`, and the Map keeps the tables it had.
- A whole number names the group written with its digits, so `3` is the group `3`.
- `outputs=[...]` reads only some outputs, and `outputs={"local_name": "dataset_name"}`
  renames them.

The layout of a group, and how to write one yourself, is in
[EXPORTS.md](../../Exports/EXPORTS.md#map-files). `Map.from_hdf5` also reads groups of one or two axes that hold `x` and `y` datasets beside the outputs.

## How Accurate a Map Is

The table decides the accuracy, not the solver: a small residual says nothing
of how far the table is off between its points. Check a map against the
function that made it at points between those of the table, also at the edges
of its range, and solve the model again with a finer table to see what changes.
Choose the table and the time step each by itself.

`examples/general/8map_manual.py`, `examples/general/9map_hdf5.py` and
`examples/transient/26engine_startup.py` are whole scripts.
