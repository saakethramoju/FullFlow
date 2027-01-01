# Result Files

FullFlow writes its results to HDF5 files. One HDF5 file holds many named arrays,
in groups, as folders hold files. It can keep a whole run, many runs, or a table
for a `Map`.

To look into a file and draw it, see [PLOTTING.md](../plotting/PLOTTING.md).
Any other HDF5 reader, such as `h5py`, works too.

## Save a Solve

Give a solve a `filename`. FullFlow adds `.h5` when it is left out. The solve
returns the same results with a file as without one.

```python
from fullflow import *

network = Network("Pipe")
tank_pressure = State(3.0e5)                    # Pa
pipe = DarcyWeisbach(
    "Pipe", network,
    mass_flow=0.0,                              # kg/s: the water starts at rest
    upstream_pressure=tank_pressure,
    downstream_pressure=1.0e5,                  # Pa
    length=5.0, hydraulic_diameter=0.0127, cross_sectional_area=1.27e-4,
    density=1000.0, friction_factor=0.02,
)
network.track("Flow", pipe.mass_flow)

transient = Transient(network)
transient.solve(dt=0.01, t_final=2.0, filename="pipe")
```

The file `pipe.h5` holds this:

```text
/Pipe                                     the network, by its name
    /transient                            or /steady_state
        /time
        /components/<component>/<attribute>
        /tracks/<track>
        /sensors/<sensor>                 what each Sensor saw, and when
        /events                           the limits of each Sensor that were met, and when
        /final/...                        the components, tracks and sensors at the end of the run
        /diagnostics                      how each step or solve went
        /metadata/key, /metadata/value    the kind of solve, its history, and the solver's counts
```

Each value of each component is kept at every saved time, as an array with
time first. A value that is an array, such as a `StateArray` of 40 cells, gives
an array of shape `(times, 40)`. A State that holds more than 16 numbers, such
as the positions or the profile along a rod, is kept only in `final`, at the
end of the run, unless it is tracked: `network.track("Profile", rod.profile)`
keeps it under `tracks` at every saved time. The `kept_at_the_end` attribute of
the component's group names those left out. A name keeps the form HDF5 allows: a space or a
slash becomes `_`, and the `name` attribute of the dataset holds it as it was
written. Each component's group holds the run's `time` too; a value of the
component called `time` is kept beside it as `time_(attribute)`.

The `history` of a solve says how much is kept, in the file as in the result: see [TRANSIENT_SOLVER.md](../Solvers/TRANSIENT_SOLVER.md#results).

With `"minimal"`, the run's group holds only the groups that `store` gives, with
one dataset for each name. How the solve went (`success`, `stop_reason`,
`final_time` and the counts of steps) is kept as attributes of the run's group.
So thousands of runs fit in one file.

## Many Runs in One File

`group` keeps each run apart:

```python
for pressure in (2.0e5, 4.0e5):
    tank_pressure.value = pressure
    pipe.mass_flow.value = 0.0
    transient.solve(dt=0.01, t_final=network.time.value + 2.0,
                    filename="cases", group=f"tank_{pressure / 1e5:.0f}_bar")
```

The runs are at `/Pipe/tank_2_bar/transient` and `/Pipe/tank_4_bar/transient`.
A group may have parts, such as `"campaign_1/run_7"`. It may not begin with
`steady_state`, `transient` or `linearization`.

Saving a run again replaces only that group of that solver. Other groups, other
networks and maps in the file stay as they are.

`transient.save(filename)` writes the last solve again, to another file or with
`group=...` to another group. `network.save(filename)` writes the values the
network holds now, without a solve, as a steady point. Save a run before you
change or restore the network.

Several processes can save to one file at the same time. Each write waits
until no other process writes to the file. A write also waits up to 10 seconds
for another program that has the file open, such as a plot of it.

## Start from a Saved Run

`network.load` fills the States of a network from a file, and returns how many
it filled. Build the network as before, and load the end of a run:

```python
count = network.load("pipe.h5")
print(count, "States loaded")
```

```text
10 States loaded
```

Then solve on. A transient takes up where the run ended: give it the time you
want to reach. To start at another saved time, give `time`:

```python
network.load("pipe.h5", time=0.5)
transient.solve(dt=0.01, t_final=1.0)
```

A steady point that was saved is a good first guess for the next steady solve,
and a start for a transient.

- FullFlow matches components, balances and their values by name, and tracks by
  their names. Each State is filled once, also those in a `StateArray`. A State
  that is an expression is left alone, and so is one that the file does not hold.
- A transient run also sets the clock. Choose a time that the run kept. Where a
  value jumps, or a switch falls on a time that is kept, the run keeps two points at that
  time, and the one after is loaded.
- A full history can start at any saved time. A tracked history gives every value
  at the end, and only the tracks before it. A minimal history gives what it
  saved at the end, under the names of the tracks. A largest or smallest value is
  not a starting value.
- The end of a transient run also holds what its Sensors and Sequences had done:
  which conditions a Sensor had crossed, which commands were on, the clock and
  the `memory` of a sampled Sequence, and an abort that was due. A new network
  that loads the end goes on as the one that saved it would: a valve that a
  Sensor closed stays closed. From an earlier time, the next solve starts a new
  run from the loaded values. So it does where the network has other Sensors or
  Sequences, and a warning says so. A file of an older version loads as before.
- The file holds the values of States. What a component keeps in its own
  attributes, a `memory` that is an object of your own, and objects from other
  packages are not in it. A number cannot give back a text State such as `"002"`.
- Use the same `dt` to go on with a run. The numbers then agree within the
  tolerance of the solver, not to the last digit.

Where a file holds several runs, name the one you want:

```python
network.load(HDF5Target("cases.h5", "tank_4_bar/transient"))
```

Without a name, FullFlow takes `transient`, and else `steady_state`, of the
network with the same name, or the only run in the file.

## Linearizations

`result.save(filename)` keeps a linearization at
`/<network>/linearization/<solver>/`, with `points/<index>/` for several times.
[LINEARIZATION.md](../Solvers/LINEARIZATION.md#files) says what it holds, and
how to read it back.

## Map Files

A `Map` can read its table from an HDF5 file. FullFlow makes such files with
`generate_map` and `Map.from_function`, and you can write one with any HDF5
writer. A table is a group with this layout:

```text
/<map group>
    attrs: axis_order = '["pressure", "temperature"]'     the order of the inputs
    /axes/pressure                                         one dimension, increasing
    /axes/temperature
    /outputs/density                                       shape (pressure, temperature)
    /outputs/enthalpy
```

Each axis is one-dimensional, and its values grow. Each output has one dimension
for each axis, in the same order. An axis with the attribute `spacing="log"` is
interpolated in the logarithm of its values. Other attributes, such as `units`,
are kept for you and not read.

A table of an ideal gas, written with `h5py`:

```python
import json

import h5py
import numpy as np

pressure = np.linspace(1.0e5, 5.0e5, 5)
temperature = np.linspace(250.0, 500.0, 6)
p, t = np.meshgrid(pressure, temperature, indexing="ij")

with h5py.File("property_map.h5", "w") as file:
    group = file.create_group("ideal_gas")
    group.attrs["axis_order"] = json.dumps(["pressure", "temperature"])
    group.create_dataset("axes/pressure", data=pressure)
    group.create_dataset("axes/temperature", data=temperature)
    group.create_dataset("outputs/density", data=p / (287.0 * t))
    group.create_dataset("outputs/enthalpy", data=1005.0 * t)
```

[MAP.md](../System/Components/MAP.md) shows how a `Map` reads it.
