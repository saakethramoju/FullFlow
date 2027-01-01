# Plots, Traces and Files

`fullflow.plotting` looks into HDF5 files, draws what is in them, and works with
lines of data such as test data, limits and commands. A file can be one that
FullFlow wrote, or any other that holds plain numbers.

If you used the separate FullPlot package, change `import fullplot as fplt` to
`import fullflow.plotting as fplt`. Every name and argument is the same, and the
figures look the same. Only two errors have other names: `FullPlotError` is
`PlotError`, and `FullPlotMapError` is `FullFlowMapError`.

## A File to Look At

These lines write a file such as a test stand gives: two pressures, a valve, and
the temperature along a wall at 16 places.

```python
import h5py
import numpy as np

import fullflow.plotting as fplt

time = np.linspace(0.0, 10.0, 1001)                 # s
stations = np.linspace(0.0, 0.3, 16)                # m along the wall
opened = time > 2.0
heating = 1.0 - np.exp(-np.maximum(time - 2.0, 0.0))
noise = np.random.default_rng(1).normal(0.0, 2.0, time.size)

with h5py.File("Hotfire.h5", "w") as file:
    file["test/time"] = time
    file["test/stations"] = stations
    file["test/PC_1"] = np.where(opened, 300.0, 15.0) + noise
    file["test/PC_2"] = np.where(opened, 290.0, 15.0)
    file["test/Valve"] = 1.0 * opened
    file["test/wall_temperature"] = 300.0 + 500.0 * np.outer(heating, np.sin(np.pi * stations / 0.3))
    file["test/stand"] = "Stand 2"

run = fplt.open("Hotfire.h5")
run.plot(x="time", y=["PC_1", "PC_2"], y2="Valve", ylabel="Pressure [psia]")
fplt.show()
```

## Looking into a File

```python
run = fplt.open("Hotfire")              # ".h5" can be left out
run.tree()                              # the groups and datasets
run.list()                              # the datasets by their number of dimensions
run.values()                            # the single numbers and texts
pressures = run.read("PC_1")            # one dataset, as an array
```

A name can be a full path (`"/test/PC_1"`), the path from where you are
(`"test/PC_1"`), or the last part alone if only one dataset has that name. If more do,
`AmbiguousDatasetError` lists them. `at()` goes into a group, so that names are
found from there:

```python
test = fplt.open("Hotfire").at("test")
test.plot(x="time", y="PC_1")
```

A run that FullFlow saved has its values under `<network>/transient`, as
[EXPORTS.md](../Exports/EXPORTS.md) shows, so `at("Pipe/transient")` is where to
start for a network called `Pipe`.

From a terminal, `python -m fullflow.plotting Hotfire.h5` prints the tree, and
`--list`, `--root` and `--max-depth` choose what.

## Lines

`plot()` draws one or more datasets or traces on the left axis (`y`) and on the
right one (`y2`).

| Argument | Meaning |
| --- | --- |
| `labels`, `y2labels` | Names in the legend |
| `xlabel`, `ylabel`, `y2label`, `title` | Texts |
| `xscale`, `yscale`, `y2scale` | `"linear"` or `"log"` |
| `xlim`, `ylim`, `y2lim` | What is shown. The data stay as they are |
| `theme` | `"dark"` or `"light"` |
| `save`, `dpi` | Write the figure to a file: PNG, SVG, PDF and others |
| `show` | Open a window now. `fplt.show()` opens all of them at once |

It returns the Matplotlib figure and axes, so you can change anything afterwards.

A dataset with more dimensions needs to know which one the line follows (`axis`)
and where to stay on the others (`slice`, by index). The temperature along the
wall at the 500th sample:

```python
test.plot(x="stations", y="wall_temperature", axis=1, slice={0: 500})
```

FullFlow's own histories say which dimension is time, so for them `axis` can be
left out.

## Maps and Surfaces

```python
run.map(z="wall_temperature", x="time", y="stations", zlabel="Temperature [K]")
run.surface(z="wall_temperature", x="time", y="stations")
run.map(z=["PC_1", "PC_2", "Valve"], x="time")       # several lines, one above the other
```

If it is not clear which dimension of `z` belongs to `x`, give
`orientation="xy"` for data that are indexed `[x, y]`, or `"yx"`.

## Traces

A `Trace` is one line of data with a name. A [`Sensor`](../System/Components/SENSOR.md)
takes one as test data or as a limit, and a [`Sequence`](../System/Components/SEQUENCE.md)
as a command.

```python
time = run.time("time")
pressure = run.trace("PC_1", x=time, name="Chamber Pressure")

made = fplt.Trace.from_arrays("Made", x=[0, 1, 2], y=[5, 6, 7])
limit = fplt.Trace.constant("Redline", x=time, y=400.0, role="redline")
valve = fplt.Trace.from_points("Valve", [(0, 0), (2, 0), (2.1, 1)], mode="previous", role="command")
reference = fplt.Trace.from_function("Reference", x=time, function=lambda t: 300 + 5 * np.sin(t))

fplt.plot([pressure, limit])
```

`role` says how a trace is drawn: `"data"`, `"redline"`, `"blueline"`,
`"yellowline"`, `"greenline"` or `"command"`.

**Time.** Traces that share a `TimeAxis` move together:

```python
time.zero_at(2.0)                               # 2 s of the test is now 0
time.align(data_time=2.0, model_time=0.5)       # 2 s of the test is 0.5 s of the model
time.window(0.0, 6.5)                           # only this part, for every trace on it
time.clear_window()
```

`pressure.window(0.0, 3.0)` gives a new trace that is a gap outside of that
part, and leaves the other traces alone.

**Gaps.** A value that is not a number is kept, and drawn as a gap.
`trace.omit_missing()` takes such values out.

**Filters.** Each gives a new trace.

```python
smooth = pressure.filter("moving_average", window=0.05)  # seconds, or a whole number of samples
pressure.filter("median", window=5)
pressure.filter("savgol", window=0.05, order=2)
pressure.filter("lowpass", cutoff=50.0)                  # Hz
```

**Arithmetic.** `+ - * /` work with numbers and with other traces, which are
first brought to the times of the trace on the left. `scale`, `offset`,
`derivative`, `resample` and `renamed` give a new trace.

**One value.** `pressure(4.0)` is the last sample at or before 4 s. It takes two
arguments:

| Argument | Choices |
| --- | --- |
| `method` | `"previous"`, `"linear"`, `"nearest"` |
| `bounds` | Outside of the data: `"nan"`, `"clamp"` to the end, or `"raise"` an error |

**Keep them.** `fplt.write_traces` writes traces to a file, each in a group of
its own with `x` and `y`, and `trace` reads one back:

```python
fplt.write_traces("Processed.h5", [smooth, limit])
again = fplt.open("Processed").at("traces/Chamber_Pressure").trace("y", x="x", name="Chamber Pressure")
```

## Linearizations

`bode` draws the gain in dB and the phase of a
[linearization](../Solvers/LINEARIZATION.md), over the frequency in Hz. Here the
flow in a pipe answers to the pressure of its tank:

```python
from fullflow import *

import numpy as np

import fullflow.plotting as fplt

network = Network("Pipe")
tank_pressure = State(3.0e5)                    # Pa
pipe = DarcyWeisbach(
    "Pipe", network,
    mass_flow=0.0, upstream_pressure=tank_pressure, downstream_pressure=1.0e5,
    length=5.0, hydraulic_diameter=0.0127, cross_sectional_area=1.27e-4,
    density=1000.0, friction_factor=0.02,
)
transient = Transient(network)
transient.solve(dt=0.01, t_final=2.0)

result = transient.linearize(inputs=[tank_pressure], outputs=[pipe.mass_flow])
fplt.bode(result)
fplt.bode(result, np.geomspace(0.01, 100.0, 300), outputs="Pipe.mass_flow", save="Bode.png")
```

Without frequencies, `bode` goes from a tenth of the slowest mode to ten times
the fastest. The gain is in units of the output for each unit of the input.

A linearization that was saved is read back with `fplt.open(...).linearization(...)`, and `bode` draws it as it draws a new one: see [LINEARIZATION.md](../Solvers/LINEARIZATION.md#files).

## Studies and Map Files

A [Monte Carlo study](../Studies/MONTE_CARLO.md) is read with
`fplt.open("Study.h5").study()`, which has five plots of its own.
`fplt.generate_map` makes a table that a [`Map`](../System/Components/MAP.md)
reads.
