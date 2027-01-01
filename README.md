# FullFlow

[![PyPI version](https://img.shields.io/pypi/v/fullflow)](https://pypi.org/project/fullflow/)
[![Python](https://img.shields.io/pypi/pyversions/fullflow)](https://pypi.org/project/fullflow/)
[![Downloads](https://img.shields.io/pypi/dm/fullflow)](https://pypi.org/project/fullflow/)
[![License](https://img.shields.io/github/license/saakethramoju/FullFlow)](https://github.com/saakethramoju/FullFlow)
[![Build](https://github.com/saakethramoju/FullFlow/actions/workflows/check.yml/badge.svg)](https://github.com/saakethramoju/FullFlow/actions)

FullFlow solves networks of components in Python: feed systems, tanks, valves,
pipes, pumps, turbines, thrust chambers, heat exchangers, cooling circuits,
controllers and test stands. You build a model from components that share
values, and FullFlow solves it at steady state or in time, and linearizes it.

It is not a CFD solver.

## Installation

```sh
pip3 install fullflow
```

FullFlow runs on Python 3.11 to 3.14, on Windows, Linux and macOS. For a new
project, choose Python 3.14. Pip installs what it needs:

| Package | Used for |
| --- | --- |
| `numpy>=1.26` | Arrays and math |
| `scipy>=1.11` | Solving equations, derivatives and interpolation |
| `rich>=13.7` | Messages in the terminal |
| `h5py>=3.10` | Result files |
| `matplotlib>=3.8` | Plots, loaded only when something is drawn |
| `llvmlite` | Compiled code, which makes solves faster |

`llvmlite` is installed where it has wheels: Windows x64, Linux x64 and ARM64,
and Apple silicon on Python 3.11 to 3.14, Windows ARM64 on 3.12 to 3.14, and
Intel Macs on 3.11 to 3.13. Elsewhere, such as an Intel Mac with Python 3.14,
FullFlow solves the same models without it, with the same numbers, and a long
solve can take up to about an eighth longer. Where pip installs FullFlow without
its compiled part, such as from the source package, everything runs in Python,
more slowly.

For fluid properties, `pip3 install "fullflow[thermo]"` adds ThermoProp.
`fullflow[examples]` adds it too. You can use any other property package
through a [`Lookup`](https://github.com/saakethramoju/FullFlow/blob/main/src/fullflow/System/Components/LOOKUP.md).

## A Steady Model

Water flows from a tank at 5 bar through a pipe, and splits between two
orifices to the air. The solver finds the flow in the pipe and the pressure where
it splits:

```python
from fullflow import *

network = Network("Split Feed")

tank_pressure = State(5.0e5)                          # Pa
node_pressure = State(3.0e5, bounds=(1.0e5, 5.0e5))   # Pa, a first guess: the solver finds it
air_pressure = State(1.0e5)                           # Pa
flow = State(0.5)                                     # kg/s, a first guess: the solver finds it

pipe = DarcyWeisbach(
    "Feed Line", network,
    mass_flow=flow, upstream_pressure=tank_pressure, downstream_pressure=node_pressure,
    length=5.0, hydraulic_diameter=0.0127, cross_sectional_area=1.27e-4,
    density=1000.0, friction_factor=0.02,
)
small = DischargeCoefficient(
    "Small Orifice", network,
    upstream_pressure=node_pressure, downstream_pressure=air_pressure,
    density=1000.0, discharge_coefficient=0.6, cross_sectional_area=2.0e-5,
)
large = DischargeCoefficient(
    "Large Orifice", network,
    upstream_pressure=node_pressure, downstream_pressure=air_pressure,
    density=1000.0, discharge_coefficient=0.6, cross_sectional_area=4.0e-5,
)
Balance("Node", network, variable=node_pressure, function=flow - small.mass_flow - large.mass_flow)

SteadyState(network).solve()
print(f"Feed line:     {flow.value:.3f} kg/s")
print(f"Small orifice: {small.mass_flow.value:.3f} kg/s")
print(f"Large orifice: {large.mass_flow.value:.3f} kg/s")
print(f"Node:          {node_pressure.value / 1e5:.3f} bar")
```

```text
Feed line:     0.797 kg/s
Small orifice: 0.266 kg/s
Large orifice: 0.531 kg/s
Node:          3.450 bar
```

Each value is a `State`. The components share them: the pipe and both orifices
read `node_pressure`. A `Balance` adds one equation, here that what flows into
the node flows out, and names the State that the solver changes to meet it.

## A Transient Model

An open tank drains through a hole in its bottom. The tank is a component of
your own: it says how fast its level falls. The pressure at the bottom follows
the level, and the hole is a built-in orifice:

```python
from fullflow import *


class Tank(Component):
    """An open tank of liquid: its level falls with what flows out."""

    def __init__(self, name, network, level, area, density, outflow):
        self.level_rate = 0.0
        self.setup()

    def evaluate_states(self):
        self.level_rate = -self.outflow.value / (self.density.value * self.area.value)

    @property
    def dynamics(self):
        return [(self.level, self.level_rate)]


network = Network("Draining Tank")

level = State(2.0)                                         # m
air_pressure = State(1.0e5)                                # Pa
bottom_pressure = air_pressure + 1000.0 * 9.81 * level     # Pa: follows the level

drain = DischargeCoefficient(
    "Drain", network,
    upstream_pressure=bottom_pressure, downstream_pressure=air_pressure,
    density=1000.0, discharge_coefficient=0.6, cross_sectional_area=1.0e-3,
)
Tank("Tank", network, level=level, area=1.0, density=1000.0, outflow=drain.mass_flow)
network.track("Level [m]", level)

result = Transient(network).solve(dt=1.0, t_final=600.0)
levels = result["tracked"]["Level [m]"]["values"]
for t in [0, 200, 400, 600]:
    print(f"t = {t:3d} s: {levels[t]:.3f} m")
```

```text
t =   0 s: 2.000 m
t = 200 s: 1.319 m
t = 400 s: 0.780 m
t = 600 s: 0.381 m
```

The exact answer, from Torricelli's law, is 1.319, 0.779 and 0.381 m. The
constructor names the inputs, and `self.setup()` turns each one into a `State`.
`evaluate_states()` works out the rate, and `dynamics` gives the State with its
rate, which `Transient` integrates.

## Guides

Each guide shows its subject with examples that run as they are printed. An
example that does not begin with its imports goes on from the one above it.

| Guide | What it covers |
| --- | --- |
| [States, networks and balances](https://github.com/saakethramoju/FullFlow/blob/main/src/fullflow/System/SYSTEM.md) | `State`, values that follow other values, bounds, rates, arrays, `Network`, `Balance` |
| [Writing a component](https://github.com/saakethramoju/FullFlow/blob/main/src/fullflow/System/CUSTOM_COMPONENTS.md) | Inputs and outputs, `evaluate_states()`, `balances`, `dynamics`, `constraints`, warnings, what a result keeps, finding a fault |
| [The components of FullFlow](https://github.com/saakethramoju/FullFlow/blob/main/src/fullflow/System/Components/COMPONENTS.md) | Every built-in component, a liquid that flashes, and units |
| [Steady-state solver](https://github.com/saakethramoju/FullFlow/blob/main/src/fullflow/Solvers/STEADY_STATE_SOLVER.md) | `SteadyState`, how equations are solved, arguments, results, sweeps in time, when a solve fails, `network.check()` |
| [Transient solver](https://github.com/saakethramoju/FullFlow/blob/main/src/fullflow/Solvers/TRANSIENT_SOLVER.md) | `Transient`, steps, `adaptive`, `initialize()`, events, results, running again, compiled code, where the time went |
| [Linearization](https://github.com/saakethramoju/FullFlow/blob/main/src/fullflow/Solvers/LINEARIZATION.md) | `linearize()`, state-space matrices, modes, responses |
| [Lookup](https://github.com/saakethramoju/FullFlow/blob/main/src/fullflow/System/Components/LOOKUP.md) | Functions and classes of other packages, such as fluid properties |
| [Map](https://github.com/saakethramoju/FullFlow/blob/main/src/fullflow/System/Components/MAP.md) | Tables, straight or smooth interpolation, maps of slow functions, CSV and map files |
| [Sensor](https://github.com/saakethramoju/FullFlow/blob/main/src/fullflow/System/Components/SENSOR.md) | Measurements, limits that end a run, holding a value to test data |
| [Sequence](https://github.com/saakethramoju/FullFlow/blob/main/src/fullflow/System/Components/SEQUENCE.md) | Commands in time, for one State or a `StateArray`, controllers, sampled functions, aborts, values that jump |
| [Plots, traces and files](https://github.com/saakethramoju/FullFlow/blob/main/src/fullflow/plotting/PLOTTING.md) | `fullflow.plotting`, reading result files, Bode plots |
| [Result files](https://github.com/saakethramoju/FullFlow/blob/main/src/fullflow/Exports/EXPORTS.md) | What an HDF5 file of FullFlow holds, and starting from a saved run |
| [Monte Carlo studies](https://github.com/saakethramoju/FullFlow/blob/main/src/fullflow/Studies/MONTE_CARLO.md) | `MonteCarlo`, many runs with random inputs, and their plots |
| [Calibration](https://github.com/saakethramoju/FullFlow/blob/main/src/fullflow/Studies/CALIBRATION.md) | `Calibration`: fit inputs of a model to measured data |
| [Sensitivity](https://github.com/saakethramoju/FullFlow/blob/main/src/fullflow/Studies/SENSITIVITY.md) | `Sensitivity`: how much each input changes each result of a run |

What changed from one version to the next is in the [changelog](https://github.com/saakethramoju/FullFlow/blob/main/CHANGELOG.md).

## Examples

The [examples](https://github.com/saakethramoju/FullFlow/tree/main/examples) folder has a script for each kind of model:

- `steady_state`: pipes, compressible flow, a cavitating venturi, a heat
  exchanger, a splitter and a mixer, a turbopump map, an equilibrium nozzle
- `transient`: blowdowns, pumps, heat transfer, water hammer, a relief valve, an
  engine startup, a sampled PID throttle, thrust-vector LQR, rates inside
  equations (cruise control, a stock market, predators and prey), a Monte Carlo,
  a bouncing ball, a roller coaster on a rigid track, a comet, a pottery kiln, a
  fit to thermometer readings, what matters in a golf drive, a zombie outbreak
  that goes on from a saved run, a fire extinguisher, a wind turbine
- `arrays`: a mass along a tank, thermal cells, vector math
- `testing`: sensor events, commands, and holding a model to test data
- `linearization`: steady, transient, along a sweep, and a skyscraper with a tuned
  mass damper
- `general`: States, balances, compositions, lookups and maps, one at a time, and
  how to find a mistake in a model

Examples that import ThermoProp need `fullflow[thermo]` or `fullflow[examples]`.
The [examples/maps](https://github.com/saakethramoju/FullFlow/tree/main/examples/maps) folder has the map files that they read.

## Links

- [Full documentation](https://saakethramoju.github.io/fullflow/)
- [Source code](https://github.com/saakethramoju/FullFlow)
- [PyPI](https://pypi.org/project/fullflow/)

## License

FullFlow is licensed under the [GNU General Public License version 3](https://github.com/saakethramoju/FullFlow/blob/main/LICENSE).
See [third-party licenses](https://github.com/saakethramoju/FullFlow/blob/main/THIRD_PARTY_LICENSES.md) for its dependencies.
