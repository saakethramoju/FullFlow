# Fit a Model to Test Data

`Calibration` chooses the inputs of a model that agree best with the
measurements of a test. It chooses one value for each input, for the whole test.

Give each instrument a [`Sensor`](../System/Components/SENSOR.md) without a
`variable`, with a trace of its measurements as `data`. Here the test data are
made from the model itself, with a friction factor of 0.025 and some noise, and
the fit starts from 0.02:

```python
from fullflow import *

import numpy as np

network = Network("Pipe")
tank_pressure = State(3.0e5)                    # Pa
friction = State(0.025)
pipe = DarcyWeisbach(
    "Pipe", network,
    mass_flow=0.0, upstream_pressure=tank_pressure, downstream_pressure=1.0e5,
    length=5.0, hydraulic_diameter=0.0127, cross_sectional_area=1.27e-4,
    density=1000.0, friction_factor=friction,
)
network.track("Flow", pipe.mass_flow)
solver = Transient(network)

# The test: a run with noise of 0.01 kg/s, read every 0.05 s.
start = network.snapshot()
test = solver.solve(dt=0.01, t_final=1.0)
seconds = test["tracked"]["Flow"]["time"][::5]
flows = test["tracked"]["Flow"]["values"][::5] + np.random.default_rng(2).normal(0.0, 0.01, seconds.size)
network.restore(start)
friction.value = 0.02

meter = Sensor("Flow meter", network, pipe.mass_flow,
               data=Trace.from_arrays("Test", seconds, flows, uncertainty=0.01))

def fire():
    return solver.solve(dt=0.01, t_final=1.0)

fit = Calibration(network, adjust={"Friction": (friction, 0.01, 0.05)}, match=[meter], run=fire)
print(fit)
```

```text
Fitted values (± one standard error)
  Friction = 0.024963741  ± 0.0001608
Sensor RMS errors
  Flow meter = 0.00878826
```

- Each entry in `adjust` gives a State, its lowest value and its highest. Use a
  State that holds one number, and start it near the value you expect.
- `match` lists the Sensors to agree with.
- Each trial starts from the same network. At the end, the network holds the
  fitted inputs. Call `fire()` once more to see the fitted run.
- `run` returns the full result of the solve. The fit takes the reading of the
  model at each time of a measurement, on a straight line between saved points.
  So use a step short enough to follow the test, and a run that covers it.
- Leave a reading that is missing as `np.nan`.

## Steady Points

For several steady points, `run` yields one steady result for each point, in
the order of the measurements. Where the clock stays at zero, the times of the
trace only give that order:

```python
pressures = [2.0e5, 3.0e5, 4.0e5]               # Pa, the three test points
measured = [0.575, 0.808, 0.995]                # kg/s at each of them
points = Sensor("Flow at points", network, pipe.mass_flow,
                data=Trace.from_arrays("Points", [0, 1, 2], measured))
steady = SteadyState(network)

def fire():
    for pressure in pressures:
        tank_pressure.value = pressure
        yield steady.solve()

fit = Calibration(network, adjust={"Friction": (friction, 0.01, 0.05)}, match=[points], run=fire)
print(fit)
```

A quasi-steady sweep in time, `SteadyState(network).solve(dt=..., t_final=...)`, can
be returned as well.

## How the Fit Weighs the Readings

Each difference between the model and a measurement is divided by the largest
measurement of that Sensor, or by one if they are all zero. If you know how far
off a reading can be, give one standard deviation in the units of the trace as
its `uncertainty`, as above. The fit then divides by that. A smaller
uncertainty gives a reading more weight.

The report gives the root mean square (RMS) error of each Sensor, in its own
units. The standard errors estimate how far the fitted values could move for
small changes in the readings, if the errors of the readings are independent.
Where an uncertainty is not given, the fit estimates a common one from the
scatter that is left, which needs more readings than inputs. An input at one
of its limits has no standard error. If the data cannot tell the inputs apart,
add a measurement, or hold one input fixed.
