# Sensor

A `Sensor` is an instrument in the model. It has three uses:

- It reads a value of the model, as a channel of a test stand would.
- It checks that value against limit lines, and records when it crosses one.
- It holds a value of the model to measured data, so that the rest of the model
  is solved around a test.

Its lines and its data are [traces](../../plotting/PLOTTING.md), made with
`fullflow.plotting`.

## Reading a Value and Checking a Line

Here a tank fills toward 5 bar. Its gauge reads in bar, and a redline at 4 bar
marks it full:

```python
from fullflow import *
import fullflow.plotting as fplt


class Fill(Component):
    """A pressure that rises toward a supply pressure."""

    def __init__(self, name, network, pressure, supply, time_constant):
        self.setup()

    @property
    def dynamics(self):
        return [(self.pressure, (self.supply - self.pressure) / self.time_constant)]


network = Network("Tank Fill")
pressure = State(1.0e5)
Fill("Fill", network, pressure=pressure, supply=5.0e5, time_constant=1.0)

full = fplt.Trace.constant("Tank Full", x=[0.0, 5.0], y=4.0, role="redline")
gauge = Sensor("Tank Gauge", network, reading=pressure / 1.0e5, conditions=full)

results = Transient(network).solve(dt=0.01, t_final=5.0)
for event in results["events"]["sensor"]:
    print(event["message"])   # Tank Gauge crossed Tank Full (redline) at t=1.4.
```

- `reading` can be a State or an expression of States, such as
  `pressure / 1.0e5` for bar, so that the lines are in the units of the test. It
  can be a rate, such as `pressure.derivative`, to catch a pressure that rises too
  fast. `gauge.value` is the reading.
- The roles of a line are `redline`, `blueline`, `greenline` and `yellowline`. A
  yellowline is reported as a warning. `conditions` takes one line or a list.
- A line is checked after each accepted step. A crossing is recorded at the end
  of the step that passed it, with its direction, the reading and the line. Here
  the tank passes 4 bar at 1.386 s, and the event says 1.4. Take shorter steps
  where the instant matters.
- Each line is counted at its first crossing only. `trigger_all=` names lines
  that are counted at every crossing.
- With `verbose=True`, the solve prints a table of the events. The
  [HDF5 file](../../Exports/EXPORTS.md) of the run keeps them, and the lines.

A line does not stop the run, or change anything, by itself. A
[Sequence](SEQUENCE.md) acts on it: `Sequence.command(..., condition=(gauge, "Tank Full"))`
starts a command there, and `Sequence.abort(condition=(gauge, "Tank Full"))` ends the
run.

## Holding a Value to Test Data

With `variable` and `data`, the Sensor adds one equation to the model: the
reading is equal to the data at that time,

```math
r(t)=p_\mathrm{model}(t)-p_\mathrm{data}(t)=0,
```

and `variable` is the unknown that is solved to meet it. Here a measured chamber
pressure sets the flow through an injector:

```python
class Orifice(Component):
    """A flow to vacuum that is proportional to the pressure."""

    def __init__(self, name, network, pressure, mass_flow, flow_per_pascal):
        self.setup()

    def evaluate_states(self):
        self.mass_flow.value = self.flow_per_pascal.value * self.pressure.value


network = Network("Anchored Test")
chamber_pressure = State(2.0e6)
mass_flow = State(0.0)
Orifice("Injector", network, pressure=chamber_pressure, mass_flow=mass_flow, flow_per_pascal=1.0e-6)

measured = fplt.Trace(x=[0.0, 1.0, 2.0], y=[2.0e6, 2.4e6, 2.2e6], name="Measured Pc", role="data")
Sensor("PC", network, reading=chamber_pressure, variable=chamber_pressure, data=measured)
network.track("Mass Flow [kg/s]", mass_flow)

results = Transient(network).solve(dt=0.5, t_final=2.0)
print(results["tracked"]["Mass Flow [kg/s]"]["values"])   # [2.  2.  2.4 2.4 2.2]
```

- The data trace has `role="data"`.
- The data is not interpolated: between two of its points, the value of the
  earlier one holds. Test data is usually dense enough for this not to matter.
- `variable` must be free to move: no other equation of the model may set it.
- If the starting value of the variable does not fit the first reading, call
  `transient.initialize()` before `transient.solve(...)`. Otherwise the first
  saved point can show the starting guess rather than the measured value.
- `extend=True`, the default: where the data has no value, such as after its
  end, the equation is left out, and the variable keeps its last value.
  `extend=False` stops the run there instead, with a message that names the
  Sensor.
- A `TimeAxis` that several traces share can cut all of them to the part of a
  test that you want ([PLOTTING.md](../../plotting/PLOTTING.md)).
- To fit inputs of a model to the data of several Sensors, see
  [CALIBRATION.md](../../Studies/CALIBRATION.md).

`examples/testing/1test_data_anchoring.py`, `2sensor_events.py` and
`3sequences_and_commands.py` are whole scripts, with plots and files.
