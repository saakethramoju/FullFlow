# Sequences and Controllers

A `Sequence` sets a State during a transient. It can follow a table of times
and values, a command trace, or a Python function of other States. The function
is how you write a controller: FullFlow has no PID or LQR of its own, and needs
none.

A Sequence acts in a `Transient` and in a steady sweep in time,
`SteadyState(network).solve(dt=..., t_final=...)`. A plain steady solve leaves
it out.

## A Plant to Control

Every example below controls this tank. A valve fills it, and an orifice drains
it:

```math
\frac{dp}{dt}=k\,u-\frac{p}{\tau}
```

with $p$ the pressure, $u$ the valve opening from 0 to 1, $k$ the rate at which
the open valve fills it, and $\tau$ the time it takes to drain.

```python
import numpy as np
from fullflow import *
import fullflow.plotting as fplt


class Tank(Component):
    """A tank that a valve fills and an orifice drains."""

    def __init__(self, name, network, pressure, valve, fill_rate, drain_time):
        self.setup()

    @property
    def dynamics(self):
        return [(self.pressure, self.fill_rate * self.valve - self.pressure / self.drain_time)]


def tank(name):
    """A new network with one tank, empty, and its valve closed."""
    network = Network(name)
    pressure = State(0.0)
    valve = State(0.0)
    Tank("Tank", network, pressure=pressure, valve=valve, fill_rate=1.0e5, drain_time=2.0)
    return network, pressure, valve
```

## A Schedule

`times` and `values` give a table. The command is interpolated between its
points, and the solver steps onto each point, so a corner is not cut:

```python
network, pressure, valve = tank("Schedule")

Sequence("Valve Schedule", network, target=valve, times=[0.0, 1.0, 1.5, 4.0], values=[0.0, 0.0, 1.0, 1.0])

Transient(network).solve(dt=0.05, t_final=4.0)
print(round(pressure.value))   # 149073
```

A target can be a `StateArray`. Then each command is as many values, and all of
them change at the same instant. A table gives a row for each time, and a
function gives back a list or an array:

```python
network = Network("Three Valves")
valves = StateArray([0.0, 0.0, 0.0])
pressures = [State(0.0) for _ in range(3)]
for i in range(3):
    Tank(f"Tank {i}", network, pressure=pressures[i], valve=valves[i], fill_rate=1.0e5, drain_time=2.0)

Sequence("Valve Schedule", network, target=valves, times=[0.0, 1.0, 4.0],
         values=[[0.0, 0.0, 0.0], [1.0, 0.5, 0.0], [1.0, 0.5, 0.25]])

Transient(network).solve(dt=0.05, t_final=4.0)
print([round(p.value) for p in pressures])   # [164568, 82284, 24243]
```

## A Controller

With `function=` and `inputs=`, the command is what the function returns. It is
called with the time and the values of the inputs, in their order. When the
function is called is the one choice to make:

| Mode | How to ask for it | What the function reads |
| --- | --- | --- |
| Once a step | `function=..., inputs=...` | The values of the step that was accepted last. The command does not change while a step is solved |
| Continuous | `continuous=True` | The values that the solver is trying in the step. The command and the plant are solved together |
| A located switch | `event=True` | As once a step, but a change of the command is placed at the instant it happens, between steps |
| Sampled | `sample_rate=...` | The values at fixed instants, `sample_rate` times a second (Hz, not seconds). The command is held between them |

Only one of `continuous`, `event` and `sample_rate` can be given. Several
Sequences in one network may each use another one.

An input can be a `StateArray`, or a State that holds an array. The function is
given an array of its numbers, so one function can steer several valves:

```python
network = Network("Three Tanks")
pressures = StateArray([0.0, 0.0, 0.0])
valves = StateArray([0.0, 0.0, 0.0])
for i in range(3):
    Tank(f"Tank {i}", network, pressure=pressures[i], valve=valves[i], fill_rate=1.0e5, drain_time=2.0)

wanted = np.array([1.0e5, 0.8e5, 0.5e5])


def hold_all(t, pressures):
    return np.clip(2.0e-5 * (wanted - pressures), 0.0, 1.0)


Sequence("Hold All", network, target=valves, function=hold_all, inputs=[pressures], sample_rate=20.0)

Transient(network).solve(dt=0.05, t_final=10.0)
print(pressures.value.round())   # [80000. 64000. 40000.]
```

The function should return its command and change nothing else. It may be
called many times for one step, at values the solver only tries, and compiled
code does not see a plain attribute that it changes on the side. A sampled
function is the one exception: see [A Sampled Controller](#a-sampled-controller).

### Continuous Feedback

A smooth controller should be continuous. This one holds the tank at 1 bar:

```python
network, pressure, valve = tank("Continuous")


def hold(t, pressure):
    return min(1.0, max(0.0, 0.5 + 2.0e-5 * (1.0e5 - pressure)))


Sequence("Hold", network, target=valve, function=hold, inputs=[pressure], continuous=True)

Transient(network).solve(dt=0.05, t_final=10.0)
print(round(pressure.value))   # 100000
```

The function is part of each implicit step:

```math
x_{n+1}=x_n+\Delta t\,f(x_{n+1},u_{n+1}),\qquad u_{n+1}=g(x_{n+1}),
```

so it sees no delay of one step. A command that jumps, such as a valve that is either open or shut, should not be
continuous: use a located switch.

An input may be a rate. With the rate of the pressure, the same controller gets
a damping term:

```python
network, pressure, valve = tank("With a Rate")


def damped(t, pressure, rising):
    return min(1.0, max(0.0, 0.5 + 2.0e-5 * (1.0e5 - pressure) - 2.0e-6 * rising))


Sequence("Damped", network, target=valve, function=damped, inputs=[pressure, pressure.derivative], continuous=True)

Transient(network).solve(dt=0.05, t_final=10.0)
print(round(pressure.value))   # 100000
```

With `continuous=True` the rate is that of the step being solved.
`examples/transient/31cruise_control.py` keeps a car behind another one with
the rate of the gap between them.

### A Located Switch

A bang-bang controller needs its own last command, so it reads its target as
an input. It opens the valve below 0.9 bar and shuts it above 1.1 bar:

```python
network, pressure, valve = tank("Bang-Bang")


def bang_bang(t, pressure, previous):
    if pressure > 1.1e5:
        return 0.0
    if pressure < 0.9e5:
        return 1.0
    return previous


Sequence("Bang-Bang", network, target=valve, function=bang_bang, inputs=[pressure, valve], event=True)
network.track("Pressure [Pa]", pressure)

results = Transient(network).solve(dt=0.1, t_final=5.0)
late = results["tracked"]["Pressure [Pa]"]["values"][results["time"] > 2.0]
print(round(late.min()), round(late.max()))   # 90000 110000
```

With `event=True`, the command is held while each step is solved, so the solver
never works across a jump. When the command would change within a step, FullFlow
finds the instant it changes and ends a step there. The pressure therefore
turns at 0.9 and 1.1 bar, and not at the end of whichever step passed them.

- Without `event=True`, the same function switches at the first step after the
  limit is passed. That is right for a controller that acts once a step.
- Two switches within one step that undo each other cannot be seen. Take steps
  short enough for the fastest switching, and give a controller some hysteresis,
  as above.
- Commands that change at the same instant change together. The algebraic
  equations are then solved again at that instant, with what is stored kept,
  before the run goes on. If a switch is found at the start of a step, as
  when it falls on a time that is kept, the results keep two points at that
  time, as at a jump: the one before the switch and the one after. A switch
  found at the end of a step is kept once there, with the new command; which
  of the two happens can depend on the last digit of a time, as for `t >= 0.3`
  on steps of 0.1. An abort at a switch stops there, without taking another
  step.
- A run that starts from values that were not made consistent, without
  `initialize()` or a steady solve, moves its unknowns to fit in its first
  step. A switch that this jump brings is found as close to the start as steps
  can be solved; where a shorter one cannot, the switch is taken at the start,
  as if the run had begun with the new command, and what the function read
  there, which was only given, is not asked again.
- The first command is taken where the run starts, from what the function
  reads there once the components have worked it out, and after
  `initialize()` from the start that it solved. Until then the target holds
  what it was given; a target given no value takes what the function asks.
- Each switch that is found costs a few more solves. Do not use `event=True` for
  a smooth controller or a sampled one.

`examples/transient/6bang_bang_control.py` regulates a pressurant system this way,
and `examples/transient/28reaction_control.py` fires the thrusters of a
spacecraft.

### A Sampled Controller

A digital controller works every $T_s = 1/f_s$ seconds and holds its command
in between. At the start the command is the initial value of its target; the
first function call is one sample period later, not at time zero. Its function
can also keep a `memory`: it gets a copy of the memory
and `dt` as keywords, and gives back the command and the new memory. Here is a PID
controller, with the integral and the last error in its memory:

```python
network, pressure, valve = tank("Digital PID")
Kp, Ki, Kd = 1.0e-5, 1.0e-5, 1.0e-7


def pid(t, pressure, *, dt, memory):
    integral, last_error = memory
    error = 1.0e5 - pressure
    integral += error * dt
    derivative = (error - last_error) / dt
    command = max(0.0, min(1.0, Kp * error + Ki * integral + Kd * derivative))
    return command, (integral, error)


Sequence("Digital PID", network, target=valve, function=pid, inputs=[pressure], sample_rate=20.0, memory=(0.0, 0.0))

Transient(network).solve(dt=0.05, t_final=20.0)
print(round(pressure.value))   # 100000
```

It sums and differences the error as

```math
I_k=I_{k-1}+e_k T_s,\quad
D_k=\frac{e_k-e_{k-1}}{T_s},\quad
u_k=K_p e_k+K_i I_k+K_d D_k.
```

- The first sample is at the start time plus $T_s$. Until then the target keeps
  its starting value, so it needs one. A solve that goes on from where the last one
  ended, or from a saved point, goes on with the samples of the first.
- The function is given the time of its sample: 0.05, 0.10, 0.15 and so on, with
  none of the rounding of the steps that led there.
- The memory is kept once for each sample. A step that is rejected and tried
  again does not change it.
- An error that the function raises stops the solve at once, as that error, with
  a note that names the Sequence and the time of the sample.
- The solver stops at every sample. A controller at 100 Hz in a model that
  could take steps of 0.1 s makes it take ten times as many.
  Switch it off with `active` while it has nothing to do (below).
- Two sampled controllers may run at different rates. Where their samples meet,
  both read the plant as it was before either acts.
- Where a command changes at a sample, the point is solved again with every
  command from there on, also those of controllers that run once a step, so the
  results at that instant show what follows from them.
- A sampled controller is not the same as a continuous one. For a controller with
  its own continuous states, write a component with `dynamics`
  ([CUSTOM_COMPONENTS.md](../CUSTOM_COMPONENTS.md)).

Limits, anti-windup and filters belong in your function. They are in
`examples/transient/27pid_throttle.py`. A sampled LQR needs no memory: it returns
$u_k=-Kx_k$, with $K$ from SciPy, in `examples/transient/29thrust_vectoring_lqr.py`.

`active` switches the controller off and on, as often as you like. It is a State,
or an expression of States. While it is 0 the solver no longer stops for each
sample. It calls the function about once in each `dt`, so the function should give
the command to rest at, and it samples again as before once `active` is not 0:

```python
network, pressure, valve = tank("Filled Once")
filling = State(1.0)
Sequence("Full", network, target=filling, function=lambda t, p, on: 0.0 if p > 0.9e5 else on,
         inputs=[pressure, filling], event=True)
Sequence("Filler", network, target=valve, function=lambda t, p, on: on * min(1.0, 2.0e-5 * (1.2e5 - p)),
         inputs=[pressure, filling], sample_rate=20.0, active=filling)

result = Transient(network).solve(dt=0.5, t_final=20.0, history="tracked")
print(len(result["time"]), valve.value)   # 69 0.0
```

A sampled function may also change the model, for example to fail a part at a
time it chooses. Here the valve loses a fifth of its flow at 5 s, and the
controller opens it further to hold the tank:

```python
network = Network("A Failure")
pressure = State(0.0)
valve = State(0.0)
plant = Tank("Tank", network, pressure=pressure, valve=valve, fill_rate=1.0e5, drain_time=2.0)


def pid_with_failure(t, pressure, *, dt, memory):
    if t >= 5.0:
        plant.fill_rate = 0.8e5
    return pid(t, pressure, dt=dt, memory=memory)


Sequence("Digital PID", network, target=valve, function=pid_with_failure, inputs=[pressure], sample_rate=20.0, memory=(0.0, 0.0))

Transient(network).solve(dt=0.05, t_final=20.0)
print(round(pressure.value), round(valve.value, 3))   # 100000 0.625
```

The solve goes on with the new value from that sample. The step that ends at
such a sample is taken in Python, so a function that only works out its command
is faster. With `verbose=True`, the solver statistics name a function that is
taken this way, and say what it changes.

## Command Traces and Conditions

`Sequence.command(target, trace)` plays a command [trace](../../plotting/PLOTTING.md)
into a State. A Sequence made this way needs no `target` of its own, and can
hold several commands. `condition=` decides when a command begins: a time, or a
line of a [Sensor](SENSOR.md) as `(sensor, "line name")`. The time of the trace
then counts from that instant. Where several commands have begun, the one that
was given last acts.

`Sequence.abort(condition=..., delay=..., message=...)` stops the run cleanly,
`delay` seconds after its condition.

This tank opens its valve at 0.3 s. When the pressure passes 1.5 bar, it
shuts the valve over 0.2 s, and the run stops 0.5 s later:

```python
network, pressure, valve = tank("Commands")

too_high = fplt.Trace.constant("Too High", x=[0.0, 10.0], y=1.5e5, role="redline")
gauge = Sensor("Gauge", network, reading=pressure, conditions=too_high)

opening = fplt.Trace(x=[0.0, 0.1], y=[0.0, 1.0], name="Open", role="command")
closing = fplt.Trace(x=[0.0, 0.2], y=[1.0, 0.0], name="Close", role="command")

procedure = Sequence("Procedure", network)
procedure.command(valve, opening, condition=0.3)
procedure.command(valve, closing, condition=(gauge, "Too High"))
procedure.abort(condition=(gauge, "Too High"), delay=0.5, message="Pressure too high.")

results = Transient(network).solve(dt=0.01, t_final=10.0)
print(results["solver"]["stop_reason"], round(results["solver"]["final_time"], 2))   # Pressure too high. 3.63
```

`command` also takes `scale` and `offset` (the command is
`scale * trace + offset`), `transform` (a function applied after them), and
`missing`, which says what happens where the trace has no value, such as past its end: `"hold"` (the
default) keeps its last value, `"skip"` leaves the target alone, and `"error"`
stops the run. `examples/testing/3sequences_and_commands.py` shows the whole procedure
and the file it writes.

## From Command to Valve

A command is what a controller asks for. A real valve follows it at a limited
speed, within its travel. That is a component of a few lines, and each model
writes the one it needs. This one moves at its rate limit toward the command:

```python
class Actuator(Component):
    """Follows a command at a limited speed, within its travel."""

    def __init__(self, name, network, command, position, minimum, maximum, rate_limit):
        self.setup()

    def evaluate_states(self):
        previous = self.position.previous
        step = self.rate_limit.value * (self.network.time.value - self.network.time.previous)
        command = max(self.minimum.value, min(self.maximum.value, self.command.value))
        self.position.value = max(previous - step, min(previous + step, command))


network, pressure, position = tank("Slow Valve")
command = State(0.0)

Sequence("Open", network, target=command, times=[0.0, 0.5], values=[0.0, 1.0])
Actuator("Actuator", network, command=command, position=position, minimum=0.0, maximum=1.0, rate_limit=0.5)

Transient(network).solve(dt=0.1, t_final=1.0)
print(round(command.value, 2), round(position.value, 2))   # 1.0 0.5
```

The position needs a starting value, here that of `tank()`. The speed of the
valve is `position.derivative`.

## Stop When a State Becomes 1

`abort` also takes a State, and the run stops when that State is 1. This body
falls from 10 m, and the run stops where it reaches the ground:

```python
from fullflow import *


class Body(Component):
    def __init__(self, name, network, height, speed):
        self.setup()

    @property
    def dynamics(self):
        return [(self.height, self.speed), (self.speed, -9.81)]


network = Network("Landing")
height, speed, landed = State(10.0), State(0.0), State(0.0)
Body("Body", network, height, speed)

landing = Sequence(
    "Landing", network, target=landed,
    function=lambda t, height, landed: 1.0 if height <= 0.0 else landed,
    inputs=[height, landed], event=True,
)
landing.abort(landed, message="Landed.")

results = Transient(network).solve(dt=0.1, t_final=10.0, adaptive=1e-6)
print(results["solver"]["stop_reason"], round(results["solver"]["final_time"], 4))   # Landed. 1.4278
```

With `event=True` the run ends at the instant that is found, and that instant is
the last point kept. Without it, the run ends at the end of the step in which the
State became 1. Any State will do, also one that a component or an expression
sets. `delay` and `message` work as for other conditions, and a Sequence may have several
aborts: the first that is due stops the run.

A solve that goes on from a run that an abort ended stops at once, as the abort said.
One that goes on before an abort with a `delay` was due stops when it is due.

## Values That Jump

`jump` gives an integrated State a new value each time the target of the
Sequence goes from 0 to 1, as for a bounce, a refuel or two bodies that join.
The body above, as a ball that bounces:

```python
network = Network("Ball")
height, speed, hit = State(10.0), State(0.0), State(0.0)
Body("Body", network, height, speed)

bounce = Sequence(
    "Bounce", network, target=hit,
    function=lambda t, height, speed: 1.0 if height <= 0.0 and speed < 0.0 else 0.0,
    inputs=[height, speed], event=True,
)
bounce.jump(speed, -0.8 * speed)        # each time hit goes from 0 to 1

results = Transient(network).solve(dt=0.01, t_final=3.0, adaptive=1e-8)
time, speeds = results["time"], results["components"]["Body"]["speed"]["values"]
i = next(k for k in range(len(time) - 1) if time[k] == time[k + 1])
print(round(time[i], 4), round(speeds[i], 3), round(speeds[i + 1], 3))   # 1.4278 -14.007 11.206
```

The new value is a number, a State or an expression, worked out from the values
just before the instant, and so are all jumps of the same instant, also one that
another jump sets off there. Where two of
them give one State a value at the same instant, it keeps the one given last. With
`event=True` the jump is at the instant that is found, otherwise at the end of the
step in which the target became 1. It happens again only after the target was 0. A target
that is 0 as the run is given it and 1 at its start makes its jumps at the start,
as a ball that starts on the floor moving down bounces at once. A Sequence with
`event=True` that reads a value that jumped switches at the instant of the jump.
The results hold the point before and the point after, at the same time, so a
plot shows a step. Everything that follows from the State is worked out again,
and the next steps start as those of a new run.

Only a State that a component integrates can jump. For any other, the solve
stops at its start and names the State to make jump instead, such as the mass of
a tank for its pressure. Bounces that come ever faster, as those of a ball that
comes to rest, stop the run with a warning that says so.

## Examples

- `examples/transient/24closed_loop_control.py`: a continuous heater controller.
- `examples/transient/6bang_bang_control.py`: pressure held by a valve that is open or shut.
- `examples/transient/27pid_throttle.py`: a sampled PID that throttles an engine, with actuators.
- `examples/transient/28reaction_control.py`: located switches of the thrusters of a spacecraft.
- `examples/transient/29thrust_vectoring_lqr.py`: a sampled LQR that steers a rocket.
- `examples/transient/31cruise_control.py`: a continuous controller that reads a rate.
