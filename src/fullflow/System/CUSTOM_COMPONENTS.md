# Writing a Component

A component is a Python class that comes from `Component`. Its constructor
names its inputs and outputs, and calls `self.setup()`. `evaluate_states()`
works out the outputs from the inputs. A component that has equations of its
own gives them in `balances` or in `dynamics`.

The components that come with FullFlow are written the same way, and yours are
solved as fast as they are. Read [SYSTEM.md](SYSTEM.md) on States and networks
first, if you have not yet.

## The Smallest Component

An orifice has inputs and one output, and no equation of its own:

```python
import math
from fullflow import *


class Orifice(Component):
    """Flow through a sharp-edged opening, from its discharge coefficient."""

    def __init__(
        self,
        name: str,
        network: Network,
        upstream_pressure: State,
        downstream_pressure: State,
        density: State | float,
        discharge_coefficient: State | float,
        area: State | float,
        mass_flow: State | None = None,
    ):
        self.setup()

    def evaluate_states(self):
        pressure_drop = self.upstream_pressure.value - self.downstream_pressure.value
        effective_area = self.discharge_coefficient.value * self.area.value
        self.mass_flow.value = math.copysign(
            effective_area * math.sqrt(2.0 * self.density.value * abs(pressure_drop)),
            pressure_drop,
        )
```

Two of them in a row, with a `Balance` that makes their flows equal:

```python
network = Network("Two Orifices")
tank_pressure = State(5.0e5)
middle_pressure = State(3.0e5, bounds=(0.0, None))
outlet_pressure = State(1.0e5)

First = Orifice("First", network, tank_pressure, middle_pressure, density=1000.0,
                discharge_coefficient=0.6, area=1.0e-4)
Second = Orifice("Second", network, middle_pressure, outlet_pressure, density=1000.0,
                 discharge_coefficient=0.6, area=2.0e-4)
Balance("Middle", network, variable=middle_pressure, function=First.mass_flow - Second.mass_flow)

SteadyState(network).solve()
print(f"{First.mass_flow.value:.4f} kg/s at {middle_pressure.value:.0f} Pa")   # 1.5179 kg/s at 180000 Pa
```

## What `self.setup()` Does

Call `self.setup()` in the constructor. The first two arguments are always
`name` and `network`. `self.setup()`:

1. keeps `self.name` and `self.network`, and adds the component to the network,
2. makes an attribute of each other argument, such as `self.area`,
3. keeps a `State` that it is given as it is, so that it stays connected,
4. keeps a component that it is given as it is, as
   [below](#a-component-that-holds-another),
5. makes a `StateArray` of an input written as one, as
   [below](#inputs-written-as-a-statearray),
6. makes a new `State` of anything else, such as a number, a text, `True` or
   `None`.

So `area=1.0e-4` gives `self.area.value == 1.0e-4`, and `mass_flow=None` gives
an empty State that `evaluate_states()` fills. Do not copy the arguments to
attributes yourself. Give attributes that are not arguments, such as a cache, a
value before `self.setup()`.

Arithmetic can be written with the States themselves, as `-self.k * self.x`, or
with their values, as `-self.k.value * self.x.value`: both are read and solved as
fast, as long as the result is used as a number and not kept as a State.

An output keeps its State. Give it a new value, and do not make a new State,
which would cut it off from every component that reads it:

```python
print(First.mass_flow is Second.mass_flow)   # False: each has its own output
First.mass_flow.value = 1.0                  # right: the same State, a new value
```

`print(component)` writes a table of the values that a result keeps for it,
with their bounds:

```python
print(First)
```

```text
               Component First (Orifice)

  Attribute               Kind    Value    Bounds
 ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  upstream_pressure       State   500000
  downstream_pressure     State   180000   at least 0
  density                 State   1000
  discharge_coefficient   State   0.6
  area                    State   0.0001
  mass_flow               State   1
```

`empty` in the table is a State with no value yet, and `derived` one that
follows an expression. A large array is shown by its smallest, largest and mean
values. In a terminal the table is in color, and elsewhere, such as in a log
file, plain text. `rich.print(component)` prints the same table.

### Inputs Written as a `StateArray`

An input that is written as a `StateArray` is always one, however it is given:

```python
import numpy as np
from fullflow import *


class Thruster(Component):
    """Force and moment of a thruster that may be tilted."""

    def __init__(
        self,
        name: str,
        network: Network,
        thrust: State,
        direction: StateArray[3] = (0.0, 0.0, 1.0),
        position: StateArray[3] = (0.0, 0.0, 0.0),
        force: StateArray[3] = None,
        moment: StateArray[3] = None,
    ):
        self.setup()

    def evaluate_states(self):
        self.force.value = self.thrust.value * self.direction.value
        self.moment.value = np.cross(self.position.value, self.force.value)


network = Network("Vehicle")
Engine = Thruster("Engine", network, thrust=1000.0, position=(0.0, 0.1, -2.0))
network.track("Side force [N]", Engine.force[1])

SteadyState(network).static_evaluate()
print(Engine.force.value, Engine.moment.value)   # [   0.    0. 1000.] [100.  -0.   0.]
```

`StateArray[3]` and `StateArray[3, 3]` give the size. A plain `StateArray`
takes the size of what it is given, and left out it is one empty `State`, as any
other input.

| Given | Becomes |
| --- | --- |
| Numbers, in a tuple, a list or a NumPy array | A new `State` for each number |
| A list with States in it | Those same States, and a new one for each number |
| A `StateArray` | The same object, so it stays connected |
| One `State` that holds an array, or an expression such as `2 * velocity` | States that follow it |
| Nothing, where a size is written | Empty States for `evaluate_states()` to fill |
| The wrong size, or one empty `State` | An error that names the component and the input |

```python
try:
    Thruster("Tilted", network, thrust=1.0, direction=(1.0, 0.0))
except ValueError as error:
    print(error)   # Tilted: direction has to have the shape (3,), and was given (2,).
```

So `Engine.force[1]` is a `State` before it has a value, and can be tracked.

- An input that follows a `State` or an expression can only be read. Give an
  output a `StateArray`, or leave it out.
- Give a default as plain numbers, such as `(0.0, 0.0, 0.0)`. Python makes a
  default once, so a `State` or a `StateArray` as a default would be shared by
  every component.
- `StateArray | None`, `Optional[StateArray[3]]` and
  `Annotated[StateArray[3], "m"]` are read the same way, also with
  `from __future__ import annotations`. A list or a dictionary of StateArrays,
  such as `list[StateArray]`, is kept as it is given.

### A Component That Holds Another

A component can be given another component. `self.setup()` keeps the object
itself, so its States can be read:

```python
from fullflow import *


class Tank(Component):
    def __init__(self, name, network, mass):
        self.setup()


class Vehicle(Component):
    """Dry mass plus what the tank holds."""

    def __init__(self, name, network, tank, dry_mass, total_mass=None):
        self.setup()

    def evaluate_states(self):
        self.total_mass.value = self.dry_mass.value + self.tank.mass.value


network = Network("Vehicle")
FuelTank = Tank("Tank", network, mass=40.0)
Body = Vehicle("Vehicle", network, tank=FuelTank, dry_mass=100.0)

SteadyState(network).static_evaluate()
print(Body.total_mass.value, Body.tank is FuelTank)   # 140.0 True
```

Both must be in the same network. A reference adds no equation: what couples the
two is still their States and equations. For coupling both ways, share States,
or give the first component the second one after both are made.
[`examples/transient/5component_coupling.py`](../../../examples/transient/5component_coupling.py)
couples a draining tank to the motion of a vehicle.

## `evaluate_states()`

A solver calls `evaluate_states()` many times: when it looks through the model,
at every try of every step, and once more when a solution is found, so that what
is saved is up to date. So it works out its outputs from its inputs, and does
nothing else that lasts: a step that is tried can be refused and tried again.

### A Point That Asks Too Much

A solver tries points that the real system never reaches, so a component raises
no error in `evaluate_states()`. Where a point asks for something that cannot
be, it takes the nearest value that makes sense, and says so in `self.warning`:

```python
from fullflow import *


class Passage(Component):
    """A passage that passes no more than its limit."""

    def __init__(self, name, network, asked, limit, passed=None):
        self.setup()

    def evaluate_states(self):
        flow = self.asked.value
        if flow > self.limit.value:
            flow = self.limit.value
            self.warning = "More flow is asked for than the passage can pass."
        self.passed.value = flow


network = Network("Passage")
passage = Passage("Passage", network, asked=State(3.0), limit=2.0)
SteadyState(network).solve()
print(passage.passed.value)   # 2.0, with the warning "Passage: More flow is asked for ..."
```

A solve warns once, with the name of the component and the text, and only if it
ends at such a point. A run also gives the first and the last time, from the
points it kept: every point with `history="full"`, else the last one. A point
that was only tried says nothing. The text is not saved or printed with the
component. Write the text itself after `self.warning =`, or an f-string.

## Algebraic Equations: `balances`

An equation with no storage in it goes in `balances`. Each entry is the State
that the solver changes and a number that must be zero. A pump whose head falls
with its flow:

```python
from fullflow import *


class QuadraticPump(Component):
    """A pump whose head falls with the square of its flow."""

    def __init__(self, name, network, mass_flow, density, inlet_pressure, discharge_pressure):
        self.pressure_error = 0.0
        self.setup()

    def evaluate_states(self):
        volume_flow = self.mass_flow.value / self.density.value
        head = 40.0 - 2.6e5 * volume_flow**2
        predicted = self.inlet_pressure.value + self.density.value * 9.80665 * head
        self.pressure_error = predicted - self.discharge_pressure.value

    @property
    def balances(self):
        return [(self.mass_flow, self.pressure_error)]


network = Network("Pump")
Pump = QuadraticPump("Pump", network, mass_flow=State(5.0, bounds=(0.0, None)), density=1000.0,
                     inlet_pressure=1.0e5, discharge_pressure=3.0e5)
SteadyState(network).solve()
print(f"{Pump.mass_flow.value:.3f} kg/s")   # 8.684 kg/s
```

The solver changes `mass_flow` until the pressure that the pump gives is the
discharge pressure. The number that must be zero can be a plain attribute, as
`self.pressure_error` here, or a State. A list can hold several entries. In a
transient the same equation holds at every step.

## Storage: `dynamics`

A quantity that is stored, such as a mass, an energy, a level or a speed, goes
in `dynamics`, as `(state, rate)`. The tank on the
[first page](../../../README.md#a-model-in-time) is such a component: its
`dynamics` returns `[(self.level, self.level_rate)]`. A transient integrates
`level` in time. A steady solve changes `level` until its rate is zero.

### Solve for One State, Store Another

In a fluid, the pressure is often the best value to solve for, while the mass is
what is kept. A three-entry form says so: the State the solver changes, the
quantity that is stored, and its rate:

```python
from fullflow import *


class GasVolume(Component):
    """Gas in a fixed volume: the solver changes the pressure, and the mass is kept."""

    def __init__(self, name, network, pressure, density, volume, mass, mass_flow_in, mass_flow_out):
        self.mass_rate = 0.0
        self.setup()

    def evaluate_states(self):
        self.mass.value = self.density.value * self.volume.value
        self.mass_rate = self.mass_flow_in.value - self.mass_flow_out.value

    @property
    def dynamics(self):
        return [(self.pressure, self.mass, self.mass_rate)]


network = Network("Gas")
pressure = State(1.0e5, bounds=(0.0, None))
GasVolume("Bottle", network, pressure=pressure, density=pressure / (287.0 * 300.0), volume=0.01,
          mass=State(), mass_flow_in=0.01, mass_flow_out=2.0e-8 * pressure)

Transient(network).solve(dt=0.1, t_final=10.0)
print(f"{pressure.value:.0f} Pa")   # 427461 Pa
```

At each step the solver finds the pressure at which the new mass is the old
mass plus the step times the rate. The pressure needs a first value, and can
have bounds. `mass.previous` is the mass at the step before. A steady solve
finds the pressure at which the rate is zero, here 500,000 Pa.

### Equations for a `StateArray`

One entry can hold a whole `StateArray`. It gives each member an equation of
its own:

```python
import numpy as np
from fullflow import *


class Rod(Component):
    """A rod in five cells, heated at one end."""

    def __init__(self, name, network, heat_in, capacity, conductance):
        self.temperature = StateArray.full(5, 293.15)
        self.temperature_rate = State(np.zeros(5))
        self.setup()

    def evaluate_states(self):
        temperature = self.temperature.value
        flow = self.conductance.value * np.diff(temperature)
        heat = np.zeros(5)
        heat[0] += self.heat_in.value
        heat[:-1] += flow
        heat[1:] -= flow
        self.temperature_rate.value = heat / self.capacity.value

    @property
    def dynamics(self):
        return [(self.temperature, self.temperature_rate)]


network = Network("Rod")
Hot = Rod("Rod", network, heat_in=10.0, capacity=50.0, conductance=2.0)
network.track("Temperature [K]", Hot.temperature)

Transient(network).solve(dt=1.0, t_final=60.0)
print(np.round(Hot.temperature.value, 2))   # [299.6  296.39 294.6  293.74 293.42]
```

These are five equations, one for each temperature. The rate must have the
shape of the group. Each member keeps its own bounds and history, and a full
history saves both the members and the group. A member that a scalar equation
also solves for is an error when the solve is set up.

`balances` take a group in the same way: the group, and errors of the same
shape, as a NumPy array, a State that holds an array, or a function that
returns one. A single number is not spread over the group.

### A Rigid Link: `constraints`

A rigid rod, a rail or a hinge holds a position: a mass on a rod of 1 m stays
at `x**2 + y**2 = 1`. Give that equation in `constraints`, with the unknown
that holds it, here the pull of the rod:

```python
import numpy as np
from fullflow import *


class Pendulum(Component):
    """A mass on a rigid rod with a length of 1 m."""

    def __init__(self, name, network, x: State, y: State, u: State, v: State, pull: State = 0.0):
        self.setup()

    @property
    def dynamics(self):
        x, y, pull = self.x.value, self.y.value, self.pull.value   # pull: for each kilogram and meter
        return [
            (self.x, self.u.value),
            (self.y, self.v.value),
            (self.u, -pull * x),
            (self.v, -pull * y - 9.81),
        ]

    @property
    def constraints(self):
        return [(self.pull, self.x.value**2 + self.y.value**2 - 1.0)]


network = Network("Pendulum")
Swinging = Pendulum("Pendulum", network, x=np.sin(1.0), y=-np.cos(1.0), u=0.0, v=0.0)

Transient(network).solve(dt=0.02, t_final=3.0, adaptive=1e-5)
print(f"{np.hypot(Swinging.x.value, Swinging.y.value):.9f} m")   # 1.000000000 m
```

FullFlow holds the rate of the equation too, with the same unknown, and adds a
small correction of its own that keeps the length from drifting. After 3 s the
mass is 0.00000002 m from the exact answer. The length held as a balance, with
nothing else, leaves it 0.08 m off, with warnings.

A constraint is an equation of States that the component's own `dynamics`
integrates, and is zero where it holds. It may also read fixed values, and
what `evaluate_states()` works out from those States. Its unknown has to act
on the rates of those States, as the pull acts on the velocities. A constraint
that cannot be held so stops the solve before it begins, with a message that
names the unknown and the constraint. So does one that reads the time, what
another part of the model solves for, or what another component gives that
changes during a solve, such as a pivot that a `Sequence` moves: its rate
would be left out.

A constraint that reads the States as `self.x.value` runs as fast as the
equations written out by hand. One that reads what `evaluate_states()` works
out from them is evaluated in Python, which is many times slower.

Both equations can also be written out by hand, with the correction as a State
of the component. This gives nearly the same numbers:

```python
class WrittenOut(Component):
    """The same rod, with the rate of its length and the correction written out."""

    def __init__(self, name, network, x: State, y: State, u: State, v: State,
                 pull: State = 0.0, correction: State = 0.0):
        self.setup()

    @property
    def dynamics(self):
        x, y, u, v = self.x.value, self.y.value, self.u.value, self.v.value
        pull, correction = self.pull.value, self.correction.value
        return [
            (self.x, u + correction * x),
            (self.y, v + correction * y),
            (self.u, -pull * x),
            (self.v, -pull * y - 9.81),
        ]

    @property
    def balances(self):
        x, y, u, v = self.x.value, self.y.value, self.u.value, self.v.value
        return [
            (self.pull, x * u + y * v),                      # the speed along the rod
            (self.correction, 0.5 * (x**2 + y**2 - 1.0)),    # the length of the rod
        ]


network = Network("Written out")
Written = WrittenOut("Pendulum", network, x=np.sin(1.0), y=-np.cos(1.0), u=0.0, v=0.0)

Transient(network).solve(dt=0.02, t_final=3.0, adaptive=1e-5)
print(f"{Written.x.value:.6f} {Swinging.x.value:.6f}")   # -0.733756 -0.733756
```

### Which States Are Unknowns

The unknowns of a solve are the first State of each entry in `dynamics` and
`balances`, the unknown of each entry in `constraints`, and the variable of
each `Balance`.
[STEADY_STATE_SOLVER.md](../Solvers/STEADY_STATE_SOLVER.md#what-is-solved) lists
them, and says what is needed when equations and unknowns do not fit. Each
unknown stands for one thing that the model is free to have, and needs a first
value that makes sense, with [bounds](SYSTEM.md#bounds) where it has limits.

## The Step Size: `self.dt`

In a transient, `self.dt` is the size of the step that is being tried. It is 0
where no time passes: in `initialize()` and while switches are settled. With
`adaptive=`, the solver takes shorter steps of its own between the times it
keeps: what is kept there, as a speed worked out from `self.dt` and `.previous`,
is what the last of those steps gave. A lag that moves its
output part of the way to its input at each step:

```python
from fullflow import *


class Lag(Component):
    """An output that follows its input with a time constant."""

    def __init__(self, name, network, signal, time_constant, output):
        self.setup()

    def evaluate_states(self):
        previous = self.output.previous
        share = self.dt / (self.time_constant.value + self.dt)
        self.output.value = previous + share * (self.signal.value - previous)


network = Network("Lag")
filtered = State(0.0)
Lag("Filter", network, signal=1.0, time_constant=0.5, output=filtered)

Transient(network).solve(dt=0.01, t_final=0.5)
print(round(filtered.value, 4))   # 0.6285, where 1 - exp(-1) is 0.6321
```

A step can be refused and tried again, so read the value of the step before
from `.previous`, and do not keep it yourself.

## `pre_evaluation()`

`pre_evaluation()` runs before the `evaluate_states()` of every component. Few
components need it. It is for what must be ready before the rest of the model
is evaluated, such as a command or an outside object that is made when it is
first needed.

## What a Result Keeps

A result and a file keep every attribute of a component. Leave out large ones,
such as a cache, with `ignored_export_attributes`:

```python
from fullflow import *


class Table(Component):
    def __init__(self, name, network, scale, output=None):
        self.cache = {}
        self.setup()

    def evaluate_states(self):
        self.output.value = 2.0 * self.scale.value

    @property
    def ignored_export_attributes(self):
        return super().ignored_export_attributes | {"cache"}


network = Network("Kept")
Doubled = Table("Doubled", network, scale=3.0)
result = SteadyState(network).static_evaluate()
print(sorted(result["components"]["Doubled"]))   # ['output', 'scale']
```

## Methods of Your Own

A component may have other methods, such as a formula that it uses in
`evaluate_states()`. Make a formula that needs nothing of the component a
`staticmethod`, so that it can be called without one. The components of FullFlow
do the same, as in `IsentropicNozzle.flow_parameter_from_mach(M, g)`. Such
methods are not saved or printed with the component.

## Finding a Fault

FullFlow compiles a model, so a breakpoint or a `print` in a component is hardly
ever reached. Solve with `compile=False`, and every evaluation runs in Python.
It gives the numbers of a normal solve, more slowly:

```python
SteadyState(network).solve(compile=False)
```

## Before the First Solve

1. `name` and `network` are the first arguments, and `__init__` calls
   `self.setup()`.
2. The equations read inputs with `.value`.
3. Outputs are given new values, not new States.
4. Equations with no storage are in `balances`, and storage is in `dynamics`.
5. A three-entry `dynamics` stores the quantity that is kept, such as mass or
   energy.
6. Each unknown has a first value that makes sense, and bounds where it has
   limits.
7. `SteadyState(network).static_evaluate()` runs without an error. It evaluates
   the model once and solves nothing.
