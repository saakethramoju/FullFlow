# FullFlow

[![PyPI version](https://img.shields.io/pypi/v/fullflow)](https://pypi.org/project/fullflow/)
[![Python](https://img.shields.io/pypi/pyversions/fullflow)](https://pypi.org/project/fullflow/)
[![Downloads](https://img.shields.io/pypi/dm/fullflow)](https://pypi.org/project/fullflow/)
[![License](https://img.shields.io/github/license/saakethramoju/FullFlow)](https://github.com/saakethramoju/FullFlow)
[![Build](https://github.com/saakethramoju/FullFlow/actions/workflows/check.yml/badge.svg)](https://github.com/saakethramoju/FullFlow/actions)

FullFlow is a Python-native framework for building and solving fluid, thermal,
propulsion, control, and transient network models.

The package is designed around the way engineering system models are usually
assembled: a network contains components, components share states, and solvers
adjust selected states until component equations, balances, and dynamic residuals
are satisfied. FullFlow is not a Navier-Stokes CFD solver. It is a
lumped/network modeling framework for systems such as feed systems, tanks, valves,
pipes, pumps, turbines, thrust chambers, heat exchangers, regenerative cooling circuits,
pressurization systems, virtual test stands, and controller-driven startup sequences.

## Installation

You need one Python version. If your project uses Python 3.11, 3.12, 3.13, or
3.14, use that environment. For a new project, choose Python 3.14.

Run this command in your project's Python environment on Windows, Linux, or
macOS (Apple silicon or Intel).

```sh
pip3 install fullflow
```

Pip installs the dependencies, and FullFlow selects the solver automatically.

## Required and optional dependencies

Use Python 3.14 for new installations. FullFlow accepts Python 3.11 through 3.14.
The upper limit is in place because h5py, used for HDF5 export, does not yet
publish wheels for Python 3.15.

| Core dependency | Used for |
| --- | --- |
| `numpy>=1.26` | Numerical arrays and math |
| `scipy>=1.11` | Solving equations, numerical differentiation, and interpolation |
| `rich>=13.7` | Terminal diagnostics |
| `h5py>=3.10` | HDF5 result export |
| `fullplot>=2.0.0` | Traces and map generation |

On standard CPython, FullFlow installs `llvmlite` for faster solves on the
platforms below. Its wheels include LLVM.

| Platform | Python versions | Compiler dependency |
| --- | --- | --- |
| Windows x64, Linux x64 or ARM64, Apple silicon | 3.11–3.14 | `llvmlite>=0.46` |
| Windows ARM64 | 3.12–3.14 | `llvmlite>=0.46` |
| Intel Mac | 3.11–3.13 | `llvmlite>=0.44,<0.46` |

For example, on an Intel Mac with Python 3.14, the standard install runs your
model with the Python solver. Windows ARM64 also uses the Python solver on 3.11.

For fluid properties, `fullflow[thermo]` adds `thermoprop>=2.0.0`. The
`fullflow[examples]` extra includes ThermoProp and `matplotlib>=3.8`.
You can also use your own property backend through `Lookup`.

## Design philosophy

FullFlow follows a small set of rules:

1. A model is a `Network`.
2. A variable is a `State`.
3. A physical device, correlation, controller, sensor, or helper is a `Component`.
4. A steady-state solve drives residuals and derivatives to zero.
5. A transient solve integrates dynamic equations and closes algebraic equations implicitly.
6. Tabular data, property packages, test data, command schedules, and maps should be usable from Python without a special input-file language.

The built-in component catalog is only a starting point. Any user can create a
custom component by subclassing `Component`, declaring normal Python constructor
arguments, calling `self.setup()`, and exposing equations through
`evaluate_states()`, `balances`, and `dynamics`. Custom components participate in
the same steady-state, transient, export, and diagnostic workflows
as built-in components.

The API is intentionally direct.  A user can build a model in normal Python:

```python
from fullflow import *

PipeNetwork = Network("Pipe Network")

source_pressure = State(5.0e5)
node_pressure = State(3.0e5)
density = State(1000.0)
friction_factor = State(0.02)
mass_flow = State(0.1)

Pipe = DarcyWeisbach(
    "Feed Line",
    PipeNetwork,
    mass_flow=mass_flow,
    upstream_pressure=source_pressure,
    downstream_pressure=node_pressure,
    length=5.0,
    hydraulic_diameter=0.0127,
    density=density,
    cross_sectional_area=1.27e-4,
    friction_factor=friction_factor,
)

solution = SteadyState(PipeNetwork).solve(verbose=True)
```

For a broader reference on network, component, and state behavior, see
**[SYSTEM.md](src/fullflow/System/SYSTEM.md)**.

## Core concepts

### State

`State` holds a scalar value or a fixed-shape numeric array. Scalar States
represent pressures, mass flows, commands, solver variables, and integrated
quantities. Array-valued States are particularly useful for calculated
distributions; independently solved cells can instead be grouped with
`StateArray`, described after derived-State math below.

```python
from fullflow import State

pressure = State(2.0e6)
temperature = State(300.0)
mass_flow = State(0.1, bounds=(0.0, None))
unassigned_output = State()
```

Use `.value` when a component needs the current numeric value:

```python
print(pressure.value)
pressure.value = 2.5e6
```

An unassigned state raises `UnassignedStateError` when its value is requested
before a component has calculated it. This is useful for optional component
outputs because missing model wiring is detected instead of silently replaced
with zero.

Most component constructors also accept plain Python values. `self.setup()`
wraps those values in `State` objects so component equations can consistently
use `.value`:

```python
Pipe = DarcyWeisbach(
    "Pipe",
    network,
    length=5.0,                 # stored as State(5.0)
    density=density,            # existing State is preserved
    mass_flow=mass_flow,
    upstream_pressure=P1,
    downstream_pressure=P2,
    hydraulic_diameter=0.01,
    cross_sectional_area=7.85e-5,
    friction_factor=0.02,
)
```

#### State math and live derived states

Arithmetic between states returns another `State`. The result is a live derived
expression, not a one-time numeric copy:

```python
area = State(0.0039)
density = State(1000.0)
mass_flow = State(4.0)

velocity = mass_flow / (density * area)
dynamic_pressure = 0.5 * density * velocity**2

print(velocity.value)

mass_flow.value = 5.0
print(velocity.value)  # updates automatically
```

FullFlow supports the common arithmetic operators:

```python
sum_state = a + b
difference = a - b
product = a * b
ratio = a / b
power = a**2
magnitude = abs(a)
negative = -a
```

It also provides state-aware math helpers that preserve the dependency graph:

```python
speed_of_sound = (gamma * gas_constant * temperature).sqrt()
log_pressure = pressure.log()
limited_command = command.clip(0.0, 1.0)
maximum_value = State.maximum(a, b)
minimum_value = State.minimum(a, b)
```

Other helpers include `exp`, `log10`, `sin`, `cos`, `tan`, inverse and
hyperbolic functions, angle conversion, `floor`, `ceil`, `hypot`, and related
operations.

Use `<<=` when a state must be created first and connected to an expression
later:

```python
mixture_ratio = State(2.0)  # startup fallback
mixture_ratio <<= oxidizer_mass_flow / fuel_mass_flow
```

This mutates the existing `mixture_ratio` object so every component that already
references it remains connected. It is equivalent to
`mixture_ratio.derive_from(...)`.

A derived state:

- is recomputed from its source expression,
- cannot be assigned with `state.value = ...`,
- is not a valid independent solver iteration variable,
- may retain its previous stored value as a startup fallback until the expression
  can first be evaluated.

To preserve a live dependency, use states directly in the expression. Writing
`mass_flow.value / density.value` calculates an ordinary float immediately;
writing `mass_flow / density` creates a derived `State`.

#### Numerical fields and `StateArray`

FullFlow has two ways to represent a distribution. Both expose numerical arrays
through `.value`, so other Components can consume them with NumPy without
unpacking individual cells.

| Representation | What it holds | Typical use | Solver unknowns |
| --- | --- | --- | --- |
| `State(np.ndarray)` | One State whose value is an array of numbers | Mass, aerodynamic loads, heat flux, stiffness | Zero unless declared as a solve variable; nonscalar arrays cannot currently be solver variables |
| `StateArray` | A fixed-shape group of references to individual scalar States | Independently integrated temperatures, pressures, or existing vector components | Only the scalar members declared in equations |

**Calculated fields: one State, many numerical values.** For instance:

```python
import numpy as np
from fullflow import State

mass_distribution = State(np.zeros(40))
aero_forces = State(np.zeros((40, 3)))

mass_distribution.value = np.linspace(0.1, 0.5, 40)
net_force = aero_forces.sum(axis=0)  # live, three-element derived State
first_cell_mass = mass_distribution.at(0)  # live, derived scalar State
```

An array-valued output adds **no independent solver variables** unless the user
declares it in `balances` or `dynamics`. A nonscalar `State` is
*not* a supported solve variable: use `StateArray` when the individual elements
need equations. A calculated field can still change at every nonlinear
iteration because its Component reads the current fluid, thermal, or flight
States and assigns a fresh array in `evaluate_states()`.

**Grouped scalar States: one interface, original members.** `StateArray` keeps
references to its scalar members rather than copying their current numbers:

```python
from fullflow import State, StateArray

vx, vy, vz = State(1.0), State(2.0), State(3.0)
velocity = StateArray([vx, vy, vz])
assert velocity.at(0) is vx
assert np.allclose(velocity.value, [1.0, 2.0, 3.0])

velocity.value = [4.0, 5.0, 6.0]  # updates vx, vy, and vz
cells = StateArray.full((8,), 293.15)  # creates eight separate scalar States
axis = StateArray([0.0, 0.0, 1.0])     # plain numbers become new States
mean_temperature = cells.mean()  # live derived State
```

Grouping does not create or duplicate solver variables. `StateArray.at(i)` and
`StateArray[i]` return the actual scalar member for an individual index; a
slice gives another live `StateArray` view. By contrast, indexing a numerical
`State` with `field[i]` returns a number or array, while `field.at(i)` returns a
live derived State. The array math helpers `sum(axis=...)`, `mean(axis=...)`,
and elementwise arithmetic create live derived States for either representation.
For general NumPy calculations inside `evaluate_states()`, work with `.value`.

**Live vector and matrix math.** `State` and `StateArray` support `@` for
matrix products, `.T` for transpose, `.dot(...)`, `.cross(...)`, and
`.norm(axis=None, keepdims=False)`. These operations return derived States,
so changes to their inputs are reflected when their values are read. `StateArray`
also supports powers and absolute values. NumPy shape rules apply.

```python
rotation = State(np.eye(3))
force = StateArray([State(1.0), State(2.0), State(3.0)])
arm = StateArray([State(0.0), State(0.5), State(0.0)])

force_inertial = rotation @ force
moment = arm.cross(force)
magnitude = force.norm()

result = StateArray([State(0.0), State(0.0), State(0.0)])
result <<= force_inertial + moment
```

`StateArray <<= expression` connects each existing scalar member to the matching
component of an array expression; it does not allocate solver unknowns. The
expression must have exactly the same shape as the target group. Derived members
are read-only and cannot be used as independent solve variables. Use ordinary
`.value = values` for a calculated output that must be assigned each evaluation.
See [`examples/arrays/3vector_math.py`](examples/arrays/3vector_math.py).

**Grouped equations: concise declarations, scalar solver internals.** A thermal
Component may create its temperatures with `StateArray.full` and declare one
grouped dynamics entry:

```python
self.temperature = StateArray.full(8, 293.15)
self.temperature_rate = State(np.zeros(8))

# In evaluate_states():
self.temperature_rate.value = self.heat_input.value / self.capacity.value

# In dynamics:
return [(self.temperature, self.temperature_rate)]
```

This expands into eight scalar dynamic equations. The derivative source must
have exactly the same shape as the group, and can be a numeric array, an
array-valued State, or a callable that returns matching values. Grouped
`balances` follow the same shape rule for algebraic residuals. Scalar
broadcasting, duplicate or overlapping equation ownership, and attempts to
solve directly for a nonscalar `State` raise errors instead of silently
altering the physical system. If 200 temperatures have separate energy
balances, they are 200 physical degrees of freedom regardless of how they're
grouped; 200 *calculated* mass cells add none.

**Mutation and history.** Numerical fields have a fixed shape after their first
assignment. Replace `field.value` with a newly calculated array in a
Component; indexing assignment uses copy-on-write, and assigning to derived
States is prohibited. `StateArray.value = values` checks the full array before
updating its members (including bounds and repeated references). Snapshots,
accepted-step histories, and linearization retain correct individual values.

**HDF5 and plotting.** With `history="full"`, FullFlow writes both kinds of
fields to native numeric HDF5 datasets, with **time on axis 0**:

```text
mass_distribution     (time, station)
temperature           (time, station)
aero_forces           (time, station, xyz)
```

The field's coordinate array (such as `stations`) can be another Component
State. FullFlow records time-axis metadata but does not guess spatial
coordinates or units; supply those explicitly when plotting. With
`history="minimal"`, only the values named in `store` are kept. In FullPlot:

```python
import fullplot as fplt

run = fplt.open("1draining_tank.h5").at("Draining_Tank/transient")
run.map(
    z="components/LOX_Tank/mass_distribution",
    x="time",
    y="components/LOX_Tank/stations",
)
```

Complete runnable examples are
[`1draining_tank.py`](examples/arrays/1draining_tank.py) (calculated mass field
and Layout) and [`2thermal_cells.py`](examples/arrays/2thermal_cells.py)
(grouped temperature dynamics feeding calculated stiffness). From the FullFlow
repository root, run `python examples/arrays/1draining_tank.py` or
`python examples/arrays/2thermal_cells.py` after installing the local packages.
The scripts write `1draining_tank.h5` and `2thermal_cells.h5`, respectively, in
the current directory.

#### Bounds and `keep_feasible`

Bounds belong to the state that may become a solver variable:

```python
pressure = State(
    2.0e6,
    bounds=(1.0e5, 20.0e6),
    keep_feasible=True,
)

mass_flow = State(1.0, bounds=(0.0, None))
```

`None` means unbounded on that side. Bounds can also be changed in place:

```python
mass_flow.set_bounds((0.0, 20.0), keep_feasible=True)
```

Important behavior:

- assigning a numeric value outside the bounds raises immediately,
- bounds affect a solve only when the state is collected as an iteration
  variable through `dynamics`, `balances`, or `Balance`,
- solver steps stay inside the bounds,
- `keep_feasible=True` also keeps the trial points of the backup least-squares
  solver inside the bounds.

Bounds are physical constraints, not substitutes for good initial guesses. A
state should normally begin inside its valid physical domain and reasonably
close to the expected solution.

#### Transient history

During transient solves, FullFlow stores the last accepted values of dynamic
states:

```python
state.previous
state.second_previous
state_array.previous
state_array.second_previous
```

For `StateArray`, history is returned as a NumPy array with the same shape as
`.value`. Before the first accepted step, `previous` is the State's own value,
the one the run starts from, so a component that reads `self.x.previous` needs
no separate path for the start of a run. A State with no value yet has no
`previous` either, and `second_previous` is unavailable until two steps were
accepted.

Component authors normally do not call `store_previous()` themselves. The
transient solver advances history only after a timestep has passed the residual
acceptance check.

### Network

`Network` stores components, balances, tracked variables, sensor
events, sequence state, and the simulation time state.

```python
Engine = Network("Engine")
Engine.time.value = 0.0
```

Important network methods:

- `network.track(name, value, ...)` registers variables for export.
- `network.save(filename)` writes a current network snapshot to HDF5 and returns an organized dictionary.
- `network.snapshot()` captures reusable initial conditions; `network.restore(snapshot)`
  returns the same Network to that operating point.

### Component

A `Component` is any named piece of physics, empirical behavior, control logic,
instrumentation, or helper logic that belongs to a network. Built-in components
and user-written components follow the same contract:

- `evaluate_states()` calculates outputs and residual quantities from the current
  state values,
- `balances` declares algebraic closure equations,
- `dynamics` declares storage, inertia, capacitance, or other differential
  equations,
- `pre_evaluation()` performs work that must occur before ordinary component
  evaluation,
- `self.setup()` converts constructor arguments into FullFlow attributes and
  registers the component.

The complete custom-component pattern is described in the next section.

### Balance

`Balance` is a lightweight user-defined algebraic equation. Use it when one
extra closure equation is needed but a dedicated component would add no useful
structure.

```python
area = State(1.0e-4, bounds=(1.0e-8, None))

AreaBalance = Balance(
    "Target Mass Flow",
    network,
    variable=area,
    function=branch.mass_flow - target_mass_flow,
)
```

The solver varies `area` until the residual is zero. The variable must be an
assignable, non-derived state-like object. Do not use a `Balance` variable that
is already owned by a component `dynamics` or `balances` equation.

### Time derivatives

Every numeric State, `StateArray`, Lookup or Map output and derived expression
has a live, read-only `.derivative`: its rate of change over time. You can
chain it, track it, export it and use it in your equations, in `dynamics`,
`balances`, `Balance` functions and component code:

```python
acceleration = velocity.derivative
jerk = velocity.derivative.derivative
network.track("acceleration", acceleration)

# An equation that reads a rate: the inertia of the liquid in a line
head = State()
head <<= density * g * height + density * length * flow.derivative / area
```

A `Balance` can be written with the rate of its own unknown. It is then the rate
equation of that unknown, which keeps its value through a Sequence switch and
through `Transient.initialize()` while its rate changes there, as a State that is
integrated in `dynamics` does:

```python
# R * flow + L * d(flow)/dt = head: the flow follows the head with the time L / R
Balance("Momentum", network, variable=flow, function=head - R * flow - L * flow.derivative)
```

What the rate means:

- **Transient runs.** The rate matches the way FullFlow steps through time.
  With the default method it is the change over the last step divided by the
  step size, `(q_new - q_old) / dt`, worked out together with the rest of the
  step. So an equation that reads a rate is solved in one piece with everything
  else, and the rates get more accurate as `dt` gets smaller. A State you
  integrate in `dynamics` reports exactly the rate you declared.
- **Start of a run and right after events.** There is no previous step to
  compare with at `t0`, or just after a Sequence switch, a Sensor trigger or a
  time breakpoint. FullFlow then estimates the rate from a few small look-ahead
  steps that it throws away afterwards. A sudden jump in a value never shows up
  as a huge spike in its rate.
  A Sequence function or a Sensor line that reads a rate reads this estimate at
  `t0`.
- **Steady state.** In a plain `SteadyState.solve()` or `static_evaluate()` every
  rate is 0, and `network.time.derivative` is 1. In a steady-state time sweep (`dt=` and
  `t_final=`), quantities report how fast they change between sweep points.
- **Linearization.** `linearize()` works with equations that read rates. See
  [LINEARIZATION.md](src/fullflow/Solvers/LINEARIZATION.md#equations-that-read-rates).
- **Errors.** A rate that cannot be computed (for example a non-numeric value,
  or a model that was never solved) raises `DerivativeError` instead of
  returning a made-up number.

Three examples show it at work: `examples/transient/31cruise_control.py`,
`examples/transient/32stock_market.py` and
`examples/transient/33predator_prey.py`.

Models that never use `.derivative` run exactly as fast as without it. See
[TRANSIENT_SOLVER.md](src/fullflow/Solvers/TRANSIENT_SOLVER.md#time-derivatives)
for details.

## Writing custom components

FullFlow is intentionally designed so users can create new components without
modifying the solver or learning a separate equation language. A custom
component is an ordinary Python class derived from `Component`.

### Smallest useful component

This restriction has inputs and one calculated output, but no solve equation of
its own:

```python
import math
from fullflow import Component, Network, State


class SquareLawRestriction(Component):
    def __init__(
        self,
        name: str,
        network: Network,
        upstream_pressure: State,
        downstream_pressure: State,
        density: State,
        area: State | float,
        loss_coefficient: State | float,
        mass_flow: State | None = None,
    ):
        self.setup()

    def evaluate_states(self):
        pressure_drop = self.upstream_pressure.value - self.downstream_pressure.value
        density = self.density.value
        area = self.area.value
        loss_coefficient = self.loss_coefficient.value

        if pressure_drop == 0.0:
            self.mass_flow.value = 0.0
        else:
            self.mass_flow.value = (
                math.copysign(1.0, pressure_drop)
                * area
                * math.sqrt(2.0 * density * abs(pressure_drop) / loss_coefficient)
            )
```

The component can immediately be connected to built-in components:

```python
Restriction = SquareLawRestriction(
    "Feed Restriction",
    network,
    upstream_pressure=source_pressure,
    downstream_pressure=node_pressure,
    density=liquid_density,
    area=1.0e-4,
    loss_coefficient=4.0,
)

Node = Volume(
    "Node",
    network,
    pressure=node_pressure,
    mass_flow_in=Restriction.mass_flow,
)
```

### What `self.setup()` does

Call `self.setup()` directly from the custom component constructor. The
constructor must have `name` and `network` parameters.

```python
class MyComponent(Component):
    def __init__(self, name, network, input_a, coefficient=1.0, output=None):
        self.internal_flag = False
        self.setup()
```

`self.setup()`:

1. stores `self.name` and `self.network`,
2. registers the component with the network,
3. inspects the subclass constructor signature,
4. creates one component attribute for each constructor argument other than
   `self`, `name`, and `network`,
5. preserves existing `State` objects,
6. converts state-like objects such as `LookupAttribute` into connected state
   views through `as_state()`,
7. preserves references to existing Components without copying or wrapping
   them in a `State`,
8. makes a `StateArray` of every input that is written as one, as described in
   [Inputs written as a `StateArray`](#inputs-written-as-a-statearray),
9. wraps other values, including strings, booleans, numeric constants, and
   `None`, in `State` objects,
10. attaches diagnostic labels such as `Component Name:attribute`.

Therefore:

```python
coefficient=1.0
```

becomes:

```python
self.coefficient.value == 1.0
```

and:

```python
output=None
```

becomes an unassigned output state that `evaluate_states()` can later fill:

```python
self.output.value = calculated_value
```

Initialize internal flags, caches, or residual placeholders before
`self.setup()` when they are not constructor arguments. Ordinary constructor
arguments should not be manually copied to attributes; `self.setup()` does that
work.

#### Inputs written as a `StateArray`

Write an input as a `StateArray` in the constructor, and `self.setup()` makes it
one however it is given. The body of the constructor stays `self.setup()`.

```python
class Thruster(Component):
    def __init__(
        self,
        name: str,
        network: Network,
        thrust: State,
        direction: StateArray[3] = (0.0, 0.0, 1.0),
        position: StateArray[3] = (0.0, 0.0, 0.0),
        alignment: StateArray[3, 3] = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        force: StateArray[3] = None,
        moment: StateArray[3] = None,
    ):
        self.setup()

    def evaluate_states(self):
        self.force.value = self.thrust.value * (self.alignment.value @ self.direction.value)
        self.moment.value = np.cross(self.position.value, self.force.value)
```

| Input is written as | `self.x` is |
| --- | --- |
| `StateArray[3]` or `StateArray[3, 3]` | Always a `StateArray` of that size |
| `StateArray` | A `StateArray` with the size of what is given. Left out, it is one empty `State`, like any other input |
| Anything else, such as `State`, `float` or `list[Component]` | As in the list above |

For an input that is written as a `StateArray`:

| Given | Becomes |
| --- | --- |
| Numbers, in a tuple, a list or a NumPy array | A new `State` for each number |
| A list with States in it | Those same States, and a new one for each number |
| A `StateArray` | The same object, so it stays connected |
| One `State` holding an array, or an expression such as `2 * velocity` | States that follow it |
| Nothing, where a size is written | Empty States for `evaluate_states()` to fill |
| The wrong size, or one empty `State` | An error with the name of the component and the input |

So `self.force[0]` is always a `State`. It can be tracked, connected or set by
itself, also before it has a value.

Three things to know:

- An input that follows a `State` or an expression can only be read. Give an
  output a `StateArray`, or leave it out.
- Do not use a `State` or a `StateArray` as a default, such as
  `offset: StateArray[3] = StateArray.full(3, 0.0)`. Python makes a default
  once, so every component would share it. Use plain numbers, such as
  `(0.0, 0.0, 0.0)`.
- `StateArray | None`, `Optional[StateArray[3]]` and
  `Annotated[StateArray[3], "m"]` are read the same way, also in a file that
  starts with `from __future__ import annotations`. A list or a dict of
  StateArrays, such as `list[StateArray]`, is kept as it is given.

Do not replace a connected output state during evaluation:

```python
# Correct: preserves every connection to this State
self.mass_flow.value = calculated_mass_flow

# Usually wrong: replaces the object and breaks existing connections
self.mass_flow = State(calculated_mass_flow)
```

### Printing a Component

`print(component)` writes a table with the name, the kind and the value of each
attribute, and its bounds where it has any:

```text
                           Component Main Line (Pipe)

  Attribute          Kind               Value                        Bounds
 ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  upstream           Component          Tank A (Tank)
  pressure           State              2.5e+06                      0 to 1e+07
  mass_flow          State              empty                        at least 0
  position           StateArray[3]      [0, 0, 1.2]
  inertia            StateArray[3, 3]   [[120.5,     0,     0],
                                         [    0, 120.5,     0],
                                         [    0,     0,  3.25]]
  wall_temperature   StateArray[40]     min 280, max 320, mean 300
  velocity           State, derived     empty
```

The rows are the attributes that a result holds for the component. Its name,
its network, names that start with an underscore and
`ignored_export_attributes` are left out. `empty` is a State with no value yet,
and `derived` one that follows an expression. A large array is written as its
smallest, largest and mean values. In a terminal the table is in color and as
wide as the terminal; anywhere else, such as in a log file, it is plain text.
`rich.print(component)` prints the same table.

### Referencing other Components

A custom Component can receive an existing Component directly through its
constructor. `self.setup()` keeps the original object, so its live States and
outputs can be used without duplicating the Component or its equations.
For example, given an existing `FuelTank` registered in `network`:

```python
class Vehicle(Component):
    def __init__(self, name, network, fuel_tank, dry_mass, total_mass=None):
        self.setup()

    def evaluate_states(self):
        self.total_mass.value = self.dry_mass.value + self.fuel_tank.mass.value


VehicleModel = Vehicle("Vehicle", network, fuel_tank=FuelTank, dry_mass=100.0)
```

Both Components must belong to the same Network. For two-way coupling, use
shared States or assign the reverse reference after constructing both objects;
FullFlow preserves these identities through checkpoints and timestep retries.
The physical coupling still comes from the Components' equations, not from the
reference itself. See
[`examples/transient/5component_coupling.py`](examples/transient/5component_coupling.py)
for a draining tank coupled to vertical vehicle motion.

### `evaluate_states()`

The solver calls `evaluate_states()` repeatedly:

- during equation discovery,
- during static evaluation,
- for every nonlinear residual evaluation,
- several times per residual call when derived outputs need to settle,
- after a solution is accepted so exported values are current.

It should calculate deterministic outputs from the current component inputs. It
should not advance time or permanently commit a timestep. The transient solver
handles timestep acceptance and rollback.

A component may store residual helpers as plain numbers or as states. Both of
these are valid:

```python
self.pressure_error = predicted_pressure - self.target_pressure.value
```

or:

```python
self.pressure_error.value = predicted_pressure - self.target_pressure.value
```

The important requirement is that the object returned through `balances` or
`dynamics` resolves to the current numeric residual.

### Algebraic equations with `balances`

Use `balances` for equations with no physical storage or time derivative. Each
entry is:

```text
(iteration_variable, residual_that_should_equal_zero)
```

Example pump curve:

```python
class QuadraticPump(Component):
    def __init__(
        self,
        name,
        network,
        mass_flow,
        density,
        inlet_pressure,
        discharge_pressure,
    ):
        self.pressure_error = 0.0
        self.setup()

    def evaluate_states(self):
        volumetric_flow = self.mass_flow.value / self.density.value
        head = -2.6e5 * volumetric_flow**2 + 40.0
        predicted_pressure = (
            self.inlet_pressure.value
            + self.density.value * 9.80665 * head
        )
        self.pressure_error = predicted_pressure - self.discharge_pressure.value

    @property
    def balances(self):
        return [(self.mass_flow, self.pressure_error)]
```

At steady state and at every transient timestep, FullFlow varies `mass_flow`
until:

```text
predicted_pressure - discharge_pressure = 0
```

Component balances may return several equations:

```python
@property
def balances(self):
    return [
        (self.variable_1, self.residual_1),
        (self.variable_2, self.residual_2),
    ]
```

### Direct dynamic equations

Use `dynamics` for real storage, inertia, capacitance, thermal mass, rotor
inertia, actuator motion, or another differential equation.

The two-entry form is:

```text
(integrated_state, derivative)
```

Example tank level:

```python
class SimpleTank(Component):
    def __init__(self, name, network, level, area, volume_flow_out):
        self.level_dot = 0.0
        self.setup()

    def evaluate_states(self):
        self.level_dot = -self.volume_flow_out.value / self.area.value

    @property
    def dynamics(self):
        return [(self.level, self.level_dot)]
```

This means:

```text
d(level)/dt = level_dot
```

In a steady-state solve, FullFlow varies `level` until `level_dot = 0`. In a
transient solve, `level` is integrated implicitly with backward Euler.

### Separate iteration and stored states

Thermodynamic systems often have one variable that is convenient for nonlinear
iteration and another quantity that must be conserved. FullFlow supports:

```text
(iteration_state, integrated_stored_state, derivative)
```

For example:

```python
class GasStorage(Component):
    def __init__(
        self,
        name,
        network,
        pressure,
        density,
        volume,
        mass,
        mass_flow_in,
        mass_flow_out,
    ):
        self.mass_dot = 0.0
        self.setup()

    def evaluate_states(self):
        # The property lookup makes density depend on pressure.
        self.mass.value = self.density.value * self.volume.value
        self.mass_dot = self.mass_flow_in.value - self.mass_flow_out.value

    @property
    def dynamics(self):
        return [(self.pressure, self.mass, self.mass_dot)]
```

This tuple means:

- the solver varies `pressure`,
- the component/property model computes the corresponding stored `mass`,
- FullFlow conserves mass using `d(mass)/dt = mass_dot`.

For steady state, the solver varies `pressure` until:

```text
mass_dot = 0
```

For a transient timestep, it varies the new pressure until the pressure-dependent
new mass satisfies:

```text
mass_new - mass_previous - dt * mass_dot_new = 0
```

This is the standard pattern used when pressure or temperature is numerically
convenient but mass, internal energy, momentum, or another extensive quantity is
the true conserved storage state.

The three members have distinct roles:

| Tuple member | Purpose |
| --- | --- |
| `iteration_state` | Independent unknown adjusted by the nonlinear solver. Must have an initial guess and may have bounds. |
| `integrated_stored_state` | Quantity whose accepted history is stored in `previous` and integrated by backward Euler. |
| `derivative` | Current new-time rate of change of the stored quantity. |

### `pre_evaluation()`

`pre_evaluation()` runs before ordinary residual-state evaluation. Most physical
components do not need it. It is useful for components that must prepare inputs
before the rest of the network evaluates, such as:

- property lookups,
- command schedules,
- sensors and test-data anchoring,
- components that lazily initialize an external object.

```python
class PreparedComponent(Component):
    def __init__(self, name, network, command, output=None):
        self.setup()

    def pre_evaluation(self):
        # Prepare command-dependent input state before evaluate_states passes.
        pass

    def evaluate_states(self):
        self.output.value = self.command.value
```

### Transient-only components and timestep context

A controller, command source, or procedure component can opt out of ordinary
steady-state evaluation:

```python
class MyController(Component):
    TRANSIENT_ONLY = True
```

Such a component remains active in transient solves but is skipped by steady
state.

Components can read the current trial timestep from the public `dt` property:

```python
dt = self.dt
```

It is zero during initialization and zero-duration event reconciliation, and
may retain its last value after a transient solve completes. Components that override
`set_transient_context()` must still call `super().set_transient_context(dt=dt)` to preserve the property.

This is useful for rate limits and discrete-time behavior. Remember that a trial
step can fail and be retried, so permanent state changes should not be committed
inside a residual evaluation.

### Export control

By default, component attributes are available to diagnostics and result export.
Custom components can suppress large internal objects:

```python
@property
def ignored_export_attributes(self):
    return super().ignored_export_attributes | {"large_table", "cache"}
```

They can also expose additional clean export names without duplicating runtime
states:

```python
@property
def export_attributes(self):
    return {"pressure_ratio": self.outlet_pressure / self.inlet_pressure}
```

### Equation ownership and model consistency

FullFlow constructs the nonlinear unknown vector from:

1. the first state in every active `dynamics` tuple,
2. the first state in every active component `balances` tuple,
3. the variable of every active user `Balance` object.

Important rules:

- each solver variable should represent one independent model degree of freedom,
- a user `Balance` variable cannot also be owned by component dynamics or a
  component balance,
- derived states cannot be iteration variables,
- the solve must have at least as many residuals as variables,
- overdetermined systems are allowed; SciPy's least-squares path can minimize
  more residuals than variables,
- an underdetermined system usually means a missing closure equation,
- every iteration variable needs a physically reasonable initial value,
- FullFlow automatically scales algebraic equations so units alone do not
  determine their numerical weight; equations must still be physically meaningful.

### Custom-component checklist

Before solving a new component, verify:

1. `name` and `network` are the first constructor arguments.
2. `self.setup()` is called directly from `__init__`.
3. constructor inputs and outputs are read through `.value` inside equations.
4. output state objects are updated, not replaced.
5. algebraic equations are in `balances`.
6. actual storage or inertia equations are in `dynamics`.
7. three-entry dynamics conserve the correct stored quantity.
8. iteration variables have initial guesses and useful physical bounds.
9. residual equations express the intended physical constraints.
10. `static_evaluate()` works before attempting a nonlinear solve.

## Solver mathematics and numerical behavior

FullFlow has two public nonlinear solvers:

```python
SteadyState(network).solve(...)
Transient(network).solve(dt=..., t_final=...)
```

Both solvers use the same component equations and the same state-bound system.
The difference is how dynamic equations are turned into residuals.

### Unknowns and residuals

A nonlinear solve starts with an unknown vector:

```text
x = [x1, x2, ..., xn]
```

Each element corresponds to an iteration state collected from component
`dynamics`, component `balances`, or user `Balance` objects.

A residual is a numeric equation error that should be zero. For example:

```text
mass-flow residual       = mdot_in - mdot_out
pressure-match residual  = P_predicted - P_target
choking residual          = M_throat - 1
```

After writing a trial vector `x` into the network, FullFlow evaluates all
components and constructs:

```text
r(x) = [r1(x), r2(x), ..., rm(x)]
```

A perfect solution has `r(x) = 0`. FullFlow verifies the scaled residuals
before accepting a solution. A steady-state solve that uses SciPy must also
terminate successfully; transient steps can accept an already-converged trial without
further nonlinear iterations.

The number of residuals must be at least the number of unknowns:

```text
m >= n
```

- `m = n` is a square nonlinear system.
- `m > n` is overdetermined and may be handled by least squares.
- `m < n` is underdetermined and FullFlow raises a setup error.

### Nonlinear solvers and automatic equation scaling

Both solvers first work out an order in which every component runs once per
residual evaluation, from the States each component reads and writes. They then
solve with Newton's method and Broyden updates, building the Jacobian by finite
differences and reusing it across iterations and timesteps. Every accepted point
is checked by evaluating the model again; a missed dependency makes FullFlow
work out the order again and repeat the solve. When this cannot converge, a
general solver takes over: `SteadyState` uses `scipy.optimize.least_squares`
with the trust-region reflective method, and transient steps use safeguarded
Newton/Broyden with backtracking, then SciPy. The general solvers evaluate
components until they settle (see below).

The SciPy solver minimizes a least-squares objective:

```text
F(x) = 1/2 * sum(r_scaled_i(x)^2)
     = 1/2 * ||r_scaled(x)||²
```

This supports square and overdetermined systems, including systems with state
bounds. For a system with an exact root, both solver paths seek the same zero
of the equations.

FullFlow automatically determines scales for algebraic equations using
Jacobian sensitivities to the iteration variables. It uses scaled residuals for
numerical convergence, with safeguards that prevent extremely large sensitivity
estimates from overwhelming other equations. The scales remain fixed during a
nonlinear solve and are refreshed when required by changes in the model or its
operating mode.

For example, users can write a pressure balance directly:

```python
pressure_residual = predicted_pressure - target_pressure
```

No manual division by a pressure reference is required. The physical equation
and its raw residual remain available in diagnostics and exported results.
Numerical scaling does not prescribe the physical accuracy of an equation;
inconsistent overdetermined systems may also have different least-squares
solutions under different weightings.

### Jacobian

The Jacobian describes how every residual changes with every unknown:

```text
Jij = partial ri / partial xj
```

In matrix form:

```text
          x1       x2             xn
r1    dr1/dx1  dr1/dx2   ...   dr1/dxn
r2    dr2/dx1  dr2/dx2   ...   dr2/dxn
...      ...      ...             ...
rm    drm/dx1  drm/dx2   ...   drm/dxn
```

The solvers use this local sensitivity information to choose steps and estimate
equation scales. FullFlow does not require analytic Jacobians or special metadata
from custom components. Numerical derivatives are estimated by finite differences.

A one-sided difference estimates a Jacobian column as:

```text
J[:, j] ~= [r(x + h ej) - r(x)] / h
```

and a central difference as:

```text
J[:, j] ~= [r(x + h ej) - r(x - h ej)] / (2h)
```

where `ej` selects one unknown and `h` is a suitable perturbation, adjusted
as needed near bounds.

FullFlow picks the difference formula by itself. Unknowns that do not affect
each other's equations are perturbed together, so a large sparse network needs
only a few residual evaluations per Jacobian. After time-commanded mode
changes FullFlow uses one-sided differences, which handle the sudden change
better. The solvers also scale the unknowns; this is separate from the
automatic equation scaling above.

### Derived-state settling inside each residual call

One residual evaluation can require several component passes because components
are connected sequentially:

```text
pressure -> property lookup -> density -> flow branch -> node balance
```

Before solving, FullFlow runs component `pre_evaluation()` hooks and discovers
the active equations. Normally each component then runs once per trial `x`, in
dependency order, and only mutually dependent components are iterated. When no
such order can be used, for every trial `x`, it:

1. writes `x` into the iteration states,
2. calls component `evaluate_states()` methods,
3. repeats component evaluation until non-iteration states stop changing
   (at most five passes),
4. restores iteration states if a component attempted to overwrite them,
5. collects the residual vector.

This inner settling process is different from the outer nonlinear solver
iteration.

### Static evaluation

Static evaluation performs steps 2 through 4 without adjusting any iteration
variable:

```python
SteadyState(network).static_evaluate(verbose=True)
```

Use it to:

- verify that all required inputs are assigned,
- inspect lookup outputs,
- catch invalid property calls,
- confirm component evaluation order,
- debug a model before nonlinear solving,
- evaluate a pure input-to-output calculator network.

### Steady-state equations

For a component algebraic balance:

```python
(variable, residual)
```

steady state drives:

```text
residual = 0
```

For either dynamic form:

```python
(state, derivative)
```

or:

```python
(iteration_state, integrated_state, derivative)
```

steady state drives:

```text
derivative = 0
```

Therefore steady state is a trim of the dynamic model. A volume reaches zero
mass and energy accumulation, a rotor reaches zero acceleration, and a thermal
solid reaches zero temperature rate.

The steady residual vector is ordered as:

```text
1. component dynamic derivative residuals
2. component algebraic balance residuals
3. user Balance residuals
```

A normal solve is:

```python
solution = SteadyState(network).solve(
    rtol=1e-2,
    verbose=True,
)
```

For a more detailed explanation of steady-state solving,
residual evaluation, diagnostics, and solver settings, see
**[STEADY_STATE_SOLVER.md](src/fullflow/Solvers/STEADY_STATE_SOLVER.md)**.

The steady solver sequence is:

1. prepare the network,
2. run pre-evaluation and discover equations,
3. collect unknowns, initial values, and bounds,
4. evaluate the initial residual,
5. determine automatic equation scales and solve with Newton, or with SciPy
   least squares when Newton cannot converge,
6. require `max(abs(scaled_residual)) <= rtol`,
7. write the accepted solution values back to the network,
8. settle derived states again,
9. export and return the final network state.

### Implicit transient equations

FullFlow uses backward Euler. For:

```python
(state, derivative)
```

the physical equation is:

```text
dy/dt = f(y, z, t)
```

and one timestep from `tn` to `tn+1` solves:

```text
y(n+1) - y(n) - dt * f(y(n+1), z(n+1), t(n+1)) = 0
```

The derivative is evaluated at the new time and new state, which makes the
method implicit. Algebraic variables `z(n+1)` are solved simultaneously with the
dynamic states.

For the three-entry form:

```python
(iteration_state, integrated_state, derivative)
```

The timestep solver varies the new `iteration_state`, the component computes
the corresponding new `integrated_state`, and FullFlow solves:

```text
integrated_state(n+1)
- integrated_state(n)
- dt * derivative(n+1)
= 0
```

This is why a fluid volume can iterate pressure while conserving mass, or
iterate temperature while conserving internal energy.

For additional discussion of the transient solver, timestep retries,
accepted-state history, events, numerical controls, and the full API,
see **[TRANSIENT_SOLVER.md](src/fullflow/Solvers/TRANSIENT_SOLVER.md)**.

### Transient residual scaling

FullFlow normalizes internally generated backward-Euler integration residuals
separately from algebraic equations. For each integrated dynamic equation it uses:

```text
scale = max(
    abs(state_new),
    abs(state_previous),
    abs(dt * derivative_new),
    1
)
```

and returns:

```text
r_dynamic = (
    state_new
    - state_previous
    - dt * derivative_new
) / scale / dt
```

Dividing by `dt` prevents a smaller timestep from accepting an unchanged state
simply because its expected change is small. These integration rows are not
scaled a second time.

Component algebraic balances, user `Balance` equations, and forced-steady
derivative equations receive automatic Jacobian-based scaling. The timestep
acceptance check applies `rtol` to the combined scaled residual vector, while
physical residuals are retained for reporting and export.

### One transient timestep

For each requested timestep, FullFlow:

1. selects the next time, respecting known command and abort breakpoints,
2. restores the last accepted state as the initial new-time guess,
3. sets `network.time` and applies sequence commands and timestep context,
4. evaluates the predictor and the active residual equations,
5. accepts an already-converged predictor or solves the coupled dynamic and
   algebraic equations using the eligible nonlinear path,
6. independently verifies `max(abs(scaled_residual)) <= rtol`,
7. commits the new state and advances stored history only after acceptance,
8. restores the last accepted state and retries with a smaller timestep if
   convergence fails.

A normal transient call is:

```python
history = Transient(network).solve(
    dt=0.001,
    t_final=0.5,
    rtol=1e-8,
    verbose=True,
)
```

Each step is solved with Newton's method and Broyden updates. When that cannot
converge, the step falls back to SciPy least squares, which is slower but more
forgiving far from the solution. Either way the step is accepted only after the
scaled-residual test passes.

If a timestep fails, FullFlow restores the last accepted state and retries with
half the timestep, up to eight times and never below `dt * 1e-9`.

The nominal timestep may also be shortened to land exactly on:

- `t_final`,
- tabular `Sequence` breakpoints,
- scheduled sequence-abort times.

### Quasi-steady time sweeps with `SteadyState(dt, t_final)`

`SteadyState.solve()` can march through time while forcing dynamic components to
steady state at every time point:

```python
history = SteadyState(network).solve(
    dt=0.01,
    t_final=2.0,
)
```

This uses the transient runtime so time-dependent commands, sequences, sensors,
and exports behave like a time history. However, it is not ordinary transient
integration.

For a normal transient dynamic equation, the residual is:

```text
state_new - state_previous - dt * derivative_new = 0
```

For a dynamic component forced steady in the quasi-steady sweep, the residual is
instead:

```text
derivative_new = 0
```

Thus the network is re-trimmed at every time point. It has no accumulation or
inertia for forced-steady components, regardless of `dt`. The timestep controls
when time-dependent inputs are sampled and when results are saved; it does not
restore the discarded dynamic physics.

Selected components can retain their normal transient integration with
`exceptions`:

```python
SteadyState(network).solve(
    dt=0.01,
    t_final=2.0,
    exceptions=[Rotor, WallNode],
)
```

In that example, all other dynamic components satisfy `derivative = 0` at each
step, while `Rotor` and `WallNode` keep their backward-Euler equations. Results
use the normal transient HDF5 time-history layout.

Use a quasi-steady sweep when commands or boundary conditions change slowly and
the neglected storage/inertia is intentionally assumed instantaneous. Use
`Transient` when startup lag, accumulation, water hammer, thermal soak, rotor
acceleration, actuator motion, or another time-dependent effect matters.

For more on quasi-steady sweeps and their relationship to ordinary
transient integration, see
**[STEADY_STATE_SOLVER.md](src/fullflow/Solvers/STEADY_STATE_SOLVER.md)**
and **[TRANSIENT_SOLVER.md](src/fullflow/Solvers/TRANSIENT_SOLVER.md)**.

### Solver settings

FullFlow chooses its numerical methods by itself. The settings you pass describe
the problem and the output you want, not how to solve it.

| Setting | Used by | What it does | Default |
| --- | --- | --- | ---: |
| `dt`, `t_final` | `Transient`, steady sweeps | Nominal timestep and end time. | required |
| `rtol` | both | Acceptance test on `max(abs(scaled_residual))`. | steady `1e-2`, transient `1e-8` |
| `accuracy` | `Transient` | Largest estimated error of each step, as a fraction of each value. FullFlow then chooses its own steps, and `dt` sets how often results are kept. | none: backward Euler steps of `dt` |
| `ignore_balances` | both | Names of user `Balance` objects to leave out, or `"all"`. | none |
| `static` | `SteadyState` | Evaluate the components once without solving. | `False` |
| `exceptions` | steady sweeps | Components that keep their transient equations. | none |
| `history`, `filename`, `group` | both | What is kept and where results are saved. | `"full"`, none, none |
| `verbose`, `statistics` | both | Printed summaries and per-step progress. | `False` |

The scaled threshold `rtol` is not a universal physical error tolerance. A
smaller value makes every accepted solution tighter at some extra cost.

Everything else about the numerical method is chosen by FullFlow:

- **Method and Jacobian.** Newton with Broyden updates on finite-difference
  Jacobians, with SciPy's trust-region least squares as the backup. FullFlow
  picks the difference formula (see [Jacobian](#jacobian)).
- **Convergence.** The `rtol` acceptance test decides when a solve is
  converged. The backup solver uses fixed internal stopping rules.
- **Coupled components.** Components that depend on each other are evaluated
  together until their values agree. The general solver settles derived states
  in at most five passes.
- **Failed timesteps.** A failed timestep is halved up to eight times, down to
  `dt * 1e-9`.

### Bounds in both solvers

For every iteration variable, FullFlow collects:

```python
state.lower_bound
state.upper_bound
state.keep_feasible
```

Newton steps are kept inside these bounds, and the backup least-squares solver
honors them as well. The same `State` bounds are respected in steady state,
quasi-steady time sweeps and transient runs.

### Invalid trial points

Finite-difference Jacobian estimation can temporarily test an invalid property
state. For example, a pressure-enthalpy flash may fail at a trial point even
though the current solution is valid.

After at least one valid residual has been evaluated, FullFlow can convert later
invalid trial points into a directional penalty residual so the nonlinear solver
can move away from them. The initial model state is not
hidden this way: if the first evaluation is invalid, FullFlow raises the original
configuration/property error so the user can fix the initial condition.

### Practical convergence guidance

When a solve fails:

1. run `static_evaluate()` and fix unassigned or invalid inputs,
2. improve initial guesses,
3. add realistic bounds,
4. inspect raw residuals, scaled residuals, and their labels with
   `verbose=True` or `statistics=True`,
5. check that every unknown has an independent, physically consistent equation,
6. investigate nonsmooth component behavior and operating-mode transitions,
7. reduce transient `dt` when the dynamics require finer time resolution,
8. tighten or loosen `rtol` only after checking equations and initial
   conditions.

## Working with solve results

`SteadyState.solve()`, `SteadyState.static_evaluate()`, and `Transient.solve()`
return ordinary Python dictionaries.
Providing `filename` additionally writes HDF5; omitting it does not change
the returned dictionary.

```python
results = Transient(Flight).solve(
    dt=0.01,
    t_final=120.0,
    history="full",            # default
    filename="flight",         # optional HDF5 export
)

height = results["tracked"]["Altitude [m]"]
apogee = height["max"]
time_of_apogee = height["time_max"]
altitudes = height["values"]   # NumPy array, full or tracked history
times = height["time"]         # NumPy array, full or tracked history
final_mass = results["components"]["Fuel Tank"]["mass"]["final"]
```

Each scalar tracked quantity provides `initial`, `final`, `min`, `max`,
`time_min`, and `time_max`. Extrema are evaluated at **accepted timesteps**;
their timestamps are not automatically precise event times. Full history adds
`time` and `values` arrays to each exported variable and provides the global
`results["time"]` array. Non-scalar values have initial/final snapshots but
no scalar extrema. With `history="tracked"`, only registered tracks retain
time histories; Component and Balance values are retained at the final point.
Steady-state solves return a final snapshot with the same
`tracked` and `components` keys, without a time history.

### Keeping only a few values

When a file holds many runs, most of what a solve can save is not needed. With
`history="minimal"`, a solve keeps only the values you name in `store`, each in
the group you give it:

```python
results = Transient(Flight).solve(
    dt=0.01, t_final=120.0,
    filename="campaign", group="run_0042",
    history="minimal",
    store={
        "inputs": {
            "Drag Coefficient": Rocket.drag_coefficient,       # a State: its value when the solve ends
            "Launch Speed [m/s]": (Rocket.velocity, "initial"),
        },
        "outputs": {
            "Altitude [m]": "max",                             # a word alone: the track of that name
            "Apogee Time [s]": (Rocket.altitude, "time_max"),  # any State with a word
            "Thrust [N]": "trace",                             # the whole history of one value
        },
    },
)

results["outputs"]["Altitude [m]"]      # the same values, in Python
```

| Word | What is kept |
| --- | --- |
| `initial`, `final` | The value when the solve starts, and when it ends |
| `min`, `max` | The smallest and the largest value |
| `time_min`, `time_max` | The time at which the value was smallest, and largest |
| `trace` | Every saved value, with `time` beside it |

- Any State can be named, tracked or not. A State alone keeps `final`.
- The names of the groups are yours. A group may hold groups, and `store` may
  name values with no group at all.
- One name keeps one value. To keep both the largest value and its time, name
  them separately, as above.
- The smallest and largest values are taken over the same points a full history
  saves, so they are those of the full trace. For an array, each element has
  its own.
- A steady solve takes the same argument, without words: each name keeps the
  solved value.
- A solve that fails still keeps, and writes, what it reached. Its
  `results["solver"]["stop_reason"]` holds the error, and the error is raised
  as usual.
- `store` belongs to `history="minimal"`; with another history it is an error.

The file holds those groups and nothing else of the model, so thousands of runs
fit in one file. How the solve went (`success`, `stop_reason`, `final_time` and
the step counts) is kept as attributes of the run's group. No full per-timestep
snapshots are made. Final-point transient linearization remains available;
multi-time linearization requires `history="full"`.

## Consistent transient initialization

Use `Transient.initialize()` when the initial integrated quantities are
prescribed and the remaining algebraic variables need to be solved. Unlike
`SteadyState.solve()`, initialization does not require zero dynamic derivatives
or advance the Network time.

For a dynamic equation `(state, derivative)`, initialization preserves the
State value. For `(variable, state, derivative)`, it preserves the integrated
quantity and can adjust the iteration variable. Derived integrated quantities
must be computable from the supplied States. Algebraic balances remain active.

```python
transient = Transient(network)
transient.initialize(verbose=True, statistics=True)
result = transient.solve(dt=0.01, t_final=1.0, history="tracked")
```

Initialization updates the Network in place and returns `None`. It uses
`rtol=1e-8` by default and restores the original operating point if the
consistency equations cannot be solved. `verbose=True` prints the initialization
summary and Network solution; `statistics=True` prints residual evaluation
progress. Both options default to `False`.

Use `SteadyState.solve()` instead when the initial operating point must be an
equilibrium. The two operations can also be used sequentially when additional
Components are added after an equilibrium solve.

Subsequent solves on the same `Transient` instance recheck initial consistency
after parameter changes or snapshot restoration. When the initial residuals
already satisfy the tolerance, nonlinear optimization is skipped. Without
`initialize()`, `solve()` evaluates the assigned initial values without solving
the consistency equations.

For examples, see
[`examples/transient/6bang_bang_control.py`](examples/transient/6bang_bang_control.py),
[`examples/transient/8flow_mixer.py`](examples/transient/8flow_mixer.py), and
[`examples/transient/25sudden_valve_opening.py`](examples/transient/25sudden_valve_opening.py).

## Reusing Networks for repeated simulations

`Network.snapshot()` captures the current operating point so the same `Network`
can be used for multiple independent cases. `Network.restore(snapshot)` resets
its numerical States, prior-step values, Component runtime fields, controller
memory, Sensor records, State expressions, and bounds. Registered `State` and
`Component` objects retain their identities, so existing connections stay valid.

Create the Network and solver first, then save its initial conditions. If the
initial integrated quantities are prescribed, call `transient.initialize()`
before capturing the snapshot. Restore before *each* case, including the first,
and change only the inputs for that case:

```python
# Flight is an existing Network; Rocket is one of its Components.
# Register the track before capturing the snapshot.
Flight.track("Altitude [m]", Rocket.altitude)

initial = Flight.snapshot()
solver = Transient(Flight)

cases = [(18.0, 0.008), (20.0, 0.010), (22.0, 0.012)]
apogees = []

for speed, drag in cases:
    Flight.restore(initial)
    Rocket.velocity.value = speed
    Rocket.drag_coefficient.value = drag

    result = solver.solve(
        dt=0.02, t_final=4.0,
        history="minimal", store={"Altitude [m]": "max"},
    )
    apogees.append(result["Altitude [m]"])
```

`Flight`, `Rocket`, and the case inputs above are defined by the application.
For a standalone example, run
[`examples/transient/30monte_carlo.py`](examples/transient/30monte_carlo.py).

Both solvers accept `group="flight_01"` with `filename="results"` to keep runs
in one HDF5 file under `<Network>/flight_01/steady_state` or
`<Network>/flight_01/transient`. Omitting `group` keeps the default layout.
The Monte Carlo example solves flights in parallel and saves each flight in its
own group of one file.

The same snapshot pattern works for repeated steady-state solves:

```python
initial = network.snapshot()
steady = SteadyState(network)

for pressure in pressures:
    network.restore(initial)
    tank.pressure.value = pressure
    result = steady.solve(filename=None)
    # Read the relevant entries from result["tracked"] or result["components"].
```

Snapshots are bound to the original Network. They cannot be restored to a
different Network or after topology changes; capture a new snapshot for a
different configuration. Numerical values
can be changed freely between runs. Arbitrary external state, including module
globals, external random generators, or open resource handles, is not
necessarily rewound and must be managed by the application.

What a Component holds in plain attributes comes back as it was: numbers,
names, arrays, lists, dictionaries, sets, a `deque`, and classes of your own
made from these. A list, a dictionary or an array that was changed is filled
again where it lies and stays the same object, so two Components that share
one, such as the two ends of a delay line, still share it after a restore.

A State is the best place for an input that changes from run to run. A custom
Component may also hold numbers and tables as plain attributes, such as
`self.table = np.array(...)`, and a study may change them after `restore()`:

```python
for table in tables:
    network.restore(initial)
    tank.table = table          # or tank.table[:] = table
    result = solver.solve(dt=0.02, t_final=4.0, history="minimal", store={"Level [m]": "final"})
```

FullFlow notices the first change and compiles the model once more. From then
on it reads these values where they are, so changing them costs nothing. This
holds for:

- a number, whole or not, and an array of floats;
- a tuple, a list or a dictionary of these, such as
  `coefficients={"cd": 0.6, "area": 0.2}`;
- the numbers of a settings object, such as `settings.gain`, whether the study
  changes the object or puts another one in its place.

It makes no difference whether the component holds the value as a plain
attribute, was given it as a constructor argument, or a helper object, its
class or a module holds it (`settings.GAIN`). Keep the shape of each array the
same from run to run.

Some values decide what the model does and cannot be read while the code runs:
a name such as `law="sqrt"`, a whole number that sets a size or a loop count,
an array of another shape. FullFlow compiles once for each such value and keeps
the code of the last few, so a study that switches between a handful of choices
compiles each choice once. A value of this kind that is new at every solve is
compiled for at first. After seven solves in a row, the components that read it
are evaluated in Python, and the rest of the model stays compiled.

A text that an expression chooses is not such a value. In
`LABEL <<= lambda: "a" if CASE.value == 0 else "b"` the code works out which
text it is when it runs, as it would for two numbers, so a study can give
`CASE` another value at every solve.

Change such values between solves, or in a component's own
`evaluate_states()`. A function given to a `Sequence` should return its command
and leave the model alone: a plain attribute of a component that such a
function changes on the side is not seen by compiled code.

When the same `Transient` instance is reused, FullFlow verifies the current
State graph and equation layout before retaining prepared solver metadata.
Changes that invalidate the layout trigger reconstruction; numerical Jacobians,
Newton history, and timestep prediction are reset for independent solves.
Compatible learned Jacobian sparsity can be retained and is verified again
when used, including in fixed-time consistency solves.

For a large campaign, prefer `history="minimal"` and name what each run should
keep. Use `history="tracked"` for registered tracks or `history="full"` for
complete Component histories and historical linearization.

### Running many simulations in parallel

A Monte Carlo study or parameter sweep runs fastest with one worker process per
CPU core. Python threads do not speed it up. The simplest pattern:

- Build the Network, its snapshot and its `Transient` solver at the top level of
  the script, so every worker process builds its own copy once.
- In the function that runs one case, restore the snapshot, set that case's
  inputs, solve, and return a few numbers rather than the whole result.
- Make the cases, with their random inputs, in the main process under
  `if __name__ == "__main__":`, so the results do not depend on which worker
  runs which case.
- Hand the cases to `concurrent.futures.ProcessPoolExecutor`.
- To keep every run in one HDF5 file, give each run its own `group` and pass
  `filename` to `solve()`. Processes that save to the same file take turns by
  themselves; no lock is needed.

Never share one Network between processes or threads. A worker gives the same
results as running the same cases one after another.
[`examples/transient/30monte_carlo.py`](examples/transient/30monte_carlo.py)
shows the whole pattern with 96 flights on four workers.

## Linearization and local state-space models

FullFlow can **linearize a solved nonlinear network** to determine how small changes
in dynamic states and independent inputs affect state derivatives and selected
outputs. The resulting continuous-time state-space model is useful for
sensitivity studies, stability analysis, controller design, and constructing
fast local approximations to fluid, thermal, and propulsion subsystems.

Linearization uses the same `Network`, `State`, `Component`, `balances`, and
`dynamics` equations as the nonlinear solvers. A separate linear model does not
need to be written, and custom components do not need to provide analytical
Jacobian functions.

The detailed reference is
**[LINEARIZATION.md](src/fullflow/Solvers/LINEARIZATION.md)**. This README
explains the underlying mathematics, what the matrices represent, and the main
API and numerical restrictions.

### What a linear model means

A nonlinear network can have pressure-dependent fluid properties, square-root
orifice laws, nonlinear pump maps, heat-transfer correlations, and coupled
storage equations. Solving the entire network accounts for all of these effects.
Linearization instead describes the **local slopes** of the equations at one
already-solved operating point.

For a scalar output `y` and a scalar input `u`, the idea is

```math
y(u) \approx y_0 + \left.\frac{dy}{du}\right|_0(u-u_0).
```

The subscript `0` identifies the operating point. The approximation becomes
less reliable as the input moves farther from that point or crosses a
nonsmooth boundary, such as a choking transition or valve-mode change.

For a full dynamic network, FullFlow constructs

```math
\boxed{\delta\dot{x} = A\,\delta x + B\,\delta u},
\qquad
\boxed{\delta y = C\,\delta x + D\,\delta u}.
```

The variables are:

| Symbol | Meaning | Typical example |
| --- | --- | --- |
| `x` | Vector of **physical integrated states** | Fluid mass, internal energy, solid temperature, rotor speed |
| `u` | Vector of selected independent inputs | Valve area, supply pressure, commanded heat rate |
| `y` | Vector of selected outputs | Chamber pressure, mass flow, thrust, wall temperature |
| `delta` | Small deviation from the operating point | `delta_u = u - u0` |
| `xdot` | Rate of change of the physical states | `dm/dt`, `dU/dt` |

The four matrices contain the coupled local derivatives:

| Matrix | Shape | Interpretation |
| --- | --- | --- |
| `A = d(xdot)/dx` | `(n_states, n_states)` | How a state disturbance changes the state derivatives |
| `B = d(xdot)/du` | `(n_states, n_inputs)` | How an input disturbance changes the state derivatives |
| `C = dy/dx` | `(n_outputs, n_states)` | How physical states affect the selected outputs |
| `D = dy/du` | `(n_outputs, n_inputs)` | Immediate input/output sensitivity with physical states held fixed |

For example, if a tank has two physical states, `x = [mass, internal_energy]`,
then `A` is a 2-by-2 matrix. Its off-diagonal entries describe coupling:
changes in internal energy may affect the mass depletion rate, and changes in
mass may affect the internal-energy rate.

`B`, `C`, and `D` depend on the **order** of the input and output lists provided
to `linearize()`. The returned result includes labels for every row and column.
The units of each matrix entry depend on the units of its corresponding state,
input, output, and time; FullFlow does not normalize the matrices for display.

### Absolute values versus deviations

The matrix equations above describe deviations. FullFlow also returns the
operating-point vectors `x0`, `xdot0`, `u0`, and `y0`, so the absolute local
approximation is

```math
\dot{x} \approx \dot{x}_0 + A(x-x_0) + B(u-u_0),
```

```math
y \approx y_0 + C(x-x_0) + D(u-u_0).
```

At a converged steady-state equilibrium, `xdot0` should be approximately zero.
During a transient, a tank may already be draining or a rotor may already be
accelerating, so `xdot0` can be nonzero. Omitting that baseline rate would give
an incorrect absolute prediction.

For example, a transient tank losing `0.02 kg/s` should retain this nominal
loss in its local model. The `A` and `B` matrices then describe how small
changes to the state or valve command modify that loss rate.

### Why the physical state vector is not the solver unknown vector

FullFlow deliberately separates the variable used for nonlinear iteration
from the quantity being integrated. A gas volume may solve for pressure while
conserving mass; another equation may solve for temperature while conserving
internal energy:

```python
@property
def dynamics(self):
    return [
        (self.pressure, self.mass, self.mass_dot),
        (self.temperature, self.internal_energy, self.energy_dot),
    ]
```

In this example:

- `pressure` and `temperature` are nonlinear **iteration variables**.
- `mass` and `internal_energy` are the **physical dynamic states**.
- `mass_dot` and `energy_dot` are the derivatives of those physical states.

A naive Jacobian of state derivatives with respect to pressure and temperature
would not be the desired `A` matrix: pressure and temperature are not the
conserved state coordinates. The linearizer must account for how mass and
internal energy depend on those iteration variables, including the connected
property lookups and algebraic constraints.

This is also why you should not normally choose the same `State` as both a
solver iteration variable and an independent linearization input.

### Differential-algebraic equations and implicit differentiation

FullFlow combines differential equations with algebraic closure equations.
Locally, the network can be written as

```math
\dot{x} = f(w,u), \qquad x = h(w,u),
```

```math
0 = g(w,u), \qquad y = q(w,u),
```

where:

- `w` contains all active nonlinear iteration variables;
- `x = h(w,u)` maps those iteration variables to conserved physical states;
- `g(w,u) = 0` contains active component and user `Balance` constraints;
- `f(w,u)` gives the physical state derivatives;
- `q(w,u)` evaluates requested outputs.

For example, `w` might include pressures and temperatures, while `x`
contains mass and internal energy. A pipe-flow balance can constrain the
pressures and flow without introducing a new integrated state.

Linearization must preserve both the dynamic-state definitions and the
algebraic constraints. Small perturbations satisfy

```math
\delta x = h_w\,\delta w + h_u\,\delta u,
\qquad
0 = g_w\,\delta w + g_u\,\delta u,
```

where a subscript such as `h_w` denotes a matrix of partial derivatives.
Combining these equations gives

```math
M = \begin{bmatrix}h_w\\g_w\end{bmatrix},
\qquad
M\begin{bmatrix}w_x&w_u\end{bmatrix}
=
\begin{bmatrix}I&-h_u\\0&-g_u\end{bmatrix}.
```

When `M` is **square and nonsingular**, this linear system determines how the
iteration variables respond to changes in physical states or independent
inputs while satisfying the network constraints. FullFlow then assembles

```math
\boxed{A = f_w w_x}, \qquad
\boxed{B = f_u + f_w w_u},
```

```math
\boxed{C = q_w w_x}, \qquad
\boxed{D = q_u + q_w w_u}.
```

These are derivatives of the **coupled network**, not just derivatives of one
isolated component. A valve-area input can change a flow rate, which affects
node pressures, fluid properties, and several downstream outputs; the
implicit sensitivity system accounts for the active algebraic coupling.

FullFlow numerically estimates the required partial derivatives using
**central finite differences** of the existing network equations, checks the
estimates against smaller perturbations, and solves a dense sensitivity
system. It does not symbolically differentiate Python source code, require
user-written derivatives, or perform a complete nonlinear solve for each
Jacobian column. It does not automatically apply a pseudoinverse to singular
state transformations.

This is a local first-order approximation. It is not a new integration method:
the nonlinear transient solver still uses backward Euler, as described in
[TRANSIENT_SOLVER.md](src/fullflow/Solvers/TRANSIENT_SOLVER.md).

### Small worked mathematical example

Consider a simplified model with one stored mass `m`, one iteration pressure
`P`, one area input `a`, and one chamber-pressure output `Pc`:

```math
m = 2P, \qquad P_c = \frac{P+a}{2},
\qquad \dot m = 2-P_c.
```

These are illustrative normalized relationships, not realistic orifice or
combustion equations. Eliminating `P` gives

```math
\dot m = 2 - \frac{m}{4} - \frac{a}{2},
\qquad
P_c = \frac{m}{4} + \frac{a}{2}.
```

Choosing `x = m`, `u = a`, and `y = Pc`, the local matrices are

```math
A=-0.25, \qquad B=-0.5, \qquad C=0.25, \qquad D=0.5.
```

For instance, `B = -0.5` means a small increase in area reduces the rate of
mass accumulation. `D = 0.5` means the output immediately increases with area
at fixed stored mass. The linearizer obtains these quantities from the
component equations rather than requiring this algebra to be worked out by
hand.

### Steady-state linearization

A steady-state solve finds a point where active algebraic balances and the
dynamic derivatives are approximately zero. After a successful solve, call
`linearize()` on the **same solver instance**:

```python
steady = SteadyState(network)
steady.solve(verbose=True)

result = steady.linearize(
    inputs=[supply_pressure, valve_area],
    outputs=[chamber_pressure, mass_flow],
    filename="Linearization.h5",
    verbose=True,
)
```

Here `supply_pressure`, `valve_area`, `chamber_pressure`, and `mass_flow` stand
for already-connected FullFlow states in your model; this snippet assumes
they have been defined and wired into the network.

The result is the local state-space model of the **converged equilibrium**. A
static evaluation alone does not establish an equilibrium and is not a valid
substitute for `steady.solve()`.

To obtain just static input/output sensitivities from a feed network with no
dynamic states, the `D` matrix can be useful on its own:

```python
steady = SteadyState(feed_network)
steady.solve()

result = steady.linearize(
    inputs=[lox_inlet_pressure, fuel_inlet_pressure, throat_area],
    outputs=[chamber_pressure, lox_mass_flow, fuel_mass_flow],
)

print(result.D)
print(result.inputs)
print(result.outputs)
```

For three inputs and three outputs, `D` has shape `(3, 3)`. Each column
corresponds to one input and each row to one output. In an algebraic-only
network, `A` has shape `(0, 0)`, `B` has shape `(0, n_inputs)`, and `C` has
shape `(n_outputs, 0)`.

This is **not** a promise that every feed-system model is linearizable: the
active algebraic equations must still have a nonsingular local sensitivity
system and behave smoothly under the perturbations.

### Transient linearization at the final time

A transient operating point generally has nonzero accumulation, so its
linearization is a **frozen-time model** of the differential equations at
that instant, not a new steady-state equilibrium.

```python
transient = Transient(network)
transient.solve(dt=0.01, t_final=30.0)

result = transient.linearize(
    inputs=[valve_area],
    outputs=[tank_pressure, outlet_mass_flow],
)

print(result.time)
print(result.A)
```

When `times` is **omitted or `None`**, FullFlow analyzes the **last accepted
transient operating point**. If the simulation reaches `t_final=30.0`, the
result is normally at `t=30.0`. If it stops early, the result uses the
last accepted time, which is recorded in `result.time`.

The approximation includes the returned `xdot0`, because the nominal system
may still be changing at the chosen time. It does not include the time
derivative of a scheduled command or automatically predict future changes
in control mode.

### Transient linearization at multiple times

To inspect how the same network changes as tanks drain, components heat up,
or operating conditions evolve, request specific **accepted timesteps**:

```python
transient = Transient(network)
transient.solve(dt=0.1, t_final=1.0)

results = transient.linearize(
    inputs=[valve_area],
    outputs=[tank_pressure, outlet_mass_flow],
    times=[0.1, 0.3, 0.9],
    filename="Transient_Linearization.h5",
)

print(results[0.1].A)
print(results[0.3].D)
```

A multi-time call returns a dictionary keyed by the **requested times**, with
one `LinearizationResult` per operating point. The times must correspond to
accepted solver timesteps within a small floating-point tolerance. FullFlow
does **not interpolate** between timesteps or reconstruct earlier operating
points from an HDF5 output file.

With `history="full"` (the default), transient results retain the initial
operating point and every accepted step, including checkpoints needed for
`linearize(times=[...])`. Returned results are dictionaries organized by
tracked quantity and Component, not raw export-record lists.

With `history="tracked"`, FullFlow retains the registered track histories,
final Component and Balance values, and a final operating checkpoint.
With `history="minimal"`, FullFlow retains only the values named in `store`,
solver statistics, events, and one final operating checkpoint. Earlier timesteps
cannot be linearized in either lightweight mode. The numerical solver and event
handling are the same in every history mode.

For example, `times=[0.1, 0.3]` can work after a `dt=0.1` solve, but
`times=[0.15]` fails if `0.15` was not an accepted timestep.

**Memory use:** full history grows with the number of accepted steps. Summary
history retains approximately constant storage per tracked quantity, plus event
records and the model's current solver state. A new solve replaces the solver's
history; previously returned result dictionaries remain independent snapshots.

HDF5 files contain exported values and diagnostics. They do not serialize the
live Python model or its restorable operating points. Historical linearization
uses the original solver and its in-memory results.

### Quasi-steady sweeps

`SteadyState.solve(dt=..., t_final=...)` can carry out a quasi-steady time
sweep that trims the system repeatedly rather than integrating all dynamics.
For accepted quasi-steady operating points, `SteadyState.linearize(times=[...])`
can return multiple equilibrium linearizations:

```python
steady = SteadyState(network)
steady.solve(dt=0.1, t_final=1.0)

results = steady.linearize(
    inputs=[inlet_pressure],
    outputs=[mass_flow],
    times=[0.1, 0.5, 1.0],
)
```

Quasi-steady results remain subject to the steady-equilibrium requirement.
Time sweeps that leave selected components integrating dynamically are not
necessarily true equilibria at each time and may be rejected if their
dynamic derivatives are nonzero. A normal `Transient` solve should be used
when accumulation and inertia are important.

### Choosing inputs and outputs

`inputs` specifies the **independent continuous inputs to perturb**. These
must be writable, unique, connected FullFlow `State` objects belonging to the
active network. Typical choices are a fixed boundary pressure, valve area,
heat-load command, or other externally prescribed parameter.

Do **not** choose a state that the nonlinear solver already varies as a
`dynamics` or `balances` iteration variable, a physical integrated state,
or a derived state that cannot be assigned. Inputs that components overwrite
during equation evaluation are also rejected. A standalone `Balance` can
reference an independent input registered through `network.track(...)`.

`outputs` may be connected `State` objects or zero-argument callables. A
callable output should be deterministic and free of side effects; it will
be evaluated repeatedly during finite differences.

```python
result = steady.linearize(
    inputs=[valve_area, inlet_pressure],
    outputs=[mass_flow, chamber_pressure],
)

# Inputs label the D columns; outputs label its rows.
print(result.inputs)
print(result.outputs)
print(result.D.shape)
```

`inputs=None` means **no selected input directions**; `outputs=None` means
**no selected output quantities**. Dynamic-state derivatives and the related
matrices are still calculated where the network provides dynamic equations.

The method signatures are:

```python
steady.linearize(inputs=None, outputs=None, filename=None, *, times=None, verbose=False)
transient.linearize(inputs=None, outputs=None, filename=None, *, times=None, verbose=False)
```

For transient analysis, `times=None` selects the final accepted point.
For a quasi-steady sweep, `times` selects its accepted equilibria. All requested
times must be distinct and finite. Pass `filename` to save results to HDF5,
or use `result.save(filename)` on an individual result later.

### Reading and using the result

A single call returns a `LinearizationResult` with NumPy arrays and labels:

| Attribute | Meaning |
| --- | --- |
| `A`, `B`, `C`, `D` | Continuous-time state-space matrices |
| `x0` | Baseline physical dynamic states |
| `xdot0` | Baseline derivatives of those dynamic states |
| `u0` | Baseline selected input values |
| `y0` | Baseline selected output values |
| `states` | Labels identifying the state order |
| `inputs`, `outputs` | Labels identifying the input/output order |
| `time` | Solved operating time in seconds |
| `network_name`, `solver_type` | Output metadata |
| `diagnostics` | Residual and numerical conditioning information |
| `jacobian` | Alias for `D`, the instantaneous input/output Jacobian |

```python
print(result.A.shape, result.B.shape, result.C.shape, result.D.shape)
print(result.states)
print(result.inputs)
print(result.outputs)
print(result.diagnostics)

result.print()
result.save("Linearization_Copy.h5")
```

If you want to use the matrices as a local predictor, construct state and
input **deviations** in the exact order of the returned labels:

```python
import numpy as np

dx = np.array([0.01, -0.02])  # Example only: two physical state deviations
du = np.array([0.001])        # Example only: one input deviation

# The vector lengths must agree with result.states and result.inputs.
xdot_predicted = result.xdot0 + result.A @ dx + result.B @ du
y_predicted = result.y0 + result.C @ dx + result.D @ du
```

This evaluates a **local approximation**. It does not advance the original
network, run the nonlinear transient solver, or apply discrete events. For a
multi-time result, select the desired operating point first, for example
`result = results[0.3]`.

### Interpreting the matrices for dynamics and control

For an equilibrium with a constant input disturbance, the linear state
evolution is

```math
\delta\dot{x} = A\,\delta x + B\,\delta u.
```

The **eigenvalues of `A`** describe local small-signal dynamic behavior. For
a continuous-time linear system, negative real parts correspond to decaying
modes and positive real parts to growing modes. Complex eigenvalues can
represent oscillatory behavior. This interpretation requires an appropriate
smooth local model and does not prove global nonlinear stability.

```python
import numpy as np

eigenvalues = np.linalg.eigvals(result.A)
print(eigenvalues)
```

For a single stable real eigenvalue `lambda = -0.25 1/s`, the characteristic
time constant is `tau = -1/lambda = 4 s`. A larger dynamic network can have
multiple distinct timescales and coupled modes.

`D` gives the **immediate** response of outputs to inputs with physical states
held fixed. It is not generally the full eventual steady-state gain of a
dynamic network. When the local equilibrium is stable and `A` is invertible,
its constant-input steady-state sensitivity is

```math
K_{\mathrm{steady}} = D - C A^{-1} B.
```

This relationship does not apply without qualification to systems with
integrators, singular `A`, changing modes, or operating points that are not
equilibria. For a purely algebraic feed network, `D` is the relevant local
input/output sensitivity because there are no integrated states. Such a network
can be linearized after a successful `SteadyState.solve()` even when there are
no nonlinear solve variables.

FullFlow provides the matrices; it does **not** automatically design PID
controllers, produce transfer functions, perform model-order reduction,
interpolate matrices over a grid, or create a gain-scheduled controller. Such
workflows can be built separately from the returned data.

### Operating modes, valves, and switching events

A relief valve can have different local equations when **closed** and **open**.
When closed, an ideal valve may have zero relief flow and zero local flow
sensitivity to pressure. When open, its flow may vary continuously with
pressure and area. Both configurations can be linearized **separately**, if
the operating point is valid and sufficiently far from a discontinuity.

For a valve opening above one pressure and closing below another, hysteresis
makes the current mode depend on its accepted history. The checkpoint system
retains recognized command and state history so a selected point can be
analyzed in its saved mode.

A linearization **does not contain the switching rule itself**:

- Away from a threshold, the active open or closed mode can be analyzed if its
  equations remain smooth under small numerical perturbations.
- At a recognized switching-event checkpoint, FullFlow rejects the request
  instead of returning a derivative across the event.
- Near a threshold, even a tiny disturbance may switch modes. The linear
  model is then valid only on the side that retains the same active equations.
- FullFlow does not calculate event-time sensitivities, saltation matrices,
  mode-transition Jacobians, or the opening/closing times of future events.

The mode checks detect recognized discrete flags and changes in active
equations. They cannot guarantee detection of every possible hidden Python
conditional or stateful external property model. Simulate actual switching
with the nonlinear transient solver; use local matrices between events.

### Numerical safeguards and limitations

A solved nonlinear point is **necessary but not sufficient** for a reliable
linearization. The local equations must also be smooth and sufficiently
well-conditioned.

FullFlow checks for stale operating points,
invalid or overwritten inputs, inconsistent physical states, invalid
perturbations, and singular or poorly conditioned sensitivity systems.
Finite-difference columns are checked against estimates made with a smaller
step. Failures raise `LinearizationError` rather than silently returning
matrices that appear valid.

The main limitations are:

1. **Local approximation:** large changes in inputs or state require a new
   operating point or a nonlinear simulation.
2. **Fixed-time continuous dynamics:** the matrices describe the local
   continuous-time model. They are not a discrete backward-Euler timestep
   Jacobian and do not automatically include scheduled-command derivatives.
3. **Fixed operating mode:** relief-valve switching, hysteresis transitions,
   and other discrete events are not differentiable within a single model.
4. **Regular DAE required:** the mapping from nonlinear iteration variables to
   physical states and algebraic balances must be square and locally
   invertible. Structurally singular or higher-index systems are not
   generally supported.
5. **Numerical derivatives:** property discontinuities, saturated logic,
   small physical scales, numerical noise, or poor equation scaling can make
   sensitivities inaccurate even when the nonlinear solve converged.
6. **Independent inputs:** the selected inputs must be active, writable
   `State` objects; neither integrated states nor nonlinear unknowns can be
   prescribed as extra independent directions.
7. **Checkpoint times only:** earlier times must correspond to accepted
   timesteps from the same solver instance. FullFlow does not interpolate
   arbitrary times or reload complete checkpoints from output traces.
8. **History memory:** results retain internal state at every accepted step,
   which may be expensive for long runs with large models.
9. **User-defined side effects:** snapshots can restore FullFlow states and
   common nested mutable attributes, but cannot guarantee isolation of
   arbitrary external objects, files, globals, closures, or hidden state.
10. **No automatic reduced model:** the output consists of matrices and
    metadata; it does not replace the nonlinear solver or automatically
    construct an integrated surrogate model.

For a production network, validate the predicted response against a small
independent perturbation of the nonlinear model, verify matrix labels and
units, and check that the operating point is not close to a mode transition.

### HDF5 linearization results

Setting `filename="Linearization.h5"` saves matrices, baseline vectors,
variable labels, operating time, and numerical
diagnostics. An individual steady-state result uses a hierarchy similar to:

```text
<Network>/linearization/steady_state/
    A, B, C, D
    x0, xdot0, u0, y0
    states, inputs, outputs, time
    diagnostics/
```

Transient results use `transient` instead of `steady_state`. Multiple-time
results are stored under numbered `points/0`, `points/1`, and so on, each with
its own `time` dataset. Saving a single result replaces the matrices while preserving
saved `points/` at the same solver path. Saving multiple times replaces only the
corresponding `points/` group. Use different filenames to retain independent
analyses of the same operating points.

The linearization HDF5 structure is separate from the ordinary solver time
history. See [LINEARIZATION.md](src/fullflow/Solvers/LINEARIZATION.md) for
details of the result format and
[EXPORTS.md](src/fullflow/Exports/EXPORTS.md) for general HDF5 output behavior.

## HDF5 output

Passing `filename="results.h5"` to a solver writes records to HDF5.  FullFlow
stores component names, component types, attributes, values,
solver metadata, and transient history when available.  HDF5 output is designed
to be inspected with FullPlot or with ordinary `h5py` workflows.

```python
solution = SteadyState(network).solve(filename="solution.h5")
history = Transient(network).solve(dt=0.01, t_final=1.0, filename="run.h5")
```

For HDF5 layout and export options beyond linearization, see
**[EXPORTS.md](src/fullflow/Exports/EXPORTS.md)**.

## Component catalog

### General flow components

| Component | Purpose | Main solver behavior |
| --- | --- | --- |
| `FlowTube` | Finite-length flow path with pressure, friction, gravity, inertia, and optional compressible diagnostics. Friction uses the density of the side the flow comes from, and with `downstream_static_enthalpy` a flow that goes back carries the downstream enthalpy. | Exposes a momentum residual; transient mode can integrate mass flow. |
| `AdiabaticFlow` | Simple adiabatic gas branch using total enthalpy conservation. | Computes mass flow/total enthalpy diagnostics. |
| `DarcyWeisbach` | Incompressible pipe/duct branch using Darcy friction factor. | Flow inertia is always part of it: a steady solve finds the flow at which the pressures and the losses are in balance, and a transient integrates the flow. |
| `DischargeCoefficient` | Reversible incompressible CdA/orifice relation. | Computes signed mass flow; optional length enables inertia. |
| `CavitatingVenturi` | Liquid venturi with cavitating and noncavitating regimes. Give the cavitating discharge coefficient alone, and the flow has no jump where cavitation starts. | Computes mass flow and cavitation flag. |
| `SeriesCdA` | Equivalent effective area for series restrictions. | Algebraic effective-area helper. |
| `ParallelCdA` | Equivalent effective area for parallel restrictions. | Algebraic effective-area helper. |
| `RectanglePoiseuille` | Laminar Poiseuille number for rectangular ducts. | Geometry helper. |
| `EllipsePoiseuille` | Laminar Poiseuille number for elliptical ducts. | Geometry helper. |
| `CircularAnnulusPoiseuille` | Laminar Poiseuille number for annular ducts. | Geometry helper. |
| `HydraulicDiameter` | Computes `4A/Pw`. | Geometry helper. |

### Compressible-flow components

| Component | Purpose | Main outputs |
| --- | --- | --- |
| `CompressibleOrifice` | Ideal-gas compressible orifice with choked-flow detection. With the `downstream_...` inputs, gas that flows back has the temperature and the enthalpy of the downstream side. | `mass_flow`, `choked`, optional total enthalpy. |
| `IsentropicDiffuser` | Ideal-gas area-change relation between two static states. | `mass_flow`, Mach numbers, downstream temperature, total enthalpy. |
| `IsentropicNozzle` | Ideal-gas nozzle with choking and normal-shock diagnostics. | `mass_flow`, exit Mach, exit pressure, exit temperature, exit velocity, shock flags. |

### Nodes and storage components

| Component | Purpose | Main solver behavior |
| --- | --- | --- |
| `Volume` | Lumped fluid control volume with mass and energy conservation. | Steady mass/energy balances or transient integration of mass and energy. A volume given as a State can change; its boundary work `-P * volume.derivative` enters the energy balance. |
| `Solid` | Lumped thermal solid node. | Steady heat balance or transient temperature integration. |
| `Composition` | Conservation of arbitrary stream-carried scalar labels. | Steady scalar balance or transient stored-amount integration. |

### Heat-transfer components

| Component | Purpose |
| --- | --- |
| `Conduction` | `kA/L` heat transfer between two temperature states. |
| `Convection` | `hA(T_fluid - T_surface)` convective heat rate: positive when heat goes into the surface. |
| `Radiation` | Diffuse-gray radiation exchange between two surfaces. `stefan_boltzmann_constant` is in W/m^2-K^4 unless you give it in other units. |
| `AmbientRadiation` | Radiation between a surface and large ambient enclosure. `stefan_boltzmann_constant` as in `Radiation`. |
| `TemperatureRecoveryFactor` | Laminar or turbulent recovery factor from Prandtl number. |
| `AdiabaticWallTemperature` | Compressible adiabatic wall temperature. |
| `EckertReferenceTemperature` | Eckert reference/film temperature for gas-side properties. |

### Convection coefficient correlations

| Component | Purpose |
| --- | --- |
| `Gnielinski` | Internal-flow convection coefficient with a friction factor. |
| `Petukhov` | Forced-convection coefficient with a friction factor, for strongly turbulent flow. |
| `SiederTate` | Pipe-flow coefficient with wall/bulk viscosity correction. |
| `DittusBoelter` | Simple pipe-flow coefficient. `fluid_is_heated` chooses the exponent of the Prandtl number: 0.4 for a fluid that is heated, 0.3 for one that is cooled. |
| `Miropolskii` | Film-boiling/two-phase convection helper. |
| `Bartz` | Rocket thrust-chamber/nozzle gas-side coefficient. `hydraulic_diameter` is the local diameter; a `throat_converging_radius` needs `throat_diameter` too. |
| `VerticalPlateConvection` | Natural convection at a vertical plate, by the correlation of Churchill and Chu. The characteristic length is the height. |
| `HorizontalPlateConvection` | Natural convection at a horizontal plate. `faces_up` says which side is exposed, and the characteristic length is the area divided by the perimeter. |

The four pipe correlations hold for turbulent flow. Below a Reynolds number of
2,300 they give `laminar_nusselt_number` instead, 3.66 unless you give another,
and between 2,300 and 4,000 a straight line from that to the correlation. So a
pipe that starts or ends with no flow has a coefficient that is small and never
negative:

```python
Cooling = Gnielinski(
    "Cooling", Net,
    mass_flow=coolant_flow, hydraulic_diameter=0.004, friction_factor=Friction.friction_factor,
    fluid_conductivity=Coolant.conductivity, fluid_specific_heat=Coolant.specific_heat_cp,
    fluid_dynamic_viscosity=Coolant.dynamic_viscosity, cross_sectional_area=channel_area,
    laminar_nusselt_number=4.36,        # an even heat flux; 3.66 is for a wall at one temperature
)
```

### Friction-factor correlations

| Component | Purpose |
| --- | --- |
| `Colebrook` | Colebrook-White Darcy friction factor with laminar fallback. |
| `Churchill` | Continuous all-Reynolds-number Darcy friction factor. |
| `PetukhovFriction` | Petukhov smooth-pipe turbulent friction factor with laminar fallback. |

### Turbomachinery and propulsion components

| Component | Purpose | Main solver behavior |
| --- | --- | --- |
| `Rotor` | Rotor speed dynamic from net torque and inertia. | Steady torque balance or transient speed integration. |
| `GasTurbine` | Simple turbine flow, shaft power, efficiency, and enthalpy change. With no flow the efficiency is 0 and the gas keeps its enthalpy. | Algebraic output component. |
| `ConstantDensityPump` | Pump pressure rise from density and head. | Varies `mass_flow` until predicted discharge pressure matches the connected pressure. |
| `PolytropicPump` | Compressible/polytropic pump pressure-rise relation. | Varies `mass_flow` to close predicted discharge pressure. |
| `SpecificImpulse` | Computes `Isp = thrust / (mdot*g0)`, and 0 with no flow. | Diagnostic output. |
| `IdealCharacteristicVelocity` | Ideal-gas `c*` estimate. | Diagnostic output. |

### Data, lookup, command, and instrumentation components

| Component | Purpose |
| --- | --- |
| `Lookup` | Wraps a callable/class/property object and exposes outputs as state-like attributes. |
| `LookupAttribute` | State-like proxy for one lookup input or output. |
| `Map` | N-dimensional interpolation from in-memory data or HDF5 map groups. |
| `Sensor` | Virtual instrumentation, test-data anchoring, condition traces, redlines, and event detection. |
| `SensorEvent` | Runtime record for a sensor crossing event. |
| `SensorCondition` | FullPlot trace attached to a sensor for event detection. |
| `Sequence` | Time/callable/trace-driven command source and clean abort scheduler. |
| `SequenceCommand` | One command entry managed by a sequence. |
| `SequenceCondition` | One sensor condition required by a sequence command or abort. |
| `SequenceAbort` | One clean transient stop rule. |

## Lookup callables, live inputs, and priority switching

`Lookup` connects FullFlow states to normal Python functions, classes, property
packages, and reusable external model objects. The callable is reevaluated from
the current state values during network evaluation, so it remains coupled to the
nonlinear iteration and transient timestep.

### Calling a normal function

A lookup function can return a mapping:

```python
from fullflow import Lookup, Network, State


def ideal_gas_properties(pressure, temperature, gas_constant):
    return {
        "density": pressure / (gas_constant * temperature),
        "enthalpy": 1005.0 * temperature,
    }


GasNetwork = Network("Gas Properties")
pressure = State(2.0e5)
temperature = State(300.0)

Gas = Lookup(
    "Gas",
    GasNetwork,
    ideal_gas_properties,
    pressure=pressure,
    temperature=temperature,
    gas_constant=287.0,
    outputs=("density", "enthalpy"),
)

print(Gas.density.value)
print(Gas.enthalpy.value)
```

`Gas.density` and `Gas.enthalpy` are `LookupAttribute` objects. They behave like
state-like values and can be passed directly to components or used in state
math:

```python
mass = Gas.density * volume
```

### Calling a class

A class constructor is also a callable. This is the usual pattern for
ThermoProp:

```python
from thermoprop import Fluid

Water = Lookup(
    "Water",
    GasNetwork,
    Fluid,
    "water",
    pressure=pressure,
    temperature=temperature,
)

Pipe = DarcyWeisbach(
    "Pipe",
    GasNetwork,
    mass_flow=State(0.1),
    upstream_pressure=State(3.0e5),
    downstream_pressure=State(2.0e5),
    length=1.0,
    hydraulic_diameter=0.01,
    density=Water.density,
    cross_sectional_area=7.85e-5,
    friction_factor=0.02,
)
```

On the first evaluation, `Lookup` constructs the class with the resolved
positional and keyword inputs. If the returned object has an `update(...)`
method and the callable structure has not changed, later evaluations normally
reuse the existing object rather than rebuilding it. If the object also has a
zero-argument `solve()` method, Lookup can call it after updating. This is useful
for property packages that are designed for repeated state changes.

### Inputs update every solver iteration

Lookup inputs may be:

- plain constants,
- `State` objects,
- `LookupAttribute` outputs from another lookup,
- another `Lookup`,
- nested tuples, lists, or dictionaries containing those objects.

Immediately before calling the wrapped function/class, Lookup recursively
resolves the current values. Therefore this remains live:

```python
NodeFluid = Lookup(
    "Node Fluid",
    network,
    Fluid,
    "rp-1",
    pressure=node_pressure,
    temperature=node_temperature,
)
```

When the nonlinear solver changes `node_pressure`, the next residual evaluation
calls or updates `Fluid` with that new pressure. Lookup outputs update before downstream
component residuals are collected.

Lookup objects participate in `pre_evaluation()` and normal repeated state
settling. They defer evaluation when an upstream state is not assigned yet and
retry after other components have produced the missing value.

Inputs can also be changed after construction:

```python
NodeFluid.pressure = another_pressure_state
NodeFluid.update(temperature=350.0)
```

Assigning an accepted input preserves a dynamic state link when one is supplied;
it does not intentionally freeze the current numeric value.

### Output access and state behavior

Lookup returns the wrapped object as:

```python
NodeFluid.value
NodeFluid.obj
NodeFluid()
```

Attributes are exposed lazily:

```python
NodeFluid.pressure
NodeFluid.temperature
NodeFluid.density
NodeFluid.enthalpy
```

A `LookupAttribute` supports:

- `.value`,
- numeric conversion,
- bounds forwarding when backed by a state,
- state math,
- comparisons,
- `.as_state()` for component wiring.

When a lookup attribute is passed into a component constructor,
`Component.setup()` requests its state view. Active lookup inputs remain
connected to their backing input states; outputs remain derived from the current
lookup result.

### Priority input groups

Many property objects accept several valid state pairs. During model setup,
temperature is often the easiest quantity to guess. During the actual solve,
enthalpy may be the conserved quantity that should control the property state.

`priority` lets one lookup begin with one input and automatically switch to a
preferred input when it becomes available:

```python
NodeFluid = Lookup(
    "Node Fluid",
    network,
    Fluid,
    "rp-1",
    pressure=101325.0,
    temperature=300.0,
    priority=("enthalpy", "temperature"),
)
```

The names in one priority tuple are mutually exclusive and ordered from highest
to lowest priority.

For the example above, Lookup behaves as follows:

1. `enthalpy` is preferred, but it is not assigned yet.
2. Lookup falls back to the supplied `temperature=300.0`.
3. The first pressure-temperature property evaluation produces enthalpy.
4. Lookup seeds a backing enthalpy input state from that output.
5. On later evaluations, enthalpy is available and becomes the active input.
6. Temperature is removed from the callable keyword inputs and becomes a normal
   output of the pressure-enthalpy state.

This allows a storage component to use:

```python
Node = Volume(
    "Node",
    network,
    pressure=NodeFluid.pressure,
    enthalpy=NodeFluid.enthalpy,
    temperature=NodeFluid.temperature,
    ...
)
```

without manually constructing a separate startup lookup. The model can start
from an intuitive pressure-temperature guess and then solve through
pressure-enthalpy once the initial state exists.

The first item in each priority group is the solver-preferred input. When its
attribute is requested as a state, Lookup promotes or creates a writable backing
input state while preserving available output guesses and bounds. Lower-priority
items stay derived so they can transition from startup inputs to outputs.

### Multiple independent priority groups

A lookup can have more than one mutually exclusive input group:

```python
Property = Lookup(
    "Property",
    network,
    SomePropertyClass,
    pressure=pressure_guess,
    temperature=temperature_guess,
    density=density_guess,
    priority=[
        ("enthalpy", "temperature"),
        ("specific_volume", "density"),
    ],
)
```

Within each group, Lookup passes only the first currently available candidate.
Names from lower-priority alternatives are removed from the keyword arguments so
the wrapped callable does not accidentally receive an over-specified state such
as pressure, enthalpy, and temperature simultaneously.

Only define priority combinations that are valid for the wrapped callable. The
callable's accepted keyword names are inspected when possible, and a preferred
output can be promoted only if the callable can accept that name as an input.

### Chained lookups

Lookup outputs can feed other lookups directly:

```python
ReactantsLookup = Lookup(
    "Reactants",
    network,
    Reactants,
    fuels=fuel,
    oxidizers=oxidizer,
    mixture_ratio=mixture_ratio,
)

EquilibriumLookup = Lookup(
    "Equilibrium",
    network,
    Equilibrium,
    reactants=ReactantsLookup,
    mode="hp",
    pressure=chamber_pressure,
)
```

When the upstream lookup changes, the downstream lookup sees the current
resolved object during the same repeated state-evaluation process.

### Lookup caching and reuse

Lookup internally avoids unnecessary work by:

- tracking whether dynamic inputs changed,
- caching the most recent resolved input key,
- reusing an existing output object through `update(...)` when possible,
- memoizing recent results,
- deferring until required inputs become available.

These behaviors are automatic in the public constructor. Component authors
should still assume `evaluate_states()` can be called many times and keep
external callables deterministic for the same input values.

### Lookup debugging

Useful inspection helpers include:

```python
NodeFluid.help()              # wrapped signature and docstring
NodeFluid.wrapped_signature
NodeFluid.wrapped_doc
NodeFluid.obj                 # current wrapped object
```

For a priority lookup, the current selection is also included in Lookup's
export/debug metadata. If the wrong state pair is active, check that the
preferred input is assigned, accepted by the callable, and not derived from an
unavailable upstream value.

## Map examples

`Map` interpolates tabulated data during a solve:

```python
PumpMap = Map(
    "Pump Map",
    Net,
    inputs={"alpha": State(0.5)},
    axes={"alpha": [0.0, 0.5, 1.0]},
    outputs={"cd": [0.0, 0.2, 0.6]},
)

print(PumpMap.cd.value)
```

HDF5 maps can be read with `Map.from_hdf5(...)` when they follow FullPlot or
FullFlow map conventions. A file can hold several versions of one map, each in
its own group; pass `group` a State that holds the name, and the Map reads the
group it names when a solve starts:

```python
atmosphere_group = State("nominal")
Atmosphere = Map.from_hdf5("Atmosphere", Net, filename="atmosphere_maps",
                           group=atmosphere_group, inputs={"altitude": altitude})

atmosphere_group.value = "storm_17"     # the next solve reads this group
```

## Sensors, traces, and test-data anchoring

FullFlow uses FullPlot traces for test-like workflows.  A sensor can simply read
a simulation state, anchor a state to test data, or check redline/blueline/
greenline/yellowline traces.

```python
import fullplot as fplt
from fullflow import *

Net = Network("Anchored Example")
pressure = State(2.0e6)

time = fplt.TimeAxis([0.0, 1.0, 2.0], name="Time")
pressure_trace = fplt.Trace(
    x=time,
    y=[2.0e6, 2.1e6, 2.05e6],
    name="measured pressure",
    role="data",
)

time.window(0.5, 2.0)

PressureSensor = Sensor(
    "Chamber Pressure Sensor",
    Net,
    reading=pressure,
    variable=pressure,
    data=pressure_trace,
)
```

When used in a transient solve, the sensor samples the test data at
`network.time` and exposes a balance between the model variable and the sampled
trace value. A shared FullPlot `TimeAxis` can window all attached traces at once.
With the default `extend=True`, an anchor is inactive when no finite data is
available and the solve continues; an otherwise unconstrained anchored variable
retains its last accepted value. With `extend=False`, the transient stops cleanly
when data is unavailable.

## Sequences, controllers, and actuators

`Sequence` supplies time schedules, continuously coupled feedback, discrete
switching, and sampled digital feedback through Python functions. Controller
mathematics such as PID and LQR remain user-defined. So does the actuator
that turns a command into a position: it is a few lines, and each model
defines the one it needs. This one follows its command at a limited speed,
within its travel:

```python
class Actuator(Component):
    """Follows a command at a limited speed, within its travel."""

    def __init__(
        self,
        name: str,
        network: Network,
        command: State,
        position: State,
        minimum: State,
        maximum: State,
        rate_limit: State,
    ):
        self.setup()

    def evaluate_states(self):
        previous = self.position.previous
        step = self.rate_limit.value * (self.network.time.value - self.network.time.previous)
        command = max(self.minimum.value, min(self.maximum.value, self.command.value))
        self.position.value = max(previous - step, min(previous + step, command))


Net = Network("Command Example")
valve_command = State(0.0)
valve_position = State(0.0)

OpenValve = Sequence(
    "Open Valve Command", Net,
    target=valve_command,
    times=[0.0, 0.5, 1.0], values=[0.0, 0.5, 1.0],
)

ValveActuator = Actuator(
    "Valve Actuator", Net,
    command=valve_command, position=valve_position,
    minimum=0.0, maximum=1.0, rate_limit=2.0,
)
```

The position needs a starting value, here `State(0.0)`. The actuator's speed
is `valve_position.derivative`.

For sampled digital PID, a function receives the accepted plant measurement and
its own controller memory once per sample:

```python
def pressure_pid(t, pressure, target, *, dt, memory):
    integral, previous_error = memory
    error = target - pressure
    integral += error * dt
    derivative = (error - previous_error) / dt
    command = max(0.0, min(1.0, Kp*error + Ki*integral + Kd*derivative))
    return command, (integral, error)

Sequence(
    "Pressure PID", Net,
    target=valve_command, function=pressure_pid,
    inputs=[measured_pressure, pressure_setpoint],
    sample_rate=100.0, memory=(0.0, 0.0),
)
```

The sampling frequency is in **Hz**, and output remains held between samples.
By default, function-based Sequences read the previous accepted State values,
keeping threshold commands stable during nonlinear solves. Use `continuous=True`
for smooth feedback coupled to the current nonlinear trial, or `event=True` for
precise discrete switching. Event-driven commands already due at an accepted
time are applied together with algebraic reconciliation, without tiny
integration steps. Sampled controllers read accepted States at sample boundaries
and cannot combine with either mode. High-rate samples and precise event
localization can require additional network solves. Ordinary custom
Components remain available for continuous controller differential equations.

For mathematical details, controller timing, memory guarantees, limitations,
and example links, see **[SEQUENCE.md](src/fullflow/System/Components/SEQUENCE.md)**.

## Units

FullFlow does not enforce a global unit system.  Most examples use SI units:

- Pressure: Pa
- Temperature: K
- Mass flow: kg/s
- Density: kg/m^3
- Enthalpy/internal energy: J/kg
- Heat rate/power: W
- Area: m^2
- Length: m
- Time: s
- Rotor speed: rpm in the current turbomachinery components

The user is responsible for consistency.  If a model uses English units, all
states and correlations in that model must use compatible English units. Two
constants have SI defaults and are inputs for that reason: the gravitational
acceleration, and `stefan_boltzmann_constant` in `Radiation` and
`AmbientRadiation`:

```python
Wall = AmbientRadiation(
    "Wall to Sky", Net,
    solid_temperature=wall_temperature,      # degrees Rankine
    ambient_temperature=460.0,
    emissivity=0.8,
    radiative_area=12.0,                     # ft^2
    stefan_boltzmann_constant=0.1714e-8,     # Btu/h-ft^2-R^4
)
```

## Numerical notes and debugging workflow

A good FullFlow debugging workflow is:

1. Build the network with realistic initial guesses.
2. Run `SteadyState(network).static_evaluate(verbose=True)`.
3. Inspect component outputs and missing states.
4. Add balances or component dynamics.
5. Run `SteadyState(network).solve(verbose=True, statistics=True)`.
6. Use `filename="debug.h5"` when you want persistent output.
7. Use transient solves only after the initial state is physically reasonable.

Important solver details:

- Algebraic residuals are scaled automatically for numerical solving; diagnostics
  and HDF5 retain their raw physical values.
- Both solvers use Newton's method with Broyden updates, with SciPy least
  squares as the backup when Newton cannot converge.
- State bounds are respected by Newton steps and by the backup solver.
- Derived states settle through repeated component-evaluation passes.
- Invalid property-package trial points can receive a penalty after an earlier
  valid residual evaluation.
- Failed transient steps restore the last accepted state before a smaller retry.

## Examples

The repository includes examples for:

- Simple steady pipe networks
- Compressible-flow branches
- Cavitating venturis
- Heat exchangers
- Flow splitters and mixers
- Turbopump maps
- Equilibrium nozzle workflows
- Blowdown transients
- Pump transients
- Heat-transfer transients
- Distributed mass fields and grouped thermal-cell dynamics (`examples/arrays/`)
- Water hammer
- Sensor events, commands, and test-data anchoring
- Sampled PID rocket-engine throttle control and thrust-vector LQR
- Engine startup-style examples
- Rates inside equations with `.derivative`: cruise control
  (`examples/transient/31cruise_control.py`), a stock market with
  trend-following traders (`examples/transient/32stock_market.py`) and
  predators that read the prey trend (`examples/transient/33predator_prey.py`)

Examples that import ThermoProp require `fullflow[thermo]` or `fullflow[examples]`.

The [examples/maps](examples/maps/) folder contains the precomputed HDF5 maps
needed by the examples. Use the included maps for normal runs; regenerate them
only when changing their property models, input ranges, or grid settings.

## Documentation

Detailed reference guides:

- [System and component API](src/fullflow/System/SYSTEM.md)
- [Sequence controllers and scheduling](src/fullflow/System/Components/SEQUENCE.md)
- [Map interpolation](src/fullflow/System/Components/MAP.md)
- [Lookup integration](src/fullflow/System/Components/LOOKUP.md)
- [Sensor measurements and conditions](src/fullflow/System/Components/SENSOR.md)
- [Steady-state solver](src/fullflow/Solvers/STEADY_STATE_SOLVER.md)
- [Transient solver](src/fullflow/Solvers/TRANSIENT_SOLVER.md)
- [Linearization](src/fullflow/Solvers/LINEARIZATION.md)
- [HDF5 exports](src/fullflow/Exports/EXPORTS.md)

Project links:

- [Full documentation](https://saakethramoju.github.io/softwares/fullflow/)
- [Source code](https://github.com/saakethramoju/FullFlow)
- [PyPI](https://pypi.org/project/fullflow/)

## License

FullFlow is licensed under the [GNU General Public License version 3](LICENSE).
See [third-party licenses](THIRD_PARTY_LICENSES.md) for dependency details.
