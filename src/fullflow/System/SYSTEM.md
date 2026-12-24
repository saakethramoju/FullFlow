# FullFlow System folder overview

The `System` folder contains the core objects that make FullFlow models possible. The classes in this folder are deliberately small. They do not know the details of any one rocket engine, pipe network, thermal circuit, or property package. Instead, they provide the shared language used by all components and solvers.

A FullFlow model is usually built from these ideas:

```text
Network
  ├── Components
  │     ├── inputs are States
  │     ├── outputs are States
  │     ├── optional dynamics
  │     └── optional balances
  ├── Balance objects
  └── tracked States
```

The user usually imports everything from the package:

```python
from fullflow import *
```

That import exposes the important classes from `System`, the solver entry points from `Solvers`, and the HDF5/map helpers from `Exports`.

## State

`State` is the basic value holder used throughout FullFlow. Most component inputs and outputs are `State` objects. FullFlow uses `State` instead of plain floats because a `State` can stay connected to a solver, a component, or another expression.

A `State` can be an independent value:

```python
pressure = State(101325.0)
```

A `State` can also be derived from other States:

```python
density = pressure / (gas_constant * temperature)
```

The derived state does not copy the current value. It stores the relationship. If the solver changes `pressure`, the value of `density` updates when it is read.

A placeholder State can be connected later with `<<=`:

```python
pressure_ratio = State()
pressure_ratio <<= chamber_pressure / injector_pressure
```

This is useful when the object must exist before the equation that defines it is available.

States also store solver information such as bounds:

```python
pressure = State(300000.0, bounds=(0.0, None), keep_feasible=True)
```

Bounds are collected by the solvers and respected throughout the nonlinear solve.

Every numeric State, `StateArray` and derived expression has a live, read-only `.derivative`, which can be chained and used anywhere a State can, including inside governing equations:

```python
acceleration = velocity.derivative
head_rate = (density * g * height).derivative
```

In a transient run it is the change over the current time step divided by the step size, worked out together with the rest of the step; in a steady-state solve it is 0 (and `network.time.derivative` is 1). See [TRANSIENT_SOLVER.md](../Solvers/TRANSIENT_SOLVER.md#time-derivatives) and [STEADY_STATE_SOLVER.md](../Solvers/STEADY_STATE_SOLVER.md#time-derivatives).

## Numerical arrays and `StateArray`

A `State` can contain one scalar or one fixed-shape numerical array. This is
useful for **calculated fields** such as a tank's mass per cell, aerodynamic
forces per station, or temperature-dependent stiffness:

```python
import numpy as np
from fullflow import State

mass_distribution = State(np.zeros(100))
forces = State(np.zeros((100, 3)))
net_force = forces.sum(axis=0)
```

Each example above is one State; neither array becomes 100 or 300 nonlinear
unknowns just because it has many elements. A Component updates an output by
assigning `self.mass_distribution.value = new_masses` in `evaluate_states()`.
The shape must remain fixed. `.sum()`, `.mean()`, `.at(index)`, and normal
arithmetic create live derived States. Ordinary `State[index]` retrieves the
current numerical element, not a State reference.

`StateArray` is different: it holds a *fixed-shape collection of references* to
individual scalar States. It does not own an independent numerical buffer:

```python
from fullflow import StateArray

cells = StateArray.full(5, 293.15)
cells.at(2).value = 300.0
assert cells.value[2] == 300.0

shared = StateArray([pressure_a, pressure_b])
assert shared[0] is pressure_a

axis = StateArray([0.0, 0.0, 1.0])  # plain numbers become new States
```

Before the first accepted step, `previous` of a State or a `StateArray` is its
own value, the one the run starts from.
After accepted transient steps, `StateArray.previous` and
`StateArray.second_previous` return same-shaped numerical history arrays,
mirroring the history properties of individual States.

A single index returns the original member State, and slicing returns a group
referencing the selected members. A group can be passed directly between
Components through `self.setup()`, preserving those references. Assigning
`cells.value` validates shape, bounds, member mutability, and repeated
references before making changes.

`State` and `StateArray` support live matrix multiplication (`@`), transpose
(`.T`), dot products (`.dot()`), cross products (`.cross()`), and norms
(`.norm()`). Results are derived States, not new solver unknowns. A group can
also derive all its existing scalar members in one statement:

```python
rotation = State(np.eye(3))
source = StateArray([State(1.0), State(2.0), State(3.0)])
output = StateArray.full((3,), 0.0)
output <<= rotation @ source
```

The source must have the same shape as the destination. Derived members cannot
be assigned directly or used as independent solve variables. For a complete
example, see [`examples/arrays/3vector_math.py`](../../../examples/arrays/3vector_math.py).

Groups are especially convenient for fields of *independent unknowns*:

```python
self.temperature = StateArray.full(5, 293.15)
self.temperature_rate = State(np.zeros(5))

@property
def dynamics(self):
    return [(self.temperature, self.temperature_rate)]
```

FullFlow expands the declaration into five existing scalar dynamic equations;
there are five true thermal degrees of freedom, not one and not ten. The same
pattern applies to grouped `balances`. Rate and residual sources must match
the group's shape exactly. Declaring the same member as an unknown more than
once is rejected. Direct nonscalar `State` solver variables are not supported.

Both numerical fields and groups export as the same kind of native HDF5 numeric
array: `(time, *field_shape)` in full transient history. Positions and units
are not inferred. See the [README](../../../README.md) for a complete example,
[EXPORTS.md](../Exports/EXPORTS.md) for storage details, and the two scripts in
[`examples/arrays`](../../../examples/arrays) for complete Components.

## Balance

`Balance` is the user-facing way to add one custom algebraic equation to a network.

A balance has:

```text
variable  -> the State the solver may change
function  -> the residual the solver drives to zero
```

For example:

```python
Balance(
    "Mach Closure",
    network,
    variable=exit_pressure,
    function=throat_mach - 1.0,
)
```

This tells the solver to vary `exit_pressure` until `throat_mach - 1.0 = 0`.

A balance can use a `State` expression or a normal Python function. Use a `State` expression when the equation is simple. Use a function when the equation is easier to read with normal Python code.

Balance objects are intentionally separate from components. They are useful when a user needs one extra closure equation without writing a new component class.

## Component

`Component` is the base class for physical and mathematical building blocks. Components are things like pipes, volumes, pumps, turbines, heat-transfer links, maps, lookups, controllers, and custom user models.

Most component constructors look like this:

```python
class MyComponent(Component):
    def __init__(self, name, network, input1, input2, output=None):
        self.setup()
```

The call to `self.setup()` reads the constructor arguments, stores them on the component, converts simple values to `State` objects where appropriate, and registers the component with the network.

An input that is written as a `StateArray` is always a `StateArray`, however it is given:

```python
class Thruster(Component):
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
```

| Input is written as | `self.x` is |
| --- | --- |
| `StateArray[3]` or `StateArray[3, 3]` | Always a `StateArray` of that size |
| `StateArray` | A `StateArray` with the size of what is given. Left out, it is one empty `State`, like any other input |
| Anything else, such as `State`, `float` or `list[Component]` | One `State`, or the Component itself |

| Given | Becomes |
| --- | --- |
| Numbers, in a tuple, a list or a NumPy array | A new `State` for each number |
| A list with States in it | Those same States, and a new one for each number |
| A `StateArray` | The same object, so it stays connected |
| One `State` holding an array, or an expression such as `2 * velocity` | States that follow it |
| Nothing, where a size is written | Empty States for `evaluate_states()` to fill |
| The wrong size, or one empty `State` | An error with the name of the component and the input |

An input that follows a `State` or an expression can only be read, so give an output a `StateArray` or leave it out. Use plain numbers for a default, not a `State` or a `StateArray`: Python makes a default once, and every component would share it.

`print(component)` writes a table with the name, the kind and the value of each attribute that a result holds for the component, and its bounds where it has any. In a terminal the table is in color; anywhere else, such as in a log file, it is plain text. `rich.print(component)` prints the same table.

An existing Component can be passed into another Component's constructor. It
remains a direct reference to the registered object, not a State or a copy. Both
Components must belong to the same Network. References can also be stored in
lists and dictionaries. They do not create new equations or duplicate registration.

```python
class Vehicle(Component):
    def __init__(self, name, network, fuel_tank, dry_mass, total_mass=None):
        self.setup()

    def evaluate_states(self):
        self.total_mass.value = self.dry_mass.value + self.fuel_tank.mass.value
```

For bidirectional coupling, share States or assign a reference after construction.
The solver checks Component references before solving; physical dependencies must
still be expressed through States, dynamics, or balances. Checkpoint restoration
preserves references to the original registered Components. A `Lookup` receiving
a Component object directly reevaluates its callable instead of reusing a
result keyed only by the Component's identity; passing the relevant State
attributes separately remains more efficient when available.

A component usually computes outputs in `evaluate_states()`:

```python
def evaluate_states(self):
    self.output.value = self.input1.value + self.input2.value
```

Components may expose two kinds of equations to the solvers.

### Component balances

A component balance is an algebraic equation owned by a component:

```python
@property
def balances(self):
    return [(self.pressure, self.pressure_error)]
```

In steady state and transient solves, component balances are driven to zero. The variable is adjusted by the solver.

### Component dynamics

A component dynamic is a real storage, inertia, or capacitance equation:

```python
@property
def dynamics(self):
    return [(self.temperature, self.temperature_dot)]
```

In steady state, the solver drives the derivative to zero. In transient, the solver integrates the state through time.

A dynamic can also use a separate solve variable and integrated state:

```python
@property
def dynamics(self):
    return [(self.pressure, self.mass, self.mass_dot)]
```

This form is useful when the physical storage state is mass or energy, but the solver variable is pressure or temperature.

Component and Balance names must be unique within a Network. Track names must
also be unique. Names that differ only by spaces, slashes, or underscores can
map to the same HDF5 name and are rejected to prevent overwriting results.

## Network

`Network` is the container for one model. It stores:

```text
component_list
balance_list
tracked_state_list
time
```

A network does not solve itself. It only holds the objects. The steady-state and transient solvers build their own runtime view from the network.

Typical use:

```python
MyNetwork = Network("Example")

ComponentA(..., MyNetwork, ...)
ComponentB(..., MyNetwork, ...)

Balance(..., MyNetwork, ...)

MyNetwork.track("Pressure [Pa]", pressure)
```

Tracked states are included in verbose output and HDF5 exports. Tracking is usually how a user chooses the values they want to plot later.

## Components subfolder

`System/Components` contains the built-in FullFlow components. These are grouped by topic:

```text
Actuators.py              valve and actuator behavior
Composition.py            scalar/species conservation across streams
CompressibleFlow.py       nozzles, orifices, shock/flow utilities
ConvectionCoefficients.py heat-transfer coefficient correlations
FrictionFactors.py        friction-factor correlations
GeneralFlow.py            general branch/flow components
HeatTransfer.py           conduction, convection, radiation, wall temperature tools
Lookup.py                 wraps functions/classes/property objects
Maps.py                   interpolated tabular maps
Nodes.py                  volumes, tanks, solids, storage nodes
RocketPerformance.py      thrust / rocket-performance utilities
Sequence.py               schedules, feedback, and sampled controllers
Turbomachinery.py         pumps, turbines, rotors
```

The pattern is the same across all components: inputs and outputs are States, `evaluate_states()` computes values, and optional `balances` or `dynamics` provide equations to the solvers.

## How the System folder fits with the rest of FullFlow

The `System` folder does not directly own the nonlinear solve or the HDF5 export. It defines the objects. The other packages interpret those objects:

```text
System
  Defines Networks, Components, States, and Balances.

Solvers
  Reads the Network and decides which States are variables and which residuals
  must be driven to zero.

Exports
  Saves Network results and generated Maps to HDF5 files.
```

This separation is important. It keeps user models easy to read while allowing the solver and exporter internals to improve independently.
