# States, Networks and Balances

A FullFlow model is a `Network`. It holds components, and the components share
`State` objects: one component writes a pressure, another reads it. A solver
then changes some of the States until every equation holds.

```text
Network
  ├── Components     read and write States, and may add equations
  ├── Balances       one extra equation each
  └── tracks         the values you want to keep and plot
```

This guide covers States, Networks and Balances. Components have guides of
their own: [CUSTOM_COMPONENTS.md](CUSTOM_COMPONENTS.md) shows how to write one,
and [Components/COMPONENTS.md](Components/COMPONENTS.md) lists the ones that
come with FullFlow.

## State

A `State` holds one number, or one NumPy array of a fixed shape. Read and
change it with `.value`:

```python
import numpy as np
from fullflow import *

pressure = State(2.0e6)
print(pressure.value)        # 2000000.0
pressure.value = 2.5e6

level = State()              # a State with no value yet
try:
    level.value
except UnassignedStateError:
    print("level has no value yet")
```

A State with no value is how a component output starts. Reading it before a
component has filled it raises `UnassignedStateError`, so a wire that is
missing in a model is found, and not read as zero.

Components take plain numbers too. Each one becomes a `State` of its own when
the component is made.

### Live Expressions

Arithmetic with States gives a new State that follows its inputs. It is not a
copy of today's number:

```python
density = State(1000.0)
area = State(0.0039)
mass_flow = State(4.0)

velocity = mass_flow / (density * area)
print(velocity.value)        # 1.0256410256410258

mass_flow.value = 5.0
print(velocity.value)        # 1.2820512820512822
```

`+`, `-`, `*`, `/`, `**`, `abs()` and a minus sign all work this way. So do the
methods `sqrt`, `exp`, `log`, `log10`, `sin`, `cos`, `tan`, their inverses and
hyperbolic forms, `degrees`, `radians`, `floor`, `ceil`, `hypot`, `clip`, and
`State.maximum` and `State.minimum`:

```python
temperature = State(300.0)
speed_of_sound = (1.4 * 287.0 * temperature).sqrt()
command = State(1.3).clip(0.0, 1.0)
hotter = State.maximum(temperature, 350.0)

print(round(speed_of_sound.value, 2), command.value, hotter.value)   # 347.19 1.0 350.0
```

Write `mass_flow / density` to keep the link. `mass_flow.value / density.value`
is a plain number, worked out once.

The functions above take a State that holds one number. For one that holds an
array, let a State follow the NumPy function:

```python
commands = State(np.array([-0.4, 1.3]))
limited = State(np.zeros(2))
limited <<= lambda: np.clip(commands.value, 0.0, 1.0)
print(limited.value)         # [0. 1.]
```

A State that follows an expression cannot be given a value, and a solver cannot
change it. Use `<<=` to make an existing State follow an expression. Every
component that already holds it stays connected:

```python
oxidizer_flow = State(6.0)
fuel_flow = State(2.5)

mixture_ratio = State(2.0)
mixture_ratio <<= oxidizer_flow / fuel_flow
print(mixture_ratio.value)   # 2.4
```

### Bounds

A State that a solver changes can have bounds. `None` means no bound on that
side:

```python
chamber_pressure = State(2.0e6, bounds=(1.0e5, 20.0e6), keep_feasible=True)
flow = State(1.0, bounds=(0.0, None))
flow.set_bounds((0.0, 20.0), keep_feasible=True)

try:
    chamber_pressure.value = -1.0
except ValueError:
    print("a value outside the bounds is refused")
```

- A State refuses a value outside its bounds, whoever sets it, and so does
  `set_bounds()` for a State whose value lies outside the new ones.
- For a State that the solver changes, one that an equation owns in `dynamics`,
  in `balances` or in a `Balance`, the steps of the solver stay inside the bounds. With `keep_feasible=True`,
  so do the points that its slower fallback method tries.
- Bounds do not replace a good first value. Start each such State inside its
  bounds, and near where you expect the answer.

### Rates of Change

Every State, `StateArray`, expression, `Lookup` output and `Map` output has a
`.derivative`: its rate of change in time. It is a live State too. You can
track it, take its own `.derivative`, and use it in any equation.

A `Balance` can hold the rate of its own unknown. Here the flow in a line
follows the head that drives it, with the time `L / R`:

```python
network = Network("Line")
head = State(2.0)
flow = State(0.0)
R = 4.0
L = 0.5

# R * flow + L * d(flow)/dt = head
Balance("Momentum", network, variable=flow, function=head - R * flow - L * flow.derivative)
network.track("Flow rate [kg/s^2]", flow.derivative)

Transient(network).solve(dt=0.01, t_final=1.0)
print(round(flow.value, 4))  # 0.4998: it ends at head / R = 0.5
```

`network.time.derivative` is always 1. In a steady solve, and in
`static_evaluate()`, every other rate is 0. How a transient works out a rate, also at the
start of a run and after an event, is in
[TRANSIENT_SOLVER.md](../Solvers/TRANSIENT_SOLVER.md#rates), and what a rate is
in a sweep in time is in
[STEADY_STATE_SOLVER.md](../Solvers/STEADY_STATE_SOLVER.md#sweeps-in-time). A
rate that cannot be worked out raises `DerivativeError`: that of a value that is
not a number, of a model that has not been solved, or after a step ahead that
fails.

A model that reads no `.derivative` is not slower for it. `linearize()` works
with rates too: see [LINEARIZATION.md](../Solvers/LINEARIZATION.md). The
examples `31cruise_control.py`, `32stock_market.py` and `33predator_prey.py` in
`examples/transient` use rates in their equations.

### Values of the Steps Before

In a transient, `state.previous` is the value at the last step that was
accepted, and `state.second_previous` the one before it. Before the first step,
`previous` is the value the run starts from, so a component that reads it needs
no special case for the start. A State with no value has no `previous` either.
The solver moves these on only once a step is accepted, so a step that is tried
and refused leaves them alone.

## Arrays

There are two ways to hold many values.

| | What it holds | Use it for | Unknowns of the solver |
| --- | --- | --- | --- |
| `State(np.zeros(40))` | One State whose value is an array | Values that a component works out, such as mass per cell or loads per station, or integrates | Each of its numbers where a component integrates it in `dynamics`; none otherwise |
| `StateArray` | A group of scalar States, each one its own | Values that each have an equation, such as the temperatures of cells | Each member that an equation owns |

### One State That Holds an Array

```python
import numpy as np
from fullflow import *

mass_per_cell = State(np.zeros(40))
loads = State(np.zeros((40, 3)))

mass_per_cell.value = np.linspace(0.1, 0.5, 40)
net_load = loads.sum(axis=0)         # a live State of three values
first_cell = mass_per_cell.at(0)     # a live State of one value
print(mass_per_cell[0])              # 0.1, a plain number
```

The shape stays as it was first given. A component gives the State a new array
in its `evaluate_states()`. `sum(axis=...)`, `mean(axis=...)`, `.at(index)` and
arithmetic give live States. `state[index]` gives a plain number.

A component can also integrate such a State. It gives it in `dynamics` with a
rate of the same shape, and each of its numbers is then an unknown of the
transient, as each member of a `StateArray` is:

```python
import numpy as np
from fullflow import *

class Decay(Component):
    def __init__(self, name: str, network: Network, amounts: State = None):
        self.setup()

    @property
    def dynamics(self):
        return [(self.amounts, -self.rates * self.amounts.value)]

network = Network("Decay")
cells = Decay("Cells", network, amounts=State(np.ones(1000)))
cells.rates = np.linspace(0.1, 1.0, 1000)
Transient(network).solve(dt=0.01, t_final=1.0)
print(cells.amounts.value[:2])             # about [0.905 0.904]
```

The rates of all values are worked out at once, so 1,000 values take much
less time than a `StateArray` of 1,000. The whole model then runs in Python,
whatever else is in it, and the solver statistics say so. In a model with many
other parts, a `StateArray` is faster. A steady solve, `linearize()`, `network.check()` and
a balance take States that hold one number: use a `StateArray` for those.

### `StateArray`

A `StateArray` groups scalar States. It holds the States themselves, not copies
of their numbers:

```python
vx, vy, vz = State(1.0), State(2.0), State(3.0)
velocity = StateArray([vx, vy, vz])
print(velocity[0] is vx, velocity.value)   # True [1. 2. 3.]

velocity.value = [4.0, 5.0, 6.0]           # sets vx, vy and vz
print(vz.value)                            # 6.0

cells = StateArray.full(8, 293.15)         # eight new States
axis = StateArray([0.0, 0.0, 1.0])         # plain numbers become new States
average = cells.mean()
cells[2].value = 301.15
print(average.value)                       # 294.15
```

`cells[2]` and `cells.at(2)` give the member State itself, and a slice gives a
`StateArray` of those members. Setting `.value` checks the shape, the bounds
and repeated members before it changes anything. `.previous` and
`.second_previous` give arrays of the same shape. `StateArray.from_input(value,
shape)` makes one from anything that a component input can be given, as in
[CUSTOM_COMPONENTS.md](CUSTOM_COMPONENTS.md).

### Vector and Matrix Math

`State` and `StateArray` take `@` for a matrix product, `.T`, `.dot()`,
`.cross()` and `.norm()`. Each gives a live State, and no new unknowns:

```python
rotation = State(np.eye(3))
force = StateArray([1.0, 2.0, 3.0])
arm = StateArray([0.0, 0.5, 0.0])

total = StateArray.full(3, 0.0)
total <<= rotation @ force + arm.cross(force)

force[0].value = 10.0
print(total.value)                         # [11.5  2.  -2. ]
```

With `<<=`, each member follows the matching value of the expression, which
must have the same shape. Such members can only be read. See
[`examples/arrays/3vector_math.py`](../../../examples/arrays/3vector_math.py).

How a component gives each member of a `StateArray` an equation is in
[CUSTOM_COMPONENTS.md](CUSTOM_COMPONENTS.md). How arrays are saved is in
[EXPORTS.md](../Exports/EXPORTS.md). The examples
[`1draining_tank.py`](../../../examples/arrays/1draining_tank.py) and
[`2thermal_cells.py`](../../../examples/arrays/2thermal_cells.py) use both kinds.

## Network

A `Network` holds one model. It does not solve itself: a solver reads it.

```python
from fullflow import *

network = Network("Line")
head = State(2.0)
flow = State(0.0)
Balance("Loss", network, variable=flow, function=head - 4.0 * flow)
network.track("Flow [kg/s]", flow)

SteadyState(network).solve()
print(flow.value)                          # 0.5
print(network.balances, network.time.value)   # ['Loss'] 0.0
```

- `network.time` is the State of the time.
- `network.components` and `network.balances` give their names.
- `network.track(name, value)` keeps a value under a name of your choice, in
  results and in files. It is how you choose what to plot.
- `network.save("file.h5")` writes the present values to a file, and
  `network.load("file.h5")` fills the States from one: see
  [EXPORTS.md](../Exports/EXPORTS.md#start-from-a-saved-run).
- `network.snapshot()` keeps the present values, and `network.restore(snapshot)`
  puts them back, for a model that is solved many times. See
  [TRANSIENT_SOLVER.md](../Solvers/TRANSIENT_SOLVER.md).

Names of components, balances and tracks must differ within a network. Names
that differ only by spaces, slashes or underscores are the same name in a file,
so they are refused too.

## Balance

A `Balance` adds one equation to a network, without a component of its own. It
names the State that the solver may change, and what must be zero:

```python
network = Network("Branch")
area = State(1.0e-4, bounds=(1.0e-8, None))
mass_flow = 0.6 * area * (2.0 * 1000.0 * 4.0e5) ** 0.5

Balance("Target Flow", network, variable=area, function=mass_flow - 2.0)
SteadyState(network).solve()
print(f"{area.value * 1e4:.2f} cm^2")      # 1.18 cm^2
```

The function can be an expression of States, as here, or a Python function
that takes no arguments and returns a number. The variable must be a State that
can be given a value, and no other equation may own it already.
