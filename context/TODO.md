# Changes to Make

What to change, with examples. [NEXT_STEPS.md](NEXT_STEPS.md) has the order, which of them are for 6.0.0, and when each one is done. The owner approved all of these.

The problems were all seen on `performance`. None of the solutions have been tried, so the speeds to expect are estimates.


## Bugs

### A Large Dense Model Ends the Process

A dense model of more than 200 unknowns can end the whole Python process inside SciPy's `splu`. The matrix that it is given is exactly singular. A model of 215 unknowns did this in 12 of 30 runs after item 5, and in 4 of 23 before it. SciPy alone, given one of those matrices, prints "DGEMV parameter number 2 had an illegal value".

The reviewer's scripts are in `item5_review_scripts`, in the working folder of the session that did item 5.

- [ ] Find out why a matrix that is exactly singular is made here, and whether the model really has one
- [ ] Never hand one to SciPy in a way that can end the process. Use another way to solve it, or fail the step as any other step fails.


### A Step Fails When a Value Jumps Up From Zero

The error of an integrated equation is divided by the size of the new value. When the old value is zero, every wrong guess then gives the same error, and the solver cannot tell which way to go.

```python
from fullflow import Component, Network, State, Transient


class Moving(Component):
    """Stands still, and then moves at a constant rate."""

    def __init__(self, name: str, network: Network, rate: State, start: State, position: State = None, jump: State = None):
        self.setup()

    def evaluate_states(self):
        self.position.value = self.rate.value * max(self.network.time.value - self.start.value, 0.0)
        self.jump.value = self.position.derivative.value


class Total(Component):
    """The total does not change, so x has to make up for the jump."""

    def __init__(self, name: str, network: Network, jump: State, x: State, total: State = None):
        self.setup()

    def evaluate_states(self):
        self.total.value = 14.0 * self.x.value + self.jump.value

    @property
    def dynamics(self):
        return [(self.x, self.total, 0.0)]


NETWORK = Network("Jump From Zero")
MOVING = Moving("Moving", NETWORK, rate=200.0, start=0.5)
TOTAL = Total("Total", NETWORK, jump=MOVING.jump, x=0.0)

Transient(NETWORK).solve(dt=0.05, t_final=1.0)      # stops with TransientStepError
print(TOTAL.x.value)                                # should be -14.2857
```

It solves if a constant is added to the total, because the size it is divided by then hardly changes.

- [x] Done another way. Both forms were tried, and each stopped steps that the scale as it is solves: see "The four bugs" in `RESULTS.md`. The scale stays, and a step that no size is solved for is taken once more with `abs(state_old)` alone in it

#### With `accuracy`

The last try is now also taken in a run with `accuracy`, and the example above ends at -14.28571 there too. **It is still not enough.** The same `Total`, with a flow that ramps up from zero, shows it:

```python
NETWORK = Network("Ramp From Zero")
JUMP = State(0.0)
Sequence("Ramp", NETWORK, target=JUMP, times=[0.0, 0.2, 5.0], values=[0.0, 5000.0, 5000.0])
TOTAL = Total("Total", NETWORK, jump=JUMP, x=0.0)

Transient(NETWORK).solve(dt=0.05, t_final=1.0, accuracy=1e-5)
```

| | Time | `accuracy` |
| --- | --- | --- |
| `52bd18f` | 0.1 s | Reached |
| `718a8bc` | 48 s | Missed in 39 stretches |

The steps that `accuracy` tries inside a stretch never get the last try. They fail down to the smallest step, and the whole stretch is then taken as one backward Euler step. **In a flight model that gives a wrong number:** a tank ends with 9.625 kg instead of 10, with only a warning. At `52bd18f` it ended with 10.

- [x] Give the steps inside a stretch the other size as soon as the first try shows that it is needed, without going down to the smallest step. It is needed where the new value is what sets the size: larger than the stored value, the change over the step and 1. "Open" in `PROGRESS.md` has an idea for how to tell.
- [x] Keep every model that solves now, with its numbers
- [x] Add the ramp as a test, with a limit on the evaluations it takes

### `initialize()` Gives a Wrong Start When Something Is Already Changing

With the same two components, `x` should stay at 5:

```python
NETWORK = Network("Already Moving")
MOVING = Moving("Moving", NETWORK, rate=12.0, start=0.0)
TOTAL = Total("Total", NETWORK, jump=MOVING.jump, x=5.0)

SOLVER = Transient(NETWORK)
SOLVER.initialize()                                 # without this line, x stays at 5
SOLVER.solve(dt=0.05, t_final=1.0)
print(TOTAL.x.value)                                # 3.2857
```

- [x] What the integrated States keep at the start is worked out again with each estimate of the rates, at the values the start was given

### Overflow Warnings

A column of the matrix that is all zeros is divided by the smallest number there is. The result is limited afterwards, so the answer is not affected.

- [x] `Solvers/transient/newton.py`, `reference / np.maximum(column_norm, np.finfo(float).tiny)`: leave out empty columns
- [x] `Solvers/nonlinear.py`, `np.median(positive) / np.maximum(norms, np.finfo(float).tiny)`: the same



## The Version

The owner decided on 6.0.0 instead of 5.0.2, because some models from 5.0.1 stop working or give other numbers.

- [x] `version` in `pyproject.toml`, `__version__` in `src/fullflow/__init__.py`, and the heading in `CHANGELOG.md`. Look for 5.0.2 everywhere else too, but leave `RESULTS.md` and `HISTORY.md` as they are.
- [x] Start the changelog of 6.0.0 with what breaks, in a short list of its own, with what to use instead:
  - `Actuator` is gone
  - `history="summary"` is gone, and `history="minimal"` takes its place
  - `NaturalConvection` and `ChurchillChu` are gone, and `VerticalPlateConvection` and `HorizontalPlateConvection` take their place
  - `Bartz` needs `throat_diameter` when it is given a radius
  - The components in [COMPONENTS.md](COMPONENTS.md) that give other numbers now
- [x] Do not tag or publish it. The owner does that.


## Speed

### Choose Between Two Texts

A model with an expression that gives one of two texts is solved in Python, at every run, though the text never changes. The same choice between two numbers is not. Any model that picks a group of a `Map`, a fluid or a material this way is slow.

```python
from time import perf_counter

from fullflow import Component, Network, State, Transient


class Rod(Component):
    def __init__(self, name: str, network: Network, temperature: State, label: State, rate: State = None):
        self.setup()

    def evaluate_states(self):
        self.rate.value = -5.0 * (self.temperature.value - 300.0) / 50.0

    @property
    def dynamics(self):
        return [(self.temperature, self.rate)]


NETWORK = Network("Rod")
TEMPERATURE, CASE, LABEL = State(900.0), State(0), State("a")
LABEL <<= lambda: "a" if CASE.value == 0 else "b"

Rod("Rod", NETWORK, TEMPERATURE, LABEL)
SOLVER = Transient(NETWORK)
START = NETWORK.snapshot()

for run in range(5):
    begin = perf_counter()
    NETWORK.restore(START)
    SOLVER.solve(dt=0.1, t_final=100.0)
    print(perf_counter() - begin)
```

Measured with version 6.0.0 at `8302093`, two cores, Python 3.13. Each is the median of the third to the fifth run:

| `LABEL` | `dt=0.1` | with `accuracy=1e-5` |
| --- | --- | --- |
| A choice between two texts, as above | 0.31 s | 1.5 s |
| A choice between two numbers | 0.0024 s | 0.20 s |
| A text that is given | 0.0023 s | 0.19 s |


### Solve Independent Groups Separately

Parts of a network that share no equation are still solved as one system. These are bodies that fly on their own, for 15 s with `accuracy=1e-5`:

| Bodies | Unknowns | Repeat solve |
|---|---|---|
| 1 | 13 | 0.15 s |
| 8 | 104 | 1.3 s |
| 15 | 195 | 5.5 s |
| 16 | 208 | 13 s |
| 24 | 312 | 26.5 s |

24 solves of one body would take about 4 s. The step from 15 to 16 is where the solver changes, at 200 unknowns.

- [ ] Find the groups that share no equation, and solve each by itself
- [ ] Solve a group that only follows another one after it

### A Time Step for Each Group

With `accuracy`, the fastest part of a network sets the step for all of it.

- [ ] Let each independent group choose its own steps

### Reuse Code for Components of the Same Class

The first solve of the bodies above takes about 1 s longer than a repeat for one body, and about 9 s longer for 15, although they all run the same code.

- [ ] Compile a class once, and use it for every component that is made from it in the same way. The time to make code then grows with the number of classes and not with the number of components, which `PROGRESS.md` has as open

### Compile the Steps of `accuracy`

The small steps that `accuracy` takes are still directed from Python, and `RESULTS.md` says that this is a large part of the time. Every run that uses `accuracy` would gain from it. The rod under "Choose Between Two Texts", with a text that is given, takes 0.0023 s with `dt=0.1` and 0.19 s with `accuracy=1e-5` as well, for the median of its third to fifth runs. It has one unknown, so almost none of that is arithmetic. A second-order method is not needed as well: on a spinning body, `accuracy=1e-5` had about 20 times less error than one, with a quarter of the steps.

A step that starts with an integrated value at or near zero is the slowest kind, because it is handed to the general solver in Python. "Open" in [PROGRESS.md](PROGRESS.md) says how such a step is solved. In a private vehicle model that is let go from rest, three steps out of 408 took 20 of 29 s, and each of the others took 0.019 s. Those three made 10,654 evaluations. With the same model already moving, the same stretch took 0.7 s instead of 16 s on its second solve. Measured at `f379b9f` with `accuracy=1e-5`, once each. A small cart that is pushed from rest does not show it, so the example for this one has to be larger.

- [ ] Direct the small steps, their combination and the choice of the next step from compiled code
- [ ] Take a step that starts at or near zero on compiled code too, as with anything that starts from rest or empty

### Run Many Cases at Once

Already in `DESIGN.md`, under "Run many cases together".

- [ ] One compiled model, shared by many cases on several threads

### Skip Components That Are Switched Off

- [ ] A way to say that a component does not have to be evaluated for now


## Constraints

### What Works Today

A rigid rod, a rail or a hinge is solved well when the position and the velocity are both held, each with an unknown of its own. These are the errors of a pendulum on a rigid rod after 3 s, with `accuracy=1e-5`:

| Held | Error |
|---|---|
| Position | 0.06 m, with accuracy warnings |
| Velocity | 0.001 m, with an accuracy warning |
| Position and velocity | 0.00000002 m |

```python
import numpy as np


class Pendulum(Component):
    """A mass on a rigid rod with a length of 1 m."""

    def __init__(
        self,
        name: str,
        network: Network,
        x: State,
        y: State,
        u: State,
        v: State,
        pull: State = 0.0,          # of the rod, for each kilogram and meter
        correction: State = 0.0,    # keeps the length from drifting, and stays near zero
    ):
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
            (self.pull, x * u + y * v),                             # velocity along the rod
            (self.correction, 0.5 * (x**2 + y**2 - 1.0)),           # length of the rod
        ]


NETWORK = Network("Pendulum")
PENDULUM = Pendulum("Pendulum", NETWORK, x=np.sin(1.0), y=-np.cos(1.0), u=0.0, v=0.0)

Transient(NETWORK).solve(dt=0.02, t_final=3.0, accuracy=1e-5)
print(np.hypot(PENDULUM.x.value, PENDULUM.y.value))                 # 1.0
```

- [ ] Show this in the README
- [ ] Add it to the tests of `accuracy`

### A `constraints` Property

The user gives only the position equation, and FullFlow works out the velocity one and the correction:

```python
@property
def constraints(self):
    return [(self.pull, self.x.value**2 + self.y.value**2 - 1.0)]
```

- [ ] Add `constraints` next to `dynamics` and `balances`

### Say What Is Wrong With a Constraint

An unknown that does nothing to its own equation gives "The maximum number of function evaluations is exceeded".

- [ ] Name the unknown and the equation, and say that one has no effect on the other


## New Abilities

### Let Values Jump at an Event

For a bounce, a refuel or bodies that join. A State that is integrated cannot be given a new value in the middle of a run.

- [ ] Set chosen States to new values at the instant an event is located

### Stop a Run When a State Becomes 1

`Sequence.abort` needs the condition of a `Sensor`.

- [ ] Let it take a State, such as one that a `Sequence` with `event=True` sets at touchdown

### How Much Each Input Changes a Result

`linearize()` does this at one moment. Over a whole run, it would show how a result such as the largest height depends on every input, without a run for each one.

- [ ] The change of chosen results with chosen inputs, over a whole transient, including the instants of events

### Arrays

- [ ] Integrate one State that holds an array. It is an error today, and a `StateArray` with 1,000 values is slow
- [ ] Let a `Sequence` set a `StateArray`, and not only one number
- [ ] Save large arrays only when they are asked for. Three arrays of 100 numbers, with the positions they belong to, made a file of 35 MB for a run of 40 s


## Goals to Add

- [ ] **Size.** 20 separate copies of a model take no more than 20 times as long as one
- [ ] **The same answer at every run.** Whether a solve runs in Python or on compiled code should be decided by counting work and not by timing it. `PROGRESS.md` has this as open
- [ ] **More test models.** Many bodies, constraints, a sudden start from zero, and large arrays


## Remove the Built-In `Actuator`

`Actuator` reads its own `position` and also sets it, so a larger model that has one leaves the fast step loop. An actuator is a few lines, so each model can define the one it needs instead.

### Remove

- [x] `src/fullflow/System/Components/Actuators.py`
- [x] `from .Actuators import *` in `src/fullflow/System/Components/__init__.py`, line 13
- [x] `Actuators.py` in the file list of `src/fullflow/System/SYSTEM.md`, line 339

### Update the examples

Put this component in both. It gave exactly the same positions as `Actuator` in a test with travel limits, a speed limit and a switching command.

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
```

- [x] `examples/transient/29thrust_vectoring_lqr.py`, line 117
- [x] `examples/transient/27pid_throttle.py`, lines 610 and 620. Here `fuel_cd_position` and `ox_cd_position` start as an empty `State()`, which the built-in filled with the first command. This one needs a starting value, so set each to its first command before the steady-state solve.
- [x] Check that both give the same results as before.

### Update the README

- [x] The row for `Actuator` in the component table, line 2616
- [x] "Sequences, controllers, and actuators", from line 2989: replace the built-in in the valve example, line 3007, with the component above.

### Changelog

- [x] Say that `Actuator` is removed, and show the component above. It is in 5.0.1, so a model that uses it stops working until it defines its own. The version is 6.0.0 for this and the other changes that break models.
