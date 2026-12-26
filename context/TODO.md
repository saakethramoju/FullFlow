# Changes to Make

What to change, with examples. [NEXT_STEPS.md](NEXT_STEPS.md) has the order, which of them are for 6.0.0, and when each one is done. The owner approved all of these.

The problems were all seen on `performance`. None of the solutions have been tried, so the speeds to expect are estimates. Times without another note are from two cores and Python 3.13, at `f379b9f`, once each: measure them again before you start.


## Bugs

### A Large Dense Model Ends the Process

A dense model of more than 200 unknowns can end the whole Python process inside SciPy's `splu`. The matrix that it is given is exactly singular. A model of 215 unknowns did this in 12 of 30 runs after item 5, and in 4 of 23 before it. SciPy alone, given one of those matrices, prints "DGEMV parameter number 2 had an illegal value".

The reviewer's scripts are in `item5_review_scripts`, in the working folder of the session that did item 5.

- [x] Find out why a matrix that is exactly singular is made here, and whether the model really has one. It has none: an equation whose stored total jumps up from zero answers to no unknown at the first guess after the jump (the bug above this one), its row of the matrix is all zeros, and a matrix of more than 200 unknowns is kept by its entries that are not zero, so the row holds nothing. SciPy's sparse solver reads past its memory on a matrix whose rows and columns cannot be paired off by their entries; one that is singular in its numbers alone it refuses.
- [x] Never hand one to SciPy in a way that can end the process. Such a matrix fails as any singular matrix does, before the sparse solver sees it, and the step goes on the way a failed step does.


### A First Solve Ends Somewhere Else

The first solve of a script runs in Python and its repeats on compiled code. With `accuracy`, the two can end in different places. `context/benchmarks/problems/first_solve_differs.py` is a stiff oscillator, at `accuracy=1e-5` with results kept every 20 s. SciPy's Radau at 1e-11 ends at 1.4845757:

| Solve | Ends at | Points kept | Evaluations | Warning |
| --- | --- | --- | --- | --- |
| First, in Python | -1.5091930 | 32 | 16,041 | One stretch missed |
| Second and later | 1.4845746 | 31 | 2,042 | None |

In Python, no step from the start is small enough to be solved, so the first 20 s are one backward Euler step, which lands on the other branch. An extra point is kept at 25 s. With results every 5 s or every 1 s, both are right. A start at 1e-6 instead of 0 for the second value is right too. A component that cannot be compiled takes the wrong way at every solve. Measured at `f379b9f`.

Now every solve ends at 1.4845746 with 31 points kept and no warning, in 2,042 evaluations on compiled code and 2,045 in Python, also with the component in Python.

- [x] Find out why the steps in Python cannot be solved where the compiled ones can. They can be, from the same point. On neither route does Newton solve a backward Euler step of 1.25 s or more from the start, and on both it solves one of a third of a second. The compiled steps went on to shorter ones. Python had the general solver, which solved the step of 20 s to a point past the turn of the curve; the row after it failed, and that was taken to mean that shorter steps cannot be solved.
- [x] Take the same steps both ways, and keep results at the same times. A substep in Python is taken as the compiled code takes one: from the accepted point, with the same limit of iterations, and with Newton alone. The general solver takes what Newton cannot only where no step from the kept point is one that Newton solves. Every way of taking the steps gives the oscillator the same series to the last bit. A step that had to be made shorter leaves the rest of its interval to take, so the results after it are kept at the times asked for.
- [x] Do not take a long stretch as one backward Euler step when shorter ones can still be tried. A step in which a substep does not converge is followed by one a quarter as long, down to a thousandth of it, before the stretch is followed less closely.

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


### Close a Valve That Has a Length

A `DischargeCoefficient` with a `length` divides by the square of its coefficient times its area. A valve that closes during a run therefore stops the solve, by its coefficient or by its area, and also when it is only nearly closed. Without a `length` it works. `context/benchmarks/problems/closed_valve.py` shows the four cases.

Its inertia also uses the area of the opening, where the liquid that has to speed up is in the line. A new, optional input gives that area:

```python
DischargeCoefficient(..., length=2.0, line_area=5e-4)
```

- [ ] A closed valve has no flow, and one that is nearly closed is solved. The equation must stay well behaved as the opening goes to zero, also with `accuracy`
- [ ] `line_area` at the end of the signature. Left out, the results are what they are now
- [ ] An opening that closes by its area works when `line_area` is given, and also when it is not
- [ ] The README, the docstring and a test

### Private Names and Physical Words

The owner's rule: only `Lookup`, `Map`, `Sequence` and `Sensor` may be known to the backend, and only they may have names that begin with an underscore. Everything else is written as a user would write a component of their own.

Checked at `f379b9f`: the backend imports and names no other component, and copies of the components of three examples, in a file of their own, gave the same numbers and the same speed. Two things are left:

- [ ] Six components have private methods or attributes: `Composition`, `IsentropicNozzle`, `Bartz`, `Colebrook`, `Solid` and `Volume`. `context/benchmarks/problems/private_names.py` lists them. Give each a public name, make it a plain function of its module, or write it where it is used, whichever is simplest to read
- [ ] A name that becomes public must not turn up in what a run saves, or in `print(component)`
- [ ] `Solvers/steady_state/diagnostics.py` prints any list of pairs whose second item is a dictionary as `mdot=... x=...`. Print what is there, with no names of its own. Nothing but the printing changes
- [ ] `tests/test_backend_is_general.py` holds both rules, and also looks for such words in the text of the backend
- [ ] A test that copies a component into a file of its own, and compares its numbers and that it is compiled


## Speed

### Keep Results Without Copying the Model

A full history keeps every plain value that a component holds, at every kept point, as a copy. A table that a component was given is copied again and again, though nobody changes it. It is worst when an input is an expression, because every point is then put back into the Python objects after the run and recorded there.

From `context/benchmarks/problems/saving.py`, a tank with 2,000 steps, the twelfth solve, at `f379b9f`:

| Inputs | Rows in the table | Full history | Minimal history |
| --- | --- | --- | --- |
| Plain States | 10 | 0.015 s | 0.003 s |
| Plain States | 1,000 | 1.5 s | 0.004 s |
| One is an expression | 10 | 0.30 s | 0.003 s |
| One is an expression | 1,000 | 12 s | 0.004 s |

Full is what a script gets that says nothing about its history, so every first solve pays for this.

What was found: `blocks.record_sources` returns None as soon as one recorded value is an expression that compiled code does not keep, and `_replay` then goes through all steps. `checkpoints.captured` copies what the components hold at each point.

- [ ] Copy a value again only when it has changed, and find that out without going through all of it at each point
- [ ] Record inputs that are expressions, alone or in a `StateArray`, from what compiled code already works out
- [ ] Keep only what a later `linearize()` at that point needs, and make the rest when it is asked for
- [ ] A value that a component does change during a run is still right at every point

### Choose Between Two Texts

A model with an expression that gives one of two texts is solved in Python, at every run, though the text never changes. The same choice between two numbers is not. Any model that picks a group of a `Map`, a fluid or a material this way is slow.

- [x] Done. Which text it is, is a number of the solve to the code; see `PROGRESS.md` and "A text that an expression chooses" in `RESULTS.md`.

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

### The First Code of a Large Model

The first code of a model is made quickly and runs slowly. For a small model that is right. For one with much arithmetic the first solve then runs on slow code to its end, and the second one waits while the faster code is made beside it.

| | Solve 1 | 2 | 3 | 4 and later |
| --- | --- | --- | --- | --- |
| `context/benchmarks/problems/first_code.py`, 40 cells of 200 terms | 4.1 s | 3.2 s | 1.7 s | 1.5 s |
| The same, 100 cells of 100 terms | 6.0 s | 4.1 s | 2.5 s | 2.6 s |
| A private vehicle model, against its later solves | 7.5 | 8.5 | 1.0 | 1.0 |

In the private model, the first solve's evaluations took 5.5 times as long as those of the later ones, and reading and compiling were about half of that solve. Nearly half of the second solve was spent waiting for LLVM: it asked for one more small entry while the thread was in the middle of a large build.

- [ ] Compile a class once for all components made from it (item 6), and see what is left of these numbers before doing more
- [ ] Give the arithmetic of a model better code from the start where the solve ahead is long enough to earn it. A forecast by counted work, not by the clock
- [ ] A solve never waits for the faster code. Build in pieces small enough to let a waiting solve in between, or make what later solves need before the long build begins
- [ ] Small models are no slower at their first solve

### A Better Method for `accuracy`

`accuracy` takes 1, 2, 3 and more backward Euler substeps for each step and combines the answers. It is reliable, but it evaluates the model far more often than other methods do for the same actual error. From `context/benchmarks/problems/methods.py`, evaluations for an error of 1e-5 of each value's largest:

| Problem | `accuracy` now | Radau | Best of the others tried |
| --- | --- | --- | --- |
| Predator and prey | 35,531 | 3,063 | 1,315 |
| Orbit | 11,243 | 1,927 | 557 |
| Van der Pol, stiff | 2,042 | 381 | 275 |
| Robertson, stiff | 4,861 | 523 | 464 |

A second-order method is not the answer. One that chooses its own steps (two implicit stages, L-stable) was written for this comparison and needs 88,000, 98,000, 1,300 and 12,600 evaluations for the four.

Candidates are Radau IIA of order 5, and a stiffly accurate ESDIRK of order 4 or 5. `DESIGN.md` says why a one-step method fits: it starts again cleanly after a switch. Multi-step methods such as BDF have to build up again after each one.

The method has to hold for every model, and not only for ordinary differential equations:

- [x] Equations written as `(variable, stored, rate)`, where the stored value is a formula, and equations with a `Balance`. The error of the algebraic unknowns counts too, and they are solved at the end of every step
- [x] Stiff models, and models that are not stiff
- [x] `.derivative` in the model's own equations. The slopes that the method uses inside a step must fit it. Done for the rate of a quantity. The rate of a rate keeps the substeps, and the statistics say so
- [x] Switches, samples and Sensors, at the same instants as now. Results between steps, for locating a switch, come from the method's own curve where that is accurate enough. The steps end where they did. A switch is still located by taking steps to the times tried, and not from the curve of a step; a model with a Sensor that is held to its data keeps the substeps
- [x] Components that read `self.dt` or `.previous` assume backward Euler. They must still get right answers: keep the present way for them, or find a better one, and say in the statistics which was used. They keep the substeps, and `work_statistics["accuracy_substeps_reason"]` says why
- [x] Reading `.previous` does not always mean that. A component can carry on from the last accepted step with `total.value = total.previous + (change.value - change.previous)`, where `change` is integrated and `total` is set to something else while a switch is off. That is right at every stage of any one-step method, as long as both `.previous` are of the last accepted step. Such a model has to get the better method too. Put one in the tests, with the switch turning on during the run. `tests/test_stages.py` has the meter, whose switch turns on during the run. Whether the equations change with the step before is asked of the model where a run starts and after each change that no step led to
- [x] A step that cannot be solved, a value that jumps, and a start from zero, as in items 1, 2 and 41
- [x] The step that is accepted on three rows that agree and are all off, in `PROGRESS.md`
- [x] The first three points under "Open from item 41" in `PROGRESS.md`: `accuracy_tolerance.py`, `saturating_rate.py` and `stiff_long_steps.py`. What only item 37 can finish may stay, if the run says that it is off. All three end within the accuracy
- [x] **A run that does not reach the accuracy asked for says so in the warning at its end**, also where the accuracy is too close to `rtol`. This belongs to the item, so it does not have to be proposed first. Where substeps are solved less closely than a hundredth of the accuracy the run says so. A step by stages is solved as closely as its accuracy needs, whatever `rtol` is
- [ ] Take the old method out if nothing needs it any more. Not taken out: it is needed for the models above that keep it, for more than 200 unknowns, and where the stages give a stretch up

Done but for the last point, with what is open in `PROGRESS.md`. `accuracy=1e-5` stays the only thing a user writes. A solve without `accuracy` is backward Euler at `dt`, as before, with the same numbers.

### A Smooth `Map`

A `Map` draws straight lines between its points. The kinks cut short the steps of any method that takes long ones. In `context/benchmarks/problems/smooth_table.py`, a smooth table takes 1.8 to 2.8 times fewer evaluations at the same tolerance.

```python
Map(..., interpolation="smooth")
Map.from_hdf5(..., interpolation="smooth")
```

- [ ] Off unless it is asked for. Other values of `interpolation` give a clear error
- [ ] Continuous slopes, and never a value beyond the two points on either side of it, so that a density or a flow cannot go below zero. That has a price at the top of a curve: the monotone form in the script is ten times closer on average, but no closer at the worst place. Compare a few forms and tell the owner which one was taken and why
- [ ] Any number of inputs, logarithmic and uneven axes, extrapolation, and a group that changes
- [ ] On compiled code, with exact derivatives where straight lines have them
- [ ] Say in the guide when not to use it: a table with real corners

### Compile the Steps of `accuracy`

**After item 25.** Compile the steps of the method that it leaves.

The small steps that `accuracy` takes are still directed from Python, and `RESULTS.md` says that this is a large part of the time. Every run that uses `accuracy` would gain from it. The rod under "Choose Between Two Texts", with a text that is given, takes 0.0023 s with `dt=0.1` and 0.19 s with `accuracy=1e-5` as well, for the median of its third to fifth runs. It has one unknown, so almost none of that is arithmetic.

- [ ] Direct the small steps, their combination and the choice of the next step from compiled code

### Hard Steps on Compiled Code

A step that compiled code cannot solve is handed to the general solver, which evaluates the model in Python. A few such steps can take most of a run. The commonest kind starts with an integrated value at or near zero, as with anything that starts from rest or empty. "Open" in [PROGRESS.md](PROGRESS.md) says how such a step is solved.

`context/benchmarks/problems/from_zero.py` solves one model twice, started at zero and away from it, with `accuracy=1e-5`. A repeat takes:

| Cells | Started at 1,000 | Started at 0 |
| --- | --- | --- |
| 1 | 0.011 s | 0.25 s |
| 20 | 0.05 s | 2.1 s |
| 60 | 0.16 to 0.28 s | 8.0 to 8.6 s |

Of the 39,000 evaluations with 60 cells, 9,400 are in Python and take nearly all of the time. In a private vehicle model that is let go from rest, three steps of about 400 take four fifths of a repeat.

- [ ] The general solver evaluates through compiled code wherever the model has it, whatever kind of step it is working on: `_reach`, `_try_modified_newton`, least squares, and the consistency solve at a switch
- [ ] Fewer evaluations for a step that starts at zero. In a model of 215 unknowns, one step in which totals jump up from zero takes 4 to 20 s: see "Open from items 32 and 31" in `PROGRESS.md`
- [ ] The statistics say how many evaluations ran in Python, and why

### Located Switches

A `Sequence` with `event=True` finds the instant of its switch. In `context/benchmarks/problems/thermostat.py`, with about a hundred switches and one unknown, a repeat goes from 4 to 5 ms to 210 to 220 ms, with only a fifth more evaluations: 6,187 and 7,448. The time is Python directing the trial steps. With `accuracy=1e-6` it goes from 0.54 s to 1.1 s.

- [ ] Direct the search, the short steps after a switch and the consistency solve from compiled code
- [ ] The first solve too: its code for special steps is made when a switch needs it

### Every Kind of Solve

Steady solves, `initialize()` and `linearize()` are as much a part of FullFlow as transient solves. From `context/benchmarks/problems/each_solve.py`, a chain of cells written as a user would write it:

| | 10 cells, first | repeat | 60 cells, first | repeat |
| --- | --- | --- | --- | --- |
| Steady | 8 ms | 4 ms | 19 ms | 8 to 13 ms |
| `linearize()` | 11 to 19 ms | 8 to 12 ms | 130 to 250 ms | 120 to 170 ms |
| `initialize()` | 3 to 5 ms | 1 ms | 8 ms | 4 ms |

- [ ] `linearize()` still runs in Python, column by column. With 60 cells nearly all of its time is evaluations and the work around each, so compiled code and columns taken together where they do not touch each other should gain most here
- [ ] Steady solves and `initialize()` are mostly bookkeeping. `RESULTS.md` has where it goes. Do it once for a network, and not again while nothing in it has changed
- [ ] First calls count as much as repeats. Code that a transient solve has made is used by the others too, and the other way round
- [ ] Try for ten times. Where that cannot be reached, write down what was tried, what each gained, and what the rest of the time is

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

A run can stop at an instant that the model finds, but it takes a `Sequence` that marks it, a `Sensor` that reads the mark, a line to compare it with, and an abort. `Sequence.abort` takes a State instead:

```python
LANDED = State(0.0)
LANDING = Sequence(
    "Landing", NETWORK, target=LANDED,
    function=lambda t, height, landed: 1.0 if height <= 0.0 else landed,
    inputs=[HEIGHT, LANDED], event=True,
)
LANDING.abort(LANDED)       # the run stops when LANDED becomes 1
```

- [ ] With `event=True`, the run ends at the located instant, and the last point kept is that instant. Without it, at the end of the step
- [ ] `delay` and `message` work as they do for the other conditions, and so do several aborts
- [ ] Any State that is or becomes 1, also one that a component or an expression sets

### Solve Without Compiled Code

Once a model runs on compiled code, a breakpoint or a `print` that is put into a component is hardly ever reached. For finding faults:

```python
solver.solve(dt=0.1, t_final=10.0, compile=False)
```

- [ ] An argument of `SteadyState.solve()` and `Transient.solve()`. Every evaluation runs in Python, and gives the numbers of a normal solve
- [ ] The default is `True`, which means what happens now: FullFlow decides when code pays. It does not force anything, and the guide says so
- [ ] No other setting. Where code is kept, and when it is made, stay FullFlow's to decide. The folder can be deleted at any time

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
