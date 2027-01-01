# Transient Solver

`Transient` follows a network in time. At each step it integrates what is stored, such as mass, energy or momentum, and solves every algebraic equation of the network together with it.

How the equations are solved at each step, Newton's method, the Jacobian, bounds, and the scaling of equations, is the same as in a steady solve: see [STEADY_STATE_SOLVER.md](STEADY_STATE_SOLVER.md). This guide is about what time adds.

## A First Run

Water stands still in a pipe between a tank at 5 bar and an orifice to the air. The run starts at rest, and the liquid speeds up:

```python
from fullflow import *

network = Network("Feed System")

tank_pressure = State(5.0e5)      # Pa
node_pressure = State(4.0e5)      # Pa, a first guess
ambient_pressure = State(1.0e5)   # Pa
density = State(1000.0)           # kg/m^3
flow = State(0.0)                 # kg/s: the liquid is at rest

pipe = DarcyWeisbach(
    "Feed Line", network,
    mass_flow=flow, upstream_pressure=tank_pressure, downstream_pressure=node_pressure,
    length=5.0, hydraulic_diameter=0.0127, cross_sectional_area=1.27e-4,
    density=density, friction_factor=0.02,
)
orifice = DischargeCoefficient(
    "Orifice", network,
    upstream_pressure=node_pressure, downstream_pressure=ambient_pressure,
    density=density, discharge_coefficient=0.6, cross_sectional_area=5.0e-5,
)
Balance("Node", network, variable=node_pressure, function=flow - orifice.mass_flow)
network.track("Flow [kg/s]", flow)
network.track("Node [Pa]", node_pressure)

transient = Transient(network)
start = network.snapshot()
result = transient.solve(dt=0.01, t_final=0.5)

flows = result["tracked"]["Flow [kg/s]"]["values"]
for t in [0.0, 0.05, 0.1, 0.2, 0.5]:
    print(f"t = {t:.2f} s: {flows[round(t / 0.01)]:.3f} kg/s")
```

```text
t = 0.00 s: 0.000 kg/s
t = 0.05 s: 0.421 kg/s
t = 0.10 s: 0.616 kg/s
t = 0.20 s: 0.700 kg/s
t = 0.50 s: 0.707 kg/s
```

The flow rises to 0.707 kg/s, the steady flow of [STEADY_STATE_SOLVER.md](STEADY_STATE_SOLVER.md). The run starts from the values the States have, at the time the network is at, and goes on to `t_final`. `dt` is the time step that you choose. The other arguments of `solve()` are in the table of [STEADY_STATE_SOLVER.md](STEADY_STATE_SOLVER.md#arguments).

## One Step

A component gives its stored quantities in `dynamics` as `(state, rate)`. FullFlow takes each step with backward Euler: the rate is taken at the end of the step, where the new values are not yet known,

```math
x_{n+1} - x_n - \Delta t\, f(x_{n+1}, z_{n+1}, t_{n+1}) = 0
```

and the algebraic unknowns $z_{n+1}$ are solved for at the same time. This makes the method implicit: it is stable for stiff models, but each step needs a solve.

With `(unknown, stored, rate)`, the solver changes `unknown` and integrates `stored`:

```math
s_{n+1} - s_n - \Delta t\, f_{n+1} = 0
```

So a volume can solve for its pressure while it keeps its mass, or for its temperature while it keeps its energy. [CUSTOM_COMPONENTS.md](../System/CUSTOM_COMPONENTS.md) shows both forms.

A component can read `self.dt`, the length of the step being tried, as [CUSTOM_COMPONENTS.md](../System/CUSTOM_COMPONENTS.md#the-step-size-selfdt) shows, and `.previous`, as in [SYSTEM.md](../System/SYSTEM.md#values-of-the-steps-before).

The equations of a step are, in this order: the integration of each `dynamics` entry, the `balances` of components, and the user `Balance` objects.

The integration equations are scaled by FullFlow itself and not again:

```math
R = \frac{s - s_{\mathrm{old}} - \Delta t\, f}{\Delta t\, \max\left(|s|,\ |s_{\mathrm{old}}|,\ |\Delta t\, f|,\ 1\right)}
```

Dividing by $\Delta t$ keeps a short step from passing with a State that has not moved. The other equations are scaled as in a steady solve. A difference for the Jacobian that would land past the end of a `Map` axis is taken the other way. A step is accepted when its largest scaled residual is at most `rtol`, which is `1e-8` for a transient.

### How a Step Is Taken

1. Choose the end of the step: `dt` on, or sooner, to stop at `t_final`, at a point of a `Sequence` table, at a sample of a controller or at an abort.
2. Start from the last accepted values, set the time, and apply the commands.
3. Solve the equations at the new time, by Newton's method with Broyden updates. A first guess that already passes the test is taken as it is. The Jacobian is kept from step to step, moved to a new `dt` where that is exact, and made again when Newton slows down, when `dt` sits in the equations in another way, as in a rate or a component's `self.dt`, and when a switch, an event or a change of the equations makes it old.
4. Check the scaled residuals against `rtol`, then accept the step.
5. Check `Sensor` events and switches, keep the results, and go on.

A step that fails with the Jacobian kept from earlier steps is first tried again with a new one. A step that still fails is taken again from the last accepted values with half the step, up to eight times and never below `dt * 1e-9`. If no size works, the step is tried once more in another way: the scale that each stored value's error is measured against is first held at its value from the start of the step. This helps where a first guess is far off, as when a rate jumps. If that fails too, the solve raises `TransientStepError`, with what is wrong with the equations, or the equations that are furthest off: see "When a Solve Fails" in the [steady-state guide](STEADY_STATE_SOLVER.md#when-a-solve-fails).

So a step without `adaptive` is `dt` long, and shorter only in these cases: to end at one of the times of step 1, to land on a switch (see [Switches and Events](#switches-and-events)), or to be tried again after a failure. A step is never longer than `dt`. With `adaptive`, FullFlow chooses the steps itself: see [`adaptive`](#adaptive).

### How Close the Answer Is

`rtol` says how well the equations of each step hold. It does not say how far the steps are from the true curve. Backward Euler is of first order: half the step gives half the error. To see the error, run again from the same snapshot with `dt` halved, and compare what matters to you, such as peaks and the times of events:

```python
network.restore(start)
fine = transient.solve(dt=0.005, t_final=0.5)
print(f"{fine['tracked']['Flow [kg/s]']['values'][10]:.4f} kg/s at 0.05 s, where dt = 0.01 s gave {flows[5]:.4f}")
```

```text
0.4281 kg/s at 0.05 s, where dt = 0.01 s gave 0.4209
```

A smaller `rtol` does not make this error smaller. `adaptive` does.

Anything that swings loses its swing too fast with a fixed `dt`. The steps add a damping ratio of about `3.14 * frequency * dt`, with the frequency in Hz: 0.03 for a swing of 1 Hz at `dt=0.01`. Where the size of a swing matters, as for slosh, bending or the stability of a controller, make `dt` small enough for this to be well below the damping of the model, or use `adaptive`. `linearize()` gives the frequency and the damping of each swing without any steps: see [LINEARIZATION.md](LINEARIZATION.md).

## `adaptive`

With `adaptive=True`, FullFlow chooses its own steps: short where the model changes fast, long where it does not. It keeps the estimated error of each step below a tenth of a percent of each unknown, and you have no step to choose. `dt` then sets only how often results are kept.

To come closer, give the error that is allowed as a number. `adaptive=True` is the same as `adaptive=1e-3`, and a smaller number gives a closer answer:

```python
network.restore(start)
exact = transient.solve(dt=0.01, t_final=0.5, adaptive=1e-6)
print(f"{exact['tracked']['Flow [kg/s]']['values'][5]:.4f} kg/s at 0.05 s")
print(transient.work_statistics["adaptive_stage_steps"], "steps")
```

```text
0.4356 kg/s at 0.05 s
81 steps
```

`adaptive=True` already removes most of the error of the steps. A smaller number takes more work.

A step is taken with three stages: the equations are met at three times inside the step at once, and the last of them is its end. This is the Radau IIA method of order 5. The same stages give a second answer of lower order, and the difference between the two is the estimate of the error. A step whose error is too large is taken again, shorter. The method is made for stiff models and for algebraic equations, and for the same error it evaluates the model far less often than backward Euler does.

Some models cannot take such a step. For them a step is worked out several times instead, with 1, 2, 3 and more backward Euler substeps, and the answers are combined so that their errors cancel. These are:

- a component whose code reads `self.dt`;
- equations that change with the step before, as a rate that reads `.previous`. A value that is only carried on from the last accepted step, as `total.value = total.previous + (change.value - change.previous)`, takes the stages;
- a component that runs in Python and works out a plain number from what that number was at its last call;
- the `.derivative` of a `.derivative`;
- a `Sensor` that is held to its data;
- a model with more than 200 unknowns;
- a stretch in which the stages cannot be solved.

`work_statistics["adaptive_stage_steps"]` and `work_statistics["adaptive_substep_steps"]` count the steps taken each way, and `work_statistics["adaptive_substeps_reason"]` says why a model keeps the substeps. `statistics=True` prints the same.

What to know:

- Results are kept at the same times as without `adaptive`: every `dt`, and at switches and the points of a command. A step that cannot be taken whole is taken in two, and the end of the first half is kept as well.
- A first solve, which runs in Python, and the repeats on compiled code take the same steps.
- "That fraction of each unknown" is measured against the largest size the unknown has had in the run, the step at hand included. An unknown that stays below 0.001 is held to an absolute error of 0.001 times that number.
- The error of one step is held to a quarter of the number you give, because the errors of the steps add up. The results are then within the number you give in most runs. No solver can promise it for all: a model that swings for thousands of periods drifts further.
- A `Sequence` function that acts on the last accepted values of its inputs, with neither `event=True` nor `sample_rate`, acts once for each `dt`, and its command is held in between. Without `adaptive` it acts once for each step, which is the same thing.
- A `.derivative` that the equations read is the slope of the step's own curve at each stage. A `.derivative` that is only tracked is the slope of that curve where the step ends, which is less close than the values: expect ten to a hundred times the number. Rates are not part of the error estimate, because a rate jumps wherever its quantity has a kink.
- A rate with a kink or a jump, as one held between two limits, is followed by shorter steps around it. A rate that goes to and fro at every step, as dry friction at rest written with a sign, cannot be followed: the solve ends with `TransientStepError`, as it does without `adaptive`.
- A fast swing that nothing damps is followed through every swing, which can take far more steps than `dt` suggests. Backward Euler, and the substeps, step over such a swing and give a smooth answer.
- Substeps are solved to a thousandth of the number where the model allows it, and never less closely than `rtol`. Where they can only be solved less closely than a hundredth of it, the combined answer can be off by more than it: the solve then says so in a `RuntimeWarning` when it ends, and `work_statistics["adaptive_loose_steps"]` counts the steps. Stages are solved as closely as `adaptive` needs, whatever `rtol` is.
- A step that cannot be solved is made shorter. Right after a switch or a kink, a model can change faster than any step FullFlow is able to solve. Such a stretch is followed ten times less closely, then ten times again, down to 0.01, and at the last as one backward Euler step. When the solve ends, one `RuntimeWarning` says how many stretches these were, where the first one was and how closely the worst of them was followed. `work_statistics["adaptive_missed_steps"]` and `work_statistics["adaptive_coarsest"]` hold the same; the second is `inf` where a stretch was taken as one backward Euler step.
- Where a rate is read back into the equations that set its quantity, no step is shorter than a few times the feedback time of the rates (see [Rates](#rates)), because a shorter one has no sensible solution. A stretch that would need shorter steps is followed as closely as these reach, and one too short to be cut in two is taken as one backward Euler step; the warning counts both.
- It works on every network. Steps that the compiled code does not take are taken by the general solver in the same way, more slowly, and a run goes from one to the other as it needs to.
- Python directs each step by stages. For a small model whose results are kept at every short step that costs more than the model does, and a repeated solve can take up to 1.7 times as long as it did, though it evaluates the model less often. Most models whose evaluation is the larger cost, as those that call property packages, gain.

## Starting Values

A run starts from the values the States have. In the first run the node started at its guess of 4 bar, which does not fit a pipe at rest:

```python
print(result["tracked"]["Node [Pa]"]["values"][0])
```

```text
400000.0
```

`initialize()` solves the algebraic equations at the start, and leaves what is stored as it was given:

```python
network.restore(start)
transient.initialize()
print(flow.value, node_pressure.value)
```

```text
0.0 100000.0
```

With no flow, the node is at the pressure of the air. The flow is stored, as the momentum of the liquid, so it keeps its value. For `(state, rate)` the State keeps its value. For `(unknown, stored, rate)` the stored quantity keeps its value, worked out from the starting values, and the unknown may change. Unlike a steady solve, `initialize()` does not ask the rates to be zero, and does not move the time.

`initialize()` changes the network in place and returns `None`. It takes `rtol` (`1e-8`), `ignore_balances`, `verbose` and `statistics`. If it cannot solve the equations, it puts the starting values back. Without it, `solve()` starts from the values as they are, and its first step makes them fit; a `Sequence` with `event=True` that switches with that jump switches as close to the start as a step can be solved, or at the start (see [SEQUENCE.md](../System/Components/SEQUENCE.md)). A later `solve()` of the same `Transient` checks again that its start fits, also after a restore, and solves only where it does not.

Use `SteadyState(network).solve()` instead where the start must be at rest. The two can follow each other, as when components are added after a steady solve. [`6bang_bang_control.py`](../../../examples/transient/6bang_bang_control.py), [`8flow_mixer.py`](../../../examples/transient/8flow_mixer.py) and [`25sudden_valve_opening.py`](../../../examples/transient/25sudden_valve_opening.py) use `initialize()`.

## Switches and Events

A `Sequence` sets a State from a table in time or from a function, and a `Sensor` watches for a line to be crossed. [SEQUENCE.md](../System/Components/SEQUENCE.md) and [SENSOR.md](../System/Components/SENSOR.md) show how to write them. This is what the solver does with them.

The points of a `Sequence` table are steps of their own, so no step goes over a jump. How the function of a `Sequence` is called, once a step, as part of the equations, at located switches or at samples, is in [SEQUENCE.md](../System/Components/SEQUENCE.md#a-controller). Samples are counted as whole numbers of samples, so they fall at exact times.

A switch is located to a millionth of the step it falls in, by more trial solves. A switch that is due at an accepted time is applied there without moving the time, and the results keep two points at that time, as at a jump: the one before the switch and the one after. Changes of a table in time are applied at their time in the same way, and a short step is not forced. A switch that fails to settle is taken back.

To land on a switch, a run takes no step shorter than a millionth of `dt`, or than rounding allows for the `rtol` in use (about `1e-15 / rtol` seconds), because no equation can be solved over a shorter one. A switch found in the last of its step is taken at the end of that step, and the one point kept there holds what follows the switch; which of the two a switch on a kept time is can depend on the last digit of that time, as `t >= 0.3` where steps of 0.1 add up to 0.30000000000000004. A switch found right after the start of its step is taken that much after it, and the last step of a run ends at `t_final`.

After a large change of a mode in time, the Jacobian is made with one-sided differences for the next sixteen accepted steps, so that a difference does not reach across two regimes of flow; the summary says when this happened.

## Rates

[SYSTEM.md](../System/SYSTEM.md#rates-of-change) shows how to read the rate of any value. With backward Euler, the rate is

```math
\dot q = \frac{q_{\mathrm{new}} - q_{\mathrm{old}}}{\Delta t}
```

where $q_{\mathrm{new}}$ is the value the step is solving for and $q_{\mathrm{old}}$ the value at the end of the step before. A rate of a rate takes the same formula again. The rate is solved for with the rest of the step, so equations can read rates: an inertia or a damping term needs nothing special, and rates get closer as `dt` gets smaller.

```python
print(f"{flow.derivative.value:.2f} kg/s^2 at the start")
```

```text
10.16 kg/s^2 at the start
```

After `initialize()`, the liquid at rest feels the whole 4 bar between the tank and the air: its rate is that pressure, times the area of the pipe, over its length.

- A State that is integrated in `dynamics` has exactly the rate its component declares. Inputs that nothing changes have a rate of 0.
- At the start of a run, and right after a point of a table, a switch or a `Sensor` event, there is no value before to compare with. FullFlow then takes a few small steps ahead that it throws away, the first a tenth of `dt`, to find the rate, and compares from the value after the event. A jump in a value never shows as a spike of `jump / dt` in its rate. Those steps are solved more closely than `rtol`, because the rate is a small difference of their answers divided by a short step: Newton goes on until its next step would move no unknown by more than `rtol` of its size, less in the proportion of the step to `dt`.
- A step can be far shorter than `dt`, such as the rest of a step in which a switch was located just before a kept time. Where a rate is read back into the equations that set its quantity, such as an acceleration taken from a velocity and used in the pressure that sets the thrust, the rate feeds back into itself after a short time of its own, and a step about that long has no sensible solution. FullFlow measures that time for each model while it finds the rates after a start or a switch, at no cost, and keeps the last one it measured; if a short step comes before anything was measured, it is measured then. A step shorter than four times that time, and any step shorter than a step ahead that cannot be solved, has its rates measured over a tenth of `dt`, counted back from the last value along the rate the model already had. The States are still integrated over the step itself. A model whose rates do not feed back, and every step of ordinary length, is never treated this way.
- In an equation that reads a rate, the largest term of a very short step is the rate's, and it says ever less about the unknown as the step gets shorter. A step shorter than 0.7 `dt`, in a model whose equations read a rate or whose components read `self.dt`, is therefore also solved until Newton's next step would move no unknown by more than `rtol` of its size, less in the proportion of the step to `dt`, and its Jacobian is made with a difference step that is as much shorter.
- An equation written with the rate of its own unknown, such as `Balance("Line", network, variable=q, function=head - R * q - L * q.derivative)`, is the rate equation of that unknown: the unknown has a history, like a State integrated in `dynamics`. After a switch and in `initialize()` such an unknown keeps its value, and the steps ahead give its new rate. FullFlow asks at each such instant whether a small change of the unknown moves its own equation more through its rate than directly; if not, it is solved for as any unknown is. If the other equations cannot be met with the unknown kept, it moves. The question costs a few evaluations at each switch, and only in a model whose balances read rates.
- A `Sequence` function and a `Sensor` line that read a rate read the rate the start of the run has. The rate of a step lags a little behind the exact rate, so a line on a rate is passed at the kept time at which the step's own rate passes it.

## Results

`solve()` returns a dictionary. `history` decides what is in it:

| `history` | What is kept |
| --- | --- |
| `"full"`, the default | Every accepted step: `time`, and the history of each tracked quantity, component and `Balance` |
| `"tracked"` | The history of each tracked quantity. Components and balances only at the end |
| `"minimal"` | Only what `store` names |

Each tracked quantity has `initial`, `final`, `min`, `max`, `time_min` and `time_max`, and with a history also `time` and `values`, both NumPy arrays:

```python
network.restore(start)
result = transient.solve(dt=0.01, t_final=0.5)
node = result["tracked"]["Node [Pa]"]
print(f"node from {node['min'] / 1e5:.3f} to {node['max'] / 1e5:.3f} bar, {len(node['values'])} points")
print(round(result["components"]["Orifice"]["mass_flow"]["final"], 4))
print(result["solver"]["success"], result["solver"]["accepted_steps"])
```

```text
node from 1.000 to 3.779 bar, 51 points
0.7073
True 50
```

- `min`, `max` and their times are taken at the accepted steps, not between them. Where the same value is reached twice, the first time is kept.
- A value that is not a single number, such as an array or a text, has `initial` and `final` but no `min` or `max`. An array has them for each element.
- A list, a tuple or a dictionary that does not change from one step to the next, such as a table that a component was given, is kept once: its `values` hold the same object at those steps, so copy it before you change it.
- An object of a class of your own that a component holds is copied at each kept point, so its `values` show what it held then. What it holds of FullFlow's, such as a State or a component, is itself in each copy.
- With `history="tracked"` or `"minimal"`, a solve holds in memory what it was asked to keep and the last few tens of thousands of steps, however many steps it takes.

### Keeping Only a Few Values

With `history="minimal"`, a solve keeps only the values you name in `store`, each in the group you give it:

```python
network.restore(start)
result = transient.solve(
    dt=0.01, t_final=0.5, history="minimal",
    store={
        "inputs": {"Tank [Pa]": tank_pressure},
        "outputs": {
            "Peak node [Pa]": (node_pressure, "max"),
            "Flow [kg/s]": "final",
            "Node [Pa]": (node_pressure, "trace"),
        },
    },
)
print(result["inputs"]["Tank [Pa]"], round(result["outputs"]["Flow [kg/s]"], 4), len(result["outputs"]["Node [Pa]"]))
```

```text
500000.0 0.7073 51
```

| Word | What is kept |
| --- | --- |
| `initial`, `final` | The value when the solve starts, and when it ends |
| `min`, `max` | The smallest and the largest value |
| `time_min`, `time_max` | The time at which the value was smallest, and largest |
| `trace` | Every kept value, with `time` beside it in the result |

- A State alone keeps its value at the end. `(State, word)` keeps what the word says. A word alone keeps that of the track of the same name, as `"Flow [kg/s]": "final"` does.
- One name keeps one value. To keep the largest value and its time, name them both.
- The names of the groups are yours, and a group may hold groups. `store` may also name values with no group. `time`, `solver`, `events`, `history`, `metadata` and `diagnostics` are taken by the result itself.
- The result has those groups, `solver`, `events` and `history`, and `time` when a trace is kept. It has no `tracked`, `components` or `balances`.
- A value that is not a number, such as a text or a truth value, can be kept as `initial`, `final` or `trace`.
- A solve that fails keeps what it reached, and writes it to the file when there is one, and raises its error as usual. `result["solver"]["success"]` is then `False`, and `result["solver"]["stop_reason"]` holds the error.
- `store` with another history, and `history="minimal"` without `store`, are errors.

### Saving to a File

`filename="runs"` saves the result to `runs.h5`, and `transient.save("runs")` saves it after the solve. [EXPORTS.md](../Exports/EXPORTS.md) shows how several runs share one file, and what a file holds. [PLOTTING.md](../plotting/PLOTTING.md) draws it.

A full history also keeps what `transient.linearize(times=[...])` needs at any time of the run. The other histories keep only the last point, so they can be linearized there and nowhere else. See [LINEARIZATION.md](LINEARIZATION.md).

## Running a Network Again

Build the network and its `Transient` once, take a snapshot, and restore it before each run, the first one too. Then change only the inputs of that run:

```python
peaks = {}
for area in [4.0e-5, 5.0e-5, 6.0e-5]:
    network.restore(start)
    orifice.cross_sectional_area.value = area
    result = transient.solve(dt=0.01, t_final=0.5, history="minimal", store={"Flow [kg/s]": "max"})
    peaks[area] = round(result["Flow [kg/s]"], 4)
print(peaks)
```

```text
{4e-05: 0.5997, 5e-05: 0.7073, 6e-05: 0.7969}
```

If the starting values are to be made consistent, call `transient.initialize()` before you take the snapshot. A `Transient` that is used again checks that the equations and the connections are as they were, and sets itself up again where they are not. Jacobians and what Newton learned are not carried from one run to the next.

A restore puts back the values of the States and what they held at the steps before, what each component holds, what controllers remember, what sensors have seen, the formulas of States and their bounds. Every State and component stays the same object, so every connection holds. What a component holds in plain attributes comes back as it was: numbers, texts, arrays, lists, dictionaries, sets, a `deque`, and classes of your own made from these. A list, a dictionary or an array that was changed is filled again where it lies, so two components that share one, such as the two ends of a delay line, still share it.

A snapshot belongs to its network. It cannot be restored to another network, or after components were added, removed or connected another way: take a new snapshot then. What lies outside the network, such as a module's own variables, a random number generator of your own or an open file, is not put back.

To start from a saved run instead, see [EXPORTS.md](../Exports/EXPORTS.md#start-from-a-saved-run).

### Changing More Than States

A State is the best place for an input that changes from run to run, and changing it compiles nothing again. A study may also change what a component holds as a plain attribute, as `tank.table = new_table` or `tank.table[:] = new_table` after the restore, or what a helper object, its class or a module holds for it, as `settings.gain`. FullFlow notices the first change and compiles the model once more. From then on it reads those values when the code runs, so later changes cost nothing. This holds for:

- a number, whole or not, and an array of floats, as long as the array keeps its shape;
- a tuple, a list or a dictionary of these, such as `coefficients={"cd": 0.6, "area": 0.2}`;
- the numbers of a settings object, whether the study changes the object or puts another in its place.

A number that was whole and is given a fraction, or the other way round, is compiled for once more.

Some values decide what the model does, and cannot be read while the code runs: a name such as `law="sqrt"`, a whole number that sets a size or a loop count, an array of another shape. FullFlow compiles once for each such value and keeps the code of the last seven, so a study that switches between a few choices compiles each one once. A value of this kind that is new at eight solves in a row is no longer compiled for: the components that read it run in Python from then on, and the rest of the model stays compiled.

A text that a formula chooses is not such a value. With `label <<= lambda: "water" if case.value == 0 else "oil"`, the code works out which text it is when it runs, as it would for two numbers, so a study can give `case` another value at every solve.

Change such values between solves, or in a component's own `evaluate_states()`. What a function given to a `Sequence` or a `Lookup` may change is in [SEQUENCE.md](../System/Components/SEQUENCE.md#a-controller) and [LOOKUP.md](../System/Components/LOOKUP.md#what-a-lookup-expects-of-its-function).

### Many Runs at Once

[`MonteCarlo`](../Studies/MONTE_CARLO.md) draws inputs at random and runs them in several processes in one call, and [`Calibration`](../Studies/CALIBRATION.md) fits inputs to measured data. For a sweep over a grid, `generate_map` takes `workers`: see [MAP.md](../System/Components/MAP.md). For a study of your own, use one process for each core. Python threads do not make it faster.

- Build the network, its snapshot and its `Transient` at the top level of the script, so that each process builds its own copy once.
- In the function that runs one case, restore the snapshot, set the inputs, solve, and return a few numbers rather than the whole result.
- Make the cases in the main process, under `if __name__ == "__main__":`, and hand them to `concurrent.futures.ProcessPoolExecutor`.
- To keep every run in one file, give each its own `group`: see [EXPORTS.md](../Exports/EXPORTS.md#many-runs-in-one-file).

Never share one network between processes or threads. A run in a worker process gives the numbers of the same run alone, to the last digit.

## Compiled Code

You do not have to do anything for this section, and there is no setting. It says what happens, and why a model can be slower than you expect.

The first solve of a network works out the order of its components, as [STEADY_STATE_SOLVER.md](STEADY_STATE_SOLVER.md#how-the-solver-works) says. FullFlow then reads the Python of each component and compiles the whole model, with the steps that solve it, into machine code. Everything that is known when the solve starts is settled then: which States are connected, the shapes of arrays, options, constants. Only numbers are left to work out. `if`, `for` and `while` that depend on numbers stay as they are, so a component may branch on its data or iterate until it converges.

### When a Model Is Compiled

Compiling takes a few tenths of a second for a small model and a second or two for a large one. Many solves are over sooner than that. So a solve starts in Python, and FullFlow compiles the model when that saves time:

- before the first step, when the model is large enough that its steps would clearly take longer in Python than compiling does;
- after the first few steps, when their times show that the rest of the solve would take at least twice as long as compiling;
- at the start of a later solve, once the solves so far have added up to the time of compiling. A study gets its compiled code this way after a few samples.

A script that is run again and again makes one solve each time. FullFlow keeps a note of how long the script's solve took in Python and on compiled code, and how much time in Python its runs have added up to. The second or third run compiles, and later runs start on the saved code when that was the faster way. Editing numbers in the script does not start this over.

The first code of a model is made quickly, so that a script that runs once is not kept waiting for speed it will not use. FullFlow makes faster code for a part of the model once that part has lost a share of the time the faster code takes to make: a tenth of it once the model is solved a second time, and half of it in the middle of a long solve that is expected to go on for longer than that. The faster code is made beside the solve, on a thread of its own, and the solve takes it up when it is ready, so no solve waits for it. It is kept in the folder of compiled code, and the processes of a study share it.

A solve in Python and a solve on compiled code give the same answer to rounding, as two computers would. Two solves on the same code, of any kind, give the same answer to the last digit.

The loop that takes the steps is one program for every model, and comes with FullFlow already read. Its machine code is made once in a folder, in a few hundredths of a second, so a model waits only for its own equations.

A model can be of any size. A loop inside a component is written out turn by turn, up to 512 turns; a longer one leaves that component to Python. A model with more than 200 unknowns takes its steps on compiled code with a sparse Jacobian: one evaluation for each group of unknowns that share no equation, and a sparse factorization. A step with a switch or a command is taken by the general solver in such a model, on the same equations and with the same kind of matrix.

### What Runs in Python

What the compiler cannot read runs in Python, and gives the same answer. With `verbose=True`, the summary ends with a table, "Evaluated in Python", that names each part and gives the reason.

- A `Lookup` whose function builds an object or comes from another package, such as a property package, is called in Python, once for each new set of inputs. Everything that uses its outputs stays compiled.
- A component that prints, draws random numbers, or calls something the compiler cannot read runs in Python by itself, each time a value it reads is new. The rest of the model stays compiled. The same goes for a `dynamics` or a `balances` alone: the table then says "its dynamics runs in Python", and the `evaluate_states()` of that component can still be compiled.
- That needs FullFlow to see, from the text of the component, every value it reads and every State it gives a value. So the component, and its own methods that it calls, may use the `.value` of its States and `StateArray`s, `self.rate.derivative.value`, `self.network.time.value`, its own numbers, texts and arrays, and functions that work on what they are given.
- **Where such a component does more, the whole model runs in Python**, which can be a hundred times slower. The table then says "The whole model", names the component, and gives both reasons: what the compiler cannot read, and why Python cannot run that component by itself. These do more: a component that keeps something for itself, such as `self.count += 1`, a list it adds to or an array it changes; one that reads `.previous` or `self.dt`; one that hands a State, or itself, to a function; one that gives a State a text or an object; one that calls `super()` or has an `import` in it; and one that calls a function which reads a State that it was not given, however the function comes by it: a name of its module, a default value, a class or an object that holds it. Move the line that the compiler cannot read into a component of its own, and give what it works out to the other one through a State.
- A model that integrates a State which holds an array, as `State(np.ones(1000))` in a `dynamics`, runs in Python whatever else is in it. A `StateArray` is compiled.
- A State whose value is set to another State, as in `state.value = other`, holds no number, and takes the model to Python too. Write `state <<= other` or `state.value = other.value`.
- A `Lookup` whose function runs in Python, and whose result a component in Python reads, runs in Python at its own place in the order.
- A network whose components cannot be put in one fixed order, or that has a `Lookup` with input priorities that has not settled on its inputs, is solved by the general solver. A `Lookup` has settled once the first input of each group that has a value is one it was given.
- Components that leave numbers for each other on an object they share are put in the order that needs, as if a State went between them. Where they do so in a loop, which no State shows, Python solves the model.
- A `dynamics` or `balances` property that returns one State on one side of a test on a value of the solve, and another State on the other side, runs in Python, and Python takes the steps at which the States change: the equations should name the same States at every evaluation. A formula written in the property is such a State. Work the number out in `evaluate_states()` and return the State that holds it.

A formula that chooses between a few texts is compiled as one that chooses between numbers: see [Changing More Than States](#changing-more-than-states). A component can compare such a text (`== "water"`, `in ("water", "oil")`), look it up in a dictionary, call a method of it such as `.startswith()`, write it into an f-string, and hand it to a function, to a `Lookup` or to `Map.from_hdf5(group=...)`. So is a name chosen inside `evaluate_states()`, and so are `None` and the members of an `Enum` in the place of a text. A State holds one text through the steps the compiled loop takes; the step at which its text becomes another one is taken in Python. A component that gives such a text to a State, or keeps it as an attribute, takes the model to Python.

### Python's Own Rules

Arithmetic gives the numbers Python and NumPy give, to the last bit: a floor division and a remainder, a comparison with a NaN or an infinite number, the sum of an array, and Python's own `sum` of floats, which corrects its rounding from version 3.12 on. Where compiled code cannot give Python's answer, it stops, and Python works that evaluation out: for a whole number that 64 bits do not hold, a whole number in an array beyond 2**53, or a division that Python refuses and NumPy does not. A NumPy function of truth values alone, which NumPy works out in half precision, is evaluated in Python.

A `try` is compiled as Python runs it. A statement of its block that fails at every evaluation, such as the lookup of a key that a dictionary of the component does not have, goes on with the handler. Where Python would fail only on some of the ways through the code, that way is left to Python. An error that depends on the numbers, such as a division by zero, ends that evaluation on compiled code, and Python evaluates the point with its own `try`.

These run in Python: a `finally` whose handler leaves with `return`, `break` or `continue`; what `zip`, `map`, `filter`, `enumerate`, `reversed` or a generator gave, gone through a second time; a name given with `:=` in a part of an expression that a value of the solve may skip; a question about the kind of a number, such as `isinstance(y, int)`, where `y` is a whole number on one way and a float on another; an array that was given to a State and is written into afterwards; and a `with np.errstate(...)` that makes NumPy raise. While `np.seterr` is set to raise, nothing is compiled at all, because compiled code gives NaN or infinity there and goes on where Python stops.

A list or a dictionary that a function makes may be changed where it was made. Where it is changed on one side of a test on a value of the solve, or inside a loop that stays a loop, that side is left to Python.

Numbers and arrays kept as 32-bit floats are worked out in double precision, so their results differ from Python's by about 1e-7.

### How the Code Is Checked

FullFlow checks its compiled code rather than trusting it. Code that has given no step yet in a process is first compared with Python: the equations of a step are worked out both ways at the point the solve stands at and at a point a little way off, which takes six evaluations of the model, once. Where the two do not agree, Python solves the network from there on, and the summary says so. The comparison leaves the model as it found it, so a component that remembers the highest pressure it has seen never sees the point a little way off.

Everything else the code was built around is compared with the network at the start of each solve: which objects are connected, options, tables, and plain numbers on a component, a helper object, a class or a module. If one of those has changed, the model is compiled again, or read where it runs, as [Changing More Than States](#changing-more-than-states) says. The same check is made in the middle of a solve after a point that only Python could evaluate, and at every step of a network in which a component has code of its own that the solver calls between steps.

An equal copy stands for the object the code was made with, since a restore puts back copies of lists and objects, as long as the code does not ask which object it is. Where it does, as in `regime is LAMINAR`, the objects are kept as themselves. A State holds its own copy of a list, a dictionary or an object it was given, from the first solve on.

What a study changes between solves is followed also where a name stands between the code and the value: a built-in function, a module, a partial or a bound method that a module or a class of the model holds under a name, the default value of an argument, the key function of a `sorted`, and the `__str__`, `__repr__`, `__format__`, `__lt__` or `__iadd__` that a class of the model writes.

The text of a component is read from its source file. A file that was edited and loaded again is read as it is now. A file that was edited and not loaded again no longer says what the program runs, so its functions are then evaluated in Python. A function that a tool gives new code in place, as a notebook's autoreload does, is compiled again.

### The Folder `fullflow_cache`

Compiled code is kept so that the next run of the same model loads it. Everything is in one folder, `fullflow_cache`, in the directory Python was started from. A note inside says what it is, and the folder keeps itself out of Git. It is safe to delete at any time. A file in it that is cut short, changed, or left under another file's name by a sync or a restore, is compiled again.

The folder also keeps what FullFlow found when it read the model: which values the code takes as fixed, and where in the model each value lies. A later run checks all of it against the model as it is now and, when everything still holds, starts from the kept code without reading the model again; for a large model, reading is most of the wait before the first step. If anything is not as it was, such as a number a component holds, a line of its code or the way the components are connected, the model is read as on a first run and gives the same results. What was kept is compared with Python at its first step, like all compiled code. This is done for models in which every component is compiled, no function is called in Python, and no plain attribute was seen to change between solves; other models are read at every run.

Several models of one make may be kept side by side. Where a kept model did not fit because a component held another value, FullFlow notes which attribute it was, and keeps each model of that make under what it holds there: a script that builds a nominal case and others finds each of them again at its next run. A study that builds a new model with other numbers for every sample is not kept sample by sample: after four models in a row for which nothing kept fits, the process reads the models of that make as it would with nothing kept, and the processes that share a folder keep at most eight such models of one make an hour.

The notes about how long each script's solve took, about the order its components need, and about which plain attributes a study changed are in `notes`, a few numbers each. A note that no longer fits its model costs a little time and changes no result.

The folder holds at most 256 MB; the files used longest ago are removed first. Only files that FullFlow put there are counted and removed. If the folder cannot be written, FullFlow compiles at every run that is long enough to need it. Changing the numbers of States does not compile again; adding, removing or connecting components another way does.

### Without a Compiler

Where `llvmlite` is not installed, as [Installation](../../../README.md#installation) says, a model runs on the compiled code that comes with FullFlow, and gives the same numbers to the last bit. What it loses is the code that is made for a long solve once it has run for a while. That code makes a solve a little faster, so without it:

- a short solve takes about as long as with `llvmlite`, a few milliseconds more or less, and the first solve of a long model can be a little quicker, since nothing is made for it;
- a long solve that is repeated, as in a study, can take up to about an eighth longer;
- no compiled code is kept in `fullflow_cache` for the next run.

The examples that come with FullFlow take as long as with `llvmlite`. Where FullFlow is installed without its compiled part, such as from the source package, everything runs in Python, more slowly.

## The General Solver

Steps that the compiled step loop does not take are taken by the general solver, and so are the steps it cannot close. It is Newton's method with Broyden updates, numerical Jacobians, backtracking and the reuse of what earlier accepted steps learned. It may step back from a trial point that gives no finite numbers, without accepting it.

In a large network it groups the unknowns of the Jacobian as a steady solve does ([STEADY_STATE_SOLVER.md](STEADY_STATE_SOLVER.md#how-the-solver-works)); with central differences, each group takes two evaluations, however many unknowns are in it. With 48 unknowns or more, a factored Jacobian is kept through Broyden updates by the Sherman–Morrison formula; an update that would make it ill-conditioned is refused, and a new Jacobian is made.

`scipy.optimize.least_squares` takes the step where there are bounds, where the system cannot be solved by Newton, and where Newton fails. A step is accepted only when its scaled residuals meet `rtol`, whichever method took it. A message about the backup solver says why Newton stopped, and a step that the backup solver closes is accepted without making `dt` shorter.

With `Sequence(event=True)`, the trial solves that search for a switch start from the same accepted point. A Jacobian of one trial is given to the next when the equations and the unknowns are the same and the step is about as long. It is checked against the actual change of the residuals before it is used, and a Jacobian that fails the check is made anew.

## Work Statistics

With `statistics=True`, each accepted step prints one line:

```text
t=0.01  dt=0.01  error=1.8e-10  0.002 s  17 evals  4 Jacobians
```

| Field | What it is |
| --- | --- |
| `t`, `dt` | The time at the end of the step, and the step, in seconds |
| `error` | The largest scaled residual. A step needs `rtol` or less |
| retries | Steps that had to be taken again, where there were any |
| seconds | Time spent on the step, with retries, searches for switches and the work after them; keeping results and printing are left out |
| `evals` | Evaluations of the model, with Jacobian columns and attempts that failed |
| `Jacobians` | Jacobians made; 0 means one was kept |
| `fallback solves` | Solves that the backup solver finished, where there were any |

`verbose=True` prints a summary of the whole run. The same counts are in `transient.work_statistics` and in `result["solver"]["work"]`, and a file keeps them as the rows `solver_work_*` of the table `metadata` of its run, in its datasets `key` and `value`. The counts of the summary leave out rejected steps and searches; these counts include them:

| Key | What it counts |
| --- | --- |
| `residual_calls` | All evaluations of the model, with Jacobian columns, retries and searches for switches |
| `implicit_step_calls` | Step solves, with retries and searches for switches |
| `newton_attempts` | Newton solves started |
| `newton_jacobian_builds` | Newton Jacobians made, with those of attempts that failed |
| `dense_jacobian_builds`, `colored_jacobian_builds` | Jacobians made column by column, or with columns grouped |
| `colored_jacobian_rejections` | Grouped Jacobians that failed their check |
| `fast_path_jacobian_retentions` | Steps that kept the Jacobian of the step before |
| `newton_rejections` | Newton solves handed to the backup solver |
| `scipy_solves`, `scipy_refinement_solves` | Backup solves, and the extra ones that tightened a result |
| `scipy_reported_jacobian_builds`, `scale_jacobian_builds` | Jacobians made by the backup solver, and for the scaling of equations |
| `one_sided_jacobian_steps` | Step solves with one-sided differences after a change of a command |
| `event_probes`, `localized_switches` | Trial solves in searches for a switch, and switches located |
| `event_jacobian_seed_uses`, `event_jacobian_seed_rejections` | Jacobians given, or refused, between those trial solves |
| `reconciliation_residual_calls`, `reconciliation_scipy_solves`, `reconciliation_reported_jacobian_builds`, `reconciliation_scale_jacobian_builds` | Work to solve the algebraic equations again after switches |
| `initial_consistency_residual_calls`, `consistency_colored_jacobian_builds`, `consistency_colored_jacobian_rejections` | Work to make the start consistent |
| `runtime_cache_reused` | 1 when what an earlier solve set up was used again |
| `initialization_seconds`, `initial_consistency_seconds` | Time to start, with the first kept point, and the part of it that makes the start consistent |
| `step_seconds`, `reconciliation_seconds`, `history_seconds` | Time taking steps, with events and retries; the part after events; and time keeping results |
| `adaptive_stage_steps`, `adaptive_substep_steps`, `adaptive_substeps_reason`, `adaptive_loose_steps`, `adaptive_missed_steps`, `adaptive_coarsest` | With `adaptive`: see [`adaptive`](#adaptive) |

### Where the Time Went

A solve with `statistics=True` that ends without an error prints a table of
where its time went, the largest part first. The parts add up to the whole solve. Nothing is measured
without `statistics`. Here a cup of water cools, with its specific heat from
ThermoProp:

```python
from fullflow import *
from thermoprop import Fluid


class Cup(Component):
    """Water that cools to the room."""

    def __init__(self, name, network, temperature, specific_heat, mass=0.25, conductance=0.5, room=293.15):
        self.setup()

    @property
    def dynamics(self):
        loss = self.conductance.value * (self.temperature.value - self.room.value)
        return [(self.temperature, -loss / (self.mass.value * self.specific_heat.value))]


network = Network("Cup")
temperature = State(353.15)
water = Lookup("Water", network, Fluid, "water", pressure=1.0e5, temperature=temperature)
Cup("Cup", network, temperature=temperature, specific_heat=water.specific_heat)

Transient(network).solve(dt=10.0, t_final=600.0, statistics=True)
```

After the lines of the steps, it prints once:

```text
                              Where the Time Went
  Part                                   Time   Share   Calls   Why it ran in Python
  The solver                          11.7 ms     49%
  Making and checking compiled code    6.8 ms     28%
  Printing                             2.2 ms      9%
  thermoprop, from 1 Lookup            1.7 ms      7%     198
  Saving                               0.7 ms      3%
  Water                                0.7 ms      3%     120   the evaluator calls the function of every Lookup
  2 more, under 1% each                0.0 ms      0%       5
  The solve                           23.8 ms    100%
```

| Part | What it is |
| --- | --- |
| A package, such as `thermoprop, from 1 Lookup` | The time inside a package that Lookups call, and how often it was entered. `functions of the script` are the functions of your own script that Lookups call |
| A Lookup or a component, by its name | Its own time in Python, without the package it calls, and why it ran in Python |
| A part of the model, by the names of its components | Parts that ran in Python together, and why |
| `Compiled code` | The model's equations and the steps on compiled code |
| `Making and checking compiled code` | Reading the model, making its code and comparing it with Python |
| `Saving`, `Printing` | Keeping the results, and printing the lines of the steps and the summary |
| `The solver` | The rest: FullFlow's own Python around the parts above |

Twelve parts are shown at most. The others, and every part under 1 %, are added
up in one line. A steady solve with `statistics=True` prints the same table, where the lines of its evaluations count as `The solver`.

## Where the Code Is

- `transient/solver.py`: the loop in time, retries, sensor events and history
- `transient/runtime.py`, `evaluation.py`: finding the equations, and evaluating the components
- `transient/operations.py`: the solve of a step, the scaling of equations, the first guess and the test of the answer
- `transient/newton.py`: the general solver's Newton method
- `transient/accurate.py`, `stages.py`: the steps of `adaptive`
- `transient/stepping.py`, `lane.py`, `switching.py`: the compiled step loop, and steps with switches, samples and commands
- `../Engine/`: the order of the components, Newton's method and Jacobians
- `../Engine/compiler/`: reads the code of components and makes machine code; `cache.py` keeps it between runs
- `../Engine/compiler/kernel.py`, `transient/stepping.code`: the step loop as one program for every model, and that program as it comes with FullFlow
- `rates.py`: `.derivative`, the steps ahead, and restarts after events
- `transient/results.py`: results and history
- `state_copy.py`: snapshots of States
- `transient/settings.py`, `diagnostics.py`: settings of the steps, and reports
- `equation_scaling.py`: the scaling that both solvers use
