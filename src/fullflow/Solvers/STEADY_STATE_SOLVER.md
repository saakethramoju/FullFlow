# Steady-State Solver

`SteadyState` finds the operating point of a network: the values at which nothing changes any more. A tank has stopped filling, a rotor has stopped speeding up, and every algebraic equation holds.

This guide also explains how FullFlow solves equations, for both solvers. [TRANSIENT_SOLVER.md](TRANSIENT_SOLVER.md) adds what is special about solving in time.

## A First Solve

Water flows from a tank at 5 bar through a pipe and an orifice to the air. The flow and the pressure between the pipe and the orifice are not known:

```python
from fullflow import *

network = Network("Feed System")

tank_pressure = State(5.0e5)      # Pa
node_pressure = State(4.0e5)      # Pa, a first guess
ambient_pressure = State(1.0e5)   # Pa
density = State(1000.0)           # kg/m^3
flow = State(0.5)                 # kg/s, a first guess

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

steady = SteadyState(network)
result = steady.solve()
print(f"{flow.value:.3f} kg/s, node at {node_pressure.value / 1e5:.3f} bar")
```

```text
0.707 kg/s, node at 3.779 bar
```

The solver changed `flow` and `node_pressure` until every equation held, and left the answer in the States. The pipe gives one equation: the flow stops speeding up when the pressure drop matches the friction. The `Balance` gives the other: what flows into the node flows out of it.

`solve(verbose=True)` prints a summary, the unknowns, the equation errors and the value of every component. `solve(statistics=True)` also prints one line for each evaluation of the model, and the table [Where the Time Went](TRANSIENT_SOLVER.md#where-the-time-went).

## What Is Solved

The solver collects its unknowns and equations from three places:

| Where | Written as | Unknown | Steady-state equation |
| --- | --- | --- | --- |
| `dynamics` of a component | `(state, rate)` | `state` | `rate = 0` |
| `dynamics` of a component | `(unknown, stored, rate)` | `unknown` | `rate = 0` |
| `balances` of a component | `(unknown, error)` | `unknown` | `error = 0` |
| a `Balance` | `variable=..., function=...` | `variable` | `function = 0` |

So a steady state is the dynamic model at rest: a volume gains no mass and no energy, a rotor does not speed up, and a solid does not warm. Built-in components and your own are treated the same. [CUSTOM_COMPONENTS.md](../System/CUSTOM_COMPONENTS.md) shows how a component gives its equations.

Each unknown belongs to one equation. There must be at least as many equations as unknowns:

- as many equations as unknowns: the usual case;
- more equations than unknowns: solved by least squares, which finds an exact answer only if the equations agree;
- fewer equations than unknowns: an error, before the solve starts.

`ignore_balances` leaves out user `Balance` objects, by name or with `"all"`. Their unknowns then keep the values they have. The equations of components are always kept:

```python
node_pressure.value = 4.0e5
steady.solve(ignore_balances=["Node"])
print(f"{flow.value:.3f} kg/s with the node held at {node_pressure.value / 1e5:.3f} bar")
```

```text
0.640 kg/s with the node held at 4.000 bar
```

## Evaluate Without Solving

`static_evaluate()` runs every component once with the values the States have, and changes no unknown. Use it to check a model before you solve it: that every input has a value, that property calls work, and what each component gives. A network that has no unknowns, where every component only works out outputs from inputs, needs nothing more.

```python
steady.static_evaluate()
print(f"{orifice.mass_flow.value:.3f} kg/s would leave the node at {node_pressure.value / 1e5:.3f} bar")
```

```text
0.735 kg/s would leave the node at 4.000 bar
```

That is more than the pipe brings at 4 bar, so the node pressure has to fall: the `Balance` makes it.

## How the Solver Works

One evaluation of the model writes trial values into the unknown States, runs the components, and gathers the equation errors (residuals):

```math
r(x) = \left[r_1(x),\ r_2(x),\ \dots,\ r_m(x)\right]
```

A solution is a point where every $r_i$ is zero. A network with no unknowns and no equations is only evaluated, and a start whose residuals are already zero, inside the bounds, needs no iterations.

**The order of the components.** Before the first evaluation, each component's `pre_evaluation()` runs, and the equations are gathered. At the first solve, FullFlow watches which States each component reads and writes, and works out an order in which every component runs once per evaluation. Components that depend on each other in a loop are run together until their values agree. Every accepted answer is checked with one more evaluation. If a component read something the order did not foresee, FullFlow works out the order again and solves again. Where no such order can be used, the components are run again and again, at most five times, until the values that are not unknowns stop changing.

**Newton's method.** The solver changes the unknowns by Newton's method with Broyden updates. It needs the Jacobian, how each residual changes with each unknown:

```math
J_{ij} = \frac{\partial r_i}{\partial x_j}
```

FullFlow works it out by finite differences, one-sided or central:

```math
J_{:,j} \approx \frac{r(x + h\,e_j) - r(x)}{h}
\qquad\text{or}\qquad
J_{:,j} \approx \frac{r(x + h\,e_j) - r(x - h\,e_j)}{2h}
```

where $e_j$ picks unknown $j$ and $h$ is a small step. No component has to give derivatives. Unknowns that do not appear in the same equations are moved together, so a large network needs only a few evaluations for each Jacobian. A Jacobian is kept and used again while the solve goes well.

**The backup solver.** Where Newton does not converge, or where there are more equations than unknowns, the steady solver uses `scipy.optimize.least_squares` with the trust-region reflective method. It makes this as small as it can:

```math
F(x) = \tfrac{1}{2} \sum_i \hat r_i(x)^2
```

A solve that SciPy reports as finished must still pass the test below.

**Large networks.** In a large network without bounds, FullFlow learns from the first Jacobian which equations each unknown appears in. Later Jacobians then take fewer evaluations, and each one is checked against fresh evaluations of the model; if the pattern no longer holds, the next Jacobian is made column by column. A large square network whose Jacobian is mostly zeros is solved with sparse matrices. None of this changes the equations or the test of the answer.

FullFlow chooses all of this by itself. There are no settings for the method.

### When an Answer Is Accepted

An answer is accepted when the largest scaled residual is at most `rtol`:

```math
\max_i |\hat r_i| \le \texttt{rtol}
```

`rtol` is `1e-2` for one steady solve, and `1e-8` for each point of a [sweep](#sweeps-in-time). A smaller one makes every answer closer at a little more cost. It is a test of how well the equations hold, not of the physical error of the model.

A scaled residual can look small where the unknowns are still far from where the equations hold: an equation that answers strongly to an unknown, such as a flow to a large pressure, is divided by a large scale. So the answer must also pass a second test. One more Newton step from it, $\Delta x = -J^{-1} r$, must move each unknown by at most `rtol` of its size, and must not go past a bound:

```math
\max_j \frac{|\Delta x_j|}{\max(|x_j|,\ |x_{0,j}|)} \le \texttt{rtol}
```

where $x_0$ is where the solve started. An equation that already holds to rounding asks for no step. Where the step is longer, Newton goes on, and the solve fails only when a step brings it no closer. The message then names the unknown that would still move, or the one whose bound is in the way. A chain of openings that is asked for more flow than its smallest opening can pass now fails with that message, where it reported an answer that was 2.4 kg/s short.

### Equations in Their Own Units

You can write an equation in its own units, such as `chamber_pressure - ambient_pressure`. You do not have to divide it by a pressure. FullFlow scales each equation by how strongly it answers to the unknowns. With the size of each unknown

```math
s_{x,j} = \max(|x_j|,\ 1)
```

the sensitivity of equation $i$ is

```math
q_i = \max_j \left(|J_{ij}|\, s_{x,j}\right)
```

and the solver works with

```math
\hat r_i = \frac{r_i}{s_{r,i}}, \qquad \hat J_{ij} = \frac{J_{ij}}{s_{r,i}}
```

The scale $s_{r,i}$ comes from $q_i$. It is at least `1e-10`, and at most `1e12` or 1,000 times the median sensitivity, whichever is less, so that no equation can drown the others. An equation whose sensitivity cannot be used keeps a scale of 1. The scales stay fixed during one solve, and are made again when the model or its mode changes.

Scaling does not move the zero of an equation. Where the equations cannot all hold at once, it does change which least-squares answer is found. Results, printed tables and files keep the raw residuals, in the units you wrote.

### Bounds

Newton steps and the backup solver stay inside the bounds of the unknowns, in both solvers and in the sweeps below. [SYSTEM.md](../System/SYSTEM.md#bounds) shows how a State takes bounds, and what `keep_feasible` does.

### Points the Model Cannot Evaluate

A Jacobian can try a point where a property call fails, such as a flash below the triple point, although the answer itself is fine. Once one evaluation has worked, FullFlow gives such a point a penalty, so that the solver moves away from it. The first evaluation cannot be helped this way: if it fails, its error is raised, so that you can mend the starting values.

## Arguments

These are the arguments of `SteadyState.solve()`, and `Transient.solve()` takes most of them. They describe the problem and what you want back, not how to solve it:

| Argument | Solver | What it does | Default |
| --- | --- | --- | ---: |
| `rtol` | both | Largest scaled residual that is accepted | steady `1e-2`, sweep and transient `1e-8` |
| `dt`, `t_final` | both | Time step and end time: a [sweep](#sweeps-in-time) for `SteadyState` | none for `SteadyState`, needed for `Transient` |
| `adaptive` | `Transient` | `True` for steps that FullFlow chooses, or a number for the largest error of each, as a fraction of each value. See [TRANSIENT_SOLVER.md](TRANSIENT_SOLVER.md) | `False` |
| `exceptions` | `SteadyState` | Components that keep their dynamics in a sweep | none |
| `ignore_balances` | both | User `Balance` objects to leave out, by name, or `"all"` | none |
| `history` | both | What is kept: `"full"`, `"minimal"`, and `"tracked"` for a run in time or a sweep. See [Results](#results) | `"full"` |
| `store` | both | With `history="minimal"`, the values to keep. See [Results](#results) | none |
| `filename`, `group` | both | The HDF5 file to save to, and the group in it | none |
| `compile` | both | `False` runs every evaluation in Python, to [find a fault in a component](../System/CUSTOM_COMPONENTS.md#finding-a-fault). `True` leaves it to FullFlow when code is compiled | `True` |
| `verbose`, `statistics` | both | Print a summary, and a line for each evaluation or step | `False` |

## Results

`solve()` and `static_evaluate()` return a dictionary. It holds the value of each tracked quantity in `tracked`, of each component in `components`, of each `Balance` in `balances`, and how the solve went in `solver`:

```python
network.track("Flow [kg/s]", flow)
result = steady.solve()
print(round(result["tracked"]["Flow [kg/s]"]["final"], 4))
print(round(result["components"]["Orifice"]["mass_flow"]["final"], 4))
print(result["solver"]["success"], result["solver"]["message"])
```

```text
0.7073
0.7073
True Newton converged.
```

The residuals in the result are raw, in the units of each equation.

`filename` and `group` save the result to an HDF5 file: see [EXPORTS.md](../Exports/EXPORTS.md).

With `history="minimal"`, a solve keeps only the values that `store` names, as [TRANSIENT_SOLVER.md](TRANSIENT_SOLVER.md#keeping-only-a-few-values) shows. A State keeps its solved value, and a sweep in time takes the words of a transient solve, such as `"max"`.

A solved operating point can be linearized with `steady.linearize(...)`: see [LINEARIZATION.md](LINEARIZATION.md).

## Many Cases with One Network

To solve one network for many inputs, take a snapshot once and restore it before each case, as [TRANSIENT_SOLVER.md](TRANSIENT_SOLVER.md#running-a-network-again) shows. It also says what a snapshot holds.

A network that is solved many times has its equations compiled on the way, once that saves time, as for the later solves of a run in time: see [TRANSIENT_SOLVER.md](TRANSIENT_SOLVER.md#when-a-model-is-compiled). The first solve runs in Python. The solve that compiles times two solves against the ones before, and keeps the faster way. The answers are the same either way, to the last digit. The compiled code stays with the network, also when each case writes `SteadyState(network).solve()`. A steady solve that ran on compiled code compares its equations with Python's where it ended; if they differ, the solve is taken again in Python and the network stays there. In the examples, repeated solves are 1.0 to 4.0 times faster, since the solver's own work is not compiled. The same guide says how compiled code works.

## Sweeps in Time

A steady solve with `dt` and `t_final` goes through time and finds the steady state at each point after the first. The first point, at `t = 0`, is the network as you left it, so call `solve()` once before if it is to be a steady state too. Inputs that change in time, such as a `Sequence`, take their value at each point:

```python
Sequence("Tank Pressure", network, target=tank_pressure, times=[0.0, 2.0], values=[5.0e5, 2.0e5])
start = network.snapshot()
result = SteadyState(network).solve(dt=0.5, t_final=2.0)
print(result["tracked"]["Flow [kg/s]"]["values"].round(4))
```

```text
[0.7073 0.641  0.5596 0.4687 0.3561]
```

This is not a transient. Each dynamic equation is solved as `rate = 0` at every point, so nothing stores mass or energy and nothing has inertia, whatever `dt` is. `dt` sets only when inputs are read and results are kept. Use a sweep where the inputs change slowly and the storage and inertia do not matter. Use `Transient` where a start-up lag, filling, water hammer, warming or a rotor that speeds up matters.

`exceptions` keeps the dynamics of the components you name. Here the liquid in the pipe keeps its inertia, so the flow lags behind the pressure:

```python
network.restore(start)
result = SteadyState(network).solve(dt=0.5, t_final=2.0, exceptions=[pipe])
print(result["tracked"]["Flow [kg/s]"]["values"].round(4))
```

```text
[0.7073 0.6425 0.5659 0.4763 0.3684]
```

A sweep uses the steps of the transient solver, and saves its results as a transient does, with a note that it was held steady.

Rates in a sweep: the rates of the dynamics held steady are 0, the components in `exceptions` have their rates as in a transient, and every other `.derivative` is the change from one point of the sweep to the next. The first point is kept at the starting values. If those are not yet a steady state, the rates of the first two points show that change. Solve the steady state first, as above, to have rates that mean something from the start.

## When a Solve Fails

A solve that fails says what it found wrong with the equations: an unknown that no equation depends on, equations that repeat each other or cannot both hold, and a part of the model with more equations than unknowns, or fewer. Then it gives the equations that are furthest off, in their own units, and the States that sit at a bound. A transient that fails says the same.

`network.check()` looks for the same faults without a solve. These two targets need the same sum to be both 3 and 5:

```python
from fullflow import Balance, Network, State

network = Network("Bench")
p = network.track("pressure", State(1))
q = network.track("flow", State(1))
Balance("Injector Balance", network, p, p + q - 3)
Balance("Tank Balance", network, q, p + q - 5)
network.check()
```

It prints that `Injector Balance` and `Tank Balance` cannot both hold, and that they depend on pressure and flow. Changing 5 to 3 would repeat the first condition. Give the second balance a target of its own, such as `q - 1`, and check again.

The check moves one unknown at a time a little way from its value, and puts the model back as it was. It can miss what matters only far from those values, or a conflict that is not a straight line, and a clean check does not promise a solution. It takes four evaluations of the model for each unknown, so a failed solve checks a network once, and leaves the check out where it would take more than a few seconds. The message then says so, and `network.check()` still does it.

An unassigned State may mean a missing equation, not just a missing number.
For example, giving a pressure at a junction a starting value does not make it
an unknown: add a `Balance` that makes the incoming and outgoing flows agree.
If two components each need an output of the other, give their shared States
starting values so that the first evaluation can run.

If the equations are sound:

1. Run `static_evaluate()` and mend inputs that have no value or that a property call refuses.
2. Give better first guesses.
3. Give the unknowns bounds that a real system has.
4. Look at the residuals with `verbose=True`, and at the worst one of each evaluation with `statistics=True`. Each residual is named after the component and the equation it comes from.
5. Check that every unknown has an equation of its own that makes physical sense.
6. Look for equations with corners or jumps, and for modes that switch.
7. Change `rtol` only after all of that.

Solve the steady state before a transient, so that the transient starts from a point that makes sense.

## Where the Code Is

- `steady_state/solver.py`: what you call, and sweeps
- `steady_state/runtime.py`, `evaluation.py`: finding the equations, and evaluating the components
- `steady_state/operations.py`: the solve, the scaling of equations, and the test of the answer
- `steady_state/settings.py`, `statistics.py`, `diagnostics.py`: settings and reports
- `results.py`: the results of both solvers
- `equation_scaling.py`: the scaling that both solvers use
- `../Engine/steady.py`: when a network's equations are compiled, and which way is kept
