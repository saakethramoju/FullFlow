# Linearization

`linearize()` turns a solved model into a linear state-space model, valid for small changes near one operating point. Use it to find the natural frequencies and damping of a model, how much an output moves for a change of an input, and to design a controller with SciPy or your own tools.

It uses the equations that the model already has. You do not write a linear model, and your components need no derivatives of their own.

It does not replace a transient solve. It does not follow a valve that opens or a switch that flips, and it does not make a faster model for you.

## A First Linear Model

A mass on a spring with a damper, pushed by a force. How to write a component like this is in [CUSTOM_COMPONENTS.md](../System/CUSTOM_COMPONENTS.md).

```python
import numpy as np
import fullflow.plotting as fplt
from fullflow import *


class Spring(Component):
    """A mass on a spring with a damper, pushed by a force."""

    def __init__(self, name, network, position: State, velocity: State, force: State,
                 stiffness: float, damping: float, mass: float):
        self.setup()

    @property
    def dynamics(self):
        acceleration = (self.force - self.stiffness * self.position - self.damping * self.velocity) / self.mass
        return [(self.position, self.velocity), (self.velocity, acceleration)]


network = Network("Spring")
position, velocity, force = State(0.0), State(0.0), State(10.0)
Spring("Spring", network, position, velocity, force, stiffness=40.0, damping=1.2, mass=2.5)

steady = SteadyState(network)
steady.solve()
result = steady.linearize(inputs=[force], outputs=[position])

print(result.states)    # ('Spring.position', 'Spring.velocity')
print(result.A)         # [[0, 1], [-16, -0.48]]: -k/m and -c/m
print(result.B)         # [[0], [0.4]]: 1/m
```

Call `linearize()` on the solver that solved the model, after a solve that succeeded. `inputs` and `outputs` are the `State` objects of your model, not names or numbers.

## What the Matrices Are

For the integrated states `x`, the inputs `u` and the outputs `y`:

```math
\delta\dot{x}=A\,\delta x+B\,\delta u,\qquad
\delta y=C\,\delta x+D\,\delta u.
```

Each `δ` is a small change from the operating point, not a value.

| Matrix | Shape | Says how much |
| --- | --- | --- |
| `A` | `(states, states)` | a change of a state changes the rates of the states |
| `B` | `(states, inputs)` | a change of an input changes the rates of the states |
| `C` | `(outputs, states)` | a change of a state changes the outputs |
| `D` | `(outputs, inputs)` | a change of an input changes the outputs at once, with the states held |

The states are what the `dynamics` of your components integrate, such as a mass or an energy. They are not always what the solver iterates on. A volume can iterate on its pressure and integrate its mass, and then its mass is the state of the linear model. Every integrated state is in it: you choose only the inputs and outputs.

The rows and columns are in the order of `result.states`, `result.inputs` and `result.outputs`. Each number is in the units of your model. Nothing is scaled.

The result also has the operating point: `x0`, `xdot0`, `u0` and `y0`. Near it,

```math
\dot{x}\approx\dot{x}_0+A(x-x_0)+B(u-u_0),\qquad
y\approx y_0+C(x-x_0)+D(u-u_0).
```

At a steady state, `xdot0` is zero. In a transient it need not be: a tank may already be draining. Keep it, or a prediction is off by that rate.

```python
dx = np.array([0.01, 0.0])                  # 1 cm further out, in the order of result.states
du = np.array([1.0])                        # 1 N more, in the order of result.inputs

print(result.xdot0 + result.A @ dx + result.B @ du)    # [0, 0.24]
print(result.y0 + result.C @ dx + result.D @ du)       # [0.26]
```

This is only the linear model. It does not run the model on.

## What the Model Says

```python
print(result.modes())                       # how the model moves by itself
print(result.sensitivity)                   # [[1.]]: percent of each output for a percent of each input
gain = result.response([0.1, 1.0, 10.0])    # how the outputs follow inputs that swing, at these Hz
system = result.to_scipy()                  # a scipy.signal.StateSpace
```

**`modes()`** gives one line for each way in which the model settles, swings or grows after a small push, the least stable first. Printed, it is a table. For this spring, one mode: 0.63662 Hz, a damping ratio of 0.06 and a time constant of 4.16667 s, with position and velocity at 50% each.

| Name | Meaning |
| --- | --- |
| `frequency` | Undamped natural frequency in Hz. 0 for a mode that does not swing |
| `damping` | Damping ratio. 1 does not swing, 0 swings on for ever, and a negative one grows |
| `time_constant` | Seconds until it has fallen to 37%. Negative for a mode that grows |
| `states` | How much each state takes part, whatever its unit. The largest first |
| `eigenvalue` | The eigenvalue of `A`, in 1/s |

```python
mode = result.modes()[0]
print(round(mode.frequency, 5), round(mode.damping, 5))    # 0.63662 0.06
```

A mode describes small motions near this point. It does not prove that the nonlinear model is stable for large ones.

**`sensitivity`** has a row for each output and a column for each input. 0.5 would mean that 1% more of the input gives 0.5% more of the output, **once the model has settled**, with everything else held. Here 1% more force moves the mass 1% further. `D` is the effect at once, before anything has moved. If something that an output depends on never settles, such as the level of a tank that only drains, `sensitivity` raises a `LinearizationError` that names it. An input or output that is zero has no percent, and gives `nan`.

**`response(frequencies)`** takes frequencies in Hz and gives complex numbers with the shape `(frequencies, outputs, inputs)`. `abs()` is how far the output swings for each unit that the input swings, and `np.angle()` is by how much it is ahead.

```python
print(abs(gain[:, 0, 0]))                   # [0.0256 0.0169 0.0001]: metres for each newton
print(np.degrees(np.angle(gain[:, 0, 0])))  # [-1.1 -172.7 -179.6]
```

`fullflow.plotting.bode(result)` draws it, the gain in dB and the phase: see [PLOTTING.md](../plotting/PLOTTING.md#linearizations).

## In a Transient

A transient point is usually still moving. Its linear model holds for that instant: the rates of the states, `xdot0`, are not zero.

```python
transient = Transient(network)
transient.solve(dt=0.01, t_final=2.0)

result = transient.linearize(inputs=[force], outputs=[position])
print(result.time)                          # 2.0
```

Without `times`, it is the last point of the run. That is `t_final`, or the point where the run stopped.

`times` takes any times of the run, and gives a dictionary with those times as keys:

```python
results = transient.linearize(inputs=[force], outputs=[position], times=[0.5, 1.234, 2.0])
print(list(results))                        # [0.5, 1.234, 2.0]
print(results[1.234].time)                  # 1.234
```

A time between two steps is not interpolated. FullFlow goes back to the step before it and solves on to that time, with the settings of the run. The solver and the network are then put back as they were.

The run keeps what it needs in memory, in the solver. With `history="full"`, the default, every point of the run can be linearized. With `history="tracked"` or `"minimal"`, only the last one, and an earlier time stops with a `LinearizationError` that says so. A saved file has results, not a model, so it cannot be linearized again. What a full history costs in memory is in [TRANSIENT_SOLVER.md](TRANSIENT_SOLVER.md).

## Files

`filename=` and `save()` write the matrices, the operating point, the names, the time and the diagnostics:

```text
<Network>/linearization/steady_state/
    A, B, C, D
    x0, xdot0, u0, y0
    states, inputs, outputs, time
    diagnostics/
```

A transient writes under `transient` in place of `steady_state`. The points of `times` go under `points/0`, `points/1` and on, each with its own `time`. Saving one result keeps the `points/` beside it, and saving `times` replaces only `points/`. Use another file to keep two analyses of the same solver.

To read one back:

```python
transient.linearize(inputs=[force], outputs=[position], times=[0.5, 1.0], filename="Spring")

file = fplt.open("Spring.h5")
file.linearizations()                                    # prints what the file has
point = file.linearization(solver="transient", time=1.0)
print(round(point.modes()[0].frequency, 5))              # 0.63662
```

What is read has the matrices and `modes()`, `sensitivity`, `response()` and `to_scipy()`, as a new result does. Other HDF5 files are in [EXPORTS.md](../Exports/EXPORTS.md).

## A Model Without States

A network with no integrated states still has `D`: how much each output changes at once for each input. A pipe between two pressures:

```python
from fullflow import *

network = Network("Feed Line")
supply_pressure = State(5.0e5)
pressure_drop = State()

Pipe = DarcyWeisbach(
    "Feed Line", network,
    mass_flow=State(1.0),
    upstream_pressure=supply_pressure,
    downstream_pressure=3.0e5,
    length=5.0,
    hydraulic_diameter=0.0127,
    density=1000.0,
    cross_sectional_area=1.27e-4,
    friction_factor=0.02,
)

steady = SteadyState(network)
steady.solve()
result = steady.linearize(inputs=[supply_pressure], outputs=[Pipe.mass_flow])
print(result.states)                        # ('Feed Line.mass_flow',)
print(result.sensitivity)                   # [[1.25]]
```

Here the mass flow of the pipe is a state, since the liquid in it has inertia. Where a model has none, `A` is `(0, 0)`, `B` is `(0, inputs)`, `C` is `(outputs, 0)`, and `D` has the answer. Such a model can be linearized after a `SteadyState.solve()` even when it has nothing to solve for.

## In a Quasi-Steady Sweep

`SteadyState.solve(dt=..., t_final=...)` brings the model to a steady state at each time, as its commands change. See [STEADY_STATE_SOLVER.md](STEADY_STATE_SOLVER.md). `linearize(times=[...])` works on those points as on a transient. With the pipe above, and a supply pressure that rises:

```python
Sequence("Supply Ramp", network, target=supply_pressure, times=[0.0, 10.0], values=[5.0e5, 7.0e5])

steady.solve(dt=1.0, t_final=10.0)
results = steady.linearize(inputs=[supply_pressure], outputs=[Pipe.mass_flow], times=[0.0, 5.0, 10.0])
for time, point in results.items():
    print(time, point.y0, point.sensitivity)    # 0.0 [0.905] [[1.25]], 5.0 [1.115] [[0.988]], 10.0 [1.283] [[0.872]]
```

Each point must be a steady state. The first point of a sweep is where it starts, so solve the model once before the sweep, as here, if `t = 0` is to be linearized. A component that a sweep leaves to integrate is not at rest, and its points are refused.

## Inputs and Outputs

- **An input** is a `State` that nothing in the model writes: a supply pressure, a valve area, a heat load. It must be in the network, through a component or through `network.track(...)`. If an input appears only inside a live expression, track the independent State itself before solving. A State that the solver iterates on, an integrated state and a State that a component sets are refused.
- **An output** is a `State` of the model, or a function without arguments, such as `lambda: 40.0 * position.value`. It is called many times, so it must give the same answer each time and change nothing.
- `None`, the default, means no inputs or no outputs. `A` is always worked out.

| Argument | Default | Meaning |
| --- | --- | --- |
| `inputs` | `None` | The States to change, each once |
| `outputs` | `None` | States, or functions without arguments |
| `filename` | `None` | Save to this HDF5 file. `.h5` is added when it is left out |
| `times` | `None` | Times of a transient run or of a sweep. `None` is the last point |
| `verbose` | `False` | Print the operating point and the matrices |

## The Result

`linearize()` gives a `LinearizationResult`, or a dictionary of them for `times`.

| Name | Contents |
| --- | --- |
| `A`, `B`, `C`, `D` | NumPy arrays |
| `x0`, `xdot0`, `u0`, `y0` | The operating point |
| `states`, `inputs`, `outputs` | Names, in the order of the rows and columns |
| `time` | Time of the operating point, in seconds |
| `network_name`, `solver_type` | Where it is saved in a file |
| `diagnostics` | How well the point was solved, and how well the matrices could be worked out |
| `jacobian` | The same as `D` |
| `print()` | Print it all as tables |
| `save(filename)` | Save it to an HDF5 file |

`diagnostics` holds:

- `max_abs_balance_residual`: the largest error of an algebraic equation at the point;
- `max_abs_steady_derivative`: the largest rate of a state, at a steady state. 0 for a transient;
- `sensitivity_condition_number`: how close the equations are to having no single answer. Larger is worse;
- `rate_condition_number`: the same for the rates that the equations read. Only where they read rates.

`linearize()` raises `LinearizationError`, from `fullflow.Solvers.linearization`, rather than give matrices that cannot be trusted. Its message says why: no solve that succeeded, an input that is not free, a time outside of the run, equations that have no single answer near the point, a switch that flips.

## Equations That Read Rates

An equation may read the `.derivative` of any quantity: one that depends on the states, one that a `Sequence` commands, and the rate of a rate. `linearize()` takes them all into account, in built-in and in your own components. A rate of a rate, such as `price.derivative.derivative`, may add a state to the linear model, with a name such as `"Follower.image.derivative"`.

`xdot0` and `y0` use the rates at that instant. In a transient they can differ a little from the rates of the run, which compare two steps. At the instant of a change in a schedule, the rates are those just after it.

`linearize()` stops with a `LinearizationError` that names the quantities when:

- the equations do not settle the rates that they read. Make the quantity an integrated state, or set its rate yourself;
- the model depends on how fast an input changes. A linear model cannot hold that. Give the input a short first-order lag;
- the rates cannot be worked out reliably, as right at a change of a schedule. Linearize at a time near it.

## Switches, Valves and Modes

A relief valve that is shut and one that is open have different linear models. `linearize()` gives the model of the mode that the point is in. Each mode can be linearized, but no model holds across a switch.

- Away from a threshold, the open or the shut valve is linearized as any smooth equation.
- At the point of a switch, such as an event of a `Sensor`, `linearize()` refuses.
- Near a threshold, a small change may already switch. The model holds only on its own side.
- With hysteresis, the mode depends on what came before. The point keeps its command and history, so it is linearized in the mode that it was in.

FullFlow finds the switches that it sees: flags, events, and equations that change. It cannot see every `if` in your own code. To follow a valve through its switches, run a transient, and linearize between the switches.

## How It Is Worked Out

The model is written as

```math
\dot{x}=f(w,u),\qquad x=h(w,u),\qquad 0=g(w,u),\qquad y=q(w,u),
```

where `w` are what the solver iterates on, `h` gives the integrated states from them, and `g` are the algebraic equations. With

```math
M=\begin{bmatrix} h_w \\ g_w \end{bmatrix},\qquad
\begin{bmatrix}w_x&w_u\end{bmatrix}
=M^{-1}\begin{bmatrix}I&-h_u\\0&-g_u\end{bmatrix},
```

the matrices are

```math
A=f_w w_x,\quad B=f_u+f_w w_u,\quad
C=q_w w_x,\quad D=q_u+q_w w_u.
```

`M` must be square and invertible: one set of states and algebraic equations for one set of iteration variables. The partial derivatives are central differences of your equations, each checked against a second one at half the step. Nothing is solved again for each column, and no pseudoinverse hides an equation that has no single answer.

When an equation reads a rate, each rate read is one more unknown, and

```math
E=I-f_r\,Q_x,\qquad A=E^{-1}\left(f_x+f_r H_x\right),\qquad B=E^{-1}\left(f_u+f_r H_u\right),
```

where `f_r` is how the rates of the states depend on the rates read, `Q_x` how the quantities read depend on the states, and `H` what an operating point that moves adds. `H` is zero at a steady state. `C` and `D` are found the same way. Where no rate is read, `E` is the identity.

When `A` is invertible and the model settles, the gain after it has settled is

```math
K=D-C\,A^{-1}B.
```

`sensitivity` is this gain, in percent.

## A `StateArray`

A `StateArray` is a group of single States. Its equations are taken one by one, and its members keep their own names, such as `Wall.temperature[3]`, in `states`. To change or read one value, give its member, as in `inputs=[heat[0]]`. See [SYSTEM.md](../System/SYSTEM.md).

## What It Cannot Do

- **Large changes.** The model holds near its point. For more, linearize at another point, or run the model.
- **Steps of a solver or of a controller.** It is a model in continuous time, not the matrix of one backward-Euler step, and not of a sampled controller.
- **Equations that are not smooth.** A sharp limit, a table with corners, a property package that jumps or noisy values can give wrong slopes, even when the checks pass.
- **Equations without a single answer.** Index-two and higher, and structurally singular, models are refused.
- **Everything a component holds.** Going back to a point puts back States, histories, lists and dictionaries, and attributes of components a few levels deep. Open files, globals and closures are not put back.
- **Large models.** Memory grows with the points kept and the size of the model, and the dense algebra grows fast with the number of states.

Before you trust a model, compare it with a small change in the nonlinear model: solve it again with the input changed a little, and see that the outputs move as `D`, or as `sensitivity` says. Look at the names of the rows and columns, the mode the point is in, and the `diagnostics`.
