# Steady-state solver

`SteadyState` finds an operating point at which the active component derivatives and algebraic balances are zero.

```python
from fullflow import SteadyState

steady = SteadyState(network)
solution = steady.solve(verbose=True)
```

It does not integrate physical states through time. For time-dependent quasi-steady calculations, see [Time sweeps](#time-sweeps).

## Equations and iteration variables

FullFlow collects equations from the active `Component.dynamics`, `Component.balances`, and user-created `Balance` objects. The solver does not distinguish built-in components from custom Python components.

| Source | Equation supplied by component | Steady-state condition |
| --- | --- | --- |
| `dynamics` | `(variable, derivative)` | `derivative = 0` |
| `dynamics` | `(variable, integrated_state, derivative)` | `derivative = 0` |
| `balances` | `(variable, residual)` | `residual = 0` |
| `Balance` | `variable`, `function` | `function = 0` |

The first entry in each tuple supplies an iteration variable. In the three-element dynamic form, `integrated_state` matters during transient integration; steady state still adjusts `variable` to drive its derivative to zero.

Each iteration variable is collected once. Overlapping ownership, such as a `Balance` trying to solve a variable already owned by a component, is rejected. A system must supply at least as many residual equations as unknowns; inconsistent overdetermined systems are not guaranteed an exact root.

For example, a rotor's steady-state speed is the speed at which its angular acceleration is zero. A volume's mass and energy accumulation rates must likewise vanish.

## Automatic numerical sparsity

On large unbounded systems, FullFlow can identify a numerical sparsity pattern from its initial full Jacobian and group independent columns in subsequent Jacobian evaluations. Each grouped result is checked with fresh residual evaluations; if the pattern becomes invalid, the solver returns to dense numerical differentiation. This works with built-in and custom Python components without requiring derivative callbacks or dependency declarations. Bounded and small systems use ungrouped numerical differentiation.

For large unbounded square systems, a sufficiently sparse initial Jacobian can also select SciPy's sparse trust-region linear solver automatically. Small, dense, bounded, and overdetermined problems use the dense solver. When the initial residual is exactly zero and the unknowns are within their bounds, no Jacobian or nonlinear iterations are needed.

These optimizations do not change the equations, solver tolerances, or final scaled-residual acceptance requirement.

## Runtime evaluation

The solver builds a runtime cache from the active network. The cache identifies component evaluation order, iteration variables, bounds, residual sources, and diagnostic labels. It is refreshed when the network structure changes.

Some components produce their equation attributes during evaluation rather than during construction. The solver therefore runs preparation hooks and settles dependent component values before collecting their equations.

At each nonlinear iteration:

1. Write the candidate unknown vector into its `State` objects.
2. Evaluate the components once in their dependency order (see [TRANSIENT_SOLVER.md](TRANSIENT_SOLVER.md#how-fullflow-evaluates-the-model)); when the solve falls back to SciPy, evaluate them until derived values settle (at most five passes).
3. Collect dynamic derivative residuals, component balance residuals, and user `Balance` residuals in a consistent order.
4. Evaluate the scaled residual vector for the nonlinear solver.

If there are no unknowns and no residuals, FullFlow evaluates the network directly without invoking a nonlinear solver.

## Nonlinear solver

Square systems are first solved by Newton with Broyden updates, using finite-difference Jacobians that perturb independent unknowns together, and must pass the same scaled-residual test. Non-square systems, starting points outside the State bounds, and solves this path does not converge use `scipy.optimize.least_squares` with the trust-region reflective method, which honors the bounds declared on `State` objects. FullFlow chooses these methods and their internal stopping rules by itself; there are no settings for them.

The one tolerance you set is `rtol` (default `1e-2`): a solution is accepted only if the maximum absolute scaled residual does not exceed it. A successful SciPy termination by itself is not sufficient. Invalid intermediate property evaluations can be represented by a penalty based on an earlier valid trial; invalid initial states cannot be recovered that way.

## Automatic equation scaling

The nonlinear solver automatically scales equations, including arbitrary dimensional component and user `Balance` residuals. Users can write a pressure difference such as `chamber_pressure - ambient_pressure` directly; they do not need to divide it by a pressure reference.

Let `r(x)` be the raw residual vector and `J` its raw Jacobian with respect to the unknowns. With characteristic unknown scales

```math
s_{x,j}=\max(|x_j|,1),
```

FullFlow estimates each row's sensitivity:

```math
q_i=\max_j\left(|J_{ij}|s_{x,j}\right).
```

The row scales are derived from finite, non-negligible sensitivities, bounded below by `1e-10` and above by the lesser of `1e12` and **1,000 times the median usable row sensitivity** (with the implemented safeguards). Rows with unusable sensitivities retain a scale of one. This limit prevents an extreme initial Jacobian row from effectively removing an equation from the least-squares objective.

The nonlinear solver uses

```math
\hat r_i=r_i/s_{r,i},\qquad \hat J_{ij}=J_{ij}/s_{r,i}.
```

The scales stay fixed during an individual solve; they are not recomputed at every trial point. FullFlow reuses its initial numerical Jacobian when constructing the SciPy solve rather than building a separate, redundant Jacobian just for scaling.

Scaling does not change the exact zero of an individual equation. It **can** change the weighted least-squares optimum if no simultaneous zero exists. Automatic numerical scales also cannot encode the physical accuracy requirement for every possible custom equation. Check important physical results, not only the solver's success flag.

## Time sweeps

A quasi-steady time sweep evaluates the active model at successive times while forcing its dynamics to steady state:

```python
SteadyState(network).solve(dt=0.01, t_final=2.0)
```

Time-dependent `Sequence` inputs are evaluated as the simulation time advances. The implementation shares the transient stepping machinery, so it also uses automatic equation scaling and the transient nonlinear solve path. This is **not** the same as integrating every component dynamically.

Selected components can remain transient through `exceptions`:

```python
SteadyState(network).solve(
    dt=0.01,
    t_final=2.0,
    exceptions=[rotor, wall],
)
```

The named components retain backward-Euler integration equations; all other dynamic components use zero-derivative equations. Time-sweep output is stored in the transient HDF5 run layout, with metadata indicating forced-steady operation.

## Time derivatives

In a static evaluation or a steady-state solve without a time sweep every `.derivative` is exactly 0, except `network.time.derivative`, which is 1, and equations that read rates see 0. In a time sweep, the declared rates of dynamics held steady are 0, components named in `exceptions` behave as in a transient run, and every other quantity reports how fast it changes from one sweep point to the next. The first sweep point is recorded at the starting values; if those are not already a solved operating point, the rates at the first two points show that change rather than the sweep. Run `SteadyState(network).solve()` before the sweep to get meaningful rates from the start.

## Results and linearization

`filename=...` saves a static steady-state result under:

```text
/<network_name>/steady_state
```

Pass `group="flight_01"` to `solve()` or `static_evaluate()` to save under
`/<network_name>/flight_01/steady_state`. Nested groups are supported, and
reusing a group replaces only that group's steady-state result. Solver statistics
are stored alongside the result. Time sweeps use the corresponding
`/<network_name>/flight_01/transient` group.

Returned dictionaries and HDF5 contain physical component values and **raw** residuals; summary diagnostics also distinguish raw from scaled residual magnitudes. `verbose=True` prints the solve summary, variables, residuals, and network solution. `statistics=True` enables additional iteration diagnostics.

With `history="minimal"`, a steady solve keeps only the values named in `store`, as a transient solve does, each in its group of the result and of the file:

```python
result = steady.solve(
    filename="cases", group="case_12", history="minimal",
    store={"inputs": {"Inlet Pressure [Pa]": inlet.pressure}, "outputs": {"Flow [kg/s]": pipe.mass_flow}},
)
```

One solve has one value for each name, so no word is given. A time sweep (`dt` and `t_final`) takes the words of a transient solve.

A successfully solved operating point can be linearized with `steady.linearize(...)`. Linearization independently checks the operating point's equations using scaled consistency criteria; it does not change the nonlinear solver's accepted state. See [LINEARIZATION.md](LINEARIZATION.md).

## Repeated steady-state solves

Use `Network.snapshot()` and `Network.restore(snapshot)` to reset a model before
independent steady-state parameter cases without recreating its Components:

```python
initial = network.snapshot()
steady = SteadyState(network)

for pressure in inlet_pressures:
    network.restore(initial)
    inlet_pressure.value = pressure
    result = steady.solve(filename=None)
```

Capture a snapshot after constructing the network.
The snapshot restores numerical and runtime state while preserving the identity
of each Component and State. It cannot be transferred to another Network or
restored after the Network structure changes. Custom
Components with state outside the Network may need a separate reset.

A network that is solved many times has its equations compiled on the way. The
first solve always runs in Python. FullFlow adds up how long Python spends
evaluating the network's equations, and once that is as long as compiling them
is expected to take, it compiles them at the start of the next solve. It then
times two solves with the compiled equations against the solves before, and
keeps the faster way. The answers are the same either way, to the last digit.
The compiled code stays with the network, so the loop above uses it, and so
does a loop that writes `SteadyState(network).solve()` each time. With
`verbose=True`, the summary lists anything that still runs in Python and why.
Without `llvmlite`, every solve runs in Python as before. See
[TRANSIENT_SOLVER.md](TRANSIENT_SOLVER.md) for what the compiled code checks
and where it is kept.

How much this gains depends on the model. The equations are only part of a
steady solve; the solver's own bookkeeping is the rest and is not compiled. In
the examples, repeated solves are 1.0 to 4.0 times faster.

This reuse pattern avoids reconstructing the model, but does not guarantee
reuse of steady-state solver factorizations or Jacobians between solves. For
quasi-steady time sweeps, `SteadyState.solve(dt=..., t_final=...)` still uses
the transient stepping machinery. See [TRANSIENT_SOLVER.md](TRANSIENT_SOLVER.md)
and [`examples/transient/30monte_carlo.py`](../../../examples/transient/30monte_carlo.py).

## Implementation files

- `steady_state/solver.py`: public API and time-sweep dispatch
- `steady_state/runtime.py`, `evaluation.py`: equation discovery, caching, and component evaluation
- `steady_state/operations.py`: nonlinear solve, equation scaling, and final acceptance
- `steady_state/settings.py`, `statistics.py`, `diagnostics.py`, `results.py`: settings and reporting
- `equation_scaling.py`: shared numerical row-scaling implementation
- `Engine/steady.py`: when a network's equations are compiled, and which way is kept

## Grouped algebraic equations

`StateArray` can group existing scalar algebraic unknowns. A Component's
`balances` property may return one pair of a group and a matching array of
residuals; the equation assembler expands that pair into scalar equations.
The residual source may be a numeric array, an array-valued State, or a
callable returning the correct shape. Scalar broadcasting is not implicit, and
overlapping group/scalar ownership is rejected.

Array-valued `State` outputs are useful for calculated fields but are not
valid nonscalar solver unknowns. Grouped scalar members follow the
same bounds, equation scaling and convergence rules as other scalar States.
See [SYSTEM.md](../System/SYSTEM.md#numerical-arrays-and-statearray).
