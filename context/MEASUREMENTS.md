# Measurements

All on one machine (2 cores of an Intel Xeon at 2.3 GHz, Python 3.13, FullFlow 5.0.1). Repeat them on yours before comparing. Times vary by about 10% between runs.

## Baseline

Measured with `context/benchmarks/measure.py`. Printing is off.

| Model | Solve | Step solves | Evaluations | Share in outside code |
| --- | --- | --- | --- | --- |
| `10custom_component` | 0.12 s | 400 | 830 | 0% |
| `17balloon` | 0.36 s | 1002 | 2083 | 0% |
| `18relief_valve` | 1.1 s | 2500 | 4192 | 0% |
| `21gas_turbine` | 1.4 s | 1500 | 3688 | 0% |
| `31cruise_control` | 1.0 s | 1602 | 7246 | 0% |
| `32stock_market` | 2.7 s | 4002 | 12728 | 0% |
| `33predator_prey`, first run | 2.0 s | 6000 | 19747 | 0% |
| `20cavitating_venturi` | 5.7 s | 600 | 1833 | about 20% |
| `26engine_startup` | 5.2 s | 360 | 2392 | about 20% |
| `4copv_blowdown` | 3.1 s | 3004 | 4953 | about 20% |
| `6bang_bang_control` | 10.2 s | 2257 | 6483 | about 7% |
| `8flow_mixer` | 7.5 s | 2000 | 3961 | about 20% |
| `9flow_splitter` | 4.4 s | 1503 | 3421 | about 3% |
| `19combustion_nozzle` | 36.6 s | 220 | 562 | 95% |
| `vehicle.py` | 3.7 s | 204 | 1789 | 0% |

The last column is the time inside functions called by `Lookup`, including the timer itself, so the true share is a little lower.

- Most time is FullFlow's own, so most models can gain a lot.
- `19combustion_nozzle` cannot go more than about 5% faster unless FullFlow makes fewer outside calls. It made 562 evaluations. Calling an outside function again only when its own inputs change, and differentiating it by its own inputs instead of through the whole model, is the way to gain here.
- That outside code is ThermoProp's equilibrium solver, written in Python. It rebuilds the same species lists at every call. Remembering them cut this example from 34.7 s to 24.1 s with identical results, so much of the limit is in that package and can be fixed there. That is separate work.

## Whole scripts

| Script | Start to finish | Solving |
| --- | --- | --- |
| `2balance_basic` | 0.5 s | 0.003 s |
| `33predator_prey` | 6 s | 3.9 s |
| `vehicle.py` | 4.6 s | 3.7 s |
| `19combustion_nozzle` | 46 s | 37.6 s |

Once solving is fast, the rest decides how a script feels. Importing FullFlow takes about 0.3 s, mostly SciPy, and importing FullPlot another 0.5 s. Plotting, printing and saving make up most of what is left. A solve can become 1000 times faster while its script becomes only 5 times faster, so report both.

## What the experiment did

`context/prototype` records each component's arithmetic, compiles it with `llvmlite`, and calls it in place of the Python. It reads unmodified examples.

**One evaluation**

| Model | Python | Compiled | Ratio |
| --- | --- | --- | --- |
| `33predator_prey` | 11 us | 0.013 us | about 900 |
| `10custom_component` | 13 us | 0.017 us | about 800 |
| `17balloon` | 24 us | 0.025 us | about 1000 |
| `31cruise_control` | 40 us | 0.019 us | about 2000 |
| `21gas_turbine` | 25 us | 0.069 us | about 350 |
| `vehicle.py` | 550 us | 10 us | 55 |

The residuals matched Python exactly in every row. `vehicle.py` gains least because most of its time is sines, arctangents and table lookups at 200 stations, done one at a time, and its false loop was still in place. On a similar loop of sines and arctangents, processing several stations at once was 3.6 times faster.

**A whole solve, with the time steps compiled too**

| Model | 5.0.1 | Compiled | Ratio | Largest difference |
| --- | --- | --- | --- | --- |
| `33predator_prey`, 6000 steps | 1.7 s | 0.0026 s | 650 | 7e-8 |
| `5component_coupling`, 50 steps | 0.013 s | 0.00006 s | 210 | 6e-10 |

The experiment steps only simple models. It does not handle Sequences, time schedules, events or history, so treat these as what is possible, not what is finished.

**Compiled evaluations inside today's stepping code**

`vehicle.py` fell from 3.8 s to 0.6 s, plus 3.4 s of compilation. Almost all of the 0.6 s is Python around the evaluations. Two lessons:

- Compiling evaluations alone gives about 6x. The stepping, copying and history must be compiled or reduced as well.
- Compilation time can cancel the gain. The experiment built the model twice, about 1.7 s each time, because it turned arrays into 16,000 single operations. 80% of those came from one component. A plain C loop of the same kind compiles in under 0.1 s.

**False loops**

`context/prototype/loops.py` tracks dependencies for each output instead of each component. In `vehicle.py` the six-component loop disappears with no change to the model. The same was true of a larger private model with a sixteen-component loop.

**What it could not compile**

- `IsentropicNozzle`: the bisection had to be replaced by hand
- `7pump_transient`: uses `scipy.special.wrightomega`
- `1test_data_anchoring`, `32stock_market` and `1draining_tank`: code the recorder did not support
- Examples with `Lookup`: not attempted

## Accuracy for the work done

The classic predator-prey run, against a reference solution:

| Method | Steps | Error at the end |
| --- | --- | --- |
| Backward Euler, `dt=0.01` (the example) | 6,000 | 68% |
| Backward Euler, `dt=0.001` | 60,000 | 6% |
| Backward Euler, `dt=0.0001` | 600,000 | 0.6% |
| Radau, tolerance 1e-3 | 129 | 0.2% |
| Radau, tolerance 1e-5 | 359 | 0.002% |
| Radau, tolerance 1e-7 | 1,096 | 0.000004% |

Radau here is SciPy's `solve_ivp`. One of its steps costs several backward Euler steps, but it needs thousands of times fewer for the same error.

In `vehicle.py`, the final height at `dt` = 0.1, 0.05, 0.025 and 0.0125 is 4909, 4863, 4849 and 4845 m. That is the pattern of a first-order method.

This gain multiplies with the compiled speed. It is why the optional `accuracy` argument is worth having.
