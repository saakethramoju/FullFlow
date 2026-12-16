# Risks

## Traps in this codebase

**Recording one run is not enough.** The simplest compiler runs a component once and writes down the arithmetic. `IsentropicNozzle` finds its Mach number by 80 bisections, and each one branches on the data, so a recording is only right for one set of inputs. The experiment avoided this by replacing that function by hand, which is not allowed here. Loops and branches must stay loops and branches in the compiled code.

**Expanding arrays into single numbers makes compilation slow.** The experiment did this. `vehicle.py`, with 200 stations, became 16,000 operations and took about 1.7 s to build. Keep arrays as arrays and compile loops over them.

**A wrong table index can crash Python.** Compiled code has no bounds checks. Every lookup must stay inside its table for any input, including NaN and infinity, before the component's own range check has run.

**Baked-in values go stale.** Plain numbers on `self`, module-level constants, closure values and default arguments look constant but can change between solves. Read them again at the start of each solve, or recompile when they change. Never reuse an old value silently.

**Identity matters.** Models hold references to States. Never replace a State object or its meaning. If values move to shared memory, `State.value` must still read and write correctly at any moment user code can run.

**Errors must look the same.** Compiled code should stop with a status, after which FullFlow evaluates that point in Python, so the user sees the original exception.

**Side effects.** A component that prints, appends to a list, draws random numbers, reads a file or the clock, or changes a global cannot be compiled. Detect it and run it in Python, as often as 5.0.1 would.

**Functions created at run time.** Lambdas, nested functions, decorated methods, functions typed in a notebook, and functions without source all appear in real models. Find the exact function, not just its line, because several lambdas can share one.

## Problems found in 5.0.1

Fix these as part of the work and add a test for each.

- **Repeat solves can fail.** Take a snapshot, solve, restore, solve again. `26engine_startup`, `32stock_market` and `6bang_bang_control` raise errors on the second solve. `25sudden_valve_opening` runs, but takes different steps from the first. A few others give the same answer with a different number of evaluations. A repeat must match the first solve exactly.
- **Switches are expensive when a model uses `.derivative`.** Each one re-finds the rates with look-ahead steps. Giving the pressure control in `vehicle.py` a `sample_rate` of 10 at `dt=0.1` keeps the same answer, but takes 560 step solves instead of 204 and five times as long. With exact derivatives, the rates after a switch are a direct solve.
- **Printing can cost more than solving.** With `verbose=True`, the steady heat exchanger example takes about 2.5 s instead of 0.08 s.

## Problems to prevent

Each of these could force another release if ignored.

| Future model | What must hold |
| --- | --- |
| Thousands of unknowns | Sparse matrices throughout. Nothing that grows with the square of the model size. |
| Large arrays and tables | Shared, never copied per step. Memory for history is predictable. |
| A component with many jobs | Per-output dependencies, so how a user splits their code does not change speed. |
| A costly `<<=` state | Calculated once per evaluation, however many places read it. |
| Real loops between components | Solved with Newton, not only by repeating. A loop that does not settle names its members. |
| Many switches or a fast digital controller | Cost depends on changes in the commands, not on the number of samples. |
| Thousands of runs | One compilation, reused. Safe in separate processes. |
| Very long runs | No slowdown or memory growth with time, except requested history. |
| Unusual NumPy or SciPy functions | That component runs in Python. The rest stays fast, and the statistics name it. |
| New Python, NumPy or `llvmlite` versions | If the compiler cannot load, everything still works in Python. |
| A machine without write access, or a stale cache | The cache is optional, checked before use, and safe to delete. |

## Judgment calls

- **Never slower.** Small steady solves finish in a few milliseconds. Compile only when the work saved is likely to exceed the cost.
- **Same digits.** Do not enable compiler options that reorder arithmetic. In the experiment, compiled and Python residuals were usually identical to the last bit.
- **One engine.** Remove old paths once the new one covers them. Two solvers that must agree forever are a future bug.
