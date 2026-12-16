# How 5.0.1 runs a model

## One evaluation

1. The solver writes the unknowns into `State` objects.
2. It calls each component's `evaluate_states()` in an order worked out by `Engine/trace.py` and `Engine/schedule.py`.
3. Components that depend on each other are grouped and repeated until they settle (`CyclicBlock` in `Engine/program.py`).
4. It reads `dynamics`, `balances` and each `Balance`, and builds the residual in `Solvers/transient/runtime.py`.

Every step of this is ordinary Python working on objects.

## One time step

`Solvers/transient/operations.py` solves backward Euler with Newton's method. The Jacobian comes from finite differences, with unknowns that share no equation moved together. The matrix is reused between steps. A failed step falls back to SciPy, then to a smaller `dt`.

Around that, every step copies all States (`state_copy.py`), checks events (`events.py`), updates rates (`rates.py`), re-evaluates the model to confirm the order, and saves a checkpoint (`linearization/checkpoints.py`).

## Where the time goes

**Python overhead, not arithmetic.** A typical evaluation takes 10 to 1000 microseconds for work that takes a compiled program 0.01 to 10.

**Work around the evaluations.** In the relief valve example, 4192 evaluations at 22 microseconds are about 0.09 s of a 1.1 s solve. The rest is copying, checking, history and bookkeeping. Compiling evaluations alone would not help this model much.

**Loops that are not real.** Dependencies are tracked per component. If one component computes a velocity and also reads a force that depends on that velocity, FullFlow sees a loop, even though no single output depends on itself. Everything in the group then runs about three times per evaluation, and the Jacobian looks full. `Volume` does this too, because it computes its mass and its net flow in the same method. Tracked per output, the six-component loop in `vehicle.py` disappears.

**Derived states are not saved.** A state defined with `<<=` is recalculated on every read. An expensive one read in twenty places runs twenty times.

**Constants are copied.** Constructor arrays become States, so large tables that never change are copied at every snapshot.

**Finite differences.** Each Jacobian costs one evaluation per group of unknowns, and its errors cost extra Newton iterations. Linearization has the same limit on accuracy.

**First-order steps.** Backward Euler needs ten times the steps for one more digit.

## Behavior that must survive

- A component can store a plain number on `self` and return it from `dynamics`, as `Volume` does with `mass_dot`.
- `is_assigned`, `None` inputs, text, dictionaries, lists of tuples, and references to other components are all legal inputs.
- A component may change which branch it takes, or which states it reads, during a run.
- `.derivative` follows the active integration method. It works on calculated quantities, on `<<=` states, and inside equations. At a start or after a switch it comes from small look-ahead steps.
- `Network.snapshot()` and `restore()` bring back everything, including controller memory and events.
- Error messages name the component, the state and the time.
