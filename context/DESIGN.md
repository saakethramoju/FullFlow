# Recommended design

Change it if you find something better. Keep the goals, and write down why.

## Idea

When a solve starts, most things about a network are already known: which States are connected, array shapes, which inputs are given, which options are on. Only the numbers change. So FullFlow can read each component's Python code once, settle everything already known, and compile what is left into one fast program.

```text
Network ──> read the Python code ──> one graph of outputs ──> derivatives ──> compiled evaluation, steps and history
                     │
                     └── code it cannot read ──> runs in Python, called by the compiled program
```

Nothing in this names a pipe, tank or nozzle. Built-in and custom components take the same route.

## Parts

**1. Values in shared memory.** Keep every number the solver touches in one float buffer, with previous values in a second. `State` and `StateArray` stay as the user's handles. A snapshot becomes one memory copy, and constant tables are shared, never copied.

**2. Reader.** Walk the Python syntax tree of `evaluate_states`, `dynamics`, `balances`, derived-state functions, `Balance` functions, Sequence functions, and the Python functions they call.

- Run whatever is already known: `self`, wiring, shapes, `is_assigned`, options, loops over a fixed list.
- Turn the rest into typed operations, keeping arrays whole.
- Keep `if`, `for`, `while`, `break` and early `return` as real control flow when they depend on numbers.
- Cover `math`, common NumPy, small linear solves, searching, interpolation and indexing.
- If a construct is not covered, hand only that component to Python.

Position data on code objects (Python 3.11 and later) identifies the exact function, including lambdas.

**3. One graph of outputs.** Join everything into one graph where each node is an output or an equation, not a component. Work out the order and any real loops from that. This removes false loops, calculates each `<<=` value once, and shows which unknowns each equation uses. Solve the loops that remain with Newton.

**4. Derivatives.** Differentiate the graph itself, with unknowns that share no equation done together. Use these derivatives for Newton, for rates after a start or a switch, and for linearization. For outside code, use small differences in that function's own inputs only.

**5. Compiler.** `llvmlite` is the best fit. It needs no compiler on the user's machine, has no link to the NumPy version, and has wheels for Python 3.11 to 3.14 on Linux, Windows and Apple silicon. It has none for Intel Macs on Python 3.14, so use an environment marker and the Python route there. Save compiled programs in a user cache folder, keyed by everything that affects them.

**6. Compiled steps.** Newton, the linear solves, the step loop and history saving all run inside the compiled program. It returns to Python only for a located event, a Sequence or outside function that could not be compiled, an error, or the end of the run.

**7. Checks while running.** Compare the compiled program with Python at the first accepted point and at the first point on any new branch. If they disagree beyond rounding, run that component in Python, and say so in the statistics.

## `accuracy`, if approved

Use a one-step method that suits stiff equations and algebraic constraints, such as Radau IIA or a stiffly accurate ESDIRK. One-step methods restart cleanly after a switch. Estimate the error of the stored quantity for equations written as `(variable, stored_state, rate)`, and watch the algebraic variables too. `.derivative` must follow the new method. Components that read `self.dt` or `.previous` assume backward Euler, so stop with a clear message that names them.

## Order of work

Keep every example working after each step, and commit at each one.

1. **Safety net.** Save 5.0.1 results. Add tests, including the failures listed in `RISKS.md`. Fix repeat solves.
2. **Shared memory** for values, snapshots and history. Still in Python.
3. **Reader and graph,** run in Python. This proves the graph is right before any compiling.
4. **Derivatives,** checked against differences.
5. **Compiled evaluation,** then compiled Newton and steps.
6. **Events, Sequences, rates, outside code.**
7. **Steady solves and linearization** on the same graph.
8. **Cache and first-solve time.**
9. **`accuracy`,** if approved.
10. **Remove the old paths.** Update the documentation, version and changelog.

After step 5, write the figures in `context/RESULTS.md`. They show whether the targets are within reach. Carry on without waiting unless something needs the owner's decision.

## After the minimum targets

Measure each idea on its own and keep the ones that help.

- **Calculate less.** Outputs that are only tracked or exported are needed at accepted points, not in every Newton iteration.
- **Reuse more.** Within a step, skip anything whose inputs have not changed.
- **Evaluate less often.** Better first guesses, exact derivatives, and a matrix kept while it still works.
- **Use vector instructions,** including for sine, arctangent, powers and table lookups over arrays.
- **Fit the linear solve to the model.** Work out the sparse elimination once and compile it.
- **Let the compiler see across components,** so small ones cost nothing to call.
- **Run many cases together.** Compiled code can release Python's lock, so independent runs can share one compilation across threads. Any new way to ask for this is a user-visible change, so propose it first.
- **Call outside code less.** Call it only when its own inputs change, and differentiate it by its own inputs.
- **Read outside code too.** A package written in plain Python can be compiled like a user's function when every construct is covered.
- **Trim the rest of the script:** imports, network setup, HDF5 writing and printing.
