# Transient solver

`Transient` advances a FullFlow network in time using fixed-nominal-step, implicit backward-Euler integration with simultaneous algebraic closure.

```python
from fullflow import Transient

transient = Transient(network)
result = transient.solve(dt=0.01, t_final=1.0)
```

The user chooses the nominal timestep. FullFlow can shorten steps at known schedule times or after a failed step; it does not automatically increase the nominal step. Custom components can read `self.dt` for the active trial step; it is zero during initialization and zero-duration event reconciliation. `State.previous` and `StateArray.previous` provide the last accepted values for backward differences.

## Consistent initialization

Use `transient.initialize()` to solve algebraic equations at the current
Network time without advancing the dynamic states. Unlike steady-state
solving, initialization does not require dynamic derivatives to vanish.
For three-entry dynamic equations, the integrated State is preserved while
the iteration variable can change. The initial integrated quantity is evaluated
from the assigned initial conditions before solving the consistency equations.

```python
transient = Transient(network)
transient.initialize(rtol=1e-8, verbose=True, statistics=True)
initial = network.snapshot()
result = transient.solve(dt=0.01, t_final=1.0)
```

The initializer accepts `verbose`, `statistics`, `rtol` and
`ignore_balances`. `verbose=True` prints the initialization summary and Network
solution; `statistics=True` prints residual evaluation progress. Both options
default to `False`. It initializes State history at zero timestep and rolls
back failed solves. Subsequent calls to `solve()` on the same instance recheck
initial consistency, including after snapshot restoration. Without an explicit
`initialize()` call, `solve()` evaluates the assigned initial values without
solving the consistency equations.

## Accuracy

`rtol` controls nonlinear residual acceptance; it does not estimate integration
error. Backward Euler is first order in time: halving `dt` only halves the error.
Without `accuracy`, repeat a run from the same initial snapshot with `dt` halved
and compare the outputs, extrema, and event times that matter for the model.
Reducing `rtol` alone cannot remove timestep error.

### The `accuracy` argument

```python
Transient(network).solve(dt=0.1, t_final=35.0, accuracy=1e-6)
```

With `accuracy`, FullFlow chooses its own steps and keeps the estimated error of
each one below that fraction of each unknown. `dt` then sets only how often
results are kept. A looser setting such as `1e-3` already removes most of the
timestep error; a tighter one takes more work.

A step is taken with three stages: the equations are met at three times inside
the step at once, and the last of them is its end (the Radau IIA method of
order 5). The same stages give a second answer of lower order, and the
difference between the two shows how large the error is. If it is too large
the step is taken again, shorter. The method is made for stiff models and for
models with algebraic equations, and for the same error it evaluates the model
far less often than backward Euler does.

Some models cannot take such a step. For them a step is worked out several
times instead, with 1, 2, 3 and more backward Euler substeps, and the answers
are combined so that their errors cancel. These are:

- a component whose code reads `self.dt`;
- equations that change with the step before, as a rate that reads `.previous`.
  A value that is only carried on from the last accepted step, as
  `total.value = total.previous + (change.value - change.previous)`, takes
  the stages;
- a component that runs in Python and works out a plain number from what that
  number was at its last call;
- the `.derivative` of a `.derivative`;
- a `Sensor` that is held to its data;
- a model with more than 200 unknowns;
- a stretch in which the stages cannot be solved.

`work_statistics["accuracy_stage_steps"]` and
`work_statistics["accuracy_substep_steps"]` count the steps taken each way, and
`work_statistics["accuracy_substeps_reason"]` says why a model keeps the
substeps. The statistics that `statistics=True` prints show the same.

What to know:

- Results are kept at the same times as without `accuracy`: every `dt`, and at
  switches and command boundaries. A step that cannot be taken whole is taken in
  two, and the end of the first half is kept as well.
- A first solve, which runs in Python, and the repeats on compiled code take the
  same steps.
- "That fraction of each unknown" is measured against the largest size the
  unknown has had in the run, the step at hand included. An unknown that stays
  below 0.001 is held to an absolute error of 0.001 times `accuracy`.
- The error of one step is held to a quarter of `accuracy`, because the errors
  of the steps add up. The results are then within `accuracy` in most runs, and
  no solver can promise it for all: a model that swings for thousands of
  periods drifts further.
- A `Sequence` function that acts on the last accepted values of its inputs,
  with neither `event=True` nor `sample_rate`, acts once for each `dt`, and its
  command is held in between. Without `accuracy` it acts once for each step,
  which is the same thing.
- A `.derivative` that the equations read is the slope of the step's own curve
  at each stage. A `.derivative` that is only tracked is the slope of that
  curve where the step ends, which is less close than the values: expect ten
  to a hundred times `accuracy`. Rates are not part of the error estimate,
  because a rate jumps wherever its quantity has a kink.
- A rate with a kink or a jump, as one held between two limits, is followed by
  shorter steps around it. A rate that goes to and fro at every step, as dry
  friction at rest written with a sign, cannot be followed: the solve ends
  with `TransientStepError`, as it does without `accuracy`.
- A model with a fast swing that nothing damps is followed through every
  swing, which can take far more steps than `dt` suggests. Backward Euler,
  and the substeps, step over such a swing and give a smooth answer.
- Substeps are solved to a thousandth of `accuracy` where the model allows it,
  and never less closely than `rtol`. Where they can only be solved less
  closely than a hundredth of `accuracy`, the combined answer can be off by
  more than it: the solve then says so in a `RuntimeWarning` when it ends, and
  `work_statistics["accuracy_loose_steps"]` counts the steps. Stages are solved
  as closely as `accuracy` needs, whatever `rtol` is.
- A step that cannot be solved is made shorter. Right after a switch or a
  kink, a model can change faster than any step FullFlow is able to solve.
  Such a stretch is followed ten times less closely, then ten times again,
  down to 0.01, and at the last as one backward Euler step. When the solve ends
  it gives one `RuntimeWarning` that says how many stretches these were, where
  the first one was and how closely the worst of them was followed.
  `work_statistics["accuracy_missed_steps"]` and
  `work_statistics["accuracy_coarsest"]` hold the same; the second is `inf`
  where a stretch was taken as one backward Euler step.
- Where a rate is read back into the equations that set its quantity, no
  step is shorter than a few times the feedback time of the rates (see
  [Time derivatives](#time-derivatives)), because a shorter one has no sensible
  solution. A stretch that would need shorter steps is followed as closely
  as these reach, and one too short to be cut in two is taken as one backward
  Euler step; the warning counts both.
- It works on every network. Steps that the compiled code does not take are
  taken by the general solver in the same way, more slowly, and a run goes from
  one to the other as it needs to.
- Python directs each step by stages. For a small model whose results are kept
  at every short step that costs more than the model does, and a repeated
  solve can take up to 1.7 times as long as it did, though it evaluates the
  model less often. Most models whose evaluation is the larger cost, as
  those that call property packages, gain.

## Equations

`Component.dynamics` describes physical storage or inertia, while `Component.balances` and user `Balance` objects describe algebraic constraints. All active equations are closed together at the new time.

For a dynamic equation `(state, derivative)`, backward Euler requires

```math
x_{n+1}-x_n-\Delta t\,f_{n+1}=0.
```

For `(variable, integrated_state, derivative)`, the solver adjusts `variable` while integrating `integrated_state`:

```math
s_{n+1}-s_n-\Delta t\,f_{n+1}=0.
```

This supports models in which pressure or temperature is the nonlinear unknown while mass or internal energy is the stored physical state.

At a timestep, the residual vector contains, in order:

1. Backward-Euler integration residuals (or zero-derivative residuals for components forced steady in a time sweep).
2. Component algebraic balances.
3. User-defined `Balance` residuals.

The runtime cache preserves row order, variable ownership, and labels for diagnostics. There must be at least as many residuals as iteration variables. `ignore_balances` can exclude **user** `Balance` objects, but does not disable component balances.

## Timesteps and events

The initial state is the state currently assigned in the network. The solver evaluates and records it before advancing. At each step it:

1. Selects the next time, limited by `t_final`, tabular `Sequence`/command breakpoints, sampled-controller updates, and pending abort times.
2. Saves the last accepted network state and evaluates time-dependent commands.
3. Solves the implicit equations at the new time.
4. Verifies the final scaled residuals, then commits the accepted state.
5. Checks `Sensor` events and operating-mode changes, records the state, and advances.

A step that cannot be solved with the iteration matrix kept from earlier steps is first tried again from where it started, with a matrix made there. If a step fails, the solver restores the previous accepted state and halves the attempted timestep. It permits up to eight halvings and never goes below `dt * 1e-9`. A step that no size was solved for is then solved once more as it was asked for, in two parts. The error of each integrated equation is measured against the largest of the new value, the stored one, the change over the step and 1. In a step in which the first guess puts an integrated value far from where it was, as when a rate that is part of it jumps, that size is the new value itself: every guess then has about the same error, and no shorter step helps. So the step is first solved with the sizes kept as they are at its start, and then the usual way from the point that gives, where no value is far off any more. With `accuracy`, a step inside a stretch that starts so is solved this way as soon as Newton cannot solve it. If that fails too, `TransientStepError` is raised with diagnostic residuals. This is a **timestep integration safeguard**, not an alternative set of physical equations.

Tabular breakpoints prevent stepping over known discontinuities. Sampled `Sequence` controllers use exact integer-indexed sample times and hold commands between accepted updates without event searches. An event-enabled Sequence can locate discontinuous switching using additional implicit trial solves. A switch already due at the accepted time is applied without advancing physical time. When localization approaches that boundary, FullFlow first checks whether the right-hand command change is also present at the frozen accepted plant state; only such confirmed jumps can be applied at the boundary. Simultaneous switches are applied together, followed by an algebraic reconciliation that preserves differential states. A committed time-discontinuity retains its right-side command at the same physical boundary, even when floating-point rounding puts the recorded accepted time just below that boundary. Genuine State-dependent crossings continue through implicit localization. Failed reconciliations roll back the tentative commands and States. Sensor and mode events invalidate cached Jacobians and equation scales as needed. A Sequence may also request an abort, which ends the run and records the stop reason.

### Function-based Sequence feedback

Function-based `Sequence` controllers have three distinct feedback modes:

| Mode | How inputs are evaluated | Typical use |
| --- | --- | --- |
| Default (`function=...`) | Uses the previous accepted State values; holds the command through each nonlinear solve | On/off controllers and accepted-step feedback |
| `event=True` | Holds the discrete command during implicit trial solves, then locates detected switching times with additional solves | More precise valve or bang-bang switching |
| `continuous=True` | Uses current nonlinear trial State values so the controller and plant are solved together | Smooth, continuous implicit feedback |

For example, `Sequence("Regulator", network, target=opening, function=control, inputs=[pressure], continuous=True)` makes the regulator part of the implicit equations. Leave `continuous` and `event` unset to use accepted-step feedback for relief valves and similar controllers. With `event=True`, the solver searches for a switch between accepted steps instead of changing the command during nonlinear iterations. Time-driven changes at an accepted boundary are applied at that time and algebraically reconciled, rather than forcing an extremely short implicit integration step. `event=True` and `continuous=True` cannot be combined. Event localization adds solve work and does not guarantee detection of multiple switches inside one step. A switch is located to a millionth of the step it falls in. A run takes no step of its own choosing that is shorter than a millionth of `dt`, or than rounding allows for the `rtol` in use (about `1e-15 / rtol` seconds), because no equation can be solved over a shorter one: a switch found in the last of its step is taken at the end of that step, a switch found right after the start of its step is taken that much after it, and the last step of a run ends at `t_final` even where the steps before it added up a little short. `sample_rate=...` separately defines a sampled digital controller that holds its command between sample times.

For examples, switching details, and controller-memory semantics, see [SEQUENCE.md](../System/Components/SEQUENCE.md).

## Nonlinear solution

### How FullFlow evaluates the model

The first solve of a network watches which States and component attributes each component reads and writes, and works out an order in which every component runs once. Components that depend on each other in a loop are grouped and run together until their outputs agree. Your own components and the built-in ones are treated the same way and need no extra information.

FullFlow then reads the Python of each component and compiles the whole model, with the steps that solve it, into machine code. Everything already known when the solve starts is settled then: which States are connected, array shapes, options, constants. Only numbers are left to compute. `if`, `for` and `while` that depend on numbers stay as they are, so a component may branch on its data or iterate until it converges.

```python
transient = Transient(network)
start = network.snapshot()
transient.solve(dt=0.01, t_final=10.0)      # compiles if that pays, then solves
network.restore(start)
transient.solve(dt=0.01, t_final=10.0)      # only solves
```

Compiling a model takes a few tenths of a second for a small one and a second or two for a large one. Many solves are over sooner than that in Python. So a solve starts in Python, exactly as it ran before there was a compiler, and FullFlow compiles the model when that will save time:

- before the first step, when the model is large enough that its steps would clearly take longer in Python than compiling does;
- after the first few steps, when their times show that the rest of the solve would take at least twice as long as compiling;
- at the start of a later solve, once the solves so far have added up to the time of compiling. A study gets its compiled code this way after a few samples.

A script that is run again and again makes one solve each time. FullFlow keeps a small note with the compiled code of how long the script's solve took in Python and on compiled code, and how much time in Python its runs have added up to. The second or third run compiles, and later runs start on the saved code when that was the faster way. Editing numbers in the script does not start this over.

You do not have to do anything for any of this, and there is no setting. A solve in Python and a solve on compiled code give the same answer to rounding, as two different computers would; two solves on the same code give exactly the same answer.

The first compiled code of a model is made quickly, so a script that runs once is not kept waiting for speed it will not use. Only the model's own equations, where most of a solve's time goes, are tidied a little at once. FullFlow makes faster code for a part of the model when that part has lost some of the time its faster code takes to make: a tenth of it once the model is solved a second time, half of it in the middle of one long solve that is expected to go on for longer than the faster code takes to make. The faster code is made beside the solve, on a thread of its own, and the solve takes it up when it is ready, so no solve waits for it. It takes from a tenth of a second to a second for each part, once, and is kept in the folder of compiled code: later runs start on it, and the processes of a study share it, one of them making it and the others taking it from the folder. Every kind of code gives the same numbers to the last digit, so it does not matter to the results which one ran.

Nothing has to be switched on, and there is no setting. What the compiler cannot read runs in Python and gives the same answer:

- A `Lookup` whose function builds an object or comes from another package is called in Python, once for each new set of inputs. Everything that uses its outputs stays compiled.
- A component that prints, draws random numbers, or calls something the compiler cannot read is run in Python at every evaluation. The other components stay compiled, and the steps are still taken by the compiled step loop, which calls that component where it comes in the order of the components. Such a model takes about as long as its compiled part and that one component in Python together. FullFlow gives the component the values it reads, takes back the values it gives, and watches that it reads and gives what it did before; where it goes another way, Python takes that step, and the loop goes on after it. A number the component keeps for itself, such as a peak, a count or a latch, goes with the steps: a step that is tried and not kept leaves nothing in it. The step loop takes such a component as a function of numbers: it reads numbers and arrays from States and from the attributes of components, and gives numbers to States and to its own attributes.
- A component that does more than that is left to the general solver below, which takes the steps one at a time and is far slower: one that reads what a State held at the step before (`.previous`) or a rate of change (`.derivative`); one that gives a State, or keeps for itself, something that is not a number, such as a name, a function, a State or another component; one that changes a number that other components read from an object they share, from a module or from a class; one that changes, from one evaluation to the next, a list, a dictionary, an array or another object, wherever it is kept; and one that holds what a `Sensor` keeps between steps, or reads what a `Sequence`, a `Sensor`, a `Lookup` or a `Map` keeps for itself. The table "Evaluated in Python" says which it is. FullFlow finds such a change by comparing with a copy: after each evaluation of the component what it holds itself, and where a stretch of steps ends everything else that the solver's own steps would put back, which is what all the model's components and States hold. What the stretch had changed is put back, and the general solver takes it again. What only a module, a function or an object outside the model holds is not looked at, as the solver's own steps do not put it back either; and a large table that is changed and changed back within one stretch of steps is not seen.
- Where only one side of a test does such a thing, as in `if self.pressure.value > self.limit.value: self.exceeded.append(self.time.value)`, the component stays compiled, and Python takes the steps at which the model goes that way. A model that goes that way step after step has its compiled code tried less and less often, after 1, 2, 4 and up to 64 steps, so that such a stretch takes about as long as it does in Python. The code takes over again once the model has left that side.
- A component that gives another one a name, a dictionary or another object through a State at every evaluation is run in Python, and so is the component that reads it. A number, an array of numbers or a truth value passed the same way keeps both compiled.
- A `Lookup` whose function runs in Python, and whose result a component that runs in Python reads, runs in Python at its own place among the components.
- A network whose components cannot be put in one fixed order, or that has a `Lookup` with input priorities, is solved by the general solver below.
- Components that leave numbers for each other on an object they share are put in the order that needs, as if a State went between them. Where they do so in a loop, which no State shows, Python solves the model as before.
- A `dynamics` or `balances` property that returns one State on one side of a test on a value of the solve, and another State on the other side, leaves the model to Python: the equations have to name the same States at every evaluation. A formula written in the property is such a State. Work the number out in `evaluate_states` and return the State that holds it.
- A model in which every component has to run in Python gets no compiled code at all: Python solves it as before.

With `verbose=True` the summary ends with a table, "Evaluated in Python", that names each of these and gives the reason.

A model can be of any size. What the solver does to every State after a step, moving on the values it held one and two steps ago, is one loop in the compiled code over where the States lie, so a model has no number of States beyond which it is left to Python, and the code for those loops is no longer for a large model than for a small one. A loop inside a component is still written out turn by turn, up to 512 turns; a longer one leaves that component to Python.

A model with more than 200 unknowns is too large for the dense matrices of the compiled step loop. Its steps are taken on the compiled rows all the same, with a matrix that keeps only the entries a row can have: one evaluation for each group of unknowns that share no row makes it, and it is factored as a sparse matrix. A step with a switch or a command is taken by the general solver in such a model, on the same rows and with the same kind of matrix. Where a model of this size is very large, the first build of its code is a quick one, and the faster code is made beside the solves.

The number a State holds is read when the code runs. Give a State another number, in a study or by editing the script, and the same compiled code is used again.

FullFlow checks its compiled code rather than trusting it. Code that has given no step yet in a process is first compared with Python: the equations of a step are worked out both ways at the point the solve stands at and at a point a little way off, which takes six evaluations of the model, once. Where the two do not give the same numbers, Python solves the network from there on, and the summary says so. The comparison leaves the model as it found it: the States, and what the components keep in plain attributes from one evaluation to the next, are put back, so a component that remembers the highest pressure it has seen, or opens for good above a limit, never sees the point a little way off. Everything else the code was built around is compared with the network at the start of each solve: which objects are connected, options, tables, and plain numbers kept on a component instead of in a State, on a helper object, on a class or in a module. If one of those has changed, the model is compiled again. The same check is made again in the middle of a solve after a point that only Python could evaluate, and at every step of a network in which a component has code of its own that the solver calls between steps.

A study often changes such a plain value before every solve. The first time one changes, the new code reads it when it runs, as it reads a State, and no later change compiles anything. This works for a number, whole or not; an array of floats; a tuple, a list or a dictionary of these; and the numbers of a settings object. It also works for a list, a dictionary or an object that a component was given as a constructor argument. An array has to keep its shape. A whole number is read as a whole number, so that the code divides, compares and repeats with it as Python does. A number that was whole and is given a fraction, or the other way round, is compiled for once more. Where the code needs a whole number as a count or a position, it is taken as fixed like the values below, and so is one too large for a float to hold exactly.

A name, a whole number that sets a loop count, or an array of another shape cannot be read while the code runs. The model is compiled once for each such value, and the code of the last seven is kept, so that a value that comes back finds its code again. A value of this kind that is new at eight solves in a row is no longer compiled for: the components that read it run in Python from then on, and the rest of the model stays compiled.

An equal copy stands for the object the code was made with, since a restore puts copies of lists and objects back. That is only so while the code does not ask which object it is. Where it does, as in `regime is LAMINAR`, the objects are kept as themselves. A State holds its own copy of a list, a dictionary or an object it was given, from the first solve on, whether Python or compiled code runs it.

The text of a component is read from its source file. A file that was edited and loaded again is read as it is now. A file that was edited and not loaded again no longer says what the program runs: its functions are then evaluated in Python. A function that a tool gives new code in place, as a notebook's autoreload does, is compiled again.

Arithmetic gives the numbers Python and NumPy give, to the last bit: a floor division and a remainder, a comparison with a NaN or an infinite number, the sum of an array, Python's own `sum` of floats, which corrects its rounding from version 3.12 on, and the "or" that NumPy takes for two truth values that are added. Where compiled code cannot give Python's answer it stops, and Python works that evaluation out: for a whole number that 64 bits do not hold, a whole number in an array beyond 2**53, or a division that Python refuses and NumPy does not. A NumPy function of truth values alone, which NumPy works out in half precision, is evaluated in Python.

A `try` is compiled as Python runs it. A statement of its block that fails while the code is read, such as the lookup of a key that a dictionary of the component does not have, fails at every evaluation in Python too: the code keeps what the block did before it and goes on with the handler. Where Python would fail only on some of the ways through the code, on one side of a test or after a loop was left, that way is left to Python. An error that depends on the numbers of the solve, such as a division by zero, ends the evaluation on compiled code, and Python evaluates that point with its own `try`.

Python's own constructs are read as Python runs them, and where the code cannot do that, the component is run in Python: a `finally` whose handler leaves with `return`, `break` or `continue`; what `zip`, `map`, `filter`, `enumerate`, `reversed` or a generator gave, gone through a second time; a name given with `:=` in a part of an expression that a value of the solve may skip; a question about the kind of a number, such as `isinstance(y, int)`, where `y` is a whole number on one way through the code and a float on another; an array that was given to a State and is written into afterwards, since the State and the name hold one array in Python; and a `with np.errstate(...)` that makes NumPy raise. While `np.seterr` is set to raise for a division, an overflow, an underflow or an invalid value, nothing is compiled at all, because compiled code gives NaN or infinity there and goes on where Python stops with an error.

An expression that gives one of a few texts is compiled as one that gives one of a few numbers is:

```python
FLUID = State("water")
FLUID <<= lambda: "water" if CASE.value == 0 else "oil"
```

The code holds which of the two texts it is as a number, and works that out when it runs. A component can compare the text (`== "water"`, `in ("water", "oil")`), look it up in a dictionary, call a method of it such as `.startswith()`, write it into an f-string, and hand it to a function, to a `Lookup` or to `Map.from_hdf5(group=...)`: each is compiled for every text it can be. So is a name chosen inside `evaluate_states()`, as in `name = "a" if x > 0 else "b"`, and so are `None` and the members of an `Enum` in the place of a text. Giving `CASE` another value between solves compiles nothing again. A State holds one text through the steps the compiled loop takes; the step at which its text becomes another one is taken in Python, which keeps the State's history. A component that gives such a text to a State, or keeps it as an attribute, is run in Python.

What a study changes between solves is followed also where a name stands between the code and the value: a built-in function, a module, a partial or a bound method that a module or a class of the model holds under a name, the default value of an argument, the key function of a `sorted`, and the `__str__`, `__repr__`, `__format__`, `__lt__` or `__iadd__` that a class of the model writes.

A list or a dictionary that a function makes may be changed where it was made. Changed on one side of a test on a value of the solve, or inside a loop that is kept as a loop, it would be changed on every way through the code, so that side is left to Python.

Two things compiled code does not do as Python does:

- A function given to a `Sequence` is taken to return a command and nothing else. If it also changes a plain attribute of a component, compiled code does not see the change. The same holds for a function given to a `Lookup`.
- Numbers and arrays kept as 32-bit floats are computed in double precision. The results differ from Python's by the precision of a 32-bit float, about 1e-7.

Each timestep is solved by Newton's method with Broyden updates. The Jacobian is built by finite differences of the compiled equations. The matrix is reused across steps, adjusted when `dt` changes, and rebuilt when convergence slows. A step that this cannot close is handed to the general solver below, which uses the same acceptance test.

The loop that takes the steps is the same program for every model. It comes with FullFlow already read, so a model waits only for its own equations to be read. The program's machine code is made once in a folder, in a few hundredths of a second, and every model that is solved there afterwards loads it.

#### The cache folder

Compiling takes from a fraction of a second to a few seconds. The result is kept so that the next run of the same model loads it instead. Everything is in one folder, `fullflow_cache`, in the directory Python was started from. A note inside says what it is, and the folder keeps itself out of Git. A file in it that is cut short, changed, or left under another file's name by a sync or a restore, is compiled again.

The folder also keeps what FullFlow found when it read the model to compile it, for the model's equations and for each part of the step loop: which values the code takes as fixed, and where in the model each value lies. A later run checks all of it against the model as it is now and, when everything still holds, starts from the kept code without reading the model again. For a large model, reading is most of the wait before the first step of a later run. If anything is not as it was, such as a number a component holds, a line of its code, the way one of its classes is made or the way the components are connected, the model is read as on a first run and gives the same results as if nothing had been kept. What was kept is also compared with Python at the first step it is used for, like all compiled code; where the two differ, it is removed and the model is read. This is done for models in which every component is compiled, no function is called in Python, and no plain attribute was seen to change between solves; other models are read at every run.

Several models of one make may be kept side by side. Where a kept model did not fit because a component held another value, FullFlow notes which attribute it was, and from then on each model of that make is kept under what it holds there: a script that builds a nominal case and others finds each of them again at its next run. A study that builds a new model with other numbers for every sample is not kept sample by sample: after four models in a row for which nothing kept fits, the process leaves the models of that make alone and reads them, as it would with nothing kept, and the processes that share a folder keep at most eight such models of one make an hour.

The folder also holds the notes about how long each script's solve took, about the order its components were found to need, and about which plain attributes a study was seen to change, in `notes`. They are a few numbers each. A note that no longer fits its model, or a file of another kind under a note's name, costs a little time and changes no result.

The folder holds at most 256 MB; the files used longest ago are removed first, code and notes alike. A process looks at the size when it first saves something and again whenever it has saved an eighth of the limit. Only files that FullFlow put there are counted and removed, so anything else that lies in the folder stays. It is safe to delete at any time. If it cannot be written, FullFlow compiles on every run that is long enough to need it. Changing the numbers of States in a script does not compile again. Adding, removing or rewiring components does.

#### Without a compiler

`llvmlite` is installed with FullFlow where it is available. Where it is not, such as Intel Macs on Python 3.14, the same models run in Python with the same results.

### General solver

The general timestep solver is safeguarded **Newton/Broyden** (`transient/newton.py`). It uses numerical Jacobians, line-search backtracking, Broyden updates, and reuse of valid information from preceding accepted steps. Eligibility depends on the current system and bounds, not on whether its components are built-in or custom Python classes.

### Automatic numerical sparsity

For sufficiently large unbounded systems, FullFlow examines a full numerical Jacobian to identify residual dependencies and groups nonoverlapping columns for subsequent finite differences. For three-point differentiation, one color requires two perturbed residual evaluations regardless of how many independent columns it contains. The grouping is learned from actual residual behavior; custom Python components use the same mechanism as built-ins.

Every grouped Jacobian is checked against independent signed full-network perturbations. If the predicted residual changes disagree, FullFlow discards the grouping and computes a dense Jacobian. Dense or small systems continue to use dense differences. Square systems with a sufficiently sparse matrix may use sparse linear algebra automatically; the residual acceptance threshold is unchanged. Discontinuous or poorly scaled problems may require more dense rebuilds, so sparsity is not assumed to be permanent.

For square systems with at least 48 unknowns, a factored Newton matrix can be reused across Broyden rank-one corrections using the Sherman–Morrison formula. Ill-conditioned corrections are rejected and a fresh factorization or Jacobian is used. Small square and overdetermined systems use dense linear solves.

The solver uses `scipy.optimize.least_squares` for bounded systems, other systems ineligible for the primary solver, and when the primary solver cannot close a step. Its equation-scaling Jacobian is reused at the initial point instead of recomputed, and compatible unbounded sparse systems use independently checked colored differences in subsequent SciPy iterations. The solver may backtrack from nonfinite Newton trial states without accepting an invalid residual. A successful transient run therefore does **not** imply that SciPy was used at every timestep.

FullFlow chooses these methods, their internal stopping rules and the number of settling passes (at most five) by itself. The one tolerance you set is `rtol` (default `1e-8`), the maximum scaled residual accepted at each timestep.

When a sufficiently large time-commanded operating-mode change is detected, the solver temporarily uses one-sided finite differences instead of symmetric ones. This can avoid derivatives spanning different flow regimes. The recovery window is bounded to sixteen accepted steps after the most recent qualifying change; symmetric differences return afterward. Additional command changes restart the window. The verbose summary reports when this happened. Residual acceptance tolerances are unchanged.

Successful nonlinear termination alone is insufficient: the computed state is accepted only when its verified scaled residuals meet `rtol`. A failed trial can trigger numerical refinement and, if needed, step rejection. FullFlow reports actual solver statistics and raw residuals; it does not treat an unsuccessful iterate as a converged state.

### Event-probe Jacobian reuse

For `Sequence(event=True)`, multiple trial solves may share the same accepted starting state and pre-switch command. A converged Newton/Broyden trial can supply a Jacobian estimate to a nearby trial when the equation layout, unknown ordering, Jacobian method, and sensor-balance configuration agree. The trial timestep must also be comparable to the previous one.

The solver checks the transferred Jacobian against the actual residual change before using it. A rejected estimate triggers normal Jacobian construction; an accepted estimate is still subject to nonlinear iterations, line searching, and the unchanged final residual test. No Component-specific derivatives or annotations are needed. Each precisely located switch may still require several full-network solves.

### Work diagnostics

With `statistics=True`, each accepted step prints one progress line:

| Field | Meaning |
| --- | --- |
| `t`, `dt` | Accepted simulation time and actual step, in seconds. |
| `largest scaled error` | Largest absolute scaled equation residual; acceptance requires `rtol`. |
| `compute time` | Time spent solving the step, including retries, event searches and post-event work; saving history and printing are not included. |
| `model evaluations` | Residual evaluations, including Jacobian columns and unsuccessful attempts. |
| `Jacobian builds` | Newton Jacobian builds; zero usually means a matrix was reused. |
| `fallback solves` | Steps finished by the backup least-squares solver. |

`verbose=True` prints a summary for the whole run, and the same counts are
available as `transient.work_statistics` and in the result under
`result["solver"]["work"]`. HDF5 stores them as `solver_work_*` entries in the
run metadata table. The keys are stable:

| Key | Meaning |
| --- | --- |
| `residual_calls` | All model evaluations, including Jacobian columns, retries and event searches. |
| `implicit_step_calls` | Step solves, including retries and event searches. |
| `newton_attempts` | Newton solves started. |
| `newton_jacobian_builds` | Newton Jacobian builds, including failed attempts. |
| `dense_jacobian_builds`, `colored_jacobian_builds` | Jacobians built column by column, or with independent columns grouped. |
| `colored_jacobian_rejections` | Grouped Jacobians that failed their check and were rebuilt. |
| `fast_path_jacobian_retentions` | Steps that kept the previous step's Jacobian. |
| `newton_rejections` | Newton solves handed to the backup solver. |
| `scipy_solves`, `scipy_refinement_solves` | Backup least-squares solves, and the extra ones that tightened a result. |
| `scipy_reported_jacobian_builds`, `scale_jacobian_builds` | Jacobians built by the backup solver, and for equation scaling. |
| `one_sided_jacobian_steps` | Step solves that used one-sided differences after a command change. |
| `event_probes`, `localized_switches` | Trial solves while searching for a switch time, and switches located. |
| `event_jacobian_seed_uses`, `event_jacobian_seed_rejections` | Jacobians shared, or not, between those trial solves. |
| `reconciliation_residual_calls`, `reconciliation_scipy_solves`, `reconciliation_reported_jacobian_builds`, `reconciliation_scale_jacobian_builds` | Work for the algebraic update after switches. |
| `initial_consistency_residual_calls`, `consistency_colored_jacobian_builds`, `consistency_colored_jacobian_rejections` | Work for the consistent initialization. |
| `runtime_cache_reused` | 1 when the model setup from an earlier solve was reused. |
| `initialization_seconds`, `initial_consistency_seconds` | Time to initialize (including the first saved point), and the consistency part of it. |
| `step_seconds`, `reconciliation_seconds`, `history_seconds` | Time stepping (including events and retries), the post-event part of it, and time saving history. |

Accepted-step counts in the summary leave out rejected, speculative and
event-search work; the whole-run counts above include it. A message about the
backup solver says why Newton stopped. If the backup solve meets the residual
test, the step is accepted without reducing `dt`.

## Residual scaling

FullFlow handles dynamic integration residuals and user algebraic equations differently.

For an integrated state `s`, its previous value `s_old`, derivative `f`, and attempted timestep `dt`, the integration residual is

```math
R_{\mathrm{BE}}=\frac{s-s_{\mathrm{old}}-dt\,f}
{dt\,\max(|s|,|s_{\mathrm{old}}|,|dt\,f|,1)}.
```

This normalization is built into the transient runtime. These integration rows are **not** scaled a second time.

Algebraic component balances, user `Balance` equations, and forced-steady derivative rows use the shared automatic **Jacobian-based equation scaling**. For unknown scales `s_x,j = max(abs(x_j), 1)`, the raw Jacobian defines row sensitivities

```math
q_i=\max_j(|J_{ij}|s_{x,j}).
```

Usable row scales are bounded between `1e-10` and the lesser of `1e12` and 1,000 times the median usable sensitivity. Invalid or negligible sensitivities retain a row scale of one. The solver works with `r_i / s_r,i`, keeping scales fixed within each nonlinear solve.

When the network, operating mode, controls, timestep, or residual layout changes, prior row scales and Jacobians are invalidated as appropriate. Smooth, compatible steps can reuse them. A Jacobian kept from a step of another size is moved to the new size only where that is exact: where the step size appears in the equations just as the time integrated States are advanced over. Where the equations hold it elsewhere as well, in a `.derivative` taken over the step or in a component that reads its `dt`, the Jacobian is made anew for the new size, so that its row scales are those of the step at hand. Such a model takes one Newton iteration on a step shorter than `dt` even where the starting point already passes, unless the start would also pass with every row scale smaller in the proportion of the step to `dt`. A difference that lands on a point the model cannot be evaluated at, such as past the end of a `Map` axis, is taken in the other direction, and its rows never enter a Jacobian. The nonlinear solve and final acceptance test use scaled residuals, while reports and HDF5 retain the original physical equations and **raw** values.

A dimensional expression such as

```python
chamber_pressure - ambient_pressure
```

is valid as written. FullFlow does not require manual normalization. However, numerical scaling cannot determine a physical error budget automatically, and different weights can change the least-squares optimum when an inconsistent system has no exact root.

## State evaluation and invalid trial points

At each trial unknown vector, FullFlow writes iteration values into `State` objects, applies current commands, and evaluates the components in schedule order (or, in the general solver, until derived values settle). The same rules apply to custom and built-in components.

A property calculation may fail at a temporary trial state. After a valid residual has been established, FullFlow can supply a penalized residual to discourage invalid trial points. It cannot recover from an invalid initial model by inventing physical properties.

## Time derivatives

Every numeric `State`, `StateArray`, Lookup or Map output and derived expression has a live, read-only `.derivative`, its rate of change over time:

```python
acceleration = velocity.derivative
jerk = velocity.derivative.derivative
head = density * g * height + 0.5 * density * velocity**2
head_rate = head.derivative
```

The rate matches the way the solver steps through time. With the default backward Euler method it is

```text
q.derivative = (q_new - q_old) / dt
```

where `q_new` is the value the solver is working out for the end of the step and `q_old` the value at the end of the previous step. A second derivative applies the same formula to the first, and so on. Because the rate is worked out together with the rest of the step, your equations can read rates directly: an inertia or damping term needs no special handling, and rates become more accurate as `dt` gets smaller.

- A State you integrate in `dynamics` reports exactly the rate you declared. `network.time.derivative` is 1, and inputs that nothing changes have rate 0.
- At the start of a run, and right after a time breakpoint, a Sequence switch or a Sensor event, there is no previous value to compare with. FullFlow then estimates the rate from a few small look-ahead steps (the first one a tenth of `dt`) that it discards afterwards, and starts comparing again from the value just after the event. A jump in a value therefore never appears as a `jump / dt` spike in its rate. A look-ahead step is solved more closely than `rtol` asks of its equations: the rate is a small difference of the answers of these steps divided by a short step, which magnifies what a tolerance leaves. Newton goes on until its next step would move no unknown by more than `rtol` of its size, less in the proportion of the look-ahead step to `dt`.
- A step can be far shorter than `dt`: the rest of a step in which a switch was located just before a kept time. Dividing by so short a step magnifies everything. Where a rate is read back into the equations that set the quantity it is the rate of, such as an acceleration taken from a velocity and used in the pressure that sets the thrust, the rate feeds back into itself after a short time of its own, and the equations of a step about that long have no sensible solution. FullFlow measures that time for each model while it estimates the rates after a start or a switch, at no cost: against the size of each rate, from the rates that turn about as the estimate closes in, each counted by how far it moved. It keeps the last time it measured. If a short step comes up before anything was measured, as in a run that starts without `initialize()` from a point that needs no correction, it is measured then, with a few look-ahead steps. A step shorter than four times it, and any step shorter than a look-ahead step that cannot be solved, has its rates measured over the length of a look-ahead step (a tenth of `dt`), counted back from the last value along the rate the model already had. The States are still integrated over the step itself. A model whose rates do not feed back, and every step of ordinary length, is never treated this way.
- `rtol` is a tolerance on the equations, each measured against its largest term. In an equation that reads a rate, the largest term of a very short step is the rate's, and it says ever less about the unknown as the step shrinks. A step shorter than 0.7 `dt`, in a model whose equations read a rate or whose components read `self.dt`, is therefore also solved until Newton's next step would move no unknown by more than `rtol` of its size, less in the proportion of the step to `dt`. The iteration matrix of such a step is made with a difference step shortened in the same proportion: a change of an unknown changes a rate by that change over the step, and a difference step of the usual length would describe equations that are nowhere near the step's. Steps of ordinary length are solved as they always were.
- An equation written with the rate of its own unknown, such as `Balance(variable=q, function=head - R * q - L * q.derivative)`, is the rate equation of that unknown: the unknown has a history, like a State integrated in `dynamics`. Where the network is made consistent at one instant, after a switch and in `initialize()`, such an unknown keeps its value and the look-ahead steps give its new rate. FullFlow asks each equation at each such instant which kind it is: the unknown keeps its value where a small change of it moves its own equation more through the rates of a look-ahead step than directly. An equation that settles within a look-ahead step, and one that a rate only feeds back into weakly, is solved for its unknown, as every equation was before. If the other equations cannot be met with the unknown kept where it was, it moves. The question costs a few evaluations of the model at each switch, and only in a model whose balance equations read rates.
- A Sequence function and a Sensor line that read a rate read the rate the start of the run has. They read the start a second time, once its rates are known. The rate of a step lags a little behind the exact rate, so a line on a rate is passed at the kept time at which the step's own rate passes it.
- If nothing in a network uses `.derivative`, nothing extra is stored or computed.
- `linearize()` uses the instantaneous rates at the operating point rather than the step-to-step rates; see [LINEARIZATION.md](LINEARIZATION.md#equations-that-read-rates).
- Rates that cannot be computed raise `DerivativeError`: non-numeric values, a model that has not been solved, or a look-ahead step that fails.

## History, output, and linearization

By default (`history="full"`), the solver retains the initial state and every accepted timestep. With `history="tracked"`, it retains only registered track time histories, final Component values, sparse events, aggregate diagnostics, and a final checkpoint. With `history="minimal"`, it retains only the values named in the `store` argument, aggregate diagnostics, sparse events, and a final operating checkpoint. Numerical retries and event rollback are the same in every mode. With a tracked or a minimal history, a solve holds in memory what it was asked to keep and the last few tens of thousands of steps, however many steps it takes.

### `history="minimal"` and `store`

```python
result = transient.solve(
    dt=0.01, t_final=10.0, filename="runs", group="run_007",
    history="minimal",
    store={
        "inputs": {"Tank Pressure [Pa]": (tank.pressure, "initial")},
        "outputs": {"Thrust [N]": "max", "Burn Time [s]": (engine.thrust, "time_min")},
    },
)
```

- Each name keeps one value: a State alone keeps its value when the solve ends, `(State, word)` keeps what the word says, and a word alone keeps that of the track registered under the name.
- The words are `initial`, `final`, `min`, `max`, `time_min`, `time_max` and `trace`. `time_min` and `time_max` are the times at which the value was smallest and largest; the first one is kept if it is reached more than once.
- Groups have any names, may hold groups, and may be left out. `time`, `solver`, `events`, `history`, `metadata` and `diagnostics` are taken by the result itself.
- The result is a dictionary with those groups, `solver`, `events` and `history`, and `time` when a trace is kept. It has no `tracked`, `components` or `balances`.
- Extremes are taken over the points a full history saves. An array has them for each element.
- A value that is not a number, such as text or a truth value, can be kept as `initial`, `final` or `trace`.
- A solve that fails keeps what it reached, saves it when a filename was given, and raises its error as usual; `solver["success"]` is `False` and `solver["stop_reason"]` holds the error.
- `store` with another history, and `history="minimal"` without `store`, are errors.

When `filename=...` is specified, HDF5 results are written under:

```text
/<network_name>/transient
```

Pass `group="flight_01"` to store the result at
`/<network_name>/flight_01/transient` in the same file. Nested group names are
supported. Reusing a group replaces only that group's transient result.

To save after computation, omit `filename` from `solve()` and call
`transient.save("results")`. This retains the group selected in `solve()`.
`transient.save("results", group="flight_02")` selects another destination.
Save before modifying or restoring the Network.

Full-history export includes time, component histories, tracked states, sensors, diagnostics, final values, and metadata. FullPlot reads these physical values from the export. A minimal history writes only the groups of `store`, `time` when a trace is kept, and how the solve went as attributes of the run's group. The full and tracked modes return organized Python dictionaries with `tracked`, `components`, `balances`, `events`, and `solver`.

In full mode, accepted operating-point checkpoints also preserve internal model state for `transient.linearize(...)`. In tracked and minimal modes only the final accepted checkpoint is retained; `linearize(times=[...])` cannot retrieve earlier points. To limit memory growth, unchanged large NumPy arrays in these checkpoints can share stored snapshots; changed arrays are copied. Restoring a checkpoint still creates independent mutable values. An event or mode transition may prevent linearization at the affected point. See [LINEARIZATION.md](LINEARIZATION.md).

`verbose=True` prints the final summary and network state. `statistics=True` prints accepted-step progress and solver diagnostics.

## Reusing a transient Network

For independent runs with the same model topology, build the Network and
`Transient` solver once, capture an initial snapshot, and restore it before
changing each case's inputs:

```python
initial = network.snapshot()
transient = Transient(network)

for pressure in starting_pressures:
    network.restore(initial)
    tank.pressure.value = pressure
    result = transient.solve(
        dt=0.01, t_final=10.0,
        history="minimal", store={"Thrust [N]": "max"},
    )
```

A snapshot restores State values and integration history, Component runtime
fields, controller memory, and Sensor events without replacing registered
objects. It is valid only for the same Network with unchanged structure. When
reusing a `Transient` instance, FullFlow checks
equation ownership and reachable State references before reusing prepared
runtime metadata. It rebuilds that metadata when validation fails. Numerical
Jacobians and nonlinear iteration/prediction history are not carried over to
independent runs; valid learned Jacobian sparsity can be retained with its
validation checks that also apply to fixed-time consistency equations.

For campaigns, `history="minimal"` keeps only the values each run is asked for.
Use `history="tracked"` for registered track histories
and `history="full"` for Component histories or multi-time linearization.
Separate worker processes must each own
their Network, solver, and snapshot. They may save to one HDF5 file: each
write waits until no other process is writing that file.
See
[`examples/transient/30monte_carlo.py`](../../../examples/transient/30monte_carlo.py).

## Forced-steady sweeps

`Transient.solve()` performs normal dynamic integration. To advance a time-dependent model while forcing selected dynamics to zero, use:

```python
SteadyState(network).solve(dt=0.01, t_final=2.0)
```

Use `exceptions=[...]` to retain genuine transient integration for selected components. This shares the timestep solver but differs physically from a fully transient model; its HDF5 metadata identifies the forced-steady mode.

## Implementation files

- `transient/solver.py`: time loop, retries, sensor events, and history
- `transient/runtime.py`, `evaluation.py`: equation discovery, residual assembly, and component evaluation
- `transient/operations.py`: timestep solve, numerical scaling, prediction, and acceptance
- `transient/newton.py`: safeguarded Newton/Broyden algorithm (general solver)
- `../Engine/`: evaluation order, Newton solver and Jacobians
- `../Engine/compiler/`: reads component code and makes machine code; `cache.py` keeps it between runs
- `transient/stepping.py`, `lane.py`, `switching.py`: the compiled step loop, and the steps with switches, samples and commands
- `../Engine/compiler/kernel.py`, `transient/stepping.code`: the step loop as one program for every model, and that program as it comes with FullFlow
- `rates.py`: `.derivative` operator, probes and event restarts
- `transient/results.py`: transient results and history
- `state_copy.py`: restorable State snapshots
- `transient/settings.py`, `diagnostics.py`: step controls and reporting
- `equation_scaling.py`: shared numerical row-scaling implementation

## Grouped thermal and other distributed dynamics

`StateArray` groups independently integrated scalar States without introducing
another set of variables. One declaration such as
`[(self.temperature, self.temperature_rate)]` expands into one ordinary
dynamic equation per member; derivatives must have the same shape as the group.
Declaring a calculated `State(np.ndarray)` as an independent integrated vector
is not supported. Components may still produce array-valued outputs every
nonlinear evaluation without adding solver equations.

Grouped members retain their original identities, bound checks, accepted-step
history and checkpoint restoration. Overlapping scalar/group ownership or an
incompatible derivative shape raises a setup error. Full history exports both
representations as native numeric HDF5 arrays; see
[EXPORTS.md](../Exports/EXPORTS.md) and
[`2thermal_cells.py`](../../../examples/arrays/2thermal_cells.py).
