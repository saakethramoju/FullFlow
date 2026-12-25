# Progress

The handoff record. [NEXT_STEPS.md](NEXT_STEPS.md) has the list and its order. What was done before it is in [HISTORY.md](HISTORY.md), and measured numbers are in [RESULTS.md](RESULTS.md).

Keep an entry to five lines or fewer: what changed, what it gained, the tests, and anything left open.

## Done From the List

- **1. A step fails when a value jumps up from zero.** The example ends at -14.28571428571427, the ramp with `accuracy` at -357.14285714285677 in 106 evaluations (it took 637,911 and 48 s), and the rocket at 146.5 and 10.619247 with no warning (it gave 146.125 and 11.2688). The size an integrated equation's error is measured against stays as it was. A plain step that no size is solved for is taken once more, as asked for, with the stored value alone as the size (`TransientStepSolve.held`, `collect_held_residuals`), and so is the first look ahead for the rates. With `accuracy`, a step inside a stretch gets that size as soon as Newton cannot solve it, where the new value is what sets the size (`sets_the_size`, `run_once(far=True)`, `Switching._far`). Other forms of the size, and a factor of 2 in that test, were tried and given up: "The four bugs" in `RESULTS.md`. Every example and the private flights give the numbers they gave. `tests/test_jumps.py`.
- **2. `initialize()` while something is already changing.** The example ends at 5 with 0, 1 and 2 calls (it went 4.14, 3.29, 2.43). What the integrated States keep at the start is worked out again with each estimate of the rates, at the values the start was given (`Transient._start_references`, `Switching.initialize_rates`); a `Sequence` that acts on a rate at the start is part of the start, of every kind and on both routes. `tests/test_jumps.py`.
- **3. Overflow warnings from empty columns.** `nonlinear.column_scale` leaves a column of zeros out of the division; the scales are the same to the last digit (`tests/test_columns.py`). SciPy's own warnings of a gradient of zero in a least-squares solve are held back too.
- **4. The built-in `Actuator` is removed.** Both examples define the component of `TODO.md` and give the series they gave, to 3.5e-15 of a peak; `27pid_throttle` repeats 1.6 times faster. README, `SYSTEM.md`, changelog; `tests/test_actuator.py`. The changelog says what the built-in one did that the few lines do not.

- **29. Components that give wrong numbers.** Everything in `COMPONENTS.md`: `Bartz`, the four pipe correlations below turbulent flow, `DittusBoelter`, `CavitatingVenturi`, `Miropolskii`, `VerticalPlateConvection` and `HorizontalPlateConvection` in place of the two that are gone, flow that goes back in `CompressibleOrifice` and `FlowTube`, no flow in the turbine, the pumps and `SpecificImpulse`, the message of `IsentropicDiffuser`, `stefan_boltzmann_constant`, and the import of the performance components. Every number of its tables is a test, in Python and on compiled code (`tests/test_components.py`). New inputs are at the end of each signature. Of the 19 examples that use these components 14 give the numbers they gave; "Components" in `RESULTS.md` has the other five.
- **30. The version is 6.0.0**, in `pyproject.toml`, `__init__.py` and `uv.lock`, and the changelog begins with what a model from 5.0.1 has to change.

Checked at the end, once, for the four together: 1,753 quick tests on Python 3.14 on Linux, 649 of them with `llvmlite` out of reach and the rest skipped there; 78 slow tests, 8 skipped; every example on both trees, as a first run and on the faster code; one private flight and a study of 12; one reviewer. Not run here: Python 3.11, Windows, an Apple silicon Mac, and the four other private models.

## Being Done

Nothing.

## Open

Open from the four bugs, and from the one reviewer of them:

- Without `accuracy`, a step that needs the last try (item 1) first fails nine tries with the usual size: 1,155 evaluations in the example, and 2,292 for the ramp of `TODO.md`, which also cuts some of its steps short. A model that jumps so at many steps is slow, though it finishes. Taking the other size at the first failed try, as a run with `accuracy` now does, would change the steps of models that get through today by cutting a step short, so it was left. Rows of the fixed size in compiled code would take such steps off Python, where a run with `accuracy` on compiled code now hands each of them.
- The private model with `accuracy` still misses stretches, with the warning: 11 at 1e-5 in its flight with located switches, the first at 0.11 s, as before these changes and with the same numbers. No substep fails there; the steps are held to four times the feedback time of its rates.
- A solve that goes on from where another ended works out its stored quantities from the unknowns again, with the rates as the restart finds them by looking ahead. A stored quantity that holds a rate that changes in time then jumps by the difference from the rate of the last step: 19 to 20 in the reviewer's model, whose level ends at -7.69 where one solve gives -8. 5.0.1 stops there with `Rate probe failed`; with a constant rate the two agree to rounding.
- The replacement for the built-in `Actuator` is plainer, by the owner's choice: no optional limits, no check of `minimum > maximum`, a negative `rate_limit` runs away, an infinite one fails, and a start outside the travel comes back at the speed limit. The changelog says so.

Open from the eighth review, which two reviewers made on the code of the comparison with Python; the first group is done (see above):

- A component that reads what it wrote at its evaluation before (a peak, a counter) leaves its network without the step loop: the general loop takes the steps, 4 to 8 % slower than in Python, with the numbers of 5.0.1. The step loop could take such a model if it evaluated twice at each accepted point and compared, as Python does there. With the step loop that calls a component in Python, below.
- With a component in Python: a large table or list that is changed and changed back within one stretch of steps is not seen; memory kept in a module or on a class that no compiled code reads stays as tries left it, as in Python.
- A model of another make that is first solved while the thread is in the middle of a piece of LLVM's work waits for that piece (up to a second after a very large model). Only builds in a process of their own would take that away.
- A component in Python that writes into an array it keeps, or changes a list it keeps, has the general solver from that call on. The loop could carry such memory if it were copied with each stretch of steps.
- The check where a stretch of steps ends with a component in Python compares everything the code took as fixed, a thousandth of a second on the private model. What a component in Python cannot reach need not be compared; nothing says yet what that is.

The owner asked that `.derivative` be made sure of in general. Open from the seventh review, rates and steps first:

- A matrix in two parts, one that goes with the step size and one that does not, would help: one matrix would serve every step size of a model that reads rates, where it is now made anew for each. The part through the rates would come from moving the rates themselves, which also makes the shortened difference step unnecessary.
- The feedback time is measured where the estimate of the rates closes in, with whatever the tolerances of that leave in it: two of 106 measurements of one flight of the private model are 4.7 times the flight's median. A measurement from more than two changes of the rates, where there are more, would be steadier.
- The first solve of `context/benchmarks/vehicle.py` on a first run ever takes 0.63 s or 0.90 s, on every revision looked at: whether its code is made after two steps in Python or after eight is decided by how long those steps took, and its forecast sits at that line. See items 5, 6 and 11 of the list.
- Whether a solve of a script's first runs is taken in Python or on compiled code is decided by times that were measured, so the same script on the same code can take either way, and the two agree to rounding, not to the last digit: `vehicle.py` came out 7e-8 apart in two first runs ever, `28reaction_control` 1.6e-8 apart in two second runs and, where the two ways also took another number of steps, 1.1e-6 apart. A rule that goes by counts of work in place of seconds would give one answer at every run. See items 5, 6 and 11 of the list.
- The Python around a look-ahead and a short step grew with the last three changes (what an unknown may move by, the sizes for the feedback): a few percent of a flight with located switches.
- A component that runs in Python is called at every evaluation of the rows. Keeping what it gave for the values it was last given (as an outside `Lookup` function is kept) would save the calls of the matrix columns that do not reach it. A component in Python that reads a rate or the step before still has the general solver: both could be given to it from the buffers.
- The note that keeps a model's order for its next run names components and States, not the objects they share: a model ordered by a number on a shared object is read once more at each run.
- The question "which unknowns keep their values" is asked in Python at each switch: six evaluations and as much again of Python, 3 to 8 % of a flight of the private model with switches. Asked inside the compiled consistency solve it would cost about half.
- No test makes the compiled attempt start again with a new matrix; the general step has one, and the private model's study exercises both.
- The first build of a large model: its rows are one function, and LLVM's time for one function grows faster than its length (reading 300 components 3 s, their machine code 1.5 s with a quick build and 7 s with a tidy one). A function for each group of components would make it grow with the model. The compiled step loop takes no more than 200 unknowns, since its matrices are dense: a sparse factorization inside compiled code would take larger models off the loop that Python directs (0.2 ms of Python a step).
- What reading leaves behind is not kept for a model with a component or a function that runs in Python, or with values that are read as the code runs: such a model is read at every run. The examples that call a property package are of that kind.
- A script whose solve was once timed slower on compiled code than in Python stays in Python until a solve outgrows that time; a time that was off, as on a busy machine, is never measured again. Trying the compiled start again after eight such runs, then sixteen, would heal it.
- A new script on a model whose code is kept reads the model once to find the order of its components, which the note of another script already holds: the note is kept under the script's name.

## Tried, and not kept

- **Holding the rates** at their stored values over a short step. It solves the step, but a quantity whose own equation is written with its rate does not move at all over such a step.
- **Rates over a probe step for every short step.** Smooth where the rates feed back, but where they do not, the rate at the kept time lags a change within the step: 3.2959 where backward differences give the right 3.3032, in the small model of `RESULTS.md`.
- **Choosing between the two solutions by how far the rates jump.** The rates of quantities that hardly change are all noise over a short step, so nearly every short step was flagged.
- **Choosing by how far the unknowns move.** An unknown that moves with time alone hides the others in the largest movement, and one unknown at a time flags hundreds of steps that are only slightly off.
- **A smaller difference step for the matrix of a short step, as the answer to steps of about the feedback time.** Newton then solves the backward-difference equations, but their solution is the one that is far off. Such steps now take their rates over a look-ahead step; for the short steps that are left to backward differences the difference step is shortened, see "Done".
- **The feedback time from the one rate that turns about most strongly.** A rate that hardly moved decides it then, with a second change that is what the tolerances left: up to 46 times the right time on the private model. Each rate now counts by how far it moved.
- **One more Newton step in every look-ahead step.** It brought the two routes together, for 3.5 % more evaluations in a flight with located switches. Going on only while the next step still counts does the same for 0.4 %.
- **Going on with the matrix as it is.** Where the row scales of a short step are far off, Newton has stopped far from the solution and the matrix was made far from where it stopped: steps with it overshoot. The matrix is brought up to date with each step taken, as in the iterations before.
