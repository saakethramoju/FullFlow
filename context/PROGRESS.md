# Progress

The handoff record of the work that `NEXT_STEPS.md` asks for. Measured numbers are in `RESULTS.md`; this file says what is done, what is being done, what is open, what did not work, and what comes next.

## Done

Before `NEXT_STEPS.md` (see `RESULTS.md` and `CHECKS.md` for all of it):

- The compiled backend, the `accuracy` argument, `history="minimal"`, the cache folder, steady solves on compiled rows.
- Six rounds of independent review of what the code reads as it runs. The cases of all six are fixed; the cases of rounds one to five have tests, those of round six do not yet.

Since `NEXT_STEPS.md`:

- **A study that stopped in some runs.** A switch located just before a kept time leaves a very short step. Where a model reads a rate of change back into its equations, backward differences over such a step have no sensible solution. A step shorter than a probe step that Newton cannot solve now takes its rates over a probe step (`RateContext.long_step`, `Switching._attempt`, `TransientStepSolve._short_step`). Every flight of the study of the private vehicle model completes.
- **The feedback time of the rates is measured** where the rates are probed (`RateContext.closing`), and a step shorter than four times it takes its rates over a probe step from the start (`FEEDBACK_TIMES = 4.0`, the owner's decision). The study of the private vehicle model then has no kept point that is far from its neighbours; before, about one flight in twenty-five had one.
- **Newton starts again with a new matrix** where the matrix it kept led it away, in the compiled attempt (`stepping.attempt`) and in the general step (`_engine_run_once`). No step of the study goes to the slower method any more, and a solve repeated in one process repeats to the last digit.
- **The same numbers in every process.** The rates were worked through in the order of their place in memory. They are worked through in the order they were made (`RateContext.ordered`). Runs in worker processes equal the same runs in one process to the last digit.
- Tests: `tests/test_short_steps.py` (16).
- **The sixth review round has its tests:** `tests/test_strict.py` (65 cases for the twenty-four scripts; 56 of them fail on the code before the fixes, the other 9 are the scripts' own controls).
- **A steady solve checks its compiled rows against Python** at the point it ended at (`SteadyRows.agree`, `refused`), after Newton and after the solver that takes over from it. Rows that differ by more than 1e-6 of their scale send the solve, and the network, to Python.
- **The reason for a component that runs in Python names the right line.** A statement that read a State and then met something code cannot take was reported at a line of `State.py`.
- The guides, the changelog and the records give the limits as they are now: the code of the last seven values of a kind that cannot be read as the code runs, Python from the eighth new one in a row, whole numbers read as whole numbers.
- **A seventh review** (two reviewers, one on what the compiler reads, one on rates, steps and reliability) found thirty cases; their scripts are kept outside the repository. Done of them so far:
  - Rates on compiled steps: the rate of a rate was taken from the wrong values, a rate changed with `history="full"` after a very short step, and a tracked rate failed where a `Map` input sat at the end of its axis. `tests/test_rates.py` (8), `tests/test_short_steps.py` (20).
  - Times too close to step between: a switch within a few billionths of a second of the start or the end of its step, and a long run that adds up a little short of `t_final`, stopped the solve (5.0.1 too). A run takes no step of its own choosing shorter than `shortest_step` (a millionth of `dt`, or what rounding allows for `rtol`). Thirty-two cases of three review scripts finish; `tests/test_step_times.py` (33, 22 of them fail without the rule). The owner's study of ten thousand flights of the private model, which had one flight that stopped, has none; see `RESULTS.md`.

- **The owner's four other models as baselines** (two transient models with switches, one with a custom component, one steady): each on 5.0.1 and on this code. They showed one fault of this code, fixed (a run stopped by an abort after compiled steps could not be saved afterwards), and that 5.0.1 starts two of them from Lookup results of a trial point; see "Four more private models" in `RESULTS.md`. Their scripts and results are kept outside the repository.
- Four passes over the examples after the step-time change: every saved value is the same as in the same pass before it.

  - An unknown whose own rate is in its Balance keeps its value at a switch and in `initialize()` (`Solvers/transient/carried.py`; the question is asked of each such equation at each instant, in Python on both routes). A Sequence or a Sensor that reads a rate reads the rate of the start (`Transient._read_again`). A group Balance that reads the rate of its group no longer stops at the start (`rates.listing`). `tests/test_rate_equations.py` (35, 25 of them fail without it).

  - A matrix moved to another step size kept the entries of a very short step, and every later step counted as solved where it stood. It is moved only where that is exact and made anew otherwise; a short step of such a model takes a Newton iteration unless its start passes a tightened test; a difference past the end of a table is taken the other way. `tests/test_scales.py` (22).

  - The feedback time of the rates is measured against the size of each rate, from the rates that turn about and by how far each moved, kept until measured again, and measured when a short step comes up with nothing known (`RateContext.closing`, `rates.measure`). The steps before the first compiled stretch of a solve get their row scales (`Switching._load`). A step of a chosen accuracy takes no substep shorter than four feedback times (`least_substep`). `tests/test_feedback.py` (45).

  - A short step is also held to how far its unknowns still move (`TransientStepSolve.fine`; the forward part of `newton_solve` and of `stepping._solve`): steps shorter than 0.7 `dt` of a model whose equations hold the step size, look-ahead steps, and the substeps of a chosen accuracy. The matrix of such a step is made with a shortened difference step (`shorter`). What a step is held to is decided after its rows were first evaluated. The last cases of the two review scripts on very short steps pass, the routes agree on the rates after a switch to 2e-8, and with `accuracy` they take the same steps. `tests/test_scales.py` (44).

  - After a step taken in Python the compiled loop kept that step's size in what components read as `self.dt`; it is set when the loop starts (`Lane._compiled_steps`).

- **A long solve holds its last steps only.** A run of compiled steps hands its steps to the history after 32,768 of them (`lane.HELD_STEPS`), with a tracked and a minimal history: memory no longer grows with the number of steps, a million steps are a fifth faster, and the numbers are the same to the last digit. `tests/test_minimal.py` (5 new).
- **The folder of kept code.** A file is sealed with the name it is kept under, so one that lies under another's name is made again, where it ended the process; a note that holds anything but its numbers is no note, where it stopped every solve. `tests/test_cache.py`, `tests/test_worth.py` (28 new).
- **Arithmetic as Python has it.** Six cases of the seventh review (floor division, `~mask`, whole numbers past 64 bits, countdown ranges, `isclose` with an infinite number, `type()` of a list the function made) and what a battery of 2,967 expressions at 228 pairs of values found beside them; see "Arithmetic against Python" in `RESULTS.md`. `tests/test_arithmetic.py` (a tenth in the quick tests, all of it in the slow ones).
- **The step code is read faster.** Going on past the tolerance had made the code of a step that is not plain half as large again, and a first solve on a first run ever a tenth longer. Its Newton iteration is in that code once now, and every loop of the three step programs is read once (`reader._assigned` leaves out names assigned only on the way out of a loop; `drivers.zero`). A first solve on a first run ever is shorter than before the work on short steps; see change 9 under "What a build costs" in `RESULTS.md`. `tests/test_loops.py` (5).
- **Code that a value of the solve may or may not run.** A list or an iterator of the function's own changed on one side of a test showed the change on both sides; a `try` dropped what its block had done before the failure and took its handler on every way through the code; a `return` or a `break` on a side that went to Python left no code for the whole model. Ten of the 24 cases of `tests/test_branches.py` gave wrong numbers. A side that Python takes at every step cost 2.7 times Python alone and costs 1.07 times now. See "Code that a value of the solve may or may not run" in `RESULTS.md`.
- **Seventh review, what code reads.** All sixteen cases pass. A to G, K, M and O: objects that say themselves what they are equal to, calls that would change the model while code is made, containers changed in place, helpers whose reads were not followed. H to J, L, N and P: numbers on shared objects, functions in Python that return a number, code made at every solve or step, the steady check, and what a restore brings back; see "The last five cases of the seventh review" in `RESULTS.md`.
- **Python's `sum` of floats**, with its correction of the rounding, and **two rows under one name** in a full history, which ran backwards in time on compiled steps.
- **The code is compared with Python before its first step** in a process, at five evaluations once; see the section of that name in `RESULTS.md`. The steady check, which was there, sizes its rows by Python's own.
- **Eighth review, the comparison and restores.** The comparison with Python left the model a thousandth off where it had looked, in what the components keep as plain attributes: the first kept point of every later run of a script, and latches and peaks that a component remembers. It now puts back what it found, in transient and steady solves. A restore fills what was changed where it lies, so that shared lists, deques and arrays stay shared; copies and comparisons follow a structure that holds itself; classes of the model's own keep what else they hold; a long deque is kept once for the steps it does not change in; a table filled where it lies between solves makes code once more and not at every solve. See "The comparison leaves no trace" in `RESULTS.md`. 27 new tests.
- **Eighth review, the way a solve takes its steps.** A first step shorter than a tenth of `dt` stopped a run that reads a rate; a steady sweep of a component with memory stopped where its code was made; a Sequence that reads the time through its inputs saw its switch a step early on the step loop; short visits to Python added up to a solve in Python; two repeats were not the first solve to the last digit. See "The solver faults of the eighth review" in `RESULTS.md`. 22 new tests.
- **Eighth review, what code reads.** All sixteen cases: constructs of Python that the code did otherwise than Python does (the `else` of a loop, `finally`, iterators that give their items once, `:=`, containers changed while gone through, names of built-in functions, NumPy told to raise, sorting and formatting by the model's own code, the kind of a number, in-place operators, a `raise` in its own `try`, two writers of one State, arrays that two hold), and two that made code again and again. See "What code reads: the sixteen cases of the eighth review" in `RESULTS.md`. `tests/test_reads.py` (154).
- **First builds by where the time goes, and faster code made beside the solves** (section 2). The rows of a model get a tidy first build, the step loops and entries a quick one; each function counts what it lost, and its thorough build is made on a thread of its own (`Engine/compiler/background.py`) and taken up where no compiled code runs. One process of several makes a build (`cache.claim`). The second solve of a study no longer carries a build, a script that solves once starts a third sooner on later runs, and every later run of a study starts on the faster code. See "What a build costs", item 10, in `RESULTS.md`. `tests/test_quick.py` (17).

## Being done

- Section 2 of `NEXT_STEPS.md`, which the owner put first: first solves of `initialize()`, transient and steady solves and `linearize()`, on a first run ever and on later runs.

## Open

Open from the eighth review, which two reviewers made on the code of the comparison with Python; the first group is done (see above):

- A component that reads what it wrote at its evaluation before (a peak, a counter) leaves its network without the step loop: the general loop takes the steps, 4 to 8 % slower than in Python, with the numbers of 5.0.1. The step loop could take such a model if it evaluated twice at each accepted point and compared, as Python does there. With the step loop that calls a component in Python, below.
- After these: a ninth review, and so on until a round finds nothing.

The owner asked that `.derivative` be made sure of in general. Open from the seventh review, rates and steps first:

- A matrix in two parts, one that goes with the step size and one that does not, is still the first idea of section 3: one matrix would serve every step size of a model that reads rates, where it is now made anew for each. The part through the rates would come from moving the rates themselves, which also makes the shortened difference step unnecessary.
- The feedback time is measured where the estimate of the rates closes in, with whatever the tolerances of that leave in it: two of 106 measurements of one flight of the private model are 4.7 times the flight's median. A measurement from more than two changes of the rates, where there are more, would be steadier.
- The first solve of `context/benchmarks/vehicle.py` on a first run ever takes 0.63 s or 0.90 s, on every revision looked at: whether its code is made after two steps in Python or after eight is decided by how long those steps took, and its forecast sits at that line. For section 2.
- Whether a solve of a script's first runs is taken in Python or on compiled code is decided by times that were measured, so the same script on the same code can take either way, and the two agree to rounding, not to the last digit: `vehicle.py` came out 7e-8 apart in two first runs ever, `28reaction_control` 1.6e-8 apart in two second runs and, where the two ways also took another number of steps, 1.1e-6 apart. A rule that goes by counts of work in place of seconds would give one answer at every run. For section 2.
- The Python around a look-ahead and a short step grew with the last three changes (what an unknown may move by, the sizes for the feedback): a few percent of a flight with located switches, to be won back in section 3.
- A model with one component that runs in Python has no compiled step loop, and Python evaluates the whole model once at every accepted step to confirm the order of its components: 1.3 to 1.5 times as fast as Python alone in a model of eleven components, where the ten compiled ones alone would be a hundred times as fast. On the private vehicle model, one line that code cannot read in one component takes a flight with located switches from 130 times 5.0.1 to 1.9 times. A step loop that calls such a component, and checks what it read and wrote as it runs, would lift that. It is the next thing to build: a model that is being worked on meets it at its first unreadable line.
- The note that keeps a model's order for its next run names components and States, not the objects they share: a model ordered by a number on a shared object is read once more at each run.
- The question "which unknowns keep their values" is asked in Python at each switch: six evaluations and as much again of Python, 3 to 8 % of a flight of the private model with switches. Asked inside the compiled consistency solve it would cost about half. For section 3.
- No test makes the compiled attempt start again with a new matrix; the general step has one, and the private model's study exercises both.
- Sections 2 to 9 of `NEXT_STEPS.md`.

## Tried, and not kept

- **Holding the rates** at their stored values over a short step. It solves the step, but a quantity whose own equation is written with its rate does not move at all over such a step.
- **Rates over a probe step for every short step.** Smooth where the rates feed back, but where they do not, the rate at the kept time lags a change within the step: 3.2959 where backward differences give the right 3.3032, in the small model of `RESULTS.md`.
- **Choosing between the two solutions by how far the rates jump.** The rates of quantities that hardly change are all noise over a short step, so nearly every short step was flagged.
- **Choosing by how far the unknowns move.** An unknown that moves with time alone hides the others in the largest movement, and one unknown at a time flags hundreds of steps that are only slightly off.
- **A smaller difference step for the matrix of a short step, as the answer to steps of about the feedback time.** Newton then solves the backward-difference equations, but their solution is the one that is far off. Such steps now take their rates over a look-ahead step; for the short steps that are left to backward differences the difference step is shortened, see "Done".
- **The feedback time from the one rate that turns about most strongly.** A rate that hardly moved decides it then, with a second change that is what the tolerances left: up to 46 times the right time on the private model. Each rate now counts by how far it moved.
- **One more Newton step in every look-ahead step.** It brought the two routes together, for 3.5 % more evaluations in a flight with located switches. Going on only while the next step still counts does the same for 0.4 %.
- **Going on with the matrix as it is.** Where the row scales of a short step are far off, Newton has stopped far from the solution and the matrix was made far from where it stopped: steps with it overshoot. The matrix is brought up to date with each step taken, as in the iterations before.

## Next

1. The step loop that calls a component in Python (above), with the same loop for a component that reads what it wrote before.
2. The rest of what a whole script waits for on a first solve: writing the file, the step table and the statistics, importing FullFlow.
3. A whole compiled model kept between runs, so that a later run does not read the model.
4. Steady solves and `linearize()`: the Newton loop and the linearization in compiled code (section 4), first solves first.
5. A ninth review, repeated until a round finds nothing; the slow tests on this code.
6. The rest of section 1: every example with and without compilation, the cache under faults, networks of 100, 1,000 and 5,000 unknowns.
7. Sections 3 and 5 to 9.
