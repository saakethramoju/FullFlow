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

  - The feedback time of the rates is measured against the size of each rate, kept until measured again, and measured when a short step comes up with nothing known (`RateContext.closing`, `rates.measure`). Look-ahead steps take one more Newton step after they converge (`rates.POLISH`), and the steps before the first compiled stretch of a solve get their row scales (`Switching._load`): Python and compiled code agree on the rates at a switch to 5e-8, and a first solve after `initialize()` equals its repeats. A step of a chosen accuracy takes no substep shorter than four feedback times (`least_substep`). `tests/test_feedback.py` (38, 16 of them fail without it).

## Being done

- Section 1 of `NEXT_STEPS.md` (correctness and reliability). The study above was its first part.

## Open

The owner asked that `.derivative` be made sure of in general. Open from the seventh review, rates and steps first:

- At the end of a step far shorter than `dt`, an equation whose largest entries come through a rate is held less closely in its own terms, in the proportion of `dt` to the step: 2.6e-5 for an unknown defined as a rate after a step of 1e-5 s. The row scales of such a step would have to be those of `dt`, which needs the matrix in two parts (one that goes with the step size, one that does not). The same two parts would let one matrix serve every step size of a model that reads rates, which is the first idea of section 3.
- With `accuracy=...`, a substep is solved to a tolerance on its rows. In a row whose largest entry comes through a rate of a large number, that leaves more in the unknown than the accuracy asked for: on the sled of the review the two routes then differ by 0.4 % at the first kept point and compiled code reports six stretches where Python reports one. One more Newton step in each substep removes it in a trial (the routes agree to 1e-6, one stretch each, in fewer than half the steps). To be built as a check of the last Newton correction against what the unknowns are judged by, which costs no evaluation where it passes; the same check on steps shorter than `dt` closes the case of the line above.
- `history="minimal"` grows in memory with the number of steps; a note in the cache folder with a value that is not a number stops a solve; compiled files under each other's names crash.
- What the compiler reads (sixteen cases): calls that change the model's own objects are run while code is made, even in a branch never taken; containers changed in place that are not seen; reads of helpers that run natively; arithmetic and comparisons that differ from Python's at the edges (floor division, `~` on a boolean array, `range` with a negative step, `==` between objects with their own `__eq__`, whole numbers beyond 64 bits); code made again at every solve in three patterns; the steady check with very steep rows; restore of some container kinds.
- A check of compiled code against Python where a solve starts, as the structural answer to that whole kind.
- The question "which unknowns keep their values" is asked in Python at each switch: six evaluations and as much again of Python, 3 to 8 % of a flight of the private model with switches. Asked inside the compiled consistency solve it would cost about half. For section 3.
- A transient solve has no such check of its step rows against Python (the consistency rows are compared once, the step rows never). One comparison at the first step of each newly made program would catch code that is wrong from the start.
- No test makes the compiled attempt start again with a new matrix; the general step has one, and the private model's study exercises both.
- Sections 2 to 9 of `NEXT_STEPS.md`.

## Tried, and not kept

- **Holding the rates** at their stored values over a short step. It solves the step, but a quantity whose own equation is written with its rate does not move at all over such a step.
- **Rates over a probe step for every short step.** Smooth where the rates feed back, but where they do not, the rate at the kept time lags a change within the step: 3.2959 where backward differences give the right 3.3032, in the small model of `RESULTS.md`.
- **Choosing between the two solutions by how far the rates jump.** The rates of quantities that hardly change are all noise over a short step, so nearly every short step was flagged.
- **Choosing by how far the unknowns move.** An unknown that moves with time alone hides the others in the largest movement, and one unknown at a time flags hundreds of steps that are only slightly off.
- **A smaller difference step for the matrix of a short step.** Newton then solves the backward-difference equations, but their solution is the one that is far off.

## Next

1. Four passes over the examples on this code, each against the same pass before the sixth round, and the slow tests.
2. The open cases of the seventh review, in the order above; then an eighth review, repeated until a round finds nothing.
3. The owner's four other models as baselines next to the examples and the private vehicle model: each on 5.0.1 and on this code, first solve and repeats, with and without compilation.
4. The rest of section 1: the test failures on record, every example with and without compilation, the cache under faults, networks of 100, 1,000 and 5,000 unknowns.
5. Sections 2 to 4: the second solve, the private vehicle model at its newest revision with fresh 5.0.1 baselines, and the steady Newton loop and linearization in compiled code.
