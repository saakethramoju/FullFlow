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

## Being done

- Section 1 of `NEXT_STEPS.md` (correctness and reliability). The study above was its first part.

## Open

- The owner asked that `.derivative` be made sure of in general. Not yet looked at: a rate just after a switch that is followed by a fast change (the two look-ahead steps average over it), second derivatives over short steps, and rates under `accuracy=...`.
- A transient solve has no such check of its step rows against Python (the consistency rows are compared once, the step rows never). One comparison at the first step of each newly made program would catch code that is wrong from the start.
- A step of a chosen accuracy (`accuracy=...`) takes no rates over a probe step. Not yet tried on a model whose rates feed back.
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
2. A seventh independent review, repeated until a round finds nothing.
3. The rest of section 1: the test failures on record, every example with and without compilation, the cache under faults, networks of 100, 1,000 and 5,000 unknowns.
4. Sections 2 to 4: the second solve, the private vehicle model at its newest revision with fresh 5.0.1 baselines, and the steady Newton loop and linearization in compiled code.
