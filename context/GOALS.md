# Goals

## What the owner asked for

- Make every FullFlow script as fast as physically possible, while keeping accuracy: 10x, 100x, 1000x, 100,000x or more.
- Really try to get there. Only after trying, justify whatever falls short.
- Stay simple, general and modular. The backend may be rewritten completely. The user side stays simple and elegant.
- Keep FullFlow's job the same: solve steady and transient systems of differential and algebraic equations, and linearize them.
- Fix today's problems and likely future ones now, so that a slow model does not force another release.
- If a large speedup is not possible somewhere, give a measured reason and show that it was attempted.
- If another package is the limit, that is fine. Show it by timing the same model without that package.

## Added by the owner while the work was under way

- **Events must be fast in general.** A `Sequence` with `event=True` locates the instant its function changes value. That must cost little for any model, not only for one controller, so that event detection can be left on.
- **`Transient.initialize()` must be fast in general.** A Monte Carlo study restores a snapshot, sets its sampled inputs, calls `initialize()` and then `solve()` for every sample. None of those four may compile again from the second sample on, and `initialize()` must cost a small part of the solve that follows.
- **Scripts as they are really run.** A flight run with `verbose=True` and `statistics=True` must get the same speed as a quiet one, apart from the printing itself.
- **First solves must be fast too.** Many scripts are run once: they build a model, look at the results and use them to design something. The first solve of a script, with everything it has to compile, must be as fast as possible: 10x, 100x, 1000x or more. What cannot be reached needs an attempt, what each attempt gained, and a measured reason.
- **An edited script is not a new model.** Changing the numbers of States between runs, without changing the wiring, must not compile anything again.
- **`accuracy` stays, and finished.** Nothing experimental: it has to work on every model, also one that does not compile.
- **As few dependencies as the speed allows.**
- **The aim of this version is never to need another one.**
- **No physical component in the backend.** Every component that comes with FullFlow is treated as a custom component. Only `Sequence`, `Map`, `Sensor` and `Lookup` may be named in the backend, because they are FullFlow's own and stand for no physical part. A test keeps it so.
- **One numerical engine.** Steady solves, transient solves, initialization and linearization should share one engine as far as they can.
- **First solves before repeated solves.** A very fast first solve matters at least as much as a fast repeat: 10x, 100x, 1000x or more. Repeated solves, as in a Monte Carlo study where a few things change and the network stays the same, must stay fast too.
- **Robust and general** comes before fast for one model.

## Decisions

| Question | Decision |
| --- | --- |
| Existing models and calls | Work unchanged, with the same answers |
| `dt` in `Transient.solve` | Same meaning and same backward Euler steps as today |
| Faster route to an accurate answer | One optional argument, `accuracy`, described below. **Approved.** |
| `llvmlite` | A normal dependency where it has a wheel. Elsewhere FullFlow runs in Python. **Approved.** |
| Choosing, tuning or switching off compilation | No public setting. FullFlow decides. |
| Version | 5.0.2 |

### The `accuracy` argument

```python
Transient(network).solve(dt=0.1, t_final=35.0, accuracy=1e-6)
```

Backward Euler needs very small steps to be accurate, because halving `dt` only halves the error. With `accuracy`, FullFlow takes its own steps with a higher-order method and keeps the estimated error of each step below that fraction of each value. `dt` then sets only how often results are saved and accepted-step `Sequence` functions are updated.

Without it, nothing changes. `MEASUREMENTS.md` shows why it matters: in the predator-prey example the final answer is 68% off at the example's own `dt`.

## Minimum targets

These are the least to reach, not the point to stop. Compare with 5.0.1 using `context/benchmarks/measure.py`. "Repeat" means a second solve in the same process. "Outside code" means packages FullFlow calls through `Lookup`.

| What | Target |
| --- | --- |
| Results with the default method | Every saved value within 1e-6 of its track's largest value, at the same times |
| Repeat solve, no outside code, 200 steps or more | At least 100x faster, aiming for 500x |
| Repeat solve of `vehicle.py` | At least 100x faster, aiming for 300x |
| Repeat solve with outside code | FullFlow's own share at least 50x faster, and fewer outside calls than 5.0.1 |
| First solve | Never more than 10% or 0.2 s slower than 5.0.1, whichever is larger |
| First solve of `vehicle.py`, compilation included | 1 s or less (3.7 s today) |
| Linearization | Derivatives exact to rounding, except through outside code |
| Repeat solve with `event=True` Sequences | At least 100x faster, and no more than twice the time of the same model with the events off |
| `Transient.initialize()`, repeated | At least 100x faster, and under a tenth of the solve that follows |
| Monte Carlo sample (restore, set inputs, `initialize()`, `solve()`) | No compilation from the second sample on; within 10% of a plain repeat |
| `verbose=True`, `statistics=True` | Same solve time as a quiet run, plus printing |
| With `accuracy` | The actual error falls as the setting is tightened, on every model with a known answer |

The targets come from an experiment, so they are realistic, but they are not all proven.

"First solve" has two cases since the owner asked for fast first solves. From the second run of a script on, compiled code is loaded and the row is met. On the first run ever of a model it is not: a small model then takes about 0.4 s where 5.0.1 takes a few hundredths, because the model and the step loop are read and compiled before the first step. `RESULTS.md` has what was tried, what each attempt gained, and what would be needed to go lower. "Repeat" also has two cases now: a model's first solves run on quickly made code, and the faster code is made once a study has shown it will be repaid.

Two rows were written before they were measured and cannot be met as they stand. `RESULTS.md` gives the measurements. `Transient.initialize()` is bookkeeping, not arithmetic, in both versions, so it is 4 times faster and not 100. A flight with located switches takes as many trial steps as 5.0.1's method asks for, about 15 for each switch, so it takes 5.4 times the flight without them and not twice.

## How far to go

"As fast as possible" needs something to measure against. Use a hand-written program.

1. Write plain C versions of five models: `33predator_prey`, `18relief_valve`, `21gas_turbine`, one with a `Map`, and `vehicle.py`. Use the same equations, method, steps and tolerance. Keep them in `context/limits`.
2. Compare FullFlow's repeat solve with each one. Keep improving until it takes no more than twice as long.
3. Then work through the list under "After the minimum targets" in `DESIGN.md`. Stop when three ideas in a row each gain less than 10% across the benchmarks.

With `accuracy`, also compare time for the same actual error. That is where gains above 1000x are most likely, because far fewer steps are needed.

Scripts matter, not only solves. Importing, setting up, saving and printing count too.

## Justification

`context/RESULTS.md` must have a row for every example, `vehicle.py` and any private model:

| Model | 5.0.1 | Now, first | Now, repeat | Largest difference | What limits it now |
| --- | --- | --- | --- | --- | --- |

Give the limit as a measured share of the time: model arithmetic, outside code, compiling, saving, importing, or other Python. For any model under 100x, also say what was tried, what each attempt gained, and why it cannot go lower. Where outside code is the limit, show the time without it. For a private model, give ratios instead of times and do not name its parts.

## Done means

- All minimum targets met, or explained as above
- The steps under "How far to go" carried out and recorded
- Every example runs unchanged
- A test suite exists and runs in the check workflow on Python 3.11 and 3.14
- The same tests pass with compilation unavailable
- README, the guides beside the code, `CHANGELOG.md` and the version are updated
- The owner has a short list of anything they need to decide
