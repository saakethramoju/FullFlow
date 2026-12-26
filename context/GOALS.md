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
- **Finish it.** The work has to come to an end. [NEXT_STEPS.md](NEXT_STEPS.md) has the list for 6.0.0, which is done when that list is, and a second list for after it. As fast as physically possible is still the aim of each item, within the limits that file sets on how long to try.
- **Every kind of solve.** Transient and steady solves, `initialize()`, `linearize()`, and runs with `event=True` Sequences are all to be as fast as possible, first solves before repeated ones.
- **FullFlow gets faster for all its uses,** and not for one model. It is a general, modular solver of differential and algebraic equations.
- **No private names in physical components.** Only `Sequence`, `Map`, `Sensor` and `Lookup` may have names that begin with an underscore. Every other component is written as a user would write one.
- **The user side stays simple.** The backend may be changed freely. A change that a model author can see goes to the owner first.
- **Constraints, arrays, studies and values that jump** as in [TODO.md](TODO.md) come in the version after 6.0.0, with what is left of the speed goals. The owner first chose to have 6.0.0 sooner, and has since moved the method of `accuracy`, steady solves, linearization and outside packages into it, so that it can be the version that does not have to change again.

## Decisions

| Question | Decision |
| --- | --- |
| Existing models and calls | Work unchanged, with the same answers |
| `dt` in `Transient.solve` | Same meaning and same backward Euler steps as today |
| Faster route to an accurate answer | One optional argument, `accuracy`, described below. **Approved.** |
| `llvmlite` | A normal dependency where it has a wheel. Elsewhere FullFlow runs in Python. **Approved.** |
| Choosing, tuning or switching off compilation | FullFlow decides. The one setting is `compile=False` in `solve()`, for finding faults in a component. Nothing forces compilation, and nothing sets where code is kept. **Approved.** |
| The area of the line of a valve with a length | `DischargeCoefficient(..., line_area=...)`, optional. **Approved.** |
| A table that is smooth between its points | `Map(..., interpolation="smooth")`, off unless asked for. **Approved.** |
| Stopping a run at an instant the model finds | `Sequence.abort(STATE)`, when that State becomes 1. No `stop` argument in `solve()`. **Approved.** |
| The method behind `accuracy` | FullFlow's to choose. There is no choice of method or order for the user. A solve without `accuracy` stays backward Euler at `dt`. |
| Version | 6.0.0 |
| History that keeps a few named values | `history="minimal"` with a `store` argument, described below. It replaces `history="summary"`, which no longer exists. **Approved.** |
| A Map whose group changes between solves | `Map.from_hdf5(group=STATE)`: the State is the owner's own and holds the name of the group in use, described below. FullFlow keeps no list of groups and picks nothing itself. **Approved.** |
| Python | 3.14 is the version FullFlow is developed, checked and released on. Whether older versions stay allowed is the owner's to say. |
| Workflows | `check.yml` and `release.yml` as simple as in 5.0.1, at the final cleanup. |
| `tests/` | Not in the released product. Removed at the final cleanup, with `AGENTS.md`, `CLAUDE.md`, `.claude/` and `context/`, when the owner says so. |

### The `accuracy` argument

```python
Transient(network).solve(dt=0.1, t_final=35.0, accuracy=1e-6)
```

Backward Euler needs very small steps to be accurate, because halving `dt` only halves the error. With `accuracy`, FullFlow takes its own steps with a higher-order method and keeps the estimated error of each step below that fraction of each value. `dt` then sets only how often results are saved and accepted-step `Sequence` functions are updated.

Without it, nothing changes. `MEASUREMENTS.md` shows why it matters: in the predator-prey example the final answer is 68% off at the example's own `dt`.

### `history="minimal"` and `store`

```python
solver.solve(
    dt=0.01, t_final=35.0, filename="runs", group="run_000012",
    history="minimal",
    store={
        "inputs": {"efficiency": EFFICIENCY},              # a State: its value when the solve ends
        "outputs": {
            "Altitude [km]": "max",                        # a word alone: the track of that name
            "Peak time [s]": (PRESSURE, "time_max"),       # any State with a word
        },
    },
)
```

- Words: `initial`, `final`, `min`, `max`, `time_min`, `time_max`, `trace`. One name keeps one value.
- Any State can be named, tracked or not. Group names are free, groups may hold groups, and a `store` with no groups is allowed. `time`, `solver`, `events`, `history`, `metadata` and `diagnostics` are taken.
- `store` with another history is an error, and so is `history="minimal"` without `store`.
- The solve returns a dictionary with the groups, `solver`, `events`, `history`, and `time` when a trace is kept. It has no `tracked`, `components` or `balances`.
- The file holds the groups, `time` when a trace is kept, and how the solve went as attributes of the run's group. Nothing else.
- Extremes are taken over the points a full history saves, so they equal those of the full trace.
- Steady solves take the same argument; each name keeps the solved value.
- A solve that fails still keeps and writes what it reached, with the error as its stop reason, and then raises as before.
- Open: whether FullFlow makes processes take turns when they save to one file.

### A Map's group

```python
Atmosphere = Map.from_hdf5("Atmosphere", network, "maps.h5", group="nominal", inputs={...})   # as before

GROUP = State("nominal")
Atmosphere = Map.from_hdf5("Atmosphere", network, "maps.h5", group=GROUP, inputs={...})
GROUP.value = "storm_17"                 # the next initialize() or solve() reads this group
```

The owner did not want to reach into the Map to change its group: the State is one of the model's own, set like any other input.

- The file is read again only when the name has changed since the last solve.
- The owner's study code holds the names and chooses among them. `restore()` puts the nominal name back, and `store` can keep the name with each run.
- A name the file does not have, or a group with other inputs or outputs, stops the solve with an error.
- Groups with the same grid sizes must not make code again.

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
| Evaluations with `accuracy` | At most twice those of SciPy's Radau for the same actual error, on the four problems of `context/benchmarks/problems/methods.py` |
| Keeping a full history | At most three times as long as a minimal one, whatever the components hold |
| `linearize()`, steady solves and `initialize()` | A tenth of the time at `f379b9f`, first calls and repeats, or a measured reason |
| Separate parts in one network | 20 copies of a model take no more than 20 times as long as one |
| The same script run again | The same numbers to the last digit, whatever the speed of the machine |

The targets come from an experiment, so they are realistic, but they are not all proven.

"First solve" changed when the owner put first solves before repeated ones. A solve now starts in Python and code is made for it when that pays, so the row is met on the first run ever and on later runs. "Repeat" in the rows above is a repeat in a study, once its code is made: for a model whose solve is short, the second solve is still in Python. `RESULTS.md` has both, under "First solve".

Two rows were written before they were measured and cannot be met as they stand. `RESULTS.md` gives the measurements. `Transient.initialize()` is bookkeeping, not arithmetic, in both versions, so it is 4 times faster and not 100. A flight with located switches takes as many trial steps as 5.0.1's method asks for, about 15 for each switch, so it takes 5.4 times the flight without them and not twice.

## How far to go

Each item in [NEXT_STEPS.md](NEXT_STEPS.md) says when it is done, and how long to try. Aim as high as you can within that, and then stop.

"As fast as possible" needs something to measure against, and that is a program written by hand in C. Write plain C versions of five models: `33predator_prey`, `18relief_valve`, `21gas_turbine`, one with a `Map`, and `vehicle.py`. Use the same equations, method, steps and tolerance, and keep them in `context/limits`. FullFlow's repeat solve should take no more than twice as long. `33predator_prey` takes 8 to 10 times as long now. This is item 23, after 6.0.0.

With `accuracy`, also compare time for the same actual error. That is where gains above 1000x are most likely, because far fewer steps are needed.

Scripts matter, not only solves. Importing, setting up, saving and printing count too.

## Justification

`context/RESULTS.md` must have a row for every example, `vehicle.py` and any private model:

| Model | 5.0.1 | Now, first | Now, repeat | Largest difference | What limits it now |
| --- | --- | --- | --- | --- | --- |

Give the limit as a measured share of the time: model arithmetic, outside code, compiling, saving, importing, or other Python. For any model under 100x, also say what was tried, what each attempt gained, and why it cannot go lower. Where outside code is the limit, show the time without it. For a private model, give ratios instead of times and do not name its parts.

## Done means

- Every item of the list for 6.0.0 in [NEXT_STEPS.md](NEXT_STEPS.md) done, with its final checks
- The minimum targets met, or a measured reason in `RESULTS.md`
- Every example runs unchanged
- A test suite exists and runs in the check workflow on Python 3.11 and 3.14
- The same tests pass with compilation unavailable
- README, the guides beside the code, `CHANGELOG.md` and the version are updated
- The owner has a short list of anything they need to decide
