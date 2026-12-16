# Goals

## What the owner asked for

- Raise speed as far as it will go: 100x, 1000x, or more, while keeping accuracy.
- Stay simple, general and modular. The backend may be rewritten completely. The user side stays simple and elegant.
- Keep FullFlow's job the same: solve steady and transient systems of differential and algebraic equations, and linearize them.
- Fix today's problems and likely future ones now, so that a slow model does not force another release.
- If a large speedup is not possible somewhere, give a measured reason and show that it was attempted.
- If another package is the limit, that is fine. Show it by timing the same model without that package.

## Decisions

| Question | Decision |
| --- | --- |
| Existing models and calls | Work unchanged, with the same answers |
| `dt` in `Transient.solve` | Same meaning and same backward Euler steps as today |
| Faster route to an accurate answer | One optional argument, `accuracy`, described below. **Needs a yes in the prompt.** |
| `llvmlite` | A normal dependency where it has a wheel. Elsewhere FullFlow runs in Python. **Needs a yes in the prompt.** |
| Choosing, tuning or switching off compilation | No public setting. FullFlow decides. |
| Version | 5.0.2 |

If the prompt does not settle an item marked "needs a yes", ask before building it. Everything else can go ahead.

### The `accuracy` argument

```python
Transient(network).solve(dt=0.1, t_final=35.0, accuracy=1e-6)
```

Backward Euler needs very small steps to be accurate, because halving `dt` only halves the error. With `accuracy`, FullFlow takes its own steps with a higher-order method and keeps the estimated error of each step below that fraction of each value. `dt` then sets only how often results are saved and accepted-step `Sequence` functions are updated.

Without it, nothing changes. `MEASUREMENTS.md` shows why it matters: in the predator-prey example the final answer is 68% off at the example's own `dt`.

## Targets

Compare with 5.0.1 using `context/benchmarks/measure.py`. "Repeat" means a second solve in the same process. "Outside code" means packages FullFlow calls through `Lookup`.

| What | Target |
| --- | --- |
| Results with the default method | Every saved value within 1e-6 of its track's largest value, at the same times |
| Repeat solve, no outside code, 200 steps or more | At least 100x faster, aiming for 500x |
| Repeat solve of `vehicle.py` | At least 100x faster, aiming for 300x |
| Repeat solve with outside code | FullFlow's own share at least 50x faster, and fewer outside calls than 5.0.1 |
| First solve | Never more than 10% or 0.2 s slower than 5.0.1, whichever is larger |
| First solve of `vehicle.py`, compilation included | 1 s or less (3.7 s today) |
| Linearization | Derivatives exact to rounding, except through outside code |
| With `accuracy` | The actual error falls as the setting is tightened, on every model with a known answer |

The targets come from an experiment, so they are realistic, but they are not all proven. If one is missed, record in `context/RESULTS.md` what was tried, where the remaining time goes, and why it cannot go lower.

## Done means

- All targets met or explained in `context/RESULTS.md`
- Every example runs unchanged
- A test suite exists and runs in the check workflow on Python 3.11 and 3.14
- The same tests pass with compilation unavailable
- README, the guides beside the code, `CHANGELOG.md` and the version are updated
- The owner has a short list of anything they need to decide
