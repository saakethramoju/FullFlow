# Working on FullFlow 5.0.2

FullFlow builds networks of components that share states, then solves them steady or in time and linearizes them. This branch, `performance`, rebuilds the backend to run as fast as physically possible with the same answers. 100x to 1000x is the least to aim for, not the point to stop at. The way people write models stays the same.

Read every file in `context/` before changing code. Start with [the handoff](context/HANDOFF.md), then read [the measurements so far](context/RESULTS.md) and these notes.

1. [context/GOALS.md](context/GOALS.md): what the owner wants, what needs their approval, and when the work is done
2. [context/CURRENT_ENGINE.md](context/CURRENT_ENGINE.md): how 5.0.1 runs a model and where the time goes
3. [context/MEASUREMENTS.md](context/MEASUREMENTS.md): baselines and what a working experiment achieved
4. [context/DESIGN.md](context/DESIGN.md): the recommended design and the order to build it
5. [context/RISKS.md](context/RISKS.md): mistakes to avoid and future problems to solve now
6. [context/CHECKS.md](context/CHECKS.md): how to prove speed and accuracy

`context/prototype` holds the experiment. It is proof that the idea works, not code to build on.

## Rules

- Work only on `performance`. Never commit to, merge into, or push `main`. Do not open a pull request, tag, or publish a release.
- Ask the owner before changing anything a model author can see: a class, argument, method, default, result layout, or error that code may catch. The decisions already made are in `GOALS.md`.
- The backend must not know about physical components. It may treat `Sensor`, `Sequence`, `Lookup` and `Map` specially, and nothing else. A component a user writes today must get the same speed as a built-in one.
- Any model that works in 5.0.1 must still work. Code the new engine cannot handle runs in Python, gives the same answer, and is named in the solver statistics.
- Never trade accuracy for speed without saying so. No looser tolerances, skipped checks, or fewer saved points.
- Do not write about tools, assistants, commits, or releases in code, comments, docstrings, or user documentation. The changelog is the one place that names a version.
- Keep the current comment style: a short docstring, and a comment only where the reason is not obvious.
- User documentation is for engineers, not numerical analysts. Use short sentences, common words and an example.
- FullFlow is public. If a private model is in the environment, use it for testing only. Never put its name, code, data or results in this repository. Call it "a private vehicle model" and give only speedups and relative differences.
- Report what you measured, including what did not work. Never state a speed or accuracy figure you did not run.

## Commands

```bash
~/work/bin/python -m pytest                                        # tests
~/reference/bin/python context/benchmarks/measure.py reference.npz  # 5.0.1 results
~/work/bin/python context/benchmarks/measure.py new.npz             # this checkout
~/work/bin/python context/benchmarks/measure.py --compare reference.npz new.npz
~/work/bin/python context/benchmarks/measure.py --scripts             # whole scripts, start to finish
```

`~/work` runs this checkout and `~/reference` runs FullFlow 5.0.1. If they are missing, `CHECKS.md` shows how to make them.

## Where things are

- `src/fullflow/System`: `State`, `StateArray`, `Component`, `Balance`, `Network`, and the built-in components
- `src/fullflow/Engine`: evaluation order, dependency tracing, Newton, Jacobians
- `src/fullflow/Solvers`: steady, transient and linearization front ends, rates, events, history
- `src/fullflow/Exports`: HDF5
- `examples`: every one must still run unchanged
- `tests`: known answers, compiler, transient steps, repeats and examples

`AGENTS.md`, `CLAUDE.md` and `context/` are working notes for this branch. They must not reach `main`.
