# Working on FullFlow 6.0.0

FullFlow builds networks of components that share states, then solves them steady or in time and linearizes them. This branch, `performance`, rebuilds the backend to run as fast as physically possible with the same answers. 100x to 1000x is the least to aim for, not the point to stop at. The way people write models stays the same.

**Start here:**

1. [context/NEXT_STEPS.md](context/NEXT_STEPS.md): the list, its order, and how to work on one item
2. [context/TODO.md](context/TODO.md): the part for your item
3. [context/PROGRESS.md](context/PROGRESS.md): what was done from the list, and what is open

"Do the next item" means the first item in the list that is not marked done. Do that one, and stop when it is done. Items that the table puts in one session go together.

**The folder that this repository is in may have a `CLAUDE.md` of its own.** Read it first. It says which other projects are there for testing, which of their branches to use, and where the wheels are. You have access to all of it. What it says stays out of this repository.

**This computer has no internet.** Look among the owner's wheels first. If you still need a wheel or anything else from the internet, stop and ask the owner for it. `NEXT_STEPS.md` says how. Do not fetch or push.

**Look up when you need it.** These are long, so search them and do not read them through:

- [context/GOALS.md](context/GOALS.md): what the owner wants, the decisions made, and the targets
- [context/CHECKS.md](context/CHECKS.md): how to prove speed and accuracy, and how to set up the environments
- [context/RISKS.md](context/RISKS.md): mistakes to avoid
- [context/RESULTS.md](context/RESULTS.md): everything that was measured, and what was tried without gain. Search it before you try an idea for speed
- [context/HISTORY.md](context/HISTORY.md): how the present code came to be
- [context/DESIGN.md](context/DESIGN.md), [context/CURRENT_ENGINE.md](context/CURRENT_ENGINE.md), [context/MEASUREMENTS.md](context/MEASUREMENTS.md): where the work started

`context/prototype` holds the first experiment. It is not code to build on.

## Rules

- Work only on `performance`. Never commit to, merge into, or push `main`. Do not open a pull request, tag, or publish a release.
- Ask the owner before changing anything a model author can see: a class, argument, method, default, result layout, or error that code may catch. The decisions already made are in `GOALS.md`, and everything in `TODO.md` is approved in the form it shows.
- The backend must not know about physical components. It may treat `Sensor`, `Sequence`, `Lookup` and `Map` specially, and nothing else. A component a user writes today must get the same speed as a built-in one. Only those four may have names that begin with an underscore: every other component is written as a user would write it.
- Any model that works in 5.0.1 must still work. The only exceptions are the ones under "The Version" in `TODO.md`. Code the new engine cannot handle runs in Python, gives the same answer, and is named in the solver statistics.
- Never trade accuracy for speed without saying so. No looser tolerances, skipped checks, or fewer saved points.
- Do not write about tools, assistants, commits, or releases in code, comments, docstrings, or user documentation. The changelog is the one place that names a version.
- Keep the current comment style: a short docstring, and a comment only where the reason is not obvious.
- User documentation is for engineers, not numerical analysts. Use short sentences, common words and an example.
- FullFlow is public. If private models are in the environment, use them for testing only. Never put their names, code, data or results in this repository. Call one "a private vehicle model" or "a private engine model", and give only speedups and relative differences.
- Report what you measured, including what did not work. Never state a speed or accuracy figure you did not run.

## Commands

```bash
~/work/bin/python -m pytest tests -m "not slow" -q                 # quick tests, about a minute: for every change
~/work/bin/python -m pytest                                        # all tests: once, at the end of a core item
~/reference/bin/python context/benchmarks/measure.py reference.npz  # 5.0.1 results
~/work/bin/python context/benchmarks/measure.py new.npz             # this checkout
~/work/bin/python context/benchmarks/measure.py --compare reference.npz new.npz
~/work/bin/python context/benchmarks/measure.py --scripts             # whole scripts, start to finish
~/work/bin/python -c "from fullflow.Engine.compiler import kernel; kernel.write()"   # after a change to stepping.py or Engine/compiler
```

`~/work` runs this checkout and `~/reference` runs FullFlow 5.0.1. If they are missing, use the Python that is here and run 5.0.1 from `main`, as `CHECKS.md` shows.

## Where things are

- `src/fullflow/System`: `State`, `StateArray`, `Component`, `Balance`, `Network`, and the built-in components
- `src/fullflow/Engine`: evaluation order, dependency tracing, Newton, Jacobians
- `src/fullflow/Solvers`: steady, transient and linearization front ends, rates, events, history
- `src/fullflow/Exports`: HDF5
- `examples`: every one must still run unchanged
- `tests`: quick tests, and slow ones that are marked `slow`

`AGENTS.md`, `CLAUDE.md`, `.claude/` and `context/` are for work on this branch. They must not reach `main`.
