# Checks

This is everything that is worth checking. For one item, check what it touches. All of it is for the final checks in [NEXT_STEPS.md](NEXT_STEPS.md).

## Environments

```bash
uv venv --python 3.13 ~/reference
uv pip install --python ~/reference/bin/python "fullflow[examples]==5.0.1"

uv venv --python 3.13 ~/work
uv pip install --python ~/work/bin/python numpy scipy rich h5py "fullplot>=2.0.0" "thermoprop>=2.0.0" matplotlib llvmlite pytest
uv pip install --python ~/work/bin/python --no-deps -e .
```

The experiment in `context/prototype` also needs a C compiler. FullFlow itself must not.

### Without Internet

Use the Python environment that is already there for both versions. FullFlow 5.0.1 is the `main` branch, so a second folder of the same repository gives it:

```bash
git worktree add --detach ../fullflow-5.0.1 main                       # origin/main if there is no local main

PYTHONPATH=../fullflow-5.0.1/src python -c "import fullflow; print(fullflow.__version__, fullflow.__file__)"      # 5.0.1
PYTHONPATH=src python -c "import fullflow; print(fullflow.__version__, fullflow.__file__)"                        # this checkout
```

Write the same `PYTHONPATH` in front of any command below, in place of `~/reference/bin/python` or `~/work/bin/python`. Look at the path that is printed before you trust a comparison. Leave `main` and that folder as they are.

## Compare with 5.0.1

```bash
~/reference/bin/python context/benchmarks/measure.py reference.npz      # about 10 minutes
~/work/bin/python context/benchmarks/measure.py new.npz
~/work/bin/python context/benchmarks/measure.py --compare reference.npz new.npz
```

Name scripts after the output file to run only those. The comparison prints the speed ratio of each solve and the largest difference in any saved number. Summary entries such as `time_max` can jump when a track has two nearly equal peaks, so look at the track itself before calling that a failure.

`measure.py --scripts` times whole scripts from start to finish, including imports, saving and printing.

A first solve depends on what is kept from earlier runs, and FullFlow decides by itself when code is made, so measure in new processes:

```bash
find . -name fullflow_cache -type d -prune -exec rm -rf {} +                     # nothing kept: a first run ever
~/work/bin/python context/benchmarks/measure.py first.npz
~/work/bin/python context/benchmarks/measure.py second.npz                       # the runs of a script add up
~/work/bin/python context/benchmarks/measure.py third.npz
~/work/bin/python context/benchmarks/measure.py later.npz                        # settled: the fourth run
MEASURE_THOROUGH=1 ~/work/bin/python context/benchmarks/measure.py study.npz     # repeats on the faster code of a long study
```

`MEASURE_THOROUGH=1` makes the faster code before the first solve, which is what a long study ends up on. Left to itself a solve starts in Python and gets its code when that pays, so `first.npz` and `later.npz` hold what a user sees, and their solves may have run in Python, on compiled code, or first one and then the other. Solves on the same code must save the same values to the last bit; a solve in Python and one on compiled code must agree to rounding. `repeat` is the fastest of three more solves; `second` is the first of them. Each record also says whether its solve ended on compiled code.

Do not remove ignored files from `examples/` between these runs with `git clean -X`: it also removes the folders of kept code.

The tests make code at the first solve of every network (`runtime.EAGER`, set in `tests/conftest.py`), so that they test compiled code on models of a few steps. `tests/test_worth.py` and the "close" mode of `tests/repeat_check.py` run as FullFlow runs by itself.

Three examples cannot repeat a solve in 5.0.1, and a fourth repeats it differently (see `RISKS.md`). They show `REPEAT FAILED` or no repeat ratio.

## Private models

The `CLAUDE.md` in the folder that this repository is in says which ones there are, and what each is good for: steady solves, transients with property packages, or flights. If any is in the environment, work on a scratch copy and leave its repository unchanged. Test it as it is, without rewriting it to suit FullFlow.

Use the branch that file or the prompt names, and check it is the one checked out, because a clone may start on another. Fetch it, note the commit, and stay on that commit for every comparison. If newer commits have arrived by the end, test the newest one too, against 5.0.1 results from that same commit.

A model that needs 6.0.0 cannot run on 5.0.1. Compare it with the commit before the change.

Compare every track with 5.0.1 for the plain run, a long run, and the variations the prompt lists. Keep its name, code, data and results out of this repository. If it shows a slow pattern that `vehicle.py` lacks, add a made-up version there.

## After a Change to the Step Code or the Compiler

The step loop is one program for every model, kept with the package as it was read: `src/fullflow/Solvers/transient/stepping.code`. It is used only while `stepping.py` and the files of `Engine/compiler` are the ones it was read from. After a change to any of them, write it out again, and commit it with the change:

```bash
~/work/bin/python -c "from fullflow.Engine.compiler import kernel; kernel.write()"
```

`tests/test_kernel.py` fails until that is done. Without it nothing is wrong, but every first solve reads the step code, a tenth of a second, and timings are of no use.

## What to test

**Accuracy**

- Models with a known answer: exponential decay, an oscillator, a draining tank, two coupled tanks, a stiff pair, and one with a stored state different from its variable
- Error against `dt` falls at the method's rate
- Conserved mass, energy and momentum stay conserved
- Compiled and Python evaluations agree at random valid points, for every built-in component
- Derivatives agree with differences, and linearization with a hand-worked case

**Unusual models**

- Components that branch on data, loop until converged, return early, or raise an error
- Inputs that are unassigned, `None`, text, dictionaries, lists, or other components
- Values stored on `self`, module constants changed between solves, lambdas, nested functions, functions without source
- Printing, random numbers and lists that grow inside `evaluate_states`
- Array states, derived array states, grouped equations, tables of 100,000 values
- Real loops, false loops, and more equations than unknowns
- Bounds, invalid trial points, and steps that fail and are retried

**Running**

- Two networks in turn, two solvers on one network, nested solves, separate processes
- Snapshot, restore and repeat gives exactly the first result
- A study in several worker processes gives the numbers of the same runs taken one after another in one process, to the last digit, and does so again when the study is run again
- A switch located a moment before a kept time, from half to six times the feedback time of the model's rates (`tests/test_short_steps.py`), and a study of the private model with located switches: every run completes, and no kept point is far from the points around it
- Quick code, the faster code of a study, and code replaced in the middle of a run give exactly the same result
- A script that solves two or three times does not pay for the faster code, and a study gets it
- Switches at a step boundary, several at once, and fast sampling
- A value that is integrated and that a first guess puts far from what was stored: from zero, across zero, with a change that turns about between the guess and the solution, and inside the first look ahead for the rates (`tests/test_jumps.py`). Each against the answer by hand, with the steps that were asked for, and with every model that solved before giving the numbers it gave to the last digit
- `initialize()` called 0, 1 and 2 times before a solve, where a stored quantity holds a rate, where the start is not consistent, and where a `Sequence` of each kind acts on a rate at the start: the same start every time
- History modes `full`, `tracked` and `minimal`; every word of `store` against the full history of the same solve, in Python and on compiled steps; a failed solve; steady solves
- A Map whose group changes between solves: same numbers as a map made for that group, and no code made again
- A plain number, a table and a kept tuple of tables of a component, changed before each solve: the numbers Python gives, code made once more at the first change and never again, and not at all at a later run of the script (`tests/test_changing.py`)
- Code that exists for a model is given again when it is asked for, also where the order of its components was kept from an earlier run
- After a change to what compiled code assumes, someone who did not write it tries to break it, once for each item of the list: models that change values in odd places (a helper object, a class, a module, a tuple, a Sensor line), in odd ways (in place, another array, another kind of number, a shorter tuple) and at odd moments (a branch only Python takes, code of a component's own between steps, between `initialize()` and `solve()`), each against the same run in Python, with the times code is made counted. Every case found becomes a test in `tests/test_changing.py`, `tests/test_objects.py`, `tests/test_source.py` or `tests/test_strict.py`. Six such rounds found seventy cases; the fifth looked at ordinary use: names and objects in States, studies that change options, notebooks and edited files, `linearize()` between solves; the sixth at what the fifth had added: objects whose numbers are read as the code runs, whole numbers, lists that are counted or repeated, and what a restore puts back
- No compiler, no writable cache, damaged cache, a cache folder deleted between runs
- The oldest and the newest `llvmlite` that `pyproject.toml` allows
- Every dependency line of `pyproject.toml` is one an installer can read (`tests/test_project_file.py`); the sandbox installs its packages by hand, so nothing else there reads these lines
- Memory stays level over a million steps with a minimal history that keeps no trace
- The quick tests on Windows and on an Apple silicon Mac as well as on Linux: paths, rounding in NumPy and file locks differ there
- The quick tests with a clock that runs at a random rate, between a hundredth and a hundred times the real one: no test may pass or fail by how fast the machine is

**Speed**

- Everything measured again on Python 3.14, 5.0.1 included
- Tables above 16 MB: the check of a table at the start of a solve must not grow with its size
- A Map with three or more inputs evaluated in Python

- Each target in `GOALS.md`
- The first solve of a model that was never run, of the same script run again, and of a script whose State values were edited; nothing may be compiled in the last two
- Time against size for 10, 100, 1000 and 5000 unknowns
- Time per step constant from the start to the end of a long run
- A model with `event=True` Sequences against the same model with the events off
- `initialize()` on its own, and a loop of restore, new inputs, `initialize()` and `solve()`, with no compilation after the first pass
- The same solve quiet, with `statistics=True`, and with `verbose=True`
- For each example with outside code, the time with that code and the time without it. To take it out, record its inputs and outputs in one run and replay them in the next.

Time one thing at a time on a quiet machine, and report the median of at least three runs.
