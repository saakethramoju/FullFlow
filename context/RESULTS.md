# Results

Measured on one core of an Intel Xeon at 2.3 GHz with Python 3.13, llvmlite 0.50, NumPy 2.5 and SciPy 1.18. Printing is off. "5.0.1" is the released version, run on the same machine in the same hour.

- **First solve** is the first solve of a network in a new process. It starts in Python, as it ran in 5.0.1, and compiled code is made for it when that pays: before its first step for a large model, after its first steps where their times show it, or not at all for a solve that is over sooner than its code could be made. See "First solve".
- **First run ever** is that solve with nothing kept from earlier runs: whatever is compiled is read and compiled then. A model whose components or wiring changed is in this state again.
- **Later runs** is the same solve at the fourth run of the script. The folder of kept code, `fullflow_cache`, then holds the code, and a note of what the earlier runs took, by which the solve starts the faster way.
- **Repeat in a long study** is a later solve in the same process, after `Network.restore`, once the code is made and built thoroughly. A study's first repeats run on code that is made quickly; FullFlow makes faster code once, when quick code has lost a fifth of the time that takes. Both kinds of code give the same numbers to the last bit.
- **Difference** is the worst saved value of a tracked quantity, measured against the largest value of its own track.

Every number in the tables was measured. Where the text estimates something that was not built, it says so.

## Targets

| Target from `GOALS.md` | Status | Measured |
| --- | --- | --- |
| Results within 1e-6 of each track's largest value | Met against 5.0.1 with one of its errors corrected, apart from two examples at the level 5.0.1 itself moves | See "Accuracy" |
| Repeat solve, no outside code, 200 steps or more: 100x, aiming for 500x | Met for 8 of the 12 such models the compiled loop takes | In a long study: 106x to 356x for eight, 47x to 90x for four, limited by Python around a solve of one or two milliseconds. Four more are not taken by the compiled loop (0.9x to 1.8x) |
| Repeat solve of `vehicle.py`: 100x, aiming for 300x | Met in a long study | 147x |
| Repeat solve with outside code: FullFlow's share 50x, fewer outside calls | Not met | FullFlow's share is 19x to 81x faster; outside calls are between 6% fewer and 7% more than 5.0.1's |
| First solve never more than 10% or 0.2 s slower | Met, on the first run ever and on later runs | None of the 40 transient solves of the examples is over it, where 15 were when every model was compiled before its first step. A solve that is over sooner than its code could be made runs in Python, 3% to 9% slower than 5.0.1 timed in the same hour. See "First solve" |
| First solve of `vehicle.py` 1 s or less | Met | `initialize()` and `solve()` together: 3.17 s in 5.0.1, 0.78 s on the first run ever, 0.40 s on later runs |
| Repeat with `event=True`: 100x, and at most twice the time with events off | First part met | 166x to 172x on a private vehicle model. It takes 5.9 times as long as the same flight with events off |
| `Transient.initialize()` 100x, and under a tenth of the solve | Not met | 4.2x to 4.4x faster. It is 20% to 30% of the solve that follows |
| Monte Carlo sample: no compiling from the second sample on, within 10% of a plain repeat | First part met | Nothing is read or compiled again at any sample. The faster code of a study is made once, at the fourth or fifth flight of the private model. A sample takes 27% longer than a plain repeat |
| `verbose=True`, `statistics=True`: same solve time plus printing | Met | Compiled steps are used. 8% longer with a line for each step written to a file |
| Linearization exact to rounding | Unchanged | Still done by the 5.0.1 code |
| Steady solves: the same values, a first solve no slower | Met | 24 steady solves of the examples: every value the same to the last bit; first solves, timed once each, between 11% faster and 12% slower. In a long study 1.0x to 4.0x faster; see "Steady solves" |
| With `accuracy`, the actual error falls as the setting is tightened | Met on the models with a known answer | Four models, settings 1e-3 to 1e-9, with compiled steps and with the general solver's: every error is within 20 times the setting, and each is at least 5 times smaller than the one before |

## A private vehicle model

Ratios only. Each flight was compared with 5.0.1 track by track.

| Flight | Repeat speedup | First solve speedup, first run ever | First solve speedup, later runs | Worst track difference | Repeat equals first |
| --- | --- | --- | --- | --- | --- |
| a. As it is, a short flight | 103x to 105x | 3.3x to 3.5x | 4.7x | 1.6e-7 | exactly |
| b. A long flight, 8.6 times the steps | 174x to 181x | 14x | 21x | 2.6e-7 | exactly |
| c. The short flight with two of its surroundings changed | 104x to 112x | 3.9x | 5.4x | 2.3e-8 | exactly |
| d. `event=True` on its two on-off controls | 166x to 172x | 22x | 37x | 1.2e-7 | exactly |
| e. 10 Hz `sample_rate` on its two on-off controls | 114x to 118x | 9.1x to 9.3x | 13x | 2.1e-7 | exactly |
| g. As it is, to where the flight ends by itself | 151x to 153x | 9.3x | 14x | 1.3e-7 | exactly |

- Every component runs compiled. No step is handed back to Python in any of the six flights.
- "First solve" is `initialize()` and the flight together, as the script runs them. On the first run ever `initialize()` runs in Python and takes 3 times as long as in 5.0.1, which is 2% of the old flight; the flight that follows is seen to be long before its first step, and its code is made there. Later runs know from the note the first one left that the code pays, and make it in `initialize()`.
- Repeat speedups are on the faster code of a study. A study's first repeats run quick code, which takes about three times as long; the fourth or fifth flight carries the build of the faster code, once, which takes as long as about forty repeats; every later one is as in the table. Without a study the faster code is not made, and the first solve is what the two columns after it show.
- Flight a sits at the 100x mark: 103x to 105x by the fastest of eight repeats, on three runs, against 5.0.1's repeat. The machine's speed moves by a few percent between hours.
- The first solve of a model nobody has run before went from 1.3x faster than 5.0.1 to 3.3x for the shortest flight, and it is 14x to 22x for the long flight and the one with events. What is left of it is under "First solve".
- The long flight has 8.6 times the steps of the short one and takes 2.6 times as long, so the time for a step does not grow.
- Flight f, `accuracy` against a very small `dt`, is under "The `accuracy` argument" below.
- A Monte Carlo sample (restore a snapshot, set inputs, `initialize()`, `solve()`) is 81 times faster than in 5.0.1, whether the snapshot was taken before or after the first `initialize()`. No sample reads or compiles anything again: the number an input State holds is read when the code runs.
- Where the repeat of the short flight goes, from 6,500 samples of where the processor was: the model's own arithmetic 45% (compiled code 29%, the C library's math routines it calls, `pow` above all, 16%); solving the linear equations of each Newton step in LAPACK 8%; the compiled step loop 6%; other compiled entries 1%; Python 24%; comparing tables with their kept copies and copying arrays 11%; NumPy 5%. The arithmetic is not spread evenly: three quarters of a residual is a chain of steps over long arrays that depend on nearly every unknown.
- What would take flight a further is fewer or cheaper evaluations of that arithmetic. Two things were tried for it and are under "Tried without gain"; a third, a search that starts where the last one ended when `np.interp` is given an array, would take an estimated 2% and was not built.

### Why events cost what they cost

Flight d locates a switch in almost every third step. For each one, 5.0.1's method takes about 15 trial steps: one to see the switch, 5.6 on average to find its instant to a millionth of the step, and 8 short ones, in four rounds of two, to find the new slopes of the quantities that have a `.derivative`. The trial step that found the switch is now kept, where it used to be solved once more; that changed no number. With nearly five trial steps for every ordinary one, the flight does 5.4 times the work of flight a and takes 5.4 times as long. A trial step costs what an ordinary step costs.

Where the evaluations of the model go in that flight: the short steps for the slopes 41%, the first step after each switch 28%, the trial steps that locate the instant 17%, consistency solves 10%, ordinary steps 4%.

**The faster method the owner approved does not hold for this model.** The idea was to get the slopes after a switch from one linear solve. That is exact only when the rated quantities do not depend on the unknowns that the consistency solve at the switch finds, or the consistency equations do not depend on the rates. Tested at six switches of this model, both dependences are there: every one of its rated quantities moves when those unknowns move, and its consistency equations move when the rates move. For such a model the slopes come out of small implicit steps, which is what 5.0.1's method takes, and what general solvers for this kind of equation do at a start. So the method stays as it is.

What is left inside this method, as estimates of things that were measured but not built:

- *The first step after a switch builds a new iteration matrix nine times out of ten*, and those builds are a fifth of all evaluations. A kept matrix is moved to another step size by changing only the terms of the integrated States; where rates are in the equations, more terms depend on the step size, so a matrix moved from a short trial step to a long step is poor. Keeping the matrix in two parts, one that does not depend on the step size and one that does, would let it move exactly.
- *Fewer trial steps to locate the instant.* The next trial is placed by a straight line through the guard's inputs at both ends. A curve through three points would take about four trials in place of 5.6. The instants would differ within the same tolerance, so the numbers would move.
- *Starting each short step from where the last one of the same instant ended* halves their iterations, but a nearly solved point makes the solver build a new matrix a quarter of the time, and the evaluations go up by a fifth. Tried and taken out.

58% of the flight is compiled code and 42% is the Python that directs the trial steps. The largest single piece of that Python is the prediction of the switch instant, which calls each Sequence's function about 18 times for each trial step.

### Why `initialize()` is not 100 times faster

It is 4.2 times faster from a consistent network and 4.4 times from one with no history. The arithmetic in it is a hundredth of its time now. The rest is bookkeeping that 5.0.1's rules require at the start of every solve: every assumption of the compiled code is checked against the model's large tables (a quarter of it), a point to return to is saved (a fifth), values are copied in and out (a seventh), and when nothing is cached every component is evaluated once in Python to find its equations (a third of the longer case). The target of 100x was set before these were measured and cannot be met without dropping one of those checks.

## `vehicle.py`, four ways

The patterns that were slow on the private model and that `vehicle.py` lacked are now ways to run it (see the top of the file). Times are the solve after `initialize()`, 200 steps.

| Way | 5.0.1 | Now | Speedup |
| --- | --- | --- | --- |
| `python vehicle.py` | 2.92 s | 0.023 s | 127x |
| `located`: the pressure control finds each switch (`event=True`) | 53.1 s | 0.34 s | 158x |
| `sampled`: the pressure control acts at 10 Hz, 560 step solves | 14.9 s | 0.100 s | 149x |
| `study`: each sample restores, changes the wind, calls `initialize()` and `solve()` | 3.24 s a sample | 0.026 s a sample | 127x |

In the study, `initialize()` takes 0.19 s in 5.0.1 and 0.0036 s now. No sample compiles. Final heights agree with 5.0.1 to 6e-9. The times above are on the faster code of a study; the table below has the first solves.

| `initialize()` and `solve()`, first solve of the script | 5.0.1 | First run ever | Later runs |
| --- | --- | --- | --- |
| `python vehicle.py` | 3.07 s | 0.84 s (3.6x) | 0.43 s (7.1x) |
| `located` | 51.7 s | 1.67 s (31x) | 1.26 s (41x) |
| `sampled` | 14.6 s | 1.02 s (14x) | 0.61 s (24x) |

## The `accuracy` argument

Each step is worked out with 1, 2, 3 and more backward Euler substeps and the answers are combined so that their errors cancel (extrapolation). One piece of code chooses the steps and judges them. The substeps themselves are single compiled steps where the network allows it and steps of the general solver where it does not, and a run goes from one to the other between steps. So switches, samples, Sensors and algebraic equations need nothing new, and every transient example runs with `accuracy=1e-5`: 36 scripts, of which 12 stopped with an error while only compiled steps could be taken.

**Models with a known answer** (worst error of the tracked value against the exact one, over the run):

| Model | Plain steps | `1e-3` | `1e-5` | `1e-7` | `1e-9` |
| --- | --- | --- | --- | --- | --- |
| Decay, `dt=0.1` | 4.9e-2 | 3.0e-4 | 3.8e-6 | 3.9e-8 | 3.8e-10 |
| Oscillator, `dt=0.1`, 10 time units | 3.7e-1 | 3.8e-4 | 6.3e-6 | 1.3e-7 | 1.6e-9 |
| Step solves, decay | 20 | 87 | 200 | 354 | 534 |
| Step solves, oscillator | 100 | 600 | 1,000 | 1,506 | 2,100 |

**`33predator_prey`**, 60 years. The example's own plain steps (`dt=0.01`, 6,000 steps) end 69% away from the converged answer. With results kept every half year:

| Setting | Step solves | Solve time | Final values against the `1e-11` run |
| --- | --- | --- | --- |
| `accuracy=1e-5` | 3,053 | 0.038 s | 2.7e-4 |
| `accuracy=1e-7` | 4,838 | 0.057 s | 9.6e-7 |
| `accuracy=1e-9` | 8,493 | 0.092 s | 1.3e-9 |

5.0.1 takes 1.5 s for the answer that is 69% off.

**Flight f on a private vehicle model**, the short flight with its on-off controls sampled at 10 Hz, so that the controller is the same at every step size. Every track is compared with the `accuracy=1e-6` run at the times all runs keep, against the track's largest value:

| Run | Step solves, against plain `dt` | Repeat time, against plain `dt` | Median track difference | Tracks more than 1e-3 away |
| --- | --- | --- | --- | --- |
| Plain steps, `dt` | 1 | 1.0 | 2.3e-3 | 60% |
| Plain steps, `dt/16` | 10 | 2.9 | 1.8e-4 | 39% |
| Plain steps, `dt/32` | 20 | 4.7 | 4.5e-5 | 11% |
| `accuracy=1e-4` | 5.4 | 4.2 | 1.5e-6 | 5% |
| `accuracy=1e-5` | 8.0 | 5.7 | 4.4e-6 | 3% |
| `accuracy=1e-6` | 47 | 34 | the reference | |

- Plain steps approach the `accuracy` runs as `dt` falls, at the rate of a first-order method. At `dt/32` they are still 13 to 30 times further away than `accuracy=1e-4`, for more time. The reference itself is good to about 2e-6: that is how far two `accuracy=1e-6` runs with different step control are apart, so `1e-4` and `1e-5` are as close to it as can be told.
- The tracks that stay 1e-3 apart are on-off commands and what follows them closely: a decision at a sample time that falls the other way moves them by their whole range.
- At `1e-6`, a third of the stretches could not be followed that closely, and the solve says so: this model cannot be solved much more closely than `rtol`, which is 1e-8, and it has kinks that no step small enough can be taken across. Those stretches were followed to 1e-5, and to 1e-4 at worst. Six tenths of the step solves of that run go into steps that are then taken again shorter. On this model `1e-4` or `1e-5` is the setting to use.
- A repeat equals the first solve exactly at every setting.

**Where compiled steps cannot be taken.** `26engine_startup` has a start-up that compiled Newton steps cannot take at the example's `dt`. With `accuracy=1e-5` it stopped with an error. It now takes 14 s, against 1.8 s for plain steps, with two stretches that are taken as one backward Euler step. Three things brought that down from 355 s on the first working version: a step is given up as soon as its rows show it will not come within reach (the ratio between the errors of the last two rows, carried on, says where the last row would end); a step size that could not be solved is not tried again for the next eight steps; and a step that is tried again from the same point starts as the first try did, with what the step solver knew then.

**Both ways agree.** On 14 examples at `accuracy=1e-6`, compiled steps and the general solver's steps take the same number of step solves in 13, and give the same tracks to 3e-7 or better in 12. `28reaction_control`, whose on-off control locates its switches, agrees to 2.0e-6. `32stock_market` differs by 2.6e-5 and in its step solves: the two take different steps at a point where the error is at its limit, and the model magnifies that.

Not done for `accuracy`: the substeps are directed from Python. On the private model, less than half the time of a step solve is compiled code.

## Examples: transient solves

| Model | Steps | 5.0.1 first / repeat (s) | First run ever (s) | Later runs, first (s) | Repeat, early / in a long study (s) | Repeat speedup, early / long study | Largest tracked difference | Where the repeat goes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `arrays/1draining_tank` | 80 | 0.0303 / 0.0137 | 0.371 | 0.0822 | 0.0010 / 0.0008 | 14x / 16x | 3.0e-16 | other Python 97%, compiled code 3% |
| `arrays/2thermal_cells` | 50 | 0.0208 / 0.0168 | 0.413 | 0.0989 | 0.0012 / 0.0011 | 14x / 15x | 0.0e+00 | other Python 99%, compiled code 1% |
| `arrays/3vector_math` | 10 | 0.0059 / 0.0029 | 0.0424 | 0.0427 | 0.0036 / 0.0036 | 0.8x / 0.8x | 0.0e+00 |  |
| `benchmarks/vehicle` | 204 | 2.988 / 2.972 | 0.0589 | 0.0598 | 0.0575 / 0.0201 | 52x / 148x | 1.2e-07 | compiled code 76%, other Python 24% |
| `linearization/2transient` | 20 | 0.0240 / - | 0.546 | 0.165 | - / - | - |  |  |
| `testing/1test_data_anchoring` | 325 | 0.425 / 0.405 | 0.331 | 0.335 | 0.231 / 0.226 | 1.8x / 1.8x | 0.0e+00 | other Python 99%, compiled code 1% |
| `testing/2sensor_events` | 260 | 0.0624 / 0.0563 | 0.221 | 0.200 | 0.0558 / 0.0553 | 1.0x / 1.0x | 0.0e+00 | other Python 100% |
| `testing/3sequences_and_commands` | 203 | 0.119 / 0.117 | 0.550 | 0.245 | 0.0851 / 0.0840 | 1.4x / 1.4x | 3.4e-11 | other Python 99%, compiled code 1% |
| `10custom_component` | 400 | 0.0939 / 0.0866 | 0.459 | 0.101 | 0.0014 / 0.0012 | 62x / 74x | 0.0e+00 | other Python 95%, compiled code 5% |
| `12heat_transfer` | 900 | 0.521 / 0.539 | 0.425 | 0.136 | 0.0131 / 0.0115 | 41x / 47x | 0.0e+00 | outside code 48%, FullFlow around outside calls 30%, other Python 18%, compiled code 3%. Without outside code: 0.528 s before, 0.0065 s now (81x) |
| `13heat_exchanger` | 40 | 0.326 / 0.314 | 1.057 | 0.582 | 0.0341 / 0.0325 | 9.2x / 9.7x | 1.1e-09 | other Python 36%, outside code 34%, FullFlow around outside calls 28%, compiled code 3%. Without outside code: 0.426 s before, 0.0229 s now (19x) |
| `14force_steady_heat_transfer` | 200 | 0.0991 / 0.0937 | 0.440 | 0.126 | 0.0039 / 0.0036 | 24x / 26x | 0.0e+00 | other Python 46%, FullFlow around outside calls 26%, outside code 25%, compiled code 3%. Without outside code: 0.112 s before, 0.0028 s now (39x) |
| `15force_steady_fluid` | 200 | 0.102 / 0.1000 | 0.507 | 0.131 | 0.0025 / 0.0021 | 40x / 47x | 2.9e-10 | other Python 94%, compiled code 6% |
| `16piston_cylinder` | 1002 | 0.762 / 0.734 | 0.564 | 0.192 | 0.0473 / 0.0436 | 16x / 17x | 1.9e-06 | outside code 54%, FullFlow around outside calls 33%, other Python 8%, compiled code 5%. Without outside code: 0.728 s before, 0.0219 s now (33x) |
| `17balloon` | 1002 | 0.272 / 0.272 | 0.501 | 0.122 | 0.0033 / 0.0025 | 81x / 110x | 0.0e+00 | other Python 89%, compiled code 11% |
| `18relief_valve` | 2500 | 0.791 / 0.805 | 0.495 | 0.135 | 0.0061 / 0.0040 | 133x / 199x | 4.4e-08 | other Python 97%, compiled code 3% |
| `19combustion_nozzle` | 220 | 30.4 / 30.4 | 30.7 | 30.8 | 30.7 / 30.7 | 1.0x / 1.0x | 0.0e+00 | outside code 97%, other Python 2%, FullFlow around outside calls 1%. Without outside code: 1.067 s before, 0.988 s now (1.1x) |
| `1simple_pipe` | 500 | 0.180 / 0.171 | 0.413 | 0.112 | 0.0020 / 0.0017 | 87x / 101x | 0.0e+00 | other Python 90%, compiled code 7%, outside code 4% |
| `20cavitating_venturi` | 600 | 3.650 / 3.515 | 1.870 | 1.329 | 0.926 / 0.926 | 3.8x / 3.8x | 3.1e-12 | outside code 87%, FullFlow around outside calls 10%, other Python 1%, compiled code 1%. Without outside code: 3.512 s before, 0.121 s now (29x) |
| `21gas_turbine` | 1500 | 1.073 / 1.047 | 0.485 | 0.141 | 0.0054 / 0.0037 | 193x / 281x | 8.2e-12 | other Python 88%, compiled code 12% |
| `22heatsink_tca` | 100 | 1.215 / 0.884 | 1.196 | 0.662 | 0.0794 / 0.0753 | 11x / 12x | 6.0e-09 | outside code 46%, FullFlow around outside calls 30%, other Python 22%, compiled code 3%. Without outside code: 0.927 s before, 0.0470 s now (20x) |
| `23water_hammer` | 250 | 0.418 / 0.407 | 0.701 | 0.264 | 0.0372 / 0.0372 | 11x / 11x | 1.4e-02 | outside code 50%, FullFlow around outside calls 29%, other Python 18%, compiled code 3%. Without outside code: 0.434 s before, 0.0193 s now (23x) |
| `24closed_loop_control` | 360 | 0.0662 / 0.0639 | 0.391 | 0.0939 | 0.0010 / 0.0009 | 65x / 75x | 0.0e+00 | other Python 95%, compiled code 5% |
| `25sudden_valve_opening` | 202 | 0.548 / 1.167 | 0.665 | 0.224 | 0.0832 / 0.0835 | 14x / 14x | 1.8e-06 | outside code 62%, FullFlow around outside calls 25%, other Python 9%, compiled code 3%. Without outside code: 1.173 s before, 0.0310 s now (38x) |
| `26engine_startup` | 356 | 4.089 / - | 3.441 | 2.825 | 1.746 / 1.781 | no repeat in 5.0.1 | 1.1e-05 | other Python 56%, outside code 43%, compiled code 1% |
| `27pid_throttle` | 500 | 2.755 / 2.785 | 2.618 | 2.559 | 2.351 / 2.367 | 1.2x / 1.2x | 9.4e-10 | other Python 49%, FullFlow around outside calls 32%, outside code 19% |
| `28reaction_control` | 519 | 0.188 / 0.183 | 0.569 | 0.233 | 0.0928 / 0.102 | 2.0x / 1.8x | 2.2e-08 | other Python 98%, compiled code 2% |
| `29thrust_vectoring_lqr` | 120 | 0.0368 / 0.0326 | 0.0944 | 0.0906 | 0.0357 / 0.0352 | 0.9x / 0.9x | 0.0e+00 | other Python 99%, compiled code 1% |
| `2node_inertia` | 501 | 0.718 / 0.718 | 0.834 | 0.841 | 0.719 / 0.725 | 1.0x / 1.0x |  | other Python 73%, FullFlow around outside calls 18%, outside code 8%, compiled code 1% |
| `31cruise_control` | 1602 | 0.813 / 0.789 | 0.448 | 0.131 | 0.0068 / 0.0044 | 116x / 179x | 2.8e-06 | other Python 81%, compiled code 19% |
| `32stock_market` | 4002 | 1.992 / - | 0.458 | 0.158 | 0.0105 / 0.0064 | no repeat in 5.0.1 | 2.1e-17 | other Python 74%, compiled code 26% |
| `33predator_prey` | 6000 | 1.550 / 1.493 | 0.407 | 0.101 | 0.0092 / 0.0043 | 162x / 348x | 0.0e+00 | other Python 58%, compiled code 42% |
| `33predator_prey (solve 2)` | 6000 | 1.143 / 1.136 | 0.0080 | 0.0078 | 0.0075 / 0.0038 | 152x / 298x |  |  |
| `3shock_tube` | 300 | 0.161 / 0.159 | 0.438 | 0.130 | 0.0020 / 0.0018 | 80x / 88x | 6.1e-15 | other Python 84%, outside code 8%, FullFlow around outside calls 7%, compiled code 1% |
| `4copv_blowdown` | 3004 | 2.377 / 2.425 | 1.335 | 0.916 | 0.699 / 0.684 | 3.5x / 3.5x |  | outside code 83%, other Python 16%, compiled code 1%. Without outside code: 2.180 s before, 0.118 s now (19x) |
| `5component_coupling` | 50 | 0.0175 / 0.0134 | 0.408 | 0.0914 | 0.0009 / 0.0008 | 15x / 16x | 7.6e-14 | other Python 97%, compiled code 3% |
| `6bang_bang_control` | 2252 | 6.995 / - | 1.275 | 0.816 | 0.624 / 0.627 | no repeat in 5.0.1 | 1.0e+00 | FullFlow around outside calls 48%, outside code 41%, other Python 9%, compiled code 3% |
| `7pump_transient` | 600 | 0.361 / 0.349 | 0.518 | 0.136 | 0.0041 / 0.0031 | 85x / 111x | 1.1e-07 | other Python 88%, compiled code 12% |
| `8flow_mixer` | 2000 | 6.564 / 5.931 | 2.598 | 2.156 | 1.914 / 1.882 | 3.1x / 3.2x | 0.0e+00 | outside code 90%, FullFlow around outside calls 9%, other Python 1%, compiled code 1%. Without outside code: 4.565 s before, 0.196 s now (23x) |
| `9flow_splitter` | 1504 | 3.116 / 2.964 | 1.227 | 0.869 | 0.191 / 0.190 | 15x / 16x | 3.9e-09 | FullFlow around outside calls 54%, other Python 36%, outside code 8%, compiled code 2% |

`32stock_market`, `26engine_startup` and `6bang_bang_control` could not repeat a solve in 5.0.1. They can now.

### Under 100x, and why

**Python around a short solve (`10custom_component`, `24closed_loop_control`, `1simple_pipe`, `3shock_tube`, `15force_steady_fluid`, `5component_coupling`, `1draining_tank`, `2thermal_cells`).** The compiled code takes 0.03 to 0.15 ms. The rest is about 1 ms that every solve costs whatever its size: checking the compiled code's assumptions, copying values in and out, saving the starting point, and building the result. Tried: results made a column at a time (`18relief_valve` 12.1 ms to 3.7 ms, `10custom_component` 1.9 ms to 1.1 ms), operating points kept as numbers until read, step costs worked out together, more steps for each call of the compiled loop (no gain). What is left is spread over many small pieces with no single large one. `2thermal_cells` was replayed in Python a step at a time because it records a group of States; groups are now recorded as columns too, and it went from 3.7x to 16x after the table above was made.

**Outside code (`12heat_transfer`, `13heat_exchanger`, `14force_steady_heat_transfer`, `16piston_cylinder`, `20cavitating_venturi`, `22heatsink_tca`, `23water_hammer`, `25sudden_valve_opening`, `4copv_blowdown`, `8flow_mixer`, `19combustion_nozzle`).** The last column gives the time with the outside code taken out: 19x to 81x faster than 5.0.1's own share, and 1.1x for `19combustion_nozzle`, where FullFlow's share is under a second in both versions. FullFlow calls the package as often as 5.0.1 did, because every call has inputs it has not seen: 939 runs in both versions for `19combustion_nozzle`, 7,913 against 7,915 for `8flow_mixer`. Tried: a memo of the last two inputs in compiled code (calls only for new inputs), outputs read once for each call instead of once for each use (2 to 8 times fewer entries into the package), and updating the result at once without the Lookup's own keys (6.0 to 3.3 us of FullFlow's time for each call). A memo of four inputs made no fewer calls. What the packages themselves could do is in `SUGGESTIONS.md`.

**`9flow_splitter` (16x).** Its Lookups call plain Python functions that return a `SimpleNamespace`. The compiler reads functions that return numbers, but not ones that build an object, so these run in Python 41,000 times a solve. Building such objects in compiled code is the next step here and has not been done.

**Components that cannot be put in one fixed order (`27pid_throttle`, `29thrust_vectoring_lqr`).** The compiled loop needs an order of the components that holds at every step. These two change which component must run first, so every step is solved by the 5.0.1 code.

**Lookups with input priorities or fallbacks (`2node_inertia`, and part of `19combustion_nozzle`).** These choose their inputs while they run. They are evaluated in Python, and the compiled loop is not used for a network that has one.

**State math inside `evaluate_states` (`arrays/3vector_math`).** Its component adds and crosses groups of States while it is evaluated, which makes new formula States every time. The compiler does not read that, so the whole model runs in Python. It has 10 steps and takes 3.5 ms in both versions.

**Sensors and Sequences (`testing/1`, `testing/2`, `testing/3`, `28reaction_control`).** Sensor balances, a step matrix that is not square, and command changes that need Python at the accepted point each send steps to the 5.0.1 code. `28reaction_control` is 1.8x to 2.0x faster: its steps with switches run on compiled code, and its remaining time is Python directing them.

**`26engine_startup`.** The compiled loop takes its steps but one. That step does not converge with Newton, and the general solver finishes it with SciPy's least squares. Its 591 evaluations ran in Python and took 1.0 s of a 1.78 s repeat. They now run through the compiled code wherever the order of the components holds at every point: the step takes 0.2 s, the repeat 0.95 s and the first solve 2.04 s in place of 3.36 s, with the same counts of steps and evaluations and tracks that are the same to the last bit. What is left of the repeat is the property package, which six of its Lookups call at every evaluation.

## Accuracy

Six examples differ from the released 5.0.1 by more than 1e-6 in a tracked value. In four of them the cause is an error in 5.0.1: after a failed step it restores its checkpoint but keeps what its Lookups had cached for the failed step's inputs. With that corrected in 5.0.1 (caches cleared after each restore), the differences are:

| Example | Against released 5.0.1 | Against corrected 5.0.1 | 5.0.1 against itself with every number moved by 1e-13 |
| --- | --- | --- | --- |
| `16piston_cylinder` | 1.9e-6 | 0.0 | 4.8e-12 |
| `23water_hammer` | 1.4e-2 | 5.0e-12 | 1.4e-2 |
| `6bang_bang_control` | 1.0 | 3.0e-9 | 1.0 |
| `26engine_startup` | 1.1e-5 | 3.1e-7 | no repeat |
| `25sudden_valve_opening` | 1.8e-6 | 1.8e-6 | 1.3e-6 |
| `31cruise_control` | 2.8e-6 | 2.8e-6 | 1.4e-6 |

The last two are at the level where 5.0.1 changes its own answer when its inputs move in the thirteenth digit. Every other example is within 1e-6. Of the 56 scripts that track values, 34 are identical to the last bit.

## First solve

A script that is run once pays for everything on its first solve, so the first solve was worked on by itself. Three things now keep it short.

1. **A quick build first.** The first code of a model is made with next to no optimizing, and the faster code only when it will pay (see "Repeat" at the top). For this the two kinds of code must agree to the last bit, and at first they did not: an optimizer that knows a call is `pow` or `sin` may get the value another way, a sine and a cosine as one call for example. Compiled code now calls the C library's math routines, the ones Python's `math` calls, under names an optimizer does not know, and works out what known numbers give while the code is written. Every example gives the same saved values on quick code, on the faster code, and with the code replaced in the middle of a run.
2. **Nothing left behind by a build.** A build kept about 230,000 objects alive for the life of the model, through the saved errors of branches that could not be compiled, and Python's garbage collector spent a fifth of a first solve of the private model looking through what a build made. Finished programs are now taken apart as they are written. The collector's share is a twentieth.
3. **One discarded pass for a loop, not two.** A loop whose test is only known when the code runs is read once to find the names it changes, with that code thrown away. Whether those are all of them used to be confirmed by a second discarded pass; it is now seen on the pass that is kept. Loops inside loops multiplied the passes, so the step loop is read in 0.20 s in place of 0.35 s.
4. **Parsed source let go when a solve ends.** The source files a build reads were kept parsed for the life of the process: 60,000 syntax nodes for a small example, of which a model uses a twentieth. Python's garbage collector looks through every object that is kept at each of its full passes. A first transient solve of `linearization/2transient` left 102,000 objects behind (5.0.1: 3,500) and now leaves 5,100; the private model left 182,000 and now leaves 31,000, and a full pass of the collector in that process takes 28 ms in place of 63 ms. Code made later parses the files it needs again, 25 to 35 ms for an example.

| First solve | 5.0.1 | This branch before | Quick build, nothing left behind | One discarded pass | Later runs |
| --- | --- | --- | --- | --- | --- |
| `33predator_prey`, first run ever | 1.55 s | 1.02 s | 0.58 s | 0.41 s | 0.10 s |
| `21gas_turbine`, first run ever | 1.07 s | 0.96 s | 0.63 s | 0.49 s | 0.14 s |
| `10custom_component`, first run ever | 0.094 s | 1.16 s | 0.67 s | 0.46 s | 0.10 s |
| `vehicle.py`, `initialize()` and `solve()` | 3.07 s | 2.58 s | | 0.84 s | 0.43 s |
| Private model, short flight, against 5.0.1 | 1x | 1.3x faster | 2.7x | 3.1x | 4.6x |

A new model structure counts as a first run ever. Giving States other numbers does not: nothing is read into the code but the wiring, so an edited script is a later run.

**Where a first run ever goes now.** `33predator_prey`, 0.37 to 0.41 s: reading the step loop and the single step into programs 0.29 s, the other step entries 0.04 s, the model 0.02 s; of all that, LLVM takes 0.055 s and writing the programs' text 0.035 s. The solve itself takes 0.01 s. The private model: reading Python into programs 59% (the step entries 32%, the model 27%, which is read twice because the order of its components is corrected after the first reading), LLVM 14%, writing the programs' text 10%, the flight itself on quick code 9%, the garbage collector 5%.

**Why this is not 10x or 100x for every model.** A first solve is reading and compiling, which depend on how much code there is and not on how long the solve is, followed by the solve on quick code, which is 30 to 100 times faster than 5.0.1. For a solve that takes 5.0.1 a time T, with S for the reading and compiling, the speedup is T / (S + T/50) or so. S is 0.4 s for a small model, and for the private model a third of what 5.0.1 takes for its shortest flight. So a solve that 5.0.1 finishes in 0.03 s is slower the first time (0.37 s), one of 1.5 s is 3.8x faster, the long flight of the private model is 12x and its flight with located switches 21x. Ten times needs a solve that takes 5.0.1 about ten times S.

**What would lower S, and was not built.** These are estimates from the measurements above.

- *One step loop for all models.* The step loop's logic is the same for every model, yet it is read for each one, because its sizes are part of the code. With sizes read when the code runs, it would be compiled once for a computer, and a small model's first run ever would take about 0.1 s. The compiler has no arrays whose size is unknown when code is made; that is the work.
- *Writing program text without llvmlite's objects.* In a test program of 190,000 instructions, about what the private model's first solve makes, the objects take 0.42 s to make and 0.2 s to write out. A writer that keeps only text could save about a fifth of that model's first solve.
- *Keeping a whole model between runs.* Later runs still read the model, because what the code depends on is only known by reading it. A name for a model made from its wiring would let later runs skip the reading: about half of a later run's first solve.
- *The faster code built in the background.* A study waits once for its faster code. Building it on another thread while quick code runs would hide that wait. A thread still compiling when the script ends, or when a process forks, has to be waited for or it can crash the exit, so this was left out.
- *Short solves in Python first.* Solving a short first solve the old way would cost nothing to start. Its numbers would differ in the last digits from the compiled repeats that follow, and single steps on compiled pieces (35 to 50 microseconds each) do not give the loop's numbers on every model either: 8e-12 and 5e-6 apart on two examples. It is listed under "For the owner to decide".

## Steady solves

A steady solve of an example takes 0.5 ms to 0.9 s, and compiling a model takes 20 to 200 ms. So a network's first solve is always evaluated in Python, as in 5.0.1. FullFlow adds up the time Python spends on the network's rows over its solves. When that reaches what a build is expected to take, the code is made at the start of the next solve. The two solves after that are timed against the last solves in Python, and the code is kept when its solves are the faster ones. The code is kept with the network, so a loop that makes a new `SteadyState(network)` for each solve uses it too.

Every value below is the same to the last bit as 5.0.1's, at every repeat. Times are for one solve, in milliseconds.

| Model | 5.0.1 first / repeat | Now first / early repeat | Code made at solve | Kept | In a long study | Against 5.0.1's repeat |
| --- | --- | --- | --- | --- | --- | --- |
| `general/2balance_basic` | 2.27 / 0.556 | 2.38 / 0.504 | 613 | no | 0.467 | 1.2x |
| `general/3balance_multiple` | 2.74 / 1.00 | 2.88 / 0.984 | 182 | yes | 0.842 | 1.2x |
| `general/4composition_mixer` | 2.68 / 1.04 | 2.77 / 0.957 | 331 | no | 0.886 | 1.2x |
| `general/5composition_splitter` | 2.75 / 1.08 | 2.95 / 1.08 | 254 | no | 0.986 | 1.1x |
| `general/8map_manual` | 2.85 / 0.899 | 2.64 / 0.815 | 373 | yes | 0.719 | 1.2x |
| `steady_state/0function_lookup` | 3.04 / 1.48 | 3.23 / 1.35 | 170 | yes | 1.20 | 1.2x |
| `steady_state/1simple_pipe` | 4.82 / 3.74 | 4.63 / 2.19 | 135 | yes | 1.67 | 2.2x |
| `steady_state/2compressible_flow` | 323 / 327 | 345 / 326 | 2 | yes | 329 | 1.0x |
| `steady_state/3custom_component` | 14.2 / 13.1 | 14.0 / 10.8 | 20 | yes | 8.92 | 1.5x |
| `steady_state/4cavitating_venturi` | 28.0 / 24.9 | 26.4 / 24.0 | 9 | yes | 17.4 | 1.4x |
| `steady_state/5heat_exchanger` | 51.7 / 64.5 | 51.9 / 45.0 | 15 | yes | 16.1 | 4.0x |
| `steady_state/6flow_splitter` | 16.5 / 14.6 | 17.0 / 13.9 | 14 | yes | 6.12 | 2.4x |
| `steady_state/7flow_mixer` | 4.51 / 2.74 | 4.49 / 2.30 | 96 | yes | 1.86 | 1.5x |
| `steady_state/8turbopump` | 5.02 / 2.57 | 4.82 / 2.26 | 83 | yes | 1.83 | 1.4x |
| `steady_state/9equilibrium_nozzle` | 31.3 / 26.3 | 29.0 / 21.9 | 6 | yes | 9.45 | 2.8x |
| `transient/13heat_exchanger` | 56.9 / 50.1 | 53.3 / 47.0 | 16 | yes | 16.3 | 3.1x |
| `transient/19combustion_nozzle` | 892 / 887 | 872 / 937 | 2 | no | 876 | 1.0x |
| `transient/20cavitating_venturi` | 46.8 / 46.1 | 48.2 / 44.3 | 14 | yes | 31.4 | 1.5x |
| `transient/23water_hammer` | 42.1 / 11.1 | 37.4 / 6.30 | 128 | yes | 5.43 | 2.0x |
| `transient/26engine_startup` | 12.6 / 10.2 | 11.6 / 8.15 | - | not tried | 7.59 | 1.3x |
| `transient/2node_inertia` | 8.75 / 6.54 | 9.77 / 5.70 | 58 | yes | 5.08 | 1.3x |
| `transient/7pump_transient` | 5.01 / 2.80 | 4.89 / 2.41 | 119 | yes | 2.05 | 1.4x |
| `transient/8flow_mixer` | 17.4 / 15.1 | 16.3 / 13.3 | 21 | yes | 9.09 | 1.7x |
| `transient/9flow_splitter` | 18.6 / 17.0 | 17.9 / 14.3 | 22 | yes | 8.38 | 2.0x |

"Early repeat" is the second to sixth solve, in Python. It is faster than 5.0.1's repeat where the order of the components, which 5.0.1 works out again at every solve, is now kept from one solve to the next. The rows for `transient/...` are the steady solve those scripts make before their transient run. `19combustion_nozzle` spends 97% of a solve in the property package: its code was made at the second solve, found no faster, and dropped; the 876 ms is Python again, against 882 ms for 5.0.1 timed in the same hour. `26engine_startup` starts at its answer and evaluates no rows.

### Why a steady solve is not 100 times faster

The equations are a small part of a steady solve. The rest is the solver's own work in Python, which is still the 5.0.1 code. Timed with compiled rows in use, each part without the parts inside it:

| Share of a solve | `1simple_pipe` (1.7 ms) | `5heat_exchanger` (16 ms) |
| --- | --- | --- |
| Newton's steps, matrices and the polish at the end, in Python | 33% | 13% |
| Building the solver's view of the network, twice for each solve | 23% | 37% |
| Saving the operating point for a later `linearize()` | 12% | 7% |
| Evaluations Python still makes: at the start, at the answer, and to find which unknown each row reads | 11% | 13% |
| Snapshots of the States, for a solve that fails | 4% | 4% |
| Moving values into and out of the compiled code's memory | 4% | 3% |
| The rows, compiled | 3% | 6% |
| The property package the rows call | 0% | 11% |
| Results, checks, the rest | 9% | 7% |

Three models gain nothing or little from compiled rows for reasons of their own. `2compressible_flow` spends 11 ms of each evaluation inside three Lookup functions that change a set while they run, which the compiler does not read; they take the same time either way. `19combustion_nozzle` and the cavitating venturis spend most of each evaluation in the property package.

Not done: the steady Newton loop in compiled code, with the solver's view of the network kept between solves, the way a transient run works. That would remove most of the first four lines of the table, which are 70% to 80% of what is left.

Tried: timing compiled rows against Python's over the first eight evaluations. The first evaluations of a solve meet the caches of Lookups in another state than later ones, and the choice went wrong both ways (`1simple_pipe` dropped, `19combustion_nozzle` kept at 0.9x). Whole solves are timed now. Tried: making the code in the middle of a first solve that has become long. Both examples whose first solve is that long spend it in functions the compiler does not read, and their first solve got 24% slower (76 ms and 215 ms). The code is made at the start of a later solve now, and a first solve is never touched.

### Linearization

Linearization is still done by the 5.0.1 code, in Python. Each column of its matrices restores the operating point, sets one input, evaluates the network with the rates of the integrated States given as inputs, and restores again. Compiled code reads a rate as zero, as a stored value or as a difference, not as an input, so it cannot evaluate these columns yet.

| `linearize()`, all calls of the script | 5.0.1 (ms) | Now (ms) |
| --- | --- | --- |
| `linearization/1steady_state` | 6.3 | 5.2 |
| `linearization/2transient` | 63.6 | 55 to 81 |
| `linearization/3steady_state_sweep` | 18.5 | 17.4 |

Where the time inside `linearize()` goes in these three scripts, each part without the parts inside it:

| Part | `1steady_state` (6.0 ms, 1 call) | `2transient` (64 ms, 5 calls) | `3steady_state_sweep` (20 ms, 4 calls) |
| --- | --- | --- | --- |
| The components, evaluated in Python | 24% | 17% | 21% |
| Bookkeeping around each evaluation | 17% | 14% | 20% |
| Restoring the operating point | 7% | 39% | 17% |
| Setting up the operating point | 7% | 9% | 9% |
| The rest: solving, checking the rows, labels, the result | 45% | 21% | 34% |

Compiled code would replace the first line only, a sixth to a quarter of the time for models of this size. A model whose evaluation takes milliseconds in Python would gain much more, because the first line is then nearly all of it. Not done.

The five calls of `2transient` take 55 ms on the first run of the script and 81 ms on later runs. The 25 ms between them is one full pass of Python's garbage collector, which a build makes due and which falls wherever the process is at the time; on later runs that is inside the first `linearize()`. It happens once in a process.

## Whole scripts

| Script, from start to finish | 5.0.1 | First run ever | Later runs | Of which imports |
| --- | --- | --- | --- | --- |
| `33predator_prey` | 3.64 s | 1.82 s | 1.15 s | 0.55 s |
| `24closed_loop_control` | 0.76 s | 1.04 s | 0.76 s | 0.56 s |
| `10custom_component` | 0.39 s | 0.73 s | 0.37 s | 0.20 s |
| `21gas_turbine` | 4.00 s | 3.38 s | 2.96 s | 2.2 s |
| `vehicle.py` | 3.27 s | 1.06 s | 0.64 s | 0.20 s |

Imports are now most of a short script: FullFlow 0.20 s, FullPlot 0.35 s, ThermoProp 1.7 s. `33predator_prey` solves twice with a different constant, so its second solve is read again, and both solves write a full history.

## Tried without gain

- Exact derivatives for the step matrix instead of differences: the same cost as the differences on the private model.
- Grouping unknowns that share no equation: one group fewer than there are unknowns.
- Letting plain steps iterate longer on an old matrix: faster, but one track of the long flight moved by 5.7e-6. Rejected.
- A stricter rule for when Newton has converged, to undo that: slower, and it did not fix it.
- More steps for each call of the compiled loop (4,096 in place of 64): no change.
- A memo of four inputs in place of two for outside calls: no fewer calls.
- A step table of 1,024 steps in place of 64: 2% to 5%.
- LLVM's highest setting for the faster code: no faster, and a fifth longer to build.
- Keeping the inputs and outputs of each step's last two runs, so that a matrix made by differences does not run a step whose inputs did not move. Every step that was gone around was also run and compared, and the flight stayed the same to the last bit. It took 9% off a residual inside a matrix and 1% to 3% off the private model's flight, nothing that could be measured off `vehicle.py` and five examples, and a tenth more time to compile. The steps it could go around are a quarter of that model's residual; the rest depend on nearly every unknown. Taken out.
- Letting the check of a table trust the read-only copy it was compared with a moment before: the tables that are checked are not the ones that are shared, so nothing was saved. Taken out.
- Leaving the garbage collector's full pass out of the end of a build: 0.02 s off a first solve, and pauses of 0.03 to 0.07 s in the second and third repeat. Rejected.
- Building the faster code at the first repeat: a script that solves twice then pays for code it uses once (0.4 s for `33predator_prey`, the whole build for the private model). It is now made when quick code has lost a fifth of the build's time, which is the fifth flight of the private model.

## Not done

- For located switches: an iteration matrix that moves exactly between step sizes, and a curved model to place the trial steps. The faster method the owner approved turned out not to hold for the private model; see "Why events cost what they cost".
- The steady Newton loop in compiled code, and the solver's view of a steady network kept between solves: see "Why a steady solve is not 100 times faster".
- Linearization on compiled code: see "Linearization".
- Four of the five hand-written C versions. `context/limits` has `33predator_prey`: FullFlow's repeat takes 8 to 10 times as long as the C program, not twice.
- A step loop compiled once for all models, a leaner writer of program text, a whole model kept between runs, and the faster code built in the background: see "First solve".
- Objects built inside compiled code, for functions that return one.
- The old solver paths are still there. Networks the compiled loop cannot take use them.

## For the owner to decide

Decided so far: a faster method for located switches was approved, and was then found not to hold for the private model (see "Why events cost what they cost"); compiled code is kept in one folder, `fullflow_cache`, where Python is started; `accuracy` stays and is to be finished; `uv.lock` waits. The lowest `llvmlite` stays at 0.44: the tests pass on 0.44, 0.46 and 0.50, and a higher minimum would leave Intel Macs without a wheel.

Open:

1. **A short solve the first time a model is run.** It now takes 0.37 to 0.57 s for a small model, where 5.0.1 takes 0.02 to 0.3 s, because the model is compiled before it is solved. Solving short first solves the old way would remove that. The first solve's numbers would then differ from a repeat's in the last digits, about as far as this version differs from 5.0.1. Recommended: leave it as it is.
2. **The second solve of the target "repeat".** `GOALS.md` calls a repeat "a second solve in the same process". The first repeats of a model now run quick code (33x for the private model's shortest flight, 52x for `vehicle.py`), and the 100x starts when the faster code is made: at the fifth flight of the private model the first time its code is seen on a computer, and from the first solve on later runs of a study. Making the faster code before the first solve, as before, gives 100x at the second solve and adds its build time to every first solve of a new model (0.3 to 0.6 s for an example, more than the whole first solve for the private model).
