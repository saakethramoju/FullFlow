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
| `python vehicle.py` | 3.17 s | 0.78 s (4.1x) | 0.40 s (7.9x) |
| `located` | 51.7 s | 1.56 s (33x) | 1.17 s (44x) |
| `sampled` | 14.6 s | 0.95 s (15x) | 0.55 s (27x) |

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

"Code is made" says when, on the first run ever: at the start of the first solve, after its first steps, or in a later solve of a study once the solves in Python have added up to the time of a build ("in solve 4"). A script that is run again and again makes one solve each time; its runs add up in the same way, through a note kept with the compiled code, and the column "later runs" is the fourth run. The first row of `vehicle.py` times `initialize()` and `solve()` together, since later runs make the code in `initialize()`.

| Model | Steps | 5.0.1 first / repeat (s) | First solve: first run ever / later runs (s) | First solve against 5.0.1 | Code is made | Repeat in a long study (s) | Repeat against 5.0.1 | Largest tracked difference | Where the repeat goes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `arrays/1draining_tank` | 80 | 0.0174 / 0.0134 | 0.0184 / 0.0192 | 0.9x / 0.9x | in solve 18 | 0.0009 | 15x | 3.0e-16 | other Python 97%, compiled code 3% |
| `arrays/2thermal_cells` | 50 | 0.0192 / 0.0155 | 0.0214 / 0.0206 | 0.9x / 0.9x | in solve 15 | 0.0011 | 14x | 0.0e+00 | other Python 97%, compiled code 3% |
| `arrays/3vector_math` | 10 | 0.0065 / 0.0030 | 0.0069 / 0.0070 | 0.9x / 0.9x | not made | 0.0037 | 0.8x | 0.0e+00 |  |
| `benchmarks/vehicle` | 204 | 3.172 / 2.951 | 0.779 / 0.402 | 4.1x / 7.9x | at the start | 0.0201 | 147x | 1.2e-07 | compiled code 71%, other Python 29% |
| `linearization/2transient` | 20 | 0.0265 / - | 0.0282 / 0.0282 | 0.9x / 0.9x | in solve 18 | - | - |  |  |
| `testing/1test_data_anchoring` | 325 | 0.434 / 0.405 | 0.471 / 0.287 | 0.9x / 1.5x | in solve 2 | 0.233 | 1.7x | 0.0e+00 | other Python 99%, compiled code 1% |
| `testing/2sensor_events` | 260 | 0.0608 / 0.0547 | 0.0647 / 0.0646 | 0.9x / 0.9x | in solve 6 | 0.0591 | 0.9x | 0.0e+00 | other Python 100% |
| `testing/3sequences_and_commands` | 203 | 0.125 / 0.116 | 0.127 / 0.129 | 1.0x / 1.0x | in solve 3 | 0.0851 | 1.4x | 3.4e-11 | other Python 99%, compiled code 1% |
| `10custom_component` | 400 | 0.0987 / 0.0874 | 0.102 / 0.104 | 1.0x / 1.0x | in solve 4 | 0.0012 | 74x | 0.0e+00 | other Python 94%, compiled code 6% |
| `12heat_transfer` | 900 | 0.540 / 0.525 | 0.552 / 0.106 | 1.0x / 5.1x | in solve 2 | 0.0116 | 45x | 0.0e+00 | outside code 44%, FullFlow around outside calls 30%, other Python 22%, compiled code 4%. Without outside code: 0.528 s before, 0.0102 s now (52x) |
| `13heat_exchanger` | 40 | 0.314 / 0.317 | 0.322 / 0.325 | 1.0x / 1.0x | in solve 4 | 0.0339 | 9.4x | 1.1e-09 | other Python 38%, outside code 33%, FullFlow around outside calls 27%, compiled code 3%. Without outside code: 0.426 s before, 0.0267 s now (16x) |
| `14force_steady_heat_transfer` | 200 | 0.104 / 0.0964 | 0.110 / 0.109 | 0.9x / 1.0x | in solve 4 | 0.0036 | 27x | 0.0e+00 | other Python 49%, FullFlow around outside calls 24%, outside code 24%, compiled code 3%. Without outside code: 0.112 s before, 0.0038 s now (30x) |
| `15force_steady_fluid` | 200 | 0.106 / 0.0994 | 0.112 / 0.0911 | 0.9x / 1.2x | in solve 4 | 0.0021 | 47x | 2.9e-10 | other Python 94%, compiled code 6% |
| `16piston_cylinder` | 1002 | 0.784 / 0.749 | 0.409 / 0.154 | 1.9x / 5.1x | at the start | 0.0442 | 17x | 1.9e-06 | outside code 55%, FullFlow around outside calls 33%, other Python 8%, compiled code 4%. Without outside code: 0.728 s before, 0.0250 s now (29x) |
| `17balloon` | 1002 | 0.288 / 0.274 | 0.326 / 0.0864 | 0.9x / 3.3x | in solve 2 | 0.0024 | 113x | 0.0e+00 | other Python 90%, compiled code 10% |
| `18relief_valve` | 2500 | 0.973 / 0.875 | 0.291 / 0.0943 | 3.3x / 10x | at the start | 0.0040 | 220x | 4.4e-08 | other Python 90%, compiled code 10% |
| `19combustion_nozzle` | 220 | 31.8 / 32.2 | 33.4 / 33.2 | 1.0x / 1.0x | at the start | 31.3 | 1.0x | 0.0e+00 | outside code 97%, other Python 2%, FullFlow around outside calls 1%. Without outside code: 1.067 s before, 1.056 s now (1.0x) |
| `1simple_pipe` | 500 | 0.186 / 0.177 | 0.198 / 0.0890 | 0.9x / 2.1x | in solve 3 | 0.0017 | 106x | 0.0e+00 | other Python 89%, compiled code 7%, outside code 4% |
| `20cavitating_venturi` | 600 | 3.781 / 3.745 | 1.794 / 1.303 | 2.1x / 2.9x | after its first steps | 0.920 | 4.1x | 3.1e-12 | outside code 87%, FullFlow around outside calls 11%, other Python 1%, compiled code 1%. Without outside code: 3.512 s before, 0.132 s now (27x) |
| `21gas_turbine` | 1500 | 1.170 / 1.127 | 0.271 / 0.105 | 4.3x / 11x | at the start | 0.0038 | 297x | 8.2e-12 | other Python 85%, compiled code 15% |
| `22heatsink_tca` | 100 | 1.236 / 0.944 | 1.244 / 0.639 | 1.0x / 1.9x | in solve 2 | 0.0754 | 13x | 6.0e-09 | outside code 45%, FullFlow around outside calls 30%, other Python 22%, compiled code 3%. Without outside code: 0.927 s before, 0.0506 s now (18x) |
| `23water_hammer` | 250 | 0.445 / 0.438 | 0.449 / 0.227 | 1.0x / 2.0x | in solve 2 | 0.0362 | 12x | 1.4e-02 | outside code 50%, FullFlow around outside calls 30%, other Python 16%, compiled code 3%. Without outside code: 0.434 s before, 0.0207 s now (21x) |
| `24closed_loop_control` | 360 | 0.0692 / 0.0636 | 0.102 / 0.0799 | 0.7x / 0.9x | in solve 4 | 0.0009 | 70x | 0.0e+00 | other Python 96%, compiled code 4% |
| `25sudden_valve_opening` | 202 | 0.576 / 1.246 | 0.578 / 0.223 | 1.0x / 2.6x | in solve 2 | 0.0802 | 16x | 1.8e-06 | outside code 61%, FullFlow around outside calls 26%, other Python 10%, compiled code 3%. Without outside code: 1.173 s before, 0.0347 s now (34x) |
| `26engine_startup` | 356 | 4.508 / - | 2.920 / 2.000 | 1.5x / 2.3x | after its first steps | 0.929 | no repeat in 5.0.1 | 1.1e-05 | outside code 73%, other Python 22%, FullFlow around outside calls 4%, compiled code 2% |
| `27pid_throttle` | 500 | 2.843 / 2.829 | 2.597 / 2.602 | 1.1x / 1.1x | after its first steps | 2.371 | 1.2x | 9.4e-10 | other Python 48%, FullFlow around outside calls 32%, outside code 20% |
| `28reaction_control` | 485 | 0.203 / 0.188 | 0.212 / 0.212 | 1.0x / 1.0x | in solve 2 | 0.102 | 1.8x | 2.2e-08 | other Python 98%, compiled code 2% |
| `29thrust_vectoring_lqr` | 120 | 0.0382 / 0.0335 | 0.0404 / 0.0415 | 0.9x / 0.9x | in solve 9 | 0.0374 | 0.9x | 0.0e+00 | other Python 99%, compiled code 1% |
| `2node_inertia` | 501 | 0.741 / 0.707 | 0.844 / 0.835 | 0.9x / 0.9x | after its first steps | 0.744 | 1.0x |  | other Python 73%, FullFlow around outside calls 19%, outside code 8%, compiled code 1% |
| `31cruise_control` | 1602 | 0.810 / 0.817 | 0.240 / 0.0850 | 3.4x / 9.5x | at the start | 0.0043 | 190x | 2.8e-06 | other Python 79%, compiled code 21% |
| `32stock_market` | 4002 | 2.084 / - | 0.264 / 0.118 | 7.9x / 18x | at the start | 0.0063 | no repeat in 5.0.1 | 2.1e-17 | other Python 68%, compiled code 32% |
| `33predator_prey` | 6000 | 1.592 / 1.524 | 0.206 / 0.0694 | 7.7x / 23x | at the start | 0.0043 | 356x | 0.0e+00 | other Python 65%, compiled code 35% |
| `33predator_prey (solve 2)` | 6000 | 1.223 / 1.196 | 0.0054 / 0.0057 | 227x / 215x | at the start | 0.0038 | 315x |  |  |
| `3shock_tube` | 300 | 0.174 / 0.165 | 0.181 / 0.106 | 1.0x / 1.6x | in solve 3 | 0.0018 | 90x | 6.1e-15 | other Python 94%, compiled code 3%, outside code 3% |
| `4copv_blowdown` | 3004 | 2.488 / 2.464 | 1.065 / 0.877 | 2.3x / 2.8x | at the start | 0.654 | 3.8x |  | outside code 88%, other Python 7%, FullFlow around outside calls 5%, compiled code 1%. Without outside code: 2.180 s before, 0.0869 s now (25x) |
| `5component_coupling` | 50 | 0.0162 / 0.0131 | 0.0179 / 0.0193 | 0.9x / 0.8x | in solve 17 | 0.0009 | 15x | 7.6e-14 | other Python 96%, compiled code 4% |
| `6bang_bang_control` | 2252 | 7.037 / - | 1.174 / 0.838 | 6.0x / 8.4x | at the start | 0.597 | no repeat in 5.0.1 | 1.0e+00 | FullFlow around outside calls 49%, outside code 40%, other Python 9%, compiled code 3% |
| `7pump_transient` | 600 | 0.372 / 0.325 | 0.373 / 0.0937 | 1.0x / 4.0x | in solve 2 | 0.0031 | 106x | 1.1e-07 | other Python 89%, compiled code 11% |
| `8flow_mixer` | 2000 | 5.809 / 5.803 | 2.344 / 2.147 | 2.5x / 2.7x | at the start | 1.914 | 3.0x | 0.0e+00 | outside code 89%, FullFlow around outside calls 9%, other Python 1%, compiled code 1%. Without outside code: 4.565 s before, 0.212 s now (22x) |
| `9flow_splitter` | 1504 | 3.108 / 3.014 | 1.032 / 0.796 | 3.0x / 3.9x | after its first steps | 0.186 | 16x | 3.9e-09 | FullFlow around outside calls 56%, other Python 34%, outside code 8%, compiled code 2% |

`32stock_market`, `26engine_startup` and `6bang_bang_control` could not repeat a solve in 5.0.1. They can now.

Of the 40 transient solves, none is more than 10% or 0.2 s slower than 5.0.1 at its first solve, on the first run ever or later. Nineteen are at least twice as fast at their first solve on later runs, up to 23 times; the others run in Python, because the whole solve takes less time than loading compiled code. Timed against 5.0.1 in the same hour, a first solve in Python takes 3% to 9% longer than 5.0.1's: the solver's bookkeeping for compiled code is still there when no code is made. Single first solves of a few hundredths of a second scatter by a tenth or more from run to run in both versions.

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

A script that is run once pays for everything on its first solve, and the owner asked for first solves to come before repeated ones. Two things decide a first solve: whether code is made for it at all, and what making it costs.

### When code is made

Until this was changed, every model was compiled before its first step. That made a long first solve fast and a short one slow: a small example took 0.37 to 0.57 s the first time, where 5.0.1 takes 0.02 to 0.3 s, and 15 of 40 transient solves were over the allowance.

A solve now starts in Python, as it ran in 5.0.1, and code is made when that pays:

1. **Before the first step,** when the steps to come would take half as long again in Python as a build, by their evaluations alone: the shortest of the first eight evaluations, three of them for each step and one more for each unknown in 15% of the steps. This is a floor on the time in Python, so it only sends large models to compiled code. It is looked at when the solve starts and again when its start has been made consistent.
2. **After the first steps,** when the shortest of them, times the steps still to come, is twice a build's time. Two steps are enough where that is four builds' time; eight are waited for where it is close.
3. **In the middle of a solve** that has taken ten builds' time in Python whatever was forecast. A wrong forecast then costs a tenth at most.
4. **At the start of a later solve,** once the solves so far have taken as long in Python as a build. This is what a study does.
5. **At a later run of the script.** A script that is run again makes one solve each time, so a note is kept with the compiled code under a name made of the script and the kinds of its components: how long a run took in Python, how long a run took on compiled code, and the time in Python added up over the runs. Once that reaches a build's time, the next run starts on compiled code; once both ways have been timed, later runs take the faster one. Editing numbers in the script keeps the note.

A build is expected to take 0.22 s and 0.0006 s more for each State and attribute the components read or write, which fits the builds of the examples as they are now.

Only measured times are kept in the note. A first version also kept the forecast of a solve that got its code part of the way, as its time in Python. On `vehicle.py located` that forecast was 1 s, the compiled run took 1.14 s, and the third run of the script was sent back to Python, where it took 61 s. A solve is now never sent to Python on a forecast, a solve that looks twice as long as the one that was timed gets code again, and rule 3 bounds what any wrong forecast can cost.

First solve of a script, run after run (ms):

| Script | 5.0.1 | Run 1 | Run 2 | Run 3 | Run 4 | Run 5 |
| --- | --- | --- | --- | --- | --- | --- |
| `12heat_transfer` | 540 | 551 | 249 | 104 | 103 | 104 |
| `7pump_transient` | 372 | 374 | 288 | 86 | 87 | 88 |
| `17balloon` | 288 | 308 | 275 | 84 | 82 | 81 |
| `1simple_pipe` | 186 | 191 | 194 | 230 | 86 | 85 |
| `10custom_component` | 99 | 99 | 99 | 96 | 100 | 102 |
| `2node_inertia` | 741 | 827 | 814 | 819 | 815 | 822 |

`10custom_component` is over in less time than its code could be loaded, so it stays in Python. `2node_inertia` is the case the rules cannot see coming: its first steps promise a long solve, code is made, and the compiled loop then does not take this network (its Lookups choose their inputs while they run), so the build is lost at every run: a tenth of the solve, 0.08 s.

A first solve and a later solve of the same network agree to rounding when one ran in Python and the other on compiled code: identical for most examples, 4e-9 for `6bang_bang_control`, 1.8e-6 for `25sudden_valve_opening`. Two solves on the same code are identical, as before.

### What a build costs

| First solve, first run ever, code made at the start | 5.0.1 | Compiled before the first step, as it first was | Quick build, nothing left behind, one discarded pass | Now |
| --- | --- | --- | --- | --- |
| `33predator_prey` | 1.59 s | 1.02 s | 0.41 s | 0.21 s |
| `21gas_turbine` | 1.17 s | 0.96 s | 0.49 s | 0.27 s |
| `18relief_valve` | 0.97 s | - | 0.50 s | 0.29 s |
| `32stock_market` | 2.08 s | - | 0.46 s | 0.26 s |
| A private vehicle model, against 5.0.1 | 1.0x | 1.3x | 3.1x | 3.3x to 3.5x |

What was done, in order:

1. **A quick build first.** The first code of a model is made with next to no optimizing, and the faster code only when it will pay. For this the two kinds of code must agree to the last bit, and at first they did not: an optimized build replaced `sin` and `cos` of one angle by one routine that gives other last digits. Compiled code now calls the C library's routines, the ones Python's `math` calls, under names of FullFlow's own that the optimizer knows nothing about.
2. **Nothing left behind by a build.** A build kept hundreds of thousands of objects alive for the life of the model, through the saved errors of branches that could not be compiled, and Python's garbage collector spent a fifth of a first solve of the private model looking through them.
3. **Parsed source let go when a solve ends.** The source files a build reads were kept parsed for the life of the process: 60,000 syntax nodes for a small example. A first transient solve of `linearization/2transient` left 102,000 objects behind (5.0.1: 3,500) and now leaves 27,000, the functions it read. On the private model what is left behind fell to under two fifths, and a full pass of Python's garbage collector in its process takes a little over half as long.
4. **No range check for a loop's counter.** A counter that runs from 0 to the length of the array it indexes cannot be out of range. The step loop is written with such loops; its code went from 24,900 instructions to 5,000, and reading it from 0.21 s to 0.15 s.
5. **A loop read once.** The names a loop changes, and their types, decide its code. They were found by a pass through the loop whose code was thrown away. Now the names the loop's statements assign are taken, each with the type it comes in with, and the pass made for them is kept when it shows that they were the right ones: 179 of the step loop's 187 loops. Reading the step loop went from 0.15 s to 0.09 s.
6. **A function parsed from its own lines.** A function was looked up in the parsed file it lives in, and the step loop's files are thousands of lines. Its own lines are parsed now; only a lambda still needs the whole file. 0.03 s for a small model.
7. **The same code at every run.** Two places took names or States in the order of a set, which is another order in every process, so the same model became other code at each run and its kept code was never found again: the slots of steps that run in Python, and, after change 5, the names a loop carries. Both follow the order of the network or of the function now, and a test compiles one model under three hash seeds.

Where a small model's first build goes now, 0.20 s for `33predator_prey`:

| Part | Share |
| --- | --- |
| Reading the loop of plain steps | 40% |
| Reading the loop of special steps (a first step, a switch, a command) | 30% |
| LLVM: parsing the text, checking it, making machine code | 20% |
| Writing the text of the programs | 11% |
| Reading the model | 7% |
| Other small entries | 9% |

The parts add up to more than the whole, since LLVM and the text are also inside the entries. On later runs the two loops are loaded without being read, and the first solve takes 0.07 s.

### What is not done, and what it would give

- **One step loop for all models.** The two loops are the same logic for every model, and are 70% of a small model's build. They are compiled for each model because the plan of a model, 65 numbers and tables, is written into their code as constants, and because the compiler makes arrays of a size it knows while it reads. One program for all models needs the plan's numbers and tables in memory that the code reads when it runs, and arrays whose size is read then. A small model's first solve would be about 0.05 s on the first run ever. This rewrites the 1,200 lines of the step loop and the 1,700 that prepare its plan, and was not started.
- **The loop of special steps made when one is needed.** A first solve with no switch in it would save the 30% above. The loop is used at the start of every later solve, so it would be made then.
- **The private model read once.** Its first reading shows an order of the components that the trace of one evaluation missed, and it is read again in that order: a fifth of its build. The extra dependencies could be kept in the note between runs; on a first run ever nothing would change.
- **A leaner writer of program text, a whole model kept between runs, the faster code built in the background:** as before, not done. The second would let a later run skip reading the model, which is most of what is left of its first solve.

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

| Script, from start to finish | 5.0.1 | First run ever | Fourth run | Of which imports |
| --- | --- | --- | --- | --- |
| `33predator_prey` | 3.88 s | 1.41 s | 1.25 s | 0.55 s |
| `24closed_loop_control` | 0.85 s | 0.89 s | 0.83 s | 0.56 s |
| `10custom_component` | 0.40 s | 0.42 s | 0.38 s | 0.20 s |
| `21gas_turbine` | 4.32 s | 3.25 s | 3.16 s | 2.2 s |
| `vehicle.py` | 3.39 s | 1.06 s | 0.67 s | 0.20 s |

Imports are now most of a short script: FullFlow 0.20 s, FullPlot 0.35 s, ThermoProp 1.7 s. `33predator_prey` solves twice with a different constant, so its second solve is read again, and both solves write a full history. The run at which a short script's code is made, the third for `24closed_loop_control` and `10custom_component`, takes 0.1 to 0.2 s longer once.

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

- One step loop for all models, the loop of special steps made only when one is needed, the private model read once, a leaner writer of program text, a whole model kept between runs, and the faster code built in the background: see "First solve".
- For located switches: an iteration matrix that moves exactly between step sizes, and a curved model to place the trial steps. The faster method the owner approved turned out not to hold for the private model; see "Why events cost what they cost".
- The steady Newton loop in compiled code, and the solver's view of a steady network kept between solves: see "Why a steady solve is not 100 times faster".
- Linearization on compiled code: see "Linearization".
- Four of the five hand-written C versions. `context/limits` has `33predator_prey`: FullFlow's repeat takes 8 to 10 times as long as the C program, not twice.
- Objects built inside compiled code, for functions that return one.
- The old solver paths are still there, and are now also what a short first solve runs on. Networks the compiled loop cannot take use them too.
- A network with a Sensor that anchors a balance makes its code again at every solve, a fifth of its repeat (`testing/1test_data_anchoring`).

## For the owner to decide

Decided so far: a faster method for located switches was approved, and was then found not to hold for the private model (see "Why events cost what they cost"); compiled code is kept in one folder, `fullflow_cache`, where Python is started; `accuracy` stays and is finished; `uv.lock` waits. The lowest `llvmlite` stays at 0.44: the tests pass on 0.44, 0.46 and 0.50, and a higher minimum would leave Intel Macs without a wheel. First solves come before repeated ones: a solve starts in Python and code is made when it pays, which settled the two questions that were open here (a short first solve is no longer compiled, and a model's code is made when a study or the script's runs have paid for it).

What follows from that decision, for the owner to know:

1. **A first solve in Python and a later one on compiled code agree to rounding, not to the last bit.** Identical for most examples, up to 1.8e-6 of a track's largest value on one. Two solves on the same code are identical.
2. **The "repeat" of the targets is a repeat in a study.** `GOALS.md` calls a repeat "a second solve in the same process". For a model whose solve is short, the second solve is still in Python; the 100x starts when the solves have added up to a build (the fourth solve of `10custom_component`, the second of `7pump_transient`), and when the faster code of a study is made after that.
3. **The folder `fullflow_cache` now also holds a small note for each model,** in `notes/`: how long its runs took. Deleting the folder is still safe; the notes are made again.
