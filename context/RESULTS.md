# Results

Measured on one core of an Intel Xeon at 2.3 GHz with llvmlite 0.50, NumPy 2.5 and SciPy 1.18. Printing is off. "5.0.1" is the released version, run on the same machine in the same hour.

The private model was measured on Python 3.14, the version FullFlow is developed on, in two sessions; the second was after the last change to the solvers. The table of the examples was measured on Python 3.14 before the change described in "What a study changes between solves". After that change every example was run again, on a first run ever and through four later runs: every saved value was the same to the last bit, and the times were within the spread between runs, with the one exception named under "When code is made". "Maps", "A minimal history" and the small model of "What a study changes between solves" were measured on Python 3.13. The other sections were measured on Python 3.13 before those changes and were not measured again; where one of their numbers is quoted next to a newer one, the text says which it is.

- **First solve** is the first solve of a network in a new process. It starts in Python, as it ran in 5.0.1, and compiled code is made for it when that pays: before its first step for a large model, after its first steps where their times show it, or not at all for a solve that is over sooner than its code could be made. See "First solve".
- **First run ever** is that solve with nothing kept from earlier runs: whatever is compiled is read and compiled then. A model whose components or wiring changed is in this state again.
- **Later runs** is the same solve at the fourth run of the script. The folder of kept code, `fullflow_cache`, then holds the code, and a note of what the earlier runs took, by which the solve starts the faster way.
- **Repeat in a long study** is a later solve in the same process, after `Network.restore`, once the code is made and built thoroughly. A study's first repeats run on the code that is made first; FullFlow makes the faster code of each part beside the solves, once that part has lost a tenth of the time its faster code takes to make. Every kind of code gives the same numbers to the last bit.
- **Difference** is the worst saved value of a tracked quantity, measured against the largest value of its own track.

Every number in the tables was measured. Where the text estimates something that was not built, it says so.

## Targets

| Target from `GOALS.md` | Status | Measured |
| --- | --- | --- |
| Results within 1e-6 of each track's largest value | Met against 5.0.1 with one of its errors corrected, apart from two examples at the level 5.0.1 itself moves | See "Accuracy" |
| Repeat solve, no outside code, 200 steps or more: 100x, aiming for 500x | Met for 8 of the 12 such models the compiled loop takes | In a long study: 100x to 354x for eight, 47x to 91x for four, limited by Python around a solve of one or two milliseconds. Four more are not taken by the compiled loop (0.9x to 1.9x) |
| Repeat solve of `vehicle.py`: 100x, aiming for 300x | Met in a long study | 146x |
| Repeat solve with outside code: FullFlow's share 50x, fewer outside calls | Not met | FullFlow's share is 19x to 81x faster; outside calls are between 6% fewer and 7% more than 5.0.1's |
| First solve never more than 10% or 0.2 s slower | Met, on the first run ever and on later runs | None of the 39 transient solves of the examples that 5.0.1 can run is over it, where 15 were when every model was compiled before its first step. A solve that is over sooner than its code could be made runs in Python, 3% to 9% slower than 5.0.1 timed in the same hour. See "First solve" |
| First solve of `vehicle.py` 1 s or less | Met | `initialize()` and `solve()` together: 3.17 s in 5.0.1, 0.78 s on the first run ever, 0.40 s on later runs |
| Repeat with `event=True`: 100x, and at most twice the time with events off | First part met | 178x to 201x on a private vehicle model, in two sessions. It takes 5.4 to 5.6 times as long as the same flight with events off |
| `Transient.initialize()` 100x, and under a tenth of the solve | Not met | 4.2x faster. It is a sixth of the solve that follows |
| Monte Carlo sample: no compiling from the second sample on, within 10% of a plain repeat | First part met | Nothing is read or compiled again at any sample. The faster code of a study is made once, at the fourth or fifth flight of the private model. A sample that calls `initialize()` takes 22% longer than a plain repeat; one that restores, sets its inputs and solves takes 5% longer |
| `verbose=True`, `statistics=True`: same solve time plus printing | Met | Compiled steps are used. 8% longer with a line for each step written to a file |
| Linearization exact to rounding | Unchanged | Still done by the 5.0.1 code |
| Steady solves: the same values, a first solve no slower | Met | 24 steady solves of the examples: every value the same to the last bit; first solves, timed once each, between 11% faster and 12% slower. In a long study 1.0x to 4.0x faster; see "Steady solves" |
| With `accuracy`, the actual error falls as the setting is tightened | Met on the models with a known answer | Four models, settings 1e-3 to 1e-9, with compiled steps and with the general solver's: every error is within 20 times the setting, and each is at least 5 times smaller than the one before |

## A private vehicle model

Ratios only. Each flight was compared with 5.0.1 track by track.

| Flight | Repeat speedup | First solve speedup, first run ever | First solve speedup, later runs | Worst track difference | Repeat equals first |
| --- | --- | --- | --- | --- | --- |
| a. As it is, a short flight | 106x to 109x | 3.9x | 6.2x to 6.3x | 1.7e-7 | exactly |
| b. A long flight, 8.6 times the steps | 182x to 189x | 15x | 21x | 2.6e-7 | exactly |
| c. The short flight with two of its surroundings changed | 104x to 110x | not timed | 5.9x, before the last change | 2.2e-8 | exactly |
| d. `event=True` on its two on-off controls | 178x to 201x | 24x | 33x | 1.3e-7 | exactly |
| e. 10 Hz `sample_rate` on its two on-off controls | 111x to 116x | 9.9x | 14x | 2.0e-7 | exactly |
| g. As it is, to where the flight ends by itself | 165x to 166x | 11x | 16x | 1.3e-7 | exactly |

- Every component runs compiled. No step is handed back to Python in any of the six flights.
- "First solve" is `initialize()` and the flight together, as the script runs them. On the first run ever `initialize()` runs in Python and takes 3 times as long as in 5.0.1, which is 2% of the old flight; the flight that follows is seen to be long before its first step, and its code is made there. Later runs know from the note the first one left that the code pays, and make it in `initialize()`.
- Repeat speedups are on the faster code of a study. A study's first repeats run on the code that is made first, which takes a fifth to four tenths longer, while the faster code is made beside them; see "First builds by where the time goes". A script that solves once makes no faster code, and its first solve is what the two columns after it show.
- Each repeat speedup is the fastest of eight repeats against 5.0.1's repeat in the same hour. The flights were timed in two sessions, the second after the last change to the solvers, and the table gives both. The repeat times of the new code were the same in both to 2%; 5.0.1's own times moved by 3% to 6%, and by 12% for the flight with events, which is where the ranges come from.
- A flight with a minimal history that keeps two inputs, two largest values and one whole trace gives exactly the numbers of a tracked one and takes 7% less time. Writing the run to the file adds 6%.
- The model's `Map` tables are no longer compared with kept copies when a solve starts. That took flight a from 103x–105x to 109x–113x and flight d from 166x–172x to 184x; the search for a switch on compiled code took flight d on to 196x–201x. Flight d's tracks were the same to the last bit before and after that search was compiled.
- The model is read once at later runs, not twice: FullFlow keeps the order it found for the components. Later runs of the short flight's first solve went from 4.7x to 5.6x–5.7x. What accepting a step does, which is histories, commands, Sensor conditions and every tracked value, was read twice, once for the compiled loop and once for the steps Python directs. It is read once now, and the loop calls the same three functions: 6.2x–6.3x on later runs, 3.9x on the first run ever, with every saved number of three flights the same to the last bit before and after.
- The first solve of a model nobody has run before went from 1.3x faster than 5.0.1 to 3.9x for the shortest flight, and it is 15x to 24x for the long flight and the one with events. What is left of it is under "First solve".
- The long flight has 8.6 times the steps of the short one and takes 2.6 times as long, so the time for a step does not grow.
- Flight f, `accuracy` against a very small `dt`, is under "The `accuracy` argument" below.
- A Monte Carlo sample (restore a snapshot, set inputs, `initialize()`, `solve()`) is about 100 times faster than in 5.0.1, whether the snapshot was taken before or after the first `initialize()`. No sample reads or compiles anything again: the number an input State holds is read when the code runs.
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
| `arrays/1draining_tank` | 80 | 0.0218 / 0.0154 | 0.0209 / 0.0202 | 1.0x / 1.1x | in solve 16 | 0.0009 | 16x | 3.0e-16 | other Python 97%, compiled code 3% |
| `arrays/2thermal_cells` | 50 | 0.0227 / 0.0161 | 0.0224 / 0.0220 | 1.0x / 1.0x | in solve 15 | 0.0012 | 13x | 0.0e+00 | other Python 97%, compiled code 3% |
| `benchmarks/vehicle` | 204 | 2.924 / 2.905 | 0.597 / 0.0579 | 4.9x / 51x | at the start | 0.0199 | 146x | 1.2e-07 | compiled code 71%, other Python 29% |
| `linearization/2transient` | 20 | 0.0278 / - | 0.0273 / 0.0265 | 1.0x / 1.0x | in solve 18 | - | - |  |  |
| `testing/1test_data_anchoring` | 325 | 0.434 / 0.399 | 0.442 / 0.300 | 1.0x / 1.4x | in solve 2 | 0.252 | 1.6x | 0.0e+00 | other Python 99%, compiled code 1% |
| `testing/2sensor_events` | 260 | 0.0641 / 0.0562 | 0.0648 / 0.0657 | 1.0x / 1.0x | in solve 7 | 0.0596 | 0.9x | 0.0e+00 | other Python 100% |
| `testing/3sequences_and_commands` | 203 | 0.124 / 0.111 | 0.129 / 0.125 | 1.0x / 1.0x | in solve 3 | 0.0928 | 1.2x | 3.4e-11 | other Python 99%, compiled code 1% |
| `10custom_component` | 400 | 0.0997 / 0.0911 | 0.107 / 0.100 | 0.9x / 1.0x | in solve 4 | 0.0013 | 72x | 0.0e+00 | other Python 94%, compiled code 6% |
| `12heat_transfer` | 900 | 0.492 / 0.493 | 0.499 / 0.105 | 1.0x / 4.7x | in solve 2 | 0.0110 | 45x | 0.0e+00 | outside code 44%, FullFlow around outside calls 30%, other Python 22%, compiled code 4%. Without outside code: 0.528 s before, 0.0102 s now (52x) |
| `13heat_exchanger` | 40 | 0.301 / 0.302 | 0.300 / 0.310 | 1.0x / 1.0x | in solve 4 | 0.0327 | 9.2x | 1.1e-09 | other Python 38%, outside code 33%, FullFlow around outside calls 27%, compiled code 3%. Without outside code: 0.426 s before, 0.0267 s now (16x) |
| `14force_steady_heat_transfer` | 200 | 0.100 / 0.0929 | 0.102 / 0.106 | 1.0x / 0.9x | in solve 5 | 0.0039 | 24x | 0.0e+00 | other Python 49%, FullFlow around outside calls 24%, outside code 24%, compiled code 3%. Without outside code: 0.112 s before, 0.0038 s now (30x) |
| `15force_steady_fluid` | 200 | 0.103 / 0.0948 | 0.105 / 0.0944 | 1.0x / 1.1x | in solve 5 | 0.0020 | 47x | 2.9e-10 | other Python 94%, compiled code 6% |
| `16piston_cylinder` | 1002 | 0.793 / 0.754 | 0.374 / 0.165 | 2.1x / 4.8x | at the start | 0.0417 | 18x | 1.9e-06 | outside code 55%, FullFlow around outside calls 33%, other Python 8%, compiled code 4%. Without outside code: 0.728 s before, 0.0250 s now (29x) |
| `17balloon` | 1002 | 0.292 / 0.262 | 0.301 / 0.0895 | 1.0x / 3.3x | in solve 2 | 0.0025 | 105x | 0.0e+00 | other Python 90%, compiled code 10% |
| `18relief_valve` | 2500 | 0.828 / 0.831 | 0.281 / 0.100 | 2.9x / 8.3x | at the start | 0.0041 | 202x | 4.4e-08 | other Python 90%, compiled code 10% |
| `19combustion_nozzle` | 220 | 28.9 / 28.9 | 29.0 / 29.5 | 1.0x / 1.0x | at the start | 28.6 | 1.0x | 0.0e+00 | outside code 97%, other Python 2%, FullFlow around outside calls 1%. Without outside code: 1.067 s before, 1.056 s now (1.0x) |
| `1simple_pipe` | 500 | 0.174 / 0.175 | 0.192 / 0.0843 | 0.9x / 2.1x | in solve 3 | 0.0017 | 100x | 0.0e+00 | other Python 89%, compiled code 7%, outside code 4% |
| `20cavitating_venturi` | 600 | 3.621 / 3.467 | 1.718 / 1.294 | 2.1x / 2.8x | after its first steps | 0.974 | 3.6x | 3.1e-12 | outside code 87%, FullFlow around outside calls 11%, other Python 1%, compiled code 1%. Without outside code: 3.512 s before, 0.132 s now (27x) |
| `21gas_turbine` | 1500 | 1.118 / 1.091 | 0.260 / 0.0988 | 4.3x / 11x | at the start | 0.0035 | 315x | 8.2e-12 | other Python 85%, compiled code 15% |
| `22heatsink_tca` | 100 | 1.212 / 0.881 | 1.042 / 0.575 | 1.2x / 2.1x | in solve 2 | 0.0733 | 12x | 6.0e-09 | outside code 45%, FullFlow around outside calls 30%, other Python 22%, compiled code 3%. Without outside code: 0.927 s before, 0.0506 s now (18x) |
| `23water_hammer` | 250 | 0.409 / 0.407 | 0.406 / 0.212 | 1.0x / 1.9x | in solve 2 | 0.0332 | 12x | 1.4e-02 | outside code 50%, FullFlow around outside calls 30%, other Python 16%, compiled code 3%. Without outside code: 0.434 s before, 0.0207 s now (21x) |
| `24closed_loop_control` | 360 | 0.0728 / 0.0672 | 0.0753 / 0.0766 | 1.0x / 1.0x | in solve 5 | 0.0010 | 69x | 0.0e+00 | other Python 96%, compiled code 4% |
| `25sudden_valve_opening` | 202 | 0.541 / 1.111 | 0.543 / 0.203 | 1.0x / 2.7x | in solve 2 | 0.0816 | 14x | 1.8e-06 | outside code 61%, FullFlow around outside calls 26%, other Python 10%, compiled code 3%. Without outside code: 1.173 s before, 0.0347 s now (34x) |
| `26engine_startup` | 356 | 3.870 / - | 2.663 / 1.934 | 1.5x / 2.0x | after its first steps | 0.934 | no repeat in 5.0.1 | 1.1e-05 | outside code 73%, other Python 22%, FullFlow around outside calls 4%, compiled code 2% |
| `27pid_throttle` | 500 | 2.513 / 2.455 | 2.288 / 2.287 | 1.1x / 1.1x | after its first steps | 2.112 | 1.2x | 9.4e-10 | other Python 48%, FullFlow around outside calls 32%, outside code 20% |
| `28reaction_control` | 485 | 0.197 / 0.188 | 0.204 / 0.205 | 1.0x / 1.0x | in solve 2 | 0.101 | 1.9x | 2.2e-08 | other Python 98%, compiled code 2% |
| `29thrust_vectoring_lqr` | 120 | 0.0390 / 0.0332 | 0.0402 / 0.0406 | 1.0x / 1.0x | in solve 8 | 0.0452 | 0.7x | 0.0e+00 | other Python 99%, compiled code 1% |
| `2node_inertia` | 501 | 0.747 / 0.722 | 0.855 / 0.839 | 0.9x / 0.9x | after its first steps | 0.786 | 0.9x |  | other Python 73%, FullFlow around outside calls 19%, outside code 8%, compiled code 1% |
| `31cruise_control` | 1602 | 0.812 / 0.794 | 0.228 / 0.0826 | 3.6x / 9.8x | at the start | 0.0043 | 186x | 2.8e-06 | other Python 79%, compiled code 21% |
| `32stock_market` | 4002 | 2.016 / - | 0.251 / 0.108 | 8.0x / 19x | at the start | 0.0070 | no repeat in 5.0.1 | 2.1e-17 | other Python 68%, compiled code 32% |
| `33predator_prey` | 6000 | 1.611 / 1.552 | 0.205 / 0.0687 | 7.9x / 23x | at the start | 0.0044 | 354x | 0.0e+00 | other Python 65%, compiled code 35% |
| `33predator_prey (solve 2)` | 6000 | 1.287 / 1.222 | 0.0056 / 0.0055 | 230x / 234x | at the start | 0.0038 | 325x |  |  |
| `3shock_tube` | 300 | 0.173 / 0.167 | 0.173 / 0.101 | 1.0x / 1.7x | in solve 3 | 0.0018 | 91x | 6.1e-15 | other Python 94%, compiled code 3%, outside code 3% |
| `4copv_blowdown` | 3004 | 2.430 / 2.420 | 1.032 / 0.826 | 2.4x / 2.9x | at the start | 0.709 | 3.4x |  | outside code 88%, other Python 7%, FullFlow around outside calls 5%, compiled code 1%. Without outside code: 2.180 s before, 0.0869 s now (25x) |
| `5component_coupling` | 50 | 0.0173 / 0.0131 | 0.0192 / 0.0209 | 0.9x / 0.8x | in solve 17 | 0.0009 | 14x | 7.6e-14 | other Python 96%, compiled code 4% |
| `6bang_bang_control` | 2252 | 6.752 / - | 1.128 / 0.788 | 6.0x / 8.6x | at the start | 0.646 | no repeat in 5.0.1 | 1.0e+00 | FullFlow around outside calls 49%, outside code 40%, other Python 9%, compiled code 3% |
| `7pump_transient` | 600 | 0.367 / 0.323 | 0.364 / 0.0901 | 1.0x / 4.1x | in solve 2 | 0.0031 | 106x | 1.1e-07 | other Python 89%, compiled code 11% |
| `8flow_mixer` | 2000 | 5.798 / 5.898 | 2.352 / 2.022 | 2.5x / 2.9x | at the start | 1.966 | 3.0x | 0.0e+00 | outside code 89%, FullFlow around outside calls 9%, other Python 1%, compiled code 1%. Without outside code: 4.565 s before, 0.212 s now (22x) |
| `9flow_splitter` | 1504 | 3.167 / 3.157 | 0.988 / 0.771 | 3.2x / 4.1x | after its first steps | 0.192 | 16x | 3.9e-09 | FullFlow around outside calls 56%, other Python 34%, outside code 8%, compiled code 2% |

`32stock_market`, `26engine_startup` and `6bang_bang_control` could not repeat a solve in 5.0.1. They can now.

Two examples are not in the table, because they now keep a minimal history and 5.0.1 cannot run them as they are: `arrays/3vector_math`, and `30monte_carlo`, which prints the same statistics as its 5.0.1 form and whose file went from 7.1 MB to 1.9 MB.

Of the 39 transient solves in the table, none is more than 10% or 0.2 s slower than 5.0.1 at its first solve, on the first run ever or later. Twenty are at least twice as fast at their first solve on later runs, up to 51 times; the others run in Python, because the whole solve takes less time than loading compiled code. Timed against 5.0.1 in the same hour, a first solve in Python takes 3% to 9% longer than 5.0.1's: the solver's bookkeeping for compiled code is still there when no code is made. Single first solves of a few hundredths of a second scatter by a tenth or more from run to run in both versions.

### Under 100x, and why

**Python around a short solve (`10custom_component`, `24closed_loop_control`, `1simple_pipe`, `3shock_tube`, `15force_steady_fluid`, `5component_coupling`, `1draining_tank`, `2thermal_cells`).** The compiled code takes 0.03 to 0.15 ms. The rest is about 1 ms that every solve costs whatever its size: checking the compiled code's assumptions, copying values in and out, saving the starting point, and building the result. Tried: results made a column at a time (`18relief_valve` 12.1 ms to 3.7 ms, `10custom_component` 1.9 ms to 1.1 ms), operating points kept as numbers until read, step costs worked out together, more steps for each call of the compiled loop (no gain). What is left is spread over many small pieces with no single large one. `2thermal_cells` was replayed in Python a step at a time because it records a group of States; groups are now recorded as columns too, and it went from 3.7x to 16x after the table above was made.

**Outside code (`12heat_transfer`, `13heat_exchanger`, `14force_steady_heat_transfer`, `16piston_cylinder`, `20cavitating_venturi`, `22heatsink_tca`, `23water_hammer`, `25sudden_valve_opening`, `4copv_blowdown`, `8flow_mixer`, `19combustion_nozzle`).** The last column gives the time with the outside code taken out: 19x to 81x faster than 5.0.1's own share, and 1.1x for `19combustion_nozzle`, where FullFlow's share is under a second in both versions. FullFlow calls the package as often as 5.0.1 did, because every call has inputs it has not seen: 939 runs in both versions for `19combustion_nozzle`, 7,913 against 7,915 for `8flow_mixer`. Tried: a memo of the last two inputs in compiled code (calls only for new inputs), outputs read once for each call instead of once for each use (2 to 8 times fewer entries into the package), and updating the result at once without the Lookup's own keys (6.0 to 3.3 us of FullFlow's time for each call). A memo of four inputs made no fewer calls. What the packages themselves could do is in `SUGGESTIONS.md`.

**`9flow_splitter` (16x).** Its Lookups call plain Python functions that return a `SimpleNamespace`. The compiler reads functions that return numbers, but not ones that build an object, so these run in Python 41,000 times a solve. Building such objects in compiled code is the next step here and has not been done.

**Components that cannot be put in one fixed order (`27pid_throttle`, `29thrust_vectoring_lqr`).** The compiled loop needs an order of the components that holds at every step. These two change which component must run first, so every step is solved by the 5.0.1 code.

**Lookups with input priorities or fallbacks (`2node_inertia`, and part of `19combustion_nozzle`).** These choose their inputs while they run. They are evaluated in Python, and the compiled loop is not used for a network that has one.

**State math inside `evaluate_states` (`arrays/3vector_math`).** Its component adds and crosses groups of States while it is evaluated, which makes new formula States every time. The compiler does not read that, so the whole model runs in Python. It has 10 steps and takes 3.5 ms in both versions.

**Sensors and Sequences (`testing/1`, `testing/2`, `testing/3`, `28reaction_control`).** Sensor balances, a step matrix that is not square, and command changes that need Python at the accepted point each send steps to the 5.0.1 code. `28reaction_control` is 1.8x to 2.0x faster: its steps with switches run on compiled code, and its remaining time is Python directing them.

**`26engine_startup`.** The compiled loop takes its steps but one. That step does not converge with Newton, and the general solver finishes it with SciPy's least squares. Its 591 evaluations ran in Python and took 1.0 s of a 1.78 s repeat. They now run through the compiled code wherever the order of the components holds at every point: the step takes 0.2 s, the repeat 0.95 s and the first solve 2.04 s in place of 3.36 s, with the same counts of steps and evaluations and tracks that are the same to the last bit. What is left of the repeat is the property package, which six of its Lookups call at every evaluation.

## A minimal history

`history="minimal"` keeps only the values named in `store`. Checked on a spring and mass, a tank with a located switch, a model with an array output, and the private model:

- Every word (`initial`, `final`, `min`, `max`, `time_min`, `time_max`, `trace`) gives exactly what the full history of the same solve has, in Python and on compiled steps. With located switches, a full history on compiled code differs from a tracked one by 1.5e-10 (it did before); a minimal history equals the tracked one to the last bit.
- A solve that keeps tracked values by their names runs on the step loop that is already there. A value that is not tracked and is kept as an extreme or a trace needs a step loop of its own, made once in a process: 0.15 s for the spring and mass. A formula written again for each solve keeps that loop.
- Without a trace, nothing grows with the number of steps. While a solve ran on compiled steps that was not so: every step of a run of compiled steps was held until the run ended, a third of a kilobyte for each step of a spring and mass, 1.5 GB for four million steps (a script of the seventh review). A run now hands its steps to the history after 32,768 of them and the next run begins where it ended (`lane.HELD_STEPS`). Eight million steps need 4 MB more than two million. A million steps take 0.28 s where they took 0.36 s, since the same memory is used again. The numbers are the same to the last digit: for the spring and mass with a tracked and a minimal history on both step loops, for every test with a hand-over after five steps, and for a long flight of the private vehicle model with a hand-over every 500 steps, which costs it 1.3 ms each time. A full history keeps every step in any case.
- A file of runs: 14.7 kB and 2.0 ms a run for ten single values, where the tables of a run's solver numbers alone took 6 kB more. Four processes saved 600 runs to one file at once and all arrived whole; without taking turns the same run stops on HDF5's own lock.
- A solve that fails writes what it reached, with `success` false and the error as its stop reason.

### Arithmetic against Python

The seventh review found six places where compiled code gave another number than Python for ordinary arithmetic, with nothing changed between solves: a floor division of floats one too small for one pair of decimal numbers in twenty (`2.1 // 0.7` gave 2.0), `~mask` true everywhere, whole numbers that wrap at 64 bits (`exp(5)` by its series 113.5 for 148.4), a countdown loop over a range known only as the code runs that never turned or never ended, `math.isclose` and `np.isclose` true against an infinite number, and `type(values) == list` false for a list the function made. All are fixed, and their scripts pass.

To find what the review did not, every operator and the functions of numbers were written out as 2,967 one-line expressions over Python's floats, whole numbers and truth values, NumPy's floats and truth values, and arrays of floats, truth values and whole numbers. Each is a component in a network of its own, solved at 228 pairs of values that include zeros of both signs, infinite numbers, NaN, 1e300 and 5e-324, and compared with what Python gives: the number to the last bit and the sign of a zero, and the kind of number (`tests/test_arithmetic.py`).

| | Now |
| --- | --- |
| Expressions on compiled code | 2,867 of 2,967 |
| Results compared with Python's | 548,413 |
| Results with another number | 0 |
| Results with another kind of number | 0 |

On the code before, the quick part of the test alone (a tenth of the expressions and those that were wrong once, at a sixth of the values) finds 361 results with another number.

What it found beside the review's cases, all fixed:

- Two truth values of which one is NumPy's add as "or" and multiply as "and" (`(u > 0) + (v > 0)`); compiled code counted them. A product of two arrays of truth values (`np.dot(mask, mask)`) is one truth value in NumPy, and is evaluated in Python.
- `abs(flag)` of a Python truth value gave -1.
- A whole number of an array divided by -1 at the least 64-bit number, as `np.floor(inf).astype(int) // -1` gives it, ended the process with a floating point exception. Whole-number arithmetic now leaves for Python where 64 bits do not hold the result, and an array takes no whole number beyond 2**53, which it could not hold exactly.
- A NumPy function of truth values (`np.tanh(flag)`) is worked out in half precision by NumPy: 0.7617 for 0.76159. NumPy itself is now asked, once for each function and kinds of operand, what kind of number it gives; where that is none of a 64-bit float, a 64-bit whole number or a truth value, the call is evaluated in Python. The same question settles what differs between NumPy versions, such as the floor of a whole number.
- The sum of an array of nothing but negative zeros is zero in NumPy, and `(-0.0) ** 0.5` is zero in Python; compiled code gave negative zeros.
- `math.hypot` of one of NumPy's numbers, `bool(...)` of one of NumPy's truth values and an item of a list of Python's numbers came back as NumPy's, which divide by zero without an error.
- A number that is NumPy's on one path of the code and Python's on another is taken as Python's, whose errors send the evaluation to Python, where it is whichever it is. A truth value of that kind is not compiled into arithmetic that differs between the two.

The private vehicle model's flights are the same to the last digit with all of it, in the same time.

### Code that a value of the solve may or may not run

Where a test on a value of the solve decides which way a component goes, both ways are read and compiled. Looking for what the seventh review's cases had in common found three kinds of fault there, each with wrong numbers on the code before and none of them reported by anything. The cases are the 24 of `tests/test_branches.py`, each compared with Python to the last digit; 18 fail on the code before.

| What the component does | Before | Now |
| --- | --- | --- |
| Appends to a list it made, or takes the next item of an iterator it made, on one side of a test | the change showed on both sides: 5 for 3 in one case; in two others no code for the whole model (an error of the compiler's own) | that side is left to Python, the other is compiled |
| Appends to a list it made inside a loop that is kept as a loop | one item whatever the number of turns: 5 for 8 | the component runs in Python |
| `try:` with a store, a name given, a `break` or a change of a list before the statement that fails | what came before the failure was dropped: 0 for 5.9, 1 for 2 | kept, and the handler follows it |
| `try:` whose failing statement lies on one side of a test, in the arm of `a if c else b`, after `and`, after a `return` on a test, or in a loop | the handler was taken on every way: 2 for 1, 100 for 0 | that way is left to Python |
| A `return` or a `break` on a side that then cannot be compiled | no code for the whole model | the side is left to Python |
| A side that fails as it is read, with no `try` | the whole component in Python | the side is left to Python |

- A list, a dictionary or an iterator that a function makes belongs to the stretch of code it was made in (`reader._regions`): the side of a test, the body of a loop that is kept as a loop, or the code after a way has left. It may be changed there and nowhere else.
- What a `try` catches while the code is read is what Python raises at every evaluation, so the code up to it stays and the handler follows (`Reader.s_Try`). An error read on a way that Python may not take is no error of the code: that way is left to Python (`reader.conditional`).
- What a side that goes to Python would change is no longer an assumption of the code that is kept (`Context.refuse`, `Context.reset`). A list that such a side appends to made the code out of date each time Python had taken it, and the model was compiled again.

**A side that Python takes at every step.** The step is handed back to Python each time, and each try costs the work of handing it back. A 400-step solve of a small model whose code leaves at every step took 94 ms, where Python alone takes 35 ms. After three tries in a row that took no step, Python now takes the next step untried, then 2, 4 and up to 64 (`operations.TRIES`, `REST`; the compiled step loop and the rows of a general step each count their own). The same solve takes 38 ms with 14 tries. A model that leaves the side has its code back after 64 steps at most.

Giving such a component to Python as a whole was built and taken out again. A model with one component in Python has no compiled step loop and is evaluated in Python once at every accepted step, so it ran 1.3 to 1.5 times as fast as Python alone, where leaving costs nothing outside the stretch that leaves. No rule for when to give a component up was right for a short stretch at the start of a long solve.

**Python's `sum`.** From version 3.12 on, Python adds its own floats with a correction of the rounding, and from 3.14 on whole numbers among them too. Compiled code added them one after the other. 27 expressions with a `sum` of three or more numbers were added to the battery above: of 5,833 results, 661 differed in the last bit on Python 3.13 and 675 on 3.14. None differs now, on 3.11, 3.13 or 3.14.

**Two rows under one name.** A component whose `export_attributes` name a State it also holds as an attribute, as a `Map` does when the model's author keeps its inputs on it, has two rows under one name in a full history. Python records them step by step. The compiled step loop recorded all of the first row and then all of the second, so `time` ran backwards in the result. One of the owner's other models has 14 such series. They are in step order now, and the saved file always was.

### The last five cases of the seventh review

| Case | Before | Now |
| --- | --- | --- |
| A controller leaves a number on an object it shares with a component that was made before it | every solve 3.8e-4 off, 19 programs a solve, 111 ms where Python takes 11 ms | Python's numbers, one program, 0.5 ms |
| The same in a loop, each leaving a number for the other | a first solve 8e-5 from the later ones, 46 ms | no code: Python's numbers at Python's 12 ms |
| A `Lookup` whose function runs in Python and returns a number, read by a compiled component | 120 programs a solve, 796 ms where Python takes 5 ms | one program, 1.8 ms |
| The same, read by a component that runs in Python | 120 programs a solve, 778 ms | two programs, 5.4 ms |
| A settings object replaced and a number of its class changed, both at each solve | a program at every solve, 24.5 ms where Python takes 12.8 ms | three programs, 0.56 ms |
| A component sets a number on its class as it is evaluated, another reads it | 200 programs a solve, 649 ms where Python takes 13 ms | four programs in the first solve, then Python's time |
| A steady model with 32-bit floats and numbers of 1e14 | refused after its first solve on compiled rows | kept, 3e-8 from Python |
| A `defaultdict`, a `Counter`, a `deque`, an `array.array`, a `bytearray` held by a component | not brought back by a restore, as in the released version | brought back |

- Numbers on objects of the model's own order the components as States do (`CompiledTransient.schedule_trace`). Where that would make a loop of components that Python does not see, no code is made (`runtime._compiled_in_order`): what Python gives for such a model depends on every evaluation it made before.
- A function that runs in Python and returns a number or an array is read as that (`outside.itself`). A step in Python reads the `Lookup` object, not the memo the code keeps, so such a `Lookup` then runs as a step in Python (`CompiledTransient._read_by_python`).
- What a stand-in object reads from its class is assumed of the class, which is the same object at every build. A number that a step in Python may change is read again after that step (`CompiledTransient._read_as_it_runs`). When Python puts the components in another order, the code at hand first says what it found changed, so that the next code reads it as it runs; after six new orders with new code each, Python goes on alone (`runtime._ORDERS`).
- The steady check sizes each row by Python's own rows: by how far they change when every unknown is moved by a thousandth, asked at the first three solves on new code and kept (`SteadyRows.same`). The size came from the Jacobian of the compiled rows, which is large where those rows are wrong and steep, and was capped at 1e12.
- All sixteen scripts of the review's compiler part pass. New tests: `tests/test_order.py` (3), `tests/test_outside.py` (2), `tests/test_changing.py` (3), `tests/test_steady.py` (3), `tests/test_objects.py` (9).

### The code is compared with Python before its first step

Every fault of the reviews that gave wrong numbers was code that did not do what Python does, and each was found by someone who looked. The code is now asked itself. Before a program gives its first step in a process, the rows of a step are evaluated on it and in Python at the point the solve stands at and at a point where every unknown is moved by about a thousandth (`TransientStepSolve.check_code`, `_rows_agree`). They may differ by a millionth of the size of a row's terms, which Python's own rows give: by how far they change between the two points. Python is asked a third time, and a model that does not repeat its own rows is left alone. Code that differs is given up for the network, and the summary names the reason.

| | Measured |
| --- | --- |
| Transient examples and the private models whose code was compared | all: the same rows to the last bit in all but one, 1e-16 there |
| A model with numbers kept as 32-bit floats | 4e-10 of what is allowed apart, kept |
| Examples whose values changed | 0 of 62 scripts |
| Flights of the private vehicle model | every number the same |
| First solve of an example that compiles, on a first run ever | within the run-to-run scatter: 1.245 and 1.257 s before, 1.255 and 1.264 s now in one of them |
| Repeats | the same |

- The comparison is made at the time the network holds, with the commands it holds. A first version took a trial step to the next time and put the network back: the flights of the private model then had other points. Taking the commands of a time the solver has not chosen changes a Sequence for good, which no restore of the States undoes.
- A restore puts copies into the States. The States that no evaluation gives a value get the very objects back that they held, since a model may ask which object it is given.
- Code that is made in the middle of a step is compared where that step starts, and the step is then set up again. Having Python take that one step in its place gave another answer in a model that asks which object it holds, as Python's first Jacobian puts copies into the States.
- `tests/test_agree.py` (4): code that agrees is asked once and kept, the comparison is no part of the work that is counted, code with other rows is given up with Python's numbers as the result, and a model that does not repeat its own rows keeps its code.

### The comparison leaves no trace, and a restore keeps the objects a model holds

The eighth review found that the comparison above left the model a thousandth off where it had looked: the first kept point of every plain attribute a component writes, on every run of a script after its first, and what a component remembers from one evaluation to the next. A disk that opens for good above a limit was open from the start of a run that never reached the limit. The steady check did the same.

| | Before | Now |
| --- | --- | --- |
| First kept point of a rate a tank at rest keeps as a plain attribute | -6.7e-4 | 0.0, as in Python and 5.0.1 |
| Examples whose second, third and fourth runs give the numbers of the same runs before the comparison existed | 20 of 41 gave others in their first solve | 62 of 62, except one whose first solve changes sides between Python and compiled code with the time it takes (1.6e-8 of a track's largest value apart) |
| A burst disk 0.05 % below its limit at the start, drained from there | burst at t = 0, pressure 5.99 at t = 1 | shut, 9.895 |
| A steady sweep with a latch 0.08 % above the solution | latch open, another solution, code given up | shut, 259800.0, code kept |
| A long `deque` of 100 000 numbers that a component holds, 1200 steps with the default history | 5.8 s, 1130 MB | within 0.1 s and 20 MB of the same solve without it |
| Two components that share a `deque`, after a restore or a rejected step | each holds a copy of its own | they share it |
| A tree whose nodes know their parent, solved with the default history | `RecursionError` | solved |
| An `array.array` with a NaN in it | `save()` and `linearize()` stop: "changed since the successful solve" | saved and linearized |
| An `OrderedDict` put in another order | restored with the order it was changed to | restored in its order |
| A `defaultdict` or `deque` class whose constructor takes arguments of its own | a plain dictionary; the deque not restored | the class, with what else it holds |
| A table filled where it lies before each solve, without a restore in between | code made again at every solve | once more, then never |

- What the components hold in plain attributes is kept before the comparison and put back after it (`checkpoints.captured`, `put_back`), in the transient check and in the steady one. A `Lookup` is left out: what it keeps says which inputs its result is for, and goes with the result. Python's last evaluation is at the point the network holds, so an object of a package that a component updates is left for that point.
- `put_back` leaves alone what holds what it held, fills a list, a dictionary, a set, a deque or an array where it lies, and puts a copy only where neither can be done. Every restore of an operating point goes through it: `Network.restore()`, a rejected step, a located switch and `accuracy`.
- A copy keeps a memo of the lists, dictionaries and deques it has copied (`checkpoints._copy`), so one that is held twice in a value is copied once and one that holds itself is copied as it is. The comparison of two values meets each pair once.
- A class made from a dictionary, a list, a set or a deque is copied by its own way of copying where it has one that works, and else made without its constructor (`state_copy.empty_like`); what it holds beside its items is copied with it.
- `program.changed_attributes` took an attribute that still was the object it had been as unchanged. An array or a list filled where it lies is another table in the same object: it is now compared.
- The last four rows of the table were not regressions; 5.0.1 has them too.
- Regression: 819 quick tests on Python 3.13, 3.14 and 3.11 and 265 without llvmlite; the eight scripts of the review on these points; flights of the private vehicle model the same in every number, 102 and 171 times 5.0.1 on a repeat; 301 campaign flights the same in every number; four passes over the examples; the four other private models the same in every series. 27 new tests, 22 of which fail on the code before.

### The solver faults of the eighth review

Seven cases on the way a solve takes its steps. None of them is in 5.0.1; each came in with the compiled step loop or the rules around it.

| Case | Before | Now |
| --- | --- | --- |
| A run whose first step is shorter than a tenth of `dt`, with an equation that reads a rate: a table with a breakpoint a millisecond after the start, a controller sampled ten times a step, solves of 2 ms each | `AttributeError` on compiled code | solved, as Python solves it |
| A steady sweep of a component that counts its evaluations or keeps a peak | `AttributeError` at the solve that makes code, and at every later one | solved |
| An `event=True` Sequence with the time among its inputs | one point more before each switch on the compiled step loop, 2.2e-4 of a value off after it | the points and the numbers of Python |
| A model that goes a way Python has to take for two steps in every forty | the rests doubled at every visit: 1000 ms where Python takes 1200 ms | 293 ms; 265 ms with no rests at all |
| A repeat on a network that has compiled equations and no step loop, with an equation that reads a rate | 9e-10 from the first solve | the first solve, to the last digit |
| A repeat with a sampled controller that is an object which changes itself (keeps a reading, draws noise) | 2e-12 to 6e-12 from the first solve | the first solve, to the last digit |
| A network with a component that reads and then writes an attribute of its own | no step loop; 4 to 8 % slower than in Python | the same: see below |

- The feedback of the rates was asked for before any step of the run had been solved (`Switching.why`, `counts`); the note of a model's order read a list that only the transient cache has (`runtime._other_states`).
- The step loop asked whether a switch lies ahead after it had moved the clock to the end of the step: a Sequence that reads the time through its inputs saw the switch one step early. It asks first now, in the kernel and in the loop that Python drives.
- The count of steps in a row whose rows handed a point to Python was cleared only by a step of the general loop. Steps that the step loop takes in between clear it too.
- Whether the equations hold the step size in a rate was known to a first solve from its evaluations in Python, and to a repeat only after its first step. The compiled rows say so themselves now (`TransientStepSolve._reads_step`).
- Code that is given up where a solve starts is made again before the first step, which the step loop then takes as in a first solve (`Transient._made_again`). A step that was solved on code which the model outgrew while it ran is taken again on the code made in its place, where the general solver took it before and ended elsewhere in the last digits.
- Not lifted: a component that reads what it wrote at its evaluation before (a peak, a counter) cannot be put in one fixed order with the others by reading its code, so its network has no step loop, and Python evaluates the model once at each accepted step to confirm the order. The general loop gives exactly the numbers of 5.0.1 there. A step loop for such a model would have to evaluate twice at each accepted point and compare, as that check does; it is listed with the other work on the step loop.
- Regression: 841 quick tests on Python 3.13, 3.14 and 3.11 and 269 without llvmlite; flights of the private vehicle model the same in every number, 100 and 173 times 5.0.1 on a repeat; 301 campaign flights the same in every number; four passes over the examples with every value of every pass as before; the four other private models the same in every series. 22 new tests, 13 of which fail on the code before.

### What code reads: the sixteen cases of the eighth review

Each case is a construct of Python that compiled code did otherwise than Python does. Fourteen gave wrong numbers or cost a model all of its code, two cost speed. Each is now read as Python runs it, or left to Python where it cannot be.

| Case | Before | Now |
| --- | --- | --- |
| `accuracy=` with a side that is left to Python on the way | one backward Euler step over the stretch, up to 6.7e-3 off where 1e-6 was asked for | Python takes the step: 2.6e-7, as in Python |
| A name, None, or a float that turns to True, from a function that runs in Python | the first value for the whole solve | followed: points where it is another are evaluated in Python |
| `break` and `continue` in the `else` of a `for` loop | taken for the inner loop's own | of the loop around it |
| `finally`, where its handler or `else` leaves, fails, or no handler fits | not run | run before an error goes on; a `return`, `break` or `continue` there is left to Python |
| `zip`, `enumerate`, `map`, `filter`, `reversed`, generators | lists: there again the second time, worked out where written | worked out item by item as asked for; a second time through is left to Python |
| `:=` in an arm of `a if c else b`, after `and`/`or`, in a chain, in a comprehension | given on every way; lost in a comprehension | left to Python where a value of the solve may skip it; kept in a comprehension |
| A list made longer while gone through, views of a dictionary, `a *= 3`, `seen \|= {...}`, a `defaultdict` read on one side, an object given a number on one side, `slots[order.pop()] = v` | six different wrong answers | as Python, or left to Python |
| A built-in function, module, partial or bound method under a name of the model's module or class | the first one for ever | new code when the name holds another |
| `np.errstate(invalid="raise")`, `np.seterr(invalid="raise")` | NaN saved, success reported | the component in Python; nothing compiled while NumPy is set to raise |
| `sorted(key=...)`, `__lt__`, `__format__`, `__str__`, `__repr__` of the model's own | run unseen while the code was read: the order and the name of the first solve | read by the reader, so what they read is followed |
| `isinstance(y, int)` for a number that is whole on one way and a float on another; `(a, b) == [a, b]` | answered once for "a float"; compared item by item | left to Python; never equal |
| `__iadd__`, comparisons of a class's own against a value of the solve, a method of a text made from such a value inside a `try` | `__add__`; `__float__` compared; the handler taken | as Python; left to Python |
| A settings object made anew with another list for every solve; a default argument changed before every solve | 19 programs, then Python; a program at every solve without end | 2 programs, then 0.5 ms a solve where Python takes 9 ms |
| A `raise` that its own `try` takes at every evaluation | every evaluation ended and taken by Python: 60 ms a solve | read as an error that reading raised: 0.7 ms |
| A State that a second component writes on one side of a test | the reader moved behind both writers in one of six orders | the order Python keeps, in all six |
| An array given to a State and filled afterwards, or held by two States | the State kept the numbers of the moment | left to Python |

- A number carries the kinds it may be in Python where the way decides (`Scalar.mixed`), through joins, `min`/`max` and arithmetic; the code holds it as the widest kind, which gives the same numbers, and refuses only what Python does differently for each.
- A step notes what it writes on every way through it (`Layout.sure_log`, `CompiledTransient.step_sure`). What an earlier step gives for sure, a later step writes over in the order Python keeps the two in, so the later write moves no reader.
- An array is followed to where its numbers lie (`Context.root_of`): the place of a State or an attribute, or the array itself. Writing into one that two hold is refused.
- Lists, dictionaries, tuples and objects inside a settings object are read as the code runs a few levels down (`item_kinds`, `Path`), and so are the default values of a function's arguments (`Context.default_value`).
- Nothing in the examples or the private models uses these constructs: every value of four passes over the examples is as before, the flights of the private vehicle model are the same in every number with no component in Python, and 301 campaign flights are the same in every number.
- `tests/test_reads.py`: 154 cases, 131 of which fail on the code before. Quick tests: 995 on Python 3.13, 3.14 and 3.11, 272 without llvmlite.

### Formulas written where they are evaluated

A model usually writes its formulas of States once, where it is built. A `dynamics` or `balances` property can also write one in place, as `(self.velocity, self.force / self.mass)`, and the point mass of the README and `examples/arrays/3vector_math.py` do. The property is called at every evaluation, so Python makes the formula again each time; the compiler read into the arithmetic of States, found what it does not read, and left the whole model to Python. The arithmetic of FullFlow's own States is now done where the code is read: the State it makes depends on nothing its operands hold, so one made there stands for the one Python makes at each evaluation. The numbers are Python's to the last bit.

| Model, 2,000 steps | Repeat before | Repeat now |
| --- | --- | --- |
| A point mass, the rate of its velocity written as `force / mass` | 197 ms | 1.5 ms (134x) |
| The same with three positions and three velocities in two groups | 256 ms | 2.3 ms (104x) |

The same holds for everything of a State that makes a State which follows a formula: a minus sign in front, `abs()`, the methods that give a live value (`sqrt`, `exp`, `sin`, `clip`, `State.maximum`, `dot`, `cross`, `norm`, `sum`, `mean`, `T` and the others), and arithmetic with a number or an array that the component holds. The State that is made holds an array as a copy of its own: the twelfth review showed that one which held the component's own array went on reading it after a restore had filled it with other numbers. A number or an array that is known only as the code runs, as one that a study gives the component for each sample, is given to a State of the code's own that stands for it in the formula. That is done where the code is certain to run once at each evaluation; on one side of a test on a value of the solve, or in a loop, Python makes a formula of its own at each pass, and the code is left to Python there.

| A study over what a formula was given, 24 samples | A solve before | A solve now |
| --- | --- | --- |
| A chain of 30 cells, the rate written as `0.0 - self.k * self.x + self.source * self.gain`, over `gain` | 0.416 s (in Python from the tenth sample on) | 0.0080 s, as the same model written with numbers (0.0077 s) |
| `x' = A x + B u` written as `self.A @ self.x + self.B @ self.u`, over the matrix `A` | 0.156 s (in Python from the tenth sample on) | 0.0011 s, as the same model written with numbers (0.0011 s) |

A product of a matrix and a vector is NumPy's in Python, which hands it to a library that may fuse a multiplication with an addition: such a formula agrees with Python to rounding (one unit in the last place in the tests), where sums and products of numbers agree to the last bit.

`tests/test_formulas.py` (43): a quotient of two States and of a group and a State, formulas with numbers, sums, products and a power, a balance, a formula made in `evaluate_states` and read at once, a minus sign with a magnitude and a root, the methods that give a live value, groups of States with an array, a matrix turned over, two matrices, and numbers known only as the code runs, each against Python and each taking what an earlier model of its make kept; a State of a class of the model's own, whose arithmetic is its own code and is read as before; studies that give the component another matrix, one it had before, one written into the array where it lies, and a start put back by hand; and studies over a number and over a matrix that make code once more and no more.

### One component in Python

A model with one component that the compiler leaves to Python had no compiled step loop: Python took every step with the general solver and evaluated the whole model once more at each accepted step, to confirm the order of the components. The compiled step loop now takes such a model. The rows call the component where it comes in the order. Before each call the network's own objects are given the values it reads, from the buffers the steps are taken on; after it they get back what they held, since the buffers are ahead of the network until the steps are kept. The call is watched as a trace watches it: what it reads and writes of States and of the plain attributes of components must be what its trace showed. Where it goes beyond that, the step is handed to Python and the components are put in order again with what it showed. The numbers that compiled code leaves on objects of the model's own, which nothing can watch, are given to it and read back at every call.

After every call the network gets back everything the call changed, also what it wrote beyond its trace or on its way to an error, and four things are looked at:

- that what the component gave, and the numbers on objects, modules and classes that are read back after it, are still the kind of number the code was made for;
- that nothing was given a value past what is followed (a State where it keeps its value, an array a State was handed): what was handed to the call is still the same object, holding the same;
- that what the component holds or reaches is as it was. A copy is taken when the buffers are given the network's values: of what the component holds itself, of what another component holds that it holds, and of what a State holds that it reads and that has no place in the buffers. What is small of it (256 numbers, names and items) is compared after every call, the rest where a stretch of steps ends. Nothing is locked against writing: a component that looks after its own errors would take the lock for one of them;
- that the numbers, the names and the objects of the model's own which the code took as fixed still stand, wherever they are kept: on an object, on the network, in a module, on a class, in what a function keeps of the names around it. They are got a row at a time (13 values in 8 rows for the private model, two millionths of a second).

Where a stretch of steps ends, at each run of plain steps and at each single step, everything the code took as fixed is checked, and a stretch that fails any of this is put back as if it had not been tried: the buffers, what the loop holds of its matrix and its last steps, what a single step did outside the buffers, and what the component changed. Python then takes that stretch and finds what changed.

The step loop takes such a component as a function of numbers. It does without the model, and says why in the table "Evaluated in Python", where the component reads what a State held before the step or a rate of change; gives a State, or keeps for itself, what is not a number (a name, a function, a State, another component); changes a number that other components read from an object, a module or a class; changes, from call to call, a list, a dictionary, an array or another object, wherever in the model it is kept (a number it keeps in its own attributes is carried in the buffers, whether it starts as a whole number, a truth value or a fraction); holds what a `Sensor` keeps between steps; or reads what a `Sequence`, a `Sensor`, a `Lookup` or a `Map` keeps. Not seen: what only a module, a function or an object outside the model holds, which the solver's own steps do not put back either, and a large table or list that is changed and changed back within one stretch of steps.

Measured on the private vehicle model, a flight with located switches, with one line that code cannot read put into one of its aerodynamic components (Python 3.14):

| | Against 5.0.1, first solve | Against 5.0.1, repeat |
| --- | --- | --- |
| Every component compiled | 22x | 157x |
| One component in Python, before | 1.7x | 1.9x |
| One component in Python, now | 7.2x | 17x |

The first solves are those of a first run ever, with the code made in them. The last row is from the eleventh review below, against the times of 5.0.1 and of the model with every component compiled that were measured with the tenth; the row above it is from the day the step loop first took such a model. What is added is that component's own time in Python, at every evaluation of the rows: the repeat takes 9 times as long as with every component compiled. About a sixth of it is what is checked where a stretch of steps ends (everything the code took as fixed, and the copy of what the model's components hold), and about a tenth is what is looked at after each call. Its tracked values are within 1e-7 of the largest value of each track of the model with every component compiled; a repeat gives the first solve's numbers.

Tests: `tests/test_python_steps.py` (109): a model with one component in Python gives the numbers of the same model compiled, to the last digit, with and without a located switch, with every history, with `accuracy`, in a study and after `initialize()`; the time and the step size the component reads; a component that takes another way later; one that reads the step before, a rate, what is not a number, a list it appends to; numbers on a shared object in both directions; an error of the component; a number it remembers; and the cases of the ninth review below.

The ninth review looked at this loop with eleven scripts, each against the same model solved in Python. All eleven gave wrong numbers or another outcome, and all give Python's now:

| Case | Before | Now |
| --- | --- | --- |
| A number the component keeps starts as a whole number or a truth value and becomes a fraction | the memory never left 0; with a truth value also without the step loop | the code is made once more with a float there |
| A number on a shared object, in the module or on the class changes for a while and is back where a run of steps ends | every step between was taken with the old number (tracks 50 % off) | found at the call that changes it; the code made then reads it as it runs |
| The step size the component reads (`self.dt`) at the last evaluation of a run | the size from before the run: other final values, a last row of a full history that is off, `ZeroDivisionError` where the component divides by it | the size of the step |
| A State the component gives on some of its calls only | fell back to its value from before the run | keeps what it was last given |
| A latch kept as a name, on an object of the component's own, or set for the first time at a try that is not kept | stayed tripped: the switch came 2.8e-5 s late and the tracks were 5e-3 off | a name has the general solver; the other two are put back after the call |
| A name or a pair the component gives itself, in a full history | every row held the last value | the general solver takes such a model |
| Steps that cannot be kept, with a sampled `Sequence` or a command started by a `Sensor` | switches listed twice, other numbers altogether | each stretch is checked and put back by itself |
| `linearize(times=...)` after a full-history solve with a located switch or a sampled `Sequence` (also with every component compiled) | the command of the end of the run at every saved time: C, xdot0 and y0 off by the whole push | the command that was in force at that time |
| Ctrl-C or `SystemExit` while the component runs | swallowed: the solve went on | leaves `solve()`, with the network at a point the solver gave it |
| A State read past its `value` (its text, `_value`) | the value from before the run | the value of the step at hand |

The tenth review looked again, with eleven more scripts. Eight gave wrong numbers, four of them through the mending of the ninth; all give Python's now:

| Case | Before | Now |
| --- | --- | --- |
| A component with its own `try` around a write into an array it holds | the lock on the array raised inside the `try`, the handler's numbers were used and the loop went on (the cart never moved) | nothing is locked; the array is found changed and Python takes the model |
| Memory in an array, a list or a dictionary that a State holds, changed where it lies, or given to the State past its `value` | neither refused nor put back after a try that was not kept (tracks 5e-3 off) | compared like what the component holds itself |
| Memory in what another component holds, reached through it | the same | the same |
| A number left for compiled code that is 1, then 2, then 2.5 | the reader went on with 2 to the end (tracks 20 to 60 % off): its kind was looked at after the number had been put back | looked at before; the code is made once more with a float there |
| A number of a class that compiled code reads through a subclass or an object of the class | given back to the subclass or the object, where it hid the class's number from then on, also for later solves and on the general solver | given back to where it is kept |
| A number or a name changed for two steps and back within one stretch, on an object reached through the network, another component, a dictionary of the module or the default of an argument | every step between was taken with the old value | looked at after every call, wherever the object is kept |
| `accuracy=` with a sum or the level of a filter that the component keeps | combined across the rows of substeps like an answer of the step (tracks 73 % off) | not combined: it goes with the calls that were made |
| Ctrl-C that arrives between two calls of the component | raised at the first line of the next call, where nothing can catch it: the solve went on in 6 to 11 of 12 trials | kept, and raised when the compiled code has returned: 12 of 12 |
| A kept value that turns into what no place in the buffers holds (a time that was `None`, an array of another length) | code made twice for every step of the stretch: 76 times for one change, 9 s where the general solver takes 1.3 s | the next code has no place for it, and the general solver takes the model: 4 times |
| A component that only reads a dictionary of 5,000 entries | compared item by item after every call: 30 to 100 times Python's time | compared where a stretch of steps ends: 2 to 3 times Python's |
| Full history with `accuracy=`: the step size a component shows in its saved values | the step's, where Python shows none after a consistency solve (also with every component compiled, and before the step loop took such models) | none |

Three more that the ninth review did not have were found on the way: a number the component leaves in its module, on its class or in another module that its module names (as above); an array a State is given as whole numbers on some calls and as fractions on others; and a tracked value that is a truth value at the start and a fraction later.

The eleventh review brought eleven more scripts, ten with wrong numbers. They were mended by taking less into the step loop, not more: a component in Python is taken as a function of numbers, and what does more is left to the general solver, with the reason said. All give Python's numbers now, with the scripts of the two reviews before:

| Case | Before | Now |
| --- | --- | --- |
| A function, a class, a State or a component that the component keeps as what to use from now on | put back after every call and so lost, with nothing said | the loop does without the model |
| A number the component keeps on an object that a compiled component reads too | not put back with a step that the loop took again (tracks 2 % off), and missing at a saved time that `linearize(times=...)` goes back to | the same |
| A call that goes beyond its trace and appends to a list on the way | the number was put back and the list was not: the entry was there twice | compared and put back however the call ends |
| A latch on an object in a State, or on another component's object reached through a helper, a list, the module, a weak reference or a bound method | stayed tripped after a try that was not kept (tracks 5e-3 off) | everything the solver's own steps put back is compared where a stretch ends |
| A function, a class or a State on a shared object, another name for one in the module, or what a function keeps for its arguments, changed for two steps and back | every step between was taken with the old one (tracks 41 % off) | looked at after every call |
| A number of another component read through the dictionary of its attributes | the one from the start of the stretch (tracks 11 to 41 % off) | given before each call |
| What a Sensor's condition keeps, read from the condition itself | the same | the loop does without the model |
| On the general solver: a State given once for each new time | not given again when the step was begun again on a new order of the components: it kept its old value | the plain attributes go back with the States |
| `accuracy=` with such a State | the levels of one, two and three substeps combined into one that no call gave | not combined |
| A component that holds the solver | refused as changing what it holds, and then 15 times Python's time: every checkpoint copied the solver | the solver is not part of the model: kept in the loop |
| Ctrl-C while llvmlite frees code that was replaced | lost in about 2 of 100 | held back until the code is freed |

The eighth of these was older than the step loop for such models, and is right now on every route.

Not done: a component in Python is called at every evaluation of the rows, also where the values it reads have not changed, as in most columns of a matrix. Keeping what it gave for the values it was last given would save its calls for the columns that do not reach it. Rates and the step before could be given to it from the buffers as its values are.

### The folder of kept code under faults

Two scripts of the seventh review, and what they found beside the many faults that were harmless already (files cut short, emptied, filled at random or with flipped bits, a read-only folder, a file or a dangling link in the folder's place, the folder deleted between the solves of a study, runs killed while compiling, folders of three Python versions read by each other):

| Fault | Before | Now |
| --- | --- | --- |
| Two files of compiled code that changed places, each whole | the process ends with a segmentation fault | both are made again, same results |
| A note whose values are words, lists, `null` or dictionaries | every solve stops with `TypeError` until the folder is deleted | the runs are timed again, same results |
| A note of another layout under the name of the order or the changes of a model | `AttributeError` at every solve | no note, same results |

- The name a file is kept under is part of the digest the file starts with (`cache._seal`), so a file that is whole but is another file's is not loaded.
- Of a note, only numbers that are finite and not negative are taken as times (`cache.number`, `worth._times`), and whatever cannot be read as the order or the changes of a model is no note.
- All thirty cases of the two scripts pass. `tests/test_cache.py` and `tests/test_worth.py`: 28 new cases; 9 of the 15 with notes fail on the code before, and the one with files that changed places ends its process there.

## Large models

A model of groups of ten cells, each cell a State with an equation of its own and a rate that is a State too (the owner's example; 2,000 steps, Python 3.14). Above 512 States with a history the compiled step loop was given up before; the sizes below are all past that:

| Groups | Unknowns | States with a history | First solve, with the code made | Repeat | In Python | Repeat against Python |
| --- | --- | --- | --- | --- | --- | --- |
| 26 | 260 | 520 | 0.8 s | 0.23 s | 3.4 s | 15x |
| 100 | 1,000 | 2,000 | 2.3 s | 0.37 s (0.51 s on the first build) | 12.3 s | 33x |
| 300 | 3,000 | 6,000 | 7.5 s | 0.85 s (1.5 s on the first build) | 37 s | 44x |

Nothing is listed under "Evaluated in Python" at any of them, and the tracked values are the ones of the solve in Python to nine digits. With 200 unknowns the same model runs in the compiled step loop: 0.15 s a repeat.

- Before this, a repeat with 1,000 unknowns took 7.5 s on compiled rows: the matrix was dense, made with one evaluation for each unknown, and copied at every step. It is sparse now, made with ten evaluations here.
- A first solve of a large model is mostly the making of its code: reading 300 components takes 3 s, and their machine code 1.5 s. Rows whose program text is longer than 3 MB get the quick first build, where LLVM's time for the tidy one grows faster than the model (7 s for these 300 components: a first solve of 13.3 s); the faster code is made beside the solves of a study, and the repeats in brackets are the ones before it is there. The making of code is not yet proportional to the model; see `PROGRESS.md`.

Tests: `tests/test_large.py` (12, two of them slow): a model with 680 States and twenty unknowns in the compiled step loop, with what every State held one and two steps ago as in Python; the cells at 260, 1,000 and 3,000 unknowns; a located switch, rates, a Sensor and `accuracy` on a model of 260; a loop of 600 turns inside a component, which is still left to Python; and `previous` before the first step.

## Maps

One evaluation of a Map with four outputs:

| Inputs | Python, 5.0.1 | Python, now | Compiled |
| --- | --- | --- | --- |
| 1 | 3.4 us | 3.1 us | 0.06 us |
| 2 | 5.6 us | 5.7 us | 0.08 us |
| 3 | 46.7 us | 10.6 us | 0.08 us |
| 4 | 74.1 us | 19.5 us | 0.15 us |
| 5 | 128 us | 37.7 us | 0.29 us |
| 6 | 242 us | 77.3 us | 0.88 us |

- With three inputs or more, 5.0.1 called SciPy's interpolator at every evaluation. The Map now adds the corners of the cell itself, in the order SciPy adds them: the same bits on 43 points for each of one to five inputs, on the grid, at its edges and outside it. One and two inputs keep their own formulas.
- Compiled code reads a Map's tables where they lie, so nothing is compared when a solve starts. A repeat solve of 2,000 steps with one Map:

| Table | Before | Now |
| --- | --- | --- |
| 4 MB | 3.5 ms | 2.6 ms |
| 16 MB | 6.4 ms | 4.6 ms |
| 17 MB | 31.9 ms | 6.2 ms |
| 67 MB | 104.8 ms | 9.9 ms |

- Above 16 MB a table used to be hashed, twice, at every solve. A table that a custom component holds as a plain array is still compared with the copy the code reads, now at any size: two 24 MB tables 68.9 ms to 9.3 ms a solve, two 64 MB tables 188 ms to 34 ms. A table held in a State costs more than either, about 2.7 ms for each MB at every solve; that was not changed.
- A Map whose group is a State: going from one group to another and back gives exactly the numbers of a Map made for that group, with the same code when the tables have the same shape. Reading a group the size of 2001 by 7 by 9 with four outputs takes 2.5 ms when the file is not compressed and 13 ms with `gzip`. A restore puts the tables of its snapshot back without reading the file.

## What a study changes between solves

The number a State holds is read when the code runs, so a study that sets States compiles nothing. A component can also hold numbers and tables as plain attributes, and a study can change those. Code takes them as fixed when it is first made and checks them when a solve starts. A plain attribute that is found changed is read when the code runs from then on: a number from a slot, an array of floats where it lies, and a tuple of these item by item. The first change makes the code once more. Which attributes these are is kept with the compiled code, so a later run of the script makes its first code that way.

**A small model** (one component, a table of 2,000 points read with `np.interp`, 100 steps; Python 3.13). Time of a solve after a restore:

| Before each solve | The solve with the first change | Every later solve |
| --- | --- | --- |
| Nothing changes | | 0.52 to 0.59 ms |
| A plain number gets another value | 18 ms with the code in the folder, 112 to 138 ms without | 0.53 to 0.74 ms |
| The table is changed in place | 18 to 20 ms | 0.53 to 0.71 ms |
| Another table takes its place | 19 ms | 0.55 to 0.64 ms |
| Any of the three, at a later run of the script | 0.65 to 0.68 ms | 0.49 to 0.52 ms |

Without this, each of the three made the code again at every change, 16 to 23 ms a solve, and from the fifth change the model was solved in Python, 16 to 19 ms a solve.

**A private vehicle model**, three of whose components hold large tables as plain arrays, with a few numbers and a tuple of tables they work out from them and keep. A study gave them other tables before every flight (Python 3.14, flights a third as long as the short flight of the table above):

- A sample, which is a restore, the change, `initialize()` and the flight, is 62 times faster than in 5.0.1, and the flight alone 83 times. The fixed work of a sample weighs more on so short a flight.
- The tracks of four sets of tables are within 3.1e-8 of 5.0.1's.
- At the first run of the script, the first changed sample makes the code once more, which takes as long as 18 later samples. No later sample compiles anything, and at later runs of the script no sample does.
- Without this, every new set of tables made the code again, and from the fifth the flights ran in Python.

What is kept has to keep its shape. The tables this model works out have a length that its numbers decide. Tables that give another length are compiled for again; see the kinds of values below.

**Other kinds of values** (small models of one or two components, Python 3.13, each study against the same study in Python). What the code can read as it runs was widened, and what it cannot read no longer sends a model back to Python as a whole:

| A study changes, before each solve | Before | Now | In Python |
| --- | --- | --- | --- |
| A plain number that is sometimes whole (`0.5, 1, 2, 5, ...`) | code made at each of the first five values, then 47 to 48 ms a solve in Python | code made once more, then 0.5 to 0.6 ms a solve | 45 to 57 ms |
| One entry of a dictionary of coefficients that a component was given, 300 solves | 4.2 s, code made 210 times | 0.53 to 0.54 s, code made twice | 0.86 to 1.3 s |
| A name that switches between two choices, 300 solves | 4.4 s, code made 218 times | 0.48 to 0.51 s, code made twice | 0.90 to 0.92 s |
| Nothing, with a list or a dictionary of settings objects that a component was given, after each restore | code made at every solve, 18 ms a solve | code made once, 0.5 ms a solve | |
| Nothing, with `linearize()` after each solve | code made at every solve, 18 to 28 ms a solve | code made once, 0.7 ms a solve | |

- A whole number, a list or a dictionary of numbers and tables, and the numbers of a settings object are read as the code runs once they are seen to change, like a plain float. A whole number is read as a whole number: one that is given a fraction, or a float that is given a whole number, is compiled for once more. That holds for what a component holds as a plain attribute and for what it was given as a constructor argument.
- A name, a whole number used as a count, or a table of another shape decides what the code is. Code is made once for each value and the code of the last seven is kept, six aside and the one in use, so a value that comes back finds its code.
- A value of that kind that is new at eight solves in a row is no longer compiled for. The components that read it run in Python from then on and the rest of the model stays compiled. Before, the whole model went back to Python after four such changes, for good.
- A component that gives another one a name or a dictionary through a State at every evaluation used to make a steady solve fail or end up to 7e-5 off, and a transient solve make code at every step (400 programs and 1.2 s a solve, against 19 ms in Python). The two components now run in Python together: the same numbers as Python, and no code is kept where that leaves nothing to compile.

A fault was found and removed on the way. Where the order of a model's components had been kept from an earlier run, the code was made again every time it was asked for outside the compiled step loop. Flights never ask, which is why no measurement showed it; a changed table did.

## Very short steps

A switch that is located just before a kept time leaves a step far shorter than `dt` to that time. A model that reads a rate of change back into the equations that set the quantity it is the rate of (an acceleration taken from a velocity, used in the pressure that sets the thrust) cannot take such a step with backward differences: the rate feeds back after a time of its own, and a difference over a step of about that time divides by nothing. Newton then fails on the step, or finds a solution far from the model's state an instant before. 5.0.1 has this too.

What is done for it:

- The feedback time of a model's rates is measured where the rates are probed, from how fast the probe and the consistency solve close on them. It costs nothing. A step shorter than four times it takes its rates over a probe step (a tenth of `dt`), from a start that lies back along the stored rate. The owner decided this; see "For the owner to decide".
- A step shorter than a probe step that Newton cannot solve with backward differences is solved the same way, whatever was measured.
- A step that Newton cannot solve with the iteration matrix it kept from earlier steps is started again with a matrix made at its start, in the compiled attempt and in the general step alike. Before, such a step went to the slower method, and the first solve of a process took it another way than the later ones did.
- The rates of a model were worked through in the order of their place in memory, which differs from one process to the next. They are worked through in the order they were made.

**A small model** (`tests/test_short_steps.py`: a sled whose speed is read at a point that shifts with its acceleration and with the square of it; the feedback time is 0.53 ms, measured as 0.54 ms; `dt` 0.05). The acceleration at the kept time, where the force over the mass is 3.300, for a switch located that many feedback times before it:

| Feedback times left to the kept time | Backward differences | Rates over a probe step |
| --- | --- | --- |
| 0.5 | -2.003 | 3.3015 |
| 0.9 | 2.237 | 3.3003 |
| 1.0 | 3.271 | 3.3000 |
| 1.1 | 3.303 | 3.2997 |
| 3 | 3.3032 | 3.2959 |
| 6 | 3.3032 | not used |

Compiled code and Python give the same numbers to four digits in every row. Backward differences are right from about two feedback times on, and a rate over a probe step lags a change within the step (the last rows), which is why it is used below four feedback times and not for every short step.

**A private vehicle model**, in a study of its flights with located switches on four worker processes (Python 3.14):

- Every flight completes. Before, some stopped with `TransientStepError`, after minutes each in the slower method; the study as a whole now takes a fifth of the time.
- No kept point is far from the points around it. Before, about one flight in twenty-five recorded one such point, where Newton had found a far solution of a step of about the feedback time; 5.0.1 records such points too. No short step now moves the chamber pressure by more than 0.25 %, which is what the ordinary steps of a hundredth of a second do.
- A flight has one step under four feedback times on average, and four at most.
- No step goes to the slower method any more.
- The flights of two runs of the study are the same as the same flights taken one after another in one process, to the last digit of every time and of the track compared. Before, some flights differed between two runs of the study by up to 1.8e-8 of a track's largest value.
- A flight taken twice in one process repeats to the last digit, also where a step has to start again with a new matrix. Before, such a flight differed by 2e-8 the second time.
- Six flights of an earlier revision of the model: the five without located switches are unchanged to the last digit, and the one with located switches stays within 1.1e-7 of 5.0.1 in every track.

In the 62 example scripts every saved value is the same with the rule and without it.

### Times too close to step between

A step can also come out shorter than any step can be solved over. The row of an integrated State is its change less the step times its rate, divided by the step: over a step of 2e-8 s rounding alone leaves about 1e-8 in it, the tolerance itself. Such steps came from three places: a switch located within that distance of the end of its step (the rest of the step is then that short), a switch located that soon after the start of its step, and a run of many steps whose times add up a little short of `t_final`. The run then stopped with `TransientStepError`, in 5.0.1 as well, or went on after halving the step until some step took the switch, hundreds of microseconds late.

A run now takes no step of its own choosing shorter than a millionth of `dt`, or than four times the rounding of a number divided by `rtol` (`shortest_step` in `Solvers/transient/events.py`; 1e-7 s for `dt = 0.1` and `rtol = 1e-8`). A switch found in the last of its step is taken at the end of the step, one found right after the start that much later, the step that would leave less than that before the time a run has to stop at ends there, and a step is not shortened ahead of a switch to less than that or so as to leave less. The search for a switch tries no time closer to either end of the step. Times that are given, such as the starts of commands and the times of samples, are kept as they are.

- The thirty-two cases of three scripts of the seventh review (a level that reaches its line from 1e-13 s to 3e-9 s after a kept time, a position that reaches it on the kept time, an oscillator from t = 300 to 320 with `dt = 0.001`) stopped with an error on compiled code and in Python. All of them finish, with the switch within a shortest step of where it is.
- `tests/test_step_times.py`: 33 cases on both routes; 22 of them fail with the rule switched off.
- **A private vehicle model**, in a study of ten thousand of its flights: the one flight that stopped, at a switch a few hundred-millionths of a second before a kept time, completes; 5.0.1 stops in the same flight. One more flight changed: the code before had taken one of its switches late after halving the step, on another operating system, and stopped in it on this one. The other flights give the apogee and the downrange of a run of the study on that other operating system to within 2.5e-7 (the median is 1.2e-8), which is what two systems' own rounding leaves in a flight to apogee.
- The first hundred and fifty flights of the study, and six flights of an earlier revision of the model, are the same to the last digit with the rule and without it.

### What a step is held to after a very short step

An equation counts as solved against the largest entry of its row of the iteration matrix. A matrix kept from one step size was moved to another by shifting the terms of integrated States alone. The entries a rate puts into a row, which go as one over the step size, stayed as a very short step had made them, the row scales were fitted from them again, and every later step counted as solved at its starting point: three cases of a script of the seventh review, in 5.0.1 as well.

| Case (`dt = 0.05`) | Before | Now |
| --- | --- | --- |
| Inertia of a line in a Balance, head stepped over 1e-9 s: flow at t = 1 (by hand 1.1921) | 0.3307, never moves again | 1.1921 |
| The same over 1e-7 s, compiled: largest residual of the Balance at a kept point | 9.9e-2 | below 1e-5 |
| An unknown defined as a rate, switch located 1e-7 s before a kept time: off from that rate at the end of the run | 59 % | below 1e-5 |
| Sled whose acceleration feeds back, switch 5e-7 s after a kept time: acceleration at 0.35 (force 3.6) | -16,574 in Python, -416 compiled | 3.60 |
| `Map` input at the end of its axis: another equation, `y = x * x`, off by | 5.6e-5 | below 1e-6 |

- The matrix is moved to another step size only where that is exact; where the equations hold the step size in a rate or through a component's `dt`, it is made anew (`TransientStepSolve._holds_step`, `Plan.holds_step`). A model of that kind takes a Newton iteration on a short step unless its start passes a test tightened by the proportion of the step to `dt` (`start_rtol`). A difference that lands where the model cannot be evaluated is taken the other way.
- Twenty of the script's twenty-two cases passed with this (ten did before), and all four of the `Map` script. The two left were one kept point each: an unknown defined as a rate was 2.6e-5 from that rate at the end of a step of 1e-5 s, because the row is held to the largest entry of its row at that step size, which is 5,000 times what it is at `dt`. They pass since a short step is also held to how far its unknowns still move; see "How the feedback of the rates is measured, and what a short step is held to".
- **A private vehicle model**: the same flights within 1.6e-7 in apogee and downrange (median 1.8e-8), no flight with another number of points, tracks within 2.0e-7 of 5.0.1; evaluations of a flight with located switches down by 0.4 %, its time within 1.5 % of before with the question of the last section included.
- Eight example scripts change, all in models that read a rate or the step size: by 1e-13 to 8e-8, and three by more for a reason of their own. `25sudden_valve_opening` is solved to `rtol=1e-5` and moves by 2.5e-5. In `31cruise_control` an acceleration moves by 4.0e-6: against the same model solved to `rtol=1e-12`, the track is 2.5e-6 off before and 2.8e-6 off now, in different directions. `26engine_startup` changes in two flows that are zero to rounding (1e-12).
- `tests/test_scales.py`: 22 cases.

### An equation written with the rate of its own unknown

`Balance(variable=q, function=head - R * q - L * q.derivative)` with `R = 2`, `L = 1`, `dt = 0.05`, started at 0.2: the head rises from 1 to 3 at t = 0.55, the flow then goes towards 1.5 with the time 0.5 s. A consistency solve held the rate and moved the flow, so the flow was at its steady value at once, in 5.0.1 as well. Its unknown now keeps its value there (`Solvers/transient/carried.py`).

| | Before, in Python | Before, compiled | Now, both | Exact |
| --- | --- | --- | --- | --- |
| Flow at the first point kept after the head rises (t = 0.550625), `event=True` | 1.5026 | 1.5068 | 0.3962 | 0.4015 |
| Flow at t = 1, `event=True` | 1.5011 | 1.5029 | 1.0314 | 1.0528 |
| Flow at t = 1, `sample_rate=20` (acts a step late) | 1.5009 | 1.4991 | 0.9889 | 1.0528 |
| Flow at t = 1, a Sequence on accepted values (acts a step late) | 0.9889 | 0.9889 | 0.9889 | 1.0528 |
| Flow after `initialize()` from 0.2 | 0.5000 | 0.5000 | 0.2000 | 0.2 |
| Flow at t = 1 after `initialize()`, no switch | 0.5000 | 0.5000 | 0.4554 | 0.4594 |

Compiled code and Python now give the same numbers in every row. What is left against the exact value is the error of backward Euler at this step.

- The unknown keeps its value where a small change of it moves its own equation more through the rates of a look-ahead step than directly. With `L = 2e-4` (the flow settles in a tenth of a millisecond) the flow is at 1.5 at the first point after the switch, as before.
- **A private vehicle model** reads an acceleration back into its pressures, and each of its switches asks the question of two equations. No unknown is kept (the parts through the rates are 0.1 % and 0.25 % of the direct ones), every flight is the same to the last digit as before, and a flight with located switches takes 3 to 4 % longer for the six evaluations of the question at each switch; a flight with sampled valves 8 %. Asked in compiled code it would cost about half of that; not done.
- A Sequence function and a Sensor line that read a rate read the rate of the start: fourteen of the sixteen cases of a script of the seventh review give the switch where the rate passes the line (0.24 for 0.231, the first kept time after it). The two others are a Sensor line on the rate of `x * x`, passed at 0.26: the rate of the step at 0.24 is -6.105 where the exact rate is -5.686, and the line is at -6.
- `tests/test_rate_equations.py`: 35 cases on both routes; 25 of them fail on the code before.

### How the feedback of the rates is measured, and what a short step is held to

Scripts of the seventh review on the sled of `tests/test_short_steps.py` (`dt = 0.05`; its feedback time is 0.30 ms at the start and 0.53 ms after its switch), and on the same model with the other sign, which is a plain lag.

**The measurement.** The change of the rates from one look-ahead to the next was measured against `max(|rate|, 1)`, so rates far below 1 never counted as measured, and a start that the consistency solve left where it was counted as "no feedback". Each rate is now measured against its own size (`RateContext.closing` in `Solvers/rates.py`), a measurement is kept until there is another one, and where a step shorter than a look-ahead step comes up with nothing measured, it is measured then: the rates are moved a little and two look-aheads show how the change comes back (`rates.measure`).

| Switch one feedback time before a kept time: acceleration there, against the force | Before | Now |
| --- | --- | --- |
| The model as it is | 3.3000 for 3.3 | 3.3000 for 3.3 |
| Its numbers a ten-thousandth (other units) | 24 % low | 0.06 % off |
| The same, switch 0.9 feedback times before | 39 % low | 0.09 % off |
| Feedback time measured in the other units | 0 | 0.537 ms |
| Feedback time before the first switch, no `initialize()` | 0 | measured at the first short step |

A run that never takes a short step measures nothing, and pays nothing. The 0.06 % of the other units is the tolerance: numbers far below 1 are held to `rtol` itself, not to that fraction of them.

The rates that are gone by are those that turn about from one change to the next, so that a rate that steadies its own difference does not hide one that does not, and each counts by how far it moved. A first version took the one rate that turned about most strongly. On the private vehicle model that was wrong. In one flight of three that were looked at, four of its 106 measurements had a rate that had moved a few hundredths as far as the others and came back by as much as it went, which is what the tolerances of the look-ahead and of the consistency solve leave in it. Such a rate set a feedback time up to 46 times the flight's median, every short step up to the next switch then took its rates over a look-ahead step, and that flight, of three hundred of a study, moved by 1.1e-6 in apogee. Counted by how far they moved, the rates of that flight give at most 4.7 times the median, in two measurements, and no flight of the three hundred moves by more than 1.5e-7. In the two other flights both ways stay within 1.2 times the median at every one of 104 measurements.

For the record: a step of 1.5, 2 and 3 feedback times takes its rates over a look-ahead step, and the acceleration at its end is 1.3e-3, 1.7e-3 and 2.2e-3 off, where backward differences would be 4.3e-4, 6.4e-5 and 1.2e-5 off there. That is the price of the margin of four feedback times: the feedback time is measured at one instant and changes along the run (by 1.8 times in this model).

**What a short step is held to.** `rtol` is a tolerance on the rows, each against the largest entry of its row of the iteration matrix. Where a row reads a rate, that entry goes as one over the step, so on a short step the row says little about its unknown: Newton stopped where the row was within tolerance and the unknown was not. Three things follow from it, and one remedy (`TransientStepSolve.fine`, `newton_solve`, `stepping._solve`): on a step shorter than 0.7 `dt` of a model whose equations hold the step size, on every look-ahead step, and on every substep of a chosen accuracy, Newton goes on from where the rows are within tolerance while its next step would still move an unknown by more than it may, as long as each step is smaller than the one before and leaves the rows within tolerance. What an unknown may still move by is `rtol` of its size, less in the proportion of the step to `dt`; for a substep, a thousandth of the accuracy asked for of what the unknown is judged against. Where the next step is already that small, which costs one back-substitution to know, nothing more is evaluated. The matrix of such a step is made with a difference step shortened in the proportion of the step to `dt` (`TransientStepSolve.shorter`): with the usual one, the rate in a row moved by ten thousand times its own size on a step of 5e-7 s, and the matrix described another equation.

| | Before | Now |
| --- | --- | --- |
| Rates after a switch, Python against compiled: acceleration | 4.7e-4 apart | 2.0e-8 |
| The unknown of the Balance there | 6.9e-4 apart | 4.5e-10 |
| First solve after `initialize()` against its repeats, largest of a track | 3.4e-5 | 0, to the last digit |
| The same without `initialize()` | 0 | 0 |
| A lag written with a rate, switch 5e-7 s before a kept time: acceleration there (3.2968 by hand) | 19.78 | 3.2968 |
| The same 5e-6 s before | 8.86 | 3.2968 |
| An unknown defined as a rate, at the end of a step of 1e-5 s: off from that rate | 2.6e-5 | below 1e-5 |
| Cases of the two review scripts on very short steps that pass | 20 of 22, 12 of 24 | 22 of 22, 24 of 24 |

Two more things were found on the way. The steps of a compiled solve that come before its first stretch of plain steps were solved with every row counted against 1, not against the entries of its row, so a first solve after `initialize()` differed from its repeats. And what a step is held to was decided before its rows were first evaluated, when it is not yet known whether they read a rate: a first solve and its repeats decided differently. It is now decided after that evaluation.

A look-ahead step was first given one more Newton step whatever it had reached. That closed the gap between the routes as well, and cost 3.5 % more evaluations of the private model in a flight with located switches. Going on only where the next step still counts costs 0.4 % more than none at all.

**Steps of a chosen accuracy.** Substeps were plain backward differences however short, and substeps shorter than the feedback time magnify what the start leaves open. No substep is now shorter than four feedback times (`least_substep` in `Solvers/transient/accurate.py`); a stretch that would need shorter ones is followed as closely as these reach and reported, and one too short to be cut in two is one backward Euler step with its rates over a look-ahead step.

| Worst acceleration at a kept point, against the force there | Before | Now, both routes |
| --- | --- | --- |
| No switch, `accuracy=1e-5`, compiled | -420 for 1.2, no warning | 1.2043 for 1.2, warning |
| No switch, `accuracy=1e-5`, Python | -2.67 for 1.2, warning | 1.2043 for 1.2, warning |
| Switch one feedback time before a kept time, `accuracy=1e-3`, compiled | -27 for 3.9 | 1.2043 for 1.2, warning |
| The same in Python | 5,531 for 4.5, no warning | 1.2043 for 1.2, warning |
| No switch, `accuracy=1e-5`: steps taken, stretches reported; Python, compiled | 214 and 1; 661 and 6 (after the first fix) | 83 and 1; 83 and 1 |

The slow solution of the model has the acceleration 0.1 % above the force, and the first kept point carries what the given start leaves open (an unknown given as 0 that belongs at 3e-4), which is what the warning is about; with `initialize()` first the acceleration there is 1.2013 and there is no warning. The last row is what the substeps' tolerance on the rows did: with a momentum of 1,000 in the rate, it left 3e-7 in an unknown that is judged to 1e-8, the two routes stopped at different points, and what they left decided which steps were taken. With the substeps solved as above the two routes take the same steps and agree to 5e-10 in the acceleration.

- **A private vehicle model**: tracks of three flights within 1.6e-7, 1.6e-7 and 2.1e-7 of 5.0.1, a repeat the same as the first solve to the last digit, and three hundred flights of a study within 1.5e-7 in apogee and downrange of the same flights before (median 1.8e-8), with no other number of points. A flight with located switches needs 0.4 % more evaluations of the model than before this section, and its time could not be told apart from before within the 2 % that the machine's timings moved by that hour. With `accuracy`, the flight with sampled valves takes the same steps at 1e-4 and 1 % more at 1e-6, in the same time.
- Found with a component of `tests/test_scales.py`: after a step that had to be taken in Python, the compiled loop went on with the step size of that step in what components read as `self.dt`, for the rest of the run. It is set when the loop starts.
- Four passes over the 62 example scripts. Against the same pass before this section, five scripts change in the first pass and six in the second, all of them models that read a rate, by 2e-13 to 1.1e-7 of a track's largest value (`vehicle.py` 8.2e-8 and 1.1e-7, `17balloon` 1.5e-10, `31cruise_control` 5.5e-10, `26engine_startup` 1.8e-12, `6bang_bang_control` 2e-13). The sixth, `28reaction_control`, was solved in Python in one second pass and on compiled code in the other, and differs by 1.6e-8 for that. The third and fourth passes give the same values as each other but for one script at 5e-11, which also changed its route.
- `tests/test_feedback.py`: 45 cases; 23 of them fail on the code before this section. `tests/test_scales.py`: 44 cases, 22 of them new; 7 of those fail on the code before.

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

The last two are at the level where 5.0.1 changes its own answer when its inputs move in the thirteenth digit. Every other example is within 1e-6. Of the 56 scripts that track values, 34 are identical to the last bit (Python 3.13, before the last changes; of the 45 in the table above, measured again, 23 are).

### Four more private models

The owner's four other models were added as baselines next to the examples and the private vehicle model: two transient models with located switches (one on a property package, one on property maps), a transient model with a custom component on a property package, and a steady model. Each was solved on 5.0.1 and on this code (Python 3.14). "Corrected 5.0.1" is 5.0.1 with every Lookup result worked out from the inputs it has at that moment, never taken from an earlier evaluation.

| Model | First solve | Repeat in a study | Largest track difference from released 5.0.1 | From corrected 5.0.1 |
| --- | --- | --- | --- | --- |
| Transient, property package, switches | 1.7x | 3.2x | 1.0 (a valve state), 0.18 in a ratio of flows | 9.3e-9 |
| The same with more switches | 1.7x | 3.0x | 1.0, 0.14 | 1.9e-8 |
| Transient, property maps, switches | 2.6x | 71x | 2.6e-8 | |
| Transient, custom component, property package | 1.0x | 3.8x | 1.3e-2, at the first kept point only | 0.0 in Python, 1.5e-6 on compiled code |
| Steady | 1.1x | 1.4x | 0.0 | |

What the differences are:

- **5.0.1 starts two of these models from results of a trial point.** A volume takes its pressure, temperature and density from a Lookup on a property package. After the first evaluations 5.0.1 puts the States back and leaves the package's object where a trial point had moved it, so the first kept row holds a density that is not the package's density at that row's own pressure and temperature (6e-4 apart), and the mass the run integrates from is that density times the volume. Every track then differs, by up to 18 % in the first second, and a relief valve opens a step earlier. With the Lookup results worked out afresh 5.0.1 gives this code's tracks to 2e-8. The repeat of 5.0.1's own solve after `Network.restore()` stops with an error in both models; here it repeats.
- **In the third of them only the first kept row differs**, for the same reason: 5.0.1 records a saturation temperature that is not the package's at the pressure in the same row. Every later row is the same to the last digit.
- **Compiled against Python, 1.5e-6 in that model.** Solved with `rtol=1e-12`, 5.0.1 and compiled code agree to 1.4e-10: the equations are the same. At the default tolerance 5.0.1 is 1.3e-6 from that solution and compiled code 1.35e-6: a mass fraction that has decayed to 1e-11 is held to 1e-6 by either, and the flow through a vent that depends on a small pressure difference follows it. The two routes differ by what the tolerance leaves in each. Compiled code moves by 2e-6 when every number moves in the thirteenth digit, 5.0.1 by 2.5e-10: its iterates end further below the tolerance here.
- **A fault of this code that these models showed, now fixed:** a run that a Sequence abort stopped after compiled steps recorded its last point before the abort was noted, so `save()` after the solve stopped with "changed since the successful solve" (`history="full"`). The abort is now part of the point the run stops at (`tests/test_switching.py`).
- What runs in Python in them: the functions of Lookups on the property package, and in one model three Lookups whose own plain functions return a dictionary of numbers. The package takes 75 to 87 % of a repeat; FullFlow's own share of the repeat is 13 to 25 %.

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

A solve whose forecast sits at the edge of rule 2 goes either way from run to run. `16piston_cylinder` is the one example there: on a first run ever its first solve took 0.37 s when the code was made after the first steps and 0.79 to 0.81 s when it was not, which is 5.0.1's time. Five of nine such runs took the slower way. Its later runs start on compiled code, 0.15 s.

A first solve and a later solve of the same network agree to rounding when one ran in Python and the other on compiled code: identical for most examples, 4e-9 for `6bang_bang_control`, 1.8e-6 for `25sudden_valve_opening`. Two solves on the same code are identical, as before.

### What a build costs

| First solve, first run ever, code made at the start | 5.0.1 | Compiled before the first step, as it first was | Quick build, nothing left behind, one discarded pass | Now |
| --- | --- | --- | --- | --- |
| `33predator_prey` | 1.59 s | 1.02 s | 0.41 s | 0.21 s |
| `21gas_turbine` | 1.17 s | 0.96 s | 0.49 s | 0.27 s |
| `18relief_valve` | 0.97 s | - | 0.50 s | 0.29 s |
| `32stock_market` | 2.08 s | - | 0.46 s | 0.26 s |
| A private vehicle model, against 5.0.1 | 1.0x | 1.3x | 3.1x | 3.9x |

What was done, in order:

1. **A quick build first.** The first code of a model is made with next to no optimizing, and the faster code only when it will pay. For this the two kinds of code must agree to the last bit, and at first they did not: an optimized build replaced `sin` and `cos` of one angle by one routine that gives other last digits. Compiled code now calls the C library's routines, the ones Python's `math` calls, under names of FullFlow's own that the optimizer knows nothing about.
2. **Nothing left behind by a build.** A build kept hundreds of thousands of objects alive for the life of the model, through the saved errors of branches that could not be compiled, and Python's garbage collector spent a fifth of a first solve of the private model looking through them.
3. **Parsed source let go when a solve ends.** The source files a build reads were kept parsed for the life of the process: 60,000 syntax nodes for a small example. A first transient solve of `linearization/2transient` left 102,000 objects behind (5.0.1: 3,500) and now leaves 27,000, the functions it read. On the private model what is left behind fell to under two fifths, and a full pass of Python's garbage collector in its process takes a little over half as long.
4. **No range check for a loop's counter.** A counter that runs from 0 to the length of the array it indexes cannot be out of range. The step loop is written with such loops; its code went from 24,900 instructions to 5,000, and reading it from 0.21 s to 0.15 s.
5. **A loop read once.** The names a loop changes, and their types, decide its code. They were found by a pass through the loop whose code was thrown away. Now the names the loop's statements assign are taken, each with the type it comes in with, and the pass made for them is kept when it shows that they were the right ones: 179 of the step loop's 187 loops. Reading the step loop went from 0.15 s to 0.09 s.
6. **A function parsed from its own lines.** A function was looked up in the parsed file it lives in, and the step loop's files are thousands of lines. Its own lines are parsed now; only a lambda still needs the whole file. 0.03 s for a small model.
7. **The same code at every run.** Two places took names or States in the order of a set, which is another order in every process, so the same model became other code at each run and its kept code was never found again: the slots of steps that run in Python, and, after change 5, the names a loop carries. Both follow the order of the network or of the function now, and a test compiles one model under three hash seeds.
8. **Accepting a step read once.** The compiled loop and the steps Python directs each had their own code for what follows an accepted step, read from the model twice. The loop now calls the three functions the directed steps call. First solves of the examples that are compiled on a first run ever became 2% to 12% shorter, with the same numbers.
9. **Every loop of the step code read once.** The guess of change 5 was still wrong for two kinds of name: one that is assigned only on the way out of a loop, ahead of a `break`, which is not carried from one pass to the next, and a number that starts as a plain `0.0` and is then given numbers out of arrays, which changes its kind. Names assigned only ahead of a `break`, a `return` or a `raise` are left out of the guess (`reader._assigned`), and the step code starts such numbers as a number of an array is (`drivers.zero`). The code of a step that is not plain also holds its Newton iteration once now, where beginning again with a new matrix had it twice. For a small model (`31cruise_control`), reading the code of such a step went from 0.12 s to 0.08 s, after the work on short steps had brought it to 0.17 s, and all its step code from 0.24 s to 0.20 s. The first solve of the private vehicle model on a first run ever is 3 to 5 % shorter than before the work on short steps and 10 to 12 % shorter than with it. Every flight is the same to the last digit. `tests/test_loops.py` holds it: no loop of the three step programs is read twice.
10. **First builds by where the time goes, and faster code made beside the solves.** The first build did nothing to make code fast, and a large model then ran its first solve, and the first solves of a study, about twice as long as it needs to. The rows of a model now get a tidy first build: three cheap passes (values kept in registers, simple rewrites, jumps that lead nowhere taken out) and machine code made with some care. The step loops and the other entries keep the quick build, since a small model has nothing to gain from more in a first solve. The faster code is then made part by part. Each function counts what it has lost (the rows count their own evaluations, so that a step loop is not charged for the rows it calls), and its thorough build is asked for when that reaches a tenth of the time the build takes, once the model is solved a second time, or half of it within one solve. The build is made on a thread of its own, which needs Python only between LLVM's pieces of work, and the solve takes the code up at the next place where no compiled code is running. A build that a solve itself is waiting for goes first. Nothing is asked for where a solve ends, and in the middle of a first solve only what the solve is expected to outlast, so a script that solves once does not wait at its end. Before a fork and when Python exits the thread stops after the piece it is at and ends; after a fork another thread goes on with the build where the first one stopped. One process of several makes a given build (`cache.claim`, said again between the pieces and taken over from a process that is gone), and the others take it from the folder. See the table below.

11. **What reading a model leaves behind, kept between runs.** A later run still read the model to know its program text, and reading was most of what it waited for before its first step. What the read leaves behind is now kept in the folder of compiled code: the text, the place of every value in the buffers, every assumption the code makes, the tables it carries, and what was learned of each step; first for the rows of the model, then for every entry of the step loop, each under a name made of everything that was kept or taken before it, so that an entry finds the layout it was read into. Each object the read touched is named by the way to it from where the read starts: an attribute of a component, an item of a list, a name of a module. A model of the same make follows the ways in its own objects, compares the class of each object it comes to, sees that no two ways meet in one object, makes every assumption again on what it found and compares what each holds with what was written down. Only when all of it holds is anything bound; one difference, and the model is read as before. Kept machine code is also loaded without parsing its program text, which was five sixths of what loading took. A script that solves once still runs on the code that is made first at every run: remembering between runs what that code lost, and finishing the faster code where a run ends once the loss had added up, was built and taken out again after the twelfth review (a run waited 22 s at its end where 3.5 s were expected, for a gain of 0.15 s a run on the private model).

What reading a model leaves behind, for the private vehicle model's own flight script on Python 3.14, measured back to back with the code before, against 5.0.1 in the same hour:

| | Before | Now |
| --- | --- | --- |
| `initialize()` on a later run | as before this table | 0.24 of the time |
| Initialize and first solve, first run ever | 25x | 26x, the same within the noise |
| Initialize and first solve, a later run of a script that solves once | 42x to 44x | 73x to 76x |
| The whole script with its step table, statistics and file, a later run | as before this table | 0.72 to 0.74 of the time |

The two shorter flights of the table at the top, on later runs: 18.6x for flight a where it was 6.2x, 91x for flight d where it was 33x; every saved number of both is the same to the last bit as before. Keeping what the read left behind takes 3% of a first run ever. A later run takes the rows in a seventh of the time reading them took and the twelve entries of the step loop in an eighth.

How it was checked: beside every program that is made with what was kept, a second one is read with nothing kept, and every entry the solver asks for is asked of both; after the rows and after each entry the two are compared, the code by the name of its text, and every slot, assumption, table and count of the layout. In the quick tests 351 programs and 1,713 entries were taken from what was kept, and none differed from what a read gives; for the private model, the rows and all twelve entries. Two faults were found this way while the rows were built, and are tests now: a dictionary or a list of a class of its own counted as the object it is and not by what it holds, so that a change inside it went unseen; and a built-in function under a name of the model's module was found by where it lay, so that another function under the same name was taken for it. `tests/test_images.py` (39) holds a model built twice and a script run in three processes with every kind of change in between: a number, a number in a list or a table, a table of another length, an object of another class, a function given or written again, a number or a built-in function of the module, two inputs that are one State or two, another choice of what is tracked, a rate tracked later, and two States without a name that only the entry's own arguments tell apart. Each check was taken out in turn to see that a test notices: three of six are noticed (what a value holds, which object an attribute holds, what an entry is given), and the other three (the class of an object, two ways that meet in one object, a layout that grew by something unknown) are each backed by a second check that refuses the same models.

Not kept, and read at every run as before: a model with a component or a function that runs in Python, and a model with values that are read as the code runs. Where a run made its code once more although an earlier run had made it, as after a new FullFlow, its time is no longer taken for the time of a run on compiled code: one of the examples was sent back to Python that way, at half the speed, until a second such run in a row says that this is what the script's runs do.

First builds by where the time goes, for the private vehicle model's own flight script on Python 3.14, measured back to back with the code before, against 5.0.1:

| | Before | Now |
| --- | --- | --- |
| Initialize and first solve, first run ever | 23x | 28x |
| Initialize and first solve, a later run of a script that solves once | 32x | 45x |
| Second solve of a study | 24x (it carried all of the faster code's build) | 108x |
| Fifth and later solves of a study | 164x to 169x (from the third on) | the same, within the noise of the measurement |

A whole study on a first run ever, from the start of `initialize()` to the end of its last solve, takes 0.57 of the time before with two solves, 0.69 with five, 0.78 with ten and 0.93 with thirty. A small study of that model in four processes takes 0.83 of the time before on a first run ever and 1.02 on later runs; one flight with the step table, statistics and a file, as a whole script, 0.94 and 0.84. The examples' first solves, over four passes each: every saved value is the same as before, but for one example whose first solve sits at the line between Python and compiled code and took the other side in one pass (`28reaction_control`, see "When code is made"); the sums of the first solves moved with the machine, by as much as the examples that never run compiled code did. With llvmlite 0.44, which has not all three passes under its new pass manager, its older one runs them.

Tests: `tests/test_quick.py` (39): which part gets which first build, builds taken up from the thread, no build asked for where a solve ends, a build that fails on the thread, a process without threads, a fork and an exit in the middle of a build, one process making what several want, and the cases of the ninth review below.

The ninth review looked at the thread with nine scripts. None gave a wrong number; what they found, and what is so now:

| Found | Before | Now |
| --- | --- | --- |
| Ctrl-C at the moment a finished build is put in place | a step loop went on calling the rows at the address of code that was let go: the next solve of the session ended the process | the old code is kept until every function is called at its new address and every caller is pointed there, and what an interrupt left undone is done before the interrupt goes on its way |
| Ctrl-C while a fork waits for the thread | the fork went ahead in the middle of LLVM's work: the child hung at its first model, and the thread then used a whole processor core for ever | the wait is not cut short, and the interrupt reaches the script when the fork is over |
| A process that starts a forked worker for each sample | each fork waited half a second, and the build began again from its start after every one and was never made | 2 ms a fork, and the build goes on where it stopped |
| Taking up a finished build while the thread makes the next | the solve stood still for up to 0.35 s: asking for the new code's addresses and letting the old code go both need LLVM, which lets one thread in at a time | 3 ms: the addresses are found on the thread, and the old code is let go of there |
| Two networks of one make in one process | the second never got its faster code | each gets its own |
| A study over models of different makes | every build asked for was made and held after its model was gone (148 MB over 40 models) | a build whose model is gone is not made, and none is held; a network that was solved is no longer held by its last solve either |
| A pool that ends its workers in the middle of a build | the claim of a worker that was gone held every other process on its first builds for two minutes | a claim names its process and is taken over at once from one that is gone, and after 20 s without being said again |
| A script that solves once | waited up to 0.22 s at its end for a build begun in the middle of its solve | no wait in the review's nine lengths of solve: such a build is asked for only where the solve is expected to outlast it |
| A track that holds a complex number at the steps Python takes | written from columns it was another dataset than from rows | left to the rows |

The tenth review found nine more, again with no wrong number, three of them made by the mending of the ninth: a solve's own builds were put ahead of the thread with a lock held from the start of the solve to its first step, and the model's own code runs in that stretch. Two solves in two threads could then wait for each other for ever, and a fork or the end of the process in that stretch waited a minute for the thread. No lock says it now: the thread looks at how many builds of solves are under way and begins no piece while there is one, nor for three tenths of a second after. The others: a study that makes its model anew for each sample never came to its faster code, since the build was given up with the model (it is made all the same now, once, and the next model of the make starts on it); Ctrl-C at the last two lines of putting a build in place came out as a `TypeError`, and between taking a build and putting it in place lost the build for good (it stays with its function until it is in place); what a signal raised while a fork waited for the thread, other than Ctrl-C, was lost (it is raised in the thread that forked, a moment after the fork); the claim of a process that had ended and was not yet waited for by its parent, or of an earlier process with the same number, held the others up for twenty seconds (a claim says when its process began, and one that has ended holds none).

The eleventh review found nine more in the same places, none with a wrong number:

| Case | Before | Now |
| --- | --- | --- |
| A study over models of many makes | the builds of models that were gone all waited and were all made, long after the study | sixteen wait at most, the newest; the others are let go of |
| A model made anew while the build of the one before it is under way | the thread went round with a whole processor for twenty seconds, and the build stood still | one build for one piece of code, whoever asks |
| What a signal handler raises while a fork waits for the thread | raised later as another error of the same name, without what it held (an exit status, an error number), twice for Ctrl-C with a handler of the script's own, or not at all | the signals are held back for the wait and sent again after the fork: the handler runs once, where it can raise, also while the script waits for its child |
| Solves in two threads with a component in Python | every model that was solved stayed in a list for good, and Ctrl-C could end the other thread's solve | no list: Ctrl-C is held back while such code runs, and raised in the main thread when it has returned |
| Another library's hook for what Python cannot raise | forgotten, or still called after it was taken out | FullFlow has no such hook |
| Ctrl-C right after one of three calls (a count, the garbage collector's switch) | no thorough builds, or no garbage collector, for the rest of the process | each is undone by the `finally` it stands in |
| A study that starts a process for each sample | every process began the build and gave it up when it ended: never on thorough code | the second process that would give it up finishes it first, once |
| A folder that may not be looked into, on Python 3.11 to 3.13 | every build on the thread failed | such a folder holds nothing |


Still so: a script whose only solve is stopped early, just after a build was begun in the middle of it, waits for that piece of LLVM's work when it ends, 0.13 to 0.16 s in the review's script. And a model of another make whose first solve begins while the thread is in the middle of a piece of LLVM's work waits for that piece, once, since LLVM lets one thread in at a time. That is up to a second after a model as large as the review's (a chain of 300 cells in one function; 1.26 s where 0.31 s is the solve alone), and nothing for a script with one model.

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

### One step program for every model

The loop of plain steps, the single steps and the consistency solve are the same work whatever the model. They were read and compiled for each model all the same, because a model's plan, 65 numbers and tables, was written into their code as constants: 0.17 to 0.26 s, three quarters of a small model's first build.

They are one program now (`Engine/compiler/kernel.py`). It is read once, with nothing known of any model: what the loop has to know, how many unknowns there are and where each number lies, it reads from cells when it runs, a model's rows and its other functions are called by name, and the loop's own arrays have places in a buffer whose size is worked out for the model. Its helpers are functions of their own, called and not written into each caller, so the three entries are 7,400 lines of program text where each of them had 7,000. The text comes with the package (`Solvers/transient/stepping.code`, 45 kB), and is used while the files it was read from are as they were. A model then needs none of it read: its cells are filled, and the program is pointed at its functions. LLVM makes the program's machine code once in a folder, in 0.025 s, and every later model there loads it.

First solve of a script on its first run ever, where code is made in it. Python 3.14, the median of three, the code before and the code now in turn, each in a folder that holds nothing:

| First solve, first run ever | Before | Now | Now, in a folder where any model was solved before |
| --- | --- | --- | --- |
| `33predator_prey` | 0.247 s | 0.108 s | 0.083 s |
| `31cruise_control` | 0.272 s | 0.129 s | |
| `18relief_valve` | 0.343 s | 0.136 s | 0.112 s |
| `21gas_turbine` | 0.318 s | 0.178 s | |
| `32stock_market` | 0.313 s | 0.163 s | |
| `16piston_cylinder` | 0.445 s | 0.226 s | |
| `vehicle.py`, `initialize()` and `solve()` | 1.08 s | 0.81 s | |
| A private vehicle model, `initialize()` and its flight | 1.0 | 0.88 of the time | |

The target of the list was 0.1 s or less for a small model. It is met where the folder holds the program's machine code, which the first compiled solve in a folder leaves there, and missed by 0.008 s in a folder that holds nothing. Where the 0.108 s of `33predator_prey` go: LLVM for the step program 0.025 s; importing the compiler and LLVM 0.018 s; reading the model's rows 0.016 s; its seven small entries 0.011 s to read and 0.010 s for LLVM, a millisecond of that for each being what LLVM takes for any program however small; LLVM for the rows 0.005 s; the 6,000 steps 0.008 s; three steps in Python before the code is made 0.003 s.

All the examples' first solves, one run each in the same hour, with the examples in their folders as they come (the first script of a folder that is compiled makes the program's machine code, the others load it): the sum went from 51.8 s to 47.3 s. Of the first solves that are compiled on a first run ever, thirteen took 0.87 to 0.27 of the time; `16piston_cylinder`, at 0.27, had gone the slower of its two ways before. `19combustion_nozzle`, `2node_inertia`, `testing/1test_data_anchoring` and `vehicle.py` took 0.94 to 1.02 of it in that pass. The solves that stay in Python took what they took, the largest difference being 9% of 0.10 s. `vehicle.py` and `16piston_cylinder` go one of two ways on a first run ever, as before; see "When code is made".

Later runs take what they took: the three loops were loaded without being read there already. For a private vehicle model, `initialize()` and the first solve of a later run are each within 2% of what they were, four runs in turn.

Repeats on the faster code are the same but for the smallest models: `33predator_prey` 4.83 ms before and 5.15 ms now for its 6,000 steps (the least of 40 repeats, three times in turn), and, as the reviewer measured, a model of one equation 0.80 and 0.88 ms for 2,000 steps. From about nine unknowns up the two are equal. The faster code of the step program is made once for all models, so it cannot be made around one model's numbers, as each model's own loop was.

How it was checked:

- Every example of every group and `vehicle.py`, with code made at the first solve and built thoroughly, on the code before and the code now: every saved number the same to the last bit. In the examples' first runs as a user makes them, 38 of 39 are the same to the last bit; `vehicle.py` took the other of its two ways in that pass (7e-8).
- A chain of 5, 60, 70, 100, 130, 170 and 200 coupled cells: the same to the last bit. The update of the step matrix adds products of arrays, and compiled code adds them in NumPy's order, which is another above 64 and above 128 numbers; the one program does so for whatever number it is given (`stepping._sum`).
- A private vehicle model: its flight with located switches, three runs each: every saved series the same to the last bit, with the same counts of steps and evaluations.
- `30monte_carlo` gives the same file where every worker makes its code at its first solve. Left to themselves the workers decide by measured times, and two samples of twelve came out 1.5e-8 apart in one pair of runs, as two runs of one code can.
- `tests/test_kernel.py` (27): the program that is kept is the one reading gives; a program of other files, of other bytes, or with other shapes of its arrays is not taken; no model waits for the step code to be read; without the kept program the code is read once and kept in the folder; text that LLVM does not take is read instead; two models in one process each call their own rows, on first builds and on the faster code; two step loops of one model each read their own plan; what the cells hold; long sums in NumPy's order; models of 3, 70 and 140 unknowns against backward Euler worked out with NumPy.

One reviewer who did not write it looked for wrong numbers with some forty scripts. None came from the step program: models of 1 to 200 unknowns, three histories and `accuracy`, Sequences of every kind, a component in Python, studies, copies, forks, a damaged or missing kept program, a folder that may not be written. What the review found, and what is so now:

| Found | Before the review | Now |
| --- | --- | --- |
| The name a program's code is kept under was remembered for the next call, in one place for the thread of the script and the thread that makes the faster code | where the two named programs at the same moment, one could be given the other's name: forced, a small program was given the step program's name and the process ended; unforced, a wrong name in three of five runs of models of 120 to 210 unknowns made one after another, with no wrong code loaded | each call keeps to the names of its own text; a test names two programs at once |
| The expected time of a build, lowered to what a build takes now | `testing/3sequences_and_commands` made code for a run that its Sequence ends early: 0.32 s where it took 0.13 s. `13heat_exchanger`, with 878 States and attributes and given a longer run, stayed in Python where it had been compiled: 1.64 s where it took 0.97 s | the expected time is what it was. What a build takes goes by more than the count of States (0.3 s for a model with 21 of them and many Sequences), so a better forecast is left to the item of the list that takes the choice off the clock |
| A change of four bytes in the head of the kept program, where it says how long the loop's own arrays are | taken, and two arrays lay in the same place: values off by 2.3e-9 | the head says a digest of everything the file holds |

The review also showed that the code before was the one at fault where two functions asked for the faster code of one program: both were given one loaded program, which is pointed at what one of them calls. With builds forced at once it gave other numbers after the swap and once ended with a corrupted heap. With one step program for every model that would have let two models call each other's rows; each function that asks now gets code of its own, loaded from what the one build left (`background._finish`).

Tried, and not kept:

- **Making the step program's machine code on a thread while the model is read.** LLVM lets one thread in at a time, and reading a model asks LLVM for small things too, so the script's thread waited for the other. 0 to 5 ms of 25 were gained, for a thread at every first solve in an empty folder.
- **A lower expected time of a build**; see the table above.

Not done:

- The small entries of a model as one program. Each is a program of its own, and LLVM takes a millisecond for any program: 7 to 10 ms of a small model's first solve. An entry that has nothing to do, as the one for commands in a model without a Sequence, is made all the same.
- The faster code of the step program made around one model's numbers, for a study of a very small model: its cells given to LLVM as constants would give back the 3 to 11%.
- Three functions of the loop, each with a loaded program of its own: 1.3 MB for each live small model where it was 0.7 MB.

### What is not done, and what it would give

- **One step loop for all models:** done; see above.
- **The loop of special steps made when one is needed.** A first solve with no switch in it would save the 30% above. The loop is used at the start of every later solve, so it would be made then.
- **The private model read once:** done. Seven of the nine reads and writes that the trace of one evaluation missed were those of Sequences, whose inputs and command targets are known without any evaluation. With them in the order from the start the model is read once on a first run ever, and its first solve there takes 0.91 of the time: 29x of 5.0.1 where it was 26x.
- **A leaner writer of program text:** as before, not done. A whole model kept between runs is done; see change 11 above.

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

The solver's view of the network is now kept between solves. Each solve looked through the whole network twice, before and after its components prepare themselves; a solve now takes over what the last one found while the components, balances and States hold the objects they held and declare the unknowns they declared (`RuntimeCache.again`). A steady private model that is restored and solved again and again takes 34 ms a solve where it took 44 ms, with every number the same; 5.0.1 takes 102 ms. `steady_state/8turbopump` takes 1.4 ms where it took 1.8 ms. A model whose components bind a formula anew after every restore, as the built-in flow components do for an area that was left out, holds other objects at every solve and is looked through as before; nothing is gained there and nothing is lost.

Not done: the steady Newton loop in compiled code. With the view kept, what is left of the private model's repeated solve is, by a profile: the functions of its own that run in Python and that the rows call 154 times a solve (a quarter of the solve); taking over the view, with the one evaluation in Python that finds the equations (a quarter); the copy of the solved point that `save()` and `linearize()` start from (a seventh); Newton's steps, matrices and polish in Python (a tenth). A compiled loop would take that last tenth and nothing else, so it is not where a steady solve's time is.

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

A whole run of the private vehicle model's own flight script, which prints the step table and the statistics and writes a tracked history to a file, takes 19 times less than with 5.0.1 on a first run ever and 28 times less on later runs; without the imports and the building of the model, which FullFlow does not decide, `initialize()` and `solve()` together take 28 and 45 times less. Of what `solve()` took on a later run, a quarter was writing the file: the tracked values of compiled steps are kept a column at a time, and were taken apart into one row for each value at each time and put together again for the file. Tracks of numbers and of arrays of numbers are now written from their columns (`HDF5.track_columns`), which takes 0.3 of the time for that model's 75 tracks, and gives the same file but for the time stamps in it (`tests/test_files.py`, 4). Printing the summary of a verbose solve, a table of every value of the model, takes as long as it did in 5.0.1.

## The four bugs

**A step that fails when a value jumps up from zero.** The example of `TODO.md` stops with `TransientStepError` in 5.0.1 and ended that way on this branch, after 1,152 evaluations. It now ends at -14.28571428571427, in Python and on compiled code, with every step the size that was asked for and no warning; the whole solve makes 1,186 evaluations, 1,155 of them in the step with the jump.

The error of an integrated equation is divided by a size: the largest of the new value, the stored one, the change over the step, and 1. Four ways of changing that size were measured, and the first three were given up:

| The size | What it did |
| --- | --- |
| Without the new value | Solved the example. A small test model, a pressure filling through a valve, then took 5 evaluations a step where it takes 4: the size moves from step to step with the stored value, so a matrix kept from the step before no longer fits, and the first Newton step with it brings the error from 0.87 to 3.5e-2 where it brought it to 5.8e-4. The private flight with located switches moved by 1.85e-6 of a track's peak against 5.0.1, which is over the target. |
| The new value counted up to the stored value plus the change | Solved the example, and the private flight was 1.6e-7 of a peak from 5.0.1. But the first look ahead for the rates stopped (`Rate probe failed at t=0`) in a model that 5.0.1 solves, a total of an unknown and the rate of `1000 sin(0.5 t + 0.3)` that leaks with the unknown: the size then grows with a guess through the change, and Newton's first step goes the wrong way. |
| The new value counted up to twice the larger of the two, and only on their side of zero | Solved the example and that model, with the private flight 3.0e-7 of a peak from 5.0.1. The reviewer then ran 1,500 random models of one unknown: 35 that failed before solved, and 14 that solved before failed. In one that took 72 evaluations it took 2,137, with 8 fallbacks and a step cut short: `total = 14 x + jump` with `d(total)/dt = -10 jump - 1000 x` and `jump` going from 0 to 200. Where the change passes through zero between the first guess and the solution the size falls to 1 while the new value is still far off, and the error rises on the way to the solution. |
| As it was, and a last try with sizes that do not move | Kept. See below. |

No size that depends on the guess did all of it: one that leaves the new value out makes kept matrices go stale and moves results, and one that caps it has a place where it gives way too early. So the size stays, and with it every step that was solved before. A step that no size was solved for, after the eight halvings, is solved once more as it was asked for, in two parts: first with the size of each integrated equation kept as it is at the step's start, which does not move with the guess, and then the usual way from the point that gives, where no integrated value is far from where its equation wants it. The step is accepted by the usual solver, to the usual tolerance. Python does the first part, with the general solver. The first look ahead for the rates has the same second try, and with it three models of a total that holds a large rate, which stopped with `Rate probe failed at t=0` before, are solved (`tests/test_jumps.py`).

The first part was at first one solve with the stored value alone as the size, or 1 where that is less, and its answer was taken as it was. With the masses of the rocket below in milligrams the stored momentum is zero, the size was 1, and the equation was asked to meet 1e-8 of 1 where its terms are 1e8 and more: no solver can, and the run ended with a warning and a velocity of 10.61934783 where 10.61924676 is right, at a step of 0.005 s. The reviewer found that. The sizes of the step's start are of the order of the terms in any units.

What did not change, measured on the commit before the four and on the commit after:

- Every saved series of all 62 example scripts (74 solves) is the same to the last digit, in a first run as a user makes it and on the faster code of a study, but for the two examples with the actuator, below.
- A flight of the private model with located switches, and a study of 12 flights of it (restore, other inputs, `initialize()`, solve), are the same to the last digit.
- The reviewer's 1,500 random models of one unknown, run again on the two commits: none that was solved before fails, every model that is solved on both takes the same evaluations, and of the 65 that failed before 50 are solved in Python and 51 on compiled code; 15 fail on both.

**The same with `accuracy`.** A run with `accuracy` takes each step as several substeps, and those did not get the last try: in a model whose integrated value jumps at every step, each failed down to the smallest step, and the stretch was then taken as one backward Euler step with a warning. A substep that Newton cannot solve is now taken at once with the stored value alone as the size, where the new value is what sets the size: larger than the stored value, the change over the step and 1. On compiled code such a substep is handed to the general solver; the change is worked back from the row there, so that a substep is handed over only where the same test can hold.

| | Before | Now |
| --- | --- | --- |
| The ramp of `TODO.md`, `accuracy=1e-5` | -357.1429 after 637,911 evaluations and 48 s, missed in 383 stretches | -357.1428571428584 after 132 evaluations and 0.03 s (121 on compiled code), no warning |
| The rocket, `accuracy=1e-5` | a mass of 146.125 and a velocity of 11.2688, missed in 1 stretch | 146.5 and 10.619247, where 146.5 and 10.61924676 are exact; 445 evaluations (583 on compiled code), no warning |
| The rocket in milligrams, in steps of 0.005 s, `accuracy=1e-5` | 10.61924677 after 20,872 evaluations | 10.61924677 after 3,466 (4,658 on compiled code) |

The test was first "more than twice the largest of the three". The rocket starts its first stretch with a momentum between one and two times the change, which goes the other way, and was missed. A narrower test, which also asks that Newton's step from the new value would pass zero or that the equation wants a value on the other side of zero, gave the same results as the plain one on the two examples, on 148 other random models and on the private flight, and was not kept: the plain one takes in more, and nothing was found that it costs.

Random models of two kinds, a total that a schedule ramps and a body whose momentum holds the rate of a tank, each solved without `accuracy`, with 1e-4 and with 1e-6, against answers worked out with SciPy to eleven digits:

| | Models | With the factor of 2 | Now |
| --- | --- | --- | --- |
| In Python | 187 | at 1e-4: 5 right with a warning. At 1e-6: 3 wrong with a warning, 3 right with one | all right, no warning; a fifth fewer evaluations |
| On compiled code | 216 and 89 | at 1e-4: 1 wrong and 9 right with a warning. At 1e-6: 10 wrong with a warning, 1 right with one | all right, no warning |

Without `accuracy`, the models give the numbers they gave to the last digit, but for the 3 of 410 that need the last try, which differ by 3e-11 of the value at most, and 2 whose values run away. The private flight with located switches is the same to the last digit without `accuracy` and with it at 1e-4, and so is a study of 12 flights; every saved series of the 62 example scripts is the same to the last digit as before this last change.

The one reviewer of these changes ran 26 more models of other kinds against SciPy on both routes (two totals that jump at once or in turn, a second stored quantity on the same tank, valves that open, close and open again, located and sampled valves, stored values of 1e-9 and 1e9, other units): 25 within 20 times the accuracy asked, with no warning, and with a second solve after `Network.restore()` equal to the first; the other is a valve that a plain `Sequence` function steps between kept times, which acts once a step by design. 104 runs of those models without `accuracy` are the same on the tree before, but for the 12 that go through the last try (1e-13 of the value at most), and 212 runs of models with `accuracy` and no jump give the same numbers. Where a substep fails for another reason, the look at its start costs one evaluation: up to 0.9% more evaluations in such runs, with the same numbers.

**`initialize()` while something is already changing.** In the example of `TODO.md` the unknown went from 5 to 4.14 at `initialize()`, to 3.29 at the solve, and to 2.43 with a second `initialize()`. It now stays at 5 with 0, 1 and 2 calls, on both routes. The value an integrated State is to keep at the start was worked out before a rate was known and never again. It is now worked out with each estimate of the rates, at the values the start was given. Working it out where the start was first made consistent, which was the first form of this, gave 23.2 where 28 is right in a model whose start is not consistent and whose rate multiplies the unknown; the reviewer found that. A `Sequence` whose function acts on a rate at the start, with `event=True` or `continuous=True`, gave 4.07 after one `initialize()` and 3.14 after two in place of 5, and one that acts once a step stopped with "Initial discrete commands did not settle" in Python; all three give 5 now, on both routes.

**Overflow warnings.** The scales of the columns are the same to the last digit for the eight sets of column sizes of `tests/test_columns.py`, a column of zeros and one too small to be a normal number among them. In the reviewer's 4,551 direct comparisons they differ only in the 29 that give the size the columns are brought to as an array, which no caller does; the directions worked out with them are the same in all 1,505 of the reviewer's matrices.

**The built-in `Actuator`.** With only the component swapped, on the solver as it was, `29thrust_vectoring_lqr` gives every series within 1.7e-15 of its peak and `27pid_throttle` within 3.5e-15, with 263 of 266 series the same to the last digit. A repeat of `27pid_throttle` takes 1.48 s where it took 2.32 s (the median of four each), 1.6 times faster; `29thrust_vectoring_lqr` takes what it took.

## A text that an expression chooses

The rod of `TODO.md`: one State that cools over 1,000 steps, beside a State that follows `lambda: "a" if CASE.value == 0 else "b"` and that no component reads. Each number is the median of three runs of the script, each in a folder of its own, of the median of its third to fifth solve (Python 3.14):

| `LABEL` | `dt=0.1` before | now | `accuracy=1e-5` before | now |
| --- | --- | --- | --- | --- |
| A choice between two texts | 0.172 s | 0.0012 s | 0.80 s | 0.108 s |
| A choice between two numbers | 0.0012 s | 0.0012 s | 0.111 s | 0.109 s |
| A text that is given | 0.0012 s | 0.0012 s | 0.106 s | 0.106 s |

The temperature ends at 300.0286277672352 in every plain run and at 300.02724361042317 with `accuracy`, with texts as with numbers. Before, the run with texts and `accuracy` ended at 300.0272521207035: it went the way of Python, which agrees with the compiled way to the accuracy asked for and not to the last digit.

The same change reaches further than the rod, measured the same way:

| | before | now |
| --- | --- | --- |
| A component reads the text (`5.0 if self.label.value == "a" else 7.0`), and a study gives `CASE` another value at every solve | 0.135 s | 0.0010 s |
| The State follows a formula that gives one text, `lambda: "a"`, with the default history | 0.0375 s | 0.0012 s |
| The text is given to a `Lookup` whose function runs in Python (200 steps, the last three solves) | 0.050 s | 0.0051 s |
| The text is the group of a `Map` (200 steps, the last three solves) | 0.048 s | 0.001 to 0.002 s |
| The rod on Python 3.11, with texts and with numbers (one run of the script each) | 0.19 s | 0.0012 s |

- **What was slow.** The equations of the rod were compiled. The step loop was not: after each step it reads every State to keep its history, and two texts on two ways through a formula could not be joined. Where a component read the text, the model was compiled with the number that decides the text as part of the code, which held only while that number stayed the same from solve to solve; a study that changed it ran in Python.
- **What is done now.** A value that is one of several known texts is a whole number of the solve: which one. Whatever the code asks of it, it asks of each text on a way of its own and joins what they give, as the two sides of a test are joined. That covers `==`, `!=`, `is`, `in` both ways, dictionary lookups and `.get`, the methods of a text, `len`, `isinstance`, truth, `+`, f-strings, and a function the compiler has code for; a function of the model is read with the value in it. `None`, the members of an `Enum`, and numbers beside texts are joined the same way, and a name can be chosen by `if` statements, a conditional expression, `and`/`or`, the returns of a function, or a loop. An option that cannot be read, or for which Python raises, is left to Python where the code runs into it, so `5.0 if name is None else table[name]` is compiled though `table[None]` is not there.
- **The steps.** The code does not hold the text of a State. It checks at each step that the State still holds the text it held when the buffers were filled, and hands the step to Python where it does not. Python keeps the history, so `previous`, `second_previous` and every record of a full history are the ones of a solve in Python: compared record by record for a text that changes at the first step, the last, twice in a row, back and forth, at a located switch and with a `Sensor`.
- **Python 3.11.** The code of a lambda was looked for by an instruction with the place of its whole body. Before Python 3.12 a body that is a conditional expression has none, so no such formula was compiled there. It is found by what lies inside its body.
- **Wrong numbers on the way.** Three were in the code before this: the function of a `Lookup` was not part of what kept code assumes (`tests/test_images.py`); two equal texts at one place of two tuples that also held a value of the solve were taken for unequal; and the side of a conditional expression that does not raise, where the other always does, was left as a place the code could not get to. The reviewer found one in the new code: a text looked for among the items of a tuple that held a chosen value was taken for a number. All four have tests.

Tests: `tests/test_chosen.py` (76): the rod four ways with a full and a tracked history; 33 things a model does with a chosen text, each on compiled code against Python to the last bit over three solves with other choices, with the code made once; three texts; a text that changes in the middle of a solve, with every record compared; a minimal history; `accuracy`; a `Lookup` of a function that is read and of one that runs in Python; a steady solve; the sides that always raise; and the value itself.

## A matrix that the sparse solver cannot take

A model of 215 unknowns that all read each other, in which the stored totals of 204 jump up from zero at one step (`tests/singular_check.py`), in a process of its own each time:

| | Runs that ended the process | Runs with the right numbers |
| --- | --- | --- |
| Before | 20 of 30 (19 segmentation faults, one abort) | 10 of 30 |
| Now | 0 of 30 | 30 of 30, within 3.2e-14 of the exact answer |

- **Why the matrix is singular.** The model has no singular matrix. At the first guess after the jump, an equation whose stored total started at zero gives the same error whatever the unknowns are (the first bug of "The four bugs"), so its row of the matrix is all zeros. A model of more than 200 unknowns keeps the matrix by its entries that are not zero: the row then holds nothing.
- **What SciPy does with it.** Given SciPy alone: 840 matrices that are singular in their numbers, with every row and column holding entries, were all refused with an error the solver takes. Matrices with rows that hold nothing print "DGEMV parameter number 2 had an illegal value" in most processes, and with freed memory filled (`MALLOC_PERTURB_`) a matrix of 215 columns of which exactly 11 rows hold anything ends the process every time. 5.0.1 prints the same message on this model.
- **What is done now.** Before the sparse solver is called, the rows and columns must pair off by their entries (`scipy.sparse.csgraph.structural_rank`); a matrix that fails is a singular one to the solver, in the step matrix and in the general Newton iteration, and the step goes on as a failed step does. The check takes 0.14 ms for 215 unknowns that all read each other, where the factorization takes 0.84 ms, and 0.04 ms for a chain of 1,000, where it takes 0.11 ms.
- Also run with freed memory filled: the same model through `initialize()`, with `accuracy`, and a steady solve of 215 unknowns of which twenty equations answer to nothing at the start. All give the right numbers.
- **The model of the reviewer of item 5 was not at hand**, so this one was made to do what that one was said to do. If that one does something else, it is still open.

Tests: `tests/test_singular.py` (15, two of them slow).

## The same steps in Python and on compiled code

A script's first solve runs in Python and its repeats on compiled code. With `accuracy` the two took their substeps in different ways, and on a stiff oscillator that starts off its slow curve (`context/benchmarks/problems/first_solve_differs.py`, results every 20 s; SciPy's Radau at 1e-11 ends at 1.4845757) they ended in different places:

| How the steps are taken | Before | | | Now | | |
| --- | --- | --- | --- | --- | --- | --- |
| | Ends at | Points | Evaluations | Ends at | Points | Evaluations |
| Compiled code | 1.4845746 | 31 | 2,042 | 1.4845746 | 31 | 2,042 |
| Python: no code, or a first solve | -1.5091930, with a warning | 32 | 15,708 | 1.4845746 | 31 | 2,045 |
| The general solver on compiled rows | -1.5091930, with a warning | 32 | 15,708 | 1.4845746 | 31 | 2,045 |
| The component in Python in the step loop | -1.5091930, with a warning | 32 | 15,708 | 1.4845746 | 31 | 2,045 |

The four now give the same series to the last bit, also with results every 5 s and every 1 s. The three evaluations more in Python ask whether a substep that failed starts far from what it stored, which the compiled code asks without counting.

- **Why Python ended elsewhere.** On neither route does Newton solve a backward Euler step of 1.25 s or more from the start, where the second value is off its slow curve. The compiled steps went on to shorter ones and solved a third of a second. Python gave the step of 20 s to the general solver, which solved it to a point past the turn of the curve. The row of two substeps then failed, which was taken to mean that shorter steps cannot be solved, and the 20 s stayed one backward Euler step. From its end no step of 0.3 s or more could be solved, the step was halved by the loop that takes plain steps, and a point was kept at 25 s.
- **What differed, substep by substep.** Python started a substep from where the last steps point to, and the compiled code from the accepted point: from the prediction, a step of 20 s that the compiled code solves could not be solved. Python had 12 iterations where the compiled attempt has 40, kept the matrix an attempt left where the compiled code puts back the one the attempt began with, and loosened the tolerance on any failure where the compiled code does only where Newton went as far as it could. All four are now as on compiled code.
- **Where the general solver comes in.** With Newton alone first. Only where no step from the kept point is one that Newton solves is the way taken again with the general solver for what Newton cannot solve. A step that Newton is not given, as where the order of the components changes under it (`32stock_market`), is the general solver's as before.
- **A substep that starts far from what it stored** (the jump up from zero of "The four bugs") is one the compiled code hands to Python. Newton solves it from where the last steps point to at a fraction of what the sizes kept as they are cost, so that is tried once the substep is known to start so, and first for the substeps after it while they do. Without this the 21 steps that Python takes of a private vehicle model's flight with `accuracy` took 2.4 times as long; with it they take 0.95 of the time, with 0.71 of the evaluations.

**Examples with `accuracy=1e-5`**, the 38 scripts with a transient solve that finish in Python within two minutes, each tracked series against its own peak:

| Python against compiled code | Before | Now |
| --- | --- | --- |
| The same series to the last bit | 7 | 20 |
| Within 1e-9, with the same counts of evaluations | 3 | 22 |
| Within 1e-8 | 16 | 32 |
| Within 1e-6 | 29 | 35 |
| Furthest apart, but for `25sudden_valve_opening` | 3.4e-4 (`9flow_splitter`) | 5.5e-6 (`9flow_splitter`) |

- `25sudden_valve_opening` has `rtol=1e-5` and a property package, and differs by 1e-3 between any two ways of solving it, as between `accuracy=1e-5` and `1e-7` on compiled code.
- **On compiled code, before and now:** 32 of 39 scripts give every series to the last bit with the same counts. The other seven hand steps to Python. `9flow_splitter` was 3.5e-4 from its `accuracy=1e-7` run, with a warning: a stretch of 0.01 s across a kink was one backward Euler step. It is 1.7e-7 from it with no warning, for 1.34 times the evaluations. `4copv_blowdown` no longer misses its one stretch. The other five moved by 7e-7 or less.
- **Without `accuracy`** every number of all 40 scripts is the same to the last bit, on compiled code and in Python.
- **What it costs in Python.** A substep from the accepted point takes more Newton iterations than one from a prediction: 1.0 to 1.6 times the evaluations, which are now those of the compiled code (`18relief_valve`: 28,222 before, 40,329 now and on compiled code). Ten scripts take 1.03 to 1.18 times as long in Python, `25sudden_valve_opening` 0.39 and `26engine_startup` 0.67 of the time, where the general solver no longer solves long steps, and all of them together 0.84. On compiled code the times are as they were.

**What the reviewer found**, with SciPy's Radau as the reference:

| Case | Before | Now |
| --- | --- | --- |
| Robertson's problem, results every 100 s, `accuracy=1e-7` | 11 times the accuracy off on compiled code, no warning | 0.3 times, both routes |
| The same at `1e-8` and `1e-9` | 69 and 320 times on compiled code; 0.4 and 1.4 in Python | 7.7 and 36 times, both routes: open |
| The oscillator started at (2, -5) | -1.5092604 on both routes, with a warning, results at 0, 20, 25, 45 s | 1.4814821 (SciPy 1.4814832), at the times asked for |
| The oscillator with `rtol=1e-4` and `accuracy=1e-7` | 2,750,164 evaluations, 165 times the accuracy off | 3,587 evaluations, within the accuracy |
| A stored total that a component in Python gives, raised by a `Sequence` | 1.2e-2 of the peak off | 1.4e-6, as compiled and as in Python |
| A network with no unknown that reads a `.derivative`, on compiled code | stops | solves, as in Python |
| A rate that saturates, at a gain of 50 and of 5,000 | 64 times the accuracy off; 304 times in Python and, with a warning, 6,291 times on compiled code | 64 and 41 times, both routes, no warning: open |
| The oscillator a thousand times stiffer, results every 20,000 s | 25 times the accuracy off, no warning | 57 times: open |

- **The tolerance of the substeps.** A substep that Newton could not solve had the tolerance loosened tenfold, up to `rtol`, for the rest of the run, also where no tolerance solved it because the substep was too long. It is kept loosened only where that solved the substep. Below `accuracy=1e-7` Newton does stop short of what is asked on Robertson's problem, at 1e-9 of a row, and the answer is further off than asked for with no warning: `context/benchmarks/problems/accuracy_tolerance.py`.
- **How far a step is made shorter.** A step in which a substep does not converge is followed by one a quarter as long. That stopped after four, and it now goes on to a thousandth of the step. Down to the smallest step, the oscillator a thousand times stiffer is right at 19.7 million evaluations, 36 s on compiled code and hours in Python: Newton solves no step longer than a third of a second of its 20,000 s. So the limit stays, and the general solver takes that model's long steps: `stiff_long_steps.py`.
- **The times results are kept at.** A step of a chosen accuracy that cannot be taken whole is halved by the loop that takes plain steps. The results after it were all kept half a step late; the rest of the interval is now taken next.

**A private vehicle model.** At its present revision the flight gives every series to the last bit, without `accuracy` and with `accuracy=1e-5`, in the same time. At the revision that flew with `accuracy`, where Python takes 21 steps of the flight, the series are within 7e-7 of a peak of what they were, first solve and repeat are 5.6e-7 apart (7.6e-7 before), and a repeat takes 0.98 of the time. Its first solve takes 1.17 times as long: see "Open" in `PROGRESS.md`. An older private flight, with `accuracy` and without, two private transient models and the steady solve of a private engine model give the same numbers to the last bit.

Tests: `tests/test_accuracy.py` (53), `tests/test_rates.py`.

## Steps of a chosen accuracy by stages

Item 25. With `accuracy`, a step was worked out with 1, 2, 3 and more backward Euler substeps whose answers are combined. It is now taken with the three stages of the Radau IIA method of order 5 where the model allows it (`Solvers/transient/stages.py`). The rows of a model give the rates of its integrated States for it, the matrices are made by differences where a step starts and kept while Newton closes in fast with them, and the error of a step is held to a quarter of the accuracy. A rate that the model reads of a quantity that is not integrated is the slope of the curve through the stages: the quantity at each stage joins the unknowns of the step. Python directs the stages, on compiled rows and in Python alike. A solve without `accuracy` is untouched: all 40 example scripts give every series to the last bit.

**Evaluations for the same actual error** (`context/benchmarks/problems/methods.py`; an evaluation of SciPy's Radau counts its matrices as one for each unknown):

| Problem | Error | Before | Now | SciPy's Radau |
| --- | --- | --- | --- | --- |
| Predator and prey | 1e-4, 1e-5, 1e-6 | 27,382, 35,531, 49,401 | 2,148, 3,372, 5,502 | 3,063, 3,063, 4,903 |
| Orbit | 1e-4, 1e-5, 1e-6 | 8,597, 15,933, 15,933 | 752, 1,201, 2,139 | 1,100, 1,927, 1,927 |
| Van der Pol, stiff | 1e-4, 1e-5, 1e-6 | 1,767, 2,042, 2,515 | 283, 376, 568 | 192, 381, 586 |
| Robertson, stiff | 1e-4, 1e-5, 1e-6 | 3,214, 4,861, 5,005 | 578, 578, 841 | 335, 523, 828 |

The most is 1.73 times Radau (Robertson at 1e-4), where the target was twice.

**The three answers that were off with no warning** (`context/benchmarks/problems`), as times the accuracy asked for, with the evaluations:

| Script | Before | Now |
| --- | --- | --- |
| `accuracy_tolerance.py`, 1e-6, 1e-7, 1e-8, 1e-9 | 0.4, 0.3, 7.7, 36.5 times; 5,929, 5,849, 10,326, 16,616 | 0.0 times each; 1,270, 2,020, 3,292, 5,581 |
| `saturating_rate.py`, gain 50 and 5,000 | 76.6 and 41.5 times; 2,141 and 2,895 | 0.1 and 0.1 times; 2,478 and 1,881 |
| `stiff_long_steps.py` | 57.4 times; 89,499, with 1,214 solves by the general solver | 0.0 times; 340, with none |

None of them warns, and none needs to. The oscillator of the last with its three turns (stiffness 1,000, results every 100 s to 3,000 s) took 55,394 evaluations and ended 8.5 times the accuracy off with a warning; it takes 5,964 and ends 0.09 times off.

**The examples with `accuracy=1e-5`**, each script once, with code made at its first solve. The times are of one pass each, on a machine whose times move by a tenth between passes:

| Example | Evaluations before | Now | Seconds before | Now | Steps by stages | By substeps |
| --- | --- | --- | --- | --- | --- | --- |
| `arrays/1draining_tank` | 721 | 482 | 0.17 | 0.11 | 80 | 0 |
| `arrays/2thermal_cells` | 718 | 201 | 0.18 | 0.14 | 50 | 0 |
| `arrays/3vector_math` | 257 | 40 | 0.19 | 0.15 | 10 | 0 |
| `linearization/2transient` | 993 | 232 | 0.19 | 0.21 | 32 | 0 |
| `testing/1test_data_anchoring` | 2,926 | 2,926 | 0.81 | 0.95 | 0 | 325 |
| `testing/2sensor_events` | 1,560 | 1,560 | 0.37 | 0.43 | 0 | 260 |
| `testing/3sequences_and_commands` | 4,112 | 739 | 0.64 | 0.50 | 202 | 0 |
| `transient/10custom_component` | 6,203 | 1,220 | 0.15 | 0.18 | 400 | 0 |
| `transient/12heat_transfer` | 8,421 | 2,705 | 0.34 | 0.38 | 900 | 0 |
| `transient/13heat_exchanger` | 7,086 | 86,369 | 1.11 | 17.78 | 12,176 | 0 |
| `transient/14force_steady_heat_transfer` | 2,084 | 637 | 0.16 | 0.19 | 204 | 0 |
| `transient/15force_steady_fluid` | 13,052 | 2,396 | 0.18 | 0.25 | 388 | 0 |
| `transient/16piston_cylinder` | 25,618 | 3,428 | 0.63 | 0.55 | 1,000 | 0 |
| `transient/17balloon` | 18,057 | 3,077 | 0.26 | 0.36 | 1,002 | 0 |
| `transient/18relief_valve` | 40,329 | 7,649 | 0.44 | 0.64 | 2,508 | 0 |
| `transient/1simple_pipe` | 3,533 | 1,769 | 0.18 | 0.23 | 512 | 0 |
| `transient/20cavitating_venturi` | 13,166 | 2,635 | 3.75 | 2.88 | 628 | 0 |
| `transient/21gas_turbine` | 19,207 | 4,636 | 0.35 | 0.45 | 1,508 | 0 |
| `transient/22heatsink_tca` | 5,953 | 768 | 1.42 | 1.02 | 130 | 0 |
| `transient/23water_hammer` | 39,535 | 4,632 | 1.71 | 0.85 | 690 | 0 |
| `transient/24closed_loop_control` | 3,096 | 1,273 | 0.12 | 0.15 | 360 | 0 |
| `transient/25sudden_valve_opening` | 214,164 | 53,374 | 9.00 | 4.97 | 2,607 | 122 |
| `transient/26engine_startup` | 28,389 | 17,259 | 7.06 | 9.05 | 1,171 | 11 |
| `transient/27pid_throttle` | 7,877 | 2,189 | 3.99 | 3.23 | 551 | 0 |
| `transient/28reaction_control` | 8,334 | 5,290 | 0.61 | 0.86 | 266 | 0 |
| `transient/29thrust_vectoring_lqr` | 2,147 | 1,640 | 0.15 | 0.20 | 238 | 0 |
| `transient/2node_inertia` | 14,803 | 5,943 | 6.79 | 6.75 | 847 | 0 |
| `transient/31cruise_control` | 29,790 | 4,870 | 0.33 | 0.46 | 1,600 | 0 |
| `transient/32stock_market` | 119,906 | 16,265 | 0.76 | 1.03 | 4,015 | 0 |
| `transient/33predator_prey` | 183,097 | 36,012 | 1.69 | 1.96 | 12,000 | 0 |
| `transient/3shock_tube` | 3,221 | 905 | 0.19 | 0.21 | 300 | 0 |
| `transient/4copv_blowdown` | 40,315 | 18,489 | 5.70 | 4.27 | 3,899 | 0 |
| `transient/5component_coupling` | 1,521 | 157 | 0.10 | 0.11 | 50 | 0 |
| `transient/6bang_bang_control` | 1,131,497 | 126,579 | 64.96 | 23.09 | 19,851 | 0 |
| `transient/7pump_transient` | 8,987 | 2,635 | 0.22 | 0.25 | 616 | 0 |
| `transient/8flow_mixer` | 51,389 | 6,078 | 17.44 | 4.98 | 2,004 | 0 |
| `transient/9flow_splitter` | 23,859 | 4,609 | 2.62 | 1.03 | 1,500 | 0 |
| All 37 | 2,085,923 | 431,668 | 135.0 | 90.9 | | |

`13heat_exchanger` is the one that takes more; `PROGRESS.md` says why under "Open". Against runs at `accuracy=1e-8`, the answers at 1e-5 that had moved are nearer than they were: `23water_hammer` 3.4e-6 of a peak where it was 6.1e-4, `33predator_prey` 7.6e-7 where it was 2.4e-4, `31cruise_control` 4.0e-8 where it was 3.2e-5, `15force_steady_fluid` 1.3e-6 where it was 8.6e-5, `22heatsink_tca` 7.2e-6 where it was 3.8e-5, `28reaction_control` 2.9e-7 where it was 1.4e-5.

**Repeats of small models take longer.** Where results are kept at every short step, each step by stages is one that Python directs, and that costs more than the evaluations it saves. First solve and fastest of three repeats, before and now:

| Example | First solve, s | Repeat, ms | Evaluations of a repeat |
| --- | --- | --- | --- |
| `15force_steady_fluid` | 0.195, 0.183 | 54.6, 79.7 | 13,052, 2,396 |
| `17balloon` | 0.236, 0.274 | 136.2, 178.4 | 18,057, 3,077 |
| `18relief_valve` | 0.438, 0.499 | 317.8, 387.3 | 40,329, 7,649 |
| `1simple_pipe` | 0.166, 0.174 | 65.2, 82.1 | 3,533, 1,769 |
| `21gas_turbine` | 0.332, 0.365 | 185.5, 202.3 | 19,207, 4,636 |
| `24closed_loop_control` | 0.109, 0.120 | 37.9, 52.0 | 3,096, 1,273 |
| `28reaction_control` | 0.587, 0.752 | 417.5, 593.6 | 8,334, 5,290 |
| `29thrust_vectoring_lqr` | 0.134, 0.172 | 53.0, 91.5 | 2,147, 1,640 |
| `31cruise_control` | 0.306, 0.373 | 191.3, 261.9 | 29,790, 4,870 |
| `32stock_market` | 0.715, 0.843 | 563.9, 706.8 | 119,906, 16,265 |
| `33predator_prey` | 0.637, 0.799 | 636.7, 793.3 | 77,806, 18,006 |
| `7pump_transient` | 0.189, 0.206 | 83.7, 112.2 | 8,987, 2,635 |
| `26engine_startup` | 6.36, 7.61 | 5,690, 6,759 | 28,389, 17,259 |
| `20cavitating_venturi` | 3.68, 2.45 | 3,205, 1,974 | 13,166, 2,635 |
| `2node_inertia` | 6.29, 6.00 | 6,117, 5,881 | 14,803, 5,943 |
| `4copv_blowdown` | 5.63, 3.93 | 5,228, 3,782 | 40,315, 18,489 |

Three ways to make a step cheaper were tried and kept: the routines that factor and solve are called without their wrappers and the curve that the stages start from is worked out once for a ratio of steps; the three stages of a model with few unknowns are solved as one system, the rows are set up once for a step and commands are applied only where there are Sequences; a move is held to the bounds only where there are bounds. They took the first solve of `18relief_valve` from 0.63 s to 0.51 s, before what the reviewer found added to each step again. What is left is for item 8, which compiles the steps.

**Private models**, before and now. The flight of a private vehicle model without `accuracy`: every series the same to the last bit, and the same time. With `accuracy=1e-5`: 0.31 of the evaluations, 0.75 of the time of a first solve and 0.71 of a repeat; nine in ten of its steps go by stages. Against a run at 1e-7 it is as near as before or nearer (the middle series 2.7e-7 of its peak off where it was 4.6e-7). An older private flight, a private engine model and a private tank model with `accuracy=1e-5`: 0.51, 0.51 and 0.28 of the evaluations and 0.83, 0.88 and 0.70 of the time; without it, and in the steady solve of a private engine model, the same numbers as before.

**Compiled code and Python** take the stages through the same code, and differ where the rows do: of 37 examples that run both ways, 11 give the same series to the last bit, 29 within 1e-9 of a peak, 31 within 1e-8 and 35 within 1e-6 (20 to the last bit and 32 within 1e-8 of 38 with the substeps).

Tests: `tests/test_stages.py` (38). Of its first 27, 25 fail on the code before; the 8 for what the reviewer found fail on the code the reviewer was given.

## Components

The numbers of `COMPONENTS.md` are tests (`tests/test_components.py`): each table in Python and on compiled code, and a sweep of every correlation from no flow to full flow that looks for a value that is not finite, is below zero, or differs between the two.

Of the 19 example scripts that use these components, 14 give every series they gave, to the last digit: `2compressible_flow`, `5heat_exchanger`, `6flow_splitter` and `8turbopump` of the steady ones, `3shock_tube`, `4copv_blowdown`, `6bang_bang_control`, `7pump_transient`, `8flow_mixer`, `9flow_splitter`, `18relief_valve`, `21gas_turbine` and `26engine_startup` of the transient ones, and `vehicle.py`. The other five change on purpose:

| Example | Why | What changed |
| --- | --- | --- |
| `transient/12heat_transfer` | `VerticalPlateConvection` in place of `NaturalConvection` | The coefficient on the air side ends at 10.12 where it ended at 11.26, 10% less, which is also the most it differs by along the run, and the heat to the air at -30.2 W where it was -33.3 W |
| `transient/22heatsink_tca` | The same | The three coefficients of the outer wall differ by up to 15% along the run and end 3%, 5% and 9% higher |
| `transient/13heat_exchanger` | `Gnielinski` below a Reynolds number of 4,000 for part of the run | One coefficient of the coolant differs by up to 15% along the run and ends within 0.02% |
| `transient/20cavitating_venturi` | A cavitating coefficient of 0.94 with the other left out, and throats of 0.10938 in and 0.15413 in | Flows within 0.009% of what they were |
| `steady_state/4cavitating_venturi` | The coefficient of 0.6 left out | The venturi does not cavitate here, so the fuel flow is 1.557 kg/s where it was 1.539, the mixture ratio 2.216 where it was 2.251, and the chamber pressure 329.3 psia where it was 328.7 |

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
- Building the faster code at the first repeat: a script that solves twice then pays for code it uses once (0.4 s for `33predator_prey`, the whole build for the private model). Building it when the first code had lost a fifth of the build's time put the whole build into the second to fifth solve of a study. Building each part between two solves once it had lost its own build's time kept short studies quick, and a study in several processes never came to the faster code: every later run of it was a fifth slower. Each part is now built beside the solves; see "First builds by where the time goes".

## Not done

- One step loop for all models, the loop of special steps made only when one is needed, a leaner writer of program text and a whole model kept between runs: see "First solve". The private model is now read once at later runs.
- The Python that directs a step with a switch or a command (about 0.6 ms of each such step on the private model, half the time of its flight with located switches). Only the search for the instant of a switch was moved to compiled code.
- For located switches: an iteration matrix that moves exactly between step sizes, and a curved model to place the trial steps. The faster method the owner approved turned out not to hold for the private model; see "Why events cost what they cost".
- The steady Newton loop in compiled code, and the solver's view of a steady network kept between solves: see "Why a steady solve is not 100 times faster".
- Linearization on compiled code: see "Linearization".
- Four of the five hand-written C versions. `context/limits` has `33predator_prey`: FullFlow's repeat takes 8 to 10 times as long as the C program, not twice.
- Objects built inside compiled code, for functions that return one.
- The old solver paths are still there, and are now also what a short first solve runs on. Networks the compiled loop cannot take use them too.
- A network with a Sensor that anchors a balance makes its code again at every solve, a fifth of its repeat (`testing/1test_data_anchoring`).
- A value that code cannot read as it runs and that is new at every solve, such as a name made up for each run or a table whose shape changes each time, has the components that read it run in Python after seven solves in a row. Reading such a value as the code runs would mean compiling every branch it could select, which was not built.
- A number inside an object that is inside another object or list, where a State holds the outer one, is taken as fixed: a study that changes it at every solve ends as in the line above. One level is read as the code runs: a list, a dictionary or a settings object of numbers and tables.
- Derivatives through an object that one component running in Python hands to another are not worked out exactly; the Jacobian of such a model comes from differences of the rows.

## For the owner to decide

Decided so far: a faster method for located switches was approved, and was then found not to hold for the private model (see "Why events cost what they cost"); compiled code is kept in one folder, `fullflow_cache`, where Python is started; `accuracy` stays and is finished. The owner set the `llvmlite` lines for each platform and the Python range himself, and brought `uv.lock` up to date; FullFlow works with `llvmlite` 0.44 and later (0.43 lacks a call it needs). First solves come before repeated ones: a solve starts in Python and code is made when it pays, which settled the two questions that were open here (a short first solve is no longer compiled, and a model's code is made when a study or the script's runs have paid for it).

What follows from that decision, for the owner to know:

1. **A first solve in Python and a later one on compiled code agree to rounding, not to the last bit.** Identical for most examples, up to 1.8e-6 of a track's largest value on one. Two solves on the same code are identical.
2. **The "repeat" of the targets is a repeat in a study.** `GOALS.md` calls a repeat "a second solve in the same process". For a model whose solve is short, the second solve is still in Python; the 100x starts when the solves have added up to a build (the fourth solve of `10custom_component`, the second of `7pump_transient`), and when the faster code of a study is made after that.
3. **The folder `fullflow_cache` now also holds small notes for each model,** in `notes/`: how long its runs took, and the order its components were found to need. Deleting the folder is still safe; the notes are made again.

Decided since, and built: `history="minimal"` with `store` in place of `history="summary"`; a State as the `group` of `Map.from_hdf5`; processes that save to one file take turns; Python 3.14 as the version FullFlow is developed, checked and released on; the workflows as simple as they were in 5.0.1.

Decided since: a step of fewer than four feedback times takes its rates over a probe step from the start (`FEEDBACK_TIMES = 4.0` in `Solvers/rates.py`). Without it such a step is only treated that way once Newton has failed on it, and where Newton does find a solution it can be the far one of the table under "Very short steps". The numbers at those steps are then no longer 5.0.1's, which were errors, far solutions, or a solution of the step's own equations that was slightly off.

Decided since: no function is offered for a custom component's own tables. They are read where they lie once a study is seen to change them, without anything written in the model for it.

Open, for the owner to decide, from item 41: **a warning where the substeps of a run with `accuracy` had to be solved less closely than the accuracy needs.** Today the guide says that an accuracy within a hundred times `rtol` is not reached everywhere, and the run says nothing: Robertson's problem at `accuracy=1e-8` ends 7.7 times further off than asked for. The warning would be a second sentence in the one a run gives when it ends, and `work_statistics` would hold the tolerance that was reached. And **when a first solve asks for its thorough code:** as soon as the solve is expected to outlast the build, in place of once the first code has lost half of what the build costs. With thorough code from the start, a private flight's first solve with `accuracy` takes 0.79 of the time; what asking earlier gives would be measured on every example first.

Open, asked of the owner: **two Sequences that write one State, with the component that reads it made before them.** Python finds the order of the components from one evaluation at the start. A command that starts later writes nothing then, so its Sequence stays where it was made, after the reader, and the reader never sees the command: a table writes `u`, a command overrides `u` from t = 0.5 to 0.7, and the plant made before both ends at 1.019 in Python, as in the released version. Compiled code puts every Sequence before what reads its targets, and the plant ends at 1.713, as it does either way when the Sequences are made first. A model built so gives one answer where its solve is short enough to stay in Python and the other where it is compiled. Either both follow the commands (Python's order would take in what Sequences declare, and such a model would give another answer than the released version) or both keep the released order.

Settled without a decision: after a compiled solve a State held the very object it was given, where a solve in Python leaves it a copy. Compiled code now gives every State its own copy when code is first made, as Python does, so two components given one object behave the same either way.
