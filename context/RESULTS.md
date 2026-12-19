# Results

Measured on one core of an Intel Xeon at 2.3 GHz with Python 3.13, llvmlite 0.50, NumPy 2.5 and SciPy 1.18. Printing is off. "5.0.1" is the released version, run on the same machine in the same hour.

- **First** is the first solve in a new process, with everything it has to compile or load. The column shows it from the second run of a script on, when compiled code comes from the cache folder. **First run ever** is the same with the folder empty.
- **Repeat** is a second solve in the same process, after `Network.restore`.
- **Difference** is the worst saved value of a tracked quantity, measured against the largest value of its own track.

Every number in the tables was measured. Where the text estimates something that was not built, it says so.

## Targets

| Target from `GOALS.md` | Status | Measured |
| --- | --- | --- |
| Results within 1e-6 of each track's largest value | Met against 5.0.1 with one of its errors corrected, apart from two examples at the level 5.0.1 itself moves | See "Accuracy" |
| Repeat solve, no outside code, 200 steps or more: 100x, aiming for 500x | Met for 7 of the 12 such models the compiled loop takes | 113x to 364x for seven; 50x to 80x for five, limited by Python around a solve of one or two milliseconds. Four more are not taken by the compiled loop (0.9x to 1.9x) |
| Repeat solve of `vehicle.py`: 100x, aiming for 300x | Met | 147x |
| Repeat solve with outside code: FullFlow's share 50x, fewer outside calls | Not met | FullFlow's share is 19x to 81x faster; outside calls are between 6% fewer and 7% more than 5.0.1's |
| First solve never more than 10% or 0.2 s slower | Met from the second run on, for all but one example | `13heat_exchanger` 0.33 s to 0.62 s. On the first run ever most models take about 1 s more |
| First solve of `vehicle.py` 1 s or less | Met from the second run on | 3.06 s in 5.0.1, 2.58 s on the first run ever, 0.46 s after |
| Repeat with `event=True`: 100x, and at most twice the time with events off | First part met | 171x on a private vehicle model. It takes 5.8 times as long as the same flight with events off |
| `Transient.initialize()` 100x, and under a tenth of the solve | Not met | 4.2x to 4.4x faster. It is 20% to 30% of the solve that follows |
| Monte Carlo sample: no compiling from the second sample on, within 10% of a plain repeat | First part met | One compilation, at the first sample whose inputs differ. A sample takes 27% longer than a plain repeat |
| `verbose=True`, `statistics=True`: same solve time plus printing | Met | Compiled steps are used. 8% longer with a line for each of 350 steps written to a file |
| Linearization exact to rounding | Unchanged | Still done by the 5.0.1 code |
| With `accuracy`, the actual error falls as the setting is tightened | Met on the models with a known answer | Four models, settings 1e-3 to 1e-9: every error is within 20 times the setting, and each is at least 5 times smaller than the one before |

## A private vehicle model

Ratios only. Each flight was compared with 5.0.1 track by track.

| Flight | Repeat speedup | First solve speedup, later runs | First solve speedup, first run ever | Worst track difference | Repeat equals first |
| --- | --- | --- | --- | --- | --- |
| a. As it is, 35 s | 97x to 103x | 3.7x | 1.3x | 1.5e-7 | exactly |
| b. 300 s, through shutdown and past apogee | 174x | 16x | 5.3x | 3.1e-7 | exactly |
| c. Steady wind and tilted rail | 99x to 111x | 4.2x | 1.3x | 2.3e-8 | exactly |
| d. `event=True` on both tank valves | 171x | 30x | 10x | 2.9e-7 | exactly |
| e. 10 Hz `sample_rate` on both tank valves | 117x | 10x | 3.4x | 2.6e-7 | exactly |
| g. As it is, to apogee | 154x | 11x | 3.2x | 1.6e-7 | exactly |

- Every component runs compiled. No step is handed back to Python in any of the six flights.
- Flights a and c were timed several times over the day, each against 5.0.1 timed in the same hour. The machine's speed moved by a few percent between those hours, and these two sit at the 100x mark, so a range is given.
- The 300 s flight has 8.6 times the steps of the 35 s one and takes 2.6 times as long, so the time for a step does not grow.
- Flight f, `accuracy` against a very small `dt`, is under "The `accuracy` argument" below.
- A Monte Carlo sample (restore a snapshot, set inputs, `initialize()`, `solve()`) is 81 times faster than in 5.0.1, whether the snapshot was taken before or after the first `initialize()`. The first sample with a changed input compiles once. No later sample does.
- Where the 35 s repeat goes: compiled code 63%, Python around it 37%.

### Why events cost what they cost

Flight d locates 105 switches in 350 steps. For each one, 5.0.1's method takes about 16 trial steps: one to see the switch, about 7 to find its instant to a millionth of the step, and 8 short ones to find the new slopes of the quantities that have a `.derivative`. That is 1,692 trial steps beside the 350 ordinary ones, so the flight does 5.8 times the step solves of flight a, and it takes 5.8 times as long. A trial step now costs what an ordinary step costs.

Getting to twice the time of flight a means taking fewer trial steps, which is a different method with different numbers, not a faster way to run this one. It is listed under "For the owner to decide".

What is left inside this method: of the 320 ms, 184 ms is compiled code and 136 ms is the Python that directs the trial steps. The largest single piece of that Python is the prediction of the switch instant, which calls each Sequence's function 29,700 times in a flight.

### Why `initialize()` is not 100 times faster

In 5.0.1 it takes 42 ms from a consistent network and 72 ms from one with no history. It now takes 10 ms and 16.5 ms. The arithmetic in it takes 0.1 ms. The rest is bookkeeping that 5.0.1's rules require at the start of every solve: every component is evaluated once in Python to find its equations (about 5 ms when nothing is cached), every assumption of the compiled code is checked against 18 MB of tables (2.5 ms), a point to return to is saved (2 ms), and values are copied in and out (1.4 ms). The target of 100x was set before these were measured and cannot be met without dropping one of those checks.

## `vehicle.py`, four ways

The patterns that were slow on the private model and that `vehicle.py` lacked are now ways to run it (see the top of the file). Times are the solve after `initialize()`, 200 steps.

| Way | 5.0.1 | Now | Speedup |
| --- | --- | --- | --- |
| `python vehicle.py` | 2.92 s | 0.023 s | 127x |
| `located`: the pressure control finds each switch (`event=True`), 3,050 step solves | 53.1 s | 0.36 s | 148x |
| `sampled`: the pressure control acts at 10 Hz, 560 step solves | 14.9 s | 0.100 s | 149x |
| `study`: each sample restores, changes the wind, calls `initialize()` and `solve()` | 3.24 s a sample | 0.026 s a sample | 127x |

In the study, `initialize()` takes 0.19 s in 5.0.1 and 0.0036 s now. The second sample compiles once more, because the wind had been compiled as a constant until it changed; no later sample compiles. Final heights agree with 5.0.1 to 6e-9.

## The `accuracy` argument

Each step is worked out with 1, 2, 3 and more backward Euler substeps and the answers are combined so that their errors cancel (extrapolation). It is built from the same compiled step as everything else, so switches, samples, Sensors and algebraic equations need nothing new.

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
| `accuracy=1e-5` | 3,080 | 0.033 s | 2.6e-4 |
| `accuracy=1e-7` | 4,795 | 0.045 s | 3.1e-7 |
| `accuracy=1e-9` | 8,180 | 0.074 s | 1.5e-8 |

5.0.1 takes 1.5 s for the answer that is 69% off.

**Flight f on a private vehicle model**, 35 s with its valves sampled at 10 Hz, so that the controller is the same at every step size. Every track is compared with the `accuracy=1e-6` run at the 351 times all runs keep, against the track's largest value:

| Run | Step solves | Repeat time, against plain `dt` | Median track difference | Tracks more than 1e-3 away |
| --- | --- | --- | --- | --- |
| Plain steps, `dt` | 600 | 1.0 | 2.3e-3 | 45 of 75 |
| Plain steps, `dt/16` | 6,082 | 3.0 | 1.8e-4 | 29 |
| Plain steps, `dt/32` | 11,804 | 4.8 | 4.5e-5 | 8 |
| `accuracy=1e-4` | 3,223 | 4.2 | 3.1e-6 | 4 |
| `accuracy=1e-5` | 4,738 | 5.8 | 2.9e-6 | 2 |
| `accuracy=1e-6` | 34,504 | 38 | the reference | |

- Plain steps approach the `accuracy` runs as `dt` falls, at the rate of a first-order method. At `dt/32` they are still 14 times further away than `accuracy=1e-4`, for more time. The run at `dt/64` did not finish within 280 s and was stopped.
- The tracks that stay 1e-3 apart are valve commands and what follows them closely: a decision at a sample time that falls the other way moves them by their whole range.
- At `1e-6`, 65 of the 350 stretches could not be followed that closely. Right after a valve moves, the model changes faster than any step that could be solved. Those stretches are followed less closely, and the solve gives a warning. That is why `1e-6` costs so much more than `1e-5`.
- A repeat equals the first solve exactly at every setting.

Not done for `accuracy`: it needs the whole network compiled (there is no Python route), and the substeps are directed from Python. A step solve takes about 0.18 ms on this model, of which about 0.08 ms is compiled code.

## Examples: transient solves

| Model | Steps | 5.0.1 first / repeat (s) | Now first / repeat (s) | First run ever (s) | Repeat speedup | Largest tracked difference | Where the repeat goes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `arrays/1draining_tank` | 80 | 0.0303 / 0.0137 | 0.0829 / 0.0008 | 0.842 | 17x | 3.0e-16 | other Python 97%, compiled code 3% |
| `arrays/2thermal_cells` | 50 | 0.0208 / 0.0168 | 0.103 / 0.0046 | 1.279 | 3.7x | 0.0e+00 | other Python 99%, compiled code 1% |
| `arrays/3vector_math` | 10 | 0.0059 / 0.0029 | 0.0400 / 0.0035 | 0.0398 | 0.8x | 0.0e+00 |  |
| `benchmarks/vehicle` | 204 | 2.988 / 2.972 | 0.0251 / 0.0202 | 0.0240 | 147x | 1.2e-07 | compiled code 76%, other Python 24% |
| `linearization/2transient` | 20 | 0.0240 / - | 0.165 / - | 1.455 | - | 0.0e+00 |  |
| `testing/1test_data_anchoring` | 325 | 0.425 / 0.405 | 0.346 / 0.248 | 0.459 | 1.6x | 0.0e+00 | other Python 99%, compiled code 1% |
| `testing/2sensor_events` | 260 | 0.0624 / 0.0563 | 0.200 / 0.0600 | 0.286 | 0.9x | 0.0e+00 | other Python 100% |
| `testing/3sequences_and_commands` | 203 | 0.119 / 0.117 | 0.239 / 0.0855 | 1.128 | 1.4x | 3.4e-11 | other Python 99%, compiled code 1% |
| `10custom_component` | 400 | 0.0939 / 0.0866 | 0.106 / 0.0011 | 1.164 | 79x | 0.0e+00 | other Python 95%, compiled code 5% |
| `12heat_transfer` | 900 | 0.521 / 0.539 | 0.129 / 0.0114 | 0.932 | 47x | 0.0e+00 | outside code 48%, FullFlow around outside calls 30%, other Python 18%, compiled code 3%. Without outside code: 0.528 s before, 0.0065 s now (81x) |
| `13heat_exchanger` | 40 | 0.326 / 0.314 | 0.617 / 0.0322 | 2.482 | 9.7x | 1.1e-09 | other Python 36%, outside code 34%, FullFlow around outside calls 28%, compiled code 3%. Without outside code: 0.426 s before, 0.0229 s now (19x) |
| `14force_steady_heat_transfer` | 200 | 0.0991 / 0.0937 | 0.123 / 0.0038 | 0.923 | 25x | 0.0e+00 | other Python 46%, FullFlow around outside calls 26%, outside code 25%, compiled code 3%. Without outside code: 0.112 s before, 0.0028 s now (39x) |
| `15force_steady_fluid` | 200 | 0.102 / 0.100 | 0.129 / 0.0020 | 1.442 | 50x | 2.9e-10 | other Python 94%, compiled code 6% |
| `16piston_cylinder` | 1002 | 0.762 / 0.734 | 0.190 / 0.0425 | 1.327 | 17x | 1.9e-06 | outside code 54%, FullFlow around outside calls 33%, other Python 8%, compiled code 5%. Without outside code: 0.728 s before, 0.0219 s now (33x) |
| `17balloon` | 1002 | 0.272 / 0.272 | 0.116 / 0.0024 | 1.321 | 113x | 0.0e+00 | other Python 89%, compiled code 11% |
| `18relief_valve` | 2500 | 0.791 / 0.804 | 0.124 / 0.0037 | 1.209 | 217x | 4.4e-08 | other Python 97%, compiled code 3% |
| `19combustion_nozzle` | 220 | 30.4 / 30.4 | 30.7 / 32.6 | 30.9 | 0.9x | 0.0e+00 | outside code 97%, other Python 2%, FullFlow around outside calls 1%. Without outside code: 1.067 s before, 0.988 s now (1.1x) |
| `1simple_pipe` | 500 | 0.180 / 0.171 | 0.108 / 0.0023 | 0.912 | 74x | 0.0e+00 | other Python 90%, compiled code 7%, outside code 4% |
| `20cavitating_venturi` | 600 | 3.651 / 3.515 | 1.312 / 0.915 | 3.054 | 3.8x | 3.1e-12 | outside code 87%, FullFlow around outside calls 10%, other Python 1%, compiled code 1%. Without outside code: 3.512 s before, 0.121 s now (29x) |
| `21gas_turbine` | 1500 | 1.073 / 1.047 | 0.133 / 0.0042 | 0.960 | 249x | 8.2e-12 | other Python 88%, compiled code 12% |
| `22heatsink_tca` | 100 | 1.215 / 0.884 | 0.721 / 0.0752 | 2.419 | 12x | 7.2e-09 | outside code 46%, FullFlow around outside calls 30%, other Python 22%, compiled code 3%. Without outside code: 0.927 s before, 0.0470 s now (20x) |
| `23water_hammer` | 250 | 0.418 / 0.407 | 0.262 / 0.0341 | 1.906 | 12x | 1.4e-02 | outside code 50%, FullFlow around outside calls 29%, other Python 18%, compiled code 3%. Without outside code: 0.434 s before, 0.0193 s now (23x) |
| `24closed_loop_control` | 360 | 0.0662 / 0.0639 | 0.0842 / 0.0008 | 0.832 | 80x | 0.0e+00 | other Python 95%, compiled code 5% |
| `25sudden_valve_opening` | 202 | 0.548 / 1.167 | 0.223 / 0.0777 | 1.989 | 15x | 1.8e-06 | outside code 62%, FullFlow around outside calls 25%, other Python 9%, compiled code 3%. Without outside code: 1.173 s before, 0.0310 s now (38x) |
| `26engine_startup` | 360 | 4.089 / - | 3.002 / 1.725 | 5.085 | no repeat in 5.0.1 | 1.1e-05 | other Python 56%, outside code 43%, compiled code 1% |
| `27pid_throttle` | 500 | 2.755 / 2.785 | 2.561 / 2.320 | 3.510 | 1.2x | 9.4e-10 | other Python 49%, FullFlow around outside calls 32%, outside code 19% |
| `28reaction_control` | 519 | 0.188 / 0.183 | 0.243 / 0.0961 | 1.462 | 1.9x | 2.2e-08 | other Python 98%, compiled code 2% |
| `29thrust_vectoring_lqr` | 120 | 0.0368 / 0.0326 | 0.0860 / 0.0352 | 0.104 | 0.9x | 0.0e+00 | other Python 99%, compiled code 1% |
| `2node_inertia` | 501 | 0.718 / 0.718 | 0.893 / 0.714 | 0.903 | 1.0x | 0.0e+00 | other Python 73%, FullFlow around outside calls 18%, outside code 8%, compiled code 1% |
| `31cruise_control` | 1602 | 0.813 / 0.789 | 0.122 / 0.0042 | 1.202 | 188x | 2.8e-06 | other Python 81%, compiled code 19% |
| `32stock_market` | 4002 | 1.992 / - | 0.165 / 0.0061 | 1.152 | no repeat in 5.0.1 | 2.1e-17 | other Python 74%, compiled code 26% |
| `33predator_prey` | 6000 | 1.550 / 1.494 | 0.0943 / 0.0041 | 1.018 | 364x | 0.0e+00 | other Python 58%, compiled code 42% |
| `33predator_prey (solve 2)` | 6000 | 1.143 / 1.136 | 0.0348 / 0.0036 | 1.036 | 316x |  |  |
| `3shock_tube` | 300 | 0.162 / 0.160 | 0.113 / 0.0024 | 0.895 | 66x | 6.1e-15 | other Python 84%, outside code 8%, FullFlow around outside calls 7%, compiled code 1% |
| `4copv_blowdown` | 3004 | 2.377 / 2.425 | 0.910 / 0.676 | 2.159 | 3.6x | 0.0e+00 | outside code 83%, other Python 16%, compiled code 1%. Without outside code: 2.180 s before, 0.118 s now (19x) |
| `5component_coupling` | 50 | 0.0175 / 0.0134 | 0.0946 / 0.0008 | 1.119 | 17x | 7.6e-14 | other Python 97%, compiled code 3% |
| `6bang_bang_control` | 2257 | 6.995 / - | 0.769 / 0.618 | 2.762 | no repeat in 5.0.1 | 1.0e+00 | FullFlow around outside calls 48%, outside code 41%, other Python 9%, compiled code 3% |
| `7pump_transient` | 600 | 0.361 / 0.349 | 0.142 / 0.0030 | 1.501 | 116x | 1.1e-07 | other Python 88%, compiled code 12% |
| `8flow_mixer` | 2000 | 6.564 / 5.931 | 2.088 / 1.869 | 3.887 | 3.2x | 0.0e+00 | outside code 90%, FullFlow around outside calls 9%, other Python 1%, compiled code 1%. Without outside code: 4.565 s before, 0.196 s now (23x) |
| `9flow_splitter` | 1503 | 3.116 / 2.964 | 0.799 / 0.208 | 2.430 | 14x | 3.9e-09 | FullFlow around outside calls 54%, other Python 36%, outside code 8%, compiled code 2% |

`32stock_market`, `26engine_startup` and `6bang_bang_control` could not repeat a solve in 5.0.1. They can now.

### Under 100x, and why

**Python around a short solve (`10custom_component`, `24closed_loop_control`, `1simple_pipe`, `3shock_tube`, `15force_steady_fluid`, `5component_coupling`, `1draining_tank`, `2thermal_cells`).** The compiled code takes 0.03 to 0.15 ms. The rest is about 1 ms that every solve costs whatever its size: checking the compiled code's assumptions, copying values in and out, saving the starting point, and building the result. Tried: results made a column at a time (`18relief_valve` 12.1 ms to 3.7 ms, `10custom_component` 1.9 ms to 1.1 ms), operating points kept as numbers until read, step costs worked out together, more steps for each call of the compiled loop (no gain). What is left is spread over many small pieces with no single large one. `2thermal_cells` was replayed in Python a step at a time because it records a group of States; groups are now recorded as columns too, and it went from 3.7x to 16x after the table above was made.

**Outside code (`12heat_transfer`, `13heat_exchanger`, `14force_steady_heat_transfer`, `16piston_cylinder`, `20cavitating_venturi`, `22heatsink_tca`, `23water_hammer`, `25sudden_valve_opening`, `4copv_blowdown`, `8flow_mixer`, `19combustion_nozzle`).** The last column gives the time with the outside code taken out: 19x to 81x faster than 5.0.1's own share, and 1.1x for `19combustion_nozzle`, where FullFlow's share is under a second in both versions. FullFlow calls the package as often as 5.0.1 did, because every call has inputs it has not seen: 939 runs in both versions for `19combustion_nozzle`, 7,913 against 7,915 for `8flow_mixer`. Tried: a memo of the last two inputs in compiled code (calls only for new inputs), outputs read once for each call instead of once for each use (2 to 8 times fewer entries into the package), and updating the result at once without the Lookup's own keys (6.0 to 3.3 us of FullFlow's time for each call). A memo of four inputs made no fewer calls. What the packages themselves could do is in `SUGGESTIONS.md`.

**`9flow_splitter` (14x).** Its Lookups call plain Python functions that return a `SimpleNamespace`. The compiler reads functions that return numbers, but not ones that build an object, so these run in Python 41,000 times a solve. Building such objects in compiled code is the next step here and has not been done.

**Components that cannot be put in one fixed order (`27pid_throttle`, `29thrust_vectoring_lqr`).** The compiled loop needs an order of the components that holds at every step. These two change which component must run first, so every step is solved by the 5.0.1 code.

**Lookups with input priorities or fallbacks (`2node_inertia`, and part of `19combustion_nozzle`).** These choose their inputs while they run. They are evaluated in Python, and the compiled loop is not used for a network that has one.

**State math inside `evaluate_states` (`arrays/3vector_math`).** Its component adds and crosses groups of States while it is evaluated, which makes new formula States every time. The compiler does not read that, so the whole model runs in Python. It has 10 steps and takes 3.5 ms in both versions.

**Sensors and Sequences (`testing/1`, `testing/2`, `testing/3`, `28reaction_control`).** Sensor balances, a step matrix that is not square, and command changes that need Python at the accepted point each send steps to the 5.0.1 code. `28reaction_control` is 1.9x faster: its steps with switches run on compiled code, and its remaining time is Python directing them.

**`26engine_startup`.** The compiled loop takes its steps but one. That step does not converge with Newton, and the general solver finishes it with SciPy's least squares: 591 evaluations in Python at 5.7 ms each, two thirds of the repeat. Letting the general solver evaluate through the compiled code would remove most of that and has not been done. The example repeats now, with the same values and a different count of evaluations.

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

Compiled code is kept in the user's cache folder at two levels. Machine code is kept under a name made from the program's text, the compiler and the processor. The three programs of the step loop are also kept under a name made from the numbers they are built from, so they are loaded without being read.

| First solve | 5.0.1 | Before the cache | First run ever | Every later run |
| --- | --- | --- | --- | --- |
| `33predator_prey` | 1.55 s | 1.11 s | 1.02 s | 0.094 s |
| `10custom_component` | 0.094 s | 1.15 s | 1.16 s | 0.106 s |
| `24closed_loop_control` | 0.066 s | 0.89 s | 0.83 s | 0.084 s |
| `21gas_turbine` | 1.07 s | 0.97 s | 0.96 s | 0.133 s |
| `vehicle.py`, `initialize()` and `solve()` | 3.06 s | | 2.58 s | 0.46 s |

A new model structure counts as a first run ever. Changing numbers in a script does not, unless a number is one the code was compiled around.

On the first run ever, about 0.7 s of a small model's first solve is the step loop, which is read and compiled for each model even though its logic is the same for all of them. One step loop that takes the model's sizes when it runs would be compiled once for a computer. That needs arrays whose size is not known when the code is made, which the compiler does not have yet.

## Steady solves

Steady solves and linearization still run on the 5.0.1 code. Their results are identical and their times are the same.

| Model | 5.0.1 first / repeat (s) | Now first / repeat (s) |
| --- | --- | --- |
| `general/2balance_basic` | 0.0020 / 0.0006 | 0.0020 / 0.0005 |
| `general/3balance_multiple` | 0.0028 / 0.0010 | 0.0027 / 0.0011 |
| `general/4composition_mixer` | 0.0026 / 0.0011 | 0.0027 / 0.0010 |
| `general/5composition_splitter` | 0.0027 / 0.0010 | 0.0028 / 0.0011 |
| `general/8map_manual` | 0.0025 / 0.0009 | 0.0026 / 0.0009 |
| `linearization/1steady_state` | 0.0109 / - | 0.0127 / - |
| `linearization/2transient` | 0.0062 / - | 0.0065 / - |
| `linearization/3steady_state_sweep` | 0.0467 / - | 0.0588 / - |
| `steady_state/0function_lookup` | 0.0085 / 0.0053 | 0.0099 / 0.0056 |
| `steady_state/1simple_pipe` | 0.0048 / 0.0024 | 0.0042 / 0.0023 |
| `steady_state/2compressible_flow` | 0.308 / 0.304 | 0.307 / 0.301 |
| `steady_state/3custom_component` | 0.0126 / 0.0104 | 0.0129 / 0.0109 |
| `steady_state/4cavitating_venturi` | 0.0423 / 0.0401 | 0.0481 / 0.0389 |
| `steady_state/5heat_exchanger` | 0.0494 / 0.0609 | 0.0503 / 0.0469 |
| `steady_state/6flow_splitter` | 0.0158 / 0.0131 | 0.0158 / 0.0143 |
| `steady_state/7flow_mixer` | 0.0052 / 0.0025 | 0.0045 / 0.0026 |
| `steady_state/8turbopump` | 0.0047 / 0.0026 | 0.0047 / 0.0026 |
| `steady_state/9equilibrium_nozzle` | 0.0280 / 0.0244 | 0.0273 / 0.0245 |
| `transient/13heat_exchanger` | 0.0954 / 0.0974 | 0.102 / 0.0940 |
| `transient/14force_steady_heat_transfer` | 0.0100 / 0.0079 | 0.0107 / 0.0078 |
| `transient/14force_steady_heat_transfer (solve 2)` | 0.0086 / 0.0076 | 0.0076 / 0.0072 |
| `transient/14force_steady_heat_transfer (solve 3)` | 0.105 / 0.104 | 0.107 / 0.110 |
| `transient/15force_steady_fluid` | 0.0167 / 0.0136 | 0.0185 / 0.0141 |
| `transient/15force_steady_fluid (solve 2)` | 0.0136 / 0.0133 | 0.0140 / 0.0141 |
| `transient/15force_steady_fluid (solve 3)` | 0.167 / 0.167 | 0.211 / 0.175 |
| `transient/19combustion_nozzle` | 0.803 / 0.837 | 0.794 / 0.855 |
| `transient/20cavitating_venturi` | 0.0721 / 0.0700 | 0.0752 / 0.0711 |
| `transient/23water_hammer` | 0.0771 / 0.0337 | 0.0661 / 0.0309 |
| `transient/26engine_startup` | 0.0401 / 0.0349 | 0.0449 / 0.0355 |
| `transient/27pid_throttle` | 0.0385 / 0.0366 | 0.0427 / 0.0371 |
| `transient/2node_inertia` | 0.0178 / 0.0152 | 0.0216 / 0.0179 |
| `transient/7pump_transient` | 0.0201 / 0.0157 | 0.0208 / 0.0161 |
| `transient/8flow_mixer` | 0.0164 / 0.0140 | 0.0167 / 0.0140 |
| `transient/9flow_splitter` | 0.0380 / 0.0331 | 0.0400 / 0.0321 |

## Whole scripts

| Script, from start to finish | 5.0.1 | Now, later runs | Of which imports |
| --- | --- | --- | --- |
| `33predator_prey` | 3.64 s | 1.18 s | 0.55 s |
| `24closed_loop_control` | 0.76 s | 0.72 s | 0.55 s |
| `10custom_component` | 0.39 s | 0.36 s | 0.20 s |
| `21gas_turbine` | 4.00 s | 2.90 s | 2.19 s |
| `vehicle.py` | 3.27 s | 0.65 s | 0.20 s |

Imports are now most of a short script: FullFlow 0.20 s, FullPlot 0.35 s, ThermoProp 1.65 s. `33predator_prey` solves twice with a different constant, so its second solve is read again.

## Tried without gain

- Exact derivatives for the step matrix instead of differences: the same cost as the 27 differences on the private model.
- Grouping unknowns that share no equation: 26 groups for 27 unknowns.
- Letting plain steps iterate longer on an old matrix: faster, but one track of the long flight moved by 5.7e-6. Rejected.
- A stricter rule for when Newton has converged, to undo that: slower, and it did not fix it.
- More steps for each call of the compiled loop (4,096 in place of 64): no change.
- A memo of four inputs in place of two for outside calls: no fewer calls.
- A step table of 1,024 steps in place of 64: 2% to 5%.

## Not done

- Steady solves and linearization on compiled code.
- Four of the five hand-written C versions. `context/limits` has `33predator_prey`: FullFlow's repeat takes 8 to 10 times as long as the C program, not twice.
- A step loop compiled once for all models.
- Objects built inside compiled code, for functions that return one.
- The old solver paths are still there. Networks the compiled loop cannot take use them.

## For the owner to decide

1. **A faster method for located switches.** This is an estimate; nothing of it was built. Finding the new slopes after a switch by one linear solve instead of eight short steps, and the switch instant with fewer trials, would take about 5 trial steps for each switch in place of 16. The flight with events would then take about twice the time of the one without. The numbers would differ from 5.0.1's by more than 1e-6, because the slopes after a switch would be exact instead of estimated from short steps.
2. **The cache folder.** FullFlow now writes compiled code to `%LOCALAPPDATA%\fullflow\code` on Windows, `~/Library/Caches/fullflow/code` on macOS and `~/.cache/fullflow/code` on Linux, up to 256 MB. It is safe to delete.
3. **The lowest `llvmlite` version.** `pyproject.toml` says 0.44. Only 0.50 was run here.
4. **`uv.lock`** has not been updated for the new dependency.
