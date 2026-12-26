# Next Steps

The list that finishes 6.0.0. **6.0.0 is everything in the first table, in the order of that table.** When it is done, 6.0.0 is done. The second table comes after it. The numbers of the items say nothing about their order. Work from the top of the table. [TODO.md](TODO.md) has the details of each change, with examples.


## Do These First

Wrong numbers come before speed. Finish these before any other item, in this order:

1. **Item 1.** What is left of the jump from zero: with `accuracy`, a run can still be very slow and end with a wrong number. See "With `accuracy`" in [TODO.md](TODO.md).
2. **Item 29.** Components that give wrong numbers, and the new natural convection components. See [COMPONENTS.md](COMPONENTS.md).
3. **Item 30.** Make the version 6.0.0. See "The Version" in [TODO.md](TODO.md).

All three are done, and so are items 2 to 5, 32, 31, 41 and 25. **Next is the rest of the table from the top, which starts with item 33.** Item 8 compiles the steps of the method that item 25 left, which Python directs for now, so it stays after it.


## How to Work

**One item in a session, except where the table says "in one session".** Those are done together, in the order they are given, and checked once, at the end. The table is in the order of the work, not of the numbers. "Do the next item" means the first one in the table that is not marked done. Finish it, commit it, write it down and stop. The owner starts the next one.

1. Read [AGENTS.md](../AGENTS.md), this file, and the part of [TODO.md](TODO.md) for your item. Look up the rest of `context/` only where you need it. `RESULTS.md` and `HISTORY.md` are for searching, not for reading.
2. Run the example or measurement for the item first, so that you see the problem. Turn it into a test that fails. Items 9, 10, 20, 21, 25, 33 to 38 and 41 have a script in `context/benchmarks/problems`, whose first line names its items. None of them is a flight model.
3. Make the change. Keep the code simple and general, in the style that is there.
4. While you work, run only the tests that the change touches. Run all the quick tests before you commit.
5. For **core** items, at the end and once in the session: the slow tests, the private flights, and one reviewer who did not write it and tries to break it. Start all three at the same time, and write things down while they run. Only measurements of speed need a quiet machine, so make those before or after. Fix every wrong number that is found, and run again only what the fix touches. Put everything else under "Open" in [PROGRESS.md](PROGRESS.md). Do not start a second round.
6. Commit to `performance`, mark the item done in the table, and add an entry of five lines or fewer to `PROGRESS.md`.
7. Send the owner a short summary: what changed, what it gained, which tests ran and their results, how long the session really took, and what could not be checked. Then stop.

Do not estimate hours. The time that earlier sessions took is the only guide.

**When to stop on speed.** Aim as high as you can within the item, not only for "Done when". Stop once "Done when" is met and the next idea gains less than 10%, or after three different ideas in all. Keep the best, write down what was measured, and end the session. Never change what "Done when" says to make it fit.

**When something else turns up.** A wrong number is fixed right away. Anything else goes under "Open".

**First solves, then repeats.** Every item reports both, first solves first: with nothing kept, on a later run of the script, and repeated in one process. An item that makes one of them faster may not make another slower. This holds for `SteadyState.solve()`, `Transient.initialize()`, `Transient.solve()`, with located switches and without, and `linearize()`.

**A general solver.** FullFlow is a general, modular solver of differential and algebraic equations. It solves any network, and the private flights are one use of it. Judge every item, from item 5 on, on FullFlow's own examples as well as on the private flights: measure both, and report both. Add nothing that is tailored only to a flight model. Where "Done when" names the private flights, the examples and `vehicle.py` are measured beside them.

**What users see.** The list is approved, and so is every form that `TODO.md` shows. The backend is yours to change as far as an item needs. Any other change that a model author can see goes to the owner first. Where it shows none, propose one with a short before-and-after example, and work on the parts that do not depend on it until the owner answers.


## No Internet

The computer this is done on has no internet. Everything that was needed so far has been copied to it, and [CLAUDE.md](../CLAUDE.md) says where. Look there before you ask.

- **Stop and ask the owner for anything that is missing.** This goes for a package, a wheel, a newer version, a page of documentation, or anything else from the internet. Do not work around it, and do not write your own version of it.
- For a wheel, give the name, the version, the Python version and the platform, and the exact name of the file, such as `scipy-1.16.0-cp314-cp314-macosx_14_0_arm64.whl`. Name everything it needs that is missing too, so that the owner has to fetch it only once.
- Do not fetch or push. Commit to the local `performance` branch, and the owner will copy it.
- FullFlow 5.0.1 is on `main`. [CHECKS.md](CHECKS.md) shows how to compare with it without installing it.
- If a check cannot be run here, list it under "Open" in `PROGRESS.md`. Never say that it passed.


## The List for 6.0.0

| | Item | | Done when | |
| --- | --- | --- | --- | --- |
| | **First: 1, 29 and 30 in one session** | | | |
| 1 | A step fails when a value jumps up from zero. | core | The ramp in `TODO.md` ends at -357.1429 with no warning, in about the time it took at `52bd18f`. The example still ends at -14.2857, and no model that solved before gives other numbers | done |
| 29 | Components that give wrong numbers. See [COMPONENTS.md](COMPONENTS.md) | | What it says under "Done When" | done |
| 30 | Make the version 6.0.0. See "The Version" in `TODO.md` | | The package, the changelog and the guides say 6.0.0 | done |
| | **Bugs** | | | |
| 2 | `initialize()` while something is already changing | core | The example ends at 5, with and without `initialize()` | done |
| 3 | Overflow warnings from empty columns | | No warning from either line, and the same results to the last digit | done |
| 4 | Remove the built-in `Actuator` | | Both examples give the results they gave before | done |
| | **32 and 31 in one session** | | | |
| 32 | A dense model of more than 200 unknowns can end the process. See "A Large Dense Model Ends the Process" in `TODO.md` | core | The model of 215 unknowns runs 30 times without ending the process, and each run gives the right numbers or a clear message | done, on a model of 215 unknowns made for it: the reviewer's own scripts were out of reach. See `PROGRESS.md` |
| 31 | An expression that chooses between two texts keeps the solve in Python. See "Choose Between Two Texts" in `TODO.md` | core | The rod in `TODO.md` takes no longer than with a choice between two numbers, and gives the same result | done |
| | **Wrong numbers with `accuracy`** | | | |
| 41 | A first solve with `accuracy` ends somewhere else than its repeats. See "A First Solve Ends Somewhere Else" in `TODO.md` | core | Every solve of `first_solve_differs.py` ends at 1.48457, with the same points kept, also when no code can be made for the component | done. What its reviewer found beyond it, and what is left open, is in `PROGRESS.md` |
| 25 | A better method for `accuracy`. See "A Better Method for `accuracy`" in `TODO.md`. With it, the four answers that are off with no warning: the first three points under "Open from item 41" in `PROGRESS.md`, and the first one under the reviewer of item 1 | core | On the four problems of `methods.py`, at most twice the evaluations that SciPy's Radau needs for the same actual error, and no example that takes more than it does now. Every solve of `accuracy_tolerance.py`, `saturating_rate.py` and `stiff_long_steps.py` ends within the accuracy asked for, or its warning says that it did not reach it | done, but for one example that takes more: `13heat_exchanger`, whose old answer was off. That, what its reviewer found and what is left open is in `PROGRESS.md` |
| | **Saving, for first and repeated solves** | | | |
| 33 | Keeping results copies everything the components hold, at every step. See "Keep Results Without Copying the Model" in `TODO.md` | core | In `saving.py`, a full history takes at most three times as long as a minimal one, with the table of 1,000 rows as with that of 10, and with an input that is an expression | |
| | **Components: 34 and 35 in one session** | | | |
| 34 | A valve with a length that closes, and the area of its line. See "Close a Valve That Has a Length" in `TODO.md` | | All four cases of `closed_valve.py` run, and the closed ones end with no flow | |
| 35 | No private names in the components that stand for physical parts, and nothing physical left in the backend. See "Private Names and Physical Words" in `TODO.md` | | `private_names.py` prints nothing, a test holds both rules, and every example gives the same numbers and the same saved names | |
| | **`accuracy`** | | | |
| 36 | A `Map` that is smooth between its points. See "A Smooth `Map`" in `TODO.md` | core | Fewer evaluations than with straight lines on a table of a smooth curve, no value outside its neighbours, and a `Map` without the option gives the same numbers as before | |
| | **8 and 37 in one session** | | | |
| 8 | Compile the steps of `accuracy` | core | At least twice as fast on the rod in `TODO.md`, on the examples when they are run with `accuracy`, and on the private flights that use it, with the same numbers | |
| 37 | Steps that are hard to solve stay on compiled code. See "Hard Steps on Compiled Code" in `TODO.md` | core | In `from_zero.py`, a start at zero takes at most three times as long as a start at 1,000, and no evaluation runs in Python only because a step is hard | |
| | **First solves: 6 and 38 in one session** | | | |
| 5 | One step loop for all models, instead of one compiled for each. See "What is not done, and what it would give" in `RESULTS.md` | core | The first solve ever of a small model takes 0.1 s or less where its code is made, and `vehicle.py` is no slower | done, but for 0.008 s in an empty folder: see `PROGRESS.md` |
| 6 | Reuse code for components of the same class | core | The first solve of 15 equal bodies waits no more than twice as long for its code as that of one | |
| 38 | The first code of a model with much arithmetic. See "The First Code of a Large Model" in `TODO.md` | core | In `first_code.py`, the second solve takes at most a quarter longer than the last one, and the first solve at most half of what it takes now | |
| | **Repeated solves, and first ones with them** | | | |
| 7 | Solve independent groups separately | core | 20 separate copies of a model with 13 unknowns take no more than 20 times as long as one | |
| 9 | Compile the steps around a located switch. Python directs them, and that is 42% of a flight with many. See "Why events cost what they cost" in `RESULTS.md`, and "Located Switches" in `TODO.md` | core | In `thermostat.py`, a repeat with `event=True` takes at most twice as long as one without, and a flight with located switches at least a third less than now, with the same instants | |
| 10 | Less Python around every solve: `initialize()`, and starting and finishing a repeat. See "Every Kind of Solve" in `TODO.md` | core | `initialize()` takes a tenth or less of the solve that follows, and of what it takes now in `each_solve.py`, or a measured reason; a repeat of a small model takes half the time it does now | |
| 11 | The same answer at every run | core | The choice between Python and compiled code goes by counted work, and ten first runs of a script give the same numbers to the last digit | |
| | **Every other kind of solve** | | | |
| 20 | Linearization on compiled code. See "Every Kind of Solve" in `TODO.md` | core | Derivatives exact to rounding, except through outside code, and no example slower. In `each_solve.py`, a tenth of the time for 60 cells, first call and repeat, or a measured reason | |
| 21 | Steady solves: Newton's steps and the work around them. See "Every Kind of Solve" in `TODO.md` | core | A repeated steady solve takes half the time it does now, aiming for a tenth, and a first one is faster too, or a measured reason | |
| 22 | Models that call other packages | | FullFlow's own share is 50 times faster than 5.0.1, and it makes no more outside calls than 5.0.1 | |
| | **Two small abilities: 39 and 40 in one session** | | | |
| 39 | Stop a run when a State becomes 1. See "Stop a Run When a State Becomes 1" in `TODO.md` | | A falling body stops at the ground, at the right instant | |
| 40 | `compile=False`, for finding faults in a component. See "Solve Without Compiled Code" in `TODO.md` | | A breakpoint in a component is reached at every evaluation, the numbers are those of a normal solve, and a solve without the argument is as it was | |
| | **Finish** | | | |
| 27 | The final checks below | | All pass, or the owner knows why not | |
| 28 | README, guides, changelog and version. Then remove what must not reach `main`. Keep it for the version after, on a branch of its own | | The owner has read them | |

Items 1 to 4, 25, 29 and 41 are wrong numbers, 32 is a crash, and most of the others are the owner's first goal: fast first solves, and fast repeated ones, for every kind of solve. The aim for the private flights is still 300 to 500 times 5.0.1.

The owner added items 33 to 40 and moved 20, 21, 22, 25 and a part of 14 into 6.0.0, so that it can be the version that does not have to change again. Item 41 was found while they were written down. The wrong number with `accuracy` that is open in `PROGRESS.md` is dealt with in item 25.


## After 6.0.0

For the version after it, in this order. They add to FullFlow and do not change models that work. The owner approved these too, and can move any of them up. Do not start one before 6.0.0 is out, unless the owner asks for it.

| | Item | | Done when | |
| --- | --- | --- | --- | --- |
| | **Constraints** | | | |
| 12 | The pattern for constraints in the README and the tests, and a clear message for one that cannot work | | The pendulum is a test, and the message names the unknown and the equation | |
| 13 | A `constraints` property | core | The pendulum written with only its position equation is as accurate as the one in `TODO.md` | |
| | **Events and arrays** | | | |
| 14 | Let a `Sequence` set a `StateArray` | | A command of three values sets all three, at the same instant | |
| 15 | Let values jump at an event | core | A bouncing ball matches its exact heights, and a run with jumps repeats to the last digit | |
| 16 | Integrate one State that holds an array, and save large arrays only when asked | core | 1,000 values in one State take a tenth or less of the time of a `StateArray` of 1,000, and a file does not hold large arrays that nobody asked for | |
| | **Studies** | | | |
| 17 | Run many cases at once on threads, with one compiled model | core | With as many threads as cores, eight cases take less than twice as long as they would on perfect use of the cores, and give the numbers of eight solves in a row | |
| 18 | How much each input changes a result, over a whole run | core | It agrees with small differences between runs, also where an event moves | |
| 19 | A time step for each group, and skipping components that are switched off | core | A slow group beside a fast one takes the steps it needs by itself | |
| | **The rest of the speed goals** | | | |
| 23 | The other four programs in C, and the gap to them | | All five are compared, and FullFlow takes at most twice the time of the C program, or a measured reason is written down for each | |
| 24 | What is left on the arithmetic: SIMD, a step matrix in two parts, reusing the place in a table | core | Each one tried once and measured on the private flights and `vehicle.py`. The ones that gain are kept | |
| 26 | Whole scripts: imports, building a network, saving and printing | | Each part measured, and the largest one that FullFlow decides takes half the time | |


## Final Checks

Once, at the end, and not after every item:

- Every example, with and without compilation available, against 5.0.1
- The private flights, against 5.0.1 at the same revision
- All tests, the slow ones too, on Linux, Windows and an Apple silicon Mac, with Python 3.11 and 3.14
- Networks of 100, 1,000 and 5,000 unknowns: time and memory
- A damaged cache, no cache, and several processes at once
- The targets in [GOALS.md](GOALS.md) measured again and written into `RESULTS.md`: a first solve with nothing kept, a first solve on a later run, the second solve, and a long study, each the median of at least three
- Whole scripts apart from solves, the worst differences, and what still runs in Python

Finish with an honest assessment: how close FullFlow is to its practical limit, what is still possible, whether 6.0.0 is ready, and what the owner still has to decide.


## Rules That Stay

- Work only on `performance`. Leave `main` alone. Do not open a pull request, tag or publish.
- Commit small, tested changes often, so that another session can take over at any moment.
- The rules in [AGENTS.md](../AGENTS.md) on comments, names, documentation and what users see hold for every item.
- Rewrite part of the backend where measurements show that a better and more general one is worth it, however much work went into the old one. Take out the old path afterwards.
- Never loosen a tolerance, skip a check or save fewer points to gain speed. Say so openly where something became slower.
- Only `Sensor`, `Sequence`, `Lookup` and `Map` may be treated specially. Every other component that comes with FullFlow is a custom component: the backend does not know it, it has no private names, and a copy of it in a user's file has the same speed and the same numbers.
- FullFlow is a general solver. Nothing goes in that only a flight model needs, and every item is judged on the examples as well as on the private flights.
- Treat the private repository as read-only. Keep its names, revisions, code, maps, data and detailed results out of this one, its history included. Write only "a private vehicle model", speedups and relative differences here, and give the owner the details privately.
- Write down only what was measured, with the median of at least three runs.
