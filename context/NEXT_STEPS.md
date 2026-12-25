# Next Steps

The list that finishes 5.0.2. **When every item in the table is done, 5.0.2 is done.** Work from the top. [TODO.md](TODO.md) has the details of each change, with examples.


## How to Work

**One item in a session.** Finish it, push it, write it down and stop. The owner starts the next one.

1. Read [AGENTS.md](../AGENTS.md), this file, and the part of [TODO.md](TODO.md) for your item. Look up the rest of `context/` only where you need it. `RESULTS.md` and `HISTORY.md` are for searching, not for reading.
2. Run the example or measurement for the item first, so that you see the problem. Turn it into a test that fails.
3. Make the smallest change that meets "Done when".
4. Run the quick tests. Run the slow tests and the private flights only where the table says **core**.
5. For **core** items, have one reviewer who did not write it try to break it, once. Fix every wrong number that is found. Put everything else under "Open" in [PROGRESS.md](PROGRESS.md). Do not start a second round.
6. Push to `performance`, add an entry of five lines or fewer to `PROGRESS.md`, and send the owner a short summary.

**When to stop on speed.** Stop when "Done when" is met. If it is not met after three different ideas, keep the best one, write down what was measured, and go on. Speed that nobody asked for in the table can wait.

**When something else turns up.** A wrong number is fixed right away. Anything else goes under "Open".

**What users see.** The list is approved, and so is every form that `TODO.md` shows. Where it shows none, propose one with a short before-and-after example, and work on the parts that do not depend on it until the owner answers.


## The List

| | Item | | Done when | Effort |
| --- | --- | --- | --- | --- |
| | **Bugs** | | | |
| 1 | A step fails when a value jumps up from zero | core | The example ends at -14.2857, and existing results do not change beyond the target for accuracy | high |
| 2 | `initialize()` while something is already changing | core | The example ends at 5, with and without `initialize()` | high |
| 3 | Overflow warnings from empty columns | | No warning from either line, and the same results to the last digit | high |
| 4 | Remove the built-in `Actuator` | | Both examples give the results they gave before | high |
| | **First solves** | | | |
| 5 | One step loop for all models, instead of one compiled for each. See "What is not done, and what it would give" in `RESULTS.md` | core | The first solve ever of a small model takes 0.1 s or less where its code is made, and `vehicle.py` is no slower | xhigh |
| 6 | Reuse code for components of the same class | core | The first solve of 15 equal bodies waits no more than twice as long for its code as that of one | xhigh |
| | **Repeated solves** | | | |
| 7 | Solve independent groups separately | core | 20 separate copies of a model with 13 unknowns take no more than 20 times as long as one | xhigh |
| 8 | Compile the steps of `accuracy` | core | At least twice as fast on the private flights that use it, with the same numbers | xhigh |
| 9 | The same answer at every run | core | The choice between Python and compiled code goes by counted work, and ten first runs of a script give the same numbers to the last digit | xhigh |
| | **Constraints** | | | |
| 10 | The pattern for constraints in the README and the tests, and a clear message for one that cannot work | | The pendulum is a test, and the message names the unknown and the equation | high |
| 11 | A `constraints` property | core | The pendulum written with only its position equation is as accurate as the one in `TODO.md` | xhigh |
| | **Events and arrays** | | | |
| 12 | Stop a run when a State becomes 1, and let a `Sequence` set a `StateArray` | | A falling body stops at the ground, at the right instant | high |
| 13 | Let values jump at an event | core | A bouncing ball matches its exact heights, and a run with jumps repeats to the last digit | xhigh |
| 14 | Integrate one State that holds an array, and save large arrays only when asked | core | 1,000 values in one State take a tenth or less of the time of a `StateArray` of 1,000, and a file does not hold large arrays that nobody asked for | xhigh |
| | **Studies** | | | |
| 15 | Run many cases at once on threads, with one compiled model | core | With as many threads as cores, eight cases take less than twice as long as they would on perfect use of the cores, and give the numbers of eight solves in a row | xhigh |
| 16 | How much each input changes a result, over a whole run | core | It agrees with small differences between runs, also where an event moves | xhigh |
| 17 | A time step for each group, and skipping components that are switched off | core | A slow group beside a fast one takes the steps it needs by itself | xhigh |
| | **Finish** | | | |
| 18 | The final checks below | | All pass | xhigh |
| 19 | README, guides, changelog and version. Then remove what must not reach `main` | | The owner has read them | high |

Items 1 to 4 are the bugs, and 5 to 9 are the owner's first goal: fast first solves and fast repeated solves. If time runs short, 5.0.2 can be released after any group in the table, as long as 18 and 19 are done.


## Final Checks

Once, at the end, and not after every item:

- Every example, with and without compilation available, against 5.0.1
- The private flights, against 5.0.1 at the same revision
- All tests, the slow ones too, on Linux, Windows and an Apple silicon Mac, with Python 3.11 and 3.14
- Networks of 100, 1,000 and 5,000 unknowns: time and memory
- A damaged cache, no cache, and several processes at once
- The targets in [GOALS.md](GOALS.md) measured again, and written into `RESULTS.md`


## Left for Later

These were on the earlier list. Some were tried, and the others would gain little for the time they take. Do them only if the owner asks.

- The other four programs in C. The one that exists shows how far there is to go
- Steady Newton steps in compiled code: about a tenth of a steady solve
- Linearization on compiled code: a sixth to a quarter of the time for small models
- 50x for FullFlow's share of models that call other packages, and fewer calls to them
- Another method for `accuracy`, such as Radau or ESDIRK. It already has far less error than a second-order method for less work
- SIMD, a step matrix in two parts, and curved searches for the instant of an event
- Constructing networks, imports, and printing


## Rules That Stay

- Work and push only on `performance`. Leave `main` alone. Do not open a pull request, tag or publish.
- Commit and push small, tested changes often.
- Never loosen a tolerance, skip a check or save fewer points to gain speed. Say so openly where something became slower.
- Only `Sensor`, `Sequence`, `Lookup` and `Map` may be treated specially. Custom components get the same speed.
- Treat the private repository as read-only. Keep its names, revisions, code, maps, data and detailed results out of this one, its history included. Write only "a private vehicle model", speedups and relative differences here, and give the owner the details privately.
- Write down only what was measured, with the median of at least three runs.
