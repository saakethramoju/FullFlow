# Two failures in the non-slow tests

On a MacBook Pro, the owner ran `uv run pytest tests -m "not slow" -q`.
Pytest reported **2 failed, 285 passed, 76 deselected in 63.03 seconds**.
The output did not include the Python or dependency versions.

## Steady solve with changed inputs

`tests/test_steady.py::test_changed_inputs_are_solved_with_the_code_at_hand`
restored the same snapshot, set the same inlet pressure and bore, and compared a
solve using the existing compiled code with a Python solve. The assertion at
line 117 used `np.array_equal`. At least one value differed, although all eight
values matched at the precision printed by pytest.

This explains the failed assertion. A difference in floating-point rounding
could account for it. The output did not identify the first differing value,
its full precision, or the operation that produced it. It therefore does not
establish the numerical cause or the size of the error.

## Choice to compile a repeated transient solve

`tests/test_worth.py::test_runs_of_a_script_go_back_to_python_where_compiled_code_was_no_faster`
expected an oscillator solve to finish in Python. The assertion at line 196
failed on its first condition: the solver had compiled code at the end.
The remaining conditions in that assertion were not evaluated.

The test uses elapsed times from earlier runs. It sets the initial speed
comparison to favor Python and the estimated build cost to one microsecond.
During a solve, the engine can reconsider compilation if elapsed or forecast
work reaches its thresholds, including twice the earlier Python solve time
after compilation was declined. Timing variation is one possible explanation.
The output did not record the starting choice, elapsed times, or forecast, so
it cannot show which decision led to compiled code. This failure occurred
before the test compared the numerical tracks.

## What was changed

Both were faults of the tests. No solver code was changed for them.

**Steady solve.** The test asked for the same bits from a compiled solve and a
Python solve. They agree to the last bit on Linux x86-64, where the tests had
been run. They need not on another processor: `np.interp` and the C library may
round a product and a sum in one step there, and compiled code rounds them one
after the other. On Linux, making the interpolation of this test round in one
step moved the solution by up to 8.2e-15 of a value, and changing its result in
the last bit by up to 2.3e-14. That is the size the Mac output allows for, but
it was not measured on the Mac. The four comparisons of a compiled with a
Python solve in `tests/test_steady.py` now accept 1e-12 of a value and print
the difference when it is larger.

**Choice to compile.** The test let the real clock decide. With a build taken
to cost a microsecond, one early step that took twice as long as the steps of
the earlier run was enough to make code. The failure shows on Linux with a
clock that runs at a random rate between a hundredth and a hundred times the
real one: two to four of the eleven tests in `tests/test_worth.py` then failed
in each of two runs. Every test of that file now gives the solver fixed times
for a step, a start, an evaluation and a compiled solve. With them the eleven
pass under the same clock in each of four runs, and the 287 quick tests passed under it in one.

Neither change was run on a Mac or on Windows. `uv run pytest tests -m "not slow" -q`
on both is still to do.

## After the changes

On an M1 MacBook all 287 quick tests passed.

On Windows 11, `uv run pytest tests -m "not slow" -q` reported
**1 failed, 286 passed, 76 deselected in 78.87 seconds**. The failure was
`tests/test_compiler.py::test_changing_a_held_array_stays_in_python`: the
reason a component runs in Python named its file with every folder,
`C:\Users\...\tests\test_compiler.py`, where the test expected `test_compiler.py`.

This one was a fault of the library. The reason text cut the file name at the
last `/`, and Windows separates folders with `\`. It now cuts at either, and
`test_the_reason_names_the_file_without_its_folders` checks a Windows path and
a Linux path on every system. The Windows run after this change is still to do.
