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
