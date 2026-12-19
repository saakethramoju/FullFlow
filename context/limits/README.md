# Hand-written versions

`GOALS.md` asks for plain C versions of five models, to measure FullFlow's repeat solve against. One is here.

| Model | Hand-written C | FullFlow repeat | Ratio |
| --- | --- | --- | --- |
| `33predator_prey`, 6,000 steps, tracked values kept | 0.38 ms | 3.0 ms tracked, 3.9 ms full history | 8x to 10x |

```bash
cc -O2 -o predator_prey predator_prey.c -lm && ./predator_prey
```

The C program uses the same equations, backward Euler, the same step, the same tolerance and the same Newton rules (differences for the matrix, Broyden updates, the same row scaling). It takes 18,114 evaluations and 1 matrix; FullFlow takes 19,747 and 3. The final values agree to 8e-6, which is what two Newton iterations that stop at different points inside the tolerance give on this model.

Where FullFlow's 3.0 ms goes:

- 1.3 ms is compiled code, 3.4 times the C program. For two unknowns the fixed work of each step is most of it: the step loop calls the equations through a pointer, copies the unknowns in and out, solves the 2 by 2 system through LAPACK, keeps what it needs to undo a failed step, and runs the entries that shift histories and record tracked values.
- 0.7 ms is the same for a solve of any size: checking the compiled code's assumptions, copying values between Python and the buffers, saving the starting point.
- 1.0 ms grows with the steps: turning the table of steps into the arrays of the result.

Not written: `18relief_valve`, `21gas_turbine`, a model with a `Map`, and `vehicle.py`.
