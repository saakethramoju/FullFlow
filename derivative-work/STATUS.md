# Performance status

- FullFlow derivative fe269a0; session branch claude/gallant-gates-dysdlu pushed through 2bfd921 (f480d98 on-demand stages, cbf540d one-sided probes, 198f839 test, 447a93f magnitude-scaled tolerances, 2bfd921 sensitivity scale + one-sided error memory). FullDOF b16e4a3 read-only; disposable copies in scratchpad. ff-base worktree removed.
- Env: ~/ffenv (py3.13), editable fullflow; FULLFLOW_ROOT=/home/user/FullFlow. Tools: consumer_short.py, scratchpad/tools/kinks.py (one-sided diagnostics).
- Architecture: demand-driven partial stage solve (closure, Tarjan levels, exact rows, Broyden secant blocks with periodically re-measured contraction), per-point verification of value-based exact rate rows, one-sided probes for structure checks and stage matrices, keyed sample cache, step memory, kink-aware Richardson with tolerances scaled by quantity magnitude and sensitivity, one-sided error memory.
- Rejected: joint Newton across levels (slower, broke order-2 reads); contraction floors; positive-sample reuse for one-sided (no gain).
- Measured: consumer t=0.15 253 -> 54 s; t=1.0 507 -> 96 s (manual 4.6 s). Full flight T=26: 5648 s (cbf540d) -> 3692 s (447a93f) -> 2222 s (2bfd921); final altitude 20559.4504 vs manual 20559.4533. Manual full 20.4 s (~110x). t=10 segment 945 -> 868 s.
- Fixture ratios 13/13/16x (orig 22/30/36x), acc_err <1e-12. benchmark.py 1.17/1.10/1.01. Derivative-free within noise. 59/59 examples (cand5-all). tests/ 11 pass.
- Open: late-flight cost dominated by whole-network samples at kinks (bang-bang/tables) and history-mapped ullage rates whose coefficients do not converge (inconsistent order-1 coefficient); consumer remains orders of magnitude slower than its history-difference twin.
