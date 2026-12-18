# FullFlow 5.0.2 handoff

**Next action — A2.** Reference runs in progress. The last engine revision inspected was `8ea17ae`.
The last [results table](RESULTS.md) describes DESIGN step 5 and predates 18 further changes.
The engine is partway through step 6. Earlier correctness checks remain open.

## Start and stop

Read [AGENTS.md](../AGENTS.md), all of this directory and the owner's original brief.
Check `git status -sb` and `git log -8 --oneline` against the remote performance branch.
Preserve any work newer than this log. Each checkbox below is a stopping point.
Follow the owner's chosen range. If asked to pause, finish saving the current safe change
and report anything incomplete. Never mark a failed or unrun check as passed.

- Work and push only on FullFlow's `performance` branch. Use small, tested changes, no
  co-author lines. Keep the examples working unchanged. Never publish, tag or open a PR.
- With each change update the current action above and append to the log below.
  Record the section, files, decision, checks and outcomes, remaining failures and
  exact next command. Use `git log --oneline -- context/HANDOFF.md` to find revisions.
  Update RESULTS.md for measurements and DESIGN.md for design changes. Keep the
  original goals and historical results. Verify the push and give the owner the hash.
- Only the optional `accuracy` argument and conditional llvmlite dependency are approved.
  Ask about any other visible change with a before/after example and continue independent work.
- Keep private instructions, revision IDs, scratch paths, outputs and diagnostics outside
  this repository. Give the owner a private resume note in chat at each stop with the
  pinned revision and how to regenerate missing artifacts. In public use only
  “a private vehicle model”, speedups and relative differences.

## Checkpoints

[GOALS.md](GOALS.md) sets the targets. [CHECKS.md](CHECKS.md) defines the tests.
Use at least three runs for timing medians. Compare every track at identical saved times.
Keep tolerances, checks and output density intact.

### A. Reproduce before editing the engine
- [x] A1. Fetch the private vehicle model's main branch, report and pin its newest revision in a scratch copy outside both repositories. Keep the source read-only. Set up and verify the reference and work interpreters.
- [ ] A2. Save 5.0.1 example, vehicle and private baselines first. Include whole scripts and the small-step reference. Reproduce the current failures and refresh the step-5 comparison on the pinned inputs.

### B. Close the safety gaps
- [ ] B1. Declare llvmlite where supported. Repair imports and run the suite with and without compilation. Add Python 3.11 and 3.14 checks.
- [ ] B2. Fix snapshot and repeat failures one example at a time. Check identical values, steps, evaluation counts and saving after restore.
- [ ] B3. Cover the remaining RISKS.md issues, including switch costs and verbose output. Investigate every accuracy miss, including near-zero tracks. Report unresolved differences explicitly.

### C. Finish DESIGN step 6
- [ ] C1. Profile history, event location, rate probes, consistency and sampled Sequences. Check shared tables, derived values and false loops. Add synthetic patterns to vehicle.py when needed.
- [ ] C2. Handle outside calls and mixed Python execution. Verify fallback reporting, current inputs and side effects. Measure with and without outside code.
- [ ] C3. Run the full step-6 comparison below. Profile every remaining Python component and report gaps.

### D. Steady solves and linearization
- [ ] D1. Use the shared graph for steady Newton solves. Check bounds, loops, sparse scaling and custom components.
- [ ] D2. Use graph derivatives for linearization. Verify against hand calculations and differences, including transient operating points and outside functions.

### E. First solve and cache
- [ ] E1. Measure compilation cost and when it pays. Test reusable code, invalidation, changed inputs, separate processes and damaged or unwritable caches.
- [ ] E2. Compare cold, cached and repeat solves plus whole scripts against GOALS.md. Check each first-solve limit separately.

### F. Adaptive accuracy
- [ ] F1. Implement the approved higher-order method per DESIGN.md. Preserve default behavior and test algebraic constraints, stored quantities, events and output timing.
- [ ] F2. Show convergence as accuracy tightens and compare equal-error timings. Run the full step-9 comparison.

### G. Minimum targets and practical limits
- [ ] G1. Run all examples and stress checks in CHECKS.md. Profile and improve every shortfall against GOALS.md. Document attempts, gains, measured limits and remaining misses.
- [ ] G2. Once minimum targets are met, write the five matching C models listed in GOALS.md under context/limits. Check answers and bring each repeat within twice its C time.
- [ ] G3. Measure the remaining DESIGN.md ideas individually. Record each gain and continue until three consecutive ideas each gain less than 10% across the benchmarks.

### H. Final verification and documentation
- [ ] H1. Remove obsolete paths while preserving Python fallback. Update README, guides, changelog and version to 5.0.2. Recheck all examples, tests and supported environments.
- [ ] H2. Repeat the full comparison and check for a newer private main revision. If newer, also test it against its own 5.0.1 baseline. Finish RESULTS.md and the owner's report, including C ratios, Python fallbacks, model recommendations and open decisions. Leave working notes in place.

## Full comparison at A2, C3, F2 and H2

Use the same pinned private inputs. Run the original 35 s case, 300 s through shutdown
and apogee, wind with tilted rail, both valves event-driven, and both sampled at 10 Hz.
Once available, compare accuracy mode with very small dt. Check time per step throughout
the long run. Require at least 100× repeat speedup, aim beyond 300×, no first-solve
slowdown including compilation, and default differences at most 1e-6 of each track's
peak magnitude. Check that every component compiles. Give details privately.
For public benchmarks record first, repeat, whole-script time, worst difference and
measured cost breakdowns separately. Explain each sub-100× result with evidence.

## Log

- **Planning at engine revision 8ea17ae.** No engine edits. Python 3.12 with llvmlite
  0.50.0 passed 57 tests via `python -m pytest tests -m 'not slow'`.
  `python -m pytest tests/test_examples.py -k repeat_matches_first` passed two and
  failed engine startup, stock market, bang-bang control and sudden valve opening.
  Without llvmlite, test collection failed and all 12 known-answer and repeat tests
  failed on import from Engine/compiler/context.py. Public vehicle spot check across
  three paired runs gave median 57.2× repeat, 3.063 s first, 1.21e-7 worst difference
  and identical save times. Other tests ran concurrently. Remeasure on a quiet machine.
  No new private comparisons. Next run `git fetch origin main` in the private checkout
  for A1, then follow CHECKS.md.
- **A1.** Verified Python 3.13.5 imports from the isolated 5.0.1 wheel and the editable
  performance checkout. Both have NumPy 2.5.5, SciPy 1.18.1, FullPlot 2.0.1 and
  ThermoProp 2.1.2. The work environment adds llvmlite 0.50.0 and pytest 9.2.0.
  The private vehicle model is pinned in scratch. Next run the reference commands
  in CHECKS.md from a clean scratch copy and retain the resulting archives outside Git.
