# FullFlow 5.0.2 — remaining performance work

Continue optimizing FullFlow on `performance`. Read [AGENTS.md](../AGENTS.md) and every file in `context/` first. All prior instructions, approvals, confidentiality requirements and performance goals still apply. Check the latest code and results before assuming an issue is still open.

Work through the sections in order. **Prioritize sections 1–4** for everyday use and repeated vehicle studies. Keep looking for gains beyond 100×. In particular, establish what users get on the actual second solve and how that compares with a fully warmed-up study.

## 1. Verify correctness and reliability

Before further optimization:

- Reproduce the two cases in [TEST_FAILURES.md](TEST_FAILURES.md), check the subsequent fixes and resolve any remaining failures.
- Investigate every accuracy discrepancy above 1e-6 of the track's largest magnitude. Demonstrate which differences come from bugs in 5.0.1, numerical rounding or the new backend. Keep comparisons against the released version even when a corrected baseline helps explain a difference.
- Run every example with and without compilation available.
- Check that changes to inputs, component attributes, tables, functions, closures, model structure and controller memory never silently reuse incorrect compiled code.
- Test cache corruption, concurrent processes, repeated restores, interrupted runs and long simulations.
- Test networks with 100, 1,000 and 5,000 unknowns. Check time and memory for quadratic growth.
- Add regression tests for every issue discovered. Keep assertions strong enough to catch the original failures.

## 2. Improve actual first and second solves

A repeat in [GOALS.md](GOALS.md) means the second solve in the same process. For every benchmark and private flight, measure each of these separately:

- First solve with an empty disk cache.
- First solve in a fresh process with an existing disk cache.
- Second solve in the same process after restoring the starting snapshot.
- Fourth and fifth solves, including any additional compilation.
- Fully optimized repeat.
- Total elapsed time for 1, 2, 5, 10, 100 and 1,000 solves.

Investigate background compilation while existing code runs, keeping the entire compiled model between processes including its dependency graph and evaluation schedule, and incremental compilation when only part of a model changes. Try reducing LLVM generation and optimization time, sharing common routines across unrelated models and eliminating repeated inspection, setup and allocation.

Aim for the second solve to match current long-study speed without slowing the first solve. Eliminate the large compilation penalty on the fourth or fifth solve wherever possible. Account for all compilation costs in total elapsed times.

## 3. Push the private vehicle model further

Fetch the newest `main` of the private repository, report its revision privately, pin it in a scratch copy outside both repositories and establish fresh 5.0.1 baselines. Treat the private repository as read-only. Follow the original private flight instructions and [CHECKS.md](CHECKS.md). Check for a newer revision at the end and, if needed, compare it separately with its own 5.0.1 baseline.

Build on the reported 100–200× study speedups. **Aim for 300–500× or further.** Investigate:

- Separating timestep-dependent and independent terms of the Newton matrix so it can be reused accurately when step sizes change.
- Reducing Jacobian rebuilds after switches.
- Higher-order interpolation to locate events while preserving event tolerances.
- Moving remaining event, sample and consistency orchestration out of Python.
- Eliminating repeated array arithmetic, allocations and temporary buffers.
- SIMD for array operations, powers, trigonometric functions and interpolation.
- Reusing interpolation intervals when successive inputs are close.
- Faster linear solves that exploit the mathematical structure of the network.
- Faster initialization and snapshot restoration.
- Removing Python overhead between compiled operations.

Use the previously investigated direct-rate method only where its mathematical assumptions hold. Seek other valid approaches for coupled rates and consistency equations.

Run every previously specified flight variant. Verify every track, event time and saved point. Measure time per step throughout the long flight to check for slowdown.

## 4. Finish steady-state acceleration and linearization

- Implement compiled steady-state Newton iterations.
- Reuse steady-state network structure, dependency graphs, compiled code, sparsity patterns and applicable matrix factorizations across solves.
- Optimize parameter sweeps and repeated operating-point calculations.
- Implement compiled linearization with the existing automatic differentiation infrastructure. Obtain derivatives exact to rounding wherever possible, limiting numerical differentiation to unsupported external operations.
- Test against analytical systems and independent numerical references, including transient operating points and external functions.

Measure cold, cached and repeated performance separately.

## 5. Improve models with external dependencies

Target at least 50× speedup in FullFlow's own work and fewer external calls.

- Investigate why some models make more external calls than 5.0.1.
- Differentiate external functions with respect to their own inputs.
- Reuse evaluations whenever the relevant inputs and dependencies genuinely remain unchanged.
- Investigate automatic compilation of compatible external Python functions.
- Benchmark every affected example with the package and with recorded input/output replay.
- Keep recommendations for ThermoProp and FullPlot in [SUGGESTIONS.md](SUGGESTIONS.md). Leave those repositories unchanged and keep the backend independent of specific packages.

## 6. Complete the handwritten C comparisons

Finish the five matching C programs in `context/limits/` for `33predator_prey`, `18relief_valve`, `21gas_turbine`, a model using `Map` and `vehicle.py`. Use equivalent equations, integration methods, tolerances, event handling and saved outputs. Verify results before comparing times.

The recorded predator-prey result of 8–10 times the C execution time leaves substantial room. Profile the gap for every model. Try specialized linear algebra, loop fusion, memory layout improvements, automatic differentiation strategies, vectorization, eliminating redundant computations and improving generated machine code.

Aim for FullFlow to take at most twice the C time. For every remaining gap, provide measured evidence of what was tried, how much each attempt gained and what limits further improvement.

## 7. Push adaptive accuracy further

- Verify convergence on stiff systems, algebraic constraints, discontinuities, event-driven controls and systems with multiple timescales.
- Compare against independent, high-accuracy numerical references.
- Measure speed at the same actual error, including the private vehicle model.
- Investigate whether implicit higher-order methods such as Radau or ESDIRK outperform the current extrapolation method.
- Preserve backward Euler behavior when `accuracy` is omitted. Obtain approval before introducing any additional public arguments.

## 8. Optimize the entire script

Measure and improve package imports, network construction, model inspection, snapshots and restoration, HDF5 writing, history storage, printing and diagnostics, Monte Carlo multiprocessing and memory consumption. Preserve functionality, output completeness and numerical accuracy.

## 9. Final measurements and stopping criteria

Update [RESULTS.md](RESULTS.md) for every example, every public vehicle benchmark and every private flight, subject to the confidentiality rules below. Include:

- First, second, cached and fully optimized solve performance, with the additional timings from section 2.
- Whole-script performance separately from solve time.
- Accuracy and worst differences, memory consumption and remaining Python execution.
- Comparisons with handwritten C.
- Every attempted optimization and its measured gain or regression.

Use medians of at least three independent measurements and report variability. Keep fastest observed repeats separate from the primary results. Document when compilation occurs and the work charged to each solve.

For each major remaining bottleneck, continue pursuing meaningful optimizations until three consecutive distinct ideas each gain less than 10% across the relevant benchmarks. Record each attempt separately.

## Working rules and handoff

- Preserve the original rules and subsequent decisions. Work and push only on `performance`. Leave `main` alone. Do not open a pull request, tag or publish.
- Commit and push small, tested changes frequently. Create and maintain `context/PROGRESS.md` starting with the first work session. Record completed work, current work, outstanding problems, unsuccessful experiments and the exact next task so another session can resume immediately.
- Send the owner a brief update after each numbered section. Continue without waiting unless a decision requires approval. For any new model-author-visible change, ask with a short before-and-after example and continue independent work.
- Keep all private names, revisions, code, maps, data and detailed results out of this public repository, including history, tests and progress notes. Use only “a private vehicle model” and report only speedups and relative differences here. Give the owner the details privately.
- Preserve numerical accuracy, compatibility, maintainability and generality. Never loosen tolerances, skip checks or save fewer points. Only Sensor, Sequence, Lookup and Map may receive special treatment. Custom components must benefit equally.
- Account for slower cases openly, including compilation decisions and benchmark definitions. Pursue a better general backend architecture if the evidence supports it, regardless of the effort already invested.
- Leave AGENTS.md, CLAUDE.md and `context/` in place.

Finish with an honest assessment of how close FullFlow is to its practical performance limit, what remains possible and whether 5.0.2 is ready. Include any decisions the owner still needs to make.
