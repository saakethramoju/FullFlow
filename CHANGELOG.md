# Changelog

## 5.0.0

**Rates of change with `.derivative`.** Every numeric `State`, `StateArray`,
Lookup or Map output and derived expression now has a `.derivative`: its rate of
change over time. You can track it, export it, chain it (`x.derivative.derivative`)
and use it inside your equations, for example a damper force or an inertia term:

```python
acceleration = velocity.derivative
head <<= density * g * height + density * length * flow.derivative / area
```

- In a transient run the rate is consistent with how FullFlow steps through
  time, so equations that read rates are solved together with everything else.
  A State you integrate in `dynamics` reports exactly the rate you declared.
- At the start of a run and right after an event (a Sequence switch, a Sensor
  trigger or a time breakpoint), FullFlow estimates rates from a few small
  look-ahead steps. A sudden jump therefore never shows up as a huge spike.
- In a plain steady-state solve every rate is 0 (`network.time.derivative` is 1).
  In a steady-state time sweep, quantities report how fast they change from one
  sweep point to the next.
- Asking for a rate that cannot be computed raises `DerivativeError` instead of
  returning a made-up value. Models that never use `.derivative` are not slowed
  down by it.

**Built-in components use `.derivative`.**

- `Volume` takes the rate of a changing volume from `volume.derivative`, so
  its boundary work is also right at the start of a run and after events.
  Models with a changing volume can therefore differ slightly from 4.0.8. The
  `volume_derivative` argument is gone.
- `Actuator.velocity` is gone. Use `position.derivative`, which also reports
  the speed when there is no rate limit.

**Faster solves, same results.** The solver was rebuilt. Apart from the
removed arguments and the `Volume` change described here, your models and
results files work as before, and results agree with 4.0.8 to solver accuracy.

- Most examples finish about 1.8 times faster than with 4.0.8 overall. Long
  transient runs gain the most (often 2 to 3 times; the combustion nozzle
  example drops from about 95 to 45 seconds). Very short runs take about the
  same time as before.
- On long runs FullFlow compiles parts of your model into fast native code by
  itself. There is nothing to configure. Results are the same with or without
  it, and if the compiler cannot be loaded on your machine everything still runs,
  only more slowly. CasADi, which provides this, is now a regular dependency.
- Every accepted time step is double-checked against your component code, so
  speed never comes at the cost of a silently wrong answer.

**Fewer solver settings.** FullFlow now picks its numerical methods by itself,
so the tuning settings are gone: `solver_method`, `jacobian_method`, `ftol`,
`xtol`, `gtol`, `state_max_passes`, `state_tolerance`, `max_step_retries` and
`minimum_dt`. Passing one raises `TypeError`, like any unknown keyword; delete
it from your call. What took their place:

- Newton's method with automatically built Jacobians, and a bounded
  least-squares backup when Newton cannot converge.
- `rtol` alone decides when a solution is accepted, as before.
- Components that depend on each other are evaluated together until they agree.
- A failed time step is halved up to eight times, as before.

The settings that remain are `dt`, `t_final`, `rtol`, `filename`, `history`,
`group`, `verbose`, `statistics`, `ignore_balances`, and for `SteadyState`
also `static` and `exceptions`.

**Clearer printed statistics.** The `verbose` and `statistics` printouts use
plain names, such as "compute time" instead of "wall" and "model evaluations"
instead of "residuals". The keys of `transient.work_statistics` and of the
saved results are unchanged and are now documented.

**New examples.**

- `examples/transient/31cruise_control.py`: a cruise controller that gets the
  closing speed from `gap.derivative`.
- `examples/transient/32stock_market.py`: traders who react to
  `price.derivative` and `price.derivative.derivative`, giving price
  overshoot, ringing and boom-bust cycles.
- `examples/transient/33predator_prey.py`: the classic hare and lynx cycle,
  then lynx whose births read the hare trend through `hares.derivative`,
  which damps the cycle.

**Known limitations**

- `linearize()` raises `LinearizationError` for a network whose equations read
  the `.derivative` of something that can change, other than a State integrated
  in `dynamics`: for example a `Volume` whose volume depends on its pressure,
  follows a time schedule or is chosen as an input. Constants have rate 0, and
  rates that are only tracked are fine.
- Third and higher derivatives amplify numerical noise. With small time steps
  they can be rough.
- In a steady-state time sweep, the rate at the first point compares against
  the starting guesses, not a solved point.
- Objects returned by a `Lookup` function should only be changed by that
  `Lookup`. Changing them from other code can make rolled-back steps restore
  the changed object.

## 4.0.8

- Improved transient event prediction, nonlinear recovery, fixed-time
  consistency solving, Jacobian reuse, and solver work diagnostics.
- Reduced repeated solver setup and evaluation work, including live
  expressions and `StateArray` reads.

## 4.0.7

- Added consistent transient initialization and fixed-time command reconciliation that preserve integrated states, rollback, and accepted-step history.
- Added tracked history mode, improved reusable Jacobian, StateArray, snapshot, and checkpoint handling, and expanded transient timing diagnostics.

## 4.0.6

- Improved adaptive numerical Jacobian coloring and prediction-verified reuse without fixed network-size or timestep-age gates.
- Reduced redundant live-array evaluation during transient fixed-point convergence checks.
- Avoided repeated evaluation of shared live array expressions when reading derived `StateArray` groups, preserving scalar-member behavior and shape validation.

## 4.0.5

- Added live vector and matrix operations and group derivation for `State` and `StateArray`, with an array-math example.

## 4.0.4

- Exposed the current transient timestep as `Component.dt` and accepted-step history arrays through `StateArray.previous` and `StateArray.second_previous`.

## 4.0.3

- Added live numeric State fields and StateArray groups with scalar equation expansion, shape/ownership validation, and safe histories, checkpoints and linearization.
- Exported native time-first numeric HDF5 fields and compact array summaries; added draining-tank and thermal-cell examples and array documentation.

## 4.0.2

- Simplified HDF5 solver and linearization paths by removing the redundant `runs/base` groups.
- Improved steady-state and transient performance with Jacobian coloring, sparse linear solves, guarded Jacobian reuse, and faster state/checkpoint handling.
- Improved Sequence control with accepted-step, continuous, sampled, and event-driven feedback; fixed timestep-boundary switches by retaining the committed right-hand commands through floating-point time rounding and applying the per-timestep switch limit only within each requested timestep.
- Added structured steady/transient result dictionaries and `history="summary"` for compact extrema, final values, HDF5 summaries, and final-point linearization; removed `return_type`.
- Supported direct Component references and added `Network.snapshot()`/`Network.restore()` for repeatable simulations, with improved identity preservation through retries and linearization.
- Removed the Model/ModelOption API and associated exports and sweeps, and added new examples.

## 4.0.1

- Fixed transient residual scaling, startup convergence, and time validation, and improved checkpoint, result-history, and export reliability.
- Removed `save_dt`; transient and quasi-steady results now retain every accepted step for historical linearization. Updated examples and documentation accordingly.

## 4.0.0

FullFlow 4.0.0 adds local linearization of coupled nonlinear network models for sensitivity analysis and control-system development.

### Linearization

- Added `SteadyState.linearize()` and `Transient.linearize()` as native solver methods, without import-time class modification.
- Added continuous-time state-space linearization in physical conserved-state coordinates, returning `A`, `B`, `C`, and `D`, baseline vectors, variable labels, and operating-point metadata.

### Limitations

- Models are local, continuous-time, and valid only within a fixed operating mode.
- The implementation does not include event-time sensitivities, automatic state-space simulation, model reduction, or universal protection against side effects in arbitrary custom components.

## 3.0.0

FullFlow 3.0.0 focuses on solver performance, transient robustness, consistent
examples, and concise user-facing documentation.

### Solver performance

- Added a safeguarded modified-Newton transient solver with numerical Jacobian
  construction, Broyden updates, backtracking, and automatic SciPy fallback.
- Added guarded Jacobian reuse between compatible transient timesteps.
- Added accepted-step prediction and validation to improve transient initial
  guesses without reusing stale state or control information.
- Reduced repeated state discovery, allocation, conversion, and component
  evaluation work in steady-state and transient residual calculations.
- Added compact state snapshots and cached runtime metadata with network-version
  invalidation.
- Improved invalid-trial handling so temporary property-evaluation failures can
  be rejected without immediately terminating a nonlinear solve.

## 2.0.3

### Sequence inputs

- Normalized State-like `Sequence(function=..., inputs=...)` values through their
  canonical `.as_state()` representation when available.
- Fixed Lookup input attributes used by function-based Sequences so controller
  logic reads the previous accepted timestep value instead of the current
  nonlinear trial value.
- Preserved existing behavior for direct `State` inputs, plain constants, and
  list/tuple input containers.

## 2.0.2

- Updated the FullPlot dependency to `fullplot>=0.1.1`.
- Updated Sensor missing-data documentation to match current `extend` behavior.
- Updated the test-data anchoring example to use shared `TimeAxis.window(...)` windowing.

## 2.0.1

### PID controller

- Reworked PID integral action as a normal public FullFlow dynamic State instead
  of advancing controller history inside repeated nonlinear residual evaluations.
- Added ``integral_error`` and ``integral_error_dot`` as the PID dynamic pair so
  the implicit transient solver integrates accumulated error with the rest of the
  network.
- Changed derivative history to use the previous accepted ``error`` and network
  time through the public ``State.previous`` interface.
- Made transient takeover bumpless whether ``trim`` is omitted or supplied.
  The initialized command now defines the first PID output in both cases.
- Kept ``trim`` as a live feed-forward contribution after startup, so later trim
  changes still move the requested command immediately.
- Improved conditional-integration anti-windup so it considers the direction of
  the integral contribution and supports either sign of integral gain.
- Added public controller diagnostics for proportional, integral, derivative,
  raw command, saturation status, and startup command bias.
- Added clear validation for reversed command limits and derived, non-writable
  command States.
- Kept the PID transient-only so steady-state solves preserve the user-established
  plant command and the controller takes over when transient integration begins.
- Did not add or remove PID constructor arguments.

### Sequence examples

- Replaced hidden mutable closure state in the bang-bang tank main-valve example
  with an accepted-timestep Sensor-triggered command for the one-time opening
  event.
- Updated bang-bang and relief-valve hysteresis examples to retain their previous
  accepted command through explicit State inputs rather than hidden Python
  closure variables.
- Preserved repeated relief-valve open/close/reopen behavior within one transient
  simulation.
- Added comments explaining when to use a one-time Sensor command versus
  repeatable State-based hysteresis.

## 2.0.0

### Packaging

- Replaced the previous local development dependency on FullPlot with the PyPI dependency `fullplot>=0.1.0`.
- Updated PyPI metadata, keywords, classifiers, and package description.
- Added wheel license inclusion through `license-files = ["LICENSE"]`.
- Added optional dependency groups:
  - `thermo` for ThermoProp-backed examples and workflows.
  - `examples` for the full example dependency set.
  - `dev` for testing and release checks.
- Added source-distribution inclusion rules for README, changelog, license files, publishing notes, examples, tests, and docs.
- Cleaned generated files, macOS resource-fork files, `__pycache__`, `.pyc`, `.DS_Store`, virtual-environment artifacts, and build output from source archives.
- Updated the PyPI release workflow so tests run before build and publish.

### Documentation

- Expanded the README into a user guide.
- Added detailed README sections covering:
  - Installation and optional extras.
  - Dependency model and the new PyPI FullPlot dependency.
  - Core concepts: `Network`, `State`, `Component`, `Balance`, and `Model`.
  - Static evaluation, steady-state solving, transient solving, quasi-steady sweeps, and HDF5 output.
  - Every public solver option for `SteadyState.solve(...)` and `Transient.solve(...)`.
  - Component authoring and dynamic-equation conventions.
  - Component catalog grouped by flow, compressible flow, nodes/storage, heat transfer, convection, friction factors, turbomachinery, propulsion, maps, lookups, sensors, sequences, PID controllers, and actuators.
  - Lookup, map, sensor, sequence, controller, and actuator examples.
  - Units, debugging workflow, and development checks.
- Expanded docstrings for core public classes including `State`, `StateLike`, `Balance`, `Component`, `Network`, and `Model`.
- Expanded docstrings for the public solver front ends `SteadyState` and `Transient`.
- Added or expanded component docstrings for all currently exported components:
  - General flow: `FlowTube`, `AdiabaticFlow`, `DarcyWeisbach`, `DischargeCoefficient`, `CavitatingVenturi`, `SeriesCdA`, `ParallelCdA`, `RectanglePoiseuille`, `EllipsePoiseuille`, `CircularAnnulusPoiseuille`, and `HydraulicDiameter`.
  - Compressible flow: `CompressibleOrifice`, `IsentropicDiffuser`, and `IsentropicNozzle`.
  - Nodes/storage: `Volume`, `Solid`, and `Composition`.
  - Heat transfer: `Conduction`, `Convection`, `Radiation`, `AmbientRadiation`, `TemperatureRecoveryFactor`, `AdiabaticWallTemperature`, and `EckertReferenceTemperature`.
  - Convection coefficients: `Gnielinski`, `Miropolskii`, `Petukhov`, `SiederTate`, `DittusBoelter`, `Bartz`, `NaturalConvection`, and `ChurchillChu`.
  - Friction factors: `Colebrook`, `Churchill`, and `PetukhovFriction`.
  - Turbomachinery and propulsion: `Rotor`, `GasTurbine`, `ConstantDensityPump`, `PolytropicPump`, `SpecificImpulse`, and `IdealCharacteristicVelocity`.
  - Data/control/instrumentation: `Lookup`, `LookupAttribute`, `Map`, `Sensor`, `SensorEvent`, `SensorCondition`, `Sequence`, `SequenceCommand`, `SequenceCondition`, `SequenceAbort`, `PID`, and `Actuator`.
- Added detailed docstrings for `Component.setup(...)`, component initialization helpers, model-option helpers, and export-control hooks.
- Expanded FullFlow-specific exception docstrings so user-facing failures are easier to understand from `help(...)` and IDE inspection.
- Added `PUBLISHING.md` with release-check, build, artifact-inspection, and publishing instructions.
- Updated `THIRD_PARTY_LICENSES.md` to include FullPlot and the optional ThermoProp integration model.

## 0.1.3

### System Core

- Added a shared `StateLike` protocol/helper layer so `State`, `CallableLookupAttribute`, and future state-compatible proxies are handled consistently without unsafe dynamic probing.
- Added a monotonic `Network.version` and public `Network.mark_dirty()` / `mark_structure_changed()` hooks so solver runtime metadata can be cached safely and invalidated only when network structure changes.
- Refactored `State`, `Composition`, `Balance`, `Component`, and `Network` for a smaller, faster core API.
- Removed the unused `Exceptions` package and replaced it with direct built-in exception types.
- Replaced NumPy usage in core containers with standard-library math where possible to reduce import overhead.
- Added cached constructor metadata in `Component.setup()` to avoid repeated signature inspection.
- Streamlined component setup so only declared constructor parameters become public component attributes.
- Added cached Network iteration-variable metadata, labels, bounds, and values with automatic invalidation when components or balances are added or removed.
- Preserved the existing readable `Network.iteration_variables` summary while adding `iteration_variable_labels`, `iteration_variable_summary`, and `iteration_variable_states` for diagnostics and solver internals.
- Centralized residual normalization and export serialization in `Network` to remove duplicated component/balance logic.
- Kept support for assignable state-like lookup attributes as iteration variables, including `CallableLookupAttribute` inputs such as `eq.pressure`.

### Solvers

- Added clean transient stopping for sensors with unavailable test data when `extend=False`.

- Refactored `SteadyState.py` into a thin public wrapper backed by the modular `Solvers/steady_state/` implementation.
- Added a network-version-aware runtime plan/cache for iteration variables, bounds, component evaluation callables, residual owners, and state-settling references.
- Reduced repeated network introspection inside residual evaluations and state-settling passes.
- Preserved existing `SteadyState(network).solve(...)` and `static_evaluate(...)` behavior.
- Added simpler call paths: `network.solve(...)`, `network.static_evaluate(...)`, `SteadyState(network).run(...)`, and `SteadyState(network)(...)`.
- Removed the placeholder `Transient.py` module.
- Hardened solver and network state discovery so dynamic `CallableLookup` objects are not accidentally treated as iterable compositions.

### Components

- Added active `Sensor` anchoring: sensors can now sample FullPlot Trace objects at solver time and expose a balance through `variable`/`data`. Missing data can either be extended through by holding the variable or stop a transient/forced-steady run cleanly.

- Streamlined scalar branch math used by discharge coefficients, regulators, nozzles, friction factors, pumps, and selected compressible-flow components. Common reversible-flow helpers now live in `Branches/_flow_math.py`, preserving existing equations while avoiding unnecessary NumPy scalar dispatch.
- Reduced component import overhead by keeping NumPy only where arrays/root solving are actually needed.
- Improved `CallableLookup` performance by caching dynamic attribute proxies, callable signatures, reusable-object update signature checks, and optional memoized lookup results via `memo_size`. Added the `lazy` alias for deferred lookup evaluation.
- Made ThermoProp-dependent combustion chamber utilities import ThermoProp lazily so importing `fullflow` does not fail in environments where optional ThermoProp objects are not being used.
- Added `Component` helper methods for custom components: `_iteration_variable_names`, `values(...)`, `value(...)`, `numeric(...)`, `residual(...)`, `assign(...)`, `assign_state(...)`, `make_state(...)`, and `iteration_states(...)`. These simplify user-written components without changing existing component physics.
- Added lower-case public re-export paths under `fullflow.core` and `fullflow.components.*` while preserving legacy imports from `fullflow.System.*`.

### Packaging

- Cleaned release artifacts by excluding `.git`, `.venv`, `__pycache__`, `__MACOSX`, and `.DS_Store` from generated source zips.

### Documentation

- Expanded and standardized NumPy-style docstrings throughout FullFlow.

- Added detailed parameter documentation across components, including:

  - Inputs
  - Outputs
  - Units
  - Optional parameters
  - Solver-related variables

- Added governing-equation documentation for fluid, thermal, and network components.

- Added residual-equation documentation for iterative components.

- Added iteration-variable documentation where applicable.

- Improved documentation consistency across:

  - Fluid-flow components
  - Heat-transfer components
  - Thermal-network components
  - Solver utilities

- Improved readability of component documentation for both users and developers.

- Improved MkDocStrings compatibility and API-reference generation.

- Improved rendering of parameter and output tables within generated documentation.

- Improved consistency between source-code documentation and published API references.

- Expanded inline engineering notes and implementation references throughout the codebase.

### Improved

- Improved project documentation structure and navigation.

- Improved generated API-reference quality.

- Improved maintainability of component documentation.

- Improved consistency of engineering terminology and units throughout the library.

- Improved support for future automated documentation generation and website expansion.

## 0.1.2

### Documentation

- Added comprehensive NumPy-style docstrings throughout FullFlow components.
- Standardized component documentation format across the library.
- Added governing equations, residual definitions, iteration variable descriptions, and parameter documentation where applicable.
- Improved MkDocStrings compatibility for automatic API reference generation.
- Improved generated documentation readability and consistency.

## 0.1.1

### Added

- Added example gallery to the project documentation.
- Added pump-fed rocket engine example.
- Added mixture splitter example.
- Added counterflow heat exchanger example.
- Added model comparison and correlation sweep example.
- Added project metadata, keywords, classifiers, and URLs.
- Added Pandas dependency for DataFrame-based solution export.
- Added OpenPyXL dependency for Excel export support.
- Added GitHub Actions workflow for automated PyPI releases.

### Improved

- Improved package structure and import behavior.
- Improved documentation and project presentation.
- Improved README with feature overview, applications, and usage examples.
- Improved PyPI metadata and package discoverability.
- Improved dependency management and release workflow.

## 0.1.0

### Added

- Initial FullFlow package structure.
- Added System package.
- Added Solvers package.
- Added Exceptions package.
- Added Utilities package.
- Added uv-based build configuration.
