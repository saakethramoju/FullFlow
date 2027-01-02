# Changelog

## 6.0.2

- Fixed wrong numbers in a model where one component looks up a table with an array of positions, such as `table[np.searchsorted(x, values)]`, and another component reads that result directly. The second one could keep the first numbers of the run, with no error. Use this version if a component of yours gives an array that another one reads.
- A transient solve now warns when the whole model runs in Python instead of as compiled code, which can be many times slower. It says which component is the reason, once, after the solve has taken a second. Before, only `statistics=True` showed this.
- `MonteCarlo` can change one entry of a `StateArray` at the top of a file, such as `DIRECTION[1]`, where only an expression uses it. It said that `run()` does not reach it.
- Fixed `OverflowError: Python int too large to convert to C long` in a transient solve with a full history where a controller switches many times.
- A transient solve of a larger model keeps its matrix from one run of compiled steps to the next, as it was meant to. It was made again each time. Results agree within the tolerance of the solver.

## 6.0.1

- `math.hypot` and `math.atan2` in a component now run as compiled code. A model that called either of them ran in Python as a whole. A car on a track, held by `constraints` and solved with `adaptive=True`, is about 20 times faster. The numbers agree within the tolerance of the solver.
- Eleven more examples: a bouncing ball (`jump`, `abort`), a roller coaster (`constraints`), a comet (`adaptive`), a pottery kiln (`active`), cooling coffee (`Calibration`), a golf drive (`Sensitivity`), a zombie outbreak (`Network.load`), a fire extinguisher (`FlashingOrifice`, `Map.from_function`), a wind turbine (`Map.from_csv`), a skyscraper with a tuned mass damper (`modes()`, `response()`, `to_scipy()`), and finding mistakes in a model (`check()`, `compile=False`, `self.warning`).

## 6.0.0

The way a model is written stays the same, and the way it is solved is new: FullFlow reads the Python of the components and runs the whole model as compiled code.

In short:

- **Faster.** Of the examples whose first transient solve took more than a tenth of a second in 5.0.1, the median is 5 times faster. A transient that is solved again, as in a study, is 13 times faster at the median. A first steady solve is mostly a little slower.
- **Steps that choose themselves.** `solve(..., adaptive=True)` takes short steps where the model changes fast and long ones where it does not, and `dt` only sets how often results are kept.
- **Studies.** `MonteCarlo`, `Sensitivity` and `Calibration`, and a run that goes on from a file.
- **More that a model can say.** `constraints` for rods, rails and hinges, values that jump at an event, warnings of your own, smooth maps, and `Network.check()`, which says what is wrong with a model.
- **Plots included.** FullPlot is now `fullflow.plotting`.
- **Some numbers change.** Several built-in components had a wrong equation or a wrong limit, among them `Bartz`, `DittusBoelter` and `CavitatingVenturi`. Read "What Was Wrong" if you use them.
- **Some names are gone or changed**, such as `Actuator` and `solver.run()`. Most stop with a message that says what to write instead.

To update a model, read the next part, run it, and compare its results with the ones you had.

### What a Model Has to Change

- **`Actuator` is gone.** It read its own `position` and also set it, so a model that had one could not take its steps on compiled code. An actuator is a few lines, so a model defines the one it needs. A script that still uses it stops with `NameError`, and `fullflow.Actuator` says this. This one gives the same positions as the built-in one for a command with travel limits and a speed limit:

  ```python
  class Actuator(Component):
      """Follows a command at a limited speed, within its travel."""

      def __init__(
          self,
          name: str,
          network: Network,
          command: State,
          position: State,
          minimum: State,
          maximum: State,
          rate_limit: State,
      ):
          self.setup()

      def evaluate_states(self):
          previous = self.position.previous
          step = self.rate_limit.value * (self.network.time.value - self.network.time.previous)
          command = max(self.minimum.value, min(self.maximum.value, self.command.value))
          self.position.value = max(previous - step, min(previous + step, command))
  ```

  It is plainer than the built-in one: `position` needs a starting value, where the built-in one took the first command for an empty `State()`; the limits and the speed are all given, and the speed is not negative; and a position that starts outside its travel comes back at its speed, where the built-in one put it at the limit at once. The States `position_error`, `raw_command`, `limited_command`, `rate_limited` and `saturated` are gone with it. `examples/transient/27pid_throttle.py` and `29thrust_vectoring_lqr.py` define the component above and give the results they gave before.
- **`history="summary"` is gone.** Use `history="minimal"` with `store`, as in `store={"Altitude [m]": "max"}`, and read `result["Altitude [m]"]` where `result["tracked"]["Altitude [m]"]["max"]` was read.
- **`NaturalConvection` and `ChurchillChu` are gone.** Use `VerticalPlateConvection` for a plate that stands upright, with the same inputs and outputs, but `gravitational_acceleration` for `gravity` (see below): it gives the numbers of `ChurchillChu`, and others than `NaturalConvection`, which was a vertical plate too and jumped by 16 % at a Rayleigh number of 1e9. Use `HorizontalPlateConvection` for a plate that lies flat, with `faces_up=True` for the side that is exposed and the area divided by the perimeter as its length. Both take the size of the expansion coefficient, whatever its sign, so cold water, which shrinks as it warms, gives no complex number.
- **FullPlot is part of FullFlow**, as `fullflow.plotting`. Change `import fullplot as fplt` to `import fullflow.plotting as fplt`; every name and argument is the same, but for two errors: `FullPlotError` is `PlotError`, and `FullPlotMapError` is FullFlow's own `FullFlowMapError`. FullFlow no longer installs or uses the `fullplot` package, and does not take its traces: make them with `fullflow.plotting`.
- **Result files hold no `table` group.** It repeated every value of `components`, `sensors` and `tracks` in one long list, which made the files of the examples up to five times larger. Read a value where it stands, such as `components/Tank/pressure`.
- **A file keeps a State that holds more than 16 numbers only at the end of the run**, in `final`, unless it is tracked. Such are the positions or the profile along a rod: three arrays of 100 numbers made a file ten times larger than the rest of the run. Track a large array to keep it at every saved time. A `StateArray` is kept at every saved time, as before, and so is everything in the result in memory.
- **`Bartz` needs `throat_diameter`** where it is given `throat_converging_radius`, and stops with a message that asks for it.
- **A property called `constraints`** that returns anything but a list of pairs now stops with a message, since the name has a meaning of its own (see `constraints` below). Rename that property.
- **The records of a full history can share a list.** A list, a tuple or a dictionary of numbers and texts, of some thirty numbers or more, that a component holds and that stays the same is kept once for the steps it is the same at, so the `values` of such a record hold the same list at several times. Copy it before you change it.
- **A `Volume` with an energy balance needs an enthalpy for each flow in or out** that is not given as zero, and says so when it is made. It stopped only where such a flow was not zero during a solve. Likewise `HydraulicDiameter` with an area or a perimeter that is not positive, and `Composition` with a stream whose composition is None for a quantity that `solve` does not hold, or a mass without a State for each quantity, stop when they are made.
- **An input written as a `StateArray` is now always a `StateArray`**, however it is given. Before, anything but a `StateArray`, such as a list of numbers, became one State. An input written as `StateArray` with no size that is left out is still one empty State.
- **Each thing has one name.** A model that gives an old input is told the new one:
  - `gravity` of `VerticalPlateConvection` and `HorizontalPlateConvection` is `gravitational_acceleration`, as in the other components.
  - `downstream_pressure` of `GasTurbine` is `discharge_pressure`, as in the pumps.
  - `chamber_specific_heat_cp` of `Bartz` is `chamber_specific_heat`.
  - `is_cavitating` of `CavitatingVenturi` is `cavitating`, beside `choked` and `normal_shock`. A file saves it under the new name too. A script that reads `venturi.is_cavitating` stops with `AttributeError`: read `venturi.cavitating`.
- **One way in place of two.** `solver.run(...)` and `solver(...)` are `solver.solve(...)`. `state.set(value)` is `state.value = value`. `solve(static=True)` is `static_evaluate()`, which now takes `history` and `store` as well. The old ways stop with a message that says the new one, but for `static=True`, which stops with Python's `TypeError` for an argument it does not know.
- **`from fullflow import *` gives only FullFlow's own classes**: no other package, module or constant, such as `np`, `math`, `json` or `Path`. A script that used one of them from there imports it itself, as in `import numpy as np`. Helpers that only the package needs, such as `write_solution`, `safe_group_name`, `resolve_value`, `SequenceCommand` and `SensorCondition`, are no longer part of `fullflow`, and say in which module they are. `fullflow.RegularGridInterpolator` and `fullflow.wrightomega` are SciPy's: import them from SciPy.
- **What only the solver calls is out of sight**, under a name that begins with `_`: 19 methods of `Network` (`name`, `time`, `components`, `balances`, `track`, `snapshot`, `restore`, `save`, `load` and `check` stay), `Transient.began` and `left`, `SteadyState.residual`, `residual_in_python` and `evaluate_network_states`, what the solver calls of `Sequence` (`command`, `abort` and `jump` stay), of `Sensor` (`value` and `residual` stay) and of `Lookup` (what the guides name stays), five of `Component`, seven of `State`, and `Map.interpolators`. A component can now have an input called `export_attributes`, `active_in_solver`, `label` or `code`.

### What Was Wrong

A model that meets one of these gets other numbers now, or solves where it stopped.

- Built-in components:
  - `Bartz` with `throat_converging_radius`: the factor of the curvature was `hydraulic_diameter / throat_converging_radius` and is `(throat_diameter / throat_converging_radius)**0.1`, as in Bartz's equation. With a throat of 45 mm and a radius of 30 mm, the coefficient was 1.4 times too high at the throat and 3.8 times where the nozzle is 120 mm wide. Without a radius nothing changes; `hydraulic_diameter` stays the local diameter.
  - `Gnielinski`, `Petukhov`, `SiederTate` and `DittusBoelter` hold for turbulent flow and were used at any flow: `Gnielinski` gave a negative coefficient below a Reynolds number of 1,000, so that heat went from cold to hot, and the other three stopped with `ZeroDivisionError` at no flow. Below a Reynolds number of 2,300 they now give `laminar_nusselt_number`, a new input that is 3.66 unless you give another; above 4,000 the correlation as before; and in between a straight line from one to the other. Models whose Reynolds numbers stay above 4,000 are unchanged, except with `DittusBoelter`, below.
  - `DittusBoelter` had the Prandtl number to the power 1/3, which is Colburn's equation. It is 0.4 for a fluid that is heated and 0.3 for one that is cooled, chosen by the new input `fluid_is_heated=True`. For a fluid that is heated, the coefficient was 12 % too low at a Prandtl number of 7.
  - `CavitatingVenturi` with its default coefficients let the flow jump to four times as much where cavitation started. `noncavitating_discharge_coefficient` is now left out by default, and is then `cavitating_discharge_coefficient / sqrt(1 - pressure_recovery_factor)`, with which the flow is the same on both sides of that point. A coefficient that is given is used as before: give `noncavitating_discharge_coefficient=0.6` to keep the flows of the old default.
  - `Miropolskii` left the `- 1` out of its factor `1 - 0.1 (rho_l/rho_v - 1)^0.4 (1 - x)^0.4`, so the factor did not reach 1 where the two densities meet. A quality below 0 or above 1 counts as 0 or 1, where one above 1, or far enough below 0, stopped with `TypeError`, and the Stanton number is 0 at no flow.
  - `FlowTube` worked out friction with the upstream density also where the flow went back. It takes `downstream_density` there when that is given.
  - `IsentropicNozzle` with an `expansion_ratio` below 1, a nozzle that only converges, passed the choked flow of `throat_area` and not of its exit, so its flow jumped where it choked: by 2 for a ratio of 0.5.
  - `IsentropicDiffuser` gave supersonic flow where the pressures asked for more than the passage can pass, such as 0.105 kg/s at Mach 1.47 in a passage that narrows, where it chokes at 0.123 kg/s. It is choked at its smaller end there now. Where the pressures would drive the gas backward, nothing flows, where it stopped the solve before.
  - `IsentropicDiffuser` passed nothing where its two pressures were within a hundred-thousandth of each other, and its flow jumped where they parted further: a passage that narrows from 2 to 1 passed 0 at 0.99 Pa below an upstream pressure of 1 bar, where its flow is 0.000175 kg/s. It passes that flow now, and its temperature rise is worked out so that it keeps its digits near equal pressures and with a ratio of specific heats near 1, where the last digits of the flow may differ. Equal areas, which cannot change the pressure, pass nothing there as before.
  - `Radiation` with an emissivity, an area or a view factor of 0 stopped with `ZeroDivisionError`, and `TemperatureRecoveryFactor` with a Prandtl number below 0 gave a complex number. They give the limit of their equations now: no heat, but for a black surface 2, whose area does not count. `Colebrook` with a roughness below 0 gave a friction factor a hundred times too small, and takes it as a smooth wall now, as `Churchill` does.
  - `Composition` with a `mass` carried what an inlet is given out of the volume where the inlet's flow went back, so that a fraction could fall below zero. What leaves the volume has the volume's composition now.
  - `PolytropicPump` adds `shaft_power / mass_flow` to the enthalpy also where there is no head, as `ConstantDensityPump` does.
  - A passage that closes, with its area, diameter and flow at zero, stopped `Gnielinski`, `Petukhov`, `DittusBoelter`, `SiederTate`, `Colebrook`, `Churchill` and `PetukhovFriction` with `ZeroDivisionError`, and 15 components stopped, or gave NaN or a complex number, at a size or property of zero or below that a trial point of a solve can reach, such as a diameter of 0 or a temperature of −1 K: such a passage now carries no heat and has the friction of its laminar end.
- A steady solve through time, `SteadyState.solve(dt=..., t_final=...)`, could be far off at some points without a word, since each point was held to `rtol=1e-2` only. `rtol` is now `1e-8` there unless you give another.
- A steady solve could end far from an answer and report it as found: a flow asked of a chain of openings that cannot pass it ended 2.4 kg/s short, or at no flow, with `success = True`. An answer is now accepted only where one more Newton step would move each unknown by at most `rtol` of its size and not past a bound. A solve that can come no closer fails, and says which unknown would still move. Every example solves as before; the steady start of `23water_hammer` is closer, and its run differs a little.
- Where Newton stopped at a point that this test showed was no answer, the steady solve failed, though the backup solver from the same start finds the answer. It now goes on with the backup solver, and fails only where that finds none either, with the same message as before.
- A sampled function is given the time of its sample, such as 0.5, where it was given the sum of the steps that led there, such as 0.4999999999999594 with `dt=0.0001`. A function that asks `if time >= 0.5:` acted one sample late with some steps, such as `dt=0.0001`.
- A sampled `Sequence` goes on with its samples when a second solve goes on from where the first ended, as it does from a saved point. It started them again, at the start of the second solve plus one sample, so a script that solves twice gets other numbers.
- A second solve that goes on from where the first ended, on the same `Transient`, worked out again what an integrated quantity holds where that quantity reads a rate, such as `.derivative` of a position, with the rate at that instant in place of the one the last step had: a run in two parts ended 0.5 off where one solve gives 12.0. It goes on as one run does.
- A run in parts goes on as one run does: a solve that starts where the last one ended keeps what its Sensors saw and what its Sequences' commands did, so that a valve that a Sensor closed stays closed. Each solve forgot them, and a command whose time had come opened the valve again; in a model of a vehicle, the open valves then drew a pressure below its map and the next solve stopped at once. A solve that starts at another time, as after the time was set back, starts a new run, and a snapshot keeps where its run had ended.
- A run that goes on from one that an abort ended now stops at once, as the abort said, and one whose abort was due later, after a `delay`, stops then. The second solve went on to `t_final` where a Sensor's condition was the abort's, and an abort on a State waited its `delay` again from the start of the second solve.
- A sampled function that is an object and holds a component, as `self.valve = valve`, changed a copy of the component, and the network went on with its own.
- A Sequence function or a Sensor line that reads a `.derivative` took its first reading as zero, so a command could be given, or a line counted as passed, at the very start. They now read the rate the start has.
- A `Balance` written with the rate of its own unknown, such as the inertia of the liquid in a line (`function=head - R * flow - L * flow.derivative`), jumped to its steady value at a Sequence switch and in `Transient.initialize()`. Its unknown now keeps its value there and its rate changes, as for a State integrated in `dynamics`. So do two flows that read the rate of their difference.
- `Transient.initialize()` moved an unknown away from the value it was given where the quantity that is integrated for it holds a rate that is not zero at the start, and each further `initialize()` or solve moved it again. A `Sequence` whose function acts on a rate at the start is part of the start too: with `event=True` it moved the unknown, and one that acts once a step stopped `initialize()` with "Initial discrete commands did not settle".
- After one very short step, such as the rest of a step in which a switch was located, equations that read a `.derivative` could count as solved where they stood for the rest of the run, with no error. They are solved now.
- With a `Map` input at the end of its axis, other equations of the network were solved thousands of times less closely.
- After a rejected step, a `Lookup` could keep the result it had worked out for the rejected inputs. It is now brought back to the restored inputs, so models with a property package and steps that are rejected can give slightly different results.
- A solve repeated after `Network.restore()`, a run in a worker process and a solve that met a step it had to take again now give the numbers of the first run to the last digit. Four examples that failed or took different steps on their second solve now repeat.
- A second solve after `Network.restore()` of a model whose consistency solve after a switch takes its differences in groups gave other numbers than the first, in the 13th digit: it kept which unknowns each equation reads from the run before. A new run now learns that again, as the first one did.
- With `compile=False`, a point where a sampled `Sequence` acts was not solved again with the new command of a `Sequence` that runs once a step, where compiled code did: the two could differ by about 1% at those points. Both now solve it again with every command in force there.
- "More than 32 command changes at one timestep boundary" names the Sequences that switch each other, and says what to change.
- `Network.restore()` and a rejected step bring back what a component holds as it was: a named tuple, a `pathlib.Path`, a `defaultdict`, a `Counter`, a `deque`, an `array.array`, a `bytearray`, an `OrderedDict` in its order, and classes of your own made from these. A `deque` was not brought back at all, so a filter that keeps its last values in one started each run of a study with the values of the run before. Two components that share a list, such as the two ends of a delay line, still share it afterwards; before, each got a copy of its own.
- `ignore_balances` given as a generator ignored nothing. It is read once, where the solve begins.
- A step stopped with `TransientStepError` where a value that is integrated had been zero and a wrong first guess put it far from zero, as when a rate that is part of it jumps within one step, and the first look ahead for the rates stopped with `Rate probe failed`. Such a step is now solved once more with the scale of each error held at its value at the start of the step. Models that solved before take the steps they took.
- A transient could stop with `TransientStepError`, or record wild values at one point, where a Sequence with `event=True` switched within a moment of a time results are kept at, or the last whole step of a run ended a little short of `t_final`. A run now takes no step of its own choosing shorter than a millionth of `dt`, a switch found that close to either end of a step is taken at that end, one at its start keeps two points there, the one before it and the one after, as a jump does, and a step that is short for a model whose rates feed back into its equations has its rates measured over a tenth of `dt`.
- The rate of an expression that reads a rate, as `(0.5 * height.derivative).derivative`, and a `Balance` over a `StateArray` that reads the rate of the group, stopped at the start of a transient with `DerivativeError`.
- A transient with more equations than unknowns that disagree ended in an error of the linear algebra. It says which equations they are now.
- A model of more than 200 unknowns could end the Python process, with a segmentation fault or the line `DGEMV parameter number 2 had an illegal value`.
- Components that read what each other gives, or a continuous `Sequence` that reads a rate its own command changes, get 50 passes to settle and not 5. Some of them stopped with "did not settle".
- On Python 3.14, `self.setup()` stopped with `NameError` in a component whose annotations name something that is imported under `if TYPE_CHECKING:` only.
- A matrix with a column of zeros, as an unknown that changes no equation at a point gives, raised "overflow encountered in divide" warnings. The results are the same to the last digit.
- In a sweep in time, `SteadyState(network).solve(dt=..., t_final=...)`, a `Sequence` with `event=True` switches where its condition is first met, and the result keeps only the steps and the switch. A condition met at the end of a step switched up to a few hundredths of a step later, and points that nobody asked for were kept. With `exceptions`, a switch could come up to 7 % of a step late or 1.5 % early, and what the exceptions integrate could be 0.25 % off after a switch. Each point of such a sweep is now solved until Newton's next step would move no unknown by more than rounding, which takes about a tenth longer.
- A steady solve is accepted only where its answer is a root for each unknown's own size. x² − 3x + 2 from a guess of 1,000 ended at 3.49 with `success = True`.
- `linearize()` at an equilibrium that a solve finds at a tiny number in place of zero, such as a pendulum that hangs at an angle of 1e-25, stopped with "Cannot perturb ... within its bounds" where no bounds were given; such a value is stepped as zero is.
- A full history held an object of the model's own, one that a component keeps and changes as it is evaluated, as it was at the end of the run at every point, in the results and in the file; each point now has it as it was at that point.
- A component with an attribute or a State called `time` wrote it into the file in place of the clock of its group. It is saved beside the clock now, as `time_(attribute)`.
- A second `linearize()` after `linearize(times=[...])`, of a model with a `Lookup` that is given another one's object, stopped with "Lookup._memo changed since the successful solve", once anything had read that Lookup in between. The points of `times` give the object back as a copy, which holds the same.
- A transient that started from values that were not made consistent, with a `Sequence` with `event=True` that the first step's jump of those values made switch, could not take its first step: the switch was looked for in ever shorter steps, which a liquid at rest between orifices cannot be solved over, and the run stopped after about three minutes. Where a shorter step cannot be solved, and the switch came with that jump, it is now taken at the start, as in a run that begins with the new command, on compiled code and in Python alike. A step that cannot be solved, and that shorter steps do not bring the general solver closer to, is now given up in seconds: its further retries are left to Newton.
- A `Sequence` with `event=True` took its first command at the first evaluation of the network, from inputs that no component had worked out yet. A tank whose liquid mass a component works out, given as 0, counted its liquid as gone at the start of the run. With `Transient.initialize()`, the first commands were taken from the guesses of the unknowns before the start was solved, so a Sequence that keeps its command once it is given, as `1.0 if gone == 1.0 or z <= 0.0 else 0.0`, could keep one that the solved start does not ask for. The first command is now taken from the start once its values are worked out, and after `initialize()` from the start it solved; until then the target holds what it was given.

- Several values that jump at one instant, also where one jump sets off another, are all worked out from the values just before that instant, in whatever order they are written.
- Where two models that read rates were made before the first was solved, solving the first could take a rate of the second for its own. The second then stopped at its first step, and the first took more evaluations than by itself. A model is now solved the same whatever others there are.
- A Sensor on the rate of a quantity that itself reads a rate could be crossed at a located switch by a value that the model never has. It looks at the point once its rates are worked out.

### What Is New

**Solving**

- `adaptive` in `Transient.solve`, as in `solve(dt=0.1, t_final=35.0, adaptive=True)`. FullFlow then chooses its own steps and keeps the estimated error of each one below a tenth of a percent of each value, or below the fraction you give, as in `adaptive=1e-6`, and `dt` only sets how often results are kept. A step is taken with the three stages of Radau IIA, of order 5, where the model allows it; backward Euler alone needs thousands of times more steps for the same error. A stretch that cannot be followed that closely is named in one warning when the solve ends. `work_statistics` counts the steps of each kind and says why a model keeps the slower substeps. Without `adaptive`, nothing changes.
- `constraints` for components, for a rigid rod, a rail or a hinge: `return [(self.pull, self.x.value**2 + self.y.value**2 - 1.0)]`. FullFlow holds the rate of the equation with the unknown, and keeps the position from drifting: a pendulum is 0.00000002 m from the exact answer after 3 s at `adaptive=1e-5`, where the length held as a balance left it 0.08 m off. A constraint that cannot be held stops the solve before it begins, with a message that names it.
- `Sequence.jump`, for values that jump at an event, as at a bounce or a refuel: `BOUNCE.jump(SPEED, -0.8 * SPEED)`. The results hold the point before and the point after, at the same time, and so does a result file.
- `active` in a sampled `Sequence`, as in `Sequence(..., sample_rate=100.0, active=flying)`, switches the controller off while that State is 0, and on again: while it is off the solver does not stop for its samples.
- `Sequence.abort` takes a State: `LANDING.abort(LANDED)` stops the run when `LANDED` becomes 1, at the instant that a Sequence with `event=True` locates.
- A `Sequence` can set a `StateArray`, with a row of values for each time, or a function that gives back as many values. Its `inputs` can be a `StateArray` too: the function is given an array.
- A component can integrate one State that holds an array, such as `State(np.ones(1000))`: each of its numbers is then an unknown of the transient, with the answers of a `StateArray` and much faster. Steady solves, `linearize()` and balances still need a `StateArray`.
- `compile=False` in `SteadyState.solve()` and `Transient.solve()`, for finding a fault in a component: every evaluation runs in Python, so a breakpoint or a `print` in it is reached each time, also after `initialize()` and a solve on compiled code, whose code the next solve takes up again.
- `statistics=True` ends a solve with the table "Where the Time Went": the time in each package that a `Lookup` calls, in each Lookup and component that ran in Python and why, in compiled code, in saving and printing, and in the solver itself.
- `State.previous` and `StateArray.previous` give the value the run starts from before the first step is accepted, where they raised `ValueError`.
- `Transient.linearize(times=[...])` takes any time of the run, and not only accepted steps.
- `linearize()` gives more: `result.modes()` the frequency, damping and time constant of each mode and the States that take part; `result.sensitivity` the percent of each output for a percent of each input once the model has settled; `result.response(frequencies)` the frequency response; and `result.to_scipy()` a `scipy.signal.StateSpace`. Once a steady solve runs on compiled code, as in a sweep, the derivatives are exact to rounding. After one steady solve, as in 5.0.1, they are 2e-11 to 3e-11 off.

**What a model says**

- `Network.check()` names unused unknowns, repeated or conflicting equations and parts of a model with too few or too many conditions. A failed solve gives the same guidance, with the largest errors and the States at their bounds, where it gave the solver's own words. The exception types stay the same.
- A component that had to take the nearest value that makes sense can say so with `self.warning = "..."` in `evaluate_states`. A solve that ends at such a point warns once, with the name of the component and the text. `IsentropicDiffuser`, `Miropolskii` and `PolytropicPump` say so where they take such a value.
- No built-in component stops a solve while it is evaluated, so that the solver can find its way back from a point that a real system never reaches. At such a point each gives the nearest value that makes sense, as no flow, no heat or no friction. At no flow, or where nothing turns, `GasTurbine`, `ConstantDensityPump`, `PolytropicPump` and `SpecificImpulse` give values where they stopped with `ZeroDivisionError` or gave none.
- An error that a sampled function raises stops the solve at once, as itself, with a note that names the Sequence and the sample. A `TransientStepError` begins with the first error that the model's own code raised, and its line.
- A `Map` output read before the Map was evaluated says which Map and output it is. `SteadyState.linearize()` at the first time of a sweep says that the sweep did not solve that point.
- A State that starts at NaN or inf, such as the unknown of a `Balance`, is named when a solve or `initialize()` begins, as in "Supply:variable starts at nan", where the solve stopped with "Initial guess is outside of provided bounds" or a step that failed.
- `print(component)` writes a table with the name, the kind and the value of each attribute, and its bounds where it has any. `rich.print(component)` prints the same table.

**Studies and data**

- `MonteCarlo` runs a model many times with inputs drawn at random, in several processes, and goes on where it was stopped. It has a table, five plots, and a file that `fplt.open(...).study()` reads.
- `Sensitivity` shows how much each result of a run changes with each input: `Sensitivity(network, inputs={"Height": ball.height}, run=drop)`. Where an event moves, a result that jumps with it says so.
- `Calibration` fits bounded inputs to Sensor measurements over a transient or several steady points, with the standard errors of the fitted values.
- `Network.load("run.h5")` fills matching States from a saved run, and `time=4.0` takes an earlier saved point. At the end of a transient run the file also holds what its Sensors and Sequences had done, so a new network that loads it goes on as one run does: a valve that a Sensor closed stays closed.
- `history="minimal"` in both solvers, with `store`, which names what a solve keeps and the group each value goes to: `store={"inputs": {"Drag": rocket.drag}, "outputs": {"Altitude [m]": "max"}}`. A State alone keeps its last value, and `initial`, `final`, `min`, `max`, `time_min`, `time_max` and `trace` keep something else of it. A solve that fails still writes what it reached. One file holds thousands of runs, and a solve of millions of steps needs no more memory than a short one.
- Solves in several processes can save to one HDF5 file with `filename=...`, and saving waits up to 10 seconds for another program that has the file open.
- `Map(..., interpolation="smooth")` draws a curve with continuous slopes through the points of a table, so that a solve with `adaptive` takes longer steps. The curve never goes past the points on either side of it.
- `Map.from_function` makes a Map of a slow function in one call, keeps the table, and makes it again when the function, what it uses, its constants or its axes change. `Map.from_csv` makes a Map from a CSV file. `Map.from_hdf5` takes a State as `group`, so that a study can go through the groups of one file.
- `generate_map` takes the axes as a dictionary, as in `axes={"pressure": np.geomspace(1e5, 1e7, 40)}` with `log=["pressure"]`, and works out several points at the same time with `workers=8`.
- `fullflow.plotting` draws the frequency response of a linearization with `bode(result)`, and a linearization read from a file has `modes()`, `sensitivity`, `response()` and `to_scipy()`.

**Components**

- `FlashingOrifice`, for a liquid that boils on its way through an injector or a valve, such as liquid oxygen or nitrous oxide: the model of Dyer et al., with the mixture in Leung's omega form.
- `CompressibleOrifice` has the inputs `downstream_total_temperature`, `downstream_static_enthalpy` and `downstream_static_temperature`, and `FlowTube` has `downstream_static_enthalpy`. With them, what flows back has the temperature and the enthalpy of the side it comes from: between 300 K upstream and 3,000 K downstream, the flow back through an orifice was 3.2 times too large. Without them the results are what they were.
- A `DischargeCoefficient` with a `length` can close during a run, and then has no flow; it stopped the solve before. `line_area` is the area of the line whose liquid has to speed up, and is the area of the opening if it is left out. Such a valve gives the numbers it gave to about 1e-9 of their value.
- `Radiation` and `AmbientRadiation` take `stefan_boltzmann_constant`, for units other than SI.
- `StateArray([0.0, 0.0, 1.0])` makes a `StateArray` from numbers, and `StateArray.from_input` from anything a constructor input can be given. `x: StateArray[3]` in a constructor gives the size of an input.
- The built-in components, but for `Lookup`, `Map`, `Sequence` and `Sensor`, are written as you would write one of your own, and what they used privately has a public name, such as `IsentropicNozzle.flow_parameter_from_mach(M, g)`.
- `from fullflow import SpecificImpulse, IdealCharacteristicVelocity` works.
- `llvmlite` is a new dependency, installed with FullFlow. Where it is not available, such as Intel Macs on Python 3.14, FullFlow gives the same numbers without it, and a long solve can take up to about an eighth longer. Where FullFlow is installed without its compiled part, such as from the source package, everything runs in Python, and a warning says so.

**Documentation**

- The README is one page: installing FullFlow, a steady and a transient model, and a table of the guides. The rest is in the guides beside the code, each thing in one place, and every example in them runs as it is printed.

### What Is Faster

Models and scripts need no changes for any of this, and a component of your own gets the same speed as a built-in one. Every kind of code gives the numbers that Python gives, within the tolerance of the solver.

- **Transient solves.** FullFlow reads the Python of the components and compiles the whole model, so the time goes to arithmetic instead of Python. A solve that is repeated in one process, as in a Monte Carlo study, a sweep or an optimizer, runs 13 times faster at the median of the examples. One in five runs more than 90 times faster. Two in five run less than 5 times faster, most of them with a property package, Sensors or sampled laws, and one that runs in Python is a little slower.
- **First solves.** A solve runs on the evaluator that comes with FullFlow from its first step, so a solve that is over in a tenth of a second never waits for a compiler. With nothing kept from an earlier run, the first transient solves of the examples that took more than a tenth of a second in 5.0.1 are up to 66 times faster, 5.2 times at the median; one, whose time goes to a property package, is a tenth slower. First steady solves are mostly a little slower.
- **Later runs of a script.** Compiled code is kept in a folder named `fullflow_cache` where Python is run from, so a later run does not compile it again. The folder is safe to delete. The model itself is read again at each run.
- **`IsentropicNozzle` with a shock inside it**, as at the end of a burn or in a coast, finds the Mach numbers by Newton's steps and the place of the shock by false position, where it halved ranges: 100 evaluations of the flow parameter in place of 3,400. A solid motor flown up and down takes 0.19 s where 2.7, with `adaptive=1e-6` 0.36 s where 5.4. The numbers are the same to a few units of the last digit away from Mach 1, and within the tolerance of the shock's search behind a shock.
- **Studies.** Giving States other values compiles nothing again. Giving a component another number, array or table compiles once more at the first change, and nothing after that as long as each array keeps its shape. A value that decides what the model does, such as `law="sqrt"`, is compiled once for each value. One that is new at more than seven solves in a row has the components that read it run in Python. Workers in new processes take what was kept.
- **What can be compiled.** Plain Python in components: loops, `super()`, NumPy arithmetic, `numpy.polyval`, arithmetic of States where it is evaluated, also without `.value` (`-self.k * self.x`) where the result is used as a number, an expression that chooses between a few texts, `None` or members of an `Enum`. A component that cannot be compiled, or only its `dynamics` or `balances`, runs in Python by itself, and the rest of the model stays compiled. A few kinds of component still take the whole model to Python, such as one that keeps a list: [the guide](src/fullflow/Solvers/TRANSIENT_SOLVER.md#what-runs-in-python) names them. With `verbose=True`, the summary says what ran in Python and why.
- **A step that Newton cannot take.** A step or a point of a sweep that Newton cannot solve goes to the backup solver. In a model of more than 200 unknowns that solver made each of its matrices one unknown at a time, in Python where the model is not compiled. It now moves the unknowns that share no equation together, and at the start of a run it tries shorter steps before it goes on: three steps of a model of 272 unknowns from a start that is far off take 7.6 s where they took 143, with the same numbers, and a sweep of 262 unknowns that has no answer says so in 5 s where it took a minute. In a model of 40 unknowns and more, where something happens inside a step that only shorter steps can pass, as a line that goes taut, the backup solver is no longer asked at every one of them: a third of the evaluations in a small model of a canopy on a line, with the same numbers.
- **Large models.** A model can have any number of States. One with more than 200 unknowns takes its steps with sparse matrices: with 1,000 unknowns that each have an equation of their own, a repeat solve of 2,000 steps takes 0.34 s, and 14 s in Python and in 5.0.1.
- **Steady solves and `linearize()`.** A network that is solved many times, as in a sweep, has its equations compiled on the way: repeated solves of the examples are up to 4.6 times faster, and about as fast at the median; one is a tenth slower. `linearize()` after a steady solve on compiled code is 3 to 30 times faster on a chain of 10 to 60 cells. After one first steady solve, it takes what it took. `Transient.initialize()` is about three times faster when it is repeated. The first in a process takes 1.2 to 1.4 times as long as in 5.0.1.
- **Keeping results.** A full history no longer copies what the components hold at every step, such as a table that a component was given. Saving a full history to a file is faster, as it is written a column at a time, and a file of `history="tracked"` with many tracked values is written about four times faster. The files hold the same.
- **Property packages.** FullFlow spends less of its own time around each call into a property package: a `Lookup` whose positional inputs stay the same, such as the composition of a propellant, updates its result in place.
- **Starting.** `import fullflow` takes less than half the time it took, and a first solve loads only the parts of SciPy it uses. Matplotlib is loaded only when something is drawn.
- **Maps and events.** A `Map` with three or more inputs is about four times faster where it runs in Python. Sequences with `event=True` are located faster, at the same instants. With `adaptive`, compiled code locates the switches of such a Sequence and takes them itself, at the instants Python finds, where nothing has to be solved to make the point consistent after them.
- A model of any size takes its steps on compiled code, and `Network.check()` of 5,000 unknowns takes a few seconds. Where the equations fall into groups that do not read each other, a step is solved group by group.
- **`adaptive` where a model reads a rate.** A model whose equations read the rate of a quantity, as an engine reads the acceleration of its vehicle, also takes its steps of a chosen accuracy on compiled code, but for some steps after a switch or a sample.
- **Sampled controllers in a model that reads a rate.** After each sample, the rates were asked for again with several short steps. They are now worked out from the model in a few evaluations: a small vehicle steered at 100 Hz takes 1.4 times as long as one whose command is held, where it took 12 times. The short steps could also give a wrong rate after a sample where a flow reads an acceleration that it changes itself, and the steps went on from it. A sampled function that keeps a `memory` of numbers runs on compiled code too, also where the memory is a float of Python's on one way out of the function and one of NumPy's on another. A sample whose command cannot move a rate that is read at once, as a fin command that a servo follows, costs its step and two evaluations.
- **Steps that take more iterations as their matrix grows old.** Where each step is taken alone, as with a controller sampled at each step, a matrix that leaves the steps more iterations than its first ones is made anew once that has cost as much as a matrix: a vehicle in turbulence with 61 unknowns solves 1.3 times as fast. Numbers move within the tolerance by it.
- **Something that jumps inside a step**, as the force of a line that goes taut or a contact that closes. A step that cannot be solved from where the last steps point to is tried from the last point itself, in compiled code, and the backup solver stops as soon as it gets no closer where a shorter step can be tried: 110 s of a vehicle on a parachute whose line goes taut and slack solve in 26 s where they took 40. Newton's last try makes a sharper matrix at every point and judges a step by where it puts the solution: a second of a stiff line that goes taut takes 3,500 evaluations in short steps where it took 348,000.
- **What compiled code reads.** `State(a + b)`, `round()`, functions that keep a value in an argument (`lambda t, i=i: ...`), and arrays and lists that a script keeps in another file, such as `CONFIG.WIND`.
- **Printing a solve.** The line printed for each step of a long run is made fifty times faster.
- **The rate of a quantity that itself reads a rate.** An example is the acceleration of a vehicle whose thrust follows how fast a tank empties. Such a rate was wrong at the first point of a run, where it changed with `dt`, and at the point just after a switch. With `adaptive` it could be wrong at every point of a model with a Balance. It is now worked out from the equations at these points. In 5.0.1 it was wrong there too.
- **Long transients of large models.** Arithmetic on arrays runs several numbers at once, and a component whose inputs have not changed is not worked out again, with the same numbers to the last bit: a vehicle flight solves up to 1.6 times as fast for it.
- **`adaptive` on large models.** Where the equations fall into groups, the steps with `adaptive` are solved group by group too: 99 oscillators that each have their own equations take 9 times as long as 10 with `adaptive=1e-5`.

## 5.0.1

- `linearize()` now works for models whose equations use `.derivative`, the rate of change of a quantity. If a model depends on how fast an input changes, it stops with a clear message that suggests a fix.
- FullFlow no longer needs CasADi and now supports Python 3.14. Most transient runs are 10–30% faster, and long runs no longer pause or take occasional slow recovery steps.
- Models that use `Lookup`, such as fluid property lookups, run up to about 30% faster, and writing results to HDF5 files is faster.
- Saving a run, or solving with `filename`, no longer fails with "changed since the successful solve" when a value holds an object such as a FullPlot `Trace`.
- A transient no longer fails at the start with "No rate is available" when a component uses a value built from `.derivative`, such as an acceleration taken from a velocity that is calculated rather than integrated.
- Reading a value built from `.derivative` after `Network.restore()`, before solving again, now gives the same clear message as before the first solve.
- The line printed for each transient step with `statistics=True` is shorter.

## 5.0.0

- Added `.derivative` to States, `StateArray` groups, Lookup and Map outputs, and expressions. It gives the rate of change over time and can be tracked, exported, or used in your equations.
- Rebuilt the solver. Most models run faster, especially long transients, with the same results. CasADi is now a required dependency and is installed automatically.
- Removed the solver tuning settings, which FullFlow now chooses itself: `solver_method`, `jacobian_method`, `ftol`, `xtol`, `gtol`, `state_max_passes`, `state_tolerance`, `max_step_retries`, and `minimum_dt`. Delete them from your solve calls; `rtol` still sets the accuracy.
- Improved how `Volume` handles a changing volume, so those models may give slightly different results. Removed its `volume_derivative` argument.
- Removed `Actuator.velocity`; use `position.derivative` instead.
- `linearize()` does not support models whose equations use the `.derivative` of some changing quantities, such as a `Volume` with a changing volume. It raises a clear error.
- Made the printed solver statistics easier to read.
- Added cruise control, stock market, and predator-prey examples.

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
