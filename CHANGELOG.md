# Changelog

## 6.0.0

Models from 5.0.1 that use what follows have to change, which is why this is not 5.0.2. The entries further down say more about each.

- `Actuator` is gone. Define the few lines of one in your model; the entry below shows them.
- `history="summary"` is gone. Use `history="minimal"` with `store`, as in `store={"Altitude [m]": "max"}`.
- `NaturalConvection` and `ChurchillChu` are gone. Use `VerticalPlateConvection` for a plate that stands upright, with the same inputs and outputs: it gives the numbers of `ChurchillChu`, and others than `NaturalConvection`, which was a vertical plate too and jumped by 16% at a Rayleigh number of 1e9. Use `HorizontalPlateConvection` for a plate that lies flat.
- `Bartz` needs `throat_diameter` when it is given `throat_converging_radius`, and stops with a message that asks for it.
- These components gave wrong numbers, and give other numbers now: `Bartz` with a radius; `Gnielinski`, `Petukhov` and `SiederTate` below a Reynolds number of 4,000; `DittusBoelter` at any flow; `CavitatingVenturi` with its default coefficients while it does not cavitate; `Miropolskii`; `FlowTube` with friction while its flow goes back and `downstream_density` is given.

- Transient solves are much faster. FullFlow now reads the Python of your components and compiles the whole model, so the time goes to arithmetic instead of Python. A solve that is repeated in one process, as in a Monte Carlo study, a sweep or an optimizer, typically runs 50 to 350 times faster. A model that spends its time in a property package gains less, 3 to 50 times, because the package is called as often as before. Models and scripts need no changes, and custom components get the same speed as built-in ones.
- Added `accuracy` to `Transient.solve`, for example `solve(dt=0.1, t_final=35.0, accuracy=1e-6)`. FullFlow then chooses its own steps and keeps the estimated error of each one below that fraction of each value, and `dt` only sets how often results are kept. Backward Euler alone needs thousands of times more steps for the same error. It works on every model, and where a stretch cannot be followed that closely, the solve says so in one warning when it ends. Without `accuracy`, nothing changes.
- Compiled code is kept in a folder named `fullflow_cache` in the directory you run Python from, so only the first run of a model pays for compiling it. The folder is safe to delete. A file in it that is damaged, or that a sync or a restore left under another file's name, is made again.
- What FullFlow found when it read a model is kept with the compiled code, for the model's equations and for each part of the step loop. A later run of the script checks that the model still is as it was read and then starts from the kept code, without reading the model again: for a large model, `initialize()` and the first solve of a later run take a little over half the time they took. A model in which anything changed, a number a component holds, a line of its code, how one of its classes is made or how the components are connected, is read as on a first run, and is then kept beside the first: a script that builds a nominal case and a few others, or whose numbers are edited back and forth, finds each of them again. Workers that a study starts as new processes take what was kept as well, also for components that the main script defines. Kept machine code is also loaded several times faster than before.
- The loop that takes the steps is one program for every model and comes with FullFlow already read. It was read and compiled again for each model, which was most of what a small model waited for. Where a first solve is compiled, a small model now takes about half the time or less: 0.25 s became 0.11 s for `33predator_prey`, and 0.08 s in a folder where FullFlow has compiled anything before.
- A solve starts in Python, as before, and FullFlow compiles the model only when that saves time: before the first step of a large model, after the first few steps of a long solve, or once the solves of a study have added up to the time of compiling. A solve that is over in a tenth of a second is never kept waiting for a compiler. First solves that are long enough to compile are 2 to 23 times faster in the examples.
- FullFlow remembers between runs of a script how long its solve took. The second or third run compiles, and later runs start on the saved code when that is faster. Editing numbers in the script keeps this. It also remembers the order a model's components were found to need, so a large model is read once at later runs, not twice.
- Compiled code is first made quickly, with a little more care for the model's own equations, where most of the time goes. When a model is solved again, or one solve runs long, FullFlow makes faster code beside the solve, which does not wait for it, and keeps it for later runs. Where several processes solve the same model, one of them makes it. Every kind of code gives the same numbers to the last digit. A solve in Python and a solve on compiled code agree to rounding.
- Giving States other values, between runs of a script or between the samples of a study, compiles nothing again.
- A study can also change what a custom component holds as plain attributes or was given as constructor arguments, and what its class or a module holds for it: a number, whole or not; an array of floats; a tuple, a list or a dictionary of these; and the numbers of a settings object. The first solve after the first change compiles once more. Later changes compile nothing, as long as each array keeps its shape, and later runs of the script compile nothing for it at all.
- A value that decides what the model does, such as a name (`law="sqrt"`) or a whole number that sets a loop count, is compiled for once, and the code of the last seven values is kept: a study that switches between a few choices compiles each one once. A value of this kind that is new at eight solves in a row has the components that read it run in Python, while the rest of the model stays compiled.
- An expression that gives one of a few texts, such as `"water" if case.value == 0 else "oil"`, is compiled as one that gives one of a few numbers is. Which text it is, is worked out when the code runs, so a study that changes the choice between solves compiles nothing again. A component can compare the text, look it up in a dictionary, call a method of it, write it into an f-string, and hand it to a function, to a `Lookup` or to the `group` of a `Map`. The same goes for `None` and for the members of an `Enum`. Before, a State that follows such a formula kept every step out of the compiled step loop, and a model whose choice changed between solves ran in Python: a solve of 1,000 steps took 0.17 s and takes 0.0012 s, the time it takes with two numbers. The step at which a State's text becomes another one in the middle of a solve is taken in Python.
- A method that calls the one of its base class through `super()` is compiled, and so are `numpy.polyval` and `numpy.poly1d`.
- Arithmetic of States that is written where it is evaluated, as in a `dynamics` property that returns `(self.velocity, self.force / self.mass)`, is compiled like a formula that was made when the model was built. So are a minus sign in front of a State, `abs()` of one, and the methods of a State that give a live value, such as `sqrt()`, `exp()`, `dot()`, `cross()`, `norm()`, `sum()`, `mean()`, `clip()`, `T` and `State.maximum()`. A formula may hold a plain number or a NumPy array of the component, as `self.A @ self.x + self.B @ self.u` does. A study that gives the component another number or array for each sample compiles once more at its first change and nothing after that.
- A component that FullFlow cannot compile no longer slows the whole model down. It runs in Python, the other components stay compiled, and the steps stay in the compiled step loop, which calls it where it comes in the order of the components. The guide lists the few kinds of component for which the general solver still takes the steps.
- A component that gives another one a name or an object through a State at every evaluation runs in Python together with the component that reads it. The rest of the model stays compiled.
- A model can have any number of States. Above 512 States that keep a history, the compiled step loop was given up (`accept_step: loop too long to unroll`); the values each State held at the steps before are now moved on by one compiled loop, however many States there are. A loop inside a component is written out as before, up to 512 turns.
- A model with more than 200 unknowns takes its steps on compiled code with sparse matrices: one evaluation for each group of unknowns that share no equation, and a sparse factorization. With 1,000 unknowns that each have an equation of their own, a repeat solve of 2,000 steps takes 0.37 s where it took 7.5 s, and 12.3 s in Python; with 3,000 it takes 0.85 s, and 37 s in Python.
- `State.previous` and `StateArray.previous` give the value the run starts from before the first step is accepted, where they raised `ValueError`. A component that reads `.previous` needs no separate path for the start of a run. A State with no value still has no `previous`.
- Ctrl-C during a solve is not lost where it arrives while compiled code calls a component in Python, or while code is being made or thrown away: it is held back for that moment and raised right after it.
- A study that starts a new process for every sample comes to its faster code too. A process that ends in the middle of a thorough build leaves a note, and the next process that ends in the middle of the same build finishes it first, once. A script that ends with an error, or that is stopped with Ctrl-C, waits for nothing.
- Fixed: a model of more than 200 unknowns could end the Python process, with a segmentation fault or the line `DGEMV parameter number 2 had an illegal value`. Such a model keeps the matrix of a step by its entries that are not zero. An equation that answers to no unknown where the matrix is made, as one whose stored total jumps up from zero, left a row with nothing in it, and SciPy's sparse solver reads past its memory when it is handed such a matrix. FullFlow now checks first that every equation and every unknown has an entry of its own, and a matrix without them fails its step as any singular matrix does.
- Fixed: where two components shared an object that one of them left a number on, and one of the two was then given another object that held the same, compiled code went on as if they still shared one. An object that compiled code writes to now counts as that object and no other.
- Fixed: `ignore_balances` given as a generator, or as anything else that can be gone through only once, ignored nothing: the names were asked for again at every look through the network. They are now read once, where the solve begins.
- Fixed: a step that the solver began again after the order of the components changed under it started from what the States held, but not from what a component that runs in Python kept in its plain attributes. A component that does something once for each new time, such as giving a State the level of a filter, did not do it again, and the State kept its old value.
- Fixed: a component that holds the solver, as to print its statistics when a run is over, made every checkpoint of a step copy the solver itself. Such a solve took far longer than in Python.
- Source files that are edited while a program runs are followed: a module that is loaded again is read as it is now, and a notebook's autoreload compiles the changed functions again.
- Fixed: a named tuple given to a component came back from `Network.restore()` as a plain tuple, and a component that held a `pathlib.Path` stopped the restore. Lists and dictionaries of a class of your own keep their class too.
- Fixed: a `defaultdict`, a `Counter` or a dictionary class of your own that a component holds came back from `Network.restore()` as a plain dictionary, so a model that read a default from it stopped with `KeyError` at its second solve. A `deque`, an `array.array` and a `bytearray` were not brought back at all: a filter that keeps its last values in a `deque` started each run of a study with the values of the run before. All of them now come back as they were at the snapshot, and a rejected step puts them back too. A class of your own made from one of these comes back with what else it holds, and its constructor is not run again. An `OrderedDict` comes back in its order.
- `Network.restore()` and a rejected step now fill a list, a dictionary, a set, a `deque` or an array that was changed where it lies, and leave alone one that was not. Two components that share one, such as the two ends of a delay line, still share it afterwards; before, each got a copy of its own. A structure that holds itself, such as a tree whose nodes know their parent, can be kept and put back.
- A `deque`, an `array.array` or a `bytearray` that a component holds is kept once in a result for the steps it does not change in, where a list is kept at every step.
- Added `history="minimal"` to both solvers, with a `store` argument that names what a solve keeps and the group each value goes to: `store={"inputs": {"Drag": rocket.drag}, "outputs": {"Altitude [m]": "max"}}`. A State alone keeps its last value; the words `initial`, `final`, `min`, `max`, `time_min`, `time_max` and `trace` keep something else of it. Nothing else of the model is written, so one file holds thousands of runs. A solve that fails still writes what it reached. A solve of millions of steps needs no more memory than a short one.
- Removed `history="summary"`. `history="minimal"` takes its place: name the tracks you want with a word, for example `store={"Altitude [m]": "max"}`, and read `result["Altitude [m]"]` where `result["tracked"]["Altitude [m]"]["max"]` was read.
- Solves in several processes can save to one HDF5 file with `filename=...`. Each write waits until the file is free, so a lock of your own is no longer needed.
- `Map.from_hdf5` takes a State as `group`. The Map then reads the group the State names whenever a solve starts and the name has changed, so a study can go through the groups of one file, such as atmospheres of different days. With tables of the same size nothing is compiled again. A plain group name works as before.
- An input of a custom component that is written as a `StateArray` is now always a `StateArray`, however it is given, so the body of a constructor is only `self.setup()`. `x: StateArray[3]` or `x: StateArray[3, 3]` gives the size, and `x: StateArray` takes the size of what is given. Numbers in a tuple, a list or a NumPy array become a new State each, States in a list stay the same States, a `StateArray` stays the same object, and one State that holds an array, or an expression such as `2 * velocity`, is followed. Left out where a size is written, the input is empty States for `evaluate_states()` to fill, so `x[0]` can be tracked before it has a value. The wrong size, or one empty State, is an error that names the component and the input. Before, all of these but a `StateArray` became one State. An input written as `StateArray` with no size that is left out is still one empty State.
- A `StateArray` can be made from plain numbers, such as `StateArray([0.0, 0.0, 1.0])`. `StateArray.from_input` makes one from anything a constructor input can be given.
- `print(component)` writes a table with the name, the kind and the value of each attribute, and its bounds where it has any. It shows a `StateArray` with its size and values, writes a large array as its smallest, largest and mean values, and no longer stops where a value cannot be read yet. It leaves out the component's name and network, names that start with an underscore, such as `_transient_dt`, and `ignored_export_attributes`. A `Lookup` is printed with what it calls, its inputs and what comes out. In a terminal the table is in color; anywhere else, such as in a log file, it is plain text. `rich.print(component)` prints the same table.
- Fixed: on Python 3.14, `self.setup()` stopped with `NameError` in a component whose annotations name something that is imported under `if TYPE_CHECKING:` only.
- Removed the built-in `Actuator`. It read its own `position` and also set it, so a model that had one could not take its steps in the compiled step loop. An actuator is a few lines, so a model that used the built-in one now defines its own. This one gives the same positions for a command with travel limits and a speed limit. It is plainer than the built-in one: `position` needs a starting value, where the built-in one took the first command for an empty `State()`; the limits and the speed are all given, and the speed is not negative; and a position that starts outside its travel comes back at its speed, where the built-in one put it at the limit at once. Add what your model needs:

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

  The States `position_error`, `raw_command`, `limited_command`, `rate_limited` and `saturated` of the built-in one are gone with it. `examples/transient/27pid_throttle.py` and `29thrust_vectoring_lqr.py` define the component above and give the results they gave before.
- Some built-in components gave wrong numbers, in every version so far. They give other numbers now:
  - `Bartz` with `throat_converging_radius`: the factor of the curvature was `hydraulic_diameter / throat_converging_radius` and is `(throat_diameter / throat_converging_radius)**0.1`, as in Bartz's equation. It needs the new input `throat_diameter`, and says so. With a throat of 45 mm and a radius of 30 mm, the coefficient was 1.4 times too high at the throat and 3.8 times where the nozzle is 120 mm wide. Without a radius nothing changes; `hydraulic_diameter` stays the local diameter.
  - `Gnielinski`, `Petukhov`, `SiederTate` and `DittusBoelter` hold for turbulent flow and were used at any flow: `Gnielinski` gave a negative coefficient below a Reynolds number of 1,000, so that heat went from cold to hot, and the other three stopped with `ZeroDivisionError` at no flow. Below a Reynolds number of 2,300 they now give `laminar_nusselt_number`, a new input that is 3.66 unless you give another; above 4,000 the correlation as before; and in between a straight line from one to the other. Models whose Reynolds numbers stay above 4,000 are unchanged.
  - `DittusBoelter` had the Prandtl number to the power 1/3, which is Colburn's equation. It is 0.4 for a fluid that is heated and 0.3 for one that is cooled, chosen by the new input `fluid_is_heated=True`. For a fluid that is heated, the coefficient was 12% too low at a Prandtl number of 7.
  - `CavitatingVenturi` with its default coefficients let the flow jump to four times as much where cavitation started. `noncavitating_discharge_coefficient` is now left out by default and then `cavitating_discharge_coefficient / sqrt(1 - pressure_recovery_factor)`, with which the flow is the same on both sides of that point. A coefficient that is given is used as before. A model that relied on the old default of 0.6 gets other flows while it does not cavitate: give `noncavitating_discharge_coefficient=0.6` to keep them.
  - `Miropolskii` left the `- 1` out of its factor `1 - 0.1 (rho_l/rho_v - 1)^0.4 (1 - x)^0.4`, so the factor did not reach 1 where the two densities meet. A quality below 0 or above 1 counts as 0 or 1, where one above 1 stopped with `TypeError`, and the Stanton number is 0 at no flow.
  - `FlowTube` worked out friction with the upstream density also where the flow went back. It takes `downstream_density` there when that is given.
- `CompressibleOrifice` has the new inputs `downstream_total_temperature`, `downstream_static_enthalpy` and `downstream_static_temperature`, and `FlowTube` has `downstream_static_enthalpy`. With them, gas or liquid that flows back has the temperature and the enthalpy of the side it comes from; without them the results are what they were. Between 300 K upstream and 3,000 K downstream, the flow back through an orifice was 3.2 times too large.
- Added `VerticalPlateConvection` and `HorizontalPlateConvection`. The first is the correlation of Churchill and Chu, with the inputs and outputs `ChurchillChu` had. The second is for a plate that lies flat: `faces_up=True` says which side is exposed, and the characteristic length is the area divided by the perimeter. Both take the size of the expansion coefficient, so cold water, which shrinks as it warms, no longer gives a complex number.
- Nothing flows, or nothing turns: `GasTurbine` gives an efficiency of 0 and an outlet enthalpy equal to the inlet's with no flow or with equal pressures, where it stopped with `ZeroDivisionError`. `ConstantDensityPump` and `PolytropicPump` give the inlet enthalpy at rest, where they gave none. `PolytropicPump` adds `shaft_power / mass_flow` to the enthalpy also where there is no head, as `ConstantDensityPump` does. `SpecificImpulse` is 0 with no flow. `IsentropicDiffuser` names itself and says what is wrong at pressures that its passage cannot have, where it stopped with "math domain error".
- `Radiation` and `AmbientRadiation` have the input `stefan_boltzmann_constant`, so that they work in other units than SI. The default is the SI value they had.
- `from fullflow import SpecificImpulse, IdealCharacteristicVelocity` works. The two were in the README and could only be imported from `fullflow.System.Components.RocketPerformance`.
- Fixed: a step stopped with `TransientStepError` where a value that is integrated had been zero and a wrong first guess put it far from zero, as when a rate that is part of it jumps within one step. Every wrong guess then gave the same error, so the solver could not tell which way to go. A step that cannot be solved at any size is now solved once more as it was asked for: first with the size that each integrated equation's error is measured against kept as it is at the step's start, so that it does not move with the guess, and then the usual way from where that ends. The first look ahead for the rates does the same, where it stopped with `Rate probe failed`. In a run with `accuracy`, each step inside a stretch that starts with the new value larger than the stored one, the change over the step and 1 is solved so as soon as Newton cannot solve it as it is. A value that keeps jumping is then followed as closely as asked, as with a flow that ramps up from zero, or a momentum that holds the rate of a tank whose valve opens. Models that solved before take the steps they took and give the same numbers to the last digit.
- Fixed: `Transient.initialize()` moved an unknown away from the value it was given where the quantity that is integrated for it holds a rate that is not zero at the start, and each further `initialize()` or solve moved it again. What such a quantity keeps at the start is now worked out with the rates the start has, at the values the start was given. A `Sequence` whose function acts on a rate at the start is part of the start too: with `event=True` it moved the unknown, and one that acts once a step stopped `initialize()` with "Initial discrete commands did not settle".
- Fixed: a matrix with a column of zeros, as an unknown that changes no equation at a point gives, raised "overflow encountered in divide" warnings from the transient solver. The results are the same to the last digit. The warnings SciPy gives of a division by a gradient of zero, in a solve that is then tried another way, are no longer shown either.
- The file of a `history="tracked"` solve is written about three times faster for a model with many tracked values. The file is the same.
- A `Map` with three or more inputs is 3 to 4.5 times faster where it is evaluated in Python, with the same numbers to the last digit. `Map.interpolators` is made when it is first asked for.
- Sequences with `event=True` are located faster: the search for the instant of a switch between two points now runs on the compiled functions of the Sequences. The instants found are the same.
- A study that fills a table a component holds where it lies (`part.table[:] = ...`) before each solve gets new code once, with the table read as the code runs. Before, code was made again at every solve unless the study called `Network.restore()` in between.
- A model's large tables no longer slow every solve. A `Map` table of 67 MB made each solve take 105 ms where the solve itself needs 10 ms, and tables above 16 MB that a custom component holds are checked five times faster.
- Fixed: a formula written again over a different State that held the same number at that moment could be taken for the old formula, so that compiled code kept reading the old State.
- `llvmlite` is a new dependency and is installed automatically. Where it is not available, such as Intel Macs on Python 3.14, FullFlow runs as before.
- A `Lookup` whose function FullFlow cannot read, such as a fluid property package, is still called in Python, but only when its inputs change. With `verbose=True`, the summary lists what was evaluated in Python and why.
- A component stays compiled when only one side of a test in it cannot be, such as `if self.pressure.value > self.limit.value: self.exceeded.append(self.time.value)`. Python takes the steps at which the model goes that way, and the compiled code takes the others.
- A solve repeated after `Network.restore()` now gives exactly the first result. Four examples that failed or took different steps on the second solve now repeat.
- After a rejected step, a `Lookup` could keep the result it had worked out for the rejected inputs. It is now brought back to the restored inputs. Models with a property package and steps that are rejected can give slightly different results.
- `Transient.initialize()` is about four times faster, and a network restored to a snapshot taken before its first solve starts as quickly as any other.
- A network that is solved for its steady state many times, as in a sweep, has its equations compiled on the way. The first solve runs as before, and the answers are the same to the last digit. Repeated solves of the examples are 1.0 to 4.0 times faster, depending on how much of a solve is the equations. A study that solves one network again and again also no longer looks through the whole network at every solve: while nothing in it has been given another object to hold, a solve takes over what the last one found.
- A transient step that Newton cannot finish is solved by a slower method that evaluates the model hundreds of times. Those evaluations now use the compiled code, with the same result.
- Fixed: a transient with `event=True` Sequences could stop with `TransientStepError`, or record wild values at one point, when a switch was located a moment before a kept time. The step that is left to that time is very short. Where a model reads a rate of change back into its equations, such as an acceleration taken from a velocity and used in the pressure that sets the thrust, the rate feeds back into itself after a short time, and a step of about that length has no sensible solution. FullFlow now measures that time for each model, and a step shorter than four times it has its rates measured over a tenth of `dt`, as has any step shorter than a tenth of `dt` that cannot be solved. Models whose rates do not feed back give the numbers they gave.
- Fixed: a transient could stop with `TransientStepError` when a Sequence with `event=True` switched within a few billionths of a second of a time results are kept at, before it or after it, or when the last whole step of a long run ended that far short of `t_final`. No equation can be solved over so short a step: rounding alone is larger than the tolerance there. A run now takes no step of its own choosing that is shorter than a millionth of `dt`, or than rounding allows for the `rtol` in use. A switch found in the last of its step is taken at the end of the step, one found right after the start of its step is taken that much later, and the last step of a run ends at `t_final`. Switches are located to a millionth of a step, as before.
- Fixed: a `Balance` written with the rate of its own unknown, such as the inertia of the liquid in a line (`function=head - R * flow - L * flow.derivative`), jumped to its steady value at a Sequence switch and in `Transient.initialize()`. Its unknown now keeps its value there and its rate changes, as for a State integrated in `dynamics`. An equation that a rate only feeds back into weakly is solved for its unknown as before.
- Fixed: a Sequence function or a Sensor line that reads a `.derivative` took its first reading as zero, so a command could be given, or a line counted as passed, at the very start. They now read the rate the start has.
- Fixed: a `Balance` over a group (`StateArray`) that reads the rate of the group stopped at the start of a transient with `DerivativeError`.
- Fixed: after one very short step, such as the rest of a step in which a switch was located or a step change written as a ramp of a billionth of a second, equations that read a `.derivative` could count as solved where they stood for the rest of the run, with no error. The iteration matrix of the short step was moved to the next step size with its large entries left in, and those entries decide when an equation counts as solved. The matrix is now made anew for a new step size wherever the equations hold the step size in a rate or through a component's `dt`.
- Fixed: with a `Map` input at the end of its axis, other equations of the network were solved thousands of times less closely. A difference taken past the end of the axis is now taken in the other direction.
- Fixed: the time after which a model's rates feed back was not measured in a model whose rates are small numbers, and not before the first switch of a run that began without `Transient.initialize()`. In units that made a model's numbers a ten-thousandth of what they were, the rate at the first kept point after a switch was 24 % off. The time is now measured against the size of each rate, from the rates that turn about and by how far each moved, kept until it is measured again, and measured when the first short step needs it.
- Fixed: the rates recorded right after a start or a switch differed between a solve in Python and one on compiled code by up to 5e-4 of their value, and a first solve after `Transient.initialize()` differed from its repeats by 3e-5 of a track's largest value. The look-ahead steps that give those rates are now solved until Newton's next step would no longer move an unknown by anything that counts, because a rate is a small difference of their answers divided by a short step, and the first steps of a solve are held to the same tolerances as the rest of it. Python and compiled code agree to 5e-8 there, and a repeat gives the first result exactly.
- Fixed: `accuracy` on a model whose rates feed back could record rates that were far off, such as an acceleration of -420 where the force was 1.2, on compiled code without a warning. A substep shorter than the rates allow is no longer taken. A stretch that would need shorter ones is followed as closely as the longer ones reach, and the warning at the end of the solve says so.
- Fixed: at the end of a step far shorter than `dt`, such as the rest of a step in which a switch was located, an equation that reads a `.derivative` could be left unsolved at that one kept point. A lag written with a rate recorded an acceleration of 19.8 where 3.3 was right, and an unknown defined as a rate was 2.6e-5 from that rate. Such a step is now solved until Newton's next step would no longer move an unknown by anything that counts, and its iteration matrix is made with a difference step that is as much shorter as the step is.
- Fixed: with `accuracy`, a solve in Python and one on compiled code could take different steps and report different numbers of stretches that were not followed as closely as asked, in a model that has an equation whose largest term comes through the rate of a large number. Each substep is now solved until its unknowns no longer move by anything the answers are combined to reach, and the two take the same steps.
- Fixed: with `accuracy`, the first solve of a script could end somewhere else than its repeats. The first solve runs in Python and the later ones on compiled code, and the two took the steps inside a step differently. A stiff oscillator that starts off its slow curve ended at -1.509 on its first solve, with a warning and one result too many, and at 1.48457 on every later one, which is right. Python now takes those steps as compiled code does, and gives the same numbers: to the last digit on that model, and to 1e-8 of each value's largest size on 32 of 38 examples, where 16 did.
- Fixed: with `accuracy`, a step that could not be solved was made shorter only four times, each a quarter of the last, before the stretch was followed less closely. It is now made shorter down to a thousandth, so a start further off a slow curve is followed as closely as asked.
- Fixed: with `accuracy`, results after a step that had to be taken in two halves were all kept half a step late. The rest of that step is now taken next, and later results are kept at the times asked for.
- Fixed: `accuracy` below about 1e-6 could be missed by ten times and more with no warning. A step inside a step that could not be solved loosened how closely every later one was solved, also where it was only too long. That is now kept as it was unless loosening it is what solved the step.
- Changed: with `accuracy`, a step is taken with the three stages of a method of order 5 (Radau IIA) where the model allows it, in place of backward Euler substeps whose answers are combined. For the same error the model is evaluated far less often: 2,148 times where it was 27,382 on a predator and prey model, 578 where it was 3,214 on Robertson's reaction, and a fifth as often over FullFlow's examples at `accuracy=1e-5`. A `.derivative` that the equations read is the slope of the step's own curve. The substeps stay for a component that reads `self.dt`, a rate that reads `.previous`, the rate of a rate, a `Sensor` that is held to its data, a component in Python that keeps numbers from call to call, more than 200 unknowns, and wherever the stages cannot be solved. `work_statistics["accuracy_stage_steps"]` and `["accuracy_substep_steps"]` count the steps taken each way, and `["accuracy_substeps_reason"]` says why a model keeps the substeps. Small models whose results are kept at every short step can take up to 1.7 times as long in repeated solves, though they are evaluated less often.
- Fixed: with `accuracy`, three kinds of run ended further off than asked for with no warning: an accuracy below about 1e-7 (36 times off at 1e-9), a rate with a kink, as one held between two limits (40 to 80 times off), and a stiff model whose results are kept far apart (57 times off after 89,000 evaluations). All three end within the accuracy.
- Added: a run with `accuracy` whose substeps cannot be solved as closely as the accuracy needs says so in a warning when it ends, and `work_statistics["accuracy_loose_steps"]` counts the steps.
- Fixed: with `accuracy`, a stored quantity that a component running in Python works out, such as a total that a command adds to, was 1 % off where the same component compiled was within the accuracy.
- Fixed: a network with nothing to solve for that reads a `.derivative` stopped with "arrays used as indices must be of integer (or boolean) type" once its code was compiled.
- Fixed on compiled steps: a custom component that reads the step size (`self.dt`) read the size of an earlier step for the rest of the run, after a step that had to be taken in Python.
- Fixed on compiled steps: the rate of a rate (`x.derivative.derivative`) was taken from the wrong values, a rate could change with `history="full"` after a very short step, and a rate that is tracked could fail where a `Map` input sat at the end of its axis.
- Fixed: results could differ in the last digits from one process to the next, so the runs of a parallel study did not repeat exactly. The rates of change of a model were worked through in the order of their place in memory. They are now worked through in the order they were made, and a run in a worker process gives the numbers of the same run alone, to the last digit.
- A step that could not be solved with the iteration matrix kept from earlier steps is tried again from where it started, with a new matrix, before the slower method takes it. A solve that met such a step gave slightly different numbers the second time it ran in one process. It now repeats exactly, and such steps are much faster.
- A steady solve that ran on compiled code compares its rows with Python's at the point it ended at. If they are not the same rows, the solve is taken again in Python and the network stays in Python.
- Compiled code of a transient network is compared with Python before it gives its first step in a process, at six evaluations of the model. If the two do not give the same numbers, Python solves the network, and the summary says so. The comparison leaves the model as it was: what a component keeps from one evaluation to the next, such as the highest pressure it has seen, is put back.
- Quasi-steady sweeps and `linearize()` work as before.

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
