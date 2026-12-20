# Suggestions for ThermoProp and FullPlot

FullFlow gives no package special treatment. A `Lookup` calls whatever function or class it was given, and the rules below hold for any of them. This file lists changes in ThermoProp and FullPlot that would make FullFlow scripts faster. None of them is needed for FullFlow to work, and none is part of the FullFlow work.

Measured with ThermoProp 2.1.2, FullPlot 2.0.1, CoolProp 8.1.0, PYroMat 3.0.1 and RocketProps 0.1.10 on Python 3.13, one core. Times are medians of repeated calls unless they say "first".

## How FullFlow calls a package

These are the rules a package meets, so they show what helps.

- FullFlow calls the function only when one of its inputs has a value that was not in its last two calls. It makes about as many calls as 5.0.1 did, because every one of them has new inputs.
- When the positional inputs are the same as last time and the result has an `update` method, FullFlow calls `update` with all keyword inputs. Otherwise it builds a new object.
- Outputs are read by name from the result and kept as plain numbers. Everything that uses them runs compiled.
- `Network.snapshot()` copies a result with `copy.deepcopy`. A result that cannot be copied is shared with the snapshot and worked out again from its inputs after a restore.
- A `ValueError`, `OverflowError` or `FloatingPointError` at a trial point tells the solver that the point is not valid, and it backs off.

So after this work the solve time of a model with a property package is mostly the package's own time. In the repeat solve of `12heat_transfer`, `4copv_blowdown` and `8flow_mixer`, 66 to 88% of the profiled time is inside the package.

## ThermoProp

In order of what each would gain.

### 1. `Propellant` builds its interpolation objects again at every state change

| Call | Time |
| --- | --- |
| `Propellant.update(pressure=...)` | 8.6 us |
| the same, then reading `.density` once | 183 us |
| reading any property after that | 0.1 us |

The 174 us between the first two rows is the first property read after a change. The profile shows RocketProps' `InterpProp_scipy.__init__` running once per state change. It builds SciPy cubic interpolators and then evaluates them about 20 times.

`20cavitating_venturi` changes a propellant state 4,061 times in a solve. That is 4,061 x 183 us = 0.74 s of its 0.93 s repeat solve. The example is 3.5 times faster than 5.0.1 and cannot gain more until this changes. Building the interpolators once for each propellant and keeping them should bring a state change to a few microseconds.

### 2. `Equilibrium` builds its species list again at every solve

One `Equilibrium.update(pressure=...)` for RP-1 and oxygen takes 56 ms and makes 561,000 Python function calls. `build_species_names` runs four times in each solve and takes 62% of the time. Inside it, `resolve_name` is called 69,784 times and `elemental_composition` 3,936 times per solve. The list depends on the reactants and the options, not on pressure or temperature, so it can be kept between solves.

`19combustion_nozzle` runs the function 939 times in a solve, the same in 5.0.1 and now, at about 34 ms each. That is the whole 32 s. An earlier experiment that kept the species lists took this example from 34.7 s to 24.1 s with identical results (`MEASUREMENTS.md`).

### 3. `IdealGas` goes through PYroMat's array interface for each number

| Call | Time |
| --- | --- |
| `IdealGas.update(pressure=..., temperature=...)`, pressure changed | 2.5 us |
| the same, temperature changed | 30 us |
| first read of `.internal_energy`, `.specific_heat` or `.entropy` after that | 27 us each |
| first read of `.gamma` or `.speed_of_sound` after that | 52 to 55 us each |
| `IdealGas.update(density=..., internal_energy=...)` | 11,100 us |
| a new mixture, or `update(mass_fractions=...)` | 76 to 107 us |

Each of those rows is one or two calls into PYroMat. The time goes to its argument handling (`_argparse`, unit conversion, `broadcast_arrays`), not to the polynomial itself.

`4copv_blowdown` runs the function 4,745 times per solve and reads the internal energy, the enthalpy and gamma each time. That is four PYroMat calls per run, and its repeat solve takes 0.74 s, or 156 us per run. `8flow_mixer` changes a composition 7,913 times per solve.

Keeping each species' polynomial coefficients on the object and evaluating heat capacity, enthalpy and entropy together is a few multiplications. The density and internal energy pair could then find its temperature with Newton on the same polynomials instead of a general root finder.

### 4. Importing ThermoProp takes 1.8 s, and 1.6 s of it is CoolProp

| Import | Time |
| --- | --- |
| `thermoprop` | 1.81 s |
| `CoolProp.CoolProp` alone | 1.59 s |
| `fullflow` | 0.20 s |

`12heat_transfer` uses only `Material` and `4copv_blowdown` only `IdealGas`, and both pay for CoolProp. Its first solve now takes 0.9 s, so the import is twice the solve. Importing CoolProp when the first `Fluid` is built would save 1.6 s in every script that does not use one.

### 5. `Fluid` and `IdealGas` cannot be copied or sent to another process

| Object | `copy.deepcopy` | `pickle` |
| --- | --- | --- |
| `Fluid` | fails: cannot pickle `AbstractState` | fails |
| `IdealGas` | 20 us | fails: cannot pickle class `igmix` |
| `Material` | 63 us | 12 us |
| `Propellant` | 250 us | 180 us |

Two things follow. A snapshot cannot hold its own copy of a `Fluid`, so FullFlow shares it and works it out again after a restore. And a network that holds a `Fluid` or an `IdealGas` cannot be sent to a worker process, which a Monte Carlo study on several cores needs. `__deepcopy__` and `__reduce__` that build the object again from its inputs would fix both.

### 6. The same inputs can give a different answer after other calls

A `Fluid` set to a state, moved to a nearby pressure, and moved back does not always return the same density. A new object always does.

| State | Change in density after the detour |
| --- | --- |
| Methane, 5 MPa, 195 K | 3.5e-8 |
| Water, 20 MPa, 640 K | 1.8e-8 |
| Oxygen, 6 MPa, 155 K | 5.2e-9 |
| Oxygen, 5 MPa, 160 K | 6.2e-10 |
| Oxygen, 2.4 MPa, 90 K (liquid) | 7e-14 |
| Nitrogen, 20 MPa, 300 K | 5e-16 |

The large ones are near the critical point, where the backend starts its search from the last state. A solver sees this as noise: a derivative taken by a small difference is spoiled when the noise is as large as the difference, and a repeated solve cannot match the first to the last digit. Starting each flash from a fixed guess, or an option that does, would make the outputs depend only on the inputs.

### 7. Impossible states raise a plain `ValueError`

`Fluid("nitrogen", pressure=-5.0, temperature=300.0)` and `fluid.update(pressure=float("nan"))` raise the backend's own `ValueError`. ThermoProp already has `ThermoPropFlashError` and `ThermoPropStateError` for this. Raising those would let a caller tell a point outside the valid range from a mistake in the model.

### Smaller things

- The first `Propellant("rp-1")` in a process takes 30 ms, and later ones 0.9 ms. This only matters in a script that is run many times.
- `Fluid.update(pressure=..., temperature=...)` then `.density` takes 5.1 us, against 2.6 us for the same CoolProp call made directly. The wrapper is already thin here.
- `Fluid.update(pressure=...)` alone keeps the enthalpy and takes 24 us. All of that is CoolProp's own pressure and enthalpy flash (21.5 us called directly).

## FullPlot

### 1. Importing FullPlot takes 0.54 s for two imports it rarely needs

| Import | Time |
| --- | --- |
| `fullplot` | 0.54 s |
| `numpy` and `h5py` | 0.05 s |
| `scipy.signal` added | 0.33 s more |
| `matplotlib.pyplot` added | 0.16 s more |

`scipy.signal` is there for four smoothing filters (`butter`, `medfilt`, `savgol_filter`, `sosfiltfilt`). Importing it inside the functions that filter, and `matplotlib.pyplot` inside the functions that draw, would leave about 0.05 s for a script that only opens a file. `fullplot/__init__.py` also imports `fullplot.cli`, which a script never uses.

This matters more now than it did. `24closed_loop_control` takes 0.80 s from start to finish in 5.0.1, and 0.58 s of that is importing FullFlow and FullPlot. A repeat solve of that model now takes 1.5 ms.

### 2. Reading the runs of a minimal history

`history="minimal"` writes only the values a solve was asked to keep. A file of many such runs has this layout, which FullPlot does not know yet:

```text
/<network>/<group>/transient            attrs: history="minimal", success, stop_reason, final_time, accepted_steps, ...
    /time                               only when a whole trace was kept
    /<store group>/<name>               one dataset for each name; attrs: name, statistic
```

What a study wants from such a file is one value across all runs: a scatter of an output against an input, a histogram of an output, the traces of all runs on one plot, and the runs that failed. A reader that takes a file and a name and gives the values of every run would cover it, for example `fplt.open("campaign").runs("outputs/Altitude [m]")`. The run's `success` attribute tells which runs to leave out. Reading one value and `success` from 300 runs took 33 ms with `h5py`.

### 3. Nothing else stood out

In four example scripts, `fplt.open` and `.at` together took about 1 ms and each `.plot` 40 to 100 ms, with the `Agg` backend. `fplt.show` was not measured with a window open.
