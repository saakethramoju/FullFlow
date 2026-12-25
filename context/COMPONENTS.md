# Components That Give Wrong Numbers

What was found when every physics component was read and compared with its source. This is item 29 of [NEXT_STEPS.md](NEXT_STEPS.md). All of it is in 5.0.1 too.

**Priority:** do this right after item 1, and before anything about speed. Work from the top. "Wrong Numbers" comes first, then "Nothing Flows, or Nothing Turns", then "Smaller Things". The owner has approved the names, inputs and defaults in this file.

The formulas and numbers here are enough to do it without internet. Turn the numbers into a test file for the correlations, because no test covers them now.

**Results change on purpose** for models that use these components. Check that nothing else changes. Say in the changelog which components give other numbers, and why.


## Wrong Numbers

### `Bartz`

The source is Bartz, "A Simple Equation for Rapid Estimation of Rocket Nozzle Convective Heat Transfer Coefficients", Jet Propulsion, January 1957, equation 7 (doi 10.2514/8.12572). In it, `D*` is the throat diameter, `rc` is the radius of curvature of the throat, and `sigma` is `(rho_am/rho)^0.8 (mu_am/mu0)^0.2`:

```text
hg = 0.026/D*^0.2 (mu0^0.2 cp0 / Pr0^0.6) (mdot/A*)^0.8 (D*/rc)^0.1 (A*/A)^0.9 sigma
```

With the local diameter `D` and area `A`, that is exactly the same as:

```text
hg = 0.026/D^0.2 (mu0^0.2 cp0 / Pr0^0.6) (mdot/A)^0.8 (D*/rc)^0.1 sigma
```

The component has the second form, so **`D^0.2` and the area are right, and stay local**. Only the last factor is wrong. It is `D/rc` and has to be `(D*/rc)^0.1`. With the throat diameter in `D^0.2` as well, the result would be up to 22% too high away from the throat.

- [ ] Add an input `throat_diameter`, and use `(throat_diameter / throat_converging_radius)**0.1`
- [ ] With a radius and no throat diameter, stop with a message that asks for it. Without either, the factor stays 1 and the results do not change.

Flow 1.5, `cp0` 2200, `Pr0` 0.6, `mu0` 8e-5, densities 3 and 4, `mu_am` 6e-5, throat diameter 0.045, radius 0.03:

| Local diameter | Without the radius | With it | Now, with it |
| --- | --- | --- | --- |
| 0.045 | 6238.8579 | 6497.0203 | 9358.2869 |
| 0.1 | 1482.1345 | 1543.4649 | 4940.4484 |
| 0.12 | 1067.4840 | 1111.6562 | 4269.9360 |

### Pipe Correlations at Low Flow

`Gnielinski`, `Petukhov`, `SiederTate` and `DittusBoelter` only hold for turbulent flow, but are used at any flow.

- `Gnielinski` gives a **negative** coefficient below a Reynolds number of 1,000, so heat goes from cold to hot. With water and the friction factor of `Churchill`, it is -10.6 at 500 and -5.9e8 at no flow. With gas it is +7e8 at no flow.
- `Petukhov` is negative for gas at a Reynolds number of 10.
- `Petukhov`, `SiederTate`, `DittusBoelter` and `Miropolskii` stop with `ZeroDivisionError` at no flow, from the Stanton number. `Gnielinski` already gives 0 there.

The usual cure is laminar flow below 2,300, turbulent flow above 4,000, and a straight line between them:

```text
g  = (Re - 2300) / (4000 - 2300), kept between 0 and 1
Nu = (1 - g) Nu_laminar + g Nu_turbulent(Re)
```

- [ ] Do that in all four, with an input `laminar_nusselt_number=3.66`. That is for a round pipe with a wall at one temperature. It is 4.36 for an even heat flux, and other shapes have their own.
- [ ] A Stanton number of 0 at no flow in all five

Nusselt numbers with a friction factor of 0.03, and the same viscosity at the wall. `DittusBoelter` is with the exponent below, for a fluid that is heated:

| Pr | Re | Gnielinski | Petukhov | SiederTate | DittusBoelter |
| --- | --- | --- | --- | --- | --- |
| any | 0 to 2300 | 3.6600 | 3.6600 | 3.6600 | 3.6600 |
| 0.7 | 3000 | 4.7406 | 5.7343 | 8.1243 | 7.1202 |
| 0.7 | 20000 | 59.7008 | 57.9844 | 66.1536 | 55.0289 |
| 7 | 3000 | 9.1987 | 12.4858 | 15.0179 | 14.6300 |
| 7 | 20000 | 162.5558 | 167.2946 | 142.5237 | 138.2264 |

### `DittusBoelter`

It has `Pr^(1/3)`, which is Colburn's equation. Dittus-Boelter has `Pr^0.4` for a fluid that is heated and `Pr^0.3` for one that is cooled. For a heated fluid, the component is 12% too low at a Prandtl number of 7, and 19% at 25.

- [ ] Add an input `fluid_is_heated=True` that picks the exponent

At a Prandtl number of 7 and a Reynolds number of 20,000, a cooled fluid has 113.7840.

### `CavitatingVenturi`

With its default coefficients, the flow **jumps to four times as much** when it starts to cavitate. The throat pressure it reports does not fit its own flow either. With 30 bar upstream, a vapor pressure of 1 bar, a density of 1000 and a throat of 1e-5, the flow is 0.176 at 25.7 bar downstream and 0.716 at 25.6 bar.

The flow comes from the pressure drop to the throat, which is `(p1 - p2) / (1 - recovery)` until it cavitates. The two sides meet when

```text
noncavitating coefficient = cavitating coefficient / sqrt(1 - recovery)
```

- [ ] Make that the default, by giving `noncavitating_discharge_coefficient` a default of `None`. One that is given works as it does now.
- [ ] In the docstring, say that it is for the whole pressure drop, and that the flow jumps where the two do not fit together
- [ ] `examples/steady_state/4cavitating_venturi.py` gives 0.94 and 0.6. Leave out the second. `examples/transient/20cavitating_venturi.py` lowers the cavitating coefficient to 0.23 to avoid the jump. Give it 0.94, leave out the other, and choose the throats again so that the flows are what they were.

| Downstream pressure | Flow |
| --- | --- |
| 29.9e5 | 0.10854 |
| 29e5 | 0.34324 |
| 26e5 | 0.68648 |
| 25.65e5 and below | 0.71588 |

### `Miropolskii`

The factor is `Y = 1 - 0.1 (rho_l/rho_v - 1)^0.4 (1 - x)^0.4`. The component leaves out the `- 1`. It matters most near the critical point, where the two densities are close and `Y` has to go to 1. A quality above 1 gives a complex number and stops with `TypeError`.

- [ ] Put in the `- 1`, and keep the quality between 0 and 1 in the correlation

Flow 0.05, diameter 0.01 and its circular area, vapor density 1.3, specific heat 1e4, viscosity 1e-6 and conductivity 0.02:

| Quality | Liquid density | `Y` | Nu |
| --- | --- | --- | --- |
| 0 | 71 | 0.50828 | 100.155 |
| 0.5 | 71 | 0.62735 | 1767.699 |
| 1 | 71 | 1 | 4835.261 |
| 0.1 | 2.6 | 0.90413 | 2709.814 |

### Natural Convection

`NaturalConvection` and `ChurchillChu` are both for a **vertical** plate, and there is none for a horizontal one. `NaturalConvection` also jumps by 16% at a Rayleigh number of 1e9. The owner wants two components that say what they are for, and the old two gone.

- [ ] Remove `NaturalConvection` and `ChurchillChu`, without keeping the old names. This is an exception to the rule that every model from 5.0.1 still runs. Say in the changelog what to use instead.
- [ ] Add `VerticalPlateConvection`. It is `ChurchillChu` as it is now, with the same inputs and outputs. Its docstring says that it is the correlation of Churchill and Chu.
- [ ] Add `HorizontalPlateConvection`, with the same inputs and outputs, and `faces_up=True` for the side that is exposed. Its docstring says that the characteristic length is the area divided by the perimeter.
- [ ] In both, use the size of the expansion coefficient for the Rayleigh number. It is below zero for cold water, and the result is now a complex number.
- [ ] Use `VerticalPlateConvection` in `examples/transient/12heat_transfer.py` and `22heatsink_tca.py`, and both new names in the README

For the horizontal plate:

| | Rayleigh number | Nu |
| --- | --- | --- |
| Hot and faces up, or cold and faces down | up to 1e7 | `0.54 Ra^(1/4)` |
| | above 1e7 | `0.15 Ra^(1/3)` |
| Hot and faces down, or cold and faces up | any | `0.27 Ra^(1/4)` |

Whether it is hot or cold comes from the two temperatures. An expansion coefficient below zero turns it around.

| Rayleigh number | Hot, faces up | Hot, faces down | Vertical, Prandtl number 0.7 |
| --- | --- | --- | --- |
| 1e6 | 17.076 | 8.538 | 16.530 |
| 1e9 | 150.000 | 48.014 | 122.615 |

### Flow That Goes Backwards

`CompressibleOrifice` uses the temperature on the upstream side even when gas flows back from the other side. With 300 K upstream and 3,000 K downstream, the flow back is 3.2 times too large. `CompressibleOrifice` and `FlowTube` also give the upstream enthalpy to the stream, so the energy that arrives is wrong. `FlowTube` works out friction with the upstream density.

- [ ] In `CompressibleOrifice`, add optional inputs `downstream_total_temperature`, `downstream_static_enthalpy` and `downstream_static_temperature`, and use them when the flow goes back
- [ ] In `FlowTube`, add an optional `downstream_static_enthalpy`, and use the density on the side that the flow comes from for its friction
- [ ] Without the new inputs, the results stay as they are. Say in the docstring what they are for.


## Nothing Flows, or Nothing Turns

- [ ] `GasTurbine` stops with `ZeroDivisionError` at no flow or with equal pressures. Give an efficiency of 0, and an outlet enthalpy equal to the inlet's.
- [ ] `ConstantDensityPump` and `PolytropicPump` do not set the outlet enthalpy at rest, so a model that starts from rest may have no value for it. Give the inlet's.
- [ ] `PolytropicPump` loses the power of the shaft when there is no head. The rise is `shaft_power / mass_flow`, as in `ConstantDensityPump`. It is the same number whenever there is head.
- [ ] `SpecificImpulse` stops at no flow. Give 0.
- [ ] `IsentropicDiffuser` stops with "math domain error" at pressures that the passage cannot have. Say which component it is, and what is wrong.


## Smaller Things

- [ ] `SpecificImpulse` and `IdealCharacteristicVelocity` are in the README, but `from fullflow import SpecificImpulse` fails. Add `RocketPerformance` to `Components/__init__.py`.
- [ ] `Radiation` and `AmbientRadiation` only work in SI, because the Stefan-Boltzmann constant is written in. The README says that any units can be used. Make it an input with the same default, as gravity is elsewhere.
- [ ] `AmbientRadiation` is for a large enclosure, where the emissivity of the enclosure does not matter. Its formula with an `ambient_emissivity` below 1 is for two equal surfaces that face each other. Say so in the docstring.
- [ ] The README has the sign of `Convection` the wrong way round. It is `hA(T_fluid - T_surface)`.
- [ ] The README says that `DarcyWeisbach` has inertia "when effective area is supplied". It always has.


## Checked and Right

`FlowTube`, `DarcyWeisbach`, `DischargeCoefficient`, `AdiabaticFlow`, `SeriesCdA`, `ParallelCdA`, `HydraulicDiameter`, forward flow in `CompressibleOrifice`, `IsentropicNozzle` at 4,000 back pressures for each of four expansion ratios, `IdealCharacteristicVelocity`, `Colebrook` to 1e-10, `Churchill`, `PetukhovFriction`, `Conduction`, `Convection`, `Radiation`, `TemperatureRecoveryFactor`, `AdiabaticWallTemperature`, `EckertReferenceTemperature`, `Solid`, `Volume`, `Composition`, `Rotor`, the polytropic work of `PolytropicPump`, and the turbulent formulas of `Gnielinski`, `Petukhov` and `SiederTate`. The Poiseuille numbers are within 0.7% of the exact ones, apart from an annulus with a very thin core.


## Done When

- The numbers in the tables here are tests, and pass
- Every component above gives a finite value with the right sign from no flow up to full flow, in Python and in compiled code
- The examples that use these components were run before and after, and the owner has the differences
- The README, the docstrings and the changelog say what changed
