# The Components of FullFlow

These components come with FullFlow. Each one is written as a component of your
own would be, as in [CUSTOM_COMPONENTS.md](../CUSTOM_COMPONENTS.md), so you can
read its file to see what it does. `help(Volume)` gives the inputs and outputs
of `Volume`, and the same goes for the others.

## Flow

| Component | What it is | What it solves |
| --- | --- | --- |
| `FlowTube` | A flow path of some length, with pressure, friction, gravity and the inertia of what flows. Friction uses the density of the side the flow comes from: give `downstream_density` for a flow that goes back. With `downstream_static_enthalpy`, a flow that goes back carries the enthalpy of the downstream side | A momentum equation. A transient can integrate its mass flow |
| `AdiabaticFlow` | A gas branch that keeps its total enthalpy. It does not flow back: where the enthalpies would drive it back, its flow is 0 | Works out the mass flow and the total enthalpy |
| `DarcyWeisbach` | A pipe for a liquid, with a Darcy friction factor | Always holds the inertia of the liquid: a steady solve finds the flow at which pressures and losses balance, and a transient integrates the flow |
| `DischargeCoefficient` | An orifice or a valve, from its discharge coefficient and area. With a `length`, the liquid in the line has to speed up too: `line_area` is the area of that line, and left out it is the area of the opening. Such a valve may close during a run, by its coefficient or by its area, and then has no flow | Works out the mass flow, with its sign. A `length` adds the inertia |
| `CavitatingVenturi` | A venturi for a liquid that may cavitate. Given only `cavitating_discharge_coefficient`, its flow does not jump where cavitation starts. Give `noncavitating_discharge_coefficient` to set the other one yourself | Works out the mass flow, and whether it cavitates |
| `FlashingOrifice` | An orifice or an injector for a liquid that can boil on its way through, such as liquid oxygen or nitrous oxide: the model of Dyer et al., with the mixture in Leung's omega form. The properties of the liquid and its vapor come in as States. Above the vapor pressure it is a `DischargeCoefficient` | Works out the mass flow, with its sign, and the pressure below which the boiling part of it is choked |
| `SeriesCdA` | The effective area of restrictions in a row | Works out one area |
| `ParallelCdA` | The effective area of restrictions side by side | Works out one area |
| `RectanglePoiseuille` | The laminar Poiseuille number of a rectangular duct, `f Re` in Fanning's form: 24 between plates, 14.2 in a square duct | Works out one number |
| `EllipsePoiseuille` | The laminar Poiseuille number of an elliptical duct, `f Re` in Fanning's form: 16 for a circle | Works out one number |
| `CircularAnnulusPoiseuille` | The laminar Poiseuille number of an annulus, `f Re` in Fanning's form: 24 for a narrow gap | Works out one number |
| `HydraulicDiameter` | `4 A / P` | Works out one length |

A `FlashingOrifice` takes the properties of the liquid and its vapor as States,
which a `Lookup` of a property package can give. Nitrous oxide at 280 K, which
boils at 3.71 MPa, flows from 4.5 MPa into a chamber at 2 MPa:

```python
from fullflow import *

network = Network("Injector")
liquid = dict(upstream_pressure=State(4.5e6), downstream_pressure=State(2.0e6), density=State(870.0),
              discharge_coefficient=0.7, cross_sectional_area=1.0e-5)

injector = FlashingOrifice(
    "Injector", network, **liquid,
    specific_heat=State(2450.0),     # J/kg-K, of the liquid
    temperature=State(280.0),        # K, of the liquid
    vapor_pressure=State(3.71e6),    # Pa, at that temperature
    vapor_density=State(104.0),      # kg/m^3, of the vapor at that temperature
    latent_heat=State(2.14e5),       # J/kg
)
without_boiling = DischargeCoefficient("Without Boiling", network, **liquid)

SteadyState(network).static_evaluate()
print(f"{injector.mass_flow.value:.3f} kg/s, {without_boiling.mass_flow.value:.3f} without boiling")
# 0.370 kg/s, 0.462 without boiling
```

In published tests with carbon dioxide and nitrous oxide, through a hole of
1.5 mm that is 12 times as long as wide, it gives 1 to 15 % more than was
measured. `help(FlashingOrifice)` says where the model holds.

## Gas

| Component | What it is | What it works out |
| --- | --- | --- |
| `CompressibleOrifice` | An orifice for an ideal gas, which may choke. With `downstream_total_temperature`, `downstream_static_enthalpy` and `downstream_static_temperature`, gas that flows back has the temperature and enthalpy of the downstream side | `mass_flow`, `choked`, and the total enthalpy if asked |
| `IsentropicDiffuser` | An ideal gas between two areas, from two static pressures. Where the pressures ask for more than the passage can pass, it is choked at its smaller end. Give it two areas that differ | `mass_flow`, the Mach numbers, the downstream temperature and the total enthalpy |
| `IsentropicNozzle` | A nozzle for an ideal gas, which may choke or hold a normal shock. With an ambient pressure at or above the upstream total pressure nothing flows | `mass_flow`, and the Mach number, pressure, temperature and velocity at the exit, with flags for a shock |

## Volumes and Solids

| Component | What it is | What it solves |
| --- | --- | --- |
| `Volume` | A volume of fluid that keeps its mass and energy. A volume given as a State can change in size, and its work, `-P * volume.derivative`, enters the energy balance. `heat_rate` and `work_rate` go into the fluid | Mass and energy: balanced in a steady solve, integrated in a transient |
| `Solid` | A solid at one temperature. `heat_rate` goes into it | Heat: balanced in a steady solve, integrated in a transient |
| `Composition` | What the streams carry, such as the fraction of a species | Balanced in a steady solve, integrated in a transient. What leaves a volume has the volume's composition |

## Heat

| Component | What it is |
| --- | --- |
| `Conduction` | `k A (T2 - T1) / L`: positive where heat goes into the node of `temperature1` |
| `Convection` | `h A (T_fluid - T_surface)`: positive where heat goes into the surface |
| `Radiation` | Radiation between two gray surfaces: positive where heat goes into surface 1 |
| `AmbientRadiation` | Radiation between a surface and large surroundings: positive where heat goes into the surface |
| `TemperatureRecoveryFactor` | The recovery factor from the Prandtl number: `Pr^(1/3)` turbulent, `Pr^(1/2)` laminar |
| `AdiabaticWallTemperature` | The adiabatic wall temperature of a fast gas |
| `EckertReferenceTemperature` | Eckert's reference temperature, at which to take the properties of a gas |

### Heat Transfer Coefficients

| Component | What it is |
| --- | --- |
| `Gnielinski` | Flow in a pipe, with a friction factor |
| `Petukhov` | Flow in a pipe that is strongly turbulent, with a friction factor |
| `SiederTate` | Flow in a pipe, with the viscosity at the wall |
| `DittusBoelter` | Flow in a pipe. `fluid_is_heated` sets the power of the Prandtl number: 0.4 for a fluid that is heated, 0.3 for one that is cooled |
| `Miropolskii` | Film boiling, with two phases |
| `Bartz` | The gas side of a rocket chamber and nozzle. `hydraulic_diameter` is the local diameter. A `throat_converging_radius` needs `throat_diameter` too |
| `VerticalPlateConvection` | Natural convection at a plate that stands upright, by Churchill and Chu. The length is the height |
| `HorizontalPlateConvection` | Natural convection at a plate that lies flat. `faces_up` says which side is exposed, and the length is the area divided by the perimeter. A side that stirs the fluid jumps by 6 % at a Rayleigh number of 1e7, where the two ranges of its correlation meet |

The four pipe correlations hold for turbulent flow. Below a Reynolds number of
2,300 they give `laminar_nusselt_number`, which is 3.66 unless you give
another, and between 2,300 and 4,000 a straight line from that to the
correlation. So a pipe with little or no flow has a small coefficient that is
never negative:

```python
from fullflow import *

network = Network("Cooling")
Channel = Gnielinski(
    "Channel", network,
    mass_flow=State(0.001),
    hydraulic_diameter=0.004,
    friction_factor=0.03,
    fluid_conductivity=State(0.6),
    fluid_specific_heat=State(4180.0),
    fluid_dynamic_viscosity=State(1.0e-3),
    cross_sectional_area=1.26e-5,
    laminar_nusselt_number=4.36,      # for an even heat flux; 3.66 is for a wall at one temperature
)
SteadyState(network).static_evaluate()
print(f"Re {Channel.reynolds_number.value:.0f}, h {Channel.convection_coefficient.value:.0f} W/m^2-K")
# Re 317, h 654 W/m^2-K
```

### Friction Factors

| Component | What it is |
| --- | --- |
| `Colebrook` | The Darcy friction factor of Colebrook and White, laminar at low Reynolds numbers |
| `Churchill` | A Darcy friction factor for every Reynolds number, with no jump |
| `PetukhovFriction` | Petukhov's friction factor of a smooth pipe, laminar at low Reynolds numbers |

Each gives Darcy's factor, `64 / Re` in laminar flow in a round pipe. Their
`poiseuille_number` is the laminar `f Re` in Fanning's form, which is 16 for a
round pipe and what `RectanglePoiseuille`, `EllipsePoiseuille` and
`CircularAnnulusPoiseuille` give: the laminar Darcy factor is
`4 * poiseuille_number / Re`. `Colebrook` and `PetukhovFriction` jump where they
go from laminar to turbulent, at 2,300 unless `reynolds_number_threshold` says
otherwise: from 0.028 to 0.047 and 0.050 in a smooth round pipe.

## Turbomachinery and Rockets

| Component | What it is | What it solves |
| --- | --- | --- |
| `Rotor` | The speed of a shaft, from its torque and inertia | Torque balanced in a steady solve, speed integrated in a transient |
| `GasTurbine` | The flow, power, efficiency and enthalpy change of a turbine. With no flow the efficiency is 0, and the gas keeps its enthalpy | Works out its outputs |
| `ConstantDensityPump` | The pressure rise of a pump for a liquid, from its head | Changes `mass_flow` until the pressure it gives is the discharge pressure |
| `PolytropicPump` | The pressure rise of a pump for a fluid that is compressed | Changes `mass_flow` until the pressure it gives is the discharge pressure |
| `SpecificImpulse` | `Isp = thrust / (mass_flow * g0)`, and 0 with no flow | Works out one number |
| `IdealCharacteristicVelocity` | The `c*` of an ideal gas | Works out one number |

A `ConstantDensityPump` finds the mass and volume flow for the supplied head
and pressures. Do not assume that giving an efficiency also fills the optional
shaft power, torque or discharge enthalpy States. For a liquid pump with
known hydraulic efficiency, the required shaft power can be written as a
live expression:

```text
shaft_power = (pump.discharge_pressure - pump.upstream_pressure) * pump.volumetric_flow / efficiency
```

Here `pump` is the component and `efficiency` is a positive number or State.

## Data, Commands and Measurements

These four are not like the others: the solver knows them. Each has a guide.

| Component | What it is | Guide |
| --- | --- | --- |
| `Lookup` | Calls a function, a class or a property package, and gives what it returns as States | [LOOKUP.md](LOOKUP.md) |
| `Map` | Interpolates a table in any number of inputs, from memory, a file or a function | [MAP.md](MAP.md) |
| `Sensor` | Measures a value, holds it to test data, and finds the time at which a line is crossed | [SENSOR.md](SENSOR.md) |
| `Sequence` | Gives commands in time, from a schedule, a function or a controller, and stops a run cleanly | [SEQUENCE.md](SEQUENCE.md) |

## Formulas You Can Call

Some components have formulas that need no component, and you can call them by
themselves:

```python
from fullflow import *

print(round(IsentropicNozzle.flow_parameter_from_mach(1.0, 1.4), 4))   # 0.6847, at the throat
print(round(IsentropicNozzle.pressure_ratio_from_mach(1.0, 1.4), 4))   # 1.8929, total to static
```

`IsentropicNozzle` also has `mach_from_pressure_ratio`,
`flow_parameter_from_pressure_ratio` and `mach_from_flow_parameter`, and a
`Colebrook` component has `colebrook_explicit(Re, roughness, hydraulic_diameter)`.

## Units

FullFlow does not hold a system of units: it uses the numbers it is given,
and cannot detect a mix of units. A tank at 4 bar needs a pressure of
400000 Pa if its outlet is at 101325 Pa; giving 4 instead predicts flow
back into the tank. Convert measured inputs before passing them in. The
examples use SI:

| Quantity | Unit |
| --- | --- |
| Pressure | Pa |
| Temperature | K |
| Mass flow | kg/s |
| Density | kg/m^3 |
| Enthalpy and internal energy | J/kg |
| Heat rate and power | W |
| Area | m^2 |
| Length | m |
| Time | s |
| Speed of a rotor | rpm, in the turbomachinery components |

A model in other units must use them everywhere. Two constants are inputs for
this reason, since their defaults are in SI: the acceleration of gravity, and
`stefan_boltzmann_constant` in `Radiation` and `AmbientRadiation`:

```python
from fullflow import *

network = Network("Roof")
Roof = AmbientRadiation(
    "Roof to Sky", network,
    solid_temperature=State(560.0),          # degrees Rankine
    ambient_temperature=460.0,
    emissivity=0.8,
    radiative_area=12.0,                     # ft^2
    stefan_boltzmann_constant=0.1714e-8,     # Btu/h-ft^2-R^4
)
SteadyState(network).static_evaluate()
print(f"{Roof.heat_rate.value:.1f} Btu/h")   # -881.5 Btu/h: the roof loses heat
```
