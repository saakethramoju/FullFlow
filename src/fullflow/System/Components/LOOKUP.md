# Lookup

A `Lookup` calls a Python function, a class or a property package with the
values of States, and gives what comes back as States. Use it for fluid
properties, for a model that you already have in Python, or for any calculation
that is not a component. It is called again whenever its inputs change: at every
iteration of a solve and at every step of a transient.

## A Function

The function returns a dictionary, and `outputs` names its keys:

```python
from fullflow import *
from thermoprop import Fluid


def ideal_gas(pressure, temperature, gas_constant):
    return {"density": pressure / (gas_constant * temperature), "enthalpy": 1005.0 * temperature}


network = Network("Gas")
pressure = State(2.0e5)
temperature = State(300.0)

gas = Lookup("Gas", network, ideal_gas, pressure=pressure, temperature=temperature, gas_constant=287.0,
             outputs=("density", "enthalpy"))

print(round(gas.density.value, 4))   # 2.3229
temperature.value = 600.0
print(round(gas.density.value, 4))   # 1.1614
```

- The arguments after the function go to it by name, or in order. Each one can
  be a number, a State, an output of another Lookup, another Lookup, or a list,
  tuple or dictionary of these. The function gets their values, not the States.
- `gas.density` and `gas.enthalpy` work as States. Give them to a component, use
  them in arithmetic (`gas.density * volume`), track them, or read their rate,
  `gas.density.derivative`. `gas.state("density")` is the State itself.

## A Class or a Property Package

A class is called in the same way, and its object's attributes are the outputs.
This is how a property package such as ThermoProp is used. Here water flows
through a pipe at the density of ThermoProp:

```python
network = Network("Water Line")
pressure = State(3.0e5)
temperature = State(300.0)

water = Lookup("Water", network, Fluid, "water", pressure=pressure, temperature=temperature)

mass_flow = State(0.1)
DarcyWeisbach("Pipe", network, mass_flow=mass_flow, upstream_pressure=pressure, downstream_pressure=2.0e5,
              length=10.0, hydraulic_diameter=0.01, density=water.density,
              cross_sectional_area=7.85e-5, friction_factor=0.02)

SteadyState(network).solve()
print(round(mass_flow.value, 4), round(water.density.value, 1))   # 0.2478 996.6
```

- The object is made again each time its inputs change. If it has an
  `update(...)` method, it is made once, and a change of inputs calls `update`.
- `water.obj` is the object itself, and `water.help()` prints the signature and
  the docstring of what it calls. `water.wrapped_signature` and
  `water.wrapped_doc` give them as values. `print(water)` shows what it calls,
  its inputs and its outputs.
- An input can be given another State, or a number, after the Lookup is made.
  `water.update(temperature=360.0)` gives several at once:

```python
water.pressure = State(4.0e5)
water.update(temperature=360.0)
print(round(water.density.value, 1))   # 967.5
```

## One Lookup into Another

An output of one Lookup can be an input of the next. Here the pipe velocity
follows the density of the air:

```python
class SimpleAir:
    def __init__(self, pressure, temperature):
        self.density = pressure / (287.0 * temperature)
        self.speed_of_sound = (1.4 * 287.0 * temperature) ** 0.5


def pipe_flow(mass_flow, density, area):
    return {"velocity": mass_flow / (density * area)}


network = Network("Chained")
temperature = State(300.0)
air = Lookup("Air", network, SimpleAir, pressure=101325.0, temperature=temperature)
flow = Lookup("Pipe Flow", network, pipe_flow, mass_flow=0.5, density=air.density, area=0.01)

print(round(flow.velocity.value, 2))   # 42.49
temperature.value = 350.0
print(round(flow.velocity.value, 2))   # 49.57
```

A Lookup can also take a whole Lookup, such as `reactants=reactants_lookup`, and
then gets its object.

## Start from One Input, Solve with Another

A property package often takes several pairs of inputs. A model is easiest to
start from a temperature, but a tank conserves its energy, so the solve should
go through enthalpy. `priority` names inputs of which only one is used, the
first that has a value:

```python
class Heater(Component):
    """Heats a fixed mass of liquid at a constant pressure."""

    def __init__(self, name, network, enthalpy, mass, power):
        self.setup()

    @property
    def dynamics(self):
        return [(self.enthalpy, self.power / self.mass)]


network = Network("Kettle")
water = Lookup("Water", network, Fluid, "water", pressure=101325.0, temperature=300.0,
               priority=("enthalpy", "temperature"))
Heater("Heater", network, enthalpy=water.enthalpy, mass=1.0, power=2000.0)

Transient(network).solve(dt=1.0, t_final=60.0)
print(round(water.temperature.value, 2))   # 328.71
```

1. `enthalpy` comes first, but has no value yet, so the first call uses the
   temperature of 300 K.
2. That call gives an enthalpy. When a component asks for `water.enthalpy`, it
   gets a State that starts at that value and is an input of the Lookup.
3. From then on the Lookup is called with the pressure and the enthalpy, and the
   temperature is one of its outputs.

The heater integrates the enthalpy, and the temperature follows. A Lookup can
have several such groups, as in
`priority=[("enthalpy", "temperature"), ("specific_volume", "density")]`. In each
group only the first input that has a value is passed, so the function never gets
both. Name only inputs that the function takes.

## What a Lookup Expects of Its Function

- The same inputs give the same outputs, and a call changes nothing else. The
  solver calls it many times, at values that it only tries.
- Change an object that a Lookup returns only through the Lookup. FullFlow keeps
  copies of it for steps that it takes back, and cannot see a change made
  elsewhere.
- A function that FullFlow cannot read, such as a property package, is called
  in Python: see
  [TRANSIENT_SOLVER.md](../../Solvers/TRANSIENT_SOLVER.md#what-runs-in-python). A
  [Map](MAP.md) made with `Map.from_function` is a fast table of such a function.
- For a slow function, much of the time of a solve goes to the Jacobian, which
  calls it again at other trial inputs.

`examples/general/6lookup_function.py` and
`examples/general/7lookup_class_chaining.py` are whole scripts.
