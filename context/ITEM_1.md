# What Is Left of Item 1

Checked at `41e866a`: items 29 and 30 are right, against every number in `COMPONENTS.md`, and so are both examples of item 1. One case is left where a run with `accuracy` ends with a **wrong number** and only a warning.

`TransientStepSolve.far` counts a new value as far from what was stored when it is more than `FAR = 2.0` times as large. In this model it is between one and two times as large, and the usual size already fails:

```python
from fullflow import Component, Network, Sequence, State, Transient


class Tank(Component):
    def __init__(self, name: str, network: Network, outflow: State, mass: State = 160.0, mass_rate: State = None):
        self.setup()

    def evaluate_states(self):
        self.mass_rate.value = -self.outflow.value

    @property
    def dynamics(self):
        return [(self.mass, self.mass_rate)]


class Rocket(Component):
    """Its momentum is that of the vehicle, and of the fluid that moves inside of it."""

    def __init__(self, name: str, network: Network, tank: Component, outflow: State, velocity: State = 0.0, momentum: State = None):
        self.setup()

    def evaluate_states(self):
        self.momentum.value = (200.0 + self.tank.mass.value) * self.velocity.value - 60.0 * self.tank.mass.derivative.value

    @property
    def dynamics(self):
        force = 600.0 * self.outflow.value - 9.81 * (200.0 + self.tank.mass.value)
        return [(self.velocity, self.momentum, force - self.outflow.value * self.velocity.value)]


NETWORK = Network("Rocket")
OUTFLOW = State(0.0)
Sequence("Valve", NETWORK, target=OUTFLOW, times=[0.0, 0.2, 10.0], values=[0.0, 15.0, 15.0])
TANK = Tank("Tank", NETWORK, outflow=OUTFLOW)
ROCKET = Rocket("Rocket", NETWORK, tank=TANK, outflow=OUTFLOW)

Transient(NETWORK).solve(dt=0.1, t_final=1.0, accuracy=1e-5)
print(TANK.mass.value, ROCKET.velocity.value)       # 146.125 and 11.2688, should be 146.5 and 10.6192
```

With `FAR` at 1.0, both numbers are right and there is no warning. The larger flight model is right too, and `tests/test_jumps.py` and `tests/test_accuracy.py` still pass. At 1.0 it means that the new value is what sets the size, which is the case that goes wrong.

- [ ] Use 1.0, or something better. Check it with the reviewer's random models, because it is taken more often.
- [ ] Add this example as a test
- [ ] Mark items 1, 29 and 30 as done in `NEXT_STEPS.md`, tick `TODO.md`, and add them to `PROGRESS.md`
- [ ] Delete this file
