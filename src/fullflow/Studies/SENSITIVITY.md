# How Much Each Input Changes a Result

`Sensitivity` shows how each result of a run depends on each input: the largest
speed, the speed at the end, the instant of an event, or a whole trace. Where
[`linearize()`](../Solvers/LINEARIZATION.md) looks at one moment, this looks at a
whole run. Here a ball is dropped, and the run ends at the instant it is down:

```python
from fullflow import *

class Ball(Component):
    def __init__(self, name, network, height: State = 0.0, velocity: State = 0.0,
                 gravity: State = 9.80665, drag: State = 0.0):
        self.setup()

    @property
    def dynamics(self):
        v = self.velocity.value
        return [(self.height, v), (self.velocity, -self.gravity.value - self.drag.value * v * abs(v))]

network = Network("Drop")
ball = Ball("Ball", network, height=20.0, drag=0.02)
landed = State(0.0)
landing = Sequence("Landing", network, target=landed, event=True,
                   function=lambda t, height, landed: 1.0 if height <= 0.0 else landed,
                   inputs=[ball.height, landed])
landing.abort(landed)                           # the run ends at the instant the ball is down
solver = Transient(network)

def drop():
    return solver.solve(
        dt=0.1, t_final=10.0, adaptive=1e-8, history="minimal",
        store={"Impact speed": (ball.velocity, "final"),
               "Speed": (ball.velocity, "trace")},
    )

effects = Sensitivity(network, inputs={"Height": ball.height, "Drag": ball.drag}, run=drop)
print(effects)
print(effects["Impact speed", "Drag"])          # m/s for each unit of drag
print(effects["Landing (instant)", "Height"])   # s for each metre
```

```text
Change of each result for +1 % of each input, by its derivative

                       Height        Drag
Landing (instant)    +0.564 %   +0.0644 %
End (instant)        +0.564 %   +0.0644 %
Impact speed         -0.326 %    +0.174 %
Speed (largest)          +0 %      +0.2 %  at 2.1 s
142.64121103746416
0.06085671104105739
```

The ball falls 1 % farther and lands 0.564 % later. Its speed at impact, which is
negative, changes by -0.326 % of its size: it is faster. Before it lands, its speed
does not depend on where it started.

## Inputs and Results

- Each input is a State that holds one number, other than 0, as for
  [`MonteCarlo`](MONTE_CARLO.md): a part of the network, or a variable at the top
  of the script. For an input that is 0 there is no 1 %: make it a factor of 1
  that the model multiplies by.
- `run` is as for `MonteCarlo`: it solves the network, the same way each time, and
  returns the result of a solve with `history="minimal"`. Every number, array and
  trace that `store` keeps is a result. A steady solve can be returned too.
- The instant of each switch that a Sequence with `event=True` locates is a result
  too, named after the Sequence: `"Landing (instant)"`, or `"Valve (instant 2)"`
  for its second switch. So is the end of a run that a Sequence stops, as
  `"End (instant)"`. A Sequence without `event=True` switches at the end of a
  step, so its instants move only by whole steps and are not results.
- Every run starts from what the network holds when `Sensitivity` begins.
  Afterwards the network and the inputs are as they were.

## What It Gives

- `effects["Result", "Input"]` is the derivative, in the units of the result for
  one unit of the input: a number, an array, or for a trace an array at the
  instants of `effects.time`.
- `print(effects)` gives, for 1 % more of each input, the change of each result in
  % of its size, the largest first. For an array or a trace it is the largest
  change of any part, against its largest value, with where that is. A result
  that is 0 gets its change in its own units.
- `effects.nominal` holds each result of the run with nothing changed.

## How It Works

Each input is made larger and smaller by a small fraction of itself, and the
derivative is the difference of the two runs. A large step is off by how much the
result bends, and a small one by the last digits that a run gives, so steps from
1e-3 to 1e-6 of the input, and 1e-2, are tried until two of them agree. Most
inputs take four runs and some ten, besides the first, and two more where a
number is left exactly as it was, to see whether 1e-2 moves it. A run of the
ball takes a few milliseconds.

- **"jumps"** where the result does not change smoothly with the input: no two
  steps agree. The derivative is NaN there. A trace jumps where an event moves
  past one of the instants that are kept every `dt`, and the value it holds there
  jumps with it. A switch that comes or goes in a changed run jumps too, and so
  does a result that small steps leave exactly as it was and a larger one moves:
  it moves only by whole steps, as the instant of `"time_min"` or `"time_max"`,
  which is a kept point, or a result of a Sequence without `event=True`.
- **The instants of events move.** A run keeps a point every `dt` and one at each
  event. A trace is compared at the instants that every run kept, and is NaN at
  the instants of events, which move with the input. The value at the end of a
  run is `"final"`.
- **"~"** where steps of several sizes agree only to a tenth of the change or
  better: the result is not quite smooth in the input, as with an on and off
  control that acts at the end of each step.
- **A run that fails** with an input changed by one step leaves that step out,
  with a warning. If every changed run of an input fails, `Sensitivity` stops and
  says why.
- The derivative is that of the run as it is solved. With fixed steps, it is that
  of those steps, and with `adaptive` it follows the exact answer as closely as
  the results do.
