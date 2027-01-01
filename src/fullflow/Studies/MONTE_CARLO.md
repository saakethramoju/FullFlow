# Monte Carlo Studies

`MonteCarlo` runs a model many times, each time with other values of the inputs
that are uncertain. It shows how far the results spread, and which input causes
it. Here water flows from a tank through a pipe whose friction, tank pressure
and water are not known exactly:

```python
from fullflow import *

import fullflow.plotting as fplt

network = Network("Pipe")
tank_pressure = State(3.0e5)                    # Pa
density = State(1000.0)                         # kg/m^3
pipe = DarcyWeisbach(
    "Pipe", network,
    mass_flow=0.0, upstream_pressure=tank_pressure, downstream_pressure=1.0e5,
    length=5.0, hydraulic_diameter=0.0127, cross_sectional_area=1.27e-4,
    density=density, friction_factor=0.02,
)
solver = Transient(network)

def fire():
    return solver.solve(
        dt=0.01, t_final=1.0, history="minimal",
        store={"Peak flow": (pipe.mass_flow, "max"),
               "Flow": (pipe.mass_flow, "trace")},
    )

if __name__ == "__main__":
    study = MonteCarlo(
        network,
        {
            "Friction": (pipe.friction_factor, "factor", "normal", 1.0, 0.05),
            "Tank pressure": (tank_pressure, "offset", "uniform", -2e4, 2e4),
            "Water": (density, "choice", [998.0, 1025.0]),
        },
        run=fire,
        samples=40,
        workers=2,
        filename="Study.h5",
    )
    print(study)
    study.histogram("Peak flow", show=True)
```

```text
Study of 39 runs and the nominal one

              Nominal        Mean     Std dev         5 %      Median        95 %
Peak flow     0.90514     0.91292    0.039366     0.85703     0.90831     0.98107
```

[`30monte_carlo.py`](../../../examples/transient/30monte_carlo.py) is a larger
example.

## Inputs

Each input is a State, how the draw is used, a distribution and its numbers.

| Use | The State gets |
| --- | --- |
| `"factor"` | Its own value times the draw |
| `"offset"` | Its own value plus the draw |
| `"absolute"` | The draw |
| `"choice"` | One of the values of a list, each as likely as the others |

The distribution is any of
[NumPy's](https://numpy.org/doc/stable/reference/random/generator.html#distributions)
that gives one number, by its name: `"normal"` (mean, standard deviation),
`"uniform"` (low, high), `"lognormal"`, `"triangular"` (low, most likely, high)
and so on.

- The State holds one number or a text. It is a part of the network, or a
  variable at the top of the script.
- A State that is an expression follows it, and cannot be drawn. Draw what the
  expression reads.
- Inputs are drawn apart from each other. For inputs that go together, draw what
  is behind them and work out the rest in `run`.

## Runs

`run` is a function without arguments. It solves the network and returns the
result of a solve with `history="minimal"`, and keeps what `store` names. See
[TRANSIENT_SOLVER.md](../Solvers/TRANSIENT_SOLVER.md) for `store`. `run` may
also return a dictionary of numbers.

- **The first run has nothing changed.** The table and the plots mark it as
  "nominal", and leave it out of the numbers. With `samples=40` there are 39
  others.
- **Every run starts from what the network holds** when the study begins.
  Afterwards the network is as it was.
- **The same `seed` gives the same inputs**, with any number of workers. More
  samples begin with the same ones, and a new input leaves the others as they
  are. The results can differ in the last digits, since some runs may be solved
  in Python and others on compiled code.
- **A run that fails is written down**, and the others go on. Its outputs are not
  numbers (NaN), and `study.failed` has its message. If the first run fails, the
  study stops with that error.

## Workers

`workers` is how many runs are made at the same time, each in a process of its
own.

- Put what starts the study under `if __name__ == "__main__":`. Each worker runs
  the script again to get at the model, without what is under that line.
- What the States hold is carried to the workers. Anything else that `run` uses
  has to be set above that line. Each worker makes the first run too, and the
  study stops if it gives other numbers.
- A worker takes about a second to start. Workers pay off once each of them has a
  few seconds of runs.

## The File

With a `filename`, runs are written as they finish, about once a second. You can
open the file and look at it while the study runs. Run the script again, and
only what is missing is made: after a stop, or with more `samples`. Runs that
failed are tried again.

The first run is made each time and compared with the one in the file. If it
differs, the model has changed, and the study stops and says so. Use
`overwrite=True` to start again, or another `filename` or `group`. A change that
the first run does not show is not noticed.

## Results

The study holds an array for each input and output, with one value for each run.
With workers, look at them under the same line as the study:

```python
if __name__ == "__main__":
    friction = study.inputs["Friction"]
    peaks = study.outputs["Peak flow"]
    flows = study.outputs["Flow"]       # a trace: one row for each run, and study.outputs["time"]
    print(study.failed)                 # {number of the run: message}
    study.bands("Flow")
```

```text
{}
```

Runs that end earlier have shorter traces. Their rows end in NaN.

In another script, `fplt.open("Study.h5").study()` gives the study back from its
file, with the same results and plots. Where the file holds more than one
study, name it: `study("name")`.

| Plot | Shows |
| --- | --- |
| `histogram(name)` | How often each value came up, the median, and where 95 % of the runs lie |
| `scatter(x, y)` | One point for each run. Inputs or outputs |
| `bands(name)` | A trace: the median, and where 50 % and 95 % of the runs lie at each time |
| `influence(name)` | How closely a result follows each input, the closest at the top |
| `ellipse(x, y)` | Where 50 % and 95 % of the points would lie for normal distributions, such as landing points |

They take `title`, `theme`, `save`, `dpi`, `show` and `figsize`, and return the
Matplotlib figure and axes.

`influence` is a rank correlation. It is 1 or -1 where the result always rises or
falls with the input. It is near 0 for an input that does not matter, and also
for one with which the result first rises and then falls: look at `scatter` too.
