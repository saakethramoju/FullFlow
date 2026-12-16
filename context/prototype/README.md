# Prototype

A quick experiment that showed the speed is there. It is hard to read, unsafe in places, and replaces one function by hand. Learn from it, then write the real thing.

| File | What it does |
| --- | --- |
| `recorder.py` | Stands in for numbers, arrays, `math` and NumPy while a component runs, and writes down the arithmetic |
| `compiler.py` | Turns the recording into machine code with `llvmlite` and links it to a network |
| `runtime.c` | Evaluation loop, differences, Newton and fixed steps. Needs `cc`. |
| `coverage.py` | Runs an example, then compares compiled and Python evaluations |
| `native_steps.py` | Runs a simple example with compiled steps |
| `loops.py` | Lists loops between components, then between single outputs |

```bash
cd context/prototype
~/work/bin/python coverage.py ../../examples/transient/17balloon.py
~/work/bin/python native_steps.py ../../examples/transient/33predator_prey.py
~/work/bin/python loops.py ../benchmarks/vehicle.py
```

`native_steps.py` is only right for models without Sequences, time schedules or equations that read `.derivative`. `coverage.py` prints `LOOKUP` for models with outside code, which it does not attempt.
