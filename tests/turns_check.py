"""Several processes save runs to one file at the same time; prints how many arrived whole.

    python turns_check.py <file without .h5> <workers> <runs each>
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context


def work(arguments):
    name, worker, runs = arguments
    import models
    from fullflow import Transient

    network, x, v = models.oscillator(frequency=2.0)
    solver = Transient(network)
    start = network.snapshot()
    for run in range(runs):
        network.restore(start)
        x.value = 1.0 + worker + 0.001 * run
        solver.solve(dt=0.01, t_final=0.3, history="minimal", filename=name, group=f"worker_{worker}/run_{run:03d}",
                     store={"inputs": {"start": (x, "initial")}, "outputs": {"lowest": (v, "min"), "x": (x, "trace")}})
    return worker


if __name__ == "__main__":
    import h5py

    name, workers, runs = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        list(pool.map(work, [(name, worker, runs) for worker in range(workers)]))
    whole = 0
    with h5py.File(name + ".h5", "r") as file:
        for worker in range(workers):
            for run in range(runs):
                group = file[f"Oscillator/worker_{worker}/run_{run:03d}/transient"]
                if (group.attrs["success"] and group["outputs/x"].shape == (31,)
                        and abs(group["inputs/start"][()] - (1.0 + worker + 0.001 * run)) < 1e-12):
                    whole += 1
    print("whole", whole)
