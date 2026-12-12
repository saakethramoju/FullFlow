"""Compare manual and derived rates on equivalent smooth networks."""
import argparse
import json
import statistics
import time
from pathlib import Path
import numpy as np
from fullflow import Component, Network, State, StateArray, Transient


class Model(Component):
    def __init__(self, name, network, x, y, rate):
        self.setup()

    @property
    def dynamics(self):
        return [(self.x, -self.x), (self.y, self.rate)]


def run(n, dt, end, derived):
    start = time.perf_counter()
    network = Network('Benchmark')
    x = StateArray([State(1.0 + i/n) for i in range(n)])
    y = StateArray.full((n,), 0.0)
    h = x*x
    rate = h.derivative if derived else -2*h
    Model('Model', network, x=x, y=y, rate=rate)
    solver = Transient(network)
    setup = time.perf_counter()-start
    start = time.perf_counter()
    solver.solve(dt=dt, t_final=end, history='summary')
    elapsed = time.perf_counter()-start
    return {'setup_seconds':setup,'solve_seconds':elapsed,
            'x':np.asarray(x.value,dtype=float).tolist(),
            'y':np.asarray(y.value,dtype=float).tolist()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sizes', type=int, nargs='+', default=[1, 16, 64])
    p.add_argument('--repeat',type=int,default=3)
    p.add_argument('--dt',type=float,default=0.01)
    p.add_argument('--end',type=float,default=0.2)
    p.add_argument('--manual-only',action='store_true')
    p.add_argument('--label',default='derivative-benchmark')
    a = p.parse_args()
    if min(a.sizes)<1 or a.repeat<1 or a.dt<=0 or a.end<=0:
        p.error('positive sizes, repetitions, dt and end required')
    if not all(c.isalnum() or c in '-_' for c in a.label):
        p.error('invalid label')
    out = Path(__file__).resolve().parent/'logs'/f'{a.label}.json'
    out.parent.mkdir(exist_ok=True)
    if out.exists():
        p.error('label already exists')
    results = {'dt':a.dt,'end':a.end,'repeat':a.repeat,'cases':[]}
    for n in a.sizes:
        modes = [False] if a.manual_only else [False,True]
        for mode in modes:
            run(n,a.dt,a.end,mode)
        samples = {mode:[] for mode in modes}
        for k in range(a.repeat):
            for mode in (modes if k%2==0 else list(reversed(modes))):
                samples[mode].append(run(n,a.dt,a.end,mode))
        row = {'size':n,'manual':samples[False],
               'manual_median':statistics.median(s['solve_seconds'] for s in samples[False])}
        if not a.manual_only:
            row['derived']=samples[True]
            row['derived_median']=statistics.median(s['solve_seconds'] for s in samples[True])
            row['ratio']=row['derived_median']/row['manual_median']
            row['max_error']=max(float(np.max(np.abs(np.asarray(m[q])-np.asarray(d[q]))))
                                 for m,d in zip(samples[False],samples[True]) for q in ('x','y'))
            print(f'n={n} manual={row["manual_median"]:.4f}s derived={row["derived_median"]:.4f}s ratio={row["ratio"]:.2f} error={row["max_error"]:.3g}',flush=True)
        else:
            print(f'n={n} manual={row["manual_median"]:.4f}s',flush=True)
        results['cases'].append(row)
        out.write_text(json.dumps(results,indent=2)+'\n')
        if row.get('max_error',0)>1e-6:
            raise RuntimeError('Equivalent solutions disagree; inspect saved report')
    print(out)


if __name__=='__main__':
    main()
