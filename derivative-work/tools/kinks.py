"""Count one-sided fallbacks per opaque leaf and time. Usage: kinks.py DIR T_FINAL"""
import sys, os, time, collections, warnings
warnings.filterwarnings('ignore')
d, tf = sys.argv[1], float(sys.argv[2])
os.chdir(d); sys.path.insert(0, d)
import numpy as np
import fullflow
from fullflow.Solvers.derivatives import coupled, sampling
import CONFIGURATION as CONFIG
CONFIG.T_FINAL = tf; CONFIG.VERBOSE = False; CONFIG.STATISTICS = False
cur = {}
C = collections.Counter(); T = collections.Counter(); S = collections.Counter()
orig_read = coupled.CoupledRates._read
def _read(self, values, t, offset):
    cur['s'] = self; S[(cur.get('phase'), offset[1] if offset[2] is None else 'dir')] += 1
    return orig_read(self, values, t, offset)
coupled.CoupledRates._read = _read
orig_one = sampling._one_sided
U = collections.Counter(); EX = []
def _one(remainder, selected, result, order, size, failure, *rest):
    s = cur.get('s'); tt = round(s.time, 1) if s else None
    for i in np.flatnonzero(selected)[:50]:
        C[(order, int(i))] += 1
    T[(order, int(tt // 1) if tt is not None else None)] += 1
    calls = []
    def counted(step):
        out = remainder(step); calls.append((step, out[0][selected].copy())); return out
    before = result[selected].copy()
    try:
        return orig_one(counted, selected, result, order, size, failure, *rest)
    finally:
        U[(order, len(calls))] += 1
        if len(calls) >= 24 and tt is not None and tt >= 8 and len(EX) < 12 and int(np.flatnonzero(selected)[0]) in (14, 167, 128, 180):
            EX.append((order, tt, int(np.flatnonzero(selected)[0]), before[:1], [(float(st), v[:1].tolist()) for st, v in calls[:24]]))
sampling._one_sided = _one
# phase: inside transient residual vs outside
from fullflow.Solvers import transient
import Flight
Flight.initialize()
t0 = time.perf_counter()
Flight.fly(filename=os.path.join(d, 'kinks_out'))
print('solve', round(time.perf_counter() - t0, 1))
s = cur['s']; names = {}
for key, leaf in s.structure.leaves.items():
    owner = leaf.owner
    for i in range(leaf.slice.start, leaf.slice.stop):
        names[i] = (leaf.kind, type(owner).__name__, getattr(owner, 'name', None), leaf.index, i - leaf.slice.start, repr(getattr(owner, '_expr', None))[:60], np.ravel(getattr(owner, 'value', [0]))[:1].tolist())
print('time buckets', sorted(T.items(), key=lambda x: (x[0][0], x[0][1] or 0)))
for (order, i), n in C.most_common(25):
    print(order, i, n, names.get(i))
print('samples', dict(S))
print('one-sided sample counts', sorted(U.items()))
for e in EX: print('EX', e)
