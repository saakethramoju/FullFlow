"""Bounded consumer run with sample counters. Usage: consumer_short.py DIR T_FINAL"""
import sys, os, time, collections, warnings
warnings.filterwarnings('ignore')
d, tf = sys.argv[1], float(sys.argv[2])
os.chdir(d); sys.path.insert(0, d)
import fullflow
import CONFIGURATION as CONFIG
CONFIG.T_FINAL = tf; CONFIG.VERBOSE = False; CONFIG.STATISTICS = bool(int(os.environ.get("STATS", "0")))
C = collections.Counter()
try:
    from fullflow.Solvers.derivatives import coupled
    orig = coupled.CoupledRates._read
    def _read(self, values, t, offset):
        f = sys._getframe(1); names = []
        while f and len(names) < 10: names.append(f.f_code.co_name); f = f.f_back
        tag = next((n for n in ('_one_sided', 'curve_coefficient', '_matrices', '_confirm_order', 'depends_on_rates', 'sample_direction') if n in names), 'center')
        C[('dir' if offset[2] is not None else f'o{offset[1]}') + ':' + tag] += 1
        return orig(self, values, t, offset)
    coupled.CoupledRates._read = _read
except ImportError:
    pass
import Flight
t0 = time.perf_counter(); Flight.initialize(); t1 = time.perf_counter()
Flight.fly(filename=os.path.join(d, 'short_out'))
t2 = time.perf_counter()
rs = Flight.Vehicle.__dict__.get('_rates')
print(f'init={t1-t0:.2f}s solve={t2-t1:.2f}s stats={getattr(rs, "statistics", None)}')
print(dict(C.most_common()))
import numpy as np
from Vehicle import POSITION, VELOCITY, ACCELERATION
print('pos', np.asarray(POSITION.value), 'vel', np.asarray(VELOCITY.value), 'acc', np.asarray(ACCELERATION.value))
