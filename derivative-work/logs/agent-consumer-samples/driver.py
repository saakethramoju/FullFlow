import sys, os, time, signal, cProfile, pstats, collections, json
os.chdir('/tmp/claude-0/s/127660792279/scratchpad/consumer'); sys.path.insert(0, os.getcwd())
LOG = os.path.expanduser('~/.fullflow-derivative/logs/agent-consumer-samples/')
import fullflow; print('fullflow', fullflow.__file__)
import CONFIGURATION as CONFIG
CONFIG.T_FINAL = float(os.environ.get('TF', '3.0')); CONFIG.VERBOSE = False
from fullflow.Solvers.derivatives import coupled as C, sampling as S, system as SY
from fullflow.Solvers import evaluation as EV
from fullflow.Solvers.transient import operations as OP
from fullflow.Solvers.linearization import checkpoints as CK
st = collections.Counter(); tm = collections.defaultdict(float); log = []
state = {'in_read': False, 'in_settle': 0, 'pts': 0, 'phase': None, 'passes': None, 'run_stack': 0}
prof = cProfile.Profile()
def caller():
    names = []
    f = sys._getframe(2)
    while f and len(names) < 12:
        names.append(f.f_code.co_name); f = f.f_back
    for n in ('curve_coefficient', '_one_sided', 'forward_coefficient', 'sample_direction'):
        if n in names:
            if n == 'sample_direction':
                for m in ('_matrices', '_confirm_order', 'depends_on_rates', '_slopes'):
                    if m in names: return n + '<' + m
            return n
    return 'center/other:' + names[1]
orig_read = C.CoupledRates._read
def read(self, values, time_, offset):
    key = (('order0' if offset[1] == 0 and offset[2] is None else 'curve%d' % offset[1] if offset[2] is None else 'directional'), caller())
    st[key] += 1; st['total'] += 1
    t0 = time.perf_counter(); prof.enable()
    try: return orig_read(self, values, time_, offset)
    finally:
        prof.disable(); dt = time.perf_counter() - t0
        tm['read_total'] += dt; tm[key] += dt
C.CoupledRates._read = read
orig_init = C.CoupledRates.__init__
def init(self, *a, **k): state['pts'] += 1; orig_init(self, *a, **k)
C.CoupledRates.__init__ = init
orig_settle = SY.RateSystem.settle
def settle(self, cache, callables=None):
    t0 = time.perf_counter(); st['settle'] += 1
    try: return orig_settle(self, cache, callables)
    finally: tm['settle'] += time.perf_counter() - t0
SY.RateSystem.settle = settle
orig_run = EV.DerivedStateEvaluator.run
def run(self, max_passes, tolerance=1e-10, cache=None, *, transient):
    cache = cache or self._cache_getter()
    ctx = 'read' if state['in_read'] else 'main'
    cnt = [0]
    f = cache._collect_state_values_compact_change if transient else None
    if transient and not getattr(cache, '_wrapped', False):
        pass
    st['run_%s_tol%g' % (ctx, tolerance)] += 1
    state['depth'] = state.get('depth', 0) + 1
    try: return orig_run(self, max_passes, tolerance, cache, transient=transient)
    finally: state['depth'] -= 1
EV.DerivedStateEvaluator.run = run
# passes: count change collection through cache class
sentinel = {}
def wrap_cache(cache):
    cls = type(cache)
    if cls in sentinel: return
    sentinel[cls] = 1
    o = cls._collect_state_values_compact_change
    def c(self, old, new):
        st['passes_' + ('read' if state['in_read'] else 'main')] += 1
        return o(self, old, new)
    cls._collect_state_values_compact_change = c
# in_read flag
def read2(self, values, time_, offset):
    wrap_cache(self.structure.cache)
    state['in_read'] = True
    try: return read(self, values, time_, offset)
    finally: state['in_read'] = False
C.CoupledRates._read = read2
# checkpoints
oi, orr = CK.OperatingCheckpoint.__init__, CK.OperatingCheckpoint.restore
def ci(self, *a, **k):
    t0 = time.perf_counter(); st['ckpt_create'] += 1
    try: return oi(self, *a, **k)
    finally: tm['ckpt_create'] += time.perf_counter() - t0
def cr(self, *a, **k):
    t0 = time.perf_counter(); st['ckpt_restore'] += 1
    try: return orr(self, *a, **k)
    finally: tm['ckpt_restore'] += time.perf_counter() - t0
CK.OperatingCheckpoint.__init__ = ci; CK.OperatingCheckpoint.restore = cr
# curve_coefficient wrapper recording flags: wrap remainder reads
orig_cc = S.curve_coefficient
def cc(read_, known, order, radius, demanded, accepted):
    rec = {'order': order, 'radius': float(radius), 'reads': []}
    def rd(step):
        rec['reads'].append(float(step)); return read_(step)
    n0 = st['total']
    out = orig_cc(rd, known, order, radius, demanded, accepted)
    rec['nreads'] = st['total'] - n0
    reach = S._EPS ** (1.0 / (order + 2 * (2 if order <= 2 else 3)))
    rec['main_loop_reads'] = len([1 for s in rec['reads']])
    rec['onesided'] = rec['nreads'] > 2 * (2 if order <= 2 else 3) and any(abs(s) for s in rec['reads'])
    log.append(rec); st['curve_calls'] += 1
    return out
C.curve_coefficient = cc
oo = S._one_sided
def one(*a, **k):
    st['one_sided_calls'] += 1; st['one_sided_order%d' % a[3]] += 1
    return oo(*a, **k)
S._one_sided = one
# residual
orr_ = OP.__dict__
for name, obj in list(vars(OP).items()):
    if isinstance(obj, type) and callable(vars(obj).get('residual')):
        o = obj.residual
        def mk(o):
            def r(self, x):
                st['main_residual'] += 1; return o(self, x)
            return r
        obj.residual = mk(o); print('patched', name)
class Stop(BaseException): pass
def alarm(*a): raise Stop
signal.signal(signal.SIGALRM, alarm); signal.alarm(int(os.environ.get('LIMIT', '140')))
import Flight
t0 = time.perf_counter()
Flight.initialize(); t1 = time.perf_counter()
st0 = dict(st)
try: Flight.fly(filename=LOG + 'out.tmp')
except Stop: print('stopped by alarm')
t2 = time.perf_counter()
print('init %.1fs fly %.1fs pts %d' % (t1 - t0, t2 - t1, state['pts']))
print('counters', json.dumps({str(k):v for k,v in st.items()}, indent=0))
print('times', json.dumps({str(k): round(v, 3) for k, v in tm.items()}, indent=0))
json.dump({'st': {str(k): v for k, v in st.items()}, 'log': log[:400]}, open(LOG + 'driver.json', 'w'), default=str)
ps = pstats.Stats(prof); ps.sort_stats('cumulative'); ps.dump_stats(LOG + 'read.pstats')
import io; s = io.StringIO(); ps.stream = s; ps.print_stats('evaluate_states|Component|settle|checkpoint|restore|assign|_read|apply_sequence', 40)
open(LOG + 'read_prof.txt', 'w').write(s.getvalue())
