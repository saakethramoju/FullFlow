"""After an example has run, compile its residual and compare speed and values."""
import sys,runpy,time,json,os,ctypes
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np, fullflow
from fullflow.Solvers.transient.solver import Transient
from fullflow.Solvers import rates
from fullflow.System.Components.Lookup import Lookup
import compiler as jit
of=Transient.solve; res=[]
def solve(self,*a,**k):
    t=time.perf_counter(); out=of(self,*a,**k); wall=time.perf_counter()-t
    try: res.append(test(self,k.get('dt') or a[0],wall))
    except Exception as e: res.append(('FAIL',type(e).__name__+': '+str(e)[:150],round(wall,2)))
    print('\n@@'+json.dumps(res)); sys.stdout.flush(); os._exit(0)
def test(S,dt,wall):
    cache=S._cache(); ent=cache._engine_evaluation[1]; ss=S.step_solver; V=S.network
    tn=float(V.time.value)+dt; ctx=V.__dict__.get('_rate_context')
    if ctx is not None: ctx.solving=True; rates._active[0]=ctx
    V.time.value=tn; cache.set_transient_context(dt=dt); cache.apply_sequence_commands(tn)
    ss._active_cache=cache; ss._active_time=tn; ss._active_dt=dt
    x=cache.iteration_value_array().astype(float); r=ss.residual(x)
    t=time.perf_counter(); n=0
    while time.perf_counter()-t<0.3: ss.residual(x); n+=1
    tp=(time.perf_counter()-t)/n
    d=os.path.dirname(os.path.abspath(sys.argv[0]))
    main=sys.modules['__main__']
    mods=[m for q,m in list(sys.modules.items()) if '/fullflow/System/Components' in (getattr(m,'__file__',None) or '') and not any(z in q for z in('Lookup','Sequence','Sensor'))]+userglobals(ent.components)
    nl=sum(isinstance(c,Lookup) for c in ent.components)
    if nl: return ('LOOKUP',nl,len(ent.components),round(tp*1e6),round(wall,2))
    t=time.perf_counter(); net=jit.Net(cache,ent,mods); net.w[0]=dt; net.start(); net.refresh(dt); tb=time.perf_counter()-t
    e=float(np.abs(net(x)-r).max()) if len(x) else 0
    t=time.perf_counter(); n=20000; X=x.copy(); f=jit.rt.eval; A=(ctypes.byref(net.p),net.w.ctypes.data_as(ctypes.c_void_p),X.ctypes.data_as(ctypes.c_void_p),net.r.ctypes.data_as(ctypes.c_void_p))
    for _ in range(n): f(*A)
    tc=(time.perf_counter()-t)/n
    t=time.perf_counter()
    for _ in range(n): jit.rt.find_left
    return ('OK',dict(python_us=round(tp*1e6,1),native_us=round(tc*1e6,2),ratio=round(tp/tc),diff=e,unknowns=len(x),comps=len(ent.components),build_s=round(tb,2),wall=round(wall,2)))
class FakeMod:
    def __init__(s,g): object.__setattr__(s,'__dict__',g)
def userglobals(cs):
    seen={}
    for c in cs:
        for k in type(c).__mro__:
            f=k.__dict__.get('evaluate_states')
            if f is not None and not k.__module__.startswith('fullflow'): seen[id(f.__globals__)]=f.__globals__
    return list(seen.values())
Transient.solve=solve
sys.argv=[sys.argv[1]]
try: runpy.run_path(sys.argv[0],run_name='__main__')
except SystemExit: pass
