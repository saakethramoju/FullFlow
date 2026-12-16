"""Scratch: run a transient example with compiled steps and compare with the existing solver.
Only valid for models without Sequences, time schedules or .derivative."""
import sys,runpy,time,json,os,ctypes
H=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,H); exec(open(H+'/coverage.py').read().split('sys.argv=[')[0])
from fullflow.Engine.structure import jacobian_structure,color_columns
def solve(self,*a,**k):
    dt=k.get('dt') or a[0]; tf=k.get('t_final') or a[1]; V=self.network; s0=V.snapshot(); k2=dict(k,filename=None,verbose=False,statistics=False,history='tracked')
    of(self,*a,**k2); V.restore(s0)
    t=time.perf_counter(); out=of(self,*a,**k2); wall=time.perf_counter()-t; cache=self._cache()
    ref=cache.iteration_value_array().copy(); ws=dict(self.work_statistics); steps=ws['implicit_step_calls']; tend=float(V.time.value)
    V.restore(s0); t0=float(V.time.value); of(self,*(a[2:]),**dict(k2,dt=dt,t_final=t0+dt)) if True else 0
    cache=self._cache(); ent=cache._engine_evaluation[1]; ss=self.step_solver; ctx=V.__dict__.get('_rate_context')
    if ctx is not None: ctx.solving=True; rates._active[0]=ctx
    x=cache.iteration_value_array().astype(float).copy(); xp=np.array([float(u._previous) for u in ent.unknowns]) if all(u._previous is not None for u in ent.unknowns) else x.copy()
    tn=float(V.time.value)+dt; V.time.value=tn; cache.set_transient_context(dt=dt); ss._active_cache=cache; ss._active_time=tn; ss._active_dt=dt; ss.residual(x)
    mods=[m for q,m in list(sys.modules.items()) if '/fullflow/System/Components' in (getattr(m,'__file__',None) or '') and not any(z in q for z in('Lookup','Sequence','Sensor'))]+userglobals(ent.components)
    t=time.perf_counter(); net=jit.Net(cache,ent,mods); net.w[0]=dt; net.start(); net.refresh(dt); build=time.perf_counter()-t
    n=len(x); pat=jacobian_structure(cache,ent,n); cols=color_columns(pat); nd=len(cache.transient_items)
    class M(ctypes.Structure): _fields_=[(q,ctypes.c_void_p) for q in('J','LU','pv','cs','rs','alg')]+[('have',ctypes.c_int),('nc',ctypes.c_int)]+[(q,ctypes.c_void_p) for q in('cst','cols','pat')]+[('builds',ctypes.c_long),('iters',ctypes.c_long)]
    b=[np.zeros(n*n),np.zeros(n*n),np.zeros(n,np.int32),np.zeros(n),np.zeros(n),np.array([i>=nd for i in range(n)],np.uint8)]; c2=[np.array(np.cumsum([0]+[len(c) for c in cols]),np.int32),np.array(np.concatenate(cols),np.int32),pat.astype(np.uint8).copy()]
    A=lambda q:q.ctypes.data; m=M(*[A(q) for q in b],0,len(cols),*[A(q) for q in c2],0,0)
    h=[(net.slots[q[1:] and ('s',q[1])],sl) for q,sl in net.slots.items() if q[0]=='p']; sr=np.array([q[0] for q in h],np.int32); ds=np.array([q[1] for q in h],np.int32)
    xp=x.copy(); N=round((tend-tn+dt)/dt); rec=np.zeros((N,n)); ts=net.slots.get(('s',id(V.time)),-1)
    for c,s in zip(sr,ds): net.w[s]=net.w[c]
    for j,u in enumerate(ent.unknowns): net.w[net.slots[net.key(u)]]=x[j]
    for c,s in zip(sr,ds): net.w[s]=net.w[c]
    f=jit.rt.march; f.restype=ctypes.c_long; V_=ctypes.c_void_p
    t=time.perf_counter(); e=f(ctypes.byref(net.p),ctypes.byref(m),V_(A(net.w)),V_(A(x)),V_(A(xp)),ctypes.c_long(N),ctypes.c_double(1e-8),len(h),V_(A(sr)),V_(A(ds)),ts,ctypes.c_double(tn-dt),ctypes.c_double(dt),V_(A(rec))); tw=time.perf_counter()-t
    t=time.perf_counter(); jit.rt.loop(ctypes.byref(net.p),V_(A(net.w)),V_(A(x)),V_(A(net.r)),ctypes.c_long(100000)); te=(time.perf_counter()-t)/1e5
    err=float(np.max(np.abs(x-ref)/np.maximum(np.abs(ref),1)))
    print('\n@@'+json.dumps(dict(existing_s=round(wall,3),steps=steps,evals=ws['residual_calls'],ms_per_step=round(1e3*wall/steps,2),native_s=tw,ratio=round(wall/tw),done=e==N,N=N,diff=err,eval_ns=round(te*1e9),build=round(build,2),history=net.ctx is not None and len(net.ctx.nodes)))); sys.stdout.flush(); os._exit(0)
Transient.solve=solve
sys.argv=[sys.argv[1]]
runpy.run_path(sys.argv[0],run_name='__main__')
