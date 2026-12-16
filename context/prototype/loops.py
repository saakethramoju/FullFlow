"""Scratch: list loops between components, then loops between individual outputs."""
import os,sys
H=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,H); exec(open(H+'/coverage.py').read().split('def test(')[0])
exec('def userglobals('+open(H+'/coverage.py').read().split('def userglobals(')[1].split('Transient.solve=')[0])
from fullflow.Engine.schedule import strongly_connected
def test(S,dt,wall):
    cache=S._cache(); ent=cache._engine_evaluation[1]; ss=S.step_solver; V=S.network; ctx=V.__dict__.get('_rate_context')
    if ctx is not None: ctx.solving=True; rates._active[0]=ctx
    tn=float(V.time.value)+dt; V.time.value=tn; cache.set_transient_context(dt=dt); cache.apply_sequence_commands(tn)
    ss._active_cache=cache; ss._active_time=tn; ss._active_dt=dt; ss.residual(cache.iteration_value_array().astype(float))
    mods=[m for q,m in list(sys.modules.items()) if '/fullflow/System/Components' in (getattr(m,'__file__',None) or '') and not any(z in q for z in('Lookup','Sequence','Sensor'))]+userglobals(ent.components)
    net=jit.Net(cache,ent,mods); net.w[0]=dt; keep={}
    jit.compile_=lambda tape,stores:(keep.__setitem__(net.k,(list(tape.ops),list(stores),list(tape.guards))),1)[1]
    for u in net.unk: sl=net.alloc(net.key(u),1); net.reg[id(u)]=(u,(),'f'); net.w[sl]=float(u._value)
    for _ in range(2):
        for k in net.order: net.trace(k)
    dep={}; owner={}
    for k,(ops,stores,gs) in keep.items():
        reads=[]
        for op,a in ops: reads.append(frozenset({a[0]}) if op=='load' else frozenset().union(*[reads[q[1]] for q in a if isinstance(q,tuple) and q[0]=='n']))
        branches=frozenset().union(*[reads[i] for i,_ in gs])
        for sl,a in stores: dep[sl]=(reads[a[1]] if a[0]=='n' else frozenset())|branches; owner[sl]=k
    unknown={net.slots[net.key(u)] for u in net.unk}; ids=sorted(dep); pos={q:j for j,q in enumerate(ids)}; after=[set() for _ in ids]
    for q,r in dep.items():
        if q not in unknown:
            for p in r:
                if p in pos and p not in unknown: after[pos[p]].add(pos[q])
    loops=[g for g in strongly_connected(len(ids),after) if len(g)>1 or g[0] in after[g[0]]]
    return dict(component_loops=[[c.name for c in b.components] for b in ent.blocks if b.cyclic],outputs=len(ids),output_loops=[sorted({net.comps[owner[ids[j]]][1].name for j in g}) for g in loops])
Transient.solve=solve
sys.argv=[sys.argv[1]]
runpy.run_path(sys.argv[0],run_name='__main__')
