"""Scratch: compile recorded components with LLVM and run them as one evaluation. See README.md."""
import sys,ctypes,time,math,subprocess,tempfile,pathlib
import numpy as np
import recorder as tr; from recorder import T,Arr,G,Tape,arg,val,isT,wrap
import llvmlite.binding as L
L.initialize_native_target(); L.initialize_native_asmprinter()
_here=pathlib.Path(__file__).resolve().parent; _so=pathlib.Path(tempfile.mkdtemp())/'runtime.so'
subprocess.run(['cc','-O3','-march=native','-shared','-fPIC',str(_here/'runtime.c'),'-o',str(_so),'-lm'],check=True)
rt=ctypes.CDLL(str(_so))
rt.mach_fp.restype=ctypes.c_double
for n in('find_left','find_right','mach_fp'): L.add_symbol(n,ctypes.cast(getattr(rt,n),ctypes.c_void_p).value)
L.load_library_permanently('libm.so.6')
from fullflow.System.State import State,is_state_like
from fullflow.System.StateArray import StateArray
from fullflow.System.Component import Component
from fullflow.System.Components.Maps import Map
from fullflow.Exceptions import UnassignedStateError
from fullflow.Solvers import rates
import fullflow.Solvers.transient.runtime, fullflow.Solvers.equations
SM=sys.modules['fullflow.System.State']; RM=sys.modules['fullflow.Solvers.transient.runtime']; EM=sys.modules['fullflow.Solvers.equations']
TM=L.Target.from_default_triple().create_target_machine(opt=2,codemodel='jitdefault',jit=True,cpu=L.get_host_cpu_name())
ENG=L.create_mcjit_compiler(L.parse_assembly(''),TM)
stats=dict(traces=0,trace_s=0.,compile_s=0.,nodes=0,ops=[])
FT={'sin','cos','tan','asin','acos','atan','exp','log','log10','log1p','expm1','sinh','cosh','tanh'}
def emit(tape,name,loads,stores):
    """tape -> IR; loads {node:slot}, stores [(slot,arg)]"""
    o=[]; ty={}; nm={}; n=[0]
    def new(): n[0]+=1; return f'%t{n[0]}'
    def fl(a):
        k,x=a
        if k=='n':
            t=ty[x]
            if t=='f': return nm[x]
            r=new(); o.append(f'{r} = {"sitofp i64" if t=="i" else "uitofp i1"} {nm[x]} to double'); return r
        v=float.fromhex(x) if k=='f' else float(x)
        import struct
        return '0x'+struct.pack('>d',v).hex().upper()
    def it(a):
        k,x=a
        if k=='n':
            if ty[x]=='i': return nm[x]
            if ty[x]=='b': r=new(); o.append(f'{r} = zext i1 {nm[x]} to i64'); return r
            raise tr.Untraceable('int from float')
        return str(int(x if k!='f' else float.fromhex(x)))
    def bo(a):
        k,x=a
        if k=='n':
            if ty[x]=='b': return nm[x]
            r=new(); o.append(f'{r} = fcmp une double {fl(a)}, 0.0'); return r
        return 'true' if (x if k!='f' else float.fromhex(x)) else 'false'
    def isi(a): return a[0] in'ib' or (a[0]=='n' and ty[a[1]] in'ib')
    gk=0
    live=set(); 
    # dead code elimination
    need=[a[1] for _,a in stores if a[0]=='n']+[g for g,_ in tape.guards]
    while need:
        i=need.pop()
        if i in live: continue
        live.add(i); need+= [a[1] for a in tape.ops[i][1] if isinstance(a,tuple) and a[0]=='n']
    for i,(op,a) in enumerate(tape.ops):
        if i not in live: continue
        if op=='load':
            p=new(); o.append(f'{p} = getelementptr double, double* %w, i64 {a[0]}'); r=new(); o.append(f'{r} = load double, double* {p}'); nm[i]=r; ty[i]='f'
            if a[1]=='b': q=new(); o.append(f'{q} = fcmp une double {r}, 0.0'); nm[i]=q; ty[i]='b'
            elif a[1]=='i': q=new(); o.append(f'{q} = fptosi double {r} to i64'); nm[i]=q; ty[i]='i'
        elif op in('add','sub','mul') :
            if isi(a[0]) and isi(a[1]): x,y=it(a[0]),it(a[1]); r=new(); o.append(f'{r} = {op} i64 {x}, {y}'); ty[i]='i'
            else: x,y=fl(a[0]),fl(a[1]); r=new(); o.append(f'{r} = f{op} double {x}, {y}'); ty[i]='f'
            nm[i]=r
        elif op=='div': x,y=fl(a[0]),fl(a[1]); r=new(); o.append(f'{r} = fdiv double {x}, {y}'); nm[i]=r; ty[i]='f'
        elif op in('lt','le','gt','ge','eq','ne'):
            if isi(a[0]) and isi(a[1]): x,y=it(a[0]),it(a[1]); r=new(); o.append(f'{r} = icmp {dict(lt="slt",le="sle",gt="sgt",ge="sge",eq="eq",ne="ne")[op]} i64 {x}, {y}')
            else: x,y=fl(a[0]),fl(a[1]); r=new(); o.append(f'{r} = fcmp {dict(lt="olt",le="ole",gt="ogt",ge="oge",eq="oeq",ne="une")[op]} double {x}, {y}')
            nm[i]=r; ty[i]='b'
        elif op in('pow','atan2','hypot','copysign'): x,y=fl(a[0]),fl(a[1]); r=new(); o.append(f'{r} = call double @{op}(double {x}, double {y})'); nm[i]=r; ty[i]='f'
        elif op=='neg': x=fl(a[0]); r=new(); o.append(f'{r} = fneg double {x}'); nm[i]=r; ty[i]='f'
        elif op in('sqrt','abs','floor','ceil'): x=fl(a[0]); r=new(); o.append(f'{r} = call double @llvm.{dict(abs="fabs").get(op,op)}.f64(double {x})'); nm[i]=r; ty[i]='f'
        elif op in FT: x=fl(a[0]); r=new(); o.append(f'{r} = call double @{op}(double {x})'); nm[i]=r; ty[i]='f'
        elif op=='float': nm[i]=fl(a[0]); ty[i]='f'
        elif op=='not': x=bo(a[0]); r=new(); o.append(f'{r} = xor i1 {x}, true'); nm[i]=r; ty[i]='b'
        elif op in('and','or'): x,y=bo(a[0]),bo(a[1]); r=new(); o.append(f'{r} = {op} i1 {x}, {y}'); nm[i]=r; ty[i]='b'
        elif op in('isfinite','isnan'):
            x=fl(a[0]); r=new()
            if op=='isnan': o.append(f'{r} = fcmp uno double {x}, {x}')
            else: z=new(); o.append(f'{z} = fsub double {x}, {x}'); o.append(f'{r} = fcmp oeq double {z}, 0.0')
            nm[i]=r; ty[i]='b'
        elif op=='select':
            c=bo(a[0])
            if all(isi(q) and not(q[0]=='b' or (q[0]=='n' and ty[q[1]]=='b')) for q in a[1:]): x,y=it(a[1]),it(a[2]); t='i64'; ty[i]='i'
            elif all(q[0]=='b' or (q[0]=='n' and ty[q[1]]=='b') for q in a[1:]): x,y=bo(a[1]),bo(a[2]); t='i1'; ty[i]='b'
            else: x,y=fl(a[1]),fl(a[2]); t='double'; ty[i]='f'
            r=new(); o.append(f'{r} = select i1 {c}, {t} {x}, {t} {y}'); nm[i]=r
        elif op.startswith('find'):
            x=fl(a[2]); r=new(); o.append(f'{r} = call i64 @{op}(double* inttoptr (i64 {a[0][1]} to double*), i64 {a[1][1]}, double {x})'); nm[i]=r; ty[i]='i'
        elif op=='gather':
            x=it(a[1]); p=new(); o.append(f'{p} = getelementptr double, double* inttoptr (i64 {a[0][1]} to double*), i64 {x}'); r=new(); o.append(f'{r} = load double, double* {p}, !invariant.load !0'); nm[i]=r; ty[i]='f'
        elif op=='mach_fp':
            xs=[fl(q) for q in a]; r=new(); o.append(f'{r} = call double @mach_fp('+', '.join('double '+q for q in xs)+')'); nm[i]=r; ty[i]='f'
        else: raise tr.Untraceable(op)
        while gk<len(tape.gpos) and tape.gpos[gk][0]<=i:
            _,g,out=tape.gpos[gk]; gk+=1
            c=bo(('n',g)); l=f'g{gk}'
            o.append(f'br i1 {c}, label %{l if out else "fail"}, label %{"fail" if out else l}'); o.append(f'{l}:')
    for s,a in stores:
        x=fl(a); p=new(); o.append(f'{p} = getelementptr double, double* %w, i64 {s}'); o.append(f'store double {x}, double* {p}')
    decl='\n'.join(f'declare double @{f}(double) readnone' for f in FT)+'\n'+'\n'.join(f'declare double @{f}(double,double) readnone' for f in('pow','atan2','hypot','copysign'))+'\n'+'\n'.join(f'declare double @llvm.{f}.f64(double)' for f in('sqrt','fabs','floor','ceil'))
    return decl+'\ndeclare i64 @find_left(double*,i64,double) readonly\ndeclare i64 @find_right(double*,i64,double) readonly\ndeclare double @mach_fp(double,double,double,double) readnone\n!0 = !{}\n'+f'define i32 @{name}(double* %w) {{\n'+'\n'.join(o)+'\nret i32 0\n'+('fail:\nret i32 1\n' if tape.gpos else '')+'}\n'
cnt=[0]
def compile_(tape,stores):
    cnt[0]+=1; name=f'fn{cnt[0]}'
    ir=emit(tape,name,None,stores)
    t=time.perf_counter(); m=L.parse_assembly(ir)
    pb=L.create_pass_builder(TM,L.create_pipeline_tuning_options(speed_level=OPT[0])); pb.getModulePassManager().run(m,pb)
    ENG.add_module(m); ENG.finalize_object(); p=ENG.get_function_address(name)
    stats['compile_s']+=time.perf_counter()-t
    return p
OPT=[2]
class Net:
    """Compiled evaluation of one scheduled program (scratch)."""
    def __init__(s,cache,program,mods):
        s.cache=cache; s.prog=program; s.mods=mods; s.slots={}; s.w=np.zeros(400000); s.n=0; s.written=set(); s.ext=[]; s.attr={}; s.attrval={}
        s.unk=list(program.unknowns); s.sync=[]; s.reg={}
        s.ctx=cache.network.__dict__.get('_rate_context')
        from fullflow.System.Components.Sequence import Sequence
        from fullflow.System.Components.Sensor import Sensor
        s.held=(Sequence,Sensor)
        for c in program.components:
            if isinstance(c,s.held): continue
            for st in program.trace.writes.get(id(c),()):
                if isinstance(st,State): s.written.add(id(st))
        s.written|={id(u) for u in s.unk}
        s.comps=[]; s.blocks=[]; s.order=[]
        for b in program.blocks:
            st=len(s.order)
            for c in b.components:
                if isinstance(c,s.held): continue
                s.order.append(len(s.comps)); s.comps.append(('c',c))
            s.blocks.append((st,len(s.order)-st,int(b.cyclic),b))
        s.rows=[]; s.rowslots=[]
        owner=None
        for it in cache.transient_items:
            if it.owner is not owner: owner=it.owner; s.rows.append(('dyn',owner,[]))
            s.rows[-1][2].append(it)
        s.rows+=[('alg',c,None) for c in cache.algebraic_residual_owners]+[('bal',b,None) for b in cache.balance_residual_owners]
        for r in s.rows: s.order.append(len(s.comps)); s.comps.append(('r',r))
        s.blocks.append((len(s.order)-len(s.rows),len(s.rows),0,None))
        s.variants=[[] for _ in s.comps]; s.sig=[None]*len(s.comps)
        s.dtslot=s.alloc('dt',1)
    def alloc(s,key,size):
        if key not in s.slots: s.slots[key]=s.n; s.n+=size
        return s.slots[key]
    def ld(s,slot,kind='f'):
        v=s.w[slot]; v=bool(v) if kind=='b' else int(v) if kind=='i' else float(v)
        return G[0].node('load',(slot,kind),v)
    def lda(s,slot,shape):
        a=np.empty(int(np.prod(shape)),object)
        for j in range(a.size): a[j]=s.ld(slot+j)
        return a.reshape(shape).view(Arr)
    def external(s,key,getter,size=1):
        new=key not in s.slots; sl=s.alloc(key,size)
        if new:
            s.sync.append((sl,size,getter)); s.put(sl,size,getter())
        return sl
    def put(s,sl,size,v):
        if size==1: s.w[sl]=float(np.asarray(v).ravel()[0]) if not isinstance(v,(int,float)) else v
        else: s.w[sl:sl+size]=np.asarray(v,float).ravel()
    def key(s,st): return ('s',id(st))
    def get(s,st):
        cur=s.cur.get(id(st))
        if cur is not None: return cur
        v=st._value
        if v is None: raise UnassignedStateError('unassigned')
        if type(v) is float or isinstance(v,(bool,int,np.floating)):
            b=isinstance(v,(bool,np.bool_)); 
            if id(st) in s.written:
                sl=s.slots.get(s.key(st)); 
                if sl is None: sl=s.alloc(s.key(st),1); s.reg[id(st)]=(st,(),'b' if b else 'f'); s.w[sl]=float(v)
                return s.ld(sl,s.reg[id(st)][2])
            if b: return v
            return s.ld(s.external(s.key(st),lambda st=st:st._value))
        if isinstance(v,np.ndarray):
            if id(st) in s.written:
                sl=s.slots.get(s.key(st))
                if sl is None: sl=s.alloc(s.key(st),v.size); s.reg[id(st)]=(st,v.shape,'f'); s.w[sl:sl+v.size]=v.ravel()
                return s.lda(sl,v.shape)
            if v.size<=16: return s.lda(s.external(s.key(st),lambda st=st:st._value,v.size),v.shape) if v.shape else s.ld(s.external(s.key(st),lambda st=st:st._value))
            return wrap(v)
        return v
    def prev(s,st):
        v=st._previous
        if v is None: raise ValueError('no previous')
        if isinstance(v,np.ndarray): return s.lda(s.external(('p',id(st)),lambda:st._previous,v.size),v.shape)
        return s.ld(s.external(('p',id(st)),lambda:st._previous))
    def rate(s,node):
        c=s.ctx; src=node.source
        if src is c.time: return 1.0
        item=c.direct.get(id(src))
        if item is not None:
            if item.force_steady: return 0.0
            return s.num(s.cache._derivative_value(item))
        if node in c.hold or id(node) in c.hold: raise tr.Untraceable('hold')
        h=c.history.get(id(node)); cur=src.value
        g=lambda:c.history.get(id(node))
        hv=s.lda(s.external(('h',id(node)),g,np.size(h)),np.shape(h)) if isinstance(h,np.ndarray) else s.ld(s.external(('h',id(node)),g))
        return (cur-hv)/s.ld(s.dtslot)
    def num(s,v):
        if is_state_like(v): v=v.value
        if isinstance(v,np.ndarray) and v.shape==(): v=tr.base(v)[()]
        return v
    def trace(s,k):
        kind,c=s.comps[k]; G[0]=t=Tape(); t.gpos=[]; s.cur={}; s.curattr={}; s.k=k
        class GL(list):
            def append(l,x): list.append(l,x); t.gpos.append((len(t.ops)-1,)+x)
        t.guards=GL()
        t0=time.perf_counter(); stores=[]
        with s.hook():
            if kind=='c':
                if isinstance(c,Map): s.map(c)
                else: type(c).evaluate_states(c)
                for sid,(st,v) in s.curst.items(): stores+=s.store(st,v)
                for (cid,n),(co,v) in s.curattr.items(): stores+=s.storeattr(co,n,v)
            else:
                out=[]; rk,o,items=c; dt=s.ld(s.dtslot)
                if rk=='dyn':
                    ds=s.cache._component_transient_derivatives(o)
                    for it in items:
                        d=s.num(s.cache._derivative_value(it,ds))
                        if it.force_steady: out.append(d); continue
                        st=s.num(it.state.value); p=s.prev(it.state); fx=dt*d
                        sc=tr.xmax(tr.xabs(st),tr.xabs(p),tr.xabs(fx),1.0); out.append(((st-p-fx)/sc)/dt)
                elif rk=='alg':
                    for _,r in s.cache._component_balance_equations(o,EM._balance_entries): s.resid(r,out)
                else: s.resid(o._residual,out)
                sl=s.alloc(('row',k),len(out)); s.rowsl=getattr(s,'rowsl',{}); s.rowsl[k]=(sl,len(out))
                stores=[(sl+j,arg(v)) for j,v in enumerate(out)]
        stats['trace_s']+=time.perf_counter()-t0; stats['traces']+=1; stats['nodes']+=len(t.ops)
        p=compile_(t,stores); s.variants[k].append(p); stats['ops'].append((getattr(c,'name',None) or str(c[0])+':'+getattr(c[1],'name',''),len(t.ops),len(t.guards)))
        for sl,a in stores: s.w[sl]=t.vals[a[1]] if a[0]=='n' else (float.fromhex(a[1]) if a[0]=='f' else a[1])
        G[0]=None
    def resid(s,r,out):
        if callable(r) and not is_state_like(r): r=r()
        if r is None: return
        if isinstance(r,(list,tuple)):
            for x in r: s.resid(x,out)
            return
        out.append(s.num(r))
    def store(s,st,v):
        key=s.key(st)
        if isinstance(v,np.ndarray):
            a=tr.base(v); sl=s.alloc(key,a.size); s.reg[id(st)]=(st,a.shape,'f'); return [(sl+j,arg(x)) for j,x in enumerate(a.ravel().tolist())]
        if not isinstance(v,(T,int,float,np.number,np.bool_)): return []
        sl=s.alloc(key,1); s.reg[id(st)]=(st,(),'b' if isinstance(val(v),(bool,np.bool_)) else 'f'); return [(sl,arg(v))]
    def storeattr(s,co,n,v):
        key=('a',id(co),n)
        if isinstance(v,np.ndarray):
            a=tr.base(v)
            if a.dtype!=object: return []
            sl=s.alloc(key,a.size); s.attr[(id(co),n)]=(co,sl,a.shape); return [(sl+j,arg(x)) for j,x in enumerate(a.ravel().tolist())]
        if isinstance(v,(T,float)):
            sl=s.alloc(key,1); s.attr[(id(co),n)]=(co,sl,None); return [(sl,arg(v))]
        return []
    def map(s,c):
        pt=[]
        for n,lo,hi,lg in c._point_metadata:
            v=s.num(c.inputs.value[n].value)
            if not c.extrapolate.value and (v<float(lo) or v>float(hi)): raise ValueError('map range')
            pt.append(tr.un('log',v) if lg else v)
        axes=[np.asarray(c.axis_interpolation_values[n],float) for n in c.input_names]; vals=np.asarray(c._combined_interpolator.values,float)
        cells=[]
        for ax,x in zip(axes,pt):
            i=tr.smin(tr.smax(tr.b2('sub',tr.find(ax,'right',x),1),0),len(ax)-2)
            a0=tr.load_table(ax,i); a1=tr.load_table(ax,tr.b2('add',i,1)); cells.append((i,(x-a0)/(a1-a0)))
        st=[int(np.prod(vals.shape[j+1:])) for j in range(vals.ndim)]
        for q,name in enumerate(c._combined_output_names):
            def rec(d,off):
                if d==len(cells): return tr.load_table(vals,tr.b2('add',off,q))
                i,u=cells[d]; a=rec(d+1,tr.b2('add',off,tr.b2('mul',i,st[d]))); b=rec(d+1,tr.b2('add',off,tr.b2('mul',tr.b2('add',i,1),st[d])))
                return a*(1.0-u)+b*u
            getattr(c,name).value=rec(0,0)
    def hook(s):
        from contextlib import contextmanager
        @contextmanager
        def cm():
            s.curst={}; saved=[]; me=s
            oS,oA=State.__dict__['value'],StateArray.__dict__['value']
            AM=sys.modules['fullflow.System.StateArray']; whole={}
            for a in list(AM.WHOLE_ARRAY_DERIVED):
                for j,(m,e) in enumerate(zip(a._flat_members,a._whole_array_expressions)):
                    if m._expr is e: whole[id(m)]=(a,j)
            def sget(st):
                if st._expr is not None and id(st) in whole:
                    a,j=whole[id(st)]; return tr.base(tr.toarr(a._whole_array_source.value)).ravel()[j]
                if st._expr is not None:
                    ex=st._expr; fv=getattr(getattr(ex,'__code__',None),'co_freevars',())
                    if fv==('func','self'):
                        c=dict(zip(fv,(q.cell_contents for q in ex.__closure__))); nm=c['func'].__name__
                        if nm in tr.F1: return tr.un(nm,me.num(c['self'].value))
                    try: return st._expr()
                    except UnassignedStateError:
                        if st._value is not None: return st._value
                        raise
                return me.get(st)
            def sset(st,v):
                if st._expr is not None: raise AttributeError('derived')
                if isinstance(v,np.ndarray): v=wrap(v)
                elif isinstance(v,int) and not isinstance(v,bool): v=float(v)
                me.cur[id(st)]=v; me.curst[id(st)]=(st,v)
            def aget(a):
                src=a._whole_array_source
                if src is not None and all(m._expr is e for m,e in zip(a._flat_members,a._whole_array_expressions)): return tr.toarr(src.value)
                return tr.mk([sget(m) for m in a._flat_members]).reshape(a.shape).view(Arr)
            def aset(a,v):
                v=tr.base(tr.toarr(v)).ravel().tolist() if np.ndim(v) else [v]*a.size
                for m,x in zip(a._flat_members,v): sset(m,x)
            put=lambda o,n,v:(saved.append((o,n,o.__dict__.get(n,None),n in o.__dict__)),setattr(o,n,v))
            put(State,'value',property(sget,sset)); put(StateArray,'value',property(aget,aset))
            num=lambda st:me.num(st.value); put(State,'_math_value',num); put(State,'numeric_value',property(num))
            put(StateArray,'_math_value',lambda a:a.value)
            put(State,'previous',property(me.prev)); put(StateArray,'previous',property(lambda a:tr.mk([me.prev(m) for m in a._flat_members]).reshape(a.shape).view(Arr)))
            put(rates.RateContext,'rate',lambda c,n:me.rate(n))
            def gatt(o,n):
                v=object.__getattribute__(o,n)
                if n[:2]=='__' or callable(v): return v
                if n=='_transient_dt': return me.ld(me.dtslot)
                a=me.curattr.get((id(o),n))
                if a is not None: return a[1]
                a=me.attr.get((id(o),n))
                if a is not None: return me.ld(a[1]) if a[2] is None else me.lda(a[1],a[2])
                if isinstance(v,np.ndarray): return wrap(v)
                if isinstance(v,tuple) and v and any(isinstance(x,np.ndarray) for x in v): return tuple(wrap(x) if isinstance(x,np.ndarray) else x for x in v)
                return v
            def satt(o,n,v):
                if callable(v) or is_state_like(v): object.__setattr__(o,n,v)
                else: me.curattr[(id(o),n)]=(o,v)
            put(Component,'__getattribute__',gatt); put(Component,'__setattr__',satt)
            from fullflow.System.Components.CompressibleFlow import IsentropicNozzle as N
            put(N,'_mach_from_flow_parameter',staticmethod(lambda FP,g,lo,hi:G[0].node('mach_fp',(arg(FP),arg(g),arg(lo),arg(hi)),rt.mach_fp(*(ctypes.c_double(val(q)) for q in(FP,g,lo,hi))))))
            def upd(q,source):
                if is_state_like(source): source=source.value
                elif callable(source):
                    source=source()
                    if is_state_like(source): source=source.value
                q.current=tr.base(tr.toarr(source))
            put(EM._VectorSource,'update',upd)
            put(type(me.cache),'_validate_derivative',lambda *a:None)
            rn=RM.resolve_numeric; RM.resolve_numeric=me.num
            SM_rn=SM.resolve_numeric; SM.resolve_numeric=me.num
            try:
                with tr.patched(me.mods): yield
            finally:
                RM.resolve_numeric=rn; SM.resolve_numeric=SM_rn
                for o,n,v,h in reversed(saved):
                    if h: setattr(o,n,v)
                    else: delattr(o,n)
        return cm()
    def build(s):
        class P(ctypes.Structure): _fields_=[('nb',ctypes.c_int)]+[(n,ctypes.c_void_p) for n in('blocks','order','nvar','fn','cws','cw')]+[('nunk',ctypes.c_int),('uslot',ctypes.c_void_p),('nrow',ctypes.c_int),('rslot',ctypes.c_void_p),('evals',ctypes.c_long),('cyc',ctypes.c_long)]
        I=lambda a:np.ascontiguousarray(np.array(a if len(a) else [0],dtype=np.int32))
        cw=[];cs=[0]
        for a,b,cy,bl in s.blocks:
            if cy:
                for st in bl.writes:
                    if isinstance(st,State) and st._expr is None and s.key(st) in s.slots:
                        sl=s.slots[s.key(st)]; cw+=range(sl,sl+int(np.prod(s.reg[id(st)][1])) if s.reg[id(st)][1] else sl+1)
            cs.append(len(cw))
        rs=[]
        for k,(kind,c) in enumerate(s.comps):
            if kind=='r': a,n=s.rowsl[k]; rs+=range(a,a+n)
        us=[s.slots[s.key(u)] for u in s.unk]
        s.fn=np.zeros(len(s.comps)*64,dtype=np.uint64); s.nvar=I([0]*len(s.comps))
        s.keep=[I([x for b in s.blocks for x in b[:3]]),I(s.order),I(cs),I(cw),I(us),I(rs)]
        for k in range(len(s.comps)): s.setv(k)
        A=lambda a:a.ctypes.data
        s.p=P(len(s.blocks),A(s.keep[0]),A(s.keep[1]),A(s.nvar),A(s.fn),A(s.keep[2]),A(s.keep[3]),len(us),A(s.keep[4]),len(rs),A(s.keep[5]),0,0)
        s.r=np.zeros(len(rs)); s.nrow=len(rs)
    def setv(s,k):
        v=s.variants[k]; s.nvar[k]=len(v)
        for j,p in enumerate(v): s.fn[k*64+j]=p
    def start(s):
        for u in s.unk: sl=s.alloc(s.key(u),1); s.reg[id(u)]=(u,(),'f'); s.w[sl]=float(u._value)
        # pass 1 discovers slots; variants from it are dropped
        for _ in range(2):
            s.variants=[[] for _ in s.comps]
            for k in s.order: s.trace(k)
        s.build()
    def refresh(s,dt):
        s.w[s.dtslot]=dt
        for sl,n,g in s.sync: s.put(sl,n,g())
    def __call__(s,x):
        x=np.ascontiguousarray(x,dtype=float)
        for _ in range(400):
            e=rt.eval(ctypes.byref(s.p),s.w.ctypes.data_as(ctypes.c_void_p),x.ctypes.data_as(ctypes.c_void_p),s.r.ctypes.data_as(ctypes.c_void_p))
            if e==0: return s.r.copy()
            if e<0: raise RuntimeError('loop did not settle')
            k=e-1
            if len(s.variants[k])>=64: raise RuntimeError(f'too many variants {s.comps[k]}')
            n=s.n; s.trace(k); s.setv(k)
        raise RuntimeError('retrace limit')
    def writeback(s):
        for st,shape,kind in s.reg.values():
            if st._expr is not None: continue
            sl=s.slots[s.key(st)]
            if shape==(): st._value=bool(s.w[sl]) if kind=='b' else float(s.w[sl])
            else: n=int(np.prod(shape)); st._value=s.w[sl:sl+n].reshape(shape).copy()
        for co,sl,shape in s.attr.values(): pass
        for (cid,n),(co,sl,shape) in s.attr.items(): object.__setattr__(co,n,float(s.w[sl]) if shape is None else s.w[sl:sl+int(np.prod(shape))].reshape(shape).copy())
