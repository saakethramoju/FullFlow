"""Scratch prototype: record component arithmetic into scalar ops, compile with LLVM."""
import math, sys, types, builtins, operator
import numpy as np
from contextlib import contextmanager

class Tape:
    def __init__(s): s.ops=[]; s.memo={}; s.vals=[]; s.guards=[]; s.gset={}; s.reads={}; s.writes={}
    def node(s,op,args,v):
        k=(op,)+args
        i=s.memo.get(k)
        if i is None:
            i=len(s.ops); s.ops.append((op,args)); s.vals.append(v); s.memo[k]=i
        return T(i,v)
G=[None]; TABLES={}; KEEP=[]
def table(a):
    a=np.ascontiguousarray(np.asarray(a),dtype=float)
    k=(a.shape,a.tobytes())
    t=TABLES.get(k)
    if t is None: TABLES[k]=t=a.copy(); KEEP.append(t)
    return t.ctypes.data
def isT(x): return type(x) is T
def arg(x):
    if type(x) is T: return ('n',x.i)
    if isinstance(x,(bool,np.bool_)): return ('b',bool(x))
    if isinstance(x,(int,np.integer)): return ('i',int(x))
    return ('f',float(x).hex())
def val(x): return x.v if type(x) is T else x
class Untraceable(Exception): pass
F2={'add':operator.add,'sub':operator.sub,'mul':operator.mul,'div':operator.truediv,'pow':operator.pow,
    'lt':operator.lt,'le':operator.le,'gt':operator.gt,'ge':operator.ge,'eq':operator.eq,'ne':operator.ne,
    'atan2':math.atan2,'hypot':math.hypot,'copysign':math.copysign,'fmin':min,'fmax':max}
def b2(op,a,b):
    if isinstance(a,np.ndarray) or isinstance(b,np.ndarray): return NotImplemented
    if isinstance(a,(str,type(None),tuple)) or isinstance(b,(str,type(None),tuple)): return NotImplemented
    va,vb=val(a),val(b)
    if type(a) is not T and type(b) is not T: return F2[op](a,b)
    # identities
    if op=='add':
        if type(a) is not T and a==0: return b
        if type(b) is not T and b==0: return a
    elif op=='sub' and type(b) is not T and b==0: return a
    elif op=='mul':
        for p,q in((a,b),(b,a)):
            if type(p) is not T:
                if p==0: return 0.0
                if p==1: return q
    elif op=='div' and type(b) is not T and b==1: return a
    elif op=='pow' and type(b) is not T:
        if b==2: return b2('mul',a,a)
        if b==0.5: return un('sqrt',a)
        if b==3: return b2('mul',b2('mul',a,a),a)
    try: v=F2[op](va,vb)
    except Exception as e: raise
    return G[0].node(op,(arg(a),arg(b)),v)
F1={n:getattr(math,n) for n in'sqrt sin cos tan asin acos atan exp log log10 log1p expm1 sinh cosh tanh floor ceil isfinite isnan'.split()}
F1['neg']=operator.neg; F1['abs']=abs; F1['not']=operator.not_; F1['float']=float
def un(op,a):
    if type(a) is not T: return F1[op](a)
    if op=='float' and isinstance(a.v,float): return a
    return G[0].node(op,(arg(a),),F1[op](a.v))
def sel(c,a,b):
    if type(c) is not T: return a if c else b
    if type(a) is not T and type(b) is not T and a is b: return a
    return G[0].node('select',(arg(c),arg(a),arg(b)),val(a) if c.v else val(b))
def find(axis,side,x):           # searchsorted
    if type(x) is not T: return int(np.searchsorted(np.asarray(axis,float),x,side=side))
    ax=np.asarray(axis,float)
    return G[0].node('find_'+side,(('i',table(ax)),('i',len(ax)),arg(x)),int(np.searchsorted(ax,x.v,side=side)))
def load_table(a,off):           # a: contiguous const float array, off: flat index
    f=np.ascontiguousarray(np.asarray(a,float))
    return G[0].node('gather',(('i',table(f)),arg(off)),float(f.ravel()[val(off)]))
class T:
    __slots__=('i','v')
    def __init__(s,i,v): s.i=i; s.v=v
    def __bool__(s):
        if s.i not in G[0].gset: G[0].gset[s.i]=bool(s.v); G[0].guards.append((s.i,bool(s.v)))
        return bool(s.v)
    def __float__(s): raise Untraceable('float() on a traced value')
    def __index__(s): raise Untraceable('index')
    def __hash__(s): return id(s)
    def __round__(s,*a): raise Untraceable('round')
    is_integer=None
    shape=(); ndim=0; size=1
    def item(s): return s
    def copy(s): return s
    def conjugate(s): return s
    real=property(lambda s:s)
def _mk(op):
    def f(a,b): return b2(op,a,b)
    def r(a,b): return b2(op,b,a)
    return f,r
for d,op in dict(add='add',sub='sub',mul='mul',truediv='div',pow='pow').items():
    f,r=_mk(op); setattr(T,f'__{d}__',f); setattr(T,f'__r{d}__',r)
for d in('lt','le','gt','ge','eq','ne'): setattr(T,f'__{d}__',_mk(d)[0])
T.__neg__=lambda s:un('neg',s); T.__abs__=lambda s:un('abs',s); T.__pos__=lambda s:s
for n in F1:
    if n not in('neg','abs','not','float'): setattr(T,n,(lambda n:lambda s:un(n,s))(n))
def smax(a,b): return sel(b2('gt',b,a),b,a)
def smin(a,b): return sel(b2('lt',b,a),b,a)
def sand(a,b):
    if type(a) is not T: return b if a else a
    if type(b) is not T: return a if b else False
    return G[0].node('and',(arg(a),arg(b)),bool(a.v and b.v))
def sor(a,b):
    if type(a) is not T: return a if a else b
    if type(b) is not T: return True if b else a
    return G[0].node('or',(arg(a),arg(b)),bool(a.v or b.v))
def sign(a): return sel(b2('gt',a,0.0),1.0,sel(b2('lt',a,0.0),-1.0,0.0))

# ---- arrays ----
class Arr(np.ndarray):
    def __getitem__(s,k):
        ks=k if isinstance(k,tuple) else (k,)
        if any(type(x) is T for x in ks):
            b=np.asarray(s)
            if b.dtype==object: raise Untraceable('symbolic index into traced array')
            # leading symbolic ints, then anything
            c=np.ascontiguousarray(b.astype(float)); n=len(ks)
            if not all(isinstance(x,(T,int,np.integer)) for x in ks): raise Untraceable('mixed index')
            stride=[int(np.prod(c.shape[j+1:])) for j in range(c.ndim)]
            off=0
            for x,st in zip(ks,stride):
                if type(x) is not T and x<0: x+=c.shape[ks.index(x)]
                off=b2('add',off,b2('mul',x,st))
            rest=c.shape[n:]
            if not rest: return load_table(c,off)
            out=np.empty(int(np.prod(rest)),object)
            for j in range(out.size): out[j]=load_table(c,b2('add',off,j))
            return out.reshape(rest).view(Arr)
        r=np.ndarray.__getitem__(s,k)
        return r
    def __array_ufunc__(s,uf,method,*inp,out=None,**kw): return ufunc(uf,method,inp,out,kw)
    def __array_function__(s,f,types_,a,k): return func(f,a,k)
    def sum(s,axis=None,**k): return reduce_(lambda a,b:a+b,s,axis,0.0)
    def all(s,axis=None,**k): return reduce_(sand,s,axis,True)
    def any(s,axis=None,**k): return reduce_(sor,s,axis,False)
    def max(s,axis=None,**k): return reduce_(smax,s,axis)
    def min(s,axis=None,**k): return reduce_(smin,s,axis)
    def mean(s,axis=None,**k): return s.sum(axis)/(s.size if axis is None else s.shape[axis])
    def astype(s,d,**k): return s.copy() if s.dtype==object else np.ndarray.astype(s,d,**k)
    def dot(s,o): return func(np.dot,(s,o),{})
def base(x): return x.view(np.ndarray) if isinstance(x,Arr) else x
def wrap(x):
    if isinstance(x,np.ndarray): return x.view(Arr) if not isinstance(x,Arr) else x
    return x
def obj(x): return wrap(np.asarray(base(x),dtype=object))
def has(x):
    if type(x) is T: return True
    if isinstance(x,np.ndarray): return x.dtype==object
    if isinstance(x,(list,tuple)): return any(has(y) for y in x)
    return False
def reduce_(f,a,axis=None,init=None):
    a=base(np.asarray(base(a)))
    if a.dtype!=object:
        pass
    if axis is None:
        it=iter(a.ravel().tolist()); r=next(it) if init is None or a.size else init
        for x in it: r=f(r,x)
        return r
    a=np.moveaxis(a,axis,0); out=np.empty(a.shape[1:],object)
    for j in np.ndindex(out.shape):
        col=a[(slice(None),)+j]; out[j]=reduce_(f,col,None,init)
    return wrap(out)
E2={'add':lambda a,b:a+b,'subtract':lambda a,b:a-b,'multiply':lambda a,b:a*b,'divide':lambda a,b:a/b,'true_divide':lambda a,b:a/b,
 'power':lambda a,b:a**b,'less':lambda a,b:a<b,'less_equal':lambda a,b:a<=b,'greater':lambda a,b:a>b,'greater_equal':lambda a,b:a>=b,
 'equal':lambda a,b:b2('eq',a,b),'not_equal':lambda a,b:b2('ne',a,b),'maximum':smax,'minimum':smin,'arctan2':lambda a,b:b2('atan2',a,b),
 'hypot':lambda a,b:b2('hypot',a,b),'logical_and':sand,'logical_or':sor,'copysign':lambda a,b:b2('copysign',a,b)}
E1={'sqrt':'sqrt','sin':'sin','cos':'cos','tan':'tan','arcsin':'asin','arccos':'acos','arctan':'atan','exp':'exp','log':'log','log10':'log10','tanh':'tanh','isfinite':'isfinite','isnan':'isnan','absolute':'abs','fabs':'abs','negative':'neg'}
def elem(f,*xs):
    xs=[np.asarray(base(x),dtype=object) if not isinstance(x,np.ndarray) else base(x) for x in xs]
    bs=np.broadcast_arrays(*xs); out=np.empty(bs[0].shape,object)
    ls=[b.ravel().tolist() for b in bs]; o=out.ravel() if out.ndim else None
    r=[f(*t) for t in zip(*ls)]
    if out.ndim==0: return r[0]
    out=np.empty(len(r),object); out[:]=r
    return wrap(out.reshape(bs[0].shape))
def ufunc(uf,method,inp,out,kw):
    n=uf.__name__
    if not any(has(x) for x in inp):
        r=getattr(uf,method)(*[base(x) for x in inp],**kw)
        if out is not None: base(out[0])[...]=r; return out[0]
        return wrap(r)
    if method=='__call__':
        if n=='matmul': r=matmul(*inp)
        elif n in E1: r=elem(lambda a:un(E1[n],a),*inp)
        elif n=='sign': r=elem(sign,*inp)
        elif n=='deg2rad' or n=='radians': r=elem(lambda a:a*(math.pi/180),*inp)
        elif n=='rad2deg' or n=='degrees': r=elem(lambda a:a*(180/math.pi),*inp)
        elif n=='square': r=elem(lambda a:a*a,*inp)
        elif n in E2: r=elem(E2[n],*inp)
        else: raise Untraceable('ufunc '+n)
    elif method=='reduce':
        r=reduce_(E2[n],inp[0],kw.get('axis',0))
    elif method=='outer': r=elem(E2[n],np.asarray(base(inp[0]),object)[:,None],np.asarray(base(inp[1]),object)[None,:])
    else: raise Untraceable(f'ufunc {n}.{method}')
    if out is not None:
        o=base(out[0]) if isinstance(out,tuple) else base(out)
        if o.dtype!=object: raise Untraceable('in-place into float array')
        o[...]=base(r); return wrap(o)
    return r
def matmul(a,b):
    a=np.asarray(base(a),object); b=np.asarray(base(b),object)
    if a.ndim==1 and b.ndim==1: return dot1(a,b)
    if a.ndim==2 and b.ndim==1: return wrap(mk([dot1(r,b) for r in a]))
    if a.ndim==1 and b.ndim==2: return wrap(mk([dot1(a,b[:,j]) for j in range(b.shape[1])]))
    o=np.empty((a.shape[0],b.shape[1]),object)
    for i in range(o.shape[0]):
        for j in range(o.shape[1]): o[i,j]=dot1(a[i],b[:,j])
    return wrap(o)
def mk(l):
    o=np.empty(len(l),object); o[:]=l; return o
def dot1(a,b):
    r=0.0
    for x,y in zip(a.tolist(),b.tolist()): r=r+x*y
    return r
def cross(a,b,**k):
    a=np.asarray(base(a),object); b=np.asarray(base(b),object)
    ax,ay,az=a[...,0],a[...,1],a[...,2]; bx,by,bz=b[...,0],b[...,1],b[...,2]
    r=[wrap(np.asarray(ay*bz-az*by,object)),np.asarray(az*bx-ax*bz,object),np.asarray(ax*by-ay*bx,object)]
    return wrap(np.stack([np.asarray(base(x),object) for x in r],axis=-1))
def norm(x,ord=None,axis=None,keepdims=False):
    x=np.asarray(base(x),object); s=reduce_(lambda a,b:a+b,elem(lambda a:a*a,x),axis,0.0)
    return un('sqrt',s) if axis is None else elem(lambda a:un('sqrt',a),s)
def solve(A,b):
    A=np.array(base(A),object); b=np.array(base(b),object); n=len(b)
    A=A.copy(); b=b.copy()
    for c in range(n):
        p=c+int(np.argmax([abs(val(A[r,c])) for r in range(c,n)]))
        if p!=c: A[[c,p]]=A[[p,c]]; b[[c,p]]=b[[p,c]]
        for r in range(c+1,n):
            if type(A[r,c]) is not T and A[r,c]==0: continue
            m=A[r,c]/A[c,c]
            for j in range(c+1,n): A[r,j]=A[r,j]-m*A[c,j]
            b[r]=b[r]-m*b[c]
    x=[None]*n
    for r in range(n-1,-1,-1):
        s=b[r]
        for j in range(r+1,n): s=s-A[r,j]*x[j]
        x[r]=s/A[r,r]
    return wrap(mk(x))
def interp(x,xp,fp,**k):
    xp=np.asarray(base(xp),float); fp=np.asarray(base(fp),float); n=len(xp)
    def one(x):
        i=smin(smax(b2('sub',find(xp,'right',x),1),0),n-2)
        x0=load_table(xp,i) if isT(i) else float(xp[i]); x1=load_table(xp,b2('add',i,1)) if isT(i) else float(xp[i+1])
        y0=load_table(fp,i) if isT(i) else float(fp[i]); y1=load_table(fp,b2('add',i,1)) if isT(i) else float(fp[i+1])
        y=y0+(y1-y0)/(x1-x0)*(x-x0)
        return sel(b2('lt',x,float(xp[0])),float(fp[0]),sel(b2('gt',x,float(xp[-1])),float(fp[-1]),y))
    return elem(one,x)
def toarr(x,dtype=None,**k):
    if dtype is xfloat: dtype=float
    if dtype is xint: dtype=int
    if isinstance(x,Arr): return x.copy() if k.get('copy') else x
    if has(x):
        if type(x) is T: o=np.empty((),object); o[()]=x; return wrap(o)
        if isinstance(x,(list,tuple)):
            return wrap(np.array([base(np.asarray(base(toarr(y)) if isinstance(y,(list,tuple)) else base(y),object)) if not isT(y) else y for y in x],dtype=object))
        return wrap(np.array(x,object))
    return wrap(np.asarray(base(x) if not isinstance(x,(list,tuple)) else x,dtype=dtype))
def nparray(x,dtype=None,copy=True,**k):
    r=toarr(x,dtype)
    return wrap(np.array(base(r),dtype=object)) if r.dtype.kind in'fO' else r.copy()
def equal_all(a,b,**k):
    if a is None or b is None: return False
    if np.shape(a)!=np.shape(b): return False
    return reduce_(sand,elem(lambda p,q:b2('eq',p,q),a,b),None,True)
FN={np.cross:cross,np.linalg.norm:norm,np.linalg.solve:solve,np.interp:interp,
 np.where:lambda c,a,b:elem(sel,c,a,b),np.dot:lambda a,b,out=None:matmul(a,b) if np.ndim(a) and np.ndim(b) else a*b,
 np.outer:lambda a,b,out=None:elem(lambda p,q:p*q,np.asarray(base(a),object).ravel()[:,None],np.asarray(base(b),object).ravel()[None,:]),
 np.sum:lambda a,axis=None,**k:reduce_(lambda p,q:p+q,toarr(a),axis,0.0),np.mean:lambda a,axis=None,**k:toarr(a).mean(axis),
 np.max:lambda a,axis=None,**k:toarr(a).max(axis),np.min:lambda a,axis=None,**k:toarr(a).min(axis),
 np.all:lambda a,axis=None,**k:toarr(a).all(axis),np.any:lambda a,axis=None,**k:toarr(a).any(axis),
 np.trace:lambda a,**k:reduce_(lambda p,q:p+q,mk([base(a)[i,i] for i in range(len(a))]),None,0.0),
 np.clip:lambda x,lo,hi,**k:elem(lambda v:smin(smax(v,lo),hi),x),np.array_equal:equal_all,
 np.searchsorted:lambda a,v,side='left',**k:find(a,side,v) if not np.ndim(v) else elem(lambda q:find(a,side,q),v)}
def func(f,a,k):
    if f in FN and has(list(a)): return FN[f](*a,**k)
    if f in FN and f in(np.searchsorted,): return FN[f](*a,**k)
    def un_(x):
        if isinstance(x,Arr): return base(x)
        if isinstance(x,(list,tuple)): return type(x)(un_(y) for y in x)
        return x
    r=f(*[un_(x) for x in a],**{p:un_(q) for p,q in k.items()})
    if isinstance(r,(list,tuple)): return type(r)(wrap(x) for x in r)
    return wrap(r)
class NP:
    """Stands in for numpy inside traced code."""
    class linalg: pass
    def __getattr__(s,n):
        f=getattr(np,n)
        if isinstance(f,np.ufunc): return UF(f)
        if callable(f) and not isinstance(f,type) and f in FN: return lambda *a,**k:func(f,a,k)
        return f
class UF:
    def __init__(s,f): s.f=f
    def __call__(s,*a,**k):
        out=k.pop('out',None); a=[toarr(x) if isinstance(x,(list,tuple)) else x for x in a]
        return ufunc(s.f,'__call__',a,(out,) if out is not None else None,k)
    def __getattr__(s,m): return lambda *a,**k:ufunc(s.f,m,a,None,k)
NPX=NP()
def _objmaker(f): return lambda *a,**k:wrap(np.asarray(f(*a,**{p:q for p,q in k.items()}),dtype=object)) 
for n in('zeros','ones','empty','full','eye','zeros_like','ones_like'):
    def mkf(n):
        def f(*a,**k):
            a=list(a); k={p:(float if q is xfloat else int if q is xint else q) for p,q in k.items()}; a=[float if q is xfloat else int if q is xint else q for q in a]
            if n.endswith('_like'): a[0]=np.zeros(np.shape(a[0]))
            r=getattr(np,n)(*a,**k); return wrap(r.astype(object)) if r.dtype.kind=='f' else r
        return f
    setattr(NPX,n,mkf(n))
NPX.array=nparray; NPX.asarray=toarr
NPX.r_=type('R',(),{'__getitem__':lambda s,k:wrap(np.concatenate([np.atleast_1d(np.asarray(base(x),object)) if not isT(x) else mk([x]) for x in (k if isinstance(k,tuple) else (k,))]))})()
NPX.linalg=types.SimpleNamespace(norm=norm,solve=lambda A,b:solve(A,b) if has(A) or has(b) else wrap(np.linalg.solve(base(A),base(b))))
NPX.split=lambda a,n,**k:[wrap(x) for x in np.split(base(a),n,**k)]
NPX.block=lambda l:wrap(np.block([[base(x) if isinstance(x,np.ndarray) else x for x in r] for r in l]))
class MATH:
    def __getattr__(s,n):
        f=getattr(math,n)
        if n in F1: return lambda a:un(n,a)
        if n in('atan2','hypot','copysign'): return lambda a,b:b2(n,a,b)
        if n=='pow': return lambda a,b:b2('pow',a,b)
        if n=='degrees': return lambda a:a*(180/math.pi)
        if n=='radians': return lambda a:a*(math.pi/180)
        return f
MATHX=MATH()
def xfloat(x=0.0):
    if type(x) is T: return un('float',x)
    if isinstance(x,np.ndarray) and x.dtype==object and x.size==1: return xfloat(base(x).ravel()[0])
    if isinstance(x,Arr): return float(base(x))
    if hasattr(type(x),'_fullflow_state_like'): return xfloat(x.value)
    return float(x)
def xmax(*a,**k):
    a=a[0] if len(a)==1 else a
    if not has(list(a)): return max(a,**k)
    r=None
    for x in a: r=x if r is None else smax(r,x)
    return r
def xmin(*a,**k):
    a=a[0] if len(a)==1 else a
    if not has(list(a)): return min(a,**k)
    r=None
    for x in a: r=x if r is None else smin(r,x)
    return r
def xabs(x): return un('abs',x) if isT(x) else abs(x)
def xint(x=0,*a):
    if isT(x):
        if isinstance(x.v,int): return x
        raise Untraceable('int()')
    return int(x,*a)
NEW={'float':xfloat,'max':xmax,'min':xmin,'abs':xabs,'int':xint}
@contextmanager
def patched(mods):
    undo=[]
    def put(d,k,v):
        undo.append((d,k,k in d,d.get(k))); d[k]=v
    for m in mods:
        d=m if isinstance(m,dict) else m.__dict__
        for k,v in list(d.items()):
            if v is np: put(d,k,NPX)
            elif v is math: put(d,k,MATHX)
        for k,v in NEW.items():
            if k not in d: put(d,k,v)
    try: yield
    finally:
        for d,k,had,old in reversed(undo):
            if had: d[k]=old
            else: del d[k]
