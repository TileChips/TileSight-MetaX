"""Draft quasi-affine address grammar; no active frontend mutation."""
import ast,math
class Gap(ValueError):pass

def const(n):
    if type(n)!=int:raise Gap('noninteger address constant')
    return ('const',n)
def var(n):return ('var',n)
def scale(q,k):
    if type(k)!=int:raise Gap('nonconstant multiplier')
    if not k:return const(0)
    if k==1:return q
    if q[0]=='const':return const(q[1]*k)
    if q[0]=='scale':return scale(q[1],q[2]*k)
    if q[0]=='add':return plus(*(scale(v,k) for v in q[1:]))
    return ('scale',q,k)
def plus(*values):
    terms={};num=0
    def put(q,k=1):
        nonlocal num
        if q[0]=='const':num+=q[1]*k
        elif q[0]=='scale':put(q[1],k*q[2])
        elif q[0]=='add':
            for v in q[1:]:put(v,k)
        else:terms[q]=terms.get(q,0)+k
    for v in values:put(v)
    while True:
        change=False
        for q,a in list(terms.items()):
            if q[0]=='div' and a:
                other=('mod',q[1],q[2]);b=terms.get(other,0)
                if b and a==q[2]*b:
                    del terms[q];del terms[other];put(q[1],b);change=True;break
        if not change:break
    rows=[scale(q,k) for q,k in sorted(terms.items()) if k]
    if num:rows.append(const(num))
    return rows[0] if len(rows)==1 else ('add',*rows) if rows else const(0)
def divide(q,k):
    if type(k)!=int or k<=0:raise Gap('positive constant divisor required')
    if k==1:return q
    if q[0]=='const':return const(q[1]//k)
    if q[0]=='scale' and q[2]>0:
        if q[2]%k==0:return scale(q[1],q[2]//k)
        if k%q[2]==0:return divide(q[1],k//q[2])
    return ('div',q,k)
def modulo(q,k):
    if type(k)!=int or k<=0:raise Gap('positive constant modulus required')
    if k==1:return const(0)
    if q[0]=='const':return const(q[1]%k)
    if q[0]=='scale' and q[2]>0 and k%q[2]==0:return scale(modulo(q[1],k//q[2]),q[2])
    return ('mod',q,k)
def interval(q,domain):
    op=q[0]
    if op=='const':return (q[1],q[1])
    if op=='var':return domain[q[1]]
    if op=='scale':a,b=interval(q[1],domain);v=(a*q[2],b*q[2]);return min(v),max(v)
    if op=='add':v=[interval(c,domain) for c in q[1:]];return sum(a for a,b in v),sum(b for a,b in v)
    if op=='div':a,b=interval(q[1],domain);return a//q[2],b//q[2]
    if op=='mod':return 0,q[2]-1
    raise Gap('unknown Q node')
def fit(q,domain,bits=32,signed=True):
    a,b=interval(q,domain)
    if a<(-(1<<(bits-1)) if signed else 0) or b>((1<<(bits-1))-1 if signed else (1<<bits)-1):raise Gap('address arithmetic overflow '+str((q,a,b,bits,signed)))
    return q

def names(q):
    if q[0]=='var':return {q[1]}
    if q[0]=='const':return set()
    if q[0]=='add':return set().union(*(names(v) for v in q[1:]))
    return names(q[1])
def value(q,env):
    op=q[0]
    if op=='const':return q[1]
    if op=='var':return env[q[1]]
    if op=='scale':return value(q[1],env)*q[2]
    if op=='add':return sum(value(c,env) for c in q[1:])
    if op=='div':return value(q[1],env)//q[2]
    if op=='mod':return value(q[1],env)%q[2]
    raise Gap('unknown Q')
class PeriodNeeded(Exception):
    def __init__(self,factor):self.factor=factor

def displacement(q,axis,step):
    op=q[0]
    if op=='const':return 0
    if op=='var':return step if q[1]==axis else 0
    if op=='scale':return displacement(q[1],axis,step)*q[2]
    if op=='add':return sum(displacement(v,axis,step) for v in q[1:])
    d=displacement(q[1],axis,step);k=q[2]
    if d%k:raise PeriodNeeded(k//math.gcd(abs(d),k))
    return d//k if op=='div' else 0

def prove_equal(a,b,domain):
    def fixed(q):
        if q[0]=='var' and domain[q[1]][0]==domain[q[1]][1]:return const(domain[q[1]][0])
        if q[0] in ('const','var'):return q
        if q[0]=='scale':return scale(fixed(q[1]),q[2])
        if q[0]=='add':return plus(*(fixed(x) for x in q[1:]))
        return (divide if q[0]=='div' else modulo)(fixed(q[1]),q[2])
    a,b=fixed(a),fixed(b)
    if a==b:return {'status':'pass','proof':'canonical algebraic equality','residues':0}
    used=names(a)|names(b);periods={};deltas={}
    for axis in sorted(used&{'bx','by'}):
        p=1
        while True:
            try:da=displacement(a,axis,p);db=displacement(b,axis,p);break
            except PeriodNeeded as e:p*=e.factor
            if p>1000000:raise Gap('address period beyond declared proof support')
        if da!=db:raise Gap('spatial translation disagreement '+axis+str((da,db)))
        periods[axis]=p;deltas[axis]=da
    from itertools import product
    axes=sorted(used);ranges=[range(domain[k][0],min(domain[k][1]+1,domain[k][0]+periods[k])) if k in periods else range(domain[k][0],domain[k][1]+1) for k in axes];count=math.prod(map(len,ranges))
    if count>2000000:raise Gap('residue proof exceeds supported exact finite domain')
    for coords in product(*ranges):
        env=dict(zip(axes,coords))
        if value(a,env)!=value(b,env):raise Gap('address residue mismatch '+str((env,value(a,env),value(b,env))))
    return {'status':'pass','proof':'exact complete residues plus proved identical integer translations, not sampled corners','periods':periods,'deltas':deltas,'residues':count}

def from_ast(n,domain,env,bindings=None,seen=()):
    bindings=bindings or {}
    def go(x):return from_ast(x,domain,env,bindings,seen)
    if isinstance(n,ast.Name):
        if n.id in bindings:
            if n.id in seen:raise Gap('cyclic source address binding')
            return from_ast(bindings[n.id],domain,env,bindings,seen+(n.id,))
        if n.id not in env:raise Gap('unknown source address symbol '+n.id)
        q=var(env[n.id])
    elif isinstance(n,ast.Constant):q=const(n.value)
    elif isinstance(n,ast.UnaryOp) and isinstance(n.op,(ast.USub,ast.UAdd)):q=scale(go(n.operand),-1 if isinstance(n.op,ast.USub) else 1)
    elif isinstance(n,ast.BinOp):
        a,b=go(n.left),go(n.right)
        if isinstance(n.op,(ast.Add,ast.Sub)):q=plus(a,scale(b,-1 if isinstance(n.op,ast.Sub) else 1))
        elif b[0]=='const' and isinstance(n.op,ast.Mult):q=scale(a,b[1])
        elif a[0]=='const' and isinstance(n.op,ast.Mult):q=scale(b,a[1])
        elif b[0]=='const' and isinstance(n.op,ast.FloorDiv):q=divide(a,b[1])
        elif b[0]=='const' and isinstance(n.op,ast.Mod):q=modulo(a,b[1])
        else:raise Gap('unsupported source address operation')
    else:raise Gap('unsupported source address grammar '+ast.dump(n))
    return fit(q,domain)
