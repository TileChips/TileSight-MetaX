"""Closed, read-only value semantics for independent compiled-value auditing.

Not a device emulator: no archived code is imported, evaluated by Python, or
compiled. Undefined/uninitialized/unsupported values fail closed. All addresses
are byte-addressed distinct roots. FP32 helpers denote their documented ideal
math contract; final ISA approximation/FTZ is outside this bounded check.
"""
from dataclasses import dataclass
import math,struct,re
from .cpu_memory_audit import quantize

CT={'half_t':'half','bfloat16_t':'bf16','float':'float','int':'i32','int32_t':'i32','int64_t':'i64','uint':'i32','unsigned int':'i32','signed char':'i8','unsigned char':'i8','uchar':'i8','bool':'i1','half2':'<2 x half>','maca_bfloat162':'<2 x bf16>','__maca_bfloat162':'<2 x bf16>'}
CT.update({base+str(n):f'<{n} x {dt}>' for base,dt in [('float','float'),('uint','i32')] for n in (1,2,3,4)})

def parts(t):
    m=re.fullmatch(r'<(\d+) x (.+)>',t)
    return (int(m[1]),m[2]) if m else (1,t)
def size(t):
    n,t=parts(t)
    if t in ('half','bf16'):return n*2
    if t=='float':return n*4
    if t=='double':return n*8
    if re.fullmatch(r'i\d+',t):return n*max(1,(int(t[1:])+7)//8)
    raise ValueError('unknown value type '+t)
def cast(x,t):
    if isinstance(x,V):x=x.data
    n,base=parts(t)
    if t.startswith('<'):
        if not isinstance(x,tuple) or len(x)!=n:raise ValueError('vector cast width')
        return V(t,tuple(cast(a,base).data for a in x))
    if isinstance(x,tuple):
        if len(x)!=1:raise ValueError('scalar cast from vector')
        x=x[0]
    if base in ('half','bf16','float','double'):return V(t,quantize(x,{'half':'fp16','bf16':'bf16','float':'fp32','double':'fp64'}[base]))
    if base.startswith('i'):
        bits=int(base[1:]);return V(t,int(x)&((1<<bits)-1))
    raise ValueError('unregistered numerical cast '+t)
def signed(v):
    n,t=parts(v.type)
    if n!=1 or not t.startswith('i'):raise ValueError('signed scalar expected')
    bits=int(t[1:]);return v.data-(1<<bits) if v.data&(1<<(bits-1)) else v.data

def pack(v):
    n,t=parts(v.type)
    if v.type.startswith('<'):return b''.join(pack(V(t,x)) for x in v.data)
    if t in ('half','float','double'):return struct.pack({'half':'<e','float':'<f','double':'<d'}[t],v.data)
    if t=='bf16':return struct.pack('<f',quantize(v.data,'bf16'))[2:]
    if t.startswith('i'):return (int(v.data)&((1<<int(t[1:]))-1)).to_bytes(size(t),'little')
    raise ValueError('cannot pack '+t)
def unpack(raw,t):
    n,b=parts(t)
    if t.startswith('<'):return V(t,tuple(unpack(raw[i*size(b):(i+1)*size(b)],b).data for i in range(n)))
    if b in ('half','float','double'):return V(t,struct.unpack({'half':'<e','float':'<f','double':'<d'}[b],raw)[0])
    if b=='bf16':return V(t,struct.unpack('<f',b'\0\0'+raw)[0])
    return V(t,int.from_bytes(raw,'little')&((1<<int(b[1:]))-1))
def bitcast(v,t):
    if size(v.type)!=size(t):raise ValueError('bitcast byte width')
    return unpack(pack(v),t)
@dataclass(frozen=True)
class V:
    type:str
    data:object
@dataclass(frozen=True)
class Ptr:
    root:str
    offset:int
    element:str

class Bytes:
    def __init__(self):self.roots={};self.writes=[]
    def alloc(self,root,length):
        if root in self.roots:raise ValueError('duplicate allocation '+root)
        self.roots[root]=[None]*length
    def store(self,p,v):
        raw=pack(v);cells=self.roots[p.root]
        if p.offset<0 or p.offset+len(raw)>len(cells):raise ValueError('out-of-bounds store '+str(p))
        cells[p.offset:p.offset+len(raw)]=raw;self.writes.append((p.root,p.offset,len(raw)))
    def load(self,p,t=None):
        t=t or p.element;raw=self.roots[p.root][p.offset:p.offset+size(t)]
        if p.offset<0 or len(raw)!=size(t) or None in raw:raise ValueError('undefined/out-of-bounds read '+str(p))
        return unpack(bytes(raw),t)


def lane_op(fn,args,t):
    n,base=parts(t)
    if t.startswith('<'):
        return V(t,tuple(lane_op(fn,[V(parts(a.type)[1],a.data[i]) if a.type.startswith('<') else a for a in args],base).data for i in range(n)))
    return cast(fn(*[a.data for a in args]),t)
def safe(fn,*xs):
    try:return fn(*xs)
    except ValueError:return math.nan
    except OverflowError:return math.inf
    except ZeroDivisionError:return math.nan if xs[0]==0 else math.copysign(math.inf,xs[0]*math.copysign(1.,xs[1]) if len(xs)>1 else xs[0])
def fma(a,b,c):
    # Inputs are at most FP32; Python double evaluates their product+sum before
    # one FP32 rounding. This is an ideal FP32 FMA contract, not a host ISA call.
    return a*b+c

def binary(op,a,b,t=None):
    if isinstance(a,Ptr):
        if op not in ('+','-'):raise ValueError('unsupported pointer arithmetic')
        return Ptr(a.root,a.offset+(1 if op=='+' else -1)*signed(b)*size(a.element),a.element)
    t=t or (a.type if a.type==b.type else 'float' if 'float' in (a.type,b.type) else a.type)
    funcs={'+':lambda x,y:x+y,'-':lambda x,y:x-y,'*':lambda x,y:x*y,'/':lambda x,y:safe(lambda p,q:p/q,x,y),'fadd':lambda x,y:x+y,'fsub':lambda x,y:x-y,'fmul':lambda x,y:x*y,'fdiv':lambda x,y:safe(lambda p,q:p/q,x,y),'frem':lambda x,y:safe(math.fmod,x,y),'add':lambda x,y:x+y,'sub':lambda x,y:x-y,'mul':lambda x,y:x*y,'and':lambda x,y:x&y,'or':lambda x,y:x|y,'xor':lambda x,y:x^y,'shl':lambda x,y:x<<y,'lshr':lambda x,y:x>>y,'&':lambda x,y:x&y,'|':lambda x,y:x|y,'^':lambda x,y:x^y,'<<':lambda x,y:x<<y,'>>':lambda x,y:x>>y,'%':lambda x,y:x%y}
    if op=='ashr':
        bits=int(parts(t)[1][1:]);return lane_op(lambda x,y:(x-(1<<bits) if x&(1<<(bits-1)) else x)>>y,[a,b],t)
    if op not in funcs:raise ValueError('unsupported value binary '+op)
    return lane_op(funcs[op],[a,b],t)
def comparison(op,a,b):
    n,t=parts(a.type);out=f'<{n} x i1>' if a.type.startswith('<') else 'i1'
    if op.startswith('s') and t.startswith('i'):
        return cast({'sgt':signed(a)>signed(b),'sge':signed(a)>=signed(b),'slt':signed(a)<signed(b),'sle':signed(a)<=signed(b)}[op],out)
    def cmp(x,y):
        nan=isinstance(x,float) and math.isnan(x) or isinstance(y,float) and math.isnan(y)
        if op=='ord':return not nan
        if op=='uno':return nan
        if op.startswith('o') and nan:return False
        if op.startswith('u') and op not in ('ugt','uge','ult','ule') and nan:return True
        k=op[1:] if len(op)==3 and op[0] in 'ou' else op
        if k in ('gt','ge','lt','le') and nan:return op.startswith('u')
        return {'eq':lambda:x==y,'ne':lambda:x!=y,'gt':lambda:x>y,'ge':lambda:x>=y,'lt':lambda:x<y,'le':lambda:x<=y,'==':lambda:x==y,'!=':lambda:x!=y,'>':lambda:x>y,'>=':lambda:x>=y,'<':lambda:x<y,'<=':lambda:x<=y,'&&':lambda:bool(x) and bool(y),'||':lambda:bool(x) or bool(y)}[k]()
    return lane_op(cmp,[a,b],out)

MATH={'exp':math.exp,'exp2':lambda x:2.**x,'log':lambda a:-math.inf if a==0 else math.log(a),'log2':lambda a:-math.inf if a==0 else math.log2(a),'sqrt':math.sqrt,'rsqrt':lambda x:math.copysign(math.inf,x) if x==0 else 1./math.sqrt(x),'tanh':math.tanh,'sin':math.sin,'cos':math.cos,'erf':math.erf,'floor':lambda x:float(math.floor(x)) if math.isfinite(x) else x,'ceil':lambda x:float(math.ceil(x)) if math.isfinite(x) else x,'rint':lambda x:float(round(x)) if math.isfinite(x) else x,'trunc':lambda x:float(math.trunc(x)) if math.isfinite(x) else x,'fabs':abs,'copysign':math.copysign,'rcp':lambda x:1./x,'fma':fma,'maxnum':lambda x,y:y if math.isnan(x) else x if math.isnan(y) else max(x,y),'minnum':lambda x,y:y if math.isnan(x) else x if math.isnan(y) else min(x,y)}
