"""Bounded scalar AST interpreter for frozen TIR. Does not import/execute TIR."""
import ast,itertools,math,operator
import numpy as np
from .common import *
from .review import quant
class Limit(Exception):pass
class Unsupported(Exception):pass
class Buffer:
 def __init__(self,shape,dtype,global_=False):self.shape=tuple(shape);self.dtype=dtype;self.global_=global_;self.values={}
 def key(self,key):return tuple(int(x) for x in key) if isinstance(key,(tuple,list)) else (int(key),)
 def get(self,key):
  key=self.key(key)
  if any(i<0 or i>=d for i,d in zip(key,self.shape)):raise IndexError((key,self.shape))
  if key in self.values:return self.values[key]
  if not self.global_:raise Unsupported('read uninitialized local '+str(key))
  index=0
  for i,d in zip(key,self.shape):index=index*d+i
  return quant(.5+((index*17+13)%101)/202,self.dtype)[()]
 def put(self,key,v):self.values[self.key(key)]=quant(v,self.dtype)[()]
class Machine:
 def __init__(self,limit=200000,serial_prefix=None):self.env={};self.steps=0;self.limit=limit;self.outputs=set();self.skip=[];self.serial_prefix=serial_prefix
 def tick(self):
  self.steps+=1
  if self.steps>self.limit:raise Limit('bounded CPU AST action budget '+str(self.limit))
 def ev(self,n):
  if isinstance(n,ast.Constant):return n.value
  if isinstance(n,ast.Name):
   if n.id in self.env:return self.env[n.id]
   raise Unsupported('unbound '+n.id)
  if isinstance(n,(ast.Tuple,ast.List)):return tuple(self.ev(x) for x in n.elts)
  if isinstance(n,ast.Subscript):return self.ev(n.value).get(self.ev(n.slice))
  if isinstance(n,ast.UnaryOp):return {ast.USub:operator.neg,ast.UAdd:operator.pos,ast.Not:operator.not_,ast.Invert:operator.invert}[type(n.op)](self.ev(n.operand))
  if isinstance(n,ast.BinOp):return {ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,ast.Div:operator.truediv,ast.FloorDiv:operator.floordiv,ast.Mod:operator.mod,ast.Pow:operator.pow,ast.BitAnd:operator.and_,ast.BitOr:operator.or_,ast.LShift:operator.lshift,ast.RShift:operator.rshift}[type(n.op)](self.ev(n.left),self.ev(n.right))
  if isinstance(n,ast.Compare):
   vals=[self.ev(n.left)]+[self.ev(x) for x in n.comparators];return all({ast.Gt:operator.gt,ast.Lt:operator.lt,ast.GtE:operator.ge,ast.LtE:operator.le,ast.Eq:operator.eq,ast.NotEq:operator.ne}[type(c)](vals[i],vals[i+1]) for i,c in enumerate(n.ops))
  if isinstance(n,ast.BoolOp):return all(self.ev(x) for x in n.values) if isinstance(n.op,ast.And) else any(self.ev(x) for x in n.values)
  if isinstance(n,ast.Call):
   f=fn(n.func)
   if f=='if_then_else':return self.ev(n.args[1] if self.ev(n.args[0]) else n.args[2])
   if f=='Cast':return quant(self.ev(n.args[1]),dt(literal(n.args[0])))[()]
   if f in ('float16','bfloat16','float32','float64','int8','uint8','int32','int64','bool'):return quant(self.ev(n.args[0]),dt(f))[()]
   if f in ('infinity','inf'):return float('inf')
   if f=='reinterpret':raise Unsupported('reinterpret needs bit-accurate specialized interpreter')
   args=[self.ev(x) for x in n.args]
   funcs={'min':min,'max':max,'sqrt':np.sqrt,'rsqrt':lambda x:1/np.sqrt(x),'exp':np.exp,'exp2':np.exp2,'log':np.log,'log2':np.log2,'__log':np.log,'abs':abs,'fabs':abs,'isnan':np.isnan,'bitwise_and':operator.and_,'bitwise_or':operator.or_,'bitwise_xor':operator.xor,'shift_left':operator.lshift,'shift_right':operator.rshift,'ceildiv':lambda x,y:(x+y-1)//y,'tanh':np.tanh,'sigmoid':lambda x:1/(1+np.exp(-x))}
   if f not in funcs:raise Unsupported('call '+f)
   return funcs[f](*args)
  raise Unsupported('AST '+type(n).__name__)
 def region(self,n):
  if not(isinstance(n,ast.Call) and fn(n.func)=='region'):raise Unsupported('nonregion')
  sub=n.args[0];buf=self.ev(sub.value);start=self.ev(sub.slice);start=start if isinstance(start,tuple) else (start,);shape=[int(self.ev(x)) for x in n.args[2:]];return buf,tuple(int(x) for x in start),tuple(shape)
 def assign(self,t,v):
  if isinstance(t,ast.Name):self.env[t.id]=v
  elif isinstance(t,ast.Subscript):
   b=self.ev(t.value);b.put(self.ev(t.slice),v)
   if b.global_:self.outputs.add(fn(t.value))
  else:raise Unsupported('assignment target')
 def body(self,stmts):
  for n in stmts:
   self.tick()
   if isinstance(n,(ast.Assign,ast.AnnAssign)):
    t=n.targets[0] if isinstance(n,ast.Assign) else n.target;v=n.value
    if isinstance(v,ast.Call) and fn(v.func) in ('match_buffer','sblock_alloc_buffer','alloc_buffer'):
     f=fn(v.func);match=f=='match_buffer';shape=literal(v.args[1 if match else 0]);dtype=literal(v.args[2 if match else 1]) if len(v.args)>(2 if match else 1) else 'float32';self.env[expr(t)]=Buffer(shape,dt(dtype),match);continue
    if isinstance(v,ast.Call) and fn(v.func) in ('handle','Buffer'):raise Unsupported('pointer/data alias requires implementation adapter')
    self.assign(t,self.ev(v))
   elif isinstance(n,ast.AugAssign):self.assign(n.target,{ast.Add:operator.add,ast.Mult:operator.mul}[type(n.op)](self.ev(n.target),self.ev(n.value)))
   elif isinstance(n,ast.For):
    f=fn(n.iter.func)
    if f=='thread_binding':
     self.env[expr(n.target)]=0;self.body(n.body)
    elif f=='grid':
     for vals in itertools.product(*[range(int(self.ev(a))) for a in n.iter.args]):
      for t,v in zip(n.target.elts,vals):self.env[expr(t)]=v
      self.body(n.body)
    else:
     aa=[int(self.ev(a)) for a in n.iter.args];it=range(*aa) if f in ('parallel','range','serial','unroll','vectorized') else None
     if it is None:raise Unsupported('loop '+f)
     if self.serial_prefix and expr(n.target)=='tile_idx':it=it[:self.serial_prefix]
     for i in it:self.env[expr(n.target)]=i;self.body(n.body)
   elif isinstance(n,ast.If):self.body(n.body if self.ev(n.test) else n.orelse)
   elif isinstance(n,ast.With):self.body(n.body)
   elif isinstance(n,ast.Expr) and isinstance(n.value,ast.Call):
    c=n.value;f=fn(c.func)
    if f in ('reads','writes','sblock_attr','attr','evaluate'):continue
    if f=='fill':
     b,st,sh=self.region(c.args[0]);v=self.ev(c.args[1])
     for idx in itertools.product(*[range(d) for d in sh]):self.tick();b.put(tuple(a+x for a,x in zip(st,idx)),v)
    elif f=='copy':
     a,st,sh=self.region(c.args[0]);b,ds,dh=self.region(c.args[1]);assert sh==dh
     for idx in itertools.product(*[range(d) for d in sh]):
      self.tick();src=tuple(a0+i for a0,i in zip(st,idx));dst=tuple(b0+i for b0,i in zip(ds,idx))
      if any(x>=d for x,d in zip(src,a.shape)) or any(x>=d for x,d in zip(dst,b.shape)):continue
      b.put(dst,a.get(src))
     if b.global_:self.outputs.add(next(k for k,v in self.env.items() if v is b))
    elif f=='reduce':
     a,st,sh=self.region(c.args[0]);b,ds,dh=self.region(c.args[1]);axis=int(self.ev(c.args[3]));kind=literal(c.args[2]);other=sh[:axis]+sh[axis+1:]
     for idx in itertools.product(*[range(d) for d in other]):
      vals=[]
      for j in range(sh[axis]):self.tick();full=idx[:axis]+(j,)+idx[axis:];vals.append(a.get(tuple(x+y for x,y in zip(st,full))))
      op={'sum':lambda x,y:x+y,'max':max,'min':min,'abssum':lambda x,y:abs(x)+abs(y)}.get(kind)
      if op is None:raise Unsupported('reduce '+str(kind))
      import functools
      result=functools.reduce(op,vals);dest=idx if len(dh)==len(other) else idx[:axis]+(0,)+idx[axis:];b.put(tuple(x+y for x,y in zip(ds,dest)),result)
    else:raise Unsupported('activity '+f)
   elif isinstance(n,ast.Pass):pass
   else:raise Unsupported('statement '+type(n).__name__)

def probe(base,g):
 tree=ast.parse((base/'evidence/compilation/jit_00/tir.py').read_text());m=Machine();func=next(n for n in tree.body if isinstance(n,ast.FunctionDef))
 try:
  with np.errstate(all='ignore'):m.body(func.body)
  return {'status':'PASS_bounded_TIR_interpretation','actions':m.steps,'CTA':'logical block coordinates 0, thread_binding interpreted as mapping once','outputs':{k:{'shape':list(m.env[k].shape),'written_values':len(m.env[k].values),'first_values':[float(x) for x in list(m.env[k].values.values())[:4] if np.isfinite(x)]} for k in sorted(m.outputs)},'scope':'source graph execution only; not Program execution, independent high-level reference, device intrinsic or actual thread scheduling proof'}
 except (Unsupported,Limit) as e:return {'status':'UNVERIFIED_bounded_interpreter_limit','reason':str(e),'actions':m.steps,'scope':'CPU interpreter capability, NOT TS model gap'}
