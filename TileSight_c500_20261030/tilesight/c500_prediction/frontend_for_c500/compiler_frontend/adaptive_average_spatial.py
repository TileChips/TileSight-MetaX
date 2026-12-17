"""Full coordinate/loop-domain source-C-LLVM byte-address proof for scalar bins.

Native literal-loop proofs bind phi recurrences to symbolic iteration domains.
Every public load/store is matched to exactly one source bin element/unroll
residue. Spatial coordinates cannot escape the proven address slice to values.
"""
import re,math,json,hashlib,copy
from .direct_address import const,var,plus,scale,divide,modulo,fit,interval,prove_equal,Gap
from .direct_space import NativeQ,equal as prove_equal
from .direct_machine import MapCParser
from .native_loop_domains import prove_loop_domains
from .parsers.static import split_args
from .llvm_value_audit import syntax_typed
from .value_machine import size
from ..execution_ir.schema import NativeFunction,NativeInstruction,SourceRef,Unknown

def native_function(by,ll):
 fn=ll['reachable'][0];ref=lambda i:SourceRef(by['llvm'].id,by['llvm'].receipt.sha256,'llvm',str(i['line']),'compile_00/jit_00');return NativeFunction(fn['symbol'],fn['parameters'],tuple(fn['blocks']),tuple(NativeInstruction(i['id'],i['result'],i['opcode'],i['representation_type'],i['operands'],i['successors'],i['callees'],i['block'],i['text'],ref(i)) for i in fn['instructions']),fn['symbol'])
def geometry(f):
 P=f['P'];H=f['H'];idx=plus(scale(var('bx'),256),var('tx'));plane=divide(idx,P*P);oh=modulo(divide(idx,P),P);ow=modulo(idx,P);start_h=divide(scale(oh,H),P);start_w=divide(scale(ow,H),P);source=plus(scale(plane,H*H),scale(start_h,H),start_w,scale(var('kh'),H),var('kw'));return source,idx

def c_q(n,domain):
 op=n[0]
 if op=='name' and n[1] in ('kh','kw'):return var(n[1])
 if op=='constant' and n[1].startswith('i'):return const(n[2])
 if op=='member' and n[1] in (('name','threadIdx'),('name','blockIdx')):
  key={('threadIdx','x'):'tx',('blockIdx','x'):'bx'}.get((n[1][1],n[2]))
  if key is None:raise Gap('unproved C coordinate axis')
  return var(key)
 if op=='cast' and n[1] in ('i32','i64'):return fit(c_q(n[2],domain),domain,64 if n[1]=='i64' else 32)
 if op!='binary':raise Gap('unproved bin address '+repr(n))
 a,b=c_q(n[2],domain),c_q(n[3],domain)
 if n[1] in ('+','-'):q=plus(a,scale(b,-1 if n[1]=='-' else 1))
 elif n[1]=='*' and b[0]=='const':q=scale(a,b[1])
 elif n[1]=='*' and a[0]=='const':q=scale(b,a[1])
 elif n[1] in ('/','%') and b[0]=='const' and interval(a,domain)[0]>=0:q=(divide if n[1]=='/' else modulo)(a,b[1])
 elif n[1] in ('<<','>>') and b[0]=='const' and interval(a,domain)[0]>=0:q=scale(a,1<<b[1]) if n[1]=='<<' else divide(a,1<<b[1])
 else:raise Gap('unproved C bin arithmetic')
 return fit(q,domain)

_CACHE={}
def check_spatial(by,t,m,ll,f):
 # Same-process, exact actual source and parsed native/config facts only.
 # This cache never reads previous scientific verdicts or timing payloads.
 key=hashlib.sha256(json.dumps({'inputs':{k:by[k].payload for k in ('tir','compile_input','llvm','actual_config','host')},'facts':f,'parsed_native':ll},sort_keys=True,default=str).encode()).hexdigest()
 if key in _CACHE:return copy.deepcopy(_CACHE[key])
 source,out=geometry(f);base={'bx':(0,t['grid'][0]-1),'by':(0,0),'tx':(0,255),'ty':(0,0),'tz':(0,0)};domain={**base,'kh':(0,f['K']-1),'kw':(0,f['K']-1)};ctree=MapCParser(by['compile_input'].payload,m['symbol']).tree;cmem=[];loops=[]
 def walk(n):
  if not isinstance(n,tuple):return
  if n and n[0]=='for':loops.append(n)
  if n and n[0]=='index' and n[1] in (('name','x'),('name','out')):cmem.append(n)
  for v in n:
   if isinstance(v,tuple):walk(v)
 walk(ctree)
 if len(loops)!=2 or {v[1] for v in loops}!={'kh','kw'} or any(v[2]!=('constant','i32',0) or v[3]!=('constant','i32',f['K']) for v in loops):raise Gap('actual C full-bin finite-loop domain differs')
 if len(cmem)!=2 or {v[1][1] for v in cmem}!={'x','out'}:raise Gap('actual C public memory inventory differs')
 for n in cmem:prove_equal(c_q(n[2],domain),source if n[1][1]=='x' else out,domain)
 fn=ll['reachable'][0];native=native_function(by,ll);proof=prove_loop_domains(native)
 if proof.diagnostics or any(isinstance(v,Unknown) for _,v in proof.block_multiplicity_envelope) or len(proof.loops)>1:raise Gap('zero or one proved literal native row induction required '+str(proof.diagnostics))
 loop=proof.loops[0] if proof.loops else None;need_iter=loop.iterations_per_entry if loop else 1;step=loop.step if loop else f['K']
 if not isinstance(need_iter,int) or loop and (loop.initial!=0 or step not in (1,2)) or need_iter*step!=f['K']:raise Gap('native row unroll/induction partition mismatch')
 class BinQ(NativeQ):
  def affine(self,token,seen=()):
   key=token.removeprefix('%')
   # Unsigned Euclidean remainder lowered to a - floor(a/d)*d. Check all
   # operand identities/constants before simplifying; not a sampled bound.
   ins=self.defs.get(key)
   if key not in self.affine_cache and ins and ins['opcode']=='sub':
    fields=split_args(self.body(ins)[4:]);typ,left=self.typed(fields[0]);right=fields[1].strip();mul=self.defs.get(right.removeprefix('%'))
    if mul and mul['opcode']=='mul':
     args=split_args(self.body(mul)[4:]);_,quot=self.typed(args[0]);literal=args[1].strip();div=self.defs.get(quot.removeprefix('%'))
     if literal.isdigit() and int(literal)>0 and div and div['opcode']=='udiv':
      dx=split_args(self.body(div)[5:]);_,base=self.typed(dx[0])
      if base==left and dx[1].strip()==literal:
       a=self.affine(left,seen+(key,))
       if interval(a,self.domain)[0]>=0:self.affine_cache[key]=fit(modulo(a,int(literal)),self.domain,int(typ[1:]),False)
   return super().affine(token,seen)
 d={**base,'nr':(0,need_iter-1)};q=BinQ(fn,m,t,by['llvm'].payload,d)
 if loop:q.affine_cache[loop.induction]=scale(var('nr'),step)
 approved=set();seen=set();records=[]
 def substitute(x,key,v):
  if x[0]=='const':return x
  if x[0]=='var':return v if x[1]==key else x
  if x[0]=='scale':return scale(substitute(x[1],key,v),x[2])
  if x[0]=='add':return plus(*(substitute(z,key,v) for z in x[1:]))
  return (divide if x[0]=='div' else modulo)(substitute(x[1],key,v),x[2])
 for ins in fn['instructions']:
  if ins['opcode'] not in ('load','store'):continue
  args=split_args(q.body(ins)[len(ins['opcode'])+1:]);typ=args[0] if ins['opcode']=='load' else syntax_typed(args[0])[0];_,ptr=syntax_typed(args[1]);address=q.pointer(ptr)
  if address is None or size(typ)!=2:raise Gap('native memory outside scalar public word domain')
  root,offset=address
  if ins['opcode']=='store':
   if root!='out':raise Gap('native writes public input')
   prove_equal(offset,scale(out,2),d);kind=('out',0,0)
  else:
   if root!='x':raise Gap('native reads unproven root')
   hits=[]
   # Origin selects an unroll residue only. Acceptance still requires the
   # complete all-coordinate formal equality below for that selected word.
   from .direct_address import value as qvalue
   origin={k:bounds[0] for k,bounds in d.items()};first=qvalue(offset,origin)
   for row in range(step):
    for col in range(f['K']):
     want=substitute(substitute(source,'kh',plus(scale(var('nr'),step),const(row))),'kw',const(col))
     if qvalue(scale(want,2),origin)!=first:continue
     try:prove_equal(offset,scale(want,2),d)
     except Gap:continue
     hits.append((row,col))
   if len(hits)!=1:raise Gap('native source-bin element absent/ambiguous '+ins['text'])
   kind=('x',*hits[0])
  if kind in seen:raise Gap('duplicate native public access ownership')
  seen.add(kind);approved|=q.slice(ptr);records.append({'native_id':ins['id'],'source_word':kind,'status':'all_coordinates_proved'})
 if seen!={('out',0,0),*(('x',r,k) for r in range(step) for k in range(f['K']))}:raise Gap('native full-bin public word coverage missing')
 taint={i['result']:{'coordinate'} if set(i['callees'])&{'llvm.mxc.block.id.x','llvm.mxc.thread.id.x'} else set() for i in fn['instructions'] if i['result']};changed=True
 while changed:
  changed=False
  for ins in fn['instructions']:
   if ins['result'] and ins['opcode']!='load':
    nxt=taint[ins['result']]|set().union(*(taint.get(v,set()) for v in ins['operands']))
    if nxt!=taint[ins['result']]:taint[ins['result']]=nxt;changed=True
 for ins in fn['instructions']:
  if ins['opcode']=='load':continue
  if ins['opcode']=='store':
   v=syntax_typed(split_args(q.body(ins)[6:])[0])[1].removeprefix('%')
   if taint.get(v):raise Gap('native coordinates flow into stored numerical value')
   continue
  if ins['result'] and taint.get(ins['result']) and ins['result'] not in approved:raise Gap('native coordinate escapes proved address slice '+ins['text'])
  if not ins['result'] and any(taint.get(v) for v in ins['operands']):raise Gap('native coordinates flow into unproved control')
 result={'status':'pass','public_words':records,'native_loop':{'induction':loop.induction if loop else None,'initial':0,'step':step,'iterations':need_iter},'proved_address_SSA':sorted(approved),'block_multiplicity':dict(proof.block_multiplicity_envelope),'scope':'all source/C/native public bytes across full bx/tx/native literal induction domain; source bins and unroll residues partition exactly, coordinates excluded from value/control'}
 _CACHE[key]=copy.deepcopy(result);return result
