"""Conservative CFG reachability for known thread/launch integer coordinates.

No floating/intrinsic value interpreter or memory reads. Unknown conditions
keep both successors; only proved integer-coordinate predicates prune paths.
"""
import re
from .parsers.static import split_args
from .llvm_value_audit import syntax_typed
UNKNOWN=object()
def reach(fn,tx,block_x=0):
 known={};types={};instructions=fn['instructions']
 def typed(s):
  try:return syntax_typed(s)
  except ValueError:return None,s
 def val(s):
  s=s.strip()
  if s.startswith('%'):return known.get(s[1:],UNKNOWN)
  if s in('true','false'):return int(s=='true')
  if re.fullmatch(r'-?\d+',s):return int(s)
  return UNKNOWN
 def width(dt):return int(dt[1:])if dt and re.fullmatch(r'i\d+',dt)else None
 def wrap(v,bits):return v&((1<<bits)-1)if bits else v
 def signed(v,bits):v=wrap(v,bits);return v-(1<<bits)if v&(1<<(bits-1))else v
 def evaluate(i):
  op=i['opcode'];body=i['text'].split(' = ',1)[-1]
  if op=='call':
   if i['callees']==('llvm.mxc.thread.id.x',):return tx,32
   if i['callees']==('llvm.mxc.block.id.x',):return block_x,32
   if i['callees']==('llvm.mxc.block.id.z',):return 0,32
   return UNKNOWN,None
  if op=='phi':
   vals=[val(v)for v in re.findall(r'\[\s*([^,]+),\s*%[\w.$-]+\s*\]',body)];bits=width(i['representation_type']);return(vals[0],bits)if vals and all(v is not UNKNOWN and v==vals[0]for v in vals)else(UNKNOWN,bits)
  if op in('zext','sext','trunc'):
   parts=body[len(op):].strip().split(' to ');dt,v=typed(parts[0]);x=val(v);bits=width(parts[-1]);old=width(dt)
   if x is UNKNOWN or not bits or not old:return UNKNOWN,bits
   return wrap(signed(x,old)if op=='sext'else x,bits),bits
  if op=='select':
   pieces=split_args(body[len(op):].strip());parts=[typed(v)for v in pieces]
   if len(parts)!=3:return UNKNOWN,None
   cond=val(parts[0][1]);a,b=(val(v[1])for v in parts[1:]);return(a if cond else b,width(parts[1][0]))if cond is not UNKNOWN else((a,width(parts[1][0]))if a is not UNKNOWN and a==b else(UNKNOWN,width(parts[1][0])))
  if op=='icmp':
   rest=body[5:].strip();predicate,rest=rest.split(None,1);parts=split_args(rest)
   if len(parts)!=2:return UNKNOWN,1
   dt,v=typed(parts[0]);a,b=val(v),val(parts[1]);bits=width(dt)
   if a is UNKNOWN or b is UNKNOWN or not bits:return UNKNOWN,1
   a,b=(signed(a,bits),signed(b,bits))if predicate.startswith('s')else(wrap(a,bits),wrap(b,bits));ops={'eq':lambda:a==b,'ne':lambda:a!=b,'slt':lambda:a<b,'sle':lambda:a<=b,'sgt':lambda:a>b,'sge':lambda:a>=b,'ult':lambda:a<b,'ule':lambda:a<=b,'ugt':lambda:a>b,'uge':lambda:a>=b};return(int(ops[predicate]()),1)if predicate in ops else(UNKNOWN,1)
  if op in('add','sub','mul','and','or','xor','shl','lshr','ashr','udiv','urem','sdiv','srem'):
   rest=re.sub(r'^(?:(?:nuw|nsw|exact|disjoint)\s+)*','',body[len(op):].strip());parts=split_args(rest)
   if len(parts)!=2:return UNKNOWN,None
   dt,v=typed(parts[0]);a,b=val(v),val(parts[1]);bits=width(dt)
   if not bits:return UNKNOWN,None
   if op=='and'and(a==0 or b==0):return 0,bits
   if op=='or'and bits==1 and(a==1 or b==1):return 1,1
   if a is UNKNOWN or b is UNKNOWN:return UNKNOWN,bits
   a,b=wrap(a,bits),wrap(b,bits)
   if op in('shl','lshr','ashr')and b>=bits:return UNKNOWN,bits
   if op in('udiv','urem','sdiv','srem')and b==0:return UNKNOWN,bits
   def truncdiv():
    x,y=signed(a,bits),signed(b,bits);return(abs(x)//abs(y))*(-1 if(x<0)!=(y<0)else 1)
   ops={'add':lambda:a+b,'sub':lambda:a-b,'mul':lambda:a*b,'and':lambda:a&b,'or':lambda:a|b,'xor':lambda:a^b,'shl':lambda:a<<b,'lshr':lambda:a>>b,'ashr':lambda:signed(a,bits)>>b,'udiv':lambda:a//b,'urem':lambda:a%b,'sdiv':truncdiv,'srem':lambda:signed(a,bits)-truncdiv()*signed(b,bits)}
   if op in('add','sub','mul','shl'):
    unsigned={'add':lambda:a+b,'sub':lambda:a-b,'mul':lambda:a*b,'shl':lambda:a<<b}[op]()
    sa,sb=signed(a,bits),signed(b,bits);sv={'add':lambda:sa+sb,'sub':lambda:sa-sb,'mul':lambda:sa*sb,'shl':lambda:sa<<b}[op]()
    if re.search(r'\bnuw\b',body)and not 0<=unsigned<(1<<bits):return UNKNOWN,bits
    if re.search(r'\bnsw\b',body)and not-(1<<(bits-1))<=sv<(1<<(bits-1)):return UNKNOWN,bits
   if op in('sdiv','srem')and signed(a,bits)==-(1<<(bits-1))and signed(b,bits)==-1:return UNKNOWN,bits
   return wrap(ops[op](),bits),bits
  return UNKNOWN,None
 for _ in range(len(instructions)+1):
  changed=False
  for i in instructions:
   if not i['result']or i['result']in known:continue
   v,b=evaluate(i)
   if v is not UNKNOWN:known[i['result']]=v;types[i['result']]=b;changed=True
  if not changed:break
 blocks={b:[]for b in fn['blocks']}
 for i in instructions:blocks[i['block']].append(i)
 reached=set();todo=[fn['blocks'][0]]
 while todo:
  b=todo.pop()
  if b in reached:continue
  reached.add(b)
  for i in blocks[b]:
   if len(i['successors'])==2 and i['opcode']=='br':
    test=val(re.match(r'br\s+i1\s+([^,]+)',i['text'])[1]);todo.extend(i['successors']if test is UNKNOWN else(i['successors'][0 if test else 1],))
   else:todo.extend(i['successors'])
 return reached

def thread_sets(fn,threads=256):
 result={b:[]for b in fn['blocks']}
 for tx in range(threads):
  for block in reach(fn,tx):result[block].append(tx)
 return{b:tuple(v)for b,v in result.items()}
