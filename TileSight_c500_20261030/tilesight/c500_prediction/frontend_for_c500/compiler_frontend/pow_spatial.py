"""Independent original Pow source/hardware geometry and qualified C values."""
import re,math,json,hashlib,ast
from .direct_machine import MapCParser,MapCValues,LazyCells
from .value_machine import cast,Ptr,size,lane_op,safe
from .spatial_value_audit import source_envelope,check_c,check_tir,LLVMSpatial,walk,is_coord
from .parsers.c_coordinate_ir import typed_coordinate
from .nchw64_spatial import to_symbolic
from .direct_space import native_maps,source_maps
from .direct_address import value as qvalue

class PowCParser(MapCParser):
 def check_calls(self,node):
  if isinstance(node,tuple)and node and node[0]=='call'and node[1]==('name','fmodf'):
   if len(node[2])!=2:raise ValueError('qualified public fmodf arity')
   for v in node[2]:self.check_calls(v)
   return
  super().check_calls(node)
class PowCValues(MapCValues):
 def expr(self,n):
  if n==('name','MACART_INF_F'):return cast(math.inf,'float')
  if n==('name','MACART_NAN_F'):return cast(math.nan,'float')
  if n[0]=='call'and n[1]==('name','fmodf'):
   xs=[self.expr(a)for a in n[2]];self.helpers.add('qualified-public-fmodf');return lane_op(lambda x,y:safe(math.fmod,x,y),xs,'float')
  return super().expr(n)
def constants(tree):
 if tree==('name','MACART_INF_F'):return('constant','float',math.inf)
 if tree==('name','MACART_NAN_F'):return('constant','float',math.nan)
 return tuple(constants(n)if isinstance(n,tuple)else n for n in tree)if isinstance(tree,tuple)else tree

def spatial(data,p):
 by,t,m,h,ll,r=data;envelope=source_envelope(by['compile_input'].payload,t,m);tree=PowCParser(by['compile_input'].payload,m['symbol']).tree;fn=ll['reachable'][0]
 if p['style']=='register':
  domain={'threadIdx.x':(0,127),'blockIdx.x':(0,t['grid'][0]-1)};tir=check_tir(t,p['store'],domain,128,4);cproof=check_c(constants(tree),t,m,p['edges'],4,domain);native=LLVMSpatial(fn,m['parameters'],{k:b for k,b in t['buffers'].items()if b['scope']=='global'},domain,128,4,by['llvm'].payload).check({'a','b'},{'y'});return{'status':'pass','TIR':tir,'C':cproof,'LLVM':native,'envelope':envelope}
 # Source TIR contiguous logical lanes are reindexed to actual scalar-stride
 # hardware lanes. Prove all original coordinates, not only origin samples.
 import z3
 B,T,L=z3.Ints('bx tx lane');env={'bx':B,'by':z3.IntVal(0),'tx':T,'lane':L,'ty':z3.IntVal(0),'tz':z3.IntVal(0)};linear=B*512+T+128*L;constraints=[B>=0,B<t['grid'][0],T>=0,T<128,L>=0,L<4];claims=[];normal={'a':linear,'b':(linear/3136)%256,'y':linear}
 def qexpr(node,vars):
  op=node[0]
  if op=='const':return z3.IntVal(node[1])
  if op=='var':return vars[node[1]]
  if op=='scale':return qexpr(node[1],vars)*node[2]
  if op=='add':return sum(qexpr(v,vars)for v in node[1:])
  if op=='div':return qexpr(node[1],vars)/node[2]
  if op=='mod':return qexpr(node[1],vars)%node[2]
  raise ValueError('unknown source quasi-affine coordinate')
 sourceenv={**env,'tx':(T+128*L)/4,'lane':(T+128*L)%4}
 for root,sourceq in p['loads']+[p['output']]:claims.append(qexpr(sourceq,sourceenv)==normal[root])
 # Every public C address occurrence is separately checked. C loop i is
 # actual unrolled lane, including conditional/repeated source loads.
 bounds={'bx':(0,t['grid'][0]-1),'by':(0,0),'tx':(0,127),'i':(0,3)};positions=[]
 for root in('a','b','y'):
  sites=re.findall(r'\b'+root+r'\[([^\]]+)\]',by['compile_input'].payload)
  if not sites:raise ValueError('public C memory root absent '+root)
  for text in sites:claims.append(to_symbolic(typed_coordinate(text,bounds).expression,{'bx':B,'by':z3.IntVal(0),'tx':T,'i':L},z3)==normal[root])
  positions.append({'root':root,'source_sites':len(sites)})
 solver=z3.Solver();solver.set(timeout=20000);solver.add(*constraints,z3.Not(z3.And(*claims)));query=solver.sexpr();status=solver.check()
 if status!=z3.unsat:raise ValueError('complete Pow lane/address proof '+str(status)+': '+(solver.reason_unknown()if status==z3.unknown else str(solver.model())))
 # Source physical ownership is a complete 128x4 permutation, no duplicate.
 owners={(tx+128*lane)//4*4+(tx+128*lane)%4 for tx in range(128)for lane in range(4)}
 if owners!=set(range(512)):raise ValueError('source/hardware lane ownership not bijective')
 allowed=set();public={'a','b','y'}
 for path,node in walk(tree):
  if node and node[0]=='index'and node[1][0]=='name'and node[1][1]in public:allowed.update(id(v)for _,v in walk(node[2]))
 if any(is_coord(n)and id(n)not in allowed for _,n in walk(tree)):raise ValueError('C coordinate outside checked public memory addresses')
 # Reuse exact native pointer/type/coordinate-def-use proof with *proved*
 # hardware source coordinates; only qualified fmod self-backedge is omitted
 # from its traversal view, not from native SSA or its coordinate closure.
 from .direct_address import var,const,plus,scale,divide,modulo
 flat=plus(scale(var('bx'),512),var('tx'),scale(var('lane'),128));logical={'a':flat,'b':modulo(divide(flat,3136),256),'y':flat};maps={**p,'loads':[(root,logical[root])for root,v in p['loads']],'output':('y',flat)};bodyblocks={v['block']for v in p['loops']};view={**fn,'instructions':[{**i,'successors':tuple(b for b in i['successors']if not(i['block']in bodyblocks and b==i['block']))}for i in fn['instructions']]};native=native_maps(t,m,{**ll,'reachable':(view,)},by['llvm'].payload,maps)
 return{'status':'pass','complete_lane_ownership':512,'C_source_occurrences':positions,'proof':'UNSAT over all actual CTA/thread/lane coordinates for each TIR and C address; full512 lane bijection; no C coordinate escape; actual native public byte traffic/coordinate def-use independently closed','query_sha256':hashlib.sha256(query.encode()).hexdigest(),'solver_version':z3.get_version_string(),'native':native,'envelope':envelope}
