"""Independent symbolic C/source gather proofs over complete finite domains.

Z3 is an existing CPU audit dependency, never exported Program dependency.
The input query is captured before solving; timeout/unknown is not success.
"""
import hashlib,json,math
from .parsers.static import UnsupportedSyntax
from .parsers.c_coordinates import guarded_lines
from .parsers.c_coordinate_ir import typed_coordinate

def to_symbolic(expr,variables,z3):
 if expr.op=='const':return z3.BoolVal(expr.value)if expr.dtype=='bool'else z3.IntVal(expr.value)
 if expr.op=='symbol':return variables[expr.symbol]
 args=[to_symbolic(a,variables,z3)for a in expr.args]
 if expr.op=='cast':return z3.If(args[0],1,0)if z3.is_bool(args[0])and expr.dtype!='bool'else args[0]
 if expr.op=='add':return args[0]+args[1]
 if expr.op=='sub':return args[0]-args[1]
 if expr.op=='mul':return args[0]*args[1]
 if expr.op=='floordiv':return args[0]/args[1]
 if expr.op=='mod':return args[0]%args[1]
 if expr.op=='select':return z3.If(*args)
 if expr.op=='neg':return-args[0]
 if expr.op=='and':return z3.And(*args)
 if expr.op=='or':return z3.Or(*args)
 if expr.op=='not':return z3.Not(args[0])
 if expr.op=='eq':return args[0]==args[1]
 if expr.op=='ne':return args[0]!=args[1]
 if expr.op=='lt':return args[0]<args[1]
 if expr.op=='le':return args[0]<=args[1]
 if expr.op=='ge':return args[0]>=args[1]
 if expr.op=='gt':return args[0]>args[1]
 if expr.op in('shift_right','shift_left'):
  n=expr.args[1]
  if n.op!='const':raise UnsupportedSyntax('symbolic shift requires literal')
  return args[0]/(1<<n.value)if expr.op=='shift_right'else args[0]*(1<<n.value)
 if expr.op=='bit_and':
  mask=expr.args[1]
  if mask.op!='const'or mask.value<0:raise UnsupportedSyntax('symbolic coordinate mask requires constant')
  if(mask.value&(mask.value+1))==0:return args[0]%(mask.value+1)
  return sum((args[0]/(1<<i)%2)*(1<<i)for i in range(mask.value.bit_length())if(mask.value>>i)&1)
 raise UnsupportedSyntax('unsupported symbolic coordinate '+expr.op)

def checked_geometry_normalization(OS,tile=64):
 # This is a finite residue proof plus exact affine period translation,
 # independent of any C or candidate IR expression. No guessed lemma.
 if len(OS)!=3:return None
 plane=OS[1]*OS[2]
 if plane%tile:raise UnsupportedSyntax('3D normalizer needs complete tile/plane relation')
 period=plane//tile;g=math.gcd(tile,OS[2]);count=0
 for r in range(period):
  for c in range(tile):
   s=r*tile+c
   if s//plane!=0 or(s//OS[2])%OS[1]!=(r*(tile//g)+c//g)//(OS[2]//g):raise ValueError('3D remainder identity failed')
   count+=1
 if period*tile!=plane or plane%OS[2]:raise ValueError('3D affine period translation failed')
 return{'schema':'ts-c500.coordinate-period-proof/1','period':period,'tile':tile,'gcd_width':g,'residue_cases':count,'translation':'B -> B+period increases spatial offset by exactly one full output plane; depth increases1, H/W residues unchanged','bounds':'B nonnegative, per-thread spatial lane0..tile-1','scope':'exact integer quotient/remainder identity, not sampled case data'}

def prove_gathers(data,p,timeout_ms=20000,return_queries=False):
 import z3
 by,t,m,h,ll,r=data;records=p['coordinates']['records'];bounds=p['coordinates']['bounds'];OS=p['output_shape'][2:];KS=p['kernel'];X=p['input_shape'];G=p['groups'];CG=p['group_channels'];Ktot=p['k_total'];normal=checked_geometry_normalization(OS);results=[]
 def prove(constraints,proposition):
  solver=z3.Solver();solver.set(timeout=timeout_ms);solver.add(*constraints,z3.Not(proposition));query=solver.sexpr();status=solver.check();out={'status':str(status),'query_sha256':hashlib.sha256(query.encode()).hexdigest(),'query_bytes':len(query),'z3_version':z3.get_version_string(),'z3_import':z3.__file__}
  if return_queries:out['query']=query
  if status==z3.sat:out['counterexample']=str(solver.model())
  if status==z3.unknown:out['reason_unknown']=solver.reason_unknown()
  return out
 for phase,(it,reads)in enumerate(p['coordinates']['gathers'].items()):
  B,Y,Z,T,U=z3.Ints('physical_bx physical_by physical_bz thread_x gather_group');env={'bx':B,'by':Y,'bz':Z,'tx':T,it:U};constraints=[B>=0,B<p['grid'][0],Y==0,Z>=0,Z<p['grid'][2],T>=0,T<128,U>=0,U<32];q=phase*64+U*2+T/64;sp=B*64+T%64;channel=Z%G*CG+q/math.prod(KS);index=Z/G*X[1]+channel;condition=[q<Ktot,sp<math.prod(OS)];axes=[]
  for d in range(p['rank']):
   out=(sp/math.prod(OS[d+1:]))%OS[d];kernel=(q%math.prod(KS[d:]))/math.prod(KS[d+1:])
   if normal:
    if d==0:out=B/normal['period']
    elif d==1:out=((B%normal['period'])*(64//normal['gcd_width'])+(T%64)/normal['gcd_width'])/(OS[2]//normal['gcd_width'])
   pos=out*p['stride'][d]+kernel*p['dilation'][d]-p['padding'][d];index=index*X[d+2]+pos;condition.extend((pos>=0,pos<X[d+2]));axes.append(pos)
  valid=z3.And(*condition);source_guards=[];facts=[]
  for read in reads:
   guards=[]
   for coordinate,truth in read['guards']:
    pred=to_symbolic(coordinate.expression,env,z3);pred=pred if z3.is_bool(pred)else pred!=0;guards.append(pred if truth else z3.Not(pred))
   guard=z3.And(*guards);source_guards.append(guard);actual=to_symbolic(read['address'].expression,env,z3);facts.append(z3.Implies(guard,actual==index))
  case=prove(constraints,z3.And(z3.Or(*source_guards)==valid,*facts));case['phase']=phase;case['normalization']=normal;case['claim']='all actual spatial/K/thread/group coordinates; C guard union equals source gather condition and every active C read equals source input address';results.append(case)
 return{'status':'pass'if all(v['status']=='unsat'for v in results)else'failed','results':results,'proof_scope':'complete coordinate domains, bounded nonoverflow C integer semantics; no float or hardware ISA proof'}
