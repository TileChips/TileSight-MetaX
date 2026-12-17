"""Typed, bounded C integer coordinates; no generated source execution.

All dropped casts are backed by signed32 intermediate bounds. Source C /
uses truncation toward zero; only independently nonnegative numerators are
normalized to floor division. Mathematical/address types stay separate from
retained native SSA types and scalar billing.
"""
import ast,re,math
from dataclasses import dataclass
from .static import UnsupportedSyntax
from ...execution_ir.schema import Expr

@dataclass(frozen=True)
class Coordinate:
 expression:Expr
 minimum:int
 maximum:int
 proof:tuple[str,...]

C=lambda x:Expr('const','i64',value=x)
def typed_coordinate(text,bounds):
 if re.search(r'\((?:uint32_t|uint64_t|unsigned[^)]*)\)',text):raise UnsupportedSyntax('unsigned C coordinate casts need an explicit bitwidth rule')
 text=re.sub(r'\(bool\)\s*([01])(?![0-9])',lambda m:'True'if m[1]=='1'else'False',text)
 if '(bool)'in text:raise UnsupportedSyntax('nonliteral C bool cast needs explicit conversion')
 text=re.sub(r'\((?:int|int32_t|int64_t)\)','',text).replace('threadIdx.x','tx').replace('blockIdx.x','bx').replace('blockIdx.y','by').replace('blockIdx.z','bz').replace('&&',' and ').replace('||',' or ')
 text=re.sub(r'!(?!=)',' not ',text).replace('true','True').replace('false','False');proof=[]
 def node(op,dt,*args):return Expr(op,dt,tuple(args))
 def integer(v):return v if v.expression.dtype=='i64'else Coordinate(node('cast','i64',v.expression),v.minimum,v.maximum,v.proof)
 def boolean(v):return v if v.expression.dtype=='bool'else Coordinate(node('ne','bool',v.expression,C(0)),0,1,v.proof)
 def result(expr,lo,hi):
  if lo<-(1<<31)or hi>=(1<<31):raise UnsupportedSyntax('C coordinate intermediate lacks signed32 nonoverflow proof')
  return Coordinate(expr,int(lo),int(hi),())
 def binary(op,a,b):
  a,b=integer(a),integer(b);x,y=a.expression,b.expression;lo,hi=a.minimum,a.maximum;bl,bh=b.minimum,b.maximum
  if op=='add':return result(node(op,'i64',x,y),lo+bl,hi+bh)
  if op=='sub':return result(node(op,'i64',x,y),lo-bh,hi-bl)
  if op=='mul':vals=[v*w for v in (lo,hi)for w in(bl,bh)];return result(node(op,'i64',x,y),min(vals),max(vals))
  if op in {'floordiv','mod'}:
   if bl!=bh or bl<=0:raise UnsupportedSyntax('C coordinate needs a positive constant divisor')
   if lo>=0:
    div=node('floordiv','i64',x,y);proof.append('nonnegative signed division '+str((lo,hi,bl)))
   else:
    div=node('select','i64',node('ge','bool',x,C(0)),node('floordiv','i64',x,y),node('neg','i64',node('floordiv','i64',node('neg','i64',x),y)))
   trunc=lambda v:(abs(v)//bl)*(-1 if v<0 else 1)
   return result(div,trunc(lo),trunc(hi))if op=='floordiv'else result(node('sub','i64',x,node('mul','i64',div,y)),0 if lo>=0 else-bl+1,bl-1)
  if op=='bit_and':
   if bl!=bh or bl<0:raise UnsupportedSyntax('C coordinate needs a constant nonnegative mask')
   return result(node(op,'i64',x,y),0,bl)
  if op in {'shift_right','shift_left'}:
   if bl!=bh or bl<0 or bl>=32:raise UnsupportedSyntax('C coordinate shift bound')
   return result(node(op,'i64',x,y),lo>>bl,hi>>bl)if op=='shift_right'else result(node(op,'i64',x,y),lo<<bl,hi<<bl)
  raise UnsupportedSyntax('unregistered bounded C coordinate operation '+op)
 def walk(n):
  if isinstance(n,ast.Constant)and type(n.value)in {int,bool}:return result(Expr('const','bool'if type(n.value)is bool else'i64',value=n.value),int(n.value),int(n.value))
  if isinstance(n,ast.Name)and n.id in bounds:
   lo,hi=bounds[n.id];return result(Expr('symbol','i64',symbol=n.id),lo,hi)
  if isinstance(n,ast.UnaryOp):
   a=walk(n.operand)
   if isinstance(n.op,ast.USub):return binary('sub',result(C(0),0,0),a)
   if isinstance(n.op,ast.UAdd):return integer(a)
   if isinstance(n.op,ast.Not):return result(node('not','bool',boolean(a).expression),0,1)
  if isinstance(n,ast.BinOp):
   a,b=walk(n.left),walk(n.right)
   if isinstance(n.op,(ast.BitAnd,ast.BitOr))and(a.expression.dtype=='bool'or b.expression.dtype=='bool'):
    # Actual generated bool & bool/0/1. Other integer operands are not
    # silently interpreted as logical truth values.
    for v in(a,b):
     if v.expression.dtype!='bool'and(v.minimum!=v.maximum or v.minimum not in(0,1)):raise UnsupportedSyntax('mixed C boolean/integer bit operation outside0/1 domain')
    return result(node('and'if isinstance(n.op,ast.BitAnd)else'or','bool',boolean(a).expression,boolean(b).expression),0,1)
   ops={ast.Add:'add',ast.Sub:'sub',ast.Mult:'mul',ast.Div:'floordiv',ast.Mod:'mod',ast.BitAnd:'bit_and',ast.RShift:'shift_right',ast.LShift:'shift_left'}
   if type(n.op)in ops:return binary(ops[type(n.op)],a,b)
  if isinstance(n,ast.BoolOp):
   vals=[boolean(walk(v)).expression for v in n.values];out=vals[0]
   for v in vals[1:]:out=node('and'if isinstance(n.op,ast.And)else'or','bool',out,v)
   return result(out,0,1)
  if isinstance(n,ast.Compare)and len(n.ops)==1:
   a,b=integer(walk(n.left)),integer(walk(n.comparators[0]));ops={ast.Eq:'eq',ast.NotEq:'ne',ast.Lt:'lt',ast.LtE:'le',ast.Gt:'gt',ast.GtE:'ge'}
   if type(n.ops[0])in ops:return result(node(ops[type(n.ops[0])],'bool',a.expression,b.expression),0,1)
  raise UnsupportedSyntax('unsupported bounded C coordinate '+ast.unparse(n))
 out=walk(ast.parse(text.strip(),mode='eval').body);return Coordinate(out.expression,out.minimum,out.maximum,tuple(dict.fromkeys(proof))+('all parsed intermediate values fit signed32; cast removal preserves these declared finite coordinate domains',))

def stride_components(expression,stride):
 """Proved integer polynomial split offset=row*stride+column.

 Only constant coefficient distributivity is used, not value fitting. A
 downstream domain audit must prove the resulting row/column tile coverage.
 """
 if type(stride)is not int or stride<=0:raise ValueError('positive row stride required')
 terms=[]
 def collect(x,mult=1):
  if x.op=='add':collect(x.args[0],mult);collect(x.args[1],mult)
  elif x.op=='sub':collect(x.args[0],mult);collect(x.args[1],-mult)
  elif x.op=='mul'and any(a.op=='const'for a in x.args):
   const=next(a for a in x.args if a.op=='const');other=x.args[1]if x.args[0]is const else x.args[0];collect(other,mult*const.value)
  elif x.op=='const':terms.append((mult*x.value,C(1)))
  else:terms.append((mult,x))
 collect(expression)
 def sum_terms(values):
  out=C(0)
  for k,x in values:
   if k:out=Expr('add','i64',(out,Expr('mul','i64',(C(k),x))))
  return out
 return(sum_terms([(k//stride,x)for k,x in terms if k%stride==0]),sum_terms([(k,x)for k,x in terms if k%stride!=0]))
