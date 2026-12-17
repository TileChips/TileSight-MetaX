"""Opt-in physical copy grammar with explicitly typed scalar indirection.

An identifier/subscript is never guessed to be a loop or private scalar.
Caller registers scalar-buffer identities, while unsupported C syntax fails.
Legacy copy parsers and their default domain remain unchanged.
"""
import ast,re
from .copy_sites import WIDTH
from .static import UnsupportedSyntax
from ...execution_ir.schema import Expr
C=lambda n:Expr('const','i64',value=n)
def integer(text,scalars,variables):
 text=re.sub(r'\((?:int|int32_t|int64_t|uint64_t)\)','',text).replace('threadIdx.x','tx').replace('blockIdx.x','bx').replace('blockIdx.y','by')
 def scalar(name,index):
  if name not in scalars:raise UnsupportedSyntax('unregistered indirect scalar '+name)
  return Expr('cast','i64',(Expr('load',scalars[name],(index,),buffer=name),))
 def walk(n):
  if isinstance(n,ast.Constant) and type(n.value)is int:return C(n.value)
  if isinstance(n,ast.Name):
   if n.id in scalars:return scalar(n.id,C(0))
   if n.id in variables:return Expr('symbol','i64',symbol=n.id)
  if isinstance(n,ast.Subscript) and isinstance(n.value,ast.Name):return scalar(n.value.id,walk(n.slice))
  if isinstance(n,ast.UnaryOp) and isinstance(n.op,ast.USub):return Expr('sub','i64',(C(0),walk(n.operand)))
  ops={ast.Add:'add',ast.Sub:'sub',ast.Mult:'mul',ast.Div:'floordiv',ast.FloorDiv:'floordiv',ast.Mod:'mod',ast.RShift:'shift_right',ast.LShift:'shift_left',ast.BitAnd:'bit_and',ast.BitOr:'bit_or',ast.BitXor:'bit_xor'}
  if isinstance(n,ast.BinOp) and type(n.op)in ops:return Expr(ops[type(n.op)],'i64',(walk(n.left),walk(n.right)))
  raise UnsupportedSyntax('unsupported indirect physical index '+ast.unparse(n))
 return walk(ast.parse(text.strip(),mode='eval').body)
def access(text,scalars,variables):
 match=re.search(r'\*\(('+'|'.join(WIDTH)+r')\*\)\(',text)
 if not match:return None
 start=match.end();end=start;depth=1
 while end<len(text) and depth:
  if text[end]=='(':depth+=1
  elif text[end]==')':depth-=1
  end+=1
 if depth:raise UnsupportedSyntax('unbalanced indirect vector copy')
 expr=re.sub(r'\((?:half_t|bfloat16_t|float|int)\s*\*\)','',text[start:end-1]);node=ast.parse(re.sub(r'\((?:int|int64_t)\)','',expr).replace('threadIdx.x','tx').replace('blockIdx.x','bx').replace('blockIdx.y','by').strip(),mode='eval').body
 if isinstance(node,ast.Name):root=node.id;offset=C(0)
 elif isinstance(node,ast.BinOp) and isinstance(node.op,ast.Add) and isinstance(node.left,ast.Name):root=node.left.id;offset=integer(ast.unparse(node.right),scalars,variables)
 else:raise UnsupportedSyntax('indirect copy root is not a named buffer')
 return {'buffer':root,'offset':offset,'bytes':WIDTH[match[1]],'type':match[1]}
def sites(text,scalars,variables):
 result=[]
 for line,body in enumerate(text.splitlines(),1):
  if '=' not in body:continue
  left,right=body.split('=',1);a,b=access(left,scalars,variables),access(right,scalars,variables)
  if a or b:result.append({'line':line,'left':a,'right':b,'text':body.strip()})
 return tuple(result)
