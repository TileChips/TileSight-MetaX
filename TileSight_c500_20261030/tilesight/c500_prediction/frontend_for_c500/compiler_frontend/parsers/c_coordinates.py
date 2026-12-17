"""Closed C integer/bool coordinate grammar and lexical branch inventory.

No C/Python source execution. This constructs evaluator closures from a
whitelist AST; division is C truncation toward zero. Scope/operand ranges and
actual physical relationships must be established by each family audit.
"""
import ast,re,operator
from dataclasses import dataclass
from .static import UnsupportedSyntax

def coordinate(text,variables):
 text=re.sub(r'\((?:int|int32_t|int64_t|uint32_t|uint64_t|bool)\)','',text).replace('threadIdx.x','tx').replace('blockIdx.x','bx').replace('blockIdx.y','by').replace('blockIdx.z','bz').replace('&&',' and ').replace('||',' or ')
 text=re.sub(r'!(?!=)', ' not ',text).replace('true','True').replace('false','False')
 def walk(n):
  if isinstance(n,ast.Constant)and type(n.value)in {int,bool}:return lambda env:n.value
  if isinstance(n,ast.Name)and n.id in variables:return lambda env:env[n.id]
  if isinstance(n,ast.UnaryOp):
   a=walk(n.operand);ops={ast.USub:operator.neg,ast.UAdd:operator.pos,ast.Not:operator.not_,ast.Invert:operator.invert}
   if type(n.op)in ops:return lambda env:ops[type(n.op)](a(env))
  if isinstance(n,ast.BinOp):
   a,b=walk(n.left),walk(n.right);ops={ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,ast.Div:lambda a,b:(abs(a)//abs(b))*(-1 if(a<0)!=(b<0)else 1),ast.FloorDiv:operator.floordiv,ast.Mod:lambda a,b:a-((abs(a)//abs(b))*(-1 if(a<0)!=(b<0)else 1))*b,ast.RShift:operator.rshift,ast.LShift:operator.lshift,ast.BitAnd:operator.and_,ast.BitOr:operator.or_,ast.BitXor:operator.xor}
   if type(n.op)in ops:return lambda env:ops[type(n.op)](a(env),b(env))
  if isinstance(n,ast.Compare)and len(n.ops)==1:
   a,b=walk(n.left),walk(n.comparators[0]);ops={ast.Eq:operator.eq,ast.NotEq:operator.ne,ast.Lt:operator.lt,ast.LtE:operator.le,ast.Gt:operator.gt,ast.GtE:operator.ge}
   if type(n.ops[0])in ops:return lambda env:ops[type(n.ops[0])](a(env),b(env))
  if isinstance(n,ast.BoolOp):
   args=[walk(a)for a in n.values];return (lambda env:all(a(env)for a in args))if isinstance(n.op,ast.And)else(lambda env:any(a(env)for a in args))
  raise UnsupportedSyntax('unregistered C coordinate '+ast.unparse(n))
 return walk(ast.parse(text.strip(),mode='eval').body)

@dataclass(frozen=True)
class GuardedLine:
 line:int
 text:str
 guards:tuple[tuple[str,bool],...]
 loops:tuple[tuple[str,int],...]

def guarded_lines(text):
 result=[];stack=[]
 for line,raw in enumerate(text.splitlines(),1):
  clean=re.sub(r'/\*.*?\*/','',raw).strip();closed=[]
  # Generated source puts structural closing braces at line starts.
  while clean.startswith('}'):
   if not stack:raise UnsupportedSyntax('unbalanced generated C region')
   closed.append(stack.pop());clean=clean[1:].lstrip('; ').strip()
  guards=tuple((v[1],v[2])for v in stack if v[0]=='if');loops=tuple((v[1],v[2])for v in stack if v[0]=='for');result.append(GuardedLine(line,raw.strip(),guards,loops))
  if not clean:continue
  if clean.startswith('else'):
   if not closed or closed[-1][0]!='if':raise UnsupportedSyntax('else has no exact generated C if')
   old=closed[-1];stack.append(('if',old[1],not old[2]));continue
  match=re.match(r'if\s*\((.*)\)\s*\{\s*$',clean)
  if match:stack.append(('if',match[1],True));continue
  match=re.match(r'for\s*\(int (\w+) = 0; \1 < (\d+); \+\+\1\)\s*\{\s*$',clean)
  if match:stack.append(('for',match[1],int(match[2])));continue
  if clean.endswith('{'):stack.append(('block','',0))
 if stack:raise UnsupportedSyntax('unclosed generated C region')
 return tuple(result)
