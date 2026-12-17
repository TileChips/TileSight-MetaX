"""Closed integer/boolean expression evaluator for bounded CPU audit arrays."""
import numpy as np
from .parsers.static import UnsupportedSyntax

def evaluate(expr,env,cache):
 if expr in cache:return cache[expr]
 if expr.op=='const':out=expr.value
 elif expr.op=='symbol':out=env[expr.symbol]
 else:
  a=[evaluate(v,env,cache)for v in expr.args];ops={'add':lambda:a[0]+a[1],'sub':lambda:a[0]-a[1],'mul':lambda:a[0]*a[1],'floordiv':lambda:a[0]//a[1],'mod':lambda:a[0]%a[1],'shift_right':lambda:np.right_shift(a[0],a[1]),'shift_left':lambda:np.left_shift(a[0],a[1]),'bit_and':lambda:np.bitwise_and(a[0],a[1]),'bit_or':lambda:np.bitwise_or(a[0],a[1]),'bit_xor':lambda:np.bitwise_xor(a[0],a[1]),'and':lambda:np.logical_and(a[0],a[1]),'or':lambda:np.logical_or(a[0],a[1]),'not':lambda:np.logical_not(a[0]),'eq':lambda:a[0]==a[1],'ne':lambda:a[0]!=a[1],'lt':lambda:a[0]<a[1],'le':lambda:a[0]<=a[1],'gt':lambda:a[0]>a[1],'ge':lambda:a[0]>=a[1],'select':lambda:np.where(a[0],a[1],a[2]),'cast':lambda:np.asarray(a[0],dtype=np.bool_ if expr.dtype=='bool'else np.int64)}
  if expr.op not in ops:raise UnsupportedSyntax('auxiliary integer evaluator unsupported '+expr.op)
  out=ops[expr.op]()
 cache[expr]=out;return out

def integer_callable(expr):
 """Compile our pure typed coordinate tree to closures, never source code."""
 if expr.op=='const':return lambda env:expr.value
 if expr.op=='symbol':return lambda env:env[expr.symbol]
 fs=[integer_callable(v)for v in expr.args]
 ops={'add':lambda a,b:a+b,'sub':lambda a,b:a-b,'mul':lambda a,b:a*b,'floordiv':lambda a,b:a//b,'mod':lambda a,b:a%b,'bit_and':lambda a,b:a&b,'bit_or':lambda a,b:a|b,'bit_xor':lambda a,b:a^b,'shift_left':lambda a,b:a<<b,'shift_right':lambda a,b:a>>b,'eq':lambda a,b:a==b,'ne':lambda a,b:a!=b,'lt':lambda a,b:a<b,'le':lambda a,b:a<=b,'gt':lambda a,b:a>b,'ge':lambda a,b:a>=b,'and':lambda a,b:a and b,'or':lambda a,b:a or b,'not':lambda a:not a,'cast':lambda a:a,'select':lambda a,b,c:b if a else c}
 if expr.op not in ops:raise UnsupportedSyntax('pure coordinate closure rejects '+expr.op)
 op=ops[expr.op]
 return lambda env:op(*(f(env)for f in fs))
