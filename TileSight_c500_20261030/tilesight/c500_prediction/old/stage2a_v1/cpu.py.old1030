"""Bounded CPU source-expression interpreter; never exec/import TIR."""
import ast, operator
import numpy as np
from .programs import address_audit

def bf16(x):
 x=np.asarray(x,dtype=np.float32);u=x.view(np.uint32);r=(u+np.uint32(32767)+((u>>16)&np.uint32(1)))&np.uint32(0xffff0000);return np.asarray(r,dtype=np.uint32).view(np.float32)
def cast(dtype,x):
 if dtype=='bfloat16':return bf16(x)
 return np.asarray(x,dtype={'float16':np.float16,'float32':np.float32,'int32':np.int32}[dtype])
def evaluate(n,e):
 if isinstance(n,ast.Constant):return n.value
 if isinstance(n,ast.Name):return e[n.id]
 if isinstance(n,ast.Subscript):return evaluate(n.value,e)[evaluate(n.slice,e)]
 if isinstance(n,ast.BinOp):return {ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,ast.FloorDiv:operator.floordiv,ast.Mod:operator.mod,ast.Div:operator.truediv}[type(n.op)](evaluate(n.left,e),evaluate(n.right,e))
 if isinstance(n,ast.Compare):return {ast.Gt:operator.gt,ast.Lt:operator.lt,ast.LtE:operator.le,ast.GtE:operator.ge,ast.Eq:operator.eq}[type(n.ops[0])](evaluate(n.left,e),evaluate(n.comparators[0],e))
 if isinstance(n,ast.Call):
  name=n.func.attr;a=[evaluate(x,e) for x in n.args]
  if name=='Cast':return cast(a[0],a[1])
  if name in ['float16','bfloat16','float32','int32']:return cast(name,a[0])
  if name=='if_then_else':return np.where(*a)
  return {'sqrt':np.sqrt,'exp':np.exp,'__log':np.log}[name](*a)
 raise ValueError('unsupported AST expression '+ast.dump(n))

def semantic_test(s):
 if s['broadcast']:return {'status':'address expressions exhaustively tested separately','numeric_scope':'complete Program not claimed'}
 t=s['tile'];q=s['num_per_thread'];kind=s['kind'];dtype=s['dtype'];rng=np.random.default_rng(500)
 x=cast(dtype,rng.uniform(.25,1.25,t) if kind in ['sqrt','log'] else rng.uniform(-1,1,t));b=cast(dtype,rng.uniform(-1,1,t));env={'i':np.arange(s['threads'])[:,None],'j':np.arange(q)[None,:],'x_reg':x,'a_reg':x,'b_reg':b}
 for node in s['nodes']:
  if node['category']=='scalar_or_index_assignment':env[node['value']['target']]=evaluate(ast.parse(node['value']['rhs'],mode='eval').body,env)
 expr=ast.parse(s['data_store']['value']['rhs'],mode='eval').body
 with np.errstate(all='ignore'):
  got=cast(dtype,evaluate(expr,env)).reshape(-1)
  # Independent scalar-level reference; numeric device intrinsic accuracy is outside scope.
  xf=x.astype(np.float32);bf=b.astype(np.float32)
  ref=cast(dtype,xf+bf if kind=='add' else np.where(xf>0,xf,0) if kind=='relu' else {'sqrt':np.sqrt,'log':np.log,'exp':np.exp}[kind](xf))
 np.testing.assert_array_equal(got,ref)
 edge=None
 if kind=='relu':
  xx=cast(dtype,np.array([-np.inf,-1.,-0.,0.,1.,np.inf,np.nan],dtype=np.float32));e={'x_reg':xx,'i':np.arange(len(xx))[:,None]//q,'j':np.arange(len(xx))[:,None]%q}
  e['idx']=e['i']*q+e['j'];yy=cast(dtype,evaluate(expr,e)).ravel();rr=cast(dtype,np.where(xx>0,xx,0));np.testing.assert_array_equal(yy,rr);assert not np.signbit(yy[2]);edge='NaN/negative/positive/signed zero branch behavior checked'
 return {'status':'PASS','CPU_elements':t,'dtype_rounding':'FP16 NumPy / BF16 raw RNE bit emulation','relu_edge_check':edge,'scope':'data expression, explicit/implicit storage rounding; NumPy mathematical SFU reference does NOT certify __logf/expf/sqrtf device approximation bits','no_target_kernel_executed':True}
