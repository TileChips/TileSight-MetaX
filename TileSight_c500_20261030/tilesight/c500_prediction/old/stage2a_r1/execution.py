"""Actual candidate dataflow interpreter + independent TIR and raw-bit reference."""
import ast,operator,hashlib
import numpy as np
from .common import operations

def decode(bits,d):
 if d=='fp16':return np.asarray(bits,dtype=np.uint16).view(np.float16)
 if d=='bf16':return (np.asarray(bits,dtype=np.uint16).astype(np.uint32)<<np.uint32(16)).view(np.float32)
 return np.asarray(bits)
def encode(x,d):
 if d=='fp16':return np.asarray(x,dtype=np.float16).view(np.uint16)
 if d=='bf16':
  u=np.asarray(x,dtype=np.float32).view(np.uint32);return ((u+np.uint32(32767)+((u>>16)&np.uint32(1)))>>np.uint32(16)).astype(np.uint16)
 if d=='fp32':return np.asarray(x,dtype=np.float32)
 if d=='bool':return np.asarray(x,dtype=bool)
 raise ValueError('unsupported execution dtype '+d)
def storage(result):return result.get('storage_dtype',result.get('dtype'))

def execute_program(snapshot,inputs):
 state={};dtype={};result=None
 for op in operations(snapshot):
  if op['type']=='Load':
   var=op['writes'][0];state[var]=inputs[op['access']['tensor']].copy();dtype[var]=op['metadata']['tensor_dtype']
  elif op['type']=='Compute':
   s=op['spec'];cls=s['operations'][0]['op_class'];a=s['attrs'];names=[x['name'] for x in s['operands']] if op['reads'] else [];v=[state[n] for n in names];ds=[dtype[n] for n in names];d=storage(s['result']);length=len(next(iter(inputs.values())))
   if cls=='convert':out=encode(decode(v[0],ds[0]) if v else np.full(length,a['constant'],dtype=np.float32),d)
   elif cls in ['add','sub']:
    numbers=[decode(x,t) for x,t in zip(v,ds)];out=encode((operator.add if cls=='add' else operator.sub)(*numbers),d)
   elif cls in ['sqrt','exp','log']:out=encode({'sqrt':np.sqrt,'exp':np.exp,'log':np.log}[cls](decode(v[0],ds[0])),d)
   elif cls=='compare':
    assert a['predicate']=='ordered_gt';left=decode(v[a['left_input']],ds[a['left_input']]);right=decode(v[a['right_input']],ds[a['right_input']]) if a['right_input'] is not None else a['right_literal'];out=np.greater(left,right)
   elif cls=='select':
    assert a['execution']=='raw_bits_select';false=v[a['false_input']] if a['false_input'] is not None else np.uint16(a['false_literal_bits']);out=np.where(v[a['predicate_input']],v[a['true_input']],false).astype(np.uint16)
   else:raise ValueError('unimplemented Program primitive '+cls)
   state[s['result']['name']]=out;dtype[s['result']['name']]=d
  elif op['type']=='Store':result=state[op['reads'][0]].copy()
  else:raise ValueError('unexpected Program primitive')
 assert result is not None;return result

def _eval(n,env):
 if isinstance(n,ast.Constant):return n.value
 if isinstance(n,ast.Name):return env[n.id]
 if isinstance(n,ast.Subscript):return _eval(n.value,env)[_eval(n.slice,env)]
 if isinstance(n,ast.BinOp):return {ast.Add:operator.add,ast.Mult:operator.mul,ast.Mod:operator.mod,ast.FloorDiv:operator.floordiv}[type(n.op)](_eval(n.left,env),_eval(n.right,env))
 if isinstance(n,ast.Compare):
  assert isinstance(n.ops[0],ast.Gt);return np.greater(_eval(n.left,env),_eval(n.comparators[0],env))
 if isinstance(n,ast.Call):
  name=n.func.attr;args=[_eval(x,env) for x in n.args]
  if name in ['Cast','float16','bfloat16','float32']:
   target=args[0] if name=='Cast' else name;x=args[1] if name=='Cast' else args[0];d={'float16':'fp16','bfloat16':'bf16','float32':'fp32'}[target];return decode(encode(x,d),d)
  if name=='if_then_else':return np.where(*args)
  return {'sqrt':np.sqrt,'exp':np.exp,'__log':np.log}[name](*args)
 raise ValueError('unsupported TIR CPU expression '+ast.dump(n))

def execute_tir(base,e,inputs):
 tree=ast.parse((base/e['store']['source']).read_text());env={}
 parallel=e['parallel_domains'];i,j=parallel[0][0],parallel[1][0];env[i]=np.arange(parallel[0][1])[:,None];env[j]=np.arange(parallel[1][1])[None,:]
 # Actual register copy binding, not Program operand names.
 for n in ast.walk(tree):
  if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='copy':
   left,right=n.args
   if isinstance(left,ast.Call) and isinstance(right,ast.Call):
    src=left.args[0].value.id;dst=right.args[0].value.id
    if src in inputs:env[dst]=decode(inputs[src],e['dtype'])
 for n in ast.walk(tree):
  if isinstance(n,ast.AnnAssign) and isinstance(n.target,ast.Name):env[n.target.id]=_eval(n.value,env)
 rhs=ast.parse(e['store']['value']['rhs'],mode='eval').body
 return encode(_eval(rhs,env).reshape(-1),e['dtype'])

def independent_reference(e,inputs):
 d=e['dtype'];x=decode(inputs.get('a',inputs.get('x')),d)
 if e['kind']=='relu':
  # Integer classification leaves all NaN encodings untouched before selection.
  raw=inputs['x'];exp=0x7c00 if d=='fp16' else 0x7f80;frac=0x03ff if d=='fp16' else 0x007f;positive=((raw&0x8000)==0)&((raw&0x7fff)!=0)&~(((raw&exp)==exp)&((raw&frac)!=0));return np.where(positive,raw,np.uint16(0))
 if e['kind']=='add':return encode(x.astype(np.float32)+decode(inputs['b'],d).astype(np.float32),d)
 return encode({'sqrt':np.sqrt,'exp':np.exp,'log':np.log}[e['kind']](x.astype(np.float32)),d)

def compare_three(base,e,snapshot,exhaustive=False):
 rng=np.random.default_rng(753);length=65536 if exhaustive else e['tile'];d=e['dtype']
 if exhaustive:
  assert e['kind']=='relu';raw=np.arange(65536,dtype=np.uint16);inputs={'x':raw};before=raw.tobytes()
 else:
  a=encode(rng.uniform(.25,1.25,length) if e['kind'] in ['sqrt','log'] else rng.uniform(-1,1,length),d);inputs={'a':a,'b':encode(rng.uniform(-1,1,length),d)} if e['kind']=='add' else {'x':a}
 with np.errstate(all='ignore'):
  outputs=[];tirs=[]
  for start in range(0,length,e['tile']):
   chunk={k:v[start:start+e['tile']] for k,v in inputs.items()};outputs.append(execute_program(snapshot,chunk));tirs.append(execute_tir(base,e,chunk))
  got=np.concatenate(outputs);tir=np.concatenate(tirs);ref=independent_reference(e,inputs)
 np.testing.assert_array_equal(got,tir);np.testing.assert_array_equal(got,ref)
 info={'status':'PASS','Program_vs_TIR':'PASS','Program_vs_independent_reference':'PASS','elements':length,'input_construction':'arange uint16 raw encodings, no floating conversion' if exhaustive else 'CPU seeded bounded input','SFU_scope':'expression/conversion/path only, NOT intrinsic bit-accurate device proof'}
 if exhaustive:
  exponent=0x7c00 if d=='fp16' else 0x7f80;fraction=0x03ff if d=='fp16' else 0x007f;quiet=0x0200 if d=='fp16' else 0x0040;nan=((raw&exponent)==exponent)&((raw&fraction)!=0)
  info['quiet_NaN_encodings']=int(np.count_nonzero(nan&((raw&quiet)!=0)));info['signaling_NaN_encodings']=int(np.count_nonzero(nan&((raw&quiet)==0)))
  assert inputs['x'].tobytes()==before;info.update(all_16bit_encodings=65536,raw_input_unchanged=True,NaN_encodings=2046 if d=='fp16' else 254,infinities=2,signed_zeros=2,input_sha256=hashlib.sha256(before).hexdigest(),output_sha256=hashlib.sha256(got.tobytes()).hexdigest(),LLVM_select_types=e['select_types'],lane_provenance=e['lane_pairs'])
 return info
