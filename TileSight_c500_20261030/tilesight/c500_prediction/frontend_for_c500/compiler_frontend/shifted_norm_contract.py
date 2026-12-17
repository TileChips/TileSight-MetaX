"""Closed shifted two-moment affine rows and the padded 784-value variant.

Padding, valid value count and source mask are separate facts. No case-name
dispatch is used; the public and padded dimensions come from the admitted TIR.
"""
import ast,json,re
from .contract_paths import CONTRACTS_DIR
from .norm_reduction_contract import need,c_tokens,native_graph
from .parsers.static import tir_model,maca_model,host_model,llvm_module

def source_template(M,N,C,dt,instance,padded=None):
 if padded is not None:
  if not instance or N!=784 or padded!=1024 or C!=256:
   raise ValueError('unsupported padded shifted-norm structural domain')
  root=f'''T.reads()
T.writes()
centered_row = T.sblock_alloc_buffer((1, {padded}), scope="local.fragment")
squares = T.sblock_alloc_buffer((1, {padded}), scope="local.fragment")
shift = T.sblock_alloc_buffer((1,), scope="local.fragment")
acc_squares = T.sblock_alloc_buffer((1,), scope="local.fragment")
acc = T.sblock_alloc_buffer((1,), scope="local.fragment")
mean_val = T.sblock_alloc_buffer((1,), scope="local.fragment")
rstd = T.sblock_alloc_buffer((1,), scope="local.fragment")
scale = T.sblock_alloc_buffer((1,), scope="local.fragment")
bias_row = T.sblock_alloc_buffer((1,), scope="local.fragment")
for i in T.parallel(1):
    c: T.int32 = (bx + i) % {C}
    scale[i] = T.Cast("float32", weight[c])
    bias_row[i] = T.Cast("float32", bias[c])
for i in T.parallel(1):
    shift[i] = T.Cast("float32", x[T.min(bx + i, {M-1}), 0])
for i in T.parallel(1):
    for j in T.parallel({padded}):
        v: T.float32 = T.if_then_else(bx + i < {M} and j < {N}, T.Cast("float32", x[bx + i, j]) - shift[i], T.float32(0.0))
        centered_row[i, j] = v
        squares[i, j] = v * v
T.reduce(T.region(centered_row[0, 0], 1, 1, {padded}), T.region(acc[0], 2, 1), "sum", 1, T.bool(True))
T.reduce(T.region(squares[0, 0], 1, 1, {padded}), T.region(acc_squares[0], 2, 1), "sum", 1, T.bool(True))
for i in T.parallel(1):
    mean_val[i] = acc[i] / T.float32({float(N)!r})
    rstd[i] = T.rsqrt(acc_squares[i] / T.float32({float(N)!r}) - mean_val[i] * mean_val[i] + T.float32(1.0000000000000001e-05))
for i in T.parallel(1):
    scale[i] = scale[i] * rstd[i]
for i in T.parallel(1):
    for j in T.parallel({padded}):
        if bx + i < {M} and j < {N}:
            y[bx + i, j] = T.Cast("{dt}", (centered_row[i, j] - mean_val[i]) * scale[i] + bias_row[i])'''
  return f'''@T.prim_func
def main(x_handle: T.handle, weight_handle: T.handle, bias_handle: T.handle, y_handle: T.handle):
    x = T.match_buffer(x_handle, ({M}, {N}), "{dt}", strides=({N}, 1))
    weight = T.match_buffer(weight_handle, ({C},), "{dt}", strides=(1,))
    bias = T.match_buffer(bias_handle, ({C},), "{dt}", strides=(1,))
    y = T.match_buffer(y_handle, ({M}, {N}), "{dt}", strides=({N}, 1))
    for bx in T.thread_binding({M}, thread="blockIdx.x"):
        for tx in T.thread_binding(128, thread="threadIdx.x"):
            for ty in T.thread_binding(1, thread="threadIdx.y"):
                for tz in T.thread_binding(1, thread="threadIdx.z"):
                    with T.sblock("tilelang_root"):
'''+ '\n'.join(' '*24+v for v in root.splitlines())+'\n'
 root=f'''T.reads()
T.writes()
centered_row = T.sblock_alloc_buffer((1, {N}), scope="local.fragment")
squares = T.sblock_alloc_buffer((1, {N}), scope="local.fragment")
shift = T.sblock_alloc_buffer((1,), scope="local.fragment")
acc_squares = T.sblock_alloc_buffer((1,), scope="local.fragment")
acc = T.sblock_alloc_buffer((1,), scope="local.fragment")
mean_val = T.sblock_alloc_buffer((1,), scope="local.fragment")
rstd = T.sblock_alloc_buffer((1,), scope="local.fragment")
'''
 if instance:root+=f'''scale = T.sblock_alloc_buffer((1,), scope="local.fragment")
bias_row = T.sblock_alloc_buffer((1,), scope="local.fragment")
for i in T.parallel(1):
    c: T.int32 = (bx + i) % {C}
    scale[i] = T.Cast("float32", weight[c])
    bias_row[i] = T.Cast("float32", bias[c])
'''
 root+=f'''for i in T.parallel(1):
    shift[i] = T.Cast("float32", x[T.min(bx + i, {M-1}), 0])
for i in T.parallel(1):
    for j in T.parallel({N}):
        v: T.float32 = T.Cast("float32", x[bx + i, j]) - shift[i]
        centered_row[i, j] = v
        squares[i, j] = v * v
T.reduce(T.region(centered_row[0, 0], 1, 1, {N}), T.region(acc[0], 2, 1), "sum", 1, T.bool(True))
T.reduce(T.region(squares[0, 0], 1, 1, {N}), T.region(acc_squares[0], 2, 1), "sum", 1, T.bool(True))
for i in T.parallel(1):
    mean_val[i] = acc[i] / T.float32({float(N)!r})
    rstd[i] = T.rsqrt(acc_squares[i] / T.float32({float(N)!r}) - mean_val[i] * mean_val[i] + T.float32(1.0000000000000001e-05))
'''
 if instance:root+=f'''for i in T.parallel(1):
    scale[i] = scale[i] * rstd[i]
for i in T.parallel(1):
    for j in T.parallel({N}):
        y[bx + i, j] = T.Cast("{dt}", (centered_row[i, j] - mean_val[i]) * scale[i] + bias_row[i])'''
 else:root+=f'''for i in T.parallel(1):
    for j in T.parallel({N}):
        c: T.int32 = (bx + i) % 32 * 4 + j // 1024
        y[bx + i, j] = T.Cast("{dt}", (centered_row[i, j] - mean_val[i]) * rstd[i] * T.Cast("float32", weight[c]) + T.Cast("float32", bias[c]))'''
 return f'''@T.prim_func
def main(x_handle: T.handle, weight_handle: T.handle, bias_handle: T.handle, y_handle: T.handle):
    x = T.match_buffer(x_handle, ({M}, {N}), "{dt}", strides=({N}, 1))
    weight = T.match_buffer(weight_handle, ({C},), "{dt}", strides=(1,))
    bias = T.match_buffer(bias_handle, ({C},), "{dt}", strides=(1,))
    y = T.match_buffer(y_handle, ({M}, {N}), "{dt}", strides=({N}, 1))
    for bx in T.thread_binding({M}, thread="blockIdx.x"):
        for tx in T.thread_binding(128, thread="threadIdx.x"):
            for ty in T.thread_binding(1, thread="threadIdx.y"):
                for tz in T.thread_binding(1, thread="threadIdx.z"):
                    with T.sblock("tilelang_root"):
'''+ '\n'.join(' '*24+v for v in root.splitlines())+'\n'
def validate_sources(bundle,reference_required=True):
 need(bundle.status=='ready','admitted shifted-moment row required');by={a.role:a for a in bundle.artifacts};by.update({a.id:a for a in bundle.artifacts});t=tir_model(by['tir'].payload);instance='scale' in t['buffers'] and 'bias_row' in t['buffers'];expected={'x','weight','bias','y','centered_row','squares','shift','acc_squares','acc','mean_val','rstd'}|({'scale','bias_row'} if instance else set());need(set(t['buffers'])==expected,'closed shifted-moment buffer/algorithm signature');M,N=t['buffers']['x']['shape'];C=t['buffers']['weight']['shape'][0];dt=t['buffers']['x']['dtype'];padded=t['buffers']['centered_row']['shape'][-1] if 'centered_row' in t['buffers'] else N;padded_variant=instance and N==784 and padded==1024;valid_instance=instance and ((N==1024 and padded==1024 and C==128) or padded_variant and C==256);need(dt in ('float16','bfloat16') and (valid_instance or not instance and N==4096 and padded==4096 and C==128),'outside registered shifted-norm valid/padded dimension, channel and dtype domain');need(ast.dump(t['tree'],include_attributes=False)==ast.dump(ast.parse(source_template(M,N,C,dt,instance,padded if padded_variant else None)),include_attributes=False),'complete shifted-moment TIR math/control/address/buffer conflict');m=maca_model(by['compile_input'].payload);h=host_model(by['host'].payload,m['symbol'],m['parameters']);ll=llvm_module(by['llvm'].payload,m['symbol']);r=by['actual_config'].payload['resources'];need(t['grid']==(M,1,1) and t['block']==(128,1,1) and m['threads']==128 and tuple(r['grid_'+k] for k in 'xyz')==t['grid'] and tuple(r['block_'+k] for k in 'xyz')==t['block'],'actual launch conflict');need(h['bindings']==(('bias','bias',0),('weight','weight',1),('x','x',2),('y','y',3)) and h['public_order']==(('x',0),('weight',1),('bias',2),('y',3)),'actual host/public/core binding conflict');need([v for _,v in h['launch_integers']]==[M,128,1,1,r['dynamic_shared_memory_bytes']],'actual host/resource binding');need(by['environment'].payload.get('tilelang_version')=='0.1.13+maca.gitee99db66' and 'LLVM version 19.1.3' in by['extraction'].payload['tools']['dis']['version'] and len(ll['reachable'])==1 and all(k in by for k in ('tl_common_header','tl_reduce_header')),'registered compiler/header closure');f={'rows':M,'columns':N,'channels':C,'dtype':dt,'instance':instance,'width':padded//128,'padded_columns':padded,'padded_variant':padded_variant,'dynamic_shared':r['dynamic_shared_memory_bytes']}
 if reference_required:
  path=CONTRACTS_DIR/('shifted_norm_'+dt+'_'+str(N)+'_'+str(instance)+'.json');need(path.is_file(),'unregistered shifted-moment compiler macro');ref=json.loads(path.read_text());need(c_tokens(by['compile_input'].payload,m['symbol'])==ref['C_tokens'],'complete actual shifted-moment C control/math/address conflict');need(native_graph(ll['reachable'][0])==ref['native_graph'],'complete actual native typed SSA/CFG/control/math/memory conflict')
 return (by,t,m,h,ll,r),f
