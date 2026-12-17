"""Closed real two-pass LayerNorm, private4096 and shared/serial8192 distinct."""
import ast,json,re
from .contract_paths import CONTRACTS_DIR
from .norm_reduction_contract import need,c_tokens,native_graph
from .parsers.static import tir_model,maca_model,host_model,llvm_module

def source_template(M,N,dt):
 root='T.reads()\nT.writes()\n'
 if N==8192:root+=f'shared_buf = T.sblock_alloc_buffer((1, {N}), "{dt}", scope="shared.dyn")\n'
 root+=f'''x_local = T.sblock_alloc_buffer((1, {N}), "{dt}", scope="local.fragment")
x_f32 = T.sblock_alloc_buffer((1, {128 if N==8192 else N}), scope="local.fragment")
acc = T.sblock_alloc_buffer((1,), scope="local.fragment")
mean_val = T.sblock_alloc_buffer((1,), scope="local.fragment")
rstd = T.sblock_alloc_buffer((1,), scope="local.fragment")
'''
 if N==4096:root+=f'''for i in T.parallel(1):
    for j in T.parallel({N}):
        x_local[i, j] = x[bx + i, j]
for i in T.parallel(1):
    for j in T.parallel({N}):
        x_f32[i, j] = T.Cast("float32", x_local[i, j])
T.reduce(T.region(x_f32[0, 0], 1, 1, {N}), T.region(acc[0], 2, 1), "sum", 1, T.bool(True))
for i in T.parallel(1):
    mean_val[i] = acc[i] / T.float32({float(N)!r})
for i in T.parallel(1):
    for j in T.parallel({N}):
        x_f32[i, j] = (x_f32[i, j] - mean_val[i]) * (x_f32[i, j] - mean_val[i])
T.reduce(T.region(x_f32[0, 0], 1, 1, {N}), T.region(acc[0], 2, 1), "sum", 1, T.bool(True))
'''
 else:root+=f'''T.copy(T.region(x[bx, 0], 1, 1, {N}), T.region(shared_buf[0, 0], 2, 1, {N}))
T.fill(T.region(x_f32[0, 0], 2, 1, 128), 0)
for i in T.parallel(1):
    for j in T.parallel(128):
        for k in range({N//128}):
            x_f32[i, j] = x_f32[i, j] + T.Cast("float32", shared_buf[i, k * 128 + j])
T.reduce(T.region(x_f32[0, 0], 1, 1, 128), T.region(acc[0], 2, 1), "sum", 1, T.bool(True))
for i in T.parallel(1):
    mean_val[i] = acc[i] / T.float32({float(N)!r})
T.fill(T.region(x_f32[0, 0], 2, 1, 128), 0)
for i in T.parallel(1):
    for j in T.parallel(128):
        for k in range({N//128}):
            d: T.float32 = T.Cast("float32", shared_buf[i, k * 128 + j]) - mean_val[i]
            x_f32[i, j] = x_f32[i, j] + d * d
T.reduce(T.region(x_f32[0, 0], 1, 1, 128), T.region(acc[0], 2, 1), "sum", 1, T.bool(True))
'''
 root+=f'''for i in T.parallel(1):
    rstd[i] = T.rsqrt(acc[i] / T.float32({float(N)!r}) + T.float32(1.0000000000000001e-05))
'''
 if N==8192:root+=f'T.copy(T.region(shared_buf[0, 0], 1, 1, {N}), T.region(x_local[0, 0], 2, 1, {N}))\n'
 root+=f'''for i in T.parallel(1):
    for j in T.parallel({N}):
        y[bx + i, j] = T.Cast("{dt}", (T.Cast("float32", x_local[i, j]) - mean_val[i]) * rstd[i] * T.Cast("float32", weight[j]) + T.Cast("float32", bias[j]))'''
 return f'''@T.prim_func
def main(x_handle: T.handle, weight_handle: T.handle, bias_handle: T.handle, y_handle: T.handle):
    x = T.match_buffer(x_handle, ({M}, {N}), "{dt}", strides=({N}, 1))
    weight = T.match_buffer(weight_handle, ({N},), "{dt}", strides=(1,))
    bias = T.match_buffer(bias_handle, ({N},), "{dt}", strides=(1,))
    y = T.match_buffer(y_handle, ({M}, {N}), "{dt}", strides=({N}, 1))
    for bx in T.thread_binding({M}, thread="blockIdx.x"):
        for tx in T.thread_binding(128, thread="threadIdx.x"):
            for ty in T.thread_binding(1, thread="threadIdx.y"):
                for tz in T.thread_binding(1, thread="threadIdx.z"):
                    with T.sblock("tilelang_root"):
'''+ '\n'.join(' '*24+v for v in root.splitlines())+'\n'
def validate_sources(bundle,reference_required=True):
 need(bundle.status=='ready','admitted layer normalization required');by={a.role:a for a in bundle.artifacts};by.update({a.id:a for a in bundle.artifacts});t=tir_model(by['tir'].payload);staged='shared_buf' in t['buffers'];need(set(t['buffers'])=={'x','weight','bias','y','x_local','x_f32','acc','mean_val','rstd'}|({'shared_buf'} if staged else set()),'two-pass LayerNorm source signature');M,N=t['buffers']['x']['shape'];dt=t['buffers']['x']['dtype'];need(N in (4096,8192) and staged==(N==8192) and dt in ('float16','bfloat16'),'registered original nonpadded private/shared domain');need(ast.dump(t['tree'],include_attributes=False)==ast.dump(ast.parse(source_template(M,N,dt)),include_attributes=False),'complete two-pass LayerNorm TIR value/control/byte conflict');m=maca_model(by['compile_input'].payload);h=host_model(by['host'].payload,m['symbol'],m['parameters']);ll=llvm_module(by['llvm'].payload,m['symbol']);r=by['actual_config'].payload['resources'];need(t['grid']==(M,1,1) and t['block']==(128,1,1) and m['threads']==128 and tuple(r['grid_'+k] for k in 'xyz')==t['grid'] and tuple(r['block_'+k] for k in 'xyz')==t['block'],'actual launch conflict');need(h['bindings']==(('bias','bias',0),('weight','weight',1),('x','x',2),('y','y',3)) and h['public_order']==(('x',0),('weight',1),('bias',2),('y',3)),'actual host/public/core argument binding');need([v for _,v in h['launch_integers']]==[M,128,1,1,r['dynamic_shared_memory_bytes']],'host/config resource binding conflict');need(by['environment'].payload.get('tilelang_version')=='0.1.13+maca.gitee99db66' and 'LLVM version 19.1.3' in by['extraction'].payload['tools']['dis']['version'] and len(ll['reachable'])==1 and all(k in by for k in ('tl_common_header','tl_reduce_header')),'registered compiler/SDK/helper domain');
 for tensor in by['inputs'].payload['tensors']:
  need(tensor['name'] in ('x','weight','bias') and tuple(tensor['shape'])==t['buffers'][tensor['name']]['shape'] and tuple(tensor['stride'])==t['buffers'][tensor['name']]['strides'] and tensor['dtype']==dt,'original public input identity/shape/stride/type differs')
 need({v['name'] for v in by['inputs'].payload['tensors']}=={'x','weight','bias'},'complete public inputs')
 if reference_required:
  p=CONTRACTS_DIR/('layer_norm_'+dt+'_'+str(N)+'.json');need(p.is_file(),'unregistered complete LayerNorm compiler macro');ref=json.loads(p.read_text());need(c_tokens(by['compile_input'].payload,m['symbol'])==ref['C_tokens'],'complete LayerNorm actual MACA math/control/address conflict');need(native_graph(ll['reachable'][0])==ref['native_graph'],'complete LayerNorm target LLVM typed SSA/CFG/math/address conflict')
 return (by,t,m,h,ll,r),{'rows':M,'columns':N,'dtype':dt,'staged':staged,'width':N//128,'dynamic_shared':r['dynamic_shared_memory_bytes']}
