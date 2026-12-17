"""Closed source/compiler contract for padded GroupNorm (6272 valid/8192 tile).

The target stores zeros into its padded half tile, reduces 8192 values, divides
the sum by 6272, and corrects the second centered-square reduction by 1920
padding values. This contract is deliberately distinct from shifted 4096 and
the 784/1024 InstanceNorm route.
"""
import ast, json, re
from .contract_paths import CONTRACTS_DIR
from .norm_reduction_contract import need, c_tokens, native_graph
from .parsers.static import tir_model, maca_model, host_model, llvm_module

def source_template(dt):
    body = f'''T.reads()
T.writes()
shared_buf = T.sblock_alloc_buffer((1, 8192), "{dt}", scope="shared.dyn")
x_f32 = T.sblock_alloc_buffer((1, 8192), scope="local.fragment")
acc = T.sblock_alloc_buffer((1,), scope="local.fragment")
mean_val = T.sblock_alloc_buffer((1,), scope="local.fragment")
rstd = T.sblock_alloc_buffer((1,), scope="local.fragment")
for i in T.parallel(1):
    for j in T.parallel(8192):
        shared_buf[i, j] = T.if_then_else(bx + i < 128 and j < 6272, x[bx + i, j], T.{('float16' if dt == 'float16' else 'bfloat16')}(0.0))
        x_f32[i, j] = T.Cast("float32", shared_buf[i, j])
T.reduce(T.region(x_f32[0, 0], 1, 1, 8192), T.region(acc[0], 2, 1), "sum", 1, T.bool(True))
for i in T.parallel(1):
    mean_val[i] = acc[i] / T.float32(6272.0)
for i in T.parallel(1):
    for j in T.parallel(8192):
        x_f32[i, j] = (x_f32[i, j] - mean_val[i]) * (x_f32[i, j] - mean_val[i])
T.reduce(T.region(x_f32[0, 0], 1, 1, 8192), T.region(acc[0], 2, 1), "sum", 1, T.bool(True))
for i in T.parallel(1):
    rstd[i] = T.rsqrt((acc[i] - T.float32(1920.0) * mean_val[i] * mean_val[i]) / T.float32(6272.0) + T.float32(1.0000000000000001e-05))
for i in T.parallel(1):
    for j in T.parallel(8192):
        if bx + i < 128 and j < 6272:
            c: T.int32 = (bx + i) % 32 * 8 + j // 784
            y[bx + i, j] = T.Cast("{dt}", (T.Cast("float32", shared_buf[i, j]) - mean_val[i]) * rstd[i] * T.Cast("float32", weight[c]) + T.Cast("float32", bias[c]))'''
    return '''@T.prim_func
def main(x_handle: T.handle, weight_handle: T.handle, bias_handle: T.handle, y_handle: T.handle):
    x = T.match_buffer(x_handle, (128, 6272), "{dt}", strides=(6272, 1))
    weight = T.match_buffer(weight_handle, (256,), "{dt}", strides=(1,))
    bias = T.match_buffer(bias_handle, (256,), "{dt}", strides=(1,))
    y = T.match_buffer(y_handle, (128, 6272), "{dt}", strides=(6272, 1))
    for bx in T.thread_binding(128, thread="blockIdx.x"):
        for tx in T.thread_binding(128, thread="threadIdx.x"):
            for ty in T.thread_binding(1, thread="threadIdx.y"):
                for tz in T.thread_binding(1, thread="threadIdx.z"):
                    with T.sblock("tilelang_root"):
'''.format(dt=dt)+''.join(' '*24+line+'\n' for line in body.splitlines())

def validate_sources(bundle, reference_required=True):
    need(bundle.status == 'ready', 'admitted original padded GroupNorm required')
    by={a.role:a for a in bundle.artifacts}; by.update({a.id:a for a in bundle.artifacts})
    t=tir_model(by['tir'].payload)
    need(set(t['buffers'])=={'x','weight','bias','y','shared_buf','x_f32','acc','mean_val','rstd'}, 'padded GroupNorm buffer/algorithm signature')
    need(t['buffers']['x']['shape']==(128,6272) and t['buffers']['weight']['shape']==(256,) and t['buffers']['bias']['shape']==(256,) and t['buffers']['y']['shape']==(128,6272), 'padded GroupNorm public/core dimensions')
    dt=t['buffers']['x']['dtype']; need(dt in ('float16','bfloat16'), 'padded GroupNorm storage dtype')
    need(t['buffers']['shared_buf']['shape']==(1,8192) and t['buffers']['x_f32']['shape']==(1,8192), 'padded GroupNorm tile geometry')
    need(ast.dump(t['tree'],include_attributes=False)==ast.dump(ast.parse(source_template(dt)),include_attributes=False), 'complete padded GroupNorm TIR math/control/address/buffer conflict')
    m=maca_model(by['compile_input'].payload); h=host_model(by['host'].payload,m['symbol'],m['parameters']); ll=llvm_module(by['llvm'].payload,m['symbol']); r=by['actual_config'].payload['resources']
    need(t['grid']==(128,1,1) and t['block']==(128,1,1) and m['threads']==128 and tuple(r['grid_'+k] for k in 'xyz')==t['grid'] and tuple(r['block_'+k] for k in 'xyz')==t['block'], 'actual launch conflict')
    need(h['bindings']==(('bias','bias',0),('weight','weight',1),('x','x',2),('y','y',3)) and h['public_order']==(('x',0),('weight',1),('bias',2),('y',3)), 'actual host/public/core argument binding')
    need([v for _,v in h['launch_integers']]==[128,128,1,1,r['dynamic_shared_memory_bytes']] and r['dynamic_shared_memory_bytes']==16896, 'host/config resource binding conflict')
    need(by['environment'].payload.get('tilelang_version')=='0.1.13+maca.gitee99db66' and 'LLVM version 19.1.3' in by['extraction'].payload['tools']['dis']['version'] and len(ll['reachable'])==1 and all(k in by for k in ('tl_common_header','tl_reduce_header')), 'registered compiler/header closure')
    from .row_norm_binding import proof as binding_proof
    binding=binding_proof(by,t,False)
    if reference_required:
        path=CONTRACTS_DIR/('padded_group_norm_'+dt+'.json')
        need(path.is_file(), 'unregistered padded GroupNorm compiler macro')
        ref=json.loads(path.read_text())
        need(c_tokens(by['compile_input'].payload,m['symbol'])==ref['C_tokens'], 'complete padded GroupNorm actual MACA math/control/address conflict')
        need(native_graph(ll['reachable'][0])==ref['native_graph'], 'complete padded GroupNorm LLVM SSA/CFG/math/address conflict')
    return (by,t,m,h,ll,r), {'rows':128,'columns':6272,'padded_columns':8192,'channels':256,'dtype':dt,'dynamic_shared':r['dynamic_shared_memory_bytes'],'binding':binding}
