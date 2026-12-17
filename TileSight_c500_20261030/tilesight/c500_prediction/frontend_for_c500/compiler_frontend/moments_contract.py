"""Exact source contract for the archived two-pass mean/variance kernel.

The historical operator label contains ``welford``; the accepted compiler
domain below is deliberately named after the observed two-pass algorithm.
"""
import ast, json
from .contract_paths import CONTRACTS_DIR
from .additive_contract import c_tokens
from .norm_reduction_contract import need, native_graph
from .parsers.static import tir_model, maca_model, host_model, llvm_module


def source_template(M, N, dt):
    multi = N == 32768
    if not multi:
        body = f'''T.reads()
T.writes()
shared_buf = T.sblock_alloc_buffer((1, 4096), "{dt}", scope="shared.dyn")
x_f32 = T.sblock_alloc_buffer((1, 4096), scope="local.fragment")
row_sum = T.sblock_alloc_buffer((1,), scope="local.fragment")
mean_val = T.sblock_alloc_buffer((1,), scope="local.fragment")
sq_diff = T.sblock_alloc_buffer((1, 4096), scope="local.fragment")
var_sum = T.sblock_alloc_buffer((1,), scope="local.fragment")
out_v = T.sblock_alloc_buffer((1,), "{dt}", scope="local.fragment")
out_m = T.sblock_alloc_buffer((1,), "{dt}", scope="local.fragment")
T.copy(T.region(x[bx, 0], 1, 1, 4096), T.region(shared_buf[0, 0], 2, 1, 4096))
for i in range(1):
    for j in T.parallel(4096):
        x_f32[i, j] = T.Cast("float32", shared_buf[i, j])
T.reduce(T.region(x_f32[0, 0], 1, 1, 4096), T.region(row_sum[0], 2, 1), "sum", 1, T.bool(True))
for i in T.parallel(1):
    mean_val[i] = row_sum[i] / T.float32(4096.0)
for i in range(1):
    for j in T.parallel(4096):
        dev: T.float32 = x_f32[i, j] - mean_val[i]
        sq_diff[i, j] = dev * dev
T.reduce(T.region(sq_diff[0, 0], 1, 1, 4096), T.region(var_sum[0], 2, 1), "sum", 1, T.bool(True))
for i in T.parallel(1):
    corrected_sum: T.float32 = var_sum[i]
    out_v[i] = T.Cast("{dt}", corrected_sum / T.float32(4095.0))
    out_m[i] = T.Cast("{dt}", mean_val[i])
T.copy(T.region(out_v[0], 1, 1), T.region(out_var[bx], 2, 1))
T.copy(T.region(out_m[0], 1, 1), T.region(out_mean[bx], 2, 1))'''
    else:
        body = f'''T.reads()
T.writes()
shared_buf = T.sblock_alloc_buffer((1, 4096), "{dt}", scope="shared.dyn")
tile_f32 = T.sblock_alloc_buffer((1, 4096), scope="local.fragment")
tile_sum = T.sblock_alloc_buffer((1,), scope="local.fragment")
row_sum = T.sblock_alloc_buffer((1,), scope="local.fragment")
mean_val = T.sblock_alloc_buffer((1,), scope="local.fragment")
sq_diff = T.sblock_alloc_buffer((1, 4096), scope="local.fragment")
tile_sq = T.sblock_alloc_buffer((1,), scope="local.fragment")
var_sum = T.sblock_alloc_buffer((1,), scope="local.fragment")
out_v = T.sblock_alloc_buffer((1,), "{dt}", scope="local.fragment")
out_m = T.sblock_alloc_buffer((1,), "{dt}", scope="local.fragment")
p2_shared = T.sblock_alloc_buffer((1, 4096), "{dt}", scope="shared.dyn")
p2_f32 = T.sblock_alloc_buffer((1, 4096), scope="local.fragment")
T.fill(T.region(row_sum[0], 2, 1), T.float32(0.0))
for t in range(8):
    T.copy(T.region(x[bx, t * 4096], 1, 1, 4096), T.region(shared_buf[0, 0], 2, 1, 4096))
    for i in range(1):
        for j in T.parallel(4096):
            tile_f32[i, j] = T.Cast("float32", shared_buf[i, j])
    T.reduce(T.region(tile_f32[0, 0], 1, 1, 4096), T.region(tile_sum[0], 2, 1), "sum", 1, T.bool(True))
    for i in T.parallel(1):
        row_sum[i] = row_sum[i] + tile_sum[i]
for i in T.parallel(1):
    mean_val[i] = row_sum[i] / T.float32(32768.0)
T.fill(T.region(var_sum[0], 2, 1), T.float32(0.0))
for t in range(8):
    T.copy(T.region(x[bx, t * 4096], 1, 1, 4096), T.region(p2_shared[0, 0], 2, 1, 4096))
    for i in range(1):
        for j in T.parallel(4096):
            p2_f32[i, j] = T.Cast("float32", p2_shared[i, j])
    for i in range(1):
        for j in T.parallel(4096):
            sq_diff[i, j] = (p2_f32[i, j] - mean_val[i]) * (p2_f32[i, j] - mean_val[i])
    T.reduce(T.region(sq_diff[0, 0], 1, 1, 4096), T.region(tile_sq[0], 2, 1), "sum", 1, T.bool(True))
    for i in T.parallel(1):
        var_sum[i] = var_sum[i] + tile_sq[i]
for i in T.parallel(1):
    corrected: T.float32 = var_sum[i]
    out_v[i] = T.Cast("{dt}", corrected / T.float32(32767.0))
    out_m[i] = T.Cast("{dt}", mean_val[i])
T.copy(T.region(out_v[0], 1, 1), T.region(out_var[bx], 2, 1))
T.copy(T.region(out_m[0], 1, 1), T.region(out_mean[bx], 2, 1))'''
    text = f'''@T.prim_func
def main(x_handle: T.handle, out_var_handle: T.handle, out_mean_handle: T.handle):
    x = T.match_buffer(x_handle, ({M}, {N}), "{dt}", strides=({N}, 1))
    out_var = T.match_buffer(out_var_handle, ({M},), "{dt}", strides=(1,))
    out_mean = T.match_buffer(out_mean_handle, ({M},), "{dt}", strides=(1,))
    for bx in T.thread_binding({M}, thread="blockIdx.x"):
        for tx in T.thread_binding(256, thread="threadIdx.x"):
            for ty in T.thread_binding(1, thread="threadIdx.y"):
                for tz in T.thread_binding(1, thread="threadIdx.z"):
                    with T.sblock("tilelang_root"):
'''
    return text + '\n'.join(' ' * 24 + line for line in body.splitlines()) + '\n'


def validate_sources(bundle):
    need(bundle.status == 'ready', 'admitted mean/variance compile evidence required')
    by = {a.role: a for a in bundle.artifacts}; by.update({a.id: a for a in bundle.artifacts})
    required = ('tir', 'compile_input', 'generated', 'llvm', 'host', 'actual_config', 'inputs', 'environment', 'extraction', 'binary')
    need(all(k in by for k in required), 'required source/native/launch evidence missing')
    need(by['compile_input'].receipt.sha256 == by['generated'].receipt.sha256, 'generated source differs from actual compile_input; relation is not registered')
    t = tir_model(by['tir'].payload); m = maca_model(by['compile_input'].payload)
    h = host_model(by['host'].payload, m['symbol'], m['parameters']); ll = llvm_module(by['llvm'].payload, m['symbol'])
    need(set(k for k,v in t['buffers'].items() if v['scope'] == 'global') == {'x','out_var','out_mean'}, 'public input/output set')
    M,N = t['buffers']['x']['shape']; dt = t['buffers']['x']['dtype']; need(N in (4096,32768) and dt in ('float16','bfloat16'), 'two-pass moment storage/domain')
    need(ast.dump(t['tree'], include_attributes=False) == ast.dump(ast.parse(source_template(M,N,dt)), include_attributes=False), 'complete two-pass mean/variance TIR/control/address/precision mismatch')
    r = by['actual_config'].payload['resources']; grid=tuple(r['grid_'+k] for k in 'xyz'); block=tuple(r['block_'+k] for k in 'xyz')
    need(t['grid']==(M,1,1) and t['block']==(256,1,1) and m['threads']==256 and grid==t['grid'] and block==t['block'], 'actual launch/TIR/MACA mismatch')
    need(h['bindings']==(('out_mean','out_mean',0),('out_var','out_var',1),('x','x',2)) and h['public_order']==(('x',0),('out_var',1),('out_mean',2)), 'host/public argument ordering mismatch')
    need([v for _,v in h['launch_integers']]==[M,256,1,1,r['dynamic_shared_memory_bytes']], 'actual host launch configuration mismatch')
    need(by['environment'].payload.get('tilelang_version')=='0.1.13+maca.gitee99db66' and 'LLVM version 19.1.3' in by['extraction'].payload['tools']['dis']['version'], 'compiler versions outside registered domain')
    need(len(ll['reachable'])==1 and all(k in by for k in ('tl_common_header','tl_reduce_header')), 'reachable helper evidence incomplete')
    tensors=by['inputs'].payload['tensors']; need(len(tensors)==1 and tensors[0]['name']=='x' and tuple(tensors[0]['shape'])==(M,N) and tuple(tensors[0]['stride'])==(N,1) and tensors[0]['dtype']==dt, 'public input shape/stride/dtype mismatch')
    f={'rows':M,'columns':N,'dtype':dt,'multi':N>4096,'tiles':N//4096,'threads':256,'dynamic_shared':r['dynamic_shared_memory_bytes']}
    path=CONTRACTS_DIR/('two_pass_moments_'+dt+'_'+str(N)+'.json'); need(path.is_file(), 'registered complete MACA/LLVM moment macro missing')
    ref=json.loads(path.read_text()); need(ref['artifact_hashes']=={k:by[k].receipt.sha256 for k in ref['artifact_hashes']}, 'archived source/native/metadata identity differs from qualified moment contract')
    need(c_tokens(by['compile_input'].payload,m['symbol'])==ref['C_tokens'], 'complete Welford-labeled MACA token/value/control/address conflict')
    need(native_graph(ll['reachable'][0])==ref['native_graph'], 'complete typed LLVM/CFG/math/address graph conflict')
    from .variance_native_facts import describe
    native=describe(ll,N,256,multiple_public_outputs=True)
    return (by,t,m,h,ll,r),f,native

