"""Complete two-pass unbiased variance/std source and compiler support domain."""
import ast,json,re
from .contract_paths import CONTRACTS_DIR
from .norm_reduction_contract import need,c_tokens,native_graph
from .parsers.static import tir_model,maca_model,host_model,llvm_module,name

def source_template(M,N,dt,std):
 root=f'''T.reads()
T.writes()
shared_buf = T.sblock_alloc_buffer((1, 4096), "{dt}", scope="shared.dyn")
'''
 if N==4096:root+=f'''x_f32 = T.sblock_alloc_buffer((1, 4096), scope="local.fragment")
row_sum = T.sblock_alloc_buffer((1,), scope="local.fragment")
mean_val = T.sblock_alloc_buffer((1,), scope="local.fragment")
sq_diff = T.sblock_alloc_buffer((1, 4096), scope="local.fragment")
var_sum = T.sblock_alloc_buffer((1,), scope="local.fragment")
out_local = T.sblock_alloc_buffer((1,), "{dt}", scope="local.fragment")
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
'''
 else:root+=f'''tile_f32 = T.sblock_alloc_buffer((1, 4096), scope="local.fragment")
tile_sum = T.sblock_alloc_buffer((1,), scope="local.fragment")
row_sum = T.sblock_alloc_buffer((1,), scope="local.fragment")
mean_val = T.sblock_alloc_buffer((1,), scope="local.fragment")
sq_diff = T.sblock_alloc_buffer((1, 4096), scope="local.fragment")
tile_sq = T.sblock_alloc_buffer((1,), scope="local.fragment")
var_sum = T.sblock_alloc_buffer((1,), scope="local.fragment")
out_local = T.sblock_alloc_buffer((1,), "{dt}", scope="local.fragment")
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
    mean_val[i] = row_sum[i] / T.float32({float(N)!r})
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
'''
 var='corrected_sum' if N==4096 else 'corrected';expr=f'{var} / T.float32({float(N-1)!r})';expr='T.sqrt('+expr+')' if std else expr;root+=f'''for i in T.parallel(1):
    {var}: T.float32 = var_sum[i]
    out_local[i] = T.Cast("{dt}", {expr})
T.copy(T.region(out_local[0], 1, 1), T.region(out[bx], 2, 1))'''
 return f'''@T.prim_func
def main(x_handle: T.handle, out_handle: T.handle):
    x = T.match_buffer(x_handle, ({M}, {N}), "{dt}", strides=({N}, 1))
    out = T.match_buffer(out_handle, ({M},), "{dt}", strides=(1,))
    for bx in T.thread_binding({M}, thread="blockIdx.x"):
        for tx in T.thread_binding(256, thread="threadIdx.x"):
            for ty in T.thread_binding(1, thread="threadIdx.y"):
                for tz in T.thread_binding(1, thread="threadIdx.z"):
                    with T.sblock("tilelang_root"):
'''+ '\n'.join(' '*24+v for v in root.splitlines())+'\n'
def validate_sources(bundle,reference_required=True):
 need(bundle.status=='ready','admitted unbiased two-pass evidence required');by={a.role:a for a in bundle.artifacts};by.update({a.id:a for a in bundle.artifacts});t=tir_model(by['tir'].payload);multi='tile_sum' in t['buffers'];expected={'x','out','shared_buf','row_sum','mean_val','sq_diff','var_sum','out_local'}|({'tile_f32','tile_sum','tile_sq','p2_shared','p2_f32'} if multi else {'x_f32'});need(set(t['buffers'])==expected,'closed unbiased two-pass buffer/domain signature');M,N=t['buffers']['x']['shape'];dt=t['buffers']['x']['dtype'];std=any(name(v.func)=='T.sqrt' for v in t['calls']);need(N in (4096,32768) and multi==(N==32768) and dt in ('float16','bfloat16'),'original scalar-output two-pass domain');need(ast.dump(t['tree'],include_attributes=False)==ast.dump(ast.parse(source_template(M,N,dt,std)),include_attributes=False),'complete variance/std TIR/control/math/address/precision conflict');m=maca_model(by['compile_input'].payload);h=host_model(by['host'].payload,m['symbol'],m['parameters']);ll=llvm_module(by['llvm'].payload,m['symbol']);r=by['actual_config'].payload['resources'];need(t['grid']==(M,1,1) and t['block']==(256,1,1) and m['threads']==256 and tuple(r['grid_'+k] for k in 'xyz')==t['grid'] and tuple(r['block_'+k] for k in 'xyz')==t['block'],'actual launch conflict');need(h['bindings']==(('out','out',0),('x','x',1)) and h['public_order']==(('x',0),('out',1)),'actual device/host/public argument binding');need([v for _,v in h['launch_integers']]==[M,256,1,1,r['dynamic_shared_memory_bytes']],'actual host/config resource conflict');need(by['environment'].payload.get('tilelang_version')=='0.1.13+maca.gitee99db66' and 'LLVM version 19.1.3' in by['extraction'].payload['tools']['dis']['version'] and len(ll['reachable'])==1 and all(k in by for k in ('tl_common_header','tl_reduce_header')),'registered compiler and helper domain');tensors=by['inputs'].payload['tensors'];need(len(tensors)==1 and tensors[0]['name']=='x' and tuple(tensors[0]['shape'])==(M,N) and tuple(tensors[0]['stride'])==(N,1) and tensors[0]['dtype']==dt,'actual public input root shape/stride/type conflict');f={'rows':M,'columns':N,'dtype':dt,'std':std,'multi':multi,'tiles':N//4096,'width':16,'threads':256,'dynamic_shared':r['dynamic_shared_memory_bytes']}
 if reference_required:
  p=CONTRACTS_DIR/('variance_'+dt+'_'+str(N)+'_'+str(std)+'.json');need(p.is_file(),'unregistered complete variance/std compiler macro');ref=json.loads(p.read_text());need(c_tokens(by['compile_input'].payload,m['symbol'])==ref['C_tokens'],'complete actual variance/std MACA math/control/bytes conflict');need(native_graph(ll['reachable'][0])==ref['native_graph'],'complete actual variance/std typed LLVM/CFG/math/bytes conflict')
 return (by,t,m,h,ll,r),f
