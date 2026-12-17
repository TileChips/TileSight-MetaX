"""Closed original RMS row normalization,128threads and direct recorded resources."""
import ast,json,re
from .contract_paths import CONTRACTS_DIR
from .norm_reduction_contract import need,c_tokens,native_graph
from .parsers.static import tir_model,maca_model,host_model,llvm_module

def source_template(M,N,dt):
 root=f'''T.reads()
T.writes()
x_local = T.sblock_alloc_buffer((1, {N}), "{dt}", scope="local.fragment")
xsq_f32 = T.sblock_alloc_buffer((1, 128), scope="local.fragment")
sumsq = T.sblock_alloc_buffer((1,), scope="local.fragment")
rrms = T.sblock_alloc_buffer((1,), scope="local.fragment")
shared_buf = T.sblock_alloc_buffer((1, {N}), "{dt}", scope="shared.dyn")
T.copy(T.region(x[bx, 0], 1, 1, {N}), T.region(shared_buf[0, 0], 2, 1, {N}))
T.fill(T.region(xsq_f32[0, 0], 2, 1, 128), 0)
for i in T.parallel(1):
    for j in T.parallel(128):
        for k in range({N//128}):
            v: T.float32 = T.Cast("float32", shared_buf[i, k * 128 + j])
            xsq_f32[i, j] = xsq_f32[i, j] + v * v
T.reduce(T.region(xsq_f32[0, 0], 1, 1, 128), T.region(sumsq[0], 2, 1), "sum", 1, T.bool(True))
for i in T.parallel(1):
    rrms[i] = T.rsqrt(sumsq[i] / T.float32({float(N)!r}) + T.float32(1.0000000000000001e-05))
T.copy(T.region(shared_buf[0, 0], 1, 1, {N}), T.region(x_local[0, 0], 2, 1, {N}))
for i in T.parallel(1):
    for j in T.parallel({N}):
        y[bx + i, j] = T.Cast("{dt}", T.Cast("float32", x_local[i, j]) * rrms[i] * T.Cast("float32", weight[j]))'''
 return f'''@T.prim_func
def main(x_handle: T.handle, weight_handle: T.handle, y_handle: T.handle):
    x = T.match_buffer(x_handle, ({M}, {N}), "{dt}", strides=({N}, 1))
    weight = T.match_buffer(weight_handle, ({N},), "{dt}", strides=(1,))
    y = T.match_buffer(y_handle, ({M}, {N}), "{dt}", strides=({N}, 1))
    for bx in T.thread_binding({M}, thread="blockIdx.x"):
        for tx in T.thread_binding(128, thread="threadIdx.x"):
            for ty in T.thread_binding(1, thread="threadIdx.y"):
                for tz in T.thread_binding(1, thread="threadIdx.z"):
                    with T.sblock("tilelang_root"):
'''+ '\n'.join(' '*24+v for v in root.splitlines())+'\n'
def validate_sources(bundle,reference_required=True):
 need(bundle.status=='ready','admitted RMS required');by={a.role:a for a in bundle.artifacts};by.update({a.id:a for a in bundle.artifacts});t=tir_model(by['tir'].payload);need(set(t['buffers'])=={'x','weight','y','x_local','xsq_f32','sumsq','rrms','shared_buf'},'complete RMS buffer/domain signature');M,N=t['buffers']['x']['shape'];dt=t['buffers']['x']['dtype'];need(N in (4096,8192) and dt in ('float16','bfloat16'),'original source dimensions/storage');need(ast.dump(t['tree'],include_attributes=False)==ast.dump(ast.parse(source_template(M,N,dt)),include_attributes=False),'complete RMS TIR math/control/buffer/address conflict');m=maca_model(by['compile_input'].payload);h=host_model(by['host'].payload,m['symbol'],m['parameters']);ll=llvm_module(by['llvm'].payload,m['symbol']);r=by['actual_config'].payload['resources'];need(t['grid']==(M,1,1) and t['block']==(128,1,1) and m['threads']==128 and tuple(r['grid_'+k] for k in 'xyz')==t['grid'] and tuple(r['block_'+k] for k in 'xyz')==t['block'],'actual launch conflict');need(h['bindings']==(('weight','weight',0),('x','x',1),('y','y',2)) and h['public_order']==(('x',0),('weight',1),('y',2)),'actual host/public/core binding identity');need([v for _,v in h['launch_integers']]==[M,128,1,1,r['dynamic_shared_memory_bytes']],'actual host/config resources');need(by['environment'].payload.get('tilelang_version')=='0.1.13+maca.gitee99db66' and 'LLVM version 19.1.3' in by['extraction'].payload['tools']['dis']['version'] and len(ll['reachable'])==1 and all(k in by for k in ('tl_common_header','tl_reduce_header')),'qualified compiler/helper closure');f={'rows':M,'columns':N,'dtype':dt,'width':N//128,'groups':N//1024,'dynamic_shared':r['dynamic_shared_memory_bytes'],'seed_eliminated':not any(i['opcode']=='phi' and i['representation_type']=='float' and '0.000000e+00' in i['text'] for fn in ll['reachable'] for i in fn['instructions'])}
 if reference_required:
  path=CONTRACTS_DIR/('rms_'+dt+'_'+str(N)+'.json');need(path.is_file(),'unregistered complete RMS compiler macro');ref=json.loads(path.read_text());need(c_tokens(by['compile_input'].payload,m['symbol'])==ref['C_tokens'],'complete actual RMS C value/control/address conflict');need(native_graph(ll['reachable'][0])==ref['native_graph'],'complete native RMS typed SSA/CFG/math/memory conflict')
 return (by,t,m,h,ll,r),f
