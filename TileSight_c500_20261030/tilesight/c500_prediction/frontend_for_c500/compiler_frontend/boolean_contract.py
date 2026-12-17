"""Closed source/compiled nonzero->0/1 float reducer with signed-byte output."""
import ast,json,re
from .contract_paths import CONTRACTS_DIR
from .additive_contract import c_tokens
from .prod_contract import native_graph
from .parsers.static import tir_model,maca_model,host_model,llvm_module,UnsupportedSyntax

def need(ok,msg):
 if not ok:raise UnsupportedSyntax('closed cooperative boolean: '+msg)
def source_template(M,N,dt,reducer):
 multi=N>4096;extreme='tile_acc' if multi else 'result';body=f'''T.copy(T.region(x[bx, {'t * 4096' if multi else '0'}], 1, 1, 4096), T.region(shared_buf[0, 0], 2, 1, 4096))
for i in range(1):
    for j in T.parallel(4096):
        bool_vals[i, j] = T.if_then_else(T.Cast("float32", shared_buf[i, j]) != T.float32(0.0), T.float32(1.0), T.float32(0.0))
T.reduce(T.region(bool_vals[0, 0], 1, 1, 4096), T.region({extreme}[0], 2, 1), "{reducer}", 1, T.bool(True))'''
 if multi:body+=f'\nfor i in T.parallel(1):\n    acc[i] = T.{reducer}(acc[i], tile_acc[i])'
 root=f'''T.reads()
T.writes()
shared_buf = T.sblock_alloc_buffer((1, 4096), "{dt}", scope="shared.dyn")
bool_vals = T.sblock_alloc_buffer((1, 4096), scope="local.fragment")
'''
 if multi:root+='''acc = T.sblock_alloc_buffer((1,), scope="local.fragment")
tile_acc = T.sblock_alloc_buffer((1,), scope="local.fragment")
'''
 else:root+='result = T.sblock_alloc_buffer((1,), scope="local.fragment")\n'
 root+='out_local = T.sblock_alloc_buffer((1,), "int8", scope="local.fragment")\n'
 if multi:root+=f'T.fill(T.region(acc[0], 2, 1), T.float32({0.0 if reducer=="max" else 1.0}))\nfor t in range(8):\n'+'\n'.join('    '+line for line in body.splitlines())
 else:root+=body
 root+=f'''\nfor i in T.parallel(1):
    out_local[i] = T.Cast("int8", {'acc' if multi else 'result'}[i] > T.float32(0.5))
T.copy(T.region(out_local[0], 1, 1), T.region(out[bx], 2, 1))'''
 head=f'''@T.prim_func
def main(x_handle: T.handle, out_handle: T.handle):
    x = T.match_buffer(x_handle, ({M}, {N}), "{dt}", strides=({N}, 1))
    out = T.match_buffer(out_handle, ({M},), "int8", strides=(1,))
    for bx in T.thread_binding({M}, thread="blockIdx.x"):
        for tx in T.thread_binding(256, thread="threadIdx.x"):
            for ty in T.thread_binding(1, thread="threadIdx.y"):
                for tz in T.thread_binding(1, thread="threadIdx.z"):
                    with T.sblock("tilelang_root"):
'''
 return head+'\n'.join(' '*24+line for line in root.splitlines())+'\n'
def validate_sources(bundle,reference_required=True):
 need(bundle.status=='ready','admitted compilation required');by={a.role:a for a in bundle.artifacts};by.update({a.id:a for a in bundle.artifacts});t=tir_model(by['tir'].payload);need(set(k for k,b in t['buffers'].items() if b['scope']=='global')=={'x','out'} and t['buffers']['out']['dtype']=='int8','signed-byte reduction output domain');M,N=t['buffers']['x']['shape'];dt=t['buffers']['x']['dtype'];need(N in (4096,32768) and dt in ('float16','bfloat16'),'registered source dimension/storage domain');reductions=[n for n in t['calls'] if getattr(n.func,'attr',None)=='reduce'];need(len(reductions)==1,'one source boolean tile reducer');reducer=ast.literal_eval(reductions[0].args[2]);need(reducer in ('max','min'),'boolean0/1 max/min domain');need(ast.dump(t['tree'],include_attributes=False)==ast.dump(ast.parse(source_template(M,N,dt,reducer)),include_attributes=False),'complete TIR value/control/address/type template conflict');m=maca_model(by['compile_input'].payload);h=host_model(by['host'].payload,m['symbol'],m['parameters']);ll=llvm_module(by['llvm'].payload,m['symbol']);r=by['actual_config'].payload['resources'];need(m['threads']==256 and t['grid']==(M,1,1) and t['block']==(256,1,1) and tuple(r['grid_'+k] for k in 'xyz')==t['grid'] and tuple(r['block_'+k] for k in 'xyz')==t['block'],'actual launch conflict');need(h['bindings']==(('out','out',0),('x','x',1)) and h['public_order']==(('x',0),('out',1)),'public/host/core ABI conflict');need([v for _,v in h['launch_integers']]==[M,256,1,1,r['dynamic_shared_memory_bytes']],'host launch/config resource conflict');need(by['environment'].payload.get('tilelang_version')=='0.1.13+maca.gitee99db66' and 'LLVM version 19.1.3' in by['extraction'].payload['tools']['dis']['version'],'compiler dialect/version domain');need(len(ll['reachable'])==1 and all(k in by for k in ('tl_common_header','tl_reduce_header')),'helper/source closure');f={'rows':M,'columns':N,'dtype':dt,'operation':reducer,'all':reducer=='min','multi':N>4096,'tiles':N//4096,'dynamic_shared':r['dynamic_shared_memory_bytes'],'native_barrier_sites':7 if N>4096 else 6,'barrier_rounds':56 if N>4096 else 6}
 if reference_required:
  path=CONTRACTS_DIR/('boolean_'+dt+'_'+reducer+'_'+str(f['tiles'])+'.json');need(path.is_file(),'unregistered complete boolean compiler macro');ref=json.loads(path.read_text());need(c_tokens(by['compile_input'].payload,m['symbol'])==ref['C_tokens'],'complete actual C value/control/address token conflict');need(native_graph(ll['reachable'][0])==ref['native_graph'],'complete target typed SSA/CFG/memory/control/value conflict')
 return (by,t,m,h,ll,r),f
