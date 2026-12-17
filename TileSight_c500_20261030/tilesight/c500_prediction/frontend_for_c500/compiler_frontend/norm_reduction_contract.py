"""Closed compiled L1/L2 row reductions, static multi-layer evidence only.

The family discriminator is the complete authored TIR algorithm, not case ID.
Exact native compiler macros qualify the declared original implementation;
independent structure/count/value audits are still required.
"""
import ast,json,re
from .contract_paths import CONTRACTS_DIR
from .additive_contract import c_tokens
from .prod_contract import native_graph
from .parsers.static import tir_model,maca_model,host_model,llvm_module,UnsupportedSyntax

def need(ok,msg):
 if not ok:raise UnsupportedSyntax('closed row norm reduction: '+msg)
def source_template(M,N,dt,l2):
 multi=N>4096;acc='tile_acc' if multi or not l2 else 'acc';output='float16' if l2 and dt=='float16' else 'bfloat16' if l2 else 'float32';threads=256 if l2 else 128
 point='value * value' if l2 else 'T.fabs(value)'
 if not multi and l2:
  inner=f'''for i in range(1):
    for col in T.parallel(4096):
        in_bounds: T.bool = bx + i < {M}
        row: T.int32 = bx + i
        value: T.float32 = T.if_then_else(in_bounds, T.Cast("float32", x[row, col]), T.float32(0.0))
        work[i, col] = {point}
T.reduce(T.region(work[0, 0], 1, 1, 4096), T.region(acc[0], 2, 1), "sum", 1, T.bool(True))'''
 else:
  body=f'''for i in range(1):
    for j in T.parallel(4096):
        row: T.int32 = bx + i
        col: T.int32 = t * 4096 + j
        in_bounds: T.bool = bx + i < {M} and t * 4096 + j < {N}
        value: T.float32 = T.if_then_else(in_bounds, T.Cast("float32", x[row, col]), T.float32(0.0))
        work[i, j] = {point}
T.reduce(T.region(work[0, 0], 1, 1, 4096), T.region(tile_acc[0], 2, 1), "sum", 1, T.bool(True))
for i in T.parallel(1):
    acc[i] = acc[i] + tile_acc[i]'''
  inner=f'T.fill(T.region(acc[0], 2, 1), 0)\nfor t in range({N//4096}):\n'+'\n'.join('    '+v for v in body.splitlines())
 root='''T.reads()
T.writes()
work = T.sblock_alloc_buffer((1, 4096), scope="local.fragment")
acc = T.sblock_alloc_buffer((1,), scope="local.fragment")
'''
 if multi or not l2:root+='tile_acc = T.sblock_alloc_buffer((1,), scope="local.fragment")\n'
 root+='out_local = T.sblock_alloc_buffer((1,)'+(', "'+output+'"' if l2 else '')+', scope="local.fragment")\n'+inner
 if l2:root+='\nfor i in T.parallel(1):\n    acc[i] = T.sqrt(acc[i])'
 root+='\nfor i in T.parallel(1):\n    accumulated: T.float32 = acc[i]\n    out_local[i] = '+('T.Cast("'+output+'", accumulated)' if l2 else 'accumulated')+'\nT.copy(T.region(out_local[0], 1, 1), T.region(out[bx], 2, 1))'
 head=f'''@T.prim_func
def main(x_handle: T.handle, out_handle: T.handle):
    x = T.match_buffer(x_handle, ({M}, {N}), "{dt}", strides=({N}, 1))
    out = T.match_buffer(out_handle, ({M},)'''+(', "'+output+'"' if l2 else '')+f''', strides=(1,))
    for bx in T.thread_binding({M}, thread="blockIdx.x"):
        for tx in T.thread_binding({threads}, thread="threadIdx.x"):
            for ty in T.thread_binding(1, thread="threadIdx.y"):
                for tz in T.thread_binding(1, thread="threadIdx.z"):
                    with T.sblock("tilelang_root"):
'''
 return head+'\n'.join(' '*24+v for v in root.splitlines())+'\n'

def validate_sources(bundle,reference_required=True):
 need(bundle.status=='ready','admitted compilation required');by={a.role:a for a in bundle.artifacts};by.update({a.id:a for a in bundle.artifacts});t=tir_model(by['tir'].payload);need(set(k for k,b in t['buffers'].items() if b['scope']=='global')=={'x','out'},'one public input and output');M,N=t['buffers']['x']['shape'];dt=t['buffers']['x']['dtype'];need(N in (4096,32768) and dt in ('float16','bfloat16'),'original dimension/storage domain');l2=any(getattr(n.func,'attr',None)=='sqrt' for n in t['calls']);need(ast.dump(t['tree'],include_attributes=False)==ast.dump(ast.parse(source_template(M,N,dt,l2)),include_attributes=False),'complete TIR mathematical/control/address/type conflict');m=maca_model(by['compile_input'].payload);h=host_model(by['host'].payload,m['symbol'],m['parameters']);ll=llvm_module(by['llvm'].payload,m['symbol']);r=by['actual_config'].payload['resources'];threads=256 if l2 else 128;need(m['threads']==threads and t['grid']==(M,1,1) and t['block']==(threads,1,1) and tuple(r['grid_'+k] for k in 'xyz')==t['grid'] and tuple(r['block_'+k] for k in 'xyz')==t['block'],'actual launch binding conflict');need(h['bindings']==(('out','out',0),('x','x',1)) and h['public_order']==(('x',0),('out',1)),'public/core/host ABI conflict');need([v for _,v in h['launch_integers']]==[M,threads,1,1,r['dynamic_shared_memory_bytes']],'host/config resource conflict');need(by['environment'].payload.get('tilelang_version')=='0.1.13+maca.gitee99db66' and 'LLVM version 19.1.3' in by['extraction'].payload['tools']['dis']['version'],'registered compiler version');need(len(ll['reachable'])==1 and all(k in by for k in ('tl_common_header','tl_reduce_header')),'closed helper evidence');f={'rows':M,'columns':N,'dtype':dt,'l2':l2,'multi':N>4096,'tiles':N//4096,'threads':threads,'width':4096//threads,'groups':4096//(threads*8),'dynamic_shared':r['dynamic_shared_memory_bytes']}
 if reference_required:
  path=CONTRACTS_DIR/('norm_reduction_'+dt+'_'+('l2' if l2 else 'l1')+'_'+str(f['tiles'])+'.json');need(path.is_file(),'unregistered full compiled norm macro');ref=json.loads(path.read_text());need(c_tokens(by['compile_input'].payload,m['symbol'])==ref['C_tokens'],'complete actual MACA token/value/control/address conflict');need(native_graph(ll['reachable'][0])==ref['native_graph'],'complete LLVM typed SSA/CFG/memory/value conflict')
 return (by,t,m,h,ll,r),f
