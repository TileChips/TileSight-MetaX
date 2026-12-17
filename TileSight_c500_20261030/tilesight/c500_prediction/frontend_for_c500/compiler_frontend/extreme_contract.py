"""Closed staged max/min compiler contract, full source/native evidence."""
import ast,json,re
from .contract_paths import CONTRACTS_DIR
from .additive_contract import c_tokens
from .prod_contract import native_graph
from .parsers.static import tir_model,maca_model,host_model,llvm_module,UnsupportedSyntax

def need(ok,msg):
 if not ok:raise UnsupportedSyntax('closed cooperative extreme: '+msg)
def source_template(M,N,dt,minimum):
 multi=N>4096;frag='tile_f32' if multi else 'x_f32';extreme='tile_acc' if multi else 'acc'
 alloc=f'''shared_buf = T.sblock_alloc_buffer((1, 4096), "{dt}", scope="shared.dyn")\n'''
 if multi:alloc+=f'''tile_f32 = T.sblock_alloc_buffer((1, 4096), scope="local.fragment")
acc = T.sblock_alloc_buffer((1,), scope="local.fragment")
tile_acc = T.sblock_alloc_buffer((1,), scope="local.fragment")
'''
 else:alloc+='''x_f32 = T.sblock_alloc_buffer((1, 4096), scope="local.fragment")
acc = T.sblock_alloc_buffer((1,), scope="local.fragment")
'''
 alloc+=f'out_local = T.sblock_alloc_buffer((1,), "{dt}", scope="local.fragment")\n'
 body=f'''T.copy(T.region(x[bx, {'t * 4096' if multi else '0'}], 1, 1, 4096), T.region(shared_buf[0, 0], 2, 1, 4096))
for i in range(1):
    for j in T.parallel(4096):
        {frag}[i, j] = T.Cast("float32", shared_buf[i, j])'''
 if minimum:body+=f'''\nfor i in range(1):
    for j in T.parallel(4096):
        {frag}[i, j] = {frag}[i, j] * T.float32(-1.0)'''
 body+=f'\nT.reduce(T.region({frag}[0, 0], 1, 1, 4096), T.region({extreme}[0], 2, 1), "max", 1, T.bool(True))'
 if multi:body+='\nfor i in T.parallel(1):\n    acc[i] = '+('T.min(acc[i], tile_acc[i] * T.float32(-1.0))' if minimum else 'T.max(acc[i], tile_acc[i])')
 elif minimum:body+='\nfor i in T.parallel(1):\n    acc[i] = acc[i] * T.float32(-1.0)'
 root='T.reads()\nT.writes()\n'+alloc
 if multi:root+='T.fill(T.region(acc[0], 2, 1), '+('T.infinity("float32")' if minimum else 'T.infinity("float32") * T.float32(-1.0)')+')\nfor t in range(8):\n'+'\n'.join('    '+line for line in body.splitlines())
 else:root+=body
 root+=f'''\nfor i in T.parallel(1):
    out_local[i] = T.Cast("{dt}", acc[i])
T.copy(T.region(out_local[0], 1, 1), T.region(out[bx], 2, 1))'''
 head=f'''@T.prim_func
def main(x_handle: T.handle, out_handle: T.handle):
    x = T.match_buffer(x_handle, ({M}, {N}), "{dt}", strides=({N}, 1))
    out = T.match_buffer(out_handle, ({M},), "{dt}", strides=(1,))
    for bx in T.thread_binding({M}, thread="blockIdx.x"):
        for tx in T.thread_binding(256, thread="threadIdx.x"):
            for ty in T.thread_binding(1, thread="threadIdx.y"):
                for tz in T.thread_binding(1, thread="threadIdx.z"):
                    with T.sblock("tilelang_root"):
'''
 return head+'\n'.join(' '*24+line for line in root.splitlines())+'\n'
def validate_sources(bundle,reference_required=True):
 need(bundle.status=='ready','admitted evidence required');by={a.role:a for a in bundle.artifacts};by.update({a.id:a for a in bundle.artifacts});t=tir_model(by['tir'].payload);need(set(k for k,b in t['buffers'].items() if b['scope']=='global')=={'x','out'},'row public signature');M,N=t['buffers']['x']['shape'];dt=t['buffers']['x']['dtype'];need(N in (4096,32768) and dt in ('float16','bfloat16'),'shape/dtype domain');negations=[n for n in ast.walk(t['tree']) if isinstance(n,ast.Call) and getattr(n.func,'attr',None)=='float32' and len(n.args)==1 and isinstance(n.args[0],ast.UnaryOp) and isinstance(n.args[0].op,ast.USub) and getattr(n.args[0].operand,'value',None)==1.0];minimum=len(negations)>=2
 need(ast.dump(t['tree'],include_attributes=False)==ast.dump(ast.parse(source_template(M,N,dt,minimum)),include_attributes=False),'complete source statement/math/control/index/type template conflict');m=maca_model(by['compile_input'].payload);h=host_model(by['host'].payload,m['symbol'],m['parameters']);ll=llvm_module(by['llvm'].payload,m['symbol']);r=by['actual_config'].payload['resources'];need(m['threads']==256 and t['grid']==(M,1,1) and t['block']==(256,1,1) and tuple(r['grid_'+k] for k in 'xyz')==t['grid'] and tuple(r['block_'+k] for k in 'xyz')==t['block'],'actual launch domain conflict');need(h['bindings']==(('out','out',0),('x','x',1)) and h['public_order']==(('x',0),('out',1)),'actual core/host/public ABI');need([v for _,v in h['launch_integers']]==[M,256,1,1,r['dynamic_shared_memory_bytes']],'actual host launch/shared conflict');need(by['environment'].payload.get('tilelang_version')=='0.1.13+maca.gitee99db66' and 'LLVM version 19.1.3' in by['extraction'].payload['tools']['dis']['version'],'compiler version domain');need(len(ll['reachable'])==1 and all(k in by for k in ('tl_common_header','tl_reduce_header')),'defined/helper source closure');f={'rows':M,'columns':N,'dtype':dt,'operation':'min' if minimum else 'max','minimum':minimum,'tiles':N//4096,'multi':N>4096,'native_barriers':48 if N>4096 else 5,'dynamic_shared':r['dynamic_shared_memory_bytes']}
 if reference_required:
  path=CONTRACTS_DIR/('extreme_'+dt+'_'+f['operation']+'_'+str(f['tiles'])+'.json');need(path.is_file(),'qualified compiler macro not registered');ref=json.loads(path.read_text());need(c_tokens(by['compile_input'].payload,m['symbol'])==ref['C_tokens'],'complete actual C math/control/address conflict');need(native_graph(ll['reachable'][0])==ref['native_graph'],'complete typed target SSA/CFG/value/memory graph conflict')
 return (by,t,m,h,ll,r),f
