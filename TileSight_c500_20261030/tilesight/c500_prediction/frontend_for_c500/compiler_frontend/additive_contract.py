"""Closed source/compiled cooperative additive reduction compiler domain.

Only the two observed source algorithms are registered: staged single row tile,
and eight carried slots across source input tiles, each followed by the actual
256-thread shared XOR128/XOR64 plus native64-lane reduction helper expansion.
This module contains no IR/Program constructors and consumes admitted data only.
"""
import ast,json,re
from .contract_paths import CONTRACTS_DIR
from .parsers.static import tir_model,maca_model,host_model,llvm_module,call,literal,UnsupportedSyntax
from .prod_contract import tokens,c_body,native_graph

def need(ok,msg):
 if not ok:raise UnsupportedSyntax('closed cooperative additive: '+msg)
def source_template(M,N,dt,slots,mean):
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
 if slots:
  body=f'''T.reads()
T.writes()
acc = T.sblock_alloc_buffer((256, 8), scope="local.fragment")
lane = T.sblock_alloc_buffer((256,), scope="local.fragment")
red = T.sblock_alloc_buffer((1,), scope="local.fragment")
T.fill(T.region(acc[0, 0], 2, 256, 8), 0)
for k in range({N//2048}):
    for i in T.parallel(256):
        for j in T.parallel(8):
            acc[i, j] = acc[i, j] + T.Cast("float32", x[bx, (k * 256 + i) * 8 + j])
T.reduce(T.region(acc[0, 0], 1, 256, 8), T.region(lane[0], 2, 256), "sum", 1, T.bool(True))
T.reduce(T.region(lane[0], 1, 256), T.region(red[0], 2, 1), "sum", 0, T.bool(True))
total: T.float32 = red[0]{' / T.float32('+str(float(N))+')' if mean else ''}
out[bx] = T.Cast("{dt}", total)'''
 else:
  body=f'''T.reads()
T.writes()
shared_buf = T.sblock_alloc_buffer((1, 4096), "{dt}", scope="shared.dyn")
x_f32 = T.sblock_alloc_buffer((1, 4096), scope="local.fragment")
acc = T.sblock_alloc_buffer((1,), scope="local.fragment")
out_local = T.sblock_alloc_buffer((1,), "{dt}", scope="local.fragment")
T.copy(T.region(x[bx, 0], 1, 1, 4096), T.region(shared_buf[0, 0], 2, 1, 4096))
for i in range(1):
    for j in T.parallel(4096):
        x_f32[i, j] = T.Cast("float32", shared_buf[i, j])
T.reduce(T.region(x_f32[0, 0], 1, 1, 4096), T.region(acc[0], 2, 1), "sum", 1, T.bool(True))'''
  if mean:body+=f'\nfor i in T.parallel(1):\n    acc[i] = acc[i] / T.float32({float(N)})'
  body+=f'''\nfor i in T.parallel(1):
    out_local[i] = T.Cast("{dt}", acc[i])
T.copy(T.region(out_local[0], 1, 1), T.region(out[bx], 2, 1))'''
 return head+'\n'.join(' '*24+l for l in body.splitlines())+'\n'
def c_tokens(text,symbol):
 body=c_body(text,symbol);body=re.sub(r'(?m)^\s*#pragma unroll\s*$','__ADDITIVE_UNROLL__;',body);need('#' not in body,'unknown preprocessor structure');return tokens(body)
def validate_sources(bundle,reference_required=True):
 need(bundle.status=='ready','trusted compiler evidence required');by={a.role:a for a in bundle.artifacts};by.update({a.id:a for a in bundle.artifacts});t=tir_model(by['tir'].payload);m=maca_model(by['compile_input'].payload);h=host_model(by['host'].payload,m['symbol'],m['parameters']);ll=llvm_module(by['llvm'].payload,m['symbol']);r=by['actual_config'].payload['resources']
 need(set(k for k,b in t['buffers'].items() if b['scope']=='global')=={'x','out'},'row input/output domain');x=t['buffers']['x'];M,N=x['shape'];dt=x['dtype'];need(dt in ('float16','bfloat16') and m['threads']==256,'storage/thread signature');slots=t['buffers'].get('acc',{}).get('shape')==(256,8);mean=any(isinstance(n,ast.Div) for n in ast.walk(t['tree']));need(N==32768 if slots else N==4096,'registered original implementation domain')
 need(ast.dump(ast.parse(by['tir'].payload),include_attributes=False)==ast.dump(ast.parse(source_template(M,N,dt,slots,mean)),include_attributes=False),'entire TIR statement/math/control/address/buffer template conflict')
 need(t['grid']==(M,1,1) and t['block']==(256,1,1) and tuple(r['grid_'+k] for k in 'xyz')==t['grid'] and tuple(r['block_'+k] for k in 'xyz')==t['block'],'actual launch conflict');need(h['bindings']==(('out','out',0),('x','x',1)) and h['public_order']==(('x',0),('out',1)),'host/public/core binding');need([v for _,v in h['launch_integers']]==[M,256,1,1,r['dynamic_shared_memory_bytes']],'actual host launch shared/grid/block conflict')
 need(by['environment'].payload.get('tilelang_version')=='0.1.13+maca.gitee99db66' and 'LLVM version 19.1.3' in by['extraction'].payload['tools']['dis']['version'],'compiler version outside domain');need(len(ll['reachable'])==1,'unknown reachable defined helper');need('xcore1000' in by['llvm'].payload,'target conflict');need(all(k in by for k in ('tl_common_header','tl_reduce_header')),'pinned actual helper sources required')
 
 f={'rows':M,'columns':N,'dtype':dt,'slots':slots,'mean':mean,'source_tiles':N//2048 if slots else 1,'native_barriers':4 if slots else 5,'private_width':8 if slots else 16,'output_leader':not slots,'operation':'mean' if mean else 'sum','dynamic_shared':r['dynamic_shared_memory_bytes']}
 if reference_required:
  p=CONTRACTS_DIR/('additive_'+dt+'_'+('slots' if slots else 'staged')+'_'+f['operation']+'.json');need(p.is_file(),'unregistered complete compiler macro');ref=json.loads(p.read_text());need(c_tokens(by['compile_input'].payload,m['symbol'])==ref['C_tokens'],'complete actual C control/math/address graph conflict');need(native_graph(ll['reachable'][0])==ref['native_graph'],'complete native typed CFG/operands/collectives graph conflict')
 return (by,t,m,h,ll,r),f
