"""Closed source/compiled first-hit cooperative arg compiler contract.

Shared grammar/reference registration only, never creates IR or Program.
All source statements and qualified native/control/memory operands are checked.
"""
import ast,json,re
from .contract_paths import CONTRACTS_DIR
from .parsers.cooperative_arg import source_facts
from .parsers.static import tir_model,maca_model,llvm_module,host_model,UnsupportedSyntax
from .prod_contract import tokens,c_body,native_graph

def need(ok,msg):
    if not ok:raise UnsupportedSyntax('closed first-hit cooperative arg: '+msg)

def source_template(M,N,dt,op):
    frag='neg_x' if op=='min' else 'x_f32_frag';inf='T.infinity("float32")' if op=='min' else 'T.infinity("float32") * T.float32(-1.0)';identity='inf' if op=='min' else '-inf'
    alloc=f'''shared_buf = T.sblock_alloc_buffer((1, 4096), "{dt}", scope="shared.dyn")
x_f32 = T.sblock_alloc_buffer((1, 4096), scope="shared.dyn")
'''
    if op=='min':alloc+='neg_x = T.sblock_alloc_buffer((1, 4096), scope="local.fragment")\n'
    alloc+='''tile_extreme = T.sblock_alloc_buffer((1,), scope="local.fragment")
tile_idx = T.sblock_alloc_buffer((1,), "int64", scope="local.fragment")
tile_nan_idx = T.sblock_alloc_buffer((1,), "int64", scope="local.fragment")
row_extreme = T.sblock_alloc_buffer((1,), scope="local.fragment")
out_idx = T.sblock_alloc_buffer((1,), "int64", scope="local.fragment")
initialized = T.sblock_alloc_buffer((1,), "int32", scope="local.fragment")
'''
    if op=='max':alloc+='x_f32_frag = T.sblock_alloc_buffer((1, 4096), scope="local.fragment")\n'
    convert='''for i in T.parallel(1):
    for j in T.parallel(4096):
        neg_x[i, j] = x_f32[i, j] * T.float32(-1.0)''' if op=='min' else ''
    before=f'''{convert}
T.fill(T.region(tile_extreme[0], 2, 1), T.infinity("float32") * T.float32(-1.0))'''
    if op=='max':before+='\nT.copy(T.region(x_f32[0, 0], 1, 1, 4096), T.region(x_f32_frag[0, 0], 2, 1, 4096))'
    after='''for i in T.parallel(1):
    tile_extreme[i] = tile_extreme[i] * T.float32(-1.0)''' if op=='min' else ''
    body=f'''T.copy(T.region(x[bx, t * 4096], 1, 1, 4096), T.region(shared_buf[0, 0], 2, 1, 4096))
for i in T.parallel(1):
    for j in T.parallel(4096):
        x_f32[i, j] = T.Cast("float32", shared_buf[i, j])
T.fill(T.region(tile_nan_idx[0], 2, 1), T.int64({N}))
for i in T.parallel(1):
    for j in range(4096):
        if t * 4096 + j < {N} and T.isnan(x_f32[i, j]):
            tile_nan_idx[i] = T.Cast("int64", t * 4096 + j)
            T.loop_break()
for i in T.parallel(1):
    for j in T.parallel(4096):
        x_f32[i, j] = T.if_then_else(T.isnan(x_f32[i, j]), T.float32("{identity}"), x_f32[i, j])
{before}
T.reduce(T.region({frag}[0, 0], 1, 1, 4096), T.region(tile_extreme[0], 2, 1), "max", 1, T.bool(False))
{after}
T.fill(T.region(tile_idx[0], 2, 1), T.int64(0))
for i in T.parallel(1):
    for j in range(4096):
        if t * 4096 + j < {N} and x_f32[i, j] == tile_extreme[i]:
            tile_idx[i] = T.Cast("int64", t * 4096 + j)
            T.loop_break()
for i in T.parallel(1):
    tile_idx[i] = T.if_then_else(tile_nan_idx[i] < T.int64({N}), tile_nan_idx[i], tile_idx[i])
    tile_extreme[i] = T.if_then_else(tile_nan_idx[i] < T.int64({N}), T.float32("nan"), tile_extreme[i])
for i in T.parallel(1):
    tile_is_nan: T.bool = T.isnan(tile_extreme[i])
    row_is_nan: T.bool = T.isnan(row_extreme[i])
    numeric_better: T.bool = not tile_is_nan and (not row_is_nan and tile_extreme[i] {"<" if op=="min" else ">"} row_extreme[i])
    take_tile: T.bool = initialized[i] == 0 or (tile_is_nan and not row_is_nan or (tile_is_nan and (row_is_nan and tile_idx[i] < out_idx[i]) or numeric_better))
    out_idx[i] = T.if_then_else(take_tile, tile_idx[i], out_idx[i])
    row_extreme[i] = T.if_then_else(take_tile, tile_extreme[i], row_extreme[i])
    initialized[i] = 1'''
    root='T.reads()\nT.writes()\n'+alloc+f'''T.fill(T.region(row_extreme[0], 2, 1), {inf})
T.fill(T.region(out_idx[0], 2, 1), T.int64(0))
T.fill(T.region(initialized[0], 2, 1), 0)
for t in range({N//4096}):
'''+ '\n'.join('    '+line for line in body.splitlines())+'\nT.copy(T.region(out_idx[0], 1, 1), T.region(out[bx], 2, 1))'
    head=f'''@T.prim_func
def main(x_handle: T.handle, out_handle: T.handle):
    x = T.match_buffer(x_handle, ({M}, {N}), "{dt}", strides=({N}, 1))
    out = T.match_buffer(out_handle, ({M},), "int64", strides=(1,))
    for bx in T.thread_binding({M}, thread="blockIdx.x"):
        for tx in T.thread_binding(128, thread="threadIdx.x"):
            for ty in T.thread_binding(1, thread="threadIdx.y"):
                for tz in T.thread_binding(1, thread="threadIdx.z"):
                    with T.sblock("tilelang_root"):
'''
    return head+'\n'.join(' '*24+line for line in root.splitlines())+'\n'

def c_tokens(text,symbol):
    body=c_body(text,symbol);body=re.sub(r'(?m)^\s*#pragma unroll\s*$', '__ARG_CONTRACT_UNROLL__;',body);need('#' not in body,'unknown executable preprocessor directive');return tokens(body)

def validate_sources(bundle,reference_required=True):
    need(bundle.status=='ready','admitted compiler evidence required');by={a.role:a for a in bundle.artifacts};by.update({a.id:a for a in bundle.artifacts});t=tir_model(by['tir'].payload);need(len([c for c in t['calls'] if getattr(c.func,'attr',None)=='loop_break'])==2 and any(b['scope']=='global' and b['dtype']=='int64' for b in t['buffers'].values()),'outside first-hit int64-output source domain');f=source_facts(bundle);m=maca_model(by['compile_input'].payload);h=host_model(by['host'].payload,m['symbol'],m['parameters']);ll=llvm_module(by['llvm'].payload,m['symbol']);r=by['actual_config'].payload['resources']
    need(ast.dump(ast.parse(by['tir'].payload),include_attributes=False)==ast.dump(ast.parse(source_template(f['rows'],f['columns'],f['dtype'],f['operation'])),include_attributes=False),'entire source math/control/index/buffer/statement grammar mismatch')
    need(t['grid']==tuple(r['grid_'+x] for x in 'xyz') and t['block']==tuple(r['block_'+x] for x in 'xyz')==(128,1,1),'actual source/launch domain conflict');need(h['public_order']==(('x',0),('out',1)) and h['bindings']==(('out','out',0),('x','x',1)),'full public/core/host binding');need([v for _,v in h['launch_integers']]==[f['rows'],128,1,1,f['actual_dynamic_shared_bytes']],'actual host launch/resource fields')
    need(by['environment'].payload.get('tilelang_version')=='0.1.13+maca.gitee99db66' and 'LLVM version 19.1.3' in by['extraction'].payload['tools']['dis']['version'],'registered compiler dialect/version');need(len(ll['reachable'])==1,'external defined helper outside macro scope')
    # Include actual BF16 private array storage without broadening old M1 parser.
    
    if reference_required:
        path=CONTRACTS_DIR/('arg_'+f['dtype']+'_'+f['operation']+'_'+str(f['tiles'])+'.json');need(path.is_file(),'qualified arg compiler macro not registered');ref=json.loads(path.read_text());need(ref['contract']=='cooperative.arg.native/1' and ref['dtype']==f['dtype'] and ref['operation']==f['operation'] and ref['tiles']==f['tiles'],'macro signature conflict');need(c_tokens(by['compile_input'].payload,m['symbol'])==ref['C_tokens'],'actual complete C value/control/address/token graph conflict');need(native_graph(ll['reachable'][0])==ref['native_graph'],'actual complete target SSA/CFG/type/operand/memory/control graph conflict')
    return (by,t,m,h,ll,r),f
