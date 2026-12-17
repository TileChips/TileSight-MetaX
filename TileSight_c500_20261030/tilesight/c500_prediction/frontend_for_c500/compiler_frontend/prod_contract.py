"""Closed product compiler macro; full source statements and qualified SSA graph.

The reference graphs are reviewed compiler-contract fixtures from admitted
archives, not Programs/predictions. All shape/binding/math/C/control checks
remain mandatory. This is a narrow registered macro, not a general ISA proof.
"""
import ast,json,re
from .contract_paths import CONTRACTS_DIR
from .parsers.static import tir_model,maca_model,llvm_module,host_model,UnsupportedSyntax
from .parsers.cooperative_prod import source_facts
from .maca_value_audit import TOKEN

def require(ok,msg):
    if not ok:raise UnsupportedSyntax('closed cooperative product: '+msg)

def source_template(rows,n,dt,staged):
    phase=f'''for t in range({n//2048}):
    for i in T.parallel(2048):
        staged[i] = x[bx, t * 2048 + i]
    T.tvm_storage_sync("shared")
    for c in range(8):
        kept: T.{dt} = staged[tx * 8 + c]
        slots[c] = slots[c] * T.Cast("float32", kept)
    T.tvm_storage_sync("shared")''' if staged else '''for t in range(2):
    for g in range(1):
        for c in T.vectorized(8):
            held[g * 8 + c] = x[bx, t * 2048 + tx * 8 + g * 8 + c]
    for c in range(8):
        slots[c] = slots[c] * T.Cast("float32", held[c])'''
    body=f'''T.reads()
T.writes()
running = T.sblock_alloc_buffer((1,), scope="local")
warp_prod = T.sblock_alloc_buffer((8,), scope="shared.dyn")
held = T.sblock_alloc_buffer((8,), "{dt}", scope="local")
staged = T.sblock_alloc_buffer(({2048 if staged else 1},), "{dt}", scope="shared.dyn")
slots = T.sblock_alloc_buffer((8,), scope="local")
for c in range(8):
    slots[c] = T.float32(1.0)
{phase}
running[0] = slots[0]
for c in range(1, 8):
    running[0] = running[0] * slots[c]
for stage in range(5):
    running[0] = running[0] * T.shfl_xor_sync(T.uint64(4294967295), running[0], T.shift_right(16, stage), 32)
if tx % 32 == 0:
    warp_prod[tx // 32] = running[0]
T.tvm_storage_sync("shared")
if tx == 0:
    for w in range(1, 8):
        warp_prod[0] = warp_prod[0] * warp_prod[w]
    out[bx] = T.Cast("{dt}", warp_prod[0])'''
    head=f'''@T.prim_func
def main(x_handle: T.handle, out_handle: T.handle):
    x = T.match_buffer(x_handle, ({rows}, {n}), "{dt}", strides=({n}, 1))
    out = T.match_buffer(out_handle, ({rows},), "{dt}", strides=(1,))
    for bx in T.thread_binding({rows}, thread="blockIdx.x"):
        for tx in T.thread_binding(256, thread="threadIdx.x"):
            for ty in T.thread_binding(1, thread="threadIdx.y"):
                for tz in T.thread_binding(1, thread="threadIdx.z"):
                    with T.sblock("tilelang_root"):
'''
    return head+'\n'.join(' '*24+line for line in body.splitlines())+'\n'

def c_template(n,dt,staged):
    typ={'float16':'half_t','bfloat16':'bfloat16_t'}[dt]
    decl='''extern __shared__ __align__(1024) uchar buf_dyn_shmem[];
void* staged = ((void*)((char*)buf_dyn_shmem + 0));
void* warp_prod = ((void*)((char*)buf_dyn_shmem + 0));
float slots[8];float running[1];''' if staged else f'float slots[8]; {typ} held[8]; float running[1]; extern __shared__ __align__(1024) float warp_prod[];'
    phase=f'''*(uint4*)((({typ}*)staged) + (((int)threadIdx.x) * 8)) = *(uint4*)(x + (((((int)blockIdx.x) * {n}) + (t * 2048)) + (((int)threadIdx.x) * 8)));
__syncthreads();
for (int c_1=0;c_1<8;++c_1) {{ {typ} kept = (({typ}*)staged)[((((int)threadIdx.x) * 8) + c_1)]; slots[c_1] = (slots[c_1] * ((float)kept)); }}
__syncthreads();''' if staged else f'''*(uint4*)(held + 0) = *(uint4*)(x + (((((int)blockIdx.x) * {n}) + (t * 2048)) + (((int)threadIdx.x) * 8)));
for(int c_1=0;c_1<8;++c_1) {{slots[c_1] = (slots[c_1] * ((float)held[c_1]));}}'''
    w='((float*)warp_prod)' if staged else 'warp_prod'
    return f'''{{{decl}
for(int c=0;c<8;++c) {{slots[c] = 0x1p+0f;}}
for(int t=0;t<{n//2048};++t) {{{phase}}}
running[0]=slots[0];
for(int c_2=1;c_2<8;++c_2) {{running[0]=(running[0] * slots[c_2]);}}
for(int stage=0;stage<5;++stage) {{running[0]=(running[0] * __shfl_xor_sync((uint64_t)4294967295,running[0],(16 >> stage),32));}}
if ((((int)threadIdx.x) % 32) == 0) {{{w}[(((int)threadIdx.x) >> 5)] = running[0];}}
__syncthreads();
if (((int)threadIdx.x) == 0) {{for(int w=1;w<8;++w) {{{w}[0]=({w}[0] * {w}[w]);}} out[((int)blockIdx.x)] = (({typ}){w}[0]);}}
}}'''

def tokens(text):
    text=re.sub(r'/\*.*?\*/|//[^\n]*','',text,flags=re.S);pos=0;result=[]
    while text[pos:].strip():
        m=TOKEN.match(text,pos);require(m is not None,'unparsed C token at '+text[pos:pos+35]);result.append(m[1]);pos=m.end()
    return result

def c_body(text,symbol):
    m=re.search(r'__launch_bounds__\([^)]*\)\s*'+re.escape(symbol)+r'\([^)]*\)\s*\{',text);require(m is not None,'actual C body absent')
    return text[m.end()-1:]

def native_graph(fn):
    # Keep all opcodes/typed operands/flags/addresses/branches and ordering.
    # Only the nonexecuting debug-location attachment is ignored.
    return {'parameters':list(fn['parameters']),'blocks':list(fn['blocks']),'instructions':[{k:(list(i[k]) if isinstance(i[k],tuple) else i[k]) for k in ('result','opcode','representation_type','operands','successors','callees','block')}|{'text':re.sub(r', !dbg !\d+','',i['text'])} for i in fn['instructions']]}

def validate_sources(bundle,*,reference_required=True):
    by={a.role:a for a in bundle.artifacts};by.update({a.id:a for a in bundle.artifacts});require(bundle.status=='ready','reader blocked');f=source_facts(bundle);t=tir_model(by['tir'].payload);m=maca_model(by['compile_input'].payload);ll=llvm_module(by['llvm'].payload,m['symbol']);h=host_model(by['host'].payload,m['symbol'],m['parameters']);r=by['actual_config'].payload['resources']
    require(ast.dump(ast.parse(by['tir'].payload),include_attributes=False)==ast.dump(ast.parse(source_template(f['m'],f['n'],f['dtype'],f['staged'])),include_attributes=False),'full TIR execution grammar/operand/address/control conflict')
    actual=tokens(c_body(by['compile_input'].payload,m['symbol']));expected=tokens(c_template(f['n'],f['dtype'],f['staged']))
    if actual!=expected:
        k=next((i for i,(a,b) in enumerate(zip(actual,expected)) if a!=b),min(len(actual),len(expected)));raise UnsupportedSyntax('closed cooperative product: full C grammar conflict at token '+str(k)+': '+repr(actual[max(0,k-4):k+7])+' expected '+repr(expected[max(0,k-4):k+7]))
    require(len(ll['reachable'])==1,'unexpected reachable defined helper');require(h['bindings']==(('out','out',0),('x','x',1)),'host core argument binding');require(t['args']==('x_handle','out_handle'),'public ABI')
    if reference_required:
        path=CONTRACTS_DIR/('prod_'+f['dtype']+'_'+('staged' if f['staged'] else 'direct')+'.json');require(path.is_file(),'qualified native product contract not registered');registered=json.loads(path.read_text());require(registered['contract']=='cooperative.product.native/1' and registered['dtype']==f['dtype'] and registered['staged']==f['staged'],'qualified macro type/stage mismatch');require(native_graph(ll['reachable'][0])==registered['native_graph'],'closed native typed operand/control/memory graph conflict')
    return (by,t,m,h,ll,r),f
