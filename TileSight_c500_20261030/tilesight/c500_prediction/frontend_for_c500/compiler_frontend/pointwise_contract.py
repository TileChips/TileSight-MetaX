"""Closed biased 1x1 convolution compiler grammar; no timing or old Program.

The public OI11->OI view is proved by frozen wrapper AST. The launch selector
binds actual host pointers to TIR views and native kernel identity. Complete
per-profile TIR/C/native/host graphs bound this registered original domain.
"""
import ast,json,re,math,hashlib
from .contract_paths import CONTRACTS_DIR, frozen_conv_contract
from .depthwise_contract import dump_ast
from .parsers.static import UnsupportedSyntax
from .parsers.static import tir_model,maca_model,host_model,llvm_module,name,literal
from .parsers.stage_selection import select
from .additive_contract import c_tokens
from .prod_contract import native_graph
RULE='m2.pointwise_conv_bias/1'
VERSION='compiled-pointwise-conv-bias/1'
def need(ok,why):
    if not ok:raise UnsupportedSyntax('pointwise: '+why)
def fixture_path(C,H,dtype):return frozen_conv_contract(CONTRACTS_DIR/f'pointwise_{C}_{H}_{dtype}.json')
def wrapper_graph(by):
    tree=ast.parse(by['conv_impl'].payload);cl=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='Conv2d1x1Kernel');f=next(n for n in cl.body if isinstance(n,ast.FunctionDef) and n.name=='forward')
    want=ast.parse('''def forward(self, x, weight, bias=None):
 weight_oc_ci = weight.view(self.c_out, self.c_in).contiguous()
 return _launch(self, x, weight_oc_ci, bias=bias)
''').body[0]
    need(ast.dump(ast.Module(body=f.body,type_ignores=[]),include_attributes=False)==ast.dump(ast.Module(body=want.body,type_ignores=[]),include_attributes=False),'wrapper does not prove OI11 -> OI contiguous view and exact argument order')
    common=next(n for n in ast.parse(by['conv_common'].payload).body if isinstance(n,ast.FunctionDef) and n.name=='_launch')
    op=next(n for n in ast.parse(by['wrapper_operator_leaf'].payload).body if isinstance(n,ast.ClassDef) and n.name=='Conv2dFwdOp');eager=next(n for n in op.body if isinstance(n,ast.FunctionDef) and n.name=='_eager_forward')
    return [ast.dump(v,include_attributes=False) for v in (f,common,eager)]

def model(bundle,reference_required=True):
    by={a.role:a for a in bundle.artifacts};by.update({a.id:a for a in bundle.artifacts})
    need(bundle.status=='ready' and all(k in by for k in ('conv_impl','conv_common','tl_swizzle_header','wrapper_operator_leaf','source_hashes','inputs')),'trusted compilation and wrapper sources required')
    stages=select(bundle);need(len(stages.stages)==1,'one original pointwise core required')
    t=tir_model(by['tir'].payload);m=maca_model(by['compile_input'].payload);h=host_model(by['host'].payload,m['symbol'],m['parameters']);ll=stages.core.native;r=by['actual_config'].payload['resources']
    need(set(t['buffers'])=={'x','weight','out','bias','weight_shared','data_shared','out_shared','out_local'},'closed pointwise buffer domain')
    x=t['buffers']['x'];dt=x['dtype'];shape=x['shape'];need(len(shape)==4 and shape[0]==2 and shape[2]==shape[3] and dt in ('float16','bfloat16'),'original NCHW/dtype domain')
    N,C,H,W=shape;O=t['buffers']['out']['shape'][1];need((C,H,O) in ((64,56,256),(128,28,512)),'outside original pointwise shape support')
    need(t['buffers']['weight']['shape']==(O,C) and t['buffers']['out']['shape']==(2,O,H,H) and t['buffers']['bias']['shape']==(O,) and all(t['buffers'][b]['dtype']==dt for b in ('weight','out','bias')),'public matrix/bias/output dimensions or dtype conflict')
    need(stages.core.grid==((H*H+63)//64,O//64,2) and stages.core.block==(128,1,1) and stages.core.dynamic_shared_bytes==16384,'actual pointwise launch/shared conflict')
    need([(x['host_actual'],x['backing']) for x in stages.core.ABI['bindings']]==[('bias','bias'),('out_flat','out'),('weight','weight'),('x_flat','x')],'typed public/core data roots conflict')
    need(h['public_order']==(('x',0),('weight',1),('out',2),('bias',3)),'packed public ABI order conflict')
    tensors=by['inputs'].payload['tensors'];need([v['name'] for v in tensors]==['x','weight','bias'],'actual public input order conflict')
    expected={'x':(2,C,H,H),'weight':(O,C,1,1),'bias':(O,)}
    for v in tensors:
        sh=expected[v['name']];need(tuple(v['shape'])==sh and v['dtype']==dt and tuple(v['stride'])==tuple(math.prod(sh[i+1:]) for i in range(len(sh))),'public tensor shape/dtype/stride conflict')
    for key,rel in [('conv_impl','src/tileops/kernels/convolution/conv2d.py'),('conv_common','src/tileops/kernels/convolution/_common.py')]:need(by['source_hashes'].payload.get(rel)==by[key].receipt.sha256==hashlib.sha256(by[key].payload.encode()).hexdigest(),'hash-matched frozen wrapper identity required')
    need(len(by['resolved'].payload)==1 and by['resolved'].payload[0]['source_sha256']==by['conv_impl'].receipt.sha256 and by['resolved'].payload[0]['class'].endswith('.Conv2d1x1Kernel'),'resolved wrapper identity differs')
    wrapper=wrapper_graph(by)
    need(by['compile_input'].payload==by['generated'].payload and len(ll['reachable'])==1,'actual/generated source or helper closure conflict')
    need(by['environment'].payload.get('tilelang_version')=='0.1.13+maca.gitee99db66' and 'LLVM version 19.1.3' in by['extraction'].payload['tools']['dis']['version'],'compiler version outside domain')
    need(by['tl_swizzle_header'].receipt.sha256==hashlib.sha256(by['tl_swizzle_header'].payload.encode()).hexdigest()=='a6eb2beec1fcf353ecef286de31c06114a250894e6160fc1dfed8201e92a20dc','row swizzle helper identity conflict')
    g=[n for n in t['calls'] if name(n.func)=='T.gemm'];serial=[n for n in t['loops'] if n['kind']=='T.serial'];need(len(g)==len(serial)==1 and serial[0]['extent']==C//64 and [literal(v) for v in g[0].args[5:8]]==[64,64,64] and all(literal(g[0].args[i].args[0]) is False for i in (3,4)),'source NN matrix/K domain differs')
    need(not m['break_lines'] and len(m['barrier_lines'])==2*(C//64)+1 and all(t['buffers'][b]['shape']==(64,64) for b in ('weight_shared','data_shared','out_shared','out_local')),'native barrier/source shared tile inventory differs')
    arrays={a['buffer']:a for a in m['private_arrays']};need(arrays['out_local']['elements']==32 and arrays['A_local']['elements']==8 and arrays['B_local']['elements']==16,'native private fragment geometry differs')
    if ':core_compile_evidence_only' in bundle.identity.selected_evidence:need('frozen_source' not in {a.id for a in bundle.artifacts},'optional worker leaked into core-only evidence scope')
    if reference_required:
        f=json.loads(fixture_path(C,H,dt).read_text());need(f['schema']=='ts-c500.pointwise-compiler-contract/1','fixture schema conflict')
        need(dump_ast(by['tir'].payload)==f['TIR_AST'],'complete pointwise TIR math/control/address/view contract conflict')
        need(c_tokens(by['compile_input'].payload,m['symbol'])==f['C_tokens'],'complete actual C math/control/address contract conflict')
        need(native_graph(ll['reachable'][0])==f['native_graph'],'complete native typed CFG/precision/address contract conflict')
        need(re.sub(r'\s+',' ',by['host'].payload).strip()==f['host_source'],'complete host public ABI/alias/offset/guard conflict')
        need(wrapper==f['wrapper_AST'],'frozen wrapper source AST contract conflict')
    p={'bias_plan':bias_plan(ll),'dtype':dt,'batches':N,'channels':C,'outputs':O,'height':H,'spatial':H*H,'k_tiles':C//64,'tile_m':64,'tile_n':64,'tile_k':64,'grid':stages.core.grid}
    return (by,t,m,h,ll,r),p

def bias_plan(ll):
    """Actual scalar load/promotion reuse, derived from full SSA operands."""
    fn=ll['reachable'][0];defs={i['result']:i for i in fn['instructions'] if i['result']};formal=fn['parameters'][0]
    def bias_loads(value,seen=()):
        if value in seen:raise ValueError('pointwise bias dependency cycle')
        if value==formal:return {'pointer:'+formal}
        i=defs.get(value)
        if i is None:return set()
        if i['opcode']=='load':
            roots=set().union(*(bias_loads(o,seen+(value,)) for o in i['operands']))
            return {value} if 'pointer:'+formal in roots else set()
        if i['opcode'] not in {'getelementptr','bitcast','shl','zext','sext','trunc','call'}:return set()
        if i['opcode']=='call' and i['callees']!=('llvm.convert.from.fp16.f32',):return set()
        return set().union(*(bias_loads(o,seen+(value,)) for o in i['operands']))
    adds=[i for i in fn['instructions'] if i['opcode']=='fadd']
    need(len(adds)==32 and all(i['representation_type']=='float' for i in adds),'32 native scalar FP32 bias adds required')
    owners=[];value_ids=[]
    for start in range(0,32,4):
        group=[]
        for add in adds[start:start+4]:
            choices=[(v,bias_loads(v)) for v in add['operands']]
            valid=[(v,roots) for v,roots in choices if len(roots)==1 and not next(iter(roots)).startswith('pointer:')]
            need(len(valid)==1 and any(defs.get(v,{}).get('opcode')=='extractelement' for v,roots in choices if not roots),'native add does not pair one FP32 accumulator lane with a proved promoted bias load')
            group.append(valid[0])
        need(all(v==group[0] for v in group),'four output lanes do not share one source bias promotion')
        owners.append(next(iter(group[0][1])));value_ids.append(group[0][0])
    order=list(dict.fromkeys(owners));need(len(order) in (4,8),'actual bias scalar load count outside registered SSA reuse domain')
    for owner in order:
        groups=[i for i,x in enumerate(owners) if x==owner]
        need(len({g//4 for g in groups})==1,'bias reuse crosses different source output rows')
    return {'load_ids':order,'group_load_ids':owners,'promoted_value_ids':value_ids,'first_use_groups':[owners.index(v) for v in order],'scalar_loads_per_thread':len(order),'source_groups':8,'outputs_per_group':4,'scope':'native SSA load/promotion CSE only; not a target-timing inference'}
