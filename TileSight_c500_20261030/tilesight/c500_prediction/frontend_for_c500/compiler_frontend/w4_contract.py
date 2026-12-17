"""Actual original W4/FP16 decode+matrix compiler domain, no timing inputs."""
import ast,json,re,hashlib,math
from .contract_paths import CONTRACTS_DIR
from .parsers.static import tir_model,maca_model,host_model
from .parsers.stage_selection import select
from .depthwise_contract import dump_ast
from .parsers.static import UnsupportedSyntax
def need(ok,why):
    if not ok:raise UnsupportedSyntax("W4: "+why)
from .prod_contract import native_graph
from .additive_contract import c_tokens
from .literal_native_demands import function
from .native_loop_domains import prove_loop_domains
from .native_two_pass import prove_two_pass
from .register_audit import expected_native_type
RULE='m2.w4a16_decode_matrix/1'
VERSION='compiled-w4a16-decode-matrix/1'
def fixture_path(M,N,K):return CONTRACTS_DIR/f'w4a16_{M}_{N}_{K}.json'
def wrapper_graph(by):
    tree=ast.parse(by['w4_impl'].payload);cl=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='GemmW4A16Kernel');fn=next(n for n in cl.body if isinstance(n,ast.FunctionDef) and n.name=='forward')
    expected=ast.parse('''def forward(self, activation, packed_weight, weight_scale, weight_zero):
 compiled = _gemm_w4a16_kernel(self.m, self.n, self.k, self.dtype_str, self.group_size)(**self.config)
 return compiled(activation, packed_weight, weight_scale, weight_zero)
''').body[0]
    need(ast.dump(ast.Module(body=fn.body,type_ignores=[]),include_attributes=False)==ast.dump(ast.Module(body=expected.body,type_ignores=[]),include_attributes=False),'W4 wrapper compiled positional order differs')
    return ast.dump(fn,include_attributes=False)

def native_decode(by,ll,Ktiles):
    fn=ll['reachable'][0];defs={i['result']:i for i in fn['instructions'] if i['result']};loops=prove_loop_domains(function(by,fn))
    if loops.diagnostics and Ktiles==2:loops=prove_two_pass(function(by,fn))
    weights=dict(loops.block_multiplicity_envelope)
    need(not loops.diagnostics and all(type(v) is int for v in weights.values()),'W4 native loop multiplicity unresolved')
    subs=[i for i in fn['instructions'] if i['opcode']=='fsub'];muls=[i for i in fn['instructions'] if i['opcode']=='fmul'];need(len(subs)==len(muls)==32 and all(i['representation_type']=='half' for i in subs+muls),'W4 arithmetic is not the full 32 native half sub/mul chain per source K')
    def field(ident):
        i=defs[ident]
        if i['opcode']=='load' and i['representation_type']=='i32':return ident,0,0xffffffff,()
        if i['opcode'] not in {'and','lshr'} or len(i['operands'])!=1:raise ValueError('W4 nibble integer DAG is not a closed constant-mask/shift field')
        root,shift,mask,sites=field(i['operands'][0]);n=int(i['text'].rsplit(', ',1)[-1])
        if i['opcode']=='lshr':need(0<=n<32,'invalid nibble shift');shift+=n;mask >>= n
        else:mask &= n & 0xffffffff
        return root,shift,mask,sites+(i['id'],)
    groups={};mathids=set();casts=[];shifts=set();ands=set()
    for sub in subs:
        need(len(sub['operands'])==2,'native half subtract operands')
        nib=defs[sub['operands'][0]];zero=defs[sub['operands'][1]]
        need(nib['opcode']==zero['opcode']=='uitofp' and nib['representation_type']==zero['representation_type']=='half','W4 nibble/zero cast precision differs')
        root,shift,mask,sites=field(nib['operands'][0]);need(mask==15 and shift in range(0,32,4),'native nibble does not preserve one unsigned four-bit field')
        groups.setdefault(root,[]).append(shift)
        for ident in sites:
            (shifts if defs[ident]['opcode']=='lshr' else ands).add(ident)
        products=[i for i in muls if sub['id'] in i['operands']];need(len(products)==1,'native subtraction is not consumed by exactly one half multiplication');mathids|={sub['id'],products[0]['id']};casts.append(nib['id'])
    need(len(groups)==4 and all(sorted(v)==list(range(0,32,4)) for v in groups.values()),'complete four-byte/eight-nibble source chunks are not covered')
    need(len(shifts)==len(ands)==28 and sum(weights[i['block']] for i in subs)==32*Ktiles and sum(weights[i['block']] for i in muls)==32*Ktiles,'native decode field count/serial K normalization differs')
    mma=[i for i in fn['instructions'] if 'llvm.mxc.mma.f32.16x16x16f16' in i['callees']];need(sum(weights[i['block']] for i in mma)==8*Ktiles,'native matrix K16 composition differs')
    return {'shift_ids':tuple(i['id'] for i in fn['instructions'] if i['id'] in shifts),'and_ids':tuple(i['id'] for i in fn['instructions'] if i['id'] in ands),'nibble_cast_ids':tuple(casts),'half_math_ids':tuple(i['id'] for i in fn['instructions'] if i['id'] in mathids),'native_K_tiles':Ktiles,'bits_per_weight':4,'word_groups':4,'normalization_denominator':32,'shift_per_source_nibble':[7,8],'and_per_source_nibble':[7,8],'scope':'exact unsigned i32 field DAG, half sub/mul and proven literal loop multiplicity; no generic target intrinsic guess'}

def model(bundle,reference_required=True):
    need(bundle.status=='ready','W4 evidence reader is blocked');by={a.role:a for a in bundle.artifacts};by.update({a.id:a for a in bundle.artifacts});need('w4_impl' in by,'W4 hash-pinned wrapper missing')
    selected=select(bundle);need(len(selected.stages)==1,'W4 requires one actual core')
    t=tir_model(by['tir'].payload);m=maca_model(by['compile_input'].payload);h=host_model(by['host'].payload,m['symbol'],m['parameters']);ll={**selected.core.native,'reachable':tuple({**f,'instructions':[{**i,'representation_type':expected_native_type(i)} for i in f['instructions']]} for f in selected.core.native['reachable'])};r=by['actual_config'].payload['resources']
    activation=t['buffers'].get('activation');packed=t['buffers'].get('packed_weight');out=t['buffers'].get('output');need(activation and packed and out,'W4 typed public buffer signature missing');M,K=activation['shape'];N=packed['shape'][0]
    need((M,N,K) in ((64,64,128),(128,256,256)) and activation['dtype']==packed['dtype'].replace('uint8','float16')==out['dtype']=='float16','W4 original shape/storage domain')
    shapes={'activation':((M,K),'float16'),'packed_weight':((N,K//2),'uint8'),'weight_scale':((N,K//128),'float32'),'weight_zero':((N,K//128),'uint8'),'output':((M,N),'float16')}
    for ident,(shape,dtype) in shapes.items():need(t['buffers'][ident]['shape']==shape and t['buffers'][ident]['dtype']==dtype,'W4 exact typed core/public extent differs: '+ident)
    tensors=by['inputs'].payload['tensors'];need([v['name'] for v in tensors]==['activation','packed_weight','weight_scale','weight_zero'],'W4 actual public order differs')
    for v in tensors:
        shape,dtype=shapes[v['name']];need(tuple(v['shape'])==shape and v['dtype']==dtype and tuple(v['stride'])==tuple(math.prod(shape[i+1:]) for i in range(len(shape))),'W4 public shape/dtype/stride differs')
    need(selected.core.grid==(N//32,M//16,1) and selected.core.block==(128,1,1) and h['bindings']==(('activation','activation',0),('output','output',1),('packed_weight','packed_weight',2),('weight_scale','weight_scale',3),('weight_zero','weight_zero',4)),'W4 launch or host pointer positions differ')
    need(len(m['barrier_lines'])==(2 if K==128 else 3),'W4 native source barrier sites differ')
    rel='src/tileops/kernels/gemm/w4a16.py';need(by['source_hashes'].payload.get(rel)==by['w4_impl'].receipt.sha256==hashlib.sha256(by['w4_impl'].payload.encode()).hexdigest() and len(by['resolved'].payload)==1 and by['resolved'].payload[0]['class'].endswith('.GemmW4A16Kernel') and by['resolved'].payload[0]['source_sha256']==by['w4_impl'].receipt.sha256,'W4 frozen wrapper identity conflict')
    wrapper=wrapper_graph(by);need('target datalayout = \"e-' in by['llvm'].payload and '\"target-cpu\"=\"xcore1000\"' in by['llvm'].payload,'little-endian target data layout or xcore1000 identity differs')
    need(by['compile_input'].payload==by['generated'].payload and len(ll['reachable'])==1,'W4 compile-input/generated/helper conflict')
    need(by['environment'].payload.get('tilelang_version')=='0.1.13+maca.gitee99db66' and 'LLVM version 19.1.3' in by['extraction'].payload['tools']['dis']['version'],'W4 compiler version outside domain')
    if reference_required:
        f=json.loads(fixture_path(M,N,K).read_text());need(f['schema']=='ts-c500.w4-compiler-contract/1','W4 fixture version conflict')
        need(dump_ast(by['tir'].payload)==f['TIR_AST'],'complete W4 TIR math/control/quantization/shape contract conflict');need(c_tokens(by['compile_input'].payload,m['symbol'])==f['C_tokens'],'complete actual W4 MACA math/control/address contract conflict');need(native_graph(ll['reachable'][0])==f['native_graph'],'complete W4 LLVM CFG/SSA/type/helper contract conflict');need(re.sub(r'\s+',' ',by['host'].payload).strip()==f['host_source'] and wrapper==f['wrapper_AST'],'complete W4 host/wrapper ABI conflict')
    p={'m':M,'n':N,'k':K,'k_tiles':K//128,'grid':selected.core.grid,'decode':native_decode(by,ll,K//128)}
    return (by,t,m,h,ll,r),p
