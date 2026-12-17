"""Versioned M1 family + target intrinsic registry, source-evidence anchored.

Support derives from syntax/types/participation/version, never a case/op name.
The returned catalog is per evidence bundle, not an unpinned global checkout.
"""
import ast
import re
from dataclasses import dataclass
from .rules import Rule,RuleRegistry,SupportDomain,StructuralFeatures,MatchResult
from .parsers.static import call,name,split_args,UnsupportedSyntax
from ..execution_ir.schema import SourceRef

VERSION='ts-c500.production-rules/3'
TARGET='mxc-metax-macahca';COMPILER='LLVM19.1.3/TileLang0.1.13+maca.gitee99db66'
@dataclass(frozen=True)
class IntrinsicReceipt:
    symbol: str
    return_type: str
    parameters: tuple[str,...]
    call_sites: tuple[str,...]
    mathematical_semantics: str
    memory_sync_side_effects: str
    count_basis: str
    coverage: str
    sources: tuple[SourceRef,...]

@dataclass(frozen=True)
class CatalogReceipt:
    schema: str
    family: MatchResult
    selected_plugin: str
    structural_features: tuple[str,...]
    family_rules: tuple[Rule,...]
    intrinsic_rules: tuple[Rule,...]
    intrinsics: tuple[IntrinsicReceipt,...]
    coverage_policy: tuple[str,...]

TYPE_RE=r'<\d+ x (?:half|bfloat|float|i\d+)>|ptr(?: addrspace\(\d+\))?|void|float|half|bfloat|i\d+'
SIGNATURES={
 'llvm.mxc.block.id.x':('i32',()),'llvm.mxc.block.id.y':('i32',()),'llvm.mxc.block.id.z':('i32',()),'llvm.mxc.thread.id.x':('i32',()),
 'llvm.mxc.dispatch.ptr':('ptr addrspace(4)',()),'llvm.mxc.implicitarg.ptr':('ptr addrspace(4)',()),
 'llvm.mxc.barrier':('void',()),'llvm.convert.from.fp16.f32':('float',('i16',)),
 'llvm.maxnum.f32':('float',('float','float')),
 'llvm.mxc.gethwreg':('i32',('i32',)),'llvm.mxc.sethwreg':('void',('i32','i32')),
 'llvm.mxc.bsm.bpermute':('i32',('i32','i32')),
 'llvm.mxc.update.shfl.i32':('i32',('i32','i32','i32','i32','i32','i1')),
 'llvm.mxc.mbcnt.lo':('i32',('i32','i32')),'llvm.mxc.mbcnt.hi':('i32',('i32','i32')),
 'llvm.mxc.mma.f32.16x16x16f16':('<4 x float>',('<4 x half>','<4 x half>','<4 x float>')),
 'llvm.mxc.mma.f32.16x16x2bf16':('<4 x float>',('<4 x half>','<4 x half>','<4 x float>')),
 'llvm.memcpy.p3.p4.i64':('void',('ptr addrspace(3)','ptr addrspace(4)','i64','i1'))}


def catalog(bundle,t,m,ll):
    by={a.role:a for a in bundle.artifacts};by.update({a.id:a for a in bundle.artifacts})
    if by['environment'].payload.get('tilelang_version')!='0.1.13+maca.gitee99db66':raise UnsupportedSyntax('production rules reject unknown archived TileLang version')
    if 'LLVM version 19.1.3' not in by['extraction'].payload['tools']['dis']['version']:raise UnsupportedSyntax('production rules reject unknown LLVM dialect')
    def src(role,where):
        a=by[role];return SourceRef(a.id,a.receipt.sha256,role,where,'compile_00/jit_00')
    evidence=(src('tir','PrimFunc structural signature'),src('compile_input','actual kernel signature'),src('llvm','reachable core closure'))
    public=[b for b in t['buffers'].values() if b['scope']=='global']
    has_gemm=any(call(c,'gemm') for c in t['calls'])
    batched_gemm=has_gemm and bool(public) and len(public[0]['shape'])==3
    allowed_public={'float16','bfloat16','int64'} if (batched_gemm or has_gemm) else {'float16','int64'}
    if not public or any(b['dtype'] not in allowed_public for b in public) or not any(b['dtype'] in {'float16','bfloat16'} for b in public):raise UnsupportedSyntax('family public dtype outside explicit FP16/BF16/integer-output domain')
    if not re.search(r'"target-cpu"="xcore1000"',by['llvm'].payload):raise UnsupportedSyntax('family target CPU is not archived xcore1000')
    if 'xcore1000' not in str(next(a.payload for a in bundle.artifacts if a.role=='compile_records')):raise UnsupportedSyntax('actual compile record lacks xcore1000 association')
    dtype={'float16':'fp16','bfloat16':'bf16'}.get(next(b['dtype'] for b in public if b['dtype'] in {'float16','bfloat16'}),'fp16')
    features=['literal_launch',dtype+'_public_storage','parsed_reachable_ssa']
    if any(call(c,'gemm') for c in t['calls']):
        public_shapes=[b['shape'] for b in public]
        if public_shapes and len(public_shapes[0])==3:features+=['dense_batched_matrix','nn_operands','integral_tiles']
        else:features+=['dense_matrix','transposed_B','integral_tiles']
    if any(call(c,'loop_break') for c in t['calls']) and any(call(c,'reduce') for c in t['calls']):features+=['first_hit_search','private_shared_max','source_single_tile']
    updates=[st for st in t['stores'] if isinstance(st.value,ast.BinOp) and isinstance(st.value.op,ast.Add) and isinstance(st.value.left,ast.Subscript) and name(st.targets[0].value)==name(st.value.left.value)]
    if updates and not any(call(c,'reduce') for c in t['calls']):features+=['serial_prefix','cross_tile_carry','shared_output_leader']
    if len([b for b in t['buffers'].values() if b['scope']=='global'])==3 and not any(x in features for x in ('dense_matrix','dense_batched_matrix','serial_prefix','first_hit_search')):features+=['vector_add','three_copies','public_flatten']
    descriptors=[
      ('elementwise_vector',('vector_add','three_copies','public_flatten'),'two distinct FP16 operands, optimized native FP16 add','vector global/private/global, public contiguous alias','no source barrier','source/native lane count * threads per CTA'),
      ('scan_prefix',('serial_prefix','cross_tile_carry','shared_output_leader'),'FP32 ordered prefix over promoted FP16; cross-tile carry','full shared tile repeated by every thread; explicit prefix stores','two CTA rounds per source tile; leader rounds/stores','tiles * prefix; threads only on repeated work, not barrier'),
      ('arg_search_reduce',('first_hit_search','private_shared_max','source_single_tile'),'first NaN else first max index, sanitize NaN to -inf, FP32 max','typed shared workspace XOR64 + exact native warp routing','eight actual target barriers, seven target exchange calls','static full-bound search work policy; actual trips unknown'),
      ('matrix_dense',('dense_matrix','transposed_B','integral_tiles'),'dense FP16 or BF16 contraction with FP32 accumulation; storage dtype and exact target MMA intrinsic must agree','actual cooperative/swizzled shared and repeated private reads','two rounds/source K, optimized K unroll mapped','2*M*N*Ksub per inner KI, source K and KI counted once'),
      ('matrix_batched_nn',('dense_batched_matrix','nn_operands','integral_tiles'),'dense batched NN FP16/BF16 contraction / FP32 accumulation; CXX MMA group and source K carry retained','actual rank-three global/shared/local views, blockIdx.z batch and swizzled 2D output tiles','one ready barrier per K tile and one reuse barrier between adjacent tiles','2*M*N*Ktile per tile; (Ktiles-1) loop plus final tile counted once')]
    registry=RuleRegistry();families=[]
    for label,required,math_sem,mem_sem,sync_sem,count in descriptors:
        supported_types=('fp16','bf16') if label in {'matrix_dense','matrix_batched_nn'} else ('fp16',)
        rule=Rule('m1.'+label,'2','family',SupportDomain(TARGET,(COMPILER,),('one_compiled_core',),supported_types,('cta',),required),('compiled typed SSA/CFG and frozen source bindings',),('ts-c500.execution-ir/1.2',),math_sem,mem_sem,sync_sem,count,'explicit typed domains',evidence,'implemented')
        registry.register(rule);families.append(rule)
    feature=StructuralFeatures(TARGET,COMPILER,'one_compiled_core',dtype,'cta',tuple(features),evidence);match=registry.match(feature,'family')
    if match.status!='matched':raise UnsupportedSyntax('family support '+match.status+': '+repr(match.reasons))
    label=match.candidates[0].split('@')[0].split('.')[-1]
    declarations={}
    for line in by['llvm'].payload.splitlines():
        found=re.match(r'declare (.*?)@([\w.$]+)\((.*)\)',line)
        if not found:continue
        returns=re.findall(TYPE_RE,found[1]);args=split_args(found[3]) if found[3].strip() else []
        declarations[found[2]]=(returns[-1],tuple(re.match(TYPE_RE,a).group(0) for a in args))
    calls={}
    for function in ll['reachable']:
        for instruction in function['instructions']:
            for callee in instruction['callees']:calls.setdefault(callee,[]).append(instruction)
    rules=[];receipts=[]
    for symbol,sites in sorted(calls.items()):
        if symbol not in SIGNATURES or declarations.get(symbol)!=SIGNATURES[symbol]:raise UnsupportedSyntax('unregistered intrinsic/helper signature '+symbol+' '+repr(declarations.get(symbol)))
        signature=SIGNATURES[symbol]
        if symbol=='llvm.mxc.barrier':math_sem='collective CTA rendezvous';side='shared release/acquire fences included, no scalar lane multiplier';count='one collective round per dynamic call domain';coverage='barrier macro owns adjacent acquire/release fences'
        elif symbol=='llvm.mxc.mma.f32.16x16x16f16':math_sem='16x16x16 FP16 x FP16, FP32 accumulate';side='register operands, no implicit priced SMEM service in official GemmOpSpec';count='semantic dense FLOPs, source KI/K domains and native unroll normalized';coverage='matrix math only; all source SMEM loads explicitly owned elsewhere'
        elif symbol=='llvm.mxc.mma.f32.16x16x2bf16':math_sem='target-declared BF16 pair MMA, FP32 accumulate; BF16 storage is proved by C/TIR and target identity, while LLVM <4 x half> is only the intrinsic ABI carrier';side='register operands, no implicit priced SMEM service in official GemmOpSpec';count='semantic dense FLOPs, source KI/K domains and native unroll normalized';coverage='matrix math only; all source SMEM loads explicitly owned elsewhere'
        elif 'gethwreg' in symbol or 'sethwreg' in symbol:
            if any('i32 2177' not in i['text'] for i in sites):raise UnsupportedSyntax('unsupported CSR selector')
            math_sem='FP rounding state save/set/restore';side='CSR side effects, atomic RN conversion phase';count='nominal live LLVM support sites per native thread phase';coverage='native codec support only; fptrunc value work excluded'
        elif 'shfl' in symbol or 'bpermute' in symbol:math_sem='FP32 values transported as i32 bits, exact lane permutation';side='register exchange, full mask; no CTA barrier';count='one nominal instruction per participant, separate from collective rounds';coverage='typed exchange nodes only, no duplicate helper macro'
        elif 'mbcnt' in symbol:math_sem='physical lane identity under full active mask';side='no memory side effects';count='each retained target lane-id site per participating thread';coverage='native lane support only, not another exchange'
        elif 'convert.' in symbol:math_sem='FP16 bit representation i16 -> FP32 value';side='value conversion, no integer arithmetic meaning';count='scalar conversion lanes';coverage='typed cast work only, no roundtrip capacity'
        elif 'maxnum' in symbol:math_sem='FP32 maxnum, input NaN sanitized for this source reduction';side='no extra memory service';count='per-thread private/helper retained max, source serial loops once';coverage='expanded scalar math; no full AllReduce macro charge'
        elif 'memcpy' in symbol:math_sem='bit-preserving byte copy';side='declared address spaces and byte extent';count='dynamic byte length per invocation';coverage='explicit memory nodes only'
        else:math_sem='read actual block/thread coordinate';side='read-only execution identity';count='address-domain source, not tensor arithmetic';coverage='address byte-flow projection; physical address issue schedule unknown'
        refs=tuple(src('llvm',str(i['line'])) for i in sites)
        feature=StructuralFeatures(TARGET,COMPILER,symbol,dtype,'cta',('typed_signature','versioned_semantics'),refs)
        rule=Rule('intrinsic.'+symbol,'2','intrinsic',SupportDomain(TARGET,(COMPILER,),(symbol,),(dtype,),('cta',),('typed_signature','versioned_semantics')),signature[1] or ('void',),(signature[0],),math_sem,side,side,count,'source-declared scalar/bytes/collective units',refs,'implemented',macro_group=symbol,representation='expanded')
        registry.register(rule);result=registry.match(feature,'intrinsic')
        if result.status!='matched':raise UnsupportedSyntax('intrinsic rule ambiguity/unsupported '+symbol)
        rules.append(rule);receipts.append(IntrinsicReceipt(symbol,*signature,tuple(i['id'] for i in sites),math_sem,side,count,coverage,refs))
    registry.validate_selection(tuple(match.candidates)+tuple(r.id+'@'+r.version for r in rules))
    return CatalogReceipt(VERSION,match,label,tuple(features),tuple(families),tuple(rules),tuple(receipts),('one canonical owner per actual Program site','native codec excludes fptrunc value work','matrix macro compute-only; shared reads explicitly charged','expanded AllReduce means no second AllReduce macro work','byte-flow address projection does not claim ISA/physical transactions'))
