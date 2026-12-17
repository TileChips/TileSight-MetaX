"""Real packed-uint4 decode -> typed FP16 weights -> FP32 MMA carry."""
from dataclasses import replace
import json
from .compiled import Assembly,c,s,e
from .refinements import flat_address,add_codec
from ..w4_contract import model,RULE,VERSION as FRONTEND_VERSION
from ..parsers.copy_sites import vector_copy_sites
from ..production_rules import CatalogReceipt,TARGET,COMPILER
from ..rules import Rule,RuleRegistry,SupportDomain,StructuralFeatures
from ...execution_ir.schema import *
from ...execution_ir.validation import validate_ir

def extract(bundle):
    data,p=model(bundle);by,t,m,h,ll,r=data;a=Assembly(bundle,data);K=p['k_tiles'];M=p['m'];N=p['n'];Kdim=p['k']
    # No public datatype is coerced into the dense matrix allowlist. The
    # uint8/FP32 inputs and all true staging/decode buffers remain typed.
    for ident,shape,dt in [('A_local',(4,),'fp16'),('B_local',(4,),'fp16'),('output_local_cast',(4,),'fp16'),('scale_word',(1,),'fp32'),('zero_word',(1,),'u8'),('nibble_word',(1,),'u8'),('nibble_half',(1,),'fp16'),('centered_half',(1,),'fp16')]:a.buffer(ident,shape,dt,'private')
    for ident,kind,n,dim in [('kk','serial',K,'source_K128'),('chunk','serial',4,'native_decode_chunks'),('v','serial',8,'source_decode_nibbles'),('i','vector',2,'activation_uint4_groups'),('output_lane','vector',4,'native_output_half_lanes'),('metadata_lane','parallel_group',32,'threadIdx.x')]:
        iterator='tx' if ident=='metadata_lane' else ident
        if ident!='metadata_lane':a.sym(ident,'i64','root','loop' if kind=='serial' else 'lane')
        a.domain(ident+'_domain','root',kind,iterator,n,dim,'actual metadata subset tx<32' if ident=='metadata_lane' else 'original source/native domain, counted exactly once')
    # Scope dimensions of metadata_lane and threads are identical by design;
    # every individual work record chooses exactly one of those domains.
    normal=('threads',);kd=normal+('kk_domain',);decode=kd+('chunk_domain',);nibbles=decode+('v_domain',)
    rows=vector_copy_sites(by['compile_input'].payload)
    xa=next(v for v in rows if v['right'] and v['right']['buffer']=='activation');xd=next(v for v in rows if v['left'] and v['left']['buffer']=='activation_shared')
    pw=next(v for v in rows if v['left'] and v['right'] and v['right']['buffer']=='packed_weight')
    packed=next(v for v in rows if v['left'] and v['right'] and v['left']['buffer']=='packed_local')
    dequant=next(v for v in rows if v['left'] and v['right'] and v['left']['buffer']=='weight_shared')
    fa=next(v for v in rows if v['left'] and v['right'] and v['left']['buffer']=='A_local');fb=next(v for v in rows if v['left'] and v['right'] and v['left']['buffer']=='B_local');out=next(v for v in rows if v['left'] and v['right'] and v['left']['buffer']=='output')
    def move(ident,src,dst,so,do,amount,ds,line):return a.node(ident,'write' if dst=='output' else 'read',sources=a.src('compile_input',line)+a.src('llvm','complete typed GEP/memory closure'),address=flat_address(a,src,so),destination_address=flat_address(a,dst,do),buffer_reads=(src,),buffer_writes=(dst,),work=a.work(amount,'bytes',ds),semantic_role='actual lowered transfer, typed packed/scale/zero/half endpoints')
    native=[i for f in ll['reachable'] for i in f['instructions']];bars=[i for i in native if 'llvm.mxc.barrier' in i['callees']]
    init=a.math('initialize_output',c(0.,'fp32'),(),('output_local',),domains=normal+('output_lane_domain',),dest_indices=(s('output_lane'),))
    zero=a.node('initialize_output_lanes','vector',children=(init,),domain='output_lane_domain')
    loadx=move('load_activation','activation','activation_shared_1',xa['right']['offset'],xd['left']['offset'],16,kd+('i_domain',),xa['line']);xs=a.node('activation_copy_groups','vector',children=(loadx,),domain='i_domain')
    loadp=move('load_packed_weight','packed_weight','packed_weight_shared',pw['right']['offset'],pw['left']['offset'],16,kd,pw['line'])
    metaglobal=e('add',e('mul',e('add',e('mul',s('bx'),c(32)),s('tx')),c(K)),s('kk'))
    metas=('kk_domain','metadata_lane_domain')
    scale=move('load_weight_scale','weight_scale','weight_scale_shared',metaglobal,s('tx'),4,metas,'actual FP32 metadata load tx<32')
    zer=move('load_weight_zero','weight_zero','weight_zero_shared',metaglobal,s('tx'),1,metas,'actual uint8 metadata load tx<32')
    leaders=a.node('metadata_leaders','if',children=(scale,zer),condition=e('lt',s('tx'),c(32),dtype='bool'))
    meta_bar_index=0 if K==1 else 1
    meta_ready=a.sync('metadata_ready',bars[meta_bar_index]['line'],('kk_domain',))
    scaleidx=e('add',e('mul',s('chunk'),c(8)),e('floordiv',s('tx'),c(16)))
    readscale=move('read_scale','weight_scale_shared','scale_word',scaleidx,c(0),4,decode,'native shared scale row, repeated by sixteen lanes')
    readzero=move('read_zero','weight_zero_shared','zero_word',scaleidx,c(0),1,decode,'native shared zero row, repeated by sixteen lanes')
    castscale=a.math('round_scale_half',e('cast',a.load('scale_word'),dtype='fp16'),('scale_word',),('scale_local',),domains=decode)
    castzero=a.math('convert_zero_half',e('cast',a.load('zero_word'),dtype='fp16'),('zero_word',),('zero_local',),domains=decode)
    readpacked=move('read_packed_word','packed_weight_shared','packed_local',packed['right']['offset'],c(0),4,decode,packed['line'])
    byte=a.load('packed_local',(e('floordiv',s('v'),c(2)),));shift=e('cast',e('mul',e('mod',s('v'),c(2)),c(4)),dtype='u8')
    nibble=e('bit_and',e('shift_right',byte,shift,dtype='u8'),c(15,'u8'),dtype='u8')
    unpack=a.math('extract_unsigned_nibble',nibble,('packed_local',),('nibble_word',),domains=nibbles,role='full source unsigned byte/nibble semantics; LLVM i32 word extraction and constant elimination attached explicitly')
    byid={i['id']:i for i in native};primitives=[]
    for key,op in [('shift_ids','shift_right'),('and_ids','bit_and')]:
        refs=tuple(a.src('llvm',byid[id]['line'])[0] for id in p['decode'][key])
        primitives.append(PrimitiveWork('w4_'+op,op,'i32','fp32','cuda',7,8,'scalar_instruction_equivalent',refs,'28 actual native sites per entered K, normalized across 4 chunks×8 retained source nibbles; no address/control work included','literal K and full fixed decode traversal',c(28*K),0.))
    node=a.nodes[-1];a.nodes[-1]=replace(node,primitive_work=tuple(primitives),types=MathTypes('u8','u8','i32 word field; source byte view retained','i32','fp32','unsigned four-bit extraction; compiler constants eliminated'))
    promote=a.math('nibble_to_half',e('cast',a.load('nibble_word'),dtype='fp16'),('nibble_word',),('nibble_half',),domains=nibbles)
    sub=a.math('subtract_zero',e('sub',a.load('nibble_half'),a.load('zero_local'),dtype='fp16'),('nibble_half','zero_local'),('centered_half',),domains=nibbles)
    mul=a.math('scale_weight',e('mul',a.load('centered_half'),a.load('scale_local'),dtype='fp16'),('centered_half','scale_local'),('dequantized_local',),domains=nibbles,dest_indices=(s('v'),))
    for ident in (sub,mul):
        node=next(n for n in a.nodes if n.id==ident);a.nodes[a.nodes.index(node)]=replace(node,types=replace(node.types,llvm_representation='half',execution_work='fp16'))
    nibbleloop=a.node('decode_nibbles','for',children=(unpack,promote,sub,mul),domain='v_domain')
    storeweights=move('write_decoded_weights','dequantized_local','weight_shared_1',c(0),dequant['left']['offset'],16,decode,dequant['line'])
    chunkloop=a.node('decode_chunks','for',children=(readscale,readzero,castscale,castzero,readpacked,nibbleloop,storeweights),domain='chunk_domain')
    decodedready=a.sync('decoded_operands_ready',bars[-1]['line'],('kk_domain',))
    a.sym('ki','i64','root','loop');a.domain('ki_domain','root','serial','ki',8,'native_K16','eight true 16-wide MMA slices per original K128')
    ads=kd+('ki_domain',)
    reada=move('read_A_fragment','activation_shared_1','A_local',fa['right']['offset'],c(0),8,ads,fa['line']);readb=move('read_B_fragment','weight_shared_1','B_local',fb['right']['offset'],c(0),8,ads,fb['line'])
    matrix=a.node('matrix_contract','macro',expression=Expr('gemm','fp32'),buffer_reads=('A_local','B_local','output_local'),buffer_writes=('output_local',),matrix=MatrixOperation(16,32,16,False,True,'fp16','fp32','activation NN rows and dequantized transposed N×K weight; exact actual fragment K16 composition'),types=MathTypes('fp32','fp32','<4 x float>','tensor_fma','fp16','FP32 accumulation'),work=a.work(2*16*32*16,'semantic_flops',('kk_domain','ki_domain')),semantic_role='matrix_explicit_physical_operands')
    inner=a.node('matrix_K16_loop','for',children=(reada,readb,matrix),domain='ki_domain')
    body=[xs,loadp,leaders,meta_ready,chunkloop,decodedready,inner]
    if K>1:body.insert(0,a.sync('reuse_operands',bars[0]['line'],('kk_domain',)))
    outer=a.node('K128_loop','for',children=tuple(body),domain='kk_domain')
    a.deps.extend((Dependency('matrix_K16_carry','carry',matrix,matrix,None,inner,1,a.source_all()),Dependency('matrix_K128_carry','carry',matrix,matrix,None,outer,1,a.source_all())))
    rounding=a.math('round_output',e('cast',a.load('output_local',(s('output_lane'),)),dtype='fp16'),('output_local',),('output_local_cast',),domains=normal+('output_lane_domain',),dest_indices=(s('output_lane'),))
    rounded=a.node('round_output_lanes','vector',children=(rounding,),domain='output_lane_domain')
    store=move('store_output','output_local_cast','output',c(0),out['left']['offset'],8,normal,out['line'])
    support=add_codec(a,'root',normal)
    root=a.node('thread_region','parallel',children=(zero,outer,rounded,store,support),domain='threads')
    a.links.extend((Alignment('W4_native_decode','expanded',a.source_all(),(unpack,promote,sub,mul,chunkloop),json.dumps(p['decode'],sort_keys=True)),Alignment('W4_mathematical_storage_execution','lowered',a.source_all(),(matrix,sub,mul,castscale,castzero),'actual FP16 scale/zero/nibble/subtract/multiply before FP16 MMA inputs, FP32 MMA carry and output rounding; uint8 packed storage and i32 field carrier are separate; eliminated nibble constants are not recharged'),Alignment('W4_native_memory_sync','lowered',a.source_all(),tuple(n.id for n in a.nodes),json.dumps({'metadata_participants':32,'decoder_threads':128,'chunks_per_K':4,'nibbles_per_chunk':8,'group_size':128,'activation_global_bytes_per_K':4096,'packed_global_bytes_per_K':2048,'scale_global_bytes_per_K':128,'zero_global_bytes_per_K':32,'decoded_weight_shared_bytes_per_K':8192,'scale_shared_issued_bytes_per_K':2048,'zero_shared_issued_bytes_per_K':512,'A_fragment_issued_bytes_per_K':8192,'B_fragment_issued_bytes_per_K':8192,'barrier_rounds':2 if K==1 else 3*K},sort_keys=True))))
    ir=a.finish((root,),'w4a16_decode_matrix');ir=replace(ir,schema='ts-c500.execution-ir/1.3',frontend_version=FRONTEND_VERSION,rule_versions=(RULE,));validate_ir(ir)
    feats=('single_core','uint4_low_high_order','group128_scale_zero','true_half_sub_mul','explicit_decode_shared','K16_FP32_MMA_carry','native_nibble_constant_elimination');signature=f'w4a16:{M}:{N}:{Kdim}'
    rule=Rule('m2.w4a16_decode_matrix','1','family',SupportDomain(TARGET,(COMPILER,),(signature,),('fp16',),('cta',),feats),('fp16','u8','fp32','u8'),('fp16',),'four-bit unsigned low/high unpack, half scale/zero/dequant arithmetic, FP32 matrix accumulation','real global packed/scale/zero and shared/private decode paths plus native fragment layout; all datatypes retained','32-lane metadata stores followed by all-thread decode and true native barrier phases','source K128×chunk4×nibble8 retained, native K16×8 and copy/vector/thread domains distinct; bit instructions normalized from full SSA','fixed official scalar/matrix/codec proxies, actual half math/native word bit operations split; no target-time fitting',a.source_all(),'implemented');reg=RuleRegistry();reg.register(rule);match=reg.match(StructuralFeatures(TARGET,COMPILER,signature,'fp16','cta',feats,a.source_all()),'family')
    return ir,CatalogReceipt('ts-c500.production-rules/3',match,'w4a16_decode_matrix',feats,(rule,),(),(),('original shape/group-size domain; physical cache/bank/transaction and final ISA costs not certified','integer field constants normalized from closed complete SSA; no duplicated generic source operation count','metadata/input values not recovered; full uint8/FP32/FP16 value semantics retained without reading tensor archives'))
