"""Compiled structural refinements for explicit copies/codec/native helper flow."""
from dataclasses import replace
import ast
from .compiled import c,s,e,need,SIZE,DT,CT,product,basename
from ..parsers.static import literal,call,name
from ..parsers.native_support import codec_slice
from ...execution_ir.schema import *

def add_codec(a,scope,domains):
    native=[i for f in a.ll['reachable'] for i in f['instructions']];support=codec_slice(native)
    need(support,'FP32->FP16 native conversion support slice missing')
    token=a.buffer('rounding_state_token',(1,),'i32','private',sources=a.src('llvm',support[0]['line']))
    operation=NativeSupport('fp16_round_pack_csr',tuple(i['id'] for i in support),len(support),'per native scalar thread invocation in this output conversion phase','c500.native_codec.fp32_proxy/1',('read/save rounding state','set required RN mode','pack result representation','restore rounding state'))
    return a.node('rounding_support','macro',scope,sources=tuple(a.src('llvm',i['line'])[0] for i in support),buffer_writes=(token.id,),work=a.work(len(support),'scalar_evaluations',domains),native_support=operation,types=MathTypes('i32','i32','native CSR/packed integers','native codec instructions','fp32','explicit positive capacity proxy; not final ISA'),semantic_role='native_conversion_support_explicit')

def add_bf16_codec(a,scope,domains):
    from ..parsers.native_support import bf16_round_pack_slice
    native=[i for f in a.ll['reachable'] for i in f['instructions']]
    accum=[x for x in a.m['private_arrays'] if x['buffer']=='c_local' and x['ctype']=='float']
    need(len(accum)==1,'BF16 output conversion must have one source FP32 accumulator array')
    expected_lanes=accum[0]['elements']
    support=bf16_round_pack_slice(native,expected_lanes=expected_lanes)
    need(support,'closed FP32->BF16 RN/NaN/pack slice does not cover the source FP32 accumulator lanes')
    # This is a typed bookkeeping token for the closed conversion macro, not
    # numerical state or a priced memory operation. Keep it in the official
    # builder's supported scalar storage set (u64 is not a Program dtype).
    token=a.buffer('bf16_rounding_state_token',(1,),'i32','private',sources=a.src('llvm',support[0]['line']))
    operation=NativeSupport('bf16_rn_round_pack',tuple(i['id'] for i in support),len(support),'per native scalar thread across '+str(expected_lanes)+' source FP32 accumulator lanes','c500.native_bf16_round_pack_proxy/2',('unordered NaN test and source canonicalization','round-to-nearest-even bias and retained-bit adjustment','high-word BF16 extraction','paired-halfword packing; global store remains separately owned'))
    return a.node('rounding_support','macro',scope,sources=tuple(a.src('llvm',i['line'])[0] for i in support),buffer_writes=(token.id,),work=a.work(len(support),'scalar_evaluations',domains),native_support=operation,types=MathTypes('i32/u32/i64','fp32/fp16/bf16','actual LLVM integer/float carriers','native BF16 codec instructions','fp32','explicit positive proxy for closed source helper; not final ISA'),semantic_role='native_bf16_conversion_support_explicit')

def scan(a):
    t=a.t
    updates=[x for x in t['stores'] if hasattr(x.value,'left') and name(x.targets[0].value)==name(x.value.left.value)]
    need(len(updates)==1,'one additive prefix recurrence');update=updates[0]
    acc=name(update.targets[0].value);tile_f32=name(update.value.right.value)
    containing=sorted([loop for loop in t['loops'] if loop['kind']=='range' and loop['line']<update.lineno<=loop['end_line']],key=lambda l:l['line'])
    need(len(containing)==2,'tile/prefix serial loops');tiles,width=[x['extent'] for x in containing]
    x,y=[k for k,b in t['buffers'].items() if b['scope']=='global']
    promote=next(st for st in t['stores'] if name(st.targets[0].value)==tile_f32 and call(st.value,'Cast'));shared=name(promote.value.args[1].value)
    out_f32=next(name(st.targets[0].value) for st in t['stores'] if basename(st.value)==acc and name(st.targets[0].value)!=acc)
    round_store=next(st for st in t['stores'] if call(st.value,'Cast') and basename(st.value.args[1])==out_f32);sharedout=name(round_store.targets[0].value)
    need(a.m['threads']==width and t['buffers'][x]['shape'][1]==tiles*width,'source scan shape/threads')
    native=[i for f in a.ll['reachable'] for i in f['instructions']];bars=[i for i in native if 'llvm.mxc.barrier' in i['callees']];adds=[i for i in native if i['opcode']=='fadd']
    need(len(bars)==2 and len(adds)==width and all(adds[j-1]['result'] in adds[j]['operands'] for j in range(1,width)),'compiled prefix/barrier proof')
    need(any(i['opcode']=='phi' and adds[-1]['result'] in i['operands'] for i in native),'native outer carry')
    ts=a.scope('tile_scope','root','loop');ps=a.scope('prefix_scope',ts,'loop');a.sym('tile','i64',ts,'loop');a.sym('j','i64',ps,'loop');a.sym('v','i64',ts,'lane')
    a.domain('tiles',ts,'serial','tile',tiles,'serial_tile','ordered cross-tile carry');a.domain('prefix',ps,'serial','j',width,'serial_prefix','dependent scalar steps');a.domain('phase_lanes',ts,'vector','v',width,'unrolled_conversion','every source element, native conversion lane normalization')
    # Expanded logical per-thread half tile is a proved scalarized view of the
    # MACA half[8] staging array reused over 16 groups, not physical allocation.
    half=a.buffer('tile_half_view',(width,),'fp16','private',sources=a.src('compile_input','shared_in_local_cast vector groups'))
    base=(s('bx'),e('add',e('mul',s('tile'),c(width)),s('tx')))
    body=[a.move('global_to_shared',x,shared,2,('threads','tiles'),ts,source_indices=base,dest_indices=(c(0),s('tx'))),a.sync('shared_ready',bars[0]['line'],('tiles',),ts)]
    body.append(a.move('shared_to_private',shared,half.id,width*2,('tiles','threads'),ts,source_indices=(c(0),c(0)),role='full tile read by every thread, scalarized staging view'))
    cast=a.math('promote_tile',e('cast',a.load(half.id,(s('v'),)),dtype='fp32'),(half.id,),(tile_f32,),domains=('tiles','threads','phase_lanes'),scope=ts,dest_indices=(s('v'),),role='fp16_to_fp32_native_conversion')
    body.append(a.node('promote_vector','vector',ts,children=(cast,),domain='phase_lanes'))
    a.sym('carry_value','fp32',ts,'phi')
    phi=a.node('tile_phi','phi',ts,outputs=('carry_value',),expression=Expr('phi','fp32',(c(0.,'fp32'),a.load(acc))),semantic_role='cross_tile_value_phi')
    body.insert(0,phi)
    update_id=a.math('prefix_update',e('add',a.load(acc),a.load(tile_f32,(s('j'),)),dtype='fp32'),(acc,tile_f32),(acc,),domains=('tiles','prefix','threads'),scope=ps,dest_indices=(c(0),),role='ordered_prefix_update')
    copy=a.move('prefix_copy',acc,out_f32,4,('tiles','prefix','threads'),ps,source_indices=(c(0),),dest_indices=(s('j'),),role='every prefix value explicitly written at j')
    body.append(a.node('prefix_loop','for',ps,children=(update_id,copy),domain='prefix'))
    halfout=a.buffer('round_half_view',(width,),'fp16','private',sources=a.src('compile_input','shared_out_local_cast_1 scalarized phase'))
    rounding=a.math('round_output',e('cast',a.load(out_f32,(s('v'),)),dtype='fp16'),(out_f32,),(halfout.id,),domains=('tiles','phase_lanes'),scope=ts,dest_indices=(s('v'),),role='fp32_to_fp16_round_RN')
    support=add_codec(a,ts,('tiles',));vec=a.node('round_vector','vector',ts,children=(rounding,),domain='phase_lanes')
    body.append(a.node('thread0_output','if',ts,children=(vec,a.move('round_to_shared',halfout.id,sharedout,width*2,('tiles',),ts,dest_indices=(c(0),c(0))),support),condition=e('eq',s('tx'),c(0),dtype='bool'),semantic_role='one active thread'))
    body.extend((a.sync('output_ready',bars[1]['line'],('tiles',),ts),a.move('shared_to_global',sharedout,y,2,('tiles','threads'),ts,source_indices=(c(0),s('tx')),dest_indices=base)))
    loop=a.node('tile_loop','for',ts,children=tuple(body),domain='tiles');initial=a.math('init_carry',c(0.,'fp32'),(),(acc,),domains=('threads',),role='constant initialization')
    a.deps.extend((Dependency('prefix_recurrence','carry',update_id,update_id,'carry_value','prefix_loop',1,a.source_all()),Dependency('tile_recurrence','carry',update_id,phi,'carry_value',loop,1,a.source_all()),Dependency('prefix_value_copy','memory',update_id,copy,None,None,0,a.source_all())))
    return a.finish((a.node('thread_region','parallel',children=(initial,loop),domain='threads'),),'scan_prefix')


def flat_address(a,ident,offset):
    b=a.buf(ident)
    if len(b.shape)==1:indices=(offset,)
    elif len(b.shape)==2:
        width=b.shape[1];indices=(e('floordiv',offset,width),e('mod',offset,width))
    elif len(b.shape)==3:
        batches,m,n=(v.value for v in b.shape)
        indices=(e('floordiv',offset,c(m*n)),e('mod',e('floordiv',offset,c(n)),c(m)),e('mod',offset,c(n)))
    else:raise ValueError('M1 pointer view rank unsupported')
    return Address(ident,indices,e('mul',offset,c(SIZE[b.storage_dtype])),c(True,'bool'),b.space)

def physical_move(a,id,source,destination,source_offset,destination_offset,nbytes,domains,scope,source_line):
    return a.node(id,'read' if a.buf(destination).space!='global' else 'write',scope,sources=a.src('compile_input',source_line)+a.src('llvm','native GEP/copy closure'),address=flat_address(a,source,source_offset),destination_address=flat_address(a,destination,destination_offset),buffer_reads=(source,),buffer_writes=(destination,),work=a.work(nbytes,'bytes',domains),semantic_role='actual_lowered_vector_copy')

def matrix(a):
    from ..parsers.maca_expressions import copy_accesses
    g=next(call_ for call_ in a.t['calls'] if call(call_,'gemm'));M,N,K=map(literal,g.args[5:8]);need(not literal(g.args[3].args[0]) and literal(g.args[4].args[0]),'dense transposed B domain')
    sharedA,sharedB,acc=[basename(x.args[0]) for x in g.args[:3]];globalA,globalB,globalC=[k for k,b in a.t['buffers'].items() if b['scope']=='global']
    storage_dtype=DT[a.t['buffers'][globalA]['dtype']];need(storage_dtype in {'fp16','bf16'} and all(a.t['buffers'][x]['dtype']==a.t['buffers'][globalA]['dtype'] for x in (globalB,globalC)),'dense matrix storage precision must agree across public operands/output')
    loops=[l for l in a.t['loops'] if l['kind']=='T.serial'];need(len(loops)==1,'one K-tile loop');trips=loops[0]['extent']
    mma_symbol='llvm.mxc.mma.f32.16x16x16f16' if storage_dtype=='fp16' else 'llvm.mxc.mma.f32.16x16x2bf16'
    native=[i for f in a.ll['reachable'] for i in f['instructions']];bars=[i for i in native if 'llvm.mxc.barrier' in i['callees']];mma=[i for i in native if mma_symbol in i['callees']]
    c_loops={l['variable']:l for l in a.m['loops']};ki=c_loops['ki']['extent'];jcount=c_loops['j_1']['extent'];need(K%ki==0 and K//ki==16 and N==jcount*16,'MMA sub-K / column composition')
    unroll=len(mma)//(ki*jcount);need(unroll>=1 and len(bars)==2*unroll and trips%unroll==0,'native loop unroll/barrier mapping')
    need(any(i['opcode']=='add' and i['text'].endswith(', '+str(unroll)) for i in native),'native induction step proof')
    need(a.t['grid']==(a.t['buffers'][globalB]['shape'][0]//N,a.t['buffers'][globalA]['shape'][0]//M,1),'integral tiled grid')
    for bname in (sharedA,sharedB):a.buffers[a.buffers.index(a.buf(bname))]=replace(a.buf(bname),layout=Unknown('TIR layout object absent; exact lowered physical copy/GEP expressions retained','dense macro projection uses independently checked swizzle bijection'))
    rows=copy_accesses(a.by['compile_input'].payload)
    readsA=next(r for r in rows if r['right'] and r['right']['buffer']==globalA)
    readsB=next(r for r in rows if r['right'] and r['right']['buffer']==globalB)
    physicalA=next(r for r in rows if r['left'] and r['left']['buffer']=='a_shared')
    physicalB=next(r for r in rows if r['left'] and r['left']['buffer']=='b_shared')
    fragmentA=next(r for r in rows if r['left'] and r['left']['buffer']=='A_local')
    fragmentB=next(r for r in rows if r['left'] and r['left']['buffer']=='B_local')
    output=next(r for r in rows if r['left'] and r['left']['buffer']==globalC)
    arrays={x['buffer']:x for x in a.m['private_arrays']}
    for ident in ('A_local','B_local','c_local_cast'):
        record=arrays[ident];a.buffer(ident,(record['elements'],),CT[record['ctype']],'private',sources=a.src('compile_input',record['line']))
    ks=a.scope('k_scope','root','loop');ms=a.scope('mma_scope',ks,'loop');a.sym('kk','i64',ks,'loop');a.sym('ki','i64',ms,'loop')
    a.domain('k_tiles',ks,'serial','kk',trips,'serial_k','source K tiles');a.domain('mma_k',ms,'serial','ki',ki,'serial_mma_k','actual inner reduction, not multiplied again in matrix work')
    for ident,scope,n,kind in [('i_1',ks,c_loops['i_1']['extent'],'vector'),('j',ms,c_loops['j']['extent'],'vector'),('i_2','root',c_loops['i_2']['extent'],'vector'),('output_lane','root',arrays['c_local_cast']['elements'],'vector'),('zero_lane','root',arrays[acc]['elements'],'vector')]:
        a.sym(ident,'i64',scope,'lane');a.domain(ident+'_domain',scope,kind,ident,n,'unrolled_'+ident,'actual lowered vector copy/fragment lane domain')
    init=a.math('zero_acc',c(0.,'fp32'),(),(acc,),domains=('threads','zero_lane_domain'),dest_indices=(s('zero_lane'),),role='source accumulator initialization')
    zero=a.node('zero_vector','vector',children=(init,),domain='zero_lane_domain')
    loadA=physical_move(a,'load_matrix_a',globalA,sharedA,readsA['right']['offset'],physicalA['left']['offset'],readsA['right']['bytes'],('k_tiles','threads','i_1_domain'),ks,readsA['line'])
    loadB=physical_move(a,'load_matrix_b',globalB,sharedB,readsB['right']['offset'],physicalB['left']['offset'],readsB['right']['bytes'],('k_tiles','threads'),ks,readsB['line'])
    body=[a.sync('reuse_barrier',bars[0]['line'],('k_tiles',),ks),a.node('matrix_a_groups','vector',ks,children=(loadA,),domain='i_1_domain'),loadB,a.sync('matrix_ready',bars[1]['line'],('k_tiles',),ks)]
    readA=physical_move(a,'shared_fragment_a',sharedA,'A_local',fragmentA['right']['offset'],fragmentA['left']['offset'],fragmentA['right']['bytes'],('k_tiles','mma_k','threads'),ms,fragmentA['line'])
    readB=physical_move(a,'shared_fragment_b',sharedB,'B_local',fragmentB['right']['offset'],fragmentB['left']['offset'],fragmentB['right']['bytes'],('k_tiles','mma_k','threads','j_domain'),ms,fragmentB['line'])
    mat=a.node('matrix_contract','macro',ms,expression=Expr('gemm','fp32'),buffer_reads=('A_local','B_local',acc),buffer_writes=(acc,),matrix=MatrixOperation(M,N,K//ki,False,True,storage_dtype,'fp32','actual typed A_local/B_local operands; dense CTA matrix semantics; CXX/TIR/LLVM sub-K composition'),work=a.work(2*M*N*(K//ki),'semantic_flops',('k_tiles','mma_k')),types=MathTypes('fp32','fp32','<4 x float>','tensor_fma',storage_dtype,'FP32 accumulation'),semantic_role='matrix_explicit_physical_operands')
    inner=a.node('mma_k_loop','for',ms,children=(readA,a.node('matrix_b_fragment_groups','vector',ms,children=(readB,),domain='j_domain'),mat),domain='mma_k');body.append(inner)
    outer=a.node('k_loop','for',ks,children=tuple(body),domain='k_tiles')
    a.deps.extend((Dependency('inner_accumulate','carry',mat,mat,None,inner,1,a.source_all()),Dependency('outer_accumulate','carry',mat,mat,None,outer,1,a.source_all())))
    index=e('add',e('mul',s('i_2'),c(arrays['c_local_cast']['elements'])),s('output_lane'))
    rounding=a.math('round_matrix',e('cast',a.load(acc,(index,)),dtype=storage_dtype),(acc,),('c_local_cast',),domains=('threads','i_2_domain','output_lane_domain'),dest_indices=(s('output_lane'),),role='actual FP32 to '+storage_dtype+' output staging')
    out_store=physical_move(a,'store_matrix','c_local_cast',globalC,output['right']['offset'],output['left']['offset'],output['right']['bytes'],('threads','i_2_domain'),'root',output['line'])
    outvector=a.node('output_groups','vector',children=(a.node('output_lanes','vector',children=(rounding,),domain='output_lane_domain'),out_store),domain='i_2_domain')
    support=add_codec(a,'root',('threads',)) if storage_dtype=='fp16' else add_bf16_codec(a,'root',('threads',))
    a.links.append(Alignment('LLVM_K_unroll','unrolled',a.src('llvm','induction +'+str(unroll)),(outer,inner,mat),'source K=%d, inner KI=%d, native K unroll=%d; issued shared A=%d/B=%d bytes per source K; matrix macro has zero internal memory service, explicit moves only'%(trips,ki,unroll,fragmentA['right']['bytes']*a.m['threads']*ki,fragmentB['right']['bytes']*a.m['threads']*ki*c_loops['j']['extent'])))
    return a.finish((zero,outer,outvector,support),'matrix_dense')


def matrix_batched_nn(a):
    """Rank-three NN BMM with a first-prefetch/(K-1)/final shared schedule.

    The initial shared tile is loaded before the native reuse loop. Each loop
    iteration consumes the current tile, rendezvouses before overwriting the
    shared operands, and stages the next tile. A final ready rendezvous covers
    the last staged tile. This preserves the observed 2-K-tile 3-barrier and
    16-K-tile 31-barrier schedules rather than charging two barriers per K.
    """
    from ..parsers.maca_expressions import scalar_copy_accesses
    from ..parsers.matrix_geometry import describe_batched_nn
    g=describe_batched_nn(a.t)
    need(g.storage_dtype in {'float16','bfloat16'},'BMM storage precision is outside FP16/BF16 MMA contracts')
    need(g.scope.startswith('TIR-only'),'unexpected geometry receipt')
    trips=g.source_k_iterations;M,N,K=g.tile_m,g.tile_n,g.tile_k
    need(trips in (2,16) and (g.m,g.n,g.k) in ((128,128,128),(1024,1024,1024)),'unregistered original BMM tiling domain')
    need(g.swizzle_kind=='rasterization2DRow' and g.swizzle_factor==10,'unregistered batched output swizzle')
    native=[i for f in a.ll['reachable'] for i in f['instructions']]
    bars=[i for i in native if 'llvm.mxc.barrier' in i['callees']]
    mma_symbol='llvm.mxc.mma.f32.16x16x16f16' if g.storage_dtype=='float16' else 'llvm.mxc.mma.f32.16x16x2bf16'
    mma=[i for i in native if mma_symbol in i['callees']]
    need(len(bars)==3 and len(mma)==64,'closed archived BMM native graph/barrier inventory for '+g.storage_dtype)
    loops={v['variable']:v['extent'] for v in a.m['loops']}
    need(loops.get('j')==8 and loops.get('j_1')==8 and loops.get('i_1')==2 and loops.get('i_2')==4,'native BMM fragment/copy loop geometry')
    if trips==2:need(loops.get('ki')==4 and loops.get('ki_1')==4,'S1 native inner K geometry')
    else:need(loops.get('ki')==15 and loops.get('ki_1')==4 and loops.get('ki_2')==4,'S2 native K-1/final geometry')

    sharedA,sharedB,acc=g.shared_a,g.shared_b,g.accumulator
    globalA,globalB,globalC=g.input_a,g.input_b,g.output
    physicalA=next(name(k.value) for k in a.t['buffers'][sharedA]['node'].value.keywords if k.arg=='data')
    physicalB=next(name(k.value) for k in a.t['buffers'][sharedB]['node'].value.keywords if k.arg=='data')
    a.sym('bz','i64','root','block')
    for name0 in (sharedA,sharedB):
        old=a.buf(name0);a.buffers[a.buffers.index(old)]=replace(old,layout=Unknown('TIR layout handle is opaque; exact compile-input swizzled GEP and static bijection are separately audited','actual BMM operand copies retain their source/target addresses'))
    rows=scalar_copy_accesses(a.by['compile_input'].payload)
    # Source records occur in launch order: initial A/B, then the repeated
    # next-tile A/B copies. Role selection uses endpoint and source index
    # expressions, not kernel names or output timing.
    a_copies=[r for r in rows if r['right'] and r['left'] and r['right']['buffer']==globalA and r['left']['buffer']==physicalA]
    b_copies=[r for r in rows if r['right'] and r['left'] and r['right']['buffer']==globalB and r['left']['buffer']==physicalB]
    fragA=[r for r in rows if r['right'] and r['left'] and r['right']['buffer']==physicalA and r['left']['buffer'].startswith('A_local')]
    fragB=[r for r in rows if r['right'] and r['left'] and r['right']['buffer']==physicalB and r['left']['buffer'].startswith('B_local')]
    output=next(r for r in rows if r['right'] and r['left'] and r['right']['buffer'].startswith('c_local_cast') and r['left']['buffer']==globalC)
    need(len(a_copies)==2 and len(b_copies)==2 and len(fragA)==2 and len(fragB)==2,'actual BMM initial/next/shared-fragment/output copy graph')
    # The source emits one initial tile site followed by one reuse-loop tile
    # site. Their order and the paired A/B endpoints are checked again by the
    # independent audit; no K coordinate is guessed from a textual repr.
    a_initial,a_next=sorted(a_copies,key=lambda r:r['line'])
    b_initial,b_next=sorted(b_copies,key=lambda r:r['line'])
    need(a_initial['line']<b_initial['line']<min(r['line'] for r in fragA+fragB)<a_next['line']<b_next['line'],'BMM initial/reuse source staging order is ambiguous')
    fragA=sorted(fragA,key=lambda r:r['line']);fragB=sorted(fragB,key=lambda r:r['line'])
    arrays={x['buffer']:x for x in a.m['private_arrays']}
    for ident in ('A_local','B_local','A_local_1','B_local_1','c_local_cast'):
        rec=arrays[ident];a.buffer(ident,(rec['elements'],),CT[rec['ctype']],'private',sources=a.src('compile_input',rec['line']))
    # Assembly initially sees the C private array named c_local and applies
    # that physical shape to the same-spelled TIR logical accumulator. Split
    # those two identities before creating any rank-2 accumulator addresses.
    logical_acc=a.buf(acc)
    a.buffers[a.buffers.index(logical_acc)]=replace(logical_acc,shape=(c(M),c(N)),strides=(c(N),c(1)),storage_dtype='fp32',identity='workspace',layout='logical CTA accumulator; native c_local fragment has separately retained physical shape')
    physical_acc=arrays['c_local'];a.buffer('native_c_local',(physical_acc['elements'],),CT[physical_acc['ctype']],'private',identity='physical_register_fragment',sources=a.src('compile_input',physical_acc['line']))
    ks=a.scope('k_scope','root','loop');outer_iter='ki' if trips>2 else 'bmm_stage';a.sym(outer_iter,'i64',ks,'loop');a.domain('k_tiles_body',ks,'serial',outer_iter,trips-1,'serial_bmm_k_minus_final','native staged loop iterations before the separately represented final tile')
    for ident,scope in (('i_1','root'),('i_2','root'),('i_3',ks),('i_4',ks)):
        if ident in loops:a.sym(ident,'i64',scope,'lane');a.domain(ident+'_domain',scope,'vector',ident,loops[ident],'native_global_copy_groups','actual uint4 global-to-shared copy groups')
    mma_scope=a.scope('mma_scope',ks,'loop');final_scope=a.scope('final_mma_scope','root','loop')
    mma_k_name='ki' if trips==2 else 'ki_1';final_k_name='ki_1' if trips==2 else 'ki_2';mma_k_extent=loops[mma_k_name];final_k_extent=loops[final_k_name]
    a.sym(mma_k_name,'i64',mma_scope,'loop');a.domain('mma_k_domain',mma_scope,'serial',mma_k_name,mma_k_extent,'native_mma_k','source serial inner-K decomposition for each 16x16 MMA macro')
    a.sym(final_k_name,'i64',final_scope,'loop');a.domain('final_mma_k_domain',final_scope,'serial',final_k_name,final_k_extent,'native_final_mma_k','source serial inner-K decomposition for final staged tile')
    for ident,scope,extent,role in (('j',mma_scope,loops['j'],'native_B_fragment_groups'),('local_id',mma_scope,loops['local_id'],'native_B_fragment_lanes'),('j_1',mma_scope,loops['j_1'],'native_MMA_column_groups'),('j_2',final_scope,loops['j_2'],'native_final_B_fragment_groups'),('local_id_1',final_scope,loops['local_id_1'],'native_final_B_fragment_lanes'),('j_3',final_scope,loops['j_3'],'native_final_MMA_column_groups')):
        a.sym(ident,'i64',scope,'lane');a.domain(ident+'_domain',scope,'vector',ident,extent,role,'actual lowered B-fragment or MMA-column loop')
    a.sym('i_5','i64','root','lane');a.domain('output_group_domain','root','vector','i_5',loops['i_5'],'native_accumulator_groups','actual float4 accumulator and uint2 output groups')
    a.sym('output_lane','i64','root','lane');a.domain('output_lane_domain','root','vector','output_lane',arrays['c_local_cast']['elements'],'native_output_lane','actual uint2 result lanes')

    # The source C ki loop advances the complete 16-wide TIR reduction slice;
    # BF16 realizes that slice with the registered mxc.mma.*x2bf16 carrier
    # sequence, while the program-level matrix op remains K=16.
    matrix_k=16
    need(K%matrix_k==0 and mma_k_extent==K//matrix_k and final_k_extent==K//matrix_k,'native inner-K count does not equal the exact source 16-wide reduction slice')
    output_index=flat_address(a,globalC,output['left']['offset']).indices
    need(len(output_index)==3,'BMM output address does not resolve to public rank-three view')
    local_row=e('sub',output_index[1],e('mul',s('by'),c(M)))
    local_col=e('sub',output_index[2],e('mul',s('bx'),c(N)))
    zero=a.math('zero_acc',c(0.,'fp32'),(),(acc,),domains=('threads','output_group_domain','output_lane_domain'),dest_indices=(local_row,e('add',local_col,s('output_lane'))),role='source FP32 accumulator initialization using actual output ownership map')
    zero_lanes=a.node('zero_lane_vector','vector',children=(zero,),domain='output_lane_domain')
    zero_vec=a.node('zero_group_vector','vector',children=(zero_lanes,),domain='output_group_domain')
    def move(id,source,dest,row,nbytes,domains,scope):
        return physical_move(a,id,source,dest,row['right']['offset'],row['left']['offset'],nbytes,domains,scope,row['line'])
    # Stage tile zero before entering the reuse loop.
    initA=move('load_matrix_a_initial',globalA,sharedA,a_initial,a_initial['right']['bytes'],('threads','i_1_domain'),'root')
    initB=move('load_matrix_b_initial',globalB,sharedB,b_initial,b_initial['right']['bytes'],('threads','i_2_domain'),'root')
    init_stage=a.node('initial_operand_stage','sequence',children=(initA,initB))
    # Actual shared-to-fragment loads and contraction repeated inside the
    # native K-1 loop; carry is the FP32 CTA accumulator.
    fA=move('shared_fragment_a_loop',sharedA,'A_local',fragA[0],fragA[0]['right']['bytes'],('threads','k_tiles_body','mma_k_domain'),mma_scope)
    fB=move('shared_fragment_b_loop',sharedB,'B_local',fragB[0],fragB[0]['right']['bytes'],('threads','k_tiles_body','mma_k_domain','j_domain','local_id_domain'),mma_scope)
    mat_work=2*M*N*matrix_k
    mat_loop=a.node('matrix_contract_loop','macro',mma_scope,expression=Expr('gemm','fp32'),buffer_reads=('A_local','B_local',acc),buffer_writes=(acc,),matrix=MatrixOperation(M,N,matrix_k,False,False,DT[g.storage_dtype],'fp32','rank-three batched NN; exact native MMA K width and source TIR tile'),work=a.work(mat_work,'semantic_flops',('k_tiles_body','mma_k_domain')),types=MathTypes('fp32','fp32','<4 x float>','tensor_fma',DT[g.storage_dtype],'FP32 accumulation'),semantic_role='batched_matrix_explicit_physical_operands')
    # Reuse barrier is after this tile's shared reads/MMA and before the next
    # global-to-shared overwrite, hence K-1 rounds.
    reuse=a.sync('reuse_barrier',bars[1]['line'],('k_tiles_body',),ks)
    nextA=move('load_matrix_a_next',globalA,sharedA,a_next,a_next['right']['bytes'],('k_tiles_body','threads','i_3_domain'),ks)
    nextB=move('load_matrix_b_next',globalB,sharedB,b_next,b_next['right']['bytes'],('k_tiles_body','threads','i_4_domain'),ks)
    ready_loop=a.sync('matrix_ready_loop',bars[0]['line'],('k_tiles_body',),ks)
    mma_node=a.node('mma_k_loop','for',mma_scope,children=(fA,a.node('matrix_b_fragment_groups','vector',mma_scope,children=(fB,),domain='j_domain'),mat_loop),domain='mma_k_domain')
    body=a.node('k_loop', 'for',ks,children=(ready_loop,mma_node,reuse,nextA,nextB),domain='k_tiles_body')
    fAf=move('shared_fragment_a_final',sharedA,'A_local_1',fragA[-1],fragA[-1]['right']['bytes'],('threads','final_mma_k_domain'),final_scope)
    fBf=move('shared_fragment_b_final',sharedB,'B_local_1',fragB[-1],fragB[-1]['right']['bytes'],('threads','final_mma_k_domain','j_2_domain','local_id_1_domain'),final_scope)
    mat_final=a.node('matrix_contract_final','macro',final_scope,expression=Expr('gemm','fp32'),buffer_reads=('A_local_1','B_local_1',acc),buffer_writes=(acc,),matrix=MatrixOperation(M,N,matrix_k,False,False,DT[g.storage_dtype],'fp32','rank-three batched NN final staged K tile; exact native MMA K width'),work=a.work(mat_work,'semantic_flops',('final_mma_k_domain',)),types=MathTypes('fp32','fp32','<4 x float>','tensor_fma',DT[g.storage_dtype],'FP32 accumulation'),semantic_role='batched_matrix_final_physical_operands')
    final_mma=a.node('final_mma_k_loop','for',final_scope,children=(fAf,a.node('final_matrix_b_fragment_groups','vector',final_scope,children=(fBf,),domain='j_2_domain'),mat_final),domain='final_mma_k_domain')
    ready_final=a.sync('matrix_ready_final',bars[2]['line'])
    # The final uint2 codec/store is described by actual source indices and
    # output rank-three view. Each source thread owns 8 float4 groups.
    index=e('add',e('mul',s('i_5'),c(arrays['c_local_cast']['elements'])),s('output_lane'))
    rounding=a.math('round_matrix',e('cast',a.load(acc,(local_row,e('add',local_col,s('output_lane')))),dtype=DT[g.storage_dtype]),(acc,),('c_local_cast',),domains=('threads','output_group_domain','output_lane_domain'),dest_indices=(s('output_lane'),),role='actual FP32 accumulator to original public output ownership map and storage codec')
    out_move=physical_move(a,'store_matrix','c_local_cast',globalC,output['right']['offset'],output['left']['offset'],output['right']['bytes'],('threads','output_group_domain'),'root',output['line'])
    out_vec=a.node('output_groups','vector',children=(a.node('output_lanes','vector',children=(rounding,),domain='output_lane_domain'),out_move),domain='output_group_domain')
    support=add_codec(a,'root',('threads',)) if g.storage_dtype=='float16' else add_bf16_codec(a,'root',('threads',))
    roots=(zero_vec,init_stage,body,ready_final,final_mma,out_vec,support)
    a.deps.extend((Dependency('batched_k_accumulator_carry','carry',mat_loop,mat_loop,None,body,1,a.source_all()),Dependency('batched_final_k_accumulator_carry','stage',mat_loop,mat_final,None,None,0,a.source_all())))
    a.links.append(Alignment('batched_k_pipeline_split','unrolled',a.src('tir','T.gemm K tile range('+str(trips)+')')+a.src('compile_input','prefetch plus K-1 shared reuse loop')+a.src('llvm','actual barrier and MMA loop CFG'),('initial_operand_stage','k_loop','matrix_ready_final'),'TIR serial K count='+str(trips)+'; actual C performs initial stage, '+str(trips-1)+' iterations with ready/MMA/reuse/next-stage, then one final ready/MMA. Barrier rounds='+str(trips)+' ready + '+str(trips-1)+' reuse; source semantic K tile counted exactly once.'))
    a.links.append(Alignment('batched_nn_geometry','host_bound',a.src('tir','rank-three T.gemm and three public buffers')+a.src('compile_input','blockIdx.z / row-major byte offsets')+a.src('actual_config','resolved grid and block'),tuple(n.id for n in a.nodes),'batch='+str(g.batches)+', source M/N/K='+str((g.m,g.n,g.k))+', tile M/N/K='+str((M,N,K))+', transpose A/B=False/False, blockIdx.z is batch axis'))
    return a.finish(roots,'matrix_batched_nn')


def arg(a):
    import re
    from .compiled import extract_arg
    from ..parsers.maca_expressions import copy_accesses
    from ..parsers.static import split_args
    need('tl_common_header' in a.by and 'tl_reduce_header' in a.by,'pinned archived TileLang helper headers required')
    header=a.by['tl_reduce_header'].payload;common=a.by['tl_common_header'].payload
    need('red_buf[threadIdx.x - thread_offset] = x;' in header and 'red_buf[(threadIdx.x - thread_offset) ^ offset]' in header,'archived butterfly shared semantics')
    need(all(token in common for token in ('0x0b1','0x04e','0x104','0x114','0x128')),'archived XOR/DPP control mapping missing')
    roots=extract_arg(a,finalize=False);nodes={n.id:n for n in a.nodes};root=nodes[roots[0]];seq=list(root.children)
    native=[i for f in a.ll['reachable'] for i in f['instructions']];bars=[i for i in native if 'llvm.mxc.barrier' in i['callees']];threads=a.m['threads']
    # Replace the source aggregate input copy with actual uint4 groups and
    # thread addresses, rather than multiplying a whole CTA copy per thread.
    accesses=copy_accesses(a.by['compile_input'].payload)
    original=nodes['load_arg'];src=original.address.buffer;shared=original.destination_address.buffer
    row=next(r for r in accesses if r['right'] and r['right']['buffer']==src and r['left'] and r['left']['buffer']==shared)
    group=next(l for l in a.m['loops'] if l['variable']=='i');a.sym('i','i64','root','lane');a.domain('input_groups','root','vector','i',group['extent'],'unrolled_input_groups','actual uint4 group count')
    a.nodes.remove(original);load=physical_move(a,'load_arg',src,shared,row['right']['offset'],row['left']['offset'],row['right']['bytes'],('threads','input_groups'),'root',row['line'])
    input_region=a.node('input_copy_groups','vector',children=(load,),domain='input_groups');seq[seq.index('load_arg')]=input_region
    # Every cast/store has explicit destination indices.
    cast=nodes['cast_arg'];a.nodes[a.nodes.index(cast)]=replace(cast,destination_address=a.addr(cast.buffer_writes[0],(s('cv'),)))
    # Shared sanitize reads/writes are explicit moves; Compute internal traffic
    # is never mistaken for priced shared traffic.
    clean=nodes['sanitize_nan'];fp=clean.buffer_writes[0];element=clean.expression.args[2].args
    scratch=a.buffer('sanitize_value',(1,),'fp32','private')
    read=a.move('read_sanitize',fp,scratch.id,4,('threads','sanitize_groups'),source_indices=element)
    v=a.load(scratch.id);expr=e('select',e('isnan',v,dtype='bool'),Expr('negative_infinity','fp32'),v,dtype='fp32')
    a.nodes[a.nodes.index(clean)]=replace(clean,expression=expr,buffer_reads=(scratch.id,),buffer_writes=(scratch.id,),destination_address=a.addr(scratch.id,(c(0),)))
    write=a.move('write_sanitize',scratch.id,fp,4,('threads','sanitize_groups'),dest_indices=element)
    old=nodes['sanitize_vector'];a.nodes[a.nodes.index(old)]=replace(old,children=(read,clean.id,write))
    # Remove the incomplete native-SSA placeholder helper and reconstruct its
    # actual memory exchange plus seven target lane exchange instructions.
    start=seq.index('private_reduce_done')+1;end=seq.index('extreme_ready');removed=set(seq[start:end]);a.nodes=[n for n in a.nodes if n.id not in removed]
    extreme=nodes['private_max'].buffer_writes[0]
    helper=[]
    helper.append(a.sync('helper_workspace_entry',bars[5]['line']))
    store=a.move('workspace_store',extreme,'workspace',4,('threads',),dest_indices=(s('tx'),),role='all threads store local max to true aliased workspace')
    a.nodes[-1]=replace(a.nodes[-1],sources=a.src('llvm','store float %125, %arrayidx.i')+a.src('tl_reduce_header','butterfly offset>=64 store'))
    helper.extend((store,a.sync('helper_workspace_ready',bars[6]['line'])))
    peer=a.buffer('workspace_peer',(1,),'fp32','private')
    read=a.move('workspace_peer_load','workspace',peer.id,4,('threads',),source_indices=(e('bit_xor',s('tx'),c(threads//2)),),role='true cross-warp shared exchange')
    a.nodes[-1]=replace(a.nodes[-1],sources=a.src('llvm','xor.i / arrayidx4.i / load float')+a.src('tl_reduce_header','butterfly XOR offset'))
    helper.append(read)
    cross=a.math('helper_crosswarp_max',e('max',a.load(extreme),a.load(peer.id),dtype='fp32'),(extreme,peer.id),(extreme,),domains=('threads',),role='LLVM maxnum after shared XOR peer');helper.append(cross)
    # Prove exact target call forms and keep DPP old/source buffer routing.
    exchange_calls=[i for i in native if any(callee in {'llvm.mxc.bsm.bpermute','llvm.mxc.update.shfl.i32'} for callee in i['callees'])]
    need(len(exchange_calls)==7,'target shuffle expansion signature')
    last_partial=None;staged=[]
    for ordinal,ins in enumerate(exchange_calls):
        callee=ins['callees'][0];buf=a.buffer('exchange_value_'+str(ordinal),(1,),'fp32','private',sources=a.src('llvm',ins['line']))
        old=extreme
        if callee=='llvm.mxc.bsm.bpermute':
            xor=32 if ordinal==0 else 16
            need(ordinal<2 and any(i['opcode']=='xor' and i['text'].endswith(', '+str(xor)) for i in native if bars[6]['line']<i['line']<ins['line']),'native bpermute XOR index proof')
            operation=ExchangeOperation('bpermute',extreme,extreme,64,xor,15,15,False,e('bit_xor',e('mod',s('tx'),c(64)),c(xor)))
        else:
            match=re.search(r'@llvm.mxc.update.shfl.i32\((.*)\)',ins['text']);args=split_args(match[1]);controls=tuple(int(x.split()[-1]) for x in args[2:5]);need(args[5].endswith('false'),'unsupported bound control')
            expected={2:(296,15,15),3:(260,15,5),4:(276,15,10),5:(78,15,15),6:(177,15,15)}
            need(controls==expected[ordinal],'DPP controls differ from archived XOR helper expansion')
            if ordinal==4:old=last_partial
            operation=ExchangeOperation('dpp',extreme,old,64,*controls,False,None)
        eid=a.node('exchange_'+str(ordinal),'sync',sources=a.src('llvm',ins['line'])+a.src('tl_common_header','shfl_xor_u32_imm controls'),work=a.work(1,'exchange_rounds'),sync=SyncSpec('shuffle','warp',('threads',),'native lane permutation'),buffer_reads=tuple(dict.fromkeys((old,extreme))),buffer_writes=(buf.id,),exchange=operation,semantic_role='typed_native_exchange')
        helper.append(eid);staged.append(buf.id)
        if ordinal==3:last_partial=buf.id;continue
        mid=a.math('helper_lane_max_'+str(ordinal),e('max',a.load(extreme),a.load(buf.id),dtype='fp32'),(extreme,buf.id),(extreme,),domains=('threads',),role='native maxnum after exchange');helper.append(mid)
    # The optimized target preserves the final max with the source identity.
    helper.append(a.math('helper_identity_max',e('max',a.load(extreme),Expr('negative_infinity','fp32'),dtype='fp32'),(extreme,),(extreme,),domains=('threads',),role='retained LLVM maxnum source identity'))
    lane_reads=[i for i in native if any(callee in {'llvm.mxc.mbcnt.lo','llvm.mxc.mbcnt.hi'} for callee in i['callees'])]
    token=a.buffer('lane_identity_token',(1,),'i32','private')
    support=NativeSupport('lane_identity',tuple(i['id'] for i in lane_reads),len(lane_reads),'per participating thread, native lane-id helpers, not extra shuffle rounds','c500.native_laneid.fp32_proxy/1',('read physical active lane identity',))
    helper.append(a.node('lane_identity_support','macro',sources=tuple(a.src('llvm',i['line'])[0] for i in lane_reads),buffer_writes=(token.id,),work=a.work(len(lane_reads),'scalar_evaluations',('threads',)),native_support=support,semantic_role='native_lane_identity_support'))
    seq[start:end]=helper
    # Normalize all inherited CTA aggregate initializers to per-thread work,
    # and make true same-thread value stores explicit.
    for i,n in enumerate(a.nodes):
        if n.kind=='math' and n.work and n.work.per_invocation.value==threads and not n.work.domains:
            a.nodes[i]=replace(n,work=a.work(1,n.work.unit,('threads',)))
    for i,n in enumerate(a.nodes):
        if n.work and any(d.endswith('_bound') for d in n.work.domains):a.nodes[i]=replace(n,work=replace(n.work,actual_executions=Unknown('data-dependent early-break path; domain extent is only a bound','fixed full-bound Program projection required; exact original input path unavailable')))
    a.nodes=[replace(n,children=tuple(seq)) if n.id==root.id else n for n in a.nodes]
    a.links.append(Alignment('allreduce_workspace_and_lane_graph','expanded',a.src('tl_reduce_header','AllReduce threads128 / scale1 / offset0')+a.src('tl_common_header','DPP XOR immediate implementation')+a.src('llvm','workspace store/load and seven calls'),tuple(helper),'workspace store/read XOR64, then XOR32/16/8/4/2/1; XOR4 expands to two masked DPP calls; nominal instruction and collective round units remain separate'))
    a.links.append(Alignment('single_tile_row_state','proved_optimization',a.src('tir','t in range(1), initialized=0')+a.src('llvm','final select index/store'),('choose_first_nan_or_hit','store_index'),'single source tile and constant initialized force take_tile; optimized target directly stores first-NaN-or-first-max index; unused row-state buffers retained as source allocations'))
    return a.finish(roots,'arg_search_reduce')
