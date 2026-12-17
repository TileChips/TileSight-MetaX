"""Evidence-driven R20 product migration to true typed execution IR.

No legacy module, case-name table, Program/snapshot or latency input. Direct
first-tile peeling is an observed optimization, not a guessed execution path.
"""
from dataclasses import replace
from .compiled import Assembly,c,s,e,DT,SIZE,need
from ..prod_contract import validate_sources
from ..production_rules import CatalogReceipt,IntrinsicReceipt,COMPILER,TARGET,TYPE_RE
from ..rules import Rule,RuleRegistry,SupportDomain,StructuralFeatures
from ...execution_ir.schema import *
from ...execution_ir.validation import validate_ir
import re
RULE='m2.cooperative_product/1'

def extract(bundle):
    try:data,f=validate_sources(bundle)
    except (ValueError,KeyError,StopIteration,TypeError,IndexError) as error:
        from ..parsers.static import UnsupportedSyntax
        raise UnsupportedSyntax(str(error)) from error
    by,t,m,h,ll,r=data
    need(by['environment'].payload.get('tilelang_version')=='0.1.13+maca.gitee99db66' and 'LLVM version 19.1.3' in by['extraction'].payload['tools']['dis']['version'],'product macro compiler version outside registered domain')
    a=Assembly(bundle,data);ir=assemble(a,f);ir=replace(ir,schema='ts-c500.execution-ir/1.3',frontend_version='compiled-cooperative-product/1',rule_versions=(RULE,))
    # Consume the existing native induction proof as part of this real family.
    from ..native_loop_domains import prove_loop_domains
    proofs=[prove_loop_domains(fn) for fn in ir.native_functions]
    if f['staged']:
        loops=[l for p in proofs for l in p.loops];need(len(loops)==1 and all(p.status=='counter_domains_proved' for p in proofs),'staged product native induction proof missing');need(loops[0].iterations_per_entry*f['ir']['loop_unroll_factor']==f['tiles'],'source/native tiled loop multiplicity conflict')
    ir=replace(ir,alignments=ir.alignments+(Alignment('product_native_normalization','multi_source_normalization',a.source_all(),tuple(n.id for n in ir.nodes),'closed registered typed SSA graph + independent R20 normalization; native induction/unroll checked; math/codec/exchange unique once; source first identity eliminated only in direct path'),))
    features=('closed_actual_TIR_and_C','typed_native_macro_graph','slot_carry','five_xor_rounds','leader_activity','native_induction','shared_alias_lifetimes','actual_public_host_binding');signature='cooperative-product:'+f['dtype']+':'+('staged' if f['staged'] else 'direct');dt=DT[f['dtype']]
    rule=Rule('m2.cooperative_product','1','family',SupportDomain(TARGET,(COMPILER,),(signature,),(dt,),('cta',),features),(dt,),(dt,),'FP32 slot chains, serial fold, five logical subgroup32 XOR rounds, eight leader partials and final thread0 fold','explicit issued global/shared bytes; staged/partial share byte0 only across disjoint phases','one or 2*tiles+1 CTA barrier rounds; participant threads never multiply rounds','native multiply normalization, real serial domains; conversion/shuffle are explicit positive capacity proxies','scalar evaluations, conversion macro equivalents, issued bytes and collective rounds',a.source_all(),'implemented')
    reg=RuleRegistry();reg.register(rule);match=reg.match(StructuralFeatures(TARGET,COMPILER,signature,dt,'cta',features,a.source_all()),'family')
    calls=sorted({v for fn in ll['reachable'] for i in fn['instructions'] for v in i['callees']});intr=[]
    declarations={}
    from ..parsers.static import split_args
    for line in by['llvm'].payload.splitlines():
        found=re.match(r'declare (.*?)@([\w.$]+)\((.*)\)',line)
        if found:
            typ=re.findall(TYPE_RE,found[1]);args=split_args(found[3]) if found[3].strip() else [];declarations[found[2]]=(typ[-1],tuple(re.match(TYPE_RE,x)[0] for x in args))
    for symbol in calls:
        need(symbol in declarations,'unknown native product intrinsic declaration');ret,args=declarations[symbol];sites=[i for fn in ll['reachable'] for i in fn['instructions'] if symbol in i['callees']]
        intr.append(IntrinsicReceipt(symbol,ret,args,tuple(i['id'] for i in sites),'qualified product compiler macro: typed operation/SSA/operands retained; semantic boundary checked by closed source/native contract','actual address/collective/codec side effects; not arbitrary external code','native loop/unroll and logical subgroup activity from evidence','entire reference graph match plus source/independent IR audit',tuple(a.src('llvm',i['line'])[0] for i in sites)))
    receipt=CatalogReceipt('ts-c500.production-rules/3',match,'cooperative_product',features,(rule,),(),tuple(intr),('direct identity multiply elimination explicit','FP16/BF16 conversion internal packing covered by conversion macro, not counted twice','five exchange rounds distinct from CTA barriers','bounded synthetic reference does not recover original input or device physical cost'))
    validate_ir(ir);return ir,receipt

def assemble(a,f):
    T=f['threads'];S=f['private_slots'];tile=T*S;dt=DT[f['dtype']];staged=f['staged'];native=[i for fn in a.ll['reachable'] for i in fn['instructions']];bars=[i for i in native if 'llvm.mxc.barrier' in i['callees']];shuffles=[i for i in native if 'llvm.mxc.bsm.bpermute' in i['callees']]
    # Shared declarations without an explicit lowered void* cast still start at byte0.
    a.buffers[a.buffers.index(a.buf('warp_prod'))]=replace(a.buf('warp_prod'),byte_offset=c(0),lifetime='subgroup partials, after all input tiles')
    if staged:
        a.buffers[a.buffers.index(a.buf('staged'))]=replace(a.buf('staged'),byte_offset=c(0),lifetime='input tile staging, before subgroup partials')
        a.buffers[a.buffers.index(a.buf('warp_prod'))]=replace(a.buf('warp_prod'),alias_of='staged')
    converted=a.buffer('converted',(S,),'fp32','private');peer=a.buffer('shuffle_peer',(1,),'fp32','private');leader=a.buffer('leader_accumulator',(1,),'fp32','private');other=a.buffer('leader_peer',(1,),'fp32','private');rounded=a.buffer('rounded_output',(1,),dt,'private')
    a.sym('slot','i64','root','lane');a.domain('slots','root','vector','slot',S,'native_per_thread_slots','eight independent per-thread slot chains')
    a.sym('leader','i64','root','thread');a.domain('leaders','root','parallel_group','leader',T//32,'logical_subgroup32_leaders','physical tx=32*leader, exactly8 active threads')
    a.domains[-1]=replace(a.domains[-1],active=e('eq',e('mod',s('tx'),c(32)),c(0),dtype='bool'))
    ts=a.scope('input_scope','root','loop');a.sym('tile','i64',ts,'loop');trips=f['tiles'] if staged else f['tiles']-1;a.domain('input_tiles',ts,'serial','tile',trips,'serial_input_tiles','native source Ktile carry; direct first tile peeled')
    idx=e('mul',s('tx'),c(S));source_tile=s('tile') if staged else e('add',s('tile'),c(1));global_base=(s('bx'),e('add',e('mul',source_tile,c(tile)),idx));seq=[]
    if staged:
        init=a.math('initialize_slots',c(1.,'fp32'),(),('slots',),domains=('threads','slots'),dest_indices=(s('slot'),),role='source identity, native loop phi initial operand')
        seq.append(a.node('initialize_slot_vector','vector',children=(init,),domain='slots'))
    else:
        seq.append(a.move('first_tile_load','x','held',S*2,('threads',),source_indices=(s('bx'),idx)))
        first=a.math('first_tile_convert_initializes_slots',e('cast',a.load('held',(s('slot'),)),dtype='fp32'),('held',),('slots',),domains=('threads','slots'),dest_indices=(s('slot'),),role='native first *1 eliminated; first input conversion initializes slot')
        seq.append(a.node('first_convert_vector','vector',children=(first,),domain='slots'))
        a.links.append(Alignment('source_identity_eliminated','eliminated',a.src('tir','slots[c]=1; first tile slots[c]*Cast(held[c])')+a.src('llvm','first tile converts, no corresponding first8fmul sites'),(first,),'first FP32 identity multiplication replaced by converted first tile; two source tiles retained through peeled first phase plus one-loop remainder'))
    if staged:
        body=[a.move('global_to_staged','x','staged',S*2,('threads','input_tiles'),ts,source_indices=global_base,dest_indices=(idx,)),a.sync('staged_ready',bars[0]['line'],('input_tiles',),ts),a.move('staged_to_held','staged','held',S*2,('threads','input_tiles'),ts,source_indices=(idx,))]
    else:body=[a.move('next_tile_load','x','held',S*2,('threads','input_tiles'),ts,source_indices=global_base)]
    cv=a.math('input_convert',e('cast',a.load('held',(s('slot'),)),dtype='fp32'),('held',),(converted.id,),domains=('threads','slots','input_tiles'),scope=ts,dest_indices=(s('slot'),),role='one normalized input conversion macro, internal packing not separately billed')
    mul=a.math('slot_accumulate',e('mul',a.load('slots',(s('slot'),)),a.load(converted.id,(s('slot'),)),dtype='fp32'),('slots',converted.id),('slots',),domains=('threads','slots','input_tiles'),scope=ts,dest_indices=(s('slot'),),role='eight independent FP32 carried slot chains')
    body.append(a.node('slot_vector','vector',ts,children=(cv,mul),domain='slots'))
    if staged:body.append(a.sync('staged_reuse_safe',bars[1]['line'],('input_tiles',),ts))
    loop=a.node('serial_input_tiles','for',ts,children=tuple(body),domain='input_tiles');seq.append(loop);a.deps.append(Dependency('slot_tile_carry','carry',mul,mul,None,loop,1,a.source_all()))
    seq.append(a.move('running_from_slot0','slots','running',4,('threads',),source_indices=(c(0),)))
    ps=a.scope('private_fold_scope','root','loop');a.sym('j','i64',ps,'loop');a.domain('private_fold',ps,'serial','j',S-1,'serial_private_fold','running[0] source c=1..7')
    fold=a.math('fold_private_slot',e('mul',a.load('running'),a.load('slots',(e('add',s('j'),c(1)),)),dtype='fp32'),('running','slots'),('running',),domains=('threads','private_fold'),scope=ps)
    fold_loop=a.node('serial_private_fold','for',ps,children=(fold,),domain='private_fold');seq.append(fold_loop);a.deps.append(Dependency('running_slot_fold_carry','carry',fold,fold,None,fold_loop,1,a.source_all()))
    for k,mask in enumerate((16,8,4,2,1)):
        ex=a.node('shuffle_round_'+str(k),'sync',sources=a.src('llvm',shuffles[k]['line'])+a.src('compile_input','__shfl_xor_sync width32 stage '+str(k)),buffer_reads=('running',),buffer_writes=(peer.id,),sync=SyncSpec('shuffle','logical_subgroup32',('threads',),'value exchange, not CTA barrier'),exchange=ExchangeOperation('bpermute','running','running',32,mask,15,15,False,e('bit_xor',s('tx'),c(mask))),work=a.work(1,'exchange_rounds'),semantic_role='all256 lanes perform one independent subgroup XOR exchange round')
        mm=a.math('shuffle_multiply_'+str(k),e('mul',a.load('running'),a.load(peer.id),dtype='fp32'),('running',peer.id),('running',),domains=('threads',) if k<4 else ('leaders',),role='last native multiply only subgroup leaders, other dead lanes eliminated')
        if k==4:mm=a.node('native_last_leader_multiply','if',children=(mm,),condition=e('eq',e('mod',s('tx'),c(32)),c(0),dtype='bool'),semantic_role='LLVM liveness removes last multiply from nonleaders')
        seq.extend((ex,mm))
    store=a.move('lane_leaders_to_shared','running','warp_prod',4,('leaders',),dest_indices=(e('floordiv',s('tx'),c(32)),));seq.append(a.node('leader_partials','if',children=(store,),condition=e('eq',e('mod',s('tx'),c(32)),c(0),dtype='bool')))
    seq.append(a.sync('partial_reduction_ready',bars[-1]['line']))
    tail=[a.move('thread0_load_first_partial','warp_prod',leader.id,4,source_indices=(c(0),))];fs=a.scope('thread0_fold_scope','root','loop');a.sym('w','i64',fs,'loop');a.domain('leader_fold',fs,'serial','w',T//32-1,'serial_thread0_fold','thread0 folds eight subgroup results, source w=1..7')
    read=a.move('thread0_load_next_partial','warp_prod',other.id,4,('leader_fold',),fs,source_indices=(e('add',s('w'),c(1)),));step=a.math('thread0_multiply_partial',e('mul',a.load(leader.id),a.load(other.id),dtype='fp32'),(leader.id,other.id),(leader.id,),domains=('leader_fold',),scope=fs);fl=a.node('serial_thread0_fold','for',fs,children=(read,step),domain='leader_fold');tail.append(fl);a.deps.append(Dependency('thread0_fold_carry','carry',step,step,None,fl,1,a.source_all()))
    tail.extend((a.move('thread0_final_shared_store',leader.id,'warp_prod',4),a.math('thread0_output_convert',e('cast',a.load(leader.id),dtype=dt),(leader.id,),(rounded.id,),role='actual single output conversion macro'),a.move('thread0_output_store',rounded.id,'out',2,dest_indices=(s('bx'),))))
    seq.append(a.node('thread0_final_fold','if',children=tuple(tail),condition=e('eq',s('tx'),c(0),dtype='bool')))
    return a.finish((a.node('thread_region','parallel',children=tuple(seq),domain='threads'),),'cooperative_product')
