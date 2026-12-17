"""Independent evidence->product IR review; never calls extractor/builder.

Shared closed source/native grammar is semantic registration; all expected IR
math, movement, counts, participation, aliases, hierarchy and value execution
below are independently derived from source shapes/native normalization.
"""
import math
from .prod_contract import validate_sources
from .parsers.static import tir_model,maca_model,llvm_module,host_model
from .prod_value_audit import check_values
from .address_audit import check_addresses
from ..execution_ir.schema import *
from ..execution_ir.validation import validate_ir
from ..unified_workflow.contracts import EvidenceAudit,AuditLine
DT={'float16':'fp16','bfloat16':'bf16','float32':'fp32'}
def C(x,t='i64'):return Expr('const',t,value=x)
def S(x,t='i64'):return Expr('symbol',t,symbol=x)
def E(op,*xs,t='i64'):return Expr(op,t,tuple(xs))
def L(b,dt='fp32',*ix):return Expr('load',dt,tuple(ix) or (C(0),),buffer=b)

def audit(bundle,ir,alignment=()):
    by={a.role:a for a in bundle.artifacts};by.update({a.id:a for a in bundle.artifacts});lines=[];diags=[];nodes={n.id:n for n in ir.nodes};buf={b.id:b for b in ir.buffers};dom={d.id:d for d in ir.domains}
    def check(key,ok,text,roles=('tir','compile_input','llvm')):
        refs=tuple(SourceRef(by[r].id,by[r].receipt.sha256,r,'independent product '+key,'selected core') for r in roles);lines.append(AuditLine(key,refs,ir.stages[0].symbol if ir.stages else '?','one source/compiled CTA structure','compiled execution fact',tuple(nodes),None,text,'mapped' if ok else 'conflict','' if ok else text))
        if not ok:diags.append(Diagnostic('PRODUCT_'+key.upper(),'error',text,tuple(nodes),'blocks build/freeze/analyze'))
    try:
        validate_ir(ir);data,f=validate_sources(bundle);bb,t,m,h,ll,r=data;stage=ir.stages[0];n=f['n'];staged=f['staged'];dt=DT[f['dtype']];trips=n//2048 if staged else n//2048-1
        check('launch',len(ir.stages)==1 and stage.role=='core' and tuple(x.value for x in stage.grid)==(f['m'],1,1) and tuple(x.value for x in stage.block)==(256,1,1),'actual full launch/threads, not just one CTA',('tir','actual_config','host'))
        check('identities',stage.symbol==m['symbol'] and stage.device_sha256==by['binary'].receipt.sha256 and stage.host_sha256==by['host'].receipt.sha256 and tuple((b.formal,b.actual,b.position) for b in stage.bindings)==h['bindings'],'binary and host/public/core argument identities separately anchored',('binary','host','tir'))
        actual=[(fn.symbol,tuple(fn.parameters),tuple(fn.blocks),[(i.id,i.result,i.opcode,i.representation_type,i.operands,i.successors,i.callees,i.block,i.expression_syntax,i.source.locator) for i in fn.instructions]) for fn in ir.native_functions];expected=[(fn['symbol'],tuple(fn['parameters']),tuple(fn['blocks']),[(i['id'],i['result'],i['opcode'],i['representation_type'],i['operands'],i['successors'],i['callees'],i['block'],i['text'],str(i['line'])) for i in fn['instructions']]) for fn in ll['reachable']]
        check('native_inventory',actual==expected and ir.excluded_functions==ll['excluded_functions'],'complete selected reachable SSA/CFG/opcode/operand/control/address inventory, not only counts')
        hashes={a.id:a.receipt.sha256 for a in bundle.artifacts};check('source_hashes',all(hashes.get(s.artifact_id)==s.sha256 for node in ir.nodes for s in node.sources) and all(hashes.get(i.source.artifact_id)==i.source.sha256 for fn in ir.native_functions for i in fn.instructions),'all semantic/native nodes tied to admitted actual sources')
        extra={'converted':((8,),'fp32'),'shuffle_peer':((1,),'fp32'),'leader_accumulator':((1,),'fp32'),'leader_peer':((1,),'fp32'),'rounded_output':((1,),dt)};expectedbuf={k:(b['shape'],DT[b['dtype']],'global' if b['scope']=='global' else 'shared' if b['scope'].startswith('shared') else 'private','public_input' if k=='x' else 'public_output' if k=='out' else 'workspace') for k,b in t['buffers'].items()};expectedbuf.update({k:(s,d,'private','workspace') for k,(s,d) in extra.items()})
        ok=set(buf)==set(expectedbuf)
        for key,(shape,dtype,space,identity) in expectedbuf.items():
            b=buf[key];strides=tuple(math.prod(shape[i+1:]) for i in range(len(shape)));ok=ok and tuple(x.value for x in b.shape)==shape and tuple(x.value for x in b.strides)==strides and b.storage_dtype==dtype and b.space==space and b.identity==identity
            want_alias='staged' if staged and key=='warp_prod' else None;ok=ok and b.alias_of==want_alias
            if key=='warp_prod' or staged and key=='staged':ok=ok and b.byte_offset==C(0)
            elif b.byte_offset is not None:ok=ok and b.byte_offset==C(0)
        check('all_buffers',ok,'every public/private/shared root, shape, dtype, strides, alias, byte offset and identity; output cannot alias input')
        check('lifetimes',not staged or 'before' in buf['staged'].lifetime and 'after' in buf['warp_prod'].lifetime,'shared byte0 reuse only after all staging loops complete')
        errors=check_addresses(ir);check('address_ranges',not errors,'typed address/index/stride/mask and bounded view ranges: '+str(errors))
        expected_domains={'threads':('threads',256),'slots':('vector',8),'leaders':('parallel_group',8),'input_tiles':('serial',trips),'private_fold':('serial',7),'leader_fold':('serial',7)};check('domains',{k:(d.kind,d.extent.value if isinstance(d.extent,Expr) else None) for k,d in dom.items()}==expected_domains and dom['leaders'].active==E('eq',E('mod',S('tx'),C(32)),C(0),t='bool'),'source serial trips and independent thread/vector/leader groups, no duplicate factors')
        seq=(['initialize_slot_vector'] if staged else ['first_tile_load','first_convert_vector'])+['serial_input_tiles','running_from_slot0','serial_private_fold']+sum(([f'shuffle_round_{k}',f'shuffle_multiply_{k}' if k<4 else 'native_last_leader_multiply'] for k in range(5)),[])+['leader_partials','partial_reduction_ready','thread0_final_fold'];check('root_order',stage.roots==('thread_region',) and nodes['thread_region'].kind=='parallel' and nodes['thread_region'].domain=='threads' and nodes['thread_region'].children==tuple(seq),'whole native phase order and owner topology')
        loops={'serial_input_tiles':('input_tiles',('global_to_staged','staged_ready','staged_to_held','slot_vector','staged_reuse_safe') if staged else ('next_tile_load','slot_vector')),'serial_private_fold':('private_fold',('fold_private_slot',)),'serial_thread0_fold':('leader_fold',('thread0_load_next_partial','thread0_multiply_partial'))}
        check('serial_tree',all(nodes[k].kind=='for' and nodes[k].domain==d and nodes[k].children==children for k,(d,children) in loops.items()),'true tile/private/leader serial loop tree and child ownership')
        check('carry', {(d.source,d.target,d.loop,d.distance) for d in ir.dependencies if d.kind=='carry'}=={('slot_accumulate','slot_accumulate','serial_input_tiles',1),('fold_private_slot','fold_private_slot','serial_private_fold',1),('thread0_multiply_partial','thread0_multiply_partial','serial_thread0_fold',1)},'all three actual carried states/ordered fold dependencies')
        exprs={'input_convert':(E('cast',L('held',dt,S('slot')),t='fp32'),('held',),('converted',),(S('slot'),)),'slot_accumulate':(E('mul',L('slots','fp32',S('slot')),L('converted','fp32',S('slot')),t='fp32'),('slots','converted'),('slots',),(S('slot'),)),'fold_private_slot':(E('mul',L('running'),L('slots','fp32',E('add',S('j'),C(1))),t='fp32'),('running','slots'),('running',),(C(0),)),'thread0_multiply_partial':(E('mul',L('leader_accumulator'),L('leader_peer'),t='fp32'),('leader_accumulator','leader_peer'),('leader_accumulator',),(C(0),)),'thread0_output_convert':(E('cast',L('leader_accumulator'),t=dt),('leader_accumulator',),('rounded_output',),(C(0),))}
        if staged:exprs['initialize_slots']=(C(1.,'fp32'),(),('slots',),(S('slot'),))
        else:exprs['first_tile_convert_initializes_slots']=(E('cast',L('held',dt,S('slot')),t='fp32'),('held',),('slots',),(S('slot'),))
        for k in range(5):exprs['shuffle_multiply_'+str(k)]=(E('mul',L('running'),L('shuffle_peer'),t='fp32'),('running','shuffle_peer'),('running',),(C(0),))
        check('typed_math',set(k for k,n in nodes.items() if n.kind=='math')==set(exprs) and all(nodes[k].expression==ex and nodes[k].buffer_reads==reads and nodes[k].buffer_writes==writes and nodes[k].destination_address.buffer==writes[0] and nodes[k].destination_address.indices==ix for k,(ex,reads,writes,ix) in exprs.items()),'all value operations/constants/operands/casts and actual mathematical/storage precision, not operator names')
        math_domains={'input_convert':('threads','slots','input_tiles'),'slot_accumulate':('threads','slots','input_tiles'),'fold_private_slot':('threads','private_fold'),'thread0_multiply_partial':('leader_fold',),'thread0_output_convert':()}
        math_domains['initialize_slots' if staged else 'first_tile_convert_initializes_slots']=('threads','slots')
        math_domains.update({'shuffle_multiply_'+str(k):('threads',) if k<4 else ('leaders',) for k in range(5)})
        check('typed_work_and_precision',all(nodes[k].work.per_invocation==C(1) and nodes[k].work.domains==ds and nodes[k].work.unit=='scalar_evaluations' and nodes[k].types.mathematical==nodes[k].expression.dtype and nodes[k].types.storage==buf[nodes[k].buffer_writes[0]].storage_dtype and nodes[k].types.program_pricing=='fp32' and not nodes[k].primitive_work and nodes[k].native_support is None for k,ds in math_domains.items()),'per-site active/serial/vector factors and true mathematical/storage/pricing precision; no injected primitive demands')
        tx=S('tx');ix=E('mul',tx,C(8));tile=S('tile') if staged else E('add',S('tile'),C(1));global_ix=(S('bx'),E('add',E('mul',tile,C(2048)),ix));moves={'running_from_slot0':('slots','running',(C(0),),(C(0),),4),'lane_leaders_to_shared':('running','warp_prod',(C(0),),(E('floordiv',tx,C(32)),),4),'thread0_load_first_partial':('warp_prod','leader_accumulator',(C(0),),(C(0),),4),'thread0_load_next_partial':('warp_prod','leader_peer',(E('add',S('w'),C(1)),),(C(0),),4),'thread0_final_shared_store':('leader_accumulator','warp_prod',(C(0),),(C(0),),4),'thread0_output_store':('rounded_output','out',(C(0),),(S('bx'),),2)}
        if staged:moves.update(global_to_staged=('x','staged',global_ix,(ix,),16),staged_to_held=('staged','held',(ix,),(C(0),),16))
        else:moves.update(first_tile_load=('x','held',(S('bx'),ix),(C(0),),16),next_tile_load=('x','held',global_ix,(C(0),),16))
        ok=set(k for k,v in nodes.items() if v.kind in ('read','write'))==set(moves)
        for k,(src,dst,si,di,bytes_) in moves.items():
            z=nodes[k];ok=ok and z.address.buffer==src and z.destination_address.buffer==dst and z.buffer_reads==(src,) and z.buffer_writes==(dst,) and z.address.indices==si and z.destination_address.indices==di and z.work.per_invocation==C(bytes_) and z.address.mask==z.destination_address.mask==C(True,'bool')
        check('all_memory_edges',ok,'every actual global/shared/private copy source/destination and full coordinate-dependent index; no wrong but self-consistent storage edge')
        check('leader_predicates',nodes['leader_partials'].condition==nodes['native_last_leader_multiply'].condition==E('eq',E('mod',tx,C(32)),C(0),t='bool') and nodes['leader_partials'].children==('lane_leaders_to_shared',) and nodes['native_last_leader_multiply'].children==('shuffle_multiply_4',) and nodes['thread0_final_fold'].condition==E('eq',tx,C(0),t='bool'),'native leader liveness and only thread0 final writes, over every tx')
        exs=[v for v in ir.nodes if v.sync and v.sync.kind=='shuffle'];check('exchange',len(exs)==5 and all(z.exchange==ExchangeOperation('bpermute','running','running',32,mask,15,15,False,E('bit_xor',tx,C(mask))) and z.sync.participants==('threads',) and z.buffer_reads==('running',) and z.buffer_writes==('shuffle_peer',) and z.work.domains==() for z,mask in zip(exs,(16,8,4,2,1))),'five actual subgroup exchanges, full participant instruction count distinct from barrier rounds')
        # Recompute dynamic counts from actual candidate tree, not claimed ledger.
        totals={'mul':0,'input_convert':0,'output_convert':0,'barrier':0,'exchange_rounds':0,'global_load_bytes':0,'global_store_bytes':0};seen=set()
        def walk(key,factor):
            z=nodes[key];seen.add(key)
            if z.kind=='for':factor*=int(dom[z.domain].extent.value)
            if z.work:
                count=z.work.per_invocation.value*factor*math.prod(dom[d].extent.value for d in z.work.domains if dom[d].kind!='serial')
                if z.kind=='math' and z.expression.op=='mul':totals['mul']+=count
                if z.kind=='math' and z.expression.op=='cast':totals['output_convert' if z.expression.dtype==dt else 'input_convert']+=count
                if z.sync:totals['barrier' if z.sync.kind=='barrier' else 'exchange_rounds']+=count
                if z.kind in ('read','write'):
                    if buf[z.address.buffer].space=='global':totals['global_load_bytes']+=count
                    if buf[z.destination_address.buffer].space=='global':totals['global_store_bytes']+=count
            for child in z.children:walk(child,factor)
        for root in stage.roots:walk(root,1)
        check('counts',totals=={'mul':n-(0 if staged else 2048)+7*256+4*256+8+7,'input_convert':n,'output_convert':1,'barrier':2*(n//2048)+1 if staged else 1,'exchange_rounds':5,'global_load_bytes':2*n,'global_store_bytes':2},'independent total scalar/native normalization and issued bytes; barrier never multiplied by threads: '+str(totals))
        check('node_inventory',seen==set(nodes) and len(nodes)==(36 if staged else 34),'complete reachable canonical node inventory; no extra unreviewed Compute')
        resources={x.name:x for x in ir.resources};check('resources',all(k in resources and resources[k].fact.value==v and resources[k].fact.origin=='direct_record' and not resources[k].model_consumed for k,v in r.items() if type(v)==int),'actual resource records retained, separate from logical buffer sizes and auto residency')
        if not diags:values=check_values(ir);check('actual_IR_values',values['status']=='pass',str(values))
    except Exception as ex:check('review_gap',False,type(ex).__name__+': '+str(ex))
    return EvidenceAudit('ts-c500.evidence-audit/2','pass' if not diags else 'partial','independent-product-review/1','does not call IR extractor or Builder; registered source/native grammar plus independently derived expected IR and actual cooperative IR execution',tuple(lines),tuple(diags),'bounded synthetic complete row/all256 lanes and full static source/native contract; not original input, final ISA/FTZ/bitwise or physical cost')
