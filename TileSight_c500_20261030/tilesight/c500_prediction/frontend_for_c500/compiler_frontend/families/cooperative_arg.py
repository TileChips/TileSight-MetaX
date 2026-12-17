"""Generalized faithful arg IR port from accepted M1 and reviewed R20 facts.

Actual source operation/shape/dtype controls this narrow family. It retains
While/Break, tile carry, NaN/tie priority and compiled workspace/exchanges.
Independent source/IR audits are mandatory before scientific consumption.
"""
from dataclasses import replace
import ast,re
from .compiled import Assembly,c,s,e,need,DT,SIZE,basename,product
from .refinements import physical_move
from ..parsers.static import call,literal,name,maca_model,tir_model,llvm_module,host_model
from ..parsers.cooperative_arg import source_facts
from ...execution_ir.schema import *
from ...execution_ir.validation import validate_ir
RULE='m2.cooperative_arg/1'
def _base(a,f,finalize=False):
    reductions=[x for x in a.t['calls'] if call(x,'reduce')];breaks=[x for x in a.t['calls'] if call(x,'loop_break')];need(len(reductions)==1 and len(breaks)==2 and literal(reductions[0].args[2])=='max','arg first-hit max domain')
    serial=[x for x in a.t['loops'] if x['kind']=='range'];outer=[x for x in serial if all(x['line']<b.lineno<=x['end_line'] for b in breaks)];need(len(outer)==1 and outer[0]['extent']==f['tiles'],'M1 arg single-tile source domain')
    x=next(k for k,b in a.t['buffers'].items() if b['scope']=='global' and b['dtype'] in ('float16','bfloat16'));out=next(k for k,b in a.t['buffers'].items() if b['scope']=='global' and b['dtype']=='int64');rows,total_width=a.t['buffers'][x]['shape'];width=f['tile_n']
    searches=[x for x in serial if any(x['line']<b.lineno<=x['end_line'] for b in breaks) and x not in outer];need(len(searches)==2 and all(x['extent']==width for x in searches),'arg bounded searches')
    cast=next(s for s in a.t['stores'] if call(s.value,'Cast') and literal(s.value.args[0])=='float32');shared=basename(cast.value.args[1]);fp=basename(cast.targets[0]);frag=basename(reductions[0].args[0].args[0]);extreme=basename(reductions[0].args[1].args[0]);native=[i for f in a.ll['reachable'] for i in f['instructions']];bars=[i for i in native if 'llvm.mxc.barrier' in i['callees']]
    direct_copy=any(call(n,'copy') and basename(n.args[0].args[0])==fp and basename(n.args[1].args[0])==frag for n in a.t['calls'])
    sanitize=[st for st in a.t['stores'] if basename(st.targets[0])==fp and call(st.value,'if_then_else') and call(st.value.args[0],'isnan')]
    need(len(sanitize)==1,'one source NaN replacement')
    source_bars=len(a.m['barrier_lines']);need(len(bars)>source_bars,'helper lowering barriers not recovered')
    local_loop=next(x for x in a.m['loops'] if x['variable']=='rv');local=local_loop['extent'];need(local*a.m['threads']==width,'arg private reduction layout mismatch')
    # Workspace equal-offset source alias, derived from the actual compile input.
    if not any(b.id=='workspace' for b in a.buffers):a.buffer('workspace',(a.m['threads'],),'fp32','shared')
    a.buffers[a.buffers.index(a.buf('workspace'))]=replace(a.buf('workspace'),alias_of=shared if f['workspace_aliases_input'] else None,byte_offset=c(a.offsets['workspace']['byte_offset']))
    seq=[a.move('load_arg',x,shared,width*2,source_indices=(s('bx'),e('mul',s('t'),c(width)))),a.sync('input_ready',bars[0]['line'])]
    half_arr=next(x for x in a.m['private_arrays'] if x['ctype']==('half_t' if f['dtype']=='float16' else 'bfloat16_t') and 'local_cast' in x['buffer'])
    fp_arr=next(x for x in a.m['private_arrays'] if x['ctype']=='float' and x['buffer'].endswith('local_cast'))
    lane_count=half_arr['elements'];need(fp_arr['elements']==lane_count,'arg cast private lane mismatch')
    groups=width//(a.m['threads']*lane_count);need(groups*lane_count*a.m['threads']==width,'arg cast domain coverage')
    hb=a.buffer(half_arr['buffer'],(lane_count,),DT[f['dtype']],'private',sources=a.src('compile_input',half_arr['line']))
    fb=a.buffer(fp_arr['buffer'],(lane_count,),'fp32','private',sources=a.src('compile_input',fp_arr['line']))
    a.sym('cg','i64','root','lane');a.sym('cv','i64','root','lane');a.domain('cast_groups','root','vector','cg',groups,'unrolled_cast_groups','native unrolled group count');a.domain('cast_lanes','root','vector','cv',lane_count,'packed_conversion_lanes','native vector scalar lanes')
    offset=e('add',e('mul',s('cg'),c(a.m['threads']*lane_count)),e('mul',s('tx'),c(lane_count)))
    read=a.move('read_arg_shared',shared,hb.id,lane_count*2,('threads','cast_groups'),source_indices=(c(0),offset))
    cast_node=a.math('cast_arg',e('cast',a.load(hb.id,(s('cv'),)),dtype='fp32'),(hb.id,),(fb.id,),domains=('threads','cast_groups','cast_lanes'),role='native_scalar_conversion')
    cast_vector=a.node('cast_lane_vector','vector',children=(cast_node,),domain='cast_lanes')
    write=a.move('write_arg_fp32',fb.id,fp,lane_count*4,('threads','cast_groups'),dest_indices=(c(0),offset))
    seq.append(a.node('cast_group_vector','vector',children=(read,cast_vector,write),domain='cast_groups'));seq.append(a.sync('cast_ready',bars[1]['line']))
    def search(label,source_loop,nan):
        scope=a.scope(label+'_scope','root','while');j=a.sym(label+'_j','i64',scope,'loop');domain=a.domain(label+'_bound',scope,'serial',label+'_j',source_loop['extent'],label+'_search','data-dependent first-hit iterations unknown')
        register=a.buffer(label+'_value',(1,),'fp32','private');flag=a.buffer(label+'_flag',(1,),'bool','private');index=a.buffer(label+'_index',(1,),'i64','private')
        value=a.load(register.id);condition=e('isnan',value,dtype='bool') if nan else e('eq',value,a.load(extreme),dtype='bool')
        load=a.move(label+'_load',fp,register.id,4,('threads',domain),scope,source_indices=(c(0),j))
        compare=a.math(label+'_compare',condition,(register.id,) if nan else (register.id,extreme),(flag.id,),domains=('threads',domain),scope=scope,unknown=True)
        assign=a.math(label+'_assign',e('add',e('mul',s('t'),c(width)),j),(),(index.id,),domains=('threads',domain),scope=scope,unknown=True,role='conditional first-hit assignment')
        br=a.node(label+'_break','break',scope,sources=a.src('tir',next(b.lineno for b in breaks if source_loop['line']<b.lineno<=source_loop['end_line'])),semantic_role='first-hit break')
        cond=a.node(label+'_if','if',scope,children=(assign,br),condition=a.load(flag.id),semantic_role='data-dependent search hit')
        loop=a.node(label+'_loop','while',scope,children=(load,compare,cond),domain=domain,condition=e('lt',j,c(width),dtype='bool'),semantic_role='actual trip count unknown; finite bound from compiler')
        initial=a.math(label+'_init',c(total_width if nan else 0,'i64'),(),(index.id,),a.m['threads'],role='first-hit sentinel initialization')
        return a.node(label+'_search','sequence',children=(initial,loop)),index.id
    first,nan_idx=search('nan_search',searches[0],True);seq.append(first);seq.append(a.sync('search_nan_done',bars[2]['line']))
    a.sym('sg','i64','root','lane');a.domain('sanitize_groups','root','vector','sg',local,'unrolled_sanitize_groups','native per-thread shared element groups')
    element=e('add',e('mul',s('sg'),c(a.m['threads'])),s('tx'))
    value=a.load(fp,(c(0),element));clean=e('select',e('isnan',value,dtype='bool'),Expr('positive_infinity' if f['operation']=='min' else 'negative_infinity','fp32'),value,dtype='fp32')
    clean_id=a.math('sanitize_nan',clean,(fp,),(fp,),domains=('threads','sanitize_groups'),role='ordered NaN-to-negative-infinity selection')
    seq.append(a.node('sanitize_vector','vector',children=(clean_id,),domain='sanitize_groups'));seq.append(a.sync('reduction_ready',bars[3]['line']))
    a.sym('lg','i64','root','lane');a.domain('fragment_load_groups','root','vector','lg',groups,'unrolled_fragment_load_groups','native float4 fragment loads')
    offset=e('add',e('mul',s('lg'),c(a.m['threads']*lane_count)),e('mul',s('tx'),c(lane_count)))
    load_id=a.move('load_fragment',fp,frag,lane_count*4,('threads','fragment_load_groups'),source_indices=(c(0),offset),dest_indices=(e('mul',s('lg'),c(lane_count)),))
    seq.append(a.node('fragment_load_vector','vector',children=(load_id,),domain='fragment_load_groups'))
    seq.append(a.math('init_extreme',Expr('negative_infinity','fp32'),(),(extreme,),a.m['threads'],role='reduction identity'))
    scope=a.scope('reduce_scope','root','loop');rv=a.sym('rv','i64',scope,'loop');a.domain('local_reduce',scope,'serial','rv',local,'serial_local_reduce','per-thread reordered native private reduction')
    idx=e('add',e('mul',e('bit_and',rv,c(7)),c(4)),e('shift_right',rv,c(3)))
    pair=a.math('private_max',e('max',a.load(extreme),a.load(frag,(idx,)),dtype='fp32'),(extreme,frag),(extreme,),domains=('threads','local_reduce'),scope=scope)
    seq.append(a.node('local_reduce_loop','for',scope,children=(pair,),domain='local_reduce'));seq.append(a.sync('private_reduce_done',bars[4]['line']))
    # Preserve helper order from reachable LLVM, not a guessed source barrier count.
    helper=[i for i in native if bars[4]['line']<i['line']<bars[-1]['line'] and (i['callees'] and any(c in {'llvm.mxc.barrier','llvm.mxc.bsm.bpermute','llvm.mxc.update.shfl.i32','llvm.maxnum.f32'} for c in i['callees']))]
    for ordinal,ins in enumerate(helper):
        if 'llvm.mxc.barrier' in ins['callees']:seq.append(a.sync('helper_barrier_'+str(ordinal),ins['line']))
        elif 'llvm.maxnum.f32' in ins['callees']:
            operands=[]
            for operand in ins['operands']:
                operands.append(a.sym('native_'+operand,'fp32','root','native_ssa'))
            if len(operands)==1 and '0xFFF0000000000000' in ins['text']:operands.append(Expr('negative_infinity','fp32'))
            need(len(operands)==2,'native helper max operand typing')
            seq.append(a.math('helper_max_'+str(ordinal),e('max',*operands,dtype='fp32'),(extreme,),(extreme,),a.m['threads'],role='collective pair from exact native SSA operands'))
        else:
            seq.append(a.node('exchange_'+str(ordinal),'sync',sources=a.src('llvm',ins['line']),work=a.work(1,'exchange_rounds'),sync=SyncSpec('shuffle','warp',('threads',),'target lane exchange'),buffer_reads=(extreme,),buffer_writes=(extreme,),semantic_role='native_exchange_with_mask; cost nominal-participant projection'))
    seq.append(a.sync('extreme_ready',bars[-1]['line']));second,hit_idx=search('match_search',searches[1],False);seq.append(second)
    pick=e('select',e('lt',a.load(nan_idx),c(total_width),dtype='bool'),a.load(nan_idx),a.load(hit_idx),dtype='i64')
    result=a.buffer('chosen_index',(1,),'i64','private');seq.append(a.math('choose_first_nan_or_hit',pick,(nan_idx,hit_idx),(result.id,),a.m['threads'],role='first occurrence and NaN precedence'))
    store=a.move('store_index',result.id,out,8,dest_indices=(s('bx'),));seq.append(a.node('output_leader','if',children=(store,),condition=e('eq',s('tx'),c(0),dtype='bool'),semantic_role='one active thread'))
    roots=(a.node('thread_region','parallel',children=tuple(seq),domain='threads'),)
    return a.finish(roots,'arg_search_reduce') if finalize else roots


def _refine(a,f):
    import re
    from ..parsers.maca_expressions import copy_accesses
    from ..parsers.static import split_args
    need('tl_common_header' in a.by and 'tl_reduce_header' in a.by,'pinned archived TileLang helper headers required')
    header=a.by['tl_reduce_header'].payload;common=a.by['tl_common_header'].payload
    need('red_buf[threadIdx.x - thread_offset] = x;' in header and 'red_buf[(threadIdx.x - thread_offset) ^ offset]' in header,'archived butterfly shared semantics')
    need(all(token in common for token in ('0x0b1','0x04e','0x104','0x114','0x128')),'archived XOR/DPP control mapping missing')
    roots=_base(a,f,finalize=False);nodes={n.id:n for n in a.nodes};root=nodes[roots[0]];seq=list(root.children)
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
    v=a.load(scratch.id);expr=e('select',e('isnan',v,dtype='bool'),Expr('positive_infinity' if f['operation']=='min' else 'negative_infinity','fp32'),v,dtype='fp32')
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
    return roots



def generate(bundle):
    from ..arg_contract import validate_sources
    validate_sources(bundle)
    f=source_facts(bundle);by={x.role:x for x in bundle.artifacts};by.update({x.id:x for x in bundle.artifacts});t=tir_model(by['tir'].payload);m=maca_model(by['compile_input'].payload);h=host_model(by['host'].payload,m['symbol'],m['parameters']);ll=llvm_module(by['llvm'].payload,m['symbol']);r=by['actual_config'].payload['resources'];a=Assembly(bundle,(by,t,m,h,ll,r));a.sym('t','i64','root','loop');a.domain('input_tiles','root','serial','t',f['tiles'],'source_tile_loop','source tile count, cross-tile row state and global index offset');roots=_refine(a,f);nodes={n.id:n for n in a.nodes};root=nodes[roots[0]];seq=list(root.children)
    # The full source guard is retained with its explicit eliminated relation:
    # 0<=t<tiles, 0<=j<4096, N=tiles*4096 => t*4096+j<N. Actual C/LLVM
    # contain only NaN/equality testing, so no second bound compare is billed.
    a.links.append(Alignment('source_index_bound_eliminated','eliminated',a.src('tir','both first-hit guards t*4096+j<N')+a.src('compile_input','only NaN/equality remains')+a.src('llvm','true finite tile/inner induction bounds'),('nan_search_compare','match_search_compare'),'for all t in[0,'+str(f['tiles']-1)+'] and j in[0,4095], t*4096+j<'+str(f['columns'])+'; source expression retained as an eliminated condition, not a native compare'))
    base_id=None
    if f['tiles']>1:
        base=a.buffer('native_tile_base',(1,),'i64','private');base_id=a.math('native_tile_base_index',e('shift_left',s('t'),c(12)),(),(base.id,),domains=('threads',),role='one native i64 shl by12 per source tile, reused by both searches');seq.insert(0,base_id)
    for label in ('nan_search','match_search'):
        n=nodes[label+'_assign'];j=s(label+'_j');a.nodes[a.nodes.index(n)]=replace(n,expression=e('add',a.load('native_tile_base'),j) if base_id else e('cast',j,dtype='i64'),buffer_reads=('native_tile_base',) if base_id else ())
    if f['operation']=='min':
        frag=nodes['private_max'].buffer_reads[1];a.sym('nv','i64','root','lane');a.domain('negate_lanes','root','vector','nv',32,'per_thread_negated_fragment','each source row fragment promoted then negated once')
        neg=a.math('argmin_negate_input',e('neg',a.load(frag,(s('nv'),)),dtype='fp32'),(frag,),(frag,),domains=('threads','negate_lanes'),dest_indices=(s('nv'),),role='TIR multiply by-1 normalized to32 native fneg/thread')
        reg=a.node('argmin_negate_vector','vector',children=(neg,),domain='negate_lanes');seq.insert(seq.index('init_extreme'),reg)
        extreme=nodes['private_max'].buffer_writes[0];restore=a.math('argmin_restore_extreme',e('neg',a.load(extreme),dtype='fp32'),(extreme,),(extreme,),domains=('threads',),role='native final fneg restores original-sign minimum');seq.insert(seq.index('extreme_ready'),restore)
    # Single-tile M1 could optimize this state away. Multi-tile/argmin IR keeps
    # the actual source state update, independently of the Program projection.
    chosen=nodes['choose_first_nan_or_hit'].buffer_writes[0];extreme=nodes['private_max'].buffer_writes[0];oldstore=nodes['store_index'];seq.remove('output_leader');a.nodes=[n for n in a.nodes if n.id not in ('store_index','output_leader')]
    flag=a.buffer('tile_nan_present',(1,),'bool','private');test=a.math('test_tile_nan',e('lt',a.load('nan_search_index'),c(f['columns']),dtype='bool'),('nan_search_index',),(flag.id,),domains=('threads',))
    # Reuse the one shared native integer predicate for both NaN selections.
    pick=nodes['choose_first_nan_or_hit'];a.nodes[a.nodes.index(pick)]=replace(pick,expression=e('select',a.load(flag.id),a.load('nan_search_index'),a.load('match_search_index'),dtype='i64'),buffer_reads=(flag.id,'nan_search_index','match_search_index'))
    seq.insert(seq.index('choose_first_nan_or_hit'),test)
    nanext=a.math('tile_nan_extreme',e('select',a.load(flag.id),Expr('nan','fp32'),a.load(extreme),dtype='fp32'),(flag.id,extreme),(extreme,),domains=('threads',));seq.append(nanext)
    names=('tile_is_nan','row_is_nan','numeric_better','take_tile');flags={n:a.buffer(n,(1,),'bool','private').id for n in names}
    seq.append(a.math('tile_nan_flag',e('isnan',a.load(extreme),dtype='bool'),(extreme,),(flags['tile_is_nan'],),domains=('threads',)))
    seq.append(a.math('row_nan_flag',e('isnan',a.load('row_extreme'),dtype='bool'),('row_extreme',),(flags['row_is_nan'],),domains=('threads',)))
    tn=a.load(flags['tile_is_nan']);rn=a.load(flags['row_is_nan']);better=e('and',e('not',tn,dtype='bool'),e('and',e('not',rn,dtype='bool'),e('lt' if f['operation']=='min' else 'gt',a.load(extreme),a.load('row_extreme'),dtype='bool'),dtype='bool'),dtype='bool')
    seq.append(a.math('numeric_better',better,(flags['tile_is_nan'],flags['row_is_nan'],extreme,'row_extreme'),(flags['numeric_better'],),domains=('threads',),unknown=True,role='source short-circuit work path unknown'))
    take=e('or',e('eq',a.load('initialized'),c(0,'i32'),dtype='bool'),e('or',e('and',tn,e('not',rn,dtype='bool'),dtype='bool'),e('or',e('and',tn,e('and',rn,e('lt',a.load(chosen),a.load('out_idx'),dtype='bool'),dtype='bool'),dtype='bool'),a.load(flags['numeric_better']),dtype='bool'),dtype='bool'),dtype='bool')
    seq.append(a.math('take_tile',take,('initialized',flags['tile_is_nan'],flags['row_is_nan'],chosen,'out_idx',flags['numeric_better']),(flags['take_tile'],),domains=('threads',),unknown=True,role='initialized/NaN/strict improvement/first index source merge'))
    newidx=a.math('update_row_index',e('select',a.load(flags['take_tile']),a.load(chosen),a.load('out_idx'),dtype='i64'),(flags['take_tile'],chosen,'out_idx'),('out_idx',),domains=('threads',));newval=a.math('update_row_extreme',e('select',a.load(flags['take_tile']),a.load(extreme),a.load('row_extreme'),dtype='fp32'),(flags['take_tile'],extreme,'row_extreme'),('row_extreme',),domains=('threads',));initialized=a.math('set_initialized',c(1,'i32'),(),('initialized',),domains=('threads',));seq.extend((newidx,newval,initialized))
    # Work is still per source serial iteration; the builder counts the outer
    # Loop once. Data-dependent While activity remains Unknown, never zero.
    bodyset=set()
    def walk(key):
        if key in bodyset:return
        bodyset.add(key)
        for ch in next(n for n in a.nodes if n.id==key).children:walk(ch)
    for key in seq:walk(key)
    for i,n in enumerate(a.nodes):
        if n.id in bodyset and n.work and 'input_tiles' not in n.work.domains:
            domains=n.work.domains+('input_tiles',);actual=n.work.actual_executions if isinstance(n.work.actual_executions,Unknown) else c(product(next(d.extent.value for d in a.domains if d.id==did) for did in domains));a.nodes[i]=replace(n,work=replace(n.work,domains=domains,actual_executions=actual))
    loop=a.node('source_tile_loop','for',children=tuple(seq),domain='input_tiles')
    init=[a.math('initialize_row_extreme',Expr('positive_infinity' if f['operation']=='min' else 'negative_infinity','fp32'),(),('row_extreme',),domains=('threads',)),a.math('initialize_row_index',c(0,'i64'),(),('out_idx',),domains=('threads',)),a.math('initialize_row_state',c(0,'i32'),(),('initialized',),domains=('threads',))]
    store=a.move('store_index','out_idx','out',8,dest_indices=(s('bx'),));leader=a.node('output_leader','if',children=(store,),condition=e('eq',s('tx'),c(0),dtype='bool'),semantic_role='only tx0 after all source tiles stores int64 index')
    a.nodes=[replace(n,children=tuple(init)+(loop,leader)) if n.id==root.id else n for n in a.nodes]
    for key in (newidx,newval,initialized):a.deps.append(Dependency('row_carry_'+key,'carry',key,key,None,loop,1,a.source_all()))
    a.links=[l for l in a.links if l.id!='single_tile_row_state'];a.links.append(Alignment('arg_source_native_binding','expanded',a.source_all(),tuple(bodyset),'source outer tile carry/first-hit/NaN/tie state retained; native max/negate/helper exchanges and8barrier/tile explicit; original dynamic While trip unknown'))
    ir=a.finish(roots,'cooperative_arg');ir=replace(ir,schema='ts-c500.execution-ir/1.3',frontend_version='compiled-cooperative-arg/1',rule_versions=(RULE,));validate_ir(ir);return ir,f,(by,t,m,h,ll,r)


def extract(bundle):
    from ..production_rules import CatalogReceipt,IntrinsicReceipt,COMPILER,TARGET,TYPE_RE
    from ..rules import Rule,RuleRegistry,SupportDomain,StructuralFeatures
    from ..parsers.static import split_args,UnsupportedSyntax
    try:ir,f,data=generate(bundle)
    except (ValueError,KeyError,StopIteration,TypeError,IndexError) as ex:raise UnsupportedSyntax(str(ex)) from ex
    by,t,m,h,ll,r=data;refs=tuple(SourceRef(by[k].id,by[k].receipt.sha256,k,'complete first-hit source/compiled domain','selected core') for k in ('tir','compile_input','llvm'))
    features=('closed_actual_TIR_and_C','qualified_native_CFG','first_hit_while_break','source_tile_carry','NaN_tie_first_index','exact_workspace_and_exchanges','actual_ABI_and_launch');dt=DT[f['dtype']];signature='cooperative-arg:'+f['dtype']+':'+f['operation']+':'+str(f['tiles'])
    rule=Rule('m2.cooperative_arg','1','family',SupportDomain(TARGET,(COMPILER,),(signature,),(dt,),('cta',),features),(dt,),('i64',),'firstNaN else first extreme index; FP32 reduction, actual negate/max/negate for min; explicit source tile row carry','actual uint4 input/codec/shared search/workspace and DPP graph','8CTA rounds and7native lane exchanges/tile, separate participation','full static source loop bounds; actual early-break trips unknown, fixed path projection','scalar evaluations/issued bytes/collective rounds, each domain once',refs,'implemented')
    reg=RuleRegistry();reg.register(rule);match=reg.match(StructuralFeatures(TARGET,COMPILER,signature,dt,'cta',features,refs),'family');declarations={}
    for line in by['llvm'].payload.splitlines():
        found=re.match(r'declare (.*?)@([\w.$]+)\((.*)\)',line)
        if found:
            typ=re.findall(TYPE_RE,found[1]);args=split_args(found[3]) if found[3].strip() else [];declarations[found[2]]=(typ[-1],tuple(re.match(TYPE_RE,x)[0] for x in args))
    intr=[]
    for symbol in sorted({c for fn in ll['reachable'] for i in fn['instructions'] for c in i['callees']}):
        need(symbol in declarations,'unknown native arg intrinsic declaration');ret,args=declarations[symbol];sites=[i for fn in ll['reachable'] for i in fn['instructions'] if symbol in i['callees']]
        intr.append(IntrinsicReceipt(symbol,ret,args,tuple(i['id'] for i in sites),'qualified complete native/control/memory arg macro; exact typed SSA retained','actual address/codec/collective effects','static source loops plus unknown actual first-hit paths','complete source/C/native contract AND independent IR structure/value audit',tuple(SourceRef(by['llvm'].id,by['llvm'].receipt.sha256,'llvm',str(i['line']),'selected core') for i in sites)))
    return ir,CatalogReceipt('ts-c500.production-rules/3',match,'cooperative_arg',features,(rule,),(),tuple(intr),('first-hit actual counts unknown','no original input recovered','all source control/carry retained','source bound compare eliminated only by exact complete tile-domain proof','full-bound Program projection is a registered assumption, not original path timing'))
