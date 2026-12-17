"""Independent source->general arg IR review, no extractor/Builder calls.

Reuses accepted source/buffer/physical exchange and bounded memory contracts;
expected values/units below are derived independently from raw evidence.
"""
import ast,math,re
from .arg_contract import validate_sources
from .buffer_audit import expected_buffers
from .address_audit import check_addresses
from .rich_audit import inventory,require_work,bounded
from .arg_value_audit import check_values
from ..execution_ir.schema import *
from ..execution_ir.validation import validate_ir
from ..unified_workflow.contracts import EvidenceAudit,AuditLine

def C(v,t='i64'):return Expr('const',t,value=v)
def S(v,t='i64'):return Expr('symbol',t,symbol=v)
def E(op,*args,t='i64'):return Expr(op,t,tuple(args))
def L(b,t='fp32',*ix):return Expr('load',t,tuple(ix) or (C(0),),buffer=b)

def audit(bundle,ir,alignment=()):
    by={a.role:a for a in bundle.artifacts};by.update({a.id:a for a in bundle.artifacts});nodes={n.id:n for n in ir.nodes};bufs={b.id:b for b in ir.buffers};domains={d.id:d for d in ir.domains};lines=[];diags=[]
    def check(key,ok,msg,refs=('tir','compile_input','llvm')):
        src=tuple(SourceRef(by[k].id,by[k].receipt.sha256,k,'independent arg '+key,'selected core') for k in refs);lines.append(AuditLine(key,src,ir.stages[0].symbol if ir.stages else '?','actual source/compiled execution domains','compiled execution fact',tuple(nodes),None,msg,'mapped' if ok else 'conflict','' if ok else msg))
        if not ok:diags.append(Diagnostic('ARG_'+key.upper(),'error',msg,tuple(nodes),'blocks build/freeze/analyze'))
    try:
        validate_ir(ir);data,f=validate_sources(bundle);by_,t,m,h,ll,r=data;stage=ir.stages[0];tiles=f['tiles'];width=f['tile_n'];columns=f['columns'];dtype={'float16':'fp16','bfloat16':'bf16'}[f['dtype']];minimum=f['operation']=='min';native=[i for fn in ll['reachable'] for i in fn['instructions']]
        check('launch_binding',len(ir.stages)==1 and stage.role=='core' and stage.symbol==m['symbol'] and tuple(x.value for x in stage.grid)==(f['rows'],1,1) and tuple(x.value for x in stage.block)==(128,1,1) and stage.device_sha256==by['binary'].receipt.sha256 and stage.host_sha256==by['host'].receipt.sha256 and tuple((x.formal,x.actual,x.position) for x in stage.bindings)==h['bindings'],'actual launch and separate ordered public/host/core/device identity')
        hashes={a.id:a.receipt.sha256 for a in bundle.artifacts};check('source_hashes',all(hashes.get(s.artifact_id)==s.sha256 for n in ir.nodes for s in n.sources),'each semantic source/hash admitted')
        actual=[(fn.symbol,fn.parameters,fn.blocks,[(i.id,i.result,i.opcode,i.representation_type,i.operands,i.successors,i.callees,i.block,i.expression_syntax,i.source.locator) for i in fn.instructions]) for fn in ir.native_functions];wanted=[(fn['symbol'],fn['parameters'],tuple(fn['blocks']),[(i['id'],i['result'],i['opcode'],i['representation_type'],i['operands'],i['successors'],i['callees'],i['block'],i['text'],str(i['line'])) for i in fn['instructions']]) for fn in ll['reachable']];check('native_complete',actual==wanted and ir.excluded_functions==ll['excluded_functions'],'complete selected typed SSA/CFG/operands/conditions/memory graph, no unexamined native extra work')
        expected=expected_buffers(by,t,m)
        def add(key,dt,n=1,space='private',alias=None,offset=None):expected[key]={'shape':(n,),'strides':(1,),'dtype':dt,'space':space,'alias':alias,'offset':offset}
        for pre in ('nan_search','match_search'):
            for suffix,dt in (('value','fp32'),('flag','bool'),('index','i64')):add(pre+'_'+suffix,dt)
        for key,dt in [('chosen_index','i64'),('sanitize_value','fp32'),('workspace_peer','fp32'),('lane_identity_token','i32'),('tile_nan_present','bool'),('tile_is_nan','bool'),('row_is_nan','bool'),('numeric_better','bool'),('take_tile','bool')]:add(key,dt)
        add('workspace','fp32',128,'shared','shared_buf' if tiles==1 else None,f['physical_shared_offsets']['workspace'])
        for k in range(7):add('exchange_value_'+str(k),'fp32')
        if tiles>1:add('native_tile_base','i64')
        bad=[]
        for key,b in expected.items():
            a=bufs.get(key)
            if a is None:
                if not b.get('optional_source_temporary'):bad.append(key+':missing')
                continue
            identity='public_input' if key=='x' else 'public_output' if key=='out' else 'workspace';shape=tuple(v.value for v in a.shape);stride=tuple(v.value for v in a.strides)
            if (shape,stride,a.storage_dtype,a.space,a.identity,a.alias_of)!=(tuple(b['shape']),tuple(b['strides']),b['dtype'],b['space'],identity,b['alias']):bad.append(key+':root/view/type/shape/stride/identity')
            if a.scope!='root':bad.append(key+':scope')
            want_offset=f['physical_shared_offsets'].get(key) if a.space=='shared' else b['offset'];actual_offset=a.byte_offset.value if a.byte_offset else None
            if actual_offset!=want_offset:bad.append(key+':offset')
        if set(bufs)-set(expected):bad.append('unproved extra allocations '+repr(set(bufs)-set(expected)))
        check('all_buffers',not bad,'complete input/output/private/shared root, alias, shape, stride, precision, offset and identity: '+repr(bad));errors=check_addresses(ir);check('address_ranges',not errors,'typed byte/index/mask/view bounds '+repr(errors))
        wanted_domains={'threads':128,'input_tiles':tiles,'input_groups':4,'cast_groups':8,'cast_lanes':4,'sanitize_groups':32,'fragment_load_groups':8,'local_reduce':32,'nan_search_bound':4096,'match_search_bound':4096}
        if minimum:wanted_domains['negate_lanes']=32
        check('all_domains',set(domains)==set(wanted_domains) and all(d.extent==C(wanted_domains[k]) for k,d in domains.items()) and domains['input_tiles'].kind=='serial' and domains['local_reduce'].kind=='serial' and all(domains[k].kind=='serial' for k in ('nan_search_bound','match_search_bound')),'actual source/native serial/vector/thread domains, no multiplicity guessed from sites')
        whiles=[n for n in ir.nodes if n.kind=='while'];breaks=[n for n in ir.nodes if n.kind=='break'];check('first_hit_control',len(whiles)==len(breaks)==2 and all(n.condition==E('lt',S(domains[n.domain].iterator),C(width),t='bool') for n in whiles) and nodes['nan_search_compare'].expression==E('isnan',L('nan_search_value'),t='bool') and nodes['match_search_compare'].expression==E('eq',L('match_search_value'),L('tile_extreme'),t='bool'),'two genuine finite While/Break and exact NaN/ordered-equality predicates; original trip counts unknown')
        check('source_bound_eliminated',any(a.id=='source_index_bound_eliminated' and a.relation=='eliminated' and set(a.nodes)=={'nan_search_compare','match_search_compare'} for a in ir.alignments),'source t*4096+j<N condition retained with proof from exact source tile/inner domains; not another native compare')
        for label in ('nan_search','match_search'):
            n=nodes[label+'_assign'];want=E('add',L('native_tile_base','i64'),S(label+'_j')) if tiles>1 else E('cast',S(label+'_j'),t='i64');check(label+'_index',n.expression==want and nodes[label+'_init'].expression==C(columns if label=='nan_search' else 0,'i64'),'true int64 first index/sentinel, global tile offset only once')
        if tiles>1:check('native_tile_index',nodes['native_tile_base_index'].expression==E('shift_left',S('t'),C(12)) and nodes['native_tile_base_index'].work.domains==('threads','input_tiles'),'one actual native i64 tile<<12 reused by both searches')
        check('unknown_search_activity',all(isinstance(n.work.actual_executions,Unknown) for n in ir.nodes if n.work and any(d.endswith('_bound') for d in n.work.domains)),'source search extents are bounds, never original input execution counts')
        offsets=f['physical_shared_offsets'];workspace=bufs['workspace'];check('workspace',workspace.alias_of==('shared_buf' if tiles==1 else None) and workspace.byte_offset==C(offsets['workspace']) and nodes['workspace_store'].destination_address.indices==(S('tx'),) and nodes['workspace_peer_load'].address.indices==(E('bit_xor',S('tx'),C(64)),),'actual XOR64 shared exchange with alias only when native offsets equal; multi-tile disjoint workspace')
        calls=[i for i in native if set(i['callees'])&{'llvm.mxc.bsm.bpermute','llvm.mxc.update.shfl.i32'}];ex=[nodes['exchange_'+str(k)] for k in range(7)];wanted_controls=[32,16,296,260,276,78,177];check('exchange_controls',len(calls)==7 and all(n.exchange and n.exchange.group_width==64 and n.exchange.control==wanted_controls[k] and n.sync.kind=='shuffle' and n.sync.participants==('threads',) and n.work.unit=='exchange_rounds' and n.work.per_invocation==C(1) and n.work.domains==('input_tiles',) for k,n in enumerate(ex)) and ex[4].exchange.old_buffer==ex[3].buffer_writes[0] and ex[4].exchange.source_buffer!=ex[3].buffer_writes[0],'actual7typed bpermute/DPP calls, XOR4 uses two masked updates with correct old/source routing; not128serial barriers')
        header_ok=all(k in by for k in ('tl_common_header','tl_reduce_header')) and all(x in by['tl_common_header'].payload for x in ('0x104','0x114','0x128','0x0b1','0x04e')) and 'red_buf[(threadIdx.x - thread_offset) ^ offset]' in by['tl_reduce_header'].payload;check('helper_headers',header_ok,'pinned helper source XOR/shared/DPP semantics included, not silently replaced by checkout')
        bars=[n for n in ir.nodes if n.sync and n.sync.kind=='barrier'];check('barriers',len(bars)==8 and all(n.work.unit=='barrier_rounds' and n.work.per_invocation==C(1) and n.work.domains==('input_tiles',) and n.sync.participants==('threads',) for n in bars),'eight actual CTA collective rounds/source tile; participants not another serial factor')
        spec={'load_arg':(16,'bytes',('threads','input_groups')),'read_arg_shared':(8,'bytes',('threads','cast_groups')),'cast_arg':(1,'scalar_evaluations',('threads','cast_groups','cast_lanes')),'write_arg_fp32':(16,'bytes',('threads','cast_groups')),'read_sanitize':(4,'bytes',('threads','sanitize_groups')),'write_sanitize':(4,'bytes',('threads','sanitize_groups')),'sanitize_nan':(1,'scalar_evaluations',('threads','sanitize_groups')),'load_fragment':(16,'bytes',('threads','fragment_load_groups')),'private_max':(1,'scalar_evaluations',('threads','local_reduce'))}
        for label in ('nan_search','match_search'):
            for suffix,amount,unit in [('load',4,'bytes'),('compare',1,'scalar_evaluations'),('assign',1,'scalar_evaluations')]:spec[label+'_'+suffix]=(amount,unit,('threads',label+'_bound'))
        spec={k:(amount,unit,ds+('input_tiles',)) for k,(amount,unit,ds) in spec.items()};spec['store_index']=(8,'bytes',());check('source_units',require_work(nodes,spec),'source uint4/uint2/per-lane cast and shared search issued bytes, all domain factors once')
        check('helper_max',len([n for n in ir.nodes if n.id.startswith('helper_') and n.kind=='math'])==8 and all(n.expression.op=='max' and n.work.per_invocation==C(1) and n.work.domains==('threads','input_tiles') for n in ir.nodes if n.id.startswith('helper_') and n.kind=='math'),'32local+8helper max/thread/tile; macro and internal expansion not both charged')
        check('private_fold',nodes['private_max'].expression==E('max',L('tile_extreme'),L('neg_x' if minimum else 'x_f32_frag','fp32',E('add',E('mul',E('bit_and',S('rv'),C(7)),C(4)),E('shift_right',S('rv'),C(3)))),t='fp32'),'actual per-thread32value rv permutation and carried local max operand')
        check('sanitize',nodes['sanitize_nan'].expression==E('select',E('isnan',L('sanitize_value'),t='bool'),Expr('positive_infinity' if minimum else 'negative_infinity','fp32'),L('sanitize_value'),t='fp32'),'min/max-specific NaN replacement identity, true math precision retained')
        if minimum:check('min_transforms',nodes['argmin_negate_input'].expression==E('neg',L('neg_x','fp32',S('nv')),t='fp32') and nodes['argmin_restore_extreme'].expression==E('neg',L('tile_extreme'),t='fp32'),'native negate->max->negate, not min renamed from max template')
        flag=L('tile_nan_present','bool');chosen=L('chosen_index','i64');tn=L('tile_is_nan','bool');rn=L('row_is_nan','bool');take=L('take_tile','bool')
        check('nan_priority',nodes['test_tile_nan'].expression==E('lt',L('nan_search_index','i64'),C(columns),t='bool') and nodes['choose_first_nan_or_hit'].expression==E('select',flag,L('nan_search_index','i64'),L('match_search_index','i64'),t='i64') and nodes['tile_nan_extreme'].expression==E('select',flag,Expr('nan','fp32'),L('tile_extreme'),t='fp32'),'one shared native predicate, firstNaN index and extreme retained before row merge')
        better=E('and',E('not',tn,t='bool'),E('and',E('not',rn,t='bool'),E('lt' if minimum else 'gt',L('tile_extreme'),L('row_extreme'),t='bool'),t='bool'),t='bool');take_expr=E('or',E('eq',L('initialized','i32'),C(0,'i32'),t='bool'),E('or',E('and',tn,E('not',rn,t='bool'),t='bool'),E('or',E('and',tn,E('and',rn,E('lt',chosen,L('out_idx','i64'),t='bool'),t='bool'),t='bool'),L('numeric_better','bool'),t='bool'),t='bool'),t='bool')
        check('row_state',nodes['numeric_better'].expression==better and nodes['take_tile'].expression==take_expr and nodes['update_row_index'].expression==E('select',take,chosen,L('out_idx','i64'),t='i64') and nodes['update_row_extreme'].expression==E('select',take,L('tile_extreme'),L('row_extreme'),t='fp32') and nodes['set_initialized'].expression==C(1,'i32'),'full source initialized/NaN/strict better/tie-first-index row merge, not a last-tile result')
        check('initial_state',nodes['initialize_row_extreme'].expression==Expr('positive_infinity' if minimum else 'negative_infinity','fp32') and nodes['initialize_row_index'].expression==C(0,'i64') and nodes['initialize_row_state'].expression==C(0,'i32'),'source row state initialized before source tiles')
        check('row_carry', {(d.source,d.target,d.loop,d.distance) for d in ir.dependencies if d.kind=='carry'}=={(k,k,'source_tile_loop',1) for k in ('update_row_index','update_row_extreme','set_initialized')},'all cross-tile row-state dependencies explicit')
        root=nodes['thread_region'];check('source_tree',root.children==('initialize_row_extreme','initialize_row_index','initialize_row_state','source_tile_loop','output_leader') and nodes['source_tile_loop'].kind=='for' and nodes['source_tile_loop'].domain=='input_tiles' and nodes['output_leader'].condition==E('eq',S('tx'),C(0),t='bool') and nodes['store_index'].buffer_reads==('out_idx',) and nodes['store_index'].destination_address.indices==(S('bx'),),'only tx0 writes one int64 after source loop, row state carried through all tiles')
        # Independent closed execution skeleton, authored from the source phases.
        tile_seq=['input_copy_groups','input_ready','cast_group_vector','cast_ready','nan_search_search','search_nan_done','sanitize_vector','reduction_ready','fragment_load_vector','init_extreme','local_reduce_loop','private_reduce_done','helper_workspace_entry','workspace_store','helper_workspace_ready','workspace_peer_load','helper_crosswarp_max']
        for k in range(7):
            tile_seq.append('exchange_'+str(k))
            if k!=3:tile_seq.append('helper_lane_max_'+str(k))
        tile_seq+=['helper_identity_max','lane_identity_support','extreme_ready','match_search_search','test_tile_nan','choose_first_nan_or_hit','tile_nan_extreme','tile_nan_flag','row_nan_flag','numeric_better','take_tile','update_row_index','update_row_extreme','set_initialized']
        if tiles>1:tile_seq.insert(0,'native_tile_base_index')
        if minimum:tile_seq.insert(tile_seq.index('init_extreme'),'argmin_negate_vector');tile_seq.insert(tile_seq.index('extreme_ready'),'argmin_restore_extreme')
        tree={'thread_region':('parallel','threads',('initialize_row_extreme','initialize_row_index','initialize_row_state','source_tile_loop','output_leader')),'source_tile_loop':('for','input_tiles',tuple(tile_seq)),'input_copy_groups':('vector','input_groups',('load_arg',)),'cast_group_vector':('vector','cast_groups',('read_arg_shared','cast_lane_vector','write_arg_fp32')),'cast_lane_vector':('vector','cast_lanes',('cast_arg',)),'sanitize_vector':('vector','sanitize_groups',('read_sanitize','sanitize_nan','write_sanitize')),'fragment_load_vector':('vector','fragment_load_groups',('load_fragment',)),'local_reduce_loop':('for','local_reduce',('private_max',)),'output_leader':('if',None,('store_index',))}
        if minimum:tree['argmin_negate_vector']=('vector','negate_lanes',('argmin_negate_input',))
        for label in ('nan_search','match_search'):
            tree[label+'_search']=('sequence',None,(label+'_init',label+'_loop'));tree[label+'_loop']=('while',label+'_bound',(label+'_load',label+'_compare',label+'_if'));tree[label+'_if']=('if',None,(label+'_assign',label+'_break'))
        expected_nodes=set(tree)
        for _,_,ch in tree.values():expected_nodes.update(ch)
        check('closed_node_tree',set(nodes)==expected_nodes and all((nodes[k].kind,nodes[k].domain,nodes[k].children)==v for k,v in tree.items()) and all(not n.children for n in ir.nodes if n.id not in tree),'every execution node and ordered phase accounted for; no extra Compute/control or missing phase')
        check('search_branches',all(nodes[k+'_if'].condition==L(k+'_flag','bool') and nodes[k+'_break'].kind=='break' for k in ('nan_search','match_search')),'actual first-hit predicate controls assignment AND Break')
        # Verify every real source memory path independently of IR self-consistency.
        from .parsers.maca_expressions import copy_accesses
        moves={n.id:n for n in ir.nodes if n.kind in ('read','write')};want_moves={}
        def mem(key,src,dst,si,di):want_moves[key]=(src,dst,tuple(si),tuple(di))
        raw=next(v for v in copy_accesses(by['compile_input'].payload) if v['right'] and v['left'] and v['right']['buffer']=='x' and v['left']['buffer']=='shared_buf')
        # physical_move uses byte offsets with a one-dimensional byte view.
        mem('load_arg','x','shared_buf',(),())
        load=nodes['load_arg'];check('input_copy_address',load.address.byte_offset==E('mul',raw['right']['offset'],C(2)) and load.destination_address.byte_offset==E('mul',raw['left']['offset'],C(2)),'actual C uint4 source/destination byte offsets, including CTA/tile/thread/group coordinates')
        half=next(a['buffer'] for a in m['private_arrays'] if a['ctype'] in ('half_t','bfloat16_t') and 'local_cast' in a['buffer']);cast=next(a['buffer'] for a in m['private_arrays'] if a['ctype']=='float' and a['buffer'].endswith('local_cast'));fragment='neg_x' if minimum else 'x_f32_frag'
        off=E('add',E('mul',S('cg'),C(512)),E('mul',S('tx'),C(4)));element=E('add',E('mul',S('sg'),C(128)),S('tx'));foff=E('add',E('mul',S('lg'),C(512)),E('mul',S('tx'),C(4)))
        mem('read_arg_shared','shared_buf',half,(C(0),off),(C(0),));mem('write_arg_fp32',cast,'x_f32',(C(0),),(C(0),off));mem('read_sanitize','x_f32','sanitize_value',(C(0),element),(C(0),));mem('write_sanitize','sanitize_value','x_f32',(C(0),),(C(0),element));mem('load_fragment','x_f32',fragment,(C(0),foff),(E('mul',S('lg'),C(4)),));mem('workspace_store','tile_extreme','workspace',(C(0),),(S('tx'),));mem('workspace_peer_load','workspace','workspace_peer',(E('bit_xor',S('tx'),C(64)),),(C(0),));mem('store_index','out_idx','out',(C(0),),(S('bx'),))
        for k in ('nan_search','match_search'):mem(k+'_load','x_f32',k+'_value',(C(0),S(k+'_j')),(C(0),))
        def expected_byte(buf,ix):
            total=C(0)
            for index,stride in zip(ix,bufs[buf].strides):total=E('add',total,E('mul',index,stride))
            sizes={'fp16':2,'bf16':2,'fp32':4,'i32':4,'i64':8,'bool':1}
            return E('mul',total,C(sizes[bufs[buf].storage_dtype]))
        failures=[]
        for key,(src,dst,si,di) in want_moves.items():
            n=nodes[key]
            if n.buffer_reads!=(src,) or n.buffer_writes!=(dst,) or n.address.buffer!=src or n.destination_address.buffer!=dst or n.address.mask!=C(True,'bool') or n.destination_address.mask!=C(True,'bool'):failures.append(key+':ports/masks')
            if key!='load_arg' and (n.address.indices!=si or n.destination_address.indices!=di or n.address.byte_offset!=expected_byte(src,si) or n.destination_address.byte_offset!=expected_byte(dst,di)):failures.append(key+':indices/extra-offset')
        check('all_memory_paths',set(moves)==set(want_moves) and not failures,'every public/shared/private move has exact source-derived ports, index/byte offsets and masks '+repr(failures))
        # Math destinations and scalar/vector addressing are also executable facts.
        targets={'cast_arg':cast,'sanitize_nan':'sanitize_value','private_max':'tile_extreme','init_extreme':'tile_extreme','helper_crosswarp_max':'tile_extreme','helper_identity_max':'tile_extreme','test_tile_nan':'tile_nan_present','choose_first_nan_or_hit':'chosen_index','tile_nan_extreme':'tile_extreme','tile_nan_flag':'tile_is_nan','row_nan_flag':'row_is_nan','numeric_better':'numeric_better','take_tile':'take_tile','update_row_index':'out_idx','update_row_extreme':'row_extreme','set_initialized':'initialized','initialize_row_extreme':'row_extreme','initialize_row_index':'out_idx','initialize_row_state':'initialized'}
        for k in ('nan_search','match_search'):
            for suffix,target in (('compare','flag'),('assign','index'),('init','index')):targets[k+'_'+suffix]=k+'_'+target
        for k in range(7):
            if k!=3:targets['helper_lane_max_'+str(k)]='tile_extreme'
        if tiles>1:targets['native_tile_base_index']='native_tile_base'
        if minimum:targets.update(argmin_negate_input='neg_x',argmin_restore_extreme='tile_extreme')
        failures=[]
        for key,dest in targets.items():
            n=nodes[key];want_index=(S('cv'),) if key=='cast_arg' else (S('nv'),) if key=='argmin_negate_input' else (C(0),)
            if n.kind!='math' or n.buffer_writes!=(dest,) or n.destination_address.buffer!=dest or n.destination_address.indices!=want_index or n.destination_address.mask!=C(True,'bool') or n.destination_address.byte_offset!=expected_byte(dest,want_index):failures.append(key)
        check('math_ports',set(n.id for n in ir.nodes if n.kind=='math')==set(targets) and not failures,'every typed math result has exact source-derived destination '+repr(failures))
        check('cast_and_flags',nodes['cast_arg'].expression==E('cast',L(half,dtype,S('cv')),t='fp32') and nodes['init_extreme'].expression==Expr('negative_infinity','fp32') and nodes['tile_nan_flag'].expression==E('isnan',L('tile_extreme'),t='bool') and nodes['row_nan_flag'].expression==E('isnan',L('row_extreme'),t='bool'),'true storage conversion, local identity and row/tile NaN flags')
        check('helper_operands',nodes['helper_crosswarp_max'].expression==E('max',L('tile_extreme'),L('workspace_peer'),t='fp32') and nodes['helper_identity_max'].expression==E('max',L('tile_extreme'),Expr('negative_infinity','fp32'),t='fp32') and all(nodes['helper_lane_max_'+str(k)].expression==E('max',L('tile_extreme'),L('exchange_value_'+str(k)),t='fp32') for k in range(7) if k!=3),'all retained native max operands and identity, no helper-shaped arbitrary math')
        all_work=dict(spec)
        for key in targets:
            if key not in all_work:all_work[key]=(1,'scalar_evaluations',('threads',) if key.startswith('initialize_row_') else ('threads','negate_lanes','input_tiles') if key=='argmin_negate_input' else ('threads','input_tiles'))
        for key in ('workspace_store','workspace_peer_load'):all_work[key]=(4,'bytes',('threads','input_tiles'))
        all_work['lane_identity_support']=(len([i for i in native if set(i['callees'])&{'llvm.mxc.mbcnt.lo','llvm.mxc.mbcnt.hi'}]),'scalar_evaluations',('threads','input_tiles'))
        for key in nodes:
            if nodes[key].sync:all_work[key]=(1,'exchange_rounds' if nodes[key].exchange else 'barrier_rounds',('input_tiles',))
        check('all_work',require_work(nodes,all_work) and {n.id for n in ir.nodes if n.work}==set(all_work),'every executed source/expanded native node billed with declared scalar/byte/collective unit and exact separate serial/vector/thread domains')
        check('exchange_routing',all(n.exchange.source_buffer=='tile_extreme' and n.exchange.old_buffer==('exchange_value_3' if k==4 else 'tile_extreme') and n.exchange.row_mask==15 and n.exchange.bank_mask==({3:5,4:10}.get(k,15)) and not n.exchange.bound_ctrl and n.buffer_writes==('exchange_value_'+str(k),) and (n.exchange.kind=='bpermute' and n.exchange.lane_index==E('bit_xor',E('mod',S('tx'),C(64)),C(32 if k==0 else 16)) if k<2 else n.exchange.kind=='dpp' and n.exchange.lane_index is None) for k,n in enumerate(ex)),'complete typed lane exchange value/old/mask/routing semantics, not only call count')
        resources={v.name:v for v in ir.resources};check('shared_resource',resources.get('dynamic_shared_memory_bytes') is not None and resources['dynamic_shared_memory_bytes'].fact.value==f['actual_dynamic_shared_bytes'],'actual host launch shared capacity separate from logical private buffers')
        check('IR_type_pricing',all(n.types is None or n.types.mathematical==n.expression.dtype and n.types.storage==bufs[n.buffer_writes[0]].storage_dtype and n.types.program_pricing=='fp32' for n in ir.nodes if n.kind=='math') and not any(n.primitive_work for n in ir.nodes),'true math/storage types distinct from explicit FP32 proxy, no hidden extra native demands')
        if not diags:receipt=bounded(check_values,ir,f['operation'],columns,tiles);check('actual_IR_values',receipt['status']=='pass',str(receipt))
    except Exception as ex:check('review_gap',False,type(ex).__name__+': '+str(ex))
    return EvidenceAudit('ts-c500.evidence-audit/2','pass' if not diags else 'partial','independent-cooperative-arg/1','raw source/native grammar plus independent IR state/count/layout/exchange checks and bounded actual IR execution; never calls IR extractor/Builder',tuple(lines),tuple(diags),'original shape, full static domains; bounded synthetic first2source tiles/all128lanes and real first-hit paths; no original deleted inputs/finalISA/device bitwise/physical cost claim')
