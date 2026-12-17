"""Two-pass unbiased variance/std for the exact archived compiler domain."""
from dataclasses import replace
import math
from .compiled import Assembly,c,e,s,DT,SIZE
from .qualified_helper import emit as emit_helper
from ..variance_contract import validate_sources
from ..variance_native_facts import describe
from ..parsers.value_work import demands
from ..production_rules import Rule,RuleRegistry,SupportDomain,StructuralFeatures,TARGET,COMPILER,CatalogReceipt
from ...execution_ir.schema import *
from ...execution_ir.validation import validate_ir
RULE='m2.cooperative_variance_std/1'

def _attach(a,key,part,denom):
    works,_=demands(a.by,{**a.ll,'reachable':[{**a.ll['reachable'][0],'instructions':[i for i in part if i['opcode']!='br']}]},denom)
    if works:
        n=next((i for i,x in enumerate(a.nodes) if x.id==key),None)
        if n is not None:a.nodes[n]=replace(a.nodes[n],primitive_work=tuple(works))

def assemble(a,f,native,moments=False):
    N=f['columns'];T=f['tiles'];multi=f['multi'];dt=DT[f['dtype']];parts=native['parts'];bars=native['barriers'];calls=native['calls'];lanes=native['lanes'];root=[]
    # Correct physical scratch aliases from LLVM's root/offset graph.
    for b in a.buffers:
        if b.id in ('shared_buf','p2_shared'):
            a.buffers[a.buffers.index(b)]=replace(b,byte_offset=c(0),lifetime='input staging reused by reduction; S2 second input pass aliases same root')
        elif b.id in ('workspace','workspace_1'):
            a.buffers[a.buffers.index(b)]=replace(b,byte_offset=c(0),lifetime='disjoint helper scratch lifetime after staged input is consumed')
    if multi:
        # Physical p2 scratch is a distinct 8192-byte view within 9216-byte CTA allocation.
        for i,b in enumerate(a.buffers):
            if b.id=='workspace_1':a.buffers[i]=replace(b,byte_offset=c(8192),alias_of=None,lifetime='second helper scratch, disjoint from 8192-byte first-pass shared root')
            if b.id=='workspace':a.buffers[i]=replace(b,alias_of='workspace_1',byte_offset=c(0))
    # The TIR calls the physical scratch shared_buf/p2_shared; expose separate
    # typed views for the official AllReduce projection.
    if not any(b.id=='workspace_1' for b in a.buffers):a.buffer('workspace_1',(256,),'fp32','shared')
    if multi and not any(b.id=='workspace_2' for b in a.buffers):a.buffer('workspace_2',(256,),'fp32','shared')
    for i,b in enumerate(a.buffers):
        if b.id=='workspace_1':a.buffers[i]=replace(b,shape=(c(256),),strides=(c(1),),storage_dtype='fp32',byte_offset=c(0),alias_of='shared_buf',lifetime='first helper scratch aliases input staging after its last use; complete phase boundary precedes reuse')
        elif b.id=='workspace_2':a.buffers[i]=replace(b,shape=(c(256),),strides=(c(1),),storage_dtype='fp32',byte_offset=c(8192),lifetime='second helper scratch at proven dynamic shared offset 8192')
    if multi and moments:
        # This kernel's two source AllReduce phases reuse the same 1024-byte
        # compiler workspace after the tile staging lifetime ends.
        for i,b in enumerate(a.buffers):
            if b.id=='workspace_1':a.buffers[i]=replace(b,byte_offset=c(8192),alias_of=None,lifetime='source-proven reusable two-pass AllReduce workspace at dynamic shared offset 8192')
            elif b.id=='workspace_2':a.buffers[i]=replace(b,byte_offset=c(0),alias_of='workspace_1',lifetime='second phase aliases the same AllReduce workspace after first-pass helper completes')
    if not multi:
        a.buffer('input_bits',(16,),dt,'private',identity='packed_input_staging_logical_view')
    a.sym('t','i64','root','loop')
    if multi:
        sc='root';a.sym('tile','i64',sc,'loop');a.domain('source_tiles',sc,'serial','tile',T,'source_tile_loop','true ordered source tile loop; native unrolled sites associated by tile index')
    else:sc='root'
    a.sym('lane','i64','root','lane');a.domain('lane16','root','vector','lane',16,'private_values','16 scalar values per participating thread, separate from CTA participants')
    if multi:a.domain('tile_lanes','root','vector','lane',16,'private_values','16 scalar values per participating thread and source tile')
    # Two phases: direct input staging/cast/private fold, helper reduction, then row carry.
    acc='acc';a.buffer('acc',(1,),'fp32','private');a.buffer('peer',(1,),'fp32','private')
    root.append(a.math('initialize_row',c(0.,'fp32'),(),('row_sum',),domains=('threads',),role='source row seed; first native update is explicitly associated'))
    phase_nodes=[]
    for phase in (1,2):
        p=f'p{phase}_';phase_root=[]
        if phase==2 and not multi:phase_root.append(a.math('initialize_variance_row',c(0.,'fp32'),(),(('var_sum' if moments else 'row_sum'),),domains=('threads',),role='actual second-pass zero seed; first-pass mean is consumed before reset'))
        if multi:
            # Each source tile is separately loaded, cast, reduced, then carried.
            load=a.move(p+'load_tile','x','shared_buf',32,('threads','source_tiles'),sc,source_indices=(s('bx'),e('add',e('mul',s('tile'),c(4096)),e('mul',s('tx'),c(16)))),dest_indices=(c(0),e('mul',s('tx'),c(16))))
            phase_root.append(load)
            if phase==2:
                # Native source uses p2_shared alias of the same shared root.
                b=a.buf('shared_buf');a.buffers[a.buffers.index(b)]=replace(b,identity='shared_input_root_with_p2_view')
            cv=a.math(p+'cast_tile',e('cast',a.load('shared_buf',(c(0),e('add',e('mul',s('tx'),c(16)),s('lane')))),dtype='fp32'),('shared_buf',),('tile_f32',),1,('threads','source_tiles','tile_lanes'),dest_indices=(s('lane'),))
        elif phase==1:
            # LLVM has exactly two 16-byte global->shared memcpy calls per
            # thread, then four adjacent i64 shared loads (two source uint4
            # views). The second variance phase retains these FP32 values.
            for chunk in range(2):
                at=e('add',e('mul',s('tx'),c(8)),c(chunk*2048))
                phase_root.append(a.move(p+'load_input_'+str(chunk),'x','shared_buf',16,('threads',),source_indices=(s('bx'),at),dest_indices=(c(0),at)))
            for chunk in range(2):
                at=e('add',e('mul',s('tx'),c(8)),c(chunk*2048))
                phase_root.append(a.move(p+'read_staged_'+str(chunk),'shared_buf','input_bits',16,('threads',),source_indices=(c(0),at),dest_indices=(c(chunk*8),),role='one source uint4 view; two adjacent LLVM i64 loads grouped, no physical issue/overlap claim'))
            cv=a.math(p+'cast_input',e('cast',a.load('input_bits',(s('lane'),)),dtype='fp32'),('input_bits',),('x_f32',),1,('threads','lane16'),dest_indices=(s('lane'),),role='unique native first-pass promotion; x_f32 retained through centered square')
            _attach(a,p+'cast_input',parts['input1'],16)
        if multi or phase==1:phase_root.append(a.node(p+'cast_vector','vector',children=(cv,),domain='tile_lanes' if multi else 'lane16'))
        if phase==2:
            centered=e('sub',a.load('tile_f32' if multi else 'x_f32',(s('lane'),)),a.load('mean_val'),dtype='fp32')
            square=a.math(p+'centered_square',e('mul',centered,centered,dtype='fp32'),('tile_f32' if multi else 'x_f32','mean_val'),('sq_diff',),domains=('threads','lane16')+(('source_tiles',) if multi else ()),dest_indices=(s('lane'),))
            if not multi:_attach(a,p+'centered_square',parts['square'],16)
            phase_root.append(a.node(p+'square_vector','vector',children=(square,),domain='tile_lanes' if multi else 'lane16'))
        phase_root.append(a.math(p+'initialize_private',c(0.,'fp32'),(),('acc',),domains=('threads',)))
        scope=a.scope(p+'fold_scope',sc,'loop');a.sym(p+'rv','i64',scope,'loop');a.domain(p+'private_fold',scope,'serial',p+'rv',16,'serial_private_fold','actual source ordered RV fold with retained carry')
        src=('sq_diff' if phase==2 else 'tile_f32') if multi else ('sq_diff' if phase==2 else 'x_f32');idx=s(p+'rv') if multi else e('add',e('mul',e('bit_and',s(p+'rv'),c(1)),c(8)),e('shift_right',s(p+'rv'),c(1)));fold=a.math(p+'private_add',e('add',a.load('acc'),a.load(src,(idx,)),dtype='fp32'),('acc',src),('acc',),domains=('threads',p+'private_fold')+(('source_tiles',) if multi else ()),scope=scope)
        phase_root.append(a.node(p+'fold_loop','for',scope,children=(fold,),domain=p+'private_fold'));a.deps.append(Dependency(p+'private_carry','carry',fold,fold,None,p+'fold_loop',1,a.source_all()))
        per=5 if T==1 else 6*T;bs=bars[(phase-1)*per:phase*per]
        # The first/last input barriers are one CTA round per tile; no lane multiplier.
        phase_root.append(a.sync(p+'input_reuse',bs[0]['line'],('source_tiles',) if multi else ()))
        if multi:phase_root.append(a.sync(p+'private_ready',bs[1]['line'],('source_tiles',),sc));helper_bars=bs[2:]
        else:helper_bars=bs[1:]
        helper_calls=calls[phase-1][:7];helper_lanes=lanes[phase-1][:4]
        workspace='workspace_1' if phase==1 or not multi else 'workspace_2'
        hr=emit_helper(a,prefix=p,accumulator='acc',workspace=workspace,barriers=helper_bars[:4],calls=helper_calls,lane_sites=helper_lanes,threads=256,operator='add',leader=(phase==2),unroll=1)
        # Bind native barrier/shuffle counts to the source tile domain once.
        if multi:
            for nid in hr:
                ii=next((i for i,x in enumerate(a.nodes) if x.id==nid),None)
                if ii is not None:
                    n=a.nodes[ii]
                    if n.work and 'source_tiles' not in n.work.domains:a.nodes[ii]=replace(n,work=replace(n.work,domains=n.work.domains+('source_tiles',),actual_executions=c((n.work.actual_executions.value if hasattr(n.work.actual_executions,'value') and isinstance(n.work.actual_executions.value,(int,float)) else 1)*T)))
        phase_root.extend(hr)
        if phase==1 and not multi:
            # Exact first mean is FP32 multiply by 1/N (power of two), then all second-pass values depend on it.
            total='row_sum' if multi else 'acc';mean=a.math('mean_value',e('mul',a.load(total),c(1.0/N,'fp32'),dtype='fp32'),(total,),('mean_val',),domains=('threads',),role='exact power-of-two first-pass mean; native entry executes on all participants')
            phase_root.append(mean)
        else:pass
        # CTA carries are represented separately from private serial folds.
        row_buffer='var_sum' if moments and phase==2 else 'row_sum'
        row=a.math(p+'row_carry',e('add',a.load(row_buffer),a.load('acc'),dtype='fp32'),(row_buffer,'acc'),(row_buffer,),domains=('threads',) if phase==1 else (),role='actual first row tile carry per participant; final native second-pass update is thread0-only')
        phase_root.append(row if phase==1 and multi else a.node(p+'row_leader','if',children=(row,),condition=e('eq',s('tx'),c(0),dtype='bool')))
        if multi:a.deps.append(Dependency(p+'row_carry_dep','carry',row,row,None,p+'source_tile_loop',1,a.source_all()))
        phase_nodes.append(a.node(p+'source_tile_loop','for',sc,children=tuple(phase_root),domain='source_tiles') if multi else tuple(phase_root))
    if multi:
        root.append(phase_nodes[0]);root.append(a.math('mean_value',e('mul',a.load('row_sum'),c(1.0/N,'fp32'),dtype='fp32'),('row_sum',),('mean_val',),domains=('threads',),role='exact power-of-two mean after the first eight-tile carry loop'));root.append(a.math('initialize_variance_row',c(0.,'fp32'),(),(('var_sum' if moments else 'row_sum'),),domains=('threads',),role='second-pass zero seed occurs once after first-pass mean and before second tile loop'));root.append(phase_nodes[1])
    else:root.extend(phase_nodes[0]);root.extend(phase_nodes[1])
    # Correct unbiased denominator is an actual FP32 division, not reciprocal multiplication.
    a.buffer('result_value',(1,),'fp32','private');variance_acc='var_sum' if moments else 'row_sum';den=e('div',a.load(variance_acc),c(float(N-1),'fp32'),dtype='fp32')
    root.append(a.math('variance_divide',den,(variance_acc,),('result_value',),domains=(),role='actual FP32 fdiv by N-1'))
    if f['std']:
        from ..closed_sqrt import match_helpers
        matches=match_helpers(a.ll['reachable'][0]);
        if len(matches)!=1:raise ValueError('std requires one complete public sqrtf helper')
        root.append(a.math('output_sqrt',e('sqrt',a.load('result_value'),dtype='fp32'),('result_value',),('result_value',),domains=(),role='complete qualified public sqrtf helper macro'))
        covered=set(matches[0]['covered_ssa']);fn=a.ll['reachable'][0];part={**fn,'instructions':[i for i in fn['instructions'] if i['result'] in covered]};works,_=demands(a.by,{**a.ll,'reachable':[part]},1);a.nodes[-1]=replace(a.nodes[-1],primitive_work=tuple(works),types=replace(a.nodes[-1].types,execution_work=';'.join(sorted({w.execution_dtype for w in works})),program_pricing='fp32'))
    if moments:
        cast_v=a.math('output_variance_cast',e('cast',a.load('result_value'),dtype=dt),('result_value',),('out_v',),domains=(),role='actual FP32 N-1 variance converted to output storage dtype')
        store_v=a.move('output_variance_store','out_v','out_var',SIZE[dt],source_indices=(c(0),),dest_indices=(s('bx'),))
        cast_m=a.math('output_mean_cast',e('cast',a.load('mean_val'),dtype=dt),('mean_val',),('out_m',),domains=(),role='actual FP32 first-pass mean converted to output storage dtype')
        store_m=a.move('output_mean_store','out_m','out_mean',SIZE[dt],source_indices=(c(0),),dest_indices=(s('bx'),))
        root.append(a.node('output_leader','if',children=(cast_v,store_v,cast_m,store_m),condition=e('eq',s('tx'),c(0),dtype='bool')))
    else:
        cast=a.math('output_value',e('cast',a.load('result_value'),dtype=dt),('result_value',),('out_local',),domains=(),role='actual output storage cast after FP32 variance/std')
        store=a.move('output_store','out_local','out',SIZE[dt],source_indices=(c(0),),dest_indices=(s('bx'),))
        root.append(a.node('output_leader','if',children=(cast,store),condition=e('eq',s('tx'),c(0),dtype='bool')))
    ir=a.finish((a.node('thread_region','parallel',children=tuple(root),domain='threads'),),'cooperative_variance_std')
    if not multi:
        from ..single_tile_states import refine
        ir=refine(ir,native,a.by,a.ll)
    return ir

def extract(bundle):
    from ..parsers.static import UnsupportedSyntax
    try:
        data,f=validate_sources(bundle);by,t,m,h,ll,r=data;native=describe(ll,f['columns'],f['threads']);a=Assembly(bundle,data);ir=assemble(a,f,native)
    except (ValueError,KeyError,StopIteration,TypeError,IndexError) as ex:raise UnsupportedSyntax(type(ex).__name__+': '+str(ex)) from ex
    ir=replace(ir,schema='ts-c500.execution-ir/1.3',frontend_version='compiled-cooperative-variance-std/'+('1' if f['multi'] else '3'),rule_versions=(RULE if f['multi'] else RULE.replace('/1','/3'),));validate_ir(ir)
    features=('full_two_pass_tir_c_llvm_contract','actual_fp32_fdiv_n_minus_1','tile_carry' if f['multi'] else 'single_tile','cta_thread0_output_activity','complete_public_sqrtf' if f['std'] else 'variance_output')
    sig='variance-std:'+f['dtype']+':'+str(f['columns'])+':'+str(f['std']);refs=a.source_all();rule=Rule('m2.cooperative_variance_std','1' if f['multi'] else '3','family',SupportDomain(TARGET,(COMPILER,),(sig,),(f['dtype'],),('cta',),features),(f['dtype'],),('fp32',),'two-pass FP32 mean and centered square; unbiased divide N-1; optional whole public sqrtf and output cast','actual shared staging/reuse, private 16-value carry, source tile carry and separate workspace offsets','two 256-thread helpers; exact native barrier/exchange counts, thread0 sink counted by activity proof','source invocations, native CTA instructions, lane exchanges and barriers remain separate counts','native primitive facts, explicit positive codec proxy; no original-input/device-ULP/final-ISA or physical-cost claim',refs,'implemented')
    reg=RuleRegistry();reg.register(rule);match=reg.match(StructuralFeatures(TARGET,COMPILER,sig,f['dtype'],'cta',features,refs),'family');return ir,CatalogReceipt('ts-c500.production-rules/3',match,'cooperative_variance_std',features,(rule,),(),(),('variance/std true source and compiler facts retained','native leader activity is separately proven','no target latency or APE used'))
