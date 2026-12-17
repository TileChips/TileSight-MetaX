"""Original biased 1x1 convolution: explicit native transfers and NN MMA."""
import json
from dataclasses import replace
from .compiled import Assembly,c,s,e,DT,CT,need
from .refinements import flat_address,add_codec
from ..pointwise_contract import model,RULE,VERSION
from ..parsers.maca_expressions import scalar_copy_accesses
from ..parsers.cta_coordinates import row_rasterization,substitute
from ..parsers.native_support import bf16_bias_round_pack_slice
from ..production_rules import CatalogReceipt,TARGET,COMPILER
from ..rules import Rule,RuleRegistry,SupportDomain,StructuralFeatures
from ...execution_ir.schema import Alignment,Dependency,Unknown,Expr,MatrixOperation,MathTypes,NativeSupport
from ...execution_ir.validation import validate_ir


def extract(bundle):
    data,p=model(bundle);by,t,m,h,ll,r=data;a=Assembly(bundle,data);dt=DT[p['dtype']];C=p['channels'];HW=p['spatial'];O=p['outputs'];K=p['k_tiles']
    proof=a.src('conv_impl','Conv2d1x1Kernel.forward weight.view(c_out,c_in).contiguous()')+a.src('host','exact public DLTensor data binding')
    a.buffer('public_weight',(O,C,1,1),dt,'global','public_input',proof+a.src('inputs','/tensors/1'))
    b=a.buf('weight');a.buffers[a.buffers.index(b)]=replace(b,identity='kernel_view',alias_of='public_weight',byte_offset=c(0),sources=b.sources+proof)
    for ident,shape,back,identity in [('x_flat',(2,C,HW),'x','kernel_view'),('out_flat',(2,O,HW),'out','kernel_output_view')]:
        a.buffer(ident,shape,dt,'global',identity,a.src('tir',ident+' data='+back+'.data')+a.src('host',ident+' explicit data root'));b=a.buf(ident);a.buffers[a.buffers.index(b)]=replace(b,alias_of=back,byte_offset=c(0))
    b=a.buf('out_shared');a.buffers[a.buffers.index(b)]=replace(b,alias_of='weight_shared',byte_offset=c(0),lifetime='after all K-tile reads; reuses weight staging at arena byte0')
    for ident,shape,dtype in [('A_local',(8,),dt),('B_local',(16,),dt),('staging_zero',(8,),dt),('biased_value',(4,),'fp32'),('output_word',(4,),dt)]:a.buffer(ident,shape,dtype,'private')
    a.sym('bz','i64','root','block')
    for ident,kind,n,dim in [('kk','serial',K,'source_K_tiles'),('ki','serial',4,'native_MMA_K16'),('copy_group','vector',4,'native_global_uint4_groups'),('a_group','vector',2,'native_A_uint2_groups'),('b_group','vector',4,'native_B_column_groups'),('b_lane','vector',4,'native_B_scalar_lanes'),('lane','vector',4,'native_output_lanes'),('zero_lane','vector',32,'native_accumulator_lanes'),('staging_lane','vector',8,'native_zero_uint4_lanes')]:
        a.sym(ident,'i64','root','loop' if kind=='serial' else 'lane');a.domain(ident+'_domain','root',kind,ident,n,dim,'explicit actual source/native decomposition')
    bx,bycoord=row_rasterization(p['grid'][0],p['grid'][1]);sub={'bx':bx,'by':bycoord}
    rows=scalar_copy_accesses(by['compile_input'].payload)
    wa=next(v for v in rows if v['left'] and v['right'] and v['left']['buffer']=='weight_shared' and v['right']['buffer']=='weight')
    xb=next(v for v in rows if v['right'] and v['right']['buffer']=='x_flat')
    xd=next(v for v in rows if v['left'] and v['left']['buffer']=='data_shared')
    fa=next(v for v in rows if v['left'] and v['right'] and v['left']['buffer']=='A_local')
    fb=next(v for v in rows if v['left'] and v['right'] and v['left']['buffer']=='B_local')
    os=next(v for v in rows if v['left'] and v['right'] and v['left']['buffer']=='out_shared')
    final=next(v for v in rows if v['left'] and v['right'] and v['left']['buffer']=='out_flat')
    normal=('threads',);kd=normal+('kk_domain',);copies=kd+('copy_group_domain',);mma=kd+('ki_domain',);outs=normal+('output_group_domain',)
    def move(ident,src,dst,source,dest,nbytes,domains,line):
        return a.node(ident,'read' if a.buf(dst).space!='global' else 'write',sources=a.src('compile_input',line)+a.src('llvm','complete selected GEP and memory SSA'),address=flat_address(a,src,source),destination_address=flat_address(a,dst,dest),buffer_reads=(src,),buffer_writes=(dst,),work=a.work(nbytes,'bytes',domains),semantic_role='actual lowered issued transfer with explicit source/target physical layout')
    # Native source loops are fully unrolled across original K. Normalize the
    # repeated roles into a true serial loop, not into an extra thread factor.
    row=e('add',e('mul',bycoord,c(64)),e('add',e('mul',s('copy_group'),c(16)),e('floordiv',s('tx'),c(8))))
    kval=e('add',e('mul',s('kk'),c(64)),e('mul',e('mod',s('tx'),c(8)),c(8)))
    woff=e('add',e('mul',row,c(C)),kval)
    xchannel=e('add',e('mul',s('kk'),c(64)),e('add',e('mul',s('copy_group'),c(16)),e('floordiv',s('tx'),c(8))))
    col=e('add',e('mul',bx,c(64)),e('mul',e('mod',s('tx'),c(8)),c(8)))
    xoff=e('add',e('add',e('mul',s('bz'),c(C*HW)),e('mul',xchannel,c(HW))),col)
    destw=substitute(wa['left']['offset'],{'i_1':s('copy_group')})
    destx=substitute(xd['left']['offset'],{'i_2':s('copy_group')})
    zero=a.math('zero_accumulator',c(0.,'fp32'),(),('out_local',),domains=normal+('zero_lane_domain',),dest_indices=(s('zero_lane'),))
    zv=a.node('zero_accumulator_lanes','vector',children=(zero,),domain='zero_lane_domain')
    loadw=move('load_weight_tile','weight','weight_shared',woff,destw,16,copies,wa['line'])
    loadx=move('load_input_tile','x_flat','data_shared',xoff,destx,16,copies,xb['line'])
    input_valid=e('lt',col,c(HW),dtype='bool')
    inputguard=a.node('input_tail_guard','if',children=(loadx,),condition=input_valid)
    clear=a.math('zero_padded_input_word',c(0.,dt),(),('staging_zero',),domains=copies+('staging_lane_domain',),dest_indices=(s('staging_lane'),))
    clearvec=a.node('padded_zero_lanes','vector',children=(clear,),domain='staging_lane_domain')
    zerocopy=move('store_padded_input','staging_zero','data_shared',c(0),destx,16,copies,xd['line'])
    falseguard=a.node('input_padding_guard','if',children=(clearvec,zerocopy),condition=e('not',input_valid,dtype='bool'))
    stagew=a.node('weight_copy_groups','vector',children=(loadw,),domain='copy_group_domain')
    stagex=a.node('input_copy_groups','vector',children=(inputguard,falseguard),domain='copy_group_domain')
    native=[i for f in ll['reachable'] for i in f['instructions']];bars=[i for i in native if 'llvm.mxc.barrier' in i['callees']]
    ready=a.sync('operands_ready',bars[0]['line'],('kk_domain',))
    aaddr=substitute(fa['right']['offset'],{'i_3':s('a_group')});adest=substitute(fa['left']['offset'],{'i_3':s('a_group')})
    baddr=substitute(fb['right']['offset'],{'j':s('b_group'),'local_id':s('b_lane')});bdest=substitute(fb['left']['offset'],{'j':s('b_group'),'local_id':s('b_lane')})
    la=move('shared_A_fragment','weight_shared','A_local',aaddr,adest,8,mma+('a_group_domain',),fa['line'])
    lb=move('shared_B_fragment','data_shared','B_local',baddr,bdest,2,mma+('b_group_domain','b_lane_domain'),fb['line'])
    av=a.node('A_fragment_groups','vector',children=(la,),domain='a_group_domain')
    bl=a.node('B_fragment_lanes','vector',children=(lb,),domain='b_lane_domain');bv=a.node('B_fragment_groups','vector',children=(bl,),domain='b_group_domain')
    mat=a.node('matrix_contract','macro',expression=Expr('gemm','fp32'),buffer_reads=('A_local','B_local','out_local'),buffer_writes=('out_local',),matrix=MatrixOperation(64,64,16,False,False,dt,'fp32','actual NN pointwise shared/fragment layout; exact K16 subset and per-thread carry ownership audited'),types=MathTypes('fp32','fp32','<4 x float>','tensor_fma',dt,'FP32 accumulation; native contract graph retained'),work=a.work(2*64*64*16,'semantic_flops',('kk_domain','ki_domain')),semantic_role='matrix_explicit_physical_operands')
    inner=a.node('mma_K_loop','for',children=(av,bv,mat),domain='ki_domain')
    reuse=a.sync('operands_reuse',bars[1]['line'],('kk_domain',))
    outer=a.node('K_loop','for',children=(stagew,stagex,ready,inner,reuse),domain='kk_domain')
    a.deps.extend((Dependency('matrix_inner_carry','carry',mat,mat,None,inner,1,a.source_all()),Dependency('matrix_outer_carry','carry',mat,mat,None,outer,1,a.source_all())))
    # LLVM reuses one promoted bias across several source float4 groups.
    # Preserve its exact four native loads and per-dtype SSA reuse graph.
    output_phases=[];conditional_output=[]
    plan=p['bias_plan'];loaded={}
    for g in range(8):
        suffix='_g'+str(g);owner=plan['group_load_ids'][g]
        localrow=e('add',e('mul',e('floordiv',s('tx'),c(64)),c(32)),e('add',c((g//4)*16),e('mod',s('tx'),c(16))))
        localcol=e('add',c((g%4)*16),e('mul',e('floordiv',e('mod',s('tx'),c(64)),c(16)),c(4)))
        prefix=[]
        if owner not in loaded:
            ident=plan['load_ids'].index(owner);word='bias_word_'+str(ident);fp='bias_f32_'+str(ident)
            a.buffer(word,(1,),dt,'private');a.buffer(fp,(1,),'fp32','private')
            biasoff=e('add',e('mul',bycoord,c(64)),localrow)
            prefix.append(move('load_bias'+suffix,'bias',word,biasoff,c(0),2,normal,'LLVM scalar load '+owner))
            prefix.append(a.math('promote_bias'+suffix,e('cast',a.load(word),dtype='fp32'),(word,),(fp,),domains=normal,role='one actual promoted bias SSA, reused by later output groups'))
            loaded[owner]=fp
        fp=loaded[owner];accslot=e('add',c(g*4),s('lane'))
        add=a.math('add_bias'+suffix,e('add',a.load('out_local',(accslot,)),a.load(fp),dtype='fp32'),('out_local',fp),('biased_value',),domains=normal+('lane_domain',),dest_indices=(s('lane'),))
        cast=a.math('round_output'+suffix,e('cast',a.load('biased_value',(s('lane'),)),dtype=dt),('biased_value',),('output_word',),domains=normal+('lane_domain',),dest_indices=(s('lane'),))
        cv=a.node('biased_output_lanes'+suffix,'vector',children=(add,cast),domain='lane_domain')
        outputvalid=e('lt',e('add',e('mul',bx,c(64)),c((g%4)*16)),c(HW),dtype='bool')
        trueout=a.node('valid_output_fragment'+suffix,'if',children=(cv,),condition=outputvalid)
        outzero=a.math('zero_padded_output'+suffix,c(0.,dt),(),('output_word',),domains=normal+('lane_domain',),dest_indices=(s('lane'),))
        oz=a.node('zero_output_lanes'+suffix,'vector',children=(outzero,),domain='lane_domain');falseout=a.node('invalid_output_fragment'+suffix,'if',children=(oz,),condition=e('not',outputvalid,dtype='bool'))
        outdest=e('add',e('mul',localrow,c(64)),localcol)
        writeout=move('write_output_fragment'+suffix,'output_word','out_shared',c(0),outdest,8,normal,os['line'])
        phase=a.node('output_phase'+suffix,'sequence',children=tuple(prefix)+(trueout,falseout,writeout))
        output_phases.append(phase);conditional_output.extend((add,cast,outzero))
    outgroups=a.node('output_fragment_groups','sequence',children=tuple(output_phases))
    outputready=a.sync('output_ready',bars[-1]['line'])
    foff=e('add',e('add',e('mul',s('bz'),c(O*HW)),e('mul',e('add',e('mul',bycoord,c(64)),e('add',e('mul',s('copy_group'),c(16)),e('floordiv',s('tx'),c(8)))),c(HW))),col)
    finalsrc=e('add',e('mul',s('copy_group'),c(1024)),e('mul',s('tx'),c(8)))
    store=move('store_output','out_shared','out_flat',finalsrc,foff,16,normal+('copy_group_domain',),final['line'])
    storeguard=a.node('output_tail_guard','if',children=(store,),condition=input_valid)
    stores=a.node('output_copy_groups','vector',children=(storeguard,),domain='copy_group_domain')
    if dt=='fp16':support=add_codec(a,'root',normal)
    else:
        sliced=bf16_bias_round_pack_slice(native,32);need(sliced,'closed BF16 bias+RNE/NaN/pack slice missing')
        a.buffer('bf16_bias_codec_token',(1,),'i32','private',sources=a.src('llvm',sliced[0]['line']))
        support=a.node('rounding_support','macro',sources=tuple(a.src('llvm',i['line'])[0] for i in sliced),buffer_writes=('bf16_bias_codec_token',),work=a.work(len(sliced),'scalar_evaluations',normal),native_support=NativeSupport('bf16_rn_round_pack',tuple(i['id'] for i in sliced),len(sliced),'one selected native bias/output conversion phase per participating thread','c500.native_bf16_bias_round_pack_proxy/1',('FP32 add is owned by add_bias, excluded from this support slice','NaN canonicalization','RNE high-word extraction and paired packing')),types=MathTypes('i32/i64','bf16','actual LLVM integer/float carriers','native BF16 codec support','fp32','positive explicit proxy; no device ISA cost certification'))
    # All conditional executions remain coordinate-dependent; no target tensor
    # values or timing chooses the work path. Full-bound projection is explicit.
    conditional={loadx,clear,zerocopy,store,*conditional_output}
    for i,n in enumerate(a.nodes):
        if n.id in conditional:a.nodes[i]=replace(n,work=replace(n.work,actual_executions=Unknown('conditional tail/padding activity varies by CTA and vector group','retained predicates; official Program projects the full registered branch envelope')))
    root=a.node('thread_region','parallel',children=(zv,outer,outgroups,outputready,stores,support),domain='threads')
    a.links.extend((Alignment('pointwise_public_views','host_bound',proof+a.src('tir','x_flat/out_flat data roots'),(loadw,loadx,store),'OI11 weight is explicitly viewed OI by frozen wrapper; x/out NCHW are zero-offset flat-spatial views from TIR+host; all public roots stay distinct'),Alignment('pointwise_native_schedule','lowered',a.source_all(),tuple(n.id for n in a.nodes),json.dumps({'K_tiles':K,'inner_K16':4,'barrier_rounds':2*K+1,'global_weight_bytes_per_K':8192,'global_input_full_tile_bytes_per_K':8192,'shared_A_issued_bytes_per_K':8192,'shared_B_issued_bytes_per_K':16384,'bias_scalar_loads_per_CTA':128*len(plan['load_ids']),'native_bias_reuse':plan,'physical_to_logical':'pinned rasterization2DRow<2> expressions in every global address'},sort_keys=True))))
    ir=a.finish((root,),'pointwise_conv_bias');ir=replace(ir,schema='ts-c500.execution-ir/1.3',frontend_version=VERSION,rule_versions=(RULE,));validate_ir(ir)
    features=('single_core','typed_public_views','NN_MMA_K16','explicit_shared_fragments','bias_CSE','tail_predicates','two_K_barriers_plus_output','closed_codec');sig=f'pointwise:{C}:{HW}:{dt}';refs=a.source_all()+proof
    rule=Rule('m2.pointwise_conv_bias','1','family',SupportDomain(TARGET,(COMPILER,),(sig,),(dt,),('cta',),features),(dt,),(dt,),'NN pointwise contraction with FP32 carry+bias before storage rounding','actual uint4 global staging and shared/fragment addresses, real public handle/view roots; out_shared reuses weight arena after K','2*K+1 true CTA rendezvous; 128-thread issued A/B fragments retain B duplication; predicates retain tail zeros','source K serial and native K16 composition, CTA matrix work excludes thread factor; output and bias ownership are separately bounded','explicit fixed source scalar/matrix/support proxies and full-bound branch envelope; no target latency input',refs,'implemented');reg=RuleRegistry();reg.register(rule);match=reg.match(StructuralFeatures(TARGET,COMPILER,sig,dt,'cta',features,refs),'family')
    return ir,CatalogReceipt('ts-c500.production-rules/3',match,'pointwise_conv_bias',features,(rule,),(),(),('tail branches use registered full-envelope projection, not actual active instruction count or device-time upper bound','complete compiler graph fixtures qualify only these original profiles; final ISA/FTZ and physical transactions not certified','No133 core-only omits conflicting optional worker; full-source identity conflict remains separate'))
