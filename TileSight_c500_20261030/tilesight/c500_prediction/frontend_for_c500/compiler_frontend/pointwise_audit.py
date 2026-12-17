"""Independent original pointwise source/IR/native-layout audit.

No extractor/assembler/Builder import or call. Expected facts are derived from
selected source/ABI geometry and independently specified native copy semantics.
"""
from dataclasses import replace
import json,math
from collections import Counter
from .pointwise_contract import model,RULE,VERSION
from .depthwise_audit import scrub,source_refs
from .parsers.maca_expressions import scalar_copy_accesses
from .parsers.cta_coordinates import row_rasterization,substitute
from .parsers.native_support import codec_slice,bf16_bias_round_pack_slice
from .cpu_memory_audit import value
from ..execution_ir import schema as irs
from ..execution_ir.validation import validate_ir
from ..unified_workflow.contracts import AUDIT_VERSION,AuditLine,EvidenceAudit,validate_audit
C=lambda n,dt='i64':irs.Expr('const',dt,value=n)
S=lambda n:irs.Expr('symbol','i64',symbol=n)
def E(op,*args,dt='i64'):return irs.Expr(op,dt,tuple(args))
def L(b,dt,index=None):return irs.Expr('load',dt,(C(0) if index is None else index,),buffer=b)

def audit(bundle,ir,alignment):
    lines=[];diags=[]
    def check(key,ok,detail):
        refs=tuple(irs.SourceRef(a.id,a.receipt.sha256,a.role,'independent selected source fact','compile_00/jit_00') for a in bundle.artifacts if a.role in {'tir','compile_input','llvm','host','inputs','actual_config','frozen_header'})
        lines.append(AuditLine(key,refs,ir.stages[0].symbol if ir.stages else 'pointwise core','original configuration',detail,tuple(n.id for n in ir.nodes),None,'independent field and physical-index check','mapped' if ok else 'conflict','' if ok else detail))
        if not ok:diags.append(irs.Diagnostic('POINTWISE_'+key.upper(),'error',detail,(),'blocks static completion'))
    try:
        validate_ir(ir);data,p=model(bundle);by,t,m,h,ll,r=data;dt={'float16':'fp16','bfloat16':'bf16'}[p['dtype']];ci=p['channels'];oc=p['outputs'];hw=p['spatial'];K=p['k_tiles'];plan=p['bias_plan']
        check('identity',ir.schema=='ts-c500.execution-ir/1.3' and ir.frontend_version==VERSION and ir.rule_versions==(RULE,) and ir.case_id==bundle.identity.case_id and ir.fixture_kind=='compiler_extraction' and tuple(alignment)==ir.alignments and not ir.diagnostics,'selected case and bounded family rule identity')
        bs={b.id:b for b in ir.buffers};specs={}
        for ident,b in t['buffers'].items():
            shape=b['shape'];dtype={'float16':'fp16','bfloat16':'bf16','float32':'fp32'}[b['dtype']];space='global' if b['scope']=='global' else 'shared' if b['scope'].startswith('shared') else 'private';identity='public_input' if ident in {'x','weight','bias'} else 'public_output' if ident=='out' else 'workspace';alias=None;offset=None;life=''
            if ident=='out_local':shape=(32,);life='thread-private logical array, not physical register allocation'
            if ident=='weight':identity='kernel_view';alias='public_weight';offset=C(0)
            if ident in {'weight_shared','out_shared'}:offset=C(0)
            if ident=='data_shared':offset=C(8192)
            if ident=='out_shared':alias='weight_shared';life='after all K-tile reads; reuses weight staging at arena byte0'
            specs[ident]=(shape,dtype,space,identity,alias,offset,life)
        specs.update(public_weight=((oc,ci,1,1),dt,'global','public_input',None,None,''),x_flat=((2,ci,hw),dt,'global','kernel_view','x',C(0),''),out_flat=((2,oc,hw),dt,'global','kernel_output_view','out',C(0),''))
        for ident,shape,dtype in [('A_local',(8,),dt),('B_local',(16,),dt),('staging_zero',(8,),dt),('biased_value',(4,),'fp32'),('output_word',(4,),dt)]:specs[ident]=(shape,dtype,'private','workspace',None,None,'')
        for ident in range(len(plan['load_ids'])):
            specs['bias_word_'+str(ident)]=((1,),dt,'private','workspace',None,None,'');specs['bias_f32_'+str(ident)]=((1,),'fp32','private','workspace',None,None,'')
        specs['rounding_state_token' if dt=='fp16' else 'bf16_bias_codec_token']=((1,),'i32','private','workspace',None,None,'')
        ok=set(bs)==set(specs)
        for ident,(shape,dtype,space,identity,alias,offset,life) in specs.items():
            want=irs.Buffer(ident,'root',space,dtype,tuple(C(x) for x in shape),tuple(C(math.prod(shape[i+1:])) for i in range(len(shape))),'row_major logical view; native LLVM GEP graph retained',alias_of=alias,byte_offset=offset,lifetime=life,identity=identity)
            ok &= ident in bs and scrub(bs[ident])==scrub(want)
        check('buffer_roots_views_precision',ok,'complete public roots/OI11 weight view, exact NCHW spatial aliases, native private shapes and nonoverlapping shared-lifetime reuse')
        st=ir.stages[0];check('actual_ABI',len(ir.stages)==1 and st.symbol==m['symbol'] and st.role=='core' and st.device_sha256==by['binary'].receipt.sha256 and st.host_sha256==by['host'].receipt.sha256 and tuple(f.value for f in st.grid)==p['grid'] and tuple(f.value for f in st.block)==(128,1,1) and st.roots==('thread_region',) and [(b.formal,b.actual,b.position,b.identity) for b in st.bindings]==[('bias','bias',0,'public_input'),('out_flat','out_flat',1,'kernel_output_view'),('weight','weight',2,'kernel_view'),('x_flat','x_flat',3,'kernel_view')],'actual device/host/public pointer identities and launch match selected compilation')
        domains={d.id:d for d in ir.domains};want_domains={'threads':('threads','tx',128)}
        dims=[('kk','serial',K),('ki','serial',4),('copy_group','vector',4),('a_group','vector',2),('b_group','vector',4),('b_lane','vector',4),('lane','vector',4),('zero_lane','vector',32),('staging_lane','vector',8)]
        want_domains.update({k+'_domain':(kind,k,n) for k,kind,n in dims})
        check('domains',set(domains)==set(want_domains) and all((d.kind,d.iterator,d.extent)==(kind,it,C(n)) and d.scope=='root' and d.active is None for key,(kind,it,n) in want_domains.items() for d in (domains[key],)) and ir.scopes==(irs.Scope('root',None,'kernel'),),'source K/native K16/threads/copy and output lanes remain distinct')
        nodes={n.id:n for n in ir.nodes};expected={};normal=('threads',);kd=normal+('kk_domain',);cp=kd+('copy_group_domain',);mm=kd+('ki_domain',)
        unknown=irs.Unknown('no target-input dynamic path or physical cost proof','explicit projection or later audit required')
        conditional=irs.Unknown('conditional tail/padding activity varies by CTA and vector group','retained predicates; official Program projects the full registered branch envelope')
        def addr(ident,offset):
            b=bs[ident];shape=tuple(x.value for x in b.shape)
            if len(shape)==1:indices=(offset,)
            elif len(shape)==2:indices=(E('floordiv',offset,C(shape[1])),E('mod',offset,C(shape[1])))
            elif len(shape)==3:indices=(E('floordiv',offset,C(shape[1]*shape[2])),E('mod',E('floordiv',offset,C(shape[2])),C(shape[1])),E('mod',offset,C(shape[2])))
            else:raise ValueError('unexpected physical rank')
            return irs.Address(ident,indices,E('mul',offset,C(2 if b.storage_dtype in {'fp16','bf16'} else 4)),C(True,'bool'),b.space)
        def storeaddr(ident,index):
            b=bs[ident];off=E('add',C(0),E('mul',index,b.strides[0]));return irs.Address(ident,(index,),E('mul',off,C(2 if b.storage_dtype in {'fp16','bf16'} else 4)),C(True,'bool'),b.space)
        def work(n,unit,ds,cond=False):return irs.Work(1,C(n),unit,ds,(),conditional if cond else C(math.prod(domains[d].extent.value for d in ds)),unknown,'unbound',unknown)
        def control(key,kind,kids,domain=None,condition=None):expected[key]=irs.Node(key,kind,'root',(),children=kids,domain=domain,condition=condition)
        def mathnode(key,expr,reads,writes,ds,index=None,cond=False):
            ty=irs.MathTypes(expr.dtype,bs[writes[0]].storage_dtype,'see typed native SSA',expr.dtype,expr.dtype if expr.op in {'add','mul'} and expr.dtype in {'fp16','fp32'} else 'fp32','source and LLVM rounding retained')
            expected[key]=irs.Node(key,'math','root',(),expression=expr,buffer_reads=reads,buffer_writes=writes,destination_address=storeaddr(writes[0],C(0) if index is None else index),types=ty,work=work(1,'scalar_evaluations',ds,cond))
        def move(key,src,dst,so,do,bytes,ds,cond=False):expected[key]=irs.Node(key,'write' if dst=='out_flat' else 'read','root',(),address=addr(src,so),destination_address=addr(dst,do),buffer_reads=(src,),buffer_writes=(dst,),work=work(bytes,'bytes',ds,cond))
        def sync(key,ds):expected[key]=irs.Node(key,'sync','root',(),work=work(1,'barrier_rounds',ds),sync=irs.SyncSpec('barrier','cta',('threads',),'release/acquire shared fences'))
        bx,bycoord=row_rasterization(p['grid'][0],p['grid'][1]);rows=scalar_copy_accesses(by['compile_input'].payload)
        wa=next(v for v in rows if v['left'] and v['right'] and v['left']['buffer']=='weight_shared' and v['right']['buffer']=='weight');xd=next(v for v in rows if v['left'] and v['left']['buffer']=='data_shared');fa=next(v for v in rows if v['left'] and v['right'] and v['left']['buffer']=='A_local');fb=next(v for v in rows if v['left'] and v['right'] and v['left']['buffer']=='B_local')
        row=E('add',E('mul',bycoord,C(64)),E('add',E('mul',S('copy_group'),C(16)),E('floordiv',S('tx'),C(8))))
        kval=E('add',E('mul',S('kk'),C(64)),E('mul',E('mod',S('tx'),C(8)),C(8)))
        col=E('add',E('mul',bx,C(64)),E('mul',E('mod',S('tx'),C(8)),C(8)))
        xchannel=E('add',E('mul',S('kk'),C(64)),E('add',E('mul',S('copy_group'),C(16)),E('floordiv',S('tx'),C(8))))
        wo=E('add',E('mul',row,C(ci)),kval);xo=E('add',E('add',E('mul',S('bz'),C(ci*hw)),E('mul',xchannel,C(hw))),col)
        wd=substitute(wa['left']['offset'],{'i_1':S('copy_group')});xdest=substitute(xd['left']['offset'],{'i_2':S('copy_group')});valid=E('lt',col,C(hw),dt='bool')
        mathnode('zero_accumulator',C(0.,'fp32'),(),('out_local',),normal+('zero_lane_domain',),S('zero_lane'))
        control('zero_accumulator_lanes','vector',('zero_accumulator',),'zero_lane_domain')
        move('load_weight_tile','weight','weight_shared',wo,wd,16,cp)
        move('load_input_tile','x_flat','data_shared',xo,xdest,16,cp,True)
        control('input_tail_guard','if',('load_input_tile',),condition=valid)
        mathnode('zero_padded_input_word',C(0.,dt),(),('staging_zero',),cp+('staging_lane_domain',),S('staging_lane'),True)
        control('padded_zero_lanes','vector',('zero_padded_input_word',),'staging_lane_domain');move('store_padded_input','staging_zero','data_shared',C(0),xdest,16,cp,True)
        control('input_padding_guard','if',('padded_zero_lanes','store_padded_input'),condition=E('not',valid,dt='bool'))
        control('weight_copy_groups','vector',('load_weight_tile',),'copy_group_domain');control('input_copy_groups','vector',('input_tail_guard','input_padding_guard'),'copy_group_domain')
        sync('operands_ready',('kk_domain',));sync('operands_reuse',('kk_domain',));sync('output_ready',())
        move('shared_A_fragment','weight_shared','A_local',substitute(fa['right']['offset'],{'i_3':S('a_group')}),substitute(fa['left']['offset'],{'i_3':S('a_group')}),8,mm+('a_group_domain',))
        move('shared_B_fragment','data_shared','B_local',substitute(fb['right']['offset'],{'j':S('b_group'),'local_id':S('b_lane')}),substitute(fb['left']['offset'],{'j':S('b_group'),'local_id':S('b_lane')}),2,mm+('b_group_domain','b_lane_domain'))
        control('A_fragment_groups','vector',('shared_A_fragment',),'a_group_domain');control('B_fragment_lanes','vector',('shared_B_fragment',),'b_lane_domain');control('B_fragment_groups','vector',('B_fragment_lanes',),'b_group_domain')
        mat=nodes['matrix_contract'];wantmatrix=irs.MatrixOperation(64,64,16,False,False,dt,'fp32','actual NN pointwise shared/fragment layout; exact K16 subset and per-thread carry ownership audited')
        expected['matrix_contract']=irs.Node('matrix_contract','macro','root',(),expression=irs.Expr('gemm','fp32'),buffer_reads=('A_local','B_local','out_local'),buffer_writes=('out_local',),matrix=wantmatrix,types=irs.MathTypes('fp32','fp32','<4 x float>','tensor_fma',dt,'FP32 accumulation; native contract graph retained'),work=work(2*64*64*16,'semantic_flops',('kk_domain','ki_domain')))
        control('mma_K_loop','for',('A_fragment_groups','B_fragment_groups','matrix_contract'),'ki_domain');control('K_loop','for',('weight_copy_groups','input_copy_groups','operands_ready','mma_K_loop','operands_reuse'),'kk_domain')
        loaded={};phases=[]
        for g in range(8):
            suffix='_g'+str(g);owner=plan['group_load_ids'][g];prefix=[]
            rr=E('add',E('mul',E('floordiv',S('tx'),C(64)),C(32)),E('add',C((g//4)*16),E('mod',S('tx'),C(16))))
            cc=E('add',C((g%4)*16),E('mul',E('floordiv',E('mod',S('tx'),C(64)),C(16)),C(4)))
            if owner not in loaded:
                ident=plan['load_ids'].index(owner);word='bias_word_'+str(ident);fp='bias_f32_'+str(ident)
                move('load_bias'+suffix,'bias',word,E('add',E('mul',bycoord,C(64)),rr),C(0),2,normal)
                mathnode('promote_bias'+suffix,E('cast',L(word,dt),dt='fp32'),(word,),(fp,),normal);loaded[owner]=fp;prefix=['load_bias'+suffix,'promote_bias'+suffix]
            fp=loaded[owner]
            mathnode('add_bias'+suffix,E('add',L('out_local','fp32',E('add',C(g*4),S('lane'))),L(fp,'fp32'),dt='fp32'),('out_local',fp),('biased_value',),normal+('lane_domain',),S('lane'),True)
            mathnode('round_output'+suffix,E('cast',L('biased_value','fp32',S('lane')),dt=dt),('biased_value',),('output_word',),normal+('lane_domain',),S('lane'),True)
            control('biased_output_lanes'+suffix,'vector',('add_bias'+suffix,'round_output'+suffix),'lane_domain')
            pred=E('lt',E('add',E('mul',bx,C(64)),C((g%4)*16)),C(hw),dt='bool')
            control('valid_output_fragment'+suffix,'if',('biased_output_lanes'+suffix,),condition=pred)
            mathnode('zero_padded_output'+suffix,C(0.,dt),(),('output_word',),normal+('lane_domain',),S('lane'),True)
            control('zero_output_lanes'+suffix,'vector',('zero_padded_output'+suffix,),'lane_domain');control('invalid_output_fragment'+suffix,'if',('zero_output_lanes'+suffix,),condition=E('not',pred,dt='bool'))
            move('write_output_fragment'+suffix,'output_word','out_shared',C(0),E('add',E('mul',rr,C(64)),cc),8,normal)
            control('output_phase'+suffix,'sequence',tuple(prefix)+('valid_output_fragment'+suffix,'invalid_output_fragment'+suffix,'write_output_fragment'+suffix));phases.append('output_phase'+suffix)
        control('output_fragment_groups','sequence',tuple(phases))
        fo=E('add',E('add',E('mul',S('bz'),C(oc*hw)),E('mul',E('add',E('mul',bycoord,C(64)),E('add',E('mul',S('copy_group'),C(16)),E('floordiv',S('tx'),C(8)))),C(hw))),col)
        move('store_output','out_shared','out_flat',E('add',E('mul',S('copy_group'),C(1024)),E('mul',S('tx'),C(8))),fo,16,normal+('copy_group_domain',),True)
        control('output_tail_guard','if',('store_output',),condition=valid);control('output_copy_groups','vector',('output_tail_guard',),'copy_group_domain')
        control('thread_region','parallel',('zero_accumulator_lanes','K_loop','output_fragment_groups','output_ready','output_copy_groups','rounding_support'),'threads')
        native=[i for f in ll['reachable'] for i in f['instructions']];support=nodes['rounding_support'];slice_=codec_slice(native) if dt=='fp16' else bf16_bias_round_pack_slice(native,32)
        if dt=='fp16':
            ns=irs.NativeSupport('fp16_round_pack_csr',tuple(i['id'] for i in slice_),len(slice_),'per native scalar thread invocation in this output conversion phase','c500.native_codec.fp32_proxy/1',('read/save rounding state','set required RN mode','pack result representation','restore rounding state'))
            ty=irs.MathTypes('i32','i32','native CSR/packed integers','native codec instructions','fp32','explicit positive capacity proxy; not final ISA');token='rounding_state_token'
        else:
            ns=irs.NativeSupport('bf16_rn_round_pack',tuple(i['id'] for i in slice_),len(slice_),'one selected native bias/output conversion phase per participating thread','c500.native_bf16_bias_round_pack_proxy/1',('FP32 add is owned by add_bias, excluded from this support slice','NaN canonicalization','RNE high-word extraction and paired packing'))
            ty=irs.MathTypes('i32/i64','bf16','actual LLVM integer/float carriers','native BF16 codec support','fp32','positive explicit proxy; no device ISA cost certification');token='bf16_bias_codec_token'
        expected_support=irs.Node('rounding_support','macro','root',(),buffer_writes=(token,),work=work(len(slice_),'scalar_evaluations',normal),native_support=ns,types=ty)
        support_ok=bool(slice_) and replace(support,sources=(),semantic_role='')==expected_support
        check('conversion_support',support_ok,'actual scalar-bias BF16/FP16 conversion slice; bias adds remain separately owned')
        actual={n.id:replace(n,sources=(),semantic_role='') for n in ir.nodes if n.id!='rounding_support'}
        check('all_executable_fields',set(actual)==set(expected) and all(actual[k]==v for k,v in expected.items()),'all math/control/address/space/precision/store/count fields and topology accounted for; no hidden extra work')
        deps=tuple((d.id,d.kind,d.source,d.target,d.value,d.loop,d.distance) for d in ir.dependencies)
        check('carry_and_barriers',deps==(('matrix_inner_carry','carry','matrix_contract','matrix_contract',None,'mma_K_loop',1),('matrix_outer_carry','carry','matrix_contract','matrix_contract',None,'K_loop',1)) and not ir.coverage and len(m['barrier_lines'])==2*K+1,'K16 and source K carries, CTA synchronization rounds exclude participating-thread factor')
        got=[(f.symbol,f.parameters,f.blocks,[(i.id,i.result,i.opcode,i.representation_type,i.operands,i.successors,i.callees,i.block,i.expression_syntax,i.source.locator) for i in f.instructions]) for f in ir.native_functions]
        want=[(f['symbol'],f['parameters'],tuple(f['blocks']),[(i['id'],i['result'],i['opcode'],i['representation_type'],i['operands'],i['successors'],i['callees'],i['block'],i['text'],str(i['line'])) for i in f['instructions']]) for f in ll['reachable']]
        check('native_SSA',got==want and ir.excluded_functions==ll['excluded_functions'],'all selected native math/conversions/addresses/CFG retained with original locations')
        artifacts={a.id:a for a in bundle.artifacts};check('source_hashes',all(v.artifact_id in artifacts and artifacts[v.artifact_id].receipt.sha256==v.sha256 for v in source_refs(ir)),'all IR facts cite admitted whole-artifact hashes; core-only has no optional worker source')
        symbols={('bx','i64','root','block'),('by','i64','root','block'),('bz','i64','root','block'),('tx','i64','root','thread')}|{(key,'i64','root','loop' if kind=='serial' else 'lane') for key,kind,n in dims}
        check('symbols_and_sources',{(s.id,s.dtype,s.scope,s.role) for s in ir.symbols}==symbols and all(n.sources for n in ir.nodes) and all(b.sources for b in ir.buffers) and all(d.sources for d in ir.domains) and all(d.sources for d in ir.dependencies),'all symbols/scopes and executable/source references are explicit and nonempty')
        resources={q.name:q for q in ir.resources};resource_keys={k for k,v in r.items() if type(v) is int}
        ok=set(resources)==resource_keys|{'TIR_logical_shape_out_local'}
        for key in resource_keys:
            q=resources.get(key);scope='per_thread' if key=='registers_per_thread' else 'per_CTA';basis='direct_per_thread' if key=='registers_per_thread' else 'direct_per_cta';unit='bytes' if 'bytes' in key else 'count'
            ok &= q is not None and (q.scope,q.basis,q.fact.origin,q.fact.value,q.fact.unit,q.model_consumed)==(scope,basis,'direct_record',r[key],unit,False)
        q=resources.get('TIR_logical_shape_out_local');ok &= q is not None and (q.scope,q.basis,q.fact.origin,q.fact.value,q.fact.unit,q.model_consumed)==('per_CTA','logical_cta_aggregate','static_parse','(64, 64)','shape',False)
        check('resource_basis',ok,'actual per-thread/per-CTA resources and logical fragment shape remain separate')
        links={x.id:x for x in ir.alignments}
        schedule={'K_tiles':K,'inner_K16':4,'barrier_rounds':2*K+1,'global_weight_bytes_per_K':8192,'global_input_full_tile_bytes_per_K':8192,'shared_A_issued_bytes_per_K':8192,'shared_B_issued_bytes_per_K':16384,'bias_scalar_loads_per_CTA':128*len(plan['load_ids']),'native_bias_reuse':plan,'physical_to_logical':'pinned rasterization2DRow<2> expressions in every global address'}
        check('cross_layer_facts',set(links)=={'pointwise_public_views','pointwise_native_schedule','canonical_native_projection'} and links['pointwise_public_views'].relation=='host_bound' and links['pointwise_native_schedule'].relation=='lowered' and json.loads(links['pointwise_native_schedule'].proof)==schedule and set(links['pointwise_native_schedule'].nodes)==set(nodes),'source/native CSE, memory repetition, synchronization and original source/host views are linked on one execution graph')
        if not diags:
            result=physical_layout_proof(data,p,ir);check('physical_layout',result['status']=='pass',json.dumps(result,sort_keys=True))
    except Exception as error:check('reparse_or_proof',False,type(error).__name__+': '+str(error))
    return validate_audit(EvidenceAudit(AUDIT_VERSION,'failed' if diags else 'pass','independent-pointwise-conv/1','no extractor, assembler or Builder calls; independent expected typed facts and actual C physical operand proof',tuple(lines),tuple(diags),'closed original source/native grammar and physical layouts; no final ISA/FTZ, restored-input or timing claim'))


def physical_layout_proof(data,p,ir):
    """Actual C shared/fragment inverse maps and complete output ownership."""
    by,t,m,h,ll,r=data;rows=scalar_copy_accesses(by['compile_input'].payload)
    wa=[v for v in rows if v['left'] and v['right'] and v['left']['buffer']=='weight_shared' and v['right']['buffer']=='weight']
    xb=[v for v in rows if v['right'] and v['right']['buffer']=='x_flat'];xd=[v for v in rows if v['left'] and v['left']['buffer']=='data_shared']
    fa=[v for v in rows if v['left'] and v['right'] and v['left']['buffer'].startswith('A_local')]
    fb=[v for v in rows if v['left'] and v['right'] and v['left']['buffer'].startswith('B_local')]
    final=next(v for v in rows if v['left'] and v['right'] and v['left']['buffer']=='out_flat')
    loops={v['variable']:v['extent'] for v in m['loops']};hw=p['spatial'];ci=p['channels'];K=p['k_tiles'];checked=0
    if not (len(wa)==len(xb)==len(xd)==len(fa)==len(fb)==K):raise ValueError('unaccounted native K staging/fragment roles')
    # Source and full native fixtures prove the C loop names/roles. Coordinates
    # below evaluate only parsed bounded arithmetic, never archive source code.
    from .bmm_audit import _loop_ancestry,_swizzle_pair
    def envs(row):
        names=_loop_ancestry(by['compile_input'].payload,row['line'])
        return names
    for k in range(K):
        wm={};xm={};wg=envs(wa[k])[-1];xg=envs(xb[k])[-1]
        for tx in range(128):
            for g in range(4):
                env={'bx':0,'by':0,'bz':0,'tx':tx,wg:g,xg:g}
                ws=int(value(wa[k]['left']['offset'],env,None));wv=int(value(wa[k]['right']['offset'],env,None));xs=int(value(xd[k]['left']['offset'],env,None));xv=int(value(xb[k]['right']['offset'],env,None))
                for lane in range(8):
                    if ws+lane in wm or xs+lane in xm:raise ValueError('global/shared copy overlaps')
                    wm[ws+lane]=divmod(wv+lane,ci);xc,xx=divmod(xv+lane,hw);xm[xs+lane]=(xc,xx)
        if set(wm)!=set(range(4096)) or set(xm)!=set(range(4096)) or set(wm.values())!={(rr,k*64+kk) for rr in range(64) for kk in range(64)} or set(xm.values())!={(k*64+kk,cc) for kk in range(64) for cc in range(64)}:raise ValueError('global shared tile is not the source NN operand bijection')
        ag=envs(fa[k]);bg=envs(fb[k]);ki=ag[-2];av=ag[-1];bv=bg[-2];bl=bg[-1]
        for inner in range(4):
            aset=Counter();bset=Counter()
            for tx in range(128):
                for g in range(2):
                    env={'tx':tx,ki:inner,av:g};base=int(value(fa[k]['right']['offset'],env,None))
                    for lane in range(4):aset[wm[base+lane]]+=1
                for g in range(4):
                    for lane in range(4):
                        env={'tx':tx,ki:inner,bv:g,bl:lane};base=int(value(fb[k]['right']['offset'],env,None));bset[xm[base]]+=1
            if set(aset)!={(rr,k*64+inner*16+kk) for rr in range(64) for kk in range(16)} or set(aset.values())!={1}:raise ValueError('MMA A K16 subset/repetition differs')
            if set(bset)!={(k*64+inner*16+kk,cc) for kk in range(16) for cc in range(64)} or set(bset.values())!={2}:raise ValueError('MMA B K16 subset or repeated reads differ')
            checked+=len(aset)+sum(bset.values())
    owners={}
    for tx in range(128):
        for g in range(8):
            rr=(tx//64)*32+(g//4)*16+tx%16;cc=(g%4)*16+((tx%64)//16)*4
            for lane in range(4):
                key=rr,cc+lane
                if key in owners:raise ValueError('output fragment ownership overlaps')
                owners[key]=(tx,g*4+lane)
    if set(owners)!={(rr,cc) for rr in range(64) for cc in range(64)}:raise ValueError('MMA/output fragment ownership incomplete')
    names=envs(final);group=names[-1]
    for tx in range(128):
        for g in range(4):
            env={'tx':tx,'bx':0,'by':0,'bz':0,group:g};src=int(value(final['right']['offset'],env,None));dest=int(value(final['left']['offset'],env,None))
            for lane in range(8):
                rr,cc=divmod(src+lane,64)
                if dest+lane!=rr*hw+cc:raise ValueError('shared/output public row/column mismatch')
    gridx,gridy,_=p['grid'];mapping={_swizzle_pair(x,y,gridx,gridy,2) for x in range(gridx) for y in range(gridy)}
    if mapping!={(x,y) for x in range(gridx) for y in range(gridy)}:raise ValueError('actual row swizzle not a grid bijection')
    return {'status':'pass','MMA_fragment_scalar_reads_checked':checked,'all_output_owners':len(owners),'source_K_tiles':K,'shared_A_repetition':1,'shared_B_repetition':2,'true_barrier_rounds':2*K+1,'bias_loads_per_thread':p['bias_plan']['scalar_loads_per_thread'],'scope':'all 128 lanes and every actual K16 fragment; complete native compiler grammar plus source NN matrix contraction macro, no MMA ISA numeric emulation'}
