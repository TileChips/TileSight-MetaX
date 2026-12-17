"""Independent audit of the Welford-labelled two-pass moment archive."""
from dataclasses import fields,is_dataclass
from .moments_contract import validate_sources
from .variance_native_facts import describe
from .cooperative_activity import proof
from .address_audit import check_addresses
from ..execution_ir.schema import SourceRef,Diagnostic
from ..execution_ir.validation import validate_ir
from ..unified_workflow.contracts import EvidenceAudit,AuditLine

def audit(bundle,ir,alignment=()):
    by={a.role:a for a in bundle.artifacts};by.update({a.id:a for a in bundle.artifacts});nodes={n.id:n for n in ir.nodes};lines=[];errors=[]
    def check(key,ok,detail):
        refs=tuple(SourceRef(by[k].id,by[k].receipt.sha256,k,'independent two-pass moments '+key,'selected core') for k in ('tir','compile_input','llvm'))
        lines.append(AuditLine(key,refs,ir.stages[0].symbol if ir.stages else '?','raw multi-source evidence and typed candidate IR','compiled execution fact',tuple(nodes),None,detail,'mapped' if ok else 'conflict','' if ok else detail))
        if not ok:errors.append(Diagnostic('MOMENTS_'+key.upper(),'error',detail,tuple(nodes),'blocks build/freeze/analyze'))
    try:
        validate_ir(ir);data,f,_native=validate_sources(bundle);_,t,m,h,ll,r=data;nf=describe(ll,f['columns'],256,multiple_public_outputs=True);stage=ir.stages[0]
        check('observed_algorithm',ir.frontend_version==('compiled-two-pass-mean-variance/1' if f['multi'] else 'compiled-two-pass-mean-variance/3') and f['columns'] in (4096,32768) and f['dtype'] in ('float16','bfloat16') and not any(n.id=='output_sqrt' for n in ir.nodes),'actual archive is two-pass mean/centered-square variance despite historical Welford label; no invented Welford recurrence or sqrt')
        check('launch_and_public_abi',len(ir.stages)==1 and stage.role=='core' and stage.symbol==m['symbol'] and tuple(v.value for v in stage.grid)==t['grid'] and tuple(v.value for v in stage.block)==(256,1,1) and stage.device_sha256==by['binary'].receipt.sha256 and stage.host_sha256==by['host'].receipt.sha256 and tuple((v.formal,v.actual,v.position) for v in stage.bindings)==h['bindings'],'selected core identity, 256-thread launch, public out_mean/out_var/x positions and host pairing match actual artifacts')
        if not f['multi']:
            from .single_tile_reuse_audit import check_reuse
            for key,ok,detail in check_reuse(by,ll,ir,nf):check('retained_input_'+key,ok,detail)
            from .single_tile_state_audit import check_states
            for key,ok,detail in check_states(by,ll,ir,nf):check('native_state_'+key,ok,detail)
        expected=[(fn['symbol'],fn['parameters'],tuple(fn['blocks']),[(i['id'],i['result'],i['opcode'],i['representation_type'],i['operands'],i['successors'],i['callees'],i['block'],i['text'],str(i['line'])) for i in fn['instructions']]) for fn in ll['reachable']]
        actual=[(fn.symbol,fn.parameters,fn.blocks,[(i.id,i.result,i.opcode,i.representation_type,i.operands,i.successors,i.callees,i.block,i.expression_syntax,i.source.locator) for i in fn.instructions]) for fn in ir.native_functions]
        check('complete_native_graph',actual==expected and ir.excluded_functions==ll['excluded_functions'],'complete selected LLVM typed CFG/SSA/memory/control graph is retained exactly once')
        check('leader_activity',proof(ll['reachable'][0],256)['leader'] is not None and nf['activity']['leader'] is not None and nf['activity']['blocks'][nf['activity']['leader']['arm']]==1,'native output/late update arm participation is source-proven; no lane-multiplied CTA count')
        barriers=sum('llvm.mxc.barrier' in x['callees'] for fn in ll['reachable'] for x in fn['instructions']);exchanges=sum(bool(set(x['callees'])&{'llvm.mxc.bsm.bpermute','llvm.mxc.update.shfl.i32'}) for fn in ll['reachable'] for x in fn['instructions'])
        check('collective_rounds',barriers==(10 if f['tiles']==1 else 96) and exchanges==14*f['tiles'],'two 256-thread helpers per pass/tile; collective rounds are not multiplied by participant lanes')
        mean=nodes.get('mean_value');div=nodes.get('variance_divide');square=nodes.get('p2_centered_square')
        mean_acc='row_sum' if f['multi'] else 'acc'
        check('typed_math',mean is not None and mean.expression.op=='mul' and mean.expression.args[0].op=='load' and mean.expression.args[0].buffer==mean_acc and mean.expression.args[1].value==1.0/f['columns'] and div is not None and div.expression.op=='div' and div.expression.args[0].buffer==('var_sum' if f['multi'] else 'acc') and div.expression.args[1].value==float(f['columns']-1) and square is not None and square.expression.op=='mul' and square.expression.args[0].op=='sub' and square.expression.args[0].args[1].buffer=='mean_val','exact FP32 first mean, centered-square dependency and FP32 division by N-1 are distinct')
        extents={d.id:d.extent.value for d in ir.domains}
        check('private_fold_carry',extents.get('p1_private_fold')==16 and extents.get('p2_private_fold')==16 and all(any(d.id==k for d in ir.dependencies) for k in ('p1_private_carry','p2_private_carry')),'both ordered per-thread 16-value accumulation chains and dependencies retained')
        if f['multi']:check('tile_and_row_carries',extents.get('source_tiles')==8 and {'p1_source_tile_loop','p2_source_tile_loop'}<={n.id for n in ir.nodes} and {'p1_row_carry_dep','p2_row_carry_dep'}<={d.id for d in ir.dependencies},'both real eight-tile passes and cross-tile carries remain explicit')
        buffers={b.id:b for b in ir.buffers};check('buffer_outputs',all(k in buffers for k in ('x','out_var','out_mean','row_sum','var_sum','mean_val','result_value','out_v','out_m')) and buffers['out_var'].identity=='public_output' and buffers['out_mean'].identity=='public_output','input, two distinct output roots, independent first/second accumulators and typed local views retained')
        check('output_formula_and_alias',nodes.get('output_variance_cast') is not None and nodes['output_variance_cast'].expression.op=='cast' and nodes['output_variance_cast'].expression.args[0].buffer=='result_value' and nodes.get('output_mean_cast') is not None and nodes['output_mean_cast'].expression.args[0].buffer=='mean_val' and nodes.get('output_variance_store') is not None and nodes['output_variance_store'].destination_address.buffer=='out_var' and nodes.get('output_mean_store') is not None and nodes['output_mean_store'].destination_address.buffer=='out_mean','mean and N-1 variance each cast once to their own public output; no cross-alias')
        def refs(value):
            if isinstance(value,SourceRef):yield value
            elif is_dataclass(value):
                for field in fields(value):yield from refs(getattr(value,field.name))
            elif isinstance(value,(tuple,list)):
                for child in value:yield from refs(child)
        hashes={a.id:a.receipt.sha256 for a in bundle.artifacts};check('source_hashes',all(hashes.get(v.artifact_id)==v.sha256 for v in refs(ir)),'all IR evidence references match admitted source/hash receipts')
        address_errors=check_addresses(ir);check('addresses',not address_errors,str(address_errors))
        collectives=[n for n in ir.nodes if (n.sync and n.sync.kind=='barrier') or n.exchange]
        check('collective_units',all(n.work and 'threads' not in n.work.domains and n.work.unit in ('barrier_rounds','exchange_rounds') for n in collectives),'CTA barriers and lane exchange rounds never inherit the thread multiplicity domain')
        if not errors:
            try:
                from .cpu_memory_audit import Execution,quantize
                dt=buffers['x'].storage_dtype;outdt=buffers['out_var'].storage_dtype;samples=[]
                for label,raw in (('signed_periodic',lambda i:((i*7)%9-4)/4),('late_impulse',lambda i:2.0 if i==f['columns']-1 else -0.25)):
                    value=lambda i:quantize(raw(i),dt);run=Execution(ir,{'x':value}).run();values=[value(i) for i in range(f['columns'])];mu=sum(values)/f['columns'];variance=sum((x-mu)*(x-mu) for x in values)/(f['columns']-1);want_m=quantize(mu,outdt);want_v=quantize(variance,outdt);got_m=run.mem.read('out_mean',(0,),{'tx':0});got_v=run.mem.read('out_var',(0,),{'tx':0});tol=0.003 if outdt in ('fp16','bf16') else 1e-5
                    if abs(got_m-want_m)>tol or abs(got_v-want_v)>tol:raise ValueError(f'{label}: candidate mean/variance={(got_m,got_v)} independent={(want_m,want_v)} tolerance={tol}')
                    if run.barriers!=(10 if f['tiles']==1 else 96) or run.exchanges!=14*f['tiles']:raise ValueError('CPU path collective rounds mismatch')
                    samples.append({'input':label,'candidate_mean':got_m,'independent_mean':want_m,'candidate_variance':got_v,'independent_variance':want_v,'barriers':run.barriers,'exchanges':run.exchanges})
                check('candidate_values',True,'two independent synthetic sample paths match FP32 mean and unbiased variance with output-dtype rounding: '+repr(samples))
            except Exception as ex:check('candidate_values',False,type(ex).__name__+': '+str(ex))
    except Exception as ex:check('review_gap',False,type(ex).__name__+': '+str(ex))
    return EvidenceAudit('ts-c500.evidence-audit/2','partial' if errors else 'pass','independent-two-pass-moments/1','independent exact TIR/source/native contract, launch/ABI, complete CFG/activity, typed math, buffers, units, addresses and two synthetic values; no original inputs or device-cost claim',tuple(lines),tuple(errors),'exact two-pass compiled support domain only; no single-pass Welford or physical timing claim')

