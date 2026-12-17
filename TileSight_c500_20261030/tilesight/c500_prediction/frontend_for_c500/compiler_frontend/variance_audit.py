"""Independent source/native-to-IR audit for archived two-pass variance/std.

The auditor re-derives the source domain and native activity from admitted
artifacts; it does not import the producer or consume prediction/latency data.
"""
from dataclasses import fields,is_dataclass
from .variance_contract import validate_sources
from .variance_native_facts import describe
from .cooperative_activity import proof
from .address_audit import check_addresses
from ..execution_ir.schema import SourceRef,Diagnostic
from ..execution_ir.validation import validate_ir
from ..unified_workflow.contracts import EvidenceAudit,AuditLine

def audit(bundle,ir,alignment=()):
    by={a.role:a for a in bundle.artifacts};by.update({a.id:a for a in bundle.artifacts});nodes={n.id:n for n in ir.nodes};lines=[];errors=[]
    def check(key,ok,detail):
        refs=tuple(SourceRef(by[k].id,by[k].receipt.sha256,k,'independent variance '+key,'selected core') for k in ('tir','compile_input','llvm'))
        lines.append(AuditLine(key,refs,ir.stages[0].symbol if ir.stages else '?','raw source and typed native execution','compiled fact',tuple(nodes),None,detail,'mapped' if ok else 'conflict','' if ok else detail))
        if not ok:errors.append(Diagnostic('VARIANCE_'+key.upper(),'error',detail,tuple(nodes),'blocks build/freeze/analyze'))
    try:
        validate_ir(ir);data,f=validate_sources(bundle);_,t,m,h,ll,r=data;nf=describe(ll,f['columns'],f['threads']);stage=ir.stages[0]
        check('family_formula',ir.frontend_version==('compiled-cooperative-variance-std/1' if f['multi'] else 'compiled-cooperative-variance-std/3') and len(ir.rule_versions)==1 and f['columns'] in (4096,32768) and f['dtype'] in ('float16','bfloat16') and f['std']==('output_sqrt' in nodes),'complete TIR/MACA/LLVM two-pass contract, unbiased denominator N-1, actual dtype and optional public sqrt')
        check('launch_abi',len(ir.stages)==1 and stage.role=='core' and stage.symbol==m['symbol'] and tuple(x.value for x in stage.grid)==t['grid'] and tuple(x.value for x in stage.block)==(256,1,1) and stage.device_sha256==by['binary'].receipt.sha256 and stage.host_sha256==by['host'].receipt.sha256 and tuple((x.formal,x.actual,x.position) for x in stage.bindings)==h['bindings'],'actual core, host, public bindings, launch and device identity')
        if not f['multi']:
            from .single_tile_reuse_audit import check_reuse
            for key,ok,detail in check_reuse(by,ll,ir,nf):check('retained_input_'+key,ok,detail)
            from .single_tile_state_audit import check_states
            for key,ok,detail in check_states(by,ll,ir,nf):check('native_state_'+key,ok,detail)
        expected=[(fn['symbol'],fn['parameters'],tuple(fn['blocks']),[(i['id'],i['result'],i['opcode'],i['representation_type'],i['operands'],i['successors'],i['callees'],i['block'],i['text'],str(i['line'])) for i in fn['instructions']]) for fn in ll['reachable']]
        actual=[(fn.symbol,fn.parameters,fn.blocks,[(i.id,i.result,i.opcode,i.representation_type,i.operands,i.successors,i.callees,i.block,i.expression_syntax,i.source.locator) for i in fn.instructions]) for fn in ir.native_functions]
        check('native_complete',actual==expected and ir.excluded_functions==ll['excluded_functions'],'complete target LLVM SSA, CFG, memory and helper instructions retained exactly once')
        check('leader_activity',proof(ll['reachable'][0],256)['leader'] is not None and nf['activity']['leader'] is not None and nf['activity']['blocks'][nf['activity']['leader']['arm']]==1,'full native CFG proves only threadIdx.x==0 final output/row-merge arm')
        barriers=sum('llvm.mxc.barrier' in x['callees'] for fn in ll['reachable'] for x in fn['instructions']);exchanges=sum(bool(set(x['callees'])&{'llvm.mxc.bsm.bpermute','llvm.mxc.update.shfl.i32'}) for fn in ll['reachable'] for x in fn['instructions'])
        check('collective_counts',barriers==(10 if f['tiles']==1 else 96) and exchanges==14*f['tiles'],'two helpers per pass, exact CTA barrier rounds and exchange sites; participants are not multiplied into rounds')
        check('division_and_mean','mean_value' in nodes and 'output_value' in nodes and any('N-1' in n.semantic_role or 'fdiv' in n.semantic_role for n in nodes.values()),'power-of-two first mean and FP32 fdiv N-1 are explicit; no reciprocal substitution')
        mean=nodes.get('mean_value');division=nodes.get('variance_divide');square=nodes.get('p2_centered_square')
        check('typed_math',mean is not None and mean.expression.op=='mul' and mean.expression.args[1].value==1.0/f['columns'] and division is not None and division.expression.op=='div' and division.expression.args[1].value==float(f['columns']-1) and (square is None or (square.expression.op=='mul' and square.expression.args[0].op=='sub' and square.expression.args[0].args[1].buffer=='mean_val')),'exact typed FP32 mean/division and centered square; division cannot be replaced with reciprocal and square must consume the first-pass mean')
        expected_extents={'p1_private_fold':16,'p2_private_fold':16}
        extents={d.id:d.extent.value for d in ir.domains}
        check('private_carries',all(extents.get(k)==v for k,v in expected_extents.items()) and all(any(d.kind=='carry' and d.id==k for d in ir.dependencies) for k in ('p1_private_carry','p2_private_carry')),'both per-thread ordered 16-value folds and their carry dependencies retained')
        if f['multi']:check('tile_carry','source_tiles' in extents and extents['source_tiles']==8 and {'p1_source_tile_loop','p2_source_tile_loop'}<={n.id for n in ir.nodes} and any(d.id=='p1_row_carry_dep' for d in ir.dependencies) and any(d.id=='p2_row_carry_dep' for d in ir.dependencies),'two explicit eight-tile traversals and both cross-tile carry dependencies retained')
        if f['std']:
            from .closed_sqrt import match_helpers
            matches=match_helpers(ll['reachable'][0]);check('public_sqrt',len(matches)==1 and 'output_sqrt' in nodes,'complete public sqrtf helper uniquely identified and output represented')
            if len(matches)==1 and 'output_sqrt' in nodes:
                from .value_work_audit import check_native_work
                covered=set(matches[0]['covered_ssa']);fn=ll['reachable'][0];part={**fn,'instructions':[i for i in fn['instructions'] if i['result'] in covered]};sqrt_proof=check_native_work(by,{**ll,'reachable':[part]},nodes['output_sqrt'],1)
                check('sqrt_native_ownership',sqrt_proof.get('status')=='pass' and bool(nodes['output_sqrt'].primitive_work),'whole public sqrt native typed work maps uniquely to output_sqrt without duplicate full-function counting')
        else:check('variance_no_sqrt',not nf['sqrt'],'variance result has no injected sqrt helper')
        def refs(v):
            if isinstance(v,SourceRef):yield v
            elif is_dataclass(v):
                for fd in fields(v):yield from refs(getattr(v,fd.name))
            elif isinstance(v,(tuple,list)):
                for z in v:yield from refs(z)
        hashes={a.id:a.receipt.sha256 for a in bundle.artifacts}
        check('source_hashes',all(hashes.get(v.artifact_id)==v.sha256 for v in refs(ir)),'all semantic source references bind to the admitted EvidenceBundle hashes')
        errors_addr=check_addresses(ir);check('addresses',not errors_addr,str(errors_addr))
        check('typed_domains',all(d.kind!='barrier_rounds' or 'threads' not in d.incorporated for d in ir.domains) and ('source_tiles' in {d.id for d in ir.domains})==f['multi'],'source tile/serial/thread domains remain distinct; barrier rounds are not lane multiplied')
        collective_nodes=[n for n in ir.nodes if n.sync and n.sync.kind=='barrier' or n.exchange]
        check('collective_work_units',all('threads' not in n.work.domains and n.work.unit in ('barrier_rounds','exchange_rounds') for n in collective_nodes),'CTA barriers and lane exchanges are round counts, never multiplied by participant threads')
        check('buffers',all(x in {b.id for b in ir.buffers} for x in ('x','out','shared_buf','row_sum','mean_val','sq_diff','var_sum','out_local')),'public roots, shared staging, row values and output retained')
        try:
            from .cpu_memory_audit import Execution,quantize
            dt=next(b.storage_dtype for b in ir.buffers if b.id=='x');od=next(b.storage_dtype for b in ir.buffers if b.id=='out');samples=[]
            for label,raw in (('signed_periodic',lambda i:((i*7)%9-4)/4),('late_impulse',lambda i:2.0 if i==f['columns']-1 else -0.25)):
                fn=lambda i:quantize(raw(i),dt);run=Execution(ir,{'x':fn}).run();values=[fn(i) for i in range(f['columns'])];mu=sum(values)/f['columns'];variance=sum((v-mu)*(v-mu) for v in values)/(f['columns']-1);want=quantize((variance**0.5) if f['std'] else variance,od);got=run.mem.read('out',(0,),{'tx':0});tol=0.003 if od in ('fp16','bf16') else 1e-5
                if abs(got-want)>tol:raise ValueError(f'{label}: candidate={got}, independent={want}, tolerance={tol}')
                if run.barriers!=(10 if f['tiles']==1 else 96) or run.exchanges!=14*f['tiles']:raise ValueError('candidate CPU path collective rounds mismatch')
                samples.append({'input':label,'candidate':got,'independent':want,'barriers':run.barriers,'exchanges':run.exchanges})
            check('candidate_values',True,'actual typed candidate IR matches independent two-pass sample-path formula within storage-appropriate rounding bound: '+repr(samples))
        except Exception as ex:check('candidate_values',False,type(ex).__name__+': '+str(ex))
    except Exception as ex:check('review_gap',False,type(ex).__name__+': '+str(ex))
    return EvidenceAudit('ts-c500.evidence-audit/2','partial' if errors else 'pass','independent-two-pass-variance-std/1','independent exact source/native domain re-derivation, ABI/native/CFG/activity/collective/hash/address checks; does not claim original-input or device-ULP proof',tuple(lines),tuple(errors),'archived 4096/32768 FP16/BF16 domain only; source execution semantics and native structure are checked; no physical cost certification')
