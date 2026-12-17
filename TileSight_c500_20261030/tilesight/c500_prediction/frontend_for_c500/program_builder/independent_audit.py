"""IR -> actual official Program fields and bidirectional charged coverage.

No calls/imports from lowering or frontend. Metadata is checked *in addition*
to actual contract fields; it is never a substitute for storage/engine/work.
"""
import json
import math
from collections import Counter
from ..unified_workflow.contracts import ProgramAudit,AUDIT_VERSION
from ..execution_ir.schema import Diagnostic,encode

SPACES={'private':'register','fragment':'register','shared':'smem','global':'global'}
EXEC={'read','write','math','sync','macro'}

def expected_scalar(expr,count):
    if expr.op in {'const','symbol','load','negative_infinity','positive_infinity','nan'}:return [('identity',float(count),'fp32',0.)]
    result=[]
    for arg in expr.args:
        if arg.op not in {'load','symbol','const'}:result+=expected_scalar(arg,count)
    native=expr.op in {'add','sub','mul'} and expr.dtype in {'fp16','fp32'}
    cls=expr.op if native else 'convert' if expr.op=='cast' else 'proxy_'+expr.op
    result.append((cls,float(count),expr.dtype if native else 'fp32',1. if native else 0.))
    return result

def audit(ir,result):
    from tilesight.modeling.program.contract import Load,Store,Compute,Sync
    from tilesight.modeling.ops.schema import ElementwiseOpSpec,GemmOpSpec,DTypeSpec
    from .contracts import validate_projection
    p=result.program;checks=[];errors=[]
    def check(label,condition,message):
        checks.append((label,'pass' if condition else 'failed: '+message))
        if not condition:errors.append(Diagnostic('PROGRAM_'+label.upper(),'error',message,(),'blocks freeze/analyze'))
    if p is None:return ProgramAudit(AUDIT_VERSION,'blocked','program-independent/2',(),(Diagnostic('NO_PROGRAM','error','No current Program'),),'none')
    sites=list(p.op_sites());nodes={n.id:n for n in ir.nodes};buffers={b.id:b for b in ir.buffers};domains={d.id:d for d in ir.domains};by={s.op.op_id:s for s in sites}
    check('unique_site_ids',len(by)==len(sites),'op IDs are ambiguous across this one-launch domain')
    check('launch_count',len(p.launches)==len(ir.stages)==1,'ordered launch count changed')
    if len(p.launches)!=1:return ProgramAudit(AUDIT_VERSION,'failed','program-independent/2',tuple(checks),tuple(errors),'invalid launch inventory')
    stage=ir.stages[0];launch=p.launches[0]
    check('grid',dict((a.name,a.extent) for a in launch.work_axes)==dict(zip(('bx','by','bz'),(f.value for f in stage.grid))),'spatial work axes differ')
    check('threads',launch.threads==math.prod(f.value for f in stage.block),'actual launch threads changed')
    check('device_identity',dict(launch.metadata).get('compiler_device_sha256')==stage.device_sha256,'wrong device identity')
    check('host_identity',dict(launch.metadata).get('host_binding_sha256')==stage.host_sha256,'wrong public/workspace binding identity')
    parent={child:n.id for n in ir.nodes for child in n.children}
    def serial_chain(n):
        result=[];key=parent.get(n.id)
        while key:
            if nodes[key].kind in {'for','while'}:result.append((key,'body'))
            key=parent.get(key)
        return tuple(reversed(result))
    def amount(n):
        count=n.work.per_invocation.value
        for did in n.work.domains:
            if domains[did].kind!='serial':count*=domains[did].extent.value
        return float(count)
    # Typed coverage syntax is shared; charge ownership/order below are
    # independently checked against actual official sites, never lowering.
    try:
        from ..execution_ir.native_groups import groups
        native_groups,included=groups(ir)
    except ValueError as error:
        check('native_group_contract',False,str(error));native_groups={};included={}
    expected_ids={n.id for n in ir.nodes if n.kind in EXEC and n.id not in included}
    check('reverse_site_inventory',set(by)==expected_ids,'unmapped extra work or missing canonical executable node: '+repr(sorted(set(by)^expected_ids)))
    charged=Counter()
    for mapping in result.node_mapping:
        check('mapping_references',set(mapping.ir_nodes)<=set(nodes) and set(mapping.program_paths)<={s.path for s in sites},'mapping references absent IR/Program nodes')
        if any(x in included for x in mapping.ir_nodes):
            check('included_mapping_arity',len(mapping.ir_nodes)==len(mapping.program_paths)==1,'included value member must map to its one cost owner')
            if len(mapping.ir_nodes)==len(mapping.program_paths)==1:
                owner=by.get(included[mapping.ir_nodes[0]])
                check('included_mapping_owner',owner is not None and mapping.program_paths==(owner.path,),'expanded value maps to wrong actual cost owner')
            continue
        if any(nodes[x].kind in EXEC for x in mapping.ir_nodes if x in nodes):
            check('mapping_arity',len(mapping.ir_nodes)==len(mapping.program_paths)==1,'M1 canonical charging requires one declared leaf; native macros collapse inside that leaf')
            for path in mapping.program_paths:charged[path]+=1
    for ident in included:
        check(ident+'_included_mapping',sum(m.ir_nodes==(ident,) for m in result.node_mapping)==1,'expanded value mapping omitted or duplicated')
    check('bidirectional_coverage',set(charged)=={s.path for s in sites} and all(v==1 for v in charged.values()),'each actual Program site must have exactly one canonical charge owner')
    for projection in result.projections:
        try:validate_projection(projection,set(nodes),{s.path for s in sites})
        except (ValueError,TypeError) as error:check('projection_references',False,str(error))
    for n in ir.nodes:
        if n.kind not in EXEC or n.id in included:continue
        site=by.get(n.id)
        if site is None:continue
        op=site.op;meta=dict(op.metadata)
        check(n.id+'_domain',site.chain==serial_chain(n),'actual enclosing serial Loop chain differs from IR')
        check(n.id+'_latency',op.latency_extra_s is None and op.timing is None,'unexplained per-op latency override')
        if n.kind in {'read','write'}:
            src,dst=n.address,n.destination_address
            source,destination=SPACES[buffers[src.buffer].space],SPACES[buffers[dst.buffer].space]
            same=source==destination=='register'
            reads=() if source=='global' else (src.buffer,);writes=() if destination=='global' else (dst.buffer,)
            if same:
                check(n.id+'_op_kind',type(op) is Compute and isinstance(op.spec,ElementwiseOpSpec) and op.engine in (None,'cuda'),'register value copy requires explicit official identity Compute projection')
                if not isinstance(op,Compute) or not isinstance(op.spec,ElementwiseOpSpec):continue
                meta=dict(op.spec.attrs)
                from tilesight.modeling.ops.schema import DTypeSpec
                want=[('identity',amount(n)/DTypeSpec(buffers[src.buffer].storage_dtype).storage_bytes,'fp32',0.)]
                check(n.id+'_copy_work',[(w.op_class,w.count,w.dtype.name,w.semantic_flops_per_op) for w in op.spec.operations]==want,'register copy value-unit demand changed')
            else:
                cls=Load if source=='global' or destination=='register' else Store
                check(n.id+'_op_kind',type(op) is cls,'actual Load/Store class changed')
                if not isinstance(op,(Load,Store)):continue
                check(n.id+'_storage',op.source==source and op.destination==destination,'actual source/destination storage changed')
                check(n.id+'_engine',op.engine=='ldst' and op.actor=='compute','actual memory engine/actor changed')
                check(n.id+'_bytes',op.bytes==amount(n) and n.work.unit=='bytes' and op.access is None,'actual byte demand or unit differs')
            check(n.id+'_uses',op.reads==reads and op.writes==writes,'actual on-chip uses changed')
            for field,expected in (('source_buffer',src.buffer),('destination_buffer',dst.buffer),('source_address',json.dumps(encode(src),sort_keys=True)),('destination_address',json.dumps(encode(dst),sort_keys=True))):
                check(n.id+'_'+field,meta.get(field)==expected,'source/destination mapping or mask drift')
        elif n.kind=='sync' and n.sync.kind=='barrier':
            check(n.id+'_barrier',type(op) is Sync and op.sync_kind=='barrier' and op.actor=='compute' and n.work.unit=='barrier_rounds' and n.work.per_invocation.value==1,'collective synchronization became scalar work or changed rounds')
        elif n.matrix:
            check(n.id+'_matrix',type(op) is Compute and isinstance(op.spec,GemmOpSpec) and op.engine=='tensor' and op.actor=='tensor','matrix must use official tensor Compute/GemmOpSpec')
            if isinstance(op,Compute) and isinstance(op.spec,GemmOpSpec):
                m=n.matrix;spec=op.spec
                check(n.id+'_matrix_shape',(spec.m,spec.n,spec.k)==(m.m,m.n,m.k) and spec.batch==1 and spec.op_id==n.id and spec.result_storage_dtype.name==buffers[n.buffer_writes[0]].storage_dtype,'matrix tile work changed')
                check(n.id+'_matrix_types',spec.compute_dtype.name==m.compute_dtype and spec.accumulation_dtype.name==m.accumulation_dtype and spec.a_storage_dtype.name==buffers[n.buffer_reads[0]].storage_dtype and spec.b_storage_dtype.name==buffers[n.buffer_reads[1]].storage_dtype,'matrix precision changed')
                check(n.id+'_matrix_uses',op.reads==tuple(sorted(set(n.buffer_reads))) and op.writes==n.buffer_writes,'matrix physical fragments/accumulator dependency changed')
        else:
            check(n.id+'_compute',type(op) is Compute and isinstance(op.spec,ElementwiseOpSpec) and op.engine in (None,'cuda') and op.actor=='compute','actual scalar execution engine/spec changed')
            if not isinstance(op,Compute) or not isinstance(op.spec,ElementwiseOpSpec):continue
            check(n.id+'_uses',op.reads==tuple(sorted(set(n.buffer_reads))) and op.writes==n.buffer_writes,'actual read/write dependency changed')
            if n.kind=='math':
                # Independently derive at-most-one first-hit assignment demand.
                divisor=1;key=parent.get(n.id);has_break=False
                while key:
                    owner=nodes[key]
                    if owner.kind=='if' and any(nodes[c].kind=='break' for c in owner.children):has_break=True
                    if has_break and owner.kind=='while':divisor=domains[owner.domain].extent.value;break
                    key=parent.get(key)
                if n.primitive_work:want=[(d.op_class,amount(n)*d.numerator/d.denominator,d.pricing_dtype,d.semantic_flops_per_op) for d in n.primitive_work]
                else:want=expected_scalar(n.expression,amount(n)/divisor)
                if n.primitive_work:check(n.id+'_native_primitive_mapping',dict(op.spec.attrs).get('primitive_work')==json.dumps(encode(n.primitive_work),sort_keys=True),'native work/type/source mapping differs')
                check(n.id+'_value',dict(op.spec.attrs).get('value_expression')==json.dumps(encode(n.expression),sort_keys=True) and dict(op.spec.attrs).get('destination_address')==json.dumps(encode(n.destination_address),sort_keys=True),'value expression/destination mapping changed')
            elif n.id in native_groups:
                want=[(d.op_class,amount(n)*d.numerator/d.denominator,d.pricing_dtype,d.semantic_flops_per_op) for d in n.primitive_work]
                check(n.id+'_native_group',dict(op.spec.attrs).get('native_group')==json.dumps(encode(native_groups[n.id]),sort_keys=True),'expanded value group identity/ownership changed')
                check(n.id+'_native_work',dict(op.spec.attrs).get('primitive_work')==json.dumps(encode(n.primitive_work),sort_keys=True),'actual native work provenance/type/normalization changed')
            elif n.kind=='sync':
                count=amount(n)*math.prod(domains[d].extent.value for d in n.sync.participants);want=[('proxy_exchange',count,'fp32',0.)]
                check(n.id+'_exchange',dict(op.spec.attrs).get('exchange')==json.dumps(encode(n.exchange),sort_keys=True),'lane routing mapping changed')
            else:
                if n.native_support.kind=='qualified_public_math_slice':
                    check(n.id+'_slice_rule',n.native_support.pricing_rule=='c500.public_math.native_lane/1' and bool(n.primitive_work),'qualified native slice registry missing')
                    want=[(d.op_class,amount(n)*d.numerator/d.denominator,d.pricing_dtype,d.semantic_flops_per_op)for d in n.primitive_work]
                    check(n.id+'_slice_work',dict(op.spec.attrs).get('primitive_work')==json.dumps(encode(n.primitive_work),sort_keys=True),'qualified native slice work/source/normalization changed')
                else:want=[('proxy_native_support',amount(n),'fp32',0.)]
                check(n.id+'_support',dict(op.spec.attrs).get('native_support')==json.dumps(encode(n.native_support),sort_keys=True),'native coverage/support mapping changed')
            actual=[(w.op_class,w.count,w.dtype.name,w.semantic_flops_per_op) for w in op.spec.operations]
            check(n.id+'_work_precision',actual==want and ([(w.engine.name,dict(w.attrs).get('issue_unit')) for w in op.spec.operations]==[(d.engine,'cuda_instruction' if d.engine=='cuda' else 'sfu_op') for d in n.primitive_work] if n.primitive_work else all(w.engine.name=='cuda' and w.issue_equivalent_flops_per_op==1. and dict(w.attrs).get('issue_unit')=='cuda_instruction' for w in op.spec.operations)),'actual class/precision/count/issue/semantic unit changed')
    # Check actual semantic spec views as well as work-items. Official scalar
    # active views intentionally normalize operands to the output shape; each
    # physical allocation shape is separately explicit in index_map.
    for ident,site in by.items():
        n=nodes.get(ident);op=site.op
        if n is None or not isinstance(op,Compute) or not isinstance(op.spec,ElementwiseOpSpec):continue
        spec=op.spec;target=(n.buffer_writes or n.buffer_reads)[0];b=buffers[target]
        shape=tuple(x.value for x in b.shape)
        result_matrix=next((x.matrix for x in ir.nodes if x.matrix and target in x.buffer_writes),None)
        if result_matrix:shape=(result_matrix.m,result_matrix.n)
        check(ident+'_spec_result',spec.op_id==ident and spec.result.name==target and spec.result.shape==shape and spec.result.storage_dtype.name==DTypeSpec(b.storage_dtype).name and spec.compute_dtype.name==DTypeSpec('fp32' if any(d.execution_dtype=='fp32' for d in n.primitive_work) else 'fp16' if any(d.execution_dtype=='fp16' for d in n.primitive_work) else b.storage_dtype).name and spec.accumulation_dtype.name=='fp32','actual scalar spec result identity/view/precision differs')
        rs=tuple(n.buffer_reads) or (target,)
        # Memory-only same-register copy uses exactly its source as operand.
        expected_names=rs
        check(ident+'_spec_operands',tuple(x.name for x in spec.operands)==expected_names and all(x.shape==shape and x.storage_dtype.name==DTypeSpec(buffers[x.name].storage_dtype).name for x in spec.operands if x.name in buffers),'actual scalar operand view/precision/binding changed')
        for operand in spec.operands:
            if operand.name not in buffers:check(ident+'_operand_unknown',False,'unknown actual spec operand');continue
            physical=tuple(x.value for x in buffers[operand.name].shape)
            mat=next((x.matrix for x in ir.nodes if x.matrix and operand.name in x.buffer_writes),None)
            if mat:physical=(mat.m,mat.n)
            check(ident+'_operand_layout',operand.access==('affine' if n.buffer_reads else 'identity') and (dict(operand.index_map).get('physical_shape')==physical if n.buffer_reads else not operand.index_map),'actual scalar physical-view normalization changed')
        check(ident+'_scalar_issue_unit',all(w.issue_equivalent_flops_per_op==1. and ((w.engine.name=='cuda' and dict(w.attrs).get('issue_unit')=='cuda_instruction') or (bool(n.primitive_work) and w.engine.name=='sfu' and dict(w.attrs).get('issue_unit')=='sfu_op')) for w in spec.operations),'actual instruction-equivalent unit/engine differs')
    declared,_groups=launch.allocations()
    used={bid for n in ir.nodes for bid in n.buffer_reads+n.buffer_writes if bid in buffers and buffers[bid].space!='global'}
    for bid in used:
        b=buffers[bid];want_shape=tuple(x.value for x in b.shape)
        matrix=next((n.matrix for n in ir.nodes if n.matrix and bid in n.buffer_writes),None)
        if matrix:want_shape=(matrix.m,matrix.n)
        actual=declared.get(bid)
        check(bid+'_allocation',actual is not None and actual.storage==SPACES[b.space] and actual.dtype==__import__('tilesight.modeling.ops.schema',fromlist=['DTypeSpec']).DTypeSpec(b.storage_dtype).name and actual.shape==want_shape,'actual on-chip allocation/type differs from explicit IR or logical matrix projection')
    source_smem=next((r.fact.value for r in ir.resources if r.name=='dynamic_shared_memory_bytes'),None)
    program_smem=launch.storage_bytes().get('smem',0.)
    shared_gaps=[b for b in ir.buffers if b.id=='shared_alignment_gap']
    if not shared_gaps:
        check('shared_footprint',source_smem is not None and program_smem==source_smem,
              'actual shared footprint/alias accounting differs from direct resource evidence')
    else:
        sizes={'fp16':2,'bf16':2,'fp32':4,'i32':4,'i64':8,'u8':1,'u64':8,'bool':1}
        gap=shared_gaps[0]
        gap_bytes=math.prod(v.value for v in gap.shape)*sizes.get(gap.storage_dtype,0)
        shared=[b for b in ir.buffers if b.space=='shared']
        direct=max((b.byte_offset.value+math.prod(v.value for v in b.shape)*sizes[b.storage_dtype]
                    for b in shared if b.byte_offset is not None),default=0)
        logical=sum(math.prod(v.value for v in b.shape)*sizes[b.storage_dtype]
                    for b in shared if b.id!=gap.id and b.alias_of is None)
        gap_refs={ref.sha256 for ref in gap.sources if ref.layer in {'tir','compile_input','llvm'}}
        projection=json.loads(dict(launch.metadata).get('resource_projection_json','[]'))
        expected_projection=[{"schema":"ts-c500.program-resource-projection/1",
            "rule_id":"m2.shared_layout_gap/1","source_resource":"dynamic_shared_memory_bytes",
            "direct_bytes":source_smem,"official_logical_bytes":logical,
            "reserved_layout_gap_bytes":gap_bytes,"ir_buffer":gap.id,
            "byte_offset":gap.byte_offset.value if gap.byte_offset else None,
            "source_hashes":sorted({ref.sha256 for ref in gap.sources}),
            "reason":"official KernelBuilder has no reserved shared-byte-gap field; retain the compiler-proven gap in IR and metadata without inventing executed work"}]
        intervals=sorted((b.byte_offset.value,b.byte_offset.value+math.prod(v.value for v in b.shape)*sizes[b.storage_dtype]) for b in shared if b.alias_of is None and b.byte_offset is not None)
        continuous=bool(intervals) and intervals[0][0]==0 and all(x[1]==y[0] for x,y in zip(intervals,intervals[1:])) and intervals[-1][1]==source_smem
        gap_ok=(len(shared_gaps)==1 and gap.space=='shared' and gap.byte_offset is not None and
                continuous and gap_bytes>0 and
                not any(gap.id in n.buffer_reads+n.buffer_writes for n in ir.nodes) and
                bool(gap_refs) and source_smem==direct and source_smem-logical==gap_bytes and
                program_smem==logical and projection==expected_projection)
        check('shared_footprint',gap_ok,
              'official logical shared bytes differ only by the exact source-hash-bound unused alignment gap, with a matching Program metadata receipt')
    # Independently recognize only source For regions whose entire numeric
    # leaf set is explicit noncharging math of one validated native group.
    # No memory/Sync/If/While/Break or other executable leaf may disappear.
    folded={}
    for candidate in ir.nodes:
        if candidate.kind!='for':continue
        todo=[candidate.id];owners=set();pure=True
        while todo:
            key=todo.pop();v=nodes[key]
            if key in included:owners.add(included[key]);continue
            if v.kind not in {'for','sequence'} or not v.children:pure=False;break
            todo.extend(v.children)
        if pure and len(owners)==1:folded[candidate.id]=next(iter(owners))
    for ident,owner in folded.items():
        site=by.get(owner);ps=[p for p in result.projections if p.ir_nodes==(ident,) and p.rule_id=='native.group_demands'];ms=[m for m in result.node_mapping if m.ir_nodes==(ident,)]
        check(ident+'_covered_loop_projection',site is not None and len(ps)==1 and ps[0].count_formula==domains[nodes[ident].domain].extent and ps[0].count_unit=='source serial iterations covered by native group' and set(ps[0].program_nodes)=={site.path} and len(ms)==1 and set(ms[0].program_paths)=={site.path},'fully covered numeric loop needs explicit trip/unit and actual single owner mapping; IR Loop/carry remain, official empty Loop is unsupported')
    loop_table={loop.loop_id:loop for loop in launch.loops()};want_loops={n.id:domains[n.domain].extent.value for n in ir.nodes if n.kind in {'for','while'} and n.id not in folded}
    check('loop_inventory',set(loop_table)==set(want_loops),'extra or missing serial loops')
    for ident,count in want_loops.items():check(ident+'_trips',ident in loop_table and loop_table[ident].trip_count==count,'serial trips changed')
    def leaves(ident):
        n=nodes[ident]
        if ident in included:return []
        if n.kind in EXEC:return [ident]
        return [leaf for c in n.children for leaf in leaves(c)]
    order=[leaf for root in stage.roots for leaf in leaves(root)]
    check('dependency_order',[s.op.op_id for s in sites]==order,'ordered reads/writes/barriers no longer preserve canonical dependencies')
    return ProgramAudit(AUDIT_VERSION,'failed' if errors else 'pass','program-independent/2',tuple(checks),tuple(errors),'actual official fields, domains, ordered dataflow and two-way unique charged site coverage; no metadata-only proof')
