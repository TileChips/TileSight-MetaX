"""IR-only lowering to readable official Builder source (M1 bounded domain).

No archive, frontend, family, case-number or operator-name dispatch.  The
export is explicit construction code, never a serialized Program interpreter.
"""
import hashlib
import json
import math
from dataclasses import replace
from .contracts import *
from ..execution_ir.schema import Unknown, encode, Expr
from ..execution_ir.validation import validate_ir

POLICY = "c500.m1.fixed/2"
POLICY_M2 = "c500.m2.fixed/1"
RULES = ("parallel.scalarize/1", "control.full_bound/1", "address.byte_flow/1",
         "value.scalar_proxy/1", "native.matrix_macro/1", "collective.exchange_proxy/1",
         "dependency.serial_order/1", "register.copy_as_identity/1", "native.support_proxy/1", "control.first_hit_rate/1")

RULES_M2 = RULES + ("native.value_demands/1", "control.reachable_envelope/1")
POLICY_GROUP = "c500.m2.fixed/2"
RULES_GROUP = RULES_M2 + ("native.group_demands/1", "m2.shared_layout_gap/1")

# These helpers are emitted as source and depend only on unchanged official TS.
HELPERS = r'''
from dataclasses import replace
import json
from tilesight import KernelBuilder
from tilesight.modeling.ops.schema import ElementwiseOpSpec, ScalarWorkSpec, TensorOperandSpec, TensorResultSpec, GemmOpSpec
from tilesight.modeling.program.contract import Load, Store, Sequence, Loop, Pipeline

def _scalar(kb, ident, reads, writes, shape, dtype, work, metadata, compute_dtype=None):
    # Spec operands describe a logical active view, not extra buffer traffic.
    target = (writes or reads)[0]
    operands = tuple(TensorOperandSpec(b.name, shape, b.dtype, access="affine",
                     index_map={"physical_shape": list(b.shape)}) for b in reads)
    operands = operands or (TensorOperandSpec(target.name, shape, target.dtype),)
    normalized = [item if len(item)==5 else (item[0],item[1],"cuda",item[2],item[3]) for item in work]
    spec = ElementwiseOpSpec(ident, operands, TensorResultSpec(target.name, shape, dtype),
        tuple(ScalarWorkSpec(cls, count, engine, dt, flops, 1.,
              attrs={"issue_unit": "cuda_instruction" if engine=="cuda" else "sfu_op", "policy": "c500.m1.fixed/2"})
              for cls, count, engine, dt, flops in normalized), compute_dtype=compute_dtype or dtype, attrs=metadata)
    return kb.compute(ident, spec, reads=reads, writes=writes)

def _move(kb, moves, ident, source, destination, source_space, destination_space, nbytes, metadata):
    # Public Builder records uses/dependencies; replace only the usage carrier
    # with the official Load/Store before contract validation or analysis.
    if source_space == destination_space == "register":
        from tilesight.modeling.ops.schema import DTypeSpec
        if source.dtype != destination.dtype: raise ValueError("same-space copy cannot hide conversion")
        return _scalar(kb, ident, (source,), (destination,), destination.shape, destination.dtype,
            (("identity", nbytes / DTypeSpec(source.dtype).storage_bytes, "fp32", 0.),), metadata)
    reads = () if source_space == "global" else (source,)
    writes = () if destination_space == "global" else (destination,)
    active = (writes or reads)[0]
    op = _scalar(kb, ident, reads, writes, active.shape, active.dtype,
                 (("identity", 1., "fp32", 0.),), metadata)
    cls = Load if source_space == "global" or destination_space == "register" else Store
    moves[op.op_id] = cls(op.op_id, source_space, destination_space, engine="ldst", bytes=nbytes,
        actor="compute", reads=tuple(b.name for b in reads), writes=tuple(b.name for b in writes), metadata=metadata)

def _finish(kb, moves):
    def normalize(node):
        if getattr(node, "op_id", None) in moves:
            return moves[node.op_id]
        if isinstance(node, Sequence):
            return replace(node, children=tuple(normalize(c) for c in node.children))
        if isinstance(node, Loop):
            return replace(node, body=normalize(node.body),
                           prologue=normalize(node.prologue), epilogue=normalize(node.epilogue))
        if isinstance(node, Pipeline):
            # No pipelined loops emitted in v1: serial ordering is explicit.
            raise ValueError("unexpected implicit Pipeline")
        return node
    p = kb.program()
    return replace(p, launches=tuple(replace(l, body=normalize(l.body)) for l in p.launches))
'''

def const(expr):
    if not isinstance(expr, Expr) or expr.op != "const" or type(expr.value) not in (int, float):
        raise ValueError("M1 requires statically proved scalar count")
    return expr.value

def projected_count(node, domains):
    if node.work is None: raise ValueError("executable node lacks work")
    result = const(node.work.per_invocation)
    # Serial domains are official Loop trip counts, counted exactly once.
    for did in node.work.domains:
        d = domains[did]
        if d.kind != "serial": result *= const(d.extent)
    if result <= 0: raise ValueError("nonpositive work unsupported")
    return result

def scalar_work(expr, count):
    # True FP arithmetic keeps its precision. All other instructions have a
    # documented positive FP32 capacity proxy, NOT a claimed FP32 semantics.
    if expr.op in {"symbol", "load"}: return [("identity", float(count), "fp32", 0.)]
    if expr.op in {"const", "negative_infinity", "positive_infinity", "nan"}: return [("identity", float(count), "fp32", 0.)]
    work=[]
    for a in expr.args:
        if a.op not in {"load", "symbol", "const"}: work += scalar_work(a,count)
    native = expr.op in {"add", "sub", "mul"} and expr.dtype in {"fp16","fp32"}
    cls = expr.op if native else "convert" if expr.op == "cast" else "proxy_"+expr.op
    work.append((cls,float(count),expr.dtype if native else "fp32",1. if native else 0.))
    return work

def source_for(ir, config):
    validate_ir(ir)
    if (config.cost_policy_version,tuple(config.projection_rules)) not in {(POLICY,RULES),(POLICY_M2,RULES_M2),(POLICY_GROUP,RULES_GROUP)}:
        raise ValueError("M1 requires explicit versioned projection/cost policy")
    if any(n.primitive_work for n in ir.nodes) and config.cost_policy_version not in {POLICY_M2,POLICY_GROUP}:raise ValueError("explicit M2 primitive value policy required")
    if ir.fixture_kind != "compiler_extraction" or not ir.native_functions or len(ir.stages)!=1:
        raise ValueError("M1 supported domain: one real compiled core launch")
    from ..execution_ir.native_groups import groups
    cost_groups,included=groups(ir)
    if cost_groups and config.cost_policy_version!=POLICY_GROUP:raise ValueError("native group requires explicit fixed/2 policy")
    stage=ir.stages[0]
    if stage.role != "core": raise ValueError("aux launch unsupported by M1")
    nodes={n.id:n for n in ir.nodes};domains={d.id:d for d in ir.domains};bufs={b.id:b for b in ir.buffers}
    # The official allocation contract exposes logical shared buffers but has
    # no field for reserved byte gaps in compiler pointer layouts. Preserve a
    # narrow, source-hash-bound projection receipt in Program metadata; never
    # fabricate a read/write or charge padding as executed work.
    shared_sizes={'fp16':2,'bf16':2,'fp32':4,'i32':4,'i64':8,'u8':1,'u64':8,'bool':1}
    shared_gap=[b for b in ir.buffers if b.id=='shared_alignment_gap']
    resource_projection=[]
    if shared_gap:
        if len(shared_gap)!=1 or shared_gap[0].space!='shared' or shared_gap[0].byte_offset is None:
            raise ValueError("unproved shared-layout gap declaration")
        gap=shared_gap[0]
        if any(gap.id in n.buffer_reads+n.buffer_writes for n in ir.nodes):
            raise ValueError("shared-layout gap cannot be an invented executed access")
        gap_bytes=math.prod(const(v) for v in gap.shape)*shared_sizes[gap.storage_dtype]
        shared=[b for b in ir.buffers if b.space=='shared']
        direct=max((const(b.byte_offset)+math.prod(const(v) for v in b.shape)*shared_sizes[b.storage_dtype]
                    for b in shared if b.byte_offset is not None),default=0)
        logical=sum(math.prod(const(v) for v in b.shape)*shared_sizes[b.storage_dtype]
                    for b in shared if b.id!=gap.id and b.alias_of is None)
        source=next((r.fact.value for r in ir.resources if r.name=='dynamic_shared_memory_bytes'),None)
        intervals=sorted((const(b.byte_offset),const(b.byte_offset)+math.prod(const(v) for v in b.shape)*shared_sizes[b.storage_dtype]) for b in shared if b.alias_of is None and b.byte_offset is not None)
        contiguous=bool(intervals) and intervals[0][0]==0 and all(x[1]==y[0] for x,y in zip(intervals,intervals[1:])) and intervals[-1][1]==source
        if source!=direct or source-logical!=gap_bytes or not contiguous or gap_bytes<=0:
            raise ValueError("shared-layout gap does not exactly reconcile source and official logical allocation sizes")
        resource_projection.append({"schema":"ts-c500.program-resource-projection/1",
            "rule_id":"m2.shared_layout_gap/1","source_resource":"dynamic_shared_memory_bytes",
            "direct_bytes":source,"official_logical_bytes":logical,"reserved_layout_gap_bytes":gap_bytes,
            "ir_buffer":gap.id,"byte_offset":const(gap.byte_offset),
            "source_hashes":tuple(sorted({r.sha256 for r in gap.sources})),
            "reason":"official KernelBuilder has no reserved shared-byte-gap field; retain the compiler-proven gap in IR and metadata without inventing executed work"})
    launch_metadata={"policy":config.cost_policy_version,"compiler_device_sha256":stage.device_sha256,
        "host_binding_sha256":stage.host_sha256,
        "resource_scope":"logical allocation approximation; direct resources kept in IR"}
    if resource_projection:
        launch_metadata["resource_projection_json"]=json.dumps(resource_projection,sort_keys=True,separators=(',',':'))
    lines=[HELPERS.replace(POLICY,config.cost_policy_version), "ORIGINAL_PARAMETERS = "+repr({
        "grid":tuple(f.value for f in stage.grid),"block":tuple(f.value for f in stage.block),
        "buffers":tuple((b.id,tuple(const(x) for x in b.shape),b.storage_dtype) for b in ir.buffers if b.space=="global")}),
        "\ndef _build():", "    kb = KernelBuilder("+repr(stage.symbol)+", grid="+repr(dict(zip(('bx','by','bz'),(f.value for f in stage.grid))))+", threads="+str(math.prod(f.value for f in stage.block))+", residency='auto', metadata="+repr(launch_metadata)+")", "    moves = {}"]
    shapes={b.id:tuple(const(x) for x in b.shape) for b in ir.buffers}
    for n in ir.nodes:
        if n.matrix:
            # Official GEMM uses a logical CTA accumulator; its storage does
            # not pretend to be the actual per-thread register allocation.
            shapes[n.buffer_writes[0]]=(n.matrix.m,n.matrix.n)
    variables={b.id:"b"+str(i) for i,b in enumerate(ir.buffers)}
    for b in ir.buffers:
        method="tensor" if b.space=="global" else "shared" if b.space=="shared" else "fragment"
        lines.append("    "+variables[b.id]+" = kb."+method+"("+repr(b.id)+", "+repr(shapes[b.id])+", "+repr(b.storage_dtype)+")")
    # Group connected shared views once.  A compiler may expose several
    # disjoint-lifetime views at the same byte offset (for example staging and
    # two collective workspaces); KernelBuilder rejects putting the same root
    # into multiple storage groups.
    def shared_alias_root(ident):
        seen=set();current=ident
        while current in bufs and bufs[current].alias_of:
            if current in seen:raise ValueError("shared alias cycle")
            seen.add(current);current=bufs[current].alias_of
        return current
    shared_aliases={}
    for b in ir.buffers:
        if b.alias_of and b.space=="shared":
            shared_aliases.setdefault(shared_alias_root(b.id),[]).append(b.id)
    for root, aliases in shared_aliases.items():
        members=sorted({root,*aliases})
        if len(members)<2:raise ValueError("shared alias group has no backing/view pair")
        group_name=("alias_"+aliases[0]) if len(members)==2 else ("alias_group_"+root)
        lines.append("    kb.alias("+repr(group_name)+", ["+", ".join(variables[x] for x in members)+"], slots=1)")
    mappings=[];projections=[]
    def output(text,depth): lines.append("    "*depth+text)
    def projection(n,rule,path,assumption,loss,unit):
        projections.append(Projection(rule,"1",(n.id,),(path,),
            ("typed real IR validated", "one explicit M1 original configuration"),assumption,tuple(loss),
            n.work.per_invocation if n.work else Unknown("structural node","see child mappings"),unit,n.sources,(n.id,)))
    parents={child:n.id for n in ir.nodes for child in n.children}
    def first_hit_divisor(n):
        key=parents.get(n.id);conditional=False
        while key:
            owner=nodes[key]
            if owner.kind=='if' and any(nodes[c].kind=='break' for c in owner.children):conditional=True
            if conditional and owner.kind=='while':return const(domains[owner.domain].extent)
            key=parents.get(key)
        return 1
    def numeric_group_loop(ident):
        # An official Loop cannot have an empty body. This is narrowly limited
        # to fixed source loops containing only explicitly included value math
        # from ONE validated native group; reads/sync/control paths cannot fold.
        n=nodes[ident]
        if n.kind!='for':return None
        def leaves(key):
            v=nodes[key]
            if key in included:return {included[key]}
            if v.kind not in {'sequence','for'} or not v.children:return None
            values=[leaves(k) for k in v.children]
            if any(x is None for x in values):return None
            return set().union(*values)
        values=leaves(ident)
        return next(iter(values)) if values and len(values)==1 else None
    def emit(ident,depth):
        n=nodes[ident];path=n.id
        mappings.append(ProgramNodeMapping((n.id,),(path,),"explicit official lowering",config.cost_policy_version))
        if n.id in included:
            projection(n,"native.group_demands",path,"expanded true math retained in IR; cost owned once by "+included[n.id],("official Program does not numerically interpret expanded state updates",),"included native group")
            return
        if n.kind in {"sequence","parallel","vector","if","phi","break"}:
            if n.kind in {"parallel","vector"}:
                projection(n,"parallel.scalarize",path,"aggregate logical participating lane work; serial domains excluded",("lane timing and native vector issue packing",),"scalar or bytes per serial invocation")
            if n.kind=="if":
                projection(n,"control.full_bound",path,"thread leader activity is encoded by child work; first-hit assignment amortized once over full-bound search",("runtime branch outcome and early exit","path is conservative work assumption, not measured input behavior"),"declared active evaluations")
            if n.kind in {"phi","break"}:
                projection(n,"dependency.serial_order",path,"serial order is a stronger event constraint; value/control remain in IR",("official Program has no value phi or Break",),"structural relation")
            for child in n.children:emit(child,depth)
        elif n.kind in {"for","while"}:
            trips=int(const(domains[n.domain].extent))
            if n.kind=="while":
                qualified=any(node_table.native_support and node_table.native_support.kind=='qualified_public_math_slice' for child in n.children for node_table in (next(v for v in ir.nodes if v.id==child),))
                if qualified:projection(n,"control.full_bound",path,"registered finite-input helper work-path bound "+str(trips)+"; true native header/phi/carry remain in IR",("actual helper invocation/trip count unknown","finite-input work-path policy, not universal dynamic trips or hardware timing"),"serial helper iterations")
                else:projection(n,"control.full_bound",path,"execute full compiler-proven finite search bound "+str(trips), ("actual first-hit iteration unknown","Break is not represented by official Loop"),"serial iterations")
            folded_owner=numeric_group_loop(n.id)
            if folded_owner:
                projection(n,"native.group_demands",path,"pure numeric source Loop retained in IR; all work owned once by "+folded_owner,("official nonempty Loop cannot represent a fully noncharging numeric body","known native phase cost emitted at group boundary, not replayed by source trips"),"source serial iterations covered by native group")
                projections[-1]=replace(projections[-1],count_formula=domains[n.domain].extent)
                for child in n.children:emit(child,depth)
                return
            output("with kb.loop("+repr(n.id)+", "+str(trips)+"):",depth)
            if not n.children:raise ValueError("empty loop")
            for child in n.children:emit(child,depth+1)
        elif n.kind in {"read","write"}:
            if not n.destination_address:raise ValueError("move lacks destination")
            src,dst=n.address.buffer,n.destination_address.buffer
            spaces={"private":"register","fragment":"register","shared":"smem","global":"global"}
            metadata={"ir_node":n.id,"source_buffer":src,"destination_buffer":dst,
                "source_address":json.dumps(encode(n.address),sort_keys=True),"destination_address":json.dumps(encode(n.destination_address),sort_keys=True),
                "projection":"issued logical bytes; no physical cacheline/bank proof"}
            output("_move(kb, moves, "+repr(n.id)+", "+variables[src]+", "+variables[dst]+", "+repr(spaces[bufs[src].space])+", "+repr(spaces[bufs[dst].space])+", "+repr(float(projected_count(n,domains)))+", "+repr(metadata)+")",depth)
            projection(n,"address.byte_flow",path,"logical issued-byte traffic; all global bytes assumed cold misses",("exact physical transaction amplification/cache reuse","native swizzle and address instruction schedule"),"bytes")
        elif n.kind=="sync" and n.sync.kind=="barrier":
            output("kb.sync("+repr(n.id)+", kind='barrier')",depth)
        elif n.kind=="sync":
            if not n.buffer_writes:raise ValueError("exchange needs dataflow")
            count=projected_count(n,domains)*math.prod(const(domains[d].extent) for d in n.sync.participants)
            active=variables[n.buffer_writes[0]]
            rs="("+", ".join(variables[x] for x in n.buffer_reads)+("," if n.buffer_reads else "")+")"
            output("_scalar(kb, "+repr(n.id)+", "+rs+", ("+active+",), "+repr(shapes[n.buffer_writes[0]])+", 'fp32', "+repr((("proxy_exchange",float(count),"fp32",0.),))+", "+repr({"ir_node":n.id,"actual_intrinsic":n.sources[0].locator,"exchange":json.dumps(encode(n.exchange),sort_keys=True)})+")",depth)
            projection(n,"collective.exchange_proxy",path,"nominal participant instruction count priced using independent FP32 scalar capacity",("mask-dependent active lanes","native shuffle service curve unavailable"),"nominal lane exchange instructions")
        elif n.matrix:
            a,b=n.buffer_reads[:2];out=n.buffer_writes[0];mat=n.matrix
            spec="GemmOpSpec(op_id="+repr(n.id)+", m="+str(mat.m)+", n="+str(mat.n)+", k="+str(mat.k)+", a_storage_dtype="+repr(bufs[a].storage_dtype)+", b_storage_dtype="+repr(bufs[b].storage_dtype)+", result_storage_dtype='fp32', compute_dtype="+repr(mat.compute_dtype)+", accumulation_dtype="+repr(mat.accumulation_dtype)+")"
            rs="("+", ".join(variables[x] for x in n.buffer_reads)+",)"
            output("kb.compute("+repr(n.id)+", "+spec+", reads="+rs+", writes=("+variables[out]+",), engine='tensor', actor='tensor')",depth)
            projection(n,"native.matrix_macro",path,"dense supported MMA contraction; logical CTA accumulator",("native lane layout and individual MMA schedule","all source shared operand reads are explicit Load nodes; official GemmOpSpec binds tensor compute only"),"semantic FLOPs")
        elif n.native_support:
            rs="("+", ".join(variables[x] for x in n.buffer_reads)+("," if n.buffer_reads else "")+")"
            ws="("+", ".join(variables[x] for x in n.buffer_writes)+("," if n.buffer_writes else "")+")"
            target=(n.buffer_writes or n.buffer_reads)[0]
            metadata={"ir_node":n.id,"native_support":json.dumps(encode(n.native_support),sort_keys=True),"unit":"nominal LLVM support instruction equivalent, not final ISA"}
            if n.native_support.kind=='qualified_public_math_slice':
                if n.native_support.pricing_rule!='c500.public_math.native_lane/1' or not n.primitive_work:raise ValueError('qualified native slice contract missing')
                work=tuple((d.op_class,float(projected_count(n,domains)*d.numerator/d.denominator),d.engine,d.pricing_dtype,d.semantic_flops_per_op) for d in n.primitive_work)
                metadata['primitive_work']=json.dumps(encode(n.primitive_work),sort_keys=True)
                output("_scalar(kb, "+repr(n.id)+", "+rs+", "+ws+", "+repr(shapes[target])+", "+repr(bufs[target].storage_dtype)+", "+repr(work)+", "+repr(metadata)+", compute_dtype='fp32')",depth)
            else:
                if n.primitive_work:raise ValueError('native support primitive work requires qualified slice contract')
                output("_scalar(kb, "+repr(n.id)+", "+rs+", "+ws+", "+repr(shapes[target])+", "+repr(bufs[target].storage_dtype)+", "+repr((("proxy_native_support",float(projected_count(n,domains)),"fp32",0.),))+", "+repr(metadata)+")",depth)
            if n.native_support.kind=='qualified_public_math_slice':projection(n,"native.value_demands",path,"qualified native value slice: unique typed scalar/SFU instruction equivalents per serial invocation",("phase/lane grouping is an explicit projection","full native CFG/SSA and true predicates retained; no numeric interpretation by official Program"),"native lane equivalents; While owns serial multiplier")
            else:projection(n,"native.support_proxy",path,"independent positive FP32 capacity proxy for explicit native codec/lane-id support",("per-lane save/set/cast/restore interleaving grouped within output conversion phase","not physical instruction latency or final ISA schedule"),"native instruction equivalents")
        elif n.id in cost_groups:
            rs="("+", ".join(variables[x] for x in n.buffer_reads)+("," if n.buffer_reads else "")+")"
            ws="("+", ".join(variables[x] for x in n.buffer_writes)+("," if n.buffer_writes else "")+")"
            target=(n.buffer_writes or n.buffer_reads)[0]
            work=tuple((d.op_class,float(projected_count(n,domains)*d.numerator/d.denominator),d.engine,d.pricing_dtype,d.semantic_flops_per_op) for d in n.primitive_work)
            metadata={"ir_node":n.id,"native_group":json.dumps(encode(cost_groups[n.id]),sort_keys=True),"primitive_work":json.dumps(encode(n.primitive_work),sort_keys=True),"unit":"native scalar/SFU lane equivalents"}
            compute_dtype='fp32' if any(d.execution_dtype=='fp32' for d in n.primitive_work) else 'fp16' if any(d.execution_dtype=='fp16' for d in n.primitive_work) else bufs[target].storage_dtype
            output("_scalar(kb, "+repr(n.id)+", "+rs+", "+ws+", "+repr(shapes[target])+", "+repr(bufs[target].storage_dtype)+", "+repr(work)+", "+repr(metadata)+", compute_dtype="+repr(compute_dtype)+")",depth)
            projection(n,"native.group_demands",path,"native work uniquely charged; expanded state math is noncharging; normalized work per declared serial invocation",("native instruction phase schedule grouped at end of source value phase","official event ordering does not interpret numeric carry values"),"native scalar/SFU lane equivalents")
        elif n.kind=="math":
            rs=[variables[x] for x in n.buffer_reads if bufs[x].space!="global"];ws=[variables[x] for x in n.buffer_writes if bufs[x].space!="global"]
            if not rs and not ws:raise ValueError("math has no on-chip value")
            out=(n.buffer_writes or n.buffer_reads)[0];divisor=first_hit_divisor(n)
            if n.primitive_work:
                work=[(d.op_class,float(projected_count(n,domains)*d.numerator/d.denominator),d.engine,d.pricing_dtype,d.semantic_flops_per_op) for d in n.primitive_work]
                projection(n,"native.value_demands",path,"uniquely owned native lane-equivalent work normalized for CSE/vector width; no second source-expression count",("not final ISA/physical address issue schedule","mixed native math precision is explicit per work item"),"native scalar/SFU lane equivalents")
                if any(isinstance(d.actual_count,Unknown) for d in n.primitive_work):projection(n,"control.reachable_envelope",path,"union of reachable loop-free native paths; actual branch activity unknown",("not one concrete original-input path","not a wall-clock upper bound"),"nominal native work envelope")
            else:work=scalar_work(n.expression,projected_count(n,domains)/divisor)
            if divisor!=1:projection(n,"control.first_hit_rate",path,"one first-hit assignment per full search, amortized at rate 1/"+str(divisor), ("assignment position and absent-hit path unknown","fractional demand is throughput accounting, not numerical value execution"),"scalar assignments per full-bound iteration")
            metadata={"ir_node":n.id,"value_expression":json.dumps(encode(n.expression),sort_keys=True),"pricing":"native add/mul precision; otherwise FP32 capacity proxy","true_math_type":n.expression.dtype,"destination_address":json.dumps(encode(n.destination_address),sort_keys=True)}
            if n.primitive_work:metadata['primitive_work']=json.dumps(encode(n.primitive_work),sort_keys=True)
            compute_dtype='fp32' if any(d.execution_dtype=='fp32' for d in n.primitive_work) else 'fp16' if any(d.execution_dtype=='fp16' for d in n.primitive_work) else bufs[out].storage_dtype
            output("_scalar(kb, "+repr(n.id)+", "+("("+", ".join(rs)+("," if rs else "")+")")+", "+("("+", ".join(ws)+("," if ws else "")+")")+", "+repr(shapes[out])+", "+repr(bufs[out].storage_dtype)+", "+repr(tuple(work))+", "+repr(metadata)+(", compute_dtype="+repr(compute_dtype) if n.primitive_work else "")+")",depth)
            if not n.primitive_work:projection(n,"value.scalar_proxy",path,"positive instruction throughput proxy; true expression retained as metadata and IR",("not a numerical interpreter","native support charged by separately audited support nodes; physical address issue schedule remains approximate"),"scalar instruction equivalents")
        else:raise ValueError("unsupported IR node kind "+n.kind)
    for root in stage.roots:emit(root,1)
    lines += ["    return _finish(kb, moves)", "\ndef build_program():", "    return _build()", "\ndef build_variant(**parameters):", "    unknown = set(parameters) - set(ORIGINAL_PARAMETERS)", "    if unknown or any(value != ORIGINAL_PARAMETERS[key] for key, value in parameters.items()):", "        raise ValueError('outside original-only validated parameter domain')", "    return _build()", ""]
    return "\n".join(lines),tuple(mappings),tuple(projections)


def lower(ir,config):
    source,mapping,projections=source_for(ir,config)
    namespace={"__name__":"generated_compiled_program"}
    # This is newly generated reviewed construction code, never archived input.
    exec(compile(source,"<M1 generated official Builder>","exec"),namespace)
    p=namespace['build_program']()
    from tilesight import program_to_snapshot, program_from_snapshot
    snapshot=program_to_snapshot(p)
    if program_to_snapshot(program_from_snapshot(snapshot))!=snapshot:raise ValueError("official roundtrip mismatch")
    sites={site.op.op_id:site.path for site in p.op_sites()}
    from ..execution_ir.native_groups import groups
    cost_groups,included=groups(ir)
    node_table={node.id:node for node in ir.nodes}
    def actual_paths(ident,seen=()):
        if ident in seen:return ()
        seen=seen+(ident,)
        if ident in included:return (sites[included[ident]],)
        if ident in sites:return (sites[ident],)
        children=tuple(path for child in node_table[ident].children for path in actual_paths(child,seen))
        if children:return children
        # Value phi and Break have no official node. Their approximation is
        # the enclosing serial region, represented by its actual op sites.
        owner=next((node.id for node in ir.nodes if ident in node.children),None)
        if owner:
            siblings=tuple(path for child in node_table[owner].children if child!=ident for path in actual_paths(child,seen))
            if siblings:return siblings
        return tuple(sites.values())
    mapping=tuple(replace(m,program_paths=actual_paths(m.ir_nodes[0])) for m in mapping)
    projections=tuple(replace(pr,program_nodes=actual_paths(pr.ir_nodes[0])) for pr in projections)
    result=BuildResult(BUILDER_VERSION,"built",p,mapping,projections,(),(),source)
    # Reproducible export is recomputed from IR by caller rather than a hidden
    # serialized Program.  API attaches this explicitly versioned extra record.
    return result,source
