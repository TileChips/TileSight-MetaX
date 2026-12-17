"""Basic contract validation; PASS does not certify evidence completeness."""
import math
import re
from dataclasses import fields, is_dataclass
from typing import get_type_hints
from .schema import *
from .schema import _matches

IR_VALIDATION_REVISION = "ts-c500.ir-validation/1.2"

class IRValidationError(ValueError):
    pass

_DTYPES = {"bool", "i8", "i16", "i32", "i64", "u8", "u16", "u32", "u64", "fp16", "bf16", "fp32", "fp64", "ptr"}
_ORIGINS = {"direct_record", "configuration", "static_parse", "proved", "assumption", "unknown", "conflict"}

def validate_ir(ir):
    errors = []
    def fail(path, msg): errors.append(path + ": " + msg)
    def typed(x, path):
        if is_dataclass(x):
            for k, t in get_type_hints(type(x)).items():
                if not _matches(getattr(x, k), t): fail(path + "." + k, "invalid typed value")
            for f in fields(x): typed(getattr(x, f.name), path + "." + f.name)
        elif isinstance(x, tuple):
            for i, v in enumerate(x): typed(v, path + "[%d]" % i)
        elif isinstance(x, float) and not math.isfinite(x): fail(path, "non-finite")
        if isinstance(x, Unknown) and (not x.reason.strip() or not x.impact.strip()): fail(path, "unknown needs reason and impact")
        if isinstance(x, SourceRef):
            if not re.fullmatch(r"[0-9a-f]{64}", x.sha256): fail(path, "invalid source sha256")
            if not all((x.artifact_id, x.locator, x.compile_instance)): fail(path, "missing source identity")
            if x.origin not in _ORIGINS: fail(path, "invalid source origin")
        if isinstance(x, Fact):
            if x.origin not in _ORIGINS: fail(path, "invalid fact origin")
            if x.origin == "unknown" and not isinstance(x.value, Unknown): fail(path, "unknown must not be numeric/default")
            if isinstance(x.value, Unknown) and x.origin != "unknown": fail(path, "unknown mislabeled as known")
            if x.origin in {"proved", "assumption", "conflict"} and not x.derivation: fail(path, "needs derivation/assumption/conflict description")
            if x.origin not in {"unknown", "assumption"} and not x.sources: fail(path, "known fact needs evidence")
    typed(ir, "ir")
    if errors: raise IRValidationError("\n".join(errors))
    if ir.schema not in SUPPORTED_VERSIONS: fail("schema", "unsupported version")
    if ir.fixture_kind not in {"compiler_extraction", "manual_contract_fixture"}: fail("fixture_kind", "invalid nature")
    tables = {}
    for label in ("scopes", "symbols", "buffers", "domains", "nodes", "dependencies", "stages", "alignments", "coverage"):
        seq = getattr(ir, label); table = {x.id: x for x in seq}; tables[label] = table
        if len(table) != len(seq): fail(label, "duplicate IDs")
    scopes, syms, bufs, doms, nodes = [tables[x] for x in ("scopes", "symbols", "buffers", "domains", "nodes")]
    def visible(def_scope, use_scope):
        seen = set()
        while use_scope in scopes and use_scope not in seen:
            if use_scope == def_scope: return True
            seen.add(use_scope); use_scope = scopes[use_scope].parent
        return False
    for s in ir.scopes:
        if s.parent is not None and s.parent not in scopes: fail(s.id, "missing parent scope")
        p = s.parent; seen = {s.id}
        while p in scopes:
            if p in seen: fail(s.id, "scope cycle"); break
            seen.add(p); p = scopes[p].parent
    if sum(s.parent is None for s in ir.scopes) != 1: fail("scopes", "requires one root")
    for s in ir.symbols:
        if s.dtype not in _DTYPES or s.scope not in scopes: fail(s.id, "unknown dtype/scope")
    def expr(e, scope, path):
        if e is None: return
        if e.dtype not in _DTYPES: fail(path, "unknown expression dtype")
        for a in e.args: expr(a, scope, path + ".arg")
        arity = {"const": 0, "symbol": 0, "add": 2, "sub": 2, "mul": 2, "div": 2, "floordiv": 2, "mod": 2, "ceil_div": 2,
                 "lt": 2, "le": 2, "eq": 2, "ne": 2, "gt": 2, "ge": 2, "and": 2, "or": 2, "not": 1, "cast": 1, "select": 3, "load": None,
                 "isnan": 1, "max": 2, "min": 2, "bit_and": 2, "bit_or": 2, "bit_xor": 2, "shift_right": 2, "shift_left": 2, "reduce_max": 1, "gemm": 0, "phi": 2, "negative_infinity": 0, "positive_infinity": 0, "nan": 0,
                 "neg":1,"abs":1,"exp":1,"exp2":1,"log":1,"log2":1,"sqrt":1,"rsqrt":1,"tanh":1,"sin":1,"cos":1,"erf":1,"floor":1,"ceil":1,"round":1,"nearbyint":1,"trunc":1,"copysign":2,"fmod":2,"pow":2,"bit_not":1}
        if e.op not in arity: fail(path, "unsupported expression operator"); return
        if arity[e.op] is not None and len(e.args) != arity[e.op]: fail(path, "expression arity"); return
        if e.op != "const" and e.value is not None: fail(path, "non-constant has literal")
        if e.op != "symbol" and e.symbol is not None: fail(path, "non-symbol has symbol binding")
        if e.op != "load" and e.buffer is not None: fail(path, "non-load has buffer binding")
        if e.op == "const":
            if e.dtype == "bool" and type(e.value) is not bool: fail(path, "bool literal required")
            elif e.dtype.startswith(("i", "u")) and type(e.value) is not int: fail(path, "integer literal required")
            elif e.value is None: fail(path, "constant missing value")
        elif e.op == "symbol":
            s = syms.get(e.symbol)
            if s is None or s.dtype != e.dtype: fail(path, "missing/mistyped symbol")
            elif not visible(s.scope, scope): fail(path, "symbol out of scope")
        elif e.op == "load":
            b = bufs.get(e.buffer)
            if b is None or b.storage_dtype != e.dtype: fail(path, "load buffer/type mismatch")
            elif not visible(b.scope, scope) or len(e.args) != len(b.shape): fail(path, "load rank/scope mismatch")
            if any(not a.dtype.startswith(("i", "u")) for a in e.args): fail(path, "index must be integer")
        elif e.op in {"lt", "le", "eq", "ne", "gt", "ge"}:
            if e.dtype != "bool" or e.args[0].dtype != e.args[1].dtype: fail(path, "comparison type mismatch")
        elif e.op in {"and", "or", "not"}:
            if e.dtype != "bool" or any(a.dtype != "bool" for a in e.args): fail(path, "logical type mismatch")
        elif e.op == "select":
            if e.args[0].dtype != "bool" or any(a.dtype != e.dtype for a in e.args[1:]): fail(path, "select type mismatch")
        elif e.op == "isnan":
            if e.dtype != "bool" or e.args[0].dtype not in {"fp16","bf16","fp32","fp64"}: fail(path,"isnan type mismatch")
        elif e.op == "gemm": pass
        elif e.op not in {"cast"}:
            if any(a.dtype != e.dtype for a in e.args): fail(path, "arithmetic needs explicit cast")
            if e.op in {"floordiv", "mod", "ceil_div"} and not e.dtype.startswith(("i", "u")): fail(path, "integer operation type")
        if e.op in {"div", "floordiv", "mod", "ceil_div"} and e.args[1].op == "const" and e.args[1].value == 0: fail(path, "division by zero")
    for b in ir.buffers:
        if b.scope not in scopes or b.storage_dtype not in _DTYPES: fail(b.id, "buffer dtype/scope")
        if b.space not in {"global", "shared", "private", "fragment", "workspace", "constant"}: fail(b.id, "buffer space")
        if not b.shape or len(b.shape) != len(b.strides): fail(b.id, "buffer shape/stride rank")
        for e in b.shape + b.strides:
            expr(e, b.scope, b.id)
            if not e.dtype.startswith(("i", "u")): fail(b.id, "shape/stride must be integer")
        if any(e.op == "const" and e.value <= 0 for e in b.shape): fail(b.id, "non-positive allocation")
        if b.alias_of:
            if b.alias_of not in bufs or b.byte_offset is None: fail(b.id, "alias target/offset missing")
            else:
                if bufs[b.alias_of].space != b.space: fail(b.id, "cross-space alias")
                seen = {b.id}; t = b.alias_of
                while t in bufs:
                    if t in seen: fail(b.id, "alias cycle"); break
                    seen.add(t); t = bufs[t].alias_of
        expr(b.byte_offset, b.scope, b.id + ".offset")
    for d in ir.domains:
        if d.kind not in {"serial", "threads", "parallel_group", "vector"}: fail(d.id, "invalid domain kind")
        s = syms.get(d.iterator)
        if s is None or s.scope != d.scope or not s.dtype.startswith(("i", "u")): fail(d.id, "domain iterator binding")
        if not d.participation or not d.dimension: fail(d.id, "missing participation/dimension")
        if isinstance(d.extent, Expr):
            expr(d.extent, d.scope, d.id)
            if not d.extent.dtype.startswith(("i", "u")) or d.extent.op == "const" and d.extent.value < 0: fail(d.id, "invalid extent")
        expr(d.active, d.scope, d.id + ".active")
        if d.active and d.active.dtype != "bool": fail(d.id, "active predicate not bool")
    owner = {}; output_defs = {}
    for n in ir.nodes:
        if n.scope not in scopes: fail(n.id, "node scope missing")
        if n.kind not in {"sequence", "for", "parallel", "vector", "if", "while", "break", "read", "write", "math", "phi", "sync", "macro"}: fail(n.id, "invalid node kind")
        if not n.sources: fail(n.id, "node source required")
        for child in n.children:
            if child not in nodes: fail(n.id, "missing child")
            elif not visible(n.scope, nodes[child].scope): fail(n.id, "child scope escapes parent")
            if child in owner: fail(child, "multiple structural owners")
            owner[child] = n.id
        if n.domain:
            if n.domain not in doms: fail(n.id, "missing domain")
            elif not visible(doms[n.domain].scope, n.scope): fail(n.id, "domain out of scope")
        if n.kind in {"for", "parallel", "vector"}:
            want = {"for": "serial", "parallel": "threads", "vector": "vector"}[n.kind]
            if n.domain not in doms or (doms[n.domain].kind != want and not(n.kind == "parallel" and doms[n.domain].kind == "parallel_group")): fail(n.id, "serial/parallel/vector domain confusion")
        if n.kind in {"if", "while"} and (n.condition is None or n.condition.dtype != "bool"): fail(n.id, "control condition required")
        expr(n.condition, n.scope, n.id + ".condition"); expr(n.expression, n.scope, n.id + ".expression")
        for sid in n.inputs + n.outputs:
            if sid not in syms or not visible(syms[sid].scope, n.scope): fail(n.id, "SSA reference out of scope/missing")
        for sid in n.outputs:
            if sid in output_defs: fail(n.id, "SSA multiple definitions; use phi versions")
            output_defs[sid] = n.id
        for bid in n.buffer_reads + n.buffer_writes:
            if bid not in bufs or not visible(bufs[bid].scope,n.scope): fail(n.id,"buffer dataflow missing/out of scope")
        if n.exchange:
            ex=n.exchange
            if n.kind!='sync' or n.sync is None or n.sync.kind!='shuffle' or ex.kind not in {'bpermute','dpp'}: fail(n.id,'invalid typed exchange')
            if ex.source_buffer not in bufs or ex.old_buffer not in bufs or ex.group_width<=0: fail(n.id,'exchange source/group missing')
            expr(ex.lane_index,n.scope,n.id+'.lane_index')
        seen_work=set()
        for primitive in n.primitive_work:
            if primitive.id in seen_work:fail(n.id,'duplicate primitive work ID')
            seen_work.add(primitive.id)
            if primitive.numerator<=0 or primitive.denominator<=0 or primitive.engine not in {'cuda','sfu','tensor'}:fail(n.id,'invalid primitive count/engine')
            if primitive.execution_dtype not in _DTYPES or primitive.pricing_dtype not in _DTYPES or not primitive.source_instructions:fail(n.id,'primitive type/source missing')
            if primitive.unit not in {'scalar_instruction_equivalent','sfu_instruction_equivalent','semantic_flops'} or not primitive.coverage or not primitive.path_policy:fail(n.id,'primitive units/coverage/path absent')
            expr(primitive.actual_count if isinstance(primitive.actual_count,Expr) else None,n.scope,n.id+'.primitive_actual_count')
        if n.native_support:
            native=n.native_support
            if n.kind!='macro' or not native.instruction_ids or len(set(native.instruction_ids))!=len(native.instruction_ids) or native.nominal_work<=0: fail(n.id,'invalid native support coverage')
            if not native.count_basis or not native.pricing_rule or not native.side_effects: fail(n.id,'native support scope/projection missing')
        if n.matrix and (n.kind != "macro" or min(n.matrix.m,n.matrix.n,n.matrix.k)<=0): fail(n.id,"invalid matrix macro")
        for a in (n.address, n.destination_address):
            if a is None: continue
            b = bufs.get(a.buffer)
            if b is None or a.space != b.space: fail(n.id, "address buffer/space mismatch")
            elif not visible(b.scope, n.scope) or len(a.indices) != len(b.shape): fail(n.id, "address rank/scope")
            for e in a.indices + (a.byte_offset,):
                expr(e, n.scope, n.id + ".address")
                if not e.dtype.startswith(("i", "u")): fail(n.id, "non-integer address")
            expr(a.mask, n.scope, n.id + ".mask")
            if a.mask.dtype != "bool": fail(n.id, "mask not bool")
        if n.kind in {"read", "write"} and n.address is None: fail(n.id, "memory node missing address")
        if n.work:
            w = n.work
            if w.source_sites < 0 or w.unit not in {"scalar_evaluations", "bytes", "barrier_rounds", "exchange_rounds", "semantic_flops", "mma_instructions"}: fail(n.id, "invalid count/unit")
            if len(w.domains) != len(set(w.domains)) or set(w.domains) & set(w.incorporated_domains): fail(n.id, "domain counted twice")
            if len(w.incorporated_domains) != len(set(w.incorporated_domains)): fail(n.id, "incorporated domain repeated")
            dimensions = set()
            for did in w.domains + w.incorporated_domains:
                d = doms.get(did)
                if d is None or not visible(d.scope, n.scope): fail(n.id, "count domain missing/out of scope")
                elif d.dimension in dimensions: fail(n.id, "same physical dimension counted twice")
                else: dimensions.add(d.dimension)
            for e in (w.per_invocation, w.actual_executions, w.billed_amount):
                if isinstance(e, Expr):
                    expr(e, n.scope, n.id + ".work")
                    if e.dtype == "bool" or e.dtype == "ptr": fail(n.id, "count must be numeric")
                    if e.op == "const" and e.value < 0: fail(n.id, "negative count")
            if not isinstance(w.billed_amount, Unknown) and (isinstance(w.conversion_rule, Unknown) or not w.billing_unit): fail(n.id, "billing requires explicit rule and unit")
        if n.kind == "sync":
            if n.sync is None: fail(n.id, "sync spec missing")
            else:
                if n.sync.kind not in {"barrier", "shuffle", "fence", "wait", "arrive", "exchange"}: fail(n.id, "sync kind")
                if any(x not in doms for x in n.sync.participants): fail(n.id, "sync participation missing")
                if n.sync.kind == "barrier":
                    # Collective rounds count synchronizations, not calls made
                    # by every participant. Independent groups are allowed only
                    # as explicit parallel_group domains distinct from lanes.
                    if n.sync.scope not in {"cta", "warp", "group", "device"}: fail(n.id, "barrier collective scope invalid")
                    if n.work is None or n.work.unit != "barrier_rounds": fail(n.id, "barrier counted as scalar/lane work; collective barrier_rounds required")
                    participants = [doms[x] for x in n.sync.participants if x in doms]
                    if not participants or len(set(n.sync.participants)) != len(n.sync.participants): fail(n.id, "barrier requires distinct participant domains")
                    for d in participants:
                        if d.kind not in {"threads", "parallel_group"} or not visible(d.scope, n.scope): fail(n.id, "barrier participant kind/scope invalid")
                    consumed_dimensions = {d.dimension for d in participants}
                    consumed_iterators = {d.iterator for d in participants}
                    if n.work:
                        for did in n.work.domains + n.work.incorporated_domains:
                            d = doms.get(did)
                            if d is None: continue  # Already diagnosed by work validation.
                            if (did in n.sync.participants or d.dimension in consumed_dimensions or
                                d.iterator in consumed_iterators or d.kind in {"threads", "vector"} or
                                (n.sync.scope == "cta" and d.dimension.startswith("threadIdx."))):
                                fail(n.id, "collective barrier rounds multiply participant/lane domain " + did)
                            elif d.kind not in {"serial", "parallel_group"}:
                                fail(n.id, "barrier count domain must be serial invocation or independent synchronization group")
    for n in ir.nodes:
        seen = {n.id}; p = owner.get(n.id); in_while = False
        while p in nodes:
            if p in seen: fail(n.id, "node structural cycle"); break
            seen.add(p); in_while |= nodes[p].kind == "while"; p = owner.get(p)
        if n.kind == "break" and not in_while: fail(n.id, "break outside while")
    for d in ir.dependencies:
        if d.source not in nodes or d.target not in nodes: fail(d.id, "dependency endpoint missing")
        if d.kind not in {"ssa", "phi", "carry", "memory", "stage", "sync_order"}: fail(d.id, "dependency kind")
        if d.value is not None and d.value not in syms: fail(d.id, "dependency value missing")
        if d.kind in {"carry", "phi"}:
            if d.loop not in nodes or nodes[d.loop].kind not in {"for", "while"} or d.distance <= 0: fail(d.id, "carry/phi requires loop and positive distance")
            else:
                for endpoint in (d.source, d.target):
                    p = endpoint; seen = set()
                    while p in nodes and p not in seen and p != d.loop:
                        seen.add(p); p = owner.get(p)
                    if p != d.loop: fail(d.id, "carry endpoint outside loop")
        if not d.sources: fail(d.id, "dependency source required")
    for stage in ir.stages:
        if stage.role not in {"core", "aux"} or len(stage.grid) != 3 or len(stage.block) != 3: fail(stage.id, "launch role/dimensions")
        if not re.fullmatch(r"[0-9a-f]{64}", stage.device_sha256) or not re.fullmatch(r"[0-9a-f]{64}", stage.host_sha256): fail(stage.id, "device/host identity required separately")
        for root in stage.roots:
            if root not in nodes or root in owner: fail(stage.id, "invalid stage root")
            if root in owner: fail(root, "multiple stage roots")
            owner[root] = stage.id
        for f in stage.grid + stage.block:
            if not isinstance(f.value, Unknown) and (type(f.value) is not int or f.value <= 0): fail(stage.id, "invalid launch extent")
        if len({b.position for b in stage.bindings}) != len(stage.bindings): fail(stage.id, "ambiguous binding position")
        for b in stage.bindings:
            if b.actual not in bufs or b.identity != bufs[b.actual].identity: fail(stage.id, "host/public/workspace binding mismatch")
    if any(n.id not in owner for n in ir.nodes): fail("nodes", "unowned/orphan node")
    for a in ir.alignments:
        if not a.sources or not a.proof or any(n not in nodes for n in a.nodes): fail(a.id, "incomplete cross-layer alignment")
    for fn in ir.native_functions:
        ids=set(fn.parameters)|set(fn.blocks)|{x.result for x in fn.instructions if x.result}
        if fn.reachable_from not in {s.symbol for s in ir.stages}: fail(fn.symbol,"native closure root missing")
        for ins in fn.instructions:
            if not set(ins.operands)<=ids or not set(ins.successors)<=set(fn.blocks): fail(ins.id,"native SSA/CFG reference missing")
    qualified=[n for n in ir.nodes if n.native_support and n.native_support.kind=='qualified_public_math_slice']
    if qualified:
        records={(i.source.artifact_id,i.source.sha256,i.source.locator):i for f in ir.native_functions for i in f.instructions}
        refs=[]
        for n in qualified:
            support=n.native_support
            owned=[r for w in n.primitive_work for r in w.source_instructions]
            keys=[(r.artifact_id,r.sha256,r.locator)for r in owned]
            if support.pricing_rule!='c500.public_math.native_lane/1' or not owned or len(set(keys))!=len(keys):fail(n.id,'qualified math slice needs unique primitive source ownership')
            if any(k not in records for k in keys):fail(n.id,'qualified math slice source is not retained native SSA')
            elif {records[k].id for k in keys}!=set(support.instruction_ids):fail(n.id,'qualified slice coverage differs from primitive instructions')
            if support.nominal_work!=len(support.instruction_ids) or not n.work or n.work.source_sites!=len(support.instruction_ids):fail(n.id,'qualified source site count differs from actual retained slice')
        refs=[(r.artifact_id,r.sha256,r.locator)for n in ir.nodes for w in n.primitive_work for r in w.source_instructions]
        if len(refs)!=len(set(refs)):fail('qualified_slices','native primitive instruction charged by multiple owners')
    if len({r.name for r in ir.resources})!=len(ir.resources):fail('resources','duplicate resource identity')
    for r in ir.resources:
        if r.name.startswith('TIR_logical_shape_') and (r.scope!='per_CTA' or r.basis!='logical_cta_aggregate' or r.fact.unit!='shape' or r.model_consumed):fail(r.name,'TIR CTA logical shape scope/basis/unit')
        if r.name.startswith('MACA_private_shape_') and (r.scope!='per_thread' or r.basis!='logical_private' or r.fact.unit!='shape' or r.model_consumed):fail(r.name,'MACA per-thread logical shape scope/basis/unit')
        if r.basis=='direct_per_cta' and r.scope!='per_CTA':fail(r.name,'direct per-CTA resource scope')
        if r.basis=='direct_per_thread' and r.scope!='per_thread':fail(r.name,'direct per-thread resource scope')
        if r.basis not in {"direct_per_thread", "direct_per_cta", "configuration", "logical_private", "logical_cta_aggregate", "physical_allocation", "unknown"}: fail(r.name, "invalid resource basis")
        if not r.scope: fail(r.name, "resource scope required")
    if len({s.ordinal for s in ir.stages}) != len(ir.stages): fail("stages", "duplicate launch ordinal")
    charged = {}
    for c in ir.coverage:
        if c.macro not in nodes or any(x not in nodes for x in c.expanded) or c.macro in c.expanded: fail(c.id, "invalid macro coverage")
        if c.charging not in {"macro", "expanded"} or not c.rule_id: fail(c.id, "macro must choose one charging mode")
        inactive = c.expanded if c.charging == "macro" else (c.macro,)
        for x in inactive:
            if x in nodes and nodes[x].work:
                billed = nodes[x].work.billed_amount
                if isinstance(billed, Expr) and not (billed.op == "const" and billed.value == 0): fail(c.id, "macro and expanded billing overlap")
        for x in (c.macro,) + c.expanded:
            if x in charged: fail(c.id, "overlapping macro coverage")
            charged[x] = c.id
    if not errors:
        try:
            from .native_groups import groups
            groups(ir)
        except ValueError as error: fail('native_groups',str(error))
    if errors: raise IRValidationError("\n".join(errors))
    return {"schema": VERSION, "validator_revision": IR_VALIDATION_REVISION, "status": "pass", "scope": "basic typed/reference/domain checks only; not semantic coverage", "nodes": len(ir.nodes)}
