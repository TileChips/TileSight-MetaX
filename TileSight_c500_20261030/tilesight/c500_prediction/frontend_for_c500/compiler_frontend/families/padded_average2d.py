"""Scalar padded AvgPool2d with retained bounds and ordered sum state."""
import json
from dataclasses import replace

from .compiled import Assembly, c, s, e, DT, SIZE
from ..padded_average2d_contract import RULE, validate_sources
from ..production_rules import CatalogReceipt, TARGET, COMPILER
from ..rules import Rule, RuleRegistry, SupportDomain, StructuralFeatures
from ...execution_ir.schema import Alignment, Dependency, Expr, Unknown
from ...execution_ir.validation import validate_ir


def _expr(profile):
    index = e("add", e("mul", s("bx"), c(256)), s("tx"))
    row = e("floordiv", index, c(profile["output_spatial"] ** 2))
    oh = e("mod", e("floordiv", index, c(profile["output_spatial"])), c(profile["output_spatial"]))
    ow = e("mod", index, c(profile["output_spatial"]))
    ih = e("add", e("sub", e("mul", oh, c(profile["stride"])), c(profile["padding"])), s("kh"))
    iw = e("add", e("sub", e("mul", ow, c(profile["stride"])), c(profile["padding"])), s("kw"))
    return index, row, oh, ow, ih, iw


def assemble(bundle, data, profile):
    by, t, m, h, ll, r = data
    a = Assembly(bundle, data)
    dt = DT[t["buffers"]["x"]["dtype"]]
    public_shape = tuple(profile["public_shape"])
    proof_sources = a.src("avgpool_impl", "AvgPool2dSpatialKernel.forward output .view") + a.src("wrapper_operator_leaf", "_AvgPoolFwdOpBase._eager_forward kernel return")
    a.buffer("public_out", (public_shape[0], public_shape[1], profile["output_spatial"], profile["output_spatial"]), dt, "global", "public_output", proof_sources)
    out_view = a.buf("out")
    a.buffers[a.buffers.index(out_view)] = replace(out_view, identity="kernel_output_view", alias_of="public_out", byte_offset=c(0), sources=out_view.sources + proof_sources)
    a.sym("kh", "i64", "root", "loop")
    a.sym("kw", "i64", "root", "loop")
    a.sym("total_val", "fp32", "root", "phi")
    a.domain("kh_domain", "root", "serial", "kh", profile["window"], "kernel_height", "actual T.grid row coordinate")
    a.domain("kw_domain", "root", "serial", "kw", profile["window"], "kernel_width", "actual nested T.grid column coordinate")
    for ident, dtype, lifetime in (("pool_input", dt, "one conditionally active source scalar"), ("pool_input_fp32", "fp32", "one source cast result"), ("pool_sum", "fp32", f"completed {profile['window']}x{profile['window']} sum before divisor"), ("pool_average", "fp32", "one normalized output value"), ("pool_output", dt, "one stored output scalar")):
        a.buffer(ident, (1,), dtype, "private")
        current = a.buf(ident)
        a.buffers[a.buffers.index(current)] = replace(current, lifetime=lifetime)
    index, row, oh, ow, ih, iw = _expr(profile)
    bounds = e("and",
        e("ge", ih, c(0), dtype="bool"),
        e("and", e("lt", ih, c(profile["input_spatial"]), dtype="bool"),
            e("and", e("ge", iw, c(0), dtype="bool"),
                e("lt", iw, c(profile["input_spatial"]), dtype="bool"), dtype="bool"), dtype="bool"), dtype="bool")
    initialize = a.math("initialize_sum", c(0.0, "fp32"), (), ("total_val",), domains=("threads",), role="source FP32 zero before window")
    read = a.move("load_pool_input", "x", "pool_input", SIZE[dt], ("threads", "kh_domain", "kw_domain"), source_indices=(row, ih, iw), role="one input scalar per in-bounds source window point")
    promote = a.math("promote_pool_input", e("cast", a.load("pool_input"), dtype="fp32"), ("pool_input",), ("pool_input_fp32",), domains=("threads", "kh_domain", "kw_domain"), role="source storage-to-FP32 promotion")
    accumulate = a.math("accumulate_pool_sum", e("add", a.load("total_val"), a.load("pool_input_fp32"), dtype="fp32"), ("total_val", "pool_input_fp32"), ("total_val",), domains=("threads", "kh_domain", "kw_domain"), role="ordered FP32 sum; source recurrence retained")
    for node_id in (read, promote, accumulate):
        current = next(n for n in a.nodes if n.id == node_id)
        active = Unknown("active padded taps vary by output coordinate and CTA edge",
                         "the exact bounds predicate is retained; Program work uses the registered full-window upper-work projection")
        a.nodes[a.nodes.index(current)] = replace(current, work=replace(current.work, actual_executions=active))
    guard = a.node("pool_boundary_guard", "if", children=(read, promote, accumulate), condition=bounds, semantic_role="padding bounds; false points issue no source load or sum")
    kw_loop = a.node("window_width_loop", "for", children=(guard,), domain="kw_domain")
    kh_loop = a.node("window_height_loop", "for", children=(kw_loop,), domain="kh_domain")
    value = a.math("read_sum_for_output", a.load("total_val"), ("total_val",), ("pool_sum",), domains=("threads",), role=f"source scalar after completed {profile['window']}x{profile['window']} traversal")
    # The single-value temporary makes the output conversion a distinct typed
    # node and keeps the source division's FP32 operand visible.
    normalize = a.math("normalize_pool_average", e("div", a.load("pool_sum"), c(float(profile["divisor"]), "fp32"), dtype="fp32"), ("pool_sum",), ("pool_average",), domains=("threads",), role="source division by fixed include-pad divisor")
    rounded = a.math("round_pool_output", e("cast", a.load("pool_average"), dtype=dt), ("pool_average",), ("pool_output",), domains=("threads",), role="source output storage conversion")
    store = a.move("store_pool_output", "pool_output", "out", SIZE[dt], ("threads",), source_indices=(c(0),), dest_indices=(row, oh, ow), role="one output scalar for each original thread coordinate")
    output_lane = a.node("output_lane_mapping", "sequence", children=(initialize, kh_loop, value, normalize, rounded, store))
    root = a.node("thread_region", "parallel", children=(output_lane,), domain="threads")
    a.deps.extend((
        Dependency("window_column_sum_carry", "carry", accumulate, accumulate, "total_val", kw_loop, 1, a.source_all()),
        Dependency("window_row_sum_carry", "carry", accumulate, accumulate, "total_val", kh_loop, 1, a.source_all()),
    ))
    a.links.append(Alignment("parallel_output_lane", "lowered", a.src("tir", "T.parallel(256), idx=bx*256+i") + a.src("compile_input", "threadIdx.x output ownership") + a.src("llvm", "full coordinate SSA"), ("thread_region", "store_pool_output"), "source output lane i maps one-to-one to native threadIdx.x; do not multiply the same 256-lane extent twice"))
    a.links.append(Alignment("padded_window_bounds", "retained", a.source_all(), (guard, read), json.dumps({"stride": profile["stride"], "padding": profile["padding"], "window": [profile["window"], profile["window"]], "divisor": profile["divisor"], "edge_predicate": "0<=ih<H and 0<=iw<H", "false_guard_projection": "full source-window upper-work projection; IR retains exact edge condition"}, sort_keys=True)))
    a.links.append(Alignment("compiled_pool_graph", "qualified_macro", a.source_all(), tuple(n.id for n in a.nodes), "registered shape/dtype C token and complete reachable LLVM graph contracts; graph fixture is not a timing/cost source"))
    a.links.append(Alignment("public_core_flattened_binding", "host_bound", a.src("inputs", "/tensors/0") + proof_sources + a.src("host", "packed out/x argument binding"), ("load_pool_input", "store_pool_output"), json.dumps({"input_public_shape": public_shape, "input_core_shape": tuple(t["buffers"]["x"]["shape"]), "output_public_shape": (public_shape[0], public_shape[1], profile["output_spatial"], profile["output_spatial"]), "output_core_shape": tuple(t["buffers"]["out"]["shape"]), "view": "contiguous NCHW <-> plane-major NC views, zero byte offset"}, sort_keys=True)))
    ir = a.finish((root,), "padded_average_2d")
    ir = replace(ir, schema="ts-c500.execution-ir/1.3", frontend_version="compiled-padded-average2d/1", rule_versions=(RULE,))
    validate_ir(ir)
    dt_name = t["buffers"]["x"]["dtype"]
    signature = f"padded-avg2d:{dt_name}:{profile['input_spatial']}:{profile['output_spatial']}:{profile['window']}:{profile['padding']}"
    features = ("single_core", "2d_square_fixed_window", "stride2", "symmetric_padding", "masked_global_reads", "ordered_fp32_sum", "include_pad_divisor", "full_native_graph")
    refs = a.source_all()
    rule = Rule("m2.padded_avg_pool2d_scalar", "1", "family", SupportDomain(TARGET, (COMPILER,), (signature,), (dt_name,), ("thread",), features), (dt_name,), (dt_name,), "ordered FP32 square-window sum with exact padding predicate, include-pad divisor and storage cast", "all output and input coordinates are derived from actual invocation, launch and exact TIR template; native C and LLVM graphs must match registered complete typed fixtures", "one fixed mask per source window point; no CTA state or synchronization", "source kh/kw loops are serial and carry total_val; source parallel i is mapped one-to-one to threadIdx.x", "source math proxy and documented fixed positive FP32 division proxy; no target latency fitting", refs, "implemented")
    registry = RuleRegistry(); registry.register(rule)
    match = registry.match(StructuralFeatures(TARGET, COMPILER, signature, dt_name, "thread", features, refs), "family")
    return ir, CatalogReceipt("ts-c500.production-rules/3", match, "padded_average_2d", features, (rule,), (), (), ("source boundary condition is retained; full declared-window cost is an explicit upper-work projection", "per-shape/dtype compiler graph fixtures contain C tokens and LLVM SSA/CFG only, not latency or prediction inputs", "bounded synthetic CPU values do not restore removed inputs or prove device FTZ/final ISA/physical transaction costs"))


def extract(bundle):
    data, profile = validate_sources(bundle)
    return assemble(bundle, data, profile)
