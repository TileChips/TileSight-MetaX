"""Closed archived AvgPool3d wide-vector and padded-scalar execution paths."""
from dataclasses import replace

from .compiled import Assembly, DT, SIZE, c, e, s
from ..avg_pool3d_contract import RULE, validate_sources
from ..production_rules import CatalogReceipt, COMPILER, TARGET
from ..rules import Rule, RuleRegistry, StructuralFeatures, SupportDomain
from ...execution_ir.schema import Alignment, Dependency, Diagnostic, Expr, Unknown
from ...execution_ir.validation import validate_ir


def _linear_output(profile):
    return e("add", e("mul", s("bx"), c(profile["block"][0])), s("tx"))


def _public_output(a, profile, dtype):
    sources = (a.src("inputs", "/tensors/0") + a.src("wrapper_operator_leaf", "AvgPool3dFwdOp") +
               a.src("avgpool3d_impl", "AvgPool3dKernelBase.forward contiguous view"))
    public = a.buffer("public_out", (profile["public_shape"][0], profile["public_shape"][1],
                        *profile["output_dhw"]), dtype, "global", "public_output", sources)
    out = a.buf("out")
    a.buffers[a.buffers.index(out)] = replace(out, alias_of="public_out", byte_offset=c(0),
        identity="kernel_output_view", sources=out.sources + sources)


def _core_coords(profile, idx):
    od, oh, ow = profile["output_dhw"]
    plane_row = e("floordiv", idx, c(ow))
    ow_ = e("mod", idx, c(ow))
    depth_row = e("floordiv", plane_row, c(oh))
    oh_ = e("mod", plane_row, c(oh))
    row = e("floordiv", depth_row, c(od))
    od_ = e("mod", depth_row, c(od))
    return row, od_, oh_, ow_


def _assemble_wide(a, profile, dtype):
    # The real source maps 128 threads to four adjacent output columns each.
    out_d, out_h, out_w = profile["output_dhw"]
    depth_row_i = e("add", e("mul", s("bx"), c(256)), s("tx"))
    plane_row = e("floordiv", depth_row_i, c(out_w // 4))
    run_col = e("mod", depth_row_i, c(out_w // 4))
    depth_plane = e("floordiv", plane_row, c(out_h))
    oh = e("mod", plane_row, c(out_h))
    row = e("floordiv", depth_plane, c(out_d))
    od = e("mod", depth_plane, c(out_d))
    # TIR and the generated MACA source use one contiguous 8-word held vector
    # for each (kd, kh) pair, then consume each word exactly once.
    a.domain("native_output_values", "root", "serial", "j", 4,
             "TIR_output_columns", "four distinct adjacent output columns per participating thread")
    a.domain("depth_taps", "root", "serial", "kd", 2, "TIR_depth", "actual T.grid depth taps")
    a.domain("height_taps", "root", "serial", "kh", 2, "TIR_height", "actual T.grid height taps")
    a.domain("width_taps", "root", "serial", "kw", 2, "TIR_width", "actual T.grid width taps")
    a.domain("vector_words", "root", "vector", "v", 8, "TIR_vectorized", "actual T.vectorized(8) shared-register transfer")
    a.sym("j", "i64", "root", "loop"); a.sym("kd", "i64", "root", "loop")
    a.sym("kh", "i64", "root", "loop"); a.sym("kw", "i64", "root", "loop")
    a.sym("v", "i64", "root", "lane")
    a.sym("sums_carry", "fp32", "root", "loop_carried")
    for ident, dt, life in (("pool_value", "fp32", "one promoted input word"),
                            ("pool_output", dtype, "one rounded storage output")):
        b = a.buffer(ident, (1,), dt, "private")
        a.buffers[a.buffers.index(b)] = replace(b, lifetime=life)
    init = a.math("initialize_pool_sums", c(0.0, "fp32"), (), ("sums",),
                  domains=("threads", "native_output_values"), dest_indices=(s("j"),),
                  role="source initializes all four FP32 accumulators before depth/height traversal")
    init_loop = a.node("initialize_output_values", "for", children=(init,), domain="native_output_values")
    left = e("mul", run_col, c(8))
    input_base_d = e("mul", od, c(2)); input_base_h = e("mul", oh, c(2))
    load = a.move("load_pool_vector_word", "x", "held", SIZE[dtype],
                  ("threads", "depth_taps", "height_taps", "vector_words"),
                  source_indices=(row, e("add", input_base_d, s("kd")),
                                  e("add", input_base_h, s("kh")), e("add", left, s("v"))),
                  dest_indices=(s("v"),), role="one 8-element contiguous vector per kd/kh; 16 bytes per thread")
    load_loop = a.node("load_vector_lane", "vector", children=(load,), domain="vector_words")
    promote = a.math("promote_pool_value", e("cast", a.load("held", (e("add", e("mul", s("j"), c(2)), s("kw")),)), dtype="fp32"),
                     ("held",), ("pool_value",),
                     domains=("threads", "depth_taps", "height_taps", "native_output_values", "width_taps"),
                     role="actual source half/bfloat16 to FP32 promotion")
    add = a.math("accumulate_pool_sum", e("add", a.load("sums", (s("j"),)), a.load("pool_value"), dtype="fp32"),
                 ("sums", "pool_value"), ("sums",),
                 domains=("threads", "depth_taps", "height_taps", "native_output_values", "width_taps"),
                 dest_indices=(s("j"),), role="ordered source FP32 accumulation across kd/kh/kw")
    tap_loop = a.node("pool_width_loop", "for", children=(promote, add), domain="width_taps")
    output_loop = a.node("accumulate_output_values", "for", children=(tap_loop,), domain="native_output_values")
    height_loop = a.node("pool_height_loop", "for", children=(load_loop, output_loop), domain="height_taps")
    depth_loop = a.node("pool_depth_loop", "for", children=(height_loop,), domain="depth_taps")
    den = c(8.0, "fp32")
    normalize = a.math("normalize_pool_average", e("div", a.load("sums", (s("j"),)), den, dtype="fp32"),
                       ("sums",), ("sums",), domains=("threads", "native_output_values"),
                       dest_indices=(s("j"),), role="source full-window divisor 8")
    round_out = a.math("round_pool_output", e("cast", a.load("sums", (s("j"),)), dtype=dtype),
                       ("sums",), ("pool_output",), domains=("threads", "native_output_values"),
                       dest_indices=(c(0),), role="source output storage conversion")
    out_w = e("add", e("mul", run_col, c(4)), s("j"))
    store = a.move("store_pool_output", "pool_output", "out", SIZE[dtype],
                   ("threads", "native_output_values"), source_indices=(c(0),),
                   dest_indices=(row, od, oh, out_w), role="four independent output stores per thread")
    store_loop = a.node("output_store_loop", "for", children=(normalize, round_out, store),
                        domain="native_output_values")
    a.deps.append(Dependency("ordered_average_carry", "carry", add, add, "sums_carry",
                             "pool_depth_loop", 1, a.source_all()))
    root = a.node("thread_region", "parallel", children=(init_loop, depth_loop, store_loop), domain="threads")
    a.links.extend((
        Alignment("wide_four_output_index", "lowered", a.src("tir", "T.parallel(256), jr*4+j") +
                  a.src("compile_input", "blockIdx.x*1024 + threadIdx.x*4 + j") + a.src("llvm", "complete GEP graph"),
                  ("load_pool_vector_word", "store_pool_output"),
                  "each source thread computes four adjacent columns; vector width eight supplies each pair of taps exactly once"),
        Alignment("vector_load_semantics", "multi_source_normalization", a.src("tir", "T.vectorized(8)") +
                  a.src("compile_input", "uint4 16-byte held load") + a.src("llvm", "vector memory access"),
                  ("load_vector_lane",), "eight storage words are one 16-byte native vector load; domains retain lane count without a second thread factor"),
        Alignment("public_ncdhw_view", "host_bound", a.src("inputs", "/tensors/0") +
                  a.src("wrapper_operator_leaf", "AvgPool3dFwdOp") + a.src("avgpool3d_impl", "forward views"),
                  ("load_pool_vector_word", "store_pool_output"),
                  "contiguous NCDHW input aliases flattened NC-DHW kernel view; output has its own NCDHW root"),
    ))
    return root


def _assemble_padded(a, profile, dtype):
    total = profile["core_output"][0] * __import__("math").prod(profile["output_dhw"])
    for ident, dt, life in (("pool_input", dtype, "one guarded storage input tap"),
                            ("pool_value", "fp32", "one promoted input tap"),
                            ("pool_output", dtype, "one rounded storage output")):
        b = a.buffer(ident, (1,), dt, "private")
        a.buffers[a.buffers.index(b)] = replace(b, lifetime=life)
    for id_, iterator, extent, dim in (("depth_taps", "kd", 2, "kernel_depth"),
                                      ("height_taps", "kh", 3, "kernel_height"),
                                      ("width_taps", "kw", 3, "kernel_width")):
        a.domain(id_, "root", "serial", iterator, extent, dim, "actual T.grid tap extent")
        a.sym(iterator, "i64", "root", "loop")
    a.sym("total_val_carry", "fp32", "root", "loop_carried")
    idx = _linear_output(profile)
    row, od, oh, ow = _core_coords(profile, idx)
    fd = e("sub", e("mul", od, c(2)), c(1)); fh = e("sub", e("mul", oh, c(2)), c(1)); fw = e("sub", e("mul", ow, c(2)), c(1))
    id_ = e("add", fd, s("kd")); ih = e("add", fh, s("kh")); iw = e("add", fw, s("kw"))
    valid = e("and", e("ge", id_, c(0), dtype="bool"),
              e("and", e("lt", id_, c(profile["input_dhw"][0]), dtype="bool"),
                e("and", e("ge", ih, c(0), dtype="bool"),
                  e("and", e("lt", ih, c(profile["input_dhw"][1]), dtype="bool"),
                    e("and", e("ge", iw, c(0), dtype="bool"),
                      e("lt", iw, c(profile["input_dhw"][2]), dtype="bool"), dtype="bool"), dtype="bool"), dtype="bool"), dtype="bool"), dtype="bool")
    init = a.math("initialize_pool_sum", c(0.0, "fp32"), (), ("total_val",), domains=("threads",), role="actual TIR zero initialization")
    load = a.move("load_pool_tap", "x", "pool_input", SIZE[dtype],
                  ("threads", "depth_taps", "height_taps", "width_taps"),
                  source_indices=(row, id_, ih, iw), dest_indices=(c(0),),
                  role="input scalar load guarded by exact three-axis padding condition")
    load_node = next(n for n in a.nodes if n.id == load)
    load_node = replace(load_node, address=replace(load_node.address, mask=valid))
    a.nodes[a.nodes.index(next(n for n in a.nodes if n.id == load))] = load_node
    load_node = next(n for n in a.nodes if n.id == load)
    unknown_activity = Unknown("padded tap activity depends on output coordinates",
                               "exact source predicate is retained; compiler cost uses declared-window upper work")
    a.nodes[a.nodes.index(load_node)] = replace(load_node, work=replace(load_node.work, actual_executions=unknown_activity))
    promote = a.math("promote_pool_tap", e("cast", a.load("pool_input"), dtype="fp32"),
                     ("pool_input",), ("pool_value",), domains=("threads", "depth_taps", "height_taps", "width_taps"),
                     dest_indices=(c(0),), role="source storage-to-FP32 promotion")
    add = a.math("accumulate_pool_sum", e("add", a.load("total_val"), a.load("pool_value"), dtype="fp32"),
                 ("total_val", "pool_value"), ("total_val",), domains=("threads", "depth_taps", "height_taps", "width_taps"),
                 dest_indices=(c(0),), role="ordered TIR FP32 recurrence")
    for ident in (promote, add):
        node = next(n for n in a.nodes if n.id == ident)
        a.nodes[a.nodes.index(node)] = replace(node, work=replace(node.work, actual_executions=unknown_activity))
    guarded = a.node("valid_tap_guard", "if", children=(load, promote, add), condition=valid,
                     semantic_role="source 3D in-bounds check predicates load and accumulation")
    wloop = a.node("pool_width_loop", "for", children=(guarded,), domain="width_taps")
    hloop = a.node("pool_height_loop", "for", children=(wloop,), domain="height_taps")
    dloop = a.node("pool_depth_loop", "for", children=(hloop,), domain="depth_taps")
    def span(start, size, kernel):
        hi = e("min", e("add", start, c(kernel)), c(size))
        lo = e("max", start, c(0))
        return e("max", e("sub", hi, lo), c(0))
    divisor = e("max", e("mul", e("mul", span(fd, profile["input_dhw"][0], 2),
                                   span(fh, profile["input_dhw"][1], 3)),
                           span(fw, profile["input_dhw"][2], 3)), c(1))
    normal = a.math("normalize_pool_average", e("div", a.load("total_val"), e("cast", divisor, dtype="fp32"), dtype="fp32"),
                    ("total_val",), ("total_val",), domains=("threads",), dest_indices=(c(0),),
                    role="source divisor is the product of valid spans, clamped to one")
    rounded = a.math("round_pool_output", e("cast", a.load("total_val"), dtype=dtype),
                     ("total_val",), ("pool_output",), domains=("threads",), dest_indices=(c(0),),
                     role="source FP32-to-storage conversion")
    store = a.move("store_pool_output", "pool_output", "out", SIZE[dtype], ("threads",),
                   source_indices=(c(0),), dest_indices=(row, od, oh, ow),
                   role="one output store for each active original flattened index")
    active = e("lt", idx, c(total), dtype="bool")
    output = a.node("active_output_guard", "if", children=(init, dloop, normal, rounded, store),
                    condition=active, semantic_role="TIR idx<output_count tail condition")
    a.deps.extend((Dependency("padded_sum_carry", "carry", add, add, "total_val_carry", wloop, 1, a.source_all()),
                   Dependency("padded_nested_sum_carry", "carry", add, add, "total_val_carry", dloop, 1, a.source_all())))
    root = a.node("thread_region", "parallel", children=(output,), domain="threads")
    a.links.extend((
        Alignment("padded_pool_domain", "retained", a.src("tir", "3-axis T.grid and bounds If") +
                  a.src("compile_input", "kd/kh/kw loops and full coordinate mask") + a.src("llvm", "complete GEP/CFG"),
                  ("active_output_guard", "valid_tap_guard", "load_pool_tap"),
                  "all source output/tap guards and dynamic divisor remain explicit; masked work activity is unknown, not zero"),
        Alignment("public_ncdhw_view", "host_bound", a.src("inputs", "/tensors/0") +
                  a.src("wrapper_operator_leaf", "AvgPool3dFwdOp") + a.src("avgpool3d_impl", "forward views"),
                  ("load_pool_tap", "store_pool_output"),
                  "contiguous NCDHW input aliases flattened NC-DHW kernel view; output has a distinct public root"),
    ))
    return root


def assemble(bundle, data, profile):
    by, tir, maca, host, llvm, resources = data
    a = Assembly(bundle, data)
    dtype = DT[tir["buffers"]["x"]["dtype"]]
    _public_output(a, profile, dtype)
    root = (_assemble_wide(a, profile, dtype) if profile["mode"] == "wide_four_output"
            else _assemble_padded(a, profile, dtype))
    ir = a.finish((root,), "avg_pool3d_compiled")
    ir = replace(ir, schema="ts-c500.execution-ir/1.3",
                 frontend_version="compiled-avg-pool3d-two-path/1", rule_versions=(RULE,),
                 diagnostics=ir.diagnostics + (Diagnostic(
                     "AVGPOOL3D_INVOCATION_WINDOW_UNKNOWN", "info",
                     "constructor metadata omits kernel_size/ceil_mode; window and observed output geometry are retained from TIR and input metadata",
                     tuple(n.id for n in ir.nodes if n.id.startswith("pool_")),
                     "does not replace missing invocation fields with assumptions"),))
    validate_ir(ir)
    features = ("compiled_avg_pool3d", profile["mode"], "fp32_accumulate", "storage_round_output",
                "ncdhw_public_core_alias", "complete_TIR_and_native_graph_hashes")
    signature = "avgpool3d:" + profile["mode"] + ":" + str(profile["core_input"]) + ":" + str(profile["core_output"])
    refs = a.source_all() + a.src("inputs", "/tensors/0") + a.src("invocation", "/constructor") + a.src("avgpool3d_impl", "resolved implementation")
    rule = Rule("m2.avg_pool3d_compiled", "1", "family",
                SupportDomain(TARGET, (COMPILER,), (signature,), (dtype,), ("thread",), features),
                (dtype,), (dtype,), "source FP32 accumulation, valid-window divisor and final storage conversion",
                "public NCDHW/core NC-DHW identity, output roots, exact TIR shape/address and pinned native graph are checked per archived configuration",
                "wide path has four 16-byte vector transfers per thread; padded path retains coordinate masks and variable valid divisor",
                "thread participation, four-output repeat or one-output-per-thread, vector width and nested serial taps are separately represented",
                "positive byte/scalar work projection; masked edge activity remains unknown; no latency fitting",
                refs, "implemented")
    registry = RuleRegistry(); registry.register(rule)
    match = registry.match(StructuralFeatures(TARGET, COMPILER, signature, dtype, "thread", features, refs), "family")
    return ir, CatalogReceipt("ts-c500.production-rules/3", match, "avg_pool3d_compiled", features,
                              (rule,), (), (),
                              ("constructor kernel_size and ceil_mode were not recorded; observed TIR extents are authoritative for this compile",
                               "CPU source-value witness uses synthetic values and does not restore original input tensors",
                               "native vector work is a documented projection; no physical transaction or timing claim"))


def extract(bundle):
    try:
        data, profile = validate_sources(bundle)
    except (ValueError, KeyError, StopIteration, TypeError, IndexError) as error:
        from ..parsers.static import UnsupportedSyntax
        raise UnsupportedSyntax(str(error)) from error
    return assemble(bundle, data, profile)
