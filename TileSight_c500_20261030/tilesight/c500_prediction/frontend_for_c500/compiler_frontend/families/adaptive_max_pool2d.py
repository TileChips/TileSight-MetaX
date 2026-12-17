"""Compiled adaptive MaxPool2d returning both values and flat indices."""
from dataclasses import replace

from .compiled import Assembly, DT, SIZE, c, e, s
from ..adaptive_max_pool2d_contract import RULE, validate_sources
from ..production_rules import CatalogReceipt, COMPILER, TARGET
from ..rules import Rule, RuleRegistry, StructuralFeatures, SupportDomain
from ...execution_ir.schema import Alignment, Dependency, Diagnostic, Expr, Unknown
from ...execution_ir.validation import validate_ir


def _public_outputs(a, profile, dtype):
    n, channels, _height, _width = profile["public_shape"]
    out_h, out_w = profile["output_hw"]
    proof = (a.src("inputs", "/tensors/0") +
             a.src("wrapper_operator_leaf", "AdaptiveMaxPool2dIndicesFwdOp tuple output") +
             a.src("adaptive_maxpool2d_impl", "_launch_adaptive_max_pool2d_with_indices reshape/view"))
    for core_id, public_id, element_type in (("out", "public_out", dtype),
                                              ("indices", "public_indices", "i64")):
        public = a.buffer(public_id, (n, channels, out_h, out_w), element_type,
                          "global", "public_output", proof)
        core = a.buf(core_id)
        a.buffers[a.buffers.index(core)] = replace(
            core, identity="kernel_output_view", alias_of=public.id, byte_offset=c(0),
            sources=core.sources + proof)


def _compute_body(a, profile, dtype, output_linear, output_scope):
    height, width = profile["input_hw"]
    out_h, out_w = profile["output_hw"]
    outputs_per_plane = out_h * out_w
    plane = e("add", e("mul", s("bx"), c(profile["planes_per_block"])),
              e("floordiv", output_linear, c(outputs_per_plane)))
    out_linear = e("mod", output_linear, c(outputs_per_plane))
    oh = e("floordiv", out_linear, c(out_w))
    ow = e("mod", out_linear, c(out_w))
    ih_start = e("floordiv", e("mul", oh, c(height)), c(out_h))
    iw_start = e("floordiv", e("mul", ow, c(width)), c(out_w))
    kh_scope = a.scope("adaptive_kh_scope", output_scope, "loop")
    kw_scope = a.scope("adaptive_kw_scope", kh_scope, "loop")
    a.sym("kh", "i64", kh_scope, "loop")
    a.sym("kw", "i64", kw_scope, "loop")
    a.sym("max_carry", "fp32", kw_scope, "loop_carried")
    a.sym("index_carry", "i32", kw_scope, "loop_carried")
    a.domain("kh_taps", kh_scope, "serial", "kh", profile["bin_max_hw"][0],
             "adaptive_bin_height", "ordered serial height taps; actual extent is compiled TIR")
    a.domain("kw_taps", kw_scope, "serial", "kw", profile["bin_max_hw"][1],
             "adaptive_bin_width", "ordered serial width taps; actual extent is compiled TIR")

    ih = e("add", ih_start, s("kh"))
    iw = e("add", iw_start, s("kw"))
    tap_yx = (ih, iw)
    tile_plane = e("floordiv", output_linear, c(outputs_per_plane))
    tap_storage = a.buffer("tap_storage", (1,), dtype, "private")
    a.buffers[a.buffers.index(tap_storage)] = replace(
        tap_storage, lifetime="one shared-storage value loaded for the active adaptive tap")
    read = a.move("read_adaptive_tap", "tile", "tap_storage", SIZE[dtype],
                  ("tir_output_cells", "kh_taps", "kw_taps"), kw_scope,
                  source_indices=(tile_plane, *tap_yx), dest_indices=(c(0),),
                  role="one staged storage tap for one output cell and ordered bin coordinate")
    tap = a.buffer("tap_fp32", (1,), "fp32", "private")
    a.buffers[a.buffers.index(tap)] = replace(tap, lifetime="one promoted adaptive max input tap")
    promote = a.math("promote_adaptive_tap", e("cast", a.load("tap_storage"), dtype="fp32"),
                     ("tap_storage",), ("tap_fp32",), domains=("tir_output_cells", "kh_taps", "kw_taps"),
                     scope=kw_scope, role="source casts FP16/BF16 input to FP32")
    take_buf = a.buffer("take_update", (1,), "bool", "private")
    a.buffers[a.buffers.index(take_buf)] = replace(take_buf, lifetime="NaN or strict-greater update predicate")
    take_expr = e("or", e("isnan", a.load("tap_fp32"), dtype="bool"),
                   e("gt", a.load("tap_fp32"), a.load("run"), dtype="bool"), dtype="bool")
    take = a.math("compare_adaptive_max", take_expr, ("tap_fp32", "run"), ("take_update",),
                  domains=("tir_output_cells", "kh_taps", "kw_taps"), scope=kw_scope,
                  role="TIR/native NaN-or-strict-greater predicate, shared by value and index updates")
    update_value = a.math(
        "update_adaptive_max_value",
        e("select", a.load("take_update"), a.load("tap_fp32"), a.load("run"), dtype="fp32"),
        ("take_update", "tap_fp32", "run"), ("run",),
        domains=("tir_output_cells", "kh_taps", "kw_taps"), scope=kw_scope,
        role="ordered FP32 max carry; a NaN remains selected until another NaN")
    flat_index = e("add", e("mul", e("cast", ih, dtype="i32"), c(width, "i32"), dtype="i32"),
                   e("cast", iw, dtype="i32"), dtype="i32")
    update_index = a.math(
        "update_adaptive_max_index",
        e("select", a.load("take_update"), flat_index, a.load("best"), dtype="i32"),
        ("take_update", "best"), ("best",),
        domains=("tir_output_cells", "kh_taps", "kw_taps"), scope=kw_scope,
        role="paired flat per-plane int32 index update; strict > keeps first tie, NaN updates to last NaN")
    first_flat_index = e("add", e("mul", e("cast", ih_start, dtype="i32"),
                                   c(width, "i32"), dtype="i32"),
                         e("cast", iw_start, dtype="i32"), dtype="i32")
    initialize_value = a.math("initialize_adaptive_max_value",
                              Expr("negative_infinity", "fp32"), (), ("run",),
                              domains=("tir_output_cells",), scope=output_scope,
                              role="source resets FP32 max to negative infinity for each output")
    initialize_index = a.math("initialize_adaptive_max_index", first_flat_index, (), ("best",),
                              domains=("tir_output_cells",), scope=output_scope,
                              role="source seeds index with the first tap in this adaptive bin")
    tap_loop = a.node("adaptive_kw_loop", "for", kw_scope,
                      children=(read, promote, take, update_value, update_index), domain="kw_taps")
    kh_loop = a.node("adaptive_kh_loop", "for", kh_scope,
                     children=(tap_loop,), domain="kh_taps")
    # Both accumulator values cross the nested serial loops.  Retain the
    # horizontal carry across each width recurrence and each next height row.
    a.deps.extend((
        Dependency("max_width_carry", "carry", update_value, update_value,
                   "max_carry", tap_loop, 1, a.source_all()),
        Dependency("max_height_carry", "carry", update_value, update_value,
                   "max_carry", kh_loop, 1, a.source_all()),
        Dependency("index_width_carry", "carry", update_index, update_index,
                   "index_carry", tap_loop, 1, a.source_all()),
        Dependency("index_height_carry", "carry", update_index, update_index,
                   "index_carry", kh_loop, 1, a.source_all()),
    ))

    rounded = a.buffer("rounded_value", (1,), dtype, "private")
    a.buffers[a.buffers.index(rounded)] = replace(rounded, lifetime="one rounded storage result")
    index64 = a.buffer("index64", (1,), "i64", "private")
    a.buffers[a.buffers.index(index64)] = replace(index64, lifetime="one public int64 flat index")
    round_value = a.math("round_adaptive_value", e("cast", a.load("run"), dtype=dtype),
                         ("run",), ("rounded_value",), domains=("tir_output_cells",),
                         scope=output_scope, role="one final FP32-to-input-storage conversion")
    widen_index = a.math("widen_adaptive_index", e("cast", a.load("best"), dtype="i64"),
                         ("best",), ("index64",), domains=("tir_output_cells",),
                         scope=output_scope, role="kernel stores flat index as int64")
    store_value = a.move("store_adaptive_value", "rounded_value", "out", SIZE[dtype],
                         ("tir_output_cells",), output_scope, source_indices=(c(0),),
                         dest_indices=(plane, oh, ow),
                         role="one value output, public NCHW backing is independent of x")
    store_index = a.move("store_adaptive_index", "index64", "indices", SIZE["i64"],
                         ("tir_output_cells",), output_scope, source_indices=(c(0),),
                         dest_indices=(plane, oh, ow),
                         role="one int64 index output, same shape but separate public backing")
    return (initialize_value, initialize_index, kh_loop, round_value,
            widen_index, store_value, store_index)


def assemble(bundle, data, profile):
    by, tir, maca, host, llvm, resources = data
    a = Assembly(bundle, data)
    dtype = DT[tir["buffers"]["x"]["dtype"]]
    _public_outputs(a, profile, dtype)
    n, channels, height, width = profile["public_shape"]
    input_plane = height * width
    output_plane = profile["output_hw"][0] * profile["output_hw"][1]

    copy_scope = a.scope("copy_scope", "root", "loop")
    a.sym("copy_i", "i64", copy_scope, "loop")
    if profile["mode"] == "one_bin_7x7":
        a.domain("copy_iters", copy_scope, "serial", "copy_i", 2,
                 "native_staging_chunks", "two per-thread 128-element chunks with source lane mask")
        linear = e("add", e("mul", s("copy_i"), c(128)), s("tx"))
        mask = e("lt", e("add", e("mul", s("copy_i"), c(32)),
                          e("floordiv", s("tx"), c(4))), c(input_plane), dtype="bool")
        transfer_bytes, work_domains, incorporated = SIZE[dtype], ("threads", "copy_iters"), ()
        transfer_execs = 4 * input_plane
    else:
        a.domain("copy_rows", copy_scope, "serial", "copy_i",
                 profile["planes_per_block"] * height * width // (128 * 2),
                 "native_staging_rows", "49 rows of 128 two-element packed thread transfers")
        a.sym("vector_lane", "i64", "root", "lane")
        a.domain("copy_vector", "root", "vector", "vector_lane", 2,
                 "packed_storage_lanes", "two FP16/BF16 values per native uint1 transfer")
        linear = e("add", e("mul", s("copy_i"), c(256)), e("mul", s("tx"), c(2)))
        mask = c(True, "bool")
        transfer_bytes, work_domains, incorporated = 2 * SIZE[dtype], ("threads", "copy_rows"), ("copy_vector",)
        transfer_execs = (profile["planes_per_block"] * height * width // (128 * 2)) * 128
    src_plane = e("add", e("mul", s("bx"), c(profile["planes_per_block"])),
                  e("floordiv", linear, c(input_plane)))
    src_offset = e("mod", linear, c(input_plane))
    src_h = e("floordiv", src_offset, c(width))
    src_w = e("mod", src_offset, c(width))
    tile_plane = e("floordiv", linear, c(input_plane))
    tile_offset = e("mod", linear, c(input_plane))
    tile_h = e("floordiv", tile_offset, c(width))
    tile_w = e("mod", tile_offset, c(width))
    copy = a.move("stage_four_input_planes", "x", "tile", transfer_bytes,
                  work_domains, copy_scope, source_indices=(src_plane, src_h, src_w),
                  dest_indices=(tile_plane, tile_h, tile_w),
                  role="TIR full 4-plane copy; native thread/vector mapping is separately retained")
    copy_node = next(node for node in a.nodes if node.id == copy)
    copy_work = replace(copy_node.work, incorporated_domains=incorporated,
                        actual_executions=c(transfer_execs))
    a.nodes[a.nodes.index(copy_node)] = replace(
        copy_node, address=replace(copy_node.address, mask=mask),
        destination_address=replace(copy_node.destination_address, mask=mask), work=copy_work)
    copy_loop = a.node("stage_copy_loop", "for", copy_scope, children=(copy,),
                       domain="copy_iters" if profile["mode"] == "one_bin_7x7" else "copy_rows")
    barrier = a.sync("shared_tile_ready", maca["barrier_lines"][0], ())
    barrier_node = next(node for node in a.nodes if node.id == barrier)
    a.nodes[a.nodes.index(barrier_node)] = replace(
        barrier_node, semantic_role="one CTA barrier after shared tile staging")

    a.sym("tir_output", "i64", "root", "parallel_output")
    a.domains.append(type(a.domains[0])(
        "tir_output_cells", "root", "parallel_group", "tir_output",
        c(profile["outputs_per_block"]), None, "TIR parallel output cell",
        "logical output domain maps onto native active lane/chunk coordinates; never multiply again by block threads",
        a.source_all()))
    if profile["mode"] == "one_bin_7x7":
        output_id = s("tx")
        output_body_scope = "root"
        children = _compute_body(a, profile, dtype, output_id, output_body_scope)
        body = a.node("compute_adaptive_output", "sequence", children=children)
        guard = e("lt", s("tx"), c(profile["outputs_per_block"]), dtype="bool")
        dispatch = a.node("active_output_lane", "if", children=(body,), condition=guard,
                          semantic_role="native threadIdx.x<4 owns TIR parallel(4) outputs")
        schedule = dispatch
    else:
        chunk_scope = a.scope("output_chunk_scope", "root", "loop")
        a.sym("output_chunk", "i64", chunk_scope, "loop")
        a.domain("output_chunks", chunk_scope, "serial", "output_chunk", 2,
                 "native_output_schedule", "128 first outputs then 16 active lanes; static upper loop is two")
        output_id = e("add", e("mul", s("output_chunk"), c(128)), s("tx"))
        children = _compute_body(a, profile, dtype, output_id, chunk_scope)
        body = a.node("compute_adaptive_output", "sequence", chunk_scope, children=children)
        guard = e("lt", output_id, c(profile["outputs_per_block"]), dtype="bool")
        active = a.node("active_output_lane", "if", chunk_scope, children=(body,), condition=guard,
                        semantic_role="native two-chunk predicate maps 128 threads to 144 distinct outputs")
        schedule = a.node("output_chunk_loop", "for", chunk_scope,
                          children=(active,), domain="output_chunks")

    body_root = a.node("adaptive_pool_body", "sequence",
                       children=(copy_loop, barrier, schedule))
    root = a.node("thread_region", "parallel", children=(body_root,), domain="threads")
    a.links.extend((
        Alignment("adaptive_public_views", "host_bound",
                  a.src("inputs", "/tensors/0") +
                  a.src("wrapper_operator_leaf", "AdaptiveMaxPool2dIndicesFwdOp returns value/index tuple") +
                  a.src("adaptive_maxpool2d_impl", "contiguous NC-HW reshape and NCHW output views"),
                  ("stage_four_input_planes", "store_adaptive_value", "store_adaptive_index"),
                  "public x aliases the contiguous NC-HW core view; value and int64 index outputs have separate public roots"),
        Alignment("tir_parallel_to_native_output", "lowered",
                  a.src("tir", "T.parallel(" + str(profile["outputs_per_block"]) + ")") +
                  a.src("compile_input", "native threadIdx.x and output chunk predicates") +
                  a.src("llvm", "selected kernel spatial SSA and stores"),
                  ("active_output_lane", "store_adaptive_value", "store_adaptive_index"),
                  "TIR output cells map to tx<4 for S1 or two native chunks (128+16 active lanes) for S2; this logical output extent is not multiplied by the physical thread domain"),
        Alignment("adaptive_shared_stage_and_sync", "multi_source_normalization", a.source_all(),
                  ("stage_four_input_planes", "shared_tile_ready", "read_adaptive_tap"),
                  "four input planes are copied to shared memory and made visible by exactly one CTA barrier"),
        Alignment("adaptive_bin_and_argmax", "multi_source_normalization", a.source_all(),
                  ("adaptive_kh_loop", "adaptive_kw_loop", "compare_adaptive_max",
                   "update_adaptive_max_value", "update_adaptive_max_index"),
                  "floor/ceil adaptive bin starts and compiled max extents are retained; FP32 NaN-or-strict-greater comparison updates value and flat index together"),
        Alignment("adaptive_invocation_output_size_unknown", "unknown",
                  a.src("invocation", "/constructor/output_size (not recorded)") +
                  a.src("tir", "compiled output buffer shapes and tap bounds"),
                  ("active_output_lane", "adaptive_kh_loop", "adaptive_kw_loop"),
                  "invocation output_size was not recorded; this case retains observed TIR output shape and does not synthesize the original constructor value"),
    ))

    ir = a.finish((root,), "adaptive_max_pool2d_indices")
    diagnostics = ir.diagnostics + (Diagnostic(
        "ADAPTIVE_MAXPOOL_OUTPUT_SIZE_UNKNOWN", "info",
        "original invocation output_size is absent; compiled output shapes and loop extents remain authoritative",
        ("tir_output_cells", "adaptive_kh_loop", "adaptive_kw_loop"),
        "records the missing invocation fact without altering extracted compiled geometry"),)
    ir = replace(ir, schema="ts-c500.execution-ir/1.3",
                 frontend_version="compiled-adaptive-max-pool2d-indices/1",
                 rule_versions=(RULE,), diagnostics=diagnostics)
    validate_ir(ir)

    features = ("adaptive_maxpool2d", profile["mode"], "fp32_nan_propagating_max",
                "flat_int64_indices", "four_plane_shared_stage", "one_cta_barrier",
                "nchw_public_flat_core_views")
    signature = (f"adaptive_maxpool2d_indices:{dtype}:{profile['input_hw']}->"
                 f"{profile['output_hw']}:{profile['bin_max_hw']}")
    refs = (a.source_all() + a.src("inputs", "/tensors/0") + a.src("invocation", "/constructor") +
            a.src("wrapper_operator_leaf", "AdaptiveMaxPool2dIndicesFwdOp") +
            a.src("adaptive_maxpool2d_impl", "AdaptiveMaxPool2dWithIndicesKernel"))
    rule = Rule(
        "m2.adaptive_max_pool2d_indices", "1", "family",
        SupportDomain(TARGET, (COMPILER,), (signature,), (dtype,), ("thread",), features),
        (dtype,), (dtype, "i64"),
        "ordered FP32 adaptive argmax; NaN-or-strict-greater updates value and per-plane flat int64 index",
        "public NCHW input and two independent NCHW outputs are bound through frozen operator/kernel source and actual host ABI",
        "four complete planes are staged into dynamic shared memory; exact storage transfer, input tap, value store and index store addresses remain explicit",
        "128 physical threads, logical TIR output cells, output chunking, vectorized copy width and serial adaptive taps are separate domains",
        "positive scalar/issued-byte projection under the registered fixed policy; no target timing or APE is read",
        refs, "implemented")
    registry = RuleRegistry()
    registry.register(rule)
    match = registry.match(StructuralFeatures(TARGET, COMPILER, signature, dtype, "thread", features, refs), "family")
    receipt = CatalogReceipt(
        "ts-c500.production-rules/3", match, "adaptive_max_pool2d_indices", features,
        (rule,), (), (),
        ("output_size is unknown in invocation metadata; actual TIR output geometry is retained",
         "synthetic CPU review covers original CTAs only and does not restore deleted inputs",
         "native lane/chunk predicates are retained separately from TIR logical output count"))
    return ir, receipt


def extract(bundle):
    try:
        data, profile = validate_sources(bundle)
    except (ValueError, KeyError, StopIteration, TypeError, IndexError) as error:
        raise __import__("tilesight.c500_prediction.compiler_frontend.parsers.static",
                         fromlist=["UnsupportedSyntax"]).UnsupportedSyntax(str(error)) from error
    return assemble(bundle, data, profile)
