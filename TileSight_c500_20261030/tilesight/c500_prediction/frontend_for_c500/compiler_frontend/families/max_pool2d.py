"""Compiled two-stage MaxPool2d tile adapter for the registered S1/S2 shapes."""
from dataclasses import replace

from .compiled import Assembly, DT, SIZE, c, e, s
from ..max_pool2d_contract import RULE, validate_sources
from ..production_rules import CatalogReceipt, COMPILER, TARGET
from ..rules import Rule, RuleRegistry, StructuralFeatures, SupportDomain
from ...execution_ir.schema import Alignment, Dependency, Diagnostic, Expr, Unknown
from ...execution_ir.validation import validate_ir


def assemble(bundle, data, profile):
    by, tir, maca, host, llvm, resources = data
    a = Assembly(bundle, data)
    dtype = DT[tir["buffers"]["x"]["dtype"]]
    n, channels, height, width = profile["public_shape"]
    out_h, out_w = profile["output_hw"]
    tile_h, tile_w = profile["tile_hw"]
    kh, kw = profile["kernel"]
    sh, sw = profile["stride"]
    ph, pw = profile["padding"]
    rows = profile["rows"]
    wrapper = (a.src("inputs", "/tensors/0") +
               a.src("wrapper_operator_leaf", "MaxPool2dFwdOp") +
               a.src("maxpool2d_impl", "_launch_max_pool2d reshape/view"))

    public_out_shape = (n, channels, out_h, out_w)
    public_out = a.buffer("public_out", public_out_shape, dtype, "global",
                          "public_output", wrapper)
    out = a.buf("out")
    a.buffers[a.buffers.index(out)] = replace(
        out, identity="kernel_output_view", alias_of="public_out", byte_offset=c(0),
        sources=out.sources + wrapper)

    # The 256 TIR parallel indices are exactly the 256 hardware participants.
    # Each participant then computes a compiler-visible 4x2 serial output tile.
    stage_row_scope = a.scope("stage_row_scope", "root", "loop")
    stage_col_scope = a.scope("stage_col_scope", stage_row_scope, "loop")
    pair_scope = a.scope("horizontal_pair_scope", stage_row_scope, "loop")
    horizontal_tap_scope = a.scope("horizontal_tap_scope", pair_scope, "loop")
    output_h_scope = a.scope("output_h_scope", "root", "loop")
    output_w_scope = a.scope("output_w_scope", output_h_scope, "loop")
    vertical_tap_scope = a.scope("vertical_tap_scope", output_w_scope, "loop")

    for name, scope in (("r", stage_row_scope), ("t", stage_col_scope),
                        ("j", pair_scope), ("kw", horizontal_tap_scope),
                        ("a", output_h_scope), ("j_1", output_w_scope),
                        ("kh", vertical_tap_scope)):
        a.sym(name, "i64", scope, "loop")
    a.domain("stage_rows", stage_row_scope, "serial", "r", profile["band_hw"][0],
             "staged_input_rows", "TIR staged row loop, reused for two horizontal outputs")
    a.domain("stage_columns", stage_col_scope, "serial", "t", profile["band_hw"][1],
             "staged_input_columns", "TIR staged column loop with explicit edge fill")
    a.domain("horizontal_outputs", pair_scope, "serial", "j", tile_w,
             "native_horizontal_outputs", "two outputs share the staged horizontal band")
    a.domain("horizontal_window", horizontal_tap_scope, "serial", "kw", kw - 1,
             "horizontal_window_tail", "ordered taps after the first staged value")
    a.domain("output_rows", output_h_scope, "serial", "a", tile_h,
             "native_vertical_outputs", "four output rows per hardware participant")
    a.domain("output_columns", output_w_scope, "serial", "j_1", tile_w,
             "native_horizontal_outputs", "two output columns per hardware participant")
    a.domain("vertical_window", vertical_tap_scope, "serial", "kh", kh - 1,
             "vertical_window_tail", "ordered taps after the first staged value")
    a.sym("horizontal_max_carry", "fp32", horizontal_tap_scope, "loop_carried")
    a.sym("vertical_max_carry", "fp32", vertical_tap_scope, "loop_carried")

    # These are compiler logical values, not a claim about physical registers.
    for ident, shape, dt, life in (
        ("pool_input", (1,), dtype, "one boundary-masked source tap"),
        ("pool_output", (1,), dtype, "one completed output before its global store"),
    ):
        b = a.buffer(ident, shape, dt, "private")
        a.buffers[a.buffers.index(b)] = replace(b, lifetime=life)
    for ident in ("run", "run_1"):
        b = a.buf(ident)
        a.buffers[a.buffers.index(b)] = replace(
            b, lifetime="FP32 ordered max state, reset for each corresponding output")

    tile_index = e("add", e("mul", s("bx"), c(256)), s("tx"))
    tiles_per_row = out_w // tile_w
    tile_rows = out_h // tile_h
    tile_row = e("floordiv", tile_index, c(tiles_per_row))
    tile_col = e("sub", tile_index, e("mul", tile_row, c(tiles_per_row)))
    row = e("floordiv", tile_row, c(tile_rows))
    tile_y = e("sub", tile_row, e("mul", row, c(tile_rows)))
    ih = e("add", e("sub", e("mul", e("mul", tile_y, c(tile_h)), c(sh)), c(ph)), s("r"))
    iw = e("add", e("sub", e("mul", e("mul", tile_col, c(tile_w)), c(sw)), c(pw)), s("t"))
    in_bounds = e("and", e("and", e("ge", ih, c(0), dtype="bool"),
                          e("lt", ih, c(height), dtype="bool"), dtype="bool"),
                  e("and", e("ge", iw, c(0), dtype="bool"),
                    e("lt", iw, c(width), dtype="bool"), dtype="bool"), dtype="bool")

    load = a.move("load_pool_tap", "x", "pool_input", SIZE[dtype],
                  ("threads", "stage_rows", "stage_columns"), stage_col_scope,
                  source_indices=(row, ih, iw), dest_indices=(c(0),),
                  role="one source tap; only in-bounds coordinates issue a value")
    load_node = next(node for node in a.nodes if node.id == load)
    a.nodes[a.nodes.index(load_node)] = replace(
        load_node, address=replace(load_node.address, mask=in_bounds))
    band_value = e("select", in_bounds,
                   e("cast", a.load("pool_input"), dtype=dtype),
                   e("cast", Expr("negative_infinity", "fp32"), dtype=dtype), dtype=dtype)
    fill_band = a.math("fill_staged_band", band_value, ("pool_input",), ("band",),
                        domains=("threads", "stage_rows", "stage_columns"),
                        scope=stage_col_scope,
                        dest_indices=(s("t"),),
                        role="masked edge taps become storage negative infinity")
    load_node = next(node for node in a.nodes if node.id == load)
    if ph or pw:
        load_node = next(node for node in a.nodes if node.id == load)
        a.nodes[a.nodes.index(load_node)] = replace(
            load_node, work=replace(load_node.work,
                actual_executions=Unknown("CTA edge predicates suppress some staged reads",
                                          "the projection charges the full candidate domain; exact physical masked-load activity is not a measured count")))
    staged_column_loop = a.node("stage_column_loop", "for", stage_col_scope,
                                children=(load, fill_band), domain="stage_columns")

    first_index = e("add", e("mul", s("j"), c(2)), c(0))
    initialize_h = a.math("initialize_horizontal_max", e("cast", a.load("band", (first_index,)), dtype="fp32"),
                          ("band",), ("run",), domains=("threads", "stage_rows", "horizontal_outputs"),
                          scope=pair_scope, role="ordered first horizontal candidate")
    horizontal_value = e("cast", a.load("band", (e("add", e("mul", s("j"), c(2)),
                                                        e("add", s("kw"), c(1))),)), dtype="fp32")
    horizontal_previous = a.load("run")
    horizontal_condition = e("or", e("isnan", horizontal_value, dtype="bool"),
                              e("gt", horizontal_value, horizontal_previous, dtype="bool"), dtype="bool")
    update_h = a.math("update_horizontal_max",
                      e("select", horizontal_condition, horizontal_value, horizontal_previous, dtype="fp32"),
                      ("band", "run"), ("run",),
                      domains=("threads", "stage_rows", "horizontal_outputs", "horizontal_window"),
                      scope=horizontal_tap_scope,
                      role="source NaN-propagating ordered horizontal maximum")
    horizontal_loop = a.node("horizontal_tap_loop", "for", horizontal_tap_scope,
                             children=(update_h,), domain="horizontal_window")
    across_index = e("add", e("mul", s("r"), c(2)), s("j"))
    save_across = a.math("save_horizontal_max", a.load("run"), ("run",), ("across",),
                         domains=("threads", "stage_rows", "horizontal_outputs"),
                         scope=pair_scope, dest_indices=(across_index,),
                         role="one FP32 intermediate per staged row/output column")
    horizontal_pair_loop = a.node("horizontal_pair_loop", "for", pair_scope,
                                  children=(initialize_h, horizontal_loop, save_across),
                                  domain="horizontal_outputs")
    stage_row_loop = a.node("stage_row_loop", "for", stage_row_scope,
                            children=(staged_column_loop, horizontal_pair_loop),
                            domain="stage_rows")

    across_base = e("add", e("mul", s("a"), c(tile_w * 2)), s("j_1"))
    initialize_v = a.math("initialize_vertical_max", a.load("across", (across_base,)),
                          ("across",), ("run_1",),
                          domains=("threads", "output_rows", "output_columns"),
                          scope=output_w_scope, role="ordered first vertical candidate")
    vertical_index = e("add", across_base, e("mul", e("add", s("kh"), c(1)), c(tile_w)))
    vertical_value = a.load("across", (vertical_index,))
    vertical_previous = a.load("run_1")
    vertical_condition = e("or", e("isnan", vertical_value, dtype="bool"),
                            e("gt", vertical_value, vertical_previous, dtype="bool"), dtype="bool")
    update_v = a.math("update_vertical_max",
                      e("select", vertical_condition, vertical_value, vertical_previous, dtype="fp32"),
                      ("across", "run_1"), ("run_1",),
                      domains=("threads", "output_rows", "output_columns", "vertical_window"),
                      scope=vertical_tap_scope,
                      role="source NaN-propagating ordered vertical maximum")
    vertical_loop = a.node("vertical_tap_loop", "for", vertical_tap_scope,
                           children=(update_v,), domain="vertical_window")
    round_output = a.math("round_pool_output", e("cast", a.load("run_1"), dtype=dtype),
                          ("run_1",), ("pool_output",),
                          domains=("threads", "output_rows", "output_columns"),
                          scope=output_w_scope, role="source FP32-to-storage output conversion")
    oh = e("add", e("mul", tile_y, c(tile_h)), s("a"))
    ow = e("add", e("mul", tile_col, c(tile_w)), s("j_1"))
    store_output = a.move("store_pool_output", "pool_output", "out", SIZE[dtype],
                          ("threads", "output_rows", "output_columns"), output_w_scope,
                          source_indices=(c(0),), dest_indices=(row, oh, ow),
                          role="one distinct core output, aliased to the public NCHW result")
    output_column_loop = a.node("output_column_loop", "for", output_w_scope,
                                children=(initialize_v, vertical_loop, round_output, store_output),
                                domain="output_columns")
    output_row_loop = a.node("output_row_loop", "for", output_h_scope,
                             children=(output_column_loop,), domain="output_rows")
    body = a.node("pool2d_body", "sequence", children=(stage_row_loop, output_row_loop))
    root = a.node("thread_region", "parallel", children=(body,), domain="threads")

    a.deps.extend((
        Dependency("horizontal_ordered_carry", "carry", update_h, update_h,
                   "horizontal_max_carry", horizontal_loop, 1, a.source_all()),
        Dependency("vertical_ordered_carry", "carry", update_v, update_v,
                   "vertical_max_carry", vertical_loop, 1, a.source_all()),
    ))
    all_nodes = tuple(node.id for node in a.nodes)
    a.links.extend((
        Alignment("tir_parallel_to_hardware_thread", "lowered",
                  a.src("tir", "T.parallel(256), idx=bx*256+i") +
                  a.src("compile_input", "blockIdx.x/threadIdx.x 256-participant tile mapping") +
                  a.src("llvm", "complete spatial coordinate and memory graph"),
                  ("thread_region",),
                  "each TIR parallel i is represented by one threadIdx.x; four-by-two outputs remain explicit serial domains"),
        Alignment("public_nchw_to_nchw_hw", "host_bound", wrapper,
                  ("load_pool_tap", "store_pool_output"),
                  "public NCHW x aliases core (N*C,H,W); core out aliases separate public (N,C,OH,OW) backing"),
        Alignment("edge_mask_and_value", "multi_source_normalization",
                  a.src("tir", "ih/iw bounds, clamped input address, negative-infinity else") +
                  a.src("compile_input", "native edge predicate and negative infinity") +
                  a.src("llvm", "selected compiled kernel control/dataflow"),
                  ("load_pool_tap", "fill_staged_band"),
                  "out-of-range input taps do not issue reads and contribute storage negative infinity"),
        Alignment("ordered_two_axis_max", "multi_source_normalization", a.source_all(),
                  ("update_horizontal_max", "update_vertical_max"),
                  "TIR/MACA preserve ordered horizontal then vertical reductions; NaN-propagating comparison is represented once per tap"),
        Alignment("invocation_window_fields", "unknown", a.src("invocation", "/constructor/kernel_size,ceil_mode") +
                  a.src("tir", "r/t and kh/kw extents plus output geometry"),
                  ("stage_row_loop", "stage_column_loop", "horizontal_tap_loop", "vertical_tap_loop"),
                  "constructor omits kernel_size and ceil_mode; extents come from TIR and are tied to archived compiler hashes; original ceil_mode flag remains unknown"),
    ))
    ir = a.finish((root,), "max_pool2d_two_stage")
    diagnostics = ir.diagnostics + (Diagnostic(
        "MAXPOOL2D_INVOCATION_FIELDS_UNKNOWN", "info",
        "actual invocation omitted kernel_size and ceil_mode; frozen TIR/native loop extents and observed geometry are retained without relabeling them as invocation fields",
        ("stage_row_loop", "stage_column_loop", "horizontal_tap_loop", "vertical_tap_loop"),
        "original high-level flags remain unknown"),)
    ir = replace(ir, schema="ts-c500.execution-ir/1.3",
                 frontend_version="compiled-max-pool2d-two-stage/1",
                 rule_versions=(RULE,), diagnostics=diagnostics)
    validate_ir(ir)
    features = ("single_core", "two_dimensional_window", "masked_negative_infinity_edges",
                "nan_propagating_fp32_max", "four_by_two_outputs_per_thread",
                "ordered_horizontal_then_vertical", "no_shared_or_barriers")
    signature = (f"maxpool2d:{dtype}:{height}x{width}:{out_h}x{out_w}:"
                 f"{profile['kernel']}:{profile['stride']}:{profile['padding']}")
    refs = a.source_all() + wrapper
    rule = Rule("m2.max_pool2d_tiled_nan", "1", "family",
                SupportDomain(TARGET, (COMPILER,), (signature,), (dtype,), ("thread",), features),
                (dtype,), (dtype,),
                "ordered FP32 NaN-propagating 2D maximum with storage rounding",
                "public NCHW/core NC-HW alias and distinct output backing proven from frozen wrapper and metadata",
                "one scalar source load per in-bounds staged band value; edges use negative infinity; no shared staging or synchronization",
                "256 participants each own one 4x2 output tile; staging and both ordered tap tails remain separate serial domains",
                "positive scalar/issued-byte proxies with full candidate masked-load envelope; no target latency use",
                refs, "implemented")
    registry = RuleRegistry(); registry.register(rule)
    matched = registry.match(StructuralFeatures(TARGET, COMPILER, signature, dtype, "thread", features, refs), "family")
    receipt = CatalogReceipt("ts-c500.production-rules/3", matched, "max_pool2d_two_stage",
                             features, (rule,), (), (),
                             ("window extents derive from archived TIR and source hashes, not target timings",
                              "TIR parallel i maps one-to-one to 256 hardware threads; native a/j loops own eight outputs",
                              "CPU synthetic witnesses cover boundary and interior CTA coordinates; no original inputs or physical cache traffic are claimed"))
    return ir, receipt


def extract(bundle):
    data, profile = validate_sources(bundle)
    return assemble(bundle, data, profile)
