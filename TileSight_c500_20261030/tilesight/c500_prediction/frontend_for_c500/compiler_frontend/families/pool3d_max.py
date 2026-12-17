"""Compiler-selected NaN-propagating MaxPool3d source tile and lowering."""
from dataclasses import replace

from .compiled import Assembly, DT, SIZE, c, e, s
from ..pool3d_max_contract import RULE, validate_sources
from ..production_rules import CatalogReceipt, COMPILER, TARGET
from ..rules import Rule, RuleRegistry, StructuralFeatures, SupportDomain
from ...execution_ir.schema import Alignment, Dependency, Diagnostic, Expr
from ...execution_ir.validation import validate_ir


def assemble(bundle, data, profile):
    by, tir, maca, host, llvm, resources = data
    a = Assembly(bundle, data)
    dtype = DT[tir["buffers"]["x"]["dtype"]]
    n, channels, _, _, _ = profile["public_shape"]
    out_public_shape = (n, channels, profile["output_depth"],
                        profile["output_spatial"], profile["output_width"])
    wrapper_sources = (a.src("inputs", "/tensors/0") +
                       a.src("wrapper_operator_leaf", "MaxPool3dFwdOp") +
                       a.src("pool3d_kernel", "_launch_max_pool3d reshape/view"))
    public_out = a.buffer("public_out", out_public_shape, dtype, "global",
                          "public_output", wrapper_sources)
    out = a.buf("out")
    a.buffers[a.buffers.index(out)] = replace(
        out, identity="kernel_output_view", alias_of="public_out", byte_offset=c(0),
        sources=out.sources + wrapper_sources)

    output_scope = a.scope("output_scope", "root", "loop")
    depth_scope = a.scope("depth_scope", output_scope, "loop")
    height_scope = a.scope("height_scope", depth_scope, "loop")
    width_scope = a.scope("width_scope", height_scope, "loop")
    a.sym("output_tile", "i64", output_scope, "loop")
    a.sym("kd", "i64", depth_scope, "loop")
    a.sym("kh", "i64", height_scope, "loop")
    a.sym("kw", "i64", width_scope, "loop")
    a.domain("native_output_tiles", output_scope, "serial", "output_tile", 4,
             "compiler_output_tile", "native C loop carries four independent TIR parallel outputs per thread")
    a.domain("depth_window", depth_scope, "serial", "kd", profile["window"][0],
             "kernel_depth", "actual T.grid depth tap")
    a.domain("height_window", height_scope, "serial", "kh", profile["window"][1],
             "kernel_height", "actual T.grid height tap")
    a.domain("width_window", width_scope, "serial", "kw", profile["window"][2],
             "kernel_width", "actual T.grid width tap")
    a.sym("pool_max_carry", "fp32", "root", "loop_carried")

    for ident, dt, lifetime in (
        ("pool_input", dtype, "one global source word per output and window tap"),
        ("pool_value", "fp32", "one promoted source tap value"),
        ("pool_output", dtype, "one completed maximum per logical output"),
    ):
        buf = a.buffer(ident, (1,), dt, "private")
        a.buffers[a.buffers.index(buf)] = replace(buf, lifetime=lifetime)
    run = a.buffer("pool_run", (1,), "fp32", "private")
    a.buffers[a.buffers.index(run)] = replace(
        run, lifetime="one FP32 ordered maximum state reset for every output tile")

    tile_index = e("add", e("mul", s("bx"), c(512)),
                   e("add", e("mul", s("output_tile"), c(128)), s("tx")))
    out_width = profile["output_width"]
    out_height = profile["output_spatial"]
    out_depth = profile["output_depth"]
    plane_row = e("floordiv", tile_index, c(out_width))
    ow = e("sub", tile_index, e("mul", plane_row, c(out_width)))
    depth_row = e("floordiv", plane_row, c(out_height))
    oh = e("sub", plane_row, e("mul", depth_row, c(out_height)))
    row = e("floordiv", depth_row, c(out_depth))
    od = e("sub", depth_row, e("mul", row, c(out_depth)))
    id_ = e("add", e("mul", od, c(profile["stride"][0])), s("kd"))
    ih = e("add", e("mul", oh, c(profile["stride"][1])), s("kh"))
    iw = e("add", e("mul", ow, c(profile["stride"][2])), s("kw"))

    initialize = a.math("initialize_pool_max", Expr("negative_infinity", "fp32"),
                        (), ("pool_run",), domains=("threads", "native_output_tiles"),
                        scope=output_scope, role="source T.infinity(float)*-1 initialization")
    load = a.move("load_pool_tap", "x", "pool_input", SIZE[dtype],
                  ("threads", "native_output_tiles", "depth_window", "height_window", "width_window"),
                  scope=width_scope, source_indices=(row, id_, ih, iw), dest_indices=(c(0),),
                  role="one input scalar per actual 3D window tap")
    promote = a.math("promote_pool_tap", e("cast", a.load("pool_input"), dtype="fp32"),
                     ("pool_input",), ("pool_value",),
                     domains=("threads", "native_output_tiles", "depth_window", "height_window", "width_window"),
                     scope=width_scope, role="source storage-to-FP32 conversion")
    value = a.load("pool_value")
    previous = a.load("pool_run")
    condition = e("or", e("isnan", value, dtype="bool"),
                   e("gt", value, previous, dtype="bool"), dtype="bool")
    update = a.math("update_pool_max", e("select", condition, value, previous, dtype="fp32"),
                    ("pool_value", "pool_run"), ("pool_run",),
                    domains=("threads", "native_output_tiles", "depth_window", "height_window", "width_window"),
                    scope=width_scope,
                    role="source NaN-propagating comparison; prior maximum carried in T.grid order")
    width_loop = a.node("pool_width_loop", "for", width_scope,
                        children=(load, promote, update), domain="width_window")
    height_loop = a.node("pool_height_loop", "for", height_scope,
                         children=(width_loop,), domain="height_window")
    depth_loop = a.node("pool_depth_loop", "for", depth_scope,
                        children=(height_loop,), domain="depth_window")
    round_value = a.math("round_pool_output", e("cast", a.load("pool_run"), dtype=dtype),
                         ("pool_run",), ("pool_output",),
                         domains=("threads", "native_output_tiles"), scope=output_scope,
                         role="source FP32-to-storage output conversion")
    store = a.move("store_pool_output", "pool_output", "out", SIZE[dtype],
                   ("threads", "native_output_tiles"), scope=output_scope,
                   source_indices=(c(0),), dest_indices=(row, od, oh, ow),
                   role="one public output per compiler-mapped TIR parallel index")
    each_output = a.node("one_output_tile", "sequence", output_scope,
                         children=(initialize, depth_loop, round_value, store))
    output_loop = a.node("native_output_loop", "for", output_scope, children=(each_output,),
                         domain="native_output_tiles")
    root = a.node("thread_region", "parallel", children=(output_loop,), domain="threads")
    a.deps.append(Dependency("max_window_carry", "carry", update, update,
                             "pool_max_carry", depth_loop, 1, a.source_all()))
    a.links.extend((
        Alignment("parallel_to_native_tile", "lowered", a.src("tir", "T.parallel(512), idx=bx*512+i") +
                  a.src("compile_input", "for i<4; output index=block*512+i*128+threadIdx.x") +
                  a.src("llvm", "complete output/input GEP graph"),
                  ("native_output_loop", "thread_region"),
                  "source i is represented once by serial native_output_tile*128 + tx; no 512-lane extent is multiplied again"),
        Alignment("public_ncdhw_core_binding", "host_bound", wrapper_sources,
                  ("load_pool_tap", "store_pool_output"),
                  "contiguous NCDHW input aliases flattened (N*C,D,H,W) core; output aliases the distinct NCDHW public root"),
        Alignment("full_compiled_pool_graph", "qualified_macro", a.source_all() +
                  a.src("pool3d_kernel", "_max_pool3d_kernel math implementation"),
                  tuple(n.id for n in a.nodes),
                  "shape/dtype-selected complete MACA token and LLVM SSA/CFG/address fixtures; no target timing or prediction data"),
        Alignment("invocation_window_fields", "unknown", a.src("invocation", "/constructor/kernel_size,ceil_mode") +
                  a.src("tir", "T.grid window extents and compiled output shape"),
                  ("pool_depth_loop", "pool_height_loop", "pool_width_loop"),
                  "invocation metadata omits kernel_size and ceil_mode; window extents come from actual TIR, and observed output geometry is checked against floor formula; original ceil_mode flag remains unknown"),
    ))
    ir = a.finish((root,), "max_pool3d_scalar_tile")
    ir = replace(ir, schema="ts-c500.execution-ir/1.3",
                 frontend_version="compiled-max-pool3d-scalar-tile/1", rule_versions=(RULE,),
                 diagnostics=ir.diagnostics + (Diagnostic(
                     "MAXPOOL3D_INVOCATION_FIELDS_UNKNOWN", "info",
                     "invocation omitted kernel_size and ceil_mode; compiled TIR provides window extents, and core output geometry matches floor projection; original ceil_mode flag is not reconstructed",
                     ("pool_depth_loop", "pool_height_loop", "pool_width_loop"),
                     "does not alter the admitted compiled geometry; do not treat it as invocation evidence"),))
    validate_ir(ir)
    features = ("single_core", "three_dimensional_fixed_window", "no_padding_or_mask",
                "nan_propagating_fp32_max", "four_output_tiles_per_thread", "complete_native_graph")
    signature = (f"maxpool3d:{dtype}:{profile['input_depth']}:{profile['input_spatial']}:"
                 f"{profile['window']}:{profile['stride']}")
    refs = a.source_all() + wrapper_sources
    rule = Rule("m2.max_pool3d_scalar_tile", "1", "family",
                SupportDomain(TARGET, (COMPILER,), (signature,), (dtype,), ("thread",), features),
                (dtype,), (dtype,),
                "ordered FP32 maximum with source NaN propagation and storage rounding",
                "public NCDHW and flattened NC-DHW aliases are bound from archived wrapper, input metadata and invocation",
                "one scalar global load per window tap; no padding, CTA shared staging or synchronization",
                "128 participating threads, four independent serial outputs/thread and the real nested tap domains",
                "positive scalar operation and issued-byte proxies; no target latency fitting",
                refs, "implemented")
    registry = RuleRegistry(); registry.register(rule)
    matched = registry.match(StructuralFeatures(TARGET, COMPILER, signature, dtype, "thread", features, refs), "family")
    receipt = CatalogReceipt("ts-c500.production-rules/3", matched,
                             "max_pool3d_scalar_tile", features, (rule,), (), (),
                             ("native compiler expansion is tied to an archived full C/LLVM graph fixture",
                              "source parallel output tile is normalized to 4 native outputs x 128 threads",
                              "bounded synthetic CPU witnesses do not restore deleted input tensors or certify final ISA/FTZ/physical cache traffic"))
    return ir, receipt


def extract(bundle):
    data, profile = validate_sources(bundle)
    return assemble(bundle, data, profile)
