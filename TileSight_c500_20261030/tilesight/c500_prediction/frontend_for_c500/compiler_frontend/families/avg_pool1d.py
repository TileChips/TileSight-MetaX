"""Shared-staged AvgPool1d with explicit edge fill and CTA synchronization."""
from dataclasses import replace

from .compiled import Assembly, DT, SIZE, c, e, s
from ..avg_pool1d_contract import RULE, validate_sources
from ..production_rules import CatalogReceipt, COMPILER, TARGET
from ..rules import Rule, RuleRegistry, StructuralFeatures, SupportDomain
from ...execution_ir.schema import Alignment, Dependency, Diagnostic, Unknown
from ...execution_ir.validation import validate_ir


def assemble(bundle, data, profile):
    by, tir, maca, host, llvm, resources = data
    a = Assembly(bundle, data)
    dtype = DT[tir["buffers"]["x"]["dtype"]]
    public_shape = profile["public_shape"]
    wrapper = (a.src("inputs", "/tensors/0") + a.src("wrapper_operator_leaf", "AvgPool1dFwdOp") +
               a.src("avgpool1d_impl", "AvgPool1dKernelBase.forward contiguous view"))
    public_out_shape = (public_shape[0], public_shape[1], profile["output_length"])
    a.buffer("public_out", public_out_shape, dtype, "global", "public_output", wrapper)
    out = a.buf("out")
    a.buffers[a.buffers.index(out)] = replace(out, alias_of="public_out", byte_offset=c(0),
        identity="kernel_output_view", sources=out.sources + wrapper)

    groups = profile["stage_groups"]
    taps = profile["kernel"]
    a.sym("v", "i64", "root", "lane"); a.sym("k", "i64", "root", "loop")
    a.sym("pool_total_carry", "fp32", "root", "loop_carried")
    a.domain("loader_threads", "root", "parallel_group", "tx", groups,
             "TIR_stage_parallel", "threadIdx.x lanes [0,groups) each own one contiguous 8-word shared group")
    a.domain("stage_vector", "root", "vector", "v", 8,
             "TIR_vectorized", "eight storage values form each native 16-byte staged vector")
    a.domain("output_lanes", "root", "parallel_group", "tx", 8,
             "TIR_output_parallel", "threadIdx.x lanes [0,8) each own one output")
    a.domain("kernel_taps", "root", "serial", "k", taps,
             "source_window", "actual AvgPool1d tap loop and ordered sum recurrence")
    for ident, dt, life in (("pool_input", dtype, "one shared tap in storage dtype"),
                            ("pool_value", "fp32", "one promoted shared tap"),
                            ("pool_output", dtype, "one rounded output word")):
        b = a.buffer(ident, (1,), dt, "private")
        a.buffers[a.buffers.index(b)] = replace(b, lifetime=life)

    origin = e("sub", e("mul", s("bx"), c(8 * profile["stride"])), c(8))
    tile_index = e("add", e("mul", s("tx"), c(8)), s("v"))
    source_index = e("add", origin, tile_index)
    load_stage = a.move("load_interior_stage_word", "x", "tile", SIZE[dtype],
                        ("loader_threads", "stage_vector"),
                        source_indices=(s("by"), source_index), dest_indices=(tile_index,),
                        role="interior TIR 8-wide copy group; generated MACA issues one 16-byte vector load")
    load_node = next(n for n in a.nodes if n.id == load_stage)
    load_stage_vec = a.node("load_interior_stage_vector", "vector", children=(load_stage,), domain="stage_vector")
    thread_group = e("lt", s("tx"), c(groups), dtype="bool")
    interior = e("and", e("gt", s("bx"), c(0), dtype="bool"),
                 e("lt", s("bx"), c(profile["grid"][0] - 1), dtype="bool"), dtype="bool")
    interior_load = a.node("interior_loader_threads", "if", children=(load_stage_vec,),
                            condition=thread_group,
                            semantic_role="interior CTA loads every full 8-word group from global x")
    interior_branch = a.node("interior_staging_path", "if", children=(interior_load,), condition=interior,
                             semantic_role="source bx>0 and bx<last interior fast path")

    zero = a.math("zero_edge_shared_word", e("cast", c(0.0, "fp32"), dtype=dtype),
                   (), ("tile",), domains=("loader_threads", "stage_vector"),
                   dest_indices=(tile_index,), role="edge path zero-fills the shared tile before conditional copies")
    zero_vec = a.node("zero_edge_vector", "vector", children=(zero,), domain="stage_vector")
    zero_group = a.node("edge_zero_loader_threads", "if", children=(zero_vec,), condition=thread_group,
                        semantic_role="the source zero fill is issued only by the first staging groups")
    barriers = sorted(maca["barrier_lines"])
    sync_edge = a.sync("edge_fill_barrier", barriers[0], (), "root")
    group_start = e("add", origin, e("mul", s("tx"), c(8)))
    group_end = e("add", origin, e("mul", e("add", s("tx"), c(1)), c(8)))
    valid_group = e("and", e("ge", group_start, c(0), dtype="bool"),
                     e("le", group_end, c(profile["input_length"]), dtype="bool"), dtype="bool")
    load_edge = a.move("load_edge_stage_word", "x", "tile", SIZE[dtype],
                       ("loader_threads", "stage_vector"),
                       source_indices=(s("by"), source_index), dest_indices=(tile_index,),
                       role="edge TIR 8-wide copy group; only whole in-bounds groups issue a 16-byte vector load")
    edge_load_node = next(n for n in a.nodes if n.id == load_edge)
    a.nodes[a.nodes.index(edge_load_node)] = replace(edge_load_node, work=replace(
        edge_load_node.work, actual_executions=Unknown(
            "first/last CTA issue only whole in-bounds source groups",
            "exact edge condition is retained; stage-group byte count varies by CTA")))
    load_edge_vec = a.node("load_edge_stage_vector", "vector", children=(load_edge,), domain="stage_vector")
    edge_copy_inner = a.node("edge_group_bounds", "if", children=(load_edge_vec,), condition=valid_group,
                             semantic_role="source group predicate requires the complete 8-word span inside input row")
    edge_copy = a.node("edge_loader_threads", "if", children=(edge_copy_inner,), condition=thread_group,
                       semantic_role="only participating leading threads issue admitted edge source groups")
    edge_branch = a.node("edge_staging_path", "if", children=(zero_group, sync_edge, edge_copy),
                         condition=e("not", interior, dtype="bool"),
                         semantic_role="source else path zeroes, synchronizes, conditionally copies whole groups")
    sync_ready = a.sync("shared_tile_ready", barriers[1], (), "root")

    head = 8 - profile["padding"]
    output_index = e("add", e("mul", s("bx"), c(8)), s("tx"))
    tap_index = e("add", c(head), e("add", e("mul", s("tx"), c(profile["stride"])), s("k")))
    init = a.math("initialize_output_sum", c(0.0, "fp32"), (), ("total",),
                  domains=("output_lanes",), dest_indices=(c(0),),
                  role="source initializes one FP32 accumulator per active output lane")
    read = a.move("load_pool_tap", "tile", "pool_input", SIZE[dtype],
                  ("output_lanes", "kernel_taps"), source_indices=(tap_index,), dest_indices=(c(0),),
                  role="one staged storage word per source tap; padding slots contain source zero")
    promote = a.math("promote_pool_tap", e("cast", a.load("pool_input"), dtype="fp32"),
                     ("pool_input",), ("pool_value",), domains=("output_lanes", "kernel_taps"),
                     dest_indices=(c(0),), role="source storage-to-FP32 cast")
    accumulate = a.math("accumulate_pool_sum", e("add", a.load("total", (c(0),)),
                              a.load("pool_value"), dtype="fp32"),
                        ("total", "pool_value"), ("total",), domains=("output_lanes", "kernel_taps"),
                        dest_indices=(c(0),), role="ordered source FP32 sum recurrence")
    tap_loop = a.node("pool_tap_loop", "for", children=(read, promote, accumulate), domain="kernel_taps")
    divisor = c(float(taps), "fp32")
    normalize = a.math("normalize_pool_mean", e("div", a.load("total", (c(0),)), divisor, dtype="fp32"),
                       ("total",), ("total",), domains=("output_lanes",), dest_indices=(c(0),),
                       role="source full-kernel divisor; zero padding is included in denominator")
    round_out = a.math("round_pool_output", e("cast", a.load("total", (c(0),)), dtype=dtype),
                       ("total",), ("pool_output",), domains=("output_lanes",), dest_indices=(c(0),),
                       role="source FP32-to-storage output conversion")
    store = a.move("store_pool_output", "pool_output", "out", SIZE[dtype],
                   ("output_lanes",), source_indices=(c(0),), dest_indices=(s("by"), output_index),
                   role="one output word per source output lane")
    output = a.node("output_lanes_guard", "if", children=(init, tap_loop, normalize, round_out, store),
                    condition=e("lt", s("tx"), c(8), dtype="bool"),
                    semantic_role="native output path executes only for the first eight hardware threads")
    a.deps.append(Dependency("avg_pool_tap_carry", "carry", accumulate, accumulate,
                             "pool_total_carry", tap_loop, 1, a.source_all()))
    root = a.node("thread_region", "parallel", children=(interior_branch, edge_branch,
                   sync_ready, output), domain="threads")
    a.links.extend((
        Alignment("dynamic_shared_layout", "lowered", a.src("tir", "tile shared.dyn shape") +
                  a.src("compile_input", "extern __shared__ tile[]") + a.src("actual_config", "/resources/dynamic_shared_memory_bytes"),
                  ("load_interior_stage_word", "load_edge_stage_word", "zero_edge_shared_word", "load_pool_tap"),
                  "TIR shared tile length and direct MCPTI bytes agree; eight words per staging thread; no per-thread multiplication of CTA allocation"),
        Alignment("cta_edge_sync_paths", "multi_source_normalization", a.src("tir", "interior/edge staging branch") +
                  a.src("compile_input", "conditional zero/copy and two __syncthreads sites") +
                  a.src("llvm", "two reachable barrier call sites"),
                  ("edge_fill_barrier", "shared_tile_ready"),
                  "interior CTA executes one barrier; edge CTA zero-fill path executes two; participants never multiply barrier rounds"),
        Alignment("staged_origin_and_output_map", "lowered", a.src("tir", "origin, tile indices, output row and lane") +
                  a.src("compile_input", "blockIdx.x/y and threadIdx.x affine GEPs") + a.src("llvm", "complete address graph"),
                  ("load_interior_stage_word", "load_edge_stage_word", "load_pool_tap", "store_pool_output"),
                  "origin=bx*(8*stride)-8; tap offset=8-padding+tx*stride+k; output=(by,bx*8+tx)"),
        Alignment("public_ncl_core_rows", "host_bound", wrapper,
                  ("load_interior_stage_word", "load_edge_stage_word", "store_pool_output"),
                  "contiguous NCL public input aliases (N*C,L) core; the public NCL output is a distinct root"),
    ))
    ir = a.finish((root,), "avg_pool1d_shared_stage")
    ir = replace(ir, schema="ts-c500.execution-ir/1.3",
                 frontend_version="compiled-avg-pool1d-shared-stage/1", rule_versions=(RULE,),
                 diagnostics=ir.diagnostics + (Diagnostic(
                     "AVGPOOL1D_INVOCATION_FIELDS_UNKNOWN", "info",
                     "invocation metadata omits kernel_size/count_include_pad; K is retained from TIR and compiled count_include_pad=true follows the hash-pinned selected SpatialKernel constructor",
                     ("pool_tap_loop", "normalize_pool_mean", "edge_staging_path"),
                     "these compile facts do not reconstruct the missing invocation fields"),))
    validate_ir(ir)
    features = ("shared_staged_avg_pool1d", "8_output_cta_tile", "vector8_source_staging",
                "edge_zero_fill", "one_interior_two_edge_barriers", "fp32_ordered_sum")
    signature = f"avgpool1d:{dtype}:{profile['input_length']}:{profile['output_length']}:{taps}:{profile['stride']}:{profile['padding']}"
    refs = a.source_all() + wrapper + a.src("avgpool1d_impl", "resolved AvgPool1dSpatialKernel") + a.src("actual_config", "/resources/dynamic_shared_memory_bytes")
    rule = Rule("m2.avg_pool1d_shared_stage", "1", "family",
                SupportDomain(TARGET, (COMPILER,), (signature,), (dtype,), ("thread",), features),
                (dtype,), (dtype,), "staged zero-padded FP32 accumulation over fixed tap count and storage cast",
                "NCL input/core aliases, output shape, constructor stride/padding, TIR tap count, shared bytes and C/LLVM bindings are hash-checked",
                "eight-word vector staging; exact bounds condition for edge group copies; shared zero fill on first/last CTA",
                "128 hardware threads, first N load threads, first eight output threads, vector width eight and serial taps stay separate",
                "positive bytes/scalar projection; CTA edge path and barriers are explicit; no latency fitting",
                refs, "implemented")
    registry = RuleRegistry(); registry.register(rule)
    matched = registry.match(StructuralFeatures(TARGET, COMPILER, signature, dtype, "thread", features, refs), "family")
    return ir, CatalogReceipt("ts-c500.production-rules/3", matched, "avg_pool1d_shared_stage", features,
        (rule,), (), (), ("TIR and constructor omit kernel_size/count_include_pad; compiled tap loop and divisor are direct facts",
        "edge byte groups are conditional and native vector transactions are not physical cacheline proofs",
        "CPU values are synthetic and do not restore removed original inputs"))


def extract(bundle):
    try:
        data, profile = validate_sources(bundle)
    except (ValueError, KeyError, StopIteration, TypeError, IndexError) as error:
        from ..parsers.static import UnsupportedSyntax
        raise UnsupportedSyntax(str(error)) from error
    return assemble(bundle, data, profile)
