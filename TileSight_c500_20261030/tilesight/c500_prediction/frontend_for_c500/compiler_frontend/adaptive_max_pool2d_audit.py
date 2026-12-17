"""Independent evidence/IR audit and bounded CPU witness for adaptive max-pool."""
import hashlib
import math

from .adaptive_max_pool2d_contract import RULE, validate_sources
from .cpu_memory_audit import Execution, quantize
from ..execution_ir.schema import Diagnostic, Expr, SourceRef
from ..execution_ir.validation import validate_ir
from ..unified_workflow.contracts import (AUDIT_VERSION, AuditLine, EvidenceAudit,
                                          validate_audit)

AUDITOR = "independent-adaptive-max-pool2d-values-indices/1"


def C(value, dtype="i64"):
    return Expr("const", dtype, value=value)


def S(name, dtype="i64"):
    return Expr("symbol", dtype, symbol=name)


def E(op, *args, dtype="i64"):
    return Expr(op, dtype, tuple(args))


def _refs(bundle, roles):
    result = []
    for role in roles:
        item = next((x for x in bundle.artifacts if x.role == role or x.id == role), None)
        if item is not None:
            result.append(SourceRef(item.id, item.receipt.sha256, item.role,
                                    "independent adaptive MaxPool2d evidence-to-IR review",
                                    "compile_00/jit_00", "static evidence with archived byte receipt"))
    return tuple(result)


def _linear_coordinates(value, width, area):
    offset = E("mod", value, C(area))
    return E("floordiv", value, C(area)), E("floordiv", offset, C(width)), E("mod", offset, C(width))


def _expected_stage(profile):
    if profile["mode"] == "one_bin_7x7":
        linear = E("add", E("mul", S("copy_i"), C(128)), S("tx"))
        mask = E("lt", E("add", E("mul", S("copy_i"), C(32)),
                         E("floordiv", S("tx"), C(4))), C(49), dtype="bool")
        count = 2
        domains = ("threads", "copy_iters")
        incorporated = ()
        bytes_per_site = 2
        actual = 196
    else:
        linear = E("add", E("mul", S("copy_i"), C(256)), E("mul", S("tx"), C(2)))
        mask = C(True, "bool")
        count = 4
        domains = ("threads", "copy_rows")
        incorporated = ("copy_vector",)
        bytes_per_site = 4
        actual = 49 * 128
    input_plane = math.prod(profile["input_hw"])
    src_plane = E("add", E("mul", S("bx"), C(4)), E("floordiv", linear, C(input_plane)))
    src_yx = _linear_coordinates(linear, profile["input_hw"][1], input_plane)[1:]
    tile_yx = src_yx
    tile_plane = E("floordiv", linear, C(input_plane))
    return ((src_plane, *src_yx), (tile_plane, *tile_yx), mask,
            domains, incorporated, bytes_per_site, actual, count)


def _output_linear(profile):
    if profile["mode"] == "one_bin_7x7":
        return S("tx"), "root", "active_output_lane"
    value = E("add", E("mul", S("output_chunk"), C(128)), S("tx"))
    return value, "output_chunk_scope", "active_output_lane"


def _expected_tap_and_store(profile):
    output, scope, _ = _output_linear(profile)
    out_h, out_w = profile["output_hw"]
    height, width = profile["input_hw"]
    outputs_per_plane = out_h * out_w
    plane = E("add", E("mul", S("bx"), C(4)), E("floordiv", output, C(outputs_per_plane)))
    out_linear = E("mod", output, C(outputs_per_plane))
    oh = E("floordiv", out_linear, C(out_w))
    ow = E("mod", out_linear, C(out_w))
    ih_start = E("floordiv", E("mul", oh, C(height)), C(out_h))
    iw_start = E("floordiv", E("mul", ow, C(width)), C(out_w))
    ih = E("add", ih_start, S("kh"))
    iw = E("add", iw_start, S("kw"))
    tile_plane = E("floordiv", output, C(outputs_per_plane))
    flat = E("add", E("mul", E("cast", ih, dtype="i32"), C(width, "i32"), dtype="i32"),
             E("cast", iw, dtype="i32"), dtype="i32")
    return output, scope, plane, oh, ow, tile_plane, ih, iw, ih_start, iw_start, flat


def _expected_first_index(profile, ih0, iw0):
    width = profile["input_hw"][1]
    return E("add", E("mul", E("cast", ih0, dtype="i32"), C(width, "i32"), dtype="i32"),
             E("cast", iw0, dtype="i32"), dtype="i32")


def _cpu_witness(ir, profile):
    dtype = "fp16" if profile["dtype"] == "float16" else "bf16"
    n, channels, height, width = profile["public_shape"]
    out_h, out_w = profile["output_hw"]
    output_plane = out_h * out_w

    def synthetic(index):
        if index % 257 == 0:
            return float("nan")
        if index % 131 == 0:
            return -math.inf
        return (((index * 17 + 9) % 23) - 11) / 8.0

    selected_ctas = tuple(dict.fromkeys((0, ir.stages[0].grid[0].value // 2,
                                         ir.stages[0].grid[0].value - 1)))
    records = []
    for bx in selected_ctas:
        execution = Execution(ir, {"public_x": synthetic}).run(bx=bx)
        value_cells = {key for key in execution.mem.cells if key[0] == "public_out"}
        index_cells = {key for key in execution.mem.cells if key[0] == "public_indices"}
        if (len(value_cells) != profile["outputs_per_block"] or
                len(index_cells) != profile["outputs_per_block"]):
            raise ValueError("CPU witness saw missing/extra value/index writes or aliased output roots")
        if any(key[0] == "public_x" for key in execution.mem.cells):
            raise ValueError("CPU witness observed a write through the input alias")
        checked, nan_outputs, tie_outputs = 0, 0, 0
        for out_id in range(profile["outputs_per_block"]):
            plane = bx * profile["planes_per_block"] + out_id // output_plane
            rem = out_id % output_plane
            oh, ow = divmod(rem, out_w)
            ih0 = oh * height // out_h
            ih1 = ((oh + 1) * height + out_h - 1) // out_h
            iw0 = ow * width // out_w
            iw1 = ((ow + 1) * width + out_w - 1) // out_w
            best_value = -math.inf
            best_index = ih0 * width + iw0
            tied = False
            saw_nan = False
            for ih in range(ih0, ih1):
                for iw in range(iw0, iw1):
                    linear = plane * height * width + ih * width + iw
                    value = quantize(synthetic(linear), dtype)
                    value = quantize(value, "fp32")
                    if math.isnan(value):
                        best_value, best_index, saw_nan = value, ih * width + iw, True
                    elif value == best_value:
                        tied = True
                    elif value > best_value:
                        best_value, best_index = value, ih * width + iw
            public_index = (plane // channels, plane % channels, oh, ow)
            expected_value = quantize(best_value, dtype)
            actual_value = execution.mem.read("public_out", public_index, {"bx": bx, "tx": 0})
            actual_index = execution.mem.read("public_indices", public_index, {"bx": bx, "tx": 0})
            values_match = (math.isnan(actual_value) and math.isnan(expected_value)) or actual_value == expected_value
            if not values_match or actual_index != best_index:
                raise ValueError("adaptive MaxPool2d CPU mismatch " + repr(
                    (bx, out_id, public_index, actual_value, expected_value, actual_index, best_index)))
            checked += 1
            nan_outputs += int(saw_nan)
            tie_outputs += int(tied)
        records.append({"cta_x": bx, "outputs_checked": checked,
                        "value_and_index_roots": ["public_out", "public_indices"],
                        "barrier_rounds": execution.barriers, "nan_outputs": nan_outputs,
                        "tie_outputs": tie_outputs})
    return {"status": "pass", "records": records,
            "scope": "first/middle/last original CTA; every active output, all adaptive-bin taps, value and flat-index stores; synthetic CPU input only"}


def audit(bundle, ir, alignment=()):
    nodes = {node.id: node for node in ir.nodes}
    buffers = {buffer.id: buffer for buffer in ir.buffers}
    domains = {domain.id: domain for domain in ir.domains}
    lines, diagnostics = [], []
    symbol = ir.stages[0].symbol if ir.stages else "adaptive_max_pool2d"

    def check(name, ok, detail, ids=(), roles=("tir", "compile_input", "llvm"), relation=None):
        covered = tuple(ids) if ids else tuple(nodes)
        lines.append(AuditLine(name, _refs(bundle, roles), symbol, detail,
                               "compiled execution fact", covered, relation,
                               "independent raw-source checks, typed IR invariants and bounded CPU reference",
                               "mapped" if ok else "conflict", "" if ok else detail))
        if not ok:
            diagnostics.append(Diagnostic("ADAPTIVE_MAXPOOL_" + name.upper(), "error", detail,
                                          covered, "blocks build/freeze/analyze"))

    try:
        validate_ir(ir)
        if tuple(alignment) != ir.alignments:
            raise ValueError("caller-supplied alignment differs from the IR")
        data, profile = validate_sources(bundle, reference_required=True)
        by, tir, maca, host, llvm, resources = data
        raw_roles = ("tir", "compile_input", "generated", "llvm", "host", "actual_config",
                     "inputs", "invocation", "resolved", "source_hashes",
                     "wrapper_operator_leaf", "adaptive_maxpool2d_impl")
        raw_bytes_ok = all(key in by and len(by[key].receipt.sha256) == 64 and
                           (not isinstance(by[key].payload, (str, bytes)) or
                            hashlib.sha256(by[key].payload.encode() if isinstance(by[key].payload, str)
                                           else by[key].payload).hexdigest() == by[key].receipt.sha256)
                           for key in raw_roles)
        identity_ok = (ir.schema == "ts-c500.execution-ir/1.3" and
                       ir.frontend_version == "compiled-adaptive-max-pool2d-indices/1" and
                       ir.rule_versions == (RULE,) and ir.fixture_kind == "compiler_extraction" and
                       ir.case_id == bundle.identity.case_id)
        check("archived_bytes_and_case_identity", raw_bytes_ok and identity_ok and
              all(key in by for key in raw_roles),
              "hash-pinned compiler, host, config, input and frozen wrapper/kernel bytes identify this exact case",
              roles=raw_roles)

        stage = ir.stages[0] if len(ir.stages) == 1 else None
        binding_ok = (stage is not None and stage.role == "core" and stage.ordinal == 0 and
                      stage.symbol == maca["symbol"] and stage.compile_instance == "compile_00/jit_00" and
                      tuple(f.value for f in stage.grid) == tir["grid"] and
                      tuple(f.value for f in stage.block) == tir["block"] == (128, 1, 1) and
                      stage.device_sha256 == by["binary"].receipt.sha256 and
                      stage.host_sha256 == by["host"].receipt.sha256 and
                      tuple((x.formal, x.actual, x.position, x.identity) for x in stage.bindings) ==
                      (("indices", "indices", 0, "kernel_output_view"),
                       ("out", "out", 1, "kernel_output_view"),
                       ("x", "x", 2, "kernel_view")) and
                      host["bindings"] == (("indices", "indices", 0), ("out", "out", 1), ("x", "x", 2)))
        check("actual_core_launch_and_host_binding", binding_ok,
              "actual binary/host pair binds independent values and int64-index outputs plus the public input view",
              stage.roots if stage else (),
              ("actual_config", "host", "binary", "compile_records", "jit_records", "tir", "inputs", "invocation"))

        n, channels, _height, _width = profile["public_shape"]
        out_h, out_w = profile["output_hw"]
        public_shape = (n, channels, out_h, out_w)
        alias_ok = (set(buffers) == set(tir["buffers"]) | {
                        "public_x", "public_out", "public_indices", "tap_storage", "tap_fp32",
                        "take_update", "rounded_value", "index64"} and
                    buffers["x"].identity == "kernel_view" and buffers["x"].alias_of == "public_x" and
                    buffers["x"].byte_offset.value == 0 and
                    buffers["public_x"].identity == "public_input" and buffers["public_x"].alias_of is None and
                    tuple(x.value for x in buffers["public_x"].shape) == profile["public_shape"] and
                    buffers["out"].identity == "kernel_output_view" and buffers["out"].alias_of == "public_out" and
                    buffers["indices"].identity == "kernel_output_view" and
                    buffers["indices"].alias_of == "public_indices" and
                    buffers["public_out"].alias_of is None and buffers["public_indices"].alias_of is None and
                    buffers["public_out"].id != buffers["public_indices"].id != buffers["public_x"].id and
                    tuple(x.value for x in buffers["public_out"].shape) == public_shape and
                    tuple(x.value for x in buffers["public_indices"].shape) == public_shape and
                    buffers["public_out"].storage_dtype == ("fp16" if profile["dtype"] == "float16" else "bf16") and
                    buffers["public_indices"].storage_dtype == "i64" and
                    buffers["out"].storage_dtype == buffers["x"].storage_dtype and
                    tuple(x.value for x in buffers["indices"].shape) == tuple(x.value for x in buffers["out"].shape))
        check("public_alias_shapes_and_output_roots", alias_ok,
              "contiguous NCHW input maps to NC-HW core; value and index outputs have separate NCHW backing and correct storage types",
              ("stage_four_input_planes", "store_adaptive_value", "store_adaptive_index"),
              ("inputs", "wrapper_operator_leaf", "adaptive_maxpool2d_impl", "tir", "host"))

        expected_domains = {
            "threads": ("threads", 128),
            "tir_output_cells": ("parallel_group", profile["outputs_per_block"]),
            "kh_taps": ("serial", profile["bin_max_hw"][0]),
            "kw_taps": ("serial", profile["bin_max_hw"][1]),
        }
        if profile["mode"] == "one_bin_7x7":
            expected_domains["copy_iters"] = ("serial", 2)
        else:
            expected_domains.update({"copy_rows": ("serial", 49), "copy_vector": ("vector", 2),
                                     "output_chunks": ("serial", 2)})
        domain_ok = set(domains) == set(expected_domains) and all(
            domains[key].kind == kind and isinstance(domains[key].extent, Expr) and
            domains[key].extent.value == extent for key, (kind, extent) in expected_domains.items())
        check("threads_outputs_vectors_and_serial_domains", domain_ok,
              "128 physical threads, logical TIR output cells, native copy vectors/chunks and adaptive serial taps remain separately represented",
              tuple(expected_domains))

        expected_ids = {"thread_region", "adaptive_pool_body", "stage_copy_loop", "stage_four_input_planes",
                        "shared_tile_ready", "active_output_lane", "compute_adaptive_output",
                        "initialize_adaptive_max_value", "initialize_adaptive_max_index",
                        "adaptive_kh_loop", "adaptive_kw_loop", "read_adaptive_tap",
                        "promote_adaptive_tap", "compare_adaptive_max", "update_adaptive_max_value",
                        "update_adaptive_max_index", "round_adaptive_value", "widen_adaptive_index",
                        "store_adaptive_value", "store_adaptive_index"}
        if profile["mode"] == "six_by_six_56_to_6":
            expected_ids |= {"output_chunk_loop"}
        tree_ok = (set(nodes) == expected_ids and stage is not None and stage.roots == ("thread_region",) and
                   nodes["thread_region"].kind == "parallel" and nodes["thread_region"].domain == "threads" and
                   nodes["thread_region"].children == ("adaptive_pool_body",) and
                   nodes["adaptive_pool_body"].children[0:2] == ("stage_copy_loop", "shared_tile_ready") and
                   nodes["adaptive_kh_loop"].children == ("adaptive_kw_loop",) and
                   nodes["adaptive_kw_loop"].children == ("read_adaptive_tap", "promote_adaptive_tap",
                       "compare_adaptive_max", "update_adaptive_max_value", "update_adaptive_max_index") and
                   nodes["compute_adaptive_output"].children == (
                       "initialize_adaptive_max_value", "initialize_adaptive_max_index", "adaptive_kh_loop",
                       "round_adaptive_value", "widen_adaptive_index", "store_adaptive_value", "store_adaptive_index"))
        check("complete_thread_copy_output_and_tap_tree", tree_ok,
              "thread staging/barrier, active output schedule, per-output initialization, nested taps, coupled argmax state and stores have one explicit ownership tree",
              tuple(sorted(expected_ids)))

        copy = nodes.get("stage_four_input_planes")
        expected_src, expected_dst, expected_mask, copy_domains, incorporated, bytes_per_site, actual, _count = _expected_stage(profile)
        copy_ok = (copy is not None and copy.kind == "read" and copy.address.buffer == "x" and
                   copy.address.indices == expected_src and copy.address.mask == expected_mask and
                   copy.destination_address.buffer == "tile" and
                   copy.destination_address.indices == expected_dst and
                   copy.destination_address.mask == expected_mask and
                   copy.work.unit == "bytes" and copy.work.per_invocation.value == bytes_per_site and
                   copy.work.domains == copy_domains and copy.work.incorporated_domains == incorporated and
                   isinstance(copy.work.actual_executions, Expr) and copy.work.actual_executions.value == actual)
        read_expected = _expected_tap_and_store(profile)
        output_linear, output_scope, guard_id = _output_linear(profile)
        _output, _scope, plane, oh, ow, tile_plane, ih, iw, _ih0, _iw0, _flat = read_expected
        tap_read = nodes.get("read_adaptive_tap")
        access_ok = (copy_ok and tap_read is not None and tap_read.kind == "read" and
                     tap_read.address.buffer == "tile" and
                     tap_read.address.indices == (tile_plane, ih, iw) and
                     tap_read.destination_address.buffer == "tap_storage" and
                     nodes["store_adaptive_value"].kind == "write" and
                     nodes["store_adaptive_value"].address.buffer == "rounded_value" and
                     nodes["store_adaptive_value"].destination_address.buffer == "out" and
                     nodes["store_adaptive_value"].destination_address.indices == (plane, oh, ow) and
                     nodes["store_adaptive_index"].kind == "write" and
                     nodes["store_adaptive_index"].address.buffer == "index64" and
                     nodes["store_adaptive_index"].destination_address.buffer == "indices" and
                     nodes["store_adaptive_index"].destination_address.indices == (plane, oh, ow) and
                     nodes[guard_id].condition == E("lt", output_linear, C(profile["outputs_per_block"]), dtype="bool"))
        check("shared_addresses_masks_and_distinct_stores", access_ok,
              "source-derived staging/tap/output addresses and S1/S2 lane masks map to their pinned buffer spaces and independent outputs",
              ("stage_four_input_planes", "read_adaptive_tap", guard_id,
               "store_adaptive_value", "store_adaptive_index"),
              ("tir", "compile_input", "llvm", "host", "inputs", "invocation", "adaptive_maxpool2d_impl"))

        expected_initial_index = _expected_first_index(profile, read_expected[8], read_expected[9])
        math_ok = (nodes["initialize_adaptive_max_value"].expression.op == "negative_infinity" and
                   nodes["initialize_adaptive_max_index"].expression == expected_initial_index and
                   nodes["promote_adaptive_tap"].expression.op == "cast" and
                   nodes["promote_adaptive_tap"].expression.dtype == "fp32" and
                   nodes["compare_adaptive_max"].expression.op == "or" and
                   nodes["compare_adaptive_max"].expression.args[0].op == "isnan" and
                   nodes["compare_adaptive_max"].expression.args[1].op == "gt" and
                   nodes["update_adaptive_max_value"].expression.op == "select" and
                   nodes["update_adaptive_max_index"].expression.op == "select" and
                   nodes["round_adaptive_value"].expression.op == "cast" and
                   nodes["round_adaptive_value"].expression.dtype == buffers["out"].storage_dtype and
                   nodes["widen_adaptive_index"].expression.op == "cast" and
                   nodes["widen_adaptive_index"].expression.dtype == "i64")
        check("argmax_math_index_precision_and_rounding", math_ok,
              "FP32 ordered NaN-propagating maximum and paired flat index update precede the storage cast and int64 public index",
              ("initialize_adaptive_max_value", "initialize_adaptive_max_index", "compare_adaptive_max",
               "update_adaptive_max_value", "update_adaptive_max_index", "round_adaptive_value",
               "widen_adaptive_index"))

        unknown_invocation = (profile["invocation_output_size"] == "unknown_not_recorded" and
                              any(d.code == "ADAPTIVE_MAXPOOL_OUTPUT_SIZE_UNKNOWN" and
                                  d.severity == "info" for d in ir.diagnostics))
        check("missing_output_size_is_not_inferred", unknown_invocation,
              "constructor output_size stays unknown while the TIR output shape remains a separate compiled fact",
              ("active_output_lane",), ("invocation", "tir"))

        expected_dependencies = {
            ("update_adaptive_max_value", "update_adaptive_max_value", "max_carry", "adaptive_kw_loop", 1),
            ("update_adaptive_max_value", "update_adaptive_max_value", "max_carry", "adaptive_kh_loop", 1),
            ("update_adaptive_max_index", "update_adaptive_max_index", "index_carry", "adaptive_kw_loop", 1),
            ("update_adaptive_max_index", "update_adaptive_max_index", "index_carry", "adaptive_kh_loop", 1),
        }
        actual_dependencies = {(d.source, d.target, d.value, d.loop, d.distance) for d in ir.dependencies}
        sync_nodes = [node for node in ir.nodes if node.kind == "sync"]
        sync_ok = (len(sync_nodes) == 1 and sync_nodes[0].id == "shared_tile_ready" and
                   sync_nodes[0].sync.kind == "barrier" and sync_nodes[0].sync.scope == "cta" and
                   sync_nodes[0].sync.participants == ("threads",) and
                   sync_nodes[0].work.unit == "barrier_rounds" and
                   sync_nodes[0].work.domains == () and
                   isinstance(sync_nodes[0].work.actual_executions, Expr) and
                   sync_nodes[0].work.actual_executions.value == 1 and
                   len(maca["barrier_lines"]) == 1)
        carry_ok = (actual_dependencies == expected_dependencies and sync_ok)
        check("paired_value_index_carries_and_collective_rounds", carry_ok,
              "value and index recurrences span both bin loops; one CTA barrier is counted as one round, not 128 participant calls",
              ("adaptive_kw_loop", "adaptive_kh_loop", "update_adaptive_max_value",
               "update_adaptive_max_index", "shared_tile_ready"),
              ("tir", "compile_input", "llvm", "actual_config"))

        parsed = [(fn["symbol"], fn["parameters"], tuple(fn["blocks"]),
                   [(ins["id"], ins["result"], ins["opcode"], ins["representation_type"],
                     ins["operands"], ins["successors"], ins["callees"], ins["block"],
                     ins["text"], str(ins["line"])) for ins in fn["instructions"]])
                  for fn in llvm["reachable"]]
        retained = [(fn.symbol, fn.parameters, tuple(fn.blocks),
                     [(ins.id, ins.result, ins.opcode, ins.representation_type,
                       ins.operands, ins.successors, ins.callees, ins.block,
                       ins.expression_syntax, ins.source.locator)
                      for ins in fn.instructions]) for fn in ir.native_functions]
        check("reachable_llvm_graph_retained_once", retained == parsed and
              ir.excluded_functions == llvm["excluded_functions"],
              "selected LLVM SSA/CFG is retained once and associated with the same binary/host compile instance",
              ("thread_region",), ("llvm", "binary", "compile_input"),
              "TIR/MACA/LLVM annotate one execution IR and never add three work ledgers")

        if not diagnostics:
            cpu = _cpu_witness(ir, profile)
            check("bounded_value_and_index_cpu_reference", cpu["status"] == "pass",
                  "every active output/tap of first, middle and last CTA matches independent synthetic max/index semantics",
                  ("stage_four_input_planes", "read_adaptive_tap", "update_adaptive_max_value",
                   "update_adaptive_max_index", "store_adaptive_value", "store_adaptive_index"),
                  ("inputs", "tir", "compile_input", "llvm"))
    except Exception as error:
        diagnostics.append(Diagnostic("ADAPTIVE_MAXPOOL_AUDIT_EXCEPTION", "error",
                                      type(error).__name__ + ": " + str(error),
                                      tuple(nodes), "independent audit failed"))
        lines.append(AuditLine("unexpected_failure", _refs(bundle, ("tir", "compile_input", "llvm")),
                               symbol, "independent review", "audit failure", tuple(nodes), None,
                               "exception capture", "conflict", str(error)))

    result = EvidenceAudit(AUDIT_VERSION,
                           "pass" if not diagnostics and all(line.status == "mapped" for line in lines) else "failed",
                           AUDITOR,
                           "independent static source/IR review and synthetic CPU memory evaluator; no target analysis",
                           tuple(lines), tuple(diagnostics),
                           "public aliases, dual outputs, shared copy/mask, output mapping, adaptive taps, argmax carries, one barrier and LLVM graph")
    validate_audit(result)
    return result
