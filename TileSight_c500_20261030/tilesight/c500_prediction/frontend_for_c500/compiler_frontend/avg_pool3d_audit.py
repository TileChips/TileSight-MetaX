"""Independent AST/IR and bounded synthetic CPU audit for AvgPool3d."""
import math
from .avg_pool3d_contract import validate_sources
from .cpu_memory_audit import Execution, quantize
from ..execution_ir.schema import Diagnostic, SourceRef
from ..execution_ir.validation import validate_ir
from ..unified_workflow.contracts import (AUDIT_VERSION, AuditLine, EvidenceAudit,
                                          validate_audit)

AUDITOR = "independent-avg-pool3d-source-ir/1"
SIZE = {"fp16": 2, "bf16": 2, "fp32": 4, "i64": 8, "i32": 4}


def _refs(bundle, keys):
    result = []
    for key in keys:
        item = next((a for a in bundle.artifacts if a.id == key or a.role == key), None)
        if item is not None:
            result.append(SourceRef(item.id, item.receipt.sha256, item.role,
                                    "independent AvgPool3d audit", "compile_00/jit_00",
                                    "static source/compile evidence"))
    return tuple(result)


def _cpu_witness(ir, profile):
    dtype = "fp16" if profile["dtype"] == "float16" else "bf16"
    n, channels, d_in, h_in, w_in = profile["public_shape"]
    out_d, out_h, out_w = profile["output_dhw"]

    def synthetic(index):
        if index % 127 == 0:
            return -0.0
        return (((index * 17 + 9) % 251) - 125) / 29.0

    records = []
    for bx in (0, ir.stages[0].grid[0].value - 1):
        execution = Execution(ir, {"public_x": synthetic}).run(bx=bx)
        output_cells = {key for key in execution.mem.cells if key[0] == "public_out"}
        input_writes = {key for key in execution.mem.cells if key[0] == "public_x"}
        expected_cells = 4 * 256 if profile["mode"] == "wide_four_output" else max(
            0, min(256, profile["core_output"][0] * out_d * out_h * out_w - bx * 256))
        if len(output_cells) != expected_cells or input_writes:
            raise ValueError("CPU witness saw missing/extra output or a write through input alias")
        checked = 0
        for tx in range(ir.stages[0].block[0].value):
            if profile["mode"] == "wide_four_output":
                i = bx * 256 + tx
                plane_row, run_col = divmod(i, out_w // 4)
                depth_row, oh = divmod(plane_row, out_h)
                row, od = divmod(depth_row, out_d)
                for j in range(4):
                    ow = run_col * 4 + j
                    total = 0.0
                    for kd in range(2):
                        for kh in range(2):
                            for kw in range(2):
                                linear = (((row * d_in + od * 2 + kd) * h_in + oh * 2 + kh) * w_in + run_col * 8 + j * 2 + kw)
                                word = quantize(synthetic(linear), dtype)
                                total = quantize(total + quantize(word, "fp32"), "fp32")
                    expected = quantize(quantize(total / 8.0, "fp32"), dtype)
                    index = (row // channels, row % channels, od, oh, ow)
                    actual = execution.mem.read("public_out", index, {"bx": bx, "tx": tx})
                    if actual != expected:
                        raise ValueError("wide AvgPool3d value mismatch " + repr((bx, tx, j, index, actual, expected)))
                    checked += 1
            else:
                idx = bx * 256 + tx
                total_n = profile["core_output"][0] * out_d * out_h * out_w
                if idx >= total_n:
                    continue
                row, od, oh, ow = _coords(idx, profile)
                starts = (od * 2 - 1, oh * 2 - 1, ow * 2 - 1)
                sizes = (d_in, h_in, w_in)
                total = 0.0
                divisor = 0
                for kd in range(2):
                    for kh in range(3):
                        for kw in range(3):
                            pos = (starts[0] + kd, starts[1] + kh, starts[2] + kw)
                            if all(0 <= q < size for q, size in zip(pos, sizes)):
                                linear = (((row * d_in + pos[0]) * h_in + pos[1]) * w_in + pos[2])
                                word = quantize(synthetic(linear), dtype)
                                total = quantize(total + quantize(word, "fp32"), "fp32")
                                divisor += 1
                expected = quantize(quantize(total / max(divisor, 1), "fp32"), dtype)
                index = (row // channels, row % channels, od, oh, ow)
                actual = execution.mem.read("public_out", index, {"bx": bx, "tx": tx})
                if actual != expected:
                    raise ValueError("padded AvgPool3d value mismatch " + repr((bx, tx, index, actual, expected)))
                checked += 1
        records.append({"cta": bx, "checked_outputs": checked, "public_writes": expected_cells,
                        "threads": ir.stages[0].block[0].value, "input_writes": 0})
    return {"status": "pass", "records": records,
            "scope": "first/last actual CTA, all participating threads/output repeats and every valid 3D tap; synthetic CPU memory only"}


def _coords(idx, profile):
    od, oh, ow = profile["output_dhw"]
    row_volume = od * oh * ow
    row, rem = divmod(idx, row_volume)
    depth_row, ow_ = divmod(rem, ow)
    od_, oh_ = divmod(depth_row, oh)
    return row, od_, oh_, ow_


def audit(bundle, ir, alignment=()):
    nodes = {n.id: n for n in ir.nodes}
    buffers = {b.id: b for b in ir.buffers}
    domains = {d.id: d for d in ir.domains}
    lines, diagnostics = [], []
    symbol = ir.stages[0].symbol if ir.stages else "avg_pool3d"

    def check(key, ok, detail, ids=(), refs=("tir", "compile_input", "llvm")):
        covered = tuple(ids) if ids else tuple(nodes)
        lines.append(AuditLine(key, _refs(bundle, refs), symbol, "one selected archived AvgPool3d compile",
                               "compiled execution fact", covered, None,
                               "independent evidence/IR comparison and bounded synthetic CPU witness",
                               "mapped" if ok else "conflict", "" if ok else detail))
        if not ok:
            diagnostics.append(Diagnostic("AVGPOOL3D_" + key.upper(), "error", detail,
                                          covered, "blocks build/freeze/analyze"))

    data = profile = None
    try:
        validate_ir(ir)
    except Exception as error:
        check("typed_ir", False, "execution IR failed validation: " + str(error))
    try:
        data, profile = validate_sources(bundle, reference_required=True)
    except Exception as error:
        check("multi_source_template", False, type(error).__name__ + ": " + str(error),
              refs=("tir", "compile_input", "generated", "llvm", "host", "inputs", "invocation",
                    "actual_config", "resolved", "source_hashes", "wrapper_operator_leaf", "avgpool3d_impl"))
    check("route_identity", data is not None and ir.case_id == bundle.identity.case_id and
          ir.fixture_kind == "compiler_extraction" and ir.schema == "ts-c500.execution-ir/1.3" and
          ir.frontend_version == "compiled-avg-pool3d-two-path/1" and
          ir.rule_versions == ("m2.avg_pool3d_compiled/1",),
          "versioned compiler-derived AvgPool3d IR remains attached to the selected archive")

    cpu = None
    if data is not None and profile is not None:
        by, tir, maca, host, llvm, resources = data
        stage = ir.stages[0] if len(ir.stages) == 1 else None
        launch_ok = (stage is not None and stage.role == "core" and stage.ordinal == 0 and
                     stage.symbol == maca["symbol"] and stage.compile_instance == "compile_00/jit_00" and
                     tuple(x.value for x in stage.grid) == tuple(resources["grid_" + x] for x in "xyz") == tir["grid"] and
                     tuple(x.value for x in stage.block) == tuple(resources["block_" + x] for x in "xyz") == tir["block"] and
                     stage.device_sha256 == by["binary"].receipt.sha256 and
                     stage.host_sha256 == by["host"].receipt.sha256 and
                     tuple((x.formal, x.actual, x.position) for x in stage.bindings) == host["bindings"])
        check("launch_host_device_identity", launch_ok,
              "actual launch, selected core symbol, ordered host binding and independent host/device identities",
              refs=("actual_config", "host", "binary", "tir", "compile_input", "inputs", "invocation"))
        public_shape = tuple(profile["public_shape"])
        out_shape = (public_shape[0], public_shape[1], *profile["output_dhw"])
        aliases_ok = (set(buffers) >= set(tir["buffers"]) | {"public_x", "public_out"} and
                      tuple(x.value for x in buffers["public_x"].shape) == public_shape and
                      tuple(x.value for x in buffers["public_out"].shape) == out_shape and
                      buffers["public_x"].identity == "public_input" and
                      buffers["public_out"].identity == "public_output" and
                      buffers["x"].alias_of == "public_x" and buffers["x"].byte_offset.value == 0 and
                      buffers["x"].identity == "kernel_view" and
                      buffers["out"].alias_of == "public_out" and buffers["out"].byte_offset.value == 0 and
                      buffers["out"].identity == "kernel_output_view" and
                      tuple(x.value for x in buffers["x"].shape) == tuple(tir["buffers"]["x"]["shape"]) and
                      tuple(x.value for x in buffers["out"].shape) == tuple(tir["buffers"]["out"]["shape"]) and
                      buffers["x"].storage_dtype == buffers["out"].storage_dtype ==
                      ("fp16" if profile["dtype"] == "float16" else "bf16"))
        check("public_core_views", aliases_ok,
              "public NCDHW, flattened NC-DHW core views, contiguous input identity and distinct output backing",
              refs=("inputs", "wrapper_operator_leaf", "avgpool3d_impl", "tir", "host"))

        expected_thread = profile["block"][0]
        if profile["mode"] == "wide_four_output":
            expected_domains = {"threads": (expected_thread, "threads"), "native_output_values": (4, "serial"),
                                "depth_taps": (2, "serial"), "height_taps": (2, "serial"),
                                "width_taps": (2, "serial"), "vector_words": (8, "vector")}
            expected_nodes = {"thread_region", "initialize_pool_sums", "initialize_output_values",
                              "load_pool_vector_word", "load_vector_lane", "promote_pool_value",
                              "accumulate_pool_sum", "pool_width_loop", "accumulate_output_values",
                              "pool_height_loop", "pool_depth_loop", "normalize_pool_average",
                              "round_pool_output", "store_pool_output", "output_store_loop"}
            root_ok = ("threads",) == (nodes["thread_region"].domain,) and \
                      nodes["thread_region"].children == ("initialize_output_values", "pool_depth_loop", "output_store_loop") and \
                      nodes["pool_depth_loop"].children == ("pool_height_loop",) and \
                      nodes["pool_height_loop"].children == ("load_vector_lane", "accumulate_output_values") and \
                      nodes["load_vector_lane"].children == ("load_pool_vector_word",) and \
                      nodes["output_store_loop"].children == ("normalize_pool_average", "round_pool_output", "store_pool_output")
            load = nodes.get("load_pool_vector_word"); add = nodes.get("accumulate_pool_sum")
            store = nodes.get("store_pool_output")
            structure_ok = set(nodes) == expected_nodes and root_ok and load is not None and add is not None and store is not None and \
                           load.address.buffer == "x" and load.destination_address.buffer == "held" and \
                           load.work.per_invocation.value == 2 and load.work.unit == "bytes" and \
                           load.work.domains == ("threads", "depth_taps", "height_taps", "vector_words") and \
                           store.destination_address.buffer == "out" and store.work.domains == ("threads", "native_output_values") and \
                           add.expression.op == "add" and add.expression.dtype == "fp32" and \
                           nodes["normalize_pool_average"].expression.args[1].value == 8.0
            expected_deps = len(ir.dependencies) == 1 and ir.dependencies[0].source == ir.dependencies[0].target == "accumulate_pool_sum" and ir.dependencies[0].loop == "pool_depth_loop"
            domain_ok = set(domains) == set(expected_domains) and all(domains[k].kind == kind and domains[k].extent.value == count
                                                                      for k, (count, kind) in expected_domains.items())
            check("wide_vector_structure_and_counts", structure_ok and expected_deps and domain_ok,
                  "four distinct outputs/thread, 8-word vector lane, 16-byte loads, 2x2x2 taps and ordered FP32 sum carry",
                  ids=tuple(expected_nodes))
        else:
            expected_domains = {"threads": (expected_thread, "threads"), "depth_taps": (2, "serial"),
                                "height_taps": (3, "serial"), "width_taps": (3, "serial")}
            expected_nodes = {"thread_region", "active_output_guard", "initialize_pool_sum", "valid_tap_guard",
                              "load_pool_tap", "promote_pool_tap", "accumulate_pool_sum", "pool_width_loop",
                              "pool_height_loop", "pool_depth_loop", "normalize_pool_average", "round_pool_output",
                              "store_pool_output"}
            load = nodes.get("load_pool_tap"); guard = nodes.get("valid_tap_guard"); add = nodes.get("accumulate_pool_sum")
            store = nodes.get("store_pool_output")
            structure_ok = set(nodes) == expected_nodes and load is not None and guard is not None and add is not None and \
                           nodes["thread_region"].children == ("active_output_guard",) and \
                           nodes["active_output_guard"].children == ("initialize_pool_sum", "pool_depth_loop", "normalize_pool_average", "round_pool_output", "store_pool_output") and \
                           nodes["pool_depth_loop"].children == ("pool_height_loop",) and \
                           nodes["pool_height_loop"].children == ("pool_width_loop",) and \
                           nodes["pool_width_loop"].children == ("valid_tap_guard",) and \
                           guard.children == ("load_pool_tap", "promote_pool_tap", "accumulate_pool_sum") and \
                           guard.condition == load.address.mask and guard.condition.op == "and" and \
                           load.work.actual_executions.__class__.__name__ == "Unknown" and \
                           add.expression.op == "add" and add.expression.dtype == "fp32" and \
                           nodes["normalize_pool_average"].expression.op == "div" and \
                           nodes["normalize_pool_average"].expression.args[1].op == "cast" and \
                           store.destination_address.buffer == "out"
            domain_ok = set(domains) == set(expected_domains) and all(domains[k].kind == kind and domains[k].extent.value == count
                                                                      for k, (count, kind) in expected_domains.items())
            check("padded_loop_mask_divisor_and_count", structure_ok and domain_ok,
                  "2x3x3 serial taps, exact 3-axis predicate, output-tail guard, valid-span divisor and explicit unknown edge activity",
                  ids=tuple(expected_nodes))

        parsed = [(f["symbol"], f["parameters"], tuple(f["blocks"]),
                   [(i["id"], i["result"], i["opcode"], i["representation_type"], i["operands"],
                     i["successors"], i["callees"], i["block"], i["text"], str(i["line"]))
                    for i in f["instructions"]]) for f in llvm["reachable"]]
        kept = [(f.symbol, f.parameters, tuple(f.blocks),
                 [(i.id, i.result, i.opcode, i.representation_type, i.operands, i.successors,
                   i.callees, i.block, i.expression_syntax, i.source.locator) for i in f.instructions])
                for f in ir.native_functions]
        check("complete_llvm_reachability", parsed == kept and ir.excluded_functions == llvm["excluded_functions"],
              "selected LLVM function, reachable helper SSA/CFG and source locations retained once, never cumulatively billed",
              refs=("llvm", "binary", "compile_input", "generated"))
        try:
            cpu = _cpu_witness(ir, profile)
        except Exception as error:
            check("synthetic_cpu_witness", False, type(error).__name__ + ": " + str(error),
                  ids=tuple(x for x in ("load_pool_tap", "accumulate_pool_sum", "store_pool_output") if x in nodes),
                  refs=("inputs", "tir", "compile_input", "llvm"))
        if cpu is not None:
            check("synthetic_cpu_witness", cpu["status"] == "pass",
                  "every active output in first/last CTA matches a separately written source-window reference",
                  ids=tuple(x for x in ("load_pool_tap", "accumulate_pool_sum", "store_pool_output") if x in nodes),
                  refs=("inputs", "tir", "compile_input", "llvm"))

    report = EvidenceAudit(AUDIT_VERSION,
                          "pass" if not diagnostics and lines and all(x.status == "mapped" for x in lines) else "failed",
                          AUDITOR,
                          "independent typed IR expectations and synthetic CPU oracle; extractor and Program builder are not called",
                          tuple(lines), tuple(diagnostics),
                          "public/core bindings, source loops/masks/addresses/count units, FP32 sum/division/storage conversion, native graph and bounded CPU outputs")
    validate_audit(report)
    return report
