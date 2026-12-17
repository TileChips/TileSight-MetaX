"""Independent source-to-IR audit for the narrow MaxPool3d tile contract."""
from dataclasses import fields, is_dataclass
import math

from .pool3d_max_contract import validate_sources
from .cpu_memory_audit import Execution, quantize
from ..execution_ir.schema import Address, Diagnostic, Expr, SourceRef
from ..execution_ir.validation import validate_ir
from ..unified_workflow.contracts import (AUDIT_VERSION, AuditLine,
                                           EvidenceAudit, validate_audit)

AUDITOR = "independent-max-pool3d-scalar-tile/1"
SIZE = {"fp16": 2, "bf16": 2, "fp32": 4, "i32": 4, "i64": 8, "bool": 1}


def C(value, dtype="i64"):
    return Expr("const", dtype, value=value)


def S(name, dtype="i64"):
    return Expr("symbol", dtype, symbol=name)


def E(op, *args, dtype="i64"):
    return Expr(op, dtype, tuple(args))


def _source_refs(bundle, roles):
    refs = []
    for role in roles:
        item = next((a for a in bundle.artifacts if a.role == role or a.id == role), None)
        if item is not None:
            refs.append(SourceRef(item.id, item.receipt.sha256, item.role,
                                  "selected compile_00/jit_00 evidence", "compile_00/jit_00",
                                  "independent MaxPool3d audit"))
    return tuple(refs)


def _indices(profile):
    idx = E("add", E("mul", S("bx"), C(512)),
            E("add", E("mul", S("output_tile"), C(128)), S("tx")))
    plane = E("floordiv", idx, C(profile["output_width"]))
    ow = E("sub", idx, E("mul", plane, C(profile["output_width"])))
    depth_row = E("floordiv", plane, C(profile["output_spatial"]))
    oh = E("sub", plane, E("mul", depth_row, C(profile["output_spatial"])))
    row = E("floordiv", depth_row, C(profile["output_depth"]))
    od = E("sub", depth_row, E("mul", row, C(profile["output_depth"])))
    source_depth = E("add", E("mul", od, C(profile["stride"][0])), S("kd"))
    source_height = E("add", E("mul", oh, C(profile["stride"][1])), S("kh"))
    source_width = E("add", E("mul", ow, C(profile["stride"][2])), S("kw"))
    return (row, source_depth, source_height, source_width), (row, od, oh, ow)


def _independent_cpu_witness(ir, profile):
    storage_dtype = "fp16" if profile["dtype"] == "float16" else "bf16"
    _, channels, depth, height, width = profile["public_shape"]
    out_depth, out_height, out_width = (profile["output_depth"],
                                        profile["output_spatial"], profile["output_width"])

    def synthetic(index):
        if index % 101 == 0:
            return float("nan")
        if index % 37 == 0:
            return -0.0
        return (((index * 13) % 127) - 63) / 19.0

    checked = []
    for bx in (0, ir.stages[0].grid[0].value - 1):
        result = Execution(ir, {"public_x": synthetic}).run(bx=bx)
        output_cells = {key for key in result.mem.cells if key[0] == "public_out"}
        input_writes = {key for key in result.mem.cells if key[0] == "public_x"}
        if len(output_cells) != 512 or input_writes:
            raise ValueError("MaxPool3d CPU audit observed skipped/aliased output or an input write")
        max_abs = 0.0
        for tile in range(4):
            for tx in range(128):
                linear_out = bx * 512 + tile * 128 + tx
                plane = linear_out // out_width
                ow = linear_out - plane * out_width
                depth_row = plane // out_height
                oh = plane - depth_row * out_height
                row = depth_row // out_depth
                od = depth_row - row * out_depth
                candidates = []
                for kd in range(profile["window"][0]):
                    for kh in range(profile["window"][1]):
                        for kw in range(profile["window"][2]):
                            src_d = od * profile["stride"][0] + kd
                            src_h = oh * profile["stride"][1] + kh
                            src_w = ow * profile["stride"][2] + kw
                            src = row * depth * height * width + src_d * height * width + src_h * width + src_w
                            candidates.append(quantize(synthetic(src), storage_dtype))
                expected = float("nan") if any(math.isnan(float(v)) for v in candidates) else max(map(float, candidates))
                expected = quantize(expected, storage_dtype)
                public_index = (row // channels, row % channels, od, oh, ow)
                observed = result.mem.read("public_out", public_index, {"bx": bx, "tx": tx})
                if not ((math.isnan(float(observed)) and math.isnan(float(expected))) or observed == expected):
                    raise ValueError("MaxPool3d value mismatch at " + repr((bx, tile, tx, public_index, observed, expected)))
                if not math.isnan(float(observed)):
                    max_abs = max(max_abs, abs(float(observed) - float(expected)))
        checked.append({"cta": bx, "threads": 128, "native_output_tiles": 4,
                        "outputs_checked": 512, "max_abs_vs_independent_reference": max_abs})
    return {"status": "pass", "records": checked,
            "scope": "first and last actual CTA, all 128 threads/four outputs and every 3D tap; synthetic CPU memory only"}


def audit(bundle, ir, alignment=()):
    nodes = {n.id: n for n in ir.nodes}
    buffers = {b.id: b for b in ir.buffers}
    domains = {d.id: d for d in ir.domains}
    lines, diagnostics = [], []
    symbol = ir.stages[0].symbol if ir.stages else "max_pool3d"

    def check(key, ok, detail, ids=(), roles=("tir", "compile_input", "llvm"), relation=None):
        covered = tuple(ids) if ids else tuple(nodes)
        lines.append(AuditLine(key, _source_refs(bundle, roles), symbol, detail,
                               "compiled execution fact", covered, relation,
                               "independent source/IR structural checks and bounded CPU witness",
                               "mapped" if ok else "conflict", "" if ok else detail))
        if not ok:
            diagnostics.append(Diagnostic("MAXPOOL3D_" + key.upper(), "error", detail,
                                          covered, "blocks build/freeze/analyze"))
        return bool(ok)

    try:
        validate_ir(ir)
    except Exception as error:
        check("ir_schema", False, "typed IR validation failed: " + str(error))
    try:
        data, profile = validate_sources(bundle, reference_required=True)
    except Exception as error:
        data = profile = None
        check("raw_source_contract", False, "source/compile fixture contract failed: " +
              type(error).__name__ + ": " + str(error),
              roles=("tir", "compile_input", "generated", "llvm", "host", "inputs",
                     "invocation", "actual_config", "source_hashes", "wrapper_operator_leaf", "pool3d_kernel"))

    check("route_identity", data is not None and bundle.status == "ready" and
          ir.case_id == bundle.identity.case_id and ir.fixture_kind == "compiler_extraction" and
          ir.schema == "ts-c500.execution-ir/1.3" and
          ir.frontend_version == "compiled-max-pool3d-scalar-tile/1" and
          ir.rule_versions == ("m2.max_pool3d_scalar_tile/1",),
          "versioned MaxPool3d candidate is attached to the selected compiled case")

    cpu_report = None
    if data is not None and profile is not None:
        by, tir, maca, host, llvm, resources = data
        stage = ir.stages[0] if len(ir.stages) == 1 else None
        expected_core_x = tuple(tir["buffers"]["x"]["shape"])
        expected_core_out = tuple(tir["buffers"]["out"]["shape"])
        expected_dt = {"float16": "fp16", "bfloat16": "bf16"}[profile["dtype"]]
        grid = tuple(profile["grid"])
        launch_ok = (stage is not None and stage.role == "core" and stage.ordinal == 0 and
                     stage.symbol == maca["symbol"] and stage.compile_instance == "compile_00/jit_00" and
                     tuple(x.value for x in stage.grid) == grid and
                     tuple(x.value for x in stage.block) == (128, 1, 1) and
                     stage.device_sha256 == by["binary"].receipt.sha256 and
                     stage.host_sha256 == by["host"].receipt.sha256 and
                     tuple((x.formal, x.actual, x.position, x.identity) for x in stage.bindings) ==
                     (("out", "out", 0, "kernel_output_view"), ("x", "x", 1, "kernel_view")) and
                     tuple(stage.roots) == ("thread_region",))
        check("launch_and_host_binding", launch_ok,
              "actual kernel symbol, selected host/device bytes, grid/block and packed out/x ABI",
              roles=("actual_config", "host", "binary", "compile_records", "tir", "inputs", "invocation"),
              ids=tuple(stage.roots) if stage else ())

        expected_public = tuple(profile["public_shape"])
        expected_public_out = (expected_public[0], expected_public[1], profile["output_depth"],
                               profile["output_spatial"], profile["output_width"])
        alias_ok = (set(buffers) == set(tir["buffers"]) | {"public_x", "public_out", "pool_input", "pool_value", "pool_output", "pool_run"} and
                    tuple(x.value for x in buffers["public_x"].shape) == expected_public and
                    tuple(x.value for x in buffers["public_out"].shape) == expected_public_out and
                    buffers["public_x"].identity == "public_input" and
                    buffers["public_out"].identity == "public_output" and
                    buffers["x"].alias_of == "public_x" and buffers["x"].byte_offset.value == 0 and
                    buffers["x"].identity == "kernel_view" and
                    buffers["out"].alias_of == "public_out" and buffers["out"].byte_offset.value == 0 and
                    buffers["out"].identity == "kernel_output_view" and
                    tuple(x.value for x in buffers["x"].shape) == expected_core_x and
                    tuple(x.value for x in buffers["out"].shape) == expected_core_out and
                    buffers["x"].storage_dtype == buffers["out"].storage_dtype == expected_dt and
                    tuple(x.value for x in buffers["public_x"].strides) ==
                    tuple(math.prod(expected_public[i+1:]) for i in range(len(expected_public))) and
                    tuple(x.value for x in buffers["public_out"].strides) ==
                    tuple(math.prod(expected_public_out[i+1:]) for i in range(len(expected_public_out))))
        check("public_core_roots_aliases_strides", alias_ok,
              "NCDHW public roots, flattened NC-DHW kernel views, unique output backing, contiguous strides and zero offsets",
              roles=("inputs", "invocation", "wrapper_operator_leaf", "pool3d_kernel", "tir", "host"))

        expected_domains = {"threads": (128, "threads"), "native_output_tiles": (4, "serial"),
                            "depth_window": (profile["window"][0], "serial"),
                            "height_window": (profile["window"][1], "serial"),
                            "width_window": (profile["window"][2], "serial")}
        domains_ok = set(domains) == set(expected_domains) and all(
            domains[k].extent.value == count and domains[k].kind == kind
            for k, (count, kind) in expected_domains.items())
        check("participation_and_serial_domains", domains_ok,
              "128 hardware participants, compiler 4-output repeat, and distinct source depth/height/width loops",
              ids=("thread_region", "native_output_loop", "pool_depth_loop", "pool_height_loop", "pool_width_loop"))

        expected_input, expected_output = _indices(profile)
        expected_node_ids = {"thread_region", "native_output_loop", "one_output_tile",
                             "initialize_pool_max", "pool_depth_loop", "pool_height_loop",
                             "pool_width_loop", "load_pool_tap", "promote_pool_tap",
                             "update_pool_max", "round_pool_output", "store_pool_output"}
        structure_ok = set(nodes) == expected_node_ids and \
            nodes["thread_region"].children == ("native_output_loop",) and \
            nodes["native_output_loop"].children == ("one_output_tile",) and \
            nodes["one_output_tile"].children == ("initialize_pool_max", "pool_depth_loop",
                                                    "round_pool_output", "store_pool_output") and \
            nodes["pool_depth_loop"].children == ("pool_height_loop",) and \
            nodes["pool_height_loop"].children == ("pool_width_loop",) and \
            nodes["pool_width_loop"].children == ("load_pool_tap", "promote_pool_tap", "update_pool_max")
        load_node = nodes.get("load_pool_tap")
        store_node = nodes.get("store_pool_output")
        structure_ok = structure_ok and load_node is not None and store_node is not None and \
            load_node.address is not None and load_node.address.buffer == "x" and \
            load_node.address.indices == expected_input and \
            store_node.destination_address is not None and store_node.destination_address.buffer == "out" and \
            store_node.destination_address.indices == expected_output and \
            load_node.address.mask.op == "const" and load_node.address.mask.value is True
        check("complete_accesses_and_tree", structure_ok,
              "source-derived input/output coordinates, exact nested loop ownership, and no hidden masked tap",
              ids=tuple(expected_node_ids), roles=("tir", "compile_input", "llvm", "inputs", "invocation"),
              relation="TIR parallel i = bx*512 + tile*128 + tx; each input tap and output address is represented once")

        init = nodes.get("initialize_pool_max")
        promote = nodes.get("promote_pool_tap")
        update = nodes.get("update_pool_max")
        rounded = nodes.get("round_pool_output")
        expr = update.expression if update else None
        math_ok = (init is not None and init.expression.op == "negative_infinity" and
                   init.expression.dtype == "fp32" and promote is not None and
                   promote.expression.op == "cast" and promote.expression.dtype == "fp32" and
                   promote.expression.args[0].buffer == "pool_input" and expr is not None and
                   expr.op == "select" and expr.dtype == "fp32" and expr.args[0].op == "or" and
                   expr.args[0].args[0].op == "isnan" and expr.args[0].args[0].args[0].buffer == "pool_value" and
                   expr.args[0].args[1].op == "gt" and expr.args[0].args[1].args[0].buffer == "pool_value" and
                   expr.args[0].args[1].args[1].buffer == "pool_run" and
                   expr.args[1].buffer == "pool_value" and expr.args[2].buffer == "pool_run" and
                   rounded is not None and rounded.expression.op == "cast" and
                   rounded.expression.dtype == expected_dt and rounded.expression.args[0].buffer == "pool_run")
        check("math_precision_and_nan_semantics", math_ok,
              "FP16/BF16 storage, FP32 maximum state, source NaN propagation and output round are distinct",
              ids=("initialize_pool_max", "promote_pool_tap", "update_pool_max", "round_pool_output"))

        dependence = (len(ir.dependencies) == 1 and ir.dependencies[0].kind == "carry" and
                      ir.dependencies[0].source == ir.dependencies[0].target == "update_pool_max" and
                      ir.dependencies[0].value == "pool_max_carry" and
                      ir.dependencies[0].loop == "pool_depth_loop" and ir.dependencies[0].distance == 1)
        loop_domains = {
            "load_pool_tap": ("threads", "native_output_tiles", "depth_window", "height_window", "width_window"),
            "promote_pool_tap": ("threads", "native_output_tiles", "depth_window", "height_window", "width_window"),
            "update_pool_max": ("threads", "native_output_tiles", "depth_window", "height_window", "width_window"),
            "store_pool_output": ("threads", "native_output_tiles"),
        }
        count_ok = dependence and all(nodes[k].work.domains == v for k, v in loop_domains.items()) and \
            nodes["load_pool_tap"].work.actual_executions.value == 128 * 4 * math.prod(profile["window"]) and \
            nodes["store_pool_output"].work.actual_executions.value == 128 * 4
        check("carry_and_count_units", count_ok,
              "window max carries serially over taps; output repeats, participants and tap counts occupy separate domains",
              ids=("update_pool_max", "pool_depth_loop", "pool_height_loop", "pool_width_loop", "load_pool_tap", "store_pool_output"))

        # Compare the complete selected typed LLVM function set, not just op counts.
        parsed = [(f["symbol"], f["parameters"], tuple(f["blocks"]),
                   [(i["id"], i["result"], i["opcode"], i["representation_type"], i["operands"],
                     i["successors"], i["callees"], i["block"], i["text"], str(i["line"]))
                    for i in f["instructions"]]) for f in llvm["reachable"]]
        retained = [(f.symbol, f.parameters, tuple(f.blocks),
                     [(i.id, i.result, i.opcode, i.representation_type, i.operands,
                       i.successors, i.callees, i.block, i.expression_syntax, i.source.locator)
                      for i in f.instructions]) for f in ir.native_functions]
        native_ok = retained == parsed and ir.excluded_functions == llvm["excluded_functions"]
        check("native_graph_retained", native_ok,
              "all selected LLVM SSA/CFG/helper sites are retained exactly once and linked to this compile instance",
              ids=tuple(expected_node_ids), roles=("llvm", "binary", "compile_input"),
              relation="TIR/MACA/LLVM layers are evidence for shared IR nodes, never three additive work ledgers")

        try:
            cpu_report = _independent_cpu_witness(ir, profile)
        except Exception as error:
            check("bounded_cpu_values_and_writes", False,
                  "independent synthetic witness failed: " + type(error).__name__ + ": " + str(error),
                  ids=("load_pool_tap", "update_pool_max", "store_pool_output"),
                  roles=("inputs", "tir", "compile_input", "llvm"))
        if cpu_report is not None:
            check("bounded_cpu_values_and_writes", cpu_report["status"] == "pass",
                  "all lanes in first/last CTA match an independent 3D window reference and retain distinct output backing",
                  ids=("load_pool_tap", "update_pool_max", "store_pool_output"),
                  roles=("inputs", "tir", "compile_input", "llvm"))

    result = EvidenceAudit(AUDIT_VERSION,
                          "pass" if not diagnostics and all(x.status == "mapped" for x in lines) else "failed",
                          AUDITOR,
                          "independent source/IR parser, separate structural expectations and bounded CPU reference; family assembler and Program builder are not called",
                          tuple(lines), tuple(diagnostics),
                          "compiler-located public/core bindings, complete window math/address/loop/carry/count coverage, native graph retention and first/last CTA all-thread CPU checks")
    validate_audit(result)
    return result
