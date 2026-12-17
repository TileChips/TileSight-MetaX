"""Independent source/IR audit and bounded CPU witness for MaxPool2d."""
import hashlib
import math

from .max_pool2d_contract import RULE, validate_sources
from .cpu_memory_audit import Execution, quantize
from ..execution_ir.schema import Diagnostic, Expr, SourceRef, Unknown
from ..execution_ir.validation import validate_ir
from ..unified_workflow.contracts import AUDIT_VERSION, EvidenceAudit, AuditLine, validate_audit

AUDITOR = "independent-max-pool2d-two-stage/1"


def C(value, dtype="i64"):
    return Expr("const", dtype, value=value)


def S(name, dtype="i64"):
    return Expr("symbol", dtype, symbol=name)


def E(op, *args, dtype="i64"):
    return Expr(op, dtype, tuple(args))


def _sha(value):
    if isinstance(value, str):
        value = value.encode()
    return hashlib.sha256(value).hexdigest()


def _refs(bundle, roles):
    result = []
    for role in roles:
        item = next((x for x in bundle.artifacts if x.role == role or x.id == role), None)
        if item is not None:
            result.append(SourceRef(item.id, item.receipt.sha256, item.role,
                                    "independent MaxPool2d evidence-to-IR review",
                                    "compile_00/jit_00", "static evidence with archived byte receipt"))
    return tuple(result)


def _expected_band_address(profile):
    out_h, out_w = profile["output_hw"]
    tile_h, tile_w = profile["tile_hw"]
    stride_h, stride_w = profile["stride"]
    pad_h, pad_w = profile["padding"]
    tiles_per_row, tile_rows = out_w // tile_w, out_h // tile_h
    tile_index = E("add", E("mul", S("bx"), C(256)), S("tx"))
    tile_row = E("floordiv", tile_index, C(tiles_per_row))
    tile_col = E("sub", tile_index, E("mul", tile_row, C(tiles_per_row)))
    row = E("floordiv", tile_row, C(tile_rows))
    tile_y = E("sub", tile_row, E("mul", row, C(tile_rows)))
    ih = E("add", E("sub", E("mul", E("mul", tile_y, C(tile_h)), C(stride_h)), C(pad_h)), S("r"))
    iw = E("add", E("sub", E("mul", E("mul", tile_col, C(tile_w)), C(stride_w)), C(pad_w)), S("t"))
    mask = E("and", E("and", E("ge", ih, C(0), dtype="bool"),
                       E("lt", ih, C(profile["input_hw"][0]), dtype="bool"), dtype="bool"),
             E("and", E("ge", iw, C(0), dtype="bool"),
               E("lt", iw, C(profile["input_hw"][1]), dtype="bool"), dtype="bool"), dtype="bool")
    return (row, ih, iw), mask


def _expected_output_address(profile):
    out_h, out_w = profile["output_hw"]
    tile_h, tile_w = profile["tile_hw"]
    tiles_per_row, tile_rows = out_w // tile_w, out_h // tile_h
    tile_index = E("add", E("mul", S("bx"), C(256)), S("tx"))
    tile_row = E("floordiv", tile_index, C(tiles_per_row))
    tile_col = E("sub", tile_index, E("mul", tile_row, C(tiles_per_row)))
    row = E("floordiv", tile_row, C(tile_rows))
    tile_y = E("sub", tile_row, E("mul", row, C(tile_rows)))
    return (row, E("add", E("mul", tile_y, C(tile_h)), S("a")),
            E("add", E("mul", tile_col, C(tile_w)), S("j_1")))


def _cpu_witness(ir, profile):
    dtype = "fp16" if profile["dtype"] == "float16" else "bf16"
    n, channels, height, width = profile["public_shape"]
    out_h, out_w = profile["output_hw"]
    tile_h, tile_w = profile["tile_hw"]
    kh, kw = profile["kernel"]
    sh, sw = profile["stride"]
    ph, pw = profile["padding"]
    tiles_per_row, tile_rows = out_w // tile_w, out_h // tile_h

    def synthetic(index):
        if index % 997 == 0:
            return float("nan")
        if index % 113 == 0:
            return -0.0
        if index % 89 in (0, 1):
            return 0.25  # repeated values exercise tie retention
        return (((index * 19 + 7) % 251) - 125) / 23.0

    checked = []
    cta_ids = {0, ir.stages[0].grid[0].value - 1}
    if profile["padding"] == (0, 0):
        cta_ids.add(ir.stages[0].grid[0].value // 2)
    for bx in sorted(cta_ids):
        execution = Execution(ir, {"public_x": synthetic}).run(bx=bx)
        outputs = {cell for cell in execution.mem.cells if cell[0] == "public_out"}
        input_writes = {cell for cell in execution.mem.cells if cell[0] == "public_x"}
        expected_outputs = ir.stages[0].block[0].value * tile_h * tile_w
        if len(outputs) != expected_outputs or input_writes:
            raise ValueError("CPU audit observed missing/aliased output or a public input write")
        max_abs = 0.0
        saw_nan = False
        for tx in range(ir.stages[0].block[0].value):
            linear_tile = bx * 256 + tx
            tile_row = linear_tile // tiles_per_row
            tile_col = linear_tile % tiles_per_row
            row = tile_row // tile_rows
            tile_y = tile_row % tile_rows
            for a in range(tile_h):
                for j in range(tile_w):
                    oh, ow = tile_y * tile_h + a, tile_col * tile_w + j
                    running = -math.inf
                    for dy in range(kh):
                        for dx in range(kw):
                            iy, ix = oh * sh - ph + dy, ow * sw - pw + dx
                            value = (-math.inf if not (0 <= iy < height and 0 <= ix < width)
                                     else quantize(synthetic(row * height * width + iy * width + ix), dtype))
                            value = float(value)
                            if math.isnan(value) or value > running:
                                running = value
                    expected = quantize(running, dtype)
                    public_index = (row // channels, row % channels, oh, ow)
                    observed = execution.mem.read("public_out", public_index, {"bx": bx, "tx": tx})
                    equal = ((math.isnan(float(observed)) and math.isnan(float(expected))) or
                             observed == expected)
                    if not equal:
                        raise ValueError("MaxPool2d CPU mismatch " + repr((bx, tx, public_index, observed, expected)))
                    if math.isnan(float(expected)):
                        saw_nan = True
                    elif not math.isnan(float(observed)):
                        max_abs = max(max_abs, abs(float(observed) - float(expected)))
        checked.append({"cta_x": bx, "threads": 256, "outputs_checked": expected_outputs,
                        "nan_cases_seen": saw_nan, "max_abs_vs_independent_reference": max_abs})
    return {"status": "pass", "records": checked,
            "scope": "first, middle and last original CTA; all 256 threads and 4x2 outputs; independent synthetic NCHW input only"}


def audit(bundle, ir, alignment=()):
    nodes = {x.id: x for x in ir.nodes}
    buffers = {x.id: x for x in ir.buffers}
    domains = {x.id: x for x in ir.domains}
    lines, diagnostics = [], []
    symbol = ir.stages[0].symbol if ir.stages else "max_pool2d"

    def check(name, ok, detail, ids=(), roles=("tir", "compile_input", "llvm"), relation=None):
        covered = tuple(ids) if ids else tuple(nodes)
        lines.append(AuditLine(name, _refs(bundle, roles), symbol, detail,
                               "compiled execution fact", covered, relation,
                               "independent raw-source checks, typed IR invariants and bounded CPU reference",
                               "mapped" if ok else "conflict", "" if ok else detail))
        if not ok:
            diagnostics.append(Diagnostic("MAXPOOL2D_" + name.upper(), "error", detail,
                                          covered, "blocks build/freeze/analyze"))

    data = profile = cpu = None
    try:
        validate_ir(ir)
        if tuple(alignment) != ir.alignments:
            raise ValueError("caller-supplied alignment differs from the IR")
        data, profile = validate_sources(bundle, reference_required=True)
        by, tir, maca, host, llvm, resources = data
        raw_roles = ("tir", "compile_input", "generated", "llvm", "host", "actual_config",
                     "inputs", "invocation", "resolved", "source_hashes", "wrapper_operator_leaf", "maxpool2d_impl")
        text_roles = ("tir", "compile_input", "generated", "llvm", "host", "wrapper_operator_leaf", "maxpool2d_impl")
        raw_bytes_ok = all(_sha(by[r].payload) == by[r].receipt.sha256 for r in text_roles)
        identity_ok = (ir.schema == "ts-c500.execution-ir/1.3" and
                       ir.frontend_version == "compiled-max-pool2d-two-stage/1" and
                       ir.rule_versions == (RULE,) and ir.fixture_kind == "compiler_extraction")
        check("archived_bytes_and_source_identity", raw_bytes_ok and identity_ok and
              all(r in by for r in raw_roles) and ir.case_id == bundle.identity.case_id,
              "TIR, actual/generated MACA, LLVM, host, wrapper, input/config and overlay hashes identify this case",
              roles=raw_roles)

        stage = ir.stages[0] if len(ir.stages) == 1 else None
        launch_ok = (stage is not None and stage.role == "core" and stage.ordinal == 0 and
                     stage.symbol == maca["symbol"] and stage.compile_instance == "compile_00/jit_00" and
                     tuple(x.value for x in stage.grid) == tir["grid"] ==
                     tuple(resources["grid_" + a] for a in "xyz") and
                     tuple(x.value for x in stage.block) == (256, 1, 1) ==
                     tuple(resources["block_" + a] for a in "xyz") and
                     tuple(stage.roots) == ("thread_region",) and
                     stage.device_sha256 == by["binary"].receipt.sha256 and
                     stage.host_sha256 == by["host"].receipt.sha256 and
                     tuple((x.formal, x.actual, x.position, x.identity) for x in stage.bindings) ==
                     (("out", "out", 0, "kernel_output_view"), ("x", "x", 1, "kernel_view")) and
                     host["bindings"] == (("out", "out", 0), ("x", "x", 1)) and
                     host["public_order"] == (("x", 0), ("out", 1)))
        check("actual_launch_and_public_binding", launch_ok,
              "selected compile/JIT pair, host ABI, direct grid/block and output/input argument identities",
              (stage.roots[0],) if stage else (),
              ("actual_config", "host", "binary", "compile_records", "tir", "inputs", "invocation"))

        expected_public_out = (profile["public_shape"][0], profile["public_shape"][1], *profile["output_hw"])
        expected_buffers = set(tir["buffers"]) | {"public_x", "public_out", "pool_input", "pool_output"}
        alias_ok = (set(buffers) == expected_buffers and
                    tuple(x.value for x in buffers["public_x"].shape) == profile["public_shape"] and
                    tuple(x.value for x in buffers["public_x"].strides) == tuple(math.prod(profile["public_shape"][i+1:]) for i in range(4)) and
                    buffers["public_x"].identity == "public_input" and buffers["public_x"].alias_of is None and
                    tuple(x.value for x in buffers["public_out"].shape) == expected_public_out and
                    tuple(x.value for x in buffers["public_out"].strides) == tuple(math.prod(expected_public_out[i+1:]) for i in range(4)) and
                    buffers["public_out"].identity == "public_output" and buffers["public_out"].alias_of is None and
                    buffers["public_out"].alias_of != "public_x" and
                    buffers["x"].alias_of == "public_x" and buffers["x"].byte_offset.value == 0 and
                    buffers["x"].identity == "kernel_view" and
                    buffers["out"].alias_of == "public_out" and buffers["out"].byte_offset.value == 0 and
                    buffers["out"].identity == "kernel_output_view" and
                    tuple(x.value for x in buffers["x"].shape) == tuple(tir["buffers"]["x"]["shape"]) and
                    tuple(x.value for x in buffers["out"].shape) == tuple(tir["buffers"]["out"]["shape"]) and
                    buffers["x"].storage_dtype == buffers["out"].storage_dtype ==
                    ("fp16" if profile["dtype"] == "float16" else "bf16"))
        check("public_shapes_strides_roots_and_aliases", alias_ok,
              "contiguous NCHW public input aliases NC-HW core view; output uses its own NCHW backing",
              ("load_pool_tap", "store_pool_output"),
              ("inputs", "wrapper_operator_leaf", "maxpool2d_impl", "tir", "host"))

        expected_domains = {"threads": ("threads", 256), "stage_rows": ("serial", profile["band_hw"][0]),
                            "stage_columns": ("serial", profile["band_hw"][1]),
                            "horizontal_outputs": ("serial", 2), "horizontal_window": ("serial", profile["kernel"][1]-1),
                            "output_rows": ("serial", 4), "output_columns": ("serial", 2),
                            "vertical_window": ("serial", profile["kernel"][0]-1)}
        domain_ok = set(domains) == set(expected_domains) and all(
            domains[k].kind == kind and domains[k].extent.value == count
            for k, (kind, count) in expected_domains.items())
        check("thread_and_serial_domains", domain_ok,
              "256 participants, two staged-band loops and separate 4x2 output/tap domains; no duplicate TIR parallel multiplier",
              ("thread_region", "stage_row_loop", "stage_column_loop", "horizontal_pair_loop",
               "horizontal_tap_loop", "output_row_loop", "output_column_loop", "vertical_tap_loop"))

        expected_ids = {"thread_region", "pool2d_body", "stage_row_loop", "stage_column_loop",
                        "load_pool_tap", "fill_staged_band", "horizontal_pair_loop",
                        "initialize_horizontal_max", "horizontal_tap_loop", "update_horizontal_max",
                        "save_horizontal_max", "output_row_loop", "output_column_loop",
                        "initialize_vertical_max", "vertical_tap_loop", "update_vertical_max",
                        "round_pool_output", "store_pool_output"}
        expected_src, expected_mask = _expected_band_address(profile)
        expected_out = _expected_output_address(profile)
        load = nodes.get("load_pool_tap")
        fill = nodes.get("fill_staged_band")
        store = nodes.get("store_pool_output")
        access_ok = (set(nodes) == expected_ids and load is not None and fill is not None and store is not None and
                     load.kind == "read" and load.address.buffer == "x" and load.address.indices == expected_src and
                     load.address.mask == expected_mask and load.destination_address.buffer == "pool_input" and
                     fill.expression.op == "select" and fill.expression.args[0] == expected_mask and
                     fill.expression.args[1].op == "cast" and fill.expression.args[1].args[0].buffer == "pool_input" and
                     fill.expression.args[2].op == "cast" and fill.expression.args[2].args[0].op == "negative_infinity" and
                     fill.destination_address.buffer == "band" and
                     store.kind == "write" and store.address.buffer == "pool_output" and
                     store.destination_address.buffer == "out" and store.destination_address.indices == expected_out and
                     nodes["thread_region"].children == ("pool2d_body",) and
                     nodes["pool2d_body"].children == ("stage_row_loop", "output_row_loop") and
                     nodes["stage_row_loop"].children == ("stage_column_loop", "horizontal_pair_loop"))
        check("complete_masked_access_tree", access_ok,
              "source-derived input addresses, masked edge reads, negative-infinity fill, intermediate layout and final output coordinates",
              tuple(sorted(expected_ids)),
              ("tir", "compile_input", "llvm", "inputs", "invocation", "maxpool2d_impl"),
              "one shared typed IR maps TIR, actual MACA and LLVM; evidence layers are not additive execution work")

        expected_math = (nodes.get("initialize_horizontal_max") is not None and
                         nodes["initialize_horizontal_max"].expression.op == "cast" and
                         nodes["update_horizontal_max"].expression.op == "select" and
                         nodes["update_horizontal_max"].expression.args[0].op == "or" and
                         nodes["update_horizontal_max"].expression.args[0].args[0].op == "isnan" and
                         nodes["update_horizontal_max"].expression.args[0].args[1].op == "gt" and
                         nodes["update_vertical_max"].expression.op == "select" and
                         nodes["update_vertical_max"].expression.args[0].args[0].op == "isnan" and
                         nodes["update_vertical_max"].expression.args[0].args[1].op == "gt" and
                         nodes["round_pool_output"].expression.op == "cast" and
                         nodes["round_pool_output"].expression.dtype == buffers["out"].storage_dtype)
        check("ordered_nan_math_and_storage_rounding", expected_math,
              "each staged axis keeps FP32 ordered NaN-propagating max and rounds once to FP16/BF16 storage",
              ("initialize_horizontal_max", "update_horizontal_max", "update_vertical_max", "round_pool_output"))

        expected_deps = {("update_horizontal_max", "update_horizontal_max", "horizontal_max_carry", "horizontal_tap_loop", 1),
                         ("update_vertical_max", "update_vertical_max", "vertical_max_carry", "vertical_tap_loop", 1)}
        actual_deps = {(d.source, d.target, d.value, d.loop, d.distance) for d in ir.dependencies}
        load_work = load.work
        edge_count_ok = ((profile["padding"] == (0, 0) and isinstance(load_work.actual_executions, Expr) and
                          load_work.actual_executions.value == 256 * math.prod(profile["band_hw"])) or
                         (profile["padding"] != (0, 0) and isinstance(load_work.actual_executions, Unknown) and
                          "edge predicates" in load_work.actual_executions.reason))
        work_ok = (actual_deps == expected_deps and load_work.unit == "bytes" and
                   load_work.domains == ("threads", "stage_rows", "stage_columns") and edge_count_ok and
                   store.work.unit == "bytes" and store.work.per_invocation.value == (2 if profile["dtype"] in {"float16", "bfloat16"} else 0) and
                   store.work.domains == ("threads", "output_rows", "output_columns") and
                   store.work.actual_executions.value == 256 * 4 * 2 and
                   not any(x.kind == "sync" for x in ir.nodes))
        check("carry_work_units_and_sync_scope", work_ok,
              "horizontal/vertical carries retain distinct tap loops; masked reads use an explicit unknown edge activity; bytes and output elements stay separate; zero barriers",
              ("load_pool_tap", "update_horizontal_max", "update_vertical_max", "store_pool_output"))

        parsed = [(f["symbol"], f["parameters"], tuple(f["blocks"]),
                   [(i["id"], i["result"], i["opcode"], i["representation_type"], i["operands"],
                     i["successors"], i["callees"], i["block"], i["text"], str(i["line"]))
                    for i in f["instructions"]]) for f in llvm["reachable"]]
        retained = [(f.symbol, f.parameters, tuple(f.blocks),
                     [(i.id, i.result, i.opcode, i.representation_type, i.operands,
                       i.successors, i.callees, i.block, i.expression_syntax, i.source.locator)
                      for i in f.instructions]) for f in ir.native_functions]
        native_ok = retained == parsed and ir.excluded_functions == llvm["excluded_functions"]
        check("reachable_llvm_graph_retained", native_ok,
              "selected LLVM SSA/CFG is retained exactly once and tied to the same compile instance",
              tuple(sorted(expected_ids)), ("llvm", "binary", "compile_input"),
              "TIR/MACA/LLVM annotate shared IR nodes; no layer duplicates the work ledger")

        if not diagnostics:
            cpu = _cpu_witness(ir, profile)
            check("bounded_cpu_reference", cpu["status"] == "pass",
                  "all participating threads/output cells on edge CTAs and, for unpadded geometry, the middle CTA match an independent synthetic reference",
                  ("load_pool_tap", "update_horizontal_max", "update_vertical_max", "store_pool_output"),
                  ("inputs", "tir", "compile_input", "llvm"))
    except Exception as error:
        diagnostics.append(Diagnostic("MAXPOOL2D_AUDIT_EXCEPTION", "error",
                                      type(error).__name__ + ": " + str(error),
                                      tuple(nodes), "independent audit failed"))
        lines.append(AuditLine("unexpected_failure", _refs(bundle, ("tir", "compile_input", "llvm")),
                               symbol, "independent review", "audit failure", tuple(nodes), None,
                               "exception capture", "conflict", str(error)))

    result = EvidenceAudit(AUDIT_VERSION,
                           "pass" if not diagnostics and all(x.status == "mapped" for x in lines) else "failed",
                           AUDITOR,
                           "independent contract and interpreter; does not call family assembler or builder",
                           tuple(lines), tuple(diagnostics),
                           "source/hash association, NCHW alias, window/address/mask/math/domain/carry/work and bounded CPU values")
    validate_audit(result)
    return result
