"""Independent audit for the real padded 6272/8192 GroupNorm candidate.

This module does not call the frontend or builder. It reparses admitted raw
evidence, checks exact ABI/buffers/domains/addresses/math/native ownership, and
executes a bounded synthetic CPU witness against an independently computed
dense reference. The witness is not a replay of deleted inputs or device-bit
accuracy evidence.
"""
from dataclasses import fields, is_dataclass
import math

from .padded_group_norm_contract import validate_sources
from .row_norm_binding import proof as binding_proof
from .two_pass_native_facts import describe
from .native_partition_audit import check_partitions
from .native_group_spec_audit import structural_view
from .cpu_memory_audit import Execution, quantize
from ..execution_ir.schema import Address, Expr, Diagnostic, SourceRef
from ..execution_ir.validation import validate_ir
from ..unified_workflow.contracts import EvidenceAudit, AuditLine, validate_audit

VALID = 6272
TILE = 8192
PAD = TILE - VALID
THREADS = 128
CHANNELS = 256
AUDITOR = "independent-padded-group-norm/1"


def C(value, dtype="i64"):
    return Expr("const", dtype, value=value)


def S(name, dtype="i64"):
    return Expr("symbol", dtype, symbol=name)


def E(op, *args, dtype="i64"):
    return Expr(op, dtype, tuple(args))


def L(buffer, *indices, dtype="fp32"):
    return Expr("load", dtype, tuple(indices) if indices else (C(0),), buffer=buffer)


def _field_refs(value):
    if isinstance(value, SourceRef):
        yield value
    elif is_dataclass(value):
        for item in fields(value):
            yield from _field_refs(getattr(value, item.name))
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from _field_refs(item)


def _address(buffer, indices, mask, shape, strides, dtype, space):
    offset = C(0)
    sizes = {"fp16": 2, "bf16": 2, "fp32": 4, "i32": 4, "i64": 8,
             "u8": 1, "u64": 8, "bool": 1}
    for index, stride in zip(indices, strides):
        offset = E("add", offset, E("mul", index, C(stride)))
    offset = E("mul", offset, C(sizes[dtype]))
    return Address(buffer, tuple(indices), offset, mask, space)


def _expected_nodes():
    common = [
        "initialize_padding_zero", "initialize_padding_zero_lanes",
        "load_valid_input_vector", "write_zero_padding_vector",
        "input_guarded_copy_vectors", "read_shared_input_vector",
        "cast_input_to_fp32", "cast_input_lanes", "cast_input_groups",
        "initialize_sum", "p1_private_add", "p1_private_loop",
        "p1_native_fold", "p1_native_fold_region", "input_reduction_ready",
        "p1_workspace_entry_0", "p1_workspace_store_0", "p1_workspace_ready_0",
        "p1_workspace_peer_load_0", "p1_shared_add_0", "p1_lane_identity_support",
        "compute_mean", "centered_square", "square_padded_tile",
        "initialize_second_sum", "p2_private_add", "p2_private_loop",
        "p2_native_fold", "p2_native_fold_region", "second_reduction_ready",
        "p2_workspace_entry_0", "p2_workspace_store_0", "p2_workspace_ready_0",
        "p2_workspace_peer_load_0", "p2_shared_add_0", "p2_lane_identity_support",
        "compute_rstd", "output_reduction_ready", "output_group_active",
        "output_tile_vector", "output_shared_vector_load", "output_weight_scalar_load",
        "output_bias_scalar_load", "output_affine_value", "store_output_vector",
        "output_scalar_lanes", "output_vec_parts", "thread_region",
    ]
    for prefix in ("p1_", "p2_"):
        common.extend(prefix + "exchange_" + str(i) for i in range(7))
        common.extend(prefix + "lane_add_" + str(i) for i in (0, 1, 2, 4, 5, 6))
    return set(common)


def _cpu_witness(ir, dtype):
    def xfactory(index):
        row, col = divmod(index, VALID)
        return (((col * 3 + row * 7) % 29) - 14) / 8.0

    def wfactory(index):
        return (((index * 5) % 17) - 8) / 16.0

    def bfactory(index):
        return (((index * 7) % 13) - 6) / 32.0

    rows = (0, ir.stages[0].grid[0].value - 1)
    tolerance = 0.0015 if dtype == "fp16" else 0.025
    records = []
    for row in rows:
        execution = Execution(ir, {"public_x": xfactory, "weight": wfactory,
                                   "bias": bfactory}).run(bx=row)
        xs = [quantize(xfactory(row * VALID + col), dtype) for col in range(VALID)]
        mean = quantize(math.fsum(float(v) for v in xs) / VALID, "fp32")
        squares = []
        for value in xs + [0.0] * PAD:
            centered = quantize(float(value) - mean, "fp32")
            squares.append(quantize(centered * centered, "fp32"))
        total = quantize(math.fsum(squares), "fp32")
        correction = quantize(quantize(float(PAD) * mean, "fp32") * mean, "fp32")
        variance = quantize(quantize(total - correction, "fp32") / VALID, "fp32")
        variance_eps = quantize(variance + quantize(1.0e-5, "fp32"), "fp32")
        rstd = quantize(1.0 / math.sqrt(variance_eps), "fp32")

        max_abs = 0.0
        for col, x in enumerate(xs):
            channel = (row & 31) * 8 + col // 784
            weight = quantize(wfactory(channel), dtype)
            bias = quantize(bfactory(channel), dtype)
            centered = quantize(float(x) - mean, "fp32")
            normalized = quantize(centered * rstd, "fp32")
            scaled = quantize(normalized * float(weight), "fp32")
            expected = quantize(scaled + float(bias), "fp32")
            expected = quantize(expected, dtype)
            observed = execution.mem.read("y", (row, col), {"tx": 0, "bx": row})
            delta = abs(float(observed) - float(expected))
            max_abs = max(max_abs, delta)
            if delta > tolerance:
                raise ValueError("dense CPU reference mismatch at row/column " +
                                 repr((row, col, observed, expected, delta)))

        output_writes = [key for key in execution.mem.cells if key[0] == "public_y"]
        if execution.barriers != 7 or execution.exchanges != 14:
            raise ValueError("actual candidate missed 7 CTA barriers / 14 exchanges")
        if len(output_writes) != VALID:
            raise ValueError("actual candidate did not write exactly 6272 public outputs")
        if any(key[0] in {"public_x", "weight", "bias"} for key in execution.mem.cells):
            raise ValueError("candidate wrote through an input/parameter root")
        records.append({"cta": row, "outputs": VALID, "max_abs_vs_dense_reference": max_abs,
                        "barriers": execution.barriers, "exchanges": execution.exchanges,
                        "scope": "synthetic public backing; full 128-thread IR; no original inputs/device ULP claim"})
    return records


def audit(bundle, ir, alignment=()):
    artifacts = {a.role: a for a in bundle.artifacts}
    artifacts.update({a.id: a for a in bundle.artifacts})
    nodes = {n.id: n for n in ir.nodes}
    lines, diagnostics = [], []
    stage_symbol = ir.stages[0].symbol if ir.stages else "?"

    def source_refs(roles):
        out = []
        for role in roles:
            item = artifacts.get(role)
            if item is not None:
                out.append(SourceRef(item.id, item.receipt.sha256, role,
                                     "raw admitted evidence", "selected core", "independent audit"))
        if not out and bundle.artifacts:
            item = bundle.artifacts[0]
            out.append(SourceRef(item.id, item.receipt.sha256, item.role,
                                 "audit failure context", "selected core", "independent audit"))
        return tuple(out)

    def check(key, ok, detail, roles=("tir", "compile_input", "llvm"), ids=(),
              fact="compiled execution fact", relation=None):
        good = bool(ok)
        covered_nodes = tuple(ids) if ids else tuple(nodes)
        lines.append(AuditLine(key, source_refs(roles), stage_symbol, detail, fact,
                               covered_nodes, relation, "independent raw-source reparse and exact typed-IR comparison",
                               "mapped" if good else "conflict", "" if good else detail))
        if not good:
            diagnostics.append(Diagnostic("PADDED_GROUP_NORM_" + key.upper(), "error", detail,
                                          covered_nodes, "blocks build/freeze/analyze"))
        return good

    try:
        validate_ir(ir)
        data, facts = validate_sources(bundle, reference_required=True)
        by, tir, maca, host, llvm, resources = data
        native = describe(llvm, maca["parameters"], TILE, expected_barriers=7,
                          mean_denominator=VALID)
        binding = binding_proof(by, tir, False)
        dtype = "fp16" if facts["dtype"] == "float16" else "bf16"
        stage = ir.stages[0] if len(ir.stages) == 1 else None

        check("family_identity", ir.schema == "ts-c500.execution-ir/1.3" and
              ir.frontend_version == "compiled-padded-group-norm/1" and
              ir.rule_versions == ("m2.padded_group_norm/1",) and
              ir.fixture_kind == "compiler_extraction" and
              ir.case_id == bundle.identity.case_id,
              "versioned padded GroupNorm route and case provenance",
              roles=("tir", "compile_input", "llvm", "manifest"), ids=tuple(nodes))

        launch_ok = (stage is not None and stage.role == "core" and stage.symbol == maca["symbol"] and
                     tuple(v.value for v in stage.grid) == tir["grid"] == (128, 1, 1) and
                     tuple(v.value for v in stage.block) == tir["block"] == (128, 1, 1) and
                     stage.device_sha256 == by["binary"].receipt.sha256 and
                     stage.host_sha256 == by["host"].receipt.sha256 and
                     tuple((v.formal, v.actual, v.position) for v in stage.bindings) == host["bindings"] and
                     tuple((v.formal, v.actual, v.identity) for v in stage.bindings) ==
                     (("bias", "bias", "public_input"), ("weight", "weight", "public_input"),
                      ("x", "x", "kernel_view"), ("y", "y", "kernel_view")))
        check("launch_binding", launch_ok,
              "core launch, exact binary/host identity, actual block/grid and host/public ordinal binding",
              roles=("actual_config", "host", "binary", "inputs", "tir"),
              ids=tuple(ir.stages[0].roots) if stage else ())

        parsed_native = [(v["symbol"], v["parameters"], tuple(v["blocks"]),
                          [(i["id"], i["result"], i["opcode"], i["representation_type"],
                            i["operands"], i["successors"], i["callees"], i["block"],
                            i["text"], str(i["line"])) for i in v["instructions"]])
                         for v in llvm["reachable"]]
        typed_native = [(v.symbol, v.parameters, tuple(v.blocks),
                         [(i.id, i.result, i.opcode, i.representation_type, i.operands,
                           i.successors, i.callees, i.block, i.expression_syntax,
                           i.source.locator) for i in v.instructions])
                        for v in ir.native_functions]
        check("native_graph_complete", typed_native == parsed_native and
              ir.excluded_functions == llvm["excluded_functions"],
              "all selected LLVM SSA/CFG/helper instructions and excluded functions retained exactly",
              roles=("llvm", "binary", "compile_input"), ids=tuple(nodes))

        hashes = {a.id: a.receipt.sha256 for a in bundle.artifacts}
        all_refs = tuple(_field_refs(ir))
        check("source_hashes", bool(all_refs) and all(hashes.get(v.artifact_id) == v.sha256 for v in all_refs),
              "every source-bearing IR field resolves to the selected bundle artifact hash",
              roles=tuple(artifacts), ids=tuple(nodes))

        expected_buffers = {
            "x": ((128, VALID), dtype, "global", "public_x", 0),
            "weight": ((CHANNELS,), dtype, "global", None, None),
            "bias": ((CHANNELS,), dtype, "global", None, None),
            "y": ((128, VALID), dtype, "global", "public_y", 0),
            "shared_buf": ((1, TILE), dtype, "shared", None, 0),
            "x_f32": ((64,), "fp32", "private", None, None),
            "acc": ((1,), "fp32", "private", None, None),
            "mean_val": ((1,), "fp32", "private", None, None),
            "rstd": ((1,), "fp32", "private", None, None),
            "public_x": (binding["public_shape"], dtype, "global", None, None),
            "public_y": (binding["public_shape"], dtype, "global", None, None),
            "workspace_1": ((128,), "fp32", "shared", None, 16384),
            "workspace": ((128,), "fp32", "shared", "workspace_1", 0),
            "padding_zero": ((4,), dtype, "private", None, None),
            "shared_buf_local_cast_1": ((8,), dtype, "private", None, None),
            "weight_local_cast_2": ((8,), dtype, "private", None, None),
            "bias_local_cast_3": ((8,), dtype, "private", None, None),
            "y_local_cast": ((8,), dtype, "private", None, None),
        }
        for prefix in ("p1_", "p2_"):
            expected_buffers[prefix + "workspace_peer"] = ((1,), "fp32", "private", None, None)
            expected_buffers[prefix + "lane_identity_token"] = ((1,), "i32", "private", None, None)
            for index in range(7):
                expected_buffers[prefix + "exchange_value_" + str(index)] = ((1,), "fp32", "private", None, None)
        observed_buffers = {}
        for buf in ir.buffers:
            observed_buffers[buf.id] = (tuple(v.value for v in buf.shape), buf.storage_dtype,
                                        buf.space, buf.alias_of,
                                        buf.byte_offset.value if buf.byte_offset else None)
        check("buffer_identity_alias_extent", observed_buffers == expected_buffers,
              "exact public/core roots, NCHW row views, separate tile and scratch offsets, reused scratch alias, private arrays",
              roles=("tir", "inputs", "host", "compile_input", "actual_config", "llvm"),
              ids=tuple(nodes))

        expected_domains = {
            "threads": ("threads", "tx", THREADS, "root"),
            "input_unroll": ("vector", "input_i", 16, "root"),
            "input_lanes": ("vector", "input_lane", 4, "root"),
            "valid_input_groups_per_i": ("vector", "active_input_i", 98, "root"),
            "pad_input_groups_per_i": ("vector", "pad_input_i", 30, "root"),
            "input_value_lanes": ("vector", "input_value_lane", 4, "root"),
            "padding_zero_lanes": ("vector", "padding_zero_lane", 4, "root"),
            "padded_tile_values": ("vector", "tile_value", TILE, "root"),
            "p1_fold": ("serial", "rv1", 64, "p1_fold_scope"),
            "p2_fold": ("serial", "rv2", 64, "p2_fold_scope"),
            "square_lanes": ("vector", "square_lane", 64, "root"),
            "output_tiles": ("vector", "output_i", 8, "root"),
            "output_parts": ("vector", "output_part", 2, "root"),
            "output_lanes": ("vector", "output_lane", 4, "root"),
            "active_output_groups_per_i": ("vector", "active_output_i", 98, "root"),
            "active_output_values": ("vector", "active_output_lane", VALID, "root"),
            "copy_groups": ("vector", "copy_i", 16, "root"),
        }
        observed_domains = {d.id: (d.kind, d.iterator, d.extent.value, d.scope)
                            for d in ir.domains}
        check("thread_vector_serial_domains", observed_domains == expected_domains,
              "source unroll/vector/thread domains, two serial 64-value accumulator recurrences and active aggregate extents are separate",
              roles=("tir", "compile_input", "llvm"),
              ids=("input_guarded_copy_vectors", "cast_input_groups", "p1_private_loop",
                   "p2_private_loop", "square_padded_tile", "output_tile_vector"))

        def eq_node(node_id, kind=None, expression=None, condition=None, children=None,
                    domain=None, scope=None):
            n = nodes.get(node_id)
            if n is None:
                return False
            return ((kind is None or n.kind == kind) and
                    (expression is None or n.expression == expression) and
                    (condition is None or n.condition == condition) and
                    (children is None or n.children == tuple(children)) and
                    (domain is None or n.domain == domain) and
                    (scope is None or n.scope == scope))

        inp_i, tx, out_i = S("input_i"), S("tx"), S("output_i")
        valid_input = E("lt", E("add", E("mul", inp_i, C(4)), E("shift_right", tx, C(5))), C(49), dtype="bool")
        input_col = E("add", E("mul", inp_i, C(512)), E("mul", tx, C(4)))
        input_structure = (
            tuple(ir.stages[0].roots) == ("thread_region",) and
            eq_node("thread_region", "parallel", domain="threads") and
            eq_node("input_guarded_copy_vectors", "vector",
                    children=("load_valid_input_vector", "write_zero_padding_vector"), domain="input_unroll") and
            eq_node("cast_input_groups", "vector", children=("read_shared_input_vector", "cast_input_lanes"), domain="copy_groups") and
            eq_node("cast_input_lanes", "vector", children=("cast_input_to_fp32",), domain="input_value_lanes") and
            eq_node("load_valid_input_vector", "read") and
            nodes["load_valid_input_vector"].address == _address("x", (S("bx"), input_col), valid_input,
                 (128, VALID), (VALID, 1), dtype, "global") and
            nodes["load_valid_input_vector"].destination_address == _address("shared_buf", (C(0), input_col), C(True, "bool"),
                 (1, TILE), (TILE, 1), dtype, "shared") and
            eq_node("write_zero_padding_vector", "read") and
            nodes["write_zero_padding_vector"].address == _address("padding_zero", (C(0),), C(True, "bool"),
                 (4,), (1,), dtype, "private") and
            nodes["write_zero_padding_vector"].destination_address == _address("shared_buf", (C(0), input_col),
                 E("not", valid_input, dtype="bool"), (1, TILE), (TILE, 1), dtype, "shared") and
            nodes["load_valid_input_vector"].work.actual_executions == C(1568) and
            nodes["write_zero_padding_vector"].work.actual_executions == C(480) and
            nodes["load_valid_input_vector"].work.per_invocation == C(8) and
            nodes["write_zero_padding_vector"].work.per_invocation == C(8))
        check("input_guard_and_zero_padding", input_structure,
              "(i*4+threadIdx.x/32)<49 partitions exactly 1568 valid 8-byte copies and 480 typed-zero copies into the 8192-value tile",
              roles=("tir", "compile_input", "llvm"),
              ids=("load_valid_input_vector", "write_zero_padding_vector", "input_guarded_copy_vectors"))

        mean_expr = E("div", L("acc"), C(6272.0, "fp32"), dtype="fp32")
        rv1_index = E("add", E("mul", E("bit_and", S("rv1"), C(15)), C(4)), E("shift_right", S("rv1"), C(4)))
        rv2_index = E("add", E("mul", E("bit_and", S("rv2"), C(15)), C(4)), E("shift_right", S("rv2"), C(4)))
        p1_expr = E("add", L("acc"), L("x_f32", rv1_index), dtype="fp32")
        square_delta = E("sub", L("x_f32", S("square_lane")), L("mean_val"), dtype="fp32")
        square_expr = E("mul", square_delta, square_delta, dtype="fp32")
        p2_expr = E("add", L("acc"), L("x_f32", rv2_index), dtype="fp32")
        correction = E("mul", E("mul", C(1920.0, "fp32"), L("mean_val"), dtype="fp32"),
                       L("mean_val"), dtype="fp32")
        variance = E("div", E("sub", L("acc"), correction, dtype="fp32"),
                      C(6272.0, "fp32"), dtype="fp32")
        rstd_expr = E("rsqrt", E("add", variance, C(1.0e-5, "fp32"), dtype="fp32"), dtype="fp32")
        math_ok = (
            nodes.get("compute_mean") is not None and nodes["compute_mean"].expression == mean_expr and
            nodes["centered_square"].expression == square_expr and
            nodes["p1_private_add"].expression == p1_expr and
            nodes["p2_private_add"].expression == p2_expr and
            nodes["compute_rstd"].expression == rstd_expr and
            eq_node("p1_private_loop", "for", children=("p1_private_add",), domain="p1_fold", scope="p1_fold_scope") and
            eq_node("p2_private_loop", "for", children=("p2_private_add",), domain="p2_fold", scope="p2_fold_scope") and
            eq_node("square_padded_tile", "vector", children=("centered_square",), domain="square_lanes"))
        check("mean_correction_and_carries", math_ok,
              "FP32 mean divides by 6272; both 64-step recurrences retain distinct carry dependencies; second pass squares all 8192 values and subtracts 1920*mean*mean before dividing by 6272",
              roles=("tir", "compile_input", "llvm"),
              ids=("p1_private_loop", "p1_private_add", "compute_mean", "centered_square",
                   "p2_private_loop", "p2_private_add", "compute_rstd"))
        carries = {(d.source, d.target, d.kind, d.loop, d.distance)
                   for d in ir.dependencies}
        check("serial_carry_dependencies", carries == {
            ("p1_private_add", "p1_private_add", "carry", "p1_private_loop", 1),
            ("p2_private_add", "p2_private_add", "carry", "p2_private_loop", 1)},
            "one explicit loop-carried accumulator dependency per true serial private fold",
            ids=("p1_private_add", "p1_private_loop", "p2_private_add", "p2_private_loop"))

        output_local = E("add", E("mul", S("output_part"), C(4)), S("output_lane"))
        output_col = E("add", E("mul", out_i, C(1024)), E("mul", tx, C(8)))
        output_index = E("add", output_col, output_local)
        output_active = E("lt", E("add", E("mul", out_i, C(8)), E("shift_right", tx, C(4))),
                          C(49), dtype="bool")
        channel = E("add", E("mul", E("bit_and", S("bx"), C(31)), C(8)),
                    E("floordiv", output_index, C(784)))
        norm = E("mul", E("sub", E("cast", L("shared_buf_local_cast_1", output_local, dtype=dtype), dtype="fp32"),
                          L("mean_val"), dtype="fp32"), L("rstd"), dtype="fp32")
        affine = E("add", E("mul", norm,
                            E("cast", L("weight_local_cast_2", output_local, dtype=dtype), dtype="fp32"), dtype="fp32"),
                   E("cast", L("bias_local_cast_3", output_local, dtype=dtype), dtype="fp32"), dtype="fp32")
        output_expr = E("cast", affine, dtype=dtype)
        output_ok = (
            eq_node("output_tile_vector", "vector", children=("output_group_active",), domain="output_tiles") and
            eq_node("output_group_active", "if", condition=output_active,
                    children=("output_vec_parts", "store_output_vector")) and
            eq_node("output_vec_parts", "vector", children=("output_scalar_lanes",), domain="output_parts") and
            eq_node("output_scalar_lanes", "vector", children=("output_shared_vector_load",
                    "output_weight_scalar_load", "output_bias_scalar_load", "output_affine_value"), domain="output_lanes") and
            nodes["output_weight_scalar_load"].address == _address("weight", (channel,), output_active,
                    (CHANNELS,), (1,), dtype, "global") and
            nodes["output_bias_scalar_load"].address == _address("bias", (channel,), output_active,
                    (CHANNELS,), (1,), dtype, "global") and
            nodes["output_affine_value"].expression == output_expr and
            nodes["output_shared_vector_load"].address.indices == (C(0), output_index) and
            nodes["store_output_vector"].destination_address == _address("y", (S("bx"), output_col),
                    output_active, (128, VALID), (VALID, 1), dtype, "global") and
            nodes["output_shared_vector_load"].work.actual_executions == C(VALID) and
            nodes["store_output_vector"].work.actual_executions == C(784))
        check("output_guard_affine_and_channel", output_ok,
              "eight output tiles use the exact active guard, two vec4 pieces, per-scalar FP32 affine, channel=(blockIdx.x&31)*8+j//784, and 784 guarded uint4 stores",
              roles=("tir", "compile_input", "llvm", "host", "inputs"),
              ids=("output_tile_vector", "output_group_active", "output_shared_vector_load",
                   "output_weight_scalar_load", "output_bias_scalar_load", "output_affine_value", "store_output_vector"))

        required_nodes = _expected_nodes()
        check("complete_ir_node_inventory", set(nodes) == required_nodes,
              "all and only the declared input/padding, carry, two-helper, synchronization and output IR nodes exist",
              roles=("tir", "compile_input", "llvm"), ids=tuple(sorted(required_nodes)))

        barriers = [n for n in ir.nodes if n.kind == "sync" and n.sync and n.sync.kind == "barrier"]
        exchanges = [n for n in ir.nodes if n.kind == "sync" and n.sync and n.sync.kind == "shuffle"]
        barrier_ok = (len(barriers) == 7 and len(exchanges) == 14 and
                      all(n.work.unit == "barrier_rounds" and n.work.per_invocation == C(1) and
                          not n.work.domains and not n.work.incorporated_domains and
                          n.work.actual_executions == C(1) for n in barriers) and
                      all(n.work.unit == "exchange_rounds" and n.work.per_invocation == C(1) and
                          n.work.actual_executions == C(1) for n in exchanges))
        check("synchronization_count_units", barrier_ok,
              "exactly seven CTA barrier rounds and fourteen native exchange rounds; CTA participants are not multiplied into round counts",
              roles=("compile_input", "llvm"), ids=tuple(n.id for n in barriers + exchanges),
              fact="compiled synchronization count and unit")

        # Independent compile-fact -> IR ledger. The raw-source contract above
        # proves the facts; these rows make their typed IR destinations explicit.
        for key, ok, description, ids, roles in (
            ("ledger_public_views", observed_buffers.get("x", (None,))[3:] == ("public_x", 0) and
             observed_buffers.get("y", (None,))[3:] == ("public_y", 0),
             "frozen wrapper reshape and input metadata -> distinct NCHW public roots and contiguous core row aliases",
             ("x", "y", "public_x", "public_y"), ("inputs", "host", "wrapper_operator_leaf", "wrapper_kernel_leaf")),
            ("ledger_padding", input_structure and math_ok,
             "TIR/C zero-fill and 8192 native tile -> valid/pad guard, typed zero writes, all-value FP32 conversion",
             ("load_valid_input_vector", "write_zero_padding_vector", "cast_input_to_fp32"), ("tir", "compile_input", "llvm")),
            ("ledger_reductions", math_ok and carries == {
             ("p1_private_add", "p1_private_add", "carry", "p1_private_loop", 1),
             ("p2_private_add", "p2_private_add", "carry", "p2_private_loop", 1)},
             "TIR and MACA serial reduction order plus LLVM collective helpers -> two loops/carries, mean, padded-square correction and rstd",
             ("p1_private_loop", "p1_private_add", "p1_exchange_0", "compute_mean", "p2_private_loop", "p2_private_add", "compute_rstd"), ("tir", "compile_input", "llvm")),
            ("ledger_sync", barrier_ok,
             "reachable LLVM/helper synchronization and exchange instructions -> seven CTA rounds and fourteen exchanges",
             tuple(n.id for n in barriers + exchanges), ("compile_input", "llvm")),
            ("ledger_output", output_ok,
             "TIR/C output guard/channel/affine and public binding -> guarded output scalar path and global uint4 store",
             ("output_group_active", "output_weight_scalar_load", "output_bias_scalar_load", "output_affine_value", "store_output_vector"),
             ("tir", "compile_input", "llvm", "host", "inputs")),
        ):
            check(key, ok, description, roles=roles, ids=ids,
                  fact="compiler execution fact to typed IR independent audit ledger")

        partitions = {
            "cast_input_to_fp32": (native["parts"]["input1"], 64),
            "p1_native_fold": (native["parts"]["private1"], 1),
            "compute_mean": (native["parts"]["mean"], 1),
            "centered_square": (native["parts"]["squares"], 64),
            "p2_native_fold": (native["parts"]["private2"], 1),
            "compute_rstd": (native["parts"]["rstd"], 1),
            "output_affine_value": (native["parts"]["output"], 49),
        }
        check_partitions(by, llvm, ir, partitions, check, native["conditional_branches"])
        structural_view(ir, {
            "p1_native_fold": {"expanded": ("p1_private_add",), "domains": ("threads",)},
            "p2_native_fold": {"expanded": ("p2_private_add",), "domains": ("threads",)},
        }, check)
        shared_resource = next((x for x in ir.resources if x.name == "dynamic_shared_memory_bytes"), None)
        check("resource_and_shared_backing", shared_resource is not None and
              shared_resource.fact.value == resources["dynamic_shared_memory_bytes"] == 16896 and
              observed_buffers["shared_buf"][0] == (1, TILE) and
              observed_buffers["shared_buf"][4] == 0 and
              observed_buffers["workspace_1"][4] == 16384 and
              observed_buffers["workspace"][3:] == ("workspace_1", 0),
              "direct 16896-byte CTA allocation consists of an 8192-half tile at offset 0 and one reused 128-float scratch at offset 16384",
              roles=("actual_config", "compile_input", "llvm"),
              ids=("input_guarded_copy_vectors", "p1_workspace_store_0", "p2_workspace_store_0"),
              fact="resource identity and alias geometry")

        if not diagnostics:
            try:
                values = _cpu_witness(ir, dtype)
                check("bounded_cpu_values", True, "candidate IR matches independent dense padded GroupNorm reference at both CTA corners: " + repr(values),
                      roles=("tir", "compile_input", "llvm", "inputs"),
                      ids=("load_valid_input_vector", "compute_mean", "centered_square", "compute_rstd", "output_affine_value", "store_output_vector"),
                      fact="bounded synthetic CPU semantic witness")
            except Exception as exc:
                check("bounded_cpu_values", False, type(exc).__name__ + ": " + str(exc),
                      roles=("tir", "compile_input", "llvm", "inputs"),
                      ids=("load_valid_input_vector", "compute_mean", "centered_square", "compute_rstd", "output_affine_value", "store_output_vector"),
                      fact="bounded synthetic CPU semantic witness")
    except Exception as exc:
        check("audit_exception", False, type(exc).__name__ + ": " + str(exc),
              roles=("tir", "compile_input", "llvm"), ids=tuple(nodes))

    report = EvidenceAudit("ts-c500.audit/1.0", "partial" if diagnostics else "pass",
        AUDITOR,
        "independent raw TIR/MACA/LLVM/host/config parse, exact typed IR inventory and expressions, unique native work partitions, and bounded CPU execution; never calls extraction/build",
        tuple(lines), tuple(diagnostics),
        "real 128-thread, 128 CTA, fp16/bf16, 6272-valid/8192-padded frozen GroupNorm only; synthetic input values; not original input/device ULP/FTZ/physical-cost proof")
    return validate_audit(report)
