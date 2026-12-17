"""Independent evidence audit for the two fused residual normalization families.

The auditor reparses the admitted archived sources and compares them against a
static evidence contract. It does not call the frontend adapter or Program
builder. CPU values are checked with synthetic public buffers; this is not a
replay of deleted inputs or a device rounding certification.
"""
import ast
import hashlib
import itertools
import json
import math
from dataclasses import fields, is_dataclass
from .contract_paths import CONTRACTS_DIR

from .additive_contract import c_tokens
from .address_audit import symbols as expr_symbols
from .cpu_memory_audit import Execution, SIZE, quantize, value
from .norm_reduction_contract import native_graph
from .parsers.static import host_model, llvm_module, maca_model, tir_model
from ..execution_ir.schema import Diagnostic, Expr, SourceRef
from ..execution_ir.validation import validate_ir
from ..unified_workflow.contracts import AuditLine, EvidenceAudit, validate_audit

CONTRACT_ROOT = CONTRACTS_DIR
AUDITOR = "independent-fused-add-normalization/1"
RMS = "fused_add_rms_norm"
LAYER = "fused_add_layer_norm"


def _need(ok, message):
    if not ok:
        raise ValueError(message)


def _expr_key(value_):
    if value_ is None:
        return None
    return (value_.op, value_.dtype, value_.value, value_.symbol,
            value_.buffer, tuple(_expr_key(arg) for arg in value_.args))


def C(value_, dtype="i64"):
    return Expr("const", dtype, value=value_)


def S(name, dtype="i64"):
    return Expr("symbol", dtype, symbol=name)


def E(op, *args, dtype="i64"):
    return Expr(op, dtype, tuple(args))


def L(buffer, *indices, dtype="fp32"):
    return Expr("load", dtype, tuple(indices) if indices else (C(0),), buffer=buffer)


def _refs(value_):
    if isinstance(value_, SourceRef):
        yield value_
    elif is_dataclass(value_):
        for item in fields(value_):
            yield from _refs(getattr(value_, item.name))
    elif isinstance(value_, (tuple, list)):
        for item in value_:
            yield from _refs(item)


def _native_ir_view(ir):
    return [(fn.symbol, fn.parameters, tuple(fn.blocks),
             [(ins.id, ins.result, ins.opcode, ins.representation_type,
               ins.operands, ins.successors, ins.callees, ins.block,
               ins.expression_syntax, ins.source.locator)
              for ins in fn.instructions]) for fn in ir.native_functions]


def _native_raw_view(llvm):
    return [(fn["symbol"], fn["parameters"], tuple(fn["blocks"]),
             [(ins["id"], ins["result"], ins["opcode"], ins["representation_type"],
               ins["operands"], ins["successors"], ins["callees"], ins["block"],
               ins["text"], str(ins["line"])) for ins in fn["instructions"]])
            for fn in llvm["reachable"]]


def _address_formula(indices, strides, dtype):
    offset = C(0)
    for index, stride in zip(indices, strides):
        offset = E("add", offset, E("mul", index, C(stride)))
    return E("mul", offset, C(SIZE[dtype]))


def _check_sampled_bounds(ir):
    """Check index/offset agreement and boundary witnesses for every address."""
    buffers = {buf.id: buf for buf in ir.buffers}
    domains = {domain.iterator: domain.extent.value for domain in ir.domains}
    domains.update(bx=ir.stages[0].grid[0].value,
                   by=ir.stages[0].grid[1].value,
                   tx=ir.stages[0].block[0].value)
    failures = []
    for node in ir.nodes:
        for addr in (node.address, node.destination_address):
            if addr is None:
                continue
            buf = buffers.get(addr.buffer)
            if buf is None or addr.space != buf.space:
                failures.append(node.id + ": address buffer/space mismatch")
                continue
            shape = tuple(dim.value for dim in buf.shape)
            strides = tuple(stride.value for stride in buf.strides)
            if len(addr.indices) != len(shape):
                failures.append(node.id + ": index rank mismatch")
                continue
            expected = _address_formula(addr.indices, strides, buf.storage_dtype)
            if _expr_key(addr.byte_offset) != _expr_key(expected):
                failures.append(node.id + ": byte offset is not derived from declared typed indices")
                continue
            names = sorted(expr_symbols(addr.byte_offset) | expr_symbols(addr.mask) |
                           set().union(*(expr_symbols(index) for index in addr.indices)))
            if not set(names) <= set(domains):
                failures.append(node.id + ": address contains unbounded symbol")
                continue
            samples = []
            for name in names:
                upper = domains[name] - 1
                samples.append(tuple(dict.fromkeys((0, upper // 2, upper))))
            for values in itertools.product(*samples):
                env = dict(zip(names, values))
                try:
                    if not value(addr.mask, env, None):
                        continue
                    indices = tuple(int(value(index, env, None)) for index in addr.indices)
                    offset = int(value(addr.byte_offset, env, None))
                except Exception as error:
                    failures.append(node.id + ": address evaluation failed: " + str(error))
                    break
                if any(index < 0 or index >= extent for index, extent in zip(indices, shape)):
                    failures.append(node.id + ": sampled address escapes view")
                    break
                linear = sum(index * stride for index, stride in zip(indices, strides))
                if offset != linear * SIZE[buf.storage_dtype]:
                    failures.append(node.id + ": sampled byte offset disagrees with indices")
                    break
                access = (node.work.per_invocation.value if node.work is not None and
                          node.kind in {"read", "write"} else SIZE[buf.storage_dtype])
                if offset + access > math.prod(shape) * SIZE[buf.storage_dtype]:
                    failures.append(node.id + ": sampled access crosses allocation")
                    break
    return failures


def _public_expected(family, rows, columns, dtype):
    result = {
        "x": ((rows, columns), dtype, "public_input"),
        "residual": ((rows, columns), dtype, "public_input"),
        "weight": ((columns,), dtype, "public_input"),
        "y": ((rows, columns), dtype, "public_output"),
        "residual_out": ((rows, columns), dtype, "public_output"),
    }
    if family == LAYER:
        result["bias"] = ((columns,), dtype, "public_input")
    return result


def _expressions_match(nodes, family, dtype, columns):
    def same(node, expected):
        actual = nodes.get(node)
        return actual is not None and _expr_key(actual.expression) == _expr_key(expected)

    if family == RMS:
        residual = E("add", L("a", S("i_inner"), dtype=dtype),
                     L("b", S("i_inner"), dtype=dtype), dtype=dtype)
        promote = E("cast", L("b", S("i_inner"), dtype=dtype), dtype="fp32")
        square_sum = E("add", L("acc"), E("mul", L("v_tmp"), L("v_tmp"), dtype="fp32"), dtype="fp32")
        rrms = E("rsqrt", E("add", E("mul", L("acc"), C(1.0 / columns, "fp32"), dtype="fp32"),
                                  C(1.0e-6, "fp32"), dtype="fp32"), dtype="fp32")
        output = E("cast", E("mul", E("mul", E("cast", L("a", S("out_i"), dtype=dtype), dtype="fp32"),
                                          L("scale_tmp"), dtype="fp32"),
                                     E("cast", L("b", S("out_i"), dtype=dtype), dtype="fp32"),
                                     dtype="fp32"), dtype=dtype)
        return (same("storage_residual_add", residual) and same("promote_residual", promote) and
                same("square_sum_update", square_sum) and same("compute_rrms", rrms) and
                same("normalized_output", output))

    j = S("j")
    expected = {
        "fp32_residual_add": E("add", E("cast", L("x_local", j, dtype=dtype), dtype="fp32"),
                                E("cast", L("r_local", j, dtype=dtype), dtype="fp32"), dtype="fp32"),
        "rounded_residual_value": E("cast", L("add_f32", j), dtype=dtype),
        "centered_square": E("mul", E("sub", L("add_f32", j), L("mean_val"), dtype="fp32"),
                             E("sub", L("add_f32", j), L("mean_val"), dtype="fp32"), dtype="fp32"),
        "compute_mean": E("div", L("acc"), C(float(columns), "fp32"), dtype="fp32"),
        "compute_rstd": E("rsqrt", E("add", E("div", L("acc"), C(float(columns), "fp32"), dtype="fp32"),
                                         C(1.0e-5, "fp32"), dtype="fp32"), dtype="fp32"),
    }
    out_j = S("out_j")
    affine_x = E("add", E("mul", S("out_g"), C(8)), out_j)
    affine = E("cast", E("add",
                         E("mul", E("mul", E("sub", E("cast", L("x_local", affine_x, dtype=dtype), dtype="fp32"),
                                              L("mean_val"), dtype="fp32"), L("rstd"), dtype="fp32"),
                              E("cast", L("weight_local_cast_1", out_j, dtype=dtype), dtype="fp32"),
                              dtype="fp32"),
                         E("cast", L("bias_local_cast_2", out_j, dtype=dtype), dtype="fp32"),
                         dtype="fp32"), dtype=dtype)
    expected["affine_output"] = affine
    return all(same(name, expr) for name, expr in expected.items())


def _cpu_witness(ir, family, dtype, columns, rows):
    def xfactory(i):
        col = i % columns
        return (((col * 7 + 3) % 31) - 15) / 16.0

    def residual_factory(i):
        col = i % columns
        return (((col * 11 + 5) % 37) - 18) / 32.0

    def weight_factory(i):
        col = i % columns
        return (((col * 3 + 1) % 19) - 9) / 16.0

    def bias_factory(i):
        col = i % columns
        return (((col * 5 + 2) % 23) - 11) / 32.0

    factories = {"x": xfactory, "residual": residual_factory, "weight": weight_factory}
    if family == LAYER:
        factories["bias"] = bias_factory
    tolerance = 0.002 if dtype == "fp16" else 0.025
    outcomes = []
    for row in (0, rows - 1):
        execution = Execution(ir, factories).run(bx=row)
        xs = [quantize(xfactory(row * columns + col), dtype) for col in range(columns)]
        residuals = [quantize(residual_factory(row * columns + col), dtype) for col in range(columns)]
        if family == RMS:
            residual_value = [quantize(float(x) + float(r), dtype) for x, r in zip(xs, residuals)]
            square_sum = math.fsum(float(v) * float(v) for v in residual_value)
            scale = 1.0 / math.sqrt(square_sum / columns + 1.0e-6)
            residual_reference = residual_value
            output_reference = [quantize(float(v) * scale * float(quantize(weight_factory(row * columns + col), dtype)), dtype)
                                for col, v in enumerate(residual_value)]
        else:
            full_add = [quantize(float(x) + float(r), "fp32") for x, r in zip(xs, residuals)]
            mean = math.fsum(full_add) / columns
            variance = math.fsum((float(value_) - mean) ** 2 for value_ in full_add) / columns
            rstd = 1.0 / math.sqrt(variance + 1.0e-5)
            residual_reference = [quantize(value_, dtype) for value_ in full_add]
            output_reference = []
            for col, (raw, residual_value) in enumerate(zip(full_add, residual_reference)):
                weight = quantize(weight_factory(row * columns + col), dtype)
                bias = quantize(bias_factory(row * columns + col), dtype)
                centered = quantize(float(residual_value) - mean, "fp32")
                normalized = quantize(centered * rstd, "fp32")
                scaled = quantize(normalized * float(weight), "fp32")
                output_reference.append(quantize(scaled + float(bias), dtype))

        max_y = max_residual = 0.0
        for col in range(columns):
            observed_y = execution.mem.read("y", (row, col), {"tx": 0, "bx": row})
            observed_r = execution.mem.read("residual_out", (row, col), {"tx": 0, "bx": row})
            max_y = max(max_y, abs(float(observed_y) - float(output_reference[col])))
            max_residual = max(max_residual, abs(float(observed_r) - float(residual_reference[col])))
        expected_barriers, expected_exchanges = ((2, 5) if family == RMS else (5, 14))
        if execution.barriers != expected_barriers or execution.exchanges != expected_exchanges:
            raise ValueError("CPU collective witness mismatch: " + repr((execution.barriers, execution.exchanges)))
        expected_output_count = columns
        for output in ("y", "residual_out"):
            writes = sum(1 for key in execution.mem.cells if key[0] == output)
            if writes != expected_output_count:
                raise ValueError(output + " write coverage is " + str(writes))
        if any(key[0] in {"x", "residual", "weight", "bias"} for key in execution.mem.cells):
            raise ValueError("CPU witness wrote into a public input")
        if max_y > tolerance or max_residual > tolerance:
            raise ValueError("CPU independent reference mismatch " + repr((max_y, max_residual, tolerance)))
        outcomes.append({"cta": row, "outputs_per_public_buffer": expected_output_count,
                         "max_abs_y": max_y, "max_abs_residual_out": max_residual,
                         "barrier_rounds": execution.barriers, "exchange_rounds": execution.exchanges,
                         "scope": "synthetic original-domain row witness; no original tensor or device ULP claim"})
    return outcomes


def audit(bundle, ir, alignment=()):
    by = {artifact.role: artifact for artifact in bundle.artifacts}
    by.update({artifact.id: artifact for artifact in bundle.artifacts})
    nodes = {node.id: node for node in ir.nodes}
    lines, diagnostics = [], []

    def check(name, ok, detail, roles=("tir", "compile_input", "llvm"), ids=None):
        ok = bool(ok)
        refs = tuple(SourceRef(by[role].id, by[role].receipt.sha256, role,
                               "admitted raw artifact", "selected core", "independent evidence audit")
                     for role in roles if role in by)
        if not refs and bundle.artifacts:
            artifact = bundle.artifacts[0]
            refs = (SourceRef(artifact.id, artifact.receipt.sha256, artifact.role,
                              "audit failure context", "selected core", "independent evidence audit"),)
        selected = tuple(ids) if ids is not None else tuple(nodes)
        lines.append(AuditLine(name, refs, ir.stages[0].symbol if ir.stages else "?",
                               detail, "compiled execution fact", selected, None,
                               "independent raw-source reparse and typed-IR contract comparison",
                               "mapped" if ok else "conflict", "" if ok else detail))
        if not ok:
            diagnostics.append(Diagnostic("FUSED_ADD_NORM_" + name.upper(), "error", detail,
                                          selected, "blocks build/freeze/analyze"))
        return ok

    try:
        validate_ir(ir)
        _need(bundle.status == "ready", "hash-verified ready compiler evidence required")
        required = {"tir", "compile_input", "generated", "llvm", "host", "binary", "bitcode",
                    "actual_config", "inputs", "environment", "extraction", "compile_records",
                    "jit_records", "tl_common_header", "tl_reduce_header"}
        _need(required <= set(by), "complete selected compiler evidence bundle required")
        tir = tir_model(by["tir"].payload)
        public = {name for name, buffer in tir["buffers"].items() if buffer["scope"] == "global"}
        family = RMS if public == {"x", "residual", "weight", "y", "residual_out"} else \
                 LAYER if public == {"x", "residual", "weight", "bias", "y", "residual_out"} else None
        _need(family is not None, "public TIR ABI outside both fused normalization signatures")
        rows, columns = tir["buffers"]["x"]["shape"]
        dtype = tir["buffers"]["x"]["dtype"]
        _need(rows == 2048 and columns in (4096, 8192) and dtype in ("float16", "bfloat16"),
              "original archived 2048x4096/8192 FP16/BF16 domain required")
        expected_name = "compiled-" + family.replace("_", "-") + "/1"
        rule = "m2." + family + "/1"
        contract_path = CONTRACT_ROOT / (family + "_" + ("fp16" if dtype == "float16" else "bf16") + "_" + str(columns) + ".json")
        contract = json.loads(contract_path.read_text())
        _need(contract.get("schema") == "ts-c500.fused-add-norm-native-contract/1" and
              contract.get("nature") == "static_contract_from_real_archived_compiler_evidence" and
              contract.get("algorithm_family") == family and contract.get("storage_dtype") == dtype and
              contract.get("columns") == columns, "registered source contract family/domain mismatch")

        hashes = {artifact.id: artifact.receipt.sha256 for artifact in bundle.artifacts}
        hashes.update({artifact.role: artifact.receipt.sha256 for artifact in bundle.artifacts})
        artifact_matches = all(key in hashes and hashes[key] == digest
                               for key, digest in contract["artifact_sha256"].items())
        maca = maca_model(by["compile_input"].payload)
        host = host_model(by["host"].payload, maca["symbol"], maca["parameters"])
        llvm = llvm_module(by["llvm"].payload, maca["symbol"])
        tir_hash = hashlib.sha256(ast.dump(tir["tree"], include_attributes=False).encode()).hexdigest()
        token_hash = hashlib.sha256(json.dumps(c_tokens(by["compile_input"].payload, maca["symbol"]),
                                                sort_keys=True, separators=(",", ":"),
                                                ensure_ascii=True).encode()).hexdigest()
        llvm_hash = hashlib.sha256(json.dumps(native_graph(llvm["reachable"][0]),
                                               sort_keys=True, separators=(",", ":"),
                                               ensure_ascii=True).encode()).hexdigest()
        check("compiled_source_contract", artifact_matches and tir_hash == contract["tir_ast_sha256"] and
              token_hash == contract["compile_input_token_sha256"] and
              llvm_hash == contract["llvm_reachable_graph_sha256"],
              "all selected artifact hashes plus complete TIR AST, actual compile-input token graph, and reachable LLVM graph match the registered original evidence contract",
              roles=tuple(contract["artifact_sha256"]))

        resources = by["actual_config"].payload["resources"]
        stage = ir.stages[0] if len(ir.stages) == 1 else None
        from .shared_layout import read_layout
        actual_layout=read_layout(tir,maca,resources,by['compile_input'].payload)
        shared_views={v['buffer']:v['byte_offset'] for v in actual_layout['views']}
        actual_config_ok = (maca["symbol"] == "main_kernel" and maca["threads"] == 128 and
                            tuple(resources["grid_" + key] for key in "xyz") == tir["grid"] and
                            tuple(resources["block_" + key] for key in "xyz") == tir["block"] and
                            tir["grid"] == (rows, 1, 1) and tir["block"] == (128, 1, 1) and
                            stage is not None and stage.ordinal == 0 and stage.role == "core" and
                            stage.symbol == maca["symbol"] and stage.device_sha256 == hashes["binary"] and
                            stage.host_sha256 == hashes["host"] and
                            tuple(value_.value for value_ in stage.grid) == tir["grid"] and
                            tuple(value_.value for value_ in stage.block) == tir["block"] and
                            [value_ for _, value_ in host["launch_integers"]] ==
                            [rows, 128, 1, 1, resources["dynamic_shared_memory_bytes"]])
        if family == RMS:
            expected_formals = ("residual", "residual_out", "weight", "x", "y")
            expected_public = (("x", 0), ("residual", 1), ("weight", 2), ("y", 3), ("residual_out", 4))
            expected_bindings = (("residual", "residual", 0), ("residual_out", "residual_out", 1),
                                 ("weight", "weight", 2), ("x", "x", 3), ("y", "y", 4))
            expected_resource = columns * 2 + 32
            actual_config_ok &= (maca["parameters"] == expected_formals and
                                 host["public_order"] == expected_public and
                                 host["bindings"] == expected_bindings and
                                 stage is not None and
                                 tuple((x.formal, x.actual, x.position) for x in stage.bindings) == expected_bindings and
                                 tuple((x.formal, x.actual, x.identity) for x in stage.bindings) ==
                                 tuple((a, b, "public_output" if a in {"y", "residual_out"} else "public_input")
                                       for a, b, _ in expected_bindings) and
                                 resources["dynamic_shared_memory_bytes"] == expected_resource and
                                 shared_views ==
                                 {"rrms": 0, "summed": 16, "warp_sums": 16 + columns * 2})
        else:
            expected_formals = ("bias", "residual", "residual_out", "weight", "x", "y")
            expected_public = (("x", 0), ("residual", 1), ("weight", 2), ("bias", 3),
                               ("y", 4), ("residual_out", 5))
            expected_bindings = (("bias", "bias", 0), ("residual", "residual", 1),
                                 ("residual_out", "residual_out", 2), ("weight", "weight", 3),
                                 ("x", "x", 4), ("y", "y", 5))
            actual_config_ok &= (maca["parameters"] == expected_formals and
                                 host["public_order"] == expected_public and
                                 host["bindings"] == expected_bindings and
                                 stage is not None and
                                 tuple((x.formal, x.actual, x.position) for x in stage.bindings) == expected_bindings and
                                 tuple((x.formal, x.actual, x.identity) for x in stage.bindings) ==
                                 tuple((a, b, "public_output" if a in {"y", "residual_out"} else "public_input")
                                       for a, b, _ in expected_bindings) and
                                 resources["dynamic_shared_memory_bytes"] == 512 and
                                 shared_views ==
                                 {"workspace": 0, "workspace_1": 0})
        check("actual_launch_host_and_binding", actual_config_ok,
              "actual compile symbol/grid/block/resource values and host public-to-core ordinal bindings agree with the IR stage",
              roles=("actual_config", "host", "binary", "inputs", "tir", "compile_input"),
              ids=stage.roots if stage else ())

        input_names = {tensor["name"] for tensor in by["inputs"].payload["tensors"]}
        expected_inputs = {"x", "residual", "weight"} | ({"bias"} if family == LAYER else set())
        input_metadata_ok = input_names == expected_inputs
        for tensor in by["inputs"].payload["tensors"]:
            source_buffer = tir["buffers"].get(tensor["name"])
            input_metadata_ok &= (source_buffer is not None and tuple(tensor["shape"]) == source_buffer["shape"] and
                                  tuple(tensor["stride"]) == (source_buffer["strides"] or
                                                              tuple(math.prod(source_buffer["shape"][i + 1:])
                                                                    for i in range(len(source_buffer["shape"])))) and
                                  tensor["dtype"] == dtype)
        check("public_input_metadata", input_metadata_ok,
              "selected tensor metadata names, shape, stride and storage dtype match TIR public inputs",
              roles=("inputs", "tir", "manifest"))

        buffers = {buffer.id: buffer for buffer in ir.buffers}
        expected_public_buffers = _public_expected(family, rows, columns,
                                                   "fp16" if dtype == "float16" else "bf16")
        public_buffer_ok = True
        for name, (shape, storage_dtype, identity) in expected_public_buffers.items():
            buffer = buffers.get(name)
            contiguous = tuple(math.prod(shape[i + 1:]) for i in range(len(shape)))
            public_buffer_ok &= (buffer is not None and buffer.space == "global" and
                                 buffer.storage_dtype == storage_dtype and
                                 tuple(x.value for x in buffer.shape) == shape and
                                 tuple(x.value for x in buffer.strides) == contiguous and
                                 buffer.identity == identity and buffer.alias_of is None and
                                 (buffer.byte_offset is None or buffer.byte_offset.value == 0))
        public_buffer_ok &= not any(buffers.get(name) is not None and
                                    buffers[name].alias_of in expected_inputs
                                    for name in ("y", "residual_out"))
        if family == RMS:
            shared_ok = (set(buffers) >= set(expected_public_buffers) | {
                "a", "b", "summed", "acc", "warp_sums", "rrms", "v_tmp",
                "shared_alignment_gap", *("shuffle_value_" + str(index) for index in range(5)),
                "warp_value", "scale_tmp"})
            shared_ok &= (buffers["summed"].space == "shared" and
                          buffers["summed"].storage_dtype == ("fp16" if dtype == "float16" else "bf16") and
                          tuple(x.value for x in buffers["summed"].shape) == (columns,) and
                          buffers["summed"].byte_offset.value == 16 and
                          buffers["warp_sums"].space == "shared" and
                          tuple(x.value for x in buffers["warp_sums"].shape) == (4,) and
                          buffers["warp_sums"].byte_offset.value == 16 + columns * 2 and
                          buffers["rrms"].space == "shared" and buffers["rrms"].byte_offset.value == 0 and
                          buffers["shared_alignment_gap"].space == "shared" and
                          buffers["shared_alignment_gap"].storage_dtype == "fp32" and
                          tuple(x.value for x in buffers["shared_alignment_gap"].shape) == (3,) and
                          buffers["shared_alignment_gap"].byte_offset.value == 4 and
                          all(buffer.space == "private" and buffer.identity == "workspace"
                              for name, buffer in buffers.items() if name not in expected_public_buffers and
                              name not in {"summed", "warp_sums", "rrms", "shared_alignment_gap"}))
            public_buffer_ok &= shared_ok and set(buffers) == set(expected_public_buffers) | {
                "a", "b", "summed", "acc", "warp_sums", "rrms", "v_tmp",
                "shared_alignment_gap", *("shuffle_value_" + str(index) for index in range(5)),
                "warp_value", "scale_tmp"}
        else:
            local_width = columns // 128
            expected_layer_aux = {"x_local", "r_local", "add_f32", "acc", "mean_val", "rstd",
                                  "workspace_1", "workspace", "weight_local_cast_1", "bias_local_cast_2",
                                  "y_local_cast", "p1_workspace_peer", "p2_workspace_peer",
                                  "p1_lane_identity_token", "p2_lane_identity_token"}
            expected_layer_aux |= {"p" + str(phase) + "_exchange_value_" + str(index)
                                   for phase in (1, 2) for index in range(7)}
            public_buffer_ok &= set(buffers) == set(expected_public_buffers) | expected_layer_aux
            public_buffer_ok &= (buffers.get("x_local") is not None and
                                 tuple(x.value for x in buffers["x_local"].shape) == (local_width,) and
                                 buffers["x_local"].storage_dtype == ("fp16" if dtype == "float16" else "bf16") and
                                 buffers["r_local"].storage_dtype == buffers["x_local"].storage_dtype and
                                 tuple(x.value for x in buffers["r_local"].shape) == (local_width,) and
                                 tuple(x.value for x in buffers["add_f32"].shape) == (local_width,) and
                                 buffers["add_f32"].storage_dtype == "fp32" and
                                 buffers["workspace"].alias_of == "workspace_1" and
                                 buffers["workspace"].byte_offset.value == buffers["workspace_1"].byte_offset.value == 0 and
                                 all(buffer.identity == "workspace" for name, buffer in buffers.items()
                                     if name not in expected_public_buffers))
        check("public_alias_and_private_workspace", public_buffer_ok,
              "exact public views/output separation, storage dtype, workspace alias and source-local buffer inventory",
              roles=("tir", "compile_input", "inputs", "actual_config"))

        refs = tuple(_refs(ir))
        source_hashes_ok = bool(refs) and all(hashes.get(ref.artifact_id) == ref.sha256 for ref in refs)
        check("ir_source_hashes", source_hashes_ok,
              "every IR source reference resolves to the hash of the selected EvidenceBundle artifact",
              roles=tuple(by))

        graph_ok = (_native_ir_view(ir) == _native_raw_view(llvm) and
                    ir.excluded_functions == llvm["excluded_functions"] and len(llvm["reachable"]) == 1)
        check("reachable_llvm_graph", graph_ok,
              "complete selected core/helper LLVM blocks, SSA instructions, operands, callees and excluded functions match typed IR",
              roles=("llvm", "binary", "bitcode", "compile_input"))

        expected_frontend = "compiled-fused-add-rms-norm/1" if family == RMS else \
                            "compiled-fused-add-layer-norm/1"
        route_ok = (ir.schema == "ts-c500.execution-ir/1.3" and ir.frontend_version == expected_frontend and
                    ir.rule_versions == (rule,) and ir.fixture_kind == "compiler_extraction" and
                    ir.case_id == bundle.identity.case_id)
        check("family_route_identity", route_ok,
              "structural signature-selected family, compiler-derived fixture identity and versioned rule match",
              roles=("tir", "manifest"))

        widths = {domain.id: domain.extent.value for domain in ir.domains}
        carry_ok = True
        if family == RMS:
            carry_ok &= widths.get("threads") == 128 and widths.get("steps") == columns // 1024 and \
                        widths.get("element_inner") == 8 and widths.get("warp_leaders") == 4 and \
                        widths.get("warp_fold") == 4 and widths.get("thread_zero_only") == 1 and \
                        widths.get("output_steps") == columns // 1024 and widths.get("output_elements") == 8
            carry_ok &= {dep.id for dep in ir.dependencies} == {"rms_acc_carry", "warp_acc_carry"} and \
                        all(dep.kind == "carry" and dep.distance == 1 and dep.source == dep.target and
                            dep.loop in {"element_loop", "warp_fold_loop"} for dep in ir.dependencies)
            syncs = [node for node in ir.nodes if node.sync is not None]
            carry_ok &= sum(node.sync.kind == "barrier" for node in syncs) == 2 and \
                        sum(node.exchange is not None and node.sync.kind == "shuffle" for node in syncs) == 5
            carry_ok &= all(node.work is not None and node.work.per_invocation.value == 1 and
                            node.work.unit == ("barrier_rounds" if node.sync.kind == "barrier" else "exchange_rounds") and
                            "threads" not in node.work.domains for node in syncs)
            formulas_ok = _expressions_match(nodes, family, "fp16" if dtype == "float16" else "bf16", columns)
            ids_ok = {"input_tile_loop", "element_loop", "warp_fold_loop", "output_tile_loop",
                      "compute_rrms", "store_residual_out", "store_normalized_y", "thread_region"} <= set(nodes)
        else:
            width = columns // 128
            carry_ok &= widths.get("threads") == 128 and widths.get("input_groups") == columns // 1024 and \
                        widths.get("columns_per_thread") == width and widths.get("p1_private_fold") == width and \
                        widths.get("p2_private_fold") == width and widths.get("output_groups") == columns // 1024 and \
                        widths.get("output_lanes") == 8
            carry_ok &= {dep.id for dep in ir.dependencies} == {"p1_accumulator_carry", "p2_accumulator_carry"} and \
                        all(dep.kind == "carry" and dep.distance == 1 and dep.source == dep.target and
                            dep.loop in {"p1_private_loop", "p2_private_loop"} for dep in ir.dependencies)
            syncs = [node for node in ir.nodes if node.sync is not None]
            carry_ok &= sum(node.sync.kind == "barrier" for node in syncs) == 5 and \
                        sum(node.exchange is not None and node.sync.kind == "shuffle" for node in syncs) == 14
            carry_ok &= all(node.work is not None and node.work.per_invocation.value == 1 and
                            node.work.unit == ("barrier_rounds" if node.sync.kind == "barrier" else "exchange_rounds") and
                            "threads" not in node.work.domains for node in syncs)
            macro_owners = [node for node in ir.nodes if node.kind == "macro"]
            owner_refs = [instruction.locator for owner in macro_owners for work in owner.primitive_work
                          for instruction in work.source_instructions]
            carry_ok &= len(macro_owners) == 6 and bool(owner_refs) and len(owner_refs) == len(set(owner_refs))
            formulas_ok = _expressions_match(nodes, family, "fp16" if dtype == "float16" else "bf16", columns)
            ids_ok = {"fp32_residual_add", "rounded_residual_value", "p1_private_loop", "compute_mean",
                      "centered_square", "p2_private_loop", "compute_rstd", "affine_output",
                      "store_residual_out", "store_y", "thread_region"} <= set(nodes)
        check("serial_carry_collective_domains", carry_ok and ids_ok,
              "true serial tile/private carries, active work domains, exact CTA barrier and exchange rounds, and unique native math ownership are represented without multiplying rounds by participating threads",
              roles=("tir", "compile_input", "llvm"))
        check("math_and_conversion_order", formulas_ok,
              "storage residual rounding versus FP32 statistic paths, denominators, epsilon, affine inputs and output codec agree with the typed source contract",
              roles=("tir", "compile_input", "llvm"))

        address_failures = _check_sampled_bounds(ir)
        check("typed_addresses_and_bounds", not address_failures,
              "all node address spaces, typed byte offsets, indices, masks and sampled original-domain bounds are consistent" +
              ("; " + "; ".join(address_failures[:5]) if address_failures else ""),
              roles=("tir", "compile_input", "llvm", "actual_config"))

        try:
            witness = _cpu_witness(ir, family, "fp16" if dtype == "float16" else "bf16", columns, rows)
            witness_ok = True
            witness_detail = "independent CPU reference checked both first and last original-domain rows: " + repr(witness)
        except Exception as error:
            witness_ok = False
            witness_detail = type(error).__name__ + ": " + str(error)
        check("bounded_cpu_values_and_memory", witness_ok, witness_detail,
              roles=("inputs", "tir", "compile_input", "llvm"))

        status = "pass" if not diagnostics else "partial"
        result = EvidenceAudit("ts-c500.audit/1.0", status, AUDITOR,
                               "separate raw-source and bounded CPU auditor; no extractor, builder, target runtime, original input payload, device ULP or physical-cost certification",
                               tuple(lines), tuple(diagnostics),
                               "original 2048x4096/8192 FP16/BF16 domains; all buffers, math, aliases, loops, carries, collective rounds and source hashes checked")
        return validate_audit(result)
    except Exception as error:
        diagnostic = Diagnostic("FUSED_ADD_NORM_AUDIT_FAILURE", "error",
                                 type(error).__name__ + ": " + str(error), tuple(nodes),
                                 "blocks build/freeze/analyze")
        result = EvidenceAudit("ts-c500.audit/1.0", "partial", AUDITOR,
                               "separate raw-source and bounded CPU auditor; no extractor, builder, target runtime or original input payload",
                               tuple(lines), tuple(diagnostics + [diagnostic]),
                               "compiler evidence contract, ABI, addresses, true serial/carry/collective structure and CPU witnesses")
        return result
