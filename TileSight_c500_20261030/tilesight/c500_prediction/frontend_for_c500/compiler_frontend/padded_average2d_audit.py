"""Independent evidence-to-IR audit for the admitted padded AvgPool2d domain.

This module does not call the family extractor, assembler, builder or exporter.
It reparses the selected evidence through the source contract, checks the typed
IR facts against independently stated structural requirements, and runs a
bounded synthetic CPU witness through the IR interpreter.
"""
from dataclasses import fields, is_dataclass
import json
import math

from .padded_average2d_contract import validate_sources
from .cpu_memory_audit import Execution, quantize
from ..execution_ir.schema import (Address, Diagnostic, Expr, SourceRef, Unknown,
                                  encode)
from ..execution_ir.validation import validate_ir
from ..unified_workflow.contracts import (AUDIT_VERSION, AuditLine,
                                           EvidenceAudit, validate_audit)

AUDITOR = "independent-padded-average2d/1"
SIZES = {"fp16": 2, "bf16": 2, "fp32": 4, "i32": 4, "i64": 8,
         "u8": 1, "u64": 8, "bool": 1}


def C(value, dtype="i64"):
    return Expr("const", dtype, value=value)


def S(name, dtype="i64"):
    return Expr("symbol", dtype, symbol=name)


def E(op, *args, dtype="i64"):
    return Expr(op, dtype, tuple(args))


def L(buffer, dtype):
    return Expr("load", dtype, (C(0),), buffer=buffer)


def _field_refs(value):
    if isinstance(value, SourceRef):
        yield value
    elif is_dataclass(value):
        for item in fields(value):
            yield from _field_refs(getattr(value, item.name))
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from _field_refs(item)


def _shape(buf):
    return tuple(x.value for x in buf.shape)


def _strides(buf):
    return tuple(x.value for x in buf.strides)


def _addr(ir_buffers, ident, indices):
    buf = ir_buffers[ident]
    offset = C(0)
    for index, stride in zip(indices, buf.strides):
        offset = E("add", offset, E("mul", index, stride))
    offset = E("mul", offset, C(SIZES[buf.storage_dtype]))
    return Address(ident, tuple(indices), offset, C(True, "bool"), buf.space)


def _sum_expr(value):
    if value is None:
        return None
    return value


def _profile(bundle):
    data, profile = validate_sources(bundle, reference_required=True)
    return data, profile


def _cpu_witness(ir, profile):
    dtype = "fp16" if profile["dtype"] == "float16" else "bf16"
    h = profile["input_spatial"]
    oh = profile["output_spatial"]
    window = profile["window"]
    padding = profile["padding"]
    divisor = profile["divisor"]
    channels = profile["public_shape"][1]

    # Synthetic public memory is generated from a deterministic address-only
    # function. It is not an archived input tensor or target-latency payload.
    factory = lambda index: (((index * 7) % 47) - 23) / 13.0
    first_last = (0, ir.stages[0].grid[0].value - 1)
    records = []
    for bx in first_last:
        execution = Execution(ir, {"public_x": factory}).run(bx=bx)
        observed_cells = {key for key in execution.mem.cells if key[0] == "public_out"}
        input_writes = {key for key in execution.mem.cells if key[0] == "public_x"}
        if len(observed_cells) != ir.stages[0].block[0].value or input_writes:
            raise ValueError("CPU witness wrote outside the public output root or skipped output lanes")

        max_abs = 0.0
        for tx in range(ir.stages[0].block[0].value):
            linear_out = bx * ir.stages[0].block[0].value + tx
            plane, spatial = divmod(linear_out, oh * oh)
            out_y, out_x = divmod(spatial, oh)
            accumulator = quantize(0.0, "fp32")
            for ky in range(window):
                for kx in range(window):
                    in_y = out_y * profile["stride"] - padding + ky
                    in_x = out_x * profile["stride"] - padding + kx
                    if 0 <= in_y < h and 0 <= in_x < h:
                        source_index = plane * h * h + in_y * h + in_x
                        source_value = quantize(factory(source_index), dtype)
                        source_value = quantize(source_value, "fp32")
                        accumulator = quantize(accumulator + source_value, "fp32")
            expected = quantize(accumulator / float(divisor), "fp32")
            expected = quantize(expected, dtype)
            public_index = (plane // channels, plane % channels, out_y, out_x)
            observed = execution.mem.read("public_out", public_index,
                                          {"tx": tx, "bx": bx})
            if observed != expected:
                raise ValueError("bounded padded AvgPool2d reference mismatch at " +
                                 repr((bx, tx, public_index, observed, expected)))
            max_abs = max(max_abs, abs(float(observed) - float(expected)))
        records.append({"cta": bx, "threads": ir.stages[0].block[0].value,
                        "outputs_checked": ir.stages[0].block[0].value,
                        "max_abs_vs_independent_reference": max_abs})
    return {"status": "pass", "records": records,
            "scope": "first and last real CTA, every participating thread, exact public backing and padded predicate; synthetic CPU values only"}


def audit(bundle, ir, alignment=()):
    artifacts = {a.role: a for a in bundle.artifacts}
    artifacts.update({a.id: a for a in bundle.artifacts})
    nodes = {n.id: n for n in ir.nodes}
    lines, diagnostics = [], []
    symbol = ir.stages[0].symbol if ir.stages else "padded_avg2d"

    def refs(roles):
        found = []
        for role in roles:
            item = artifacts.get(role)
            if item is not None:
                found.append(SourceRef(item.id, item.receipt.sha256, item.role,
                                       "selected admitted evidence", "compile_00/jit_00",
                                       "independent raw-source audit"))
        return tuple(found)

    def check(key, ok, detail, roles=("tir", "compile_input", "llvm"), ids=(),
              relation=None, fact="compiled execution fact"):
        good = bool(ok)
        covered = tuple(ids) if ids else tuple(nodes)
        lines.append(AuditLine(key, refs(roles), symbol, detail, fact, covered,
                               relation, "independent source-to-IR structural and CPU checks",
                               "mapped" if good else "conflict", "" if good else detail))
        if not good:
            diagnostics.append(Diagnostic("PADDED_AVG2D_" + key.upper(), "error",
                                          detail, covered, "blocks build/freeze/analyze"))
        return good

    data = profile = None
    try:
        validate_ir(ir)
    except Exception as error:
        check("ir_schema", False, "typed IR validation failed: " + str(error),
              roles=("tir", "compile_input", "llvm", "inputs"))
    try:
        data, profile = _profile(bundle)
    except Exception as error:
        check("raw_source_contract", False, "raw source reparse/contract failed: " +
              type(error).__name__ + ": " + str(error),
              roles=("tir", "compile_input", "generated", "llvm", "host", "inputs", "invocation", "avgpool_impl"))

    check("route_identity", bundle.status == "ready" and
          ir.case_id == bundle.identity.case_id and
          ir.fixture_kind == "compiler_extraction" and
          ir.schema == "ts-c500.execution-ir/1.3" and
          ir.frontend_version == "compiled-padded-average2d/1" and
          ir.rule_versions == ("m2.padded_avg_pool2d_scalar/1",),
          "versioned candidate is tied to this admitted case and the registered AvgPool2d rule",
          roles=("manifest", "tir", "compile_input", "llvm", "inputs"), ids=tuple(nodes))

    if data is not None and profile is not None:
        by, tir, maca, host, llvm, resource = data
        expected_grid = tuple(profile["grid"])
        stage = ir.stages[0] if len(ir.stages) == 1 else None
        stage_ok = (stage is not None and stage.id == "core" and stage.ordinal == 0 and
                    stage.role == "core" and stage.symbol == maca["symbol"] and
                    stage.compile_instance == "compile_00/jit_00" and
                    tuple(v.value for v in stage.grid) == expected_grid == tir["grid"] and
                    tuple(v.value for v in stage.block) == (256, 1, 1) == tir["block"] and
                    stage.device_sha256 == by["binary"].receipt.sha256 and
                    stage.host_sha256 == by["host"].receipt.sha256 and
                    tuple((x.formal, x.actual, x.position, x.identity)
                          for x in stage.bindings) ==
                    (("out", "out", 0, "kernel_output_view"),
                     ("x", "x", 1, "kernel_view")) and
                    tuple(stage.roots) == ("thread_region",))
        check("launch_host_binding", stage_ok,
              "core symbol, exact selected device/host bytes, launch geometry and packed out/x ABI",
              roles=("actual_config", "host", "binary", "compile_records", "jit_records", "tir", "inputs"),
              ids=tuple(stage.roots) if stage else ())

        parsed_native = [(v["symbol"], v["parameters"], tuple(v["blocks"]),
                          [(i["id"], i["result"], i["opcode"], i["representation_type"],
                            i["operands"], i["successors"], i["callees"], i["block"],
                            i["text"], str(i["line"])) for i in v["instructions"]])
                         for v in llvm["reachable"]]
        retained_native = [(v.symbol, v.parameters, tuple(v.blocks),
                            [(i.id, i.result, i.opcode, i.representation_type,
                              i.operands, i.successors, i.callees, i.block,
                              i.expression_syntax, i.source.locator)
                             for i in v.instructions]) for v in ir.native_functions]
        check("llvm_graph_retained", retained_native == parsed_native and
              ir.excluded_functions == llvm["excluded_functions"],
              "all selected LLVM SSA/CFG/helper evidence is retained exactly once in IR",
              roles=("llvm", "binary", "compile_input"), ids=tuple(nodes),
              relation="TIR/MACA/LLVM evidence is associated on the same selected compile instance; source layers do not add work")

        public_shape = tuple(profile["public_shape"])
        planes, h, _ = tir["buffers"]["x"]["shape"]
        oh = tir["buffers"]["out"]["shape"][1]
        ir_dtype = {"float16": "fp16", "bfloat16": "bf16"}[profile["dtype"]]
        expected_public_out = (public_shape[0], public_shape[1], oh, oh)
        expected_buffers = set(tir["buffers"]) | {
            "public_x", "public_out", "pool_input", "pool_input_fp32",
            "pool_sum", "pool_average", "pool_output"}
        observed_buffers = {b.id: b for b in ir.buffers}
        buffer_ok = set(observed_buffers) == expected_buffers
        for ident, buf in observed_buffers.items():
            want = None
            if ident == "x":
                want = (tuple(tir["buffers"]["x"]["shape"]), ir_dtype, "global", "public_x", 0, "kernel_view")
            elif ident == "out":
                want = (tuple(tir["buffers"]["out"]["shape"]), ir_dtype, "global", "public_out", 0, "kernel_output_view")
            elif ident == "public_x":
                want = (public_shape, ir_dtype, "global", None, None, "public_input")
            elif ident == "public_out":
                want = (expected_public_out, ir_dtype, "global", None, None, "public_output")
            elif ident in {"pool_input", "pool_input_fp32", "pool_sum", "pool_average", "pool_output"}:
                dt = ir_dtype if ident in {"pool_input", "pool_output"} else "fp32"
                want = ((1,), dt, "private", None, None, "workspace")
            elif ident in tir["buffers"]:
                item = tir["buffers"][ident]
                dt = {"float16": "fp16", "bfloat16": "bf16", "float32": "fp32",
                      "float64": "fp64", "int32": "i32", "int64": "i64",
                      "uint8": "u8", "uint64": "u64", "int8": "i8"}.get(item["dtype"], item["dtype"])
                space = "global" if item["scope"] == "global" else "shared" if item["scope"].startswith("shared") else "private"
                alias = "public_x" if ident == "x" else "public_out" if ident == "out" else None
                offset = 0 if alias else None
                identity = "kernel_view" if ident == "x" else "kernel_output_view" if ident == "out" else "public_output" if space == "global" else "workspace"
                want = (tuple(item["shape"]), dt, space, alias, offset, identity)
            if want is None:
                buffer_ok = False
                continue
            actual = (_shape(buf), buf.storage_dtype, buf.space, buf.alias_of,
                      buf.byte_offset.value if buf.byte_offset else None, buf.identity)
            strides = _strides(buf)
            contiguous = tuple(math.prod(want[0][i + 1:]) for i in range(len(want[0])))
            if (actual != want or strides != contiguous or buf.scope != "root" or
                    buf.layout != "row_major logical view; native LLVM GEP graph retained"):
                buffer_ok = False
        check("public_core_buffers", buffer_ok,
              "public NCHW input/output backing, flattened NC core views, exact shape/stride/dtype and zero-offset aliases",
              roles=("inputs", "host", "tir", "compile_input", "avgpool_impl", "wrapper_operator_leaf"),
              ids=("load_pool_input", "store_pool_output"),
              relation="frozen AvgPool2d wrapper proves contiguous NCHW-to-NC plane views; output is separately allocated and reshaped back")

        domain_map = {d.id: d for d in ir.domains}
        domain_ok = set(domain_map) == {"threads", "kh_domain", "kw_domain"}
        domain_wants = {"threads": ("threads", "tx", 256, "threadIdx.x", "actual participating threads"),
                        "kh_domain": ("serial", "kh", profile["window"], "kernel_height", "actual T.grid row coordinate"),
                        "kw_domain": ("serial", "kw", profile["window"], "kernel_width", "actual nested T.grid column coordinate")}
        for ident, d in domain_map.items():
            want = domain_wants.get(ident)
            actual = (d.kind, d.iterator,
                      d.extent.value if isinstance(d.extent, Expr) else None,
                      d.dimension, d.participation)
            if want != actual or d.scope != "root" or d.active is not None:
                domain_ok = False
        check("thread_and_loop_domains", domain_ok,
              "one CTA thread domain and two nested serial source-window domains remain separate and are not multiplied twice",
              roles=("tir", "compile_input", "llvm"),
              ids=("thread_region", "window_height_loop", "window_width_loop"))

        expected_ids = {"initialize_sum", "load_pool_input", "promote_pool_input",
                        "accumulate_pool_sum", "pool_boundary_guard", "window_width_loop",
                        "window_height_loop", "read_sum_for_output", "normalize_pool_average",
                        "round_pool_output", "store_pool_output", "output_lane_mapping",
                        "thread_region"}
        node_ok = set(nodes) == expected_ids
        expected_structure = {
            "thread_region": ("parallel", ("output_lane_mapping",), "threads"),
            "output_lane_mapping": ("sequence", ("initialize_sum", "window_height_loop",
                "read_sum_for_output", "normalize_pool_average", "round_pool_output", "store_pool_output"), None),
            "window_height_loop": ("for", ("window_width_loop",), "kh_domain"),
            "window_width_loop": ("for", ("pool_boundary_guard",), "kw_domain"),
            "pool_boundary_guard": ("if", ("load_pool_input", "promote_pool_input", "accumulate_pool_sum"), None),
        }
        for ident, (kind, children, domain) in expected_structure.items():
            n = nodes.get(ident)
            if n is None or (n.kind, n.children, n.domain) != (kind, children, domain):
                node_ok = False

        window = profile["window"]
        stride = profile["stride"]
        padding = profile["padding"]
        divisor = profile["divisor"]
        index = E("add", E("mul", S("bx"), C(256)), S("tx"))
        row = E("floordiv", index, C(oh * oh))
        out_y = E("mod", E("floordiv", index, C(oh)), C(oh))
        out_x = E("mod", index, C(oh))
        in_y = E("add", E("sub", E("mul", out_y, C(stride)), C(padding)), S("kh"))
        in_x = E("add", E("sub", E("mul", out_x, C(stride)), C(padding)), S("kw"))
        bounds = E("and", E("ge", in_y, C(0), dtype="bool"),
                   E("and", E("lt", in_y, C(h), dtype="bool"),
                      E("and", E("ge", in_x, C(0), dtype="bool"),
                         E("lt", in_x, C(h), dtype="bool"), dtype="bool"), dtype="bool"), dtype="bool")
        expressions = {
            "initialize_sum": (C(0.0, "fp32"), (), ("total_val",)),
            "promote_pool_input": (E("cast", L("pool_input", ir_dtype), dtype="fp32"), ("pool_input",), ("pool_input_fp32",)),
            "accumulate_pool_sum": (E("add", L("total_val", "fp32"), L("pool_input_fp32", "fp32"), dtype="fp32"), ("total_val", "pool_input_fp32"), ("total_val",)),
            "read_sum_for_output": (L("total_val", "fp32"), ("total_val",), ("pool_sum",)),
            "normalize_pool_average": (E("div", L("pool_sum", "fp32"), C(float(divisor), "fp32"), dtype="fp32"), ("pool_sum",), ("pool_average",)),
            "round_pool_output": (E("cast", L("pool_average", "fp32"), dtype=ir_dtype), ("pool_average",), ("pool_output",)),
        }
        domains_by_node = {"initialize_sum": ("threads",),
                           "load_pool_input": ("threads", "kh_domain", "kw_domain"),
                           "promote_pool_input": ("threads", "kh_domain", "kw_domain"),
                           "accumulate_pool_sum": ("threads", "kh_domain", "kw_domain"),
                           "read_sum_for_output": ("threads",),
                           "normalize_pool_average": ("threads",),
                           "round_pool_output": ("threads",),
                           "store_pool_output": ("threads",)}
        node_map_ok = node_ok
        for ident, (expr, reads, writes) in expressions.items():
            n = nodes.get(ident)
            if n is None or n.kind != "math" or n.expression != expr or n.buffer_reads != reads or n.buffer_writes != writes:
                node_map_ok = False
                continue
            storage = observed_buffers[writes[0]].storage_dtype
            program_pricing = expr.dtype if expr.op in {"add", "mul"} and expr.dtype in {"fp16", "fp32"} else "fp32"
            if (n.types is None or n.types.mathematical != expr.dtype or
                    n.types.storage != storage or n.types.llvm_representation != "see typed native SSA" or
                    n.types.execution_work != expr.dtype or n.types.program_pricing != program_pricing or
                    n.types.rounding != "source and LLVM rounding retained" or
                    n.destination_address != _addr(observed_buffers, writes[0], (C(0),))):
                node_map_ok = False
        read = nodes.get("load_pool_input")
        if read is None or read.kind != "read" or read.buffer_reads != ("x",) or read.buffer_writes != ("pool_input",):
            node_map_ok = False
        elif (read.address != _addr(observed_buffers, "x", (row, in_y, in_x)) or
              read.destination_address != _addr(observed_buffers, "pool_input", (C(0),))):
            node_map_ok = False
        if read and read.address and read.destination_address:
            node_map_ok &= read.address.mask == C(True, "bool") and read.destination_address.mask == C(True, "bool")
        store = nodes.get("store_pool_output")
        if store is None or store.kind != "write" or store.buffer_reads != ("pool_output",) or store.buffer_writes != ("out",):
            node_map_ok = False
        elif (store.address != _addr(observed_buffers, "pool_output", (C(0),)) or
              store.destination_address != _addr(observed_buffers, "out", (row, out_y, out_x))):
            node_map_ok = False
        guard = nodes.get("pool_boundary_guard")
        if guard is None or guard.kind != "if" or guard.condition != bounds:
            node_map_ok = False

        domain_extents = {k: v.extent.value for k, v in domain_map.items() if isinstance(v.extent, Expr)}
        expected_work = {
            "initialize_sum": (1, "scalar_evaluations", ("threads",)),
            "load_pool_input": (SIZES[ir_dtype], "bytes", ("threads", "kh_domain", "kw_domain")),
            "promote_pool_input": (1, "scalar_evaluations", ("threads", "kh_domain", "kw_domain")),
            "accumulate_pool_sum": (1, "scalar_evaluations", ("threads", "kh_domain", "kw_domain")),
            "read_sum_for_output": (1, "scalar_evaluations", ("threads",)),
            "normalize_pool_average": (1, "scalar_evaluations", ("threads",)),
            "round_pool_output": (1, "scalar_evaluations", ("threads",)),
            "store_pool_output": (SIZES[ir_dtype], "bytes", ("threads",)),
        }
        for ident, (per, unit, counted_domains) in expected_work.items():
            n = nodes.get(ident)
            if n is None or n.work is None:
                node_map_ok = False
                continue
            work = n.work
            upper_executions = math.prod(domain_extents[d] for d in counted_domains)
            if (work.source_sites != 1 or work.per_invocation != C(per) or
                    work.unit != unit or work.domains != counted_domains or
                    work.incorporated_domains or work.billing_unit != "unbound" or
                    not isinstance(work.billed_amount, Unknown) or
                    not isinstance(work.conversion_rule, Unknown)):
                node_map_ok = False
            if ident in {"load_pool_input", "promote_pool_input", "accumulate_pool_sum"}:
                node_map_ok &= (isinstance(work.actual_executions, Unknown) and
                    work.actual_executions.reason == "active padded taps vary by output coordinate and CTA edge" and
                    "full-window upper-work projection" in work.actual_executions.impact)
            else:
                node_map_ok &= work.actual_executions == C(upper_executions)
        check("control_address_math_and_work", node_map_ok,
              "exact output coordinate, conditional padded input address, ordered FP32 recurrence/divisor/cast, and unit-separated work domains",
              roles=("tir", "compile_input", "generated", "llvm", "inputs", "avgpool_impl"),
              ids=tuple(expected_ids), relation="IR retains the source predicate; masked tap activity is unknown per CTA while charged work uses an explicit full-window upper bound")

        dependency_ok = {"window_column_sum_carry", "window_row_sum_carry"} == {d.id for d in ir.dependencies}
        wanted_dependencies = {
            ("window_column_sum_carry", "carry", "accumulate_pool_sum", "accumulate_pool_sum", "total_val", "window_width_loop", 1),
            ("window_row_sum_carry", "carry", "accumulate_pool_sum", "accumulate_pool_sum", "total_val", "window_height_loop", 1)}
        got_dependencies = {(d.id, d.kind, d.source, d.target, d.value, d.loop, d.distance)
                            for d in ir.dependencies}
        dependency_ok &= got_dependencies == wanted_dependencies
        check("serial_sum_carry", dependency_ok,
              "per-output sum initializes once, carries across each inner row/column loop and is consumed after both loops",
              roles=("tir", "compile_input", "llvm"),
              ids=("initialize_sum", "accumulate_pool_sum", "window_width_loop", "window_height_loop", "read_sum_for_output"))

        links = {a.id: a for a in ir.alignments}
        public_proof = json.loads(links["public_core_flattened_binding"].proof) if "public_core_flattened_binding" in links else {}
        bounds_proof = json.loads(links["padded_window_bounds"].proof) if "padded_window_bounds" in links else {}
        alignment_ok = (set(links) == {"parallel_output_lane", "padded_window_bounds",
                                     "compiled_pool_graph", "public_core_flattened_binding",
                                     "canonical_native_projection"} and
                        links["parallel_output_lane"].relation == "lowered" and
                        set(links["parallel_output_lane"].nodes) == {"thread_region", "store_pool_output"} and
                        links["padded_window_bounds"].relation == "retained" and
                        set(links["padded_window_bounds"].nodes) == {"pool_boundary_guard", "load_pool_input"} and
                        bounds_proof == {"stride": stride, "padding": padding,
                                         "window": [window, window], "divisor": divisor,
                                         "edge_predicate": "0<=ih<H and 0<=iw<H",
                                         "false_guard_projection": "full source-window upper-work projection; IR retains exact edge condition"} and
                        links["compiled_pool_graph"].relation == "qualified_macro" and
                        set(links["compiled_pool_graph"].nodes) == expected_ids and
                        links["public_core_flattened_binding"].relation == "host_bound" and
                        set(links["public_core_flattened_binding"].nodes) == {"load_pool_input", "store_pool_output"} and
                        public_proof.get("input_public_shape") == list(profile["public_shape"]) and
                        public_proof.get("input_core_shape") == list(tir["buffers"]["x"]["shape"]) and
                        public_proof.get("output_public_shape") == list(expected_public_out) and
                        public_proof.get("output_core_shape") == list(tir["buffers"]["out"]["shape"]) and
                        public_proof.get("view") == "contiguous NCHW <-> plane-major NC views, zero byte offset")
        check("cross_layer_relations", alignment_ok,
              "compiler graph, public/core alias proof, exact masked edge condition, and output-lane mapping are attached to their IR nodes",
              roles=("tir", "compile_input", "llvm", "host", "inputs", "avgpool_impl", "wrapper_operator_leaf"),
              ids=tuple(expected_ids), relation="source layers are evidence for one execution graph and are never additively counted")

        hashes = {a.id: a.receipt.sha256 for a in bundle.artifacts}
        all_sources = tuple(_field_refs(ir))
        hash_ok = bool(all_sources) and all(ref.artifact_id in hashes and hashes[ref.artifact_id] == ref.sha256
                                            for ref in all_sources)
        check("source_hash_pins", hash_ok,
              "every IR source reference names the exact selected artifact bytes; source identity mismatch is not replaced by checkout",
              roles=tuple(dict.fromkeys(a.role for a in bundle.artifacts)), ids=tuple(nodes))

        cpu_ok = False
        cpu_detail = "not run because raw source/profile admission failed"
        try:
            witness = _cpu_witness(ir, profile)
            cpu_ok = witness["status"] == "pass"
            cpu_detail = json.dumps(witness, sort_keys=True)
        except Exception as error:
            cpu_detail = type(error).__name__ + ": " + str(error)
        check("bounded_cpu_witness", cpu_ok,
              "all threads in the first and last CTA match an independently computed padded-window reference; " + cpu_detail,
              roles=("inputs", "tir", "compile_input", "avgpool_impl", "wrapper_operator_leaf"),
              ids=("load_pool_input", "pool_boundary_guard", "accumulate_pool_sum", "normalize_pool_average", "store_pool_output"),
              fact="synthetic CPU semantic witness, not archived-input replay")

    status = "failed" if diagnostics else "pass"
    result = EvidenceAudit(AUDIT_VERSION, status, AUDITOR,
                           "independent parser/typed-field comparison and bounded CPU reference; extractor and Program builder are not called",
                           tuple(lines), tuple(diagnostics),
                           "source-located compiler facts, public/core binding, exact loop/mask/work/carry mapping, typed LLVM graph and all-thread CTA-edge CPU witness")
    validate_audit(result)
    return result
