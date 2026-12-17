"""Independent source-to-IR audit for the MaxPool1d row-reduce contract."""
from dataclasses import fields, is_dataclass
import math
import re

from .pool1d_max_contract import validate_sources
from .cpu_memory_audit import Execution, quantize
from .parsers.static import split_args
from ..execution_ir.schema import (Address, Diagnostic, ExchangeOperation, Expr,
                                   SourceRef, SyncSpec)
from ..execution_ir.validation import validate_ir
from ..unified_workflow.contracts import (AUDIT_VERSION, AuditLine, EvidenceAudit,
                                          validate_audit)

AUDITOR = "independent-max-pool1d-rowreduce/1"
SIZES = {"fp16": 2, "bf16": 2, "fp32": 4, "i32": 4, "i64": 8, "bool": 1}


def C(value, dtype="i64"):
    return Expr("const", dtype, value=value)


def S(name, dtype="i64"):
    return Expr("symbol", dtype, symbol=name)


def E(op, *args, dtype="i64"):
    return Expr(op, dtype, tuple(args))


def _refs(bundle, roles):
    result = []
    for role in roles:
        item = next((a for a in bundle.artifacts if a.role == role or a.id == role), None)
        if item:
            result.append(SourceRef(item.id, item.receipt.sha256, item.role,
                                    "selected static compile evidence", "compile_00/jit_00",
                                    "independent MaxPool1d audit"))
    return tuple(result)


def _witness(ir, profile):
    dtype = "fp16" if profile["dtype"] == "float16" else "bf16"

    def source(index):
        if index % 101 in (0, 1):
            return float("nan")
        if index % 67 == 0:
            return -0.0
        return ((index * 31) % 257 - 128) / 23.0

    records = []
    for bx in (0, ir.stages[0].grid[0].value - 1):
        execution = Execution(ir, {"public_x": source}).run(bx=bx)
        writes = {cell for cell in execution.mem.cells if cell[0] == "public_out"}
        input_writes = {cell for cell in execution.mem.cells if cell[0] == "public_x"}
        if len(writes) != 8 or input_writes or execution.exchanges != 10 or execution.barriers != 0:
            raise ValueError("MaxPool1d witness observed wrong output/alias/collective path")
        max_abs = 0.0
        for out_lane in range(8):
            row = bx * 8 + out_lane
            values = [quantize(source(row * 128 + col), dtype) for col in range(128)]
            expected = (float("nan") if any(math.isnan(float(v)) for v in values)
                        else max(float(v) for v in values))
            expected = quantize(expected, dtype)
            public_index = (row // profile["public_shape"][1],
                            row % profile["public_shape"][1], 0)
            actual = execution.mem.read("public_out", public_index, {"bx": bx, "tx": out_lane * 16})
            if not ((math.isnan(float(actual)) and math.isnan(float(expected))) or actual == expected):
                raise ValueError("MaxPool1d CPU value mismatch " + repr((bx, out_lane, actual, expected)))
            if not math.isnan(float(actual)):
                max_abs = max(max_abs, abs(float(actual) - float(expected)))
        records.append({"cta": bx, "threads": 128, "outputs_checked": 8,
                        "values_per_output": 128, "shuffle_exchanges": execution.exchanges,
                        "cta_barriers": execution.barriers,
                        "max_abs_vs_independent_reference": max_abs})
    return {"status": "pass", "records": records,
            "scope": "first and last original CTA, every thread and all 128 input taps/output; synthetic CPU memory only"}


def audit(bundle, ir, alignment=()):
    nodes = {n.id: n for n in ir.nodes}
    buffers = {b.id: b for b in ir.buffers}
    domains = {d.id: d for d in ir.domains}
    lines, errors = [], []
    symbol = ir.stages[0].symbol if ir.stages else "_main_kernel"

    def check(key, ok, detail, ids=(), roles=("tir", "compile_input", "llvm")):
        covered = tuple(ids) if ids else tuple(nodes)
        lines.append(AuditLine(key, _refs(bundle, roles), symbol, detail,
                               "actual compiler execution fact", covered, None,
                               "independent typed structure check and synthetic CPU value witness",
                               "mapped" if ok else "conflict", "" if ok else detail))
        if not ok:
            errors.append(Diagnostic("POOL1D_" + key.upper(), "error", detail,
                                     tuple(ids), "blocks build/freeze/analyze"))

    try:
        validate_ir(ir)
        if tuple(alignment) != ir.alignments:
            raise ValueError("alignment argument differs from serialized IR")
        data, profile = validate_sources(bundle)
        by, tir, maca, host, llvm, resources = data
        stage = ir.stages[0]
        check("actual_launch_abi",
              len(ir.stages) == 1 and stage.role == "core" and stage.symbol == maca["symbol"] and
              stage.device_sha256 == by["binary"].receipt.sha256 and
              stage.host_sha256 == by["host"].receipt.sha256 and
              tuple(x.value for x in stage.grid) == tir["grid"] ==
              tuple(resources["grid_" + x] for x in "xyz") and
              tuple(x.value for x in stage.block) == tir["block"] == (128, 1, 1) and
              tuple((x.formal, x.actual, x.position) for x in stage.bindings) == host["bindings"],
              "stage must retain actual TIR/MCPTI launch and separate host/device identities",
              (stage.roots[0],), ("tir", "actual_config", "host", "binary"))

        expected_types = {"fp16" if profile["dtype"] == "float16" else "bf16"}
        expected_buffer_shapes = {
            "x": ((profile["rows"], 128), dtype_value(profile["dtype"]), "global", "public_x", "kernel_view"),
            "out": ((profile["rows"], 1), dtype_value(profile["dtype"]), "global", "public_out", "kernel_output_view"),
            "taps": ((8,), "fp32", "private", None, "workspace"),
            "nans": ((8,), "fp32", "private", None, "workspace"),
            "best": ((1,), "fp32", "private", None, "workspace"),
            "seen": ((1,), "fp32", "private", None, "workspace"),
            "pool_input_vector": ((8,), dtype_value(profile["dtype"]), "private", None, "workspace"),
            "pool_output_value": ((1,), dtype_value(profile["dtype"]), "private", None, "workspace"),
        }
        for family in ("max", "nan"):
            for i in range(5):
                expected_buffer_shapes[f"exchange_{family}_{i}"] = ((1,), "fp32", "private", None, "workspace")
        public_input_shape = tuple(profile["public_shape"])
        expected_buffer_shapes["public_x"] = (public_input_shape, dtype_value(profile["dtype"]),
                                                "global", None, "public_input")
        expected_buffer_shapes["public_out"] = ((public_input_shape[0], public_input_shape[1], 1),
                                                 dtype_value(profile["dtype"]), "global", None,
                                                 "public_output")
        if set(buffers) != set(expected_buffer_shapes):
            raise ValueError("missing/extra logical buffers or public alias roots")
        for key, expected in expected_buffer_shapes.items():
            b = buffers[key]
            got = (tuple(x.value for x in b.shape), b.storage_dtype, b.space, b.alias_of, b.identity)
            if got != expected or b.scope != "root":
                raise ValueError("buffer/root/shape/type/alias mismatch " + key + ": " + repr(got))
        check("public_core_alias_roots", True,
              "NCL public input aliases NC-L core; NC-1 output aliases a distinct NCL public output root",
              ("load_pool_row_fragment", "store_pool_output"),
              ("inputs", "wrapper_operator_leaf", "pool1d_kernel", "tir", "host"))

        wanted_domains = {
            "threads": ("threads", "tx", 128, "threadIdx.x"),
            "source_output_groups": ("parallel_group", "r", 8, "TIR_output_rows"),
            "source_reduce_values": ("parallel_group", "kw", 128, "TIR_reduction_values"),
            "values_per_thread": ("vector", "value_lane", 8, "thread_private_vector"),
            "reduction_lanes": ("vector", "reduce_lane", 16, "subgroup_lane"),
            "max_fold": ("serial", "rv_max", 8, "thread_private_fold"),
            "nan_fold": ("serial", "rv_nan", 8, "thread_private_fold"),
        }
        if set(domains) != set(wanted_domains):
            raise ValueError("source/participation domain inventory changed")
        for key, expected in wanted_domains.items():
            d = domains[key]
            if (d.kind, d.iterator, d.extent.value, d.dimension) != expected:
                raise ValueError("thread/vector/serial reduction domain mismatch " + key)
        check("distinct_thread_vector_and_reduction_domains", True,
              "128 threads, eight private values, sixteen reduction participants and eight outputs stay separate",
              roles=("tir", "compile_input", "llvm"))

        xrow = E("add", E("mul", S("bx"), C(8)), E("floordiv", S("tx"), C(16)))
        xcol = E("mul", E("mod", S("tx"), C(16)), C(8))
        expected_addresses = {
            "load_pool_row_fragment": ("x", "pool_input_vector", (xrow, xcol), (C(0),)),
            "store_pool_output": ("pool_output_value", "out", (C(0),), (xrow, C(0))),
        }
        for ident, (src, dst, src_indices, dst_indices) in expected_addresses.items():
            n = nodes[ident]
            if n.buffer_reads != (src,) or n.buffer_writes != (dst,) or n.address is None or n.destination_address is None or n.address.buffer != src or n.destination_address.buffer != dst or n.address.indices != src_indices or n.destination_address.indices != dst_indices:
                raise ValueError("actual global address/vector output mapping mismatch " + ident)
        if nodes["load_pool_row_fragment"].work.unit != "bytes" or nodes["load_pool_row_fragment"].work.per_invocation != C(16) or nodes["load_pool_row_fragment"].work.domains != ("threads",):
            raise ValueError("vector input load must be exactly 16 bytes per participating thread")
        if nodes["store_pool_output"].work.domains != ("source_output_groups",) or nodes["store_pool_output"].work.per_invocation != C(2):
            raise ValueError("output work must use eight leaders, not all 128 threads")
        check("actual_address_and_count_domains", True,
              "global load covers tx*8 across every row; only eight subgroup leaders store; byte and count units remain distinct",
              ("load_pool_row_fragment", "store_pool_output"))

        required_nodes = {
            "thread_region", "load_pool_row_fragment", "pool_value_vector", "promote_pool_fragment",
            "pool_nan_vector", "classify_pool_nan", "initialize_pool_best", "initialize_pool_seen",
            "local_pool_max_loop", "local_pool_max", "local_pool_nan_loop", "local_pool_nan_max",
            "pool_output_leaders", "select_nan_and_round", "store_pool_output",
        }
        for family in ("max", "nan"):
            for i in range(5):
                required_nodes.update((f"shuffle_{family}_{i}", f"combine_{family}_{i}"))
        if set(nodes) != required_nodes:
            raise ValueError("missing/extra typed source value or collective nodes")
        if (nodes["thread_region"].kind, nodes["thread_region"].domain, stage.roots) != ("parallel", "threads", ("thread_region",)):
            raise ValueError("one actual thread region must own the stage root")
        if nodes["pool_output_leaders"].condition != E("eq", E("mod", S("tx"), C(16)), C(0), dtype="bool"):
            raise ValueError("output store must remain guarded by the real tx%16 leader condition")
        if nodes["initialize_pool_best"].expression != Expr("negative_infinity", "fp32") or nodes["initialize_pool_seen"].expression != Expr("negative_infinity", "fp32"):
            raise ValueError("max/NaN reduction identities changed")
        nan = nodes["classify_pool_nan"]
        expected_nan = E("select", E("isnan", Expr("load", "fp32", (S("value_lane"),), buffer="taps"), dtype="bool"), C(1.0, "fp32"), C(0.0, "fp32"), dtype="fp32")
        if nan.expression != expected_nan or nan.buffer_reads != ("taps",) or nan.buffer_writes != ("nans",):
            raise ValueError("source NaN indicator semantics changed")
        selected = E("select", E("gt", Expr("load", "fp32", (C(0),), buffer="seen"), C(0.0, "fp32"), dtype="bool"), Expr("nan", "fp32"), Expr("load", "fp32", (C(0),), buffer="best"), dtype="fp32")
        if nodes["select_nan_and_round"].expression != E("cast", selected, dtype=dtype_value(profile["dtype"])):
            raise ValueError("output must propagate any input NaN then round to storage dtype")
        for ident, loop, carry in (("local_pool_max", "local_pool_max_loop", "best_carry"),
                                   ("local_pool_nan_max", "local_pool_nan_loop", "seen_carry")):
            if not any((d.kind, d.source, d.target, d.value, d.loop, d.distance) ==
                       ("carry", ident, ident, carry, loop, 1) for d in ir.dependencies):
                raise ValueError("missing ordered local reduction carry " + ident)
        check("nan_semantics_and_private_carries", True,
              "two separate max reductions with TIR initialization, eight-step carries and final NaN propagation",
              ("initialize_pool_best", "local_pool_max_loop", "initialize_pool_seen",
               "local_pool_nan_loop", "select_nan_and_round"),
              ("tir", "compile_input", "pool1d_kernel", "llvm"))

        native_controls = []
        for function in llvm["reachable"]:
            for instruction in function["instructions"]:
                if "llvm.mxc.update.shfl.i32" not in instruction["callees"]:
                    continue
                args = split_args(re.search(r"@llvm\.mxc\.update\.shfl\.i32\((.*)\)", instruction["text"]).group(1))
                native_controls.append((instruction, int(args[2].split()[-1]),
                                        int(args[3].split()[-1]), int(args[4].split()[-1])))
        exchanges = [n for n in ir.nodes if n.exchange is not None]
        if len(native_controls) != 10 or len(exchanges) != 10:
            raise ValueError("native DPP and typed exchange count mismatch")
        for index, (instruction, control, row_mask, bank_mask) in enumerate(native_controls):
            family = "max" if index < 5 else "nan"
            ordinal = index if index < 5 else index - 5
            sync = nodes[f"shuffle_{family}_{ordinal}"]
            combine = nodes[f"combine_{family}_{ordinal}"]
            exchange = sync.exchange
            if (sync.sync != SyncSpec("shuffle", "warp", ("threads",),
                                      "actual subgroup DPP exchange; no CTA memory barrier") or
                sync.buffer_reads != ("best" if family == "max" else "seen",) or
                sync.buffer_writes != (f"exchange_{family}_{ordinal}",) or
                exchange != ExchangeOperation("dpp", "best" if family == "max" else "seen",
                                              "best" if family == "max" else "seen", 64,
                                              control, row_mask, bank_mask, False, None) or
                sync.work.unit != "exchange_rounds" or sync.work.domains or
                sync.work.per_invocation != C(1) or
                combine.buffer_reads != (("best" if family == "max" else "seen"),
                                         f"exchange_{family}_{ordinal}") or
                combine.expression.op != "max" or combine.work.domains != ("threads",)):
                raise ValueError("DPP routing/masks/dataflow or round count differs at " + sync.id)
        if sum(1 for fn in llvm["reachable"] for ins in fn["instructions"]
               if "llvm.mxc.barrier" in ins["callees"]) != 0:
            raise ValueError("source/target includes an unmodeled CTA barrier")
        check("native_collective_mapping", True,
              "both source reductions map to ten exact DPP controls; one collective instruction per thread, zero CTA barriers",
              tuple(n.id for n in exchanges), ("tir", "compile_input", "tl_reduce_header", "llvm"))

        native_actual = [(f.symbol, f.parameters, f.blocks, f.reachable_from,
                          [(i.id, i.result, i.opcode, i.representation_type, i.operands,
                            i.successors, i.callees, i.block, i.expression_syntax, i.source.locator)
                           for i in f.instructions]) for f in ir.native_functions]
        native_expected = [(f["symbol"], f["parameters"], tuple(f["blocks"]), maca["symbol"],
                            [(i["id"], i["result"], i["opcode"], i["representation_type"],
                              i["operands"], i["successors"], i["callees"], i["block"],
                              i["text"], str(i["line"])) for i in f["instructions"]])
                           for f in llvm["reachable"]]
        if native_actual != native_expected or ir.excluded_functions != llvm["excluded_functions"]:
            raise ValueError("complete selected LLVM SSA/CFG/helper graph is not retained")
        hashes = {a.id: a.receipt.sha256 for a in bundle.artifacts}
        def source_refs(value):
            if isinstance(value, SourceRef):
                yield value
            elif is_dataclass(value):
                for field in fields(value):
                    yield from source_refs(getattr(value, field.name))
            elif isinstance(value, (tuple, list)):
                for child in value:
                    yield from source_refs(child)
        if not all(hashes.get(ref.artifact_id) == ref.sha256 for ref in source_refs(ir)):
            raise ValueError("IR contains source references without exact admitted hashes")
        check("complete_compiler_graph_and_source_hashes", True,
              "all reachable LLVM helpers/SSA/CFG and all IR evidence references preserve original artifact hashes",
              roles=("tir", "compile_input", "llvm", "binary", "host", "pool1d_kernel"))
        witness = _witness(ir, profile)
        check("candidate_memory_and_numeric_witness", witness["status"] == "pass",
              str(witness), ("load_pool_row_fragment", "store_pool_output"),
              ("tir", "compile_input", "llvm", "inputs"))
    except Exception as error:
        check("independent_gap", False, type(error).__name__ + ": " + str(error))
    result = EvidenceAudit(AUDIT_VERSION, "partial" if errors else "pass", AUDITOR,
                           "independent raw evidence checks, exact collective relations and bounded synthetic memory/value execution",
                           tuple(lines), tuple(errors),
                           "all original CTA space and 128 input values/output in first/last CTA; no deleted original inputs or final ISA/physical traffic claim")
    return validate_audit(result)


def dtype_value(name):
    return "fp16" if name == "float16" else "bf16" if name == "bfloat16" else name
