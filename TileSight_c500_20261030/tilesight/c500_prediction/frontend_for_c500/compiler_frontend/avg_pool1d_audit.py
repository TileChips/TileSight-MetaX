"""Independent raw-evidence, typed-IR and bounded CPU audit for AvgPool1d."""
from dataclasses import fields, is_dataclass
import hashlib
import math

from .avg_pool1d_contract import validate_sources
from .cpu_memory_audit import Execution, quantize
from ..execution_ir.schema import Diagnostic, Expr, SourceRef, Unknown
from ..execution_ir.validation import validate_ir
from ..unified_workflow.contracts import (AUDIT_VERSION, AuditLine, EvidenceAudit,
                                          validate_audit)

AUDITOR = "independent-avg-pool1d-staged-edge/1"


def _sha(payload):
    if isinstance(payload, str):
        payload = payload.encode()
    return hashlib.sha256(payload).hexdigest()


def _refs(bundle, roles):
    result = []
    for role in roles:
        item = next((a for a in bundle.artifacts if a.role == role or a.id == role), None)
        if item is not None:
            result.append(SourceRef(item.id, item.receipt.sha256, item.role,
                                    "independent AvgPool1d source-to-IR audit",
                                    "compile_00/jit_00", "static source and direct launch evidence"))
    return tuple(result)


def _cpu_witness(ir, profile):
    dtype = "fp16" if profile["dtype"] == "float16" else "bf16"

    def synthetic(index):
        if index % 127 == 0:
            return -0.0
        return (((index * 17 + 9) % 251) - 125) / 29.0

    records = []
    for bx, expected_barriers in ((0, 2), (1, 1), (profile["grid"][0] - 1, 2)):
        execution = Execution(ir, {"public_x": synthetic}).run(bx=bx)
        output_cells = {key for key in execution.mem.cells if key[0] == "public_out"}
        input_writes = {key for key in execution.mem.cells if key[0] == "public_x"}
        if len(output_cells) != 8 or input_writes or execution.barriers != expected_barriers:
            raise ValueError("CPU witness saw wrong public writes or edge/interior barrier path")
        for lane in range(8):
            start = bx * 8 * profile["stride"] + lane * profile["stride"] - profile["padding"]
            total = 0.0
            for tap in range(profile["kernel"]):
                index = start + tap
                value = quantize(synthetic(index), dtype) if 0 <= index < profile["input_length"] else quantize(0, dtype)
                total = quantize(total + quantize(value, "fp32"), "fp32")
            expected = quantize(total / float(profile["kernel"]), dtype)
            actual = execution.mem.read("public_out", (0, 0, bx * 8 + lane), {"bx": bx, "tx": lane})
            if actual != expected:
                raise ValueError("synthetic AvgPool1d value mismatch " + repr((bx, lane, actual, expected)))
        records.append({"cta_x": bx, "threads": profile["block"][0], "outputs_checked": 8,
                        "cta_barriers": execution.barriers,
                        "max_pool_window_taps": profile["kernel"]})
    return {"status": "pass", "records": records,
            "scope": "first, interior and final original CTA; all 128 threads and all eight outputs; synthetic public input only"}


def audit(bundle, ir, alignment=()):
    nodes = {n.id: n for n in ir.nodes}
    buffers = {b.id: b for b in ir.buffers}
    domains = {d.id: d for d in ir.domains}
    lines, errors = [], []
    symbol = ir.stages[0].symbol if ir.stages else "_avg_pool1d_main_kernel"

    def check(key, ok, detail, ids=(), roles=("tir", "compile_input", "llvm")):
        covered = tuple(ids) if ids else tuple(nodes)
        lines.append(AuditLine(key, _refs(bundle, roles), symbol, detail,
                               "archived execution fact", covered, None,
                               "independent raw evidence comparison and synthetic CPU witness",
                               "mapped" if ok else "conflict", "" if ok else detail))
        if not ok:
            errors.append(Diagnostic("AVGPOOL1D_" + key.upper(), "error", detail,
                                     tuple(ids), "blocks build/freeze/analyze"))

    try:
        validate_ir(ir)
        if tuple(alignment) != ir.alignments:
            raise ValueError("alignment argument differs from serialized IR")
        data, profile = validate_sources(bundle)
        by, tir, maca, host, llvm, resources = data

        text_ids = ("tir", "compile_input", "generated", "llvm", "avgpool1d_impl", "wrapper_operator_leaf")
        text_hashes_ok = all(_sha(by[key].payload) == by[key].receipt.sha256 for key in text_ids)
        check("archived_source_bytes", text_hashes_ok,
              "all source-bearing TIR/MACA/generated/LLVM/wrapper bytes match their archived receipts",
              roles=text_ids)

        stage = ir.stages[0]
        stage_ok = (len(ir.stages) == 1 and stage.role == "core" and
                    stage.symbol == maca["symbol"] and
                    stage.device_sha256 == by["binary"].receipt.sha256 and
                    stage.host_sha256 == by["host"].receipt.sha256 and
                    tuple(x.value for x in stage.grid) == tir["grid"] ==
                    tuple(resources["grid_" + axis] for axis in "xyz") and
                    tuple(x.value for x in stage.block) == tir["block"] == (128, 1, 1) and
                    tuple((x.formal, x.actual, x.position) for x in stage.bindings) == host["bindings"])
        check("launch_and_compile_identity", stage_ok,
              "one core stage retains host/device hashes, actual grid/block and positional bindings",
              (stage.roots[0],), ("tir", "actual_config", "host", "binary"))

        storage = "fp16" if profile["dtype"] == "float16" else "bf16"
        expected_buffers = {
            "x": ((profile["rows"], profile["input_length"]), storage, "global", "public_x", "kernel_view"),
            "out": ((profile["rows"], profile["output_length"]), storage, "global", "public_out", "kernel_output_view"),
            "tile": ((profile["tile_length"],), storage, "shared", None, "workspace"),
            "total": ((1,), "fp32", "private", None, "workspace"),
            "public_x": (profile["public_shape"], storage, "global", None, "public_input"),
            "public_out": ((profile["public_shape"][0], profile["public_shape"][1], profile["output_length"]),
                           storage, "global", None, "public_output"),
            "pool_input": ((1,), storage, "private", None, "workspace"),
            "pool_value": ((1,), "fp32", "private", None, "workspace"),
            "pool_output": ((1,), storage, "private", None, "workspace"),
        }
        if set(buffers) != set(expected_buffers):
            raise ValueError("missing/extra buffer, public alias root or workspace")
        for ident, expected in expected_buffers.items():
            buf = buffers[ident]
            actual = (tuple(x.value for x in buf.shape), buf.storage_dtype, buf.space,
                      buf.alias_of, buf.identity)
            if actual != expected or buf.scope != "root":
                raise ValueError("buffer shape/type/space/root/alias mismatch " + ident + repr(actual))
        if buffers["out"].byte_offset.value != 0 or buffers["x"].byte_offset.value != 0:
            raise ValueError("public/core view must preserve zero-offset contiguous storage")
        check("public_ncl_alias_and_shape", True,
              "contiguous NCL input views as NC-L; core output aliases a distinct NCL public-output root",
              ("load_interior_stage_word", "load_edge_stage_word", "store_pool_output"),
              ("inputs", "wrapper_operator_leaf", "avgpool1d_impl", "host", "tir"))

        expected_domains = {
            "threads": ("threads", "tx", 128, "threadIdx.x"),
            "loader_threads": ("parallel_group", "tx", profile["stage_groups"], "TIR_stage_parallel"),
            "stage_vector": ("vector", "v", 8, "TIR_vectorized"),
            "output_lanes": ("parallel_group", "tx", 8, "TIR_output_parallel"),
            "kernel_taps": ("serial", "k", profile["kernel"], "source_window"),
        }
        if set(domains) != set(expected_domains):
            raise ValueError("source execution-domain inventory changed")
        for ident, (kind, iterator, extent, dimension) in expected_domains.items():
            item = domains[ident]
            if (item.scope, item.kind, item.iterator, getattr(item.extent, "value", None), item.dimension) != (
                    "root", kind, iterator, extent, dimension):
                raise ValueError("serial/thread/vector execution domain mismatch " + ident)
        if not isinstance(domains["loader_threads"].extent, Expr) or not isinstance(domains["stage_vector"].extent, Expr):
            raise ValueError("source staging extents must be known compiler facts")
        check("separate_cta_thread_group_vector_and_tap_domains", True,
              "128 CTA threads, 4/6 loader threads, vector8, 8 output lanes and serial K taps remain separate",
              roles=("tir", "compile_input", "llvm", "actual_config"))

        c = lambda n, dtype="i64": Expr("const", dtype, value=n)
        s = lambda n, dtype="i64": Expr("symbol", dtype, symbol=n)
        e = lambda op, *args, dtype="i64": Expr(op, dtype, tuple(args))
        origin = e("sub", e("mul", s("bx"), c(8 * profile["stride"])), c(8))
        tile_index = e("add", e("mul", s("tx"), c(8)), s("v"))
        source_index = e("add", origin, tile_index)
        head = 8 - profile["padding"]
        tap_index = e("add", c(head), e("add", e("mul", s("tx"), c(profile["stride"])), s("k")))
        output_index = e("add", e("mul", s("bx"), c(8)), s("tx"))
        valid_start = e("add", origin, e("mul", s("tx"), c(8)))
        valid_end = e("add", origin, e("mul", e("add", s("tx"), c(1)), c(8)))
        valid_group = e("and", e("ge", valid_start, c(0), dtype="bool"),
                        e("le", valid_end, c(profile["input_length"]), dtype="bool"), dtype="bool")
        expected_addresses = {
            "load_interior_stage_word": ("x", "tile", (s("by"), source_index), (tile_index,)),
            "load_edge_stage_word": ("x", "tile", (s("by"), source_index), (tile_index,)),
            "zero_edge_shared_word": (None, "tile", (), (tile_index,)),
            "load_pool_tap": ("tile", "pool_input", (tap_index,), (c(0),)),
            "store_pool_output": ("pool_output", "out", (c(0),), (s("by"), output_index)),
        }
        for ident, (src, dst, src_indices, dst_indices) in expected_addresses.items():
            node = nodes[ident]
            if node.destination_address is None or node.destination_address.buffer != dst or node.destination_address.indices != dst_indices:
                raise ValueError("destination address mismatch " + ident)
            if node.address is not None:
                if src is None or node.address.buffer != src or node.address.indices != src_indices:
                    raise ValueError("source address mismatch " + ident)
            elif src is not None or node.buffer_reads:
                raise ValueError("unexpected source address/reads " + ident)
        if nodes["load_interior_stage_word"].address.mask != c(True, "bool") or nodes["load_edge_stage_word"].address.mask != c(True, "bool"):
            raise ValueError("native vector copies must remain unmasked after their source control predicates")
        if nodes["edge_group_bounds"].condition != valid_group:
            raise ValueError("edge loader must require the whole 8-word input span")
        if nodes["interior_staging_path"].condition != e("and", e("gt", s("bx"), c(0), dtype="bool"),
                e("lt", s("bx"), c(profile["grid"][0] - 1), dtype="bool"), dtype="bool"):
            raise ValueError("interior-vs-edge CTA condition changed")
        if nodes["edge_staging_path"].condition != e("not", nodes["interior_staging_path"].condition, dtype="bool"):
            raise ValueError("edge branch must complement the true interior CTA condition")
        check("staged_global_shared_and_output_addresses", True,
              "source group origin, complete-group edge mask, shared tap index and public output index match compiled affine formulas",
              tuple(expected_addresses), ("tir", "compile_input", "llvm", "inputs", "avgpool1d_impl"))

        required_nodes = {
            "load_interior_stage_word", "load_interior_stage_vector", "interior_loader_threads", "interior_staging_path",
            "zero_edge_shared_word", "zero_edge_vector", "edge_zero_loader_threads", "edge_fill_barrier",
            "load_edge_stage_word", "load_edge_stage_vector", "edge_group_bounds", "edge_loader_threads", "edge_staging_path",
            "shared_tile_ready", "initialize_output_sum", "load_pool_tap", "promote_pool_tap", "accumulate_pool_sum",
            "pool_tap_loop", "normalize_pool_mean", "round_pool_output", "store_pool_output", "output_lanes_guard", "thread_region",
        }
        if set(nodes) != required_nodes:
            raise ValueError("missing or extra staged/output/control nodes")
        if (nodes["thread_region"].kind, nodes["thread_region"].domain, stage.roots) != (
                "parallel", "threads", ("thread_region",)):
            raise ValueError("one hardware-thread region must own the core stage")
        if nodes["interior_staging_path"].kind != "if" or nodes["edge_staging_path"].kind != "if" or \
                nodes["edge_fill_barrier"].kind != "sync" or nodes["shared_tile_ready"].kind != "sync":
            raise ValueError("staging branches or barriers were flattened/removed")
        if nodes["output_lanes_guard"].condition != e("lt", s("tx"), c(8), dtype="bool"):
            raise ValueError("only the first eight source hardware threads produce output")
        if len([n for n in ir.nodes if n.sync and n.sync.kind == "barrier"]) != 2:
            raise ValueError("one edge-only and one unconditional CTA barrier are required")
        for ident in ("edge_fill_barrier", "shared_tile_ready"):
            node = nodes[ident]
            if node.work.unit != "barrier_rounds" or node.work.domains or node.work.per_invocation != c(1):
                raise ValueError("CTA barrier rounds must not be multiplied by participants " + ident)
        for ident in ("load_interior_stage_word", "load_edge_stage_word"):
            node = nodes[ident]
            if node.work.unit != "bytes" or node.work.per_invocation != c(2) or \
                    node.work.domains != ("loader_threads", "stage_vector"):
                raise ValueError("staged half/bfloat storage bytes or loader/vector domains changed " + ident)
        if not isinstance(nodes["load_edge_stage_word"].work.actual_executions, Unknown):
            raise ValueError("conditional edge group activity must remain unknown rather than use a full-tile count")
        if nodes["load_interior_stage_word"].work.actual_executions != c(profile["stage_groups"] * 8):
            raise ValueError("interior staging word count must be exact and per CTA")
        if nodes["load_pool_tap"].work.domains != ("output_lanes", "kernel_taps") or \
                nodes["store_pool_output"].work.domains != ("output_lanes",):
            raise ValueError("tap count and output participation domains changed")
        if not any((d.kind, d.source, d.target, d.value, d.loop, d.distance) ==
                   ("carry", "accumulate_pool_sum", "accumulate_pool_sum", "pool_total_carry", "pool_tap_loop", 1)
                   for d in ir.dependencies):
            raise ValueError("ordered FP32 tap accumulation carry is missing")
        check("branch_sync_and_count_units", True,
              "edge CTA executes fill barrier plus unconditional ready barrier; interior executes only ready; CTA barrier counts stay round-based",
              ("edge_fill_barrier", "shared_tile_ready", "load_edge_stage_word", "accumulate_pool_sum"),
              ("tir", "compile_input", "llvm", "actual_config"))

        expected_divisor = c(float(profile["kernel"]), "fp32")
        if nodes["normalize_pool_mean"].expression != e("div", Expr("load", "fp32", (c(0),), buffer="total"), expected_divisor, dtype="fp32"):
            raise ValueError("compiled full-kernel divisor differs")
        if nodes["promote_pool_tap"].expression != e("cast", Expr("load", storage,
                (c(0),), buffer="pool_input"), dtype="fp32"):
            raise ValueError("storage-to-FP32 input conversion differs")
        if nodes["round_pool_output"].expression != e("cast", Expr("load", "fp32", (c(0),), buffer="total"), dtype=storage):
            raise ValueError("FP32-to-storage output conversion differs")
        unknown_diag = [d for d in ir.diagnostics if d.code == "AVGPOOL1D_INVOCATION_FIELDS_UNKNOWN"]
        if len(unknown_diag) != 1 or "kernel_size/count_include_pad" not in unknown_diag[0].message:
            raise ValueError("omitted constructor fields must remain explicitly unknown")
        check("ordered_math_and_unknown_invocation_fields", True,
              "ordered K-tap FP32 sum, source divisor K and both storage conversions retained; missing invocation metadata remains unknown",
              ("pool_tap_loop", "accumulate_pool_sum", "normalize_pool_mean", "round_pool_output"),
              ("tir", "compile_input", "llvm", "invocation", "avgpool1d_impl"))

        source_hashes = {artifact.id: artifact.receipt.sha256 for artifact in bundle.artifacts}
        def refs(value):
            if isinstance(value, SourceRef):
                yield value
            elif is_dataclass(value):
                for field in fields(value):
                    yield from refs(getattr(value, field.name))
            elif isinstance(value, (tuple, list)):
                for child in value:
                    yield from refs(child)
        if not all(source_hashes.get(ref.artifact_id) == ref.sha256 for ref in refs(ir)):
            raise ValueError("IR source reference hash differs from its admitted archive")
        witness = _cpu_witness(ir, profile)
        check("complete_sources_and_cpu_edge_witness", witness["status"] == "pass",
              str(witness), ("load_interior_stage_word", "load_edge_stage_word", "load_pool_tap", "store_pool_output"),
              ("tir", "compile_input", "llvm", "inputs"))
    except Exception as error:
        check("independent_gap", False, type(error).__name__ + ": " + str(error))

    result = EvidenceAudit(AUDIT_VERSION, "partial" if errors else "pass", AUDITOR,
                           "hash-pinned TIR/MACA/LLVM/host evidence, exact typed branch/address checks and bounded synthetic edge/interior CPU execution",
                           tuple(lines), tuple(errors),
                           "original interior and both edge paths; original inputs removed; synthetic values do not certify device denormals or physical traffic")
    return validate_audit(result)
