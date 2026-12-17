"""Compiled ArgreduceMACA structure, with an explicit full-bound search policy.

Only frozen text/JSON is read.  No measurement duration, input tensor, executable
or pickle is opened.  The cost path deliberately retains both serial SMEM
searches; it is an upper-bound *work path*, not a recovered early-exit trace.
"""
from __future__ import annotations

import hashlib
import ast
import json
import math
import re
from pathlib import Path

VERSION = "arg_maca_structure_v2.1"
SEARCH_POLICY = "ARG_FULL_BOUND_4096_v1"


def _integer_index(expr, bindings):
    """Bounded static integer AST evaluator; never eval/exec generated source."""
    tree = ast.parse(expr, mode="eval")
    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return node.value
        if isinstance(node, ast.Name) and node.id in bindings:
            return bindings[node.id]
        if isinstance(node, ast.BinOp):
            a, b = visit(node.left), visit(node.right)
            for cls, action in ((ast.Add, lambda: a+b), (ast.Mult, lambda: a*b),
                                (ast.BitAnd, lambda: a&b), (ast.RShift, lambda: a>>b)):
                if isinstance(node.op, cls):
                    return action()
        raise ValueError("unsupported/non-static native index expression")
    return visit(tree.body)


def _view_rv_permutation(view):
    if not isinstance(view, str) or not view.startswith("[tx,") or not view.endswith("]"):
        raise ValueError("invalid per-thread local-reduction view")
    expr = view[4:-1]
    return [_integer_index(expr, {"rv": i}) for i in range(32)]


def _text(base, rel):
    return (Path(base) / rel).read_text()


def _json(base, rel):
    return json.loads(_text(base, rel))


def _sites(base, rel, pattern, *, required=True):
    p = Path(base) / rel
    raw = p.read_bytes()
    lines = raw.decode().splitlines()
    out = [{"file": rel, "line": n, "sha256": hashlib.sha256(raw).hexdigest(),
            "text": line.strip(), "method": "static_regex_exact_site"}
           for n, line in enumerate(lines, 1) if re.search(pattern, line)]
    if required and not out:
        raise ValueError(f"missing required compiled evidence {rel}: {pattern}")
    return out


CPP = "source/evidence/compilation/compile_00/compile_input.maca"
TIR = "source/evidence/compilation/jit_00/tir.py"
IR = "source/ir/compile_00/kernel.ll"
HOST = "source/evidence/compilation/jit_00/generated_host.cpp"


def extract(base: Path) -> dict:
    """Validate the observed eight-case implementation, without guessing domains."""
    base = Path(base)
    identity = _json(base, "source/case_identity.json")
    case = identity["case"]
    if not re.fullmatch(r"06[67]_arg(?:max|min)_s[12]_d[12]", case):
        raise ValueError("arg adapter is restricted to the eight approved cases")
    configuration = _json(base, "source/evidence/actual_configuration.json")
    inputs = _json(base, "source/evidence/inputs.json")
    invocation = _json(base, "source/evidence/invocation.json")
    tensor, = inputs["tensors"]
    m, n = tensor["actual_shape"]
    dtype = tensor["dtype"]
    cpp, tir, ir = (_text(base, x) for x in (CPP, TIR, IR))
    threads = int(re.search(r"__launch_bounds__\((\d+),", cpp).group(1))
    tile = int(re.search(r"for \(int j = 0; j < (\d+);", cpp).group(1))
    outer = re.search(r"for \(int t = 0; t < (\d+);", cpp)
    tiles = int(outer.group(1)) if outer else 1
    resources = configuration["resources"]
    kernel, = configuration["kernels"]
    cfg = kernel["config"]
    if (threads, tile, tiles * tile) != (128, 4096, n):
        raise ValueError("unsupported/drifted native arg dimensions")
    if (cfg["threads"], cfg["tile_n"], cfg["block_m"]) != (threads, tile, 1):
        raise ValueError("actual configuration / compiled launch conflict")
    if (resources["grid_x"], resources["grid_y"], resources["grid_z"],
        resources["threads"], resources["block_x"]) != (m, 1, 1, threads, threads):
        raise ValueError("resource / native mapping conflict")
    if dtype not in ("float16", "bfloat16") or tensor["stride"] != [n, 1]:
        raise ValueError("unsupported storage dtype/layout")
    if not re.search(rf'x = T.match_buffer\(x_handle, \({m}, {n}\), "{dtype}"', tir):
        raise ValueError("TIR input binding conflict")
    if invocation["constructor"] != {"dim": -1, "keepdim": False, "tune": False}:
        raise ValueError("public invocation drift")
    start = re.search(r"^define[^\n]*metaxgpu_kernel[^\n]*@main_kernel\(", ir, re.M)
    if start is None:
        raise ValueError("actual main_kernel definition missing")
    end = ir.index("\n}", start.start())
    target = ir[start.start():end + 2]
    target_start_line = ir[:start.start()].count("\n") + 1
    extreme_op = "max" if "argmax" in case else "min"
    # ArgreduceMACA implements argmin by negate -> max -> negate, not min.
    extreme_calls = [line.strip() for line in target.splitlines()
                     if re.search(r"call.*@llvm\.maxnum\.f32", line)]
    negations = [line.strip() for line in target.splitlines() if " = fneg " in line]
    barrier_lines = [i + target_start_line for i, line in enumerate(target.splitlines())
                     if "call void @llvm.mxc.barrier()" in line]
    shuffles = [line.strip() for line in target.splitlines()
                if re.search(r"call.*@llvm\.mxc\.(?:bsm.bpermute|update.shfl.i32)", line)]
    if (len(extreme_calls), len(barrier_lines), len(shuffles), cpp.count("__syncthreads();")) != (40, 8, 7, 6):
        raise ValueError("arg local/tree/barrier structure changed; adapter review required")
    # Inlined target helper: shared xor64 exchange then xor32/16/8/4/2/1.
    if target.count("@llvm.mxc.bsm.bpermute(") != 2 or target.count("@llvm.mxc.update.shfl.i32(") != 5:
        raise ValueError("target helper exchange topology drift")
    if len(negations) != (33 if extreme_op == "min" else 0):
        raise ValueError("compiled negate/max/negate path conflict")
    strict_relation = "tile>row" if extreme_op == "max" else "tile<row"
    native_order = (r"row_extreme\[0\] < tile_extreme\[0\]" if extreme_op == "max"
                    else r"tile_extreme\[0\] < row_extreme\[0\]")
    if not re.search(native_order, cpp):
        raise ValueError("native ordered comparison direction changed")
    source_fragment = "neg_x" if extreme_op == "min" else "x_f32_frag"
    source_rv_expr = re.search(rf"tile_extreme_clear\[0\] = max\(tile_extreme_clear\[0\], {source_fragment}\[([^\]]+)\]\)", cpp)
    if source_rv_expr is None:
        raise ValueError("native local reduction index not parsed")
    source_rv_permutation = [_integer_index(source_rv_expr.group(1), {"rv": i}) for i in range(32)]
    offsets = {k: int(v) for k, v in re.findall(r"void\* (\w+) = .*? \+ (\d+)\)\)", cpp)}
    expected_offsets = ({"x_f32": 0, "shared_buf": 16384, "workspace": 24576}
                        if tiles > 1 else {"shared_buf": 0, "workspace": 0, "x_f32": 8192})
    if offsets != expected_offsets:
        raise ValueError("dynamic shared physical layout changed")
    if resources["dynamic_shared_memory_bytes"] != (25088 if tiles > 1 else 24576):
        raise ValueError("compiled / measured shared byte conflict")
    references = {
        "input": _sites(base, TIR, r"x = T.match_buffer"),
        "output": _sites(base, TIR, r"out = T.match_buffer"),
        "global_copy": _sites(base, CPP, r"\*\(uint4\*\).* = \*\(uint4\*\)\(x"),
        "cast": _sites(base, TIR, r'T.Cast\("float32", shared_buf'),
        "cast_cpp": _sites(base, CPP, r"__half22float2|__bfloat1622float2"),
        "nan_loop": _sites(base, CPP, r"for \(int j =|\[j\] !=|tile_nan_idx\[0\] ="),
        "nan_replace": _sites(base, TIR, r"x_f32\[i, j\] = T.if_then_else"),
        "local_reduce": _sites(base, CPP, r"for \(int rv|tile_extreme_clear\[0\] = (?:max|min)"),
        "allreduce": _sites(base, CPP, r"tl::AllReduce"),
        "index_loop": _sites(base, CPP, r"for \(int j_1|\[j_1\] =="),
        "merge": _sites(base, CPP, r"bool tile_is_nan|bool row_is_nan|bool numeric_better|bool take_tile|out_idx\[0\] = condval|row_extreme\[0\] = condval"),
        "store": _sites(base, CPP, r"out\[\(\(int\)blockIdx.x\)\]"),
        "host_order": _sites(base, HOST, r"\.v_ptr\) = (?:out|x);"),
        "physical_offsets": _sites(base, CPP, r"void\* (?:x_f32|shared_buf|workspace)"),
    }
    irhash = hashlib.sha256((base / IR).read_bytes()).hexdigest()
    def irsites(lines):
        return [{"file": IR, "line": i + target_start_line, "sha256": irhash,
                 "text": line.strip(), "method": "target_main_kernel_IR_static"}
                for i, line in enumerate(target.splitlines()) if line.strip() in lines]
    references["local_reduce_ir"] = irsites(extreme_calls[:32])
    references["negations_ir"] = irsites(negations)
    references["negations_tir"] = _sites(base, TIR, r'neg_x\[i, j\] =|tile_extreme\[i\] = tile_extreme\[i\] \*', required=extreme_op == "min")
    references["allreduce_ir"] = irsites(extreme_calls[32:])
    references["shuffles_ir"] = irsites(shuffles)
    references["barriers_ir"] = [{"file": IR, "line": i, "sha256": irhash,
                                    "method": "target_main_kernel_IR_static"} for i in barrier_lines]
    references["search_ir"] = _sites(base, IR, r"%cmp(?:64|167|161)|tile_idx.sroa.* = (?:select|phi)|%or.cond =")
    references["index_arithmetic_ir"] = _sites(base, IR, r"shl nuw nsw i64 %indvars|add nuw nsw i64 %indvars", required=tiles > 1)
    # Scope all IR facts to actual target function, including search references.
    references["search_ir"] = [s for s in references["search_ir"]
                                if target_start_line <= s["line"] < target_start_line + len(target.splitlines())]
    references["index_arithmetic_ir"] = [s for s in references["index_arithmetic_ir"]
                                         if target_start_line <= s["line"] < target_start_line + len(target.splitlines())]
    return {
        "schema": VERSION, "case": case, "family": "argreduce_maca",
        "operation": extreme_op, "threads": threads,
        "actual_reduction_op": "max", "argmin_path": "fp32 negate -> max tree -> negate" if extreme_op == "min" else None,
        "native_strict_relation": strict_relation,
        "native_local_rv_expression": source_rv_expr.group(1), "native_local_rv_permutation": source_rv_permutation,
        "target_ir_negations_per_thread": len(negations),
        "grid": {"bx": m, "by": 1, "bz": 1}, "resources": resources, "rows": m, "columns": n,
        "dtype": dtype, "tile_n": tile, "tiles": tiles, "lanes_per_thread": tile // threads,
        "kernel": "main_kernel", "core_launch_count": 1,
        "grid_mapping": "CTA bx owns x[bx,:]; all128 threads execute both serial searches; onlytx0 stores",
        "physical_shared_offsets": offsets,
        "actual_dynamic_shared_bytes": resources["dynamic_shared_memory_bytes"],
        "workspace_aliases_input": tiles == 1,
        "native_cpp_barriers_per_tile": 6, "target_ir_barriers_per_tile": 8,
        "target_ir_exchange_intrinsics_per_tile": 7,
        "target_ir_local_extreme_per_thread": 32,
        "target_ir_allreduce_extreme_per_thread": 8,
        "target_ir_shuffle_semantic_rounds": [32, 16, 8, 4, 2, 1],
        "target_ir_shuffle_intrinsics": shuffles,
        "target_ir_extreme_calls": extreme_calls,
        "target_ir_function_range": [target_start_line, target_start_line + len(target.splitlines()) - 1],
        "search_policy": SEARCH_POLICY,
        "actual_early_exit_iterations": "unknown; original full inputs were explicitly deleted",
        "finite_input_metadata": inputs["distribution"]["primary"],
        "references": references,
        "cfg": {
            "nan_search": "j=0..4095; if isnan(x_f32[j]): index=t*4096+j; break",
            "index_search": f"j=0..4095; if x_f32[j]==tile_{extreme_op}: index=t*4096+j; break",
            "tile_merge": "first NaN wins; otherwise strict improvement; numeric ties preserve earlier index",
            "model_path": "both searches full4096; first-hit latch preserves search value; extra inactive work is explicit bound",
        },
        "binding": {"public": "x contiguous[row,column]", "invocation_dim": -1,
                    "TIR_parameters": ["x_handle", "out_handle"],
                    "host_and_CXX_kernel_parameters": ["out", "x"],
                    "output": {"shape": [m], "dtype": "int64"},
                    "proof_scope": "actual shape/stride/invocation+TIR handles+generated host order; no value payload read"},
    }


def build(base: Path):
    """Official Builder graph retaining serial search and compiled reduction tree."""
    from .common import Emitter
    f = extract(base)
    e = Emitter(f, f["case"])
    t, n, tile, tiles, op = f["threads"], f["columns"], f["tile_n"], f["tiles"], f["operation"]
    refs = f["references"]
    x = e.global_("x", (f["rows"], n), f["dtype"])
    out = e.global_("out", (f["rows"],), "int64")
    shared = e.shared("shared_buf", (tile,), f["dtype"])
    xf = e.shared("x_f32", (tile,), "float32")
    workspace = e.shared("workspace", (t,), "float32")
    if f["workspace_aliases_input"]:
        e.alias("native_input_workspace_reuse", [shared, workspace])
    cast16 = e.reg("cast_input", (t, 4), f["dtype"])
    cast32 = e.reg("cast_output", (t, 4), "float32")
    fragment = e.reg("neg_x" if op == "min" else "x_f32_frag", (t, 32), "float32")
    sample = e.reg("search_shared_value", (t, 1), "float32")
    pred = e.reg("predicate", (t, 1), "int32")
    loop_index = e.reg("serial_index", (t, 1), "int64")
    tile_nan_idx = e.reg("tile_nan_idx", (t, 1), "int64")
    tile_idx = e.reg("tile_idx", (t, 1), "int64")
    found = e.reg("first_hit_latch", (t, 1), "int32")
    extreme = e.reg("tile_extreme_clear", (t, 1), "float32")
    tile_extreme = e.reg("tile_extreme", (t, 1), "float32")
    exchange = e.reg("exchange_value", (t, 1), "float32")
    row_extreme = e.reg("row_extreme", (t, 1), "float32")
    out_idx = e.reg("out_idx", (t, 1), "int64")
    initialized = e.reg("initialized", (t, 1), "int32")
    tile_counter = e.reg("native_tile_counter", (t, 1), "int64") if tiles > 1 else None
    tile_offset = e.reg("native_tile_base", (t, 1), "int64") if tiles > 1 else None
    def md(key, **extra):
        return {"evidence": refs[key], "active_threads": t, **extra}
    def comp(name, work, reads, writes, key, category="dependent_alu", **extra):
        e.compute(name, work=work, reads=reads, writes=writes, category=category, metadata=md(key, **extra))
    def barrier(name, k):
        e.barrier(name, metadata={"evidence": [refs["barriers_ir"][k]], "scope": "CTA128", "per_tile_count": 1})
    comp("row_state_initialization", [("assign", "float32", t), ("assign", "int64", t), ("assign", "int32", t)],
         [], [row_extreme, out_idx, initialized], "merge", constants={"row_extreme": "-inf" if op == "max" else "+inf", "out_idx": 0, "initialized": 0})
    if tiles > 1:
        comp("native_tile_counter_initialize", [("assign", "int64", t)], [], [tile_counter], "nan_loop", "control", constant=0, arithmetic_role="index")
    with e.loop("native_tiles", tiles):
        if tiles > 1:
            comp("native_tile_base_index", [("shl", "int64", t)], [tile_counter], [tile_offset], "index_arithmetic_ir", "control",
                 arithmetic_role="index", shift_bits=12, source_expression="int64(t)*4096", native_IR="shl i64 tile,12")
        e.move("global_tile_to_shared", x, shared, tile * 2, metadata=md("global_copy", address="x[bx*N+t*4096+i*1024+tx*8:8]", vector_bytes=16, copies_per_thread=4))
        barrier("input_copy_visible", 0)
        with e.loop("cast_vector_batches", 8):
            e.move("cast_read_shared16", shared, cast16, t * 4 * 2, metadata=md("cast", address="shared[i*512+tx*4:4]", pragma_unrolled=True))
            comp("cast_16_to_fp32", [("convert", "float32", t * 4)], [cast16], [cast32], "cast", "convert",
                 execution_input_dtype=f["dtype"], execution_output_dtype="float32",
                 normalization="one normalized scalar convert; BF16 LLVM bit-packing is represented, not separately double-charged")
            e.move("cast_write_shared32", cast32, xf, t * 4 * 4, metadata=md("cast", address="x_f32[i*512+tx*4:4]"))
        comp("nan_index_initialize", [("assign", "int64", 2*t), ("assign", "int32", t)], [], [tile_nan_idx, loop_index, found], "nan_loop", constants={"nan_index": n, "serial_index": 0, "first_hit_latch": 0})
        barrier("fp32_shared_visible", 1)
        with e.loop("nan_serial_full_bound", tile):
            e.move("nan_scan_shared_load", xf, sample, t * 4, metadata=md("nan_loop", address="x_f32[j] same address for all128threads", broadcast=True, unique_bytes=4, issued_bytes=t*4))
            comp("nan_scan_ordered_test", [("compare", "float32", t)], [sample], [pred], "nan_loop", relation="uno; two CXX tests share one target IR fcmp")
            comp("nan_first_hit_latch", [("logical", "int32", t), ("select", "int64", t), ("select", "int32", t)] + ([("add", "int64", t)] if tiles > 1 else []),
                 [pred, tile_nan_idx, found, loop_index] + ([tile_offset] if tiles > 1 else []), [tile_nan_idx, found], "nan_loop",
                 arithmetic_role="index", predicate_kind="isnan", first_hit_latched=True,
                 semantics="if !found && isnan(sample):nan_idx=t*4096+j;found=1", model_extra_work="predicated latch retains first-hit value while modeling full-bound traversal")
            comp("nan_scan_loop_control", [("add", "int64", t), ("compare", "int64", t), ("logical", "int32", t)],
                 [loop_index, pred], [loop_index], "nan_loop", "control", policy=SEARCH_POLICY,
                 conditional_update="finite-input full traversal; actual first-NaN branch retained in source CFG, not assumed executed")
        barrier("nan_scan_complete", 2)
        # 32 independent unrolled source lanes: aggregate work/traffic, no false carry loop.
        e.move("nan_replace_shared_read", xf, sample, tile * 4, metadata=md("nan_replace", address="x_f32[i*128+tx]", independent_unrolled_lanes=32))
        comp("replace_nan_with_identity", [("compare", "float32", tile), ("select", "float32", tile)],
             [sample], [sample], "nan_replace", "alu", independent_unrolled_lanes=32, identity="-inf" if op == "max" else "+inf")
        e.move("nan_replace_shared_write", sample, xf, tile * 4, metadata=md("nan_replace", independent_unrolled_lanes=32))
        barrier("nan_replacement_visible", 3)
        e.move("shared_fp32_to_private_fragment", xf, fragment, tile * 4, metadata=md("local_reduce", address="x_f32[i*512+tx*4:4]", real_per_thread_fragment=32))
        if op == "min":
            comp("argmin_negate_input", [("neg", "float32", tile)], [fragment], [fragment], "negations_tir", "alu",
                 target_ssa=refs["negations_ir"][:32], source_semantics="x_f32 * -1", normalized_IR="fneg fp32", arithmetic_role="sign")
        comp("local_extreme_initialize", [("assign", "float32", t)], [], [extreme], "local_reduce", constant="-inf")
        with e.loop("local_extreme_serial32", 32):
            comp("local_extreme_step", [("max", "float32", t)], [fragment, extreme], [extreme], "local_reduce",
                 logical_shape=(t, 1), operand_views={fragment.name: "[tx,((rv&7)*4)+(rv>>3)]", extreme.name: "[tx,0]"},
                 result_index="[tx,0]", operand="fragment[((rv&7)*4)+(rv>>3)]", dependency="accumulator[r+1] depends accumulator[r]", target_ssa=refs["local_reduce_ir"])
        barrier("before_inlined_allreduce", 4)
        barrier("allreduce_workspace_prepare", 5)
        e.move("allreduce_workspace_store", extreme, workspace, t * 4, metadata=md("allreduce", address="workspace[tx]"))
        barrier("allreduce_workspace_visible", 6)
        e.move("allreduce_xor64_shared_load", workspace, exchange, t * 4, metadata=md("allreduce", address="workspace[tx xor64]"))
        comp("allreduce_shared_combine", [("max", "float32", t)], [extreme, exchange], [extreme], "allreduce", target_ssa=refs["allreduce_ir"][0])
        for k in range(7):
            e.compute(f"allreduce_exchange_intrinsic_{k}", work=[("shuffle", "int32", t)], reads=[extreme, exchange], writes=[exchange], category="shuffle",
                      metadata={"evidence": [refs["shuffles_ir"][k]], "active_threads": t,
                                "scope": "two independent64-lane groups", "serial_round": k,
                                "logical_xor_mask": [32, 16, 8, 4, 4, 2, 1][k], "combine_after": k != 3,
                                "not_CTA_barrier": True, "unit": "one target LLVM exchange intrinsic per active lane",
                                "llvm_intrinsic_not_final_ISA": True})
            if k != 3:  # xor4 is represented by two update.shfl calls before one combine.
                comp(f"allreduce_warp_combine_{k}", [("max", "float32", t)], [extreme, exchange], [extreme], "allreduce", target_ssa=refs["allreduce_ir"][1 + k - (k > 3)])
        comp("allreduce_final_identity_combine", [("max", "float32", t)], [extreme], [tile_extreme], "allreduce", target_ssa=refs["allreduce_ir"][-1])
        if op == "min":
            comp("argmin_restore_extreme_sign", [("neg", "float32", t)], [tile_extreme], [tile_extreme], "negations_tir",
                 target_ssa=refs["negations_ir"][-1], source_semantics="tile_extreme * -1", normalized_IR="fneg fp32", arithmetic_role="sign")
        comp("tile_index_initialize", [("assign", "int64", 2*t), ("assign", "int32", t)], [], [tile_idx, found, loop_index], "index_loop", constants={"tile_idx": 0, "first_hit_latch": 0, "serial_index": 0})
        barrier("before_index_search", 7)
        with e.loop("index_serial_full_bound", tile):
            e.move("index_scan_shared_load", xf, sample, t * 4, metadata=md("index_loop", address="x_f32[j] same address for all128threads", broadcast=True, unique_bytes=4, issued_bytes=t*4))
            comp("index_first_equal_latch", [("compare", "float32", t), ("logical", "int32", t), ("select", "int64", t), ("select", "int32", t)] + ([("add", "int64", t)] if tiles > 1 else []),
                 [sample, tile_extreme, tile_idx, found, loop_index] + ([tile_offset] if tiles > 1 else []), [tile_idx, found], "index_loop",
                 arithmetic_role="index", predicate_kind="ordered_equal", first_hit_latched=True,
                 semantics="if !found && sample==extreme:tile_idx=t*4096+j;found=1", model_extra_work="masked first-hit latch extends native break to full bound")
            comp("index_search_loop_control", [("add", "int64", t), ("compare", "int64", t)], [loop_index], [loop_index], "index_loop", "control", policy=SEARCH_POLICY)
        comp("nan_priority_select", [("compare", "int64", t), ("select", "int64", t), ("select", "float32", t)],
             [tile_nan_idx, tile_idx, tile_extreme], [tile_idx, tile_extreme], "merge", relation="tile_nan_idx<N selects NaN and its first index", constant_N=n)
        comp("row_take_tile_predicate", [("compare", "float32", 3*t), ("compare", "int64", t), ("compare", "int32", t), ("logical", "int32", 11*t)],
             [tile_extreme, row_extreme, tile_idx, out_idx, initialized], [pred], "merge",
             semantics="!initialized || (tileNaN&&!rowNaN) || (tileNaN&&rowNaN&&tileIdx<outIdx) || (!tileNaN&&!rowNaN&&strict_better)",
             strict_relation=f["native_strict_relation"], ordered=True,
             work_policy="fixed source-expression boolean upper bound; LLVM short-circuit branch outcome unknown")
        comp("row_state_select", [("select", "int64", t), ("select", "float32", t), ("assign", "int32", t)],
             [pred, tile_idx, tile_extreme, out_idx, row_extreme], [out_idx, row_extreme, initialized], "merge", constant_initialized=1)
        if tiles > 1:
            comp("native_tile_counter_advance", [("add", "int64", t), ("compare", "int64", t)], [tile_counter], [tile_counter], "index_arithmetic_ir", "control",
                 arithmetic_role="index", native_counter_limit=tiles, increment=1)
    e.move("thread0_index_to_global", out_idx, out, 8, metadata=md("store", active_threads=1, address="out[bx]", identity="onlytx0 stores one int64"))
    program = e.program()
    info = {
        "facts": f, "node_mapping": e.mapping, "allocations": e.allocations,
        "work_audit": {
            "scope": "per CTA; grid multiplier belongs to Launch exactly once",
            "barriers_per_tile": 8, "barriers_per_CTA": 8 * tiles,
            "nan_scan_logical_iterations_per_tile": tile,
            "index_scan_model_iterations_per_tile": tile,
            "search_load_scalar_issued_per_CTA": 2 * tile * t * tiles,
            "search_load_unique_addresses_per_CTA": 2 * tile * tiles,
            "local_extreme_scalar_per_CTA": 32 * t * tiles,
            "tree_extreme_scalar_per_CTA": 8 * t * tiles,
            "exchange_intrinsic_scalar_per_CTA": 7 * t * tiles,
            "convert_scalar_per_CTA": tile * tiles,
            "tile_base_shift_scalar_per_CTA": t * tiles if tiles > 1 else 0,
            "first_hit_index_add_scalar_upper_bound_per_CTA": 2 * t * tile * tiles if tiles > 1 else 0,
            "index_arithmetic_policy": "per-lane logical int64 issue equivalents, not 32-bit word units; source predicates extended to full-bound work",
            "source_vs_IR": "32local+1shared+6warp+1identity=40 min/max perthread; two source if-tests share one fcmp",
            "TIR_data_semantic_multiply_per_CTA": (tile + t) * tiles if op == "min" else 0,
            "normalized_IR_fneg_per_CTA": (tile + t) * tiles if op == "min" else 0,
            "normalized_IR_arithmetic_FLOPs": 0,
            "unit": "scalar operation equivalents; min/max/compare/select/packing/control are not arithmetic FLOPs",
        },
        "limitations": [
            "Full-bound4096 index search is an explicit upper-bound work path; actual first-hit trip count is unknown after authorized full-input deletion.",
            "NaN full scan follows finite uniform input metadata; no original input payload or device path was re-executed.",
            "Source-independent32 lane replacement traffic is aggregated; vector batches use fixed sequential source-order schedule despite compiler unrolling.",
            "128 same-address search loads are logical issued lane bytes, not proven physical transactions/cache/bank behavior.",
            "Control/selection/packing and normalized conversion prices remain registered proxies; LLVM is not final ISA.",
            "CPU semantics tests certify bounded algorithm/tie/NaN selection, not device instruction bit patterns or performance.",
        ],
    }
    return program, info


def _audit_source_stage_bindings(f, snapshot):
    """Independent source-stage grammar, not Builder-produced expected Program.

    The grammar follows frozen CXX statement order and target LLVM helper
    expansion; synthetic first-hit/control nodes are explicitly the E2 policy.
    All executable nodes, dependencies and byte endpoints must be accounted for.
    """
    from .common import walk_ops
    t, width, tiles = f["threads"], f["tile_n"], f["tiles"]
    native = ("native_tiles",)
    expected = []
    def compute(name, reads, writes, work, loops=native):
        expected.append({"name": name, "kind": "Compute", "reads": reads.split() if reads else [],
                         "writes": writes.split(), "work": work, "loops": loops})
    def move(name, source, destination, src, dst, nbytes, loops=native):
        expected.append({"name": name, "kind": "Load" if source == "global" or destination == "register" else "Store",
                         "reads": [] if source == "global" else [src], "writes": [] if destination == "global" else [dst],
                         "source": source, "destination": destination, "src": src, "dst": dst, "bytes": nbytes, "loops": loops})
    def barrier(name):
        expected.append({"name": name, "kind": "Sync", "reads": [], "writes": [], "loops": native})
    compute("row_state_initialization", "", "row_extreme out_idx initialized", [("assign","fp32",t),("assign","int64",t),("assign","int32",t)], ())
    if tiles > 1:
        compute("native_tile_counter_initialize", "", "native_tile_counter", [("assign","int64",t)], ())
        compute("native_tile_base_index", "native_tile_counter", "native_tile_base", [("shl","int64",t)])
    move("global_tile_to_shared", "global", "smem", "x", "shared_buf", width*2)
    barrier("input_copy_visible")
    cast_loop = native + ("cast_vector_batches",)
    move("cast_read_shared16", "smem", "register", "shared_buf", "cast_input", t*8, cast_loop)
    compute("cast_16_to_fp32", "cast_input", "cast_output", [("convert","fp32",t*4)], cast_loop)
    move("cast_write_shared32", "register", "smem", "cast_output", "x_f32", t*16, cast_loop)
    compute("nan_index_initialize", "", "tile_nan_idx serial_index first_hit_latch", [("assign","int64",2*t),("assign","int32",t)])
    barrier("fp32_shared_visible")
    nan_loop = native + ("nan_serial_full_bound",)
    move("nan_scan_shared_load", "smem", "register", "x_f32", "search_shared_value", t*4, nan_loop)
    compute("nan_scan_ordered_test", "search_shared_value", "predicate", [("compare","fp32",t)], nan_loop)
    base = " native_tile_base" if tiles > 1 else ""
    base_add = [("add","int64",t)] if tiles > 1 else []
    compute("nan_first_hit_latch", "predicate tile_nan_idx first_hit_latch serial_index"+base,
            "tile_nan_idx first_hit_latch", [("logical","int32",t),("select","int64",t),("select","int32",t)]+base_add, nan_loop)
    compute("nan_scan_loop_control", "serial_index predicate", "serial_index", [("add","int64",t),("compare","int64",t),("logical","int32",t)], nan_loop)
    barrier("nan_scan_complete")
    move("nan_replace_shared_read", "smem", "register", "x_f32", "search_shared_value", width*4)
    compute("replace_nan_with_identity", "search_shared_value", "search_shared_value", [("compare","fp32",width),("select","fp32",width)])
    move("nan_replace_shared_write", "register", "smem", "search_shared_value", "x_f32", width*4)
    barrier("nan_replacement_visible")
    fragment = "neg_x" if f["operation"] == "min" else "x_f32_frag"
    move("shared_fp32_to_private_fragment", "smem", "register", "x_f32", fragment, width*4)
    if f["operation"] == "min":
        compute("argmin_negate_input", fragment, fragment, [("neg","fp32",width)])
    compute("local_extreme_initialize", "", "tile_extreme_clear", [("assign","fp32",t)])
    compute("local_extreme_step", fragment+" tile_extreme_clear", "tile_extreme_clear", [("max","fp32",t)], native+("local_extreme_serial32",))
    barrier("before_inlined_allreduce")
    barrier("allreduce_workspace_prepare")
    move("allreduce_workspace_store", "register", "smem", "tile_extreme_clear", "workspace", t*4)
    barrier("allreduce_workspace_visible")
    move("allreduce_xor64_shared_load", "smem", "register", "workspace", "exchange_value", t*4)
    compute("allreduce_shared_combine", "tile_extreme_clear exchange_value", "tile_extreme_clear", [("max","fp32",t)])
    for i in range(len(f["target_ir_shuffle_intrinsics"])):
        compute(f"allreduce_exchange_intrinsic_{i}", "tile_extreme_clear exchange_value", "exchange_value", [("shuffle","int32",t)])
        if i != 3:
            compute(f"allreduce_warp_combine_{i}", "tile_extreme_clear exchange_value", "tile_extreme_clear", [("max","fp32",t)])
    compute("allreduce_final_identity_combine", "tile_extreme_clear", "tile_extreme", [("max","fp32",t)])
    if f["operation"] == "min":
        compute("argmin_restore_extreme_sign", "tile_extreme", "tile_extreme", [("neg","fp32",t)])
    compute("tile_index_initialize", "", "tile_idx first_hit_latch serial_index", [("assign","int64",2*t),("assign","int32",t)])
    barrier("before_index_search")
    idx_loop = native + ("index_serial_full_bound",)
    move("index_scan_shared_load", "smem", "register", "x_f32", "search_shared_value", t*4, idx_loop)
    compute("index_first_equal_latch", "search_shared_value tile_extreme tile_idx first_hit_latch serial_index"+base,
            "tile_idx first_hit_latch", [("compare","fp32",t),("logical","int32",t),("select","int64",t),("select","int32",t)]+base_add, idx_loop)
    compute("index_search_loop_control", "serial_index", "serial_index", [("add","int64",t),("compare","int64",t)], idx_loop)
    compute("nan_priority_select", "tile_nan_idx tile_idx tile_extreme", "tile_idx tile_extreme", [("compare","int64",t),("select","int64",t),("select","fp32",t)])
    compute("row_take_tile_predicate", "tile_extreme row_extreme tile_idx out_idx initialized", "predicate",
            [("compare","fp32",3*t),("compare","int64",t),("compare","int32",t),("logical","int32",11*t)])
    compute("row_state_select", "predicate tile_idx tile_extreme out_idx row_extreme", "out_idx row_extreme initialized", [("select","int64",t),("select","fp32",t),("assign","int32",t)])
    if tiles > 1:
        compute("native_tile_counter_advance", "native_tile_counter", "native_tile_counter", [("add","int64",t),("compare","int64",t)])
    move("thread0_index_to_global", "register", "global", "out_idx", "out", 8, ())
    actual = list(walk_ops(snapshot["launches"][0]["body"]))
    if [x[0]["op_id"] for x in actual] != [x["name"] for x in expected]:
        raise ValueError("source/policy execution stage order/inventory mismatch")
    metadata_by_name = {}
    for (node, nesting), rule in zip(actual, expected):
        name = rule["name"]
        if node.get("timing") is not None or node.get("latency_extra_s") is not None:
            raise ValueError("unexpected timing override in source-stage Program")
        if (node["type"], node["reads"], node["writes"], tuple(x["loop_id"] for x in nesting)) != (rule["kind"], rule["reads"], rule["writes"], rule["loops"]):
            raise ValueError("source-stage kind/dependency/serial domain mismatch: "+name)
        if node["type"] == "Compute":
            work = node["spec"]["operations"]
            if [(w["op_class"],w["dtype"],w["count"]) for w in work] != rule["work"]:
                raise ValueError("source/registered-policy scalar work mismatch: "+name)
            if any(w["engine"] != "cuda" or w["semantic_flops_per_op"] != 0 or w["issue_equivalent_flops_per_op"] != 1
                   or w["attrs"].get("issue_unit") != "cuda_instruction" for w in work):
                raise ValueError("normalized scalar unit/FLOP mismatch: "+name)
            metadata_by_name[name] = json.loads(node["spec"]["attrs"]["execution_evidence_json"])
        elif node["type"] in ("Load","Store"):
            if (node["source"],node["destination"],node["bytes"],node["metadata"]["physical_source"],node["metadata"]["physical_destination"]) != (rule["source"],rule["destination"],rule["bytes"],rule["src"],rule["dst"]):
                raise ValueError("native physical identity/endpoint/byte mismatch: "+name)
            metadata_by_name[name] = json.loads(node["metadata"]["native_mapping_json"])
        elif node.get("sync_kind") != "barrier":
            raise ValueError("native CTA barrier kind mismatch")
    # Source rv expression is evaluated over its complete finite domain.
    local = metadata_by_name["local_extreme_step"]
    if _view_rv_permutation(local.get("operand_views",{}).get(fragment)) != f["native_local_rv_permutation"]:
        raise ValueError("source rv-index view differs from compiled execution")
    local_node = next(n for n, _ in actual if n["op_id"] == "local_extreme_step")
    operand = next(x for x in local_node["spec"]["operands"] if x["name"] == fragment)
    native_binding = json.loads(operand["index_map"]["native_index_binding_json"])
    if _view_rv_permutation(native_binding.get(fragment)) != f["native_local_rv_permutation"]:
        raise ValueError("spec native index binding differs from source rv-index")
    addresses = {"allreduce_workspace_store":"workspace[tx]", "allreduce_xor64_shared_load":"workspace[tx xor64]",
                 "nan_scan_shared_load":"x_f32[j] same address for all128threads",
                 "index_scan_shared_load":"x_f32[j] same address for all128threads",
                 "shared_fp32_to_private_fragment":"x_f32[i*512+tx*4:4]", "thread0_index_to_global":"out[bx]"}
    for name, address in addresses.items():
        if metadata_by_name[name].get("address") != address:
            raise ValueError("source native-address mapping mismatch: "+name)
    if metadata_by_name["thread0_index_to_global"].get("active_threads") != 1:
        raise ValueError("native output writer must be tx0 only")
    for name, predicate in (("nan_first_hit_latch","isnan"),("index_first_equal_latch","ordered_equal")):
        meta = metadata_by_name[name]
        if meta.get("predicate_kind") != predicate or meta.get("first_hit_latched") is not True:
            raise ValueError("source search predicate/first-hit policy mismatch: "+name)
    for i, mask in enumerate((32,16,8,4,4,2,1)):
        meta = metadata_by_name[f"allreduce_exchange_intrinsic_{i}"]
        if meta.get("logical_xor_mask") != mask or meta.get("combine_after") != (i != 3) or meta.get("evidence") != [f["references"]["shuffles_ir"][i]]:
            raise ValueError("target IR exchange mask/dependency/order mismatch")
    cast = metadata_by_name["cast_16_to_fp32"]
    if (cast.get("execution_input_dtype"),cast.get("execution_output_dtype")) != (f["dtype"],"float32"):
        raise ValueError("source storage conversion precision/order mismatch")
    constants = {"row_state_initialization": ("constants", {"row_extreme":"-inf" if f["operation"] == "max" else "+inf", "out_idx":0,"initialized":0}),
                 "nan_index_initialize": ("constants", {"nan_index":f["columns"],"serial_index":0,"first_hit_latch":0}),
                 "tile_index_initialize": ("constants", {"tile_idx":0,"first_hit_latch":0,"serial_index":0}),
                 "local_extreme_initialize": ("constant", "-inf"),
                 "replace_nan_with_identity": ("identity", "-inf" if f["operation"] == "max" else "+inf"),
                 "nan_priority_select": ("constant_N", f["columns"])}
    for name,(key,value) in constants.items():
        if metadata_by_name[name].get(key) != value:
            raise ValueError("source scalar/identity constant mismatch: "+name)
    if tiles > 1 and metadata_by_name["native_tile_counter_advance"].get("increment") != 1:
        raise ValueError("source tile counter increment mismatch")
    native_dtype = {"float16":"fp16","bfloat16":"bf16"}[f["dtype"]]
    expected_buffers = {"shared_buf":("smem",[width],native_dtype),"x_f32":("smem",[width],"fp32"),
                        "workspace":("smem",[t],"fp32"),"cast_input":("register",[t,4],native_dtype),
                        "cast_output":("register",[t,4],"fp32"),fragment:("register",[t,32],"fp32")}
    for name in ("search_shared_value","tile_extreme_clear","tile_extreme","exchange_value","row_extreme"):
        expected_buffers[name] = ("register",[t,1],"fp32")
    for name in ("predicate","first_hit_latch","initialized"):
        expected_buffers[name] = ("register",[t,1],"int32")
    for name in ("serial_index","tile_nan_idx","tile_idx","out_idx") + (("native_tile_counter","native_tile_base") if tiles > 1 else ()):
        expected_buffers[name] = ("register",[t,1],"int64")
    actual_buffers = {b["name"]:(b["storage"],b["shape"],b["dtype"]) for b in snapshot["launches"][0]["buffers"]}
    if actual_buffers != expected_buffers:
        raise ValueError("native complete buffer identity/storage/shape/dtype mismatch")
    groups = snapshot["launches"][0]["storage_groups"]
    if tiles > 1:
        if groups:
            raise ValueError("s1 distinct native shared offsets must not be aliased")
    elif len(groups) != 1 or set(groups[0]["members"]) != {"shared_buf","workspace"} or groups[0]["slots"] != 1 or groups[0]["kind"] != "alias":
        raise ValueError("s2 native offset0 input/workspace alias mismatch")
    return {"all_nodes_checked":len(actual), "source_rv_domain_checked":32,
            "native_store_bytes_per_CTA":8,"native_store_active_threads":1,
            "method":"frozen source stage grammar, SSA counts and bounded static rv AST; no Builder call"}


def audit_snapshot(base: Path, snapshot: dict) -> dict:
    """Evidence-first structural audit; never invokes build/Emitter/plan.

    This bounded verifier is deliberately distinct from numerical/device
    certification. Its expected reduction work is counted from actual-kernel
    SSA sites, and loop domains are read from frozen CXX/TIR.
    """
    from collections import Counter
    from .common import walk_ops
    f = extract(base)
    launches = snapshot["launches"]
    if len(launches) != 1:
        raise ValueError("arg core must have one native Launch")
    launch = launches[0]
    native_axes = {a["name"]: a["extent"] for a in launch["work_axes"]}
    if launch["threads"] != f["threads"] or native_axes != f["grid"]:
        raise ValueError("native threads/grid drift")
    loops = {}
    def domains(x):
        if isinstance(x, dict):
            if x.get("type") == "Loop":
                if x["loop_id"] in loops:
                    raise ValueError("duplicate serial domain")
                loops[x["loop_id"]] = x["trip_count"]
            for value in x.values():
                domains(value)
        elif isinstance(x, list):
            for value in x:
                domains(value)
    domains(launch["body"])
    expected_loops = {"native_tiles": f["tiles"], "cast_vector_batches": 8,
                      "nan_serial_full_bound": f["tile_n"], "local_extreme_serial32": f["lanes_per_thread"],
                      "index_serial_full_bound": f["tile_n"]}
    if loops != expected_loops:
        raise ValueError(f"native/model-policy serial domains drift: {loops}")
    counts = Counter()
    nodes = {}
    shared_reads = Counter()
    smem_writes = Counter()
    barriers = 0
    for node, nesting in walk_ops(launch["body"]):
        factor = math.prod(loop["trip_count"] for loop in nesting)
        nodes[node["op_id"]] = node
        if node["type"] == "Sync":
            barriers += factor
        if node["type"] == "Compute":
            for work in node["spec"]["operations"]:
                counts[(work["op_class"], work["dtype"])] += work["count"] * factor
        if node["type"] in ("Load", "Store"):
            if node["source"] == "smem":
                shared_reads[node["op_id"]] += node["bytes"] * factor
            if node["destination"] == "smem":
                smem_writes[node["op_id"]] += node["bytes"] * factor
    t, k = f["threads"], f["tiles"]
    target_max_count = len(f["target_ir_extreme_calls"]) * t * k
    if counts[("max", "fp32")] != target_max_count or counts[("min", "fp32")] != 0:
        raise ValueError("compiled actual max-tree operation/work mismatch")
    if counts[("neg", "fp32")] != f["target_ir_negations_per_thread"] * t * k:
        raise ValueError("argmin negate/max/negate normalization missing/drifted")
    if counts[("shuffle", "int32")] != len(f["target_ir_shuffle_intrinsics"]) * t * k:
        raise ValueError("exchange intrinsic issue/lane domain mismatch")
    if counts[("convert", "fp32")] != f["tile_n"] * k:
        raise ValueError("storage->FP32 conversion count mismatch")
    if counts[("shl", "int64")] != (t * k if k > 1 else 0):
        raise ValueError("native tile base index arithmetic drift")
    if barriers != f["target_ir_barriers_per_tile"] * k:
        raise ValueError("actual target IR CTA barriers missing/overcounted")
    for name in ("nan_scan_shared_load", "index_scan_shared_load"):
        if shared_reads[name] != f["tile_n"] * t * 4 * k:
            raise ValueError("serial SMEM read path missing/drifted")
    if smem_writes["allreduce_workspace_store"] != t * 4 * k:
        raise ValueError("cross-wave shared exchange missing")
    step = nodes["local_extreme_step"]
    fragment = "neg_x" if f["operation"] == "min" else "x_f32_frag"
    if set(step["reads"]) != {fragment, "tile_extreme_clear"} or step["writes"] != ["tile_extreme_clear"]:
        raise ValueError("local recurrence input/accumulator dependency mismatch")
    index = nodes["index_first_equal_latch"]
    if not {"search_shared_value", "tile_extreme", "tile_idx", "first_hit_latch", "serial_index"}.issubset(index["reads"]):
        raise ValueError("first-match dependency missing")
    if k > 1:
        if "native_tile_base" not in index["reads"] or nodes["native_tile_base_index"]["reads"] != ["native_tile_counter"]:
            raise ValueError("native tile base -> first-hit index dependency missing")
        index_evidence = json.loads(nodes["native_tile_base_index"]["spec"]["attrs"]["execution_evidence_json"])
        if index_evidence.get("shift_bits") != 12 or index_evidence.get("arithmetic_role") != "index":
            raise ValueError("tile base arithmetic expression/role drift")
    pred_evidence = json.loads(nodes["row_take_tile_predicate"]["spec"]["attrs"]["execution_evidence_json"])
    if pred_evidence.get("strict_relation") != f["native_strict_relation"] or pred_evidence.get("ordered") is not True:
        raise ValueError("compiled ordered comparison direction changed")
    for node, _ in walk_ops(launch["body"]):
        if node["type"] == "Compute":
            for work in node["spec"]["operations"]:
                if work["semantic_flops_per_op"] and (work["dtype"] not in ("fp16", "bf16", "fp32", "fp64")
                                                        or work["op_class"] not in ("add", "sub", "mul")):
                    raise ValueError("integer/control/selection incorrectly counted as semantic FLOPs")
    buffers = {b["name"]: b for b in launch["buffers"]}
    for name, shape in ((fragment, [t, 32]), ("tile_idx", [t, 1]), ("x_f32", [f["tile_n"]])):
        if buffers[name]["shape"] != shape:
            raise ValueError("native private/shared allocation layout drift")
    complete_stage_review = _audit_source_stage_bindings(f, snapshot)
    return {"status": "PASS", "review_method": "frozen-CXX-domains+target-kernel-SSA-independent-of-builder",
            "scope": "serial domains, shared paths, max/neg/shuffle/convert counts, key recurrence/first-match dependencies and allocation shapes",
            "not_certified": "all short-circuit branch costs, final ISA, exact original-data early-exit path, hardware latency or full Program numerical execution",
            "target_IR_barriers_per_CTA": barriers, "target_IR_max_work_per_CTA": target_max_count,
            "search_policy": SEARCH_POLICY, "complete_stage_review": complete_stage_review}


def audit_program(base: Path, program) -> dict:
    from tilesight import program_to_snapshot
    return audit_snapshot(base, program_to_snapshot(program))


def cpu_program_probe(base: Path, program) -> dict:
    """Execute the candidate's relevant dataflow at actual128x32 lane layout.

    Synthetic rows cover one or two native4096 tiles of one CTA; remaining
    native rows/tiles are structurally audited, not numerically executed here.
    This does not read/regenerate archived inputs or certify device bit results.
    """
    import numpy as np
    import ml_dtypes
    from tilesight import program_to_snapshot
    from .common import walk_ops
    f = extract(base)
    s = program_to_snapshot(program)
    audit_snapshot(base, s)
    nodes = {node["op_id"]: node for node, _ in walk_ops(s["launches"][0]["body"])}
    metadata = lambda name: json.loads(nodes[name]["spec"]["attrs"]["execution_evidence_json"])
    local_view = metadata("local_extreme_step")["operand_views"]["neg_x" if f["operation"] == "min" else "x_f32_frag"]
    candidate_rv_permutation = _view_rv_permutation(local_view)
    tree_name = nodes["local_extreme_step"]["spec"]["operations"][0]["op_class"]
    if tree_name not in ("max", "min"):
        raise ValueError("CPU dataflow interpreter lacks candidate reduction operator")
    binary = np.fmax if tree_name == "max" else np.fmin
    identity = metadata("local_extreme_initialize")["constant"]
    identity = -np.inf if identity == "-inf" else np.inf
    replacement = metadata("replace_nan_with_identity")["identity"]
    replacement = -np.inf if replacement == "-inf" else np.inf
    relation = metadata("row_take_tile_predicate")["strict_relation"]
    nan_flags = metadata("nan_first_hit_latch")
    index_flags = metadata("index_first_equal_latch")
    initial = metadata("row_state_initialization")["constants"]
    store = nodes["thread0_index_to_global"]
    negate = "argmin_negate_input" in nodes
    if negate and nodes["argmin_negate_input"]["spec"]["operations"][0]["op_class"] != "neg":
        raise ValueError("candidate sign transform unsupported")
    t, width = f["threads"], f["tile_n"]
    tile_count = min(2, f["tiles"])
    rng = np.random.default_rng(202610310067)
    length = width * tile_count
    examples = []
    examples.append(rng.uniform(-1, 1, length).astype(np.float32))
    ties = np.zeros(length, dtype=np.float32)
    ties[[3, width-1, length-1]] = 3 if f["operation"] == "max" else -3
    examples.append(ties)
    examples.append(np.resize(np.array([-0., 0., -0., 0.], dtype=np.float32), length))
    infs = np.zeros(length, dtype=np.float32)
    infs[width-3], infs[width-1] = -np.inf, np.inf
    examples.append(infs)
    nans = np.zeros(length, dtype=np.float32)
    nans[min(7, length-1)], nans[length-1] = np.nan, np.nan
    examples.append(nans)
    examples.append(np.full(length, np.nan, dtype=np.float32))
    checks = []
    for test_id, original in enumerate(examples):
        storage = np.asarray(original, dtype=np.float16 if f["dtype"] == "float16" else ml_dtypes.bfloat16)
        a = storage.astype(np.float32)
        row = -np.inf if initial["row_extreme"] == "-inf" else np.inf
        out_index, initialized = int(initial["out_idx"]), bool(initial["initialized"])
        for start in range(0, length, width):
            shared = a[start:start+width]
            # Program's full-bound first-hit latch, independently from cpu_algorithm.
            native_sentinel = metadata("nan_index_initialize")["constants"]["nan_index"]
            nan_index, found = native_sentinel, False
            for j in range(width):
                cond = bool(np.isnan(shared[j])) and (not found if nan_flags["first_hit_latched"] else True)
                nan_index = start + j if cond else nan_index
                found = found or cond
            sanitized = np.where(np.isnan(shared), replacement, shared)
            indices = (np.arange(8)[None, :, None] * 512 + np.arange(t)[:, None, None] * 4 + np.arange(4)[None, None, :]).reshape(t, 32)
            fragment = sanitized[indices]
            if negate:
                fragment = np.negative(fragment)
            accumulator = np.full(t, identity, dtype=np.float32)
            for index in candidate_rv_permutation:
                accumulator = binary(accumulator, fragment[:, index])
            # Actual compiled shared xor64 then six 64-lane xor rounds.
            shared_op = nodes["allreduce_shared_combine"]["spec"]["operations"][0]["op_class"]
            accumulator = (np.fmax if shared_op == "max" else np.fmin)(accumulator, accumulator[np.arange(t) ^ 64])
            for intrinsic in range(7):
                exchange_policy = metadata(f"allreduce_exchange_intrinsic_{intrinsic}")
                exchanged = accumulator[np.arange(t) ^ exchange_policy["logical_xor_mask"]]
                if exchange_policy["combine_after"]:
                    op = nodes[f"allreduce_warp_combine_{intrinsic}"]["spec"]["operations"][0]["op_class"]
                    accumulator = (np.fmax if op == "max" else np.fmin)(accumulator, exchanged)
            final_op = nodes["allreduce_final_identity_combine"]["spec"]["operations"][0]["op_class"]
            accumulator = (np.fmax if final_op == "max" else np.fmin)(accumulator, identity)
            if negate:
                accumulator = np.negative(accumulator)
            if not np.all(accumulator == accumulator[0]):
                raise AssertionError("native lane tree did not broadcast one extreme")
            extreme = float(accumulator[0])
            idx, found = 0, False
            for j in range(width):
                cond = bool(sanitized[j] == extreme) and (not found if index_flags["first_hit_latched"] else True)
                idx = start + j if cond else idx
                found = found or cond
            if nan_index < metadata("nan_priority_select")["constant_N"]:
                idx, extreme = nan_index, np.nan
            tile_nan, row_nan = math.isnan(extreme), math.isnan(row)
            better = extreme > row if relation == "tile>row" else extreme < row
            take = (not initialized or tile_nan and not row_nan or
                    tile_nan and row_nan and idx < out_index or not tile_nan and not row_nan and better)
            if take:
                out_index, row = idx, extreme
            initialized = True
        # Materialize the candidate final tx0 int64 store rather than treating
        # an internal index as an output without a store node.
        stored_state = {"out_idx": np.asarray([out_index] * t, dtype=np.int64)}
        native_store = json.loads(store["metadata"]["native_mapping_json"])
        if native_store["active_threads"] != 1 or store["bytes"] != np.dtype(np.int64).itemsize:
            raise AssertionError("candidate output store scope/width differs")
        output_bytes = stored_state[store["reads"][0]][0:1].tobytes()
        out_index = int(np.frombuffer(output_bytes, dtype=np.int64)[0])
        nan_positions = np.flatnonzero(np.isnan(a))
        reference = int(nan_positions[0]) if len(nan_positions) else int(np.argmax(a) if f["operation"] == "max" else np.argmin(a))
        source_index, traces = cpu_algorithm(a, operation=f["operation"], tile_n=width)
        if (out_index, source_index) != (reference, reference):
            raise AssertionError(f"Program/source/reference mismatch example{test_id}: {(out_index,source_index,reference)}")
        checks.append({"example": test_id, "program_index": out_index, "source_index": source_index,
                       "reference_index": reference, "source_actual_synthetic_trip_counts": traces})
    return {"status": "PASS", "examples": checks, "native_threads": t, "fragment_per_thread": 32,
            "native_tile": width, "tested_rows": 1, "tested_tiles": tile_count,
            "scope": "candidate max/sign transforms, actual lane layout/tree, NaN first-hit, ties, signed zero, infinities, row direction; synthetic CPU only",
            "not_certified": "full archived input, original break position, exact device intrinsic bits, performance"}


def cpu_algorithm(values, *, operation="max", tile_n=4096):
    """Independent bounded CPU realization of frozen CFG; no target kernel runs."""
    import numpy as np
    a = np.asarray(values, dtype=np.float32)
    if a.ndim != 1 or not len(a) or len(a) % tile_n:
        raise ValueError("one full-tile row required")
    row = -math.inf if operation == "max" else math.inf
    out = 0
    initialized = False
    traces = []
    for start in range(0, len(a), tile_n):
        tile = a[start:start + tile_n]
        nan_idx = len(a)
        nan_trips = 0
        for j, value in enumerate(tile):
            nan_trips += 1
            if math.isnan(float(value)):
                nan_idx = start + j
                break
        sanitized = np.where(np.isnan(tile), -math.inf if operation == "max" else math.inf, tile)
        extreme = float(sanitized.max() if operation == "max" else sanitized.min())
        idx = 0
        idx_trips = 0
        for j, value in enumerate(sanitized):
            idx_trips += 1
            if value == extreme:
                idx = start + j
                break
        if nan_idx < len(a):
            idx, extreme = nan_idx, math.nan
        tile_nan, row_nan = math.isnan(extreme), math.isnan(row)
        better = extreme > row if operation == "max" else extreme < row
        take = (not initialized or (tile_nan and not row_nan) or
                (tile_nan and row_nan and idx < out) or (not tile_nan and not row_nan and better))
        if take:
            out, row = idx, extreme
        initialized = True
        traces.append({"nan_trip": nan_trips, "index_trip": idx_trips, "tile_index": idx})
    return out, traces
