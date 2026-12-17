"""R20 first-hit arg facts/reference port over admitted current evidence.

No historical paths, case authorization table, old worker, old build/snapshot.
The operation is selected from actual typed source negations, never case name.
"""
import ast,hashlib,json,math,re
from .cooperative_prod import ArtifactText
VERSION="arg-compiled-evidence/3"
SEARCH_POLICY="ARG_FULL_BOUND_4096_v1"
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


class BundleText:
    def __init__(self,bundle):self.by={a.role:a for a in bundle.artifacts};self.case=bundle.identity.case_id
    def __truediv__(self,role):return ArtifactText(self.by[role])
def _text(base,rel):return (base/rel).read_text()
def _json(base,rel):return json.loads(_text(base,rel))
def _sites(base,rel,pattern,*,required=True):
    item=base/rel;lines=item.read_text().splitlines();out=[{"file":str(item.relative_to(None)),"line":i+1,"sha256":item.sha256,"text":line.strip(),"method":"static_regex_exact_site"} for i,line in enumerate(lines) if re.search(pattern,line)]
    if required and not out:raise ValueError("missing required compiled evidence "+rel+": "+pattern)
    return out

CPP = "compile_input"
TIR = "tir"
IR = "llvm"
HOST = "host"


def source_facts(bundle) -> dict:
    """Validate the observed eight-case implementation, without guessing domains."""
    base=BundleText(bundle);case=bundle.identity.case_id  # provenance only
    configuration = _json(base, "actual_config")
    inputs = _json(base, "inputs")
    invocation = _json(base, "invocation")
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
    def minus_one(n):
        if not isinstance(n,ast.Call) or ast.unparse(n.func)!='T.float32' or len(n.args)!=1:return False
        try:return ast.literal_eval(n.args[0])==-1
        except (ValueError,TypeError):return False
    negatives=[n for n in ast.walk(ast.parse(tir)) if isinstance(n,ast.Assign) and isinstance(n.value,ast.BinOp) and isinstance(n.value.op,ast.Mult) and (minus_one(n.value.left) or minus_one(n.value.right))]
    if len(negatives) not in (0,2):raise ValueError('unsupported source extreme-sign structure')
    extreme_op='min' if negatives else 'max' 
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
    irhash = (base/IR).sha256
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
