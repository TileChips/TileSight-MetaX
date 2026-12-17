"""Ported R20 product facts over admitted evidence, no filesystem/case routing.

Pure parsing/count relations from reduction_v2/family_prod.py (source hash and
port boundary recorded in this campaign). No old worker/build/run dependency.
Closed source/native contract and independent IR review are mandatory callers.
"""
import ast,hashlib,json,re
from pathlib import PurePosixPath
VERSION="prod-compiled-evidence/3"
class ArtifactText:
    def __init__(self,item):self.item=item
    def read_text(self):
        p=self.item.payload
        return p if isinstance(p,str) else json.dumps(p)
    def relative_to(self,base):return PurePosixPath(self.item.receipt.logical_path)
    @property
    def sha256(self):return self.item.receipt.sha256

def _sha(path):return path.sha256

def _ref(base,path,first,last=None,method="static source parse"):
    lines=path.read_text().splitlines()
    return {"file":str(path.relative_to(base)),"sha256":path.sha256,"line":first,"end_line":last or first,"text":"\n".join(lines[first-1:last or first]),"method":method}

def _one(items, label):
    if len(items) != 1:
        raise ValueError(f"prod evidence {label}: expected one, found {len(items)}")
    return items[0]


def _literal(node):
    return ast.literal_eval(node)


def _func_name(node):
    return ast.unparse(node.func) if isinstance(node, ast.Call) else ""


def _target_ir(text, symbol):
    lines = text.splitlines()
    starts = [i for i, x in enumerate(lines) if re.match(r"define\b", x)
              and f"@{symbol}(" in x]
    start = _one(starts, "target LLVM definition")
    end = next((i for i in range(start + 1, len(lines)) if lines[i] == "}"), None)
    if end is None:
        raise ValueError("unterminated target LLVM function")
    block = "entry"
    ops = []
    for i in range(start + 1, end):
        raw = lines[i].strip()
        if re.match(r"[\w.]+:", raw):
            block = raw.split(":")[0]
        dbg = re.search(r"!dbg !(\d+)", raw)
        ops.append({"line": i + 1, "text": raw, "block": block,
                    "ssa": raw.split(" = ")[0] if " = " in raw else None,
                    "dbg": dbg.group(1) if dbg else None})
    locations = {x[0]: int(x[1]) for x in re.findall(
        r"^!(\d+) = (?:distinct )?!DILocation\(line: (\d+),", text, re.M)}
    for op in ops:
        op["cxx_line"] = locations.get(op["dbg"])
        op["ssa_dependencies"] = re.findall(r"%[\w.]+", op["text"].split(" = ")[-1])
    return start + 1, end + 1, ops


def source_facts(bundle) -> dict:
    base = None
    by={a.role:a for a in bundle.artifacts}
    paths={key:ArtifactText(by[role]) for key,role in {'tir':'tir','cxx':'compile_input','ir':'llvm','config':'actual_config','inputs':'inputs','host':'host','invocation':'invocation'}.items()}
    case=bundle.identity.case_id  # provenance only, never algorithm matching
    text = paths["tir"].read_text()
    tree = ast.parse(text)
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)]
    match = {}
    allocations = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            call = node.value
            name = ast.unparse(node.targets[0])
            if _func_name(call) == "T.match_buffer":
                match[name] = {"shape": list(_literal(call.args[1])),
                               "dtype": _literal(call.args[2]),
                               "handle": ast.unparse(call.args[0]),
                               "source": _ref(base, paths["tir"], node.lineno, node.end_lineno)}
            if _func_name(call) == "T.sblock_alloc_buffer":
                allocations[name] = {"shape": list(_literal(call.args[0])),
                    "dtype": _literal(call.args[1]) if len(call.args) > 1 else "float32",
                    "scope": next((_literal(k.value) for k in call.keywords if k.arg == "scope"), None),
                    "source": _ref(base, paths["tir"], node.lineno, node.end_lineno)}
    if set(match) != {"x", "out"}:
        raise ValueError("prod buffers or handles changed")
    m, n = match["x"]["shape"]
    dtype = match["x"]["dtype"]
    if match["out"]["shape"] != [m] or match["out"]["dtype"] != dtype:
        raise ValueError("prod output shape/dtype mismatch")
    if dtype not in ("float16", "bfloat16"):
        raise ValueError("unrecognized product storage precision")
    loops = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.For) and isinstance(node.target, ast.Name):
            loops.setdefault(node.target.id, []).append(node)
    t_loop = _one(loops.get("t", []), "serial tile loop")
    tiles = _literal(t_loop.iter.args[0])
    threads = _literal(_one(loops.get("tx", []), "thread binding").iter.args[0])
    bx = _literal(_one(loops.get("bx", []), "CTA binding").iter.args[0])
    extent = allocations["slots"]["shape"][0]
    stage_loop = _one(loops.get("stage", []), "shuffle stage loop")
    rounds = _literal(stage_loop.iter.args[0])
    shuffle = _one([c for c in calls if _func_name(c) == "T.shfl_xor_sync"], "shuffle intrinsic")
    width = _literal(shuffle.args[3])
    staged = allocations["staged"]["shape"][0] > 1
    if threads != 256 or extent != 8 or width != 32 or rounds != 5 or bx != m:
        raise ValueError("unrecognized launch/private/shuffle structure")
    if tiles * threads * extent != n or allocations["warp_prod"]["shape"] != [threads // width]:
        raise ValueError("product tile does not exactly cover input row")
    if staged != (n == 32768) or tiles not in (2, 16):
        raise ValueError("product staging branch changed")
    conditions = [ast.unparse(node.test) for node in ast.walk(tree) if isinstance(node, ast.If)]
    if sorted(conditions) != ["tx % 32 == 0", "tx == 0"]:
        raise ValueError("product lane-leader or output activity condition changed")
    native_syncs = [c for c in calls if _func_name(c) == "T.tvm_storage_sync"]
    if len(native_syncs) != (3 if staged else 1):
        raise ValueError("source CTA barrier structure changed")
    stores = [node for node in ast.walk(tree) if isinstance(node, ast.Assign)
              and isinstance(node.targets[0], ast.Subscript)]
    products = {ast.unparse(node.targets[0]): ast.unparse(node.value) for node in stores
                if isinstance(node.value, ast.BinOp)}
    expected_products = {
        "slots[c]": "slots[c] * T.Cast('float32', kept)" if staged else "slots[c] * T.Cast('float32', held[c])",
        "running[0]": "running[0] * T.shfl_xor_sync(T.uint64(4294967295), running[0], T.shift_right(16, stage), 32)",
        "warp_prod[0]": "warp_prod[0] * warp_prod[w]"}
    if products != expected_products:
        raise ValueError("source product/cast/operand expression changed")
    local_fold = [node for node in stores if ast.unparse(node.value) == "running[0] * slots[c]"]
    if len(local_fold) != 1:
        raise ValueError("source serial private fold is not faithful")
    output = _one([node for node in stores if ast.unparse(node.targets[0]) == "out[bx]"], "single output store")
    if ast.unparse(output.value) != f"T.Cast('{dtype}', warp_prod[0])":
        raise ValueError("output conversion changed")
    actual = json.loads(paths["config"].read_text())
    resources = actual["resources"]
    grid = {"b" + a: int(resources["grid_" + a]) for a in "xyz"}
    if grid != {"bx": m, "by": 1, "bz": 1} or resources["threads"] != threads:
        raise ValueError("actual launch disagrees with TIR")
    if (("core_symbol" in actual and actual["core_symbol"] != "main_kernel")
            or ("compiled_threads" in actual and actual["compiled_threads"] != threads)):
        raise ValueError("unrecognized actual core dispatch")
    inp = _one(json.loads(paths["inputs"].read_text())["tensors"], "public input")
    if inp["name"] != "x" or inp["actual_shape"] != [m, n] or inp["actual_dtype"] != "torch." + dtype:
        raise ValueError("public input does not bind the TIR x buffer")
    if inp["stride"] != [n, 1]:
        raise ValueError("input is not the compiled contiguous row domain")
    cxx = paths["cxx"].read_text()
    cxx_lines = cxx.splitlines()
    if not re.search(r"__launch_bounds__\(256, 1\) main_kernel", cxx):
        raise ValueError("CXX launch bounds mismatch")
    stages = {}
    patterns = {"slot_accumulate": "slots[c_1] =", "local_fold": "running[0] = (running[0] * slots",
                "shuffle_multiply": "running[0] = (running[0] * __shfl_xor_sync",
                "cta_fold": "warp_prod)[0] *" if staged else "warp_prod[0] * warp_prod[w]"}
    for name, pattern in patterns.items():
        stages[name] = _one([i + 1 for i, line in enumerate(cxx_lines) if pattern in line], name + " CXX line")
    irtext = paths["ir"].read_text()
    first, last, ir_ops = _target_ir(irtext, "main_kernel")
    mul_groups = {name: [op for op in ir_ops if " = fmul " in op["text"] and op["cxx_line"] == line]
                  for name, line in stages.items()}
    unroll_factor = len(mul_groups["slot_accumulate"]) // extent if staged else None
    if staged and (unroll_factor not in (2, 4) or tiles % unroll_factor):
        raise ValueError("LLVM staged accumulator unroll factor cannot be proven")
    expected_accum_sites = extent * unroll_factor if staged else 8
    expected_sizes = {"slot_accumulate": expected_accum_sites, "local_fold": 7,
                      "shuffle_multiply": 5, "cta_fold": 7}
    if ({k: len(v) for k, v in mul_groups.items()} != expected_sizes
            or sum(expected_sizes.values()) != sum(" = fmul " in op["text"] for op in ir_ops)):
        raise ValueError("target LLVM multiply structure no longer matches compiled reduction")
    bpermutes = [o for o in ir_ops if "call" in o["text"] and "@llvm.mxc.bsm.bpermute(" in o["text"]]
    barriers = [o for o in ir_ops if "call void @llvm.mxc.barrier()" in o["text"]]
    if len(bpermutes) != rounds or len(barriers) != (2 * unroll_factor + 1 if staged else 1):
        raise ValueError("target function shuffle/barrier site mismatch")
    if [o["block"] for o in mul_groups["shuffle_multiply"]][-1] != "if.then":
        raise ValueError("LLVM final shuffle multiply is no longer leader-masked")
    # FP16 and BF16 LLVM loops use different unroll factors.  Derive the
    # constant factor from accumulator SSA sites and independently verify the
    # induction increment/bound, never count static sites as dynamic work.
    if staged:
        if not any(re.search(rf"%indvars\.iv\.next\.{unroll_factor - 1} = add nuw nsw i64 %indvars\.iv, {unroll_factor}\b", op["text"]) for op in ir_ops):
            raise ValueError("LLVM staged loop increment proof missing")
        if not any(f"icmp eq i64 %indvars.iv.next.{unroll_factor - 1}, 16" in o["text"] for o in ir_ops):
            raise ValueError("LLVM staged loop trip bound missing")
        if len([o for o in ir_ops if "phi float [ 1.000000e+00, %entry ]" in o["text"]]) != extent:
            raise ValueError("LLVM product accumulator initial value proof missing")
    if dtype == "float16":
        conversions = [o for o in ir_ops if "call" in o["text"] and "@llvm.convert.from.fp16.f32(" in o["text"]]
        out_conversions = [o for o in ir_ops if "@llvm.convert.to.fp16.f32(" in o["text"]]
        input_repr = "llvm.convert.from.fp16.f32"
    else:
        conversions = [o for o in ir_ops if re.search(r" = zext i16 .* to i32", o["text"])]
        out_conversions = [o for o in ir_ops if "@llvm.mxc.cvt.f32tobf16(" in o["text"]]
        input_repr = "zext i16 -> shl 16 -> bitcast float"
    if len(conversions) != (extent * unroll_factor if staged else 16) or len(out_conversions) != 1:
        raise ValueError("target precision conversion sites mismatch")
    host = paths["host"].read_text()
    required_host = [r"\[0\]\.v_ptr\) = out;", r"\[1\]\.v_ptr\) = x;",
                     r"void\* x = \(\(\(DLTensor\*\)x_handle\)\[0\]\.data\);",
                     r"void\* out = \(\(\(DLTensor\*\)out_handle\)\[0\]\.data\);"]
    if not all(re.search(p, host) for p in required_host):
        raise ValueError("public/host/kernel pointer order proof missing")
    if json.loads(paths["invocation"].read_text())["constructor"] != {"dim": -1, "keepdim": False, "tune": False}:
        raise ValueError("unrecognized product invocation")
    source_nodes = []

    def graph(nodes, context):
        for node in nodes:
            if isinstance(node, ast.For):
                graph(node.body, context + [{"kind": "loop", "var": ast.unparse(node.target),
                                             "domain": ast.unparse(node.iter)}])
            elif isinstance(node, ast.If):
                graph(node.body, context + [{"kind": "condition", "test": ast.unparse(node.test)}])
            elif isinstance(node, (ast.With, ast.FunctionDef)):
                graph(node.body, context)
            elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.Expr)):
                expression = ast.unparse(node)
                if any(x in expression for x in ("slots[", "running[", "warp_prod[", "held[", "staged[", "out[", "kept", "T.tvm_storage_sync")):
                    source_nodes.append({"expression": expression, "context": context,
                                         "source": _ref(base, paths["tir"], node.lineno, node.end_lineno)})
    graph(tree.body, [])
    def refs(ops):
        return [{**op, "source": _ref(base, paths["ir"], op["line"], method="target-function SSA/debug-location parse")} for op in ops]
    source_mul = n + (extent - 1) * threads + rounds * threads + (threads // width - 1)
    normalized_mul = ((tiles if staged else tiles - 1) * threads * extent
                      + (extent - 1) * threads + (rounds - 1) * threads + threads // width
                      + threads // width - 1)
    counts = {"global_load_elements": n, "global_store_elements": 1,
        "global_load_bytes": 2 * n, "global_store_bytes": 2,
        "input_convert": n, "output_convert": 1, "source_logical_fp32_multiply": source_mul,
        "llvm_normalized_fp32_multiply": normalized_mul,
        "slot_multiply": (tiles if staged else tiles - 1) * threads * extent,
        "local_fold_multiply": (extent - 1) * threads,
        "shuffle_rounds": rounds, "shuffle_scalar_issue": threads * rounds,
        "shuffle_multiply": (rounds - 1) * threads + threads // width,
        "cta_fold_multiply": threads // width - 1,
        "cta_barrier": 2 * tiles + 1 if staged else 1,
        "shared_stage_write_bytes": 2 * n if staged else 0,
        "shared_stage_read_bytes": 2 * n if staged else 0,
        "shared_partial_write_bytes": 32, "shared_partial_read_bytes": 32,
        "shared_final_store_bytes": 4}
    return {"version": VERSION, "case": case, "family": "reduce_prod", "threads": threads,
        "grid": grid, "input_shape": [m, n], "output_shape": [m], "dtype": dtype,
        "m": m, "n": n, "tiles": tiles, "private_slots": extent, "staged": staged,
        "shuffle_width": width, "shuffle_rounds": rounds, "logical_subgroups": threads // width,
        "hardware_warp_size_note": "32-wide logical subgroup; C500 hardware warp64 retained by architecture",
        "kernel": "main_kernel", "resources": resources, "num_per_thread": actual["num_per_thread"],
        "num_per_thread_note": "private_slots is TIR-derived local extent, not an MCPTI num_per_thread field",
        "source_files": {name: {"file": p.relative_to(base).as_posix(), "sha256": _sha(p)} for name, p in paths.items()},
        "native_allocations": allocations, "buffers": match, "source_graph": source_nodes,
        "binding": {"public_input": "x", "invocation": "ProdFwdOp(dim=-1,keepdim=False)",
            "public_to_core": "contiguous row-major [M,N], identity reshape for reduce-last-axis",
            "host_parameters": ["x_handle", "out_handle"], "kernel_parameters": ["out", "x"],
            "tir_handles": {k: v["handle"] for k, v in match.items()},
            "host_sources": [_ref(base, paths["host"], i + 1) for i, line in enumerate(host.splitlines())
                if any(s in line for s in ("v_ptr) = out;", "v_ptr) = x;", "void* x =", "void* out ="))]},
        "math": {"reduction": "product", "accumulator": "float32", "fma": False,
            "input_conversion": input_repr, "output_conversion": refs(out_conversions),
            "source_rounding": "FP32 multiply at each step; final storage cast only",
            "precision_scope": "LLVM float operations and conversion paths, not final ISA or device bitwise certification"},
        "ir": {"target_symbol": "main_kernel", "boundary": [first, last], "mul_groups": {k: refs(v) for k, v in mul_groups.items()},
            "bpermutes": refs(bpermutes), "barriers": refs(barriers), "input_conversions": refs(conversions),
            "loop_unroll_factor": unroll_factor,
            "last_shuffle_multiply_active_threads": threads // width,
            "slot_initial_multiply_eliminated": not staged},
        "work_per_cta": counts, "conditions": {"partial_write": "tx % 32 == 0 (8 threads)",
            "final_fold_and_output": "tx == 0 (1 thread)", "tail": "none; exact N=tiles*256*8"},
        "allocation_alias": {"staged": "buf_dyn_shmem+0", "warp_prod": "buf_dyn_shmem+0",
            "disjoint_lifetimes": True, "actual_bytes": 4096} if staged else None,
        "limitations": ["LLVM is not final ISA; source/LLVM normalization does not prove physical instruction latency",
            "index/address/branch helper ALU remain within common address/control abstraction",
            "shuffle issue proxy and dependent latency floor are separately disclosed common policy",
            "s2 staged/warp_prod share offset0 in native code and an explicit official alias group in Program",
            "private allocations describe semantic register values/lifetimes, not final register allocation or occupancy"]}

