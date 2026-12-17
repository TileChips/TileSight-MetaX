"""Compiled reduce-prod execution graph; no timing inputs or device execution.

This adapter deliberately distinguishes source logical operations, target LLVM
normalization and the Program issue proxy.  In particular 256 participating
lanes do not turn a shuffle round into 256 serial CTA barriers.
"""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import re


VERSION = "prod-compiled-structure-v2.1"


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _ref(base, path, first, last=None, method="static source parse"):
    lines = path.read_text().splitlines()
    return {"file": path.relative_to(base).as_posix(), "sha256": _sha(path),
            "line": first, "end_line": last or first,
            "text": "\n".join(lines[first - 1:last or first]), "method": method}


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


def extract(base: Path) -> dict:
    base = Path(base)
    ev = base / "source/evidence"
    paths = {"tir": ev / "compilation/jit_00/tir.py",
             "cxx": ev / "compilation/compile_00/compile_input.maca",
             "ir": base / "source/ir/compile_00/kernel.ll",
             "config": ev / "actual_configuration.json", "inputs": ev / "inputs.json",
             "host": ev / "compilation/jit_00/generated_host.cpp",
             "invocation": ev / "invocation.json"}
    identity = json.loads((base / "source/case_identity.json").read_text())
    case = identity["case"]
    if not re.fullmatch(r"063_reduce_prod_s[12]_d[12]", case):
        raise ValueError(f"not a prod-v2 authorized family case: {case}")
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


def build(base: Path):
    from .common import Emitter
    f = extract(base)
    e = Emitter(f, f["case"])
    th, slots, dtype, tiles = f["threads"], f["private_slots"], f["dtype"], f["tiles"]
    x = e.global_("x", f["input_shape"], dtype)
    out = e.global_("out", f["output_shape"], dtype)
    held = e.reg("held", (th, slots), dtype)
    converted = e.reg("converted", (th, slots), "float32")
    accum = e.reg("slots", (th, slots), "float32")
    running = e.reg("running", (th, 1), "float32")
    exchanged = e.reg("shuffle_peer", (th, 1), "float32")
    partial = e.shared("warp_prod", (f["logical_subgroups"],), "float32")
    leader_accum = e.reg("thread0_fold", (1,), "float32")
    leader_peer = e.reg("thread0_peer", (1,), "float32")
    converted_output = e.reg("thread0_output", (1,), dtype)
    stage = e.shared("staged", (th * slots,), dtype) if f["staged"] else None
    if stage is not None:
        e.alias("native_dynamic_smem", [stage, partial])
    mapping = {}
    tir_graph = f["source_graph"]

    def meta(name, *, group=None, expression=None, **extra):
        sources = [g for g in tir_graph if expression is not None and expression in g["expression"]]
        irsites = f["ir"]["mul_groups"].get(group, []) if group else []
        result = {"native_expression": expression, "source_nodes": sources, "ir_nodes": irsites,
                  "count_scope": "per CTA per enclosing loop iteration", **extra}
        mapping[name] = result
        return result

    # Source initialization is an explicit value definition, not an fmul.  The
    # compiled s1 identity multiply has gone away.  s2 retains a phi initialized
    # to one; materialization cost is the common control issue proxy, not a
    # claim about a particular final ISA mov.
    if f["staged"]:
        e.compute("initialize_slots", [("assign", "float32", th * slots)], writes=[accum], category="control",
                  metadata=meta("initialize_slots", expression="slots[c] = T.float32(1.0)",
                                initial_value=1.0, normalized_representation="phi initial value", materialization_assumption=True))
    else:
        e.move("first_tile_load", x, held, th * slots * 2,
               metadata=meta("first_tile_load", expression="held[", address="x[bx,tx*8+c]", domain="tx=0..255,c=0..7,t=0"))
        e.compute("first_tile_convert_initializes_slots", [("convert", "float32", th * slots)],
                  reads=[held], writes=[accum], category="convert",
                  metadata=meta("first_tile_convert_initializes_slots", expression="slots[c] = slots[c] *",
                                eliminated_identity_multiply=True, input_dtype=dtype, output_dtype="float32",
                                ir_conversion_nodes=f["ir"]["input_conversions"][:8]))
    with e.loop("serial_input_tiles", tiles if f["staged"] else tiles - 1):
        if stage is not None:
            e.move("global_to_staged", x, stage, th * slots * 2,
                   metadata=meta("global_to_staged", expression="staged[i] = x[", address="x[bx,t*2048+i] -> staged[i]", domain="i=0..2047"))
            e.barrier("staged_ready", metadata=meta("staged_ready", expression='T.tvm_storage_sync(\'shared\')',
                                                     native_position="before tile shared loads"))
            e.move("staged_to_held", stage, held, th * slots * 2,
                   metadata=meta("staged_to_held", expression="kept:", address="staged[tx*8+c]", domain="tx=0..255,c=0..7"))
        else:
            e.move("next_tile_load", x, held, th * slots * 2,
                   metadata=meta("next_tile_load", expression="held[", address="x[bx,2048+tx*8+c]", domain="tx=0..255,c=0..7,t=1"))
        e.compute("input_convert", [("convert", "float32", th * slots)], reads=[held], writes=[converted], category="convert",
                  metadata=meta("input_convert", expression='T.Cast(\'float32\'', input_dtype=dtype,
                                output_dtype="float32", ir_conversion_nodes=f["ir"]["input_conversions"]))
        # Eight independent accumulator chains.  The outer tile loop carries
        # each chain; no extra multiplication by thread_binding is introduced.
        e.compute("slot_accumulate", [("mul", "float32", th * slots)], reads=[accum, converted], writes=[accum], category="dependent_alu",
                  metadata=meta("slot_accumulate", group="slot_accumulate", expression="slots[c] = slots[c] *",
                                independent_chains_per_thread=slots, serial_depth_per_tile=1, math_dtype="float32"))
        if stage is not None:
            e.barrier("staged_reuse_safe", metadata=meta("staged_reuse_safe", expression='T.tvm_storage_sync(\'shared\')',
                                                          native_position="after tile accumulation before staged reuse"))
    e.compute("running_from_slot0", [("assign", "float32", th)], reads=[accum], writes=[running], category="control",
              metadata=meta("running_from_slot0", expression="running[0] = slots[0]", source_slice="slots[:,0]",
                            operand_views={"slots": "slots[tx,0]", "running": "running[tx,0]"}, materialization_assumption=True))
    with e.loop("serial_private_fold", slots - 1):
        e.compute("fold_private_slot", [("mul", "float32", th)], reads=[running, accum], writes=[running], category="dependent_alu",
                  metadata=meta("fold_private_slot", group="local_fold", expression="running[0] = running[0] * slots[c]",
                                domain="c=1..7", operand_views={"running": "running[tx,0]", "slots": "slots[tx,c]"}, math_dtype="float32"))
    # Five actual communication rounds.  Last multiply is leader-masked in
    # LLVM, but every thread still executes its bpermute before that branch.
    for r in range(f["shuffle_rounds"]):
        e.compute(f"shuffle_round_{r}", [("shuffle", "float32", th)], reads=[running], writes=[exchanged], category="shuffle",
                  metadata=meta(f"shuffle_round_{r}", expression="T.shfl_xor_sync", round=r, xor_mask=16 >> r,
                                subgroup_width=f["shuffle_width"], active_threads=th,
                                ir_nodes=[f["ir"]["bpermutes"][r]], serialization="one exchange round, not256 barriers"))
        active = th if r < f["shuffle_rounds"] - 1 else f["logical_subgroups"]
        e.compute(f"shuffle_multiply_{r}", [("mul", "float32", active)], reads=[running, exchanged], writes=[running], category="dependent_alu",
                  metadata=meta(f"shuffle_multiply_{r}", expression="running[0] = running[0] * T.shfl_xor_sync", round=r,
                                ir_nodes=[f["ir"]["mul_groups"]["shuffle_multiply"][r]], active_threads=active,
                                condition="all threads" if active == th else "tx%32==0", math_dtype="float32"))
    e.move("lane_leaders_to_shared", running, partial, f["logical_subgroups"] * 4,
           metadata=meta("lane_leaders_to_shared", expression="warp_prod[tx // 32] = running[0]",
                         condition="tx%32==0", active_threads=f["logical_subgroups"], mapping="running[32*w] -> warp_prod[w]"))
    e.barrier("partial_reduction_ready", metadata=meta("partial_reduction_ready", expression='T.tvm_storage_sync(\'shared\')',
                                                       native_position="all subgroup partials visible before thread0 fold"))
    e.move("thread0_load_first_partial", partial, leader_accum, 4,
           metadata=meta("thread0_load_first_partial", expression="warp_prod[0] = warp_prod[0] * warp_prod[w]",
                         condition="tx==0", address="warp_prod[0]", active_threads=1, llvm_promoted_accumulator=True))
    with e.loop("serial_thread0_fold", f["logical_subgroups"] - 1):
        e.move("thread0_load_next_partial", partial, leader_peer, 4,
               metadata=meta("thread0_load_next_partial", expression="warp_prod[0] = warp_prod[0] * warp_prod[w]",
                             condition="tx==0", address="warp_prod[w]", domain="w=1..7", active_threads=1))
        e.compute("thread0_multiply_partial", [("mul", "float32", 1)], reads=[leader_accum, leader_peer], writes=[leader_accum], category="dependent_alu",
                  metadata=meta("thread0_multiply_partial", group="cta_fold", expression="warp_prod[0] = warp_prod[0] * warp_prod[w]",
                                condition="tx==0", active_threads=1, math_dtype="float32"))
    e.move("thread0_final_shared_store", leader_accum, partial, 4,
           metadata=meta("thread0_final_shared_store", expression="warp_prod[0] = warp_prod[0] * warp_prod[w]",
                         condition="tx==0", address="warp_prod[0]", active_threads=1, llvm_promoted_accumulator=True))
    e.compute("thread0_output_convert", [("convert", "float32", 1)], reads=[leader_accum], writes=[converted_output], category="convert",
              metadata=meta("thread0_output_convert", expression="out[bx] = T.Cast", condition="tx==0", active_threads=1,
                            input_dtype="float32", output_dtype=dtype, ir_nodes=f["math"]["output_conversion"]))
    e.move("thread0_output_store", converted_output, out, 2,
           metadata=meta("thread0_output_store", expression="out[bx] = T.Cast", condition="tx==0", active_threads=1,
                         address="out[bx]", output_elements_per_cta=1))
    program = e.program()
    return program, {"facts": f, "node_mapping": e.mapping, "expression_mapping": mapping,
                     "work_audit": f["work_per_cta"], "allocations": e.allocations,
                     "normalization_records": e.normalization_records, "limitations": f["limitations"]}


def cpu_check(facts, seed=20261031):
    """Bounded CPU execution of the declared compiled product dataflow.

    Uses a complete one-row input domain of each case, not deleted historical
    payloads; FP32 multiplications follow eight slot chains, subgroup xor tree,
    then thread0's serial fold.  Cross-check uses an independently expressed
    mathematical product with an explicit FP32 accumulation error allowance.
    """
    import numpy as np
    from ml_dtypes import bfloat16
    rng = np.random.default_rng(seed)
    n, th, extent = facts["n"], facts["threads"], facts["private_slots"]
    values = (1 + rng.choice([-1, 1], size=n) / 128).astype(
        np.float16 if facts["dtype"] == "float16" else bfloat16)
    native = values.astype(np.float32).reshape(facts["tiles"], th, extent)
    accum = np.ones((th, extent), np.float32)
    for tile in native:
        accum = np.float32(accum * tile)
    running = accum[:, 0].copy()
    for c in range(1, extent):
        running = np.float32(running * accum[:, c])
    lane = np.arange(th)
    for r in range(5):
        old = running.copy()
        running = np.float32(old * old[lane ^ (16 >> r)])
    partial = running[::32]
    final = partial[0]
    for v in partial[1:]:
        final = np.float32(final * v)
    independent = np.prod(values.astype(np.float64))
    error = abs(float(final) - float(independent)) / max(abs(float(independent)), 1e-20)
    tolerance = float(4 * np.finfo(np.float32).eps * n)
    if not np.isfinite(final) or error > tolerance:
        raise AssertionError("compiled product CPU graph differs from independent product")
    # Address proof enumerates this actual one-row partition; each input is
    # loaded exactly once and exactly one CTA output identity is written.
    addresses = np.array([t * th * extent + tx * extent + c
                          for t in range(facts["tiles"]) for tx in range(th) for c in range(extent)])
    if not np.array_equal(np.sort(addresses), np.arange(n)):
        raise AssertionError("product physical input partition overlaps or has holes")
    return {"status": "PASS", "scope": "complete synthetic one-row compiled dataflow and address domain; not original tensors/device bitwise execution",
            "elements": n, "float32_graph_result": float(final), "float64_reference": float(independent),
            "relative_error": error, "error_allowance": tolerance, "global_output_elements_per_cta": 1,
            "barriers_per_cta": facts["work_per_cta"]["cta_barrier"], "shuffle_rounds": 5}


def audit_program(base, program_or_snapshot):
    """Evidence-derived candidate checks; never calls ``build`` or Emitter.

    Validate real candidate operations/dependencies and dynamic loop domains,
    not just a builder's reproducible snapshot.  Mathematical counts are
    independently derived from native input partition and target LLVM masks.
    """
    from tilesight import program_to_snapshot
    from .common import walk_ops
    f = extract(Path(base))
    s = program_or_snapshot if isinstance(program_or_snapshot, dict) else program_to_snapshot(program_or_snapshot)
    launches = s["launches"]
    if len(launches) != 1:
        raise ValueError("prod must preserve one core launch")
    l = launches[0]
    if l["threads"] != f["threads"] or {x["name"]: x["extent"] for x in l["work_axes"]} != f["grid"]:
        raise ValueError("candidate launch changed")
    seen = {}
    dyn = {}
    domains = {}
    op_paths = {}
    for op, loops in walk_ops(l["body"]):
        ident = op["op_id"]
        if ident in seen:
            raise ValueError("duplicate product node identity")
        seen[ident] = op
        mult = 1
        for loop in loops:
            count = loop["trip_count"]
            if not isinstance(count, int) or count < 1:
                raise ValueError("nonconstant native product serial domain")
            mult *= count
            if loop["loop_id"] in domains and domains[loop["loop_id"]] != count:
                raise ValueError("inconsistent native serial domain")
            domains[loop["loop_id"]] = count
        dyn[ident] = mult
        op_paths[ident] = [x["loop_id"] for x in loops]
    if domains != {"serial_input_tiles": f["tiles"] if f["staged"] else f["tiles"] - 1,
                   "serial_private_fold": f["private_slots"] - 1,
                   "serial_thread0_fold": f["logical_subgroups"] - 1}:
        raise ValueError("candidate native serial loop structure changed")
    expected_order = (["initialize_slots", "global_to_staged", "staged_ready", "staged_to_held"] if f["staged"] else
                      ["first_tile_load", "first_tile_convert_initializes_slots", "next_tile_load"])
    expected_order += ["input_convert", "slot_accumulate"]
    if f["staged"]:
        expected_order += ["staged_reuse_safe"]
    expected_order += ["running_from_slot0", "fold_private_slot"]
    expected_order += [name for r in range(f["shuffle_rounds"]) for name in (f"shuffle_round_{r}", f"shuffle_multiply_{r}")]
    expected_order += ["lane_leaders_to_shared", "partial_reduction_ready", "thread0_load_first_partial",
                       "thread0_load_next_partial", "thread0_multiply_partial", "thread0_final_shared_store",
                       "thread0_output_convert", "thread0_output_store"]
    if list(seen) != expected_order:
        raise ValueError("candidate reordered native dependent/communication stages")
    tile_nodes = {"input_convert", "slot_accumulate", "global_to_staged", "staged_ready", "staged_to_held", "staged_reuse_safe", "next_tile_load"}
    for name in seen:
        path = (["serial_input_tiles"] if name in tile_nodes else
                ["serial_private_fold"] if name == "fold_private_slot" else
                ["serial_thread0_fold"] if name in ("thread0_load_next_partial", "thread0_multiply_partial") else [])
        if op_paths[name] != path:
            raise ValueError("candidate moved operation outside its native serial domain")
    expected_work = {
        "input_convert": ("convert", f["n"] - (2048 if not f["staged"] else 0), ["held"], ["converted"]),
        "slot_accumulate": ("mul", f["work_per_cta"]["slot_multiply"], ["slots", "converted"], ["slots"]),
        "running_from_slot0": ("assign", f["threads"], ["slots"], ["running"]),
        "fold_private_slot": ("mul", (f["private_slots"] - 1) * f["threads"], ["running", "slots"], ["running"]),
        "thread0_multiply_partial": ("mul", f["logical_subgroups"] - 1, ["thread0_fold", "thread0_peer"], ["thread0_fold"]),
        "thread0_output_convert": ("convert", 1, ["thread0_fold"], ["thread0_output"])}
    if f["staged"]:
        expected_work["initialize_slots"] = ("assign", f["threads"] * f["private_slots"], [], ["slots"])
    else:
        expected_work["first_tile_convert_initializes_slots"] = ("convert", 2048, ["held"], ["slots"])
    for r in range(f["shuffle_rounds"]):
        expected_work[f"shuffle_round_{r}"] = ("shuffle", f["threads"], ["running"], ["shuffle_peer"])
        expected_work[f"shuffle_multiply_{r}"] = ("mul", f["threads"] if r < 4 else f["logical_subgroups"],
                                                ["running", "shuffle_peer"], ["running"])
    arithmetic = {k: v for k, v in seen.items() if v["type"] == "Compute"}
    if set(arithmetic) != set(expected_work):
        raise ValueError("candidate deleted/added product operation")
    aggregate = {}
    for name, (opclass, count, reads, writes) in expected_work.items():
        op = arithmetic[name]
        work = op["spec"]["operations"]
        if len(work) != 1 or work[0]["op_class"] != opclass or work[0]["dtype"] != "fp32":
            raise ValueError("candidate arithmetic/conversion type changed: " + name)
        if work[0]["count"] * dyn[name] != count or op["reads"] != reads or op["writes"] != writes:
            raise ValueError("candidate work or data dependency changed: " + name)
        if work[0]["semantic_flops_per_op"] != (1 if opclass == "mul" else 0):
            raise ValueError("candidate mixes issue and semantic FLOPs")
        if (work[0]["engine"] != "cuda" or work[0]["issue_equivalent_flops_per_op"] != 1.0
                or work[0].get("attrs", {}).get("issue_unit") != "cuda_instruction"):
            raise ValueError("candidate changed the normalized scalar instruction unit/weight")
        evidence = json.loads(op["spec"]["attrs"]["execution_evidence_json"])
        if name == "initialize_slots" and evidence["initial_value"] != 1.0:
            raise ValueError("candidate product identity constant changed")
        if name.startswith("shuffle_round_"):
            r = int(name.rsplit("_", 1)[1])
            if (evidence["xor_mask"], evidence["subgroup_width"], evidence["active_threads"]) != (16 >> r, 32, 256):
                raise ValueError("candidate shuffle physical participant domain changed")
        if name.startswith("shuffle_multiply_"):
            r = int(name.rsplit("_", 1)[1])
            if evidence["active_threads"] != (256 if r < 4 else 8):
                raise ValueError("candidate final shuffle multiply mask changed")
        if name == "thread0_output_convert" and (evidence["active_threads"], evidence["input_dtype"], evidence["output_dtype"]) != (1, "float32", f["dtype"]):
            raise ValueError("candidate final conversion dtype/activity changed")
        aggregate[opclass] = aggregate.get(opclass, 0) + count
    if aggregate["mul"] != f["work_per_cta"]["llvm_normalized_fp32_multiply"]:
        raise ValueError("LLVM-normalized multiply total mismatch")
    expected_moves = {
        "lane_leaders_to_shared": ("register", "smem", 32, "running", "warp_prod"),
        "thread0_load_first_partial": ("smem", "register", 4, "warp_prod", "thread0_fold"),
        "thread0_load_next_partial": ("smem", "register", 28, "warp_prod", "thread0_peer"),
        "thread0_final_shared_store": ("register", "smem", 4, "thread0_fold", "warp_prod"),
        "thread0_output_store": ("register", "global", 2, "thread0_output", "out")}
    if f["staged"]:
        expected_moves.update({"global_to_staged": ("global", "smem", 2 * f["n"], "x", "staged"),
                               "staged_to_held": ("smem", "register", 2 * f["n"], "staged", "held")})
    else:
        expected_moves.update({"first_tile_load": ("global", "register", 4096, "x", "held"),
                               "next_tile_load": ("global", "register", 4096, "x", "held")})
    moves = {k: v for k, v in seen.items() if v["type"] in ("Load", "Store")}
    if set(moves) != set(expected_moves):
        raise ValueError("candidate product native traffic omitted/added")
    for name, (source, destination, nbytes, source_name, destination_name) in expected_moves.items():
        op = moves[name]
        if (op["source"], op["destination"], op["bytes"] * dyn[name]) != (source, destination, nbytes):
            raise ValueError("candidate product traffic domain/byte count changed: " + name)
        meta = op["metadata"]
        if (meta["physical_source"], meta["physical_destination"]) != (source_name, destination_name):
            raise ValueError("candidate product physical buffer identity changed")
        if op["reads"] != ([] if source == "global" else [source_name]) or op["writes"] != ([] if destination == "global" else [destination_name]):
            raise ValueError("candidate native movement dataflow changed")
        mapping = json.loads(meta["native_mapping_json"])
        if name == "lane_leaders_to_shared" and mapping["active_threads"] != f["logical_subgroups"]:
            raise ValueError("candidate subgroup leader movement mask changed")
        if name.startswith("thread0_") and mapping["active_threads"] != 1:
            raise ValueError("candidate final CTA fold/output mask changed")
    syncs = {k: v for k, v in seen.items() if v["type"] == "Sync"}
    expected_sync = {"partial_reduction_ready": 1}
    if f["staged"]:
        expected_sync.update({"staged_ready": f["tiles"], "staged_reuse_safe": f["tiles"]})
    if set(syncs) != set(expected_sync) or any(dyn[k] != v or syncs[k]["sync_kind"] != "barrier" for k, v in expected_sync.items()):
        raise ValueError("candidate confuses lane issue count and CTA barrier serial depth")
    expected_buffers = {"held": [f["threads"], 8], "converted": [f["threads"], 8], "slots": [f["threads"], 8],
                        "running": [f["threads"], 1], "shuffle_peer": [f["threads"], 1], "warp_prod": [8],
                        "thread0_fold": [1], "thread0_peer": [1], "thread0_output": [1]}
    if f["staged"]:
        expected_buffers["staged"] = [2048]
    buffers = {b["name"]: b for b in l["buffers"]}
    if set(buffers) != set(expected_buffers) or any(buffers[k]["shape"] != shape for k, shape in expected_buffers.items()):
        raise ValueError("candidate replaced physical allocation with dependency token")
    storage_dtype = "fp16" if f["dtype"] == "float16" else "bf16"
    if any(buffers[k]["dtype"] != (storage_dtype if k in ("held", "staged", "thread0_output") else "fp32") for k in expected_buffers):
        raise ValueError("candidate register/shared dtype changed")
    if f["staged"] and not any(g["kind"] == "alias" and set(g["members"]) == {"staged", "warp_prod"} for g in l["storage_groups"]):
        raise ValueError("candidate lost native shared lifetime alias")
    return {"status": "PASS", "method": "source/target LLVM evidence to candidate work/dependency/traffic/loop audit; does not call build",
            "source_evidence": f["source_files"], "work": aggregate,
            "cta_barriers": sum(expected_sync.values()), "shuffle_rounds": f["shuffle_rounds"],
            "shuffle_issue_count": aggregate["shuffle"], "global_output_elements_per_cta": 1,
            "scope": "logical compiled dataflow and normalized work; physical cost proxies remain unverified"}


def cpu_program_check(base, program_or_snapshot, seed=20261031):
    """Execute candidate Program's declared active views on a CPU one-row domain.

    TS ScalarWorkSpec is a cost contract rather than a numeric interpreter.
    This deliberately bounded interpreter executes the adapter's explicit view
    mappings and data dependencies, after the independent evidence audit, not
    a claim that arbitrary TS Programs have numeric execution semantics.
    """
    import numpy as np
    from ml_dtypes import bfloat16
    from tilesight import program_to_snapshot
    audit = audit_program(base, program_or_snapshot)
    f = extract(Path(base))
    s = program_or_snapshot if isinstance(program_or_snapshot, dict) else program_to_snapshot(program_or_snapshot)
    l = s["launches"][0]
    rng = np.random.default_rng(seed)
    storage = np.float16 if f["dtype"] == "float16" else bfloat16
    values = (1 + rng.choice([-1, 1], size=f["n"]) / 128).astype(storage)
    b = {spec["name"]: np.zeros(spec["shape"], dtype=storage if spec["dtype"] in ("fp16", "bf16") else np.float32)
         for spec in l["buffers"]}
    outputs = []
    counters = {}

    def run(op):
        typ = op["type"]
        if typ == "Sequence":
            for child in op["children"]:
                run(child)
            return
        if typ == "Loop":
            for iteration in range(op["trip_count"]):
                counters[op["loop_id"]] = iteration
                run(op["body"])
            return
        if typ == "Sync":
            return
        name = op["op_id"]
        reads, writes = op["reads"], op["writes"]
        if typ in ("Load", "Store"):
            if name in ("first_tile_load", "next_tile_load", "global_to_staged"):
                tile = 0 if name == "first_tile_load" else 1 if name == "next_tile_load" else counters["serial_input_tiles"]
                b[writes[0]][...] = values[tile * 2048:(tile + 1) * 2048].reshape(b[writes[0]].shape)
            elif name == "staged_to_held":
                b[writes[0]][...] = b[reads[0]].reshape(b[writes[0]].shape)
            elif name == "lane_leaders_to_shared":
                b[writes[0]][...] = b[reads[0]][::32, 0]
            elif name == "thread0_load_first_partial":
                b[writes[0]][...] = b[reads[0]][0]
            elif name == "thread0_load_next_partial":
                b[writes[0]][...] = b[reads[0]][counters["serial_thread0_fold"] + 1]
            elif name == "thread0_final_shared_store":
                b[writes[0]][0] = b[reads[0]][0]
            elif name == "thread0_output_store":
                outputs.append(b[reads[0]][0])
            else:
                raise AssertionError("unhandled candidate movement")
            return
        work = op["spec"]["operations"][0]
        operation = work["op_class"]
        evidence = json.loads(op["spec"]["attrs"]["execution_evidence_json"])
        if operation == "assign":
            if not reads:
                b[writes[0]][...] = np.float32(evidence["initial_value"])
            else:
                b[writes[0]][:, 0] = b[reads[0]][:, 0]
        elif operation == "convert":
            b[writes[0]][...] = b[reads[0]].astype(b[writes[0]].dtype)
        elif operation == "shuffle":
            b[writes[0]][:, 0] = b[reads[0]][np.arange(f["threads"]) ^ evidence["xor_mask"], 0]
        elif operation == "mul":
            if name == "fold_private_slot":
                b[writes[0]][:, 0] = np.float32(b[reads[0]][:, 0] * b[reads[1]][:, counters["serial_private_fold"] + 1])
            elif name.startswith("shuffle_multiply_"):
                active = slice(None) if not name.endswith("_4") else slice(None, None, 32)
                b[writes[0]][active, 0] = np.float32(b[reads[0]][active, 0] * b[reads[1]][active, 0])
            else:
                b[writes[0]][...] = np.float32(b[reads[0]] * b[reads[1]])
        else:
            raise AssertionError("unhandled candidate compute")
    run(l["body"])
    source = cpu_check(f, seed=seed)
    expected = np.asarray(source["float32_graph_result"], dtype=np.float32).astype(storage)
    if len(outputs) != 1 or np.asarray(outputs[0], dtype=storage).view(np.uint16) != expected.view(np.uint16):
        raise AssertionError("candidate Program dataflow and source-graph output bits differ")
    return {"status": "PASS", "program_numeric_scope": "one full synthetic row, declared logical views and ordered FP32 graph; not GPU/ISA bitwise proof",
            "program_output_raw16": int(np.asarray(outputs[0], dtype=storage).view(np.uint16)),
            "source_graph": source, "independent_program_audit": audit}
