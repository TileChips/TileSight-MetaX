"""Compiled serial scans, version 2; evidence extraction never executes TIR.

The source has a 128-element logical row per tile.  The actual target LLVM
executes the whole FP32 prefix in every thread and only guards output packing.
Counts below are LLVM scalar instances, not final ISA instructions/transactions.
No analysis, target timings, pickle, GPU or compiler is used by this module.
"""
from __future__ import annotations

import ast
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

VERSION = "compiled-serial-scan-v2.1"


def _need(ok, message):
    if not ok:
        raise ValueError("scan evidence: " + message)


def _callname(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return _callname(node.value) + "." + node.attr
    return ""


def _literal(node):
    return ast.literal_eval(node)


def _assignment_name(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Subscript):
        return _assignment_name(node.value)
    return None


def _lines_at(text, predicate):
    return [i for i, line in enumerate(text.splitlines(), 1) if predicate(line)]


def _read(base, rel):
    p = base / rel
    data = p.read_bytes()
    return data.decode(), {"file": rel, "sha256": hashlib.sha256(data).hexdigest(),
                           "bytes": len(data), "lines": len(data.splitlines())}


def _site(source, start, end=None, method="static parse", detail=None):
    value = {"file": source["file"], "sha256": source["sha256"],
             "line": start, "end_line": end or start, "method": method}
    if detail is not None:
        value["detail"] = detail
    return value


def _target_ir(text):
    lines = text.splitlines()
    starts = [i for i, l in enumerate(lines) if l.startswith("define ") and "@main_kernel(" in l]
    _need(len(starts) == 1, "expected exactly one actual main_kernel definition")
    start = starts[0]
    end = next((i for i in range(start + 1, len(lines)) if lines[i] == "}"), None)
    _need(end is not None, "unterminated target kernel")
    return [(i + 1, lines[i]) for i in range(start, end + 1)]


def extract(base: Path) -> dict:
    base = Path(base)
    source_paths = {
        "tir": "source/evidence/compilation/jit_00/tir.py",
        "cxx": "source/evidence/compilation/compile_00/compile_input.maca",
        "ir": "source/ir/compile_00/kernel.ll",
        "actual": "source/evidence/actual_configuration.json",
        "inputs": "source/evidence/inputs.json",
        "invocation": "source/evidence/invocation.json",
        "host": "source/evidence/compilation/jit_00/generated_host.cpp",
    }
    texts, sources = {}, {}
    for label, path in source_paths.items():
        texts[label], sources[label] = _read(base, path)
    identity_path = "admission_review.json" if (base / "admission_review.json").is_file() else "source/case_identity.json"
    identity_text, sources["identity"] = _read(base, identity_path)
    case = json.loads(identity_text)["case"]
    actual = json.loads(texts["actual"])
    inputs = json.loads(texts["inputs"])
    invocation = json.loads(texts["invocation"])
    tree = ast.parse(texts["tir"])
    funcs = [x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name == "main"]
    _need(len(funcs) == 1, "one TIR main is required")
    fn = funcs[0]
    buffers, loops, stores = {}, [], []
    for node in ast.walk(fn):
        if isinstance(node, ast.Assign):
            target = _assignment_name(node.targets[0])
            if isinstance(node.value, ast.Call):
                kind = _callname(node.value.func)
                if kind in ("T.match_buffer", "T.sblock_alloc_buffer"):
                    args = node.value.args
                    shape = list(_literal(args[1 if kind == "T.match_buffer" else 0]))
                    dtype_pos = 2 if kind == "T.match_buffer" else 1
                    dtype = _literal(args[dtype_pos]) if len(args) > dtype_pos else "float32"
                    scope = next((_literal(k.value) for k in node.value.keywords if k.arg == "scope"), "global")
                    handle = _callname(args[0]) if kind == "T.match_buffer" else None
                    buffers[target] = {"shape": shape, "dtype": dtype, "scope": scope,
                                       "handle": handle, "line": node.lineno}
            if isinstance(node.targets[0], ast.Subscript):
                stores.append(node)
        if isinstance(node, ast.For):
            it = node.iter
            _need(isinstance(it, ast.Call), "unrecognized TIR loop iterator")
            kind = _callname(it.func)
            stop = _literal(it.args[0])
            loops.append({"variable": _callname(node.target), "kind": kind,
                          "trips": stop, "line": node.lineno, "end_line": node.end_lineno})
    _need(set(buffers) == {"x", "y", "shared_in", "shared_out", "tile_f32", "out_f32", "acc"},
          "unexpected TIR buffers")
    shape, storage_dtype = buffers["x"]["shape"], buffers["x"]["dtype"]
    _need(len(shape) == 2 and buffers["y"]["shape"] == shape and buffers["y"]["dtype"] == storage_dtype,
          "scan input/output shape/dtype mismatch")
    _need(storage_dtype in ("float16", "bfloat16"), "unhandled storage dtype")
    _need(buffers["x"]["handle"] == "x_handle" and buffers["y"]["handle"] == "y_handle",
          "TIR handle binding changed")
    _need([a.arg for a in fn.args.args] == ["x_handle", "y_handle"], "host/TIR parameter order changed")
    input_x = [t for t in inputs["tensors"] if t["name"] == "x"]
    _need(len(input_x) == 1 and input_x[0]["shape"] == shape and input_x[0]["dtype"] == storage_dtype,
          "public frozen input binding mismatch")
    native_grid = {"bx": 1, "by": 1, "bz": 1}
    native_threads = 1
    for node in ast.walk(fn):
        if isinstance(node, ast.For) and isinstance(node.iter, ast.Call) and _callname(node.iter.func) == "T.thread_binding":
            tag = next(_literal(k.value) for k in node.iter.keywords if k.arg == "thread")
            n = _literal(node.iter.args[0])
            if tag.startswith("blockIdx."):
                native_grid["b" + tag[-1]] = n
            elif tag.startswith("threadIdx."):
                native_threads *= n
    prefix_stores = [s for s in stores if _assignment_name(s.targets[0]) == "acc" and isinstance(s.value, ast.BinOp)]
    _need(len(prefix_stores) == 1, "one in-place FP32 carry operation required")
    accum = prefix_stores[0]
    _need(isinstance(accum.value.left, ast.Subscript) and _assignment_name(accum.value.left) == "acc"
          and isinstance(accum.value.right, ast.Subscript) and _assignment_name(accum.value.right) == "tile_f32",
          "prefix input/carry dependency changed")
    _need(isinstance(accum.value.op, (ast.Add, ast.Mult)), "unsupported actual prefix operation")
    for target, from_buffer, to_dtype in (("tile_f32", "shared_in", "float32"), ("shared_out", "out_f32", storage_dtype)):
        cs = [n for n in stores if _assignment_name(n.targets[0]) == target]
        _need(len(cs) == 1 and isinstance(cs[0].value, ast.Call)
              and _callname(cs[0].value.func) == "T.Cast" and _literal(cs[0].value.args[0]) == to_dtype
              and _assignment_name(cs[0].value.args[1]) == from_buffer,
              "TIR conversion dtype or data dependency changed for " + target)
    prefix_outputs = [n for n in stores if _assignment_name(n.targets[0]) == "out_f32"]
    _need(len(prefix_outputs) == 1 and _assignment_name(prefix_outputs[0].value) == "acc",
          "TIR output prefix value dependency changed")
    op = "add" if isinstance(accum.value.op, ast.Add) else "mul"
    public_x = "tensor " + str(tuple(shape)) + " torch." + storage_dtype
    _need(invocation.get("forward_arguments", {}).get("x") == public_x
          and invocation.get("constructor", {}).get("dim") == -1,
          "public invocation tensor shape/dtype or scan dimension mismatch")
    prefix_loop = [l for l in loops if l["kind"] == "range" and l["variable"] == "j"
                   and l["line"] < accum.lineno <= l["end_line"]]
    tile_loop = [l for l in loops if l["kind"] == "range" and l["variable"] == "tile_idx"]
    _need(len(prefix_loop) == len(tile_loop) == 1, "native serial tile/prefix domain missing")
    tile, tiles = prefix_loop[0]["trips"], tile_loop[0]["trips"]
    _need(shape[1] == tile * tiles, "tail/domain mismatch requires a new adapter")
    _need(tile == native_threads, "one global element per lane mapping changed")
    _need(buffers["shared_in"]["shape"] == buffers["shared_out"]["shape"]
          and buffers["shared_in"]["dtype"] == buffers["shared_out"]["dtype"] == storage_dtype,
          "SMEM shape/dtype mismatch")
    _need(buffers["tile_f32"]["shape"] == buffers["out_f32"]["shape"] == [1, tile]
          and buffers["acc"]["shape"] == [1]
          and all(buffers[n]["dtype"] == "float32" for n in ("tile_f32", "out_f32", "acc")), "private allocation mapping/precision changed")
    resource = actual["resources"]
    grid = {"b" + d: resource["grid_" + d] for d in "xyz"}
    threads = resource["block_x"] * resource["block_y"] * resource["block_z"]
    _need(grid == native_grid and threads == native_threads == actual["threads"], "actual vs TIR launch mismatch")
    host = texts["host"]
    for idx, public in enumerate(("x", "y")):
        _need(f"{public}_handle_type_index = (((TVMFFIAny*)args)[{idx}].type_index)" in host,
              "host argument order changed for " + public)
        _need(f"(((TVMFFIAny*)stack_ffi_any)[{idx}].v_ptr) = {public};" in host,
              "host packed kernel pointer order changed for " + public)
        _need(f"void* {public} = (((DLTensor*){public}_handle)[0].data);" in host,
              "host DLTensor handle/data binding changed for " + public)
        for axis, extent in enumerate(shape):
            _need(f"((int64_t*)main_{public}_shape)[{axis}]) == {extent}" in host,
                  "host tensor shape constraint changed")
    cxx = texts["cxx"]
    launch = re.findall(r"__launch_bounds__\((\d+),\s*(\d+)\)\s+main_kernel", cxx)
    _need(len(launch) == 1 and int(launch[0][0]) == threads, "CXX launch mismatch")
    cxx_tiles = re.findall(r"for \(int tile_idx = 0; tile_idx < (\d+); \+\+tile_idx\)", cxx)
    cxx_steps = re.findall(r"for \(int j = 0; j < (\d+); \+\+j\)", cxx)
    _need(cxx_tiles == [str(tiles)] and cxx_steps == [str(tile)], "CXX serial loops mismatch")
    _need(re.search(r"acc\[0\] = \(acc\[0\] " + re.escape("+" if op == "add" else "*") + r" tile_f32\[j\]\);", cxx),
          "CXX prefix operation mismatch")
    init_match = re.search(r"acc\[0\] = (0x[0-9a-f]+p[+-]\d+f)", cxx)
    _need(init_match is not None, "missing CXX carry initialization")
    initial = float.fromhex(init_match[1][:-1])
    _need(initial == (0.0 if op == "add" else 1.0), "scan identity constant changed")
    tir_initializers = [n for n in stores if _assignment_name(n.targets[0]) == "acc" and isinstance(n.value, ast.Call)]
    _need(len(tir_initializers) == 1 and _callname(tir_initializers[0].value.func) == "T.float32"
          and _literal(tir_initializers[0].value.args[0]) == initial, "TIR identity constant/precision disagrees with CXX")
    ctype = "half_t" if storage_dtype == "float16" else "bfloat16_t"
    _need(f"const {ctype}* __restrict__ x, {ctype}* __restrict__ y" in cxx, "CXX signature dtype/binding mismatch")
    _need(re.search(r"if \(\(\(int\)threadIdx.x\) == 0\)", cxx), "output active-thread guard changed")
    cxx_barriers = _lines_at(cxx, lambda l: "__syncthreads();" in l)
    _need(len(cxx_barriers) == 2, "expected two CTA barriers per tile")
    groups = re.findall(r"for \(int (?:i|i_1) = 0; (?:i|i_1) < (\d+);", cxx)
    _need(len(groups) == 2 and groups[0] == groups[1], "input/output vector phases differ")
    vector_groups = int(groups[0])
    vector_elems = int(re.search(r"shared_in_local_cast\[(\d+)\]", cxx)[1])
    _need(vector_groups * vector_elems == tile, "copy vector groups fail full tile coverage")
    output_vector = re.search(r"out_f32 \+ \(\(i_1 \* (\d+)\) \+ \(vec_1 \* (\d+)\)\)", cxx)
    _need(output_vector is not None, "CXX output private vector index expression changed")
    output_group_stride, output_half_stride = map(int, output_vector.groups())
    _need(output_group_stride == vector_elems and output_half_stride * 2 == vector_elems,
          "CXX output vector index no longer covers each prefix once")
    cxx_local = {n: int(s) for n, s in re.findall(r"float (acc|tile_f32|out_f32)\[(\d+)\];", cxx)}
    _need(cxx_local == {"acc": 1, "tile_f32": tile, "out_f32": tile}, "CXX private arrays mismatch")
    shared_elems = buffers["shared_in"]["shape"][1]
    offsets = [int(n) for n in re.findall(r"buf_dyn_shmem \+ (\d+)\)", cxx)]
    _need(offsets == [0, shared_elems * 2] and resource["dynamic_shared_memory_bytes"] == shared_elems * 4,
          "physical shared offsets/resource mismatch")
    body = _target_ir(texts["ir"])
    math_op = "fadd" if op == "add" else "fmul"
    math = []
    ssa_defs = {}
    for line_no, line in body:
        definition = re.match(r"\s*(%[-a-zA-Z0-9_.$]+) = (.*)", line)
        if definition:
            ssa_defs[definition[1]] = {"line": line_no, "text": line.strip(),
                                       "dependencies": re.findall(r"%[-a-zA-Z0-9_.$]+", definition[2])}
        m = re.match(r"\s*(%[-a-zA-Z0-9_.$]+) = (fadd|fmul) contract float (%[-a-zA-Z0-9_.$]+), (%[-a-zA-Z0-9_.$]+)", line)
        if m:
            _need(m[2] == math_op, "unexpected floating operation inside target path")
            math.append({"ssa": m[1], "op": m[2], "left": m[3], "right": m[4], "line": line_no})
    _need(len(math) == tile, "target prefix scalar chain extent mismatch")
    global_inputs = [(n, l) for n, l in body if re.search(r"= load i16, ptr addrspace\(4\)", l)]
    global_outputs = [(n, l) for n, l in body if re.search(r"store i16 .*ptr addrspace\(1\)", l)]
    _need(len(global_inputs) == len(global_outputs) == 1, "target global per-lane read/write mapping changed")
    in_pointer = re.search(r"ptr addrspace\(4\) (%[-a-zA-Z0-9_.$]+)", global_inputs[0][1])[1]
    out_pointer = re.search(r"ptr addrspace\(1\) (%[-a-zA-Z0-9_.$]+)", global_outputs[0][1])[1]
    _need(in_pointer in ssa_defs and "%x.coerce" in ssa_defs[in_pointer]["dependencies"]
          and out_pointer in ssa_defs and "%y.coerce" in ssa_defs[out_pointer]["dependencies"],
          "target global input/output parameter SSA binding changed")
    _need(all(math[i]["left"] == math[i - 1]["ssa"] for i in range(1, tile)), "target prefix is not a carry dependency chain")
    phi = ssa_defs.get(math[0]["left"])
    _need(phi is not None and "phi float" in phi["text"] and math[-1]["ssa"] in phi["dependencies"],
          "cross-tile FP32 carry phi mismatch")
    ir_initial = re.search(r"phi float \[ ([^,]+),", phi["text"])
    _need(ir_initial is not None and float(ir_initial[1]) == initial, "LLVM carry constant mismatch")
    guard = [(n, l) for n, l in body if re.search(r"br i1 %cmp\d+, label %for.body61", l)]
    _need(len(guard) == 1 and guard[0][0] > math[-1]["line"], "actual prefix thread-active domain changed")
    guard_cond = re.search(r"br i1 (%[-a-zA-Z0-9_.$]+)", guard[0][1])[1]
    _need("icmp eq i32" in ssa_defs[guard_cond]["text"] and re.search(r", 0(?:,|$)", ssa_defs[guard_cond]["text"]),
          "output guard is not threadIdx.x==0")
    thread_dep = ssa_defs[guard_cond]["dependencies"][0]
    _need("@llvm.mxc.thread.id.x()" in ssa_defs[thread_dep]["text"], "guard thread source mismatch")
    _need(not any("br i1" in l for n, l in body if n < guard[0][0]), "unexpected pre-prefix conditional branch")
    barriers = [(n, l) for n, l in body if "@llvm.mxc.barrier()" in l]
    _need(len(barriers) == 2 and barriers[0][0] < math[0]["line"] < guard[0][0] < barriers[1][0],
          "LLVM barriers no longer bracket tile prefix/packing")
    loads = [(n, l) for n, l in body if n < math[0]["line"] and re.search(r"= load i64, ptr addrspace\(3\)", l)]
    _need(len(loads) * 4 == tile, "LLVM per-thread shared input vector width mismatch")
    input_ssa = [x["right"] for x in math]
    if storage_dtype == "float16":
        _need(all("@llvm.convert.from.fp16.f32(" in ssa_defs[x]["text"] for x in input_ssa), "FP16 input conversion path changed")
    else:
        _need(all("bitcast i32" in ssa_defs[x]["text"] and "to float" in ssa_defs[x]["text"] for x in input_ssa),
              "BF16 exact input bit expansion changed")
    reached = set()
    def reach(ssa):
        if ssa in reached or ssa not in ssa_defs:
            return
        reached.add(ssa)
        for dep in ssa_defs[ssa]["dependencies"]:
            reach(dep)
    for ssa in input_ssa:
        reach(ssa)
    _need(all(re.match(r"\s*(%[-a-zA-Z0-9_.$]+)", l)[1] in reached for _, l in loads),
          "prefix inputs are not covered by actual shared-load SSA dependencies")
    out_lines = [(n, l) for n, l in body if guard[0][0] < n < barriers[1][0]]
    out_ops = Counter()
    residual_pack = []
    for n, l in out_lines:
        m = re.match(r"\s*(%[-a-zA-Z0-9_.$]+) = (\w+) (.*)", l)
        if m:
            out_ops[m[2]] += 1
            # The normalized BF16 cast macro includes NaN canonicalization and
            # RNE integer helper arithmetic; widening/packing its result is separate.
            if m[2] in ("zext", "shl", "or") and (m[1].startswith("%__2.sroa") or
                   (storage_dtype == "bfloat16" and m[1].startswith("%conv") and m[2] == "zext")):
                residual_pack.append({"line": n, "ssa": m[1], "op": m[2], "text": l.strip()})
    csr = [(n, l) for n, l in out_lines if "@llvm.mxc.gethwreg(" in l or "@llvm.mxc.sethwreg(" in l]
    if storage_dtype == "float16":
        output_converts = [(n, l) for n, l in out_lines if "= fptrunc float" in l]
        _need(len(output_converts) == tile and len(csr) == 3 * tile, "FP16 output fptrunc/rounding CSR counts changed")
        _need(all(any(re.search(r"fptrunc float " + re.escape(m["ssa"]) + r" to half", l) for _, l in output_converts) for m in math),
              "FP16 output conversion does not cover actual prefix values")
        csr_registers = []
        for lane in range(tile):
            get, enter, restore = csr[lane * 3:lane * 3 + 3]
            get_m = re.search(r"(%[-a-zA-Z0-9_.$]+) = .*@llvm.mxc.gethwreg\(i32 (\d+)\)", get[1])
            enter_m = re.search(r"@llvm.mxc.sethwreg\(i32 (\d+), i32 0\)", enter[1])
            restore_m = re.search(r"@llvm.mxc.sethwreg\(i32 (\d+), i32 (%[-a-zA-Z0-9_.$]+)\)", restore[1])
            _need(get_m is not None and enter_m is not None and restore_m is not None
                  and get_m[2] == enter_m[1] == restore_m[1] and restore_m[2] == get_m[1]
                  and get[0] < enter[0] < output_converts[lane][0] < restore[0],
                  "FP16 output CSR save/enter/convert/restore SSA dependency changed")
            csr_registers.append(int(get_m[2]))
        _need(len(set(csr_registers)) == 1, "FP16 output rounding CSR register is not consistent")
    else:
        output_converts = [(n, l) for n, l in out_lines if "= fcmp contract uno float" in l]
        _need(len(output_converts) == tile and not csr, "BF16 RNE/NaN helper macro changed")
        _need(all(any(re.search(r"uno float " + re.escape(m["ssa"]) + r",", l) for _, l in output_converts) for m in math),
              "BF16 output helper does not cover actual prefix values")
    output_stores = [(n, l) for n, l in out_lines if re.search(r"store i64 .*ptr addrspace\(3\)", l)]
    _need(len(output_stores) == len(loads), "packed output shared stores do not cover tile")
    exit_checks = [(n, l) for n, l in body if re.search(r"icmp eq i64 %indvars.iv.next, " + str(tiles) + r",", l)]
    _need(len(exit_checks) == 1, "LLVM outer loop trip mismatch")
    per_half_pack = len(residual_pack) // len(output_stores)
    _need(per_half_pack * len(output_stores) == len(residual_pack), "output residual packing does not tile target i64 stores")
    packing_pattern = [p["op"] for p in residual_pack[:per_half_pack]]
    _need(all(p["op"] == packing_pattern[i % per_half_pack] for i, p in enumerate(residual_pack)),
          "LLVM residual output packing repeated primitive pattern changed")
    dtype = {"float16": "fp16", "bfloat16": "bf16"}[storage_dtype]
    evidence = {
        "bindings": [_site(sources["tir"], buffers[x]["line"], detail=buffers[x]) for x in ("x", "y")],
        "host_binding": [_site(sources["host"], n, detail=l.strip()) for n, l in enumerate(host.splitlines(), 1)
                         if "_handle_type_index =" in l or "].v_ptr) = x;" in l or "].v_ptr) = y;" in l
                         or "void* x =" in l or "void* y =" in l],
        "serial_tile": _site(sources["tir"], tile_loop[0]["line"], tile_loop[0]["end_line"]),
        "prefix_expression": _site(sources["tir"], accum.lineno, accum.end_lineno, detail=ast.unparse(accum)),
        "cxx_prefix": [_site(sources["cxx"], n) for n in _lines_at(cxx, lambda l: "acc[0] = (acc[0]" in l)],
        "barriers": [_site(sources["cxx"], n) for n in cxx_barriers] + [_site(sources["ir"], n) for n, _ in barriers],
        "llvm_chain": [_site(sources["ir"], m["line"], detail=m) for m in math],
        "llvm_carry": _site(sources["ir"], phi["line"], detail=phi["text"]),
        "llvm_active_guard": _site(sources["ir"], ssa_defs[guard_cond]["line"], guard[0][0], detail="Only output packing is threadIdx.x==0; prefix before branch executes all CTA threads."),
        "input_vector_loads": [_site(sources["ir"], n, detail=l.strip()) for n, l in loads],
        "input_converts": [_site(sources["ir"], ssa_defs[x]["line"], detail=ssa_defs[x]) for x in input_ssa],
        "output_converts": [_site(sources["ir"], n, detail=l.strip()) for n, l in output_converts],
        "output_csr": [_site(sources["ir"], n, detail=l.strip()) for n, l in csr],
        "output_residual_packing": [_site(sources["ir"], p["line"], detail=p) for p in residual_pack],
    }
    work = {
        "scope": "per CTA; multiplied only by actual outer loops, never by TIR thread_binding plus Parallel twice",
        "native_barriers": 2 * tiles,
        "fp32_prefix_scalar_instances": tiles * tile * threads,
        "fp32_prefix_dependent_steps": tiles * tile,
        "input_normalized_converts": tiles * tile * threads,
        "output_normalized_converts": tiles * tile,
        "global_read_bytes": tiles * tile * 2,
        "global_write_bytes": tiles * tile * 2,
        "smem_input_write_issued_bytes": tiles * tile * 2,
        "smem_input_read_issued_bytes": tiles * tile * threads * 2,
        "smem_output_write_issued_bytes": tiles * tile * 2,
        "smem_output_read_issued_bytes": tiles * tile * 2,
        "output_rounding_csr_instances": tiles * len(csr),
        "output_residual_packing_issue_instances": tiles * len(residual_pack),
        "input_copy_i64_per_thread_per_tile": len(loads),
        "output_copy_i64_per_tile": len(output_stores),
        "semantic_flops": tiles * tile * threads,
        "llvm_not_final_isa": True,
    }
    return {"version": VERSION, "case": case, "family": "scan", "op": op, "dtype": dtype,
            "storage_dtype": storage_dtype, "shape": shape, "dimensions": {"rows": shape[0], "columns": shape[1]},
            "threads": threads, "grid": grid, "tile": tile, "tiles": tiles, "prefix_steps": tile,
            "initial": initial, "shared_shape": buffers["shared_in"]["shape"],
            "vector_groups": vector_groups, "vector_elements": vector_elems,
            "output_private_index": {"group_stride": output_group_stride, "half_stride": output_half_stride,
                                     "source": _site(sources["cxx"], cxx[:output_vector.start()].count("\n") + 1,
                                                     detail=output_vector[0]), "private_thread": 0},
            "rounding_csr_register": csr_registers[0] if csr else None,
            "resources": resource, "buffers": buffers, "tir_loop_domains": loops,
            "input_binding": {"public": "x", "TIR_handle": "x_handle", "CXX_parameter": "x", "LLVM_parameter": "%x.coerce"},
            "output_binding": {"TIR_handle": "y_handle", "CXX_parameter": "y", "LLVM_parameter": "%y.coerce"},
            "sources": sources, "evidence": evidence, "work_audit": work,
            "target_ir": {"function": "main_kernel", "start_line": body[0][0], "end_line": body[-1][0],
                          "math_chain": math, "carry_phi": phi, "output_thread_guard": guard[0][0],
                          "input_i64_loads": len(loads), "output_i64_stores": len(output_stores),
                          "output_op_counts": dict(out_ops), "output_csr_count": len(csr),
                          "residual_packing_count": len(residual_pack),
                          "residual_packing_op_counts": dict(Counter(p["op"] for p in residual_pack)),
                          "residual_packing_pattern": packing_pattern},
            "tail": {"partial_tile": False, "proof": "columns == tiles*tile; grid_x == rows; one global element per lane"}}


def build(base: Path):
    from .common import Emitter
    f = extract(base)
    e = Emitter(f, f["case"])
    th, tile = f["threads"], f["tile"]
    storage = f["dtype"]
    x = e.global_("x", f["shape"], storage)
    y = e.global_("y", f["shape"], storage)
    si = e.shared("shared_in", f["shared_shape"], storage)
    so = e.shared("shared_out", f["shared_shape"], storage)
    gl = e.reg("lane_global_input", (th, 1), storage)
    gy = e.reg("lane_global_output", (th, 1), storage)
    inp = e.reg("shared_in_local_cast", (th, f["vector_elements"]), storage)
    fp = e.reg("tile_f32", (th, tile), "fp32")
    out = e.reg("out_f32", (th, tile), "fp32")
    acc = e.reg("acc", (th, 1), "fp32")
    packed = e.reg("shared_out_local_cast", (1, f["vector_elements"]), storage)
    csr_saved = e.reg("rounding_csr_saved", (1, 1), "int32") if f["target_ir"]["output_csr_count"] else None
    ev = f["evidence"]
    e.compute("carry_init", [("identity", "fp32", th)], writes=[acc], category="control", logical_shape=(th, 1),
              metadata={"constant": f["initial"], "source": ev["llvm_carry"],
                        "cost_boundary": "one fixed issue proxy for constant materialization, not a measured ISA instruction"})
    with e.loop("native_tile_loop", f["tiles"]):
        e.move("global_lane_load", x, gl, th * 2,
               metadata={"indices": "x[blockIdx.x, tile_idx*tile+threadIdx.x]", "active_threads": th,
                         "tail": f["tail"], "source": ev["serial_tile"]})
        e.move("shared_input_lane_store", gl, si, th * 2,
               metadata={"indices": "shared_in[0,threadIdx.x]", "source": ev["barriers"][0]})
        e.barrier("input_ready", metadata={"source": ev["barriers"][0], "scope": "CTA", "per_tile": 1})
        # CXX's uint4 copy is two i64 shared reads in the actual target LLVM.
        with e.loop("input_copy_groups", f["vector_groups"]):
            with e.loop("input_llvm_i64_halves", f["vector_elements"] // 4):
                e.move("input_shared_broadcast_i64", si, inp, th * 8,
                       metadata={"indices": "shared_in[0,i*8+half*4: i*8+half*4+4] replicated to every thread",
                                 "active_threads": th, "scalar_elements_per_thread": 4,
                                 "source": ev["input_vector_loads"],
                                 "traffic_boundary": "issued lane bytes; shared multicast/bank transactions not certified"})
                e.compute("input_to_fp32", [("convert", "fp32", th * 4)], reads=[inp], writes=[fp], category="convert", logical_shape=(th, 4),
                          metadata={"execution_conversion": storage + "->fp32", "source": ev["input_converts"],
                                    "operand_views": {"shared_in_local_cast": "[threadIdx.x,half*4+lane], lane in 0..3"},
                                    "result_index": "tile_f32[threadIdx.x,copy_group*8+half*4+lane]",
                                    "macro_coverage": "normalized convert covers exact BF16 bit expansion / FP16 convert helper; no extra helper ALU charge"})
        with e.loop("native_prefix_steps", f["prefix_steps"]):
            e.compute("prefix_carry", [(f["op"], "fp32", th)], reads=[acc, fp], writes=[acc, out], category="dependent_alu", logical_shape=(th, 1),
                      metadata={"source": ev["llvm_chain"], "source_expression": ev["prefix_expression"],
                                "active_threads": th, "serial_steps_per_tile": tile,
                                "operand_views": {"acc": "[threadIdx.x,0]", "tile_f32": "[threadIdx.x,j]"},
                                "result_index": "acc[threadIdx.x,0], out_f32[threadIdx.x,j]",
                                "dependencies": "acc_next[thread]=op(acc_previous[thread],tile_f32[thread,j]); out_f32[thread,j]=acc_next[thread]",
                                "cross_tile_carry": ev["llvm_carry"]})
        # This is a real single-thread output branch. Other threads already
        # performed the duplicated FP32 prefix; they wait at the second barrier.
        with e.loop("output_copy_groups", f["vector_groups"]):
            with e.loop("output_llvm_i64_halves", f["vector_elements"] // 4):
                with e.loop("output_scalar_lanes", 4):
                    if f["target_ir"]["output_csr_count"]:
                        e.compute("rounding_csr_get", [("gethwreg", "int32", 1)], writes=[csr_saved], category="packing", logical_shape=(1, 1),
                                  metadata={"active_threads": 1, "source": ev["output_csr"], "helper": "save MACA rounding CSR",
                                            "csr_register": f["rounding_csr_register"], "csr_role": "get_save"})
                        e.compute("rounding_csr_set_rne", [("sethwreg", "int32", 1)], reads=[csr_saved], category="packing", logical_shape=(1, 1),
                                  metadata={"active_threads": 1, "source": ev["output_csr"], "helper": "set MACA rounding mode to zero/RNE; constant0, control dependency on saved CSR",
                                            "csr_register": f["rounding_csr_register"], "csr_role": "enter_rne", "csr_value": 0})
                    e.compute("output_from_fp32", [("convert", "fp32", 1)], reads=[out], writes=[packed], category="convert", logical_shape=(1, 1),
                              metadata={"active_threads": 1, "thread_guard": ev["llvm_active_guard"], "source": ev["output_converts"],
                                        "execution_conversion": "fp32->" + storage,
                                        "operand_views": {"out_f32": "[0,copy_group*8+half*4+lane]"},
                                        "result_index": "shared_out_local_cast[0,half*4+lane]",
                                        "macro_coverage": "one normalized conversion; BF16 includes ordered RNE/NaN helper arithmetic, excludes residual widening/packing and FP16 CSR"})
                    if f["target_ir"]["output_csr_count"]:
                        e.compute("rounding_csr_restore", [("sethwreg", "int32", 1)], reads=[csr_saved], category="packing", logical_shape=(1, 1),
                                  metadata={"active_threads": 1, "source": ev["output_csr"], "helper": "restore saved rounding CSR",
                                            "csr_register": f["rounding_csr_register"], "csr_role": "restore_saved"})
                per_half = f["target_ir"]["residual_packing_count"] // f["vector_groups"] // 2
                _need(per_half * f["vector_groups"] * 2 == f["target_ir"]["residual_packing_count"], "uneven output pack groups")
                # Keep each representation helper instruction as a separate
                # dependency step, rather than a bulk count with a single floor.
                for stage in range(per_half):
                    corresponding = ev["output_residual_packing"][stage::per_half]
                    pack_op = corresponding[0]["detail"]["op"]
                    _need(all(p["detail"]["op"] == pack_op for p in corresponding), "output packing repeated pattern changed")
                    e.compute("output_pack_step_" + str(stage), [(pack_op, "int32", 1)], reads=[packed], writes=[packed], category="packing", logical_shape=(1, 1),
                              metadata={"active_threads": 1, "source": corresponding,
                                        "operand_views": {"shared_out_local_cast": "[0,half*4:half*4+4] raw storage bits"},
                                        "result_index": "same real local packed representation, one LLVM widening/shift/or stage",
                                        "dependent_stage": stage, "stages_per_i64_group": per_half,
                                        "cost_boundary": "separate LLVM zext/shl/or scalar issue-equivalent stage; not final ISA width; no normalized conversion overlap"})
            e.move("shared_output_vector_store", packed, so, f["vector_elements"] * 2,
                   metadata={"indices": "shared_out[0,i_1*8:i_1*8+8]", "active_threads": 1,
                             "thread_guard": ev["llvm_active_guard"], "i64_stores_per_group": 2})
        e.barrier("output_ready", metadata={"source": ev["barriers"][1], "scope": "CTA", "per_tile": 1})
        e.move("shared_output_lane_load", so, gy, th * 2,
               metadata={"indices": "shared_out[0,threadIdx.x]", "active_threads": th})
        e.move("global_lane_store", gy, y, th * 2,
               metadata={"indices": "y[blockIdx.x,tile_idx*tile+threadIdx.x]", "active_threads": th})
    program = e.program()
    limitations = [
        "LLVM scalar instances / representation do not certify final ISA instruction fusion, hardware width or physical transactions.",
        "Shared broadcasts use lane-issued bytes with real shared identity; multicast/bank efficiency is not measured.",
        "Dependent ALU and packing use fixed positive official issue-cycle floors, not measured instruction completion latencies.",
        "The normalized convert macro covers dtype helper math; residual bit packing and FP16 rounding CSR use separate issue proxies.",
        "Private arrays and recorded registers_per_thread are retained; they do not establish spills or actual occupancy (auto1 fallback).",
        "CPU reference only proves finite bounded scan ordering, dtype boundaries and cross-tile carry; not device intrinsic bit equivalence.",
    ]
    return program, {"facts": f, "node_mapping": e.mapping, "allocations": e.allocations, "normalization_records": e.normalization_records,
                     "work_audit": f["work_audit"], "limitations": limitations,
                     "adapter_version": VERSION, "formal_prediction_allowed": True,
                     "proof_scope": "compiled scalar structure, real loop/smem/barrier domains, fixed disclosed cost proxies"}


def bounded_cpu_check(facts, seed=271828, tiles=3):
    """Independent finite CPU check, avoiding absent original full input payloads.

    Uses raw dtype storage rounding before FP32 accumulation, and verifies a
    tiled carry implementation against a separate scalar recurrence.  The
    Program topology/aggregate counts are audited separately by the root tool.
    """
    import numpy as np
    import ml_dtypes
    tile = facts["tile"]
    n = min(tiles, facts["tiles"]) * tile
    rng = np.random.default_rng(seed)
    # Multiplication near one prevents a trivial all-underflow reference.
    raw = rng.uniform(-0.5, 0.5, n).astype(np.float32) if facts["op"] == "add" else rng.uniform(0.98, 1.02, n).astype(np.float32)
    dtype = np.float16 if facts["dtype"] == "fp16" else ml_dtypes.bfloat16
    data = raw.astype(dtype).astype(np.float32)
    tiled = np.empty(n, dtype=np.float32)
    carry = np.float32(facts["initial"])
    for t in range(n // tile):
        private = data[t * tile:(t + 1) * tile].copy()
        for j in range(tile):
            carry = np.float32(carry + private[j]) if facts["op"] == "add" else np.float32(carry * private[j])
            tiled[t * tile + j] = carry
    reference = np.empty(n, dtype=np.float32)
    carry = np.float32(facts["initial"])
    for j, value in enumerate(data):
        carry = np.add(carry, value, dtype=np.float32) if facts["op"] == "add" else np.multiply(carry, value, dtype=np.float32)
        reference[j] = carry
    _need(np.array_equal(tiled.view(np.uint32), reference.view(np.uint32)), "bounded FP32 carry reference disagreement")
    output = tiled.astype(dtype)
    expected = reference.astype(dtype)
    _need(np.array_equal(output.view(np.uint16), expected.view(np.uint16)), "bounded output dtype reference disagreement")
    return {"status": "PASS", "elements": n, "tiles": n // tile, "seed": seed,
            "FP32_state_bitwise": True, "storage_output_bitwise": True,
            "scope": "finite host arithmetic and storage rounding, not device intrinsic bit equivalence or original tensor execution"}


def audit_program(base: Path, program) -> dict:
    """Independent frozen-evidence -> candidate Program audit and bounded CPU.

    Deliberately never calls build/Emitter or reconstructs an expected snapshot.
    Expected native domains/types/counts come from AST/CXX/target-SSA extraction;
    actual operations, constants and dependencies come from the supplied Program.
    """
    import math
    import numpy as np
    import ml_dtypes
    from tilesight import program_to_snapshot
    f = extract(base)
    s = program if isinstance(program, dict) else program_to_snapshot(program)
    _need(len(s["launches"]) == 1, "Program launch count differs from compiled core")
    launch = s["launches"][0]
    _need(launch["threads"] == f["threads"], "Program active launch threads mismatch")
    _need({a["name"]: a["extent"] for a in launch["work_axes"]} == f["grid"], "Program grid/work axes mismatch")
    buffers = {b["name"]: b for b in launch["buffers"]}
    required = {
        "shared_in": ("smem", f["shared_shape"], f["dtype"]),
        "shared_out": ("smem", f["shared_shape"], f["dtype"]),
        "tile_f32": ("register", [f["threads"], f["tile"]], "fp32"),
        "out_f32": ("register", [f["threads"], f["tile"]], "fp32"),
        "acc": ("register", [f["threads"], 1], "fp32"),
        "shared_in_local_cast": ("register", [f["threads"], f["vector_elements"]], f["dtype"]),
        "shared_out_local_cast": ("register", [1, f["vector_elements"]], f["dtype"]),
    }
    for name, (storage, shape, dtype) in required.items():
        _need(name in buffers and (buffers[name]["storage"], buffers[name]["shape"], buffers[name]["dtype"]) == (storage, shape, dtype),
              "Program physical allocation changed for " + name)
    ops = []
    def walk(node, domains=()):
        if node["type"] == "Loop":
            _need(isinstance(node["trip_count"], int) and node["trip_count"] > 0, "invalid Program loop domain")
            _need(node.get("prologue") is None and node.get("epilogue") is None, "unexpected scan pipeline stage")
            walk(node["body"], domains + (node,))
        elif node["type"] == "Sequence":
            for child in node["children"]:
                walk(child, domains)
        else:
            ops.append((node, domains))
    walk(launch["body"])
    byid = {}
    for node, domains in ops:
        _need(node["op_id"] not in byid, "duplicate Program operation identity")
        byid[node["op_id"]] = (node, domains)
    def one(name, kind="Compute"):
        _need(name in byid and byid[name][0]["type"] == kind, "missing/wrong Program node " + name)
        return byid[name]
    def multiplier(domains):
        return math.prod(n["trip_count"] for n in domains)
    def work(node):
        return node["spec"]["operations"]
    def total(node, domains):
        return sum(w["count"] for w in work(node)) * multiplier(domains)
    def execution(node):
        return json.loads(node["spec"]["attrs"]["execution_evidence_json"])
    prefix, pd = one("prefix_carry")
    _need([d["trip_count"] for d in pd] == [f["tiles"], f["prefix_steps"]], "Program native tile/prefix loop domain mismatch")
    _need(prefix["reads"] == ["acc", "tile_f32"] and prefix["writes"] == ["acc", "out_f32"], "Program prefix data dependency changed")
    _need(len(work(prefix)) == 1 and work(prefix)[0]["op_class"] == f["op"]
          and work(prefix)[0]["dtype"] == "fp32" and work(prefix)[0]["count"] == f["threads"], "Program prefix actual operation/precision/active lane work mismatch")
    _need(execution(prefix)["active_threads"] == f["threads"], "Program prefix active lane metadata mismatch")
    _need(total(prefix, pd) == f["work_audit"]["fp32_prefix_scalar_instances"], "Program prefix dynamic work mismatch")
    init, idom = one("carry_init")
    init_value = execution(init).get("constant")
    _need(not idom and init_value == f["initial"] and init["writes"] == ["acc"], "Program carry identity/materialization changed")
    input_cast, icd = one("input_to_fp32")
    output_cast, ocd = one("output_from_fp32")
    _need([d["trip_count"] for d in icd] == [f["tiles"], f["vector_groups"], f["vector_elements"] // 4], "Program input conversion domains mismatch")
    _need([d["trip_count"] for d in ocd] == [f["tiles"], f["vector_groups"], f["vector_elements"] // 4, 4], "Program output conversion domains mismatch")
    _need(total(input_cast, icd) == f["work_audit"]["input_normalized_converts"]
          and total(output_cast, ocd) == f["work_audit"]["output_normalized_converts"], "Program normalized conversion count mismatch")
    for node, operand, result, from_dtype, to_dtype, expected_count in (
        (input_cast, "shared_in_local_cast", "tile_f32", f["dtype"], "fp32", f["threads"] * 4),
        (output_cast, "out_f32", "shared_out_local_cast", "fp32", f["dtype"], 1),
    ):
        spec = node["spec"]
        _need(len(work(node)) == 1 and work(node)[0]["op_class"] == "convert" and work(node)[0]["count"] == expected_count,
              "Program missing or wrong normalized cast work")
        _need(node["reads"] == [operand] and node["writes"] == [result]
              and spec["operands"][0]["storage_dtype"] == from_dtype and spec["result"]["storage_dtype"] == to_dtype,
              "Program cast data path/dtype changed")
    _need(execution(output_cast)["active_threads"] == 1, "Program output guard active lane changed")
    output_index = f["output_private_index"]
    lanes = f["tile"] // f["target_ir"]["input_i64_loads"]
    expected_views = {
        "input_to_fp32": ({"shared_in_local_cast": f"[threadIdx.x,half*{lanes}+lane], lane in 0..{lanes-1}"},
                          f"tile_f32[threadIdx.x,copy_group*{f['vector_elements']}+half*{lanes}+lane]", [f["threads"], lanes]),
        "prefix_carry": ({"acc": "[threadIdx.x,0]", "tile_f32": "[threadIdx.x,j]"},
                         "acc[threadIdx.x,0], out_f32[threadIdx.x,j]", [f["threads"], 1]),
        "output_from_fp32": ({"out_f32": f"[{output_index['private_thread']},copy_group*{output_index['group_stride']}+half*{output_index['half_stride']}+lane]"},
                             f"shared_out_local_cast[0,half*{output_index['half_stride']}+lane]", [1, 1]),
    }
    for name, (views, result, logical) in expected_views.items():
        node, _ = one(name)
        meta = execution(node)
        _need(meta.get("operand_views") == views and meta.get("result_index") == result,
              "Program exact native private-index view changed for " + name)
        _need(meta.get("result_view", {}).get("mapping") == result
              and meta["result_view"]["logical_shape"] == logical,
              "Program result view binding changed for " + name)
        for operand in node["spec"]["operands"]:
            imap = operand.get("index_map", {})
            _need(operand["shape"] == logical and list(imap.get("logical_active_shape", ())) == logical
                  and json.loads(imap.get("native_index_binding_json", "null")) == views,
                  "Program exact operand logical/index_map binding changed for " + name)
    # Unit/role audit is independent of lookup success: integer/packing work
    # carries no semantic FLOPs; CUDA issue-equivalent width is applied once.
    for node, _ in ops:
        if node["type"] == "Compute":
            for w in work(node):
                _need(w["engine"] == "cuda" and w["issue_equivalent_flops_per_op"] == 1
                      and w["attrs"]["issue_unit"] == "cuda_instruction"
                      and w["semantic_flops_per_op"] == (1 if node["op_id"] == "prefix_carry" else 0),
                      "Program scalar issue/semantic FLOP units changed for " + node["op_id"])

    barrier_ops = [(o, d) for o, d in ops if o["type"] == "Sync"]
    _need(len(barrier_ops) == 2 and sum(multiplier(d) for _, d in barrier_ops) == f["work_audit"]["native_barriers"],
          "Program barrier serial-depth/domain mismatch")
    _need(all(o.get("sync_kind") == "barrier" and [z["trip_count"] for z in d] == [f["tiles"]] for o, d in barrier_ops),
          "Program native CTA barrier scope/domain changed")
    ordered_ids = [o["op_id"] for o, _ in ops]
    _need(ordered_ids.index("shared_input_lane_store") < ordered_ids.index("input_ready") < ordered_ids.index("prefix_carry")
          < ordered_ids.index("shared_output_vector_store") < ordered_ids.index("output_ready") < ordered_ids.index("global_lane_store"),
          "Program barrier/store/prefix sequence mismatch")
    expected_moves = {
        ("x", "lane_global_input"): f["work_audit"]["global_read_bytes"],
        ("lane_global_input", "shared_in"): f["work_audit"]["smem_input_write_issued_bytes"],
        ("shared_in", "shared_in_local_cast"): f["work_audit"]["smem_input_read_issued_bytes"],
        ("shared_out_local_cast", "shared_out"): f["work_audit"]["smem_output_write_issued_bytes"],
        ("shared_out", "lane_global_output"): f["work_audit"]["smem_output_read_issued_bytes"],
        ("lane_global_output", "y"): f["work_audit"]["global_write_bytes"],
    }
    observed_moves = {}
    for o, ds in ops:
        if o["type"] in ("Load", "Store"):
            key = (o["metadata"]["physical_source"], o["metadata"]["physical_destination"])
            _need(key in expected_moves and key not in observed_moves, "Program memory physical endpoint changed/duplicated")
            observed_moves[key] = o["bytes"] * multiplier(ds)
            for endpoint, space in zip(key, (o["source"], o["destination"])):
                if endpoint in buffers:
                    _need(space == buffers[endpoint]["storage"], "Program movement endpoint storage mismatch")
                else:
                    _need(space == "global" and endpoint in ("x", "y"), "Program movement global identity changed")
    _need(observed_moves == expected_moves, "Program logical issued memory byte count mismatch")
    csr_count, pack_counts = 0, Counter()
    permitted = {"carry_init", "prefix_carry", "input_to_fp32", "output_from_fp32"}
    for o, ds in ops:
        if o["type"] != "Compute":
            continue
        if o["op_id"].startswith("rounding_csr_"):
            permitted.add(o["op_id"])
            _need(execution(o).get("active_threads") == 1, "Program CSR active lane mismatch")
            csr_count += total(o, ds)
            _need(len(work(o)) == 1 and work(o)[0]["count"] == 1, "Program CSR issue stages were collapsed")
            roles = {"rounding_csr_get": ("gethwreg", "get_save", [], ["rounding_csr_saved"]),
                     "rounding_csr_set_rne": ("sethwreg", "enter_rne", ["rounding_csr_saved"], []),
                     "rounding_csr_restore": ("sethwreg", "restore_saved", ["rounding_csr_saved"], [])}
            _need(o["op_id"] in roles, "unexpected CSR primitive node")
            primitive, role, reads, writes = roles[o["op_id"]]
            _need(work(o)[0]["op_class"] == primitive and work(o)[0]["dtype"] == "int32"
                  and work(o)[0]["attrs"]["category"] == "packing"
                  and o["reads"] == reads and o["writes"] == writes
                  and execution(o).get("csr_role") == role
                  and execution(o).get("csr_register") == f["rounding_csr_register"],
                  "Program CSR primitive/SSA role/issue dtype changed")
            _need([d["trip_count"] for d in ds] == [f["tiles"], f["vector_groups"], f["vector_elements"] // lanes, lanes],
                  "Program CSR native scalar loop domain changed")
            if role == "enter_rne":
                _need(execution(o).get("csr_value") == 0, "Program CSR RNE enter constant changed")
        elif o["op_id"].startswith("output_pack_step_"):
            permitted.add(o["op_id"])
            _need(execution(o).get("active_threads") == 1, "Program packing active lane mismatch")
            _need(len(work(o)) == 1 and work(o)[0]["count"] == 1, "Program packing stages were collapsed")
            stage = int(o["op_id"].removeprefix("output_pack_step_"))
            pattern = f["target_ir"]["residual_packing_pattern"]
            _need(0 <= stage < len(pattern) and work(o)[0]["op_class"] == pattern[stage]
                  and work(o)[0]["dtype"] == "int32" and work(o)[0]["attrs"]["category"] == "packing"
                  and execution(o).get("dependent_stage") == stage
                  and execution(o).get("stages_per_i64_group") == len(pattern)
                  and o["reads"] == o["writes"] == ["shared_out_local_cast"],
                  "Program residual packing ordered primitive/dependency changed")
            _need([d["trip_count"] for d in ds] == [f["tiles"], f["vector_groups"], f["vector_elements"] // lanes],
                  "Program residual packing native i64 loop domain changed")
            pack_counts[work(o)[0]["op_class"]] += total(o, ds)
        else:
            _need(o["op_id"] in permitted, "unaccounted Program compute may duplicate cost " + o["op_id"])
    _need(csr_count == f["work_audit"]["output_rounding_csr_instances"], "Program missing/duplicated output rounding CSR work")
    _need(pack_counts == Counter({op: n * f["tiles"] for op, n in f["target_ir"]["residual_packing_op_counts"].items()}),
          "Program missing/duplicated residual packing work")
    if csr_count:
        _need(ordered_ids.index("rounding_csr_get") < ordered_ids.index("rounding_csr_set_rne")
              < ordered_ids.index("output_from_fp32") < ordered_ids.index("rounding_csr_restore"), "Program FP16 rounding CSR sequence changed")
    # Execute supplied Program's actual operator/constant/domain/data path over a
    # finite prefix. The independent TIR reference uses its own source operation.
    rng = np.random.default_rng(314159)
    nt = min(3, pd[0]["trip_count"])
    raw = rng.uniform(-0.5, 0.5, nt * f["tile"]).astype(np.float32) if f["op"] == "add" else rng.uniform(0.98, 1.02, nt * f["tile"]).astype(np.float32)
    storage_type = np.float16 if f["dtype"] == "fp16" else ml_dtypes.bfloat16
    x = raw.astype(storage_type)
    state = np.full(2, np.float32(init_value), dtype=np.float32)
    actual = np.empty((2, x.size), dtype=np.float32)
    actual_op = work(prefix)[0]["op_class"]
    for tile_index in range(nt):
        private = np.broadcast_to(x[tile_index * f["tile"]:(tile_index + 1) * f["tile"]].astype(np.float32), (2, f["tile"]))
        for j in range(pd[1]["trip_count"]):
            state = np.add(state, private[:, j], dtype=np.float32) if actual_op == "add" else np.multiply(state, private[:, j], dtype=np.float32)
            actual[:, tile_index * f["tile"] + j] = state
    reference = np.empty(x.size, dtype=np.float32)
    refcarry = np.float32(f["initial"])
    for i, value in enumerate(x.astype(np.float32)):
        refcarry = np.float32(refcarry + value) if f["op"] == "add" else np.float32(refcarry * value)
        reference[i] = refcarry
    _need(all(np.array_equal(row.view(np.uint32), reference.view(np.uint32)) for row in actual), "Program-side FP32 ordered carry differs from TIR reference")
    program_output = actual[0].astype(storage_type)
    reference_output = reference.astype(storage_type)
    _need(np.array_equal(program_output.view(np.uint16), reference_output.view(np.uint16)), "Program-side output dtype differs from TIR reference")
    return {"status": "PASS", "adapter_version": VERSION, "independent_of_builder": True,
            "source_files": f["sources"], "verified": ["launch", "real buffers", "native loop domains", "SSA-matched operation and carry", "conversion direction/count", "active lanes", "CTA barriers and sequence", "SMEM endpoints/issued bytes", "CSR and residual packing nonoverlap"],
            "work": f["work_audit"], "cpu": {"status": "PASS", "elements": x.size, "replica_threads_executed": 2,
                    "full_thread_domain_structurally_proved": f["threads"], "FP32_state_bitwise": True,
                    "storage_output_bitwise": True, "scope": "finite generated inputs, Program operator/dataflow/domain execution vs independent TIR recurrence; no original full tensors/device bit-performance proof"},
            "not_verified": ["final ISA", "exact hardware CSR/packing costs", "physical shared multicast transactions", "actual occupancy", "device intrinsic bit equivalence"]}
