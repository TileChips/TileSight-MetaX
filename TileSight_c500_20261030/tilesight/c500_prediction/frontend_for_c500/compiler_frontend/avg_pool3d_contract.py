"""Static, hash-pinned source contract for the two archived AvgPool3d paths."""
import ast
import hashlib
import json
from .contract_paths import CONTRACTS_DIR

from .families.compiled import models
from .parsers.static import UnsupportedSyntax, call, name, literal
from .production_rules import COMPILER, TARGET

RULE = "m2.avg_pool3d_compiled/1"
FIXTURE = CONTRACTS_DIR / "avg_pool3d_compiler_fixtures.json"
PINNED = ("tir", "compile_input", "generated", "llvm", "host", "actual_config",
          "inputs", "invocation", "compile_records", "jit_records", "extraction",
          "binary", "bitcode", "environment", "resolved", "source_hashes",
          "wrapper_operator_leaf", "avgpool3d_impl")


def need(ok, message):
    if not ok:
        raise UnsupportedSyntax("AvgPool3d: " + message)


def _sha(raw):
    if isinstance(raw, str):
        raw = raw.encode()
    return hashlib.sha256(raw).hexdigest()


def _class(tree, key):
    found = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == key]
    need(len(found) == 1, "static wrapper class is missing or ambiguous: " + key)
    return found[0]


def _public_view_proof(by, tir, maca, host, llvm, resources):
    need("avgpool3d_impl" in by and "wrapper_operator_leaf" in by,
         "hash-pinned AvgPool3d source and public operator snapshot are required")
    key = "src/tileops/kernels/pool/avg_pool3d.py"
    source_hashes = by["source_hashes"].payload
    implementation = by["avgpool3d_impl"]
    need(source_hashes.get(key) == implementation.receipt.sha256,
         "archived AvgPool3d source does not match source_hashes.json")
    resolved = by["resolved"].payload
    need(len(resolved) == 1 and resolved[0].get("source_sha256") == implementation.receipt.sha256 and
         resolved[0].get("class") in {
             "tileops.kernels.pool.avg_pool3d.AvgPool3dSpatialKernel",
             "tileops.kernels.pool.avg_pool3d.AvgPool3dKernel"},
         "resolved kernel identity is not one of the two pinned AvgPool3d implementations")
    op_tree = ast.parse(by["wrapper_operator_leaf"].payload)
    _class(op_tree, "AvgPool3dFwdOp")
    src_tree = ast.parse(implementation.payload)
    classes = {x.name: x for x in src_tree.body if isinstance(x, ast.ClassDef)}
    need("_AvgPool3dKernelBase" in classes, "shared AvgPool3d launch/view base is missing")
    forward = next((x for x in classes["_AvgPool3dKernelBase"].body
                    if isinstance(x, ast.FunctionDef) and x.name == "forward"), None)
    need(forward is not None, "AvgPool3d public-to-core forward view is missing")
    body = ast.unparse(forward)
    need("x.contiguous().view(self.window.rows, *self.window.size)" in body and
         "volumes.view(self.n, self.c_in, *self.window.out)" in body,
         "AvgPool3d public NCDHW/core NC-DHW view relation differs")
    tensors = by["inputs"].payload.get("tensors", ())
    need(len(tensors) == 1 and tensors[0].get("name") == "x", "one public input x is required")
    tensor = tensors[0]
    shape = tuple(tensor.get("shape", ()))
    strides = tuple(tensor.get("stride", ()))
    need(len(shape) == 5 and strides == tuple(__import__("math").prod(shape[i + 1:])
                                                  for i in range(5)),
         "public input must be contiguous NCDHW for the archived flatten view")
    core = tir["buffers"].get("x", {})
    need(tuple(core.get("shape", ())) == (shape[0] * shape[1],) + shape[2:] and
         core.get("dtype") == tensor.get("dtype"),
         "NCDHW input shape/dtype does not match the compiled NC-DHW view")
    return {"x": {"name": "x", "shape": shape, "dtype": tensor["dtype"],
                   "strides": strides, "core_buffer": "x", "view_kind": "contiguous_alias",
                   "public_identity": "public_input",
                   "source_roles": ("inputs", "wrapper_operator_leaf", "avgpool3d_impl"),
                   "input_locator": "/tensors/0",
                   "proof_locator": "AvgPool3dKernelBase.forward contiguous().view(...).view(...)"}}


def _grid_extents(tree):
    grids = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and call(n, "grid")]
    return [tuple(literal(x) for x in node.args) for node in grids]


def validate_sources(bundle, reference_required=True):
    need(bundle.status == "ready", "reader did not admit selected compile evidence")
    data = models(bundle, public_view_proof=_public_view_proof)
    by, tir, maca, host, llvm, resources = data
    need(all(k in by for k in PINNED), "one or more required AvgPool3d evidence artifacts are missing")
    need(by["compile_input"].payload == by["generated"].payload,
         "actual compile_input differs from generated MACA source")
    need(by["environment"].payload.get("tilelang_version") == "0.1.13+maca.gitee99db66" and
         '"target-cpu"="xcore1000"' in by["llvm"].payload,
         "compiler version or target lies outside the archived C500 contract")
    inputs = by["inputs"].payload["tensors"][0]
    n, channels, d_in, h_in, w_in = tuple(inputs["shape"])
    rows = n * channels
    dtype = inputs["dtype"]
    core_x, core_out = tir["buffers"]["x"], tir["buffers"]["out"]
    need(dtype in ("float16", "bfloat16") and core_out["dtype"] == dtype,
         "only the archived FP16/BF16 storage paths are supported")
    need(tuple(core_x["shape"]) == (rows, d_in, h_in, w_in),
         "compiled input does not match the public flattened view")
    ctor = by["invocation"].payload.get("constructor", {})
    need(by["invocation"].payload.get("op") == "tileops.ops.pool.AvgPool3dFwdOp" and
         tuple(ctor.get("stride", ())) == (2, 2, 2) and
         tuple(ctor.get("padding", ())) in ((0, 0, 0), (1, 1, 1)),
         "actual constructor lies outside the registered 3D stride/padding profiles")
    need(tuple(resources["grid_" + x] for x in "xyz") == tir["grid"] and
         tuple(resources["block_" + x] for x in "xyz") == tir["block"] and
         resources["dynamic_shared_memory_bytes"] == resources["static_shared_memory_bytes"] == 0 and
         not maca["shared"] and not maca["barrier_lines"],
         "actual launch/resource contains unmodeled shared staging or synchronization")
    need(len(llvm["reachable"]) == 1 and host["public_order"] == (("x", 0), ("out", 1)) and
         host["bindings"] == (("out", "out", 0), ("x", "x", 1)),
         "reachable helper or actual host/core ABI is outside the admitted path")

    if "held" in tir["buffers"]:
        mode = "wide_four_output"
        need(tuple(core_out["shape"]) == (rows, 8, 28, 28) and
             tuple(inputs["shape"][2:]) == (16, 56, 56) and
             tuple(ctor.get("padding", ())) == (0, 0, 0) and
             tir["buffers"].get("held", {}).get("shape") == (8,) and
             tir["buffers"].get("sums", {}).get("shape") == (4,),
             "wide four-output TIR shape or scratch inventory changed")
        need((2, 2) in _grid_extents(tir["tree"]) and (4, 2) in _grid_extents(tir["tree"]) and
             any(n["kind"] == "T.vectorized" and n["extent"] == 8 for n in tir["loops"]),
             "wide TIR must retain 2x2 depth/height, 4x2 output/tap loops and vector width eight")
        window, stride = (2, 2, 2), (2, 2, 2)
        need(tuple(core_out["shape"]) == (rows, 8, 28, 28) and
             sum(x["extent"] for x in maca["loops"] if x["variable"] == "kd") == 2,
             "wide path output/kernel geometry changed")
    else:
        mode = "padded_scalar"
        need("total_val" in tir["buffers"] and tuple(tir["buffers"]["total_val"]["shape"]) == (1,),
             "padded scalar accumulator inventory changed")
        grids = _grid_extents(tir["tree"])
        need((2, 3, 3) in grids and tuple(core_out["shape"]) == (rows, 5, 15, 15) and
             tuple(ctor.get("padding", ())) == (1, 1, 1),
             "padded scalar path must retain a 2x3x3 window and compiled output shape")
        window, stride = (2, 3, 3), (2, 2, 2)
    profile = {"mode": mode, "dtype": dtype, "public_shape": tuple(inputs["shape"]),
               "core_input": tuple(core_x["shape"]), "core_output": tuple(core_out["shape"]),
               "rows": rows, "input_dhw": (d_in, h_in, w_in),
               "output_dhw": tuple(core_out["shape"][1:]), "window": window,
               "stride": stride, "padding": tuple(ctor.get("padding", ())),
               "grid": tir["grid"], "block": tir["block"],
               "invocation_kernel_size": "unknown_not_recorded",
               "invocation_ceil_mode": ctor.get("ceil_mode", "unknown_not_recorded")}
    profile["tir_sha256"] = _sha(by["tir"].payload)
    if reference_required:
        need(FIXTURE.is_file(), "pinned multi-layer compiler fixture is missing")
        fixture = json.loads(FIXTURE.read_text())
        records = {x["tir_sha256"]: x for x in fixture.get("records", ())}
        record = records.get(profile["tir_sha256"])
        need(record is not None and record.get("mode") == mode,
             "TIR is outside the registered archived AvgPool3d source templates")
        for key in PINNED:
            artifact = by[key]
            need(record["artifacts"].get(key) == artifact.receipt.sha256,
                 "archived compiler/source hash differs from static fixture: " + key)
    return data, profile
