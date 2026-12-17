"""Hash-pinned source contract for the archived shared-staged AvgPool1d path."""
import ast
import hashlib
import json
import math
from .contract_paths import CONTRACTS_DIR

from .families.compiled import models
from .parsers.static import UnsupportedSyntax, name

RULE = "m2.avg_pool1d_shared_stage/1"
FIXTURE = CONTRACTS_DIR / "avg_pool1d_compiler_fixtures.json"
PINNED = ("tir", "compile_input", "generated", "llvm", "host", "actual_config", "inputs",
          "invocation", "compile_records", "jit_records", "extraction", "binary", "bitcode",
          "environment", "resolved", "source_hashes", "wrapper_operator_leaf", "avgpool1d_impl")


def need(ok, message):
    if not ok:
        raise UnsupportedSyntax("AvgPool1d: " + message)


def _sha(text):
    return hashlib.sha256(text.encode() if isinstance(text, str) else text).hexdigest()


def _public_view_proof(by, tir, maca, host, llvm, resources):
    need("avgpool1d_impl" in by and "wrapper_operator_leaf" in by,
         "hash-pinned AvgPool1d kernel and operator source are required")
    key = "src/tileops/kernels/pool/avg_pool1d.py"
    kernel = by["avgpool1d_impl"]
    ops = by["wrapper_operator_leaf"]
    hashes = by["source_hashes"].payload
    need(hashes.get(key) == kernel.receipt.sha256 and
         hashes.get("src/tileops/ops/pool.py") == ops.receipt.sha256,
         "archived operator/kernel source hash association differs")
    resolved = by["resolved"].payload
    need(len(resolved) == 1 and resolved[0].get("class") ==
         "tileops.kernels.pool.avg_pool1d.AvgPool1dSpatialKernel" and
         resolved[0].get("source_sha256") == kernel.receipt.sha256,
         "resolved class or source is not the admitted AvgPool1dSpatialKernel")
    op_tree = ast.parse(ops.payload)
    op_class = next((n for n in op_tree.body if isinstance(n, ast.ClassDef) and n.name == "AvgPool1dFwdOp"), None)
    need(op_class is not None, "public operator is not the frozen AvgPool1dFwdOp")
    op_init = next((n for n in op_class.body if isinstance(n, ast.FunctionDef) and n.name == "__init__"), None)
    need(op_init is not None and len(op_init.args.defaults) > 0, "AvgPool1d public constructor is missing")
    default_names = [arg.arg for arg in op_init.args.args[-len(op_init.args.defaults):]]
    defaults = dict(zip(default_names, op_init.args.defaults))
    need(isinstance(defaults.get("count_include_pad"), ast.Constant) and
         defaults["count_include_pad"].value is True,
         "public default count_include_pad is not the frozen true value")
    default_map = next((n for n in op_class.body if isinstance(n, ast.FunctionDef) and n.name == "default_kernel_map"), None)
    need(default_map is not None and "'avg_pool1d_spatial_kernel': AvgPool1dSpatialKernel" in ast.unparse(default_map),
         "public default dispatch does not register the resolved spatial kernel")
    tree = ast.parse(kernel.payload)
    base = next((n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "_AvgPool1dKernelBase"), None)
    need(base is not None, "shared AvgPool1d kernel base is absent")
    forward = next((n for n in base.body if isinstance(n, ast.FunctionDef) and n.name == "forward"), None)
    need(forward is not None, "AvgPool1d forward method is absent")
    text = ast.unparse(forward)
    need("kernel = self.kernel(self.config['block_ol'], self.config['threads'])" in text and
         "rows = kernel(x.contiguous().view(self.window.rows, *self.window.size))" in text and
         "return rows.view(self.n, self.c_in, *self.window.out)" in text,
         "public NCL/core row or output view changed")
    spatial = next((n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "AvgPool1dSpatialKernel"), None)
    need(spatial is not None, "resolved AvgPool1dSpatialKernel source is absent")
    spatial_init = next((n for n in spatial.body if isinstance(n, ast.FunctionDef) and n.name == "__init__"), None)
    super_calls = [n for n in ast.walk(spatial_init) if isinstance(n, ast.Call) and
                   isinstance(n.func, ast.Attribute) and n.func.attr == "__init__" and
                   isinstance(n.func.value, ast.Call) and isinstance(n.func.value.func, ast.Name) and
                   n.func.value.func.id == "super"] if spatial_init else []
    need(len(super_calls) == 1 and len(super_calls[0].args) >= 8 and
         isinstance(super_calls[0].args[6], ast.Constant) and super_calls[0].args[6].value is False and
         isinstance(super_calls[0].args[7], ast.Constant) and super_calls[0].args[7].value is True,
         "resolved spatial kernel must pass ceil_mode=False and count_include_pad=True")
    tensors = by["inputs"].payload.get("tensors", ())
    need(len(tensors) == 1 and tensors[0].get("name") == "x", "one public input x is required")
    tensor = tensors[0]
    shape, stride = tuple(tensor["shape"]), tuple(tensor["stride"])
    need(len(shape) == 3 and stride == tuple(math.prod(shape[i + 1:]) for i in range(3)),
         "public NCL input must be contiguous")
    core = tir["buffers"]["x"]
    need(tuple(core["shape"]) == (shape[0] * shape[1], shape[2]) and
         core["dtype"] == tensor["dtype"], "public input shape/dtype does not match compiled row view")
    return {"x": {"name": "x", "shape": shape, "dtype": tensor["dtype"], "strides": stride,
                   "core_buffer": "x", "view_kind": "contiguous_alias", "public_identity": "public_input",
                   "source_roles": ("inputs", "wrapper_operator_leaf", "avgpool1d_impl"),
                   "input_locator": "/tensors/0",
                   "proof_locator": "AvgPool1dKernelBase.forward contiguous().view(N*C,L)"}}


def validate_sources(bundle, reference_required=True):
    need(bundle.status == "ready", "reader did not admit archived compiler evidence")
    data = models(bundle, public_view_proof=_public_view_proof)
    by, tir, maca, host, llvm, resources = data
    need(all(k in by for k in PINNED), "one or more pinned AvgPool1d artifacts are missing")
    need(by["compile_input"].payload == by["generated"].payload,
         "actual compile_input differs from generated MACA source")
    need(by["environment"].payload.get("tilelang_version") == "0.1.13+maca.gitee99db66" and
         '"target-cpu"="xcore1000"' in by["llvm"].payload and len(llvm["reachable"]) == 1,
         "compiler, target or helper closure is outside the pinned contract")
    inputs = by["inputs"].payload["tensors"][0]
    n, channels, length = tuple(inputs["shape"])
    rows, dtype = n * channels, inputs["dtype"]
    need(dtype in ("float16", "bfloat16") and tir["buffers"]["x"]["dtype"] == dtype and
         tir["buffers"]["out"]["dtype"] == dtype, "only FP16/BF16 storage paths are admitted")
    ctor = by["invocation"].payload.get("constructor", {})
    need(by["invocation"].payload.get("op") == "tileops.ops.pool.AvgPool1dFwdOp" and
         len(ctor.get("stride", ())) == len(ctor.get("padding", ())) == 1,
         "actual invocation is not one-dimensional AvgPool1d")
    stride, padding = int(ctor["stride"][0]), int(ctor["padding"][0])
    kernel_loop = [x for x in tir["loops"] if x["kind"] == "range"]
    need(len(kernel_loop) == 1 and kernel_loop[0]["variable"] == "k", "one serial source tap loop is required")
    kernel = kernel_loop[0]["extent"]
    core_x, core_out = tir["buffers"]["x"], tir["buffers"]["out"]
    out_length = core_out["shape"][1]
    need(tuple(core_x["shape"]) == (rows, length) and tuple(core_out["shape"]) == (rows, out_length),
         "compiled row buffer shape differs from public view")
    need((length + 2 * padding - kernel) // stride + 1 == out_length,
         "compiled output width disagrees with constructor floor geometry")
    need(tir["grid"] == (out_length // 8, rows, 1) and tir["block"] == (128, 1, 1) and out_length % 8 == 0,
         "actual 8-output CTA tile/grid/block does not cover the row exactly")
    tile = tir["buffers"].get("tile")
    need(tile is not None and tile["scope"] == "shared.dyn" and tile["dtype"] == dtype,
         "TIR dynamic shared tile is missing")
    groups = tile["shape"][0] // 8
    need(tile["shape"][0] % 8 == 0 and groups in (4, 6) and
         resources["dynamic_shared_memory_bytes"] == tile["shape"][0] * 2 and
         resources["static_shared_memory_bytes"] == 0,
         "TIR shared shape disagrees with directly collected dynamic shared bytes")
    need(len(maca["shared"]) == 1 and maca["shared"][0]["buffer"] == "tile" and
         maca["shared"][0].get("kind") == "dynamic_external" and
         len(maca["barrier_lines"]) == 2 and len(llvm["reachable"]) == 1 and
         sum("llvm.mxc.barrier" in x["callees"] for f in llvm["reachable"] for x in f["instructions"]) == 2,
         "dynamic shared declaration or two native CTA barriers are not retained")
    need(host["bindings"] == (("out", "out", 0), ("x", "x", 1)) and
         host["public_order"] == (("x", 0), ("out", 1)),
         "actual host launch binding/order differs")
    need([v for _, v in host["launch_integers"]] ==
         [tir["grid"][0], rows, 128, 1, 1, resources["dynamic_shared_memory_bytes"]],
         "actual host launch arguments do not include the archived shared size")
    source_key = "src/tileops/kernels/pool/avg_pool1d.py"
    need(by["source_hashes"].payload.get(source_key) == by["avgpool1d_impl"].receipt.sha256,
         "overlay implementation does not match archived source hash")
    profile = {"public_shape": tuple(inputs["shape"]), "rows": rows, "dtype": dtype,
               "input_length": length, "output_length": out_length, "kernel": kernel,
               "stride": stride, "padding": padding, "grid": tir["grid"], "block": tir["block"],
               "tile_length": tile["shape"][0], "stage_groups": groups,
               "dynamic_shared_bytes": resources["dynamic_shared_memory_bytes"],
               "source_sha256": by["avgpool1d_impl"].receipt.sha256,
               "invocation_kernel_size": "unknown_not_recorded",
               "invocation_count_include_pad": "unknown_not_recorded",
               "compiled_ceil_mode": False, "compiled_count_include_pad": True,
               "compiled_count_include_pad_basis": "hash-pinned AvgPool1dSpatialKernel.__init__ super arguments"}
    profile["tir_sha256"] = _sha(by["tir"].payload)
    if reference_required:
        need(FIXTURE.is_file(), "pinned AvgPool1d compiler fixture is missing")
        records = {x["tir_sha256"]: x for x in json.loads(FIXTURE.read_text()).get("records", ())}
        record = records.get(profile["tir_sha256"])
        need(record is not None and record["profile"] == {k: profile[k] for k in
             ("input_length", "output_length", "kernel", "stride", "padding", "tile_length", "stage_groups")},
             "TIR shape/staging profile is outside registered archived templates")
        for key in PINNED:
            need(record["artifacts"].get(key) == by[key].receipt.sha256,
                 "compiler/source hash differs from static fixture: " + key)
    return data, profile
