"""Hash-pinned contract for the two archived adaptive max+indices profiles.

The reader treats every archived source as static text.  This contract joins
TIR, actual/generated MACA, LLVM, host/config and the frozen public/kernel
wrappers; it does not restore inputs or infer latency.
"""
import ast
import hashlib
import json
import math
from .contract_paths import CONTRACTS_DIR

from .families.compiled import models
from .parsers.static import UnsupportedSyntax
from .production_rules import COMPILER, TARGET

RULE = "m2.adaptive_max_pool2d_indices/1"
FIXTURE = CONTRACTS_DIR / "adaptive_max_pool2d_compiler_fixtures.json"
PINNED = (
    "tir", "compile_input", "generated", "llvm", "host", "actual_config",
    "inputs", "invocation", "compile_records", "jit_records", "extraction",
    "binary", "bitcode", "environment", "resolved", "source_hashes",
    "wrapper_operator_leaf", "adaptive_maxpool2d_impl",
)
DTYPE_BYTES = {"float16": 2, "bfloat16": 2}


def need(ok, message):
    if not ok:
        raise UnsupportedSyntax("AdaptiveMaxPool2d: " + message)


def _sha(value):
    if isinstance(value, str):
        value = value.encode()
    return hashlib.sha256(value).hexdigest()


def _class(tree, name):
    found = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == name]
    need(len(found) == 1, "public/kernel class missing or ambiguous: " + name)
    return found[0]


def _method(cls, name):
    found = [node for node in cls.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
             and node.name == name]
    need(len(found) == 1, "method missing or ambiguous: " + cls.name + "." + name)
    return found[0]


def _public_view_proof(by, tir, maca, host, llvm, resources):
    need("adaptive_maxpool2d_impl" in by and "wrapper_operator_leaf" in by,
         "frozen public operator and adaptive kernel source are required")
    implementation = by["adaptive_maxpool2d_impl"]
    op_source = by["wrapper_operator_leaf"]
    source_hashes = by["source_hashes"].payload
    need(source_hashes.get("src/tileops/kernels/pool/adaptive_max_pool2d.py") ==
         implementation.receipt.sha256 and
         source_hashes.get("src/tileops/ops/pool.py") == op_source.receipt.sha256,
         "frozen source hashes do not bind to archived source_hashes.json")
    resolved = by["resolved"].payload
    need(len(resolved) == 1 and
         resolved[0].get("class") ==
         "tileops.kernels.pool.adaptive_max_pool2d.AdaptiveMaxPool2dWithIndicesKernel" and
         resolved[0].get("source_sha256") == implementation.receipt.sha256,
         "resolved class is not the frozen WithIndices kernel")

    op_tree = ast.parse(op_source.payload)
    op_class = _class(op_tree, "AdaptiveMaxPool2dIndicesFwdOp")
    op_body = ast.unparse(op_class)
    default_map = ast.unparse(_method(op_class, "default_kernel_map"))
    need("_returns_indices = True" in op_body and
         "adaptive_max_pool2d_with_indices_kernel" in default_map and
         "AdaptiveMaxPool2dWithIndicesKernel" in default_map and
         "def forward(self, input" in op_body and "return type(self)._wrapped(input, self._instance_key)" in op_body,
         "public operator does not prove the indices kernel dispatch and tuple result")

    impl_tree = ast.parse(implementation.payload)
    launch = next((node for node in impl_tree.body if isinstance(node, ast.FunctionDef) and
                   node.name == "_launch_adaptive_max_pool2d_with_indices"), None)
    need(launch is not None, "frozen value+indices launcher is absent")
    launch_text = ast.unparse(launch)
    returns = [node.value for node in launch.body if isinstance(node, ast.Return)]
    need("values, indices = kernel(x.reshape(n * c_in, h_in, w_in))" in launch_text and
         len(returns) == 1 and isinstance(returns[0], ast.Tuple) and
         len(returns[0].elts) == 2 and
         all(isinstance(item, ast.Call) and ast.unparse(item.func).endswith(".view")
             for item in returns[0].elts) and
         "values.view(n, c_in, out_h, out_w)" in ast.unparse(returns[0]) and
         "indices.view(n, c_in, out_h, out_w)" in ast.unparse(returns[0]),
         "public NCHW output views do not preserve both value and index results")
    kernel_class = _class(impl_tree, "AdaptiveMaxPool2dWithIndicesKernel")
    need("_adaptive_max_pool2d_with_indices_kernel" in ast.unparse(kernel_class),
         "resolved kernel class is not bound to the frozen with-indices implementation")

    tensors = by["inputs"].payload.get("tensors", ())
    need(len(tensors) == 1 and tensors[0].get("name") == "x",
         "one public NCHW input x is required")
    tensor = tensors[0]
    shape, strides = tuple(tensor.get("shape", ())), tuple(tensor.get("stride", ()))
    need(len(shape) == 4 and strides == tuple(math.prod(shape[i + 1:]) for i in range(4)),
         "public input must be contiguous NCHW")
    core = tir["buffers"].get("x", {})
    need(tuple(core.get("shape", ())) == (shape[0] * shape[1], shape[2], shape[3]) and
         core.get("dtype") == tensor.get("dtype"),
         "public NCHW input does not match the archived flattened NC-HW kernel view")
    return {"x": {"name": "x", "shape": shape, "dtype": tensor["dtype"],
                   "strides": strides, "core_buffer": "x", "view_kind": "contiguous_alias",
                   "public_identity": "public_input",
                   "source_roles": ("inputs", "wrapper_operator_leaf", "adaptive_maxpool2d_impl"),
                   "input_locator": "/tensors/0",
                   "proof_locator": "_launch_adaptive_max_pool2d_with_indices reshape/view"}}


def validate_sources(bundle, reference_required=True):
    need(bundle.status == "ready", "reader did not admit the original compiler evidence")
    data = models(bundle, public_view_proof=_public_view_proof)
    by, tir, maca, host, llvm, resources = data
    need(all(key in by for key in PINNED), "one or more pinned compiler artifacts are missing")
    need(by["compile_input"].payload == by["generated"].payload,
         "actual compile_input differs from generated MACA source")
    need(by["environment"].payload.get("tilelang_version") == "0.1.13+maca.gitee99db66" and
         '"target-cpu"="xcore1000"' in by["llvm"].payload,
         "archived compiler version/target is outside the registered C500 domain")

    tensor = by["inputs"].payload["tensors"][0]
    n, channels, height, width = tuple(tensor["shape"])
    rows, dtype = n * channels, tensor["dtype"]
    ctor = by["invocation"].payload.get("constructor", {})
    need(by["invocation"].payload.get("op") == "tileops.ops.pool.AdaptiveMaxPool2dIndicesFwdOp" and
         ctor == {"tune": False}, "invocation is not the admitted non-tuned indices operation")
    need(dtype in DTYPE_BYTES, "only the archived FP16/BF16 storage contracts are admitted")
    core_x, core_out, core_indices = (tir["buffers"].get(k, {}) for k in ("x", "out", "indices"))
    need(tuple(core_x.get("shape", ())) == (rows, height, width) and
         core_x.get("dtype") == dtype and
         len(core_out.get("shape", ())) == 3 and core_out["shape"][0] == rows and
         core_out["dtype"] == dtype and
         tuple(core_indices.get("shape", ())) == tuple(core_out["shape"]) and
         core_indices.get("dtype") == "int64",
         "TIR core x/value/index buffers disagree with public shape or dtypes")
    out_h, out_w = tuple(core_out["shape"][1:])
    need((height, width, out_h, out_w) in ((7, 7, 1, 1), (56, 56, 6, 6)),
         "compiled adaptive geometry is outside the two archived profiles")
    planes_per_block = 4
    taps_h = max(math.ceil((oh + 1) * height / out_h) - math.floor(oh * height / out_h)
                 for oh in range(out_h))
    taps_w = max(math.ceil((ow + 1) * width / out_w) - math.floor(ow * width / out_w)
                 for ow in range(out_w))
    outputs_per_block = planes_per_block * out_h * out_w
    expected_grid = (rows // planes_per_block, 1, 1)
    need(rows % planes_per_block == 0 and tir["grid"] == expected_grid and
         tir["block"] == (128, 1, 1) and resources["threads"] == 128 and
         resources["grid_x"] == expected_grid[0] and
         tuple(resources["block_" + axis] for axis in "xyz") == (128, 1, 1),
         "actual grid/block does not match four-plane, 128-thread coverage")
    need(tuple(tir["buffers"].get("tile", {}).get("shape", ())) ==
         (planes_per_block, height, width) and
         tir["buffers"]["tile"]["scope"] == "shared.dyn" and
         resources["dynamic_shared_memory_bytes"] ==
         planes_per_block * height * width * DTYPE_BYTES[dtype] and
         resources["static_shared_memory_bytes"] == 0,
         "four-plane shared staging or direct shared-memory resource differs")

    loops = {(x["variable"], x["kind"], x["extent"]) for x in tir["loops"]}
    need(("kh", "range", taps_h) in loops and ("kw", "range", taps_w) in loops and
         ("src_plane", "T.parallel", 4) in loops if out_h == out_w == 1 else
         ("kh", "range", taps_h) in loops and ("kw", "range", taps_w) in loops and
         ("i", "T.parallel", outputs_per_block) in loops,
         "TIR output parallel extent or ordered adaptive tap loops changed")
    expected_native_loops = (("i", 2), ("kh", taps_h), ("kw", taps_w)) if out_h == out_w == 1 else (
        ("i", planes_per_block * height * width // (128 * 2)),
        ("i_1", math.ceil(outputs_per_block / 128)),
        ("kh", taps_h), ("kw", taps_w))
    need(tuple((x["variable"], x["extent"]) for x in maca["loops"]) == expected_native_loops,
         "actual native staging/output/tap loop schedule differs")
    need(len(maca["barrier_lines"]) == 1 and len(maca["shared"]) == 1 and
         maca["shared"][0]["buffer"] == "tile" and maca["shared"][0]["byte_offset"] == 0 and
         len(llvm["reachable"]) == 1 and
         sum("llvm.mxc.barrier" in ins["callees"] for fn in llvm["reachable"]
             for ins in fn["instructions"]) == 1,
         "shared staging must have one compiled CTA barrier and no unaccounted helper")
    need(host["public_order"] == (("x", 0), ("out", 1), ("indices", 2)) and
         host["bindings"] == (("indices", "indices", 0), ("out", "out", 1), ("x", "x", 2)),
         "host/TIR argument order or value/index output binding changed")

    source = by["compile_input"].payload
    need("__syncthreads();" in source and "TIR" not in source and
         "run = -MACART_INF_F;" in source and "(v != v) || (run < v)" in source and
         "int64_t* __restrict__ indices" in source and "threadIdx.x" in source and
         "blockIdx.x" in source,
         "native source lacks the registered shared, NaN/max, index or spatial behavior")
    if out_h == out_w == 1:
        need("threadIdx.x) < 4" in source and "kh < 7" in source and "kw < 7" in source and
             "i * 32" in source and ">> 2" in source,
             "S1 native copy/output predicate or 7x7 ordered search changed")
        mode = "one_bin_7x7"
    else:
        need("threadIdx.x) >> 4" in source and "< 9" in source and
             f"kh < {taps_h}" in source and f"kw < {taps_w}" in source and
             height == width == 56 and out_h == out_w == 6,
             "S2 native output-lane predicate or adaptive 10x10 search changed")
        mode = "six_by_six_56_to_6"
    need(by["source_hashes"].payload.get("src/tileops/kernels/pool/adaptive_max_pool2d.py") ==
         by["adaptive_maxpool2d_impl"].receipt.sha256,
         "frozen adaptive implementation does not match archived source hash")

    profile = {
        "mode": mode, "public_shape": tuple(tensor["shape"]), "dtype": dtype,
        "rows": rows, "input_hw": (height, width), "output_hw": (out_h, out_w),
        "planes_per_block": planes_per_block, "outputs_per_block": outputs_per_block,
        "bin_max_hw": (taps_h, taps_w), "grid": tir["grid"], "block": tir["block"],
        "shared_bytes": resources["dynamic_shared_memory_bytes"],
        "invocation_output_size": "unknown_not_recorded",
        "tir_sha256": _sha(by["tir"].payload),
    }
    if reference_required:
        need(FIXTURE.is_file(), "pinned adaptive max-pool compiler fixture is missing")
        records = {item["tir_sha256"]: item for item in json.loads(FIXTURE.read_text()).get("records", ())}
        record = records.get(profile["tir_sha256"])
        expected_profile = json.loads(json.dumps(
            {key: profile[key] for key in ("mode", "public_shape", "dtype", "input_hw", "output_hw",
                                           "planes_per_block", "outputs_per_block", "bin_max_hw",
                                           "grid", "block", "shared_bytes")}))
        need(record is not None and record.get("profile") == expected_profile,
             "compiler evidence is outside the registered adaptive max-pool profiles")
        need(record.get("case_id") == bundle.identity.case_id,
             "registered TIR hash is associated with another original case")
        for key in PINNED:
            need(record["artifacts"].get(key) == by[key].receipt.sha256,
                 "archived source/compiler hash differs from fixture: " + key)
    return data, profile
