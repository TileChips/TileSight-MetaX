"""Hash-pinned static contract for the two archived MaxPool2d source profiles."""
import ast
import hashlib
import json
import math
from .contract_paths import CONTRACTS_DIR

from .families.compiled import models
from .parsers.static import UnsupportedSyntax

RULE = "m2.max_pool2d_tiled_nan/1"
FIXTURE = CONTRACTS_DIR / "max_pool2d_compiler_fixtures.json"
PINNED = ("tir", "compile_input", "generated", "llvm", "host", "actual_config", "inputs",
          "invocation", "compile_records", "jit_records", "extraction", "binary", "bitcode",
          "environment", "resolved", "source_hashes", "wrapper_operator_leaf", "maxpool2d_impl")


def need(ok, message):
    if not ok:
        raise UnsupportedSyntax("MaxPool2d: " + message)


def _sha(payload):
    if isinstance(payload, str):
        payload = payload.encode()
    return hashlib.sha256(payload).hexdigest()


def _public_view_proof(by, tir, maca, host, llvm, resources):
    need("maxpool2d_impl" in by and "wrapper_operator_leaf" in by,
         "hash-pinned MaxPool2d kernel and operator source are required")
    source_hashes = by["source_hashes"].payload
    impl = by["maxpool2d_impl"]
    op = by["wrapper_operator_leaf"]
    need(source_hashes.get("src/tileops/kernels/pool/max_pool2d.py") == impl.receipt.sha256 and
         source_hashes.get("src/tileops/ops/pool.py") == op.receipt.sha256,
         "archived operator/kernel source hash association differs")
    resolved = by["resolved"].payload
    need(len(resolved) == 1 and resolved[0].get("class") ==
         "tileops.kernels.pool.max_pool2d.MaxPool2dKernel" and
         resolved[0].get("source_sha256") == impl.receipt.sha256,
         "resolved implementation is not the admitted MaxPool2dKernel")
    op_tree = ast.parse(op.payload)
    op_class = next((x for x in op_tree.body if isinstance(x, ast.ClassDef) and x.name == "MaxPool2dFwdOp"), None)
    need(op_class is not None and "'max_pool2d_kernel': MaxPool2dKernel" in ast.unparse(op_class),
         "public operator does not dispatch to the frozen MaxPool2dKernel")
    kernel_tree = ast.parse(impl.payload)
    launch = next((x for x in kernel_tree.body if isinstance(x, ast.FunctionDef) and x.name == "_launch_max_pool2d"), None)
    need(launch is not None, "MaxPool2d launcher is absent")
    returns = [x.value for x in launch.body if isinstance(x, ast.Return)]
    expected = ast.parse("kernel(x.reshape(n * c_in, h_in, w_in)).view(n, c_in, out_h, out_w)",
                         mode="eval").body
    need(len(returns) == 1 and ast.dump(returns[0], include_attributes=False) ==
         ast.dump(expected, include_attributes=False), "public NCHW/core view relation changed")
    inputs = by["inputs"].payload.get("tensors", ())
    need(len(inputs) == 1 and inputs[0].get("name") == "x", "one public NCHW input is required")
    tensor = inputs[0]
    shape, strides = tuple(tensor["shape"]), tuple(tensor["stride"])
    need(len(shape) == 4 and strides == tuple(math.prod(shape[i + 1:]) for i in range(4)),
         "public input must be contiguous NCHW")
    core = tir["buffers"]["x"]
    need(tuple(core["shape"]) == (shape[0] * shape[1], shape[2], shape[3]) and
         core["dtype"] == tensor["dtype"], "public NCHW shape/dtype does not match compiled NC-HW view")
    return {"x": {"name": "x", "shape": shape, "dtype": tensor["dtype"], "strides": strides,
                   "core_buffer": "x", "view_kind": "contiguous_alias", "public_identity": "public_input",
                   "source_roles": ("inputs", "wrapper_operator_leaf", "maxpool2d_impl"),
                   "input_locator": "/tensors/0", "proof_locator": "_launch_max_pool2d reshape(...).view(...)"}}


def validate_sources(bundle, reference_required=True):
    need(bundle.status == "ready", "reader did not admit archived compiler evidence")
    data = models(bundle, public_view_proof=_public_view_proof)
    by, tir, maca, host, llvm, resources = data
    need(all(k in by for k in PINNED), "one or more required MaxPool2d artifacts are missing")
    need(by["compile_input"].payload == by["generated"].payload,
         "actual compile_input differs from generated MACA source")
    need(by["environment"].payload.get("tilelang_version") == "0.1.13+maca.gitee99db66" and
         '"target-cpu"="xcore1000"' in by["llvm"].payload and len(llvm["reachable"]) == 1,
         "compiler target or reachable helper closure is outside the pinned profile")
    tensor = by["inputs"].payload["tensors"][0]
    n, channels, height, width = tuple(tensor["shape"])
    rows = n * channels
    dtype = tensor["dtype"]
    ctor = by["invocation"].payload.get("constructor", {})
    need(by["invocation"].payload.get("op") == "tileops.ops.pool.MaxPool2dFwdOp" and
         tuple(ctor.get("stride", ())) == (2, 2) and tuple(ctor.get("dilation", ())) == (1, 1),
         "actual invocation is outside two-dimensional unit-dilation stride-2 domain")
    padding = tuple(ctor.get("padding", ()))
    need(padding in ((1, 1), (0, 0)), "unsupported MaxPool2d padding")
    core_x, core_out = tir["buffers"]["x"], tir["buffers"]["out"]
    out_h, out_w = core_out["shape"][1:]
    need(dtype in ("float16", "bfloat16") and core_x["dtype"] == core_out["dtype"] == dtype and
         tuple(core_x["shape"]) == (rows, height, width),
         "public/core storage dtype or NC-HW geometry differs")
    profile = {"public_shape": tuple(tensor["shape"]), "rows": rows, "dtype": dtype,
               "input_hw": (height, width), "output_hw": (out_h, out_w),
               "kernel": (3, 3) if padding == (1, 1) else (2, 2),
               "stride": (2, 2), "padding": padding, "dilation": (1, 1),
               "tile_hw": (4, 2), "grid": tir["grid"], "block": tir["block"],
               "invocation_kernel_size": "unknown_not_recorded",
               "invocation_ceil_mode": "unknown_not_recorded"}
    kh, kw = profile["kernel"]
    band_h = (profile["tile_hw"][0] - 1) * profile["stride"][0] + (kh - 1) + 1
    band_w = (profile["tile_hw"][1] - 1) * profile["stride"][1] + (kw - 1) + 1
    need(tir["grid"] == (rows * (out_h // 4) * (out_w // 2) // 256, 1, 1) and
         tir["block"] == (256, 1, 1) and out_h % 4 == out_w % 2 == 0,
         "actual grid/block does not cover the tiled output geometry")
    loops = {(x["variable"], x["kind"], x["extent"]) for x in tir["loops"]}
    need(("r", "range", band_h) in loops and ("t", "range", band_w) in loops and
         ("j", "range", 2) in loops and ("kw", "range", kw - 1) in loops and
         ("kh", "range", kh - 1) in loops and "for a, j in T.grid(4, 2):" in by["tir"].payload,
         "TIR output tile, staged band or ordered window reduction changed")
    source = by["compile_input"].payload
    expected_native_loops = (("r", band_h), ("t", band_w), ("j", 2),
                             ("kw", kw - 1), ("a", 4), ("j_1", 2), ("kh", kh - 1))
    expected_native_loops = tuple(x for x in expected_native_loops if x[1] > 1)
    need(tuple((x["variable"], x["extent"]) for x in maca["loops"]) == expected_native_loops,
         "lowered serial loop order/extents differ from the two-stage tile")
    neg_inf_type = "half_t" if dtype == "float16" else "bfloat16_t"
    need("v != v" in source and "run < v" in source and "v_1 != v_1" in source and
         "run_1 < v_1" in source and
         (not (padding[0] or padding[1]) or
          f"-platform::numeric_limits<{neg_inf_type}>::infinity()" in source) and
         "threadIdx.x" in source and "blockIdx.x" in source,
         "lowered NaN-propagating max, negative-infinity edge value or spatial coordinates changed")
    need(len(llvm["reachable"]) == 1 and
         sum("llvm.mxc.barrier" in x["callees"] for f in llvm["reachable"] for x in f["instructions"]) == 0 and
         resources["threads"] == 256 and resources["registers_per_thread"] > 0,
         "unexpected helper, synchronization or direct resource record")
    need(resources["dynamic_shared_memory_bytes"] == resources["static_shared_memory_bytes"] == 0 and
         not maca["shared"] and not maca["barrier_lines"] and
         host["bindings"] == (("out", "out", 0), ("x", "x", 1)) and
         host["public_order"] == (("x", 0), ("out", 1)),
         "unexpected shared/sync resource or host argument binding")
    need([v for _, v in host["launch_integers"]] == [tir["grid"][0], 256, 1, 1],
         "host launch differs from actual grid/block")
    need(by["source_hashes"].payload.get("src/tileops/kernels/pool/max_pool2d.py") ==
         by["maxpool2d_impl"].receipt.sha256,
         "source overlay differs from archived MaxPool2d implementation hash")
    profile.update({"band_hw": (band_h, band_w), "tir_sha256": _sha(by["tir"].payload)})
    if reference_required:
        need(FIXTURE.is_file(), "pinned MaxPool2d compiler fixture is missing")
        records = {x["tir_sha256"]: x for x in json.loads(FIXTURE.read_text()).get("records", ())}
        record = records.get(profile["tir_sha256"])
        expected_profile = json.loads(json.dumps({k: profile[k] for k in
                                  ("input_hw", "output_hw", "kernel", "stride", "padding", "dilation", "tile_hw", "band_hw")}))
        need(record is not None and record["profile"] == expected_profile,
             "compiler evidence is outside the registered MaxPool2d profiles")
        for key in PINNED:
            need(record["artifacts"].get(key) == by[key].receipt.sha256,
                 "compiler/source hash differs from static fixture: " + key)
    return data, profile
