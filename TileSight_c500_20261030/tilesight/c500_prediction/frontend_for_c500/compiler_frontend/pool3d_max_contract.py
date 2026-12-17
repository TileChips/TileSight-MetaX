"""Closed evidence contract for the archived MaxPool3d scalar tile family.

The contract is deliberately limited to the four measured S1/S2 FP16/BF16
configurations. It parses archived compiler artifacts and wrapper text as
static data; it never imports or executes either source tree.
"""
import ast
import json
from .contract_paths import CONTRACTS_DIR

from .additive_contract import c_tokens
from .families.compiled import models
from .parsers.static import UnsupportedSyntax, literal, name, tir_model
from .prod_contract import native_graph

RULE = "m2.max_pool3d_scalar_tile/1"


def need(condition, message):
    if not condition:
        raise UnsupportedSyntax("MaxPool3d: " + message)


def _find_function(tree, name):
    found = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name]
    need(len(found) == 1, "archived wrapper function " + name + " is missing or ambiguous")
    return found[0]


def _public_view_proof(by, tir, maca, host, llvm, resources):
    """Prove NCDHW public input <-> contiguous NC-DHW compiled view."""
    need("pool3d_kernel" in by and "wrapper_operator_leaf" in by,
         "archived MaxPool3d kernel and operator source snapshots are required")
    source_hashes = by["source_hashes"].payload
    for key, artifact in (("src/tileops/kernels/pool/max_pool3d.py", by["pool3d_kernel"]),
                          ("src/tileops/ops/pool.py", by["wrapper_operator_leaf"])):
        need(source_hashes.get(key) == artifact.receipt.sha256,
             "wrapper source snapshot does not match the compile-recorded source hash: " + key)

    operator_tree = ast.parse(by["wrapper_operator_leaf"].payload)
    cls = [n for n in operator_tree.body if isinstance(n, ast.ClassDef) and n.name == "MaxPool3dFwdOp"]
    need(len(cls) == 1, "public entry is not the archived MaxPool3dFwdOp")
    class_text = ast.dump(cls[0], include_attributes=False)
    need("MaxPool3dKernel" in class_text and "max_pool3d_kernel" in class_text and
         "MaxPool3dIndicesFwdOp" not in cls[0].name,
         "public operator does not select the non-index MaxPool3d kernel")

    kernel_tree = ast.parse(by["pool3d_kernel"].payload)
    launch = _find_function(kernel_tree, "_launch_max_pool3d")
    returns = [n for n in launch.body if isinstance(n, ast.Return)]
    expected = ast.parse(
        "kernel(x.reshape(n * c_in, d_in, h_in, w_in)).view(n, c_in, out_d, out_h, out_w)",
        mode="eval").body
    need(len(returns) == 1 and ast.dump(returns[0].value, include_attributes=False) ==
         ast.dump(expected, include_attributes=False),
         "public NCDHW flatten/output-view relation differs from the archived wrapper")

    invocation = by["invocation"].payload
    need(invocation.get("op") == "tileops.ops.pool.MaxPool3dFwdOp",
         "actual invocation selected a different operator")
    params = invocation.get("constructor", {})
    need(tuple(params.get("padding", ())) == (0, 0, 0) and
         tuple(params.get("dilation", ())) == (1, 1, 1),
         "actual MaxPool3d constructor leaves the admitted no-padding/unit-dilation domain")
    inputs = by["inputs"].payload.get("tensors", ())
    need(len(inputs) == 1 and inputs[0].get("name") == "x", "one actual public input tensor is required")
    tensor = inputs[0]
    public_shape = tuple(tensor.get("shape", ()))
    public_strides = tuple(tensor.get("stride", ()))
    need(len(public_shape) == 5 and public_shape[0] * public_shape[1] == tir["buffers"]["x"]["shape"][0] and
         public_shape[2:] == tuple(tir["buffers"]["x"]["shape"][1:]),
         "public NCDHW dimensions do not flatten to the compiled NC-DHW input")
    expected_strides = tuple(__import__("math").prod(public_shape[i + 1:])
                             for i in range(len(public_shape)))
    need(public_strides == expected_strides and tensor.get("dtype") == tir["buffers"]["x"]["dtype"],
         "public input is not the contiguous same-dtype view required by the archived reshape")
    return {"x": {"name": "x", "shape": public_shape, "dtype": tensor["dtype"], "strides": public_strides,
                   "core_buffer": "x", "view_kind": "contiguous_alias",
                   "public_identity": "public_input", "source_roles":
                   ("inputs", "wrapper_operator_leaf", "pool3d_kernel"),
                   "input_locator": "/tensors/0",
                   "proof_locator": "_launch_max_pool3d reshape(...).view(...)"}}


def _tir_template(rows, depth, height, width, out_depth, out_height, out_width,
                  dtype, kernel, stride, grid):
    kd, kh, kw = kernel
    sd, sh, sw = stride
    depth_row = f"depth_row: T.int32 = plane_row // {out_height}"
    oh = f"oh: T.int32 = plane_row - depth_row * {out_height}"
    row = f"row: T.int32 = depth_row // {out_depth}"
    if sd == 1:
        depth_coord = f"front: T.int32 = depth_row - row * {out_depth}"
        front = "front"
        output_depth = "front"
        id_expr = "front + kd"
    else:
        depth_coord = (f"od: T.int32 = depth_row - row * {out_depth}\n"
                       f"                            front: T.int32 = od * {sd}")
        front = "front"
        output_depth = "od"
        id_expr = "front + kd"
    return f'''@T.prim_func
def _max_pool3d_main(x_handle: T.handle, out_handle: T.handle):
    x = T.match_buffer(x_handle, ({rows}, {depth}, {height}, {width}), "{dtype}", strides=({depth*height*width}, {height*width}, {width}, 1))
    out = T.match_buffer(out_handle, ({rows}, {out_depth}, {out_height}, {out_width}), "{dtype}", strides=({out_depth*out_height*out_width}, {out_height*out_width}, {out_width}, 1))
    # with T.sblock("root"):
    for bx in T.thread_binding({grid}, thread="blockIdx.x"):
        for tx in T.thread_binding(128, thread="threadIdx.x"):
            for ty in T.thread_binding(1, thread="threadIdx.y"):
                for tz in T.thread_binding(1, thread="threadIdx.z"):
                    with T.sblock("tilelang_root"):
                        T.reads()
                        T.writes()
                        run = T.sblock_alloc_buffer((1,), scope="local.var")
                        for i in T.parallel(512):
                            idx: T.int32 = bx * 512 + i
                            plane_row: T.int32 = idx // {out_width}
                            ow: T.int32 = idx - plane_row * {out_width}
                            {depth_row}
                            {oh}
                            {row}
                            {depth_coord}
                            top: T.int32 = oh * {sh}
                            left: T.int32 = ow * {sw}
                            run[0] = T.infinity("float") * T.float32(-1.0)
                            for kd, kh, kw in T.grid({kd}, {kh}, {kw}):
                                id_: T.int32 = {id_expr}
                                ih: T.int32 = top + kh
                                iw: T.int32 = left + kw
                                v: T.float32 = T.Cast("float32", x[row, id_, ih, iw])
                                run[0] = T.if_then_else(T.isnan(v) or v > run[0], v, run[0])
                            out[row, {output_depth}, oh, ow] = T.Cast("{dtype}", run[0])
'''


def _fixture_path(profile):
    tag = "fp16" if profile["dtype"] == "float16" else "bf16"
    return (CONTRACTS_DIR /
            f"max_pool3d_{profile['input_depth']}_{profile['input_spatial']}_{tag}.json")


def validate_sources(bundle, reference_required=True):
    need(bundle.status == "ready", "reader did not admit the selected compiler evidence")
    by = {a.role: a for a in bundle.artifacts}
    by.update({a.id: a for a in bundle.artifacts})
    required = ("tir", "compile_input", "generated", "llvm", "host", "actual_config",
                "inputs", "invocation", "binary", "environment", "extraction",
                "resolved", "source_hashes", "wrapper_operator_leaf", "pool3d_kernel")
    need(all(k in by for k in required), "required MaxPool3d compiler/wrapper evidence is missing")
    need(by["compile_input"].payload == by["generated"].payload,
         "actual compile_input and generated MACA source differ")
    data = models(bundle, public_view_proof=_public_view_proof)
    by, tir, maca, host, llvm, resources = data
    public = tir["public_views"]["x"]
    inputs = by["inputs"].payload["tensors"]
    n, channels, input_depth, input_height, input_width = tuple(inputs[0]["shape"])
    rows = n * channels
    core_x, core_out = tir["buffers"]["x"], tir["buffers"]["out"]
    need(tuple(core_x["shape"]) == (rows, input_depth, input_height, input_width),
         "compiled x shape conflicts with the actual public NCDHW tensor")
    need(core_x["dtype"] in ("float16", "bfloat16") and core_out["dtype"] == core_x["dtype"],
         "storage type outside the registered FP16/BF16 path")
    params = by["invocation"].payload["constructor"]
    stride = tuple(params.get("stride", ()))
    grid_loops = [node for node in ast.walk(tir["tree"])
                  if isinstance(node, ast.For) and isinstance(node.iter, ast.Call) and
                  name(node.iter.func).split(".")[-1] == "grid"]
    need(len(grid_loops) == 1 and len(grid_loops[0].iter.args) == 3,
         "one compiled three-axis T.grid window must be present")
    kernel = tuple(literal(x) for x in grid_loops[0].iter.args)
    need(len(stride) == 3, "actual 3D stride tuple is required")
    need(tuple(params.get("padding", ())) == (0, 0, 0) and tuple(params.get("dilation", ())) == (1, 1, 1),
         "actual invocation outside no-padding/unit-dilation support")
    need((kernel, stride) in (((1, 2, 2), (1, 2, 2)), ((2, 2, 2), (2, 2, 2))),
         "actual invocation outside the two archived MaxPool3d configurations")
    out_depth, out_height, out_width = tuple(core_out["shape"][1:])
    expected = tuple((size - window) // step + 1
                     for size, window, step in zip((input_depth, input_height, input_width), kernel, stride))
    need(expected == (out_depth, out_height, out_width), "compiled output geometry conflicts with the actual constructor")
    need(all((out_dim - 1) * step + window <= size
             for out_dim, step, window, size in zip(expected, stride, kernel,
                                                    (input_depth, input_height, input_width))),
         "a window reaches the source edge and needs a separately registered mask rule")
    total = rows * out_depth * out_height * out_width
    need(total % 512 == 0, "original output tile is not an integral 512-value domain")
    grid = (total // 512, 1, 1)
    need(tir["grid"] == grid and tir["block"] == (128, 1, 1) and maca["threads"] == 128,
         "actual TIR/MACA launch differs from the 128-thread by 512-output tile")
    need(tuple(resources["grid_" + a] for a in "xyz") == grid and
         tuple(resources["block_" + a] for a in "xyz") == (128, 1, 1) and
         resources["dynamic_shared_memory_bytes"] == resources["static_shared_memory_bytes"] == 0 and
         not maca["shared"] and not maca["barrier_lines"],
         "direct launch/resource record contains unmodeled shared memory or synchronization")
    expected_loops = ([ ("i", 4) ] + ([ ("kd", kernel[0]) ] if kernel[0] > 1 else []) +
                      [("kh", kernel[1]), ("kw", kernel[2])])
    need([(x["variable"], x["extent"]) for x in maca["loops"]] == expected_loops,
         "native output/tap loop schedule differs from the registered tile")
    launch_values = [grid[0], 128, 1, 1]
    need(host["bindings"] == (("out", "out", 0), ("x", "x", 1)) and
         host["public_order"] == (("x", 0), ("out", 1)) and
         [v for _, v in host["launch_integers"]] == launch_values,
         "actual public/core argument binding or launch dimensions conflict")
    need(by["environment"].payload.get("tilelang_version") == "0.1.13+maca.gitee99db66" and
         "LLVM version 19.1.3" in by["extraction"].payload["tools"]["dis"]["version"] and
         '"target-cpu"="xcore1000"' in by["llvm"].payload,
         "compiler/target version is outside this registered family")
    need(len(llvm["reachable"]) == 1, "unregistered reachable helper in MaxPool3d core")
    dtype = core_x["dtype"]
    profile = {"rows": rows, "public_shape": tuple(inputs[0]["shape"]),
               "input_depth": input_depth, "input_spatial": input_height,
               "output_depth": out_depth, "output_spatial": out_height,
               "input_width": input_width, "output_width": out_width,
               "dtype": dtype, "grid": grid, "threads": 128,
               "window": kernel, "stride": stride, "block_outputs": 512}
    profile["window_source"] = "compiled TIR T.grid; invocation artifact omitted kernel_size"
    profile["invocation_kernel_size"] = "unknown"
    profile["invocation_ceil_mode"] = by["invocation"].payload["constructor"].get(
        "ceil_mode", "unknown_not_recorded")
    need(tuple(by["invocation"].payload["constructor"].get("padding", ())) == (0, 0, 0) and
         expected == tuple((size - window) // step + 1 for size, window, step in
                           zip((input_depth, input_height, input_width), kernel, stride)),
         "observed compiled output is outside the declared floor geometry")
    need(input_height == input_width and out_height == out_width,
         "registered profile requires square spatial dimensions")
    expected_tir = _tir_template(rows, input_depth, input_height, input_width,
                                 out_depth, out_height, out_width, dtype, kernel, stride, grid[0])
    need(ast.dump(tir["tree"], include_attributes=False) ==
         ast.dump(ast.parse(expected_tir), include_attributes=False),
         "full TIR statement/math/domain/address template conflicts with MaxPool3d contract")
    if reference_required:
        path = _fixture_path(profile)
        need(path.is_file(), "reviewed compiler source/LLVM fixture is missing")
        fixture = json.loads(path.read_text())
        expected_profile = {k: profile[k] for k in
                            ("rows", "input_depth", "input_spatial", "output_depth",
                             "output_spatial", "dtype", "grid", "threads", "window",
                             "stride", "block_outputs")}
        expected_profile["grid"] = list(expected_profile["grid"])
        expected_profile["window"] = list(expected_profile["window"])
        expected_profile["stride"] = list(expected_profile["stride"])
        need(fixture.get("schema") == "ts-c500.max_pool3d-compiler-contract/1" and
             fixture.get("profile") == expected_profile,
             "compiler fixture does not match the parsed launch/type/shape signature")
        need(c_tokens(by["compile_input"].payload, maca["symbol"]) == fixture["C_tokens"],
             "complete MACA math/control/address source graph conflicts with its fixture")
        need(native_graph(llvm["reachable"][0]) == fixture["native_graph"],
             "complete LLVM typed SSA/CFG/address graph conflicts with its fixture")
    return data, profile


def source_template_for_fixture(profile):
    """Expose only the profile keys needed for fixture reports/tests."""
    return {k: profile[k] for k in ("rows", "input_depth", "input_spatial", "output_depth",
                                    "output_spatial", "dtype", "grid", "threads", "window",
                                    "stride", "block_outputs")}
