"""Closed source and wrapper contract for the archived BatchNorm backward core.

All Python/TIR/MACA/LLVM inputs are parsed as data.  This module never imports
the archived TileOPs package, deserializes tensor payloads, or executes a
device kernel.
"""
import ast
import math
import re

from .parsers.static import UnsupportedSyntax
from .families.compiled import models
from .batch_norm_backward_native import describe as describe_native


def need(ok, message):
    if not ok:
        raise UnsupportedSyntax("closed BatchNorm backward: " + message)


def _method(text, cls, method):
    tree = ast.parse(text)
    owners = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls]
    need(len(owners) == 1, "frozen wrapper class is missing or ambiguous: " + cls)
    found = [n for n in owners[0].body if isinstance(n, ast.FunctionDef) and n.name == method]
    need(len(found) == 1, "frozen wrapper method is missing or ambiguous: " + cls + "." + method)
    return found[0]


def _same(node, expression):
    return ast.dump(node, include_attributes=False) == ast.dump(
        ast.parse(expression, mode="eval").body, include_attributes=False)


def _targets(node):
    if isinstance(node, ast.Assign):
        return node.targets
    if isinstance(node, ast.AnnAssign):
        return [node.target]
    return []


def _assigned(method, name):
    return [node.value for node in ast.walk(method)
            if isinstance(node, (ast.Assign, ast.AnnAssign)) and
            any(isinstance(target, ast.Name) and target.id == name
                for target in _targets(node))]


def _public_views(by, t, m, h, ll, resources):
    need(all(k in by for k in ("inputs", "wrapper_operator_leaf", "wrapper_kernel_leaf")),
         "public backward wrapper evidence is missing")
    tensors = {v["name"]: v for v in by["inputs"].payload["tensors"]}
    need(set(tensors) == {"dy", "x", "weight", "saved_mean", "saved_rstd"},
         "public backward input inventory differs")
    dy, x = tensors["dy"], tensors["x"]
    shape = tuple(x["shape"])
    need(shape in ((8, 64, 32, 32), (4, 128, 32, 32)) and tuple(dy["shape"]) == shape,
         "public dy/x shape or channel domain differs from the frozen backward support")
    c = shape[1]
    n, _, height, width = shape
    length = n * height * width
    core_dtype = t["buffers"]["x"]["dtype"]
    need(core_dtype in ("float16", "bfloat16") and dy["dtype"] == core_dtype and
         x["dtype"] == core_dtype and dy.get("actual_shape") == list(shape) and
         x.get("actual_shape") == list(shape) and
         dy.get("actual_dtype") == "torch." + core_dtype and
         x.get("actual_dtype") == "torch." + core_dtype,
         "actual dy/x dtype metadata conflicts")
    contiguous = tuple(math.prod(shape[i + 1:]) for i in range(len(shape)))
    need(tuple(dy["stride"]) == contiguous and tuple(x["stride"]) == contiguous,
         "public dy/x must be contiguous NCHW before the recorded wrapper materialization")
    for public, core in (("weight", "weight"), ("saved_mean", "mean"), ("saved_rstd", "rstd")):
        item = tensors[public]
        need(tuple(item["shape"]) == (c,) and tuple(item["stride"]) == (1,) and
             item["dtype"] == "float32" and item.get("actual_shape") == [c] and
             item.get("actual_dtype") == "torch.float32" and
             t["buffers"][core]["shape"] == (c,) and t["buffers"][core]["dtype"] == "float32",
             "channel-stat public/core identity, dtype or stride conflict: " + public)

    operator = by["wrapper_operator_leaf"].payload
    resolve = _method(operator, "BatchNormBwdOp", "_resolve_spec")
    resolve_nodes = list(ast.walk(resolve))
    need(any(isinstance(n, ast.Assign) and any(isinstance(q, ast.Name) and q.id == "C"
             for q in n.targets) and _same(n.value, "grad_out.shape[1]") for n in resolve_nodes) and
         any(isinstance(n, ast.Return) and _same(
             n.value, "(C, grad_out.numel() // C, grad_out.dtype)") for n in resolve_nodes),
         "operator channel count is not derived from public grad_out")
    eager = _method(operator, "BatchNormBwdOp", "_eager_forward")
    need([a.arg for a in eager.args.args] ==
         ["self", "grad_out", "x", "weight", "mean", "rstd"],
         "public backward positional ABI changed")
    calls = [n for n in ast.walk(eager) if isinstance(n, ast.Call) and
             isinstance(n.func, ast.Attribute) and n.func.attr == "kernel_for"]
    need(len(calls) == 1 and len(calls[0].args) == 3 and
         _same(calls[0].args[0], '"batch_norm_bwd"') and
         _same(calls[0].args[1], "(grad_out, x, weight, mean, rstd)") and
         _same(calls[0].args[2], "(C, L, dtype)"),
         "operator no longer routes the exact C/L/dtype and saved-stat inputs to batch_norm_bwd")

    kernel = by["wrapper_kernel_leaf"].payload
    init = _method(kernel, "BatchNormBwdKernel", "__init__")
    need(any(isinstance(n, ast.Assign) and any(isinstance(q, ast.Attribute) and
             isinstance(q.value, ast.Name) and q.value.id == "self" and q.attr == "C"
             for q in n.targets) and _same(n.value, "C") for n in ast.walk(init)) and
         any(isinstance(n, ast.Assign) and any(isinstance(q, ast.Attribute) and
             isinstance(q.value, ast.Name) and q.value.id == "self" and q.attr == "L"
             for q in n.targets) and _same(n.value, "L") for n in ast.walk(init)),
         "kernel constructor no longer retains public channel/reduction length")
    forward = _method(kernel, "BatchNormBwdKernel", "forward")
    forward_nodes = list(ast.walk(forward))
    need([a.arg for a in forward.args.args] ==
         ["self", "grad_out", "x", "weight", "mean", "rstd"],
         "kernel wrapper forward signature changed")
    for name in ("grad_weight", "grad_bias"):
        values = _assigned(forward, name)
        need(len(values) == 1 and isinstance(values[0], ast.Call) and
             _same(values[0].func, "torch.empty") and len(values[0].args) == 1 and
             _same(values[0].args[0], "self.C") and
             {kw.arg for kw in values[0].keywords} == {"device", "dtype"} and
             _same({kw.arg: kw.value for kw in values[0].keywords}["device"], "grad_out.device") and
             _same({kw.arg: kw.value for kw in values[0].keywords}["dtype"], "torch.float32"),
             "public " + name + " output must be a channel-sized FP32 tensor")
    to_major = _method(kernel, "BatchNormBwdKernel", "_to_channel_major")
    need(any(isinstance(n, ast.Return) and _same(
             n.value, "t.permute(1, 0, *range(2, t.ndim)).reshape(channels, -1).contiguous()")
             for n in ast.walk(to_major)),
         "backward input layout must use the archived channel-major materializing transform")
    from_major = _method(kernel, "BatchNormBwdKernel", "_from_channel_major")
    need(any(isinstance(n, ast.Return) and _same(
             n.value, "restored.permute(1, 0, *range(2, restored.ndim)).contiguous()")
             for n in ast.walk(from_major)) and
         any(isinstance(n, ast.Assign) and any(isinstance(q, ast.Name) and q.id == "restored"
             for q in n.targets) and _same(n.value, "t.reshape(channels, batch, *spatial)")
             for n in ast.walk(from_major)),
         "backward core output must be restored to public NCHW by the archived wrapper")
    to_major_calls = [n for n in forward_nodes if isinstance(n, ast.Call) and
                      isinstance(n.func, ast.Attribute) and n.func.attr == "_to_channel_major"]
    need(len(to_major_calls) == 2 and _same(to_major_calls[0].args[0], "grad_out") and
         _same(to_major_calls[1].args[0], "x"),
         "both public spatial inputs must be materialized into the core (C,L) layout")
    kernel_calls = [n for n in forward_nodes if isinstance(n, ast.Call) and
                    isinstance(n.func, ast.Call) and isinstance(n.func.func, ast.Attribute) and
                    n.func.func.attr == "kernel"]
    need(len(kernel_calls) == 1 and len(kernel_calls[0].args) == 7 and
         _same(kernel_calls[0].args[0], "self._to_channel_major(grad_out)") and
         _same(kernel_calls[0].args[1], "self._to_channel_major(x)") and
         all(_same(kernel_calls[0].args[i], name) for i, name in
             ((2, "weight"), (3, "mean"), (4, "rstd"), (5, "grad_weight"), (6, "grad_bias"))),
         "kernel argument order or core layout transform changed")
    returns = [n for n in forward_nodes if isinstance(n, ast.Return) and isinstance(n.value, ast.Tuple)]
    need(returns and len(returns[-1].value.elts) == 3 and
         _same(returns[-1].value.elts[0], "self._from_channel_major(grad_x, x.shape)") and
         _same(returns[-1].value.elts[1], "grad_weight") and
         _same(returns[-1].value.elts[2], "grad_bias"),
         "public gradient output order or restore transform changed")

    views = {}
    for public, core in (("dy", "grad_out"), ("x", "x")):
        item = tensors[public]
        views[public] = dict(item, strides=contiguous, core_buffer=core,
            view_kind="wrapper_materialized", source_roles=("wrapper_operator_leaf", "wrapper_kernel_leaf"),
            proof_locator="BatchNormBwdKernel._to_channel_major -> channel-major contiguous (C,L)",
            input_locator="/tensors/" + public, public_identity="public_input")
    for public, core in (("weight", "weight"), ("saved_mean", "mean"), ("saved_rstd", "rstd")):
        item = tensors[public]
        views[public] = dict(item, strides=tuple(item["stride"]), core_buffer=core,
            source_roles=("wrapper_operator_leaf", "wrapper_kernel_leaf"),
            proof_locator="BatchNormBwdOp channel tensor validation and contiguous core argument",
            input_locator="/tensors/" + public, public_identity="public_input")

    expected_parameters = ("grad_bias", "grad_out", "grad_weight", "grad_x", "mean", "rstd", "weight", "x")
    expected_bindings = (("grad_bias", "grad_bias", 0), ("grad_out", "grad_out", 1),
        ("grad_weight", "grad_weight", 2), ("grad_x", "grad_x", 3), ("mean", "mean", 4),
        ("rstd", "rstd", 5), ("weight", "weight", 6), ("x", "x", 7))
    need(m["parameters"] == expected_parameters and h["bindings"] == expected_bindings,
         "host packed pointer order differs from backward wrapper/TIR outputs")
    return views


def source_template(channels, length, dtype):
    return f'''@T.prim_func
def _bn_bwd(grad_out_handle: T.handle, x_handle: T.handle, weight_handle: T.handle, mean_handle: T.handle, rstd_handle: T.handle, grad_weight_handle: T.handle, grad_bias_handle: T.handle, grad_x_handle: T.handle):
    grad_out = T.match_buffer(grad_out_handle, ({channels}, {length}), "{dtype}", strides=({length}, 1))
    x = T.match_buffer(x_handle, ({channels}, {length}), "{dtype}", strides=({length}, 1))
    weight = T.match_buffer(weight_handle, ({channels},), strides=(1,))
    mean = T.match_buffer(mean_handle, ({channels},), strides=(1,))
    rstd = T.match_buffer(rstd_handle, ({channels},), strides=(1,))
    grad_weight = T.match_buffer(grad_weight_handle, ({channels},), strides=(1,))
    grad_bias = T.match_buffer(grad_bias_handle, ({channels},), strides=(1,))
    grad_x = T.match_buffer(grad_x_handle, ({channels}, {length}), "{dtype}", strides=({length}, 1))
    for bx in T.thread_binding({channels}, thread="blockIdx.x"):
        for tx in T.thread_binding(128, thread="threadIdx.x"):
            for ty in T.thread_binding(1, thread="threadIdx.y"):
                for tz in T.thread_binding(1, thread="threadIdx.z"):
                    with T.sblock("tilelang_root"):
                        T.reads()
                        T.writes()
                        go_shared = T.sblock_alloc_buffer((128,), "{dtype}", scope="shared.dyn")
                        x_shared = T.sblock_alloc_buffer((128,), "{dtype}", scope="shared.dyn")
                        do_frag = T.sblock_alloc_buffer((1, 128), scope="local.fragment")
                        do_xhat_frag = T.sblock_alloc_buffer((1, 128), scope="local.fragment")
                        sum_do = T.sblock_alloc_buffer((1,), scope="local.fragment")
                        sum_do_xhat = T.sblock_alloc_buffer((1,), scope="local.fragment")
                        mean_val: T.float32 = mean[bx]
                        rstd_val: T.float32 = rstd[bx]
                        w_val: T.float32 = weight[bx]
                        T.fill(T.region(do_frag[0, 0], 2, 1, 128), 0)
                        T.fill(T.region(do_xhat_frag[0, 0], 2, 1, 128), 0)
                        for l_tile in range({length // 128}):
                            for _i in T.parallel(1):
                                for j in T.parallel(128):
                                    go_val: T.float32 = T.Cast("float32", grad_out[bx, l_tile * 128 + j])
                                    x_hat: T.float32 = (T.Cast("float32", x[bx, l_tile * 128 + j]) - mean_val) * rstd_val
                                    do_frag[_i, j] = do_frag[_i, j] + go_val
                                    do_xhat_frag[_i, j] = do_xhat_frag[_i, j] + go_val * x_hat
                        T.reduce(T.region(do_frag[0, 0], 1, 1, 128), T.region(sum_do[0], 2, 1), "sum", 1, T.bool(True))
                        T.reduce(T.region(do_xhat_frag[0, 0], 1, 1, 128), T.region(sum_do_xhat[0], 2, 1), "sum", 1, T.bool(True))
                        grad_bias[bx] = sum_do[0]
                        grad_weight[bx] = sum_do_xhat[0]
                        w_rstd_over_L: T.float32 = w_val * rstd_val / T.float32({float(length)})
                        for l_tile in range({length // 128}):
                            for _i in T.parallel(1):
                                for j in T.parallel(128):
                                    go_val: T.float32 = T.Cast("float32", grad_out[bx, l_tile * 128 + j])
                                    x_hat: T.float32 = (T.Cast("float32", x[bx, l_tile * 128 + j]) - mean_val) * rstd_val
                                    gx: T.float32 = w_rstd_over_L * (T.float32({float(length)}) * go_val - sum_do[0] - x_hat * sum_do_xhat[0])
                                    grad_x[bx, l_tile * 128 + j] = T.Cast("{dtype}", gx)
'''


def validate_sources(bundle):
    need(bundle.status == "ready", "trusted archived compiler evidence is required")
    data = models(bundle, public_view_proof=_public_views)
    by, t, m, h, ll, resources = data
    need(set(k for k, v in t["buffers"].items() if v["scope"] == "global") ==
         {"grad_out", "x", "weight", "mean", "rstd", "grad_weight", "grad_bias", "grad_x"},
         "global backward core buffer inventory differs")
    tensors = {v["name"]: v for v in by["inputs"].payload["tensors"]}
    shape = tuple(tensors["x"]["shape"])
    n, channels, height, width = shape
    length = n * height * width
    dtype = tensors["x"]["dtype"]
    need((channels, length) in ((64, 8192), (128, 4096)) and
         t["buffers"]["x"]["shape"] == (channels, length) and
         t["buffers"]["grad_out"]["shape"] == (channels, length) and
         t["buffers"]["grad_x"]["shape"] == (channels, length) and
         dtype in ("float16", "bfloat16"),
         "original CxL backward source layout is outside the closed family")
    expected_tir = ast.parse(source_template(channels, length, dtype))
    need(ast.dump(t["tree"], include_attributes=False) ==
         ast.dump(expected_tir, include_attributes=False),
         "complete TIR backward formula/control/address/buffer template conflict")
    need(by["compile_input"].payload == by["generated"].payload,
         "actual compile_input differs from generated backward source")
    need(m["symbol"] == "_bn_bwd_kernel" and m["threads"] == 128 and
         t["grid"] == (channels, 1, 1) and t["block"] == (128, 1, 1) and
         tuple(resources["grid_" + k] for k in "xyz") == t["grid"] and
         tuple(resources["block_" + k] for k in "xyz") == t["block"],
         "backward core symbol/launch differs from actual configuration")
    need(resources["dynamic_shared_memory_bytes"] == 512, "AllReduce dynamic shared extent")
    from .shared_layout import validate_layout
    validate_layout(t,m,resources,by["compile_input"].payload,{"workspace":0,"workspace_1":0})
    need({v["variable"]: v["extent"] for v in m["loops"]} ==
         {"l_tile": length // 128, "l_tile_1": length // 128},
         "actual MACA backward loops differ from source serial tiles")
    maca = by["compile_input"].payload
    compact = re.sub(r"\s+", "", maca)
    need(len(re.findall(r"AllReduce<\s*tl::SumOp\s*,\s*128\s*,\s*1\s*,\s*0\s*>::run", maca)) == 2 and
         maca.count("__syncthreads()") == 1 and
         "workspace=((void*)((char*)buf_dyn_shmem+0));" in compact and
         "workspace_1=((void*)((char*)buf_dyn_shmem+0));" in compact,
         "MACA must contain both 128-thread sum helpers and the single shared-workspace reuse barrier")
    for fragment in (
        "do_frag[0]=(do_frag[0]+go_val);",
        "do_xhat_frag[0]=(do_xhat_frag[0]+(go_val*x_hat));",
        "x_hat=((((float)x[",
        "grad_bias[((int)blockIdx.x)]=sum_do[0];",
        "grad_weight[((int)blockIdx.x)]=sum_do_xhat[0];",
        "grad_x[",
        "sum_do_xhat[0]",
    ):
        need(fragment in compact, "actual MACA backward semantic fragment missing: " + fragment)
    codec = {"float16": "half_t", "bfloat16": "bfloat16_t"}[dtype]
    compact_no_comments = re.sub(r"\s+", "", re.sub(r"/\*.*?\*/", "", maca, flags=re.S))
    reciprocal = "0x1p+" + str(int(math.log2(length))) + "f"
    need("sum_do[0]=tl::AllReduce<tl::SumOp,128,1,0>::run(sum_do[0],(&(((float*)workspace_1)[0])));" in compact_no_comments and
         "sum_do_xhat[0]=tl::AllReduce<tl::SumOp,128,1,0>::run(sum_do_xhat[0],(&(((float*)workspace)[0])));" in compact_no_comments,
         "the first/second collective inputs and shared-workspace order differ from TIR reductions")
    expected_gx = ("floatgx=(((w_val*rstd_val)/" + reciprocal + ")*(((" + reciprocal +
        "*go_val_1)-sum_do[0])-(x_hat_1*sum_do_xhat[0])));")
    need(expected_gx in compact_no_comments and
         ("grad_x[" in compact_no_comments) and
         re.search(r"grad_x\[[^;]+\]=\(\(" + re.escape(codec) + r"\)gx\);", compact_no_comments),
         "MACA FP32 grad_x formula, channel reductions, denominator or storage codec differs")
    need(codec + "* __restrict__ grad_x" in maca and
         "const " + codec + "* __restrict__ grad_out" in maca and
         "const " + codec + "* __restrict__ x" in maca,
         "actual backward storage codec differs from TIR/public metadata")
    need(by["environment"].payload.get("tilelang_version") == "0.1.13+maca.gitee99db66" and
         "LLVM version 19.1.3" in by["extraction"].payload["tools"]["dis"]["version"],
         "compiler version is outside the registered support domain")
    need(len(ll["reachable"]) == 1 and ll["reachable"][0]["symbol"] == m["symbol"] and
         '"target-cpu"="xcore1000"' in by["llvm"].payload,
         "exactly one archived xcore1000 backward core is required")
    native = describe_native(ll, m["parameters"], dtype, length)
    return data, {"channels": channels, "length": length, "tiles": length // 128,
        "dtype": dtype, "shape": shape, "spatial": height * width,
        "public_views": t["public_views"], "native": native}
