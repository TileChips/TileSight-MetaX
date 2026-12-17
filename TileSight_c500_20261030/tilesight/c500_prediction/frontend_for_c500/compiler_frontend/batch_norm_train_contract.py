"""Closed static contract for the archived training BatchNorm forward core.

The Python wrappers are parsed as data.  This contract never imports the
archived TileOPs code, opens a tensor payload, or executes the device kernel.
"""
import ast
import math
import re

from .parsers.static import UnsupportedSyntax
from .families.compiled import DT, models as compiled_models
from .closed_sqrt import match_helpers


def need(ok, message):
    if not ok:
        raise UnsupportedSyntax("closed BatchNorm training forward: " + message)


def _method(text, cls, method):
    tree = ast.parse(text)
    owners = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls]
    need(len(owners) == 1, "frozen wrapper class is missing or ambiguous: " + cls)
    found = [n for n in owners[0].body if isinstance(n, ast.FunctionDef) and n.name == method]
    need(len(found) == 1, "frozen wrapper method is missing or ambiguous: " + cls + "." + method)
    return found[0]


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


def _same(node, expression):
    return ast.dump(node, include_attributes=False) == ast.dump(
        ast.parse(expression, mode="eval").body, include_attributes=False)


def _public_view_proof(by, t, m, h, ll, resources):
    need(all(k in by for k in ("inputs", "wrapper_operator_leaf", "wrapper_kernel_leaf")),
         "public training wrapper evidence is missing")
    tensors = {v["name"]: v for v in by["inputs"].payload["tensors"]}
    need(set(tensors) == {"x", "weight", "bias", "running_mean", "running_var"},
         "public input inventory differs from training forward")
    x = tensors["x"]
    shape = tuple(x["shape"])
    strides = tuple(x["stride"])
    channels = t["buffers"]["weight"]["shape"][0]
    need(shape in ((8, 64, 32, 32), (4, 128, 32, 32)) and shape[1] == channels,
         "public NCHW shape/channel association is outside the archived domain")
    need(x["dtype"] in ("float16", "bfloat16") and x.get("actual_shape") == list(shape) and
         x.get("actual_dtype") == "torch." + x["dtype"], "actual x metadata conflicts")
    need(strides == tuple(math.prod(shape[i + 1:]) for i in range(len(shape))),
         "training core input must be the frozen contiguous NCHW view")
    for name in ("weight", "bias", "running_mean", "running_var"):
        item = tensors[name]
        need(tuple(item["shape"]) == (channels,) and tuple(item["stride"]) == (1,) and
             item["dtype"] == "float32" and item.get("actual_shape") == [channels] and
             item.get("actual_dtype") == "torch.float32",
             "public channel parameter identity/dtype/stride conflict: " + name)

    operator = by["wrapper_operator_leaf"].payload
    eager = _method(operator, "BatchNormFwdOp", "_eager_forward")
    resolve = _method(operator, "BatchNormFwdOp", "_resolve_spec")
    resolve_channels = _assigned(resolve, "C")
    need(len(resolve_channels) == 1 and _same(resolve_channels[0], "x.shape[1]") and
         any(isinstance(n, ast.Return) and _same(n.value, "(C, L, x.dtype)")
             for n in ast.walk(resolve)),
         "public channel count is no longer derived from x.shape[1]")
    need([a.arg for a in eager.args.args] ==
         ["self", "x", "running_mean", "running_var", "weight", "bias"],
         "public training forward positional ABI changed")
    op_nodes = list(ast.walk(eager))
    kernel_calls = [n for n in op_nodes if isinstance(n, ast.Call) and
                    isinstance(n.func, ast.Attribute) and n.func.attr == "kernel_for"]
    need(len(kernel_calls) == 1 and len(kernel_calls[0].args) == 3 and
         _same(kernel_calls[0].args[0], "\"batch_norm_fwd\"") and
         _same(kernel_calls[0].args[1], "(x, running_mean, running_var, weight, bias)") and
         _same(kernel_calls[0].args[2], "(C, L, dtype, self.training, spatial)"),
         "public training forward no longer binds resolved C/L/dtype/training/spatial to the kernel")
    need(any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "copy_"
             for n in op_nodes), "conditional running-stat writeback path is absent")
    kernel = by["wrapper_kernel_leaf"].payload
    train = _method(kernel, "BatchNormFwdTrainKernel", "forward")
    init = _method(kernel, "BatchNormFwdTrainKernel", "__init__")
    train_nodes = list(ast.walk(train))
    need([a.arg for a in train.args.args] ==
         ["self", "x", "running_mean", "running_var", "weight", "bias"],
         "training kernel public call signature changed")
    for name in ("mean_out", "rstd_out"):
        values = _assigned(train, name)
        need(len(values) == 1 and isinstance(values[0], ast.Call) and
             _same(values[0].func, "torch.empty") and len(values[0].args) == 1 and
             _same(values[0].args[0], "self.C") and
             {kw.arg for kw in values[0].keywords} == {"device", "dtype"} and
             _same({kw.arg: kw.value for kw in values[0].keywords}["device"], "x.device") and
             _same({kw.arg: kw.value for kw in values[0].keywords}["dtype"], "torch.float32"),
             "private " + name + " must be a C-element FP32 output on the input device")
    need(sum(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and
             n.func.attr == "empty" for n in train_nodes) == 2 and
         any(isinstance(n, ast.Assign) and any(
             isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name) and
             target.value.id == "self" and target.attr == "C" for target in n.targets) and
             _same(n.value, "C") for n in ast.walk(init)) and
         any(isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and
             n.func.attr == "reshape" and n.args and isinstance(n.args[0], ast.Attribute) and
             n.args[0].attr == "shape" for n in train_nodes),
         "training C binding, exact output allocations, or public reshape are not proven")
    entry = _method(operator, "BatchNormFwdOp", "entry_for")
    need(any(isinstance(n, ast.Assign) and len(n.targets) == 1 and
             isinstance(n.targets[0], ast.Tuple) and
             [v.id for v in n.targets[0].elts if isinstance(v, ast.Name)] ==
             ["channels", "length", "dtype", "training", "spatial"] and
             _same(n.value, "call") for n in ast.walk(entry)) and
         any(isinstance(n, ast.If) and _same(n.test, "training") and any(
             isinstance(child, ast.Assign) and any(
                 isinstance(t, ast.Name) and t.id == "cls" for t in child.targets) and
             _same(child.value, 'self.kernel_map["fwd_train_kernel"]')
             for child in n.body) for n in ast.walk(entry)) and
         any(isinstance(n, ast.Call) and _same(n.func, "cls") and len(n.args) >= 3 and
             [_same(arg, expr) for arg, expr in zip(n.args[:3],
                                                    ("channels", "length", "dtype"))] ==
             [True, True, True] and any(kw.arg == "S" and _same(kw.value, "spatial")
                                       for kw in n.keywords) for n in ast.walk(entry)),
         "training dispatch no longer forwards the proven channel/length/dtype to its kernel")
    returns = [n for n in ast.walk(train) if isinstance(n, ast.Return) and isinstance(n.value, ast.Tuple)]
    need(returns and any(isinstance(n, ast.Name) and n.id == "mean_out" for n in ast.walk(returns[-1])) and
         any(isinstance(n, ast.Name) and n.id == "rstd_out" for n in ast.walk(returns[-1])),
         "training private mean/rstd outputs are not tied to the core wrapper")
    need(m["parameters"] ==
         ("bias", "mean_out", "rstd_out", "running_mean", "running_var", "weight", "x", "y") and
         h["bindings"] == (("bias", "bias", 0), ("mean_out", "mean_out", 1),
                           ("rstd_out", "rstd_out", 2), ("running_mean", "running_mean", 3),
                           ("running_var", "running_var", 4), ("weight", "weight", 5),
                           ("x", "x", 6), ("y", "y", 7)),
         "actual host packed pointer order differs from the frozen training wrapper")
    views = {
        "x": dict(x, strides=strides,
                  source_roles=("wrapper_operator_leaf", "wrapper_kernel_leaf"),
                  proof_locator="BatchNormFwdOp training call -> contiguous flat kernel view",
                  input_locator="/tensors/x"),
        "y": {"name": "y", "shape": shape, "dtype": x["dtype"],
              "stride": strides, "strides": strides,
              "source_roles": ("wrapper_operator_leaf", "wrapper_kernel_leaf"),
              "proof_locator": "BatchNormFwdTrainKernel returns y.reshape(x.shape)",
              "input_locator": "/tensors/x through training kernel return",
              "public_identity": "public_output"},
    }
    return views


def source_template(elements, channels, dtype, tiles, count):
    return f'''@T.prim_func
def _bn_fwd_train(x_handle: T.handle, weight_handle: T.handle, bias_handle: T.handle, running_mean_handle: T.handle, running_var_handle: T.handle, mean_out_handle: T.handle, rstd_out_handle: T.handle, y_handle: T.handle):
    x = T.match_buffer(x_handle, ({elements},), "{dtype}", strides=(1,))
    weight = T.match_buffer(weight_handle, ({channels},), strides=(1,))
    bias = T.match_buffer(bias_handle, ({channels},), strides=(1,))
    running_mean = T.match_buffer(running_mean_handle, ({channels},), strides=(1,))
    running_var = T.match_buffer(running_var_handle, ({channels},), strides=(1,))
    mean_out = T.match_buffer(mean_out_handle, ({channels},), strides=(1,))
    rstd_out = T.match_buffer(rstd_out_handle, ({channels},), strides=(1,))
    y = T.match_buffer(y_handle, ({elements},), "{dtype}", strides=(1,))
    for bx in T.thread_binding({channels}, thread="blockIdx.x"):
        for tx in T.thread_binding(128, thread="threadIdx.x"):
            for ty in T.thread_binding(1, thread="threadIdx.y"):
                for tz in T.thread_binding(1, thread="threadIdx.z"):
                    with T.sblock("tilelang_root"):
                        T.reads()
                        T.writes()
                        x_shared = T.sblock_alloc_buffer((128,), "{dtype}", scope="shared.dyn")
                        xsum_frag = T.sblock_alloc_buffer((1, 128), scope="local.fragment")
                        xsq_frag = T.sblock_alloc_buffer((1, 128), scope="local.fragment")
                        sum_result = T.sblock_alloc_buffer((1,), scope="local.fragment")
                        sq_result = T.sblock_alloc_buffer((1,), scope="local.fragment")
                        T.fill(T.region(xsum_frag[0, 0], 2, 1, 128), 0)
                        T.fill(T.region(xsq_frag[0, 0], 2, 1, 128), 0)
                        for l_tile in range({tiles}):
                            for _i in T.parallel(1):
                                for j in T.parallel(128):
                                    l: T.int32 = l_tile * 128 + j
                                    xval: T.float32 = T.Cast("float32", x[l // 1024 * {channels * 1024} + bx * 1024 + l % 1024])
                                    xsum_frag[_i, j] = xsum_frag[_i, j] + xval
                                    xsq_frag[_i, j] = xsq_frag[_i, j] + xval * xval
                        T.reduce(T.region(xsum_frag[0, 0], 1, 1, 128), T.region(sum_result[0], 2, 1), "sum", 1, T.bool(True))
                        T.reduce(T.region(xsq_frag[0, 0], 1, 1, 128), T.region(sq_result[0], 2, 1), "sum", 1, T.bool(True))
                        mean_val: T.float32 = sum_result[0] / T.float32({float(count)})
                        var_val: T.float32 = sq_result[0] / T.float32({float(count)}) - mean_val * mean_val
                        rstd_val: T.float32 = T.float32(1.0) / T.sqrt(var_val + T.float32(1.0000000000000001e-05))
                        mean_out[bx] = mean_val
                        rstd_out[bx] = rstd_val
                        mom: T.float32 = T.float32(0.10000000000000001)
                        unbiased_var: T.float32 = var_val * T.float32({float(count)}) / T.float32({float(count - 1)})
                        if tx == 0:
                            running_mean[bx] = (T.float32(1.0) - mom) * running_mean[bx] + mom * mean_val
                            running_var[bx] = (T.float32(1.0) - mom) * running_var[bx] + mom * unbiased_var
                        for l_tile in range({tiles}):
                            for _i in T.parallel(1):
                                for j in T.parallel(128):
                                    l: T.int32 = l_tile * 128 + j
                                    flat: T.int32 = l // 1024 * {channels * 1024} + bx * 1024 + l % 1024
                                    xval: T.float32 = T.Cast("float32", x[flat])
                                    y[flat] = T.Cast("{dtype}", weight[bx] * (xval - mean_val) * rstd_val + bias[bx])
'''


def validate_sources(bundle, reference_required=True):
    need(bundle.status == "ready", "trusted compiler evidence is required")
    data = compiled_models(bundle, public_view_proof=_public_view_proof)
    by, t, m, h, ll, resources = data
    need(set(k for k, v in t["buffers"].items() if v["scope"] == "global") ==
         {"x", "weight", "bias", "running_mean", "running_var", "mean_out", "rstd_out", "y"},
         "global buffer inventory differs from training forward")
    x = t["buffers"]["x"]
    channels = t["buffers"]["weight"]["shape"][0]
    dtype = x["dtype"]
    public_x = next(v for v in by["inputs"].payload["tensors"] if v["name"] == "x")
    n, c, height, width = tuple(public_x["shape"])
    count = n * height * width
    tiles = count // 128
    need((c, n, height, width) in ((64, 8, 32, 32), (128, 4, 32, 32)) and
         channels == c and x["shape"] == (n * c * height * width,) and
         dtype in ("float16", "bfloat16"), "original public shape/data type is outside the closed family")
    need(ast.dump(t["tree"], include_attributes=False) == ast.dump(ast.parse(
         source_template(x["shape"][0], c, dtype, tiles, count)), include_attributes=False),
         "complete TIR mathematical/control/address/buffer template conflict")
    need(by["compile_input"].payload == by["generated"].payload,
         "actual compile_input and generated MACA differ")
    maca = by["compile_input"].payload
    symbol = m["symbol"]
    need(symbol == "_bn_fwd_train_kernel" and m["threads"] == 128 and
         t["grid"] == (c, 1, 1) and t["block"] == (128, 1, 1) and
         tuple(resources["grid_" + k] for k in "xyz") == t["grid"] and
         tuple(resources["block_" + k] for k in "xyz") == t["block"],
         "actual core symbol/grid/block differs from recorded launch")
    need(resources["dynamic_shared_memory_bytes"] == 512, "AllReduce dynamic shared extent")
    from .shared_layout import validate_layout
    validate_layout(t,m,resources,maca,{"workspace":0,"workspace_1":0})
    need({v["variable"]: v["extent"] for v in m["loops"]} ==
         {"l_tile": tiles, "l_tile_1": tiles}, "actual MACA input/output loop extents differ")
    need(len(re.findall(r"AllReduce<\s*tl::SumOp\s*,\s*128\s*,\s*1\s*,\s*0\s*>::run", maca)) == 2 and
         maca.count("__syncthreads()") == 1 and "if (((int)threadIdx.x) == 0)" in maca,
         "actual MACA must contain two FP32 sum helpers, their source barrier, and one thread-zero update")
    compact = re.sub(r"\s+", "", maca)
    for fragment in (
        "xsum_frag[0]=(xsum_frag[0]+xval);",
        "xsq_frag[0]=(xsq_frag[0]+(xval*xval));",
        f"sum_result[0]=(sum_result[0]+xsum_frag[0]);",
        f"sq_result[0]=(sq_result[0]+xsq_frag[0]);",
        f"mean_val=(sum_result[0]/0x1p+{int(math.log2(count))}f",
        "var_val=((sq_result[0]/",
        "mean_out[((int)blockIdx.x)]=mean_val;",
        "rstd_out[((int)blockIdx.x)]=",
        "running_mean[((int)blockIdx.x)]=",
        "running_var[((int)blockIdx.x)]=",
        "sqrtf((var_val+",
        "0x1.4f8b588e368f1p-17f",
        "0x1.999999999999ap-4f",
        "weight[((int)blockIdx.x)]",
        "bias[((int)blockIdx.x)]",
    ):
        need(fragment in compact, "actual MACA semantic fragment missing: " + fragment)
    if dtype == "float16":
        storage = "half_t"
    else:
        storage = "bfloat16_t"
    need(storage + "* __restrict__ y" in maca and "const " + storage + "* __restrict__ x" in maca,
         "actual MACA storage codec differs from TIR/input metadata")
    need(by["environment"].payload.get("tilelang_version") == "0.1.13+maca.gitee99db66" and
         "LLVM version 19.1.3" in by["extraction"].payload["tools"]["dis"]["version"],
         "compiler version is outside the registered support domain")
    fn_list = ll["reachable"]
    need(len(fn_list) == 1 and fn_list[0]["symbol"] == symbol,
         "exactly one reachable training core is required")
    fn = fn_list[0]
    native = [i for f in fn_list for i in f["instructions"]]
    barriers = [i for i in native if "llvm.mxc.barrier" in i["callees"]]
    calls = [callee for i in native for callee in i["callees"]]
    x_loads = [i for i in native if i["opcode"] == "load" and "addrspace(4)" in i["text"]]
    unroll = len(x_loads) // 2
    need(len(x_loads) == 2 * unroll and unroll in (8, 32),
         "input/output load multiplicity does not prove the registered 8x/32x LLVM unroll")
    need(len(barriers) == 5 and calls.count("llvm.mxc.bsm.bpermute") == 4 and
         calls.count("llvm.mxc.update.shfl.i32") == 10 and
         calls.count("llvm.mxc.mbcnt.lo") == 4 and calls.count("llvm.mxc.mbcnt.hi") == 4,
         "actual LLVM AllReduce 128 thread tree/synchronization does not match the closed macro")
    # The compiler shares the complete sqrtf correction DAG but retains two
    # identical kindof/select sites for the two source quotient consumers.
    # Keep both sites as real work; verify their inputs, outputs and fdiv
    # consumers independently, then ask the closed helper checker to validate
    # the shared DAG with either one wrapper site removed.
    kindofs = [i for i in native if "llvm.mxc.kindof.f32.i32" in i["callees"]]
    need(calls.count("llvm.sqrt.f32") == 1 and calls.count("llvm.fma.f32") == 2 and
         len(kindofs) == 2 and calls.count("llvm.mxc.kindof.f32.i32") == 2,
         "training sqrt lowering must have one shared closed DAG and two retained classification sites")
    need(all(len(i["operands"]) == 1 and re.search(r",\s*i32\s+608\)", i["text"])
             for i in kindofs) and kindofs[0]["operands"] == kindofs[1]["operands"],
         "the two classification sites must consume the same sqrt input with the registered public mask")
    selectors = []
    for call in kindofs:
        matches = [i for i in native if i["opcode"] == "select" and
                   len(i["operands"]) == 3 and i["operands"][0] == call["result"]]
        need(len(matches) == 1, "each classification site must control exactly one typed select")
        selectors.append(matches[0])
    need(selectors[0]["operands"][1:] == selectors[1]["operands"][1:],
         "repeated classification selects must retain the same true/false value arms")
    for select in selectors:
        consumers = [i for i in native if select["result"] in i["operands"]]
        need(len(consumers) == 1 and consumers[0]["opcode"] == "fdiv",
             "each repeated classification result must feed its own division consumer")
    closed_shared_dag = False
    for call, select in zip(kindofs, selectors):
        filtered = dict(fn, instructions=[i for i in fn["instructions"]
                                          if i["result"] not in {call["result"], select["result"]}])
        try:
            helper_matches = match_helpers(filtered)
        except ValueError:
            continue
        if (len(helper_matches) == 1 and
                call["operands"][0] in helper_matches[0]["covered_ssa"]):
            closed_shared_dag = True
            break
    need(closed_shared_dag,
         "the single shared correction DAG must match the closed SDK helper exactly")
    branch_sites = [i for i in native if i["opcode"] == "br" and len(i["successors"]) == 2]
    need(len(branch_sites) in (1, 3), "unexpected control flow outside the two fixed tile loops and thread-zero update")
    f = {"channels": c, "elements": x["shape"][0], "dtype": dtype, "n": n,
         "count": count, "tiles": tiles, "unroll": unroll, "height": height,
         "width": width, "original_public_shape": tuple(public_x["shape"]),
         "grid": t["grid"], "block": t["block"], "dynamic_shared": 512}
    return data, f
