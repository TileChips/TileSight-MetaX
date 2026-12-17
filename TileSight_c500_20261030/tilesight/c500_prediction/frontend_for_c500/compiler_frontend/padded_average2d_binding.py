"""Static, SHA-anchored public/core view proof for the Pool Avg2d kernel.

The supplemental source is copied only after its hash matches the selected
archive's source_hashes.json. It is parsed as data and is never imported.
"""
import ast
import math

from .parsers.static import name, UnsupportedSyntax

SOURCE_KEY = "src/tileops/kernels/pool/avg_pool2d.py"


def need(ok, message):
    if not ok:
        raise UnsupportedSyntax("padded AvgPool2d binding: " + message)


def _method(tree, cls_name, method_name):
    classes = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls_name]
    need(len(classes) == 1, "expected class is absent or ambiguous: " + cls_name)
    methods = [n for n in classes[0].body if isinstance(n, ast.FunctionDef) and n.name == method_name]
    need(len(methods) == 1, "expected method is absent or ambiguous: " + cls_name + "." + method_name)
    return classes[0], methods[0]


def _dump(node):
    return ast.dump(node, include_attributes=False)


def _prove_source_identity(by):
    impl = by.get("avgpool_impl")
    need(impl is not None and impl.role == "frozen_source", "hash-pinned static implementation source missing")
    hashes = by["source_hashes"].payload
    archived = hashes.get(SOURCE_KEY)
    need(archived is not None and impl.receipt.sha256 == archived, "supplemental implementation differs from archived source identity")
    resolved = by["resolved"].payload
    need(isinstance(resolved, list) and len(resolved) == 1, "resolved kernel record is absent or ambiguous")
    record = resolved[0]
    need(record.get("class", "").endswith("AvgPool2dSpatialKernel") and record.get("source_sha256") == archived,
         "resolved kernel identity does not bind the archived AvgPool2dSpatialKernel")
    need(impl.receipt.logical_path.endswith(SOURCE_KEY), "supplemental source logical path does not name the archived implementation")
    return impl


def public_view_proof(by, t, m, h, ll, r):
    impl = _prove_source_identity(by)
    try:
        kernel_tree = ast.parse(impl.payload)
        op_tree = ast.parse(by["wrapper_operator_leaf"].payload)
    except SyntaxError as error:
        raise UnsupportedSyntax("padded AvgPool2d binding: static wrapper/source parse failed") from error

    # The selected subclass hard-codes floor mode, include-pad and no override.
    _, spatial_init = _method(kernel_tree, "AvgPool2dSpatialKernel", "__init__")
    calls = [n for n in ast.walk(spatial_init) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
             and n.func.attr == "__init__" and isinstance(n.func.value, ast.Call)
             and name(n.func.value.func) == "super"]
    need(len(calls) == 1 and len(calls[0].args) == 16, "spatial subclass constructor binding changed")
    need([ast.literal_eval(calls[0].args[i]) for i in (10, 11, 12)] == [False, True, None],
         "resolved spatial implementation is not floor/include-pad/default-divisor")

    # The base kernel passes a contiguous input reshape into the compiled core,
    # then returns a zero-copy reshape of that core output to public NCHW.
    _, forward = _method(kernel_tree, "_AvgPool2dKernelBase", "forward")
    expected_forward = ast.parse('''def forward(self, x):
        self._require_cuda(x=x)
        kernel = self.kernel(self.config["threads"])
        planes = kernel(x.contiguous().view(self.window.rows, *self.window.size))
        return planes.view(self.n, self.c_in, *self.window.out)
''').body[0]
    need(_dump(ast.Module(body=forward.body, type_ignores=[])) == _dump(ast.Module(body=expected_forward.body, type_ignores=[])),
         "kernel public/core forward transform changed")
    _, kernel_init = _method(kernel_tree, "_AvgPool2dKernelBase", "__init__")
    assigns = [n for n in ast.walk(kernel_init) if isinstance(n, ast.Assign) and len(n.targets) == 1]
    need(any(_dump(n) == _dump(ast.parse("self.n = n").body[0]) for n in assigns) and
         any(_dump(n) == _dump(ast.parse("self.c_in = c_in").body[0]) for n in assigns),
         "public N/C fields are not retained by the resolved wrapper kernel")
    avgpool_window_calls = [n for n in ast.walk(kernel_init) if isinstance(n, ast.Call) and name(n.func) == "AvgPoolWindow"]
    need(len(avgpool_window_calls) == 1 and any(k.arg == "rows" and _dump(k.value) == _dump(ast.parse("n * c_in", mode="eval").body)
         for k in avgpool_window_calls[0].keywords), "kernel plane count is not bound to public N*C")

    # The actual operator wrapper calls this kernel with input.contiguous();
    # reject alternate copies, output materialization, or hidden dispatch.
    need(by["invocation"].payload.get("op") == "tileops.ops.pool.AvgPool2dFwdOp", "actual invocation is not AvgPool2dFwdOp")
    _, eager = _method(op_tree, "_AvgPoolFwdOpBase", "_eager_forward")
    calls = [n for n in ast.walk(eager) if isinstance(n, ast.Call)]
    need(any(isinstance(n.func, ast.Attribute) and n.func.attr == "contiguous" and name(n.func.value) == "input" for n in calls),
         "operator wrapper no longer materializes the contiguous input precondition")
    need(any(name(n.func) == "kernel" and len(n.args) == 1 and name(n.args[0]) == "input" for n in calls),
         "operator wrapper does not bind the input to the selected kernel")
    need(any(isinstance(n.func, ast.Attribute) and n.func.attr == "kernel_for" for n in calls), "operator wrapper dispatch path is not represented")

    grids = [n for n in ast.walk(t["tree"]) if isinstance(n, ast.Call) and name(n.func) == "T.grid"]
    need(len(grids) == 1 and len(grids[0].args) == 2, "one rectangular source window domain is required")
    try:
        kh, kw = (ast.literal_eval(x) for x in grids[0].args)
    except (ValueError, TypeError) as error:
        raise UnsupportedSyntax("padded AvgPool2d binding: window bounds are not static") from error
    need(kh == kw and kh in (3, 5), "outside the declared 3x3/5x5 compiler window domain")
    tensors = by["inputs"].payload["tensors"]
    need(len(tensors) == 1 and tensors[0].get("name") == "x", "expected one public input tensor")
    tensor = tensors[0]
    public_shape = tuple(tensor["shape"])
    public_stride = tuple(tensor["stride"])
    need(len(public_shape) == 4 and public_shape[0] * public_shape[1] == t["buffers"]["x"]["shape"][0],
         "public NCHW plane count differs from compiled core")
    need(public_stride == tuple(math.prod(public_shape[i + 1:]) for i in range(4)), "public input is not contiguous NCHW")
    constructor = by["invocation"].payload.get("constructor", {})
    stride = tuple(constructor.get("stride", ()))
    padding = tuple(constructor.get("padding", ()))
    need(stride == (2, 2) and padding == ((1, 1) if kh == 3 else (2, 2)),
         "actual invocation stride/padding differs from source window domain")
    need(tensor["dtype"] == t["buffers"]["x"]["dtype"], "public/core storage dtype differs")
    need(record_dtype := tensor["dtype"] in {"float16", "bfloat16"}, "unsupported public storage dtype")
    return {"x": {"name": "x", "shape": public_shape, "dtype": tensor["dtype"], "strides": public_stride,
                   "core_buffer": "x", "source_roles": ("avgpool_impl", "wrapper_operator_leaf"),
                   "input_locator": "/tensors/0", "proof_locator": "AvgPool2dSpatialKernel.forward contiguous NCHW view",
                   "window": kh, "stride": stride[0], "padding": padding[0]}}


def output_shape(public_input_shape, core_output_shape):
    need(len(public_input_shape) == 4 and len(core_output_shape) == 3 and
         public_input_shape[0] * public_input_shape[1] == core_output_shape[0], "public/core output view dimensions disagree")
    return tuple(public_input_shape[:2]) + tuple(core_output_shape[1:])
