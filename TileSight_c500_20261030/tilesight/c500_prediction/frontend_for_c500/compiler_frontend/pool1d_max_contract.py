"""Closed MaxPool1d row-reduction contract over original compile evidence."""
import ast
import hashlib
import json
from .contract_paths import CONTRACTS_DIR

from .families.compiled import models
from .parsers.static import UnsupportedSyntax
from .production_rules import COMPILER, TARGET
from .additive_contract import c_tokens
from .prod_contract import native_graph

RULE = "m2.max_pool1d_rowreduce/1"


def need(condition, message):
    if not condition:
        raise UnsupportedSyntax("MaxPool1d rowreduce: " + message)


def _sha(value):
    return hashlib.sha256(value.encode()).hexdigest()


def _class(tree, name):
    found = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name]
    need(len(found) == 1, "static class " + name + " missing or ambiguous")
    return found[0]


def _method(cls, name):
    found = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == name]
    need(len(found) == 1, "static method " + cls.name + "." + name + " missing or ambiguous")
    return found[0]


def _public_view_proof(by, tir, maca, host, llvm, resources):
    need("pool1d_kernel" in by and "wrapper_operator_leaf" in by,
         "hash-pinned MaxPool1d implementation and operator source are required")
    source_hashes = by["source_hashes"].payload
    for source_key, artifact in (
        ("src/tileops/kernels/pool/max_pool1d.py", by["pool1d_kernel"]),
        ("src/tileops/ops/pool.py", by["wrapper_operator_leaf"]),
    ):
        need(source_hashes.get(source_key) == artifact.receipt.sha256,
             "archived source hash association differs: " + source_key)
    resolved = by["resolved"].payload
    need(len(resolved) == 1 and resolved[0].get("class") ==
         "tileops.kernels.pool.max_pool1d.MaxPool1dKernel" and
         resolved[0].get("source_sha256") == by["pool1d_kernel"].receipt.sha256,
         "resolved compiled class/source does not match the admitted MaxPool1d implementation")

    op_tree = ast.parse(by["wrapper_operator_leaf"].payload)
    op = _class(op_tree, "MaxPool1dFwdOp")
    assigns = {name: ast.literal_eval(value) for node in op.body
               if isinstance(node, ast.Assign) and len(node.targets) == 1 and
               isinstance(node.targets[0], ast.Name) and
               (name := node.targets[0].id) in {"ndim", "_kernel_slot"}
               for value in (node.value,)}
    need(assigns == {"ndim": 1, "_kernel_slot": "max_pool1d_kernel"},
         "public operator selects another dimensionality/kernel")
    op_base = _class(op_tree, "_MaxPoolFwdOpBase")
    eager = ast.unparse(_method(op_base, "_eager_forward"))
    need("kernel(input)" in eager and "n, c_in" in eager,
         "public forward does not select the admitted core kernel")

    kernel_tree = ast.parse(by["pool1d_kernel"].payload)
    base = _class(kernel_tree, "_MaxPool1dKernelBase")
    forward = ast.unparse(_method(base, "forward"))
    need("x.contiguous().view(self.n * self.c_in, self.l_in)" in forward and
         "(self.n, self.c_in, self.out_l)" in forward,
         "input/output flattened-view binding differs from the frozen implementation")
    concrete = _class(kernel_tree, "MaxPool1dKernel")
    static_flags = {node.targets[0].id: ast.literal_eval(node.value)
                    for node in concrete.body if isinstance(node, ast.Assign) and
                    len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and
                    node.targets[0].id == "_with_indices"}
    shaped = ast.unparse(_method(concrete, "_shaped"))
    need(static_flags.get("_with_indices") is False and "result.view(shape)" in shaped,
         "selected kernel has indices or a different public output view")

    planner = ast.unparse(_method(_class(kernel_tree, "_MaxPool1dKernelBase"), "_plan"))
    row_plan = ast.unparse(next(n for n in kernel_tree.body
                                if isinstance(n, ast.FunctionDef) and n.name == "_plan"))
    for token in ("out_l == 1", "always_in_bounds", "pad_w == 0", "dilation_w == 1",
                  "rowreduce"):
        need(token in row_plan, "shape-only rowreduce planner condition is absent: " + token)
    row_builder = ast.unparse(next(n for n in kernel_tree.body
                                   if isinstance(n, ast.FunctionDef) and n.name == "_rowreduce_builder"))
    for token in ("T.Parallel(block_rows, kernel_w)", "T.reduce_max(taps, best, dim=1, clear=True)",
                  "T.reduce_max(nans, seen, dim=1, clear=True)",
                  "T.if_then_else(seen[r] > 0.0", "T.cast(_NAN, _ACCUM_DTYPE)"):
        need(token in row_builder, "selected rowreduce source semantics differ: " + token)

    tensors = by["inputs"].payload.get("tensors", ())
    need(len(tensors) == 1 and tensors[0].get("name") == "x", "one public input x is required")
    tensor = tensors[0]
    shape = tuple(tensor.get("shape", ()))
    strides = tuple(tensor.get("stride", ()))
    need(len(shape) == 3 and len(strides) == 3 and
         strides == (shape[1] * shape[2], shape[2], 1),
         "public NCL input must be contiguous for the archived view")
    return {"x": {"name": "x", "shape": shape, "dtype": tensor["dtype"],
                   "strides": strides, "core_buffer": "x", "view_kind": "contiguous_alias",
                   "public_identity": "public_input",
                   "source_roles": ("inputs", "wrapper_operator_leaf", "pool1d_kernel"),
                   "input_locator": "/tensors/0",
                   "proof_locator": "MaxPool1dKernel.forward contiguous().view(n*c_in,l_in)"}}


def _fixture_path(dtype):
    tag = "fp16" if dtype == "float16" else "bf16"
    return CONTRACTS_DIR / f"max_pool1d_rowreduce_{tag}.json"


def validate_sources(bundle, reference_required=True):
    need(bundle.status == "ready", "reader did not admit the selected source bundle")
    data = models(bundle, public_view_proof=_public_view_proof)
    by, tir, maca, host, llvm, resources = data
    need(by["compile_input"].payload == by["generated"].payload,
         "actual compile_input differs from generated MACA")
    need(len(tir["buffers"]) >= 6 and "x" in tir["buffers"] and "out" in tir["buffers"],
         "TIR source/reduction scratch inventory is incomplete")
    inputs = by["inputs"].payload["tensors"]
    n, channels, width = tuple(inputs[0]["shape"])
    rows = n * channels
    dtype = inputs[0]["dtype"]
    need(dtype in ("float16", "bfloat16") and width == 128,
         "outside the two archived FP16/BF16 rowreduce storage paths")
    need(tuple(tir["buffers"]["x"]["shape"]) == (rows, 128) and
         tuple(tir["buffers"]["out"]["shape"]) == (rows, 1) and
         tir["buffers"]["x"]["dtype"] == dtype and tir["buffers"]["out"]["dtype"] == dtype,
         "compiled core buffers do not match actual public NCL metadata")
    invocation = by["invocation"].payload
    need(invocation.get("op") == "tileops.ops.pool.MaxPool1dFwdOp" and
         invocation.get("constructor") == {"stride": [1], "padding": [0],
                                           "dilation": [1], "tune": False},
         "actual invocation differs from admitted stride/padding/dilation domain")
    # kernel_size and ceil_mode were not recorded. The width-128 source reduce
    # comes from actual TIR; it is not relabelled as invocation metadata.
    need("kernel_size" not in invocation["constructor"] and
         "ceil_mode" not in invocation["constructor"],
         "missing invocation fields unexpectedly appeared; revise the contract")
    config = by["actual_config"].payload
    need(config["kernels"] == [{"class": "MaxPool1dKernel", "config": {"threads": 128}}] and
         config["threads"] == resources["threads"] == 128,
         "actual selected kernel configuration differs")
    need(tir["grid"] == (rows // 8, 1, 1) and tir["block"] == (128, 1, 1) and
         tuple(resources["grid_" + x] for x in "xyz") == tir["grid"] and
         tuple(resources["block_" + x] for x in "xyz") == tir["block"] and
         resources["dynamic_shared_memory_bytes"] == resources["static_shared_memory_bytes"] == 0,
         "direct observed launch/resource facts differ from the rowreduce tile")
    need(host["bindings"] == (("out", "out", 0), ("x", "x", 1)) and
         host["public_order"] == (("x", 0), ("out", 1)),
         "actual host argument identity/order differs")
    need(by["environment"].payload.get("tilelang_version") == "0.1.13+maca.gitee99db66" and
         "LLVM version 19.1.3" in by["extraction"].payload["tools"]["dis"]["version"] and
         '"target-cpu"="xcore1000"' in by["llvm"].payload,
         "compiler/target version outside the registered rowreduce family")
    profile = {"rows": rows, "public_shape": tuple(inputs[0]["shape"]), "dtype": dtype,
               "input_width": width, "output_width": 1, "threads": 128,
               "grid": tir["grid"], "output_rows_per_cta": 8,
               "values_per_thread": 8, "reduction_participants": 16}
    if reference_required:
        fixture = json.loads(_fixture_path(dtype).read_text())
        normalized_tir = ast.dump(tir["tree"], include_attributes=False)
        expected_profile = {k: list(v) if isinstance(v, tuple) else v
                            for k, v in profile.items()}
        need(fixture.get("schema") == "ts-c500.max_pool1d_rowreduce_compiler_contract/1" and
             fixture.get("profile") == expected_profile,
             "frozen source/launch profile differs from the admitted compiler fixture")
        need(fixture.get("artifact_hashes", {}).get("tir") == by["tir"].receipt.sha256 and
             _sha(normalized_tir) == fixture.get("tir_ast_sha256"),
             "complete TIR typed domain/reduction/address syntax differs from its fixture")
        need(fixture.get("artifact_hashes", {}).get("compile_input") == by["compile_input"].receipt.sha256 and
             c_tokens(by["compile_input"].payload, maca["symbol"]) == fixture["C_tokens"],
             "complete actual MACA source differs from the fixture")
        need(fixture.get("artifact_hashes", {}).get("llvm") == by["llvm"].receipt.sha256 and
             [native_graph(fn) for fn in llvm["reachable"]] == fixture["native_graphs"],
             "complete reachable LLVM SSA/CFG/value/address graph differs from the fixture")
        shuffles = sum(1 for fn in llvm["reachable"] for ins in fn["instructions"]
                       if any("shfl" in callee or "bpermute" in callee for callee in ins["callees"]))
        barriers = sum(1 for fn in llvm["reachable"] for ins in fn["instructions"]
                       if "llvm.mxc.barrier" in ins["callees"])
        need((shuffles, barriers) == (fixture["native_shuffle_count"], fixture["native_barrier_count"]) == (10, 0),
             "AllReduce shuffle/barrier count differs from the source/header-qualified contract")
    return data, profile
