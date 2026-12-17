"""Closed 3x3 depthwise compiler domain, independently reusable by audit.

Reference fixtures contain complete static compiler graphs and wrapper method
ASTs, never Programs, timings or original tensors. Exact source math plus the
C spatial-address proof qualify the bounded native graph, rather than a kernel
name or a hash alone. No archived source is executed.
"""
import ast
import hashlib
import json
import math
import re
from .contract_paths import CONTRACTS_DIR, frozen_conv_contract
from .parsers.static import tir_model, maca_model, host_model, llvm_module, UnsupportedSyntax
from .parsers.launch_regions import select_tir_region, select_c_kernel, host_call_bindings
from .parsers.stage_selection import select as select_stages
from .additive_contract import c_tokens
from .prod_contract import native_graph

RULE = "m2.depthwise_3x3_scalar/1"
VERSION = "compiled-depthwise-3x3/1"
FIXTURES = CONTRACTS_DIR
SWIZZLE_SHA = "a6eb2beec1fcf353ecef286de31c06114a250894e6160fc1dfed8201e92a20dc"

def need(ok, detail):
    if not ok: raise UnsupportedSyntax("depthwise: " + detail)

def dump_ast(text):
    return ast.dump(ast.parse(text), include_attributes=False)

TIR_TEMPLATE = '# from tvm.script import tirx as T\n\n@T.prim_func\ndef _conv2d_depthwise_main(x_handle: T.handle, weight_handle: T.handle, out_handle: T.handle):\n    x = T.match_buffer(x_handle, (1, 32, 56, 56), "{dtype}", strides=(100352, 3136, 56, 1))\n    weight = T.match_buffer(weight_handle, (32, 1, 3, 3), "{dtype}", strides=(9, 9, 3, 1))\n    out = T.match_buffer(out_handle, (1, 32, 56, 56), "{dtype}", strides=(100352, 3136, 56, 1))\n    # with T.sblock("root"):\n    for bx in T.thread_binding(25, thread="blockIdx.x"):\n        for by in T.thread_binding(32, thread="blockIdx.y"):\n            for bz in T.thread_binding(1, thread="blockIdx.z"):\n                for tx in T.thread_binding(128, thread="threadIdx.x"):\n                    for ty in T.thread_binding(1, thread="threadIdx.y"):\n                        for tz in T.thread_binding(1, thread="threadIdx.z"):\n                            with T.sblock("tilelang_root"):\n                                T.reads()\n                                T.writes()\n                                out_local = T.sblock_alloc_buffer((1, 128), scope="local.fragment")\n                                T.attr(None, "threadblock_swizzle_pattern", T.tvm_tuple("rasterization2DRow", 2))\n                                T.fill(T.region(out_local[0, 0], 2, 1, 128), 0)\n                                for kh, kw in T.grid(3, 3):\n                                    for i in T.parallel(1):\n                                        for j in T.parallel(128):\n                                            oc: T.int32 = by + i\n                                            spatial_idx: T.int32 = bx * 128 + j\n                                            oh: T.int32 = spatial_idx // 56\n                                            ow: T.int32 = spatial_idx % 56\n                                            ih: T.int32 = oh + kh - 1\n                                            iw: T.int32 = ow + kw - 1\n                                            valid: T.bool = T.bitwise_and(T.bitwise_and(T.bitwise_and(T.bitwise_and(T.bitwise_and(oc < 32, spatial_idx < 3136), ih >= 0), iw >= 0), ih < 56), iw < 56)\n                                            out_local[i, j] = out_local[i, j] + T.if_then_else(valid, T.Cast("float32", x[bz, oc, ih, iw]) * T.Cast("float32", weight[oc, 0, kh, kw]), T.float32(0.0))\n                                for i in T.parallel(1):\n                                    for j in T.parallel(128):\n                                        oc: T.int32 = by + i\n                                        spatial_idx: T.int32 = bx * 128 + j\n                                        if oc < 32 and spatial_idx < 3136:\n                                            out_flat = T.Buffer((1, 32, 3136), "{dtype}", data=out.data, strides=(100352, 3136, 1))\n                                            out_flat[bz, oc, spatial_idx] = T.Cast("{dtype}", out_local[i, j])'

def fixture_path(dtype):
    return frozen_conv_contract(FIXTURES / ("depthwise_3x3_" + dtype + ".json"))

def wrapper_graph(by):
    classes = ast.parse(by["conv_impl"].payload)
    cls = next(n for n in classes.body if isinstance(n, ast.ClassDef) and n.name == "GroupConv2dKernel")
    forward = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "forward")
    launch = next(n for n in ast.parse(by["conv_common"].payload).body if isinstance(n, ast.FunctionDef) and n.name == "_launch")
    op = next(n for n in ast.parse(by["wrapper_operator_leaf"].payload).body if isinstance(n, ast.ClassDef) and n.name == "Conv2dFwdOp")
    eager = next(n for n in op.body if isinstance(n, ast.FunctionDef) and n.name == "_eager_forward")
    return [ast.dump(n, include_attributes=False) for n in (forward, launch, eager)]

def model(bundle, reference_required=True):
    need(bundle.status == "ready", "reader did not admit source set")
    by = {a.role:a for a in bundle.artifacts}; by.update({a.id:a for a in bundle.artifacts})
    required = ("tir", "compile_input", "generated", "host", "llvm", "actual_config", "inputs", "binary", "environment", "extraction", "conv_impl", "conv_common", "wrapper_operator_leaf", "tl_swizzle_header")
    need(all(k in by for k in required), "required source/ABI/helper evidence missing")
    selected = select_stages(bundle)
    need(len(selected.stages)==1 and selected.core.ABI["bindings"][0]["backing"]=="out", "selected core output data root differs")
    t = tir_model(by["tir"].payload); m = maca_model(by["compile_input"].payload)
    need(set(t["buffers"]) == {"x", "weight", "out", "out_local"}, "unsupported depthwise buffers")
    dtype = t["buffers"]["x"]["dtype"]
    need(dtype in ("float16", "bfloat16"), "storage dtype outside domain")
    need(dump_ast(by["tir"].payload) == dump_ast(TIR_TEMPLATE.replace("{dtype}", dtype)), "complete TIR math/control/address/view template conflict")
    h = host_model(by["host"].payload,m["symbol"],m["parameters"])
    ll = llvm_module(by["llvm"].payload,m["symbol"]); r = by["actual_config"].payload["resources"]
    region = select_tir_region(by["tir"].payload, (25,32,1), (128,1,1))
    definition = select_c_kernel(by["compile_input"].payload)
    call = host_call_bindings(by["host"].payload,definition.symbol,definition.parameters)
    need(definition.symbol == m["symbol"] and region.function == t["function"].name, "selected C/TIR region identity conflict")
    need(t["grid"] == tuple(r["grid_"+a] for a in "xyz") == (25,32,1) and t["block"] == tuple(r["block_"+a] for a in "xyz") == (128,1,1), "actual launch conflict")
    need(call["launch_integers"] == (25,32,1,128,1,1) and m["threads"] == 128 and not m["shared"] and not m["barrier_lines"] and r["dynamic_shared_memory_bytes"] == r["static_shared_memory_bytes"] == 0, "host launch/shared/barrier conflict")
    need(h["public_order"] == (("x",0),("weight",1),("out",2)) and h["bindings"] == (("out_flat","out_flat",0),("weight","weight",1),("x","x",2)), "host public/core pointer order conflict")
    host=by["host"].payload
    # Public handles are associated by packed position and data root, not by
    # equal sizes or a guessed out/out_flat name convention.
    for ptr,handle,shape in (("x","x_handle",(1,32,56,56)),("weight","weight_handle",(32,1,3,3)),("out_flat","out_handle",(1,32,56,56))):
        need(host.count("void* "+ptr+" = (((DLTensor*)"+handle+")[0].data);") == 1, "DLTensor data root conflict: "+ptr)
        need("(((DLTensor*)"+handle+")[0].ndim) == 4" in host, "public ndim constraint missing")
        need("((uint64_t)0 == (((DLTensor*)"+handle+")[0].byte_offset))" in host, "zero byte-offset constraint missing")
    tensors=by["inputs"].payload["tensors"]
    need([v["name"] for v in tensors] == ["x","weight"], "actual public input order conflict")
    for v in tensors:
        b=t["buffers"][v["name"]]
        need(tuple(v["shape"]) == b["shape"] and v["dtype"] == b["dtype"] and tuple(v["stride"]) == b["strides"], "public input shape/stride/dtype conflict")
    need(by["compile_input"].payload == by["generated"].payload, "generated and actual compile input disagree")
    need(by["environment"].payload.get("tilelang_version") == "0.1.13+maca.gitee99db66" and "LLVM version 19.1.3" in by["extraction"].payload["tools"]["dis"]["version"] and '"target-cpu"="xcore1000"' in by["llvm"].payload, "compiler/target conflict")
    need(len(ll["reachable"]) == 1, "unregistered reachable helper")
    header=by["tl_swizzle_header"]
    need(header.receipt.sha256 == SWIZZLE_SHA == hashlib.sha256(header.payload.encode()).hexdigest(), "swizzle helper version/bytes conflict")
    for key,rel in (("conv_impl","src/tileops/kernels/convolution/conv2d.py"),("conv_common","src/tileops/kernels/convolution/_common.py")):
        need(by["source_hashes"].payload.get(rel) == by[key].receipt.sha256 == hashlib.sha256(by[key].payload.encode()).hexdigest(), "wrapper source hash conflict")
    need(len(by["resolved"].payload)==1 and by["resolved"].payload[0]["source_sha256"] == by["conv_impl"].receipt.sha256 and by["resolved"].payload[0]["class"].endswith(".GroupConv2dKernel"), "actual resolved wrapper identity conflict")
    if reference_required:
        f=json.loads(fixture_path(dtype).read_text())
        need(f["schema"] == "ts-c500.depthwise-compiler-contract/1" and f["dtype"] == dtype, "fixture schema/profile conflict")
        need(c_tokens(by["compile_input"].payload,m["symbol"]) == f["C_tokens"], "complete actual C math/control/address contract conflict")
        need(native_graph(ll["reachable"][0]) == f["native_graph"], "complete LLVM SSA/CFG/precision/address contract conflict")
        need(re.sub(r"\s+"," ",host).strip() == f["host_source"], "complete host ABI constraints/assignment/call conflict")
        need(wrapper_graph(by) == f["wrapper_AST"], "public wrapper/compiled launch order conflict")
    return (by,t,m,h,ll,r), {"dtype":dtype,"grid":(25,32,1),"threads":128,"channels":32,"height":56,"window":3,"padding":1,"swizzle_panel":2}
