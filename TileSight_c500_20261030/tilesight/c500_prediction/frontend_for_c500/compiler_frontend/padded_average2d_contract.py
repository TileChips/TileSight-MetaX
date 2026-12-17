"""Closed padded AvgPool2d source and compiled-kernel contract.

This contract covers the archived 3x3/pad-1 and 5x5/pad-2, stride-2 scalar
families. It reads static compiler data and a versioned native graph fixture;
it never imports or executes the archived operator or kernel.
"""
import ast
import json
from .contract_paths import CONTRACTS_DIR

from .additive_contract import c_tokens
from .parsers.static import tir_model, maca_model, host_model, llvm_module, UnsupportedSyntax
from .prod_contract import native_graph

RULE = "m2.padded_avg_pool2d_scalar/1"


def need(ok, message):
    if not ok:
        raise UnsupportedSyntax("padded AvgPool2d: " + message)


def source_template(n, h, out_h, dtype, window=3, padding=1):
    total = n * out_h * out_h
    return f'''@T.prim_func
def _avg_pool2d_main(x_handle: T.handle, out_handle: T.handle):
    x = T.match_buffer(x_handle, ({n}, {h}, {h}), "{dtype}", strides=({h*h}, {h}, 1))
    out = T.match_buffer(out_handle, ({n}, {out_h}, {out_h}), "{dtype}", strides=({out_h*out_h}, {out_h}, 1))
    for bx in T.thread_binding({total//256}, thread="blockIdx.x"):
        for tx in T.thread_binding(256, thread="threadIdx.x"):
            for ty in T.thread_binding(1, thread="threadIdx.y"):
                for tz in T.thread_binding(1, thread="threadIdx.z"):
                    with T.sblock("tilelang_root"):
                        T.reads()
                        T.writes()
                        total_val = T.sblock_alloc_buffer((1,), scope="local.var")
                        for i in T.parallel(256):
                            idx: T.int32 = bx * 256 + i
                            plane_row: T.int32 = idx // {out_h}
                            ow: T.int32 = idx - plane_row * {out_h}
                            row: T.int32 = plane_row // {out_h}
                            oh: T.int32 = plane_row - row * {out_h}
                            top: T.int32 = oh * 2 - {padding}
                            left: T.int32 = ow * 2 - {padding}
                            total_val[0] = T.float32(0.0)
                            for kh, kw in T.grid({window}, {window}):
                                ih: T.int32 = top + kh
                                iw: T.int32 = left + kw
                                if ih >= 0 and (ih < {h} and (iw >= 0 and iw < {h})):
                                    total_val[0] = total_val[0] + T.Cast("float32", x[row, ih, iw])
                            total_val_1: T.float32 = total_val[0]
                            out[row, oh, ow] = T.Cast("{dtype}", total_val_1 / T.float32({window * window}.0))
'''


def _fixture_path(n, h, dtype):
    name = "fp16" if dtype == "float16" else "bf16"
    return CONTRACTS_DIR / f"padded_avg2d_{n}_{h}_{name}.json"


def validate_sources(bundle, reference_required=True):
    """Admit one original AvgPool2d implementation using joint source evidence."""
    from .padded_average2d_binding import public_view_proof, output_shape
    from .families.compiled import models

    need(bundle.status == "ready", "reader did not admit the actual source set")
    by = {a.role: a for a in bundle.artifacts}
    by.update({a.id: a for a in bundle.artifacts})
    need(all(k in by for k in ("tir", "compile_input", "generated", "llvm", "host", "actual_config", "inputs", "binary", "environment", "extraction", "resolved", "source_hashes", "avgpool_impl", "wrapper_operator_leaf")), "required compilation or wrapper evidence is missing")
    need(by["compile_input"].payload == by["generated"].payload, "actual compile_input differs from generated MACA")
    data = models(bundle, public_view_proof=public_view_proof)
    by, t, m, hst, ll, r = data
    global_buffers = {k: b for k, b in t["buffers"].items() if b["scope"] == "global"}
    need(set(global_buffers) == {"x", "out"}, "one core input/output pair required")
    x, out = global_buffers["x"], global_buffers["out"]
    need(len(x["shape"]) == len(out["shape"]) == 3 and x["shape"][0] == out["shape"][0], "rank-three plane-major core buffers required")
    planes, h, w = x["shape"]
    need(h == w and out["shape"][1] == out["shape"][2], "square spatial support domain required")
    oh = out["shape"][1]
    dtype = x["dtype"]
    need(dtype in ("float16", "bfloat16") and out["dtype"] == dtype and (planes, h, oh) in ((128, 112, 56), (256, 56, 28)), "outside original shape/dtype support domain")
    public = t["public_views"]["x"]
    window = public["window"]
    padding = public["padding"]
    need(ast.dump(t["tree"], include_attributes=False) == ast.dump(ast.parse(source_template(planes, h, oh, dtype, window, padding)), include_attributes=False), "full TIR math/control/address/template conflict")
    public_shape = tuple(public["shape"])
    need(output_shape(public_shape, out["shape"]) == (public_shape[0], public_shape[1], oh, oh), "derived public output view shape conflict")
    invocation = by["invocation"].payload
    need(tuple(invocation.get("constructor", {}).get("stride", ())) == (2, 2) and tuple(invocation.get("constructor", {}).get("padding", ())) == (padding, padding), "actual 2D stride/padding mismatch")
    need(oh == (h + 2 * padding - window) // 2 + 1 and out["shape"] == (planes, oh, oh), "floor output geometry does not match source window/stride/padding")
    grid = (planes * oh * oh // 256, 1, 1)
    need(t["grid"] == grid and t["block"] == (256, 1, 1) and m["threads"] == 256 and not m["shared"] and not m["barrier_lines"], "TIR/MACA launch or shared/synchronization domain conflict")
    need(tuple(r["grid_" + k] for k in "xyz") == grid and tuple(r["block_" + k] for k in "xyz") == (256, 1, 1) and r["dynamic_shared_memory_bytes"] == r["static_shared_memory_bytes"] == 0, "actual launch/resource record conflict")
    need(hst["bindings"] == (("out", "out", 0), ("x", "x", 1)) and hst["public_order"] == (("x", 0), ("out", 1)) and [v for _, v in hst["launch_integers"]] == [grid[0], 256, 1, 1], "host/core binding or actual launch argument conflict")
    need(by["environment"].payload.get("tilelang_version") == "0.1.13+maca.gitee99db66" and "LLVM version 19.1.3" in by["extraction"].payload["tools"]["dis"]["version"] and '"target-cpu"="xcore1000"' in by["llvm"].payload, "compiler/target version is outside registered domain")
    need(len(ll["reachable"]) == 1, "reachable helper graph is outside registered family")
    profile = {"planes": planes, "public_shape": public_shape, "input_spatial": h, "output_spatial": oh, "dtype": dtype, "grid": grid, "threads": 256, "window": window, "stride": 2, "padding": padding, "divisor": window * window}
    if reference_required:
        path = _fixture_path(planes, h, dtype)
        need(path.is_file(), "registered C/LLVM semantic graph fixture is missing")
        fixture = json.loads(path.read_text())
        expected_fixture_profile = {"n": planes, "input_spatial": h, "output_spatial": oh, "dtype": dtype,
                                    "grid": list(grid), "threads": 256, "window": window, "stride": 2, "padding": padding, "divisor": window * window}
        need(fixture.get("schema") == "ts-c500.padded-avg2d-compiler-contract/1" and fixture.get("profile") == expected_fixture_profile, "compiler fixture profile/schema mismatch")
        need(c_tokens(by["compile_input"].payload, m["symbol"]) == fixture["C_tokens"], "complete actual MACA control/math/address token contract conflict")
        need(native_graph(ll["reachable"][0]) == fixture["native_graph"], "complete LLVM typed operand/control/address graph contract conflict")
    return data, profile
