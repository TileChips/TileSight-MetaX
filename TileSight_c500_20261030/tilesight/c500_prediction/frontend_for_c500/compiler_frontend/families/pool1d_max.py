"""Compiler-selected MaxPool1d row-reduce path with two NaN-aware collectives."""
import json
import re
from dataclasses import replace

from .compiled import Assembly, DT, SIZE, c, e, s
from ..pool1d_max_contract import RULE, validate_sources
from ..production_rules import CatalogReceipt, COMPILER, TARGET
from ..rules import Rule, RuleRegistry, StructuralFeatures, SupportDomain
from ..parsers.static import split_args, UnsupportedSyntax
from ...execution_ir.schema import (Alignment, Coverage, Dependency, Diagnostic,
                                    ExchangeOperation, Expr, SyncSpec, Unknown)
from ...execution_ir.native_groups import RULE as NATIVE_GROUP_RULE
from ...execution_ir.validation import validate_ir


def _exchange_controls(llvm):
    controls = []
    for function in llvm["reachable"]:
        for instruction in function["instructions"]:
            if "llvm.mxc.update.shfl.i32" not in instruction["callees"]:
                continue
            match = re.search(r"@llvm\.mxc\.update\.shfl\.i32\((.*)\)", instruction["text"])
            if not match:
                raise UnsupportedSyntax("MaxPool1d: malformed actual DPP call")
            args = split_args(match.group(1))
            if len(args) != 6 or args[-1].split()[-1] != "false":
                raise UnsupportedSyntax("MaxPool1d: unregistered DPP signature")
            controls.append({"instruction": instruction, "control": int(args[2].split()[-1]),
                             "row_mask": int(args[3].split()[-1]),
                             "bank_mask": int(args[4].split()[-1])})
    if len(controls) != 10:
        raise UnsupportedSyntax("MaxPool1d: expected two complete five-call AllReduce groups")
    return controls


def assemble(bundle, data, profile):
    by, tir, maca, host, llvm, resources = data
    a = Assembly(bundle, data)
    dtype = DT[tir["buffers"]["x"]["dtype"]]
    public_shape = profile["public_shape"]
    input_sources = (a.src("inputs", "/tensors/0") +
                     a.src("wrapper_operator_leaf", "MaxPool1dFwdOp._eager_forward") +
                     a.src("pool1d_kernel", "MaxPool1dKernel.forward contiguous flatten"))
    output_sources = (a.src("wrapper_operator_leaf", "_MaxPoolFwdOpBase._eager_forward") +
                      a.src("pool1d_kernel", "MaxPool1dKernel._shaped result.view"))
    a.buffer("public_out", (public_shape[0], public_shape[1], 1), dtype, "global",
             "public_output", output_sources)
    out = a.buf("out")
    a.buffers[a.buffers.index(out)] = replace(out, identity="kernel_output_view",
                                              alias_of="public_out", byte_offset=c(0),
                                              sources=out.sources + output_sources)

    # TIR's 8×128 parallel reduction maps to 128 participating threads:
    # each thread owns 8 values and each group of 16 threads reduces one output.
    a.sym("r", "i64", "root", "source_output_group")
    a.sym("kw", "i64", "root", "source_reduce_value")
    a.domain("source_output_groups", "root", "parallel_group", "r", 8,
             "TIR_output_rows", "eight CTA outputs; each is owned by tx>>4")
    a.domain("source_reduce_values", "root", "parallel_group", "kw", 128,
             "TIR_reduction_values", "128 source taps per output; mapped to 16 lanes×8 values/thread")
    a.sym("value_lane", "i64", "root", "vector")
    a.domain("values_per_thread", "root", "vector", "value_lane", 8,
             "thread_private_vector", "actual eight FP32 taps loaded/converted per participating thread")
    a.sym("reduce_lane", "i64", "root", "vector")
    a.domain("reduction_lanes", "root", "vector", "reduce_lane", 16,
             "subgroup_lane", "each 16-lane group owns one output; derived from tx%16")

    a.buffer("pool_input_vector", (8,), dtype, "private", sources=input_sources)
    a.buffer("pool_output_value", (1,), dtype, "private", sources=output_sources)
    row = e("add", e("mul", s("bx"), c(8)), e("floordiv", s("tx"), c(16)))
    value_base = e("mul", e("mod", s("tx"), c(16)), c(8))
    load = a.move("load_pool_row_fragment", "x", "pool_input_vector", 16,
                  ("threads",), source_indices=(row, value_base), dest_indices=(c(0),),
                  role="one actual 16-byte vector transfer per thread; covers eight adjacent row taps")
    cast = a.math("promote_pool_fragment", e("cast", a.load("pool_input_vector", (s("value_lane"),)),
                                              dtype="fp32"),
                   ("pool_input_vector",), ("taps",), domains=("threads", "values_per_thread"),
                   dest_indices=(s("value_lane"),),
                   role="native storage-to-FP32 conversion, one per loaded tap")
    cast_vec = a.node("pool_value_vector", "vector", children=(cast,), domain="values_per_thread")
    nan_flag = a.math("classify_pool_nan", e("select",
                                              e("isnan", a.load("taps", (s("value_lane"),)), dtype="bool"),
                                              c(1.0, "fp32"), c(0.0, "fp32"), dtype="fp32"),
                      ("taps",), ("nans",), domains=("threads", "values_per_thread"),
                      dest_indices=(s("value_lane"),),
                      role="TIR nans fragment preserves NaN-vs-numeric participation")
    nan_vec = a.node("pool_nan_vector", "vector", children=(nan_flag,), domain="values_per_thread")
    a.sym("best_carry", "fp32", "root", "loop_carried")
    a.sym("seen_carry", "fp32", "root", "loop_carried")
    init_best = a.math("initialize_pool_best", Expr("negative_infinity", "fp32"), (), ("best",),
                       domains=("threads",), role="TIR T.reduce max identity")
    init_seen = a.math("initialize_pool_seen", Expr("negative_infinity", "fp32"), (), ("seen",),
                       domains=("threads",), role="TIR T.reduce max identity for 0/1 NaN flags")

    max_scope = a.scope("max_fold_scope", "root", "loop")
    a.sym("rv_max", "i64", max_scope, "serial")
    a.domain("max_fold", max_scope, "serial", "rv_max", 8, "thread_private_fold",
             "source-order native local max over eight converted values")
    local_max = a.math("local_pool_max", e("max", a.load("best"), a.load("taps", (s("rv_max"),)),
                                            dtype="fp32"),
                       ("best", "taps"), ("best",), domains=("threads", "max_fold"),
                       scope=max_scope, role="real source reduction carry before lane collective")
    max_loop = a.node("local_pool_max_loop", "for", max_scope, children=(local_max,), domain="max_fold")

    nan_scope = a.scope("nan_fold_scope", "root", "loop")
    a.sym("rv_nan", "i64", nan_scope, "serial")
    a.domain("nan_fold", nan_scope, "serial", "rv_nan", 8, "thread_private_fold",
             "source-order native max over eight NaN indicators")
    local_nan = a.math("local_pool_nan_max", e("max", a.load("seen"), a.load("nans", (s("rv_nan"),)),
                                                dtype="fp32"),
                       ("seen", "nans"), ("seen",), domains=("threads", "nan_fold"),
                       scope=nan_scope, role="true source NaN reduction carry before lane collective")
    nan_loop = a.node("local_pool_nan_loop", "for", nan_scope, children=(local_nan,), domain="nan_fold")

    controls = _exchange_controls(llvm)
    exchange_nodes = []
    for family, accumulator, start in (("max", "best", 0), ("nan", "seen", 5)):
        for round_index in range(5):
            item = controls[start + round_index]
            inst = item["instruction"]
            peer = "exchange_" + family + "_" + str(round_index)
            a.buffer(peer, (1,), "fp32", "private", sources=a.src("llvm", inst["line"]))
            sync_id = "shuffle_" + family + "_" + str(round_index)
            exchange = ExchangeOperation("dpp", accumulator, accumulator, 64,
                                         item["control"], item["row_mask"],
                                         item["bank_mask"], False, None)
            sync_work = a.work(1, "exchange_rounds")
            a.node(sync_id, "sync", sources=a.src("llvm", inst["line"]),
                   buffer_reads=(accumulator,), buffer_writes=(peer,), work=sync_work,
                   sync=SyncSpec("shuffle", "warp", ("threads",),
                                 "actual subgroup DPP exchange; no CTA memory barrier"),
                   exchange=exchange, semantic_role="one hash-pinned LLVM DPP call")
            update_id = "combine_" + family + "_" + str(round_index)
            update = a.math(update_id, e("max", a.load(accumulator), a.load(peer), dtype="fp32"),
                            (accumulator, peer), (accumulator,), domains=("threads",),
                            role="one source reduction combine paired with the actual DPP control")
            exchange_nodes.extend((sync_id, update_id))

    selected = e("select", e("gt", a.load("seen"), c(0.0, "fp32"), dtype="bool"),
                 e("nan", dtype="fp32"), a.load("best"), dtype="fp32")
    output_cast = a.math("select_nan_and_round", e("cast", selected, dtype=dtype),
                         ("seen", "best"), ("pool_output_value",), domains=("source_output_groups",),
                         role="source NaN propagation then output storage conversion")
    output_guard = e("eq", e("mod", s("tx"), c(16)), c(0), dtype="bool")
    output_store = a.move("store_pool_output", "pool_output_value", "out", SIZE[dtype],
                          ("source_output_groups",), source_indices=(c(0),),
                          dest_indices=(row, c(0)),
                          role="one output store from the leader of each 16-thread reduction group")
    guarded_output = a.node("pool_output_leaders", "if", children=(output_cast, output_store),
                            condition=output_guard,
                            semantic_role="tx%16==0; exactly eight output leaders per CTA")
    root = a.node("thread_region", "parallel",
                  children=(load, cast_vec, nan_vec, init_best, max_loop, init_seen,
                            nan_loop, *exchange_nodes, guarded_output), domain="threads")
    a.deps.extend((
        Dependency("local_max_carry", "carry", local_max, local_max, "best_carry", max_loop,
                   1, a.source_all()),
        Dependency("local_nan_carry", "carry", local_nan, local_nan, "seen_carry", nan_loop,
                   1, a.source_all()),
    ))
    a.links.extend((
        Alignment("tir_parallel_to_thread_partition", "lowered", a.src("tir", "T.parallel(8), T.parallel(128)") +
                  a.src("compile_input", "uint4 input, threadIdx.x*8, output=threadIdx.x>>4") +
                  a.src("llvm", "complete row and input GEP graph"),
                  ("load_pool_row_fragment", "store_pool_output"),
                  "TIR's eight rows×128 taps are exactly 128 threads×8 input values; tx>>4 selects one of eight rows and tx%16 selects its reduction participant"),
        Alignment("two_source_reductions_to_native_collectives", "qualified_macro",
                  a.src("tir", "T.reduce max(taps), T.reduce max(nans)") +
                  a.src("compile_input", "two tl::AllReduce<MaxOp,16,1,0> calls") +
                  a.src("tl_reduce_header", "AllReduce recursive XOR butterfly") +
                  a.src("llvm", "ten DPP calls in two ordered groups of five"),
                  ("local_pool_max_loop", "local_pool_nan_loop", *exchange_nodes),
                  "two separate source reductions, their local carries, all ten actual subgroup exchange sites and all combine operations are explicit; no barriers and no thread-multiplied serial sync"),
        Alignment("public_ncl_core_alias", "host_bound", input_sources + output_sources,
                  ("load_pool_row_fragment", "store_pool_output"),
                  "contiguous public NCL input reshapes to (N*C,L); core (N*C,1) output views back to NCL, with a distinct public output root"),
        Alignment("kernel_size_invocation_unknown", "unknown",
                  a.src("invocation", "/constructor/kernel_size,ceil_mode") +
                  a.src("tir", "T.reduce axis extent 128 and one output row"),
                  ("pool_output_leaders", "store_pool_output"),
                  "kernel_size and ceil_mode were omitted from the invocation artifact; actual TIR proves a width-128 reduction and one output, but the omitted constructor values remain unknown"),
    ))
    ir = a.finish((root,), "max_pool1d_rowreduce")
    ir = replace(ir, schema="ts-c500.execution-ir/1.3",
                 frontend_version="compiled-max-pool1d-rowreduce/1", rule_versions=(RULE,),
                 diagnostics=ir.diagnostics + (Diagnostic(
                     "MAXPOOL1D_INVOCATION_FIELDS_UNKNOWN", "info",
                     "kernel_size and ceil_mode were not recorded by the invocation artifact; actual TIR records a 128-value reduction and one output row",
                     ("source_reduce_values", "store_pool_output"),
                     "do not treat compiled width as constructor invocation metadata"),))
    validate_ir(ir)
    features = ("single_core", "contiguous_ncl_flatten", "rowreduce_one_output",
                "fp32_max_and_nan_reductions", "eight_values_per_thread",
                "sixteen_lane_collectives", "two_five_call_DPP_groups", "no_barrier")
    signature = f"maxpool1d-rowreduce:{dtype}:128:128x8:16"
    refs = a.source_all() + input_sources + output_sources + a.src("pool1d_kernel", "_plan rowreduce branch")
    rule = Rule("m2.max_pool1d_rowreduce", "1", "family",
                SupportDomain(TARGET, (COMPILER,), (signature,), (dtype,), ("group",), features),
                (dtype,), (dtype,),
                "TIR max reduction with separate max-of-NaN-flags and final NaN propagation",
                "actual public NCL/core NC-L reshape, distinct output view, host positions and source hash identities",
                "one 16-byte global vector load/thread; no shared/CTA barrier; actual DPP controls in two collectives",
                "eight source rows×128 taps mapped to 128 threads×8 serial values and 16-lane subgroups; local carry retained",
                "fixed positive typed scalar operation and exchange proxies; no latency/APE/MAPE fitting",
                refs, "implemented")
    registry = RuleRegistry(); registry.register(rule)
    matched = registry.match(StructuralFeatures(TARGET, COMPILER, signature, dtype, "group",
                                                features, refs), "family")
    receipt = CatalogReceipt("ts-c500.production-rules/3", matched, "max_pool1d_rowreduce",
                             features, (rule,), (), (),
                             ("actual C graph and full typed LLVM graph must match the pinned static fixtures",
                              "source kernel_size/ceil_mode omitted; compiled reduction width does not reconstruct invocation metadata",
                              "DPP and comparison costs are proxies, not physical shuffle service or final ISA schedule"))
    return ir, receipt


def extract(bundle):
    data, profile = validate_sources(bundle)
    return assemble(bundle, data, profile)
