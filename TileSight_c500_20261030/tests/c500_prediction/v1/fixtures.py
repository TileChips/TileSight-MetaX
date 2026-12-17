"""Manually audited CONTRACT fixtures. Not automatic extraction or real case IR.

Numbers illustrate preserved structure; no original tensor or GPU execution.
Sources point to this fixture's identity, not falsely to compiler evidence.
"""
import hashlib
from pathlib import Path
from tilesight.c500_prediction.execution_ir.schema import *

U = Unknown("not lowered in M0", "Program pricing / dynamic path not certified")
def c(n, dtype="i64"): return Expr("const", dtype, value=n)
def sym(name, dtype="i64"): return Expr("symbol", dtype, symbol=name)
def op(name, a, b, dtype="i64"): return Expr(name, dtype, (a,b))
def refs(layer="fixture"):
    return (SourceRef("manual-contract-fixture", hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), layer,
                      "fixtures.py: hand-constructed structural witness; not extracted", "manual", "assumption"),)
def work(unit="scalar_evaluations", domains=(), actual=None):
    return Work(1,c(1),unit,domains,(),c(1) if actual is None else actual,U,"unbound",U)
def dim(n): return Fact("assumption", n,"count", refs(),"synthetic contract fixture only")
def stage(roots, bindings=()):
    return Stage("stage0",0,"contract_kernel","core","manual", "a"*64,"b"*64,
                 (dim(1),dim(1),dim(1)),(dim(128),dim(1),dim(1)),bindings,roots,refs())
def types(): return MathTypes("fp32","fp32","float","fp32",U,"round-to-nearest assumed for fixture")
def buffer(name, space, size, identity="workspace"):
    return Buffer(name,"root",space,"fp32",(c(size),),(c(1),),"row_major",identity=identity,sources=refs())

def scan_fixture():
    scopes=(Scope("root",None,"kernel"),Scope("tile_scope","root","loop"),Scope("thread_scope","tile_scope","threads"),Scope("prefix_scope","thread_scope","loop"))
    symbols=(Symbol("tile","i64","tile_scope","loop"),Symbol("tx","i64","thread_scope","thread"),
             Symbol("i","i64","prefix_scope","loop"),Symbol("prefix_v","fp32","prefix_scope","ssa"),
             Symbol("carry_v","fp32","tile_scope","phi"))
    domains=(Domain("tiles","tile_scope","serial","tile",c(32),None,"tile","serial tiles",refs()),
             Domain("threads","thread_scope","threads","tx",c(128),None,"threadIdx.x","128 replicated prefix computations",refs()),
             Domain("prefix","prefix_scope","serial","i",c(128),None,"prefix_depth","dependent prefix sequence",refs()))
    addr=Address("shared",(sym("i"),),op("mul",sym("i"),c(4)),c(True,"bool"),"shared")
    outaddr=Address("out",(op("add",op("mul",sym("tile"),c(128)),c(0)),),op("mul",sym("tile"),c(512)),op("eq",sym("tx"),c(0),"bool"),"global")
    nodes=(Node("tile_loop","for","tile_scope",refs(),("carry_phi","thread_region"),"tiles"),
           Node("carry_phi","phi","tile_scope",refs(),outputs=("carry_v",),types=types()),
           Node("thread_region","parallel","thread_scope",refs(),("barrier_before","prefix_loop","write_if","barrier_after"),"threads"),
           Node("barrier_before","sync","thread_scope",refs("maca_fixture"),work=work("barrier_rounds",("tiles",)),sync=SyncSpec("barrier","cta",("threads",),"acq_rel_shared")),
           Node("prefix_loop","for","prefix_scope",refs(),("exchange","prefix_math"),"prefix"),
           Node("exchange","read","prefix_scope",refs(),address=addr,work=work("bytes",("tiles","threads","prefix"))),
           Node("prefix_math","math","prefix_scope",refs(),expression=op("add",Expr("load","fp32",(sym("i"),),buffer="shared"),sym("carry_v","fp32"),"fp32"),outputs=("prefix_v",),inputs=("carry_v",),types=types(),work=work(domains=("tiles","threads","prefix"))),
           Node("write_if","if","thread_scope",refs(),("write_out",),condition=op("eq",sym("tx"),c(0),"bool")),
           Node("write_out","write","thread_scope",refs(),address=outaddr,work=work("bytes",("tiles",))),
           Node("barrier_after","sync","thread_scope",refs("llvm_fixture"),work=work("barrier_rounds",("tiles",)),sync=SyncSpec("barrier","cta",("threads",),"acq_rel_shared")))
    deps=(Dependency("prefix_recurrence","carry","prefix_math","prefix_math","prefix_v","prefix_loop",1,refs()),
          Dependency("tile_carry","carry","prefix_math","carry_phi","carry_v","tile_loop",1,refs()),
          Dependency("shared_exchange","memory","exchange","prefix_math",None,None,0,refs()),
          Dependency("before_after","sync_order","barrier_before","barrier_after",None,None,0,refs()))
    return ExecutionIR(VERSION,"manual_scan","m0-fixture/1",(),"manual_contract_fixture",scopes,symbols,
                       (buffer("shared","shared",128),buffer("out","global",4096,"public_output")),domains,nodes,deps,(stage(("tile_loop",)),),
                       alignments=(Alignment("many_layers","lowered_from",refs("tir_fixture")+refs("maca_fixture")+refs("llvm_fixture"),("prefix_math",),"one work item, three provenance links"),))

def arg_fixture():
    # Both true condition and unknown actual iterations survive serialization.
    scopes=(Scope("root",None,"kernel"),Scope("search_scope","root","while"))
    symbols=(Symbol("j","i64","search_scope","loop"),Symbol("best","fp32","root","parameter"))
    cond=op("lt",sym("j"),c(4096),"bool")
    equal=op("eq",Expr("load","fp32",(sym("j"),),buffer="x"),sym("best","fp32"),"bool")
    nodes=(Node("search","while","search_scope",refs(),("test","advance"),condition=cond),
           Node("test","if","search_scope",refs(),("early_break",),condition=equal),
           Node("early_break","break","search_scope",refs()),
           Node("advance","math","search_scope",refs(),expression=op("add",sym("j"),c(1)),
                work=work(actual=Unknown("first-hit data path unavailable; full inputs deleted", "actual early-break iterations unknown"))))
    return ExecutionIR(VERSION,"manual_arg","m0-fixture/1",(),"manual_contract_fixture",scopes,symbols,
                       (buffer("x","global",4096,"public_input"),),(),nodes,(),(stage(("search",)),))
