"""CPU-only official contract probes; never analyze a case or run GPU code."""
from dataclasses import fields
from types import SimpleNamespace
import inspect
from tilesight.modeling.program import contract as C
from tilesight.modeling.program.builder import KernelBuilder
from tilesight.modeling.program.examples.elementwise_add import elementwise_add_program
from tilesight.modeling.program.examples.gemm import gemm_program
from tilesight.modeling.program.options import LatencyEntry, LatencyTable
from tilesight.modeling.program.generic_oracle import GenericOracle
from tilesight.modeling.ops.schema import ScalarWorkSpec, GemmOpSpec


def run_probes():
    reports=[]
    def record(name, fn):
        detail=fn();reports.append({"name":name,"status":"pass","detail":detail})
    def load_compute_store():
        p=elementwise_add_program(m=4,n=8,block_m=4,block_n=8)
        assert [type(x.op).__name__ for x in p.op_sites()]==["Load","Load","Compute","Store"]
        return {"official_program_contract":"constructed", "ops":[type(x.op).__name__ for x in p.op_sites()],"api":"kb.copy -> Load/Store, kb.elementwise -> Compute","analysis":"not_run"}
    record("load_compute_store",load_compute_store)
    def loop_carry_matrix():
        p=gemm_program(m=16,n=16,k=32,block_m=16,block_n=16,block_k=16,stages=1)
        loop=p.launches[0].loops()[0] if callable(p.launches[0].loops) else p.launches[0].loops[0]
        assert loop.trip_count==2 and isinstance(loop.body,C.Pipeline)
        assert loop.body.carries
        assert all(isinstance(x,C.Carry) for x in loop.body.carries)
        assert any(isinstance(x.op.spec,GemmOpSpec) for x in p.op_sites() if isinstance(x.op,C.Compute))
        kb=KernelBuilder("sync_probe",grid={"x":1},threads=64);kb.sync("barrier");kb.sync("wait",kind="wait");kb.sync("arrive",kind="arrive");s=kb.program()
        assert [x.op.sync_kind for x in s.op_sites()]==["barrier","wait","arrive"]
        try:C.Carry("state",C.done("a"),C.done("b"))
        except C.ContractError:pass
        else:raise AssertionError("Carry must target start event")
        return {"loop_trips":loop.trip_count,"carry_count":len(loop.body.carries),"matrix_api":"kb.gemm/GemmOpSpec; kb.mma absent","Carry_semantics":"event dependency, not a numerical interpreter", "sync_kinds":[x.op.sync_kind for x in s.op_sites()]}
    record("loop_carry_sync_matrix",loop_carry_matrix)
    def unsupported_regions():
        kb=KernelBuilder("negative",grid={"x":1},threads=64)
        assert not any(hasattr(kb,name) for name in ("if_","while_","break_","mma"))
        for name in ("If","While","Break"):assert not hasattr(C,name)
        for kind in ("shuffle","fence"):
            try:C.Sync("x",sync_kind=kind)
            except C.ContractError:pass
            else:raise AssertionError("unsupported Sync kind accepted")
        try:C.Sequence((SimpleNamespace(kind="while"),))
        except C.ContractError:pass
        else:raise AssertionError("generic While accepted")
        return {"official_regions":"Op/Sequence/Loop, Pipeline only as Loop body", "new_IR_control":"If/While/Break retained separately; lowering not implemented", "shuffle_fence":"not official Sync kinds"}
    record("unsupported_control_and_sync",unsupported_regions)
    def scalar_contract():
        x=ScalarWorkSpec("add",count=8,engine="cuda",dtype="fp32",semantic_flops_per_op=1)
        assert x.semantic_flops==8 and not hasattr(x,"evaluate")
        assert not any(f.name in {"expression","predicate","implementation"} for f in fields(x))
        try:ScalarWorkSpec("add",count=-1)
        except ValueError:pass
        else:raise AssertionError("negative work accepted")
        return {"semantic_flops":x.semantic_flops,"value_interpreter":False,"negative_count":"rejected"}
    record("scalar_work_boundary",scalar_contract)
    def latency_matching():
        a=LatencyEntry("*","sync",latency=2,condition="barrier",source_file="probe-first")
        b=LatencyEntry("*","sync",latency=9,condition="shuffle",source_file="probe-second")
        value,chosen=LatencyTable((a,b)).lookup({"kind":"sync","condition":"shuffle"},{})
        assert value==2 and chosen==a
        assert {f.name for f in fields(LatencyEntry)} & {"node_id","sync_kind","predicate"}==set()
        assert a.matches({"kind":"sync"})==1
        assert LatencyTable((a,)).lookup({"kind":"compute"},{})==(0.0,None)
        assert LatencyEntry("*","sync",latency=4,unit="cycle").seconds({"sm":2})==2
        return {"matching_fields":["arch","kind","engine","source","destination","op_class","dtype","size_class"],"condition":"descriptive, ignored by matcher","tie":"first entry wins","no_match":"0,None (workflow must distinguish missing cost)"}
    record("latency_match_and_units",latency_matching)
    def completion_vs_extra():
        sync=C.Sync("s");key={"kind":"sync"}
        def get(q,service):
            fake=SimpleNamespace(view=SimpleNamespace(arch_id="probe",clocks_hz=()),context=SimpleNamespace(latency_table=LatencyTable((LatencyEntry("*","sync",latency=3,measured_quantity=q),))))
            extra,_=GenericOracle._latency_extra(fake,sync,key,service)
            return service+extra
        assert get("completion_latency",5)==5 and get("completion_latency",1)==3
        assert get("extra_latency",5)==8
        return {"quantity":"arbitrary synthetic seconds; no target timing","completion":"max(service,L)","extra":"service+L","full_analyze":"not_run"}
    record("cost_quantity_boundary",completion_vs_extra)
    def source_limited_keys():
        # Explicitly a source inspection, not a numerical cost/architecture test.
        text=inspect.getsource(GenericOracle._bind_compute)
        assert 'bindings[0].work.op_class' in text and 'bindings[0].work.dtype.name' in text
        resolve=inspect.getsource(GenericOracle.resolve)
        assert '"kind": "sync"' in resolve
        return {"evidence_kind":"official Python source inspection", "compute_latency":"first work op_class/dtype", "sync_latency":"limited query key; no general node/predicate dispatch", "full_binding":"not_run"}
    record("cost_query_source_boundary",source_limited_keys)
    return reports
