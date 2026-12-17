"""Two tiles/three stages, no target-latency inputs."""
import random
from dataclasses import replace
import pytest
from tilesight.modeling.native_executor import whole_tile_three_stage_time,evaluate_region,NativeModelOptions,NativeModelError
from tilesight.modeling.ir import Phase,Work,Timing,ResourceTiming,KernelIR,LaunchIR
from tilesight.modeling.regions import SequenceRegion,PhaseRegion,LoopRegion
from tilesight.modeling.program.contract import Load,Sequence,Launch,Program,WorkAxis,ContractError
from tilesight import program_to_snapshot,program_from_snapshot
MODE='whole_tile_three_stage_pipeline'
def costs(v):return dict(zip(('ddr','l2','smem'),v),ldst=v[2])
def reference(a,b):
 ends=[0.,0.,0.]
 for row in(a,b):
  prev=0.
  for r,value in enumerate(row):ends[r]=max(prev,ends[r])+value;prev=ends[r]
 return ends[-1]
def test_closed_form_matches_independent_recurrence_100_inputs():
 rng=random.Random(2718)
 for _ in range(100):
  a=[rng.random()*20 for _ in range(3)];b=[rng.random()*20 for _ in range(3)]
  assert whole_tile_three_stage_time(costs(a),costs(b))==pytest.approx(reference(a,b))
def test_example_388245ns_not_a_constant():
 a=[12.160,231.106,58.852];b=[190.543,115.553,29.426]
 assert whole_tile_three_stage_time(costs(a),costs(b))==pytest.approx(388.245)
 assert whole_tile_three_stage_time(costs([24.320,231.106,58.852]),costs(b))==pytest.approx(400.405)
def test_stage_wait_and_drain_survive():
 assert whole_tile_three_stage_time(costs([10,10,10]),costs([10,10,10]))==40
 assert whole_tile_three_stage_time(costs([1,1,20]),costs([1,1,2]))==24
@pytest.mark.parametrize('field,value',[('ldst',99),('cuda',1),('ddr',-1),('l2',float('nan')),('smem',float('inf'))])
def test_bad_or_independent_resource_cannot_be_dropped(field,value):
 a=costs([1,2,3]);a[field]=value
 with pytest.raises(NativeModelError):whole_tile_three_stage_time(a,costs([1,2,3]))
def leaf(name,v,completion=None):
 resources=costs(v);return PhaseRegion(Phase(name,actor='serial',owner='stage/test',work=Work('load',bytes=4,attrs={'source':'ddr','destination':'smem'}),timing=Timing(max(v)if completion is None else completion,tuple(ResourceTiming(r,t)for r,t in resources.items()if t>0))))
def kernel():return KernelIR('test',params=(),launches=(LaunchIR('main',(1,),(1,),128,(1,1,1),'auto','static',(),()),))
@pytest.mark.parametrize('count',[0,1,5])
def test_no_cross_iteration_overlap(count):
 region=LoopRegion('k',count,SequenceRegion('pair',(leaf('a',[1,4,3]),leaf('b',[2,5,6])),execution_model=MODE))
 assert evaluate_region(kernel(),region,NativeModelOptions()).total_s==16*count
def test_original_completion_constraint_not_ignored():
 r=SequenceRegion('pair',(leaf('a',[1,2,3],100),leaf('b',[1,2,3])),execution_model=MODE)
 with pytest.raises(NativeModelError):evaluate_region(kernel(),r)
def test_resource_trace_kept_without_physical_timing_claim():
    from types import SimpleNamespace
    from tilesight.modeling.program.analysis import _completion_trace

    pair = SequenceRegion("pair", (leaf("a", [1, 4, 3]), leaf("b", [2, 5, 6])),
                          execution_model=MODE)
    result = evaluate_region(kernel(), pair)
    assert result.total_s == 16
    assert dict(result.resource_service_s) == {"ddr": 3, "l2": 9, "smem": 9, "ldst": 9}
    assert len(result.resource_trace) == 8
    assert {(t.phase, t.resource): (t.offset_s, t.service_time_s, t.ordering)
            for t in result.resource_trace} == {
        ("a", "ddr"): (0, 1, "model_hypothesis"),
        ("a", "l2"): (1, 4, "model_hypothesis"),
        ("a", "smem"): (5, 3, "model_hypothesis"),
        ("a", "ldst"): (None, 3, "aggregate_only"),
        ("b", "ddr"): (1, 2, "model_hypothesis"),
        ("b", "l2"): (5, 5, "model_hypothesis"),
        ("b", "smem"): (10, 6, "model_hypothesis"),
        ("b", "ldst"): (None, 6, "aggregate_only"),
    }
    # A modeled service start never establishes an op-completion start.
    out = []
    _completion_trace(result, "pair", 0., (), SimpleNamespace(sites={}), {}, out)
    assert [(c.op_id, c.start_s, c.completion_latency_s) for c in out] == [
        ("a", None, 4), ("b", None, 6),
    ]


def test_stage_offsets_follow_independent_recurrence():
    rng = random.Random(2718)
    cases = [([rng.random() * 20 for _ in range(3)], [rng.random() * 20 for _ in range(3)])
             for _ in range(100)]
    cases.extend([([0, 4, 0], [2, 0, 6]), ([10]*3, [10]*3), ([1, 1, 20], [1, 1, 2])])
    for a, b in cases:
        pair = SequenceRegion("pair", (leaf("a", a), leaf("b", b)), execution_model=MODE)
        result = evaluate_region(kernel(), pair)
        actual = {(t.phase, t.resource): t for t in result.resource_trace}
        assert len(actual) == len(result.resource_trace)
        ready = dict.fromkeys(("ddr", "l2", "smem"), 0.)
        for name, row in zip(("a", "b"), (a, b)):
            previous_end = 0.
            for resource, service in zip(ready, row):
                start = max(previous_end, ready[resource])
                previous_end = ready[resource] = start + service
                if service:
                    item = actual.pop((name, resource))
                    assert item.ordering == "model_hypothesis"
                    assert item.offset_s == start
                    assert item.service_time_s == service
            if row[2]:
                proxy = actual.pop((name, "ldst"))
                assert proxy.ordering == "aggregate_only" and proxy.offset_s is None
                assert proxy.service_time_s == row[2]
        assert not actual
        assert result.total_s == pytest.approx(ready["smem"])


def test_snapshot_explicit_mode_and_roundtrip():
 p=Program((Launch('main',Sequence((Load('a','global','smem','ldst',bytes=4,writes=('as',)),Load('b','global','smem','ldst',bytes=4,writes=('bs',))),execution_model=MODE),(WorkAxis('x',1),)),));s=program_to_snapshot(p);assert program_to_snapshot(program_from_snapshot(s))==s


def test_perfetto_marks_only_model_stages_and_preserves_completion_bounds():
    import tilesight as ts
    from tilesight.c500_prediction.backend.profiles import load_c500
    from tilesight.modeling.program import perfetto_trace

    loads = tuple(Load(name, "global", "smem", "ldst", writes=(name + "_s",),
                       access=ts.TileAccess(name, ts.Projection(("i",)), (64,), 2))
                  for name in ("a", "b"))
    program = Program((Launch("main", Sequence(loads, execution_model=MODE), (WorkAxis("i", 1),)),))
    result = ts.analyze(program, load_c500()[0], options=ts.Options(cache="trace"))
    group = result.regions["main"].groups[0]
    assert [(c.op_id, c.start_s) for c in group.completion_trace] == [("a", None), ("b", None)]
    events = perfetto_trace(result)["traceEvents"]
    assert not any(e.get("cat") == "completion" for e in events)
    stages = [e for e in events if e.get("cat") == "service"]
    assert len(stages) == 6
    assert {(e["name"], e["args"]["stage"]) for e in stages} == {
        (name, stage) for name in ("a", "b") for stage in ("ddr", "l2", "smem")
    }
    services = {(s.op_id, s.resource): s for s in group.service_trace}
    for event in stages:
        args = event["args"]
        service = services[event["name"], args["stage"]]
        assert event["ph"] == "X"
        assert args["timing_basis"] == MODE
        assert args["ordering"] == "model_hypothesis"
        assert args["hardware_witness"] is False
        assert args["start_s"] == service.offset_s
        assert args["end_s"] == service.offset_s + service.service_time_s
        assert event["ts"] == service.offset_s * 1e6
        assert event["dur"] == service.service_time_s * 1e6
