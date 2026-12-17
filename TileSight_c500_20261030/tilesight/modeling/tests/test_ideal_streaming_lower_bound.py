"""Explicit resource-sum lower bound: independent of target kernel latency."""
from dataclasses import replace
import pytest
from tilesight.modeling import Kernel,Phase,PhaseRegion,Work,Timing,ResourceTiming,SequenceRegion,LoopRegion,NativeModelOptions,evaluate_region
from tilesight.modeling.program.contract import Load,Sequence,Loop,Launch,Program,WorkAxis,ContractError
from tilesight import program_to_snapshot,program_from_snapshot

def leaf(name,latency,resources):
    return PhaseRegion(Phase(name,actor='serial',owner='stream/test',work=Work('load',bytes=4,attrs={'source':'ddr','destination':'smem'}),timing=Timing(latency,tuple(ResourceTiming(k,v)for k,v in resources.items()))))
def evaluate(a,b,mode='ideal_streaming_lower_bound',count=None):
    from tilesight.modeling.ir import KernelIR,LaunchIR
    k=KernelIR('stream_test',params=(),launches=(LaunchIR(name='main',work_grid=(1,),physical_grid=(1,),threads=128,cluster=(1,1,1),residency='auto',scheduler='static',swizzle=(),periodic_loops=()),));r=SequenceRegion('pair',(a,b),execution_model=mode)
    if count is not None:r=LoopRegion('k',count,r)
    return evaluate_region(k,r,NativeModelOptions())
def test_shared_resource_demands_sum_not_max_individual_times():
    a=leaf('a',8,{'ddr':8,'smem':2});b=leaf('b',7,{'ddr':7,'smem':3});r=evaluate(a,b)
    assert r.total_s==15 and r.total_s>max(8,7);assert dict(r.resource_service_s)=={'ddr':15,'smem':5}
def test_cross_resource_streaming_differs_from_serial():
    a=leaf('a',8,{'ddr':8,'smem':2});b=leaf('b',7,{'ddr':1,'smem':7});r=evaluate(a,b)
    assert r.total_s==9;assert evaluate(a,b,'serial').total_s==15
def test_each_completion_bound_survives():
    a=leaf('a',20,{'ddr':1});b=leaf('b',2,{'smem':2});assert evaluate(a,b).total_s==20;assert evaluate(b,a).total_s==20
@pytest.mark.parametrize('count',[0,1,5])
def test_k_iterations_still_serial_without_cross_iteration_overlap(count):
    a=leaf('a',8,{'ddr':8,'smem':2});b=leaf('b',7,{'ddr':1,'smem':7});assert evaluate(a,b,count=count).total_s==9*count
def test_resources_are_retained_without_fabricated_witness():
    r=evaluate(leaf('a',8,{'ddr':8,'smem':2}),leaf('b',7,{'ddr':1,'smem':7}))
    assert len(r.resource_trace)==4 and all(t.offset_s is None and t.ordering=='aggregate_only'for t in r.resource_trace)
    assert r.kind=='ideal_streaming'and r.estimate_scope=='model_assumption_lower_bound_no_schedule_witness'
def test_empty_resource_list_keeps_completions():assert evaluate(leaf('a',3,{}),leaf('b',5,{})).total_s==5
def test_direct_native_region_rejects_non_memory_and_nested():
    a=leaf('a',1,{'ddr':1});b=leaf('b',1,{'ddr':1});compute=replace(b,phase=replace(b.phase,work=Work('compute',flops=4)))
    with pytest.raises(ValueError):SequenceRegion('pair',(a,compute),execution_model='ideal_streaming_lower_bound')
    with pytest.raises(ValueError):SequenceRegion('pair',(a,SequenceRegion('nested',(b,))),execution_model='ideal_streaming_lower_bound')
def pair():return Load('a','global','smem','ldst',bytes=4,writes=('as',)),Load('b','global','smem','ldst',bytes=4,writes=('bs',))
def test_public_region_optin_and_legacy_snapshot_roundtrip():
    a,b=pair();old=Program((Launch('main',Sequence((a,b)),(WorkAxis('x',1),)),));s=program_to_snapshot(old)
    assert 'execution_model'not in s['launches'][0]['body'];assert program_to_snapshot(program_from_snapshot(s))==s
    n=replace(old,launches=(replace(old.launches[0],body=Sequence((a,b),execution_model='ideal_streaming_lower_bound')),));ss=program_to_snapshot(n)
    assert ss['launches'][0]['body']['execution_model']=='ideal_streaming_lower_bound';assert program_to_snapshot(program_from_snapshot(ss))==ss
@pytest.mark.parametrize('value',['max',None,True,'overlap'])
def test_unknown_execution_mode_rejected(value):
    with pytest.raises(ContractError):Sequence(pair(),execution_model=value)
def test_public_rejects_alias_dependencies_and_sync():
    a,b=pair()
    with pytest.raises(ContractError):Sequence((a,replace(b,writes=a.writes)),execution_model='ideal_streaming_lower_bound')
    with pytest.raises(ContractError):Sequence((a,replace(b,reads=a.writes)),execution_model='ideal_streaming_lower_bound')
    with pytest.raises(ContractError):Sequence((a,),execution_model='ideal_streaming_lower_bound')
def test_completion_trace_has_no_invented_child_starts():
    from tilesight.modeling.program.analysis import _completion_trace
    from types import SimpleNamespace
    r=evaluate(leaf('a',8,{'ddr':8,'smem':2}),leaf('b',7,{'ddr':1,'smem':7}));out=[]
    _completion_trace(r,'pair',0.,(),SimpleNamespace(sites={}),{},out)
    assert [v.start_s for v in out]==[None,None];assert [v.completion_latency_s for v in out]==[8,7]
