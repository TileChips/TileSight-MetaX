"""Model-stage schedules retain costs and travel through the native exporter."""
from dataclasses import replace
from types import SimpleNamespace
import json
import math
import random
import pytest
from tilesight.modeling import native_executor as ne
from tilesight.modeling.program.analysis import _service_trace
from tilesight.modeling.program.perfetto import _group_events, _Tids
from tilesight.modeling.program.results import RegionGroupResult


def demand(d, l, s):
    return dict(ddr=d, l2=l, smem=s, ldst=s)


def independent_recurrence(a, b):
    c = [[0.] * 4 for _ in range(3)]
    for i, job in enumerate((a,b), 1):
        for r, resource in enumerate(('ddr','l2','smem'), 1):
            c[i][r] = max(c[i-1][r], c[i][r-1]) + job.get(resource,0.)
    return c


@pytest.mark.parametrize('a,b',[(demand(1.,2.,3.),demand(4.,5.,6.)),
    (demand(0.,2.,1.),demand(0.,1.,3.)),(demand(0.,0.,0.),demand(0.,0.,0.)),
    (demand(7.,0.,1.),demand(1.,0.,0.)),({}, {})])
def test_starts_satisfy_both_dependencies_and_closed_form(a,b):
    c=independent_recurrence(a,b); starts=ne.whole_tile_three_stage_starts(a,b)
    for i,job in enumerate((a,b),1):
        for r,key in enumerate(('ddr','l2','smem'),1):
            assert starts[i-1][key] == max(c[i-1][r],c[i][r-1])
    assert c[2][3] == pytest.approx(ne.whole_tile_three_stage_time(a,b),abs=1e-18)


def test_random_services_no_resource_overlap_and_same_total():
    rng=random.Random(319)
    for _ in range(100):
        a,b=(demand(*(rng.random()*1e-6 for _ in range(3))) for _ in range(2))
        starts=ne.whole_tile_three_stage_starts(a,b)
        for resource in ('ddr','l2','smem'):
            assert starts[1][resource]>=starts[0][resource]+a[resource]
        assert starts[1]['smem']+b['smem']==pytest.approx(ne.whole_tile_three_stage_time(a,b),rel=1e-14)


@pytest.mark.parametrize('bad',[{'ddr':-1.},{'ddr':math.inf},{'ddr':math.nan},
    {'smem':2.,'ldst':1.},{'tensor':1.}])
def test_schedule_does_not_bypass_original_validation(bad):
    with pytest.raises(ne.NativeModelError):ne.whole_tile_three_stage_starts(bad,{})


def evaluate(monkeypatch,mode='whole_tile_three_stage_pipeline'):
    services=(demand(1e-9,2e-9,3e-9),demand(4e-9,5e-9,6e-9))
    children=[]
    # Job 0 is intentionally B, as in Grouped GEMM; no A/B hardcoding.
    for name, svc in zip(('B_next','A_current'),services):
        trace=tuple(ne.ResourceTraceEntry('root/pipe/'+name,name,r,0.,v)for r,v in svc.items())
        children.append(ne.RegionEvaluation(name,'phase',max(svc.values()),max(svc.values()),0.,0.,'leaf','test',resource_trace=trace))
    lookup={x.name:x for x in children}
    monkeypatch.setattr(ne,'_evaluate',lambda child,*args,**kwargs:lookup[child.name])
    region=SimpleNamespace(execution_model=mode,children=tuple(SimpleNamespace(name=x.name)for x in children),name='pipe')
    return ne._evaluate_sequence(region,'root/pipe',None,False),services


def test_native_public_perfetto_flow_and_repeat_boundaries(monkeypatch):
    node,services=evaluate(monkeypatch)
    assert node.total_s == ne.whole_tile_three_stage_time(*services)
    assert dict(node.resource_service_s)=={k:sum(x[k]for x in services)for k in services[0]}
    stage=[x for x in node.resource_trace if x.ordering=='model_hypothesis']
    aliases=[x for x in node.resource_trace if x.resource=='ldst']
    assert len(stage)==6 and all(x.offset_s is None and x.ordering=='aggregate_only'for x in aliases)
    # A nonzero serial prefix and repeated K iterations preserve model labels.
    trace=ne._append_repeat(ne._shift_trace(node.resource_trace,2e-9),ne.TraceRepeat('K',4,node.total_s+3e-9))
    node=replace(node,resource_trace=trace)
    public=_service_trace(node)
    group=RegionGroupResult('default',4,node.total_s,node.total_s,0.,0.,node.strategy,node.estimate_scope,None,'serial',public)
    assert json.loads(json.dumps(group.to_dict()))['service_trace'][0]['ordering']=='model_hypothesis'
    events=[]; tids=_Tids();_group_events(group,1,tids,events,max_periods=2)
    bars=[e for e in events if e.get('ph')=='X']
    assert len(bars)==12 and all(e['args']['hardware_witness']is False for e in bars)
    assert {e['args']['stage']for e in bars}=={'ddr','l2','smem'}
    assert {e['name']for e in bars}=={'B_next','A_current'}
    for e in bars:
        assert e['ts']==e['args']['start_s']*1e6
        assert e['dur']==pytest.approx((e['args']['end_s']-e['args']['start_s'])*1e6)
        assert e['args']['timing_basis']=='whole_tile_three_stage_pipeline'
    # Different resources overlap; same-resource intervals never overlap.
    overlap=False
    for i,x in enumerate(bars):
        for y in bars[i+1:]:
            shared=min(x['ts']+x['dur'],y['ts']+y['dur'])-max(x['ts'],y['ts'])
            if x['tid']==y['tid']:assert shared<=1e-15
            else:overlap |= shared>1e-15
    assert overlap
    assert all(e['args']['omitted_periods']==2 for e in events if e['name'].endswith(' periods'))


def test_ideal_fluid_bound_stays_untimed(monkeypatch):
    node,_=evaluate(monkeypatch,'ideal_streaming_lower_bound')
    assert all(x.offset_s is None and x.ordering=='aggregate_only'for x in node.resource_trace)
