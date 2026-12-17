from dataclasses import replace
from unittest.mock import patch

import pytest

from tilesight.arch.h100_sxm import H100_SXM
from tilesight.modeling import program as ts
from tilesight.modeling.program import analysis, r7_schedule


def inputs():
    arch = H100_SXM()
    # Four CTAs on two modeled SMs allow hand checking the two resident issuers.
    arch.sm_count = 2
    access = ts.TileAccess("X", ts.Projection(("i",)), (64,), 2)
    ops = tuple(ts.Load(name, "global", "smem", "tma", access=access, actor="compute")
                for name in ("first", "second"))
    launch = ts.Launch("main", ts.Sequence(ops), (ts.WorkAxis("i", 4),))
    return ts.Program((launch,)), arch, ts.Options(cache="trace", resident_sharing="r7_interleaved"), ts.Context(residency_overrides={"main": 2})


def test_order_is_prepared_before_analyze_and_snapshot_roundtrips():
    base, arch, options, context = inputs()
    with patch.object(analysis, "_analyze_launch", side_effect=AssertionError("analysis during preparation")):
        prepared = ts.prepare_r7_program(base, arch, options=options, context=context)
    restored = ts.program_from_snapshot(ts.program_to_snapshot(prepared))
    assert restored == prepared
    plan = restored.launch("main").cta_schedule
    assert plan.phase_ids == ("first", "second") and len(plan.cache_ctas) == 8
    with patch.object(r7_schedule, "_choose_next", side_effect=AssertionError("selection during analysis")):
        result = ts.analyze(restored, arch, options=options, context=context)
    assert result.launches["main"].kernel_body_s > 0
    assert result.ops["main/first"].count == result.ops["main/second"].count == 4


def test_unprepared_and_stale_plans_cannot_silently_fall_back():
    base, arch, options, context = inputs()
    with pytest.raises(ts.UnsupportedError, match="prepared"):
        ts.analyze(base, arch, options=options, context=context)
    prepared = ts.prepare_r7_program(base, arch, options=options, context=context)
    with pytest.raises(ts.UnsupportedError, match="prepared"):
        ts.analyze(prepared, arch, options=options, context=replace(context, residency_overrides={"main": 1}))
    with pytest.raises(ts.UnsupportedError, match="prepared"):
        ts.analyze(prepared, arch, options=replace(options, resident_sharing="equal_share"), context=context)
    launch = prepared.launch("main")
    plan = launch.cta_schedule
    reordered = replace(plan, cache_ctas=tuple(reversed(plan.cache_ctas)))
    tampered = replace(prepared, launches=(replace(launch, cta_schedule=reordered),))
    with pytest.raises(ts.UnsupportedError, match="cache sequence"):
        ts.analyze(tampered, arch, options=options, context=context)



def test_fixed_issue_order_also_orders_independent_resources():
    phases = (r7_schedule._Phase(5.0, (("a", 0.25),), 0),
              r7_schedule._Phase(1.0, (("b", 1.0),), 1))
    _, events, order = r7_schedule._schedule_ap(2, 2, phases, (0, 0, 1, 1))
    assert order == (0, 0, 1, 1)
    assert [event[0] for event in events] == [0.0, 5.0, 5.0, 10.0]
