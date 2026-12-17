"""Regression tests for calibrated device-wide regions and unmodified analytical workloads."""
from dataclasses import replace
import json

import pytest

from tilesight.arch.h100_sxm import H100_SXM
from tilesight.modeling import program as ts
from tilesight.modeling.program.device_probe import DeviceProbeRegion, ProbeTerm


def load(name):
    return ts.Load(name, "global", "smem", "tma", bytes=128, actor="compute")


def term(name, method, ops, levels=(0, 1), loops=()):
    return ProbeTerm(name, method, ops, levels, ((1000, 3100), (1000, 3000), (1000, 2900)),
                     tuple(str(i) * 64 for i in range(3)), loops)


def options(**overrides):
    return ts.Options(cache="none", missing_traffic_policy="assume_miss", **overrides)


def test_bracket_uses_actual_loop_trip_count_and_is_charged_once_per_grid():
    arch = H100_SXM()
    launch = ts.Launch("k", ts.Loop("t", 6, load("read")), (ts.WorkAxis("i", 32),), threads=128)
    probe = DeviceProbeRegion("full_body", 32, 128,
                              (term("two pass", "bracket", ("read",), (2, 10), ("t",)),))
    priced = replace(launch, device_probe=probe)
    program = ts.Program((priced,))
    snapshot = ts.program_to_snapshot(program)
    assert snapshot["launches"][0]["device_probe"] == json.loads(json.dumps(probe.canonical()))
    assert ts.program_from_snapshot(snapshot) == program
    result = ts.analyze(program, arch, options=options())
    assert result.launches["k"].kernel_body_s == 2000 / 1e9
    assert result.ops["k/t/read"].count == 32 * 6
    assert not result.launches["k"].slot_completion_s
    with pytest.raises(ValueError, match="bracket"):
        replace(priced, body=ts.Loop("t", 10, load("read")))
    with pytest.raises(ValueError, match="geometry"):
        replace(priced, threads=256)


def test_multiple_terms_cover_real_operations_once():
    launch = ts.Launch("k", ts.Sequence((load("x"), load("y"))), (ts.WorkAxis("i", 4),))
    io = term("io", "enabled", ("x",))
    dual = term("collectives", "difference", ("y",))
    probe = DeviceProbeRegion("full_body", 4, 128, (io, dual))
    result = ts.analyze(ts.Program((replace(launch, device_probe=probe),)), H100_SXM(), options=options())
    assert result.launches["k"].kernel_body_s == 5000 / 1e9
    with pytest.raises(ValueError, match="coverage"):
        replace(launch, device_probe=replace(probe, terms=(io,)))
    with pytest.raises(ValueError, match="only one"):
        replace(probe, terms=(io, replace(dual, op_ids=("x",))))


def test_exposed_region_prepares_only_remaining_phases():
    arch = H100_SXM()
    launch = ts.Launch("k", ts.Sequence(tuple(load(name) for name in ("a", "b", "c"))),
                       (ts.WorkAxis("i", 8),))
    probe = DeviceProbeRegion("exposed_region", 8, 128, (term("b span", "difference", ("b",)),))
    program = ts.Program((replace(launch, device_probe=probe),))
    opt=options(resident_sharing="r7_interleaved", kernel_launch_s=1e-6)
    ctx=ts.Context(residency_overrides={"k":2})
    prepared = ts.prepare_r7_program(program, arch, options=opt, context=ctx)
    assert prepared.launches[0].cta_schedule.phase_ids == ("a", "c")
    result = ts.analyze(prepared, arch, options=opt, context=ctx).launches["k"]
    control=replace(launch, body=ts.Sequence((load("a"), load("c"))))
    residual=ts.prepare_r7_program(ts.Program((control,)), arch, options=opt, context=ctx)
    expected=ts.analyze(residual, arch, options=opt, context=ctx).launches["k"].kernel_body_s
    assert result.kernel_body_s == expected + 2000 / 1e9
    assert result.total_s == result.kernel_body_s + 1e-6
    with pytest.raises(ValueError, match="contiguous"):
        replace(launch, device_probe=replace(probe, terms=(term("invalid", "difference", ("a","c")),)))

