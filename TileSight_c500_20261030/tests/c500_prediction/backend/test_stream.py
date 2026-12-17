"""Synthetic CPU guardrails. No GPU, workload registry, measurement files or target times."""
from dataclasses import replace
from unittest.mock import patch

import pytest
import tilesight as ts
from tilesight.c500_prediction.backend import prepare, run
from tilesight.c500_prediction.backend import bandwidth as bw
from tilesight.c500_prediction.backend.prepare import _prepare
from tilesight.c500_prediction.backend.profiles import load_c500
from tilesight.modeling.program.traffic import Traffic


def vector_case(*, reads=2, repeats=8, blocks=2, threads=128):
    arch, _ = load_c500()
    output = threads * 16
    source = output * reads
    ops = ts.Sequence((
        ts.Load("x", "global", "register", "ldst", bytes=source, actor="compute"),
        ts.Store("y", "register", "global", "ldst", bytes=output, actor="compute"),
    ))
    body = ts.Sequence((ts.Loop("plane", repeats, ops),))
    launch = ts.Launch("vector", body, (ts.WorkAxis("x", blocks),), threads=threads,
                       grid=(blocks,), residency=1, metadata={"source": "vector"})
    program = ts.Program((launch,), (), name="vector_test")
    traffic = (Traffic(payload_read_bytes=source, ddr_read_bytes=source,
                       l2_read_request_bytes=source, register_write_bytes=source),
               Traffic(payload_write_bytes=output, ddr_write_bytes=output,
                       l2_write_request_bytes=output, register_read_bytes=output))
    context = ts.Context.from_arch_utilization(arch, traffic_assumptions=tuple(
        (site.path, ts.TrafficAssumption(t, "cold"))
        for site, t in zip(launch.op_sites(), traffic, strict=True)))
    identity = dict(symbol="vector", mcbin_sha256="1" * 64)
    proof = dict(identity, pattern="nonvolatile_single_vector16_output", evidence_sha256="2" * 64)
    fact = dict(identity, kind="generated", name="vector", source_sha256="3" * 64,
                block=[threads], grid=[blocks], bandwidth="baseline", stream=proof)
    return dict(program=program, context=context, options=ts.Options(cache="none"),
                facts=dict(launches=[fact], scope="device", protocol_sha256="0" * 64))


def test_reviewed_keys_are_disjoint_and_consumed():
    rows = bw._stream_limits()
    assert len(rows) == 10 and rows.keys().isdisjoint(bw.load_bandwidth_table()._rows)
    for (blocks, threads), curves in rows.items():
        x = vector_case(blocks=blocks, threads=threads)
        p = prepare(**x)
        ref = _prepare(**x, stream=False)
        d, = p.launch_decisions
        assert d.bandwidth_reason == "measured_stream" and bw._STREAM_SHA256 in d.evidence
        assert ref.launch_decisions[0].bandwidth is None
        assert p.program == ref.program and p.options == ref.options and p.context == ref.context
        assert run(p).analysis.launch("vector").kernel_body_s > run(ref).analysis.launch("vector").kernel_body_s
        for level, curve in zip(("ddr", "l2"), curves):
            assert d.bandwidth[level] * getattr(p.arch, level + "_bandwidth") == pytest.approx(curve[1])
        assert bw._cold_bytes(p.program.launches[0], p.context) == (
            blocks * threads * 8 * 32, blocks * threads * 8 * 16)


def test_measured_endpoints_and_interpolation_in_seconds_per_byte():
    curve = (1., 2., 3., 4., 8.)
    for n, bps in zip((1, 2, 3, 4, 8), curve):
        assert bw._stream_rate(n, 1, curve) == bps
    assert bw._stream_rate(3, 2, curve) == pytest.approx(1 / (.4 / 1 + .6 / 2))


@pytest.mark.parametrize("change", ["locked", "unknown", "absent", "budget", "multi", "cached",
                                    "skew", "write_heavy", "auxiliary", "amplified", "unmeasured"])
def test_preserve_nonmatching_input(change):
    x = vector_case(reads={"skew": 9, "write_heavy": .5}.get(change, 2),
                    blocks=3 if change == "unmeasured" else 2)
    f, = x["facts"]["launches"]
    if change in ("locked", "unknown"):
        f["bandwidth"] = change
    elif change == "absent":
        del f["stream"]
    elif change == "budget":
        x["context"] = replace(x["context"], max_util={"ddr": .4})
    elif change == "multi":
        f["stream"]["pattern"] = "multiple_outputs"
    elif change == "cached":
        x["options"] = replace(x["options"], cache="trace")
    elif change == "auxiliary":
        f["kind"] = "auxiliary"
    elif change == "amplified":
        (key, entry), tail = x["context"].traffic_assumptions
        new = replace(entry, traffic=replace(entry.traffic, ddr_read_bytes=8192))
        x["context"] = replace(x["context"], traffic_assumptions=((key, new), tail))
    p = prepare(**x)
    assert p.launch_decisions[0].bandwidth is None and p.context == x["context"]


@pytest.mark.parametrize("field,value", [("mcbin_sha256", "b"*64), ("symbol", "other"),
                                         ("evidence_sha256", "bad"), ("p50_us", 1.)])
def test_invalid_evidence_is_rejected(field, value):
    x = vector_case()
    x["facts"]["launches"][0]["stream"][field] = value
    with pytest.raises(ValueError):
        prepare(**x)


def test_reject_a_changed_profile_and_keep_legacy_keys():
    with patch.object(bw, "_STREAM_SHA256", "0" * 64):
        with pytest.raises(ValueError, match="profile"):
            prepare(**vector_case())
    x = vector_case(blocks=4)
    p = prepare(**x)
    assert p.launch_decisions[0].bandwidth_reason == "certified"
    assert p.launch_decisions[0] == _prepare(**x, stream=False).launch_decisions[0]
