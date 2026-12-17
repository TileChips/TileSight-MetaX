"""Reproducible hardware-independent C500 service and protection tests."""
from dataclasses import replace

import pytest
import tilesight as ts
from tilesight.c500_prediction.backend import contention, prepare, run
from tilesight.c500_prediction.backend.profiles import load_c500
from tilesight.modeling.ops.schema import (
    ElementwiseOpSpec, ScalarWorkSpec, TensorOperandSpec, TensorResultSpec,
)
from tilesight.modeling.program.snapshot import launch_workload_digest
from tilesight.modeling.program.traffic import Traffic


def sample(kind="roundtrip", *, grid=520, upper=3, threads=256, more=False):
    items, traffic, body = [], [], []

    def add(name, count, size, **fields):
        key = "k/" + name + "/read_" + name
        move = ts.Load("read_" + name, "global", "register", "ldst", actor="compute", bytes=size)
        body.append(ts.Loop(name, count, move))
        items.append(dict(pattern=kind, owner="baseline", path=key, active_threads=threads, **fields))
        v = Traffic(payload_read_bytes=size, register_write_bytes=size,
                    ddr_read_bytes=size, l2_read_request_bytes=size)
        traffic.append((key, ts.TrafficAssumption(v, "Logical input")))

    if kind == "byte_load":
        add("copy", 4, 16*threads, stride_bytes=32, aligned=True, disjoint=True)
    elif kind == "uniform_pair":
        add("stream", 128, 12*threads, lane_streams=1, unroll=8, contiguous=True)
        add("reuse", 128, 8*threads, lane_streams=0, unroll=16, contiguous=True)
    else:
        if kind == "roundtrip":
            ops = dict(fma=24, convert=24, promote=24)
            config = dict(arithmetic="fma", chains=4, instructions=24)
        else:
            ops = dict(integer_max=1, shift=1, shuffle=1)
            config = dict(integer="u32", stages=5)
        if more:
            ops["mul"] = 1
        work = tuple(ScalarWorkSpec(op_class=c, count=k*threads, dtype="fp32", engine="cuda",
                                    semantic_flops_per_op=1., issue_equivalent_flops_per_op=1.)
                     for c, k in ops.items())
        spec = ElementwiseOpSpec("fragment", (TensorOperandSpec("x", (threads,), "fp32"),),
                                 TensorResultSpec("y", (threads,), "fp32"), work)
        body.append(ts.Loop("stages", 5, ts.Compute("math", spec, actor="compute")))
        items.append(dict(path="k/stages/math", owner="baseline", pattern=kind, active_threads=threads, **config))
    launch = ts.Launch("k", ts.Sequence(tuple(body)), (ts.WorkAxis("x", grid),),
                       threads=threads, grid=(grid,), residency=1)
    ident = dict(symbol="unit", mcbin_sha256="1"*64)
    p = dict(ident, workload_sha256=launch_workload_digest(launch), sites=items, evidence_sha256="2"*64)
    ident.update(block=[threads])
    res = dict(registers_per_thread=12, static_shared_memory_bytes=0, dynamic_shared_memory_bytes=0)
    api = dict(ident, resources=res, sm_count=104, upper=upper, source_sha256="3"*64,
               query_sha256="4"*64, record_sha256="5"*64)
    cta = dict(ident, grid=[grid], method="disjoint_tiles", evidence_sha256="6"*64)
    f = dict(ident, grid=[grid], name="k", kind="generated", source_sha256="7"*64,
             resources=res, api=api, wait=False, bandwidth="baseline", launch_fee="baseline",
             residency="baseline", cta_proof=cta, contention=p)
    ctx = ts.Context.from_arch_utilization(load_c500()[0], traffic_assumptions=tuple(traffic))
    return dict(program=ts.Program((launch,), ()), context=ctx,
                facts=dict(scope="device", protocol_sha256="8"*64, launches=[f]))


def rows(p):
    return list(p.provenance["contention"]["sites"].values())


def fact(a):
    return a["facts"]["launches"][0]


@pytest.mark.parametrize("kind", ["roundtrip", "byte_load", "bperm", "uniform_pair"])
def test_consumption_and_history(kind):
    args = sample(kind, threads=128 if kind == "uniform_pair" else 256)
    p = prepare(**args)
    assert p.provenance["rules"] == "c500-auto/3.3"
    assert p.launch_decisions[0].has_plan
    assert any("R8" in note for note in p.launch_decisions[0].assumptions)
    result = run(p)
    for row in rows(p):
        assert row["reason"] == "measured"
        group, = result.analysis.op(row["path"]).cost_groups
        if kind == "roundtrip":
            assert group.service_s == (("cuda", 24*13.488281249999998/p.arch.freq),)
            assert group.completion_latency_s == 24*48.9375/p.arch.freq
        elif kind == "bperm":
            assert set(dict(group.service_s)) == {"cuda", "c500_bperm"}
            assert group.completion_latency_s == pytest.approx(72.45/p.arch.freq)
        else:
            before = dict(args["context"].traffic_assumptions)[row["path"]].traffic
            v = group.traffic_per_execution
            assert v.payload_read_bytes == before.register_write_bytes == v.register_write_bytes
            assert v.ddr_read_bytes == (4096 if kind == "byte_load" else 512*row["lane_streams"]+8)
            assert v.l2_read_request_bytes == (4096*32 if kind == "byte_load" else 512*row["lane_streams"]+16)
    del fact(args)["contention"]
    baseline = prepare(**args)
    assert baseline.provenance["rules"] == "c500-auto/2"
    assert baseline.input_fingerprint != p.input_fingerprint
    assert run(baseline).analysis.launches["k"].kernel_body_s != result.analysis.launches["k"].kernel_body_s


@pytest.mark.parametrize("kind,field,value", [
    ("byte_load", "stride_bytes", 128), ("byte_load", "disjoint", False),
    ("byte_load", "aligned", False), ("roundtrip", "arithmetic", "mul"),
    ("roundtrip", "chains", 1), ("roundtrip", "instructions", 16),
    ("roundtrip", "active_threads", 1), ("roundtrip", "owner", "locked"),
    ("bperm", "stages", 3), ("bperm", "integer", "fp32"),
])
def test_outside_domain_unchanged(kind, field, value):
    args = sample(kind)
    fact(args)["contention"]["sites"][0][field] = value
    p = prepare(**args)
    assert rows(p)[0]["reason"] != "measured"
    del fact(args)["contention"]
    assert run(p).analysis.to_snapshot() == run(prepare(**args)).analysis.to_snapshot()


@pytest.mark.parametrize("key", ["evidence_sha256", "workload_sha256", "symbol", "mcbin_sha256", "target_us"])
def test_reject_untrusted(key):
    args = sample()
    fact(args)["contention"][key] = "not-a-digest"
    with pytest.raises(ValueError):
        prepare(**args)


def test_no_ambiguous_replacement():
    args = sample()
    items = fact(args)["contention"]["sites"]
    items.append(items[0].copy())
    with pytest.raises(ValueError, match="conflicting"):
        prepare(**args)
    assert rows(prepare(**sample(more=True)))[0]["reason"] == "work_mismatch"


def test_uniform_pair_needs_stream_and_occupancy():
    p = prepare(**sample("uniform_pair", threads=128, upper=1))
    assert all(r["reason"] != "measured" for r in rows(p))
    args = sample("uniform_pair", threads=128)
    fact(args)["contention"]["sites"][0]["owner"] = "locked"
    p = prepare(**args)
    assert rows(p)[1]["reason"] == "missing_streaming_pass"
    assert p.context.traffic_assumptions == args["context"].traffic_assumptions


def test_preserve_prior_traffic():
    args = sample("byte_load")
    key, v = args["context"].traffic_assumptions[0]
    args["context"] = replace(args["context"], traffic_assumptions=(
        (key, replace(v, traffic=replace(v.traffic, ddr_read_bytes=1024))),))
    assert rows(prepare(**args))[0]["reason"] == "preserve_traffic"
    fact(args)["bandwidth"] = "locked"
    assert rows(prepare(**args))[0]["reason"] == "custom_bandwidth_or_cache"


def test_profile_integrity_and_price_verifier(monkeypatch, tmp_path):
    args = sample("roundtrip")
    p = prepare(**args)
    result = run(p)
    row = rows(p)[0]
    bad = dict(sites={row["path"]:dict(row, completion_s=0.)})
    with pytest.raises(ValueError, match="differs"):
        contention.verify_contention(bad, result.analysis)
    data = tmp_path/"cost.json"
    data.write_bytes(contention._PROFILE.read_bytes()+b" ")
    monkeypatch.setattr(contention, "_PROFILE", data)
    with pytest.raises(ValueError, match="checksum"):
        prepare(**args)
