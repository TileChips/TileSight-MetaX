"""No device, compiler, campaign data or target timings required."""
from dataclasses import replace
import json

import pytest
import tilesight as ts
from tilesight.c500_prediction.backend import prepare, rounding, run
from tilesight.modeling.ops.schema import (
    ElementwiseOpSpec, ScalarWorkSpec, TensorOperandSpec, TensorResultSpec,
)
from tilesight.modeling.program.snapshot import launch_workload_digest


def inputs(*, kind="convert", grid=32, threads=128, active=None, ordinary=0, k=16,
           support=False, owned=True, **kwargs):
    active = active or threads

    def work(name, amount):
        return ScalarWorkSpec(op_class=name, count=amount, engine="cuda", dtype="fp32",
                              semantic_flops_per_op=1., issue_equivalent_flops_per_op=1.,
                              attrs=(("issue_unit", "cuda_instruction"),))

    amount = active * k
    operations = (work(kind, amount),)
    if kind == "native_convert":
        operations += (work(rounding._GET, amount), work(rounding._SET, amount*2))
    if ordinary:
        operations += (work("add", active * ordinary),)
    spec = ElementwiseOpSpec("expr", (TensorOperandSpec("x", (active,), "fp32"),),
                             TensorResultSpec("y", (active,), "fp32"), operations)
    body = (ts.Compute("op", spec, actor="compute", **kwargs),)
    if support:
        extra = replace(spec, operations=(work("proxy_native_support", amount*6),), attrs=(
            ("native_support", json.dumps(dict(kind="fp16_round_pack_csr"))),))
        body += (ts.Compute("pack", extra, actor="compute"),)
    launch = ts.Launch("k", ts.Sequence((ts.Loop("pass", 5, ts.Sequence(body)),)), (ts.WorkAxis("w", grid),),
                       threads=threads, grid=(grid,), residency=1)
    identity = dict(symbol="kernel", block=[threads, 1, 1], mcbin_sha256="a"*64)
    res = dict(registers_per_thread=16, static_shared_memory_bytes=256, dynamic_shared_memory_bytes=0)
    api = dict(identity, resources=res.copy(), sm_count=104, upper=3, record_sha256="a"*64,
               source_sha256="b"*64, query_sha256="c"*64)
    cta = dict(identity, grid=[grid], method="disjoint_tiles", evidence_sha256="d"*64)
    proof = dict(owner="baseline" if owned else "locked", symbol="kernel", mcbin_sha256="a"*64,
                 evidence_sha256="e"*64, workload_sha256=launch_workload_digest(launch),
                 path="k/pass/op", pattern="single_op_rn_guards", active_threads=active,
                 per_lane={kind: k}, ordinary_fp32={"add": ordinary} if ordinary else {},
                 unrolled=1, support_path="k/pass/pack" if support else None)
    fact = dict(identity, grid=[grid], name="k", kind="generated", source_sha256="f"*64,
                wait=False, bandwidth="baseline", residency="baseline", launch_fee="baseline",
                resources=res, api=api, cta_proof=cta, rounding=proof)
    return dict(program=ts.Program((launch,), ()), facts=dict(
        scope="device", protocol_sha256="f"*64, launches=[fact]))


def report(p):
    assert p.provenance["rules"] == "c500-auto/3.2"
    return p.provenance["rounding"]["sites"]["k/pass/op"]


@pytest.mark.parametrize("kind", ["convert", "native_convert", "ieee_add", "ieee_mul", "ieee_fmaf"])
def test_replaces_only_owned_work_and_replans(kind):
    args = inputs(kind=kind, grid=208, ordinary=48)
    p = prepare(**args)
    row = report(p)
    assert row["reason"] == "measured" and row["residual_s"] > 0
    credit = 16 if kind.endswith("convert") else 32
    assert row["overlap_s"] == pytest.approx(credit * 2 / p.arch.freq, abs=1e-17)
    assert row["completion_s"] == max(44*16/p.arch.freq, row["service_s"])
    assert row["service_s"] == pytest.approx(7.21*16/p.arch.freq + row["residual_s"] - row["overlap_s"])
    r = run(p)
    assert r.analysis.op("k/pass/op").cost_groups[0].service_s == (("cuda", row["service_s"]),)
    assert p.launch_decisions[0].has_plan and any("R8" in s for s in r.diagnostics)
    del args["facts"]["launches"][0]["rounding"]
    base = prepare(**args)
    assert base.provenance["rules"] == "c500-auto/2"
    assert p.program.launches[0].cta_schedule != base.program.launches[0].cta_schedule
    assert args["program"].launches[0].op_sites()[0].op.timing is None


def test_masked_pack_charge_once():
    p = prepare(**inputs(active=1, support=True, k=128))
    row = report(p)
    pack = p.provenance["rounding"]["sites"]["k/pass/pack"]
    assert pack["role"] == "packing" and pack["service_s"] == pack["original_s"]/2
    assert row["residual_s"] == 0 and row["completion_s"] == 44*128/p.arch.freq
    assert row["service_s"] == report(prepare(**inputs(k=128)))["service_s"]
    run(p)


@pytest.mark.parametrize("key,value", [
    ("workload_sha256", "f"*64), ("symbol", "other"), ("mcbin_sha256", "1"*64),
    ("active_threads", True), ("per_lane", {"convert": 19}), ("unrolled", 2),
    ("ordinary_fp32", {"add": 20}), ("ordinary_fp32", {"add": False}),
    ("path", "bad"), ("support_path", "k/pass/op"), ("duration", 99),
])
def test_bad_proof(key, value):
    args = inputs()
    args["facts"]["launches"][0]["rounding"][key] = value
    with pytest.raises(ValueError):
        prepare(**args)


@pytest.mark.parametrize("options,reason", [
    (dict(owned=False), "preserve_ownership"), (dict(latency_extra_s=0.), "explicit_cost"),
    (dict(active=2), "outside_measurements"), (dict(k=4), "outside_measurements"),
    (dict(kind="div"), "unsupported_operations"),
])
def test_no_silent_reprice(options, reason):
    args = inputs(**options)
    p = prepare(**args)
    assert report(p)["reason"] == reason
    assert p.program.launches[0].body == args["program"].launches[0].body


def test_reject_unrelated_support_and_unverified_multiwave():
    a = inputs(support=True)
    a["facts"]["launches"][0]["rounding"]["support_path"] = None
    assert report(prepare(**a))["reason"] == "ambiguous_support"
    a = inputs(grid=208)
    del a["facts"]["launches"][0]["cta_proof"]
    assert report(prepare(**a))["reason"] == "unresolved_concurrency"


def test_integrity(monkeypatch, tmp_path):
    p = prepare(**inputs())
    report(p)["service_s"] = 0.
    with pytest.raises(ValueError, match="changed"):
        run(p)
    path = tmp_path / "invalid.json"
    path.write_text("{}")
    monkeypatch.setattr(rounding, "_PROFILE", path)
    with pytest.raises(ValueError, match="checksum"):
        prepare(**inputs())
