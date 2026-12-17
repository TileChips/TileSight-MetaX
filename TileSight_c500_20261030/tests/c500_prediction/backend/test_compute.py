"""Synthetic CPU contract tests. No activity times are read here."""
from dataclasses import replace

import pytest
import tilesight as ts
from tilesight.c500_prediction.backend import compute, prepare, run
from tilesight.modeling.ir import Timing, ResourceTiming
from tilesight.modeling.ops.schema import (
    ElementwiseOpSpec, ScalarWorkSpec, TensorOperandSpec, TensorResultSpec,
)
from tilesight.modeling.program.snapshot import launch_workload_digest


def fixture(opcode="FMA_F32", threads=128, chains=1, k=32, active=None, *, grid=208,
            mixed=False, attrs=(), **kwargs):
    active = active or threads
    name, engine = compute._OPS[opcode]
    flops = 2. if name == "fma" else 1.
    work = ScalarWorkSpec(op_class=name, count=active*k, engine=engine, dtype="fp32",
                          semantic_flops_per_op=flops, issue_equivalent_flops_per_op=flops,
                          attrs=attrs)
    spec = ElementwiseOpSpec("compiled.scalar", (TensorOperandSpec("x", (threads,), "fp32"),),
                             TensorResultSpec("z", (threads,), "fp32"), (work,)*(2 if mixed else 1))
    body = ts.Sequence((ts.Loop("repeat", 5, ts.Sequence((
        ts.Compute("math", spec, actor="compute", **kwargs),))),))
    launch = ts.Launch("k", body, (ts.WorkAxis("i", grid),), threads=threads, grid=(grid,), residency=1)
    identity = dict(symbol="kernel", block=[threads, 1, 1], mcbin_sha256="a"*64)
    res = dict(registers_per_thread=20, static_shared_memory_bytes=512, dynamic_shared_memory_bytes=0)
    api = dict(identity, resources=res.copy(), sm_count=104, upper=3, record_sha256="a"*64,
               source_sha256="b"*64, query_sha256="c"*64)
    proof = dict(identity, grid=[grid], method="disjoint_tiles", evidence_sha256="d"*64)
    site = dict(path="k/repeat/math", opcode=opcode, pattern="uniform_register_chains",
                active_threads=active, chains=chains, steps=k//chains)
    evidence = dict(owner="baseline", symbol="kernel", mcbin_sha256="a"*64, evidence_sha256="e"*64,
                    workload_sha256=launch_workload_digest(launch), sites=[site])
    fact = dict(identity, grid=[grid], name="k", kind="generated", source_sha256="f"*64, wait=False,
                bandwidth="baseline", residency="baseline", launch_fee="baseline",
                resources=res, api=api, cta_proof=proof, compute=evidence)
    return dict(program=ts.Program((launch,), ()), facts=dict(
        scope="device", protocol_sha256="b"*64, launches=[fact]))


def row(p):
    return p.provenance["compute"]["sites"]["k/repeat/math"]


@pytest.mark.parametrize("opcode", sorted(compute._OPS))
def test_effective_cost_and_combination(opcode):
    args = fixture(opcode)
    original, = args["program"].launches
    p = prepare(**args)
    assert launch_workload_digest(original) == launch_workload_digest(p.program.launches[0])
    assert original.op_sites()[0].op.timing is None
    r = run(p)
    d, = p.launch_decisions
    assert d.has_plan and any("API" in s for s in d.assumptions)
    assert any("FP32" in s for s in d.assumptions)
    assert any("R8" in s for s in d.assumptions)
    assert p.provenance["rules"] == "c500-auto/3.1"
    assert row(p)["reason"] == "measured"
    g, = r.analysis.op("k/repeat/math").cost_groups
    assert g.completion_latency_s > g.service_s[0][1] > 0
    assert g.latency_extra_s == 0
    del args["facts"]["launches"][0]["compute"]
    before = prepare(**args)
    assert before.provenance["rules"] == "c500-auto/2"
    assert "compute" not in before.provenance
    assert before.program.launches[0].cta_schedule != p.program.launches[0].cta_schedule
    assert before.input_fingerprint != p.input_fingerprint
    assert run(before).analysis.to_snapshot() != r.analysis.to_snapshot()


def test_two_limits_and_shared_resource():
    single, wide, many = (row(prepare(**fixture("RCP_F32", t, w, grid=104)))
                          for t, w in [(128, 1), (128, 4), (512, 1)])
    assert single["service_s"] == wide["service_s"] == many["service_s"]/4
    assert single["completion_s"] == single["dependency_s"] > wide["completion_s"]
    assert wide["completion_s"] == wide["issue_s"] > wide["dependency_s"]
    assert many["completion_s"] == many["service_s"] > many["dependency_s"]


@pytest.mark.parametrize("keyword,reason", [
    (dict(active=64), "outside_measurements"), (dict(k=8), "outside_measurements"),
    (dict(chains=3, k=24), "outside_measurements"), (dict(mixed=True), "mixed_work"),
    (dict(attrs=(("custom", True),)), "custom_work"), (dict(latency_extra_s=0.), "explicit_cost"),
    (dict(timing=Timing(2.e-7, (ResourceTiming("cuda", 1.e-7),))), "explicit_cost"),
])
def test_preserve_costs(keyword, reason):
    args = fixture(**keyword)
    p = prepare(**args)
    assert row(p)["reason"] == reason
    assert p.program.launches[0].body == args["program"].launches[0].body


@pytest.mark.parametrize("change", ["wrong_binary", "stale_input", "work", "duplicate",
                                    "opcode", "duration", "path", "bool"])
def test_reject_contradictory_or_unbound(change):
    args = fixture()
    proof = args["facts"]["launches"][0]["compute"]
    site, = proof["sites"]
    if change == "wrong_binary":
        proof["mcbin_sha256"] = "1"*64
    elif change == "stale_input":
        proof["workload_sha256"] = "2"*64
    elif change == "duplicate":
        proof["sites"].append(site.copy())
    else:
        site.update({"work": dict(steps=17), "duration": dict(measured_us=9),
                     "path": dict(path="other"), "bool": dict(chains=True),
                     "opcode": dict(opcode="ADD_F32")}[change])
    with pytest.raises(ValueError):
        prepare(**args)


@pytest.mark.parametrize("change,reason", [
    ("locked", "preserve_ownership"), ("unknown", "preserve_ownership"),
    ("unknown_opcode", "unverified_pattern"), ("partial", "unverified_pattern"),
])
def test_fallback(change, reason):
    args = fixture()
    proof = args["facts"]["launches"][0]["compute"]
    if change == "unknown_opcode":
        proof["sites"][0]["opcode"] = "DIV_F32"
    elif change == "partial":
        proof["sites"][0]["pattern"] = "masked"
    else:
        proof["owner"] = change
    p = prepare(**args)
    assert row(p)["reason"] == reason
    assert p.program.launches[0].body == args["program"].launches[0].body


def test_tamper(tmp_path, monkeypatch):
    args = fixture()
    p = prepare(**args)
    row(p)["completion_s"] = 0.
    with pytest.raises(ValueError):
        run(p)
    bad = tmp_path/"bad.json"
    bad.write_text("{}")
    monkeypatch.setattr(compute, "_PROFILE", bad)
    with pytest.raises(ValueError, match="checksum"):
        prepare(**args)

@pytest.mark.parametrize("dimension", ["capacity", "clock", "util", "latency", "residency"])
def test_caller_parameters_win(dimension):
    from tilesight.modeling.program.options import LatencyTable, LatencyEntry
    args = fixture()
    options = ts.Options(cache="none")
    fallback = replace(options.throughput_fallback, explicit_capacities=(("cuda.fp32.fma", 5.e9),))
    if dimension == "capacity":
        args["options"] = replace(options, throughput_fallback=fallback)
    else:
        args["context"] = dict(
            clock=ts.Context(clock_overrides={"sm": 1.2e9}),
            util=ts.Context(max_util={"cuda": .7}),
            latency=ts.Context(latency_table=LatencyTable((LatencyEntry(arch="*", kind="compute", latency=1.e-6),))),
            residency=ts.Context(residency_overrides={"k": 1}),
        )[dimension]
    p = prepare(**args)
    assert row(p)["reason"] == dict(latency="caller_latency", residency="unsupported_execution").get(
        dimension, "custom_capacity_or_clock")
    assert p.program.launches[0].body == args["program"].launches[0].body
    run(p)


def test_each_launch_priced_separately():
    args = fixture()
    first, = args["program"].launches
    first_fact, = args["facts"]["launches"]
    peer = replace(first, name="other")
    peer_fact = dict(first_fact, name="other")
    del peer_fact["compute"]
    args["program"] = ts.Program((first, peer), (ts.LaunchEdge("k", "other", 0.),))
    args["facts"]["launches"].append(peer_fact)
    p = prepare(**args)
    assert p.program.launches[0].body != first.body
    assert p.program.launches[1].body == peer.body
    run(p)


def test_result_must_show_consumption():
    args = fixture()
    p = prepare(**args)
    del args["facts"]["launches"][0]["compute"]
    result = run(prepare(**args))
    with pytest.raises(ValueError, match="cost differs"):
        compute.verify_compute(p.provenance["compute"], result.analysis)


def two_blocks(first="MUL_F32", second="RCP_F32", chains=1, gap=False):
    args = fixture(first)
    launch, = args["program"].launches
    peer = fixture(second, chains=chains)
    op = replace(peer["program"].launches[0].op_sites()[0].op, op_id="next")
    loop, = launch.body.children
    extra = (ts.Load("ld", "smem", "register", "ldst", bytes=128, actor="compute"),) if gap else ()
    body = replace(loop.body, children=loop.body.children + extra + (op,))
    launch = replace(launch, body=ts.Sequence((replace(loop, body=body),)))
    args["program"] = ts.Program((launch,), ())
    proof = args["facts"]["launches"][0]["compute"]
    peer_site, = peer["facts"]["launches"][0]["compute"]["sites"]
    proof["sites"].append(dict(peer_site, path="k/repeat/next"))
    proof["workload_sha256"] = launch_workload_digest(launch)
    return args


@pytest.mark.parametrize("alu", ["ADD_F32", "MUL_F32", "FMA_F32"])
@pytest.mark.parametrize("special", ["RCP_F32", "RSQ_F32"])
@pytest.mark.parametrize("reverse", [True, False])
def test_serial_chain_contention(alu, special, reverse):
    order = (special, alu) if reverse else (alu, special)
    args = two_blocks(*order)
    args["facts"]["launches"][0]["compute"]["sites"].reverse()
    p = prepare(**args)
    assert p.launch_decisions[0].has_plan
    assert any("common FP32" in x for x in p.launch_decisions[0].assumptions)
    result = run(p)
    for name, opcode in zip(("math", "next"), order):
        path = "k/repeat/" + name
        charged = p.provenance["compute"]["sites"][path]
        separate = row(prepare(**fixture(opcode)))
        assert charged["engine"] == separate["resource"]
        assert charged["contention"] == "c500-fp32-shared/1"
        assert charged["completion_s"] == separate["completion_s"]
        group, = result.analysis.op(path).cost_groups
        assert group.service_s == (("c500_fp32_issue", separate["service_s"]),)


@pytest.mark.parametrize("condition", ["gap", "partial", "multi", "same", "caller", "other"])
def test_no_implicit_merging(condition):
    args = two_blocks(second="ADD_F32" if condition == "same" else "RCP_F32",
                      chains=2 if condition == "multi" else 1, gap=condition == "gap")
    sites = args["facts"]["launches"][0]["compute"]["sites"]
    if condition == "partial":
        sites.pop()
    elif condition == "caller":
        args["context"] = ts.Context(max_util={"c500_fp32_issue": .9})
    elif condition == "other":
        sites[1]["pattern"] = "interleaved"
    p = prepare(**args)
    assert row(p)["resource"] == "cuda"
    assert all("contention" not in s for s in p.provenance["compute"]["sites"].values())
    run(p)
