"""CPU-only fixtures. Synthetic evidence tests matching, never benchmark accuracy."""
from dataclasses import replace
from unittest.mock import patch

import pytest
import tilesight as ts
from tilesight.c500_prediction.backend import prepare, run
from tilesight.c500_prediction.backend.prepare import _prepare
from tilesight.modeling.program.spatial import SpatialError


def example(counts=(208,), names=("k",)):
    launches, rows = [], []
    for index, (n, name) in enumerate(zip(counts, names)):
        body = ts.Sequence((
            ts.Load("load", "global", "smem", "ldst", bytes=512, actor="compute"),
            ts.Load("read", "smem", "register", "ldst", bytes=512, actor="compute"),
        ))
        launches.append(ts.Launch(name, body, (ts.WorkAxis("i", n),), grid=(n,), residency=1))
        res = dict(registers_per_thread=32, static_shared_memory_bytes=512,
                   dynamic_shared_memory_bytes=0)
        identity = dict(symbol="entry", block=[128, 1, 1], mcbin_sha256=str(index)*64)
        api = dict(identity, resources=res.copy(), sm_count=104, upper=3,
                   record_sha256="a"*64, source_sha256="b"*64, query_sha256="c"*64)
        proof = dict(identity, grid=[n], method="disjoint_tiles", evidence_sha256="d"*64)
        rows.append(dict(identity, name=name, grid=[n], resources=res, api=api, cta_proof=proof,
                         kind="generated", source_sha256="e"*64, wait=True,
                         launch_fee="baseline", residency="baseline", bandwidth="baseline"))
    edges = tuple(ts.LaunchEdge(a,b,1e-6) for a,b in zip(names,names[1:]))
    options = ts.Options(cache="none", kernel_launch_s=0., missing_traffic_policy="assume_miss")
    return dict(program=ts.Program(tuple(launches), edges), options=options,
                facts=dict(scope="device", launches=rows, protocol_sha256="f"*64))


def test_program_wide_mode_and_exact_key_without_leakage():
    x = example((208, 8, 3), ("first", "second", "third"))
    p = prepare(**x)
    assert p.options.resident_sharing == "r7_interleaved"
    assert p.program.edges == x["program"].edges
    assert [d.selected_limit for d in p.launch_decisions] == [3, 1, 1]
    assert all(d.has_plan for d in p.launch_decisions)
    assert [d.bandwidth_reason for d in p.launch_decisions] == [
        "full_device", "certified", "no_exact_key"]
    assert not any(l.cta_schedule for l in x["program"].launches)
    with patch.object(ts, "analyze", wraps=ts.analyze) as fn:
        r = run(p)
        fn.assert_called_once()
    assert r.prediction_us is None
    assert r.launches["second"]["bandwidth_key"] == (8,128)
    assert all(v["pricing_residency"] == 1 for v in r.launches.values())
    with pytest.raises(ValueError, match="unscheduled"):
        prepare(**dict(x, program=p.program))
    with pytest.raises(ValueError, match="changed"):
        run(replace(p, options=replace(p.options, kernel_launch_s=0.)))
    with patch.object(ts, "prepare_r7_program", wraps=ts.prepare_r7_program) as plan:
        off = _prepare(**x, bandwidth=False)
        assert plan.call_count == 3
    assert run(off).analysis.launch("second").kernel_body_s != r.analysis.launch("second").kernel_body_s


@pytest.mark.parametrize("wait", [True, False, None])
def test_wait_is_a_risk_not_a_gate(wait):
    x = example()
    x["facts"]["launches"][0]["wait"] = wait
    d, = prepare(**x).launch_decisions
    assert d.r7_eligible and d.has_plan and d.api_upper < d.resource_upper
    assert d.binding_resources == ("occupancy_api",)
    assert any("wait" in s for s in d.assumptions) == (wait is not True)
    assert _prepare(**x, require_wait=True).launch_decisions[0].has_plan == (wait is True)


@pytest.mark.parametrize("missing", ["api", "cta_proof", "residency"])
def test_no_implicit_permission(missing):
    x = example()
    del x["facts"]["launches"][0][missing]
    p = prepare(**x)
    d, = p.launch_decisions
    assert not d.has_plan and not d.r7_eligible and d.selected_limit == 1
    if missing == "api":
        assert d.resource_upper > 1 and d.api_upper is None and d.r7_reason == "no_verified_api"
    assert run(p).analysis.launch("k").residency == 1


@pytest.mark.parametrize("key,wrong", [
    ("mcbin_sha256", "1"*64), ("block", [64, 2, 1]), ("symbol", "other"),
    ("sm_count", 103), ("upper", 100), ("upper", 0), ("upper", True),
    ("record_sha256", ""), ("query_sha256","bogus"), ("resources", {}),
])
def test_reject_bad_offline_api(key,wrong):
    x = example()
    x["facts"]["launches"][0]["api"][key] = wrong
    with pytest.raises(ValueError):
        prepare(**x)


def test_reject_wrong_proof_and_unsupported_resource():
    x = example()
    f = x["facts"]["launches"][0]
    f["cta_proof"]["grid"] = [207]
    with pytest.raises(ValueError, match="grid"):
        prepare(**x)
    del f["cta_proof"]
    f["resources"]["static_shared_memory_bytes"] = 1 << 22
    with pytest.raises(ValueError, match="cannot fit"):
        prepare(**x)


@pytest.mark.parametrize("what", ["aux", "locked", "dependency", "failure"])
def test_whole_program_fallback(what):
    x = example((208,8), ("k","b"))
    f = x["facts"]["launches"][1]
    if what == "aux":
        f["kind"] = "auxiliary"
    elif what == "locked":
        f["residency"] = "locked"
    elif what == "dependency":
        f["cta_proof"]["method"] = "cross_cta_dependency"
    if what == "failure":
        with patch.object(ts, "prepare_r7_program", side_effect=SpatialError("nonconvergence")):
            p = prepare(**x)
    else:
        p = prepare(**x)
    assert p.launch_decisions[0].conflicts and p.program == x["program"]
    assert p.options.resident_sharing == "equal_share" and not p.context.residency_overrides
    assert not any(d.has_plan for d in p.launch_decisions)
    assert bool(p.launch_decisions[1].bandwidth) == (what != "aux")
    run(p)


def test_no_duplicate_fee_and_body_target():
    x = example((8,), ("k",))
    on, off = run(prepare(**x)), run(_prepare(**x,r8=False))
    assert on.launches["k"]["body_us"] == off.launches["k"]["body_us"]
    assert on.launches["k"]["total_us"] == pytest.approx(
        off.launches["k"]["body_us"] + 2.5590829749474158)
    x["options"] = replace(x["options"], kernel_launch_s=2e-6)
    assert prepare(**x).options.kernel_launch_s == 2e-6
    x["options"] = replace(x["options"], kernel_launch_s=0.)
    target = dict(prediction_field="core_launch.kernel_body_s", timing_scope="core",
                  launch_names=("k",))
    with pytest.raises(ValueError, match="scope"):
        prepare(**x, target=target)
    x["facts"]["scope"] = "body"
    assert prepare(**x, target=target).options.kernel_launch_s == 0.


def test_explicit_and_mixed_ownership():
    x = example((8,8), ("k","b"))
    f = x["facts"]["launches"][0]
    for key in ("locked", "unknown"):
        f.update(launch_fee=key,bandwidth=key)
        p = prepare(**x)
        assert p.options.kernel_launch_s == 0. and not p.launch_decisions[0].bandwidth
        assert p.launch_decisions[1].bandwidth and p.launch_decisions[1].launch_reason=="mixed_ownership"
    x["context"] = ts.Context(max_util={"ddr":0.7,"smem":0.4})
    assert not any(d.bandwidth for d in prepare(**x).launch_decisions)


@pytest.mark.parametrize("bad", ["ape","p50_us","use_r7","prediction_us","case_id"])
def test_strict_facts_allowlist(bad):
    x = example()
    x["facts"]["launches"][0][bad] = 1
    with pytest.raises(ValueError):
        prepare(**x)


def test_names_do_not_select_policy_and_order_is_checked():
    a = example((208,8), ("a","b"))
    b = example((208,8), ("aa","bb"))
    r, s = run(prepare(**a)), run(prepare(**b))
    assert tuple(r.launches.values()) == tuple(s.launches.values())
    b["facts"]["launches"].reverse()
    with pytest.raises(ValueError, match="order"):
        prepare(**b)


def test_default_unbound_and_unverified_inputs():
    x = example()
    x.pop("options")
    x["facts"]["launches"][0].pop("api")
    assert not prepare(**x).launch_decisions[0].has_plan
    x["facts"]["launches"][0]["grid"]=[104]
    with pytest.raises(ValueError, match="grid"):
        prepare(**x)

@pytest.mark.parametrize("wait,extra", [
    (True, ()), (False, ("no explicit wait",)), (None, ("wait unverified",)),
])
def test_r8_r7_bandwidth_diagnostics_survive_combined_preparation(wait, extra):
    x = example((208, 8), ("large", "peer"))
    x["facts"]["launches"][0]["wait"] = wait
    p = prepare(**x)
    large, peer = p.launch_decisions
    assert large.has_plan and peer.has_plan and not peer.r7_eligible
    assert large.assumptions == (
        "sparse-store launch proxy", "R8 grid or block extrapolation",
        "API is a ceiling, not observed occupancy",
    ) + extra
    assert peer.assumptions == (
        "sparse-store launch proxy", "read bandwidth proxy, hot L2, shared read/write",
    )
    expected = tuple(f"{d.name}: {s}" for d in (large, peer) for s in d.assumptions)
    assert p.provenance["diagnostics"] == run(p).diagnostics == expected
    off = _prepare(**x, r8=False)
    assert [d.assumptions for d in off.launch_decisions] == [
        large.assumptions[2:], peer.assumptions[1:]]


def test_r7_fallback_keeps_r8_diagnostics_and_discards_plan_risks():
    x = example()
    with patch.object(ts, "prepare_r7_program", side_effect=SpatialError("probe")):
        p = prepare(**x)
    d, = p.launch_decisions
    assert not d.has_plan
    assert run(p).diagnostics == (
        "k: R7 fallback: k: probe", "k: sparse-store launch proxy",
        "k: R8 grid or block extrapolation",
    )
