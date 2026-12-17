"""C500 full-mask instruction and request costs, applied before TS plans CTAs.

Facts are supplied after checking the executable, its active paths and the
mapping to a single site. These are throughput proxies, not cache counters.
"""
from dataclasses import replace
import hashlib
import json
import math

import tilesight as ts
from tilesight.modeling.ir import ResourceTiming, Timing
from tilesight.modeling.ops.schema import ElementwiseOpSpec
from tilesight.modeling.program.generic_oracle import GenericOracle
from tilesight.modeling.program.snapshot import launch_workload_digest
from tilesight.modeling.program.traffic import Traffic

from .compute import _bind
from .contracts import _digest
from .profiles import PROJECT
from .rounding import _native

_PROFILE = PROJECT / "profiles/contention.json"
_SHA256 = "cc6ceb1ce576a6f2fdda474770dba711f5c629e3b55082ffe31602ef37ef6f60"
_FIELDS = {
    "roundtrip": {"arithmetic", "chains", "instructions"},
    "bperm": {"integer", "stages"},
    "uniform_pair": {"lane_streams", "unroll", "contiguous"},
    "byte_load": {"stride_bytes", "aligned", "disjoint"},
}


def _sites(launch, fact):
    proof = fact["contention"]
    keys = {"mcbin_sha256", "symbol", "workload_sha256", "evidence_sha256", "sites"}
    if not isinstance(proof, dict) or proof.keys() != keys:
        raise ValueError("invalid contention evidence")
    for k in ("mcbin_sha256", "workload_sha256", "evidence_sha256"):
        _digest(proof[k], k)
    if (proof["mcbin_sha256"] != fact.get("mcbin_sha256") or proof["symbol"] != fact["symbol"]
            or launch_workload_digest(launch) != proof["workload_sha256"]):
        raise ValueError("contention evidence identity mismatch")
    sites = {s.path: s for s in launch.op_sites()}
    if not isinstance(proof["sites"], (list, tuple)) or not proof["sites"]:
        raise ValueError("expected contention sites")
    lanes = [v.get("lane_streams") for v in proof["sites"]
             if isinstance(v, dict) and v.get("pattern") == "uniform_pair"]
    if lanes and lanes not in ([1], [1, 0]):
        raise ValueError("expected a streaming pass and at most one uniform revisit")
    claimed = set()
    if "compute" in fact:
        raise ValueError("cannot combine register chain and contention evidence in one launch")
    if "rounding" in fact:
        claimed.update((fact["rounding"]["path"], fact["rounding"]["support_path"]))
    for e in proof["sites"]:
        if not isinstance(e, dict) or not isinstance(e.get("pattern"), str):
            raise ValueError("invalid contention site")
        kind = e["pattern"]
        if kind not in _FIELDS or e.keys() != _FIELDS[kind] | {"path", "owner", "pattern", "active_threads"}:
            raise ValueError("unknown contention schema")
        path = e["path"]
        if (not isinstance(path, str) or path not in sites or path in claimed
                or e["owner"] not in ("baseline", "unknown", "locked")
                or type(e["active_threads"]) is not int or not 0 < e["active_threads"] <= launch.threads):
            raise ValueError("missing, conflicting or invalid contention site")
        claimed.add(path)
        yield sites[path], e


def _compute(oracle, launch, site, e, group, profile):
    op = site.op
    t = launch.threads
    kind = e["pattern"]
    if (not isinstance(op, ts.Compute) or not isinstance(op.spec, ElementwiseOpSpec)
            or op.engine not in (None, "cuda") or op.effective_fraction != 1):
        return "unsupported_compute"
    ctx = oracle.context
    if (ctx.clock("sm") is not None or ctx.util("cuda") != 1
            or oracle.options.throughput_fallback.explicit_capacities):
        return "custom_capacity_or_clock"
    work = op.spec.operations
    for w in work:
        if (w.engine.name != "cuda" or w.dtype.name != "fp32" or w.issue_equivalent_flops_per_op != 1
                or dict(w.attrs).get("issue_unit") not in (None, "cuda_instruction")):
            return "unsupported_work"
        match = dict(arch=oracle.view.arch_id, kind="compute", engine="cuda",
                     op_class=w.op_class, dtype="fp32")
        if any(v.matches(match) >= 0 for v in ctx.latency_table.entries):
            return "caller_latency"
    if kind == "roundtrip":
        k = e["instructions"]
        if (type(k) is not int or type(e["chains"]) is not int or e["chains"] not in (4, 8)
                or k not in (16, 24, 32) or e["arithmetic"] not in ("add", "mul", "fma")):
            return "outside_roundtrip"
        required = {"convert": t * k, "promote": t * k, e["arithmetic"]: t * k}
    else:
        k = 1
        if (type(e["stages"]) is not int or e["stages"] not in (3, 5)
                or e["integer"] not in ("i32", "u32") or t not in (256, 512)
                or ctx.util("c500_bperm") != 1 or not site.loop_ids
                or launch.loop(site.loop_ids[-1]).body != op
                or launch.bound_trip_count(launch.loop(site.loop_ids[-1]), group) != e["stages"]):
            return "outside_bperm"
        required = {"integer_max": t, "shift": t, "shuffle": t}
    if len(work) != len(required) or {w.op_class: w.count for w in work} != required:
        return "work_mismatch"
    issue, service = (k * x / profile["clock_hz"] for x in profile["cycles"][str(t)][kind])
    # One envelope owns arithmetic, guard, conversion and promotion. A
    # permutation has its own measured throughput; retain ordinary CUDA work
    # under the envelope, without charging the generic shuffle a second time.
    if kind == "roundtrip":
        resources = (("cuda", service),)
    else:
        other = _native(oracle, launch, site, tuple(w for w in work if w.op_class != "shuffle"))
        resources = (("c500_bperm", service), ("cuda", other))
    return dict(resources=resources, issue_s=issue, completion_s=max(issue, *(d for _, d in resources)),
                original_s=_native(oracle, launch, site, work))


def _traffic(launch, site, e, group, oracle, d, fact, entries, profile):
    t = launch.threads
    n = launch.effective_work_units().total_count
    op = site.op
    steps = math.prod(launch.bound_trip_count(launch.loop(k), group) for k in site.loop_ids)
    if e["pattern"] == "byte_load":
        stride = e["stride_bytes"]
        if (type(stride) is not int or stride not in (16, 32, 64)
                or e["aligned"] is not True or e["disjoint"] is not True
                or t not in (256, 512) or not 3 * profile["sm_count"] <= n <= 16 * profile["sm_count"]
                or steps != 4):
            return "outside_byte_load"
        size = ddr = 16 * t
        l2 = size * stride
        note = "stride-equivalent L2 pressure, no inferred DRAM amplification"
    else:
        lanes = e["lane_streams"]
        if (type(lanes) is not int or lanes not in (0, 1)
                or type(e["unroll"]) is not int or e["unroll"] not in ((8, 16) if lanes else (16,))
                or e["contiguous"] is not True or t != 128 or steps != 128
                or not 4 * profile["sm_count"] <= n <= 42 * profile["sm_count"]
                or not d.has_plan or d.api_upper is None or min(d.selected_limit, d.api_upper) < 3):
            return "outside_uniform_pair"
        # Two contiguous FP32 streams. Eight scalar iterations consume
        # one 32-byte uniform load per stream and warp. Keep the original
        # register delivery, and charge each traversal again at DDR.
        size = (lanes + 2) * 4 * t
        ddr = 4 * t * lanes + 2 * 4
        l2 = 4 * t * lanes + 2 * 4 * (t // profile["warp_size"])
        note = "wide uniform pair, one DDR copy per CTA pass, no cross-pass cache credit"
    ctx = oracle.context
    if (d.bandwidth or fact.get("bandwidth") != "baseline" or "stream" in fact
            or oracle.options.cache != "none" or oracle.options.tail_policy != "full_wave_costs"
            or ctx.util("l2") != 1 or ctx.util("ddr") != 1
            or oracle.view.l2_bandwidth != profile["l2_bandwidth"]):
        return "custom_bandwidth_or_cache"
    if (not isinstance(op, ts.Load) or op.source != "global" or op.destination != "register"
            or op.engine != "ldst" or op.bytes != size or op.access is not None):
        return "unsupported_load"
    a = entries.get(site.path)
    simple = Traffic(payload_read_bytes=size, register_write_bytes=size,
                     ddr_read_bytes=size, l2_read_request_bytes=size)
    if a is None or a.traffic != simple or a.hit_rate_l2 is not None:
        return "preserve_traffic"
    changed = replace(simple, ddr_read_bytes=ddr, l2_read_request_bytes=l2)
    source = "C500 LDG_U8 equivalent L2 request service" if e["pattern"] == "byte_load" else note
    entries[site.path] = replace(a, traffic=changed, source=source)
    return dict(payload=size, l2_request=l2, ddr=ddr, note=note,
                ddr_s=ddr * profile["sm_count"] / oracle.view.ddr_bandwidth,
                l2_s=l2 * profile["sm_count"] / profile["l2_bandwidth"])


def price_contention(program, arch, options, context, records, decisions):
    raw = _PROFILE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != _SHA256:
        raise ValueError("contention profile checksum mismatch")
    profile = json.loads(raw)
    if (arch.freq, arch.warp_size, arch.sm_count) != (
            profile["clock_hz"], profile["warp_size"], profile["sm_count"]):
        raise ValueError("contention profile architecture mismatch")
    oracle = GenericOracle(arch, options, context)
    entries = dict(context.traffic_assumptions)
    report, launches, updates = {}, [], []
    for launch, fact, decision in zip(program.launches, records, decisions, strict=True):
        if "contention" in fact:
            units = launch.effective_work_units()
            groups = [g for key, g in units.groups if units.group_counts()[key]]
            prices, notes = {}, []
            stream_applied = False
            for site, e in _sites(launch, fact):
                kind = e["pattern"]
                if e["owner"] != "baseline":
                    result = "preserve_ownership"
                elif site.op.timing is not None or site.op.latency_extra_s is not None:
                    result = "explicit_cost"
                elif (fact["kind"] != "generated" or launch.device_probe is not None or launch.cluster_size != 1
                      or launch.scheduler != "static_dispatch" or site.in_pipeline or site.op.actor != "compute"
                      or e["active_threads"] != launch.threads or str(launch.threads) not in profile["cycles"]
                      or len(groups) != 1 or any(v != 1 for _, v in groups[0].effective_fractions)):
                    result = "unsupported_execution"
                elif not decision.has_plan and (decision.selected_limit != 1 or (
                        kind != "byte_load" and units.total_count > arch.sm_count and decision.api_upper != 1)):
                    result = "unresolved_concurrency"
                elif kind == "uniform_pair" and e["lane_streams"] == 0 and not stream_applied:
                    result = "missing_streaming_pass"
                elif kind in ("byte_load", "uniform_pair"):
                    result = _traffic(launch, site, e, groups[0], oracle, decision, fact, entries, profile)
                else:
                    result = _compute(oracle, launch, site, e, groups[0], profile)
                if isinstance(result, str):
                    report[site.path] = dict(e, reason=result)
                    continue
                report[site.path] = dict(e, reason="measured", **result)
                if kind == "uniform_pair":
                    stream_applied = True
                if "note" in result:
                    notes.append(result["note"])
                else:
                    resources = tuple(ResourceTiming(k, v) for k, v in result["resources"])
                    prices[site.op.op_id] = Timing(result["completion_s"], resources)
                    notes.append("whole RN round trip owns promotion" if kind == "roundtrip" else
                                 "BPERM contention proxy, shared-memory overlap unverified")
            if prices:
                launch = replace(launch, body=_bind(launch.body, prices))
            if notes:
                evidence = (fact["contention"]["evidence_sha256"], _SHA256)
                decision = replace(decision, evidence=decision.evidence + evidence,
                                   assumptions=decision.assumptions + tuple(notes))
        launches.append(launch)
        updates.append(decision)
    ctx = context
    if entries != dict(context.traffic_assumptions):
        ctx = replace(context, traffic_assumptions=tuple(entries.items()))
    return replace(program, launches=tuple(launches)), ctx, tuple(updates), dict(
        model=profile["model"], profile_sha256=_SHA256, sites=report)


def verify_contention(report, result):
    for path, row in report["sites"].items():
        if row["reason"] != "measured":
            continue
        groups = result.op(path).cost_groups
        if not groups:
            raise ValueError(f"{path}: missing cost groups")
        for g in groups:
            if row["pattern"] in ("byte_load", "uniform_pair"):
                v = g.traffic_per_execution
                ok = ((v.payload_read_bytes, v.ddr_read_bytes, v.l2_read_request_bytes) ==
                      (row["payload"], row["ddr"], row["l2_request"])
                      and math.isclose(dict(g.service_s).get("ddr", 0.), row["ddr_s"], rel_tol=1e-12)
                      and math.isclose(dict(g.service_s).get("l2", 0.), row["l2_s"], rel_tol=1e-12))
            else:
                ok = (dict(g.provenance).get("cost_source") == "explicit_timing_override"
                      and g.service_s == row["resources"] and g.completion_latency_s == row["completion_s"])
            if not ok:
                raise ValueError(f"{path}: TS contention cost differs from preparation")
