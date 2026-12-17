"""Local C500 pricing for verified uniform FP32 register chains.

No instruction discovery or work expansion here. The evidence producer binds
one homogeneous block to a pre-existing TS site. TS owns inter-CTA sharing.
"""
from dataclasses import replace
import hashlib
import json

import tilesight as ts
from tilesight.modeling.ir import ResourceTiming, Timing
from tilesight.modeling.ops.schema import ElementwiseOpSpec
from tilesight.modeling.program.snapshot import launch_workload_digest

from .contracts import _digest
from .profiles import PROJECT

_PROFILE = PROJECT / "profiles/compute_fp32.json"
_SHA256 = "75f886c8d7fee7de0783f54355da6ffbba1f9d690efb49ebbbe7433910f29434"
_OPS = {
    "ADD_F32": ("add", "cuda"), "MUL_F32": ("mul", "cuda"),
    "FMA_F32": ("fma", "cuda"), "RCP_F32": ("rcp", "sfu"),
    "RSQ_F32": ("rsqrt", "sfu"),
}


def _sites(launch, fact):
    proof = fact["compute"]
    fields = {"owner", "symbol", "mcbin_sha256", "workload_sha256", "evidence_sha256", "sites"}
    if not isinstance(proof, dict) or set(proof) != fields:
        raise ValueError(f"{launch.name}: invalid compute proof")
    for k in ("mcbin_sha256", "workload_sha256", "evidence_sha256"):
        _digest(proof[k], k)
    if (proof["symbol"] != fact["symbol"] or proof["mcbin_sha256"] != fact.get("mcbin_sha256")
            or proof["workload_sha256"] != launch_workload_digest(launch)):
        raise ValueError(f"{launch.name}: compute evidence mismatch")
    if proof["owner"] not in ("baseline", "locked", "unknown"):
        raise ValueError(f"{launch.name}: invalid compute ownership")
    if not isinstance(proof["sites"], (tuple, list)) or not proof["sites"]:
        raise ValueError(f"{launch.name}: missing compute sites")
    available = {s.path: s for s in launch.op_sites() if isinstance(s.op, ts.Compute)}
    for item in proof["sites"]:
        if (not isinstance(item, dict)
                or set(item) != {"path", "pattern", "opcode", "active_threads", "chains", "steps"}
                or not all(isinstance(item[k], str) and item[k] for k in ("path", "pattern", "opcode"))
                or any(type(item[k]) is not int or item[k] <= 0
                       for k in ("active_threads", "chains", "steps"))):
            raise ValueError(f"{launch.name}: invalid compute site evidence")
        site = available.pop(item["path"], None)
        if site is None or item["active_threads"] > launch.threads:
            raise ValueError(f"{launch.name}: unknown, duplicate or inconsistent compute site")
        yield site, item


def _reason(site, item, launch, fact, decision, options, context, profile):
    op = site.op
    if fact["compute"]["owner"] != "baseline":
        return "preserve_ownership"
    if op.timing is not None or op.latency_extra_s is not None:
        return "explicit_cost"
    if (fact["kind"] != "generated" or launch.device_probe is not None or site.in_pipeline
            or launch.cluster_size != 1 or launch.scheduler != "static_dispatch"
            or decision.selected_limit != 1 or decision.residency_source == "context_override"
            or op.actor != "compute"):
        return "unsupported_execution"
    units = launch.effective_work_units()
    counts = units.group_counts()
    groups = [g for key, g in units.groups if counts[key]]
    if len(groups) != 1 or any(launch.bound_trip_count(launch.loop(k), groups[0]) == 0
                               for k in site.loop_ids):
        return "variable_or_empty_work"
    if item["pattern"] != "uniform_register_chains" or item["opcode"] not in _OPS:
        return "unverified_pattern"
    if not isinstance(op.spec, ElementwiseOpSpec) or len(op.spec.operations) != 1:
        return "mixed_work"
    work, = op.spec.operations
    name, engine = _OPS[item["opcode"]]
    if (work.op_class != name or work.engine.name != engine or op.engine not in (None, engine)
            or work.dtype.name != "fp32" or op.spec.compute_dtype.name != "fp32"):
        raise ValueError(f"{site.path}: compute opcode conflicts with Program")
    k = item["chains"] * item["steps"]
    if work.count != item["active_threads"] * k:
        raise ValueError(f"{site.path}: compiled work count differs from Program")
    if (launch.threads not in profile["threads"] or item["active_threads"] != launch.threads
            or op.effective_fraction != 1 or item["chains"] not in profile["widths"]
            or not profile["instructions_per_lane"][0] <= k <= profile["instructions_per_lane"][1]):
        return "outside_measurements"
    unit = dict(work.attrs).get("issue_unit")
    expected = 2. if name == "fma" and unit is None else 1.
    if (work.issue_equivalent_flops_per_op != expected or op.spec.attrs
            or set(dict(work.attrs)) - {"issue_unit"}
            or unit is not None and (unit != "cuda_instruction" or engine != "cuda")):
        return "custom_work"
    key = f"{engine}.fp32.{name}"
    if (key in dict(options.throughput_fallback.explicit_capacities)
            or context.clock("sm") is not None or context.util(engine) != 1):
        return "custom_capacity_or_clock"
    match = dict(arch="C500:C500", kind="compute", engine=engine, op_class=name, dtype="fp32")
    if any(e.matches(match) >= 0 for e in context.latency_table.entries):
        return "caller_latency"
    return "measured"


def _price(item, profile):
    # S occupies a shared engine. The other two bounds delay only this CTA.
    coeff = profile["parameters"][item["opcode"]]
    steps = item["steps"]
    k = steps * item["chains"]
    warp_count = item["active_threads"] // profile["warp_size"]
    hz = profile["clock_hz"]
    service = k * warp_count * coeff["warp_service_cycles"] / hz
    dependency = steps * coeff["chain_cycles"] / hz
    issue = k * coeff["warp_issue_cycles"] / hz
    engine = _OPS[item["opcode"]][1]
    return dict(resource=engine, service_s=service, dependency_s=dependency,
                issue_s=issue, completion_s=max(service, dependency, issue))


def _bind(region, prices):
    if isinstance(region, ts.Sequence):
        return replace(region, children=tuple(_bind(c, prices) for c in region.children))
    if isinstance(region, ts.Loop):
        return replace(region, body=_bind(region.body, prices), prologue=_bind(region.prologue, prices),
                       epilogue=_bind(region.epilogue, prices))
    if isinstance(region, ts.Compute) and region.op_id in prices:
        return replace(region, timing=prices[region.op_id])
    return region


def _shared_pair(launch, sites, report, context):
    """Only model contention for two fully bound serial chains in one loop."""
    if len(sites) != 2 or context.util("c500_fp32_issue") != 1:
        return False
    first, second = (s for s, _ in sites)
    if not first.loop_ids or first.loop_ids != second.loop_ids:
        return False
    rows = [report[s.path] for s in (first, second)]
    if (any(r["reason"] != "measured" or r["chains"] != 1 for r in rows)
            or {r["resource"] for r in rows} != {"cuda", "sfu"}):
        return False
    # No unpriced operations, intervening transfers or additional competitors.
    for s in launch.op_sites():
        if s.path in (first.path, second.path):
            continue
        if (not isinstance(s.op, (ts.Load, ts.Store)) or s.op.engine != "ldst"
                or s.op.timing is not None or s.loop_ids):
            return False
    body = launch.loop(first.loop_ids[-1]).body
    return (isinstance(body, ts.Sequence) and len(body.children) == 2
            and all(isinstance(c, ts.Compute) for c in body.children))


def price_compute(program, arch, options, context, records, decisions):
    """Apply a single cost override per proven site before schedule preparation."""
    raw = _PROFILE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != _SHA256:
        raise ValueError("C500 compute profile checksum mismatch")
    profile = json.loads(raw)
    if (arch.freq, arch.warp_size, arch.sm_count) != (
            profile["clock_hz"], profile["warp_size"], profile["sm_count"]):
        raise ValueError("C500 compute profile architecture mismatch")
    launches, updated, report = [], [], {}
    for launch, fact, decision in zip(program.launches, records, decisions, strict=True):
        if "compute" in fact:
            prices = {}
            sites = tuple(_sites(launch, fact))
            evidence = fact["compute"]["evidence_sha256"]
            for site, item in sites:
                reason = _reason(site, item, launch, fact, decision, options, context, profile)
                row = dict(item, reason=reason, evidence_sha256=evidence)
                if reason == "measured":
                    row.update(_price(item, profile))
                report[site.path] = row
            shared = _shared_pair(launch, sites, report, context)
            for site, _ in sites:
                row = report[site.path]
                if row["reason"] != "measured":
                    continue
                if shared:
                    # One reservation, not an additional service on the original engine.
                    row["engine"] = row["resource"]
                    row["resource"] = "c500_fp32_issue"
                    row["contention"] = profile["shared_service"]["model"]
                service = ResourceTiming(row["resource"], row["service_s"])
                prices[site.op.op_id] = Timing(row["completion_s"], (service,))
            if prices:
                launch = replace(launch, body=_bind(launch.body, prices))
                notes = ("FP32 register-chain steady-state costs",)
                if shared:
                    notes += ("common FP32 service bound for serial ALU/SFU chains",)
                decision = replace(decision, evidence=decision.evidence + (evidence, _SHA256),
                                   assumptions=decision.assumptions + notes)
        launches.append(launch)
        updated.append(decision)
    return replace(program, launches=tuple(launches)), tuple(updated), dict(
        profile_sha256=_SHA256, model=profile["model"], sites=report)


def verify_compute(report, result):
    """Check both prices in every native cost group of each calibrated site."""
    for path, row in report["sites"].items():
        if row["reason"] != "measured":
            continue
        groups = result.op(path).cost_groups
        if not groups or any(
            dict(g.provenance).get("cost_source") != "explicit_timing_override"
            or g.service_s != ((row["resource"], row["service_s"]),)
            or g.completion_latency_s != row["completion_s"] or g.latency_extra_s != 0
            for g in groups
        ):
            raise ValueError(f"{path}: TS compute cost differs from prepared prices")
