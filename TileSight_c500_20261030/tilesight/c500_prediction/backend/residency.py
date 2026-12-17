"""C500 admission from offline evidence. TS owns all phase pricing and scheduling."""
from dataclasses import replace

import tilesight as ts
from tilesight.modeling._pipeline.occupancy_c500 import compute_occupancy_c500
from tilesight.modeling.program.r7_schedule import serial_operations
from tilesight.modeling.program.spatial import SpatialError

from .bandwidth import apply_binding
from .contracts import _digest

_RESOURCES = {"registers_per_thread", "static_shared_memory_bytes", "dynamic_shared_memory_bytes"}


def _match(record, fields, fact, extra):
    if not isinstance(record, dict) or set(record) != set(fields) | set(extra):
        raise ValueError(f"{fact['name']}: incomplete or unexpected resource evidence")
    for k in fields:
        if k not in fact or record[k] != fact[k]:
            raise ValueError(f"{fact['name']}: evidence mismatch for {k}")
        if k in ("block", "grid") and not all(type(n) is int for n in record[k]):
            raise ValueError(f"{fact['name']}: invalid evidence dimensions")
    for k in extra:
        if k.endswith("_sha256"):
            _digest(record[k], k)


def _resources(launch, arch, f, d):
    proof = f.get("cta_proof")
    if proof is not None:
        _match(proof, ("symbol", "grid", "block", "mcbin_sha256"), f,
               ("method", "evidence_sha256"))
        if proof["method"] not in ("disjoint_tiles", "cross_cta_dependency"):
            raise ValueError(f"{d.name}: unknown CTA evidence type")
        d = replace(d, cta_independent=proof["method"] == "disjoint_tiles",
                    evidence=d.evidence + (proof["evidence_sha256"],))
    api = f.get("api")
    res = f.get("resources")
    if res is None:
        if api is not None:
            raise ValueError(f"{d.name}: API requires matching compiled resources")
        return replace(d, unchecked_limits=("static_resources", "occupancy_api"))
    if not isinstance(res, dict) or set(res) != _RESOURCES:
        raise ValueError(f"{d.name}: expected compiled registers and shared memory sizes")
    static = compute_occupancy_c500(arch, threads_per_cta=launch.threads, **res)
    if not static:
        raise ValueError(f"{d.name}: kernel cannot fit on C500")
    # Explain the native bound. Reject divergence if its rounding policy changes.
    warps = (launch.threads + arch.warp_size - 1) // arch.warp_size
    shared = res["static_shared_memory_bytes"] + res["dynamic_shared_memory_bytes"]
    registers = res["registers_per_thread"] * 4 * warps * arch.warp_size
    limits = dict(blocks=arch.max_blocks_per_sm, threads=arch.max_threads_per_sm // launch.threads,
                  warps=arch.max_warps_per_sm // warps)
    if shared:
        limits["smem"] = arch.configurable_smem_capacity // shared
    if registers:
        limits["registers"] = arch.register_capacity_per_sm // registers
    if min(limits.values()) != static:
        raise ValueError(f"{d.name}: inconsistent C500 static limit")
    evidence = d.evidence
    upper = None
    if api is not None:
        _match(api, ("symbol", "block", "mcbin_sha256", "resources"), f,
               ("sm_count", "upper", "query_sha256", "record_sha256", "source_sha256"))
        upper = api["upper"]
        if (type(api["sm_count"]) is not int or api["sm_count"] != arch.sm_count
                or any(type(v) is not int for v in api["resources"].values())
                or type(upper) is not int or not 0 < upper <= static):
            raise ValueError(f"{d.name}: occupancy API conflicts with C500 resources")
        limits["occupancy_api"] = upper
        evidence += (api["record_sha256"], api["query_sha256"], api["source_sha256"])
    if d.selected_limit > min(limits.values()):
        raise ValueError(f"{d.name}: explicit residency exceeds verified upper bound")
    return replace(d, resource_upper=static, api_upper=upper, evidence=evidence,
                   per_resource_limits=tuple(limits.items()),
                   binding_resources=tuple(k for k, n in limits.items() if n == min(limits.values())),
                   unchecked_limits=("dynamic_residency",) + (() if api else ("occupancy_api",)))


def _incompatible(launch, d, f, options):
    if f["kind"] != "generated":
        return "auxiliary_semantics"
    if d.cta_independent is not True:
        return "cta_dependency" if d.cta_independent is False else "cta_unverified"
    if d.api_upper is None:
        return "no_verified_api"
    if f.get("residency") != "baseline" or d.selected_limit != 1 or d.residency_source == "context_override":
        return "preserve_residency"
    if (launch.scheduler != "static_dispatch" or launch.cluster_size != 1
            or options.tail_policy != "full_wave_costs" or options.cache not in ("none", "trace")
            or launch.device_probe is not None):
        return "unsupported_dispatch"
    units = launch.effective_work_units()
    counts = units.group_counts()
    groups = [g for k, g in units.groups if counts[k]]
    if len(groups) != 1:
        return "heterogeneous"
    try:
        if not sum(1 for _ in serial_operations(launch.body, launch, groups[0])):
            return "empty_phases"
    except SpatialError:
        return "nonserial_phases"
    return None


def admission(program, arch, options, context, records, decisions, enabled, require_wait):
    """Return the audited base and an optional program-wide R7 configuration."""
    base, blockers = [], []
    for launch, f, raw in zip(program.launches, records, decisions):
        d = _resources(launch, arch, f, raw)
        issue = _incompatible(launch, d, f, options)
        if issue:
            blockers.append(f"{d.name}/{issue}")
        if not enabled:
            reason = "disabled"
        elif issue:
            reason = issue
        elif d.api_upper == 1:
            reason = "resource_one"
        elif launch.effective_work_units().total_count <= arch.sm_count:
            reason = "no_overlap"
        elif require_wait and d.wait_evidence is not True:
            reason = "historical_wait_gate"
        else:
            reason = "eligible"
        base.append(replace(d, r7_reason=reason, r7_eligible=reason == "eligible"))
    base = tuple(base)
    if not any(d.r7_eligible for d in base):
        return base, None
    if blockers:
        conflict = "R7 incompatible peer: " + ", ".join(blockers)
        return tuple(replace(d, conflicts=(conflict,)) for d in base), None
    limits = {d.name: d.api_upper if d.r7_eligible else 1 for d in base}
    planned = []
    for d in base:
        risks = ("API is a ceiling, not observed occupancy",) if d.r7_eligible else ()
        if d.r7_eligible and d.wait_evidence is not True:
            risks += ("no explicit wait" if d.wait_evidence is False else "wait unverified",)
        planned.append(replace(d, selected_limit=limits[d.name], has_plan=True,
                               residency_source="context_override_r7_upper_bound", assumptions=d.assumptions + risks))
    return base, (replace(options, resident_sharing="r7_interleaved"),
                  replace(context, residency_overrides=limits), tuple(planned))


def schedule(program, arch, options, context, decisions):
    """TS prepares each launch with exactly the costs that the run callback will see."""
    launches = []
    for launch, d in zip(program.launches, decisions):
        active = min(arch.sm_count, launch.effective_work_units().total_count)
        effective = apply_binding(launch, active, context, d.bandwidth)
        single = replace(program, launches=(launch,), edges=())
        try:
            one, = ts.prepare_r7_program(single, arch, options=options, context=effective).launches
        except SpatialError as exc:
            raise SpatialError(f"{launch.name}: {exc}") from exc
        launches.append(one)
    return replace(program, launches=tuple(launches))
