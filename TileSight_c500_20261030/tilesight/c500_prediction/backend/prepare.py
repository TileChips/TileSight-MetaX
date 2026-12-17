"""Assemble a single complete, executable C500 prediction from unpriced inputs."""
from dataclasses import replace
import hashlib
import json
from types import MappingProxyType

import tilesight as ts
from tilesight.modeling.program.spatial import SpatialError

from .bandwidth import _STREAM_SHA256, select_bandwidth
from .contracts import LaunchDecision, Prepared, validate_facts, validate_target
from .launch import launch_cost
from .profiles import load_c500
from .residency import admission, schedule


def _base(launch, context, fact):
    limit = context.residency(launch.name)
    if limit is not None:
        source = "context_override"
    elif type(launch.residency) is int:
        limit, source = launch.residency, "launch_explicit"
    else:
        limit, source = 1, "conservative_auto_fallback"
    return LaunchDecision(launch.name, "auto", limit, source, False, None,
                          evidence=tuple(fact[k] for k in ("source_sha256", "mcbin_sha256") if k in fact),
                          wait_evidence=fact.get("wait"))


def _prepare(program, *, facts, target=None, options=None, context=None,
             bandwidth=True, r7=True, r8=True, require_wait=False, stream=True):
    """Private experiment switches allow checks, never force a rule to match."""
    arch, profile = load_c500()
    if options is None:
        options = ts.Options(cache="none", kernel_launch_s=0.)
    if context is None:
        context = ts.Context.from_arch_utilization(arch)
    names = tuple(l.name for l in program.launches)
    if options.resident_sharing != "equal_share" or any(
            l.cta_schedule is not None for l in program.launches):
        raise ValueError("prepare requires an unscheduled equal_share baseline")
    if set(dict(context.residency_overrides)) - set(names):
        raise ValueError("unknown Context residency override")
    validate_target(target, names)
    records = validate_facts(program, facts, target)
    if target is not None:
        target = MappingProxyType(dict(target, launch_names=tuple(target["launch_names"])))
    decisions = tuple(_base(l, context, f) for l, f in zip(program.launches, records))
    provenance = {
        "rules": "c500-auto/2",
        "stream_bandwidth_sha256": _STREAM_SHA256 if bandwidth and stream else None,
        "enabled": (bandwidth, r7, r8), "require_wait": require_wait,
        "architecture_sha256": profile["architecture_sha256"],
        "defaults_sha256": profile["configuration_sha256"],
        "microbenchmark_sha256": profile["microbenchmark_sha256"],
        "protocol_sha256": facts["protocol_sha256"], "scope": facts["scope"],
        "facts_sha256": hashlib.sha256(json.dumps(
            facts, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()).hexdigest(),
    }
    options, decisions, provenance["r8_sha256"] = launch_cost(
        program, options, facts, decisions, r8)
    if any("compute" in f for f in records):
        from .compute import price_compute
        program, decisions, provenance["compute"] = price_compute(
            program, arch, options, context, records, decisions)
        provenance["rules"] = "c500-auto/3.1"
    base, planned = admission(program, arch, options, context, records, decisions, r7, require_wait)
    unpriced = program

    def with_rounding(opts, ctx, current):
        if not any("rounding" in f for f in records):
            return unpriced, current
        from .rounding import price_rounding
        priced, current, provenance["rounding"] = price_rounding(
            unpriced, arch, opts, ctx, records, current)
        provenance["rules"] = "c500-auto/3.2"
        return priced, current

    def with_contention(pg, opts, ctx, current):
        if not any("contention" in f for f in records):
            return pg, ctx, current
        from .contention import price_contention
        pg, ctx, current, provenance["contention"] = price_contention(
            pg, arch, opts, ctx, records, current)
        provenance["rules"] = "c500-auto/3.3"
        return pg, ctx, current

    if planned is not None:
        plan_options, plan_context, proposed = planned
        program, proposed = with_rounding(plan_options, plan_context, proposed)
        decisions, provenance["bandwidth_sha256"] = select_bandwidth(
            program, arch, plan_options, plan_context, records, proposed, bandwidth, stream=stream)
        program, plan_context, decisions = with_contention(
            program, plan_options, plan_context, decisions)
        try:
            program = schedule(program, arch, plan_options, plan_context, decisions)
        except SpatialError as exc:
            base = tuple(replace(d, conflicts=(f"R7 fallback: {exc}",)) for d in base)
            planned = None
        else:
            options, context = plan_options, plan_context
    if planned is None:
        program, base = with_rounding(options, context, base)
        decisions, provenance["bandwidth_sha256"] = select_bandwidth(
            program, arch, options, context, records, base, bandwidth, stream=stream)
        program, context, decisions = with_contention(program, options, context, decisions)
    provenance["diagnostics"] = tuple(
        f"{d.name}: {note}" for d in decisions for note in d.conflicts + d.assumptions)
    result = Prepared("auto", program, arch, options, context, decisions, target,
                      MappingProxyType(provenance), "")
    return replace(result, input_fingerprint=result.fingerprint())


def prepare(program, *, facts, target=None, options=None, context=None) -> Prepared:
    """Prepare from trusted, duration-free launch facts. Never queries a device."""
    return _prepare(program, facts=facts, target=target, options=options, context=context)
