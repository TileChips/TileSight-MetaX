"""Costs of verified single-operation RN mode guards on C500.

A proof covers one unrolled burst within a CTA. The compiler evidence supplier
owns control flow, mask, instruction identity and the one-to-one mapping. TS
still executes the original loops and handles inter-CTA service contention.
"""
from dataclasses import replace
import hashlib
import json
import math

import tilesight as ts
from tilesight.modeling.ir import ResourceTiming, Timing
from tilesight.modeling.ops.schema import ElementwiseOpSpec
from tilesight.modeling.program.generic_oracle import BindingContext, GenericOracle, WaveView
from tilesight.modeling.program.snapshot import launch_workload_digest

from .compute import _bind
from .contracts import _digest
from .profiles import PROJECT

_PROFILE = PROJECT / "profiles/compute_rounding.json"
_SHA256 = "903b1f6d699f31e37fcc023ed4d9bda7a26da48b72cc2358bf24cfb3f36274df"
_GET, _SET = "native_llvm_mxc_gethwreg", "native_llvm_mxc_sethwreg"
_MATH = {"ieee_add", "ieee_mul", "ieee_fmaf"}
_CAST = {"convert", "native_convert"}


def _proof(launch, fact):
    e = fact["rounding"]
    keys = {"path", "symbol", "mcbin_sha256", "workload_sha256", "evidence_sha256",
            "owner", "pattern", "active_threads", "unrolled", "per_lane", "support_path", "ordinary_fp32"}
    if not isinstance(e, dict) or e.keys() != keys:
        raise ValueError(f"{launch.name}: invalid rounding evidence")
    for key in ("mcbin_sha256", "workload_sha256", "evidence_sha256"):
        _digest(e[key], key)
    if (e["symbol"] != fact["symbol"] or e["mcbin_sha256"] != fact.get("mcbin_sha256")
            or e["workload_sha256"] != launch_workload_digest(launch)):
        raise ValueError(f"{launch.name}: rounding identity mismatch")
    counts = e["per_lane"]
    ordinary = e["ordinary_fp32"]
    if (not isinstance(ordinary, dict) or not ordinary.keys() <= {"add", "mul", "fma"}
            or any(type(v) is not int or v <= 0 for v in ordinary.values())
            or e["owner"] not in ("baseline", "locked", "unknown")
            or not isinstance(e["pattern"], str) or not e["pattern"]
            or not isinstance(counts, dict) or not counts
            or any(not isinstance(k, str) or not k for k in counts)
            or any(type(v) is not int or v <= 0
                   for v in (e["unrolled"], e["active_threads"], *counts.values()))
            or e["active_threads"] > launch.threads):
        raise ValueError(f"{launch.name}: invalid rounding facts")
    sites = {s.path: s for s in launch.op_sites() if isinstance(s.op, ts.Compute)}
    paths = [e["path"]]
    if e["support_path"] is not None:
        paths.append(e["support_path"])
    if any(not isinstance(p, str) or p not in sites for p in paths) or len(set(paths)) != len(paths):
        raise ValueError(f"{launch.name}: missing or duplicate rounding site")
    return e, tuple(sites[p] for p in paths)


def _support(op):
    if not isinstance(op, ts.Compute) or not isinstance(op.spec, ElementwiseOpSpec):
        return None
    if not any(w.op_class == "proxy_native_support" for w in op.spec.operations):
        return None
    data = dict(op.spec.attrs).get("native_support")
    try:
        return json.loads(data)["kind"]
    except (KeyError, TypeError, ValueError):
        return "unknown"


def _check(launch, fact, decision, sites, e, oracle, profile):
    if "compute" in fact:
        raise ValueError("Use one compute cost policy per launch")
    if e["owner"] != "baseline":
        return "preserve_ownership"
    if e["pattern"] != "single_op_rn_guards":
        return "unverified_pattern"
    counts = e["per_lane"]
    cast = len(counts) == 1 and counts.keys() <= _CAST
    if not cast and not counts.keys() <= _MATH:
        return "unsupported_operations"
    units = launch.effective_work_units()
    if (fact["kind"] != "generated" or launch.device_probe is not None or launch.cluster_size != 1
            or launch.scheduler != "static_dispatch" or any(s.in_pipeline for s in sites)):
        return "unsupported_execution"
    if not decision.has_plan and (decision.selected_limit != 1 or (
            units.total_count > profile["sm_count"] and decision.api_upper != 1)):
        return "unresolved_concurrency"
    groups = [g for key, g in units.groups if units.group_counts()[key]]
    if len(groups) != 1 or any(x != 1 for _, x in groups[0].effective_fractions):
        return "variable_work"
    site = sites[0]
    trips = math.prod(launch.bound_trip_count(launch.loop(k), groups[0]) for k in site.loop_ids)
    if not trips or trips % e["unrolled"]:
        raise ValueError(f"{site.path}: inconsistent unrolled repetitions")
    active = e["active_threads"]
    if (str(launch.threads) not in profile["service_cycles"]
            or (active != launch.threads and not (cast and active == 1 and launch.threads == 128))
            or any(not (8 <= n * e["unrolled"] <= 128 if cast else 16 <= n * e["unrolled"] <= 32)
                   for n in counts.values())):
        return "outside_measurements"
    ctx = oracle.context
    if (ctx.clock("sm") is not None or ctx.util("cuda") != 1
            or oracle.options.throughput_fallback.explicit_capacities):
        return "custom_capacity_or_clock"
    for s in sites:
        op = s.op
        if op.timing is not None or op.latency_extra_s is not None:
            return "explicit_cost"
        if (not isinstance(op.spec, ElementwiseOpSpec) or op.actor != "compute"
                or op.engine not in (None, "cuda") or op.effective_fraction != 1
                or s.loop_ids != site.loop_ids):
            return "unsupported_site"
        for w in op.spec.operations:
            if (w.engine.name != "cuda" or w.dtype.name != "fp32"
                    or dict(w.attrs).get("issue_unit") not in (None, "cuda_instruction")):
                return "unsupported_work"
            match = dict(arch=oracle.view.arch_id, kind="compute", engine="cuda",
                         op_class=w.op_class, dtype="fp32")
            if any(v.matches(match) >= 0 for v in ctx.latency_table.entries):
                return "caller_latency"
    work = site.op.spec.operations
    owned = {k: active * n for k, n in counts.items()}
    if "native_convert" in counts:
        owned[_GET], owned[_SET] = owned["native_convert"], 2 * owned["native_convert"]
    for key, amount in owned.items():
        items = [w for w in work if w.op_class == key]
        if len(items) != 1 or items[0].count != amount or items[0].issue_equivalent_flops_per_op != 1:
            raise ValueError(f"{site.path}: inconsistent work for {key}")
    for key, per_lane in e["ordinary_fp32"].items():
        items = [w for w in work if w.op_class == key]
        if (len(items) != 1 or items[0].count < active * per_lane
                or items[0].issue_equivalent_flops_per_op not in (1, 2)):
            raise ValueError(f"{site.path}: unverified ordinary FP32 demand")
    if any(w.op_class in {_GET, _SET, "proxy_native_support"} - owned.keys() for w in work):
        return "ambiguous_support"
    codecs = [s.path for s in launch.op_sites() if _support(s.op) in ("fp16_round_pack_csr", "unknown")]
    if (codecs != [s.path for s in sites[1:]]
            or any(_support(s.op) == "unknown" for s in sites)):
        return "ambiguous_support"
    if len(sites) == 2:
        proxy = sites[1].op.spec.operations
        if ("convert" not in counts or len(proxy) != 1 or proxy[0].op_class != "proxy_native_support"
                or proxy[0].count <= 3 * owned["convert"] or proxy[0].issue_equivalent_flops_per_op != 1):
            raise ValueError(f"{site.path}: inconsistent rounding support")
    return "measured"

def _native(oracle, launch, site, work):
    """Retain the TS service for the remainder, with R7's unit pricing residency."""
    if not work:
        return 0.
    op = replace(site.op, spec=replace(site.op.spec, operations=work))
    units = launch.effective_work_units()
    sms = oracle.view.sm_count
    wave = WaveView("full", sms, min(sms, units.total_count), 1, units.total_count)
    # The native compute oracle only needs the wave and has no cache accesses.
    key = next(k for k, n in units.group_counts().items() if n)
    binding = BindingContext(launch.name, key, (), (), wave, "", oracle.view.arch_id, "", "")
    bound = oracle.resolve(replace(site, op=op), binding, None)
    if bound.latency_extra_s or tuple(k for k, _ in bound.service_s) != ("cuda",):
        raise ValueError(f"{site.path}: expected native CUDA service only")
    return bound.completion_latency_s


def _price(oracle, launch, sites, e, profile):
    counts = e["per_lane"]
    removed = set(counts) | {_GET, _SET}
    n = sum(counts.values())
    hz = profile["clock_hz"]
    for i, site in enumerate(sites):
        work = site.op.spec.operations
        if i == 0:
            remaining = tuple(w for w in work if w.op_class not in removed)
            service = n * profile["service_cycles"][str(launch.threads)] / hz
            issue = n * profile["issue_cycles"] / hz
        else:
            # The measured envelope owns the save and two writes, never packing.
            proxy, = work
            remaining = (replace(proxy, count=proxy.count - 3 * n * e["active_threads"]),)
            service = issue = 0.
        residual = _native(oracle, launch, site, remaining)
        original = _native(oracle, launch, site, work)
        # Measured savings are bounded by actual ordinary arithmetic. No
        # overlap credit for packing, address proxies or a partial warp.
        overlap = 0.
        if i == 0 and e["active_threads"] == launch.threads:
            kind = "narrow" if counts.keys() <= _CAST else "fp32"
            eligible = min(sum(e["ordinary_fp32"].values()), n * profile["overlap_ops"][kind])
            cycles = eligible * (launch.threads // profile["warp_size"]) * profile["ordinary_warp_cycles"]
            overlap = min(residual, cycles / hz)
        total = service + (residual - overlap)
        yield dict(resource="cuda", service_s=total, completion_s=max(total, issue),
                   guarded_service_s=service, overlap_s=overlap, issue_s=issue, residual_s=residual,
                   original_s=original, role="packing" if i else "guarded")


def price_rounding(program, arch, options, context, records, decisions):
    raw = _PROFILE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != _SHA256:
        raise ValueError("C500 rounding profile checksum mismatch")
    profile = json.loads(raw)
    if (arch.freq, arch.warp_size, arch.sm_count) != (
            profile["clock_hz"], profile["warp_size"], profile["sm_count"]):
        raise ValueError("C500 rounding profile architecture mismatch")
    oracle = GenericOracle(arch, options, context)
    launches, updated, report = [], [], {}
    for launch, fact, d in zip(program.launches, records, decisions, strict=True):
        if "rounding" in fact:
            e, sites = _proof(launch, fact)
            reason = _check(launch, fact, d, sites, e, oracle, profile)
            report[e["path"]] = dict(e, reason=reason)
            if reason == "measured":
                prices = {}
                for site, row in zip(sites, _price(oracle, launch, sites, e, profile), strict=True):
                    report.setdefault(site.path, dict(reason=reason, parent=e["path"])).update(row)
                    service = ResourceTiming(row["resource"], row["service_s"])
                    prices[site.op.op_id] = Timing(row["completion_s"], (service,))
                launch = replace(launch, body=_bind(launch.body, prices))
                d = replace(d, evidence=d.evidence + (e["evidence_sha256"], _SHA256),
                            assumptions=d.assumptions + (
                                "RN guarded issue overlaps residual CUDA service within a site",))
        launches.append(launch)
        updated.append(d)
    return replace(program, launches=tuple(launches)), tuple(updated), dict(
        model=profile["model"], profile_sha256=_SHA256, sites=report)
