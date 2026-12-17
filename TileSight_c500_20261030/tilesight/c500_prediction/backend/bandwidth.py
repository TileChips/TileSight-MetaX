"""Turn Direction 2 C500 read-throughput measurements into a TS Context.

    table = load_bandwidth_table()
    result = analyze(program, arch, options=options, context=context,
                     context_for_launch=table.context_for_launch)
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from types import MappingProxyType
from typing import Mapping, TYPE_CHECKING

if TYPE_CHECKING:
    from tilesight import Context, Launch


DEFAULT_BANDWIDTH_TABLE = Path(__file__).resolve().parents[3] / "profiles/bandwidth_lookup15.json"


def _positive_number(value: object, name: str) -> float:
    if type(value) not in (int, float) or not isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return float(value)


@dataclass(frozen=True)
class BandwidthTable:
    path: Path
    sha256: str
    _rows: Mapping[tuple[int, int], tuple[float, float]]

    def apply(self, context: Context, arch, *, active_sms: int, threads_per_cta: int) -> Context:
        """Replace DDR and L2 caps using total device throughput in bytes/s."""
        key = (active_sms, threads_per_cta)
        try:
            ddr, l2 = self._rows[key]
        except KeyError:
            raise KeyError(f"No certified C500 bandwidth for active_sms={active_sms}, "
                           f"threads_per_cta={threads_per_cta} in {self.path}") from None

        max_util = dict(context.max_util)
        for level, total_bps in (("ddr", ddr), ("l2", l2)):
            field = f"{level}_bandwidth"
            peak_bps = _positive_number(getattr(arch, field, None), f"arch.{field}")
            max_util[level] = total_bps / peak_bps
        return replace(context, max_util=max_util)

    def context_for_launch(self, launch: Launch, arch, active_sms: int, context: Context) -> Context:
        """Use the scheduled full-wave active SMs supplied by ``tilesight.analyze``."""
        return self.apply(context, arch, active_sms=active_sms, threads_per_cta=launch.threads)


def load_bandwidth_table(path: str | Path = DEFAULT_BANDWIDTH_TABLE) -> BandwidthTable:
    """Load certified rows from the measured GB/s table. L2 uses the hot-cache proxy."""
    path = Path(path).resolve()
    raw = path.read_bytes()
    data = json.loads(raw)
    if (not isinstance(data, dict) or data.get("lookup_key") != ["active_AP", "threads_per_CTA"]
            or data.get("unit") != "GB/s = 10^9 B/s" or not isinstance(data.get("groups"), list)):
        raise ValueError(f"{path} must contain a C500 bandwidth table in GB/s keyed by AP and threads")

    rows = {}
    for row in data["groups"]:
        if not isinstance(row, dict):
            raise ValueError(f"{path} contains a non-object bandwidth row")
        if row.get("status") != "certified":
            continue
        key = (row.get("active_AP"), row.get("threads_per_CTA"))
        if any(type(value) is not int or value <= 0 for value in key):
            raise ValueError(f"Invalid C500 bandwidth key {key!r} in {path}")
        if key in rows:
            raise ValueError(f"Duplicate C500 bandwidth key {key} in {path}")
        rows[key] = (
            _positive_number(row.get("DDR_GBps"), f"{key} DDR_GBps") * 1e9,
            _positive_number(row.get("L2_hot_GBps"), f"{key} L2_hot_GBps") * 1e9,
        )
    if not rows:
        raise ValueError(f"No certified C500 bandwidth rows in {path}")
    return BandwidthTable(path, sha256(raw).hexdigest(), MappingProxyType(rows))


def decode_bindings(raw, launches):
    if not isinstance(raw, dict):
        raise ValueError("launch_bandwidth must be a mapping")
    threads = {launch.name: launch.threads for launch in launches}
    bindings = {}
    for name, values in raw.items():
        if name not in threads:
            raise ValueError(f"launch_bandwidth: unknown launch {name}")
        if not isinstance(values, dict) or set(values) != {"key", "ddr", "l2"}:
            raise ValueError(f"{name}: expected bandwidth key, ddr and l2")
        key = values["key"]
        if (not isinstance(key, list) or len(key) != 2
                or not all(type(v) is int and v > 0 for v in key) or key[1] != threads[name]):
            raise ValueError(f"{name}: invalid bandwidth key {key}, threads={threads[name]}")
        for resource in ("ddr", "l2"):
            cap = values[resource]
            if type(cap) not in (float, int) or not 0 < cap <= 1:
                raise ValueError(f"{name}: {resource} utilization must be in (0, 1]")
        bindings[name] = MappingProxyType(dict(values, key=tuple(key)))
    return bindings


def apply_binding(launch, active_sms, context, binding):
    if binding is None:
        return context
    actual = (active_sms, launch.threads)
    if binding["key"] != actual:
        raise ValueError(f"{launch.name}: bandwidth key {binding['key']} differs from TS {actual}")
    return replace(context, max_util=dict(context.max_util, ddr=binding["ddr"], l2=binding["l2"]))


# Replacing a global budget would discard a caller's independent calibration.
# Restrict the automatic rule to the exact domain of the audited read table.
_CERTIFIED_SHA256 = "acd611e30abdb0c8b0d5751349978a2c4e533e19425a1a7fc808b85cc7ff5593"


_STREAM_SHA256 = "385fd8e108c2e19ce143cda1e3f27279e1fe38f849cedaa6c6ef4876dda26787"


def _stream_limits():
    """DDR and hot L2 device totals in bytes/s for one vector output stream."""
    raw = DEFAULT_BANDWIDTH_TABLE.with_name("bandwidth_stream.json").read_bytes()
    if sha256(raw).hexdigest() != _STREAM_SHA256:
        raise ValueError("C500 stream bandwidth differs from the reviewed profile")
    data = json.loads(raw)
    return {(v["active_AP"], v["threads_per_CTA"]):
            tuple(tuple(b * 1e9 for b in v[k]) for k in ("ddr", "l2")) for v in data["groups"]}


def _cold_bytes(launch, context):
    """Weight fixed loop bodies and bound CTA paths, counting only cold moves."""
    from math import prod

    from tilesight import Load, Store

    units = launch.effective_work_units()
    counts = units.group_counts()
    assumptions = dict(context.traffic_assumptions)
    read = write = 0
    vector_output = False
    for name, group in units.groups:
        if group.region_variant is not None or group.effective_fractions:
            return None
        for site in launch.op_sites():
            op = site.op
            load = isinstance(op, Load) and op.source == "global"
            store = isinstance(op, Store) and op.destination == "global"
            if not (load or store):
                continue
            if (site.path not in assumptions or site.in_pipeline
                    or any(part != "body" for _, part in site.chain)):
                return None
            t = assumptions[site.path].traffic
            if (not (t.ddr_read_bytes == t.l2_read_request_bytes == t.payload_read_bytes
                     == (op.bytes if load else 0))
                    or not (t.ddr_write_bytes == t.l2_write_request_bytes == t.payload_write_bytes
                            == (op.bytes if store else 0))):
                return None
            calls = counts[name] * prod(launch.bound_trip_count(launch.loop(k), group)
                                        for k in site.loop_ids)
            read += calls * t.ddr_read_bytes
            write += calls * t.ddr_write_bytes
            if store and calls and op.bytes and op.bytes % (16 * launch.threads) == 0:
                vector_output = True
    if not vector_output or not (0 < write <= read <= 8 * write):
        return None
    return read, write


def _stream_rate(read, write, curve):
    # Only interpolate seconds/byte inside one measured AP/thread key.
    points = (1, 2, 3, 4, 8)
    i = next(i for i, n in enumerate(points) if read <= n * write)
    if read == points[i] * write:
        return curve[i]
    lo, hi = (n / (n + 1) for n in points[i - 1:i + 1])
    alpha = (read / (read + write) - lo) / (hi - lo)
    return 1 / ((1 - alpha) / curve[i - 1] + alpha / curve[i])


def _stream_binding(launch, arch, context, limits, key, decision, fact):
    from .contracts import _digest

    proof = fact.get("stream")
    if proof is None:
        return replace(decision, bandwidth=None, bandwidth_reason="stream_unverified")
    if (not isinstance(proof, dict) or set(proof) != {
            "pattern", "mcbin_sha256", "symbol", "evidence_sha256"}
            or proof["symbol"] != fact["symbol"] or proof["mcbin_sha256"] != fact["mcbin_sha256"]):
        raise ValueError(f"{launch.name}: inconsistent stream evidence")
    _digest(proof["evidence_sha256"], "stream")
    traffic = _cold_bytes(launch, context)
    if proof["pattern"] != "nonvolatile_single_vector16_output" or traffic is None:
        return replace(decision, bandwidth=None, bandwidth_reason="unsupported_traffic")
    read, write = traffic
    binding = {"key": list(key)}
    for level, curve in zip(("ddr", "l2"), limits):
        binding[level] = _stream_rate(read, write, curve) / getattr(arch, level + "_bandwidth")
    name = launch.name
    return replace(decision, bandwidth=decode_bindings({name: binding}, (launch,))[name],
                   bandwidth_reason="measured_stream",
                   evidence=decision.evidence + (_STREAM_SHA256, proof["evidence_sha256"]),
                   assumptions=decision.assumptions + (
                       f"single output stream, hot L2 proxy, CTA-weighted bytes R={read:g} W={write:g}",))


def select_bandwidth(program, arch, options, context, records, decisions, enabled, *, stream=True):
    table = load_bandwidth_table() if enabled else None
    if table and table.sha256 != _CERTIFIED_SHA256:
        raise ValueError("C500 bandwidth profile differs from the reviewed table")

    extra = _stream_limits() if table and stream else {}

    def select(launch, f, d):
        def keep(reason):
            return replace(d, bandwidth=None, bandwidth_reason=reason)

        if not enabled:
            return keep("disabled")
        if f.get("bandwidth", "unknown") != "baseline":
            return keep(f.get("bandwidth", "unknown"))
        if any(dict(context.max_util).get(k, 1.) != 1. for k in ("ddr", "l2")):
            return keep("existing_budget")
        if f["kind"] != "generated" or "mcbin_sha256" not in f:
            return keep("outside_generated_domain")
        if (launch.scheduler != "static_dispatch" or launch.cluster_size != 1
                or options.tail_policy != "full_wave_costs"
                or (d.selected_limit != 1 and not d.has_plan)
                or launch.device_probe is not None):
            return keep("unsupported_mapping")
        active = min(arch.sm_count, launch.effective_work_units().total_count)
        if active == arch.sm_count:
            return keep("full_device")
        key = (active, launch.threads)
        if key not in table._rows:
            if key not in extra:
                return keep("no_exact_key")
            if options.cache != "none" or d.has_plan:
                return keep("unsupported_mapping")
            return _stream_binding(launch, arch, context, extra[key], key, d, f)
        effective = table.apply(context, arch, active_sms=active, threads_per_cta=launch.threads)
        util = dict(effective.max_util)
        binding = {launch.name: {"key": list(key), "ddr": util["ddr"], "l2": util["l2"]}}
        return replace(d, bandwidth=decode_bindings(binding, (launch,))[launch.name],
                       bandwidth_reason="certified", evidence=d.evidence + (table.sha256,),
                       assumptions=d.assumptions + ("read bandwidth proxy, hot L2, shared read/write",))

    selected = tuple(select(l, f, d) for l, f, d in zip(program.launches, records, decisions))
    return selected, table.sha256 if table else None

