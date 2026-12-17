"""Restore exact historical execution inputs. Never reconstruct a schedule."""
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
from types import MappingProxyType

import tilesight as ts
from tilesight.modeling.program.options import (
    Context, LatencyEntry, LatencyTable, Options, TrafficAssumption,
)
from tilesight.modeling.program.traffic import Traffic

from .bandwidth import decode_bindings
from .contracts import LaunchDecision, Prepared, validate_target
from .profiles import load_c500


def _same_json(restored, frozen):
    # Normalize TS tuples and integer map keys at the JSON boundary before
    # sorting. Comparing Python values directly would accept True for 1.
    normalized = json.loads(json.dumps(restored, allow_nan=False))
    return json.dumps(normalized, sort_keys=True) == json.dumps(frozen, sort_keys=True)


def _restore(config):
    arch, profile = load_c500()
    options = dict(config["options"])
    defaults = Options()
    options["search_config"] = type(defaults.search_config)(**options["search_config"])
    options["throughput_fallback"] = type(defaults.throughput_fallback)(**options["throughput_fallback"])
    options = Options(**options)

    context = dict(config["context"])
    context["latency_table"] = LatencyTable(tuple(
        LatencyEntry(**entry) for entry in context["latency_table"]["entries"]
    ))
    context["traffic_assumptions"] = tuple(
        (key, TrafficAssumption(**{**entry, "traffic": Traffic(**entry["traffic"])}))
        for key, entry in context["traffic_assumptions"]
    )
    context = Context(**context)
    restored = {
        "architecture": vars(arch), "options": asdict(options), "context": asdict(context),
        "options_canonical": options.canonical(), "context_canonical": context.canonical(),
    }
    for key, value in restored.items():
        if not _same_json(value, config[key]):
            raise ValueError("Frozen %s differs from the reconstructed C500 configuration" % key)
    return arch, options, context, profile


def restore_configuration(config):
    """Preserve the historical tool's three-object return value."""
    return _restore(config)[:3]


def _decision(launch, options, context, binding):
    name = launch.name
    limit = context.residency(name)
    if limit is not None:
        source = "context_override"
    elif isinstance(launch.residency, int):
        limit, source = launch.residency, "launch_explicit"
    else:
        limit, source = 1, "conservative_auto_fallback"
    plan = launch.cta_schedule
    if (options.resident_sharing == "r7_interleaved") != (plan is not None):
        raise ValueError(f"{name}: cta_schedule and resident_sharing disagree")
    if plan is not None:
        if source == "conservative_auto_fallback" or plan.resident_limit != limit:
            raise ValueError(f"{name}: cta_schedule resident_limit differs from configuration")
        source += "_r7_upper_bound"
    return LaunchDecision(
        name=name, source="frozen", selected_limit=limit, residency_source=source,
        has_plan=plan is not None, bandwidth=binding,
        evidence=("program_snapshot.json", "configuration.json"),
        unchecked_limits=("static_resources", "occupancy_api"),
    )


def _unique_fields(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON field in frozen inputs")
    return obj


def load_frozen(input_dir, *, target=None, manifest=None) -> Prepared:
    """Load only the two execution inputs. A manifest provides independent integrity checks."""
    directory = Path(input_dir)
    inputs = {}
    hashes = {}
    for key, filename in (("program", "program_snapshot.json"), ("configuration", "configuration.json")):
        raw = (directory / filename).read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if manifest is not None and manifest.get(key + "_sha256") != digest:
            raise ValueError(f"{filename}: manifest SHA256 mismatch")
        hashes[key + "_sha256"] = digest
        inputs[key] = json.loads(raw, object_pairs_hook=_unique_fields)

    config = inputs["configuration"]
    has_budget = "launch_bandwidth" in config
    if manifest is not None and manifest.get("has_launch_bandwidth") is not has_budget:
        raise ValueError("configuration.json: launch_bandwidth presence differs from manifest")
    program = ts.program_from_snapshot(inputs["program"])
    if not _same_json(ts.program_to_snapshot(program), inputs["program"]):
        raise ValueError("Program snapshot did not round-trip")
    arch, options, context, profile = _restore(config)
    for key in ("architecture_sha256", "configuration_sha256", "microbenchmark_sha256"):
        dest = "defaults_sha256" if key == "configuration_sha256" else key
        hashes[dest] = profile[key]
        if manifest is not None and dest in manifest and manifest[dest] != hashes[dest]:
            raise ValueError(f"C500 profile mismatch: {dest}")

    names = tuple(launch.name for launch in program.launches)
    validate_target(target, names)
    if target is not None:
        target = MappingProxyType(dict(target, launch_names=tuple(target["launch_names"])))
    unknown = dict(context.residency_overrides).keys() - set(names)
    if unknown:
        raise ValueError(f"Context.residency_overrides: unknown launches {sorted(unknown)}")
    bindings = decode_bindings(config.get("launch_bandwidth", {}), program.launches)
    decisions = tuple(_decision(launch, options, context, bindings.get(launch.name))
                      for launch in program.launches)
    provenance = MappingProxyType({
        **hashes, "has_launch_bandwidth": has_budget, "manifest_verified": manifest is not None,
        "diagnostics": () if manifest is not None else ("Input hashes lack independent verification",),
    })
    prepared = Prepared("frozen", program, arch, options, context, decisions, target, provenance, "")
    return replace(prepared, input_fingerprint=prepared.fingerprint())
