"""The single execution path for prepared C500 Programs."""
import math
from types import MappingProxyType

import tilesight as ts

from .bandwidth import apply_binding
from .contracts import Prepared, PredictionResult, validate_target


def _score(target, launches):
    if target is None:
        return None, None
    field = target["prediction_field"]
    names = target["launch_names"]
    if field.startswith("core_launch."):
        metric = "body_us" if field == "core_launch.kernel_body_s" else "total_us"
        return field, launches[names[0]][metric]
    return field, math.fsum(launches[name]["total_us"] for name in names)


def run(prepared: Prepared) -> PredictionResult:
    """Execute one complete Program. Changes to prepared inputs require fresh preparation."""
    names = tuple(launch.name for launch in prepared.program.launches)
    if names != tuple(d.name for d in prepared.launch_decisions) or len(set(names)) != len(names):
        raise ValueError("launch decisions must match Program names and order")
    validate_target(prepared.target, names)
    if prepared.fingerprint() != prepared.input_fingerprint:
        raise ValueError("Prepared input changed, reload or prepare again")
    bindings = {d.name: d.bandwidth for d in prepared.launch_decisions if d.bandwidth}
    applied = set()

    def resolve(launch, arch, active_sms, context):
        binding = bindings.get(launch.name)
        effective = apply_binding(launch, active_sms, context, binding)
        if binding is not None:
            applied.add(launch.name)
        return effective

    result = ts.analyze(prepared.program, prepared.arch, options=prepared.options,
                        context=prepared.context, context_for_launch=resolve if bindings else None)
    if result.diagnostics.unsupported:
        raise ValueError(f"TS unsupported: {result.diagnostics.unsupported}")
    if applied != bindings.keys() or set(result.launches) != set(names):
        raise ValueError("TS did not consume the prepared launches and bandwidth bindings")

    if "compute" in prepared.provenance:
        from .compute import verify_compute
        verify_compute(prepared.provenance["compute"], result)

    if "rounding" in prepared.provenance:
        from .compute import verify_compute
        verify_compute(prepared.provenance["rounding"], result)

    if "contention" in prepared.provenance:
        from .contention import verify_contention
        verify_contention(prepared.provenance["contention"], result)

    views = {}
    for decision in prepared.launch_decisions:
        name = decision.name
        launch = result.launches[name]
        info = dict(launch.provenance)
        pricing = info["wave_context"]["residency"]
        if (launch.residency != decision.selected_limit
                or launch.residency_source != decision.residency_source
                or decision.has_plan != ("r7_pricing_residency" in info)
                or (decision.has_plan and (pricing != 1 or info["r7_pricing_residency"] != 1
                                           or info["r7_residency_upper"] != launch.residency))):
            raise ValueError(f"{name}: TS residency differs from the prepared decision")
        if (launch.launch_overhead_s != prepared.options.kernel_launch_s
                or launch.host_dispatch_s != prepared.options.host_dispatch_s
                or launch.total_s != launch.kernel_body_s + launch.launch_overhead_s + launch.host_dispatch_s):
            raise ValueError(f"{name}: TS launch accounting differs from prepared costs")
        views[name] = MappingProxyType({
            "body_us": launch.kernel_body_s * 1e6, "total_us": launch.total_s * 1e6,
            "active_sms": launch.active_sms, "residency": launch.residency,
            "residency_source": launch.residency_source, "pricing_residency": pricing,
            "bandwidth_key": bindings[name]["key"] if name in bindings else None,
            "launch_overhead_s": launch.launch_overhead_s, "host_dispatch_s": launch.host_dispatch_s,
        })
    field, value = _score(prepared.target, views)
    return PredictionResult(prepared, result, MappingProxyType(views), field, value,
                            prepared.provenance.get("diagnostics", ()))
