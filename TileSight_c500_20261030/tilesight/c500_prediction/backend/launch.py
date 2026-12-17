"""One device launch fee per activity, only when the whole Program agrees."""
from dataclasses import replace
import hashlib
import json

from .profiles import PROJECT

_PROFILE = PROJECT / "profiles/r8_constant.json"
_SHA256 = "ad1279c51367460d5dfde06833d3bc74783dee5d84287a14eb04d7d82fe38b68"


def _reason(program, options, facts, enabled):
    if not enabled:
        return "disabled"
    if facts["scope"] != "device":
        return "body_only" if facts["scope"] == "body" else "scope_unknown"
    if options.host_dispatch_s or options.kernel_launch_s:
        return "existing_fee"
    if any(l.device_probe is not None for l in program.launches):
        return "existing_probe"
    owners = {f.get("launch_fee", "unknown") for f in facts["launches"]}
    if owners != {"baseline"}:
        return "mixed_ownership" if len(owners) > 1 else next(iter(owners))
    return "device_activity"


def launch_cost(program, options, facts, decisions, enabled):
    reason = _reason(program, options, facts, enabled)
    if reason != "device_activity":
        return options, tuple(replace(d, launch_reason=reason) for d in decisions), None

    raw = _PROFILE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != _SHA256:
        raise ValueError("R8 profile differs from the reviewed sparse-store measurement")
    profile = json.loads(raw)
    fee = profile["constant_us"] * 1e-6
    charged = []
    for launch, d, f in zip(program.launches, decisions, facts["launches"]):
        risks = ("sparse-store launch proxy",)
        if (launch.threads != profile["validated_elementwise_threads_per_cta"]
                or launch.effective_work_units().total_count not in profile["validated_elementwise_ctas"]):
            risks += ("R8 grid or block extrapolation",)
        if f["kind"] == "auxiliary":
            risks += ("R8 auxiliary activity transfer",)
        charged.append(replace(d, launch_reason=reason, evidence=d.evidence + (_SHA256,),
                               assumptions=d.assumptions + risks))
    return replace(options, kernel_launch_s=fee), tuple(charged), _SHA256
