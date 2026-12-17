"""Execution records. Keep the TS representation, including its original schedule."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from typing import Mapping

import tilesight as ts
from tilesight.arch.c500 import C500


@dataclass(frozen=True)
class LaunchDecision:
    name: str
    source: str
    selected_limit: int
    residency_source: str
    has_plan: bool
    bandwidth: Mapping | None
    evidence: tuple[str, ...] = ()
    resource_upper: int | None = None
    api_upper: int | None = None
    per_resource_limits: tuple[tuple[str, int], ...] = ()
    binding_resources: tuple[str, ...] = ()
    r7_eligible: bool | None = None
    r7_reason: str | None = None
    wait_evidence: bool | None = None
    unchecked_limits: tuple[str, ...] = ()
    assumptions: tuple[str, ...] = ()
    conflicts: tuple[str, ...] = ()
    bandwidth_reason: str | None = None
    launch_reason: str | None = None
    cta_independent: bool | None = None


@dataclass(frozen=True)
class Prepared:
    mode: str
    program: ts.Program
    arch: C500
    options: ts.Options
    context: ts.Context
    launch_decisions: tuple[LaunchDecision, ...]
    target: Mapping | None
    provenance: Mapping
    input_fingerprint: str

    def fingerprint(self) -> str:
        # TS workload digests alone do not cover the plan or effective costs.
        data = (
            self.mode, ts.program_to_snapshot(self.program), vars(self.arch),
            asdict(self.options), asdict(self.context),
            [vars(d) for d in self.launch_decisions], self.target, self.provenance,
        )
        raw = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False,
                         default=dict)
        return hashlib.sha256(raw.encode()).hexdigest()


@dataclass(frozen=True)
class PredictionResult:
    prepared: Prepared
    analysis: ts.AnalysisResult
    launches: Mapping[str, Mapping]
    prediction_field: str | None
    prediction_us: float | None
    diagnostics: tuple[str, ...]


# The two historical core metrics share a measurement scope. The field is
# explicit even when body and total happen to have equal numeric values.
_SINGLE_GENERATED = ("公开 Op 实测中唯一生成核", "官方固定 kernel 在 C500 的设备活动")
_SCOPES = {
    "core_launch.kernel_body_s": ("原378正式核心 P50", "core"),
    "core_launch.total_s": ("原378正式核心 P50", "core"),
    "sum_generated_launch.total_s": (
        *_SINGLE_GENERATED,
        "公开 Op 实测中每轮生成核时长之和的 P50", "generated",
    ),
    "sum_public_device_launch.total_s": ("完整公开调用设备活动和 P50", "public_device"),
}


def validate_target(target, launches):
    if target is None:
        return
    if not isinstance(target, Mapping) or set(target) != {
        "prediction_field", "launch_names", "timing_scope"
    }:
        raise ValueError("target requires exactly prediction_field, launch_names, timing_scope")
    field = target["prediction_field"]
    if not isinstance(field, str) or target["timing_scope"] not in _SCOPES.get(field, ()):
        raise ValueError("target prediction_field and timing_scope do not match")
    names = target["launch_names"]
    if (not isinstance(names, (tuple, list)) or not names
            or not all(isinstance(n, str) for n in names)
            or len(set(names)) != len(names)
            or tuple(names) != tuple(n for n in launches if n in names)):
        raise ValueError("target launch_names must be a nonempty ordered subset of the Program")
    single = field.startswith("core_launch.") or target["timing_scope"] in _SINGLE_GENERATED
    if single and len(names) != 1:
        raise ValueError("target requires exactly one launch")
    if field == "sum_public_device_launch.total_s" and tuple(names) != tuple(launches):
        raise ValueError("public_device target requires the complete launch sequence")


def _digest(value, field):
    if not isinstance(value, str) or len(value) != 64 or any(
            c not in "0123456789abcdef" for c in value):
        raise ValueError(f"{field}: expected a SHA256 digest")


def validate_facts(program, facts, target):
    """Validate normalized facts. The supplier verifies the referenced artifacts."""
    import math
    if not isinstance(facts, dict) or set(facts) != {"launches", "scope", "protocol_sha256"}:
        raise ValueError("facts require launches, scope and protocol_sha256 only")
    _digest(facts["protocol_sha256"], "protocol")
    scope = facts["scope"]
    if scope not in ("body", "device", "unknown"):
        raise ValueError("unsupported scope")
    if target and scope != "unknown" and (
            (target["prediction_field"] == "core_launch.kernel_body_s") != (scope == "body")):
        raise ValueError("target and cost scope disagree")
    rows = facts["launches"]
    if not isinstance(rows, (tuple, list)) or len(rows) != len(program.launches):
        raise ValueError("facts must cover the complete Program")
    required = {"name", "kind", "grid", "block", "symbol", "source_sha256"}
    optional = {"mcbin_sha256", "resources", "api", "cta_proof", "wait",
                "bandwidth", "residency", "launch_fee", "stream", "compute", "rounding", "contention"}
    for l, f in zip(program.launches, rows):
        if not isinstance(f, dict) or not required <= f.keys() <= required | optional:
            raise ValueError(f"{l.name}: invalid launch facts")
        _digest(f["source_sha256"], l.name)
        if f["name"] != l.name or f["kind"] not in ("generated", "auxiliary"):
            raise ValueError(f"{l.name}: launch name, order or kind mismatch")
        metadata = dict(l.metadata)
        if (not isinstance(f["symbol"], str) or not f["symbol"]
                or metadata.get("source", f["symbol"]) != f["symbol"]):
            raise ValueError(f"{l.name}: symbol mismatch")
        for key in ("block", "grid"):
            dims = f[key]
            if (not isinstance(dims, (tuple, list)) or not 1 <= len(dims) <= 3
                    or any(type(n) is not int or n <= 0 for n in dims)):
                raise ValueError(f"{l.name}: invalid {key}")
        def xyz(dims):
            return tuple(dims) + (1,) * (3 - len(dims))
        if (xyz(f["grid"]) != xyz(l.physical_grid) or math.prod(f["block"]) != l.threads
                or xyz(metadata.get("block_xyz", f["block"])) != xyz(f["block"])):
            raise ValueError(f"{l.name}: grid or block mismatch")
        if f.get("wait") is not None and type(f["wait"]) is not bool:
            raise ValueError(f"{l.name}: wait must be true, false or unknown")
        for key in ("bandwidth", "residency", "launch_fee"):
            if f.get(key, "unknown") not in ("baseline", "locked", "unknown"):
                raise ValueError(f"{l.name}: invalid ownership of {key}")
        if "mcbin_sha256" in f:
            _digest(f["mcbin_sha256"], l.name)
    if target and target["prediction_field"] == "sum_generated_launch.total_s":
        if any(f["kind"] != "generated" and f["name"] in target["launch_names"] for f in rows):
            raise ValueError("auxiliary activity in generated target")
    return rows

