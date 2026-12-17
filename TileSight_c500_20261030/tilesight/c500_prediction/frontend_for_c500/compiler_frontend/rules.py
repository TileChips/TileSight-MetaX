"""Deterministic structural rule registry v1.0; no case/op-directory dispatch.

No production family rules are registered in M0. Tests use clearly synthetic
rules. Equal matching rules are ambiguous, regardless of insertion order.
"""
from dataclasses import dataclass
from ..execution_ir.schema import SourceRef, Unknown

REGISTRY_VERSION = "ts-c500.rule-registry/1.0"
@dataclass(frozen=True)
class SupportDomain:
    target: str
    compiler_versions: tuple[str, ...]
    signatures: tuple[str, ...]
    dtypes: tuple[str, ...]
    participation: tuple[str, ...]
    required_features: tuple[str, ...]
    forbidden_features: tuple[str, ...] = ()

@dataclass(frozen=True)
class StructuralFeatures:
    target: str
    compiler_version: str
    signature: str
    dtype: str
    participation: str
    features: tuple[str, ...]
    sources: tuple[SourceRef, ...]

@dataclass(frozen=True)
class Rule:
    id: str
    version: str
    kind: str
    support: SupportDomain
    input_types: tuple[str, ...]
    output_types: tuple[str, ...]
    mathematical_semantics: str
    memory_semantics: str
    synchronization_semantics: str
    count_formula: str
    count_unit: str
    evidence: tuple[SourceRef, ...]
    implementation_status: str
    macro_group: str | None = None
    representation: str | None = None

@dataclass(frozen=True)
class MatchResult:
    schema: str
    status: str
    candidates: tuple[str, ...]
    reasons: tuple[str, ...]

class RuleRegistry:
    def __init__(self): self._rules = {}
    def register(self, rule):
        if not isinstance(rule, Rule): raise TypeError("Rule required")
        key = rule.id + "@" + rule.version
        if key in self._rules: raise ValueError("duplicate rule " + key)
        if rule.kind not in {"family", "intrinsic"}: raise ValueError("rule kind")
        if rule.implementation_status not in {"contract_only", "implemented"}: raise ValueError("implementation status")
        if not all((rule.id, rule.version, rule.support.target, rule.support.compiler_versions, rule.support.signatures,
                    rule.support.dtypes, rule.support.participation, rule.mathematical_semantics, rule.memory_semantics,
                    rule.synchronization_semantics, rule.count_formula, rule.count_unit, rule.evidence)):
            raise ValueError("rule lacks support/signature/semantics/count/evidence")
        if bool(rule.macro_group) != bool(rule.representation) or rule.representation not in {None, "macro", "expanded"}: raise ValueError("macro coverage declaration")
        if set(rule.support.required_features) & set(rule.support.forbidden_features): raise ValueError("unsatisfiable domain")
        self._rules[key] = rule
    def match(self, features, kind):
        if not isinstance(features, StructuralFeatures): raise TypeError("structural features only; raw indexes and timing not accepted")
        if not features.sources: return MatchResult(REGISTRY_VERSION, "unsupported", (), ("no structural evidence",))
        matched = []; reasons = []
        for key, r in sorted(self._rules.items()):
            d = r.support
            checks = {"kind": r.kind == kind, "target": d.target == features.target,
                "version": features.compiler_version in d.compiler_versions,
                "signature": features.signature in d.signatures, "dtype": features.dtype in d.dtypes,
                "participation": features.participation in d.participation,
                "required_features": set(d.required_features) <= set(features.features),
                "forbidden_features": not set(d.forbidden_features) & set(features.features)}
            if all(checks.values()):
                matched.append(key); reasons.append(key + ": target/version/signature/type/participation and structural features matched; " + r.implementation_status)
            else: reasons.append(key + ": rejected " + ",".join(k for k,v in checks.items() if not v))
        status = "unsupported" if not matched else "matched" if len(matched) == 1 else "ambiguous"
        return MatchResult(REGISTRY_VERSION, status, tuple(matched), tuple(reasons) or ("no registered rules",))
    def validate_selection(self, keys):
        groups = {}
        for key in keys:
            if key not in self._rules: raise ValueError("unsupported rule " + key)
            r = self._rules[key]
            if r.macro_group:
                if r.macro_group in groups: raise ValueError("macro/expanded or overlapping coverage conflict: " + r.macro_group)
                groups[r.macro_group] = key
        return tuple(keys)

PRODUCTION_RULES = RuleRegistry()


def load_contract_catalog(path=None):
    """Load versioned descriptions; contract_only is not extraction support."""
    import json
    from pathlib import Path
    catalog = Path(path) if path is not None else Path(__file__).with_name("rule_catalog.json")
    data = json.loads(catalog.read_text())
    if data.get("schema") != "ts-c500.rule-catalog/1.0": raise ValueError("unsupported rule catalog")
    registry = RuleRegistry()
    for item in data["rules"]:
        raw = dict(item); sd = raw.pop("support")
        raw["support"] = SupportDomain(**{k: tuple(v) if isinstance(v, list) else v for k,v in sd.items()})
        raw["evidence"] = tuple(SourceRef(**x) for x in raw["evidence"])
        for k in ("input_types", "output_types"): raw[k] = tuple(raw[k])
        registry.register(Rule(**raw))
    return registry
