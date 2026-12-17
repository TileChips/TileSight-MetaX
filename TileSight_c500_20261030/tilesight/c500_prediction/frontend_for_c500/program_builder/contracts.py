"""Builder-side contracts. Inputs contain IR and explicit settings only.

No archive reference, path resolver, evidence bundle, operator/case selector,
or frontend parser is accepted by BuildConfig. Algorithms are not implemented.
"""
from dataclasses import dataclass
from typing import TYPE_CHECKING
from ..execution_ir.schema import Expr, SourceRef, Unknown, ExecutionIR, Diagnostic
if TYPE_CHECKING:
    from tilesight.modeling.program.contract import Program

BUILDER_VERSION = "ts-c500.builder-contract/1.0"
@dataclass(frozen=True)
class BuildConfig:
    schema: str = BUILDER_VERSION
    projection_rules: tuple[str, ...] = ()
    cost_policy_version: str = "unbound"
    strict: bool = True

@dataclass(frozen=True)
class Projection:
    rule_id: str
    version: str
    ir_nodes: tuple[str, ...]
    program_nodes: tuple[str, ...]
    preconditions: tuple[str, ...]
    work_path_assumption: str | Unknown
    lost_information: tuple[str, ...]
    count_formula: Expr | Unknown
    count_unit: str
    evidence: tuple[SourceRef, ...]
    exclusive_coverage: tuple[str, ...]

@dataclass(frozen=True)
class ProgramNodeMapping:
    ir_nodes: tuple[str, ...]
    program_paths: tuple[str, ...]
    relation: str
    rule_id: str

@dataclass(frozen=True)
class ParameterDomain:
    original_parameters: tuple[tuple[str, int | str], ...]
    predicates: tuple[Expr, ...]
    implementation_identity: str
    validation_status: str = "not_run"

@dataclass(frozen=True)
class ParameterFormula:
    id: str
    output_field: str
    expression: Expr
    parameters: tuple[str, ...]
    basis_kind: str
    evidence: tuple[SourceRef, ...]
    rule_id: str | None
    domain: ParameterDomain
    audit_status: str = "not_run"

@dataclass(frozen=True)
class BuildResult:
    schema: str
    status: str
    program: "Program | None"
    node_mapping: tuple[ProgramNodeMapping, ...]
    projections: tuple[Projection, ...]
    parameterization: tuple[ParameterFormula, ...]
    diagnostics: tuple[Diagnostic, ...]
    export_source: str | None = None

@dataclass(frozen=True)
class ExportConfig:
    schema: str = "ts-c500.export/1.0"
    style: str = "explicit_official_builder"
    fixed_entry: str = "build_program"
    variant_entry: str = "build_variant"

@dataclass(frozen=True)
class PythonExport:
    schema: str
    status: str
    source: str | None
    source_sha256: str | None
    fixed_entry: str
    variant_entry: str
    diagnostics: tuple[Diagnostic, ...]


def validate_projection(p, ir_node_ids, program_node_paths):
    if not isinstance(p, Projection): raise TypeError("Projection required")
    if not p.rule_id or not p.version or not p.preconditions or not p.evidence: raise ValueError("projection requires rule/version/preconditions/evidence")
    if not p.ir_nodes or not set(p.ir_nodes) <= set(ir_node_ids): raise ValueError("projection IR references")
    if not p.program_nodes or not set(p.program_nodes) <= set(program_node_paths): raise ValueError("projection Program references")
    if not p.lost_information or not p.count_unit: raise ValueError("approximation must disclose loss and count unit")
    return p


def validate_parameter_formula(f):
    if not isinstance(f, ParameterFormula): raise TypeError("ParameterFormula required")
    if f.basis_kind not in {"compiler_symbolic", "registered_implementation_rule"}: raise ValueError("constant guessing is not formula evidence")
    if not f.evidence or not f.parameters or not f.output_field or not f.domain.implementation_identity: raise ValueError("parameterization lacks evidence/domain")
    if f.basis_kind == "registered_implementation_rule" and not f.rule_id: raise ValueError("implementation rule missing")
    if f.audit_status not in {"not_run", "passed", "failed"} or f.domain.validation_status not in {"not_run", "original_only", "validated_domain"}: raise ValueError("parameter audit status")
    return f
