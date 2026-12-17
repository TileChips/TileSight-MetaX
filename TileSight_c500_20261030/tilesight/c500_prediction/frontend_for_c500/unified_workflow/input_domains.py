"""Opt-in full static chain for a qualified input-domain billing projection."""
from dataclasses import dataclass
from ..compiler_frontend.api import extract, audit_evidence, FrontendConfig
from ..compiler_frontend.input_domains import create_input_domain, audit_input_domain
from ..program_builder.input_domains import build_domain_program
from ..program_builder.input_domain_audit import audit_domain_program
from ..program_builder.api import export
from ..program_builder.contracts import ExportConfig
from .api import check_export


@dataclass(frozen=True)
class DomainPreparation:
    frontend: object
    evidence_audit: object
    input_domain: object
    input_domain_audit: object
    construction: object
    program_audit: object
    exported: object
    export_audit: object


def prepare_input_domain(bundle, build_config):
    front = extract(bundle, FrontendConfig(schema='ts-c500.frontend/2.0'))
    evidence = audit_evidence(bundle, front.execution_ir, front.source_alignment)
    if evidence.status != 'pass':
        raise ValueError('full original execution evidence audit failed: ' + str(evidence.diagnostics))
    contract = create_input_domain(bundle, front.execution_ir)
    domain_audit = audit_input_domain(bundle, front.execution_ir, contract)
    if domain_audit['status'] != 'pass':
        raise ValueError('input-domain evidence audit failed: ' + str(domain_audit))
    construction = build_domain_program(front.execution_ir, build_config, contract)
    program_audit = audit_domain_program(front.execution_ir, construction)
    if program_audit['status'] != 'pass':
        raise ValueError('domain Program audit failed: ' + str(program_audit))
    exported = export(construction.built, ExportConfig())
    export_audit = check_export(exported.source, construction.built.program)
    return DomainPreparation(front, evidence, contract, domain_audit, construction,
                             program_audit, exported, export_audit)
