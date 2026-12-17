"""Rebuild a fixed Conv calibration from case-local compiler evidence and reviewed field changes.

Run prepare_c500_conv.py RECIPE NEW_INPUTS [--audit-dir NEW_AUDIT]. Pass NEW_INPUTS to
replay_c500_frozen.py for the official CPU prediction.
"""
import argparse
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from replay_c500_frozen import restore_configuration
import tilesight as ts
from tilesight.c500_prediction.compiler_frontend.contract_paths import use_frozen_conv_contract
from tilesight.c500_prediction.compiler_frontend.api import FrontendConfig, audit_evidence, extract
from tilesight.c500_prediction.compiler_frontend.evidence import EvidenceArtifact, EvidenceBundle, EvidenceIdentity, ReadReceipt
from tilesight.c500_prediction.execution_ir.schema import Diagnostic
from tilesight.c500_prediction.program_builder.api import audit_program, build, export
from tilesight.c500_prediction.program_builder.contracts import BuildConfig, ExportConfig
from tilesight.c500_prediction.unified_workflow.api import check_export
from tilesight.c500_prediction.unified_workflow.compiled_accounting import build_audit_export
from tilesight.modeling.program.options import TrafficAssumption
from tilesight.modeling.program.traffic import Traffic


def _digest(value):
    data = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def _evidence(document, resources):
    artifacts = []
    for item in document["artifacts"]:
        payload = item["payload"]
        if item["role"] == "actual_config":
            if payload["resources"] != resources:
                raise ValueError("Frozen launch resources disagree")
            # The frontend enumerates resource records. Restore their archived field order.
            payload = dict(payload, resources=resources)
        receipt = dict(item["receipt"])
        receipt["anchors"] = tuple(receipt["anchors"])
        artifacts.append(EvidenceArtifact(item["id"], item["role"], ReadReceipt(**receipt), payload, item["origin"]))
    diagnostics = tuple(Diagnostic(**dict(d, references=tuple(d["references"]))) for d in document["diagnostics"])
    return EvidenceBundle(document["schema"], EvidenceIdentity(**document["identity"]), tuple(artifacts),
                          diagnostics, document["status"], tuple(document["reads"]))


def _replace_fields(value, changes, config=False):
    for change in changes:
        path = change["path"]
        if config and path[:2] != ["context", "traffic_assumptions"]:
            raise ValueError(f"Unexpected Conv configuration change at {path}")
        if not config and (path[:3] != ["launches", 0, "body"] or path[-1] not in ("latency_extra_s", "children")):
            raise ValueError(f"Unexpected Conv Program change at {path}")
        parent = value
        for key in path[:-1]:
            parent = parent[key]
        if parent[path[-1]] != change["old"]:
            raise ValueError(f"Conv calibration predecessor differs at {path}")
        parent[path[-1]] = change["new"]


def _check(method, stage, program, context):
    expected = method["expected"][stage]
    if _digest(program) != expected["program"] or _digest(context) != expected["context"]:
        raise ValueError(f"Conv {stage} inputs differ from the reviewed version")


def _write(path, value):
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")


def prepare(recipe, output, audit_dir=None):
    binding = json.loads((recipe / "contract_binding.json").read_bytes())
    contract = recipe / "compiler_contract.json"
    with contract.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != binding["sha256"]:
            raise ValueError("Frozen Conv compiler contract hash changed")
    with use_frozen_conv_contract(binding["logical_name"], contract):
        _prepare(recipe, output, audit_dir)


def _prepare(recipe, output, audit_dir):
    method = json.loads((recipe / "method.json").read_bytes())
    if method["schema"] != "c500.conv.calibration.recipe.v1":
        raise ValueError("Unsupported Conv recipe")
    def load(name):
        raw = (recipe / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != method["files"][name]:
            raise ValueError(f"Conv recipe input hash changed for {name}")
        return json.loads(raw)

    actual = load("actual_configuration.json")["resources"]
    bundle = _evidence(load("input_sources.json"), actual)
    if bundle.identity.case_id != method["case"] or bundle.status != "ready":
        raise ValueError("Invalid Conv case evidence")
    front = extract(bundle, FrontendConfig(schema="ts-c500.frontend/2.0"))
    ir = front.execution_ir
    config = load("build_configuration.json")
    config["projection_rules"] = tuple(config["projection_rules"])
    build_config = BuildConfig(**config)
    if method["projection"] == "compiled_accounting":
        plan, accounted, source, program_audit, exported, export_audit, audit = build_audit_export(bundle, ir, build_config)
        program = accounted.built.program
        checks = {"source": source, "program": program_audit, "export": export_audit}
    elif method["projection"] == "independent_v1":
        audit = audit_evidence(bundle, ir, ir.alignments)
        built = build(ir, build_config)
        program_audit = audit_program(ir, built)
        if program_audit.status != "pass":
            raise ValueError(f"Conv Program audit failed: {program_audit.diagnostics}")
        program = built.program
        exported = export(built, ExportConfig())
        checks = {"program": asdict(program_audit), "export": check_export(exported.source, program)}
        plan = None
    else:
        raise ValueError("Unknown Conv base projection")
    if audit.status != "pass":
        raise ValueError(f"Conv source audit failed: {audit.diagnostics}")
    launch, = program.launches
    # These Programs store the multidimensional launch in named work axes.
    axes = {axis.name: axis.extent for axis in launch.work_axes}
    expected_axes = dict(zip(("bx", "by", "bz"), method["grid"], strict=True))
    if (launch.name != method["core"] or axes != expected_axes
            or list(method["grid"]) != [actual["grid_" + a] for a in "xyz"]
            or list(method["block"]) != [actual["block_" + a] for a in "xyz"]
            or launch.threads != actual["threads"]):
        raise ValueError("Conv prediction core or launch geometry differs from compiled evidence")

    baseline = json.loads(json.dumps(ts.program_to_snapshot(program), allow_nan=False))
    configuration = load("base_configuration.json")
    _, _, context = restore_configuration(configuration)
    _check(method, "before", baseline, configuration["context"])
    if audit_dir is not None:
        audit_dir.mkdir(parents=True, exist_ok=False)
        before = audit_dir / "baseline"
        before.mkdir()
        _write(before / "program_snapshot.json", baseline)
        _write(before / "configuration.json", configuration)
        _write(audit_dir / "execution_ir.json", asdict(ir))
        _write(audit_dir / "audits.json", dict(evidence=asdict(audit), **checks))
        if plan is not None:
            _write(audit_dir / "compiled_accounting_plan.json", plan)
        (audit_dir / "base_program.py").write_text(exported.source, encoding="utf-8")

    _replace_fields(baseline, load("program_changes.json"))
    _replace_fields(configuration, load("config_changes.json"), config=True)
    _check(method, "after", baseline, configuration["context"])
    context = replace(context, traffic_assumptions=tuple(
        (site, TrafficAssumption(**dict(entry, traffic=Traffic(**entry["traffic"]))))
        for site, entry in configuration["context"]["traffic_assumptions"]
    ))
    configuration["context_canonical"] = context.canonical()
    restore_configuration(json.loads(json.dumps(configuration)))
    ts.program_from_snapshot(baseline)
    output.mkdir(parents=True, exist_ok=False)
    _write(output / "program_snapshot.json", baseline)
    _write(output / "configuration.json", configuration)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--audit-dir", type=Path)
    args = parser.parse_args()
    prepare(args.recipe, args.output, args.audit_dir)

