"""Shared bounded preparation, with explicit M1/M2 campaign contracts.

The CLI stages do not analyze failed/currently unsupported cases or publish.
"""
from pathlib import Path
import argparse
import dataclasses
import hashlib
import json
import shutil
import sys
import traceback
from datetime import datetime,timezone
from .api import prepare,require_fresh_attempt
from ..compiler_frontend.evidence import *
from ..compiler_frontend.reader import read_evidence
from ..execution_ir.schema import encode

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def plain(value):
    if dataclasses.is_dataclass(value):return {f.name:plain(getattr(value,f.name)) for f in dataclasses.fields(value)}
    if isinstance(value,dict):return {k:plain(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return [plain(v) for v in value]
    return value

def dump(path,value):Path(path).write_text(json.dumps(plain(value),indent=2,sort_keys=True,allow_nan=False)+'\n')

def source_revision(copy):
    source=Path(copy)/'tilesight/c500_prediction/frontend_for_c500'
    files={str(p.relative_to(copy)):sha(p) for d in ('execution_ir','compiler_frontend','program_builder','unified_workflow') for p in (source/d).rglob('*') if p.is_file() and '__pycache__' not in p.parts}
    for init in (source.parent/"__init__.py",source/"__init__.py"):
        files[str(init.relative_to(copy))]=sha(init)
    return hashlib.sha256(json.dumps(files,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def create(root,campaign,run_id,*,selection_name="case_selection.json",attempt_id=None,build_config=None,staging_root=None):
    root=Path(root).resolve();campaign=Path(campaign).resolve();copy=root/'TileSight_c500_20261030'
    is_m2=campaign.name.startswith('ts_c500_v1_m2_')
    if campaign.parent!=root/'run' or not (is_m2 or campaign.name.startswith('ts_c500_v1_m1_')):raise ValueError('unique versioned campaign required')
    if is_m2 and (not attempt_id or '/' in attempt_id or not run_id.startswith('v1_m2_')):raise ValueError('M2 explicit run and fresh attempt id required')
    selection=json.loads((campaign/selection_name).read_text())
    if not is_m2 and len(selection['cases'])!=4:raise ValueError('M1 exactly four selected original cases')
    if is_m2 and (len({r['case'] for r in selection['cases']})!=len(selection['cases']) or not selection['cases']):raise ValueError('unique nonempty selected original case identities required')
    original_requests={r['case']:{x['id'] for x in r['artifact_requests']} for r in json.loads((campaign/'case_selection.json').read_text())['cases']} if is_m2 else {}
    baseline=json.loads((copy/'provenance/baseline_manifest.json').read_text())
    package=list(dict.fromkeys([f['path'] for f in baseline['files']]+[str(p.relative_to(copy)) for d in ('execution_ir','compiler_frontend','program_builder','unified_workflow') for p in (copy/'tilesight/c500_prediction/frontend_for_c500'/d).rglob('*') if p.is_file() and '__pycache__' not in p.parts]))
    package.extend(['tilesight/c500_prediction/__init__.py','tilesight/c500_prediction/frontend_for_c500/__init__.py'])
    revision=source_revision(copy) if is_m2 else None
    from ..compiler_frontend.rich_audit import configure_bounded_cache,bounded_cache_stats
    if is_m2:configure_bounded_cache(revision)
    records=[]
    for row in selection['cases']:
        case_root=root/'run/150Test_TS_predict_20261030'/row['operator']/row['case']
        attempt=(case_root/'runs'/run_id/'attempts'/attempt_id).resolve() if is_m2 else (case_root/'runs'/run_id).resolve()
        if not attempt.is_relative_to(case_root/'runs'):raise ValueError('attempt path escapes case runs')
        if staging_root is not None:
            staged=Path(staging_root).resolve()
            if not is_m2 or staged.parent!=campaign/'prepared_staging' or staged.name!=attempt_id or attempt.exists():raise ValueError('fresh M2 staging must stay under its unique campaign/attempt, final target must not exist')
            base=require_fresh_attempt(staged/row['case'])
        else:base=require_fresh_attempt(attempt)
        source=root/row['archive_root']
        allowed_roots=[str(source),*row.get("additional_allowed_roots",[])]
        overlay_root=(campaign/'evidence_overlays').resolve()
        supplemental=[ArtifactRequest(**r) for r in row['artifact_requests'] if r['id'] not in original_requests.get(row['case'],set())]
        if supplemental:
            if any(x.role!='frozen_source' or not Path(x.path).resolve().is_relative_to(overlay_root) or not x.pinned_sha256 or Path(x.path).suffix!='.py' or 'tileops' not in Path(x.path).parts for x in supplemental):raise ValueError('supplemental static source escaped pinned campaign overlay')
            allowed_roots.append(str(overlay_root))
        ref=EvidenceRef(EvidenceIdentity(row['case'],row['selected_evidence'],None,row['admission']),str(source),tuple(allowed_roots),(ManifestRef(str(root/row['manifest']),row['manifest_sha256'],str(source)),),(LocationRef(str(root/row['locations']),row['locations_sha256'],str(source)),),tuple(ArtifactRequest(**r) for r in row['artifact_requests']))
        bundle=read_evidence(ref);dump(base/'input_sources.json',bundle);dump(base/'selection.json',row)
        local_files=[];local_mapping={}
        for item in bundle.artifacts:
            relative=Path(item.receipt.logical_path)
            if relative.is_absolute():
                if item.role=='frozen_header':relative=Path('evidence_headers/tilelang/maca')/relative.name
                elif item.role=='frozen_source' and relative.resolve().is_relative_to(overlay_root):relative=Path('evidence_overlays')/relative.resolve().relative_to(overlay_root)
                else:raise ValueError('absolute selected path allowed only for pinned supplemental evidence')
            target=base/'static_evidence'/relative
            target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(item.receipt.physical_path,target)
            local_files.append({'path':item.receipt.logical_path,'sha256':sha(target),'size':target.stat().st_size})
            local_mapping[item.receipt.logical_path]=str(target.relative_to(base))
        dump(base/'evidence_manifest.json',{'schema':'ts-c500.m1.local-evidence/2','files':local_files,'claim':'same admitted selected source bytes; not a new prediction freeze'})
        dump(base/'artifact_locations.json',{'mapping':local_mapping})
        # Portable frontend re-read description: historical paths remain logical
        # identities; only the new mapping locates their local immutable bytes.
        local_row={**row,'archive_root':'.','manifest':'evidence_manifest.json','manifest_sha256':sha(base/'evidence_manifest.json'),'locations':'artifact_locations.json','locations_sha256':sha(base/'artifact_locations.json'),'additional_allowed_roots':[]}
        dump(base/'local_evidence_selection.json',local_row)
        for rel in package:
            target=base/'code/ts'/rel;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(copy/rel,target)
        # Canonical loader's module/profile/default bytes remain unchanged.
        for rel in ('tools/c500_profile.py','C500_PREDICTION_DEFAULTS.json','profiles/c500_microbenchmark_gemm_2026-08-16.json'):
            target=base/'code/ts'/rel;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(copy/rel,target)
        if is_m2 and source_revision(copy)!=revision:raise ValueError('implementation changed during preparation; use a new attempt')
        receipt={'source_revision_sha256':revision,'case':row['case'],'operator':row['operator'],'path':str(attempt.relative_to(root)),'reader':bundle.status,'extract':'not_run','audit_evidence':'not_run','build':'not_run','audit_program':'not_run','export':'not_run','audit_export':'not_run','analyze':'not_run','replay':'not_run','comparison':'not_run','calibration':'not_run'}
        if staging_root is not None:receipt['preparation_staging_path']=str(base.relative_to(root))
        try:
            value_cache_before=bounded_cache_stats()
            if is_m2:
                from ..compiler_frontend.api import FrontendConfig
                from ..program_builder.contracts import BuildConfig
                from ..program_builder.lowering import POLICY_M2,RULES_M2
                front,audit,built,pau,exported,eau=prepare(bundle,FrontendConfig(schema='ts-c500.frontend/2.0'),build_config or BuildConfig(projection_rules=RULES_M2,cost_policy_version=POLICY_M2))
            else:front,audit,built,pau,exported,eau=prepare(bundle)
            value_cache_after=bounded_cache_stats()
            dump(base/'bounded_value_reuse.json',{'schema':'ts-c500.in-process-value-reuse/1','before':value_cache_before,'after':value_cache_after,'value_hits':value_cache_after['hits']-value_cache_before['hits'],'value_fresh':value_cache_after['misses']-value_cache_before['misses'],'execution_ir_sha256':hashlib.sha256(front.execution_ir.to_json().encode()).hexdigest(),'code_dependency_pin':revision,'structural_evidence_program_export_gates':'executed fresh; only pure bounded value witnesses may hit exact in-memory input/function/argument/code epoch key','not_a_prediction_input':True})
            (base/'execution_ir.json').write_text(front.execution_ir.to_json());dump(base/'alignment.json',front.source_alignment);dump(base/'evidence_audit.json',audit)
            dump(base/'rule_receipt.json',front.rule_receipt)
            # The independent checklist, not frontend self-asserted coverage.
            dump(base/'execution_fact_to_ir.json',{'schema':'ts-c500.m1.fact-coverage/2','status':audit.status,'independent_audit':plain(audit),'scope':'source facts independently checked, no final ISA completeness claim'})
            receipt.update(extract=front.status,audit_evidence=audit.status)
            if built:
                from tilesight import program_to_snapshot
                dump(base/'program_snapshot.json',program_to_snapshot(built.program));dump(base/'node_mapping.json',built.node_mapping);dump(base/'projections.json',built.projections)
                dump(base/'parameterization.json',{'status':'original_only','formula':'identity/equality only; no new shape formula certified','domain':'ORIGINAL_PARAMETERS exactly','new_shape':'not_run'})
                dump(base/'program_audit.json',pau);receipt.update(build=built.status,audit_program=pau.status)
            if exported:
                (base/'program.py').write_text(exported.source)
                example=copy/'tilesight/c500_prediction/examples'/row['operator']/(row['case']+'.py');example.parent.mkdir(parents=True,exist_ok=True)
                from .example_versions import install
                mapping=install(example,campaign/'example_history'/row['operator'],exported.source)
                if mapping:
                    mapping['preserved_path']=str(Path(mapping['preserved_path']).relative_to(root));dump(base/'example_version_mapping.json',mapping)
                dump(base/'export_audit.json',eau)
                receipt.update(export=exported.status,audit_export=eau['status'],example=str(example.relative_to(root)))
            dump(base/'model_support.json',{'status':'audits_pass' if eau else 'blocked','scope':'one original configuration; bounded static/CPU checks only','gaps':[d.message for d in audit.diagnostics]+([d.message for d in pau.diagnostics] if pau else []),'not_claimed':['device numerical proof','original dynamic input path','378 coverage','new shape support','accuracy calibration']})
        except Exception as error:
            from ..compiler_frontend.parsers.static import UnsupportedSyntax
            receipt['failure_stage']='prepare'
            receipt['extract']='unsupported' if isinstance(error,UnsupportedSyntax) else 'failed'
            receipt['error_code']=type(error).__name__
            receipt['error']=traceback.format_exc();(base/'failure.txt').write_text(receipt['error']);receipt['status']='failed'
        receipt.setdefault('status','prepared' if receipt['audit_export']=='pass' else 'blocked')
        dump(base/'stage_receipt.json',receipt);records.append(receipt)
        if is_m2:dump(campaign/(selection_name.replace('.json','')+'.preparation.json'),records)
    dump(campaign/('case_index.json' if not is_m2 else selection_name.replace('.json','')+'.preparation.json'),records)
    return records

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--project',type=Path,required=True);parser.add_argument('--campaign',type=Path,required=True);parser.add_argument('--run-id',required=True);args=parser.parse_args()
    records=create(args.project,args.campaign,args.run_id)
    print(json.dumps(records,indent=2));return 0 if all(r['status']=='prepared' for r in records) else 2
if __name__=='__main__':raise SystemExit(main())
