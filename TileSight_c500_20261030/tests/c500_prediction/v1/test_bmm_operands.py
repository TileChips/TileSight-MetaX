import json,importlib.util
from pathlib import Path
from dataclasses import replace
import pytest
from functools import lru_cache
from tilesight.c500_prediction.compiler_frontend.evidence import EvidenceRef,EvidenceIdentity,ManifestRef,LocationRef,ArtifactRequest
from tilesight.c500_prediction.compiler_frontend.reader import read_evidence
from tilesight.c500_prediction.execution_ir.schema import decode
from tilesight.c500_prediction.compiler_frontend.bmm_operands import source_audit,program_audit
from tilesight.c500_prediction.program_builder.bmm_operands import export_program
from tilesight.c500_prediction.unified_workflow.api import check_export
R=Path('/data/c500/c500_learning');E=R/'run/150Test_TS_predict_20261030';C=R/'run/ts_c500_bmm_calibration3_20261114_0fff9a5a'
@lru_cache(None)
def fixture(case):
 b=E/'114_batched_gemm'/case/'prediction_current';s=json.loads((b/'local_evidence_selection.json').read_text());ref=EvidenceRef(EvidenceIdentity(s['case'],s['selected_evidence'],None,s['admission']),str(b),(str(b),),(ManifestRef(str(b/s['manifest']),s['manifest_sha256'],str(b)),),(LocationRef(str(b/s['locations']),s['locations_sha256'],str(b)),),tuple(ArtifactRequest(**a)for a in s['artifact_requests']));bundle=read_evidence(ref);assert bundle.status=='ready';ir=decode(json.loads((b/'execution_ir.json').read_text()));p=Path(next(r['path']for r in json.loads((C/'stage1_mapping/BATCH_INPUT_FREEZE.json').read_text())['cases']if r['case']==case));spec=importlib.util.spec_from_file_location('stage1_'+case,p/'program.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);old=m.build_program();source=export_program((p/'program.py').read_text(),ir);ns={};exec(compile(source,'<stage2>','exec'),ns);return bundle,ir,old,source,ns['build_program']()
@pytest.mark.parametrize('case',['114_batched_gemm_s'+s+'_d'+d for s in('1','2')for d in('1','2')])
def test_all_four_same_source_group_rule(case):
 bundle,ir,old,source,new=fixture(case);assert source_audit(bundle,ir)['status']=='pass';assert program_audit(ir,old,new)['status']=='pass';assert check_export(source,new)['status']=='pass'
 from tilesight.c500_prediction.unified_workflow.cpu_prediction import configuration
 t=R/'TileSight_c500_20261030';s=importlib.util.spec_from_file_location('test_bmm_arch',t/'tools/c500_profile.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m);arch,_=m.load_c500();a,c=configuration(old,arch);b,d=configuration(new,arch);assert a==b and c.latency_table==d.latency_table
@pytest.mark.parametrize('kind',['extra_latency','bytes','MMA_work','loop'])
def test_unjustified_operand_or_other_changes_rejected(kind):
 bundle,ir,old,source,new=fixture('114_batched_gemm_s1_d1')
 from tilesight.modeling.program.contract import Sequence,Loop,Load,Compute
 def f(n):
  if isinstance(n,Sequence):return replace(n,children=tuple(f(c)for c in n.children))
  if isinstance(n,Loop):return replace(n,body=f(n.body),trip_count=n.trip_count+1 if kind=='loop'and n.loop_id=='k_loop'else n.trip_count)
  if isinstance(n,Load)and n.op_id=='shared_fragment_b_loop':
   if kind=='extra_latency':return replace(n,latency_extra_s=60e-9*32)
   if kind=='bytes':return replace(n,bytes=n.bytes/2)
  if isinstance(n,Compute)and n.op_id=='matrix_contract_loop'and kind=='MMA_work':return replace(n,effective_fraction=.5)
  return n
 bad=replace(new,launches=(replace(new.launches[0],body=f(new.launches[0].body)),))
 with pytest.raises(ValueError):program_audit(ir,old,bad)
