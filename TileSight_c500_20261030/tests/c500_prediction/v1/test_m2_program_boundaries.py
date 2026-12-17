"""Changed Builder boundary only, no redundant source/value-semantic fullcheck.

Fixtures include accepted and pending frozen versions, explicitly distinguished.
New scientific cases still require fresh frontend/source/Program/export gates.
"""
import json,hashlib,unittest
from pathlib import Path
from dataclasses import replace
from test_m1 import ROOT
from tilesight.c500_prediction.execution_ir.schema import ExecutionIR
from tilesight.c500_prediction.program_builder.api import build,audit_program,BuildConfig
from tilesight.c500_prediction.program_builder.lowering import POLICY_M2,RULES_M2,POLICY_GROUP,RULES_GROUP
FIXTURE_SHA='5b8058fd80bdba81283b861fdc5bcf2a5f9443a0b7198b1a4b29c4401c30b18f'
class FrozenProgramBoundaryTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  p=Path(__file__).with_name('program_boundary_fixtures.json');sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();assert sha(p)==FIXTURE_SHA;doc=json.loads(p.read_text());cls.cases={}
  for row in doc['records']:
   base=ROOT/row['path'];manifest=base/'input_freeze.json';assert sha(manifest)==row['input_freeze_sha256'];files=json.loads(manifest.read_text())['files']
   for k,h in row['files'].items():assert files[k]==h==sha(base/k)
   policy=json.loads((base/'cost_policy.json').read_text());assert policy['target_timing_used'] is False and not policy['explicit_capacities'];version=policy['version'];assert version in (POLICY_M2,POLICY_GROUP);config=BuildConfig(cost_policy_version=version,projection_rules=RULES_GROUP if version==POLICY_GROUP else RULES_M2);cls.cases[row['case']]=(ExecutionIR.from_json((base/'execution_ir.json').read_text()),config)
 def checked(self,name):
  ir,config=self.cases[name];result=build(ir,config);audit=audit_program(ir,result);self.assertEqual(audit.status,'pass',audit.diagnostics);return ir,result
 def test_add(self):self.checked('001_add_s1_d1')
 def test_scan(self):self.checked('074_cumsum_s1_d1')
 def test_arg(self):self.checked('066_argmax_s2_d1')
 def test_MMA(self):self.checked('109_gemm_s1_d1')
 def test_memory_window_group(self):self.checked('143_max_pool1d_s1_d1')
 def test_two_helper_affine(self):self.checked('095_group_norm_fwd_s1_d1')
 def test_private_pure_loop_group(self):self.checked('087_layer_norm_fwd_s1_d1')
 def test_shared_memory_loop_group(self):self.checked('087_layer_norm_fwd_s2_d1')
 def test_extra_actual_compute_is_rejected(self):
  ir,built=self.checked('001_add_s1_d1')
  from tilesight.modeling.program.contract import Sequence,Loop,Compute
  inserted=[False]
  def change(n):
   if isinstance(n,Sequence):
    cs=tuple(change(c) for c in n.children);hit=next((v for v in cs if isinstance(v,Compute)),None)
    if hit and not inserted[0]:inserted[0]=True;return replace(n,children=cs+(replace(hit,op_id='unmapped_extra'),))
    return replace(n,children=cs)
   if isinstance(n,Loop):return replace(n,body=change(n.body))
   return n
  program=replace(built.program,launches=tuple(replace(l,body=change(l.body)) for l in built.program.launches));self.assertTrue(inserted[0]);self.assertEqual(audit_program(ir,replace(built,program=program)).status,'failed')
