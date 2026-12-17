"""Real archived single-tile inputs and independent rejection controls; CPU only."""
import json,sys,unittest
from pathlib import Path
from dataclasses import replace
ROOT=Path('/data/c500/c500_learning');sys.path.insert(0,str(ROOT/'TileSight_c500_20261030'))
from tilesight.c500_prediction.compiler_frontend.evidence import *
from tilesight.c500_prediction.compiler_frontend.reader import read_evidence
from tilesight.c500_prediction.compiler_frontend.api import extract,audit_evidence,FrontendConfig
from tilesight.c500_prediction.compiler_frontend.variance_contract import validate_sources
from tilesight.c500_prediction.compiler_frontend.variance_native_facts import describe
from tilesight.c500_prediction.compiler_frontend.moments_contract import validate_sources as moments_sources
from tilesight.c500_prediction.compiler_frontend.single_tile_reuse_audit import check_reuse
from tilesight.c500_prediction.execution_ir.schema import Expr,encode
from tilesight.c500_prediction.unified_workflow.m1 import plain

def evidence(operator,case):
 base=ROOT/'run/150Test_TS_predict_20261030'/operator/case/'prediction_current';s=json.loads((base/'local_evidence_selection.json').read_text());ref=EvidenceRef(EvidenceIdentity(s['case'],s['selected_evidence'],None,s['admission']),str(base),(str(base),),(ManifestRef(str(base/s['manifest']),s['manifest_sha256'],str(base)),),(LocationRef(str(base/s['locations']),s['locations_sha256'],str(base)),),tuple(ArtifactRequest(**a)for a in s['artifact_requests']));b=read_evidence(ref);assert b.status=='ready',b.diagnostics;return base,b
class RetainedInputTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.fixtures=[]
  for op in ['072_reduce_var','073_reduce_std','084_mean_var_welford']:
   for dtype in [1,2]:
    case=op+'_s1_d'+str(dtype);p,b=evidence(op,case);front=extract(b,FrontendConfig(schema='ts-c500.frontend/2.0'))
    data=(moments_sources(b)[0]if op.startswith('084')else validate_sources(b)[0]);by,t,m,h,ll,r=data;native=describe(ll,4096,256,multiple_public_outputs=op.startswith('084'));cls.fixtures.append((p,b,front,by,ll,native))
 def changed(self,key,fn):
  ir=self.fixtures[0][2].execution_ir;return replace(ir,nodes=tuple(fn(n)if n.id==key else n for n in ir.nodes))
 def checks(self,ir):
  _,_,_,by,ll,native=self.fixtures[0];return check_reuse(by,ll,ir,native)
 def rejected(self,ir):self.assertTrue(any(not ok for _,ok,_ in self.checks(ir)))
 def test_all_six_independent_native_and_address_checks(self):
  for _,_,f,by,ll,native in self.fixtures:self.assertTrue(all(ok for _,ok,_ in check_reuse(by,ll,f.execution_ir,native)))
 def test_fp16_bf16_input_primitive_sources_unique(self):
  for _,_,f,_,_,_ in self.fixtures:
   for node in f.execution_ir.nodes:
    if node.id in ('p1_cast_input','p2_centered_square'):
     self.assertTrue(node.primitive_work);refs=[r.locator for w in node.primitive_work for r in w.source_instructions];self.assertEqual(len(refs),len(set(refs)));self.assertTrue(all(w.denominator==16 for w in node.primitive_work))
 def test_reject_second_global_input(self):
  ir=self.fixtures[0][2].execution_ir;n=next(n for n in ir.nodes if n.id=='p1_load_input_0');self.rejected(replace(ir,nodes=ir.nodes+(replace(n,id='p2_load_input'),)))
 def test_reject_missing_shared_load(self):
  ir=self.fixtures[0][2].execution_ir;self.rejected(replace(ir,nodes=tuple(n for n in ir.nodes if n.id!='p1_read_staged_1')))
 def test_reject_old_contiguous_thread_address(self):
  def fn(n):
   a=n.address;at=Expr('mul','i64',(Expr('symbol','i64',symbol='tx'),Expr('const','i64',value=16)));return replace(n,address=replace(a,indices=(a.indices[0],at)))
  self.rejected(self.changed('p1_load_input_0',fn))
 def test_reject_wrong_private_destination_offset(self):
  self.rejected(self.changed('p1_read_staged_1',lambda n:replace(n,destination_address=replace(n.destination_address,byte_offset=Expr('const','i64',value=0)))))
 def test_reject_duplicate_second_cast(self):
  ir=self.fixtures[0][2].execution_ir;n=next(n for n in ir.nodes if n.id=='p1_cast_input');self.rejected(replace(ir,nodes=ir.nodes+(replace(n,id='p2_cast_input'),)))
 def test_reject_wrong_phase2_source(self):self.rejected(self.changed('p2_centered_square',lambda n:replace(n,buffer_reads=('shared_buf','mean_val'))))
 def test_reject_changed_accumulation_order(self):
  def fn(n):
   a,b=n.expression.args;b=replace(b,args=(Expr('symbol','i64',symbol='p1_rv'),));return replace(n,expression=replace(n.expression,args=(a,b)))
  self.rejected(self.changed('p1_private_add',fn))
 def test_reject_native_work_double_charge(self):
  def fn(n):
   w=n.primitive_work[0];return replace(n,primitive_work=(replace(w,numerator=w.numerator*2),)+n.primitive_work[1:])
  self.rejected(self.changed('p2_centered_square',fn))
 def test_reject_stale_single_tile_rule(self):
  _,b,f,_,_,_=self.fixtures[0];ir=replace(f.execution_ir,frontend_version='compiled-cooperative-variance-std/1');a=audit_evidence(b,ir,f.source_alignment);self.assertNotEqual(a.status,'pass')
 def test_existing_multi_tile_ir_unchanged(self):
  for op in ['072_reduce_var','073_reduce_std','084_mean_var_welford']:
   for dtype in [1,2]:
    p,b=evidence(op,op+'_s2_d'+str(dtype));f=extract(b,FrontendConfig(schema='ts-c500.frontend/2.0'));self.assertEqual(json.loads(json.dumps(encode(f.execution_ir))),json.loads((p/'execution_ir.json').read_text()))
if __name__=='__main__':unittest.main()
