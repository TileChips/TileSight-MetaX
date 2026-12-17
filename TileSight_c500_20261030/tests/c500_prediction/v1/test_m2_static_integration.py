"""Real archived shared layouts/resources and corruption controls; CPU static only."""
import copy
import json
import sys
import unittest
from dataclasses import replace
from pathlib import Path
ROOT=Path(__file__).resolve().parents[4]
CAMPAIGN=ROOT/'run/ts_c500_v1_m2_static_integration378_20261106_a83d914e'
sys.path.insert(0,str(CAMPAIGN))
from support import bundle,rows
from tilesight.c500_prediction.compiler_frontend.contract_paths import CONTRACTS_DIR
from tilesight.c500_prediction.compiler_frontend.api import extract,FrontendConfig,audit_evidence
from tilesight.c500_prediction.compiler_frontend.parsers.static import tir_model,maca_model,UnsupportedSyntax
from tilesight.c500_prediction.compiler_frontend.shared_layout import read_layout,audit_layout
from tilesight.c500_prediction.compiler_frontend.metadata_contract import canonical_metadata,resource_errors
from tilesight.c500_prediction.execution_ir.schema import Expr,Fact
from tilesight.c500_prediction.execution_ir.validation import validate_ir,IRValidationError
from tilesight.c500_prediction.program_builder.api import build,audit_program,export
from tilesight.c500_prediction.program_builder.contracts import BuildConfig,ExportConfig
from tilesight.c500_prediction.program_builder.lowering import RULES_GROUP,RULES_M2,POLICY_GROUP
from tilesight.c500_prediction.unified_workflow.api import check_export

class IntegrationTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.rows={r['case']:r for r in rows()};cls.data={};cls.irs={}
  selected=[r for r in cls.rows if r.split('_')[0] in {'091','092','093','094','103','107'}]
  resource=json.loads((ROOT/'run/ts_c500_v1_m2_static44_controller_review_20261106_4c96d781/resource_delta_review.json').read_text())['records']
  selected+= [r['case'] for r in resource]
  for case in selected:
   b=bundle(cls.rows[case]);by={a.id:a for a in b.artifacts};t=tir_model(by['tir'].payload);m=maca_model(by['compile_input'].payload);r=by['actual_config'].payload['resources'];cls.data[case]=(b,by,t,m,r)
   cls.irs[case]=extract(b,FrontendConfig(schema='ts-c500.frontend/2.0')).execution_ir
  cls.case='107_batch_norm_inference_s1_d1';cls.b,cls.by,cls.t,cls.m,cls.r=cls.data[cls.case];cls.ir=cls.irs[cls.case]
 def layout(self,text=None,t=None,m=None,r=None):return read_layout(t or self.t,m or self.m,r or self.r,text or self.by['compile_input'].payload)
 def reject_layout(self,text=None,t=None,m=None,r=None):
  with self.assertRaises((ValueError,KeyError)):self.layout(text,t,m,r)
 def test_all24_real_layouts_official_program_and_export(self):
  cases=[c for c in self.irs if c.split('_')[0] in {'091','092','093','094','103','107'}];self.assertEqual(len(cases),24)
  for case in cases:
   b,by,t,m,r=self.data[case];ir=self.irs[case]
   self.assertEqual(audit_layout(b,ir).status,'pass',(case,audit_layout(b,ir)))
   policy=self.rows[case]['policy'];built=build(ir,BuildConfig(cost_policy_version=policy,projection_rules=RULES_GROUP if policy==POLICY_GROUP else RULES_M2))
   self.assertEqual(audit_program(ir,built).status,'pass',case)
   exported=export(built,ExportConfig());self.assertEqual(check_export(exported.source,built.program)['status'],'pass',case)
 def test_wrong_arena_pointer_is_rejected(self):
  text=self.by['compile_input'].payload.replace('(char*)buf_dyn_shmem','(char*)alien_arena',1)
  with self.assertRaises(ValueError):maca_model(text)
 def test_forged_record_root_cannot_replace_actual_declaration(self):
  m=copy.deepcopy(self.m);next(x for x in m['shared'] if x['kind']=='dynamic_external')['buffer']='other';self.reject_layout(m=m)
 def test_missing_dynamic_declaration_rejected(self):
  text=self.by['compile_input'].payload.replace('extern __shared__ __align__(1024) uchar buf_dyn_shmem[];','')
  self.reject_layout(text=text,m=maca_model(text))
 def test_duplicate_dynamic_declaration_rejected(self):
  text=self.by['compile_input'].payload.replace('extern __shared__','extern __shared__ __align__(1024) uchar extra[];\n  extern __shared__',1)
  with self.assertRaises(ValueError):maca_model(text)
 def test_wrong_alignment_rejected(self):
  text=self.by['compile_input'].payload.replace('__align__(1024)','__align__(16)');self.reject_layout(text=text,m=maca_model(text))
 def test_offset_misalignment_rejected(self):
  text=self.by['compile_input'].payload.replace('(char*)buf_dyn_shmem + 0','(char*)buf_dyn_shmem + 2',1);self.reject_layout(text=text,m=maca_model(text))
 def test_extent_outside_arena_rejected(self):
  t=copy.deepcopy(self.t);t['buffers']['shift']['shape']=(129,);self.reject_layout(t=t)
 def test_changed_actual_shared_bytes_rejected(self):
  self.reject_layout(r={**self.r,'dynamic_shared_memory_bytes':self.r['dynamic_shared_memory_bytes']+4})
 def test_same_names_do_not_license_overlap(self):
  text=self.by['compile_input'].payload.replace('(char*)buf_dyn_shmem + 256','(char*)buf_dyn_shmem + 0');self.reject_layout(text=text,m=maca_model(text))
 def test_legal_serial_helper_reuse_and_rms_gap(self):
  case='092_fused_add_layer_norm_s1_d1';b,by,t,m,r=self.data[case];p=read_layout(t,m,r,by['compile_input'].payload);self.assertEqual(len(p['reuse']),1);self.assertEqual(p['alignment_gaps'],[])
  case='091_fused_add_rms_norm_s1_d1';b,by,t,m,r=self.data[case];p=read_layout(t,m,r,by['compile_input'].payload);self.assertEqual(p['alignment_gaps'],[(4,16)])
 def test_unproved_gap_and_alias_lifetime_rejected(self):
  case='091_fused_add_rms_norm_s1_d1';b,by,t,m,r=self.data[case];text=by['compile_input'].payload.replace('(char*)buf_dyn_shmem + 16','(char*)buf_dyn_shmem + 32',1)
  with self.assertRaises(ValueError):read_layout(t,maca_model(text),r,text)
  case='092_fused_add_layer_norm_s1_d1';b,by,t,m,r=self.data[case];text=by['compile_input'].payload.replace('tl::AllReduce<','unproved::OtherReduce<')
  with self.assertRaises(ValueError):read_layout(t,maca_model(text),r,text)
 def test_IR_wrong_alias_rejected(self):
  case='092_fused_add_layer_norm_s1_d1';b,by,t,m,r=self.data[case];ir=self.irs[case];v=next(v for v in ir.buffers if v.alias_of and v.space=='shared');bad=replace(ir,buffers=tuple(replace(x,alias_of=None) if x.id==v.id else x for x in ir.buffers));self.assertNotEqual(audit_layout(b,bad).status,'pass')
 def test_IR_offset_extent_space_and_shared_resource_mutations(self):
  for kwargs in ({'byte_offset':Expr('const','i64',value=4)},{'shape':(Expr('const','i64',value=63),)},{'space':'private'}):
   bad=replace(self.ir,buffers=tuple(replace(v,**kwargs) if v.id=='scale' else v for v in self.ir.buffers));self.assertNotEqual(audit_layout(self.b,bad).status,'pass')
  bad=replace(self.ir,resources=tuple(replace(v,fact=replace(v.fact,value=0)) if v.name=='dynamic_shared_memory_bytes' else v for v in self.ir.resources));self.assertNotEqual(audit_layout(self.b,bad).status,'pass')
 def test_IR_contract_cannot_be_removed_or_forged(self):
  for value in ((),tuple(replace(a,proof='{}') if a.id=='mixed_shared_layout_contract' else a for a in self.ir.alignments)):
   bad=replace(self.ir,alignments=value);self.assertNotEqual(audit_layout(self.b,bad).status,'pass')
 def test_all21_resources_grounded_and_unique(self):
  resource=json.loads((ROOT/'run/ts_c500_v1_m2_static44_controller_review_20261106_4c96d781/resource_delta_review.json').read_text())['records'];self.assertEqual(len(resource),21)
  for row in resource:
   case=row['case'];ir=self.irs[case];validate_ir(ir);self.assertEqual(len({r.name for r in ir.resources}),len(ir.resources),case);self.assertEqual(resource_errors(self.data[case][0],ir),[],case)
 def test_repeated_resource_identity_rejected_even_when_identical(self):
  with self.assertRaises(IRValidationError):validate_ir(replace(self.ir,resources=self.ir.resources+(self.ir.resources[0],)))
 def test_private_array_distinct_declarations_not_merged(self):
  text=self.by['compile_input'].payload;needle='half_t v[4];';self.assertIn(needle,text)
  with self.assertRaises(UnsupportedSyntax):maca_model(text.replace(needle,needle+'\n  { half_t v[8]; }'))
 def test_BF16_parser_declarations_unique_without_supplement(self):
  for case,(b,by,t,m,r) in self.data.items():self.assertEqual(len(m['private_arrays']),len({x['buffer'] for x in m['private_arrays']}),case)
 def test_TIR_shape_and_compiled_private_shape_separated(self):
  ir=self.irs['077_logsumexp_s1_d2'];r=next(v for v in ir.resources if v.name=='TIR_logical_shape_tile_local');b=next(v for v in ir.buffers if v.id=='tile_local');self.assertEqual(r.fact.value,'(1, 4096)');self.assertEqual(tuple(v.value for v in b.shape),(16,));self.assertEqual((r.scope,r.basis),('per_CTA','logical_cta_aggregate'))
 def test_resource_wrong_scope_basis_and_shape_rejected(self):
  case='087_layer_norm_fwd_s1_d2';ir=self.irs[case];resource=next(r for r in ir.resources if r.name.startswith('TIR_logical_shape_'))
  for kwargs in ({'scope':'per_thread'},{'basis':'physical_allocation'}):
   bad=replace(ir,resources=tuple(replace(r,**kwargs) if r.name==resource.name else r for r in ir.resources))
   with self.assertRaises(IRValidationError):validate_ir(bad)
  bad=replace(ir,resources=tuple(replace(r,fact=replace(r.fact,value='(32,)')) if r.name==resource.name else r for r in ir.resources));self.assertTrue(resource_errors(self.data[case][0],bad))
 def test_wrong_resource_source_line_rejected(self):
  case='087_layer_norm_fwd_s1_d2';ir=self.irs[case];v=next(r for r in ir.resources if r.name.startswith('TIR_logical_shape_'));bad=replace(ir,resources=tuple(replace(r,fact=replace(r.fact,sources=tuple(replace(s,locator='1') for s in r.fact.sources))) if r.name==v.name else r for r in ir.resources));self.assertTrue(resource_errors(self.data[case][0],bad))
 def test_metadata_canonicalization_preserves_execution(self):
  n=self.ir.nodes[0];a=self.ir.alignments[0];bad=replace(self.ir,nodes=(replace(n,sources=n.sources+n.sources),)+self.ir.nodes[1:],alignments=(replace(a,nodes=tuple(reversed(a.nodes))),)+self.ir.alignments[1:]);new=canonical_metadata(bad)
  self.assertEqual(tuple((x.id,x.children,x.expression,x.work) for x in new.nodes),tuple((x.id,x.children,x.expression,x.work) for x in self.ir.nodes));self.assertEqual(set(new.nodes[0].sources),set(n.sources));self.assertEqual(new,canonical_metadata(new));self.assertEqual(new.stages,self.ir.stages)
 def test_reviewed_certificates_only_ignore_unordered_reference_lists(self):
  from tilesight.c500_prediction.compiler_frontend.grouped_audit import reviewed_fields_match
  root=CONTRACTS_DIR
  examples={'005_pow_s1_d1':'conditional_pow_fp16_8388608.json','117_grouped_gemm_s1_d1':'grouped_nn_float16.json','129_conv1d_s1_d1':'conv1d_80_3000_float16.json','130_conv2d_s2_d1':'nchw64_1_3_112_112_64_1_fp16.json','130_conv2d_s1_d1':'pipeline_2_64_56_56_fp16.json'}
  for case,file in examples.items():
   ir=extract(bundle(self.rows[case]),FrontendConfig(schema='ts-c500.frontend/2.0')).execution_ir;ref=json.loads((root/file).read_text())['reviewed_execution_fields'];self.assertTrue(reviewed_fields_match(ir,ref),case)
   n=next(n for n in ir.nodes if n.work)
   bad=replace(ir,nodes=tuple(replace(v,work=replace(v.work,per_invocation=Expr('const','i64',value=999))) if v.id==n.id else v for v in ir.nodes));self.assertFalse(reviewed_fields_match(bad,ref),case)
   n=next(n for n in ir.nodes if len(n.children)>1)
   bad=replace(ir,nodes=tuple(replace(v,children=tuple(reversed(v.children))) if v.id==n.id else v for v in ir.nodes));self.assertFalse(reviewed_fields_match(bad,ref),case)
 def test_native_reference_multiplicity_is_not_silently_dropped(self):
  case='005_pow_s1_d1';ir=extract(bundle(self.rows[case]),FrontendConfig(schema='ts-c500.frontend/2.0')).execution_ir
  n=next(n for n in ir.nodes if n.primitive_work);w=n.primitive_work[0];bad=replace(ir,nodes=tuple(replace(v,primitive_work=(replace(w,source_instructions=w.source_instructions+w.source_instructions),)+v.primitive_work[1:]) if v.id==n.id else v for v in ir.nodes));got=canonical_metadata(bad);node=next(v for v in got.nodes if v.id==n.id);self.assertEqual(len(node.primitive_work[0].source_instructions),2*len(w.source_instructions))
 def test_full_independent_source_program_export_all28_diagnostic_cases(self):
  from tilesight.c500_prediction.unified_workflow.api import prepare
  from tilesight.c500_prediction.unified_workflow.contracts import validate_audit
  failed=json.loads((CAMPAIGN/'RETIRED_BATCH_R02.json').read_text())['failed_cases'];self.assertEqual(len(failed),28)
  for row in failed:
   case=row['case'];r=self.rows[case];b=bundle(r);policy=r['policy']
   front,ea,p,pa,ex,xa=prepare(b,FrontendConfig(schema='ts-c500.frontend/2.0'),BuildConfig(cost_policy_version=policy,projection_rules=RULES_GROUP if policy==POLICY_GROUP else RULES_M2))
   self.assertEqual(ea.status,'pass',(case,ea.diagnostics));validate_audit(ea)
   self.assertEqual((pa.status,xa['status']),('pass','pass'),case)
   ids={n.id for n in front.execution_ir.nodes}
   self.assertTrue(all(line.ir_nodes and set(line.ir_nodes)<=ids for line in ea.lines if line.status=='mapped'),case)
 def test_unroll_source_coverage_keeps_cardinality_and_exact_sites(self):
  case='070_reduce_l1_norm_s2_d1';b=bundle(self.rows[case]);ir=extract(b,FrontendConfig(schema='ts-c500.frontend/2.0')).execution_ir;n=next(x for x in ir.nodes if x.id=='exchange_0');refs=[s for s in n.sources if s.artifact_id=='llvm'];self.assertGreater(len(refs),1)
  for changed in (tuple(s for s in n.sources if s!=refs[-1]),n.sources+(refs[0],)):
   bad=replace(ir,nodes=tuple(replace(x,sources=changed)if x.id==n.id else x for x in ir.nodes));self.assertNotEqual(audit_evidence(b,bad,bad.alignments).status,'pass')
 def test_explicit_BF16_format_does_not_allow_missing_work_or_fake_state(self):
  case='074_cumsum_s1_d2';b=bundle(self.rows[case]);ir=extract(b,FrontendConfig(schema='ts-c500.frontend/2.0')).execution_ir
  self.assertNotIn('bf16_rounding_state_token',{x.id for x in ir.buffers})
  n=next(x for x in ir.nodes if x.id=='round_output');self.assertTrue(n.primitive_work)
  bad=replace(ir,nodes=tuple(replace(x,primitive_work=())if x.id==n.id else x for x in ir.nodes));self.assertNotEqual(audit_evidence(b,bad,bad.alignments).status,'pass')
 def test_all_fused_independent_layouts_reject_arena_change(self):
  for case in ('091_fused_add_rms_norm_s1_d1','092_fused_add_layer_norm_s1_d1'):
   b,by,t,m,r=self.data[case];ir=self.irs[case];a=b.artifact('compile_input');bad=replace(b,artifacts=tuple(replace(x,payload=x.payload.replace('(char*)buf_dyn_shmem','(char*)other_arena',1))if x.id==a.id else x for x in b.artifacts));self.assertNotEqual(audit_evidence(bad,ir,ir.alignments).status,'pass')
