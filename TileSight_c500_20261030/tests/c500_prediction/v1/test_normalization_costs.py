"""Real archived normalization facts and adversarial provenance/Program controls."""
import unittest,sys,json,copy
from pathlib import Path
from dataclasses import replace
R=Path('/data/c500/c500_learning');C=R/'run/ts_c500_normalization_gt50_20261107_644ff6c2';sys.path.insert(0,str(C));sys.path.insert(0,str(R/'TileSight_c500_20261030'))
from support import bundle_for,rows,E
from tilesight.c500_prediction.execution_ir.schema import decode,Expr
from tilesight.c500_prediction.compiler_frontend.normalization_costs import facts
from tilesight.c500_prediction.compiler_frontend.normalization_cost_audit import audit
from tilesight.c500_prediction.program_builder.normalization_costs import project
from tilesight.c500_prediction.unified_workflow.normalization_costs import build_audit_export
from tilesight.c500_prediction.program_builder.contracts import BuildConfig
from tilesight import program_to_snapshot
class NativeNormalizationTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.cache={}
  for case in ['092_fused_add_layer_norm_s1_d1','092_fused_add_layer_norm_s1_d2','093_batch_norm_fwd_s1_d1','094_batch_norm_bwd_s2_d2','089_rms_norm_fwd_s1_d1']:
   row=next(r for r in rows if r['case']==case);b=bundle_for(row);base=E/row['current_package'];ir=decode(json.loads((base/'execution_ir.json').read_text()));p=facts(b,ir);v=project(ir,p);cls.cache[case]=(b,ir,p,v,base)
 def item(self,key='093_batch_norm_fwd_s1_d1'):return self.cache[key]
 def test_01_fp16_codec_owned_once(self):
  b,i,p,v,_=self.item('092_fused_add_layer_norm_s1_d1');self.assertEqual(audit(b,i,v,p)['status'],'pass');n={n.id:n for n in v.nodes};self.assertEqual(sum(w.numerator for w in n['rounded_residual_value'].primitive_work),32);self.assertEqual(n['rounded_residual_value'].expression,next(n for n in i.nodes if n.id=='rounded_residual_value').expression)
 def test_02_bf16_codec_is_not_fp16_shortcut(self):
  b,i,p,v,_=self.item('092_fused_add_layer_norm_s1_d2');self.assertEqual(audit(b,i,v,p)['status'],'pass');self.assertGreater(len(p['plans'][0]['source_instruction_locators']),32);self.assertEqual(i.native_functions,v.native_functions)
 def test_03_bn_forward_literal_normalization(self):
  b,i,p,v,_=self.item();self.assertEqual(audit(b,i,v,p)['status'],'pass');self.assertEqual(p['plans'][1]['normalization_denominator'],64);self.assertEqual(len([n for n in i.nodes if n.kind=='sync']),len([n for n in v.nodes if n.kind=='sync']))
 def test_04_bn_backward_preserves_loops_and_carries(self):
  b,i,p,v,_=self.item('094_batch_norm_bwd_s2_d2');self.assertEqual(audit(b,i,v,p)['status'],'pass');self.assertEqual(i.dependencies,v.dependencies);self.assertEqual([(n.id,n.domain)for n in i.nodes if n.kind=='for'],[(n.id,n.domain)for n in v.nodes if n.kind=='for'])
 def test_05_unsupported_program_unchanged(self):
  b,i,p,v,base=self.item('089_rms_norm_fwd_s1_d1');self.assertEqual(i,v);self.assertFalse(p['plans']);d=json.loads((base/'build_configuration.json').read_text());cfg=BuildConfig(projection_rules=tuple(d['projection_rules']),cost_policy_version=d['cost_policy_version']);r=build_audit_export(b,i,cfg);self.assertEqual(json.loads(json.dumps(program_to_snapshot(r[4].program))),json.loads((base/'program_snapshot.json').read_text()))
 def test_06_original_pin_rejected(self):
  b,i,p,v,_=self.item();p=copy.deepcopy(p);p['source_IR_sha256']='0'*64
  with self.assertRaises(ValueError):project(i,p)
 def test_07_count_fitting_rejected(self):
  b,i,p,v,_=self.item();p=copy.deepcopy(p);p['plans'][0]['primitive_work'][0]['numerator']+=1;self.assertEqual(audit(b,i,v,p)['status'],'failed')
 def test_08_math_change_rejected(self):
  b,i,p,v,_=self.item();at=next(k for k,n in enumerate(v.nodes)if n.kind=='math' and n.expression.op in {'add','mul','cast'});n=v.nodes[at];nodes=list(v.nodes);nodes[at]=replace(n,expression=Expr('const','fp32',value=0.));self.assertEqual(audit(b,i,replace(v,nodes=tuple(nodes)),p)['status'],'failed')
 def test_09_barrier_removal_rejected(self):
  b,i,p,v,_=self.item();bad=replace(v,nodes=tuple(n for n in v.nodes if n.id!=next(n.id for n in v.nodes if n.kind=='sync')));self.assertEqual(audit(b,i,bad,p)['status'],'failed')
 def test_10_duplicate_codec_fee_rejected(self):
  b,i,p,v,_=self.item('092_fused_add_layer_norm_s1_d2');original=next(n for n in i.nodes if n.id=='affine_output');bad=replace(v,nodes=tuple(original if n.id==original.id else n for n in v.nodes));self.assertEqual(audit(b,i,bad,p)['status'],'failed')
 def test_11_source_payload_spoof_rejected(self):
  b,i,p,v,_=self.item();bad=replace(b,artifacts=tuple(replace(a,payload=a.payload+'\n')if a.id=='llvm'else a for a in b.artifacts));self.assertEqual(audit(bad,i,v,p)['status'],'failed')
 def test_12_native_or_loop_corruption_rejected(self):
  b,i,p,v,_=self.item();f=v.native_functions[0];n=f.instructions[0];corrupt=replace(n,expression_syntax=n.expression_syntax+' ');bad=replace(v,native_functions=(replace(f,instructions=(corrupt,)+f.instructions[1:]),));self.assertEqual(audit(b,i,bad,p)['status'],'failed');d=next(d for d in v.domains if d.kind=='serial');self.assertEqual(audit(b,i,replace(v,domains=tuple(replace(x,extent=Expr('const','i64',value=1))if x.id==d.id else x for x in v.domains)),p)['status'],'failed')
if __name__=='__main__':unittest.main()
