"""Real compile archives: byte-preserving read motion and hostile-delta gates."""
import unittest,sys,json,copy,hashlib
from pathlib import Path
from dataclasses import replace
R=Path('/data/c500/c500_learning');OLD=R/'run/ts_c500_normalization_gt50_20261107_644ff6c2'
sys.path.insert(0,str(OLD));sys.path.insert(0,str(R/'TileSight_c500_20261030'))
from support import bundle_for,rows,E
from tilesight.c500_prediction.execution_ir.schema import decode,encode,Expr
from tilesight.c500_prediction.compiler_frontend.read_phases import facts
from tilesight.c500_prediction.compiler_frontend.read_phase_audit import audit
from tilesight.c500_prediction.program_builder.read_phases import project
from tilesight.c500_prediction.unified_workflow.read_phases import build_audit_export
from tilesight.c500_prediction.program_builder.contracts import BuildConfig
import tilesight
def _no_analyze(*args,**kwargs):raise AssertionError('static CPU tests must not analyze')
tilesight.analyze=_no_analyze

class ReadPhaseTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.cache={}
  for key in ['089_rms_norm_fwd_s1_d1','089_rms_norm_fwd_s2_d2','087_layer_norm_fwd_s2_d1','091_fused_add_rms_norm_s1_d1','092_fused_add_layer_norm_s1_d1']:
   row=next(x for x in rows if x['case']==key);base=E/row['current_package'];b=bundle_for(row);ir=decode(json.loads((base/'execution_ir.json').read_text()));p=facts(b,ir);v=project(ir,p)
   cls.cache[key]=(b,ir,p,v,base)
 def item(self,key='089_rms_norm_fwd_s1_d1'):return self.cache[key]
 def test_01_fp16_all_request_bytes_and_order(self):
  b,i,p,v,_=self.item();self.assertEqual(audit(b,i,v,p)['status'],'pass');s=p['plans'][0];self.assertEqual((s['trip_count'],s['active_lanes'],s['total_bytes']),(31,128,7936));self.assertEqual(i.dependencies,v.dependencies)
 def test_02_bf16_storage_and_math_work_unchanged(self):
  b,i,p,v,_=self.item('089_rms_norm_fwd_s2_d2');self.assertEqual(audit(b,i,v,p)['status'],'pass');self.assertEqual(p['plans'][0]['total_bytes'],16384);self.assertEqual([n.work for n in i.nodes if n.kind=='math'],[n.work for n in v.nodes if n.kind=='math'])
 def test_03_two_phases_keep_native_groups_and_source_carries(self):
  b,i,p,v,base=self.item('087_layer_norm_fwd_s2_d1');self.assertEqual(len(p['plans']),2);self.assertEqual(audit(b,i,v,p)['status'],'pass');self.assertEqual(i.coverage,v.coverage);self.assertEqual(i.native_functions,v.native_functions);self.assertEqual(i.dependencies,v.dependencies)
  d=json.loads((base/'build_configuration.json').read_text());result=build_audit_export(b,i,BuildConfig(projection_rules=tuple(d['projection_rules']),cost_policy_version=d['cost_policy_version']));self.assertEqual(result[4].status,'pass')
  for s in p['plans']:
   projections=[q for q in result[3].projections if s['loop']in q.ir_nodes]
   self.assertTrue(any(q.rule_id=='native.group_demands'and q.count_formula.value==64 for q in projections))
 def test_04_thread0_four_partial_reads_are_16_bytes(self):
  b,i,p,v,base=self.item('091_fused_add_rms_norm_s1_d1');self.assertEqual(audit(b,i,v,p)['status'],'pass');self.assertEqual((p['plans'][0]['active_lanes'],p['plans'][0]['total_bytes']),(1,16))
  d=json.loads((base/'build_configuration.json').read_text());r=build_audit_export(b,i,BuildConfig(projection_rules=tuple(d['projection_rules']),cost_policy_version=d['cost_policy_version']));self.assertEqual(r[4].status,'pass')
 def test_05_outside_supported_window_is_identity(self):
  b,i,p,v,_=self.item('092_fused_add_layer_norm_s1_d1');self.assertFalse(p['plans']);self.assertEqual(v,i);self.assertEqual(audit(b,i,v,p)['status'],'pass')
 def test_06_read_before_arithmetic_is_byte_exact_for_special_bits(self):
  # Pure data movement must preserve even NaN/sign/inf payloads. This does not
  # claim all-input arithmetic validation or execute a device kernel.
  b,i,p,v,_=self.item();nodes={x.id:x for x in i.nodes};new={x.id:x for x in v.nodes};s=p['plans'][0]
  def val(e,env):
   if e.op=='const':return e.value
   if e.op=='symbol':return env[e.symbol]
   a=[val(x,env)for x in e.args]
   return a[0]+a[1]if e.op=='add'else a[0]*a[1]if e.op=='mul'else a[0]//a[1]
  payload=[0,0x8000,0x7c00,0xfc00,0x7e01,0xffff,1,0x3c00]
  def bits(position):return payload[(position//17)%len(payload)]if position%17==0 else(position*40503+(position//128)*37)&65535
  for tx in range(128):
   gathered=[bits(val(nodes[s['read']].address.byte_offset,{'tx':tx,'k':k})//2)for k in range(31)]
   for k in range(31):
    offset=val(new[s['read']].destination_address.byte_offset,{'tx':tx,'k':k})//2
    self.assertEqual(gathered[offset],bits(val(nodes[s['read']].address.byte_offset,{'tx':tx,'k':k})//2))
 def test_07_wrong_original_pin_rejected(self):
  b,i,p,v,_=self.item();p=copy.deepcopy(p);p['source_IR_sha256']='0'*64
  with self.assertRaises(ValueError):project(i,p)
 def test_08_no_target_latency_field_allowed(self):
  b,i,p,v,_=self.item();p=copy.deepcopy(p);p['latency_scale']=.5;self.assertEqual(audit(b,i,v,p)['status'],'failed')
 def test_09_participation_multiplier_rejected(self):
  b,i,p,v,_=self.item();p=copy.deepcopy(p);p['plans'][0]['active_lanes']*=2;p['plans'][0]['total_bytes']*=2;self.assertEqual(audit(b,i,v,p)['status'],'failed')
 def test_10_requested_bytes_cannot_be_dropped(self):
  b,i,p,v,_=self.item();p=copy.deepcopy(p);p['plans'][0]['total_bytes']-=2;self.assertEqual(audit(b,i,v,p)['status'],'failed')
 def test_11_math_change_rejected(self):
  b,i,p,v,_=self.item();key=p['plans'][0]['math_nodes'][0];bad=replace(v,nodes=tuple(replace(n,expression=Expr('const','fp32',value=0.))if n.id==key else n for n in v.nodes));self.assertEqual(audit(b,i,bad,p)['status'],'failed')
 def test_12_source_trip_or_carry_change_rejected(self):
  b,i,p,v,_=self.item();key=p['plans'][0]['domain'];bad=replace(v,domains=tuple(replace(d,extent=Expr('const','i64',value=1))if d.id==key else d for d in v.domains));self.assertEqual(audit(b,i,bad,p)['status'],'failed');self.assertEqual(audit(b,i,replace(v,dependencies=()),p)['status'],'failed')
 def test_13_barrier_removal_rejected(self):
  b,i,p,v,_=self.item();key=next(n.id for n in v.nodes if n.kind=='sync');self.assertEqual(audit(b,i,replace(v,nodes=tuple(n for n in v.nodes if n.id!=key)),p)['status'],'failed')
 def test_14_source_or_virtual_destination_change_rejected(self):
  b,i,p,v,_=self.item();key=p['plans'][0]['read'];n=next(n for n in v.nodes if n.id==key);a=replace(n.destination_address,byte_offset=Expr('const','i64',value=0));self.assertEqual(audit(b,i,replace(v,nodes=tuple(replace(x,destination_address=a)if x.id==key else x for x in v.nodes)),p)['status'],'failed')
 def test_15_source_payload_and_extra_live_storage_rejected(self):
  b,i,p,v,_=self.item();bad=replace(b,artifacts=tuple(replace(a,payload=a.payload+'\n')if a.id=='llvm'else a for a in b.artifacts));self.assertEqual(audit(bad,i,v,p)['status'],'failed');key=p['plans'][0]['destination_buffer'];bad=replace(v,buffers=tuple(replace(x,shape=(Expr('const','i64',value=999),))if x.id==key else x for x in v.buffers));self.assertEqual(audit(b,i,bad,p)['status'],'failed')
 def test_16_shared_mutation_or_conditional_mask_not_admitted(self):
  b,i,p,v,_=self.item();key=p['plans'][0]['loop'];shared=next(n.id for n in i.nodes if n.kind=='read'and n.buffer_writes==('shared_buf',));bad=replace(i,nodes=tuple(replace(n,children=n.children+(shared,))if n.id==key else n for n in i.nodes));self.assertFalse(facts(b,bad)['plans'])
  key=p['plans'][0]['read'];n=next(n for n in i.nodes if n.id==key);mask=Expr('eq','bool',args=(Expr('symbol','i64',symbol='tx'),Expr('const','i64',value=0)));bad=replace(i,nodes=tuple(replace(x,address=replace(x.address,mask=mask))if x.id==key else x for x in i.nodes));self.assertFalse(facts(b,bad)['plans'])
if __name__=='__main__':unittest.main()
