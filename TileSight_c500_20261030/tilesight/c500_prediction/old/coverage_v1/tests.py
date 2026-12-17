"""CPU policy, semantics, counts, normalization and negative integrity tests."""
from collections import Counter
import unittest,tempfile,copy,ast,math,sys
from pathlib import Path
from .common import *
from .policy import *
from .structured import extract,build
PROJECT=Path(__file__).resolve().parents[4];OUT=PROJECT/'run/150Test_TS_predict_20261030';RUN='coverage_20261030_04f16b96'
class Tests(unittest.TestCase):
 def row(self,case):return next(r for r in read(OUT/'runs'/RUN/'selected360.json') if r['case']==case)
 def model(self,case):
  r=self.row(case);return extract(OUT/r['archive'],r)
 def test_01_set(self):
  rows=read(OUT/'runs'/RUN/'selected360.json');self.assertEqual(len(rows),360);self.assertEqual(len({r['case'] for r in rows}),360);self.assertFalse(any(r['case'].startswith('118_') for r in rows));self.assertEqual(Counter(r['batch'] for r in rows),{'A138':138,'B222':222})
 def test_02_registry_no_target(self):
  self.assertFalse(REGISTRY['target_measurements_used']);self.assertEqual(len({r['id'] for r in REGISTRY['rules']}),len(REGISTRY['rules']));self.assertTrue(all(not r['measured'] for r in REGISTRY['rules']))
 def test_03_broadcast_shape_identity(self):
  g=self.model('001_add_s2_d1');self.assertEqual(g['buffers']['b']['shape'],(256,));reads=[e for e in g['events'] if e['kind']=='load' and e['access']['buffer']=='b'];self.assertEqual(sum(x['bytes'] for x in reads),512*2);self.assertTrue(all(x['access']['index']=='b_base' for x in reads))
 def test_04_no_double_thread_parallel(self):
  g=self.model('061_reduce_sum_s2_d2');n=sum(e['bytes'] for e in g['events'] if e['kind']=='load');self.assertEqual(n,32768*2)
 def test_05_raw_perthread(self):
  g=self.model('091_fused_add_rms_norm_s1_d1');n=sum(e['bytes'] for e in g['events'] if e['kind']=='load' and e['access']['buffer']=='x');self.assertEqual(n,4096*2);self.assertFalse(any('range(0)' in str(e.get('context')) for e in g['events']))
 def test_06_reduction_stages(self):
  g=self.model('061_reduce_sum_s2_d2');a=[e['reduction'] for e in g['events'] if 'reduction' in e];self.assertEqual([x['extent'] for x in a],[8,256]);self.assertTrue(all('policy' in x for x in a))
 def test_07_core131(self):
  g=self.model('131_conv3d_s2_d1');self.assertTrue(g['core_stage']['symbol'].endswith('_kernel_2'));self.assertEqual([g['resources']['grid_x'],g['resources']['grid_y']],[1,49]);self.assertEqual(len(g['auxiliary_stages']),3)
 def test_08_indices_preserved(self):
  g=self.model('150_adaptive_max_pool2d_s2_d2');self.assertIn('indices',g['buffers']);text=' '.join(e['expression'] for e in g['events']);self.assertIn('isnan',text);self.assertIn('best',text);self.assertIn(' > ',text)
 def test_09_scalar_dependencies(self):
  g=self.model('091_fused_add_rms_norm_s1_d1');self.assertTrue(any(any(x.startswith('scalar_') for x in e['reads']) for e in g['events']))
 def test_10_source_drift(self):
  r=self.row('061_reduce_sum_s2_d2')
  with tempfile.TemporaryDirectory() as d:
   import shutil
   s=Path(d)/'source';shutil.copytree(OUT/r['archive'],s,ignore=shutil.ignore_patterns('code','*.tar.gz'));f=s/'evidence/compilation/jit_00/tir.py';f.write_text(f.read_text()+'\n# hash drift\n')
   with self.assertRaises(ValueError):extract(s,r)
 def test_11_contract_normalize(self):
  from tilesight import program_to_snapshot,program_from_snapshot
  r=self.row('001_add_s2_d1')
  with tempfile.TemporaryDirectory() as d:
   p,m=build(OUT/r['archive'],r,Path(d));s=program_to_snapshot(p);self.assertEqual(s,program_to_snapshot(program_from_snapshot(s)));ops=all_ops(s);self.assertTrue(any(o['type']=='Load' and o['access'] is None for o in ops));self.assertTrue(all(o['bytes']>0 for o in ops if o['type'] in ('Load','Store')))
 def test_12_read_guard(self):
  # Separate subprocess so a process-wide audit hook cannot contaminate tests.
  import subprocess
  code='from tilesight.c500_prediction.coverage_v1.guard import install; install(); open("/tmp/forbidden_samples.csv")'
  r=subprocess.run([sys.executable,'-c',code],env={**__import__('os').environ,'PYTHONPATH':str(PROJECT/'TileSight_c500_20261030'),'PYTHONDONTWRITEBYTECODE':'1'},capture_output=True,text=True);self.assertNotEqual(r.returncode,0);self.assertIn('denied',r.stderr)
 def test_13_freeze_hash(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);dump(p/'x.json',{'v':1});m=manifest(p);check(p,m);dump(p/'x.json',{'v':2})
   with self.assertRaises(ValueError):check(p,m)
 def test_14_proxy_units(self):
  self.assertIn('divides by2',next(r['formula'] for r in REGISTRY['rules'] if r['id']=='P1'));self.assertIn('not measured barrier',next(r['mismatch'] for r in REGISTRY['rules'] if r['id']=='C1'))
 def test_15_wrong_case_rejected(self):
  from .worker import validate
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);dump(p/'input_freeze.json',{'case':'bad','files':{}})
   with self.assertRaises(ValueError):validate(p,'0'*64)
 def test_16_math_precision(self):
  g=self.model('001_add_s2_d2');work=[w for e in g['events'] for w in e.get('work',[])];self.assertTrue(any(w['op_class']=='add' and w['dtype']=='fp32' for w in work));self.assertTrue(any(w.get('scope')=='implicit BF16 RNE packing proxy' for w in work))
 def test_17_no_index_flops(self):
  g=self.model('001_add_s2_d1');self.assertTrue(any(e.get('arithmetic_role')=='index' for e in g['events']));self.assertTrue(any(e.get('arithmetic_role')=='data' for e in g['events']))
 def test_18_destructive_audit(self):
  from .review import audit
  import shutil
  row=self.row('001_add_s2_d1');base=OUT/row['operator']/row['case']/'runs'/RUN
  with tempfile.TemporaryDirectory() as d:
   q=Path(d)/'case';q.mkdir()
   for name in ('source','Program.snapshot.json','model_support.json','source_execution_model.json','admission_review.json'):
    f=base/name
    if f.is_dir():shutil.copytree(f,q/name)
    else:shutil.copy2(f,q/name)
   self.assertTrue(audit(q)['status'].startswith('PASS'));original=read(q/'Program.snapshot.json')
   for mutation in ('operation','count','dependency','expression','threads','grid'):
    s=copy.deepcopy(original);ops=all_ops(s);op=next(x for x in ops if x['type']=='Compute' and x['spec']['operations'][0]['op_class']=='add')
    if mutation=='operation':op['spec']['operations'][0]['op_class']='mul'
    elif mutation=='count':op['spec']['operations'][0]['count']*=2
    elif mutation=='dependency':op['reads']=[]
    elif mutation=='expression':op['spec']['attrs']['source_expression']='wrong'
    elif mutation=='threads':s['launches'][0]['threads']*=2
    elif mutation=='grid':s['launches'][0]['work_axes'][0]['extent']*=2
    dump(q/'Program.snapshot.json',s)
    with self.assertRaises(AssertionError,msg=mutation):audit(q)
if __name__=='__main__':unittest.main(verbosity=2)
