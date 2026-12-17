"""BMM original4, exact pair boundaries and wrong-cost rejections, CPU only."""
import json,importlib.util,random
from pathlib import Path
from functools import lru_cache
from dataclasses import replace
import pytest
from tilesight import program_to_snapshot
from tilesight.modeling.program.contract import Sequence,Loop,Load,Sync
from tilesight.modeling.native_executor import whole_tile_three_stage_time,NativeModelError
from tilesight.c500_prediction.program_builder.bmm_whole_tile_pipeline import export_program
from tilesight.c500_prediction.program_builder.bmm_whole_tile_pipeline_audit import audit
from tilesight.c500_prediction.unified_workflow.api import check_export
from tilesight.c500_prediction.unified_workflow.cpu_prediction import configuration
R=Path('/data/c500/c500_learning');T=R/'TileSight_c500_20261030';P=R/'run/ts_c500_bmm_calibration3_20261114_0fff9a5a'
def load(p,name):
 s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
@lru_cache(None)
def fixture(case):
 base=Path(next(r['path']for r in json.loads((P/'CASE_ARCHIVES12.json').read_text())if r['stage']==3 and r['case']==case));old=load(base/'program.py','corrected_'+case).build_program();source=export_program((base/'program.py').read_text());ns={};exec(compile(source,'<bmm_pipeline>','exec'),ns);return old,source,ns['build_program']()
def mutate(p,fn):
 def visit(n):
  if n is None:return None
  n=fn(n)
  if isinstance(n,Sequence):return replace(n,children=tuple(visit(c)for c in n.children))
  if isinstance(n,Loop):return replace(n,body=visit(n.body),prologue=visit(n.prologue),epilogue=visit(n.epilogue))
  return n
 return replace(p,launches=(replace(p.launches[0],body=visit(p.launches[0].body)),))
@pytest.mark.parametrize('case',['114_batched_gemm_s'+s+'_d'+d for s in('1','2')for d in('1','2')])
def test_all_four_exact_pairs_and_unchanged_configuration(case):
 old,source,new=fixture(case);assert audit(old,new)['status']=='pass';assert check_export(source,new)['status']=='pass'
 arch,_=load(T/'tools/c500_profile.py','bmm_three_arch').load_c500();assert configuration(old,arch)==configuration(new,arch)
@pytest.mark.parametrize('kind',['loop','bytes','barrier','completion','ideal_mode','wrong_name','wrong_metadata','reversed_pair','scope'])
def test_unjustified_changes_rejected(kind):
 old,_,new=fixture('114_batched_gemm_s2_d1')
 def f(n):
  if kind=='loop'and isinstance(n,Loop)and n.loop_id=='k_loop':return replace(n,trip_count=14)
  if isinstance(n,Load)and n.op_id=='load_matrix_a_next':
   if kind=='bytes':return replace(n,access=replace(n.access,transaction_bytes=n.access.transaction_bytes*2))
   if kind=='completion':return replace(n,latency_extra_s=1e-6)
  if kind=='barrier'and isinstance(n,Sync):return replace(n,latency_extra_s=1e-6)
  if isinstance(n,Sequence)and n.name=='whole_tile_pipeline_bmm_next':
   if kind=='ideal_mode':return replace(n,execution_model='ideal_streaming_lower_bound')
   if kind=='wrong_name':return replace(n,name='not_source_pair')
   if kind=='reversed_pair':return replace(n,children=tuple(reversed(n.children)))
   if kind=='scope':return replace(n,name='whole_tile_pipeline_bmm_initial')
  return n
 if kind=='wrong_metadata':
  l=new.launches[0];m=dict(l.metadata);m['model_hypothesis']='unregistered';bad=replace(new,launches=(replace(l,metadata=m),))
 else:bad=mutate(new,f)
 with pytest.raises(ValueError):audit(old,bad)
def test_double_application_rejected():
 _,source,_=fixture('114_batched_gemm_s1_d1')
 with pytest.raises(ValueError):export_program(source)
def test_uncorrected_current_not_silently_admitted():
 p=R/'run/150Test_TS_predict_20261030/114_batched_gemm/114_batched_gemm_s1_d1/prediction_current/program.py';source=export_program(p.read_text());ns={};exec(source,ns)
 with pytest.raises(ValueError):ns['build_program']()
def test_existing_engine_matches_independent_three_stage_recurrence():
 rng=random.Random(114)
 for _ in range(60):
  rows=[];ds=[]
  for i in range(2):
   vals=[rng.random()*1e-6 for _ in range(3)];rows.append(vals);ds.append(dict(zip(('ddr','l2','smem'),vals)));ds[-1]['ldst']=vals[-1]
  c=[[0.]*3 for _ in range(2)]
  for i in range(2):
   for j in range(3):c[i][j]=max(c[i-1][j]if i else 0,c[i][j-1]if j else 0)+rows[i][j]
  assert whole_tile_three_stage_time(*ds)==pytest.approx(c[-1][-1],rel=1e-13,abs=1e-18)
def test_independent_LDST_not_dropped():
 with pytest.raises(NativeModelError):whole_tile_three_stage_time({'smem':1.,'ldst':2.},{'smem':1.,'ldst':1.})
