"""Four current published lower-bound Programs; only switch hypothesis."""
import importlib.util,json
from functools import lru_cache
from pathlib import Path
from dataclasses import replace
import pytest
from tilesight import program_to_snapshot
from tilesight.modeling.program.contract import Loop,Sequence,Sync,Load
from tilesight.c500_prediction.program_builder.whole_tile_pipeline import export_program
from tilesight.c500_prediction.program_builder.whole_tile_pipeline_audit import audit
from tilesight.c500_prediction.unified_workflow.api import check_export
from tilesight.c500_prediction.unified_workflow.cpu_prediction import configuration
R=Path('/data/c500/c500_learning');T=R/'TileSight_c500_20261030';E=R/'run/150Test_TS_predict_20261030'
def load(p,name):
 s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
@lru_cache(None)
def fixture(case):
 b=E/'109_gemm'/case/'prediction_current';old=load(b/'program.py','prev_'+case).build_program();source=export_program((b/'program.py').read_text());ns={};exec(compile(source,'<whole_stage>','exec'),ns);return b,old,source,ns['build_program']()
@pytest.mark.parametrize('case',['109_gemm_s'+s+'_d'+d for s in('1','2')for d in('1','2')])
def test_four_exact_Program_and_configuration(case):
 b,old,source,new=fixture(case);assert json.loads(json.dumps(program_to_snapshot(old)))==json.loads((b/'program_snapshot.json').read_text());assert audit(old,new)['status']=='pass';assert check_export(source,new)['status']=='pass'
 arch,_=load(T/'tools/c500_profile.py','stages_arch').load_c500();assert configuration(old,arch)==configuration(new,arch)
def test_wrong_loop_or_cost_rejected():
 _,old,_,new=fixture('109_gemm_s1_d1')
 def change(n):
  if isinstance(n,Loop):return replace(n,trip_count=111)if n.loop_id=='k_loop'else n
  if isinstance(n,Sequence):return replace(n,children=tuple(change(c)for c in n.children))
  return n
 bad=replace(new,launches=(replace(new.launches[0],body=change(new.launches[0].body)),))
 with pytest.raises(ValueError):audit(old,bad)
def test_declaration_is_model_hypothesis():
 _,_,_,n=fixture('109_gemm_s1_d1');assert dict(n.launches[0].metadata)['model_hypothesis']=='c500.whole-tile-three-stage-pipeline/1'
