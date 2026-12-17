import importlib.util,json
from pathlib import Path
from functools import lru_cache
from dataclasses import replace
import pytest
from tilesight.c500_prediction.unified_workflow.cpu_prediction import configuration
from tilesight.c500_prediction.unified_workflow.bmm_sparse_ports import apply
from tilesight.c500_prediction.unified_workflow.bmm_sparse_ports_audit import audit
R=Path('/data/c500/c500_learning');T=R/'TileSight_c500_20261030';P=R/'run/ts_c500_bmm_three_stage4_20261114_50055654'
def load(p,n):
 s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
@lru_cache(None)
def fixture(case):
 b=Path(next(r['path']for r in json.loads((P/'CASE_ARCHIVES8.json').read_text())if r['case']==case and r['variant']=='three_stage'));p=load(b/'program.py','sparse_'+case).build_program();a,_=load(T/'tools/c500_profile.py','sparse_arch').load_c500();o,c=configuration(p,a);return p,a,o,c
@pytest.mark.parametrize('case',['114_batched_gemm_s'+s+'_d'+d for s in('1','2')for d in('1','2')])
def test_real_source_config_domain_and_other_fields(case):
 p,a,o,c=fixture(case);no,nc,r=apply(p,a,o,c);assert audit(p,p,a,no,nc,o,c)['status']=='pass';assert r['factor']==(16/104 if '_s1_'in case else 1)
 if '_s2_'in case:assert no is o and nc is c
@pytest.mark.parametrize('field',['tensor','smem','cuda','register'])
def test_other_cost_changes_rejected(field):
 p,a,o,c=fixture('114_batched_gemm_s1_d1');no,nc,_=apply(p,a,o,c);bad=replace(nc,max_util=tuple((k,v/2 if k==field else v)for k,v in nc.max_util))
 with pytest.raises(ValueError):audit(p,p,a,no,bad,o,c)
def test_repeat_application_rejected():
 p,a,o,c=fixture('114_batched_gemm_s1_d1');no,nc,_=apply(p,a,o,c)
 with pytest.raises(ValueError):apply(p,a,no,nc)
def test_preexisting_adjusted_util_rejected():
 p,a,o,c=fixture('114_batched_gemm_s1_d1');c=replace(c,max_util=tuple((k,.5 if k=='ddr'else v)for k,v in c.max_util))
 with pytest.raises(ValueError):apply(p,a,o,c)
def test_cache_none_rejected():
 p,a,o,c=fixture('114_batched_gemm_s1_d1')
 with pytest.raises(ValueError):apply(p,a,replace(o,cache='none'),c)
def test_program_loop_change_rejected():
 p,a,o,c=fixture('114_batched_gemm_s1_d1');no,nc,_=apply(p,a,o,c);bad=replace(p,launches=(replace(p.launches[0],name='wrong'),))
 with pytest.raises(ValueError):audit(bad,p,a,no,nc,o,c)
