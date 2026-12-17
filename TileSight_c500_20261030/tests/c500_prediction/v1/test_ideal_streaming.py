"""All four archived Dense GEMM Programs/configs; no analyze or target fitting."""
import copy,hashlib,importlib.util,json
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
import pytest
from tilesight import program_to_snapshot
from tilesight.modeling.program.contract import Sequence,Loop,Load,Sync
from tilesight.c500_prediction.program_builder.ideal_streaming import export_program
from tilesight.c500_prediction.program_builder.ideal_streaming_audit import audit
from tilesight.c500_prediction.unified_workflow.api import check_export
from tilesight.c500_prediction.unified_workflow.cpu_prediction import configuration
R=Path('/data/c500/c500_learning');E=R/'run/150Test_TS_predict_20261030';T=R/'TileSight_c500_20261030'
def load(p,name):
 s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
@lru_cache(None)
def fixture(case):
 b=E/'109_gemm'/case/'prediction_current';old=load(b/'program.py','base_'+case).build_program();source=export_program((b/'program.py').read_text());ns={};exec(compile(source,'<hypothesis>','exec'),ns);return b,old,source,ns['build_program']()
CASES=['109_gemm_s'+s+'_d'+d for s in('1','2')for d in('1','2')]
@pytest.mark.parametrize('case',CASES)
def test_real_four_export_and_independent_full_Program_audit(case):
 b,old,source,new=fixture(case);assert json.loads(json.dumps(program_to_snapshot(old)))==json.loads((b/'program_snapshot.json').read_text());assert audit(old,new)['status']=='pass';assert check_export(source,new)['status']=='pass'
 arch,_=load(T/'tools/c500_profile.py','test_stream_arch').load_c500();a,c=configuration(old,arch);x,y=configuration(new,arch);assert a==x and c==y
 assert json.loads(json.dumps(program_to_snapshot(old)))==json.loads((b/'program_snapshot.json').read_text())
def mutate(node,fn):
 node=fn(node)
 if isinstance(node,Sequence):return replace(node,children=tuple(mutate(c,fn)for c in node.children))
 if isinstance(node,Loop):return replace(node,body=mutate(node.body,fn),prologue=None if node.prologue is None else mutate(node.prologue,fn),epilogue=None if node.epilogue is None else mutate(node.epilogue,fn))
 return node
def bad(fn):
 _,old,_,new=fixture(CASES[0]);new=replace(new,launches=(replace(new.launches[0],body=mutate(new.launches[0].body,fn)),))
 with pytest.raises(ValueError):audit(old,new)
def test_changed_loop_count_rejected():bad(lambda n:replace(n,trip_count=111)if isinstance(n,Loop)and n.loop_id=='k_loop'else n)
def test_barrier_cost_or_position_cannot_be_changed():bad(lambda n:replace(n,latency_extra_s=1.)if isinstance(n,Sync)else n)
def test_cache_access_bytes_cannot_change():bad(lambda n:replace(n,access=replace(n.access,transaction_bytes=n.access.executed_bytes*2))if isinstance(n,Load)and n.op_id=='load_matrix_a'else n)
def test_plain_de_serialisation_not_accepted():bad(lambda n:replace(n,execution_model='serial')if isinstance(n,Sequence)and n.execution_model!='serial'else n)
def test_mode_name_is_a_visible_model_assumption():
 _,_,_,n=fixture(CASES[0]);s=program_to_snapshot(n);assert s['launches'][0]['metadata']['model_hypothesis']=='c500.ideal-streaming-lower-bound/1'
 loop=next(c for c in s['launches'][0]['body']['children']if c['type']=='Loop');children=loop['body']['children'];assert [n.get('op_id',n.get('name',n.get('loop_id')))for n in children]==['reuse_barrier','ideal_streaming_ab','matrix_ready','mma_k_loop'];assert children[1]['execution_model']=='ideal_streaming_lower_bound'
