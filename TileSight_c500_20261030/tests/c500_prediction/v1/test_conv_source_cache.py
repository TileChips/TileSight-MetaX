import json,importlib.util
from pathlib import Path
from functools import lru_cache
from dataclasses import replace
import pytest
from tilesight import program_to_snapshot
from tilesight.c500_prediction.execution_ir.schema import decode
from tilesight.c500_prediction.compiler_frontend.conv_cache import make_plan,audit
from tilesight.c500_prediction.program_builder.conv_cache import export_program,audit_pipeline
from tilesight.c500_prediction.unified_workflow.cpu_prediction import configuration
R=Path(__file__).resolve().parents[4];E=R/'run/150Test_TS_predict_20261030'
# This independent tree's project root is its parent.
if not E.exists():R=R.parent;E=R/'run/150Test_TS_predict_20261030'
read=lambda p:json.loads(p.read_text());INDEX=read(E/'current_prediction_index.json');ROWS=[r for r in INDEX['cases']if 'conv'in r['operator']];REF=[r for r in INDEX['cases']if r['operator']in('109_gemm','114_batched_gemm','117_grouped_gemm','120_gemm_w4a16')]
def load(p,name):
 s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
@lru_cache(None)
def case(name):
 r=next(r for r in ROWS if r['case']==name);b=E/r['current_package'];ir=decode(read(b/'execution_ir.json'));p=load(b/'program.py',name).build_program();plan=make_plan(ir,p);src=export_program((b/'program.py').read_text(),plan);ns={};exec(src,ns);q=ns['build_program']();return b,ir,p,plan,q,src
@pytest.mark.parametrize('r',ROWS,ids=[r['case']for r in ROWS])
def test_real_source_packet(r):
 b,ir,p,plan,q,_=case(r['case']);assert audit(ir,p,q,plan)['status']=='pass'
 from tilesight.arch.c500 import C500
 a=C500();old=configuration(p,a);new=configuration(q,a);assert old[0].cache=='none'and new[0].cache=='trace';assert old[1].latency_table==new[1].latency_table
 if r['operator']=='133_pointwise_conv2d':
  src=export_program((b/'program.py').read_text(),plan,True);ns={};exec(src,ns);assert audit_pipeline(q,ns['build_program']())['status']=='pass'
@pytest.mark.parametrize('r',REF,ids=[r['case']for r in REF])
def test_other_formal_configuration_unchanged(r):
 from tilesight.arch.c500 import C500
 from dataclasses import asdict
 b=E/r['current_package'];p=load(b/'program.py',r['case']).build_program();arch=C500();opt,ctx=configuration(p,arch);expected=read(b/'configuration.json');assert json.loads(json.dumps(asdict(opt)))==expected['options'];assert json.loads(json.dumps(asdict(ctx)))==expected['context']
def mutate(q,fn):
 from tilesight.modeling.program.contract import Sequence,Loop
 def v(n):
  if isinstance(n,Sequence):return replace(n,children=tuple(v(c)for c in n.children))
  if isinstance(n,Loop):return replace(n,body=v(n.body),prologue=v(n.prologue),epilogue=v(n.epilogue))
  return fn(n)
 l=q.launches[0];return replace(q,launches=(replace(l,body=v(l.body)),))
@pytest.mark.parametrize('bad',list(range(8)))
def test_reject_corruption(bad):
 from tilesight.modeling.program.contract import Projection
 b,ir,p,plan,q,_=case('133_pointwise_conv2d_s2_d1')
 with pytest.raises((ValueError,AssertionError,KeyError)):
  if bad==0:
   def f(n):
    if getattr(n,'op_id',None)=='load_input_tile':return replace(n,access=replace(n.access,index_map=Projection(())))
    return n
   audit(ir,p,mutate(q,f),plan)
  elif bad==1:
   def f(n):
    if getattr(n,'op_id',None)=='load_weight_tile':return replace(n,access=replace(n.access,transaction_bytes=n.access.executed_bytes+2))
    return n
   audit(ir,p,mutate(q,f),plan)
  elif bad==2:
   l=q.launches[0];audit(ir,p,replace(q,launches=(replace(l,metadata={}),)),plan)
  elif bad==3:
   bb,ii,pp,pl,qq,ss=case('129_conv1d_s1_d1');src=export_program((bb/'program.py').read_text(),pl,True);ns={};exec(src,ns);ns['build_program']()
  elif bad==4:
   def f(n):
    if getattr(n,'op_id',None)=='load_weight_tile':return replace(n,access=replace(n.access,tensor='wrong_source_root'))
    return n
   audit(ir,p,mutate(q,f),plan)
  elif bad==5:
   def f(n):
    if getattr(n,'op_id',None)=='operands_ready':return replace(n,sync_kind='wait')
    return n
   audit(ir,p,mutate(q,f),plan)
  elif bad==6:
   data=read(b/'execution_ir.json');one=next(n for n in data['nodes']if n['id']=='load_weight_tile');one['address']['buffer']='out';make_plan(decode(data),p)
  else:
   def f(n):
    if getattr(n,'op_id',None)=='load_input_tile':return replace(n,access=replace(n.access,allocation_bytes=1))
    return n
   audit(ir,p,mutate(q,f),plan)
