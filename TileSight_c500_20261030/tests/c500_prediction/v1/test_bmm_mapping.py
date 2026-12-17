import importlib.util,json,copy
from pathlib import Path
import pytest
from tilesight.c500_prediction.execution_ir.schema import decode
from tilesight.c500_prediction.compiler_frontend.bmm_mapping import plan,audit
from tilesight.c500_prediction.program_builder.bmm_mapping import export_program
from tilesight.c500_prediction.unified_workflow.api import check_export
R=Path('/data/c500/c500_learning');E=R/'run/150Test_TS_predict_20261030';H=R/'src/TileLang_MetaX_0_1_13_ee99db66/src/tl_templates/maca/threadblock_swizzle.h'
def fixture(case):
 b=E/'114_batched_gemm'/case/'prediction_current';s=importlib.util.spec_from_file_location('old_'+case,b/'program.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m);old=m.build_program();ir=decode(json.loads((b/'execution_ir.json').read_text()));source=(b/'static_evidence/evidence/compilation/compile_00/compile_input.maca').read_text();p=plan(ir,source,H.read_bytes());code=export_program((b/'program.py').read_text(),p);ns={};exec(compile(code,'<mapping>','exec'),ns);return ir,source,p,old,code,ns['build_program']()
@pytest.mark.parametrize('case',['114_batched_gemm_s'+s+'_d'+d for s in('1','2')for d in('1','2')])
def test_real_all_grid_mapping_and_self_contained_export(case):
 ir,src,p,old,code,new=fixture(case);assert audit(ir,src,H.read_bytes(),p,old,new)['status']=='pass';assert check_export(code,new)['status']=='pass'
 if '_s1_'in case:assert p['coordinates']==[list(c)for c in old.launches[0].instance_coordinates()]
 else:
  assert p['coordinates'][1]==[0,1,0]and p['coordinates'][80]==[0,10,7]and p['coordinates'][128]==[1,0,0]
@pytest.mark.parametrize('kind',['batch','partial_panel','K_identity','work'])
def test_bad_mapping_or_work_rejected(kind):
 from dataclasses import replace
 ir,src,p,old,code,new=fixture('114_batched_gemm_s2_d1');p=copy.deepcopy(p)
 if kind=='batch':p['coordinates'][128][0]=0
 elif kind=='partial_panel':p['coordinates'][80]=[0,10,0]
 elif kind=='K_identity':
  from tilesight.modeling.program.contract import Sequence,Loop,Load
  def f(n):
   if isinstance(n,Load)and n.op_id=='load_matrix_a_next':return replace(n,access=replace(n.access,index_map=replace(n.access.index_map,work_axes=('by','k_loop'))))
   if isinstance(n,Sequence):return replace(n,children=tuple(f(c)for c in n.children))
   if isinstance(n,Loop):return replace(n,body=f(n.body))
   return n
  new=replace(new,launches=(replace(new.launches[0],body=f(new.launches[0].body)),))
 else:new=replace(new,launches=(replace(new.launches[0],threads=128),))
 with pytest.raises(ValueError):audit(ir,src,H.read_bytes(),p,old,new)
